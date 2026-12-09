//! Copy-on-write snapshot tiles. A large source's snapshot
//! is taken in tiles; at a boundary only the tiles a change since the
//! published version damaged are taken again, the rest shared with it.
//!
//! **Equivalence.** The same frames are drawn three ways on one thread
//! (`testing::snapshot_tiling`): copy-on-write tiles, a full copy in the
//! same tiles (every tile taken at every boundary), and one texture. A
//! reader pane over the source's whole extent (overflow included) shows the
//! snapshot through `invert(1)`, and a second reads it through `blur()`
//! across tile corners. Copy-on-write must equal the full copy byte for
//! byte on every frame, while keeping tiles; it is also compared with the
//! one-texture snapshot (seamless sampling across tile boundaries).
//!
//! The source changes adversarially, frame by frame: a member moving across
//! tile boundaries, a member removed, members overflowing to the right and
//! the bottom by growing and shrinking amounts (the extent's edge tiles
//! change) and once to the left (the grid's origin moves), a blurred member
//! whose blur reaches across a tile boundary changing colour, a member
//! changing colour in place, and the source's own plane changing colour.
//!
//! **Immutability.** Handles held on a published version (as a reader or
//! a transfer holds one) keep their texels while later boundaries publish
//! other versions.
#![cfg(feature = "tiny-skia")]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer;
use iced::time::Instant;
#[cfg(feature = "canvas")]
use iced::widget::canvas;
use iced::widget::space;
use iced::widget::{container, scrollable};
use iced::{Color, Event, Point, Rectangle, Size, Vector, mouse, window};
#[cfg(feature = "wgpu")]
use iced_animate::filter::DropShadow;
use iced_animate::filter::{Filter, FilterList};
use iced_animate::values::Length;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::{Backdrop, BackdropEdge};
use iced_texture_cache::testing::{SnapshotTiling, headless_tiny_skia, snapshot_tiling};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{
    FilterQuality, FrameTarget, Layer, Renderer, TextureCache, TextureRenderer as _, layer,
};
use luminate_testkit::Sweep;

type El<'a> = iced_texture_cache::Element<'a, ()>;

struct CompositionRuns;

impl CompositionRuns {
    fn new(_enabled: bool) -> Self {
        Self
    }
}

/// A source's opacity: painted, it changes no stored 8-bit value, so the
/// readers alone decide the picture (see `cross_scene.rs`).
const FAINT: f32 = 0.0005;
/// The window, logical.
const WINDOW: (f32, f32) = (480.0, 380.0);
/// Where the source lies, and its own size.
const AT: (f32, f32) = (30.0, 20.0);
const SOURCE: (f32, f32) = (400.0, 300.0);
/// The test's tile side, texels: the source spans 4 × 3 tiles and more.
const TILE: u32 = 128;
const FRAMES: usize = 11;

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

/// A stock iced canvas primitive. Together with the stock text and container
/// below this exercises iced's own display-list rasterisation inside a
/// snapshot part, rather than luminate's shape/composite paths.
#[cfg(feature = "canvas")]
#[derive(Debug, Clone, Copy)]
struct StockMesh;

#[cfg(feature = "canvas")]
impl<Message> canvas::Program<Message, iced::Theme, Renderer> for StockMesh {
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
        let triangle = canvas::Path::new(|path| {
            path.move_to(Point::new(7.25, 51.5));
            path.line_to(Point::new(73.5, 3.75));
            path.line_to(Point::new(142.25, 47.25));
            path.close();
        });
        frame.fill(&triangle, rgb(35, 110, 225));
        frame.stroke(
            &triangle,
            canvas::Stroke::default()
                .with_width(2.25)
                .with_color(rgb(230, 35, 45)),
        );
        vec![frame.into_geometry()]
    }
}

#[cfg(feature = "canvas")]
fn stock_at(x: f32, y: f32, content: impl Into<El<'static>>) -> El<'static> {
    iced::widget::container(content)
        .padding(iced::Padding {
            top: y,
            left: x,
            right: 0.0,
            bottom: 0.0,
        })
        .into()
}

/// Stock iced primitives in a fixed authored box larger than one test tile.
#[cfg(feature = "canvas")]
fn stock_primitives() -> El<'static> {
    let quad = iced::widget::container(iced::widget::Space::new().width(112.0).height(47.0)).style(
        |_: &iced::Theme| iced::widget::container::Style::default().background(rgb(25, 175, 80)),
    );
    let text = iced::widget::text("Partitioned Ag 1.25")
        .size(17.3)
        .color(rgb(115, 20, 180));
    let mesh = iced::widget::canvas(StockMesh).width(150.0).height(60.0);
    iced::widget::container(iced::widget::Stack::with_children([
        stock_at(18.25, 16.5, quad),
        stock_at(148.5, 34.25, text),
        stock_at(72.75, 99.5, mesh),
    ]))
    .width(300.0)
    .height(180.0)
    .into()
}

/// The source's members' caches.
struct Caches {
    source: TextureCache,
    members: [TextureCache; 7],
}

impl Caches {
    fn new() -> Self {
        Self {
            source: TextureCache::new(),
            members: std::array::from_fn(|_| TextureCache::new()),
        }
    }
}

/// A member: `content` in `cache`, moved by `(x, y)` from the source's
/// corner.
fn member(cache: &TextureCache, x: f32, y: f32, content: El<'static>) -> El<'static> {
    Layer::with_cache(cache.clone(), content)
        .transform(TransformList::new().translate(x, y))
        .transform_origin(TransformOrigin::TOP_LEFT)
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

/// The source on `frame`, with what changes between frames.
fn source(caches: &Caches, frame: usize) -> El<'static> {
    let m = &caches.members;
    let either = |early: bool, a: Color, b: Color| if early { a } else { b };
    let page = either(frame < 10, rgb(240, 230, 200), rgb(200, 220, 240));
    let mut members: Vec<El<'static>> = vec![block(SOURCE.0, SOURCE.1, page)];
    // A square member of `side` in `cache` at `(x, y)`.
    let square = |cache: &TextureCache, x: f32, y: f32, side: (f32, f32), colour| {
        member(cache, x, y, block(side.0, side.1, colour))
    };
    // Moving across tile boundaries, 41 px a frame.
    let moved = 10.0 + 41.0 * frame as f32;
    members.push(square(&m[0], moved, 40.0, (40.0, 40.0), rgb(200, 0, 0)));
    // Removed from frame 5, in tile row 1 (nothing else changes there then).
    if frame < 5 {
        members.push(square(&m[1], 240.0, 180.0, (30.0, 30.0), rgb(0, 160, 0)));
    }
    // Overflowing to the right and the bottom: growing on frames 1 and 2,
    // shrinking on frame 3.
    let right = 380.0 + [0.0, 20.0, 40.0, 10.0][frame.min(3)];
    members.push(square(&m[2], right, 150.0, (20.0, 30.0), rgb(0, 0, 200)));
    let down = 280.0 + [0.0, 30.0, 40.0, 5.0][frame.min(3)];
    members.push(square(&m[3], 250.0, down, (30.0, 20.0), rgb(150, 0, 150)));
    // Overflowing to the left on frame 9: the grid's origin moves.
    let left = if frame == 9 { -12.0 } else { 0.0 };
    members.push(square(&m[4], left, 250.0, (20.0, 20.0), rgb(0, 120, 120)));
    // Blurred, its box wholly in tile column 0 (x < 128) and its blur
    // reaching into column 1, changing colour on frame 7.
    let blurred = either(frame < 7, rgb(250, 120, 0), rgb(0, 90, 250));
    members.push(
        Layer::with_cache(m[5].clone(), block(30.0, 30.0, blurred))
            .filter(FilterList::new([Filter::Blur(Length::px(5.0))]))
            .transform(TransformList::new().translate(93.0, 200.0))
            .transform_origin(TransformOrigin::TOP_LEFT)
            .filter_quality(FilterQuality::Bilinear)
            .into(),
    );
    // Changing colour in place on frame 2.
    let still = either(frame < 2, rgb(90, 90, 0), rgb(0, 90, 90));
    members.push(member(&m[6], 300.0, 30.0, block(25.0, 25.0, still)));
    Layer::with_cache(
        caches.source.clone(),
        iced::widget::Stack::with_children(members),
    )
    .opacity(FAINT)
    // Two logical px by a transform: whole device pixels at scales 1 and 2,
    // half a device pixel off them at 1.25 (2.5). The layout place alone no
    // longer gives that: a resting layer's layout origin snaps to whole
    // device pixels (`PixelSnap::LayoutOnly`), so 37.5 drew at a whole
    // pixel and every kernel read alike.
    .transform(TransformList::new().translate(SHIFT, SHIFT))
    .transform_origin(TransformOrigin::TOP_LEFT)
    .filter_quality(FilterQuality::Bilinear)
    .into()
}

/// The source's shift by a transform (see `source`).
const SHIFT: f32 = 2.0;

/// Invalidates what changes content on `frame` (positions need nothing).
fn invalidate(caches: &Caches, frame: usize) {
    let m = &caches.members;
    if frame == 10 {
        caches.source.invalidate();
    }
    if frame == 2 {
        m[6].invalidate();
    }
    if frame == 7 {
        m[5].invalidate();
    }
}

/// The readers, with `edge`: `invert(1)` over the source's extent and its
/// overflow, and `blur()` over a square across tile corners.
fn readers(caches: &Caches, edge: BackdropEdge) -> Vec<El<'static>> {
    let quality = READER_QUALITY.with(std::cell::Cell::get);
    let whole = layer(space().width(WINDOW.0 - AT.0).height(WINDOW.1 - AT.1))
        .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
        .backdrop(Backdrop::of(caches.source.clone()).edge(edge))
        .filter_quality(quality);
    let blurred = layer(space().width(90.0).height(90.0))
        .backdrop_filter(FilterList::new([Filter::Blur(Length::px(4.0))]))
        .backdrop(Backdrop::of(caches.source.clone()).edge(edge))
        .filter_quality(quality);
    vec![whole.into(), at(83.0, 83.0, blurred)]
}

thread_local! {
    /// The readers' own quality (`readers`), the kernel their snapshot read
    /// samples the source with: `Bilinear` but where
    /// `assert_equivalence` asks for another.
    static READER_QUALITY: std::cell::Cell<FilterQuality> =
        const { std::cell::Cell::new(FilterQuality::Bilinear) };
}

fn scene(caches: &Caches, frame: usize, edge: BackdropEdge) -> El<'static> {
    let mut layers = vec![source(caches, frame)];
    layers.extend(readers(caches, edge));
    iced::widget::Stack::with_children(layers.into_iter().map(|layer| at(AT.0, AT.1, layer))).into()
}

struct Window {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    scale: f32,
    size: Size,
}

impl Window {
    fn new(renderer: Renderer, scale: f32) -> Self {
        Self::with_size(renderer, scale, Size::new(WINDOW.0, WINDOW.1))
    }

    fn with_size(renderer: Renderer, scale: f32, size: Size) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            scale,
            size,
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let size = self.size;
        let physical = Size::new(
            (size.width * self.scale).round() as u32,
            (size.height * self.scale).round() as u32,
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

/// One run of the frames under `tiling`: the shots, and the snapshot stats.
fn run(
    renderer: fn() -> Renderer,
    tiling: SnapshotTiling,
    scale: f32,
    edge: BackdropEdge,
) -> (Vec<Vec<u8>>, iced_texture_cache::testing::SnapshotStats) {
    snapshot_tiling(tiling);
    let caches = Caches::new();
    let mut window = Window::new(renderer(), scale);
    let mut shots = Vec::new();
    for frame in 0..FRAMES {
        invalidate(&caches, frame);
        shots.push(window.frame(scene(&caches, frame, edge)));
    }
    let stats = iced_texture_cache::testing::snapshot_stats(&window.renderer);
    snapshot_tiling(SnapshotTiling::Auto);
    (shots, stats)
}

/// Values differing between two shots, and the largest difference.
fn differences(a: &[u8], b: &[u8]) -> (usize, u8) {
    a.iter()
        .zip(b)
        .filter(|(a, b)| a != b)
        .fold((0, 0), |(count, worst), (a, b)| {
            (count + 1, worst.max(a.abs_diff(*b)))
        })
}

/// Copy-on-write against the full copy in the same tiles, tiles against
/// tiles of another side, and (`Mirror`, every read in the pane's grid)
/// tiles against one texture: strict, at every scale and edge. Every part
/// is recorded in the snapshot's one texel grid, so the partition
/// changes no texel, whatever the scale.
///
/// All of it for bilinear, Catmull-Rom and explicit `Snap` (nearest)
/// readers (the reader's quality is the kernel its snapshot read samples
/// with, on every path).
///
/// With `Surrounding` the snapshot in one texture is read as glass is, and
/// in tiles in the pane's grid (`named_in_pane`). At 1.25 (the source half a
/// device pixel off the device's texels) glass takes the canonical order
/// (sampled into the pane's lattice with the reader's kernel, stored, then
/// filtered), so tiles and one texture agree byte for byte at every scale,
/// all three kernels, with glass exercised.
fn assert_equivalence(renderer: fn() -> Renderer, sweep: Sweep) {
    let _runs = CompositionRuns::new(true);
    let mut failures = Vec::new();
    let mut bilinear = std::collections::HashMap::new();
    let tiles = |side, reuse| SnapshotTiling::Tiles { side, reuse };
    // Every kernel a reader can ask its snapshot read for, an
    // explicit `Snap`'s nearest included.
    // The pull-request tier: one Catmull-Rom reader at 1.25, where the
    // snapshot lies half a device pixel off the texels.
    let cases = sweep.pick(
        &snapshot_read_cases().collect::<Vec<_>>(),
        &[(FilterQuality::CatmullRom, BackdropEdge::Surrounding, 1.25)],
    );
    for (quality, edge, scale) in cases {
        READER_QUALITY.with(|cell| cell.set(quality));
        {
            let case = format!("{quality:?}, {edge:?}, scale {scale}");
            let (cow_shots, cow_stats) = run(renderer, tiles(TILE, true), scale, edge);
            let (full_shots, full_stats) = run(renderer, tiles(TILE, false), scale, edge);
            let (other_shots, _) = run(renderer, tiles(200, false), scale, edge);
            let (whole_shots, _) = run(renderer, SnapshotTiling::Whole, scale, edge);
            // The reader's quality is honoured: in the pane's grid (the
            // tiles) a Catmull-Rom or a nearest (`Snap`) read is a bilinear
            // one where the snapshot lies on the device's texels (scales 1
            // and 2: one texel each, every kernel a copy), and not at 1.25,
            // where it lies half a texel off them.
            let key = format!("{edge:?} {scale}");
            if quality == FilterQuality::Bilinear {
                let _ = bilinear.insert(key, full_shots.clone());
            } else if let Some(bilinear) = bilinear.get(&key) {
                let same = (1..FRAMES).all(|frame| bilinear[frame] == full_shots[frame]);
                if same != (scale != 1.25) {
                    failures.push(format!(
                        "{case}: the grid's read equals a bilinear reader's: {same} (a reader samples \
                         with its own kernel)"
                    ));
                }
            }
            if cow_stats.reused == 0 || cow_stats.recorded >= full_stats.recorded {
                failures.push(format!(
                    "{case}: copy-on-write kept {} tiles and recorded {} (full copy {}): it \
                     shared nothing",
                    cow_stats.reused, cow_stats.recorded, full_stats.recorded
                ));
            }
            for frame in 0..FRAMES {
                // Strict at every scale: where the snapshot in one texture
                // lies off the device lattice (1.25) its glass read takes the
                // canonical order, which the tiles' grid read is.
                let compared = [
                    ("copy-on-write vs full copy", &cow_shots, &full_shots, true),
                    ("tiles of 128 vs of 200", &full_shots, &other_shots, true),
                    ("tiles vs one texture", &full_shots, &whole_shots, true),
                ];
                for (what, a, b, strict) in compared {
                    let (count, worst) = differences(&a[frame], &b[frame]);
                    if count > 0 && strict {
                        failures.push(format!(
                            "{case}, frame {frame}: {what}: {count} values differ (up to {worst})"
                        ));
                    }
                }
            }
            // The first frame reads nothing; the next ones read the
            // source.
            if cow_shots[0] == cow_shots[1] {
                failures.push(format!("{case}: frame 1 reads nothing"));
            }
        }
    }
    READER_QUALITY.with(|cell| cell.set(FilterQuality::Bilinear));
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn copy_on_write_equals_a_full_copy() {
    assert_equivalence(headless_tiny_skia, Sweep::Pr);
}

/// Culling a dirty snapshot part by each member's painted footprint is
/// only valid when the whole source is spatially independent. Here the first
/// member ends before the second part's gutter, but the later Root pane reads
/// and blurs that earlier sibling into the part. A per-member-only cull loses
/// it; the conservative dependency closure must equal a whole snapshot.
fn root_dependency_run(renderer: fn() -> Renderer, tiling: SnapshotTiling) -> Vec<Vec<u8>> {
    snapshot_tiling(tiling);
    let source = TextureCache::new();
    let contributor = TextureCache::new();
    let mut window = Window::new(renderer(), 1.0);
    let mut shots = Vec::new();
    for frame in 0..4 {
        if frame == 2 {
            contributor.invalidate();
        }
        let colour = if frame < 2 {
            rgb(220, 20, 30)
        } else {
            rgb(20, 40, 220)
        };
        let behind = member(&contributor, 108.0, 20.0, block(8.0, 30.0, colour));
        let root_reader = layer(space().width(40.0).height(40.0))
            .backdrop_filter(FilterList::new([Filter::Blur(Length::px(10.0))]))
            .backdrop(Backdrop::root().edge(BackdropEdge::Surrounding));
        let published = Layer::with_cache(
            source.clone(),
            iced::widget::Stack::with_children([
                block(300.0, 80.0, rgb(245, 245, 245)),
                behind,
                at(128.0, 10.0, root_reader),
            ]),
        )
        .opacity(FAINT);
        let show = layer(space().width(300.0).height(80.0))
            .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
            .backdrop(Backdrop::of(source.clone()).edge(BackdropEdge::Surrounding));
        let scene: El<'static> =
            iced::widget::Stack::with_children([at(AT.0, AT.1, published), at(AT.0, AT.1, show)])
                .into();
        shots.push(window.frame(scene));
    }
    snapshot_tiling(SnapshotTiling::Auto);
    shots
}

#[test]
fn sparse_snapshot_keeps_earlier_siblings_read_by_a_later_root_blur() {
    assert_root_dependency(headless_tiny_skia);
}

fn assert_root_dependency(renderer: fn() -> Renderer) {
    let _runs = CompositionRuns::new(true);
    let whole = root_dependency_run(renderer, SnapshotTiling::Whole);
    let sparse = root_dependency_run(
        renderer,
        SnapshotTiling::Tiles {
            side: TILE,
            reuse: true,
        },
    );
    for (frame, (actual, expected)) in sparse.iter().zip(&whole).enumerate() {
        assert_eq!(differences(actual, expected), (0, 0), "frame {frame}");
    }
    // The contributor itself is visible outside the pane. Check only
    // inside the pane to prove its blur reads across the tile boundary.
    let inside_pane = |shot: &[u8]| {
        let stride = WINDOW.0 as usize * 4;
        let x = (AT.0 as usize + 128) * 4;
        let y = AT.1 as usize + 10;
        (y..y + 40)
            .flat_map(|row| &shot[row * stride + x..row * stride + x + 40 * 4])
            .copied()
            .collect::<Vec<_>>()
    };
    let before = inside_pane(&whole[1]);
    assert_eq!(differences(&before, &inside_pane(&whole[2])), (0, 0));
    assert!(
        before != inside_pane(&whole[3]),
        "the contributor change must reach the Root blur at the next snapshot boundary"
    );
}

fn spatial_culling_run(
    tiling: SnapshotTiling,
) -> (
    Vec<Vec<u8>>,
    u64,
    iced_texture_cache::testing::SnapshotStats,
    Duration,
) {
    snapshot_tiling(tiling);
    let source = TextureCache::new();
    let members: Vec<TextureCache> = (0..8).map(|_| TextureCache::new()).collect();
    let mut window = Window::new(headless_tiny_skia(), 1.0);
    let started = std::time::Instant::now();
    let mut shots = Vec::new();
    let mut before_change = None;
    for frame in 0..4 {
        if frame == 2 {
            members[0].invalidate();
        }
        let mut content = vec![block(300.0, 80.0, rgb(245, 245, 245))];
        for (index, cache) in members.iter().enumerate() {
            let colour = if index == 0 && frame >= 2 {
                rgb(20, 40, 220)
            } else {
                rgb(220, 20 + index as u8, 30)
            };
            content.push(member(
                cache,
                10.0 + 35.0 * index as f32,
                20.0,
                block(8.0, 30.0, colour),
            ));
        }
        let published =
            Layer::with_cache(source.clone(), iced::widget::Stack::with_children(content))
                .opacity(FAINT);
        let show = layer(space().width(300.0).height(80.0))
            .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
            .backdrop(Backdrop::of(source.clone()).edge(BackdropEdge::Surrounding));
        let scene: El<'static> =
            iced::widget::Stack::with_children([at(AT.0, AT.1, published), at(AT.0, AT.1, show)])
                .into();
        shots.push(window.frame(scene));
        if frame == 2 {
            before_change = Some(iced_texture_cache::testing::snapshot_member_draws());
        }
    }
    let traversed = iced_texture_cache::testing::snapshot_member_draws()
        - before_change.expect("the changed version was drawn before its boundary");
    let stats = iced_texture_cache::testing::snapshot_stats(&window.renderer);
    let wall = started.elapsed();
    snapshot_tiling(SnapshotTiling::Auto);
    (shots, traversed, stats, wall)
}

#[test]
fn sparse_snapshot_records_only_members_that_reach_its_dirty_part() {
    let _runs = CompositionRuns::new(false);
    let (whole, whole_draws, whole_stats, whole_wall) = spatial_culling_run(SnapshotTiling::Whole);
    let (sparse, sparse_draws, sparse_stats, sparse_wall) =
        spatial_culling_run(SnapshotTiling::Tiles {
            side: TILE,
            reuse: true,
        });
    println!(
        "changed boundary: whole traversed {whole_draws}, {whole_stats:?}, wall \
         {whole_wall:?}; sparse traversed {sparse_draws}, {sparse_stats:?}, wall {sparse_wall:?}"
    );
    assert_eq!(sparse, whole);
    assert!(
        sparse_draws < whole_draws,
        "spatial COW traversed {sparse_draws} members; whole traversed {whole_draws}"
    );
    assert!(
        sparse_draws > 0,
        "the dirty part must still traverse its contributing member"
    );
}

/// A version held while later boundaries publish others keeps its texels;
/// one let go of is recorded into again (its tiles are reused as spares).
fn assert_held_version(renderer: fn() -> Renderer) {
    snapshot_tiling(SnapshotTiling::Tiles {
        side: TILE,
        reuse: true,
    });
    let caches = Caches::new();
    let mut window = Window::new(renderer(), 1.0);
    let mut failures = Vec::new();
    for frame in 0..4 {
        invalidate(&caches, frame);
        let _ = window.frame(scene(&caches, frame, BackdropEdge::Mirror));
    }
    let held = iced_texture_cache::testing::hold_snapshot(&window.renderer, &caches.source);
    let before: Vec<_> = held
        .iter()
        .map(|texture| iced_texture_cache::testing::texture_bytes(&window.renderer, texture.id()))
        .collect();
    for frame in 4..FRAMES {
        invalidate(&caches, frame);
        let _ = window.frame(scene(&caches, frame, BackdropEdge::Mirror));
    }
    let now = iced_texture_cache::testing::hold_snapshot(&window.renderer, &caches.source);
    let shared = held
        .iter()
        .filter(|texture| now.iter().any(|other| other.id() == texture.id()))
        .count();
    println!(
        "held version: {} tiles, {shared} still in the published version",
        held.len()
    );
    if held.is_empty() || before.iter().any(Option::is_none) {
        failures.push(format!("no version held: {} tiles", held.len()));
    }
    for (at, (texture, before)) in held.iter().zip(&before).enumerate() {
        let after = iced_texture_cache::testing::texture_bytes(&window.renderer, texture.id());
        if &after != before {
            failures.push(format!("tile {at} of the held version changed"));
        }
    }
    snapshot_tiling(SnapshotTiling::Auto);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_held_version_keeps_its_texels() {
    assert_held_version(headless_tiny_skia);
}

/// A reader can first minify an old publication only after successors have
/// crossed later boundaries. Its old level zero and previously-unbuilt mip
/// must still describe that publication, not a source spare re-recorded for
/// a successor.
fn assert_a_held_publication_builds_its_old_mip_after_later_boundaries(renderer: fn() -> Renderer) {
    use iced_texture_cache::testing::{
        held_snapshot_level_bytes, held_snapshot_mip_tiles, hold_snapshot_version, snapshot_stats,
    };

    snapshot_tiling(SnapshotTiling::Tiles {
        side: TILE,
        reuse: true,
    });
    let actual_caches = Caches::new();
    let reference_caches = Caches::new();
    let mut actual = Window::new(renderer(), 1.0);
    let mut reference = Window::new(renderer(), 1.0);
    for frame in 0..4 {
        invalidate(&actual_caches, frame);
        invalidate(&reference_caches, frame);
        let _ = actual.frame(scene(&actual_caches, frame, BackdropEdge::Mirror));
        let _ = reference.frame(scene(&reference_caches, frame, BackdropEdge::Mirror));
    }
    let held = hold_snapshot_version(&actual.renderer, &actual_caches.source)
        .expect("the real boundary published the held source version");
    let expected = hold_snapshot_version(&reference.renderer, &reference_caches.source)
        .expect("the identical reference boundary published the same source pixels");
    assert_eq!(
        held_snapshot_mip_tiles(&held),
        0,
        "the old publication's mip must still be lazy at capture"
    );
    assert_eq!(held_snapshot_mip_tiles(&expected), 0);
    let before_successors = snapshot_stats(&actual.renderer);

    // Publish several successors, including moved/removed/changed members,
    // and cross further renderer boundaries. Their recordings exercise the
    // source spare pool while `held` keeps the old publication alive.
    for frame in 4..FRAMES {
        invalidate(&actual_caches, frame);
        let _ = actual.frame(scene(&actual_caches, frame, BackdropEdge::Mirror));
    }
    let after_successors = snapshot_stats(&actual.renderer);
    assert!(
        after_successors.recorded > before_successors.recorded,
        "damaged successor tiles must be recorded into the real snapshot pool"
    );
    assert!(
        after_successors.reused > before_successors.reused,
        "clean successor tiles must be reused while the old publication is held"
    );
    assert!(
        after_successors.boundaries > before_successors.boundaries,
        "successors must cross later real frame boundaries"
    );
    assert_eq!(
        held_snapshot_mip_tiles(&held),
        0,
        "later reads must not eagerly mutate an old version's mip owner"
    );

    let old_level0 = held_snapshot_level_bytes(&mut actual.renderer, &held, 0)
        .expect("the old level zero remains readable after successor recording");
    let want_level0 = held_snapshot_level_bytes(&mut reference.renderer, &expected, 0)
        .expect("the reference old level zero is readable");
    assert_eq!(
        old_level0, want_level0,
        "old level-zero publication changed"
    );
    let old_level1 = held_snapshot_level_bytes(&mut actual.renderer, &held, 1)
        .expect("the old mip builds lazily after successor recording");
    let want_level1 = held_snapshot_level_bytes(&mut reference.renderer, &expected, 1)
        .expect("the reference old mip builds lazily");
    assert_eq!(old_level1, want_level1, "old lazy mip used successor bytes");
    assert!(held_snapshot_mip_tiles(&held) > 0);
    snapshot_tiling(SnapshotTiling::Auto);
}

#[test]
fn a_held_publication_builds_its_old_mip_after_later_boundaries() {
    assert_a_held_publication_builds_its_old_mip_after_later_boundaries(headless_tiny_skia);
}

/// The snapshot `source` is published as on `renderer`, in texels: one
/// texture, or tiles of `side` (each with its 2-texel gutter) on the
/// extent's texel grid from its corner, put together, every texel from the
/// tile that owns it; with the gutters' texels that disagree with the tile
/// owning them, as (count, largest difference).
fn snapshot_texels(
    renderer: &Renderer,
    source: &TextureCache,
    tiles: Option<(u32, Size<u32>)>,
) -> (Size<u32>, Vec<u8>, (usize, u8)) {
    const GUTTER: u32 = 2;
    let held = iced_texture_cache::testing::hold_snapshot(renderer, source);
    let texels: Vec<_> = held
        .iter()
        .map(|texture| {
            iced_texture_cache::testing::texture_bytes(renderer, texture.id()).expect("held")
        })
        .collect();
    let Some((side, size)) = tiles else {
        let (size, bytes) = texels.into_iter().next().expect("one texture");
        return (size, bytes, (0, 0));
    };
    let columns = size.width.div_ceil(side) as usize;
    assert_eq!(
        texels.len(),
        columns * size.height.div_ceil(side) as usize,
        "tiles of {side} over {size:?}"
    );
    let mut out = vec![0; (size.width * size.height * 4) as usize];
    for (index, (tile_size, bytes)) in texels.iter().enumerate() {
        let (column, row) = ((index % columns) as u32, (index / columns) as u32);
        for v in GUTTER..tile_size.height - GUTTER {
            for u in GUTTER..tile_size.width - GUTTER {
                let (x, y) = (column * side + u - GUTTER, row * side + v - GUTTER);
                let from = ((v * tile_size.width + u) * 4) as usize;
                let to = ((y * size.width + x) * 4) as usize;
                out[to..to + 4].copy_from_slice(&bytes[from..from + 4]);
            }
        }
    }
    let mut gutters = (0, 0);
    for (index, (tile_size, bytes)) in texels.iter().enumerate() {
        let index = i64::try_from(index).expect("few tiles");
        let columns = i64::try_from(columns).expect("few tiles");
        let (column, row) = (index % columns, index / columns);
        for v in 0..tile_size.height {
            for u in 0..tile_size.width {
                let inner = (GUTTER..tile_size.width - GUTTER).contains(&u)
                    && (GUTTER..tile_size.height - GUTTER).contains(&v);
                let x = column * i64::from(side) + i64::from(u) - i64::from(GUTTER);
                let y = row * i64::from(side) + i64::from(v) - i64::from(GUTTER);
                if inner
                    || x < 0
                    || y < 0
                    || x >= i64::from(size.width)
                    || y >= i64::from(size.height)
                {
                    continue;
                }
                let from = ((v * tile_size.width + u) * 4) as usize;
                let to = ((y as u32 * size.width + x as u32) * 4) as usize;
                for channel in 0..4 {
                    let d = bytes[from + channel].abs_diff(out[to + channel]);
                    if d > 0 {
                        gutters = (gutters.0 + 1, gutters.1.max(d));
                    }
                }
            }
        }
    }
    (size, out, gutters)
}

/// One named-source publication run whose source is made entirely of stock
/// iced primitives.
/// Returns every rendered frame and the final publication assembled in its
/// logical grid. `size` is the one-texture publication size used to assemble
/// tile ownership; it is absent for the one-texture reference itself.
#[cfg(feature = "canvas")]
fn stock_primitive_snapshot_run(
    renderer: fn() -> Renderer,
    tiling: SnapshotTiling,
    size: Option<Size<u32>>,
) -> (Vec<Vec<u8>>, Texels) {
    snapshot_tiling(tiling);
    let source = TextureCache::new();
    let mut window = Window::new(renderer(), 1.25);
    let mut shots = Vec::new();
    for _ in 0..3 {
        let published = Layer::with_cache(source.clone(), stock_primitives())
            .opacity(FAINT)
            .transform(TransformList::new().translate(SHIFT, SHIFT))
            .transform_origin(TransformOrigin::TOP_LEFT)
            .filter_quality(FilterQuality::Bilinear);
        let reader = layer(space().width(300.0).height(180.0))
            .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
            .backdrop(Backdrop::of(source.clone()).edge(BackdropEdge::Surrounding))
            .filter_quality(FilterQuality::Bilinear);
        let scene: El<'static> =
            iced::widget::Stack::with_children([at(AT.0, AT.1, published), at(AT.0, AT.1, reader)])
                .into();
        shots.push(window.frame(scene));
    }
    let tiles = match tiling {
        SnapshotTiling::Tiles { side, .. } => Some((side, size.expect("the whole size"))),
        _ => None,
    };
    let texels = snapshot_texels(&window.renderer, &source, tiles);
    snapshot_tiling(SnapshotTiling::Auto);
    (shots, texels)
}

/// Stock iced text, a stock container quad and a canvas mesh recorded
/// at a fractional device scale hold exactly the same publication in one
/// texture and in parts. This is deliberately separate from the luminate
/// shape fixture in `assert_texels`: it proves iced's display-list raster is
/// placed in the snapshot's one logical grid too. The comparison covers all
/// raw owned texels, every overlapping gutter and the final named reader.
#[cfg(feature = "canvas")]
fn assert_stock_primitives_hold_one_snapshot_lattice(renderer: fn() -> Renderer) {
    let (whole_shots, whole) = stock_primitive_snapshot_run(renderer, SnapshotTiling::Whole, None);
    let (tiled_shots, tiled) = stock_primitive_snapshot_run(
        renderer,
        SnapshotTiling::Tiles {
            side: TILE,
            reuse: false,
        },
        Some(whole.0),
    );
    assert_eq!(tiled.0, whole.0, "stock primitive publication size");
    let (count, worst) = differences(&tiled.1, &whole.1);
    assert_eq!(
        count, 0,
        "stock primitive snapshot parts differ in {count} values, by up to {worst}"
    );
    assert_eq!(whole.2, (0, 0), "whole publication has no gutters");
    assert_eq!(tiled.2, (0, 0), "stock primitive tile gutters");
    assert_eq!(tiled_shots.len(), whole_shots.len(), "reader frame count");
    for (frame, (tiled, whole)) in tiled_shots.iter().zip(&whole_shots).enumerate() {
        let (count, worst) = differences(tiled, whole);
        let first = tiled
            .as_chunks::<4>()
            .0
            .iter()
            .zip(whole.as_chunks::<4>().0.iter())
            .position(|(a, b)| a != b)
            .map(|index| {
                let width = (WINDOW.0 * 1.25).round() as usize;
                (index % width, index / width)
            });
        // Exact: tiles and one texture read the same lattice.
        assert_eq!(
            count, 0,
            "stock primitive reader frame {frame} differs in {count} values, by up to {worst}, first at {first:?}"
        );
    }
}

/// How the snapshot is laid out on each frame of a run of
/// [`snapshot_runs`]: one setting throughout, or one until a frame and
/// another from it on (a transition), under a simulated texture limit or
/// none.
#[derive(Debug, Clone, Copy)]
struct Layout {
    before: SnapshotTiling,
    after: SnapshotTiling,
    from: usize,
    limit: Option<u32>,
}

impl Layout {
    const fn steady(tiling: SnapshotTiling) -> Self {
        Self {
            before: tiling,
            after: tiling,
            from: 0,
            limit: None,
        }
    }

    /// The side of the parts the snapshot published on `frame` is in, or
    /// `None` for one texture.
    fn side(&self, frame: usize) -> Option<u32> {
        let tiling = if frame >= self.from {
            self.after
        } else {
            self.before
        };
        match (tiling, self.limit) {
            (SnapshotTiling::Tiles { side, .. }, _) => Some(side),
            // Past the limit, in parts of the largest power of two that
            // fits with its gutter (`snapshot_parts`).
            (_, Some(limit)) => Some((limit - 4).next_power_of_two() / 2),
            _ => None,
        }
    }
}

/// A snapshot's texels put together (`snapshot_texels`): its size, its
/// texels, and its gutters' disagreements.
type Texels = (Size<u32>, Vec<u8>, (usize, u8));

/// The published snapshot's texels on every frame under `layout`, put
/// together (`snapshot_texels`) at the sizes `sizes` gives by frame, with
/// the gutters' disagreements.
fn snapshot_runs(
    renderer: fn() -> Renderer,
    layout: Layout,
    scale: f32,
    sizes: Option<&[Size<u32>]>,
) -> Vec<Texels> {
    iced_texture_cache::testing::simulate_max_texture_size(layout.limit);
    let caches = Caches::new();
    let mut window = Window::new(renderer(), scale);
    let mut frames = Vec::new();
    for frame in 0..FRAMES {
        snapshot_tiling(if frame >= layout.from {
            layout.after
        } else {
            layout.before
        });
        invalidate(&caches, frame);
        let _ = window.frame(scene(&caches, frame, BackdropEdge::Mirror));
        if frame == 0 {
            // No snapshot yet (a reader's first frame reads nothing).
            frames.push((Size::new(0, 0), Vec::new(), (0, 0)));
            continue;
        }
        let tiles = layout
            .side(frame)
            .map(|side| (side, sizes.expect("sizes for tiles")[frame]));
        frames.push(snapshot_texels(&window.renderer, &caches.source, tiles));
    }
    snapshot_tiling(SnapshotTiling::Auto);
    iced_texture_cache::testing::simulate_max_texture_size(None);
    frames
}

/// The snapshot's texels: every partition holds what one texture holds,
/// texel for texel, gutters included — tiles of 128 and of 200, recorded
/// afresh at every boundary and copy-on-write (a tile kept from the version
/// before next to tiles recorded now), the layout switching between one
/// texture and tiles on a frame and back, and the older parts path a
/// snapshot past the texture limit takes (simulated: parts of 256 under a
/// limit of 300, against tiles under the same limit, where the source's
/// own plane is in tiles too) — at scales 1 and 1.25, on every frame.
fn assert_texels(renderer: fn() -> Renderer, sweep: Sweep) {
    let _runs = CompositionRuns::new(true);
    let tiles = |side, reuse| SnapshotTiling::Tiles { side, reuse };
    let mut failures = Vec::new();
    for scale in sweep.pick(&[1.0, 1.25], &[1.25]) {
        let whole = snapshot_runs(renderer, Layout::steady(SnapshotTiling::Whole), scale, None);
        let sizes: Vec<Size<u32>> = whole.iter().map(|(size, _, _)| *size).collect();
        let limited = |tiling| Layout {
            limit: Some(300),
            ..Layout::steady(tiling)
        };
        let parts = snapshot_runs(
            renderer,
            limited(SnapshotTiling::Whole),
            scale,
            Some(&sizes),
        );
        let compared = [
            (Layout::steady(tiles(TILE, false)), &whole, "tiles of 128"),
            (
                Layout::steady(tiles(TILE, true)),
                &whole,
                "copy-on-write 128",
            ),
            (
                Layout::steady(tiles(200, true)),
                &whole,
                "copy-on-write 200",
            ),
            (
                Layout {
                    before: SnapshotTiling::Whole,
                    after: tiles(TILE, true),
                    from: 5,
                    limit: None,
                },
                &whole,
                "one texture, then tiles from frame 5",
            ),
            (
                Layout {
                    before: tiles(200, true),
                    after: SnapshotTiling::Whole,
                    from: 6,
                    limit: None,
                },
                &whole,
                "tiles, then one texture from frame 6",
            ),
            (
                limited(tiles(TILE, true)),
                &parts,
                "past the limit: tiles vs parts of 256",
            ),
            (
                limited(tiles(200, false)),
                &parts,
                "past the limit: tiles of 200 vs parts",
            ),
        ];
        // The pull-request tier: copy-on-write tiles, the switch from one
        // texture to tiles, and tiles against the parts past the limit.
        let compared = compared
            .into_iter()
            .enumerate()
            .filter(|(index, _)| sweep.is_full() || [1, 3, 5].contains(index))
            .map(|(_, compared)| compared);
        for (layout, reference, what) in compared {
            let run = snapshot_runs(renderer, layout, scale, Some(&sizes));
            for frame in 1..FRAMES {
                let (size, texels, gutters) = &run[frame];
                let (want_size, want, want_gutters) = &reference[frame];
                let (count, worst) = differences(texels, want);
                if size != want_size || count > 0 || *gutters != (0, 0) || *want_gutters != (0, 0) {
                    failures.push(format!(
                        "scale {scale}, {what}, frame {frame}: {count} values differ (up to \
                         {worst}); sizes {size:?} vs {want_size:?}; gutters disagreeing {gutters:?} \
                         vs {want_gutters:?}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn every_partition_holds_the_texels_of_one_texture() {
    assert_texels(headless_tiny_skia, Sweep::Pr);
}

/// A source wider than the texture limit is recorded into its group surface
/// and then into its first published snapshot. At 1.25x a tile can cover a
/// sliver of a device pixel whose centre belongs to the neighbouring tile.
fn assert_fractional_source_tile_owner(renderer: fn() -> Renderer) {
    let _runs = CompositionRuns::new(true);
    let capture = |limit, tiles| {
        iced_texture_cache::testing::simulate_max_texture_size(limit);
        let source = TextureCache::new();
        let child = TextureCache::new();
        let mut window = Window::with_size(renderer(), 1.25, Size::new(320., 12.));
        for _ in 0..2 {
            let group = Layer::with_cache(
                source.clone(),
                iced::widget::Stack::with_children([
                    block(310., 8., rgb(60, 90, 120)),
                    member(&child, 230., 2., block(12., 3., rgb(90, 180, 20))),
                ]),
            )
            .opacity(0.5);
            let reader = layer(space().width(310.).height(8.))
                .backdrop_filter(FilterList::new([Filter::Invert(1.)]))
                .backdrop(Backdrop::of(source.clone()));
            window.frame(iced::widget::Stack::with_children([group.into(), reader.into()]).into());
        }
        snapshot_texels(&window.renderer, &source, tiles)
    };
    snapshot_tiling(SnapshotTiling::Whole);
    let whole = capture(None, None);
    let parts = capture(Some(300), Some((256, whole.0)));
    iced_texture_cache::testing::simulate_max_texture_size(None);
    snapshot_tiling(SnapshotTiling::Auto);
    assert_eq!(parts.0, whole.0);
    assert_eq!(differences(&parts.1, &whole.1), (0, 0));
    assert_eq!(parts.2, (0, 0));
}

#[test]
fn fractional_source_tiles_share_the_centre_owner() {
    assert_fractional_source_tile_owner(headless_tiny_skia);
}

/// The smallest strict partition-invariance case: at the fractional scale, one
/// freshly recorded tiling must agree with the one-texture snapshot in its
/// owned texels and in every overlapping gutter on every published frame.
#[test]
fn one_fractional_partition_has_identical_gutters() {
    let _runs = CompositionRuns::new(true);
    let scale = 1.25;
    let whole = snapshot_runs(
        headless_tiny_skia,
        Layout::steady(SnapshotTiling::Whole),
        scale,
        None,
    );
    let sizes: Vec<Size<u32>> = whole.iter().map(|(size, _, _)| *size).collect();
    let tiled = snapshot_runs(
        headless_tiny_skia,
        Layout::steady(SnapshotTiling::Tiles {
            side: TILE,
            reuse: false,
        }),
        scale,
        Some(&sizes),
    );
    for frame in 1..FRAMES {
        let (size, texels, gutters) = &tiled[frame];
        let (want_size, want, want_gutters) = &whole[frame];
        assert_eq!(size, want_size, "frame {frame}: size");
        let (count, worst) = differences(texels, want);
        assert_eq!(
            count, 0,
            "frame {frame}: {count} owned values differ by up to {worst}"
        );
        assert_eq!(*want_gutters, (0, 0), "frame {frame}: whole gutters");
        assert_eq!(*gutters, (0, 0), "frame {frame}: tiled gutters");
    }
}

#[test]
#[cfg(feature = "canvas")]
fn stock_primitives_hold_one_lattice_in_snapshot_parts() {
    assert_stock_primitives_hold_one_snapshot_lattice(headless_tiny_skia);
}

/// What changes at `CHANGE` in a completeness scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Change {
    /// The member at paint index 1 leaves the source's `Stack`: iced
    /// matches widget state by position, so every later member's state is
    /// dropped and made anew.
    RemoveSecond,
    /// The first member leaves: every member's state is made anew.
    RemoveFirst,
    /// Two overlapping members swap their paint order.
    Reorder,
    /// A member moves by its layout (its attachment), not its transform.
    Attachment,
    /// A member's clip (a container around it that clips) shrinks.
    Clip,
    /// A member gains a filter.
    Filter,
}

/// The frame of a completeness scenario that changes the source, and the
/// frames run: the change, the frame right after, and settled frames.
const CHANGE: usize = 3;
const COMPLETE_FRAMES: usize = 7;

/// The source of a completeness scenario on `frame`: a page and seven
/// members, with `change` from `CHANGE` on. Also the member caches it holds
/// as members, in paint order.
fn complete_source(caches: &Caches, change: Change, frame: usize) -> (El<'static>, Vec<usize>) {
    let after = frame >= CHANGE;
    let colours = [
        rgb(200, 0, 0),
        rgb(0, 160, 0),
        rgb(0, 0, 200),
        rgb(150, 0, 150),
        rgb(0, 120, 120),
        rgb(250, 120, 0),
        rgb(90, 90, 0),
    ];
    // Where each member lies: 2 and 3 overlap.
    let spots = [
        (20.0, 30.0),
        (240.0, 180.0),
        (120.0, 120.0),
        (140.0, 135.0),
        (40.0, 230.0),
        (300.0, 40.0),
        (330.0, 220.0),
    ];
    let mut order: Vec<usize> = (0..7).collect();
    match change {
        Change::RemoveSecond if after => order.retain(|&index| index != 1),
        Change::RemoveFirst if after => order.retain(|&index| index != 0),
        Change::Reorder if after => order.swap(2, 3),
        _ => {}
    }
    let m = &caches.members;
    let mut children: Vec<El<'static>> = vec![block(SOURCE.0, SOURCE.1, rgb(240, 230, 200))];
    for &index in &order {
        let (x, y) = spots[index];
        let content = block(40.0, 40.0, colours[index]);
        let child = match index {
            4 if change == Change::Attachment => {
                let shift = if after { 37.0 } else { 0.0 };
                at(
                    x + shift,
                    y,
                    Layer::with_cache(m[4].clone(), content)
                        .filter_quality(FilterQuality::Bilinear),
                )
            }
            5 if change == Change::Clip => {
                let side = if after { 17.0 } else { 40.0 };
                at(
                    x,
                    y,
                    container(
                        Layer::with_cache(m[5].clone(), content)
                            .filter_quality(FilterQuality::Bilinear),
                    )
                    .width(side)
                    .height(side)
                    .clip(true),
                )
            }
            6 if change == Change::Filter && after => Layer::with_cache(m[6].clone(), content)
                .filter(FilterList::new([Filter::Blur(Length::px(3.0))]))
                .transform(TransformList::new().translate(x, y))
                .transform_origin(TransformOrigin::TOP_LEFT)
                .filter_quality(FilterQuality::Bilinear)
                .into(),
            _ => member(&m[index], x, y, content),
        };
        children.push(child);
    }
    let source = Layer::with_cache(
        caches.source.clone(),
        iced::widget::Stack::with_children(children),
    )
    .opacity(FAINT)
    .filter_quality(FilterQuality::Bilinear)
    .into();
    (source, order)
}

fn complete_scene(
    caches: &Caches,
    change: Change,
    frame: usize,
    edge: BackdropEdge,
) -> El<'static> {
    let mut layers = vec![complete_source(caches, change, frame).0];
    layers.extend(readers(caches, edge));
    iced::widget::Stack::with_children(layers.into_iter().map(|layer| at(AT.0, AT.1, layer))).into()
}

/// Every boundary takes the source as the frame before completed it,
/// its members included, whatever the frame's update changed. For each
/// change, on the frame of the change, the frame right after and settled
/// frames: the published snapshot's members are the frame before's
/// (`testing::snapshot_members`), and the readers' picture equals a fresh
/// window's (new caches, new renderer) that drew the frame before and
/// then the frame before again — an independent reference that shares no
/// retained state, no snapshot history and no member list with the run,
/// and whose last frame changes nothing. The fresh window draws the frame
/// before that first too (from frame 2): whether a layer
/// is at rest or moving in a frame depends on the frame before it, and a
/// moving layer is drawn unsnapped (measured: a member moved by its
/// layout at scale 1.25 is read 936 values off, up to 30, against a fresh
/// window that drew the moved scene as its first, at-rest frame). One
/// texture and copy-on-write tiles, both edges, scales 1 and 1.25.
fn assert_complete(renderer: fn() -> Renderer, sweep: Sweep) {
    let mut failures = Vec::new();
    let changes = [
        Change::RemoveSecond,
        Change::RemoveFirst,
        Change::Reorder,
        Change::Attachment,
        Change::Clip,
        Change::Filter,
    ];
    let tilings = [
        ("one texture", SnapshotTiling::Whole),
        (
            "tiles",
            SnapshotTiling::Tiles {
                side: TILE,
                reuse: true,
            },
        ),
    ];
    // The pull-request tier: three changes, in copy-on-write tiles read
    // with the surrounding edge at 1.25.
    for change in sweep.pick(&changes, &[Change::Reorder, Change::Clip, Change::Filter]) {
        for (tiling_name, tiling) in sweep.pick(&tilings, &tilings[1..]) {
            for edge in sweep.pick(
                &[BackdropEdge::Mirror, BackdropEdge::Surrounding],
                &[BackdropEdge::Surrounding],
            ) {
                for scale in sweep.pick(&[1.0, 1.25], &[1.25]) {
                    let case = format!("{change:?}, {tiling_name}, {edge:?}, scale {scale}");
                    snapshot_tiling(tiling);
                    let caches = Caches::new();
                    let mut window = Window::new(renderer(), scale);
                    let mut shots = Vec::new();
                    let mut members = Vec::new();
                    for frame in 0..COMPLETE_FRAMES {
                        shots.push(window.frame(complete_scene(&caches, change, frame, edge)));
                        members.push(iced_texture_cache::testing::snapshot_members(
                            &window.renderer,
                            &caches.source,
                        ));
                    }
                    for frame in 1..COMPLETE_FRAMES {
                        // Membership: the frame before's members.
                        let (_, order) = complete_source(&caches, change, frame - 1);
                        let want: Vec<_> = order
                            .iter()
                            .map(|&index| caches.members[index].id())
                            .collect();
                        if members[frame].as_ref() != Some(&want) {
                            let got = members[frame].as_ref().map(|ids| {
                                ids.iter()
                                    .map(|id| {
                                        caches
                                            .members
                                            .iter()
                                            .position(|cache| cache.id() == *id)
                                            .map_or_else(|| "?".to_owned(), |at| format!("m{at}"))
                                    })
                                    .collect::<Vec<_>>()
                            });
                            failures.push(format!(
                                "{case}, frame {frame}: snapshot members {got:?}, want the \
                                 frame before's {order:?}"
                            ));
                        }
                        // Output: a fresh window drawing the frame before
                        // (after the one before that, which decides whether
                        // a layer was at rest or moving in it), then the
                        // frame before again, which reads it. Not this
                        // frame's scene: its change would reach the fresh
                        // window's boundary as it reaches the run's.
                        let fresh_caches = Caches::new();
                        let mut fresh = Window::new(renderer(), scale);
                        let mut want = Vec::new();
                        let drawn = (frame.saturating_sub(2)..frame).chain([frame - 1]);
                        for drawn in drawn {
                            want = fresh.frame(complete_scene(&fresh_caches, change, drawn, edge));
                        }
                        let (count, worst) = differences(&shots[frame], &want);
                        if count > 0 {
                            failures.push(format!(
                                "{case}, frame {frame}: {count} values differ from a fresh \
                                 window's read of the frame before (up to {worst})"
                            ));
                        }
                    }
                    snapshot_tiling(SnapshotTiling::Auto);
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn every_boundary_takes_the_source_as_the_frame_before_left_it() {
    assert_complete(headless_tiny_skia, Sweep::Pr);
}

fn policy_scene(
    page: &TextureCache,
    caches: &[TextureCache],
    side: f32,
    frame: usize,
    changing: usize,
) -> El<'static> {
    policy_scene_at(page, caches, side, frame, changing, 0.0)
}

fn policy_scene_at(
    page: &TextureCache,
    caches: &[TextureCache],
    side: f32,
    frame: usize,
    changing: usize,
    source_x: f32,
) -> El<'static> {
    let ratio = side / 2048.0;
    let mut members: Vec<El<'static>> = vec![block(side, side, rgb(230, 230, 230))];
    for (index, cache) in caches.iter().enumerate() {
        let (column, row) = ((index % 8) as f32, (index / 8) as f32);
        let moved = if index < changing { 7.0 } else { 0.0 } * ratio * (frame % 3) as f32;
        let (x, y) = (
            (column * 250.0 + 20.0) * ratio + moved,
            (row * 250.0 + 20.0) * ratio,
        );
        members.push(member(
            cache,
            x,
            y,
            block(60.0 * ratio, 60.0 * ratio, rgb(40, 40, 160)),
        ));
    }
    let source = Layer::with_cache(page.clone(), iced::widget::Stack::with_children(members))
        .opacity(FAINT)
        .filter_quality(FilterQuality::Bilinear)
        .translate(Vector::new(source_x, 0.0));
    let reader = layer(space().width(200.0).height(200.0))
        .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
        .backdrop(Backdrop::of(page.clone()))
        .filter_quality(FilterQuality::Bilinear);
    let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
    let content: El<'static> =
        iced::widget::Stack::with_children([at(0.0, 0.0, source), at(10.0, 10.0, reader)]).into();
    scrollable(content)
        .direction(scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        })
        .into()
}

/// The measurement: the time boundaries take with a large source —
/// 2 048 × 2 048 logical, 64 members — for one texture and for tiles of
/// several sides, copy-on-write or a full copy, as one member, a quarter
/// of them, or all of them change each frame. Prints a table; asserts only
/// that copy-on-write shared tiles. Run with `--ignored --nocapture`, in a
/// release-like build for meaningful numbers.
fn measure(renderer: fn() -> Renderer, label: &str) {
    const FRAMES: usize = 12;
    let median = |mut values: Vec<Duration>| {
        values.sort_unstable();
        values[values.len() / 2]
    };
    let side = 2048.0_f32;
    let caches: Vec<TextureCache> = (0..64).map(|_| TextureCache::new()).collect();
    let page = TextureCache::new();
    let tiles = |side, reuse| SnapshotTiling::Tiles { side, reuse };
    let tilings = [
        ("one texture", SnapshotTiling::Whole),
        ("tiles 256 full", tiles(256, false)),
        ("tiles 256 cow", tiles(256, true)),
        ("tiles 512 full", tiles(512, false)),
        ("tiles 512 cow", tiles(512, true)),
        ("tiles 1024 full", tiles(1024, false)),
        ("tiles 1024 cow", tiles(1024, true)),
    ];
    for changing in [1, 16, 64] {
        for &(name, tiling) in &tilings {
            snapshot_tiling(tiling);
            let mut window = Window::new(renderer(), 1.0);
            let started = Instant::now();
            let mut frames = Vec::new();
            let mut boundaries = Vec::new();
            for frame in 0..FRAMES {
                let before = iced_texture_cache::testing::snapshot_stats(&window.renderer);
                let frame_started = Instant::now();
                let _ = window.frame(policy_scene(&page, &caches, side, frame, changing));
                frames.push(frame_started.elapsed());
                let after = iced_texture_cache::testing::snapshot_stats(&window.renderer);
                boundaries.push(after.boundary_time.saturating_sub(before.boundary_time));
            }
            let wall = started.elapsed();
            let stats = iced_texture_cache::testing::snapshot_stats(&window.renderer);
            let per = stats.boundary_time / u32::try_from(stats.boundaries.max(1)).unwrap_or(1);
            let steady_frame = median(frames[2..].to_vec());
            let steady_boundary = median(boundaries[2..].to_vec());
            println!(
                "MEASURE {label} {side:.0}px: {changing:2} of 64 members change; {name:16}: \
                 first-use {:?}, first read {:?}, steady frame {steady_frame:?}, steady boundary \
                 {steady_boundary:?}; {per:>10.2?} average boundary ({} boundaries), {} recorded, \
                 {} kept; {FRAMES} frames {wall:.2?}",
                frames[0], frames[1], stats.boundaries, stats.recorded, stats.reused
            );
            snapshot_tiling(SnapshotTiling::Auto);
        }
    }
    // Switching destroys storage sharing once, so time both directions
    // explicitly instead of hiding that cost in steady averages. Three
    // whole frames establish an adopted publication; two tiled frames
    // distinguish conversion from steady COW; the final whole frame is
    // the reverse conversion. The source change remains sparse.
    let mut window = Window::new(renderer(), 1.0);
    for frame in 0..3 {
        snapshot_tiling(SnapshotTiling::Whole);
        let _ = window.frame(policy_scene(&page, &caches, side, frame, 1));
    }
    let timed = |window: &mut Window, tiling, frame| {
        snapshot_tiling(tiling);
        let before = iced_texture_cache::testing::snapshot_stats(&window.renderer);
        let started = Instant::now();
        let _ = window.frame(policy_scene(&page, &caches, side, frame, 1));
        let wall = started.elapsed();
        let after = iced_texture_cache::testing::snapshot_stats(&window.renderer);
        (
            wall,
            after.boundary_time.saturating_sub(before.boundary_time),
        )
    };
    let to_tiles = timed(&mut window, tiles(512, true), 3);
    let tiled_steady = timed(&mut window, tiles(512, true), 4);
    let to_whole = timed(&mut window, SnapshotTiling::Whole, 5);
    println!(
        "MEASURE {label} {side:.0}px: switch whole→512-COW wall {:?}/boundary {:?}; tiled \
         steady wall {:?}/boundary {:?}; 512-COW→whole wall {:?}/boundary {:?}",
        to_tiles.0, to_tiles.1, tiled_steady.0, tiled_steady.1, to_whole.0, to_whole.1,
    );
    snapshot_tiling(SnapshotTiling::Auto);
}

/// The cost of a snapshot read's kernel: six `Mirror` readers over
/// the whole window (each its own backdrop, read in its grid) of a source
/// that changes every frame, so every frame takes the snapshot and reads
/// it six times, at 1.25 (half a texel off the device's: every kernel's
/// full footprint), for each quality, against the source alone. Wall
/// clock per frame, readback included. Prints a table; asserts nothing.
fn measure_read_kernels(renderer: fn() -> Renderer, label: &str) {
    const FRAMES: usize = 24;
    let page = TextureCache::new();
    let scene = |frame: usize, quality: Option<FilterQuality>| -> El<'static> {
        let shade = (frame % 2) as u8;
        let source = Layer::with_cache(
            page.clone(),
            iced::widget::Stack::with_children([
                block(SOURCE.0, SOURCE.1, rgb(240, 230, 200 + shade)),
                at(37.0, 41.0, block(201.0, 97.0, rgb(20, 90, 160))),
            ]),
        )
        .opacity(FAINT)
        .filter_quality(FilterQuality::Bilinear);
        let mut layers = vec![at(AT.0, AT.1, source)];
        if let Some(quality) = quality {
            for index in 0..6 {
                let reader = layer(space().width(WINDOW.0 - AT.0).height(WINDOW.1 - AT.1))
                    .backdrop_filter(FilterList::new([Filter::Invert(0.5 + 0.05 * index as f32)]))
                    .backdrop(Backdrop::of(page.clone()))
                    .filter_quality(quality);
                layers.push(at(AT.0, AT.1, reader));
            }
        }
        iced::widget::Stack::with_children(layers).into()
    };
    snapshot_tiling(SnapshotTiling::Whole);
    for quality in [
        None,
        Some(FilterQuality::Bilinear),
        Some(FilterQuality::CatmullRom),
    ] {
        let mut window = Window::new(renderer(), 1.25);
        // Warm: the pipelines, the first (empty) read.
        for frame in 0..4 {
            page.invalidate();
            let _ = window.frame(scene(frame, quality));
        }
        let started = Instant::now();
        for frame in 0..FRAMES {
            page.invalidate();
            let _ = window.frame(scene(frame, quality));
        }
        let per = started.elapsed() / u32::try_from(FRAMES).unwrap_or(1);
        println!("MEASURE {label}: readers {quality:?}: {per:>10.2?} per frame");
    }
    snapshot_tiling(SnapshotTiling::Auto);
}

/// The selected layout preserves output bytes, coherent held texels,
/// and Vc/Vp/source-frame progression against an independent Whole run.
fn assert_adaptive_storage_layout(
    renderer: fn() -> Renderer,
    side: u32,
    tiles_after_confirmation: usize,
    layout: impl Fn(usize) -> SnapshotTiling,
) {
    const FRAMES: usize = 6;
    let run = |layout: &dyn Fn(usize) -> SnapshotTiling| {
        let caches: Vec<TextureCache> = (0..64).map(|_| TextureCache::new()).collect();
        let page = TextureCache::new();
        let mut window = Window::new(renderer(), 1.0);
        let mut shots = Vec::new();
        let mut parts = Vec::new();
        let mut versions = Vec::new();
        let mut texels = Vec::new();
        for frame in 0..FRAMES {
            snapshot_tiling(layout(frame));
            shots.push(window.frame(policy_scene(&page, &caches, side as f32, frame, 1)));
            let count = iced_texture_cache::testing::hold_snapshot(&window.renderer, &page).len();
            parts.push(count);
            texels.push((count != 0).then(|| {
                snapshot_texels(
                    &window.renderer,
                    &page,
                    (count > 1).then_some((512, Size::new(side + 4, side + 4))),
                )
            }));
            versions.push(
                iced_texture_cache::testing::snapshot_version(&window.renderer, &page).map(
                    |(_, content, placement, source_frame)| (content, placement, source_frame),
                ),
            );
        }
        (shots, parts, versions, texels)
    };

    let (automatic, parts, versions, texels) = run(&layout);
    let (whole, whole_parts, whole_versions, whole_texels) = run(&|_| SnapshotTiling::Whole);
    snapshot_tiling(SnapshotTiling::Auto);

    assert_eq!(
        parts,
        [
            0,
            1,
            1,
            1,
            tiles_after_confirmation,
            tiles_after_confirmation
        ]
    );
    assert_eq!(whole_parts, [0, 1, 1, 1, 1, 1]);
    assert_eq!(versions, whole_versions);
    for (frame, (automatic, whole)) in texels.iter().zip(&whole_texels).enumerate() {
        match (automatic, whole) {
            (None, None) => {}
            (Some((a_size, a, gutters)), Some((w_size, w, _))) => {
                assert_eq!(a_size, w_size, "snapshot size at frame {frame}");
                assert_eq!(a.len(), w.len(), "snapshot byte count at frame {frame}");
                assert_eq!(*gutters, (0, 0), "snapshot gutters at frame {frame}");
                let (count, worst) = differences(a, w);
                assert_eq!(
                    (count, worst),
                    (0, 0),
                    "adaptive storage changed snapshot texels at frame {frame}"
                );
            }
            _ => panic!("snapshot availability changed at frame {frame}"),
        }
    }
    let output_differences: Vec<_> = automatic
        .iter()
        .zip(&whole)
        .map(|(automatic, whole)| differences(automatic, whole))
        .collect();
    assert_eq!(
        output_differences,
        vec![(0, 0); FRAMES],
        "adaptive storage changed output bytes"
    );
}

#[test]
fn adaptive_storage_software_switch_is_exact_and_confirmed() {
    assert_adaptive_storage_layout(headless_tiny_skia, 1024, 1, |_| SnapshotTiling::Auto);
    assert_adaptive_storage_layout(headless_tiny_skia, 1024, 9, |frame| {
        if frame < 4 {
            SnapshotTiling::Whole
        } else {
            SnapshotTiling::Tiles {
                side: 512,
                reuse: true,
            }
        }
    });
}

/// A settled sparse source moves four times before the dense sequence.
/// Both the automatic and explicit layouts use these same authored draws.
fn assert_policy_placement(
    renderer: fn() -> Renderer,
    side: u32,
    tiled_parts: usize,
    layout: impl Fn(usize) -> SnapshotTiling,
) {
    let mut sequence = Vec::new();
    // The first complete publication plus three agreeing sparse changes.
    sequence.extend((0..5).map(|frame| (frame, 1, 0.0)));
    // Let the just-drawn sparse content reach the next boundary, then
    // move the same pixels four times. Each move is drawn once and
    // adopted at the following boundary, so repeat each pose.
    sequence.push((4, 1, 0.0));
    for x in 1..=4 {
        sequence.extend([(4, 1, x as f32); 2]);
    }
    // Eight retained dense publications repay Whole at the measured 3K
    // software anchor. The first call draws content for the next boundary.
    // The last proves the decision is settled.
    sequence.extend((5..=13).map(|frame| (frame, 64, 4.0)));

    let run = |layout: &dyn Fn(usize) -> SnapshotTiling| {
        let caches: Vec<TextureCache> = (0..64).map(|_| TextureCache::new()).collect();
        let page = TextureCache::new();
        let mut window = Window::new(renderer(), 1.0);
        let mut shots = Vec::new();
        let mut parts = Vec::new();
        let mut versions = Vec::new();
        let mut texels = Vec::new();
        for (index, &(frame, changing, source_x)) in sequence.iter().enumerate() {
            snapshot_tiling(layout(index));
            shots.push(window.frame(policy_scene_at(
                &page,
                &caches,
                side as f32,
                frame,
                changing,
                source_x,
            )));
            let count = iced_texture_cache::testing::hold_snapshot(&window.renderer, &page).len();
            parts.push(count);
            // Keep every raw publication of the GPU placement fixture.
            // The large software fixture checks both sides of both switches.
            if count != 0 && (side == 1024 || [3, 4, 20, 21].contains(&index)) {
                texels.push((
                    index,
                    snapshot_texels(
                        &window.renderer,
                        &page,
                        (count > 1).then_some((512, Size::new(side + 4, side + 4))),
                    ),
                ));
            }
            versions.push(
                iced_texture_cache::testing::snapshot_version(&window.renderer, &page).map(
                    |(_, content, placement, source_frame)| (content, placement, source_frame),
                ),
            );
        }
        (shots, parts, versions, texels)
    };

    let (actual, parts, versions, texels) = run(&layout);
    let (whole, whole_parts, whole_versions, whole_texels) = run(&|_| SnapshotTiling::Whole);
    snapshot_tiling(SnapshotTiling::Auto);

    assert!(
        actual == whole,
        "policy placement or layout changed output bytes"
    );
    assert_eq!(versions, whole_versions, "a transition changed Vc/Vp");
    assert_eq!(whole_parts[0], 0);
    assert!(whole_parts[1..].iter().all(|parts| *parts == 1));
    assert_eq!(&parts[..5], &[0, 1, 1, 1, tiled_parts]);
    assert!(
        parts[5..14].iter().all(|parts| *parts == tiled_parts),
        "placement changed or advanced the layout policy: {parts:?}"
    );

    let placement = [5, 7, 9, 11, 13].map(|at| versions[at].expect("published"));
    let content = placement[0].0;
    assert!(placement.iter().all(|version| version.0 == content));
    for pair in placement.windows(2) {
        assert_eq!(pair[1].1, pair[0].1 + 1, "a source move advances Vp once");
    }
    assert!(
        parts[14..21].iter().all(|parts| *parts == tiled_parts),
        "dense evidence changed layout before residence: {parts:?}; versions {versions:?}"
    );
    assert!(
        parts[21..].iter().all(|parts| *parts == 1),
        "dense evidence did not retain or reverse to Whole: {parts:?}"
    );
    assert_eq!(texels.len(), whole_texels.len());
    for ((index, (size, actual, gutters)), (reference_index, (reference_size, reference, _))) in
        texels.iter().zip(&whole_texels)
    {
        assert_eq!(index, reference_index);
        assert_eq!(size, reference_size, "snapshot size at frame {index}");
        assert_eq!(*gutters, (0, 0), "snapshot gutters at frame {index}");
        assert!(actual == reference, "snapshot bytes at frame {index}");
    }
}

/// The full grids of the sweeps above, on both backends: the nightly tier.
mod nightly {
    use super::*;

    #[test]
    #[ignore = "nightly: the full grid"]
    fn copy_on_write_equals_a_full_copy() {
        assert_equivalence(headless_tiny_skia, Sweep::Nightly);
    }

    #[test]
    #[ignore = "nightly: the full grid"]
    fn every_partition_holds_the_texels_of_one_texture() {
        assert_texels(headless_tiny_skia, Sweep::Nightly);
    }

    #[test]
    #[ignore = "nightly: the full grid"]
    fn every_boundary_takes_the_source_as_the_frame_before_left_it() {
        assert_complete(headless_tiny_skia, Sweep::Nightly);
    }

    #[test]
    #[ignore = "nightly: a measurement (run with --nocapture)"]
    fn measure_snapshot_tiles() {
        measure(headless_tiny_skia, "cpu");
    }

    #[test]
    #[ignore = "nightly: a measurement (run with --nocapture)"]
    fn measure_snapshot_read_kernels() {
        measure_read_kernels(headless_tiny_skia, "cpu");
    }

    #[test]
    #[ignore = "nightly: the explicit storage transitions, release-sized"]
    fn adaptive_storage_reverses_and_ignores_software_placement_only_boundaries() {
        // Only the explicit transitions: `Auto` no longer adapts to the change
        // evidence (the evidence-driven layout policy was retired for a size
        // rule, `snapshot_layout`), and a 3 076-texel snapshot is past
        // `SNAPSHOT_WHOLE_MAX_SIDE`, so `Auto` takes it in the tiles the readers
        // demand (one here), which is no whole-texture publication to compare
        // texel for texel. Whole and tiles still must agree exactly across both
        // switches and the placement-only boundaries.
        assert_policy_placement(headless_tiny_skia, 3072, 49, |frame| {
            if (4..21).contains(&frame) {
                SnapshotTiling::Tiles {
                    side: 512,
                    reuse: true,
                }
            } else {
                SnapshotTiling::Whole
            }
        });
    }

    #[cfg(feature = "wgpu")]
    mod gpu {
        fn headless_wgpu() -> Renderer {
            luminate_testkit::gpu::wgpu(luminate_testkit::gpu::DEFAULT_MIB)
        }
        use super::super::*;

        #[test]
        #[ignore = "nightly: the full grid; needs a GPU adapter"]
        fn copy_on_write_equals_a_full_copy() {
            assert_equivalence(headless_wgpu, Sweep::Nightly);
        }

        #[test]
        #[ignore = "nightly: the full grid; needs a GPU adapter"]
        fn every_partition_holds_the_texels_of_one_texture() {
            assert_texels(headless_wgpu, Sweep::Nightly);
        }

        #[test]
        #[ignore = "nightly: the full grid; needs a GPU adapter"]
        fn every_boundary_takes_the_source_as_the_frame_before_left_it() {
            assert_complete(headless_wgpu, Sweep::Nightly);
        }

        #[test]
        #[ignore = "nightly: a measurement; needs a GPU adapter"]
        fn measure_snapshot_tiles() {
            measure(|| luminate_testkit::gpu::wgpu(600), "gpu");
        }

        #[test]
        #[ignore = "nightly: a measurement; needs a GPU adapter"]
        fn measure_snapshot_read_kernels() {
            measure_read_kernels(headless_wgpu, "gpu");
        }
    }
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    const GPU_MIB: &[(&str, u64)] = &[];

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_for(GPU_MIB, 160)
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn adaptive_storage_switch_is_exact_and_confirmed() {
        assert_adaptive_storage_layout(headless_wgpu, 2048, 1, |_| SnapshotTiling::Auto);
        assert_adaptive_storage_layout(headless_wgpu, 2048, 25, |frame| {
            if frame < 4 {
                SnapshotTiling::Whole
            } else {
                SnapshotTiling::Tiles {
                    side: 512,
                    reuse: true,
                }
            }
        });
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn adaptive_storage_reverses_and_ignores_placement_only_boundaries() {
        assert_policy_placement(headless_wgpu, 1024, 1, |_| SnapshotTiling::Auto);
        assert_policy_placement(headless_wgpu, 1024, 9, |frame| {
            if (4..21).contains(&frame) {
                SnapshotTiling::Tiles {
                    side: 512,
                    reuse: true,
                }
            } else {
                SnapshotTiling::Whole
            }
        });
    }

    /// The public grouped-glass planner must keep a logical C/G larger
    /// than the simulated texture limit as bounded windows on wgpu. This is
    /// distinct from the lower-level explicit-part adapter oracle: the node
    /// planner chooses the parts here. Normal shader decisions and forced
    /// exact CPU correction must both equal the uncapped whole operation.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn oversized_post_filter_public_planner_is_exact() {
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                iced_texture_cache::testing::force_surface_tiles(None);
                iced_texture_cache::testing::simulate_max_texture_size(None);
            }
        }
        let _restore = Restore;
        let _runs = CompositionRuns::new(true);
        let scene = || {
            let own: El<'static> = iced::widget::Row::with_children([
                block(1023.0, 1.0, Color::TRANSPARENT),
                block(1.0, 1.0, Color::from_rgb8(255, 0, 0)),
                block(75.0, 1.0, Color::TRANSPARENT),
                block(1.0, 1.0, Color::from_rgb8(255, 0, 0)),
            ])
            .into();
            iced::widget::Stack::with_children([
                block(1132.0, 1.0, Color::from_rgb8(0, 0, 255)),
                layer(own)
                    .opacity(0.5)
                    .filter(FilterList::new([Filter::DropShadow(
                        DropShadow::new(Vector::new(32.0, 0.0), Color::from_rgb8(0, 255, 0))
                            .with_blur(Length::px(0.0)),
                    )]))
                    .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
                    .backdrop(Backdrop::root())
                    .into(),
            ])
            .into()
        };
        let size = Size::new(1131.0, 1.0);
        let mut whole = Window::with_size(headless_wgpu(), 1.0, size);
        let expected = whole.frame(scene());

        iced_texture_cache::testing::force_surface_tiles(Some(1024));
        iced_texture_cache::testing::simulate_max_texture_size(Some(1120));
        let mut bounded = Window::with_size(headless_wgpu(), 1.0, size);
        let mut actual = Vec::new();
        for _ in 0..8 {
            actual = bounded.frame(scene());
        }
        assert_eq!(actual, expected, "bounded oversized post-filter");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn sparse_snapshot_keeps_earlier_siblings_read_by_a_later_root_blur() {
        assert_root_dependency(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn copy_on_write_equals_a_full_copy() {
        assert_equivalence(headless_wgpu, Sweep::Pr);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn fractional_source_tiles_share_the_centre_owner() {
        assert_fractional_source_tile_owner(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_partition_holds_the_texels_of_one_texture() {
        assert_texels(headless_wgpu, Sweep::Pr);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    #[cfg(feature = "canvas")]
    fn stock_primitives_hold_one_lattice_in_snapshot_parts() {
        assert_stock_primitives_hold_one_snapshot_lattice(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_held_version_keeps_its_texels() {
        assert_held_version(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_held_publication_builds_its_old_mip_after_later_boundaries() {
        super::assert_a_held_publication_builds_its_old_mip_after_later_boundaries(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn every_boundary_takes_the_source_as_the_frame_before_left_it() {
        assert_complete(headless_wgpu, Sweep::Pr);
    }

    /// A window that drew the frame before a removal (member states
    /// made anew, textures recorded again) and one that drew only the frame
    /// after hold the same pixels once settled: screenshot, snapshot, the
    /// source's texture and every member's. Before the fix, every edge of
    /// a re-recorded texture differed at 1.25 (up to 128): `Shape` draws its
    /// first draw soft-edged and later ones snapped.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_window_with_history_equals_a_fresh_one() {
        snapshot_tiling(SnapshotTiling::Whole);
        let edge = BackdropEdge::Mirror;
        let change = Change::RemoveSecond;
        let mut windows = Vec::new();
        for first in [2, 3] {
            let caches = Caches::new();
            let mut window = Window::new(headless_wgpu(), 1.25);
            let mut shot = Vec::new();
            for drawn in [first, 3, 3] {
                shot = window.frame(complete_scene(&caches, change, drawn, edge));
            }
            windows.push((caches, window, shot));
        }
        let mut failures = Vec::new();
        let mut compare = |name: &str,
                           a: Option<(Size<u32>, Vec<u8>)>,
                           b: Option<(Size<u32>, Vec<u8>)>| match (a, b) {
            (Some((sa, a)), Some((sb, b))) => {
                let (count, worst) = differences(&a, &b);
                if sa != sb || count > 0 {
                    failures.push(format!(
                        "{name}: sizes {sa:?} {sb:?}; {count} values differ, up to {worst}"
                    ));
                }
            }
            (None, None) => {}
            (a, b) => failures.push(format!("{name}: present {} {}", a.is_some(), b.is_some())),
        };
        let (c0, w0, s0) = &windows[0];
        let (c1, w1, s1) = &windows[1];
        let none = Size::new(0, 0);
        compare(
            "screenshot",
            Some((none, s0.clone())),
            Some((none, s1.clone())),
        );
        let bytes =
            |window: &Window, id| iced_texture_cache::testing::texture_bytes(&window.renderer, id);
        let h0 = iced_texture_cache::testing::hold_snapshot(&w0.renderer, &c0.source);
        let h1 = iced_texture_cache::testing::hold_snapshot(&w1.renderer, &c1.source);
        compare(
            "snapshot",
            h0.first().and_then(|t| bytes(w0, t.id())),
            h1.first().and_then(|t| bytes(w1, t.id())),
        );
        compare(
            "source own",
            bytes(w0, c0.source.id()),
            bytes(w1, c1.source.id()),
        );
        // m1 is removed: only the window that drew it holds its texture.
        for index in (0..7).filter(|&index| index != 1) {
            compare(
                &format!("member m{index}"),
                bytes(w0, c0.members[index].id()),
                bytes(w1, c1.members[index].id()),
            );
        }
        snapshot_tiling(SnapshotTiling::Auto);
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn minifying_sparse_snapshot_stays_bounded_and_matches_full_reference() {
        super::assert_minifying_sparse_snapshot_bounded(headless_wgpu, true);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn high_ratio_minifying_reader_stays_under_4mib_and_matches_reference() {
        super::assert_high_ratio_minifying_reader_bounded(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn source_clip_minification_and_fractional_phase_never_bleed_exterior_colors() {
        super::assert_source_clip_isolates_exterior(headless_wgpu);
    }
}

fn snapshot_read_cases() -> impl Iterator<Item = (FilterQuality, BackdropEdge, f32)> {
    [
        FilterQuality::Bilinear,
        FilterQuality::CatmullRom,
        FilterQuality::Snap,
    ]
    .into_iter()
    .flat_map(|quality| {
        [BackdropEdge::Mirror, BackdropEdge::Surrounding]
            .into_iter()
            .flat_map(move |edge| [1.0, 1.25, 2.0].map(|scale| (quality, edge, scale)))
    })
}

fn unbounded(content: impl Into<El<'static>>) -> El<'static> {
    let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
    scrollable(content.into())
        .direction(scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        })
        .into()
}

fn pixel_at(rgba: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let at = (y * width + x) * 4;
    [rgba[at], rgba[at + 1], rgba[at + 2], rgba[at + 3]]
}

struct SnapshotBudgetGuard;

impl SnapshotBudgetGuard {
    fn set(bytes: Option<u64>) -> Self {
        iced_texture_cache::testing::simulate_max_snapshot_bytes(bytes);
        Self
    }
}

impl Drop for SnapshotBudgetGuard {
    fn drop(&mut self) {
        iced_texture_cache::testing::simulate_max_snapshot_bytes(None);
    }
}

fn tall_scrolling_scene(
    source_cache: &TextureCache,
    reader_cache: &TextureCache,
    scroll_y: f32,
    use_frosted: bool,
) -> El<'static> {
    let tall_source: El<'static> = unbounded(
        Layer::with_cache(
            source_cache.clone(),
            iced::widget::Stack::with_children(vec![
                block(64.0, 20_000.0, rgb(30, 30, 30)),
                at(0.0, 0.0, block(64.0, 600.0, rgb(220, 40, 40))),
                at(0.0, 4_000.0, block(64.0, 600.0, rgb(40, 200, 60))),
                at(0.0, 19_500.0, block(64.0, 500.0, rgb(40, 80, 220))),
            ]),
        )
        .opacity(FAINT)
        .transform(TransformList::new().translate(0.0, -scroll_y))
        .transform_origin(TransformOrigin::TOP_LEFT),
    );
    let reader: El<'static> = if use_frosted {
        at(
            10.0,
            10.0,
            iced_texture_cache::frosted(source_cache.clone())
                .radius(0.0)
                .filter(FilterList::new([Filter::Opacity(1.0)]))
                .width(8.0)
                .height(8.0),
        )
    } else {
        at(
            10.0,
            10.0,
            Layer::with_cache(reader_cache.clone(), block(8.0, 8.0, Color::TRANSPARENT))
                .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                .backdrop(Backdrop::of(source_cache.clone()).edge(BackdropEdge::Mirror)),
        )
    };
    iced::widget::Stack::with_children(vec![tall_source, reader]).into()
}

/// Exact Issue #1 reproducer: a 100×80 window with an 8×8 backdrop reader over
/// a 64×20,000 scrolling source must capture and retain only the tiles
/// covering the reader's demanded region (well under 1 MiB, never 40 tiles /
/// 7.9 MiB and never tail tiles at y = 19,968), render the 8×8 reader
/// accurately, and update/drop tiles cleanly as the source scrolls.
#[test]
fn tall_scrolling_source_captures_only_demanded_region_and_updates_on_scroll() {
    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);

    let source_cache = TextureCache::new();
    let reader_cache = TextureCache::new();
    let mut window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));

    for use_frosted in [false, true] {
        // Frame 0 draws the source and registers reader demand; frame 1
        // captures and renders the first band (red).
        let _ = window.frame(tall_scrolling_scene(
            &source_cache,
            &reader_cache,
            0.0,
            use_frosted,
        ));
        let shot_top = window.frame(tall_scrolling_scene(
            &source_cache,
            &reader_cache,
            0.0,
            use_frosted,
        ));

        let parts_top = iced_texture_cache::testing::hold_snapshot(&window.renderer, &source_cache);
        let retained_top = iced_texture_cache::testing::snapshot_retained_bytes(&window.renderer);
        let version_top =
            iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &source_cache)
                .expect("published snapshot at top");
        let extent_top = iced_texture_cache::testing::held_snapshot_extent(&version_top);
        assert!(
            extent_top.height >= 20_000.0,
            "use_frosted={use_frosted}: source must actually be 20,000px tall, got {extent_top:?}"
        );
        let rects_top = iced_texture_cache::testing::held_snapshot_part_rects(&version_top);

        assert!(
            parts_top.len() <= 2,
            "use_frosted={use_frosted}: expected at most 2 tiles, got {}",
            parts_top.len()
        );
        assert!(
            retained_top < 1024 * 1024,
            "use_frosted={use_frosted}: retained {retained_top} bytes (must be < 1 MiB)"
        );
        assert!(
            rects_top.iter().all(|rect| rect.y + rect.height < 19_968.0),
            "use_frosted={use_frosted}: tail tile at y=19,968 must not be retained: {rects_top:?}"
        );
        let px_top = pixel_at(&shot_top, 100, 14, 14);
        assert!(
            px_top[0] > 200 && px_top[1] < 60 && px_top[2] < 60 && px_top[3] > 240,
            "use_frosted={use_frosted}: expected red band at (14,14), got {px_top:?}"
        );

        // Scroll the source down to y = 4,000 (green band). After the next
        // boundary, the newly demanded region is captured and far-away top
        // tiles are evicted.
        let _ = window.frame(tall_scrolling_scene(
            &source_cache,
            &reader_cache,
            4_000.0,
            use_frosted,
        ));
        let shot_mid = window.frame(tall_scrolling_scene(
            &source_cache,
            &reader_cache,
            4_000.0,
            use_frosted,
        ));

        let parts_mid = iced_texture_cache::testing::hold_snapshot(&window.renderer, &source_cache);
        let retained_mid = iced_texture_cache::testing::snapshot_retained_bytes(&window.renderer);
        let version_mid =
            iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &source_cache)
                .expect("published snapshot after scroll");
        let rects_mid = iced_texture_cache::testing::held_snapshot_part_rects(&version_mid);

        assert!(
            parts_mid.len() <= 2,
            "use_frosted={use_frosted}: expected at most 2 tiles after scroll, got {}",
            parts_mid.len()
        );
        assert!(
            retained_mid < 1024 * 1024,
            "use_frosted={use_frosted}: retained {retained_mid} bytes after scroll"
        );
        assert!(
            rects_mid
                .iter()
                .all(|rect| rect.y > 3_000.0 && rect.y + rect.height < 19_968.0),
            "use_frosted={use_frosted}: far-away tiles must be dropped after scroll: {rects_mid:?}"
        );
        let px_mid = pixel_at(&shot_mid, 100, 14, 14);
        assert!(
            px_mid[0] < 60 && px_mid[1] > 180 && px_mid[2] < 80 && px_mid[3] > 240,
            "use_frosted={use_frosted}: expected green band at (14,14) after scroll, got {px_mid:?}"
        );
    }
}

/// Moving a reader over a static tall source captures the newly demanded tile
/// on the next boundary and drops the previously demanded far-away tile.
#[test]
fn moving_reader_over_static_tall_source_updates_and_drops_old_tiles() {
    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);

    let source_cache = TextureCache::new();
    let reader_cache = TextureCache::new();
    let mut window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));

    let make_scene = |source_y: f32| -> El<'static> {
        let tall_source: El<'static> = unbounded(
            Layer::with_cache(
                source_cache.clone(),
                iced::widget::Stack::with_children(vec![
                    block(64.0, 20_000.0, rgb(20, 20, 20)),
                    at(0.0, 0.0, block(64.0, 500.0, rgb(220, 50, 50))),
                    at(0.0, 8_000.0, block(64.0, 500.0, rgb(50, 90, 230))),
                ]),
            )
            .opacity(FAINT),
        );

        // Explicit mapping moves the reader's sampling window in source-local
        // space while the source itself stays completely static.
        let mapping =
            iced_texture_cache::effect::Mapping::with_translation(Vector::new(0.0, -source_y));
        let reader: El<'static> = at(
            10.0,
            10.0,
            Layer::with_cache(reader_cache.clone(), block(8.0, 8.0, Color::TRANSPARENT))
                .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                .backdrop(
                    Backdrop::of(source_cache.clone())
                        .edge(BackdropEdge::Mirror)
                        .mapping(mapping),
                ),
        );

        iced::widget::Stack::with_children(vec![tall_source, reader]).into()
    };

    let _ = window.frame(make_scene(0.0));
    let shot_a = window.frame(make_scene(0.0));
    let px_a = pixel_at(&shot_a, 100, 14, 14);
    assert!(
        px_a[0] > 200 && px_a[1] < 70 && px_a[2] < 70,
        "expected red at y=0, got {px_a:?}"
    );
    let version_a =
        iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &source_cache)
            .expect("snapshot at y=0");
    let rects_a = iced_texture_cache::testing::held_snapshot_part_rects(&version_a);
    assert!(rects_a.len() <= 2);

    // Jump reader's sampled region to y = 8,000 while source stays untouched.
    let _ = window.frame(make_scene(8_000.0));
    let shot_b = window.frame(make_scene(8_000.0));
    let px_b = pixel_at(&shot_b, 100, 14, 14);
    assert!(
        px_b[0] < 70 && px_b[1] < 110 && px_b[2] > 210,
        "expected blue at y=8000, got {px_b:?}"
    );
    let version_b =
        iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &source_cache)
            .expect("snapshot at y=8000");
    let rects_b = iced_texture_cache::testing::held_snapshot_part_rects(&version_b);
    assert!(rects_b.len() <= 2);
    assert!(
        rects_b.iter().all(|rect| rect.y > 7_000.0),
        "old tile near y=0 must be dropped when reader moves to y=8000: {rects_b:?}"
    );
}

/// Even an 800×1,000,000 (>3.2 GiB raw) source behind an 8×8 reader in a
/// 100×80 window captures only the intersecting tiles (< 4 MiB) and renders
/// accurately without exhausting memory.
#[test]
fn million_pixel_tall_source_stays_bounded_and_accurate() {
    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);

    let source_cache = TextureCache::new();
    let reader_cache = TextureCache::new();
    let mut window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));

    let make_scene = || -> El<'static> {
        let giant_source: El<'static> = unbounded(
            Layer::with_cache(
                source_cache.clone(),
                iced::widget::Stack::with_children(vec![
                    block(800.0, 1_000_000.0, rgb(25, 25, 25)),
                    at(0.0, 0.0, block(800.0, 200.0, rgb(240, 220, 30))),
                ]),
            )
            .opacity(FAINT),
        );

        let reader: El<'static> = at(
            10.0,
            10.0,
            Layer::with_cache(reader_cache.clone(), block(8.0, 8.0, Color::TRANSPARENT))
                .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                .backdrop(Backdrop::of(source_cache.clone()).edge(BackdropEdge::Mirror)),
        );

        iced::widget::Stack::with_children(vec![giant_source, reader]).into()
    };

    let _ = window.frame(make_scene());
    let shot = window.frame(make_scene());

    let parts = iced_texture_cache::testing::hold_snapshot(&window.renderer, &source_cache);
    let version =
        iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &source_cache)
            .expect("published snapshot for 800×1,000,000 source");
    let extent = iced_texture_cache::testing::held_snapshot_extent(&version);
    assert!(
        extent.height >= 1_000_000.0 && extent.width >= 800.0,
        "source must actually be 800×1,000,000, got {extent:?}"
    );
    let retained = iced_texture_cache::testing::snapshot_retained_bytes(&window.renderer);
    assert!(parts.len() <= 2, "expected <= 2 tiles, got {}", parts.len());
    assert!(
        retained < 4 * 1024 * 1024,
        "retained {retained} bytes for 800×1,000,000 source"
    );
    let px = pixel_at(&shot, 100, 14, 14);
    assert!(
        px[0] > 220 && px[1] > 200 && px[2] < 60 && px[3] > 240,
        "expected bright yellow from giant source, got {px:?}"
    );
}

/// Aggregate snapshot byte budget prevents unbounded allocation even when an
/// unbounded demand (such as a warped reader) targets a tall source.
#[test]
fn aggregate_snapshot_byte_budget_caps_unbounded_capture() {
    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);
    let budget = 512 * 1024;
    let _budget = SnapshotBudgetGuard::set(Some(budget));

    let source_cache = TextureCache::new();
    let reader_cache = TextureCache::new();
    let mut window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));

    let make_scene = || -> El<'static> {
        let tall_source: El<'static> = unbounded(
            Layer::with_cache(
                source_cache.clone(),
                block(64.0, 20_000.0, rgb(180, 60, 140)),
            )
            .opacity(FAINT),
        );

        // A warped reader issues `DemandRegion::Whole`; the aggregate byte
        // budget must cap retained snapshot storage cleanly without OOMing.
        let reader: El<'static> = at(
            10.0,
            10.0,
            Layer::with_cache(reader_cache.clone(), block(8.0, 8.0, Color::TRANSPARENT))
                .genie(0.25, iced_texture_cache::GenieShape::default())
                .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                .backdrop(Backdrop::of(source_cache.clone()).edge(BackdropEdge::Mirror)),
        );

        iced::widget::Stack::with_children(vec![tall_source, reader]).into()
    };

    let _ = window.frame(make_scene());
    let _ = window.frame(make_scene());
    let retained = iced_texture_cache::testing::snapshot_retained_bytes(&window.renderer);
    let version =
        iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &source_cache)
            .expect("budget-capped snapshot should still retain parts that fit");
    let extent = iced_texture_cache::testing::held_snapshot_extent(&version);
    assert!(
        extent.height >= 20_000.0,
        "source must actually be 20,000px tall, got {extent:?}"
    );
    assert!(
        retained > 0 && retained <= budget,
        "retained {retained} bytes must be non-zero and <= aggregate budget {budget}"
    );
    let parts = iced_texture_cache::testing::hold_snapshot(&window.renderer, &source_cache);
    assert!(
        parts.len() <= 4,
        "expected budget to cap tile count well below 40, got {}",
        parts.len()
    );
}

/// Round 3 Issue #1 reproducer: an `8×8` visible reader over `y = 8,000` in a
/// `20,000px`-tall tiled source initially red must show blue (never
/// transparent!) across 8 subsequent frames after the offscreen patch changes
/// to blue via `invalidate_region`, AND must remain blue when an unrelated
/// onscreen patch at `y = 0` is invalidated via `invalidate_region`, while
/// keeping zero idle offscreen tile recordings once settled.
#[test]
fn updating_offscreen_source_tile_preserves_and_updates_visible_reader() {
    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);

    let source_cache = TextureCache::new();
    let reader_cache = TextureCache::new();
    let mut window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));

    let make_scene = |top_colour: Color, offscreen_colour: Color| -> El<'static> {
        let tall_source: El<'static> = unbounded(
            Layer::with_cache(
                source_cache.clone(),
                iced::widget::Stack::with_children(vec![
                    block(64.0, 20_000.0, rgb(25, 25, 25)),
                    at(0.0, 0.0, block(64.0, 200.0, top_colour)),
                    at(0.0, 8_000.0, block(64.0, 200.0, offscreen_colour)),
                ]),
            )
            .opacity(FAINT),
        );
        let mapping =
            iced_texture_cache::effect::Mapping::with_translation(Vector::new(0.0, -8_000.0));
        let reader: El<'static> = at(
            10.0,
            10.0,
            Layer::with_cache(reader_cache.clone(), block(8.0, 8.0, Color::TRANSPARENT))
                .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                .backdrop(
                    Backdrop::of(source_cache.clone())
                        .edge(BackdropEdge::Mirror)
                        .mapping(mapping),
                ),
        );
        iced::widget::Stack::with_children(vec![tall_source, reader]).into()
    };

    let red = rgb(220, 40, 40);
    let blue = rgb(40, 80, 230);
    let green = rgb(40, 200, 60);

    // Frame 0 captures the initial offscreen red tile; frame 1 publishes it;
    // frames 2..4 settle into idle steady state (evicting the offscreen tile).
    for _ in 0..4 {
        let _ = window.frame(make_scene(green, red));
    }
    let shot_red = window.frame(make_scene(green, red));
    let px_red = pixel_at(&shot_red, 100, 14, 14);
    assert!(
        px_red[0] > 200 && px_red[1] < 60 && px_red[2] < 60 && px_red[3] > 240,
        "expected initial red at y=8000, got {px_red:?}"
    );
    // Idle steady-state fast path: no tile records while clean.
    let tile_records_before = iced_texture_cache::testing::tile_work().1;
    let _ = window.frame(make_scene(green, red));
    assert_eq!(
        iced_texture_cache::testing::tile_work().1,
        tile_records_before,
        "idle steady state must not re-record offscreen tiles"
    );

    // Change the offscreen patch at y = 8,000 from red to blue via
    // `invalidate_region`.
    source_cache.invalidate_region(Rectangle::new(
        iced::Point::new(0.0, 8_000.0),
        Size::new(64.0, 200.0),
    ));
    // First frame records the updated offscreen tile; the next boundary
    // publishes it, and every subsequent frame must show blue (never
    // transparent!).
    let _ = window.frame(make_scene(green, blue));
    for frame_idx in 0..8 {
        let shot = window.frame(make_scene(green, blue));
        let px = pixel_at(&shot, 100, 14, 14);
        assert!(
            px[0] < 60 && px[1] < 110 && px[2] > 200 && px[3] > 240,
            "after offscreen invalidate_region, frame {frame_idx} must stay blue, got {px:?}"
        );
    }

    // Idle steady state must resume after the update settles.
    let tile_records_settled = iced_texture_cache::testing::tile_work().1;
    let _ = window.frame(make_scene(green, blue));
    assert_eq!(
        iced_texture_cache::testing::tile_work().1,
        tile_records_settled,
        "idle steady state must resume after offscreen update settles"
    );

    // Now invalidate an unrelated onscreen patch at y = 0 while the offscreen
    // tile at y = 8,000 is evicted. The visible reader at y = 8,000 must remain
    // blue (never transparent!).
    let yellow = rgb(230, 210, 40);
    source_cache.invalidate_region(Rectangle::new(
        iced::Point::new(0.0, 0.0),
        Size::new(64.0, 200.0),
    ));
    let _ = window.frame(make_scene(yellow, blue));
    for frame_idx in 0..6 {
        let shot = window.frame(make_scene(yellow, blue));
        let px = pixel_at(&shot, 100, 14, 14);
        assert!(
            px[0] < 60 && px[1] < 110 && px[2] > 200 && px[3] > 240,
            "after unrelated onscreen invalidate_region, frame {frame_idx} must stay blue, got {px:?}"
        );
    }
}

/// Round 3 Issue #2 reproducer: when an idle cross-window publisher already
/// has reader pane 1 over a red tile in window B, adding reader pane 2 over a
/// blue tile in window B must immediately fire the publication wake callback so
/// the publisher redraws and exports the newly demanded tile.
#[test]
#[allow(clippy::too_many_lines)]
fn second_cross_window_reader_over_new_tile_wakes_idle_publisher_and_renders() {
    use iced_test::futures::futures::StreamExt as _;
    use iced_test::futures::futures::executor::block_on;
    use iced_test::runtime::task;
    use std::task::{Context, Waker};

    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);

    let scope = iced_texture_cache::PublicationScope::new();
    let pub_window_id = window::Id::unique();
    let publisher = scope.publisher(pub_window_id);
    let mut wake_stream = task::into_stream(scope.wake_task::<()>()).expect("wake stream");

    let drain_wakes = |stream: &mut std::pin::Pin<
        Box<dyn iced_test::futures::futures::Stream<Item = iced_test::runtime::Action<()>> + Send>,
    >|
     -> usize {
        let mut count = 0;
        let mut cx = Context::from_waker(Waker::noop());
        while let std::task::Poll::Ready(Some(_)) = stream.as_mut().poll_next(&mut cx) {
            count += 1;
        }
        count
    };

    let source_cache = TextureCache::new();
    let reader_a_cache = TextureCache::new();
    let reader_b_cache = TextureCache::new();
    let mut pub_window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));
    let mut reader_window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));

    let pub_scene = || -> El<'static> {
        iced_texture_cache::publishing(
            publisher,
            unbounded(
                Layer::with_cache(
                    source_cache.clone(),
                    iced::widget::Stack::with_children(vec![
                        block(64.0, 20_000.0, rgb(25, 25, 25)),
                        at(0.0, 0.0, block(64.0, 200.0, rgb(220, 40, 40))),
                        at(0.0, 8_000.0, block(64.0, 200.0, rgb(40, 80, 230))),
                    ]),
                )
                .opacity(FAINT),
            ),
        )
        .into()
    };

    let reader_scene = |with_second_pane: bool| -> El<'static> {
        let pane_1 = at(
            10.0,
            10.0,
            Layer::with_cache(
                reader_a_cache.clone(),
                block(12.0, 12.0, Color::TRANSPARENT),
            )
            .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
            .backdrop(
                Backdrop::of(source_cache.clone())
                    .publisher(publisher)
                    .edge(BackdropEdge::Mirror)
                    .mapping(iced_texture_cache::effect::Mapping::at_origin()),
            ),
        );
        let mut children = vec![space().width(100.0).height(80.0).into(), pane_1];
        if with_second_pane {
            let pane_2 = at(
                40.0,
                10.0,
                Layer::with_cache(
                    reader_b_cache.clone(),
                    block(12.0, 12.0, Color::TRANSPARENT),
                )
                .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                .backdrop(
                    Backdrop::of(source_cache.clone())
                        .publisher(publisher)
                        .edge(BackdropEdge::Mirror)
                        .mapping(iced_texture_cache::effect::Mapping::with_translation(
                            Vector::new(0.0, -8_000.0),
                        )),
                ),
            );
            children.push(pane_2);
        }
        iced::widget::Stack::with_children(children).into()
    };

    // Establish publisher + pane 1 over red tile and let publisher go idle.
    let _ = pub_window.frame(pub_scene());
    let _ = reader_window.frame(reader_scene(false));
    let _ = pub_window.frame(pub_scene());
    let _ = pub_window.frame(pub_scene());
    let shot_1 = reader_window.frame(reader_scene(false));
    let px_1 = pixel_at(&shot_1, 100, 16, 16);
    assert!(
        px_1[0] > 200 && px_1[1] < 60 && px_1[2] < 60 && px_1[3] > 240,
        "pane 1 must show red before pane 2 is added, got {px_1:?}"
    );

    // Drain any earlier wakes while both windows are settled.
    let _ = drain_wakes(&mut wake_stream);

    // Add reader pane 2 over blue tile at y = 8,000 while publisher is idle.
    let _ = reader_window.frame(reader_scene(true));
    assert!(
        matches!(
            block_on(wake_stream.next()),
            Some(iced_test::runtime::Action::Window(
                window::Action::RedrawAll
            ))
        ),
        "adding a second cross-window reader over a new tile must immediately wake the idle publisher"
    );

    // Service the wake on the publisher window (plan + capture new tile + export),
    // then redraw the reader window and verify BOTH panes render accurately.
    let _ = pub_window.frame(pub_scene());
    let _ = pub_window.frame(pub_scene());
    let shot_2 = reader_window.frame(reader_scene(true));
    let px_pane_1 = pixel_at(&shot_2, 100, 16, 16);
    let px_pane_2 = pixel_at(&shot_2, 100, 46, 16);
    assert!(
        px_pane_1[0] > 200 && px_pane_1[1] < 60 && px_pane_1[2] < 60 && px_pane_1[3] > 240,
        "pane 1 must remain red after pane 2 joins, got {px_pane_1:?}"
    );
    assert!(
        px_pane_2[0] < 60 && px_pane_2[1] < 110 && px_pane_2[2] > 200 && px_pane_2[3] > 240,
        "pane 2 must show blue after publisher services wake, got {px_pane_2:?}"
    );
}

/// Round 3 Issue #3 reproducer: minifying an `8×8` reader at `4:1` reduction
/// over a `3,200×2,300` sparse snapshot (retaining 1 `516×516` tile) must
/// match the full-image reference while keeping mip allocation bounded far
/// below the `29,440,000`-byte full level-0 size (`<= 2 MiB`), AND must also
/// succeed on an oversized `20,000×20,000` source where full level-0 would not
/// even fit.
#[allow(clippy::too_many_lines)]
fn assert_minifying_sparse_snapshot_bounded(renderer: fn() -> Renderer, scale_reader: bool) {
    use iced_animate::transform::{Affine, Homography};

    let _runs = CompositionRuns::new(true);
    let make_scene = |source_cache: &TextureCache,
                      reader_cache: &TextureCache,
                      width: f32,
                      height: f32|
     -> El<'static> {
        // High-frequency 2×2 alternating red/blue bands inside [0..64, 0..64]
        // so 4:1 mip reduction blends them into purple.
        let mut tiles: Vec<El<'static>> = vec![block(width, height, rgb(20, 20, 20))];
        for y in (0..64).step_by(4) {
            for x in (0..64).step_by(4) {
                tiles.push(at(x as f32, y as f32, block(2.0, 2.0, rgb(240, 40, 40))));
                tiles.push(at(
                    (x + 2) as f32,
                    y as f32,
                    block(2.0, 2.0, rgb(40, 80, 240)),
                ));
                tiles.push(at(
                    x as f32,
                    (y + 2) as f32,
                    block(2.0, 2.0, rgb(40, 80, 240)),
                ));
                tiles.push(at(
                    (x + 2) as f32,
                    (y + 2) as f32,
                    block(2.0, 2.0, rgb(240, 40, 40)),
                ));
            }
        }
        let source = unbounded(
            Layer::with_cache(
                source_cache.clone(),
                iced::widget::Stack::with_children(tiles),
            )
            .opacity(FAINT),
        );
        // 4:1 reduction onto an 8×8 screen region sampling [0..32, 0..32]:
        // either via an explicit 4x reader-to-source mapping (exercising
        // `soft_glass::read_mip_window` directly on the sparse snapshot) or
        // via a 32×32 reader layer scaled 0.25x (exercising
        // `renderer/wgpu.rs` & `renderer/tiny_skia.rs` `read_mip_window`).
        let reader = if scale_reader {
            at(
                10.0,
                10.0,
                Layer::with_cache(reader_cache.clone(), block(32.0, 32.0, Color::TRANSPARENT))
                    .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                    .backdrop(
                        Backdrop::of(source_cache.clone())
                            .edge(BackdropEdge::Mirror)
                            .mapping(iced_texture_cache::effect::Mapping::at_origin()),
                    )
                    .scale(0.25)
                    .transform_origin(TransformOrigin::TOP_LEFT)
                    .filter_quality(FilterQuality::Bilinear),
            )
        } else {
            let mapping = iced_texture_cache::effect::Mapping::new(Homography::from(
                Affine::with_scale(4.0, 4.0),
            ))
            .expect("invertible 4x minification mapping");
            at(
                10.0,
                10.0,
                Layer::with_cache(reader_cache.clone(), block(8.0, 8.0, Color::TRANSPARENT))
                    .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                    .backdrop(
                        Backdrop::of(source_cache.clone())
                            .edge(BackdropEdge::Mirror)
                            .mapping(mapping),
                    )
                    .filter_quality(FilterQuality::Bilinear),
            )
        };
        iced::widget::Stack::with_children(vec![source, reader]).into()
    };

    // 1. Reference: 3,200×2,300 whole snapshot.
    snapshot_tiling(SnapshotTiling::Whole);
    let ref_source = TextureCache::new();
    let ref_reader = TextureCache::new();
    let mut ref_window = Window::with_size(renderer(), 1.0, Size::new(64.0, 64.0));
    let _ = ref_window.frame(make_scene(&ref_source, &ref_reader, 3_200.0, 2_300.0));
    let ref_shot = ref_window.frame(make_scene(&ref_source, &ref_reader, 3_200.0, 2_300.0));

    // 2. Sparse snapshot: 3,200×2,300 under Auto (retaining only 1 516×516 tile).
    snapshot_tiling(SnapshotTiling::Auto);
    let sparse_source = TextureCache::new();
    let sparse_reader = TextureCache::new();
    let mut sparse_window = Window::with_size(renderer(), 1.0, Size::new(64.0, 64.0));
    let _ = sparse_window.frame(make_scene(&sparse_source, &sparse_reader, 3_200.0, 2_300.0));
    let _ = iced_texture_cache::testing::take_snapshot_mip_alloc_bytes();
    let sparse_shot =
        sparse_window.frame(make_scene(&sparse_source, &sparse_reader, 3_200.0, 2_300.0));
    let (alloc_bytes, peak_bytes) = iced_texture_cache::testing::take_snapshot_mip_alloc_bytes();

    let parts = iced_texture_cache::testing::hold_snapshot(&sparse_window.renderer, &sparse_source);
    assert_eq!(
        parts.len(),
        1,
        "sparse 3,200×2,300 snapshot must retain only 1 tile, got {}",
        parts.len()
    );
    let is_cpu = sparse_window.renderer.backend() == iced_texture_cache::Backend::TinySkia;
    assert!(
        (!is_cpu || alloc_bytes > 0)
            && alloc_bytes <= 2 * 1024 * 1024
            && peak_bytes <= 2 * 1024 * 1024,
        "sparse mip reduction must stay bounded well below 29.44 MiB (<= 2 MiB), got alloc={alloc_bytes} peak={peak_bytes}"
    );
    for y in 11..17 {
        for x in 11..17 {
            let expected = pixel_at(&ref_shot, 64, x, y);
            let actual = pixel_at(&sparse_shot, 64, x, y);
            assert_eq!(
                actual, expected,
                "minified sparse pixel mismatch at ({x}, {y}): sparse={actual:?} ref={expected:?}"
            );
            // Sanity on software mip reduction: averaged red+blue produces purple.
            if is_cpu {
                assert!(
                    actual[0] > 100 && actual[2] > 100 && actual[3] > 240,
                    "expected averaged purple at ({x}, {y}), got {actual:?}"
                );
            }
        }
    }

    // 3. Oversized 20,000×20,000 source at 4:1 reduction (full level-0 = 1.6 GiB,
    // exceeds every backend's texture limit).
    let giant_source = TextureCache::new();
    let giant_reader = TextureCache::new();
    let mut giant_window = Window::with_size(renderer(), 1.0, Size::new(64.0, 64.0));
    let _ = giant_window.frame(make_scene(&giant_source, &giant_reader, 20_000.0, 20_000.0));
    let _ = iced_texture_cache::testing::take_snapshot_mip_alloc_bytes();
    let giant_shot =
        giant_window.frame(make_scene(&giant_source, &giant_reader, 20_000.0, 20_000.0));
    let (giant_alloc, giant_peak) = iced_texture_cache::testing::take_snapshot_mip_alloc_bytes();
    assert!(
        (!is_cpu || giant_alloc > 0)
            && giant_alloc <= 2 * 1024 * 1024
            && giant_peak <= 2 * 1024 * 1024,
        "oversized 20,000×20,000 mip reduction must stay bounded (<= 2 MiB), got alloc={giant_alloc} peak={giant_peak}"
    );
    for y in 11..17 {
        for x in 11..17 {
            let expected = pixel_at(&ref_shot, 64, x, y);
            let actual = pixel_at(&giant_shot, 64, x, y);
            assert_eq!(
                actual, expected,
                "oversized 20,000×20,000 minified pixel mismatch at ({x}, {y}): actual={actual:?} ref={expected:?}"
            );
        }
    }
}

#[test]
fn minifying_sparse_snapshot_stays_bounded_and_matches_full_reference() {
    assert_minifying_sparse_snapshot_bounded(headless_tiny_skia, false);
    assert_minifying_sparse_snapshot_bounded(headless_tiny_skia, true);
}

/// Round 4 Issue #2 reproducer: a nearly open genie reader (`DemandRegion::Whole`)
/// sampling a `64×20,000` tiled source with a red patch at `y = 0` and an
/// offscreen blue patch at `y = 8,000` must prepare the offscreen own-plane
/// tiles before `take_layer` captures them, rendering opaque red at `y = 0` and
/// opaque blue (never white/transparent!) over `y = 8,000` across 6 redraws,
/// while idle redraws stop re-recording offscreen tiles once settled.
#[test]
fn warped_reader_over_offscreen_patch_renders_opaque_and_settles() {
    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);

    let source_cache = TextureCache::new();
    let reader_top_cache = TextureCache::new();
    let reader_offscreen_cache = TextureCache::new();
    let mut window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));

    let make_scene = || -> El<'static> {
        let tall_source: El<'static> = unbounded(
            Layer::with_cache(
                source_cache.clone(),
                iced::widget::Stack::with_children(vec![
                    block(64.0, 20_000.0, rgb(30, 30, 30)),
                    at(0.0, 0.0, block(64.0, 200.0, rgb(220, 40, 40))),
                    at(0.0, 8_000.0, block(64.0, 200.0, rgb(40, 80, 230))),
                ]),
            )
            .opacity(FAINT),
        );

        let reader_top: El<'static> = at(
            10.0,
            10.0,
            Layer::with_cache(
                reader_top_cache.clone(),
                block(20.0, 20.0, Color::TRANSPARENT),
            )
            .genie(0.99, iced_texture_cache::GenieShape::default())
            .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
            .backdrop(
                Backdrop::of(source_cache.clone())
                    .edge(BackdropEdge::Mirror)
                    .mapping(iced_texture_cache::effect::Mapping::at_origin()),
            ),
        );

        let reader_offscreen: El<'static> = at(
            45.0,
            10.0,
            Layer::with_cache(
                reader_offscreen_cache.clone(),
                block(20.0, 20.0, Color::TRANSPARENT),
            )
            .genie(0.99, iced_texture_cache::GenieShape::default())
            .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
            .backdrop(
                Backdrop::of(source_cache.clone())
                    .edge(BackdropEdge::Mirror)
                    .mapping(iced_texture_cache::effect::Mapping::with_translation(
                        Vector::new(0.0, -8_000.0),
                    )),
            ),
        );

        iced::widget::Stack::with_children(vec![
            tall_source,
            block(100.0, 80.0, Color::WHITE),
            reader_top,
            reader_offscreen,
        ])
        .into()
    };

    // Frame 0 plans/records; frame 1 publishes the complete snapshot; frames
    // 2..8 verify every redraw stays opaque red & blue (never white!).
    let _ = window.frame(make_scene());
    let _ = window.frame(make_scene());
    for frame_idx in 0..6 {
        let shot = window.frame(make_scene());
        let px_top = pixel_at(&shot, 100, 20, 20);
        let px_off = pixel_at(&shot, 100, 55, 20);
        assert!(
            px_top[0] > 200 && px_top[1] < 60 && px_top[2] < 60 && px_top[3] > 240,
            "frame {frame_idx}: warped reader at y=0 must show opaque red, got {px_top:?}"
        );
        assert!(
            px_off[0] < 60 && px_off[1] < 110 && px_off[2] > 200 && px_off[3] > 240,
            "frame {frame_idx}: warped reader at y=8000 must show opaque blue (not white/transparent), got {px_off:?}"
        );
    }

    // Idle redraws must stop re-recording offscreen tiles once cleanly captured.
    let tile_records_before = iced_texture_cache::testing::tile_work().1;
    let _ = window.frame(make_scene());
    let _ = window.frame(make_scene());
    assert_eq!(
        iced_texture_cache::testing::tile_work().1,
        tile_records_before,
        "idle redraws under warped Whole demand must not re-record offscreen tiles once clean"
    );
}

/// Round 4 Issue #3 reproducer: an `8×8` reader sampling an opaque `[180, 40, 35]`
/// source at `(100, 488)` with nonuniform `(64, 1)` scale over white on `TinySkia`
/// must capture the neighboring mip row across the `y = 512` tile seam so every
/// center-row pixel stays opaque `[180, 40, 35, 255]` (exact match with the
/// whole-source reference, never translucent `[210, 124, 121]`).
#[test]
fn nonuniform_minification_keeps_solid_source_opaque_on_tiny_skia() {
    use iced_animate::transform::{Affine, Homography};

    let _runs = CompositionRuns::new(true);

    let make_scene = |source_cache: &TextureCache, reader_cache: &TextureCache| -> El<'static> {
        let source: El<'static> = unbounded(
            Layer::with_cache(
                source_cache.clone(),
                block(3_200.0, 1_024.0, rgb(180, 40, 35)),
            )
            .opacity(FAINT),
        );
        let mapping = iced_texture_cache::effect::Mapping::new(Homography::from(
            Affine::with_translation(Vector::new(100.0, 488.0)) * Affine::with_scale(64.0, 1.0),
        ))
        .expect("invertible nonuniform (64, 1) mapping");
        let reader: El<'static> = at(
            10.0,
            10.0,
            Layer::with_cache(reader_cache.clone(), block(8.0, 8.0, Color::TRANSPARENT))
                .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                .backdrop(
                    Backdrop::of(source_cache.clone())
                        .edge(BackdropEdge::Mirror)
                        .mapping(mapping),
                )
                .filter_quality(FilterQuality::Bilinear),
        );
        iced::widget::Stack::with_children(vec![source, block(64.0, 64.0, Color::WHITE), reader])
            .into()
    };

    // 1. Whole-source reference on TinySkia.
    snapshot_tiling(SnapshotTiling::Whole);
    let ref_source = TextureCache::new();
    let ref_reader = TextureCache::new();
    let mut ref_window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(64.0, 64.0));
    let _ = ref_window.frame(make_scene(&ref_source, &ref_reader));
    let ref_shot = ref_window.frame(make_scene(&ref_source, &ref_reader));

    // 2. Sparse Auto snapshot on TinySkia.
    snapshot_tiling(SnapshotTiling::Auto);
    let sparse_source = TextureCache::new();
    let sparse_reader = TextureCache::new();
    let mut sparse_window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(64.0, 64.0));
    let _ = sparse_window.frame(make_scene(&sparse_source, &sparse_reader));
    let sparse_shot = sparse_window.frame(make_scene(&sparse_source, &sparse_reader));

    for x in 10..18 {
        let actual = pixel_at(&sparse_shot, 64, x, 14);
        let expected = pixel_at(&ref_shot, 64, x, 14);
        assert_eq!(
            actual,
            [180, 40, 35, 255],
            "nonuniform (64, 1) center-row pixel at ({x}, 14) must be opaque [180, 40, 35, 255], got {actual:?}"
        );
        assert_eq!(
            actual, expected,
            "sparse nonuniform minification must match whole-source TinySkia reference at ({x}, 14)"
        );
    }
}

/// Round 4 Issue #7 reproducer: when two cross-window readers hold disjoint
/// tiles of an idle publisher and one reader is removed, the publisher must
/// immediately receive a wake and shed the removed reader's tile (dropping
/// retained snapshot tiles from 2 to 1).
#[test]
#[allow(clippy::too_many_lines)]
fn removing_cross_window_reader_wakes_idle_publisher_and_sheds_tile() {
    use iced_test::futures::futures::StreamExt as _;
    use iced_test::futures::futures::executor::block_on;
    use iced_test::runtime::task;
    use std::task::{Context, Waker};

    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);

    let scope = iced_texture_cache::PublicationScope::new();
    let pub_window_id = window::Id::unique();
    let publisher = scope.publisher(pub_window_id);
    let mut wake_stream = task::into_stream(scope.wake_task::<()>()).expect("wake stream");

    let drain_wakes = |stream: &mut std::pin::Pin<
        Box<dyn iced_test::futures::futures::Stream<Item = iced_test::runtime::Action<()>> + Send>,
    >|
     -> usize {
        let mut count = 0;
        let mut cx = Context::from_waker(Waker::noop());
        while let std::task::Poll::Ready(Some(_)) = stream.as_mut().poll_next(&mut cx) {
            count += 1;
        }
        count
    };

    let source_cache = TextureCache::new();
    let reader_a_cache = TextureCache::new();
    let reader_b_cache = TextureCache::new();
    let mut pub_window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));
    let mut reader_window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));

    let pub_scene = || -> El<'static> {
        iced_texture_cache::publishing(
            publisher,
            unbounded(
                Layer::with_cache(
                    source_cache.clone(),
                    iced::widget::Stack::with_children(vec![
                        block(64.0, 20_000.0, rgb(25, 25, 25)),
                        at(0.0, 0.0, block(64.0, 200.0, rgb(220, 40, 40))),
                        at(0.0, 8_000.0, block(64.0, 200.0, rgb(40, 80, 230))),
                    ]),
                )
                .opacity(FAINT),
            ),
        )
        .into()
    };

    let reader_scene = |with_second_pane: bool| -> El<'static> {
        let pane_1 = at(
            10.0,
            10.0,
            Layer::with_cache(
                reader_a_cache.clone(),
                block(12.0, 12.0, Color::TRANSPARENT),
            )
            .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
            .backdrop(
                Backdrop::of(source_cache.clone())
                    .publisher(publisher)
                    .edge(BackdropEdge::Mirror)
                    .mapping(iced_texture_cache::effect::Mapping::at_origin()),
            ),
        );
        let mut children = vec![space().width(100.0).height(80.0).into(), pane_1];
        if with_second_pane {
            let pane_2 = at(
                40.0,
                10.0,
                Layer::with_cache(
                    reader_b_cache.clone(),
                    block(12.0, 12.0, Color::TRANSPARENT),
                )
                .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                .backdrop(
                    Backdrop::of(source_cache.clone())
                        .publisher(publisher)
                        .edge(BackdropEdge::Mirror)
                        .mapping(iced_texture_cache::effect::Mapping::with_translation(
                            Vector::new(0.0, -8_000.0),
                        )),
                ),
            );
            children.push(pane_2);
        }
        iced::widget::Stack::with_children(children).into()
    };

    // Establish publisher + BOTH panes over disjoint tiles and let publisher settle.
    let _ = pub_window.frame(pub_scene());
    let _ = reader_window.frame(reader_scene(true));
    let _ = pub_window.frame(pub_scene());
    let _ = pub_window.frame(pub_scene());
    let shot_both = reader_window.frame(reader_scene(true));
    let px_1 = pixel_at(&shot_both, 100, 16, 16);
    let px_2 = pixel_at(&shot_both, 100, 46, 16);
    assert!(
        px_1[0] > 200 && px_1[1] < 60 && px_1[2] < 60 && px_1[3] > 240,
        "pane 1 must show red before removal, got {px_1:?}"
    );
    assert!(
        px_2[0] < 60 && px_2[1] < 110 && px_2[2] > 200 && px_2[3] > 240,
        "pane 2 must show blue before removal, got {px_2:?}"
    );
    let parts_before =
        iced_texture_cache::testing::hold_snapshot(&pub_window.renderer, &source_cache);
    assert_eq!(
        parts_before.len(),
        2,
        "publisher must retain 2 disjoint tiles while both cross-window readers exist, got {}",
        parts_before.len()
    );

    // Drain any earlier wakes while both windows are settled.
    let _ = drain_wakes(&mut wake_stream);

    // Remove pane 2 while publisher is idle; publisher must immediately wake.
    let _ = reader_window.frame(reader_scene(false));
    assert!(
        matches!(
            block_on(wake_stream.next()),
            Some(iced_test::runtime::Action::Window(
                window::Action::RedrawAll
            ))
        ),
        "removing one of two disjoint cross-window readers must immediately wake the idle publisher"
    );

    // Publisher services wake -> retained snapshot tile count drops from 2 to 1.
    let _ = pub_window.frame(pub_scene());
    let parts_after =
        iced_texture_cache::testing::hold_snapshot(&pub_window.renderer, &source_cache);
    assert_eq!(
        parts_after.len(),
        1,
        "publisher must shed removed reader's tile (2 -> 1), got {}",
        parts_after.len()
    );
}

/// Round 4 Issue #8 reproducer: an `8×8` reader at `(2048, 1)` (`level = 11`)
/// over a large tiled source (`3,000×1,504` and odd `4,099×2,051`) must keep
/// peak single mip scratch allocation strictly `<= 4 MiB` (far below the old
/// `12,320,768`-byte spike) while matching the whole-source reference.
#[allow(clippy::too_many_lines)]
fn assert_high_ratio_minifying_reader_bounded(renderer: fn() -> Renderer) {
    use iced_animate::transform::{Affine, Homography};

    let _runs = CompositionRuns::new(true);

    let make_scene = |source_cache: &TextureCache,
                      reader_cache: &TextureCache,
                      width: f32,
                      height: f32|
     -> El<'static> {
        let source: El<'static> = unbounded(
            Layer::with_cache(
                source_cache.clone(),
                iced::widget::Stack::with_children(vec![
                    block(width, height, rgb(40, 80, 200)),
                    at(0.0, 0.0, block(1_536.0, 1_024.0, rgb(220, 40, 40))),
                    at(
                        2_048.0,
                        0.0,
                        block(width - 2_048.0, height, rgb(40, 190, 70)),
                    ),
                ]),
            )
            .opacity(FAINT),
        );
        let mapping = iced_texture_cache::effect::Mapping::new(Homography::from(
            Affine::with_scale(2_048.0, 1.0),
        ))
        .expect("invertible (2048, 1) mapping");
        let reader: El<'static> = at(
            10.0,
            10.0,
            Layer::with_cache(reader_cache.clone(), block(8.0, 8.0, Color::TRANSPARENT))
                .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                .backdrop(
                    Backdrop::of(source_cache.clone())
                        .edge(BackdropEdge::Mirror)
                        .mapping(mapping),
                )
                .filter_quality(FilterQuality::Bilinear),
        );
        iced::widget::Stack::with_children(vec![source, block(64.0, 64.0, Color::WHITE), reader])
            .into()
    };

    for &(width, height, interior_cols) in
        &[(3_000.0_f32, 1_504.0_f32, 1_usize), (4_099.0, 2_051.0, 2)]
    {
        snapshot_tiling(SnapshotTiling::Whole);
        let ref_source = TextureCache::new();
        let ref_reader = TextureCache::new();
        let mut ref_window = Window::with_size(renderer(), 1.0, Size::new(64.0, 64.0));
        let _ = ref_window.frame(make_scene(&ref_source, &ref_reader, width, height));
        let ref_shot = ref_window.frame(make_scene(&ref_source, &ref_reader, width, height));

        snapshot_tiling(SnapshotTiling::Auto);
        let sparse_source = TextureCache::new();
        let sparse_reader = TextureCache::new();
        let mut sparse_window = Window::with_size(renderer(), 1.0, Size::new(64.0, 64.0));
        let _ = sparse_window.frame(make_scene(&sparse_source, &sparse_reader, width, height));
        let _ = iced_texture_cache::testing::take_snapshot_mip_alloc_bytes();
        let sparse_shot =
            sparse_window.frame(make_scene(&sparse_source, &sparse_reader, width, height));
        let (alloc_bytes, peak_bytes) =
            iced_texture_cache::testing::take_snapshot_mip_alloc_bytes();

        let is_cpu = sparse_window.renderer.backend() == iced_texture_cache::Backend::TinySkia;
        assert!(
            (!is_cpu || alloc_bytes > 0) && peak_bytes <= 4 * 1024 * 1024,
            "level-11 mip reduction for {width}x{height} must keep peak single scratch <= 4 MiB, got alloc={alloc_bytes} peak={peak_bytes}"
        );
        for y in 11..17 {
            for x in 10..(10 + interior_cols) {
                let actual = pixel_at(&sparse_shot, 64, x, y);
                let expected = pixel_at(&ref_shot, 64, x, y);
                assert_eq!(
                    actual, expected,
                    "level-11 minified pixel mismatch for {width}x{height} at ({x}, {y}): sparse={actual:?} ref={expected:?}"
                );
            }
        }
    }

    // Also verify a wide 20,000x1,504 tiled source where all 8 reader columns
    // [0..16,384) fall strictly inside the source and mip scratch stays <= 4 MiB.
    snapshot_tiling(SnapshotTiling::Auto);
    let wide_source = TextureCache::new();
    let wide_reader = TextureCache::new();
    let mut wide_window = Window::with_size(renderer(), 1.0, Size::new(64.0, 64.0));
    let _ = wide_window.frame(make_scene(&wide_source, &wide_reader, 20_000.0, 1_504.0));
    let _ = wide_window.frame(make_scene(&wide_source, &wide_reader, 20_000.0, 1_504.0));
    let _ = iced_texture_cache::testing::take_snapshot_mip_alloc_bytes();
    let wide_shot = wide_window.frame(make_scene(&wide_source, &wide_reader, 20_000.0, 1_504.0));
    let (_wide_alloc, wide_peak) = iced_texture_cache::testing::take_snapshot_mip_alloc_bytes();
    assert!(
        wide_peak <= 4 * 1024 * 1024,
        "level-11 mip reduction for 20,000x1,504 must keep peak single scratch <= 4 MiB, got peak={wide_peak}"
    );
    // Column x = 10 samples [0..2048) (red+blue); columns x = 11..17 sample
    // [2048..16,384) (green) — none may be white/transparent.
    for x in 10..17 {
        let px = pixel_at(&wide_shot, 64, x, 14);
        assert_ne!(
            px,
            [255, 255, 255, 255],
            "wide 20,000x1,504 level-11 pixel at ({x}, 14) must not be white/transparent"
        );
    }
}

#[test]
fn high_ratio_minifying_reader_stays_under_4mib_and_matches_reference() {
    assert_high_ratio_minifying_reader_bounded(headless_tiny_skia);
}

/// Round 5 Issue #1 reproducer: a named backdrop of a parent layer wrapping a
/// nested tiled child layer with an offscreen blue patch at `y = 8000` must
/// propagate snapshot-demanded rects to descendants during planning, keep the
/// reader opaque blue across 6 consecutive frames (matching naming the child
/// directly), and stop re-recording offscreen child tiles once settled.
/// Covers tiled parent, plain/Live parent, and grouped (`opacity(FAINT)`) parent.
#[test]
#[allow(clippy::too_many_lines)]
fn named_backdrop_of_parent_keeps_offscreen_nested_tiled_child_visible() {
    #[derive(Clone, Copy, Debug)]
    enum ParentMode {
        /// `64×20,000` tiled parent (`Strategy::Tiled`, `opacity(1.0)`).
        Tiled,
        /// `64×20,000` grouped tiled parent (`Strategy::Tiled`, `opacity(FAINT)`).
        GroupedTiled,
        /// `64×10,000` non-tiled (`Strategy::Texture`) parent wrapping a 2×-scaled
        /// (`128×20,000`, `Strategy::Tiled`) nested child.
        NonTiledTexture,
        /// `64×10,000` non-tiled (`Strategy::Live` member inside an outer layer)
        /// parent wrapping a 2×-scaled (`128×20,000`, `Strategy::Tiled`) nested child.
        NonTiledLive,
        /// Direct-child reference (`Backdrop::of(child)`).
        DirectChild,
    }

    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);

    for mode in [
        ParentMode::DirectChild,
        ParentMode::Tiled,
        ParentMode::GroupedTiled,
        ParentMode::NonTiledTexture,
        ParentMode::NonTiledLive,
    ] {
        let outer_cache = TextureCache::new();
        let parent_cache = TextureCache::new();
        let child_cache = TextureCache::new();
        let reader_cache = TextureCache::new();
        let mut window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(100.0, 80.0));

        let make_scene = || -> El<'static> {
            let scaled_child =
                matches!(mode, ParentMode::NonTiledTexture | ParentMode::NonTiledLive);
            let child_height = if scaled_child { 10_000.0 } else { 20_000.0 };
            let patch_y = if scaled_child { 4_000.0 } else { 8_000.0 };
            let mut child_layer = Layer::with_cache(
                child_cache.clone(),
                iced::widget::Stack::with_children(vec![
                    block(64.0, child_height, rgb(20, 20, 20)),
                    at(0.0, 0.0, block(64.0, 200.0, rgb(220, 40, 40))),
                    at(0.0, patch_y, block(64.0, 200.0, rgb(30, 85, 235))),
                ]),
            );
            if scaled_child {
                child_layer = child_layer
                    .transform(TransformList::new().scale(2.0, 2.0))
                    .transform_origin(TransformOrigin::TOP_LEFT);
            }
            let child: El<'static> = child_layer.into();

            let parent_widget: El<'static> = match mode {
                ParentMode::Tiled | ParentMode::DirectChild => Layer::with_cache(
                    parent_cache.clone(),
                    iced::widget::Stack::with_children(vec![
                        block(64.0, 20_000.0, Color::TRANSPARENT),
                        child,
                    ]),
                )
                .into(),
                ParentMode::GroupedTiled => Layer::with_cache(
                    parent_cache.clone(),
                    iced::widget::Stack::with_children(vec![
                        block(64.0, 20_000.0, Color::TRANSPARENT),
                        child,
                    ]),
                )
                .opacity(FAINT)
                .into(),
                ParentMode::NonTiledTexture => Layer::with_cache(
                    parent_cache.clone(),
                    iced::widget::Stack::with_children(vec![
                        block(64.0, 10_000.0, Color::TRANSPARENT),
                        child,
                    ]),
                )
                .into(),
                ParentMode::NonTiledLive => Layer::with_cache(
                    outer_cache.clone(),
                    Layer::with_cache(
                        parent_cache.clone(),
                        iced::widget::Stack::with_children(vec![
                            block(64.0, 10_000.0, Color::TRANSPARENT),
                            child,
                        ]),
                    ),
                )
                .into(),
            };

            let target_source = match mode {
                ParentMode::DirectChild => child_cache.clone(),
                ParentMode::Tiled
                | ParentMode::GroupedTiled
                | ParentMode::NonTiledTexture
                | ParentMode::NonTiledLive => parent_cache.clone(),
            };

            let reader: El<'static> = at(
                10.0,
                10.0,
                Layer::with_cache(reader_cache.clone(), block(20.0, 20.0, Color::TRANSPARENT))
                    .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                    .backdrop(
                        Backdrop::of(target_source)
                            .edge(BackdropEdge::Mirror)
                            .mapping(iced_texture_cache::effect::Mapping::with_translation(
                                Vector::new(0.0, -8_000.0),
                            )),
                    ),
            );

            iced::widget::Stack::with_children(vec![
                unbounded(parent_widget),
                block(100.0, 80.0, Color::WHITE),
                reader,
            ])
            .into()
        };

        // Warm up frame 0 (plan/record) and frame 1 (publish snapshot).
        let _ = window.frame(make_scene());
        let _ = window.frame(make_scene());

        for frame_idx in 0..6 {
            let shot = window.frame(make_scene());
            let px = pixel_at(&shot, 100, 20, 20);
            assert!(
                px[0] < 60 && px[1] < 120 && px[2] > 200 && px[3] > 240,
                "mode={mode:?} frame={frame_idx}: reader must show opaque blue from nested child at y=8000, got {px:?}"
            );
        }

        // Idle redraws must stop re-recording offscreen child tiles once settled.
        let tile_records_before = iced_texture_cache::testing::tile_work().1;
        let _ = window.frame(make_scene());
        let _ = window.frame(make_scene());
        assert_eq!(
            iced_texture_cache::testing::tile_work().1,
            tile_records_before,
            "mode={mode:?}: idle redraws must not re-record offscreen child tiles once clean"
        );
    }
}

/// Round 5 Issue #2 reproducer: a nearly open Genie (`0.99`) on an `8×8` pane
/// reading a `16×100,000` source (~6.4 MB, 196 snapshot parts, 98 native
/// level-0 tiles > `MAX_TILES = 64`) must plan and record every native level-0
/// tile so ALL 196 published parts have opaque pixels (0 transparent centers),
/// render opaque blue past tile 64 across 6 consecutive frames, and settle
/// cleanly with zero idle tile re-records.
#[test]
#[allow(clippy::too_many_lines)]
fn whole_source_warped_read_publishes_all_opaque_tiles_past_64_native_tiles() {
    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);

    let source_cache = TextureCache::new();
    let reader_mid_cache = TextureCache::new();
    let reader_far_cache = TextureCache::new();
    let mut window = Window::with_size(headless_tiny_skia(), 1.0, Size::new(64.0, 64.0));

    let make_scene = || -> El<'static> {
        let tall_source: El<'static> = unbounded(
            Layer::with_cache(
                source_cache.clone(),
                block(16.0, 100_000.0, rgb(35, 90, 230)),
            )
            .opacity(FAINT),
        );

        let reader_mid: El<'static> = at(
            8.0,
            8.0,
            Layer::with_cache(
                reader_mid_cache.clone(),
                block(8.0, 8.0, Color::TRANSPARENT),
            )
            .genie(0.99, iced_texture_cache::GenieShape::default())
            .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
            .backdrop(
                Backdrop::of(source_cache.clone())
                    .edge(BackdropEdge::Mirror)
                    .mapping(iced_texture_cache::effect::Mapping::with_translation(
                        Vector::new(0.0, -50_000.0),
                    )),
            ),
        );

        let reader_far: El<'static> = at(
            32.0,
            8.0,
            Layer::with_cache(
                reader_far_cache.clone(),
                block(8.0, 8.0, Color::TRANSPARENT),
            )
            .genie(0.99, iced_texture_cache::GenieShape::default())
            .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
            .backdrop(
                Backdrop::of(source_cache.clone())
                    .edge(BackdropEdge::Mirror)
                    .mapping(iced_texture_cache::effect::Mapping::with_translation(
                        Vector::new(0.0, -95_000.0),
                    )),
            ),
        );

        iced::widget::Stack::with_children(vec![
            container(tall_source).width(64.0).height(64.0).into(),
            block(64.0, 64.0, Color::WHITE),
            reader_mid,
            reader_far,
        ])
        .into()
    };

    let _ = window.frame(make_scene());
    let _ = window.frame(make_scene());

    // Every single one of the 196 published snapshot parts must have an opaque
    // blue centre (zero transparent parts past tile 64!).
    let parts = iced_texture_cache::testing::hold_snapshot(&window.renderer, &source_cache);
    assert_eq!(
        parts.len(),
        196,
        "16x100,000 source under 512-px snapshot tiling must publish all 196 parts, got {}",
        parts.len()
    );
    let mut transparent_parts = 0usize;
    for (idx, part) in parts.iter().enumerate() {
        let (size, bytes) = iced_texture_cache::testing::texture_bytes(&window.renderer, part.id())
            .unwrap_or_else(|| panic!("part {idx} texture bytes missing"));
        let cx = size.width / 2;
        let cy = size.height / 2;
        let at = ((cy * size.width + cx) * 4) as usize;
        let px = [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]];
        if px[3] < 240 {
            transparent_parts += 1;
        }
        assert!(
            px[0] < 60 && px[1] < 120 && px[2] > 200 && px[3] > 240,
            "published snapshot part {idx}/{} has non-opaque-blue centre {px:?}",
            parts.len()
        );
    }
    assert_eq!(
        transparent_parts, 0,
        "expected 0 transparent published parts"
    );

    // Verify 6 consecutive frames render opaque blue at both y=50,000 and y=95,000.
    for frame_idx in 0..6 {
        let shot = window.frame(make_scene());
        let px_mid = pixel_at(&shot, 64, 12, 12);
        let px_far = pixel_at(&shot, 64, 36, 12);
        assert!(
            px_mid[0] < 60 && px_mid[1] < 120 && px_mid[2] > 200 && px_mid[3] > 240,
            "frame {frame_idx}: warped reader at y=50,000 must render opaque blue, got {px_mid:?}"
        );
        assert!(
            px_far[0] < 60 && px_far[1] < 120 && px_far[2] > 200 && px_far[3] > 240,
            "frame {frame_idx}: warped reader at y=95,000 must render opaque blue, got {px_far:?}"
        );
    }

    // Idle redraws must settle with zero tile re-records.
    let tile_records_before = iced_texture_cache::testing::tile_work().1;
    let _ = window.frame(make_scene());
    let _ = window.frame(make_scene());
    assert_eq!(
        iced_texture_cache::testing::tile_work().1,
        tile_records_before,
        "idle redraws must not re-record tiles once all 196 parts are cleanly captured"
    );
}

/// Round 5 Issue #3 reproducer: mapping a solid red `32×32` crop (both
/// `2^level`-aligned `(16, 16)` and unaligned `(13, 17)`) into an `8×8`
/// thumbnail (4× minification) — plus non-integer-phase 1:1 and 2:1 crops —
/// must NEVER bleed exterior green/blue pixels into the crop and must produce
/// identical pure red regardless of exterior colour on both `TinySkia` and WGPU.
#[allow(clippy::too_many_lines)]
fn assert_source_clip_isolates_exterior(renderer: fn() -> Renderer) {
    use iced_animate::transform::{Affine, Homography};
    use iced_texture_cache::effect::{Fit, FitAlign, Mapping};

    let _runs = CompositionRuns::new(true);
    snapshot_tiling(SnapshotTiling::Auto);

    let green = rgb(0, 255, 0);
    let blue = rgb(0, 0, 255);
    let red = rgb(255, 0, 0);

    // 1. 4x minification (32x32 crop -> 8x8 thumbnail): aligned (16, 16) and unaligned (13, 17).
    for &(cx, cy) in &[(16.0_f32, 16.0_f32), (13.0, 17.0)] {
        for quality in [FilterQuality::Bilinear, FilterQuality::CatmullRom] {
            let run_with_exterior = |exterior: Color| -> Vec<u8> {
                let source_cache = TextureCache::new();
                let reader_cache = TextureCache::new();
                let mut window = Window::with_size(renderer(), 1.0, Size::new(80.0, 80.0));
                let src_clip = Rectangle::new(Point::new(cx, cy), Size::new(32.0, 32.0));
                let dst_rect = Rectangle::new(Point::ORIGIN, Size::new(8.0, 8.0));
                let mapping = Mapping::fit(src_clip, dst_rect, Fit::Fill, FitAlign::CENTER)
                    .expect("valid fit mapping");
                let make_scene = || -> El<'static> {
                    let source: El<'static> = Layer::with_cache(
                        source_cache.clone(),
                        iced::widget::Stack::with_children(vec![
                            block(64.0, 64.0, exterior),
                            at(cx, cy, block(32.0, 32.0, red)),
                        ]),
                    )
                    .opacity(FAINT)
                    .into();
                    let reader: El<'static> = at(
                        10.0,
                        10.0,
                        Layer::with_cache(
                            reader_cache.clone(),
                            block(8.0, 8.0, Color::TRANSPARENT),
                        )
                        .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                        .backdrop(
                            Backdrop::of(source_cache.clone())
                                .edge(BackdropEdge::Mirror)
                                .mapping(mapping),
                        )
                        .filter_quality(quality),
                    );
                    iced::widget::Stack::with_children(vec![
                        source,
                        block(80.0, 80.0, Color::WHITE),
                        reader,
                    ])
                    .into()
                };
                let _ = window.frame(make_scene());
                window.frame(make_scene())
            };

            let shot_green = run_with_exterior(green);
            let shot_blue = run_with_exterior(blue);
            for y in 10..18 {
                for x in 10..18 {
                    let g = pixel_at(&shot_green, 80, x, y);
                    let b = pixel_at(&shot_blue, 80, x, y);
                    assert_eq!(
                        g, b,
                        "4x minified crop ({cx},{cy}) quality={quality:?} at ({x},{y}): exterior green vs blue differed: {g:?} vs {b:?}"
                    );
                    assert_eq!(
                        g,
                        [255, 0, 0, 255],
                        "4x minified crop ({cx},{cy}) quality={quality:?} at ({x},{y}): expected pure red [255,0,0,255], got {g:?}"
                    );
                }
            }
        }
    }

    // 2. Non-integer-phase 1:1 and 2:1 crops at unaligned origin (13, 17).
    for &(scale, pane_side) in &[(1.0_f32, 32.0_f32), (2.0_f32, 16.0_f32)] {
        for quality in [FilterQuality::Bilinear, FilterQuality::CatmullRom] {
            let run_with_exterior = |exterior: Color| -> Vec<u8> {
                let source_cache = TextureCache::new();
                let reader_cache = TextureCache::new();
                let mut window = Window::with_size(renderer(), 1.0, Size::new(80.0, 80.0));
                let src_clip = Rectangle::new(Point::new(13.0, 17.0), Size::new(32.0, 32.0));
                // Shift by -0.25 source texels so the first pixel samples at 13.25
                // (fractional phase right next to exterior texel 12).
                let mapping = Mapping::new(Homography::from(
                    Affine::with_translation(Vector::new(13.0 - 0.25, 17.0 - 0.25))
                        * Affine::with_scale(scale, scale),
                ))
                .expect("invertible fractional-phase mapping")
                .with_source_clip(src_clip);
                let make_scene = || -> El<'static> {
                    let source: El<'static> = Layer::with_cache(
                        source_cache.clone(),
                        iced::widget::Stack::with_children(vec![
                            block(64.0, 64.0, exterior),
                            at(13.0, 17.0, block(32.0, 32.0, red)),
                        ]),
                    )
                    .opacity(FAINT)
                    .into();
                    let reader: El<'static> = at(
                        10.0,
                        10.0,
                        Layer::with_cache(
                            reader_cache.clone(),
                            block(pane_side, pane_side, Color::TRANSPARENT),
                        )
                        .backdrop_filter(FilterList::new([Filter::Opacity(1.0)]))
                        .backdrop(
                            Backdrop::of(source_cache.clone())
                                .edge(BackdropEdge::Mirror)
                                .mapping(mapping),
                        )
                        .filter_quality(quality),
                    );
                    iced::widget::Stack::with_children(vec![
                        source,
                        block(80.0, 80.0, Color::WHITE),
                        reader,
                    ])
                    .into()
                };
                let _ = window.frame(make_scene());
                window.frame(make_scene())
            };

            let shot_green = run_with_exterior(green);
            let shot_blue = run_with_exterior(blue);
            let side = pane_side as usize;
            // Check every interior pixel (skipping the 1-px AA polygon edge at x=10, y=10
            // where the -0.25 shift places the geometric clip edge at 0.25 px inside the pane).
            for y in 11..(10 + side - 1) {
                for x in 11..(10 + side - 1) {
                    let g = pixel_at(&shot_green, 80, x, y);
                    let b = pixel_at(&shot_blue, 80, x, y);
                    assert_eq!(
                        g, b,
                        "fractional-phase scale={scale} quality={quality:?} at ({x},{y}): exterior green vs blue differed: {g:?} vs {b:?}"
                    );
                    assert_eq!(
                        g,
                        [255, 0, 0, 255],
                        "fractional-phase scale={scale} quality={quality:?} at ({x},{y}): expected pure red [255,0,0,255], got {g:?}"
                    );
                }
            }
            // Even on the clip border pixel (10, 10) where partial AA blends with
            // white background, exterior green vs blue MUST NOT change a single channel!
            let g_edge = pixel_at(&shot_green, 80, 10, 10);
            let b_edge = pixel_at(&shot_blue, 80, 10, 10);
            assert_eq!(
                g_edge, b_edge,
                "fractional-phase scale={scale} quality={quality:?} border (10,10): exterior green vs blue leaked: {g_edge:?} vs {b_edge:?}"
            );
        }
    }
}

#[test]
fn source_clip_minification_and_fractional_phase_never_bleed_exterior_colors() {
    assert_source_clip_isolates_exterior(headless_tiny_skia);
}
