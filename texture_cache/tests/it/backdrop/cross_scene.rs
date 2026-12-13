//! A named read (`Backdrop::of`) of a source in
//! another scene of the same window — another outermost layer — reads the
//! source's own snapshot: the source as the previous frame completed it,
//! over its whole extent, taken at the frame boundary before anything of
//! the frame is drawn, shared by every reader, the same for every read of
//! the frame whatever order the scenes are drawn in, and sampled by each
//! reader where it lies now. Before the source completed a frame the read
//! is transparent; a new snapshot asks for the frame that adopts it, and
//! once the snapshots settle the asking stops.
//!
//! **Draw order made invisible.** A source painted over its reader would
//! hide what the reader shows, so the scenes' order could not be compared
//! on screen. Each source here is painted at opacity [`FAINT`]: its
//! composite moves no 8-bit value in either backend's blending space (at
//! most `255·FAINT` = 0.003 of a step in encoded bytes on tiny-skia, and
//! `255·FAINT·12.92` = 0.033 of a step in linear light on wgpu, the sRGB
//! encode being steepest at black; [`faint_paint_is_invisible`] checks it
//! over every grey), while a named read draws the source's own plane
//! without its own effects (at opacity 1). So the same scenes in another
//! order must give the same picture, byte for byte, and the pane's colour
//! tells what it read.
//!
//! The reader is a pane with no content and `invert(1)` over the source:
//! over an opaque source of colour `c` it shows `255 − c` exactly; over
//! nothing (no snapshot yet) it shows the page.
#![cfg(feature = "tiny-skia")]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer;
use iced::time::Instant;
use iced::widget::container;
use iced::widget::space;
use iced::{Color, Event, Point, Rectangle, Size, Vector, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::transform::{Affine, Homography};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::{
    Anchor, Backdrop, BackdropEdge, DesktopOrigins, Mapping, SourceMapping,
};
use iced_texture_cache::testing::{
    SnapshotTiling, headless_tiny_skia, reverse_snapshot_windows, snapshot_tiling,
};
use iced_texture_cache::{
    FilterQuality, FrameTarget, Layer, PublicationScope, Renderer, TextureCache,
    TextureRenderer as _, frosted, layer, publishing,
};

type El<'a> = iced_texture_cache::Element<'a, ()>;

struct CompositionRuns;

impl CompositionRuns {
    fn enabled() -> Self {
        Self
    }
}

struct PartitionedSnapshots;

impl PartitionedSnapshots {
    fn enabled() -> Self {
        snapshot_tiling(SnapshotTiling::Tiles {
            side: 64,
            reuse: false,
        });
        Self
    }
}

impl Drop for PartitionedSnapshots {
    fn drop(&mut self) {
        snapshot_tiling(SnapshotTiling::Auto);
    }
}

/// A source's opacity: painted, it changes no stored 8-bit value. In linear
/// light (wgpu) a composite at opacity `a` moves an encoded value by up to
/// `255·a·12.92` steps (at black), so `a` must stay under `1/(2·255·12.92)`
/// = 1.52e-4; 0.0005 moved the darks by up to 2 (takeover 35). The
/// adapters' own float-to-sRGB conversion needs a margin too: at 1e-4
/// (0.33 of a step) llvmpipe stored greys 7 to 9 one step up (an exact 7.33
/// became 8), so 1e-5 (0.033 of a step).
const FAINT: f32 = 0.00001;
const RED: [u8; 3] = [255, 0, 0];
const BLUE: [u8; 3] = [0, 0, 255];
const GREEN: [u8; 3] = [0, 255, 0];
const PAGE: [u8; 3] = [255, 255, 255];
/// The window, logical, at scale 1.
const SIZE: (f32, f32) = (120.0, 60.0);
/// Where every source lies and the reader's pane over it.
const AT: (f32, f32) = (10.0, 10.0);
const SIDE: f32 = 40.0;

fn colour(rgb: [u8; 3]) -> Color {
    Color::from_rgb8(rgb[0], rgb[1], rgb[2])
}

fn invert(rgb: [u8; 3]) -> [u8; 3] {
    [255 - rgb[0], 255 - rgb[1], 255 - rgb[2]]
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

fn block(rgb: [u8; 3]) -> El<'static> {
    shape().width(SIDE).height(SIDE).fill(colour(rgb)).into()
}

/// A pane with no content reading `reads` through `invert(1)`.
fn pane(reads: &TextureCache) -> El<'static> {
    layer(space().width(SIDE).height(SIDE))
        .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
        .backdrop(Backdrop::of(reads.clone()))
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

/// A source-owned snapshot read without changing its colour. This is the
/// plain named-Backdrop half of the shared-selection oracle.
fn bright_pane(reads: &TextureCache) -> El<'static> {
    layer(space().width(SIDE).height(SIDE))
        .backdrop_filter(FilterList::new([Filter::Brightness(1.0)]))
        .backdrop(Backdrop::of(reads.clone()).edge(BackdropEdge::Surrounding))
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

/// A source: an opaque block, painted faintly.
fn source(cache: &TextureCache, rgb: [u8; 3]) -> El<'static> {
    Layer::with_cache(cache.clone(), block(rgb))
        .opacity(FAINT)
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

fn source_at(cache: &TextureCache, rgb: [u8; 3], x: f32) -> El<'static> {
    Layer::with_cache(cache.clone(), block(rgb))
        .translate(Vector::new(x, 0.0))
        .opacity(FAINT)
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

/// A source holding, over its right half, a pane reading `reads` through
/// `brightness(0.5)`: a cycle of two of them contracts to a fixed point (two
/// `invert`s would oscillate with period two, which runs on: feedback that does not converge keeps asking).
fn source_reading(
    cache: &TextureCache,
    pane_cache: &TextureCache,
    rgb: [u8; 3],
    reads: &TextureCache,
) -> El<'static> {
    let half = layer(space().width(SIDE / 2.0).height(SIDE))
        .cache(pane_cache.clone())
        .backdrop_filter(FilterList::new([Filter::Brightness(0.5)]))
        .backdrop(Backdrop::of(reads.clone()))
        .filter_quality(FilterQuality::Bilinear);
    Layer::with_cache(
        cache.clone(),
        iced::widget::stack![block(rgb), at(SIDE / 2.0, 0.0, half)],
    )
    .opacity(FAINT)
    .filter_quality(FilterQuality::Bilinear)
    .into()
}

/// Scenes, each an outermost layer at `AT`, in paint order.
fn scenes(layers: Vec<El<'static>>) -> El<'static> {
    iced::widget::Stack::with_children(layers.into_iter().map(|layer| at(AT.0, AT.1, layer))).into()
}

/// Runs `body` with `quality` as this thread's filter quality (a
/// thread-scoped override: tests running in parallel do not see it).
fn with_filter_quality<R>(quality: FilterQuality, body: impl FnOnce() -> R) -> R {
    iced_texture_cache::testing::with_filter_quality(quality, body)
}

/// A window drawn frame by frame.
struct Window {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    /// Whether the last frame's update asked for another.
    asked: bool,
}

impl Window {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            asked: false,
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.frame_at_scale(root, 1.0)
    }

    fn frame_at_scale(&mut self, root: El<'_>, scale: f32) -> Vec<u8> {
        self.frame_sized(root, Size::new(SIZE.0, SIZE.1), scale)
    }

    fn frame_sized(&mut self, root: El<'_>, size: Size, scale: f32) -> Vec<u8> {
        self.frame_sized_with(size, scale, || root)
    }

    fn frame_sized_with<'a>(
        &mut self,
        size: Size,
        scale: f32,
        build: impl FnOnce() -> El<'a>,
    ) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let physical = Size::new(
            (size.width * scale).round() as u32,
            (size.height * scale).round() as u32,
        );
        let target = FrameTarget::new(physical, scale).expect("valid");
        self.renderer.begin_frame(target).expect("not recording");
        let root = build();
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, size, cache, &mut self.renderer);
        let (state, _) = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.asked = matches!(
            state,
            user_interface::State::Updated {
                redraw_request: window::RedrawRequest::NextFrame,
                ..
            }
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

/// The pixel at a logical point of a frame.
fn pixel(shot: &[u8], x: f32, y: f32) -> [u8; 3] {
    let i = ((y as usize) * (SIZE.0 as usize) + x as usize) * 4;
    [shot[i], shot[i + 1], shot[i + 2]]
}

fn pixel_at_scale(shot: &[u8], scale: f32, x: f32, y: f32) -> [u8; 3] {
    let width = (SIZE.0 * scale).round() as usize;
    let i = (((y * scale).floor() as usize) * width + (x * scale).floor() as usize) * 4;
    [shot[i], shot[i + 1], shot[i + 2]]
}

/// The pane's centre.
fn centre(shot: &[u8]) -> [u8; 3] {
    pixel(shot, AT.0 + SIDE / 2.0, AT.1 + SIDE / 2.0)
}

/// What the pane shows over a snapshot of `read` (`None`: no snapshot).
fn shown(read: Option<[u8; 3]>) -> [u8; 3] {
    read.map_or(PAGE, invert)
}

/// Draws `frames` frames of `scene(frame)` and then until the window stops
/// asking (at most `settle` more), returning the shots and whether each
/// frame asked for another.
fn run(
    renderer: fn() -> Renderer,
    frames: usize,
    settle: usize,
    scene: &dyn Fn(usize) -> El<'static>,
) -> (Vec<Vec<u8>>, Vec<bool>) {
    let mut window = Window::new(renderer());
    let mut shots = Vec::new();
    let mut asked = Vec::new();
    for frame in 0..frames + settle {
        if frame >= frames && !window.asked {
            break;
        }
        shots.push(window.frame(scene(frame.min(frames - 1))));
        asked.push(window.asked);
    }
    (shots, asked)
}

/// The source's colour each frame.
fn colours(frame: usize) -> [u8; 3] {
    match frame {
        0..=2 => RED,
        3..=5 => BLUE,
        _ => GREEN,
    }
}

/// The source `S` and its reader `R`, in both orders: every frame alike,
/// byte for byte; the pane shows `S` as the frame before completed it (the
/// page on the first frame); once `S` stops changing the window stops
/// asking, and the picture stays.
fn assert_reversed_order(renderer: fn() -> Renderer) {
    const FRAMES: usize = 9;
    let (s, s2) = (TextureCache::new(), TextureCache::new());
    // A new colour is a paint change, which a layer is told of
    // (`docs/known-issues.md`).
    let changed = |frame: usize| frame > 0 && colours(frame) != colours(frame - 1);
    let source_first = |frame: usize| {
        if changed(frame) {
            s.invalidate();
        }
        scenes(vec![source(&s, colours(frame)), pane(&s)])
    };
    let reader_first = |frame: usize| {
        if changed(frame) {
            s2.invalidate();
        }
        scenes(vec![pane(&s2), source(&s2, colours(frame))])
    };
    let (a, asked_a) = run(renderer, FRAMES, 8, &source_first);
    let (b, asked_b) = run(renderer, FRAMES, 8, &reader_first);
    let mut failures = Vec::new();
    for frame in 0..FRAMES {
        let want = shown(frame.checked_sub(1).map(colours));
        for (order, shots) in [("source first", &a), ("reader first", &b)] {
            let got = centre(&shots[frame]);
            if got != want {
                failures.push(format!(
                    "{order}, frame {frame}: pane {got:?}, want {want:?}"
                ));
            }
        }
        if a[frame] != b[frame] {
            failures.push(format!("frame {frame}: the two orders differ"));
        }
    }
    println!("reversed order: asked {asked_a:?} / {asked_b:?}");
    for (order, asked) in [("source first", &asked_a), ("reader first", &asked_b)] {
        if asked.last() != Some(&false) {
            failures.push(format!("{order}: never stopped asking: {asked:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Frosted and a plain named Backdrop consume exactly the same
/// source-owned boundary version. Neither may substitute the source's live
/// cache, and composition-run routing may not change the temporal choice.
fn assert_frosted_and_backdrop_share_boundary(renderer: fn() -> Renderer) {
    const FRAMES: usize = 5;
    let _runs = CompositionRuns::enabled();
    let exports = iced_texture_cache::testing::transport_exports();
    let frost_source = TextureCache::new();
    let frost_scene = |frame: usize| {
        if frame > 0 && colours(frame) != colours(frame - 1) {
            frost_source.invalidate();
        }
        scenes(vec![
            source(&frost_source, colours(frame)),
            at(
                0.0,
                0.0,
                frosted(frost_source.clone())
                    .filter(Filter::Brightness(1.0))
                    .width(SIDE)
                    .height(SIDE),
            ),
        ])
    };
    let (frosted_frames, _) = run(renderer, FRAMES, 0, &frost_scene);

    let backdrop_source = TextureCache::new();
    let backdrop_scene = |frame: usize| {
        if frame > 0 && colours(frame) != colours(frame - 1) {
            backdrop_source.invalidate();
        }
        scenes(vec![
            source(&backdrop_source, colours(frame)),
            bright_pane(&backdrop_source),
        ])
    };
    let (backdrop_frames, _) = run(renderer, FRAMES, 0, &backdrop_scene);

    for frame in 0..FRAMES {
        let want = frame.checked_sub(1).map_or(PAGE, colours);
        assert_eq!(
            centre(&frosted_frames[frame]),
            want,
            "Frosted frame {frame}"
        );
        assert_eq!(
            centre(&backdrop_frames[frame]),
            want,
            "Backdrop frame {frame}"
        );
        if frosted_frames[frame] != backdrop_frames[frame] {
            let first = frosted_frames[frame]
                .iter()
                .zip(&backdrop_frames[frame])
                .position(|(a, b)| a != b)
                .expect("unequal frames have a first differing byte");
            let pixel = first / 4;
            let at = pixel * 4;
            panic!(
                "the two named readers selected different frame {frame} snapshots at ({}, {}): \
                 Frosted {:?}, Backdrop {:?}",
                pixel % SIZE.0 as usize,
                pixel / SIZE.0 as usize,
                &frosted_frames[frame][at..at + 4],
                &backdrop_frames[frame][at..at + 4],
            );
        }
    }
    assert_eq!(
        iced_texture_cache::testing::transport_exports(),
        exports,
        "same-store Frosted and Backdrop readers need metadata/native views, not host export"
    );
}

fn assert_magnified_snapshot(renderer: fn() -> Renderer) {
    use iced_texture_cache::transform::TransformList;
    for grouped in [false, true] {
        let cache = TextureCache::new();
        let scene = |_| {
            let reader = if grouped {
                bright_pane(&cache)
            } else {
                frosted(cache.clone())
                    .filter(Filter::Brightness(1.0))
                    .width(SIDE)
                    .height(SIDE)
                    .into()
            };
            scenes(vec![
                Layer::with_cache(cache.clone(), block(RED))
                    .transform(TransformList::new().matrix(Affine::with_scale(10_001.0, 10_001.0)))
                    .opacity(FAINT)
                    .into(),
                reader,
            ])
        };
        let (shots, _) = run(renderer, 3, 0, &scene);
        assert_eq!(centre(&shots[0]), PAGE);
        assert_eq!(centre(&shots[2]), RED, "grouped={grouped}");
    }
}

#[test]
fn magnified_snapshot_remains_visible() {
    assert_magnified_snapshot(headless_tiny_skia);
}

#[test]
fn reversed_scene_order_reads_alike() {
    assert_reversed_order(headless_tiny_skia);
}

#[test]
fn absent_frosted_reader_settles_and_resumes_when_visible_or_published() {
    let cache = TextureCache::new();
    let mut window = Window::new(headless_tiny_skia());
    let scene = |opacity, has_source, x| {
        let reader = frosted(cache.clone())
            .filter(Filter::Brightness(1.0))
            .opacity(opacity)
            .width(SIDE)
            .height(SIDE);
        let mut layers = vec![at(x, AT.1, reader)];
        if has_source {
            layers.push(at(AT.0, AT.1, source(&cache, RED)));
        }
        iced::widget::Stack::with_children(layers)
            .width(iced::Length::Fill)
            .height(iced::Length::Fill)
            .into()
    };
    for (opacity, x) in [(0.0, AT.0), (1.0, SIZE.0 + SIDE)] {
        window.frame(scene(opacity, false, x));
        assert!(!window.asked, "an invisible reader needs no bootstrap");
    }
    window.frame(scene(1.0, false, AT.0));
    assert!(window.asked, "the newly visible reader bootstraps");
    for _ in 0..120 {
        window.frame(scene(1.0, false, AT.0));
        assert!(!window.asked, "a stable absent source stays idle");
    }
    let first = window.frame(scene(1.0, true, AT.0));
    assert_eq!(centre(&first), PAGE);
    assert!(window.asked, "the new local source schedules its adoption");
    let published = window.frame(scene(1.0, true, AT.0));
    assert_eq!(centre(&published), RED);
    window.frame(scene(1.0, true, AT.0));
    assert!(!window.asked, "the adopted source is stable");
}

#[test]
fn frosted_and_backdrop_share_boundary_versions() {
    assert_frosted_and_backdrop_share_boundary(headless_tiny_skia);
}

#[test]
fn frosted_and_backdrop_share_partitioned_boundary_versions() {
    let _parts = PartitionedSnapshots::enabled();
    assert_frosted_and_backdrop_share_boundary(headless_tiny_skia);
}

/// A public vertical slice of cross-window transport: a real publishing widget in one renderer
/// and a Frosted/SourceRead consumer in another application window exchange
/// immutable pixels through the transport registry. The explicit mapping is
/// required across renderer stores; no private local-placement shortcut can
/// make this pass.
fn assert_foreign_widgets_import_explicitly_mapped_pixels(
    source_renderer: Renderer,
    reader_renderer: Renderer,
    wait: bool,
    source_first: bool,
) {
    let scope = PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    let source = TextureCache::new();
    let mut source_window = Window::new(source_renderer);
    let mut reader_window = Window::new(reader_renderer);

    let published = || -> El<'static> {
        publishing(
            publisher,
            Layer::with_cache(source.clone(), block(RED)).filter_quality(FilterQuality::Bilinear),
        )
        .into()
    };
    let reader = || -> El<'static> {
        frosted(source.clone())
            .publisher(publisher)
            .mapping(Mapping::at_origin())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(SIDE)
            .height(SIDE)
            .into()
    };

    if !source_first {
        let before_publisher_boundary = reader_window.frame(reader());
        assert_eq!(
            pixel(&before_publisher_boundary, SIDE / 2.0, SIDE / 2.0),
            PAGE
        );
    }
    let _ = source_window.frame(published());
    let first = reader_window.frame(reader());
    assert_eq!(pixel(&first, SIDE / 2.0, SIDE / 2.0), PAGE);

    let _ = source_window.frame(published());
    if wait {
        iced_test::futures::futures::executor::block_on(
            iced_texture_cache::testing::wait_for_publication(&scope, publisher, source.id()),
        );
    }
    let imported = reader_window.frame(reader());
    assert_eq!(pixel(&imported, SIDE / 2.0, SIDE / 2.0), RED);
}

#[test]
fn foreign_widgets_import_explicitly_mapped_pixels() {
    assert_foreign_widgets_import_explicitly_mapped_pixels(
        headless_tiny_skia(),
        headless_tiny_skia(),
        false,
        true,
    );
}

#[test]
fn an_expired_foreign_read_does_not_bind_an_unqualified_reader() {
    let scope = PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    let source = TextureCache::new();
    let unrelated = TextureCache::new();
    let mut source_window = Window::new(headless_tiny_skia());
    let mut visited = Window::new(headless_tiny_skia());
    let mut fresh = Window::new(headless_tiny_skia());
    let published = || -> El<'static> {
        publishing(publisher, Layer::with_cache(source.clone(), block(RED))).into()
    };
    let pane = |source: &TextureCache| {
        frosted(source.clone())
            .mapping(Mapping::at_origin())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(SIDE)
            .height(SIDE)
    };
    let center = |shot: &[u8]| pixel(shot, SIDE / 2.0, SIDE / 2.0);

    source_window.frame(published());
    visited.frame(pane(&unrelated).publisher(publisher).into());
    visited.frame(space().into());

    let exports = iced_texture_cache::testing::transport_exports();
    for _ in 0..3 {
        assert_eq!(center(&visited.frame(pane(&source).into())), PAGE);
        assert_eq!(center(&fresh.frame(pane(&source).into())), PAGE);
        source_window.frame(published());
    }
    assert_eq!(iced_texture_cache::testing::transport_exports(), exports);

    // Even a completed transfer for a different reader cannot make this
    // publisher eligible for the unqualified pane.
    let explicit = || pane(&source).publisher(publisher).into();
    fresh.frame(explicit());
    source_window.frame(published());
    assert_eq!(center(&fresh.frame(explicit())), RED);
    assert_eq!(center(&visited.frame(pane(&source).into())), PAGE);

    let reader_window = scope.publisher(window::Id::unique());
    let joined = || publishing(reader_window, pane(&source)).into();
    visited.frame(joined());
    source_window.frame(published());
    assert_eq!(center(&visited.frame(joined())), RED);
}

/// A source-local S is rooted at the source widget's layout origin, not
/// at the source window. A positioned publisher must therefore still put
/// S(0, 0) at a pane reader's origin under `Mapping::at_origin()`.
#[test]
fn positioned_foreign_widget_maps_its_layout_origin_to_the_pane_origin() {
    let scope = PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    let source = TextureCache::new();
    let mut source_window = Window::new(headless_tiny_skia());
    let mut reader_window = Window::new(headless_tiny_skia());

    let published = || -> El<'static> {
        at(
            48.0,
            12.0,
            publishing(
                publisher,
                Layer::with_cache(source.clone(), block(BLUE))
                    .filter_quality(FilterQuality::Bilinear),
            ),
        )
    };
    let reader = || -> El<'static> {
        frosted(source.clone())
            .publisher(publisher)
            .mapping(Mapping::at_origin())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(SIDE)
            .height(SIDE)
            .into()
    };

    let _ = source_window.frame(published());
    assert_eq!(
        pixel(&reader_window.frame(reader()), SIDE / 2.0, SIDE / 2.0),
        PAGE,
        "the reader has not adopted the publisher's first boundary yet"
    );
    let _ = source_window.frame(published());
    iced_test::futures::futures::executor::block_on(
        iced_texture_cache::testing::wait_for_publication(&scope, publisher, source.id()),
    );
    assert_eq!(
        pixel(&reader_window.frame(reader()), SIDE / 2.0, SIDE / 2.0),
        BLUE,
        "Pane at_origin maps the source layout origin, independent of source-window placement"
    );
}

/// A context snapshot is stored from the projected overflow's corner, but
/// public S is rooted at the context root's layout box. Those are different
/// when a projected member extends before the box, and neither the source's
/// window position nor that overflow may redefine `Mapping::at_origin()`.
#[test]
fn positioned_context_maps_its_root_box_origin_not_projected_overflow() {
    let (source, member) = (TextureCache::new(), TextureCache::new());
    let mut window = Window::new(headless_tiny_skia());
    let scene = |x| -> El<'static> {
        let overflow = Layer::with_cache(
            member.clone(),
            shape().width(8.0).height(8.0).fill(colour(BLUE)),
        )
        .translate(Vector::new(-20.0, 12.0))
        .transform(iced_texture_cache::transform::TransformList::new().translate_z(30.0))
        .filter_quality(FilterQuality::Bilinear);
        let context = Layer::with_cache(source.clone(), iced::widget::stack![block(RED), overflow])
            .perspective(100.0)
            .transform_style(iced_animate::transform::scene::TransformStyle::Preserve3d)
            .filter_quality(FilterQuality::Bilinear);
        let reader: El<'static> = frosted(source.clone())
            .mapping(Mapping::at_origin())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(SIDE)
            .height(SIDE)
            .into();
        scenes(vec![at(x, 12.0, context), reader])
    };

    let _ = window.frame(scene(48.0));
    let _ = window.frame(scene(48.0));
    let adopted = window.frame(scene(48.0));
    assert_eq!(
        pixel(&adopted, AT.0 + 1.0, AT.1 + 18.0),
        RED,
        "S(1,18) addresses the red root box, not blue overflow before S(0,0)"
    );

    let before = iced_texture_cache::testing::snapshot_version(&window.renderer, &source)
        .expect("the positioned context has a completed snapshot");
    let _ = window.frame(scene(68.0));
    let moved = window.frame(scene(68.0));
    let after = iced_texture_cache::testing::snapshot_version(&window.renderer, &source)
        .expect("the moved context remains published");
    assert_eq!(after.0, before.0, "the renderer generation is stable");
    assert_eq!(
        after.1, before.1,
        "moving the context root box without parent perspective keeps Vc"
    );
    assert_eq!(after.2, before.2 + 1, "one root-box move advances Vp");
    assert_eq!(
        pixel(&moved, AT.0 + 1.0, AT.1 + 18.0),
        RED,
        "at_origin stays rooted at the moved context's layout box"
    );
}

#[test]
fn foreign_widgets_freeze_each_windows_own_boundary_in_reverse_order() {
    assert_foreign_widgets_import_explicitly_mapped_pixels(
        headless_tiny_skia(),
        headless_tiny_skia(),
        false,
        false,
    );
}

#[test]
fn unqualified_reader_selects_remaining_source_while_both_windows_stay_open() {
    let scope = PublicationScope::new();
    let red = scope.publisher(window::Id::unique());
    let blue = scope.publisher(window::Id::unique());
    let reader = scope.publisher(window::Id::unique());
    let source = TextureCache::new();
    let mut red_window = Window::new(headless_tiny_skia());
    let mut blue_window = Window::new(headless_tiny_skia());
    let mut reader_window = Window::new(headless_tiny_skia());
    let published = |id, rgb| publishing(id, Layer::with_cache(source.clone(), block(rgb))).into();
    let mut read = || {
        let pane = frosted(source.clone())
            .mapping(Mapping::at_origin())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(SIDE)
            .height(SIDE);
        pixel(
            &reader_window.frame(publishing(reader, pane).into()),
            10.0,
            10.0,
        )
    };

    red_window.frame(published(red, RED));
    blue_window.frame(published(blue, BLUE));
    read();
    red_window.frame(published(red, RED));
    blue_window.frame(published(blue, BLUE));
    assert_eq!(read(), PAGE, "two completed sources are ambiguous");

    blue_window.frame(publishing(blue, layer(block(GREEN))).into());
    blue_window.frame(publishing(blue, layer(block(GREEN))).into());
    assert_eq!(
        read(),
        RED,
        "only the red window still publishes this source"
    );
}

/// Two live stores claiming one explicit publisher are ambiguous in
/// either draw order. Closing one store makes the sole survivor eligible;
/// recreating another store makes the source ambiguous again, and closing
/// the old survivor lets the recreated publisher complete normally. The
/// same public source handle never acts as a process-global last writer.
#[test]
fn foreign_widget_claims_close_recreate_and_resolve_without_order_winners() {
    fn run(reverse: bool) {
        let scope = PublicationScope::new();
        let publisher = scope.publisher(window::Id::unique());
        let source = TextureCache::new();
        let mut red_window = Window::new(headless_tiny_skia());
        let mut blue_window = Window::new(headless_tiny_skia());
        let mut reader_window = Window::new(headless_tiny_skia());
        let published = |rgb| -> El<'static> {
            publishing(
                publisher,
                Layer::with_cache(source.clone(), block(rgb))
                    .filter_quality(FilterQuality::Bilinear),
            )
            .into()
        };
        let reader = || -> El<'static> {
            frosted(source.clone())
                .publisher(publisher)
                .mapping(Mapping::at_origin())
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(SIDE)
                .height(SIDE)
                .into()
        };

        if reverse {
            let _ = blue_window.frame(published(BLUE));
            let _ = red_window.frame(published(RED));
        } else {
            let _ = red_window.frame(published(RED));
            let _ = blue_window.frame(published(BLUE));
        }
        assert_eq!(
            pixel(&reader_window.frame(reader()), SIDE / 2.0, SIDE / 2.0),
            PAGE,
            "two claims are ambiguous, never ordered"
        );
        let _ = reader_window.frame(reader());
        assert!(!reader_window.asked, "stable ambiguity stays idle");

        drop(red_window);
        assert_eq!(
            pixel(&reader_window.frame(reader()), SIDE / 2.0, SIDE / 2.0),
            PAGE,
            "the newly sole publisher has not completed a demanded boundary"
        );
        let _ = blue_window.frame(published(BLUE));
        assert_eq!(
            pixel(&reader_window.frame(reader()), SIDE / 2.0, SIDE / 2.0),
            BLUE,
            "the sole surviving publisher is selected"
        );

        let mut recreated = Window::new(headless_tiny_skia());
        let _ = recreated.frame(published(GREEN));
        assert_eq!(
            pixel(&reader_window.frame(reader()), SIDE / 2.0, SIDE / 2.0),
            PAGE,
            "a recreated second claim is ambiguous before or after pixels complete"
        );
        drop(blue_window);
        assert_eq!(
            pixel(&reader_window.frame(reader()), SIDE / 2.0, SIDE / 2.0),
            PAGE,
            "the recreated publisher first acquires its own demand"
        );
        let _ = recreated.frame(published(GREEN));
        assert_eq!(
            pixel(&reader_window.frame(reader()), SIDE / 2.0, SIDE / 2.0),
            GREEN,
            "the recreated sole publisher never revives the closed store"
        );
    }

    run(false);
    run(true);
}

/// Publisher and reader devices can have different texture limits.
/// The source is exported once as a 96-texel whole image, then the receiver
/// is limited to 64 texels and must import a coherent two-part snapshot
/// instead of silently treating the source as unavailable.
#[test]
fn a_foreign_whole_snapshot_is_repartitioned_for_a_smaller_receiver() {
    struct RestoreLimit;
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            iced_texture_cache::testing::simulate_transfer_texture_size(None);
        }
    }

    let scope = PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    let source = TextureCache::new();
    let mut source_window = Window::new(headless_tiny_skia());
    let mut whole_reader = Window::new(headless_tiny_skia());
    let mut limited_reader = Window::new(headless_tiny_skia());
    let published = || -> El<'static> {
        let blue: El<'static> = shape()
            .width(96.0)
            .height(24.0)
            .fill(Color::from_rgba8(0, 0, 255, 0.4))
            .into();
        let red: El<'static> = shape()
            .width(40.5)
            .height(24.0)
            .fill(Color::from_rgba8(255, 0, 0, 0.5))
            .into();
        let green: El<'static> = shape()
            .width(30.0)
            .height(24.0)
            .fill(Color::from_rgba8(0, 255, 0, 0.25))
            .into();
        let picture =
            iced::widget::Stack::with_children([blue, at(20.25, 0.0, red), at(47.25, 0.0, green)]);
        publishing(
            publisher,
            Layer::with_cache(source.clone(), picture).filter_quality(FilterQuality::Bilinear),
        )
        .into()
    };
    let reader = || -> El<'static> {
        frosted(source.clone())
            .publisher(publisher)
            .mapping(Mapping::with_translation(Vector::new(0.25, 0.5)))
            .radius(2.25)
            .filter(FilterList::new([Filter::Brightness(0.85)]))
            .width(96.0)
            .height(24.0)
            .into()
    };

    // Establish the publisher claim, then let both reader stores acquire a
    // demand before the next source boundary captures the same whole image.
    let _ = source_window.frame(published());
    assert_eq!(pixel(&whole_reader.frame(reader()), 48.0, 12.0), PAGE);
    assert_eq!(pixel(&limited_reader.frame(reader()), 48.0, 12.0), PAGE);
    let _ = source_window.frame(published());
    let reference = whole_reader.frame(reader());
    let imports = iced_texture_cache::testing::transport_imports();
    let _restore = RestoreLimit;
    iced_texture_cache::testing::simulate_transfer_texture_size(Some(64));
    let imported = limited_reader.frame(reader());

    assert_eq!(
        iced_texture_cache::testing::transport_imports() - imports,
        2,
        "the receiver uploads two bounded children, not the oversized whole"
    );
    if imported != reference {
        let first = imported
            .iter()
            .zip(&reference)
            .position(|(actual, expected)| actual != expected)
            .expect("different frames have a first differing byte");
        let at = first / 4 * 4;
        panic!(
            "receiver repartition changed pixel ({}, {}): actual {:?}, whole {:?}",
            first / 4 % SIZE.0 as usize,
            first / 4 / SIZE.0 as usize,
            &imported[at..at + 4],
            &reference[at..at + 4],
        );
    }
}

/// The exported Vp is the OR of every live reader, but each reader
/// normalizes the adopted version for its own mapping. An explicit reader
/// must not reject coherent pixels because a sibling `AsDrawn` reader asked
/// for placement metadata, in either tree order.
fn assert_mixed_local_mapping_readers(reverse: bool) {
    let source_cache = TextureCache::new();
    let scene = |_| {
        let explicit: El<'static> = frosted(source_cache.clone())
            .mapping(Mapping::at_origin())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(20.0)
            .height(20.0)
            .into();
        let as_drawn: El<'static> = frosted(source_cache.clone())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(20.0)
            .height(20.0)
            .into();
        let mut readers = vec![at(40.0, 10.0, explicit), at(10.0, 10.0, as_drawn)];
        if reverse {
            readers.reverse();
        }
        let mut children: Vec<El<'static>> = vec![space().width(SIZE.0).height(SIZE.1).into()];
        children.extend(readers);
        children.push(at(10.0, 10.0, source(&source_cache, RED)));
        iced::widget::Stack::with_children(children).into()
    };
    let (frames, _) = run(headless_tiny_skia, 3, 0, &scene);
    for (x, label) in [(50.0, "explicit"), (20.0, "AsDrawn")] {
        assert_eq!(
            pixel(&frames[2], x, 20.0),
            RED,
            "{label} reader lost the shared coherent publication"
        );
    }
}

#[test]
fn explicit_and_as_drawn_local_readers_share_vc_vp_in_both_orders() {
    assert_mixed_local_mapping_readers(false);
    assert_mixed_local_mapping_readers(true);
}

/// The same aggregate-placement rule across stores. Desktop needs Vp while
/// the explicit reader ignores it; both are bound before the publisher's
/// next boundary, and reversing tree order cannot change either read.
fn assert_mixed_foreign_mapping_readers(reverse: bool) {
    let scope = PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    let source_cache = TextureCache::new();
    let mut source_window = Window::new(headless_tiny_skia());
    let mut reader_window = Window::new(headless_tiny_skia());
    // The source's authored layout box begins away from its window origin;
    // `x` is an independent composite placement change. Explicit Pane
    // mapping must ignore both, while Desktop follows both and only `x`
    // advances Vp.
    let published = |x| -> El<'static> {
        at(
            48.0,
            12.0,
            publishing(publisher, source_at(&source_cache, RED, x)),
        )
    };
    let readers = || -> El<'static> {
        let explicit: El<'static> = frosted(source_cache.clone())
            .publisher(publisher)
            .mapping(Mapping::at_origin())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(20.0)
            .height(20.0)
            .into();
        let desktop: El<'static> = frosted(source_cache.clone())
            .publisher(publisher)
            .mapping(SourceMapping::Desktop(DesktopOrigins {
                source: Point::ORIGIN,
                reader: Point::ORIGIN,
            }))
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(20.0)
            .height(20.0)
            .into();
        let mut readers = vec![at(0.0, 0.0, explicit), at(48.0, 12.0, desktop)];
        if reverse {
            readers.reverse();
        }
        let mut children: Vec<El<'static>> = vec![space().width(SIZE.0).height(SIZE.1).into()];
        children.extend(readers);
        iced::widget::Stack::with_children(children).into()
    };

    let exports = iced_texture_cache::testing::transport_exports();
    let _ = source_window.frame(published(0.0));
    let first = reader_window.frame(readers());
    assert_eq!(pixel(&first, 10.0, 10.0), PAGE);
    let _ = source_window.frame(published(0.0));
    let adopted = reader_window.frame(readers());
    assert_eq!(pixel(&adopted, 10.0, 10.0), RED, "explicit reader");
    assert_eq!(pixel(&adopted, 58.0, 22.0), RED, "Desktop reader");
    assert_eq!(
        iced_texture_cache::testing::transport_exports() - exports,
        1,
        "the first foreign interest exports the existing Vc without a source mutation"
    );

    let before =
        iced_texture_cache::testing::snapshot_version(&source_window.renderer, &source_cache)
            .expect("the source has a completed snapshot");
    let imports = iced_texture_cache::testing::transport_imports();
    let _ = source_window.frame(published(30.0));
    let _ = source_window.frame(published(30.0));
    let after =
        iced_texture_cache::testing::snapshot_version(&source_window.renderer, &source_cache)
            .expect("the moved source remains published");
    let moved = reader_window.frame(readers());

    assert_eq!(after.0, before.0, "the renderer generation is stable");
    assert_eq!(after.1, before.1, "unchanged projected pixels keep Vc");
    assert_eq!(after.2, before.2 + 1, "one move advances local Vp once");
    assert_eq!(pixel(&moved, 10.0, 10.0), RED, "explicit reader");
    assert_eq!(
        pixel(&moved, 58.0, 22.0),
        PAGE,
        "Desktop reader follows the moved placement"
    );
    assert_eq!(
        iced_texture_cache::testing::transport_imports(),
        imports,
        "placement changes reuse the already imported Vc for both readers"
    );
    assert_eq!(
        iced_texture_cache::testing::transport_exports() - exports,
        1,
        "a Vp-only change reuses the previously transported immutable pixels"
    );
}

fn assert_desktop_window_scale(make_renderer: impl Fn() -> Renderer) {
    let scope = PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    let source = TextureCache::new();
    let reader = TextureCache::new();
    let mut producer = Window::new(make_renderer());
    let mut consumer = Window::new(make_renderer());
    let publish = |factor| {
        publishing(
            publisher,
            at(
                30.0,
                10.0,
                Layer::with_cache(source.clone(), block(RED)).supersample(factor),
            ),
        )
        .into()
    };
    let read = |nested| {
        let mapping = SourceMapping::Desktop(DesktopOrigins {
            source: Point::ORIGIN,
            reader: Point::ORIGIN,
        });
        if nested {
            let member = layer(space().width(SIZE.0).height(SIZE.1))
                .backdrop_filter(FilterList::new([Filter::Brightness(1.0)]))
                .backdrop(
                    Backdrop::of(source.clone())
                        .publisher(publisher)
                        .mapping(mapping),
                );
            Layer::with_cache(reader.clone(), member)
                // Place the member in a group surface while preserving opaque red bytes.
                .opacity(1.0 - FAINT)
                .supersample(2.0)
                .into()
        } else {
            frosted(source.clone())
                .publisher(publisher)
                .mapping(mapping)
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(SIZE.0)
                .height(SIZE.1)
                .into()
        }
    };
    for (factor, nested, source_dpi, reader_dpi) in [
        (1.0, false, 1.0, 1.0),
        (2.0, false, 1.0, 1.0),
        (1.0, true, 1.0, 1.0),
        (1.0, true, 2.0, 1.5),
    ] {
        for _ in 0..4 {
            producer.frame_at_scale(publish(factor), source_dpi);
            consumer.frame_at_scale(read(nested), reader_dpi);
        }
        let shot = consumer.frame_at_scale(read(nested), reader_dpi);
        let ratio = source_dpi / reader_dpi;
        for (x, expected) in [(25.0, PAGE), (35.0, RED), (65.0, RED), (75.0, PAGE)] {
            assert_eq!(
                pixel_at_scale(&shot, reader_dpi, x * ratio, 15.0 * ratio),
                expected,
                "x={x}, supersample={factor}, nested={nested}, DPI={source_dpi}/{reader_dpi}"
            );
        }
    }
    // The first boundary after a monitor change still publishes the frame
    // completed on the old monitor. Keep the source's texel density at 2.
    producer.frame_at_scale(publish(2.0), 1.0);
    let previous = consumer.frame_at_scale(read(true), 1.5);
    assert_eq!(pixel_at_scale(&previous, 1.5, 35.0, 15.0), PAGE);
    producer.frame_at_scale(publish(2.0), 1.0);
    iced_test::futures::futures::executor::block_on(
        iced_texture_cache::testing::wait_for_publication(&scope, publisher, source.id()),
    );
    let current = consumer.frame_at_scale(read(true), 1.5);
    assert_eq!(pixel_at_scale(&current, 1.5, 35.0, 15.0), RED);
}

#[test]
fn desktop_placement_uses_window_dpi_through_supersampled_recordings() {
    assert_desktop_window_scale(headless_tiny_skia);
}

/// A cached Frosted records in its owner's padded texture. When the owner
/// or an ancestor moves, only the plane that baked the window read is stale.
fn assert_cached_desktop_reader(make_renderer: impl Fn() -> Renderer) {
    use iced_animate::transform::scene::TransformStyle;

    let scope = PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    let source = TextureCache::new();
    let reader = TextureCache::new();
    let outer = TextureCache::new();
    let mut producer = Window::new(make_renderer());
    let mut consumer = Window::new(make_renderer());
    let publish = || {
        publishing(
            publisher,
            at(30.0, 10.0, Layer::with_cache(source.clone(), block(RED))),
        )
        .into()
    };
    let read = |style, shift, inner_shift| {
        let pane = frosted(source.clone())
            .publisher(publisher)
            .mapping(SourceMapping::Desktop(DesktopOrigins {
                source: Point::ORIGIN,
                reader: Point::ORIGIN,
            }))
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(90.0)
            .height(45.0);
        let inner = Layer::with_cache(reader.clone(), pane)
            .translate(Vector::new(inner_shift, 0.0))
            .supersample(2.0);
        if let Some(style) = style {
            Layer::with_cache(outer.clone(), at(4.0, 3.0, inner))
                .transform_style(style)
                .scale(1.25)
                .translate(Vector::new(shift, 0.0))
                .into()
        } else {
            inner.into()
        }
    };
    for style in [
        None,
        Some(TransformStyle::Flat),
        Some(TransformStyle::Preserve3d),
    ] {
        for _ in 0..5 {
            producer.frame(publish());
            consumer.frame(read(style, 0.0, 0.0));
        }
        let outer_records = outer.record_count();
        for (shift, inner_shift) in [(0.0, 0.0), (0.0, 12.0), (10.0, 12.0), (10.0, 2.0)] {
            let frame = || read(style, shift, inner_shift);
            let shot = consumer.frame(frame());
            for (x, expected) in [(26.0, PAGE), (35.0, RED), (65.0, RED), (75.0, PAGE)] {
                assert_eq!(
                    pixel(&shot, x, 15.0),
                    expected,
                    "x={x}, style={style:?}, offsets={shift}/{inner_shift}"
                );
            }
            let records = reader.record_count();
            let _ = consumer.frame(frame());
            assert_eq!(
                reader.record_count(),
                records,
                "unchanged placement style={style:?} offsets={shift}/{inner_shift}"
            );
            assert_eq!(
                outer.record_count(),
                outer_records,
                "the outer own plane is reusable"
            );
            assert!(!consumer.asked, "settled reader");
        }
    }
    for _ in 0..5 {
        producer.frame_at_scale(publish(), 2.0);
        consumer.frame_at_scale(read(Some(TransformStyle::Flat), 10.0, 2.0), 1.5);
    }
    let shot = consumer.frame_at_scale(read(Some(TransformStyle::Flat), 10.0, 2.0), 1.5);
    for (x, expected) in [(35.0, PAGE), (45.0, RED), (85.0, RED), (98.0, PAGE)] {
        assert_eq!(
            pixel_at_scale(&shot, 1.5, x, 20.0),
            expected,
            "mixed DPI at x={x}"
        );
    }
}

#[test]
fn cached_desktop_reader_tracks_its_window_placement() {
    assert_cached_desktop_reader(headless_tiny_skia);
}

#[test]
fn cached_desktop_reader_places_each_tile_in_the_window() {
    use iced_texture_cache::testing::tile_work;

    let _tiles = ForcedTiles::enabled();
    let scope = PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    let source = TextureCache::new();
    let reader = TextureCache::new();
    let mut producer = Window::new(headless_tiny_skia());
    let mut consumer = Window::new(headless_tiny_skia());
    let size = Size::new(600.0, 55.0);
    let read = |shift| {
        let pane = frosted(source.clone())
            .publisher(publisher)
            .mapping(SourceMapping::Desktop(DesktopOrigins {
                source: Point::ORIGIN,
                reader: Point::ORIGIN,
            }))
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(580.0)
            .height(45.0);
        Layer::with_cache(reader.clone(), pane)
            .supersample(2.0)
            .translate(Vector::new(shift, 0.0))
            .into()
    };
    for _ in 0..5 {
        let published = publishing(
            publisher,
            at(505.0, 5.0, Layer::with_cache(source.clone(), block(RED))),
        );
        producer.frame_sized(published.into(), size, 1.0);
        consumer.frame_sized(read(0.0), size, 1.0);
    }
    let before = tile_work().1;
    let shot = consumer.frame_sized(read(12.0), size, 1.0);
    assert!(tile_work().1 >= before + 2);
    for (x, expected) in [(499, PAGE), (510, RED), (530, RED), (550, PAGE)] {
        let first = (600 * 15 + x) * 4;
        assert_eq!(shot[first..first + 3], expected, "x={x}");
    }
    let recorded = tile_work().1;
    consumer.frame_sized(read(12.0), size, 1.0);
    assert_eq!(tile_work().1, recorded);
}

#[test]
fn explicit_and_desktop_foreign_readers_share_vc_vp_in_both_orders() {
    assert_mixed_foreign_mapping_readers(false);
    assert_mixed_foreign_mapping_readers(true);
}

#[test]
fn returning_foreign_reader_adopts_the_current_source() {
    let scope = PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    let source = TextureCache::new();
    let mut producer = Window::new(headless_tiny_skia());
    let mut consumer = Window::new(headless_tiny_skia());
    let publish = |color| -> El<'static> {
        publishing(
            publisher,
            Layer::with_cache(source.clone(), block(color)).filter_quality(FilterQuality::Bilinear),
        )
        .into()
    };
    let read = || -> El<'static> {
        frosted(source.clone())
            .publisher(publisher)
            .mapping(Mapping::at_origin())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(SIDE)
            .height(SIDE)
            .into()
    };
    for color in [RED, BLUE, RED, BLUE] {
        source.invalidate();
        for _ in 0..4 {
            producer.frame(publish(color));
            consumer.frame(read());
        }
    }
    assert_eq!(pixel(&consumer.frame(read()), SIDE / 2.0, SIDE / 2.0), BLUE);
    let before =
        iced_texture_cache::testing::snapshot_version(&producer.renderer, &source).unwrap();

    consumer.frame(space().into());
    source.invalidate();
    for _ in 0..8 {
        producer.frame(publish(GREEN));
    }
    assert!(iced_texture_cache::testing::snapshot_version(&producer.renderer, &source).is_none());
    consumer.frame(read());
    producer.frame(publish(GREEN));
    assert_eq!(
        pixel(&consumer.frame(read()), SIDE / 2.0, SIDE / 2.0),
        GREEN
    );
    let after = iced_texture_cache::testing::snapshot_version(&producer.renderer, &source).unwrap();
    assert_eq!(after.0, before.0);
    assert!(after.1 > before.1 && after.2 > before.2);
}

#[test]
fn removing_a_foreign_backdrop_releases_its_lease_on_a_retained_layer() {
    let scope = PublicationScope::new();
    let publisher = scope.publisher(window::Id::unique());
    let source = TextureCache::new();
    let layer_cache = TextureCache::new();
    let mut producer = Window::new(headless_tiny_skia());
    let mut consumer = Window::new(headless_tiny_skia());
    let publish = || -> El<'static> {
        publishing(publisher, Layer::with_cache(source.clone(), block(RED))).into()
    };
    let layer = |reading| -> El<'static> {
        let layer = Layer::with_cache(layer_cache.clone(), space().width(SIDE).height(SIDE));
        if reading {
            layer
                .backdrop_filter(FilterList::new([Filter::Brightness(1.0)]))
                .backdrop(
                    Backdrop::of(source.clone())
                        .publisher(publisher)
                        .mapping(Mapping::at_origin()),
                )
                .into()
        } else {
            layer.into()
        }
    };
    producer.frame(publish());
    consumer.frame(layer(true));
    producer.frame(publish());
    assert_eq!(
        pixel(&consumer.frame(layer(true)), SIDE / 2.0, SIDE / 2.0),
        RED
    );
    consumer.frame(layer(false));
    for _ in 0..4 {
        producer.frame(publish());
    }
    assert!(iced_texture_cache::testing::snapshot_version(&producer.renderer, &source).is_none());
}

const WINDOW_LATTICE_SOURCE: Size = Size::new(96.0, 32.0);

fn window_lattice_content() -> El<'static> {
    let background: El<'static> = shape()
        .width(WINDOW_LATTICE_SOURCE.width)
        .height(WINDOW_LATTICE_SOURCE.height)
        .fill(Color::from_rgb8(0, 0, 255))
        .into();
    let translucent: El<'static> = shape()
        .width(WINDOW_LATTICE_SOURCE.width)
        .height(WINDOW_LATTICE_SOURCE.height)
        .fill(Color::from_rgba8(255, 0, 0, 0.5))
        .into();
    iced::widget::Stack::with_children([background, translucent]).into()
}

fn window_lattice_scene(source: &TextureCache) -> El<'static> {
    let source_plane = Layer::with_cache(source.clone(), window_lattice_content())
        .opacity(FAINT)
        .filter_quality(FilterQuality::Bilinear);
    let pane = frosted(source.clone())
        .radius(3.25)
        .border_radius(5.0)
        .width(WINDOW_LATTICE_SOURCE.width)
        .height(WINDOW_LATTICE_SOURCE.height);
    iced::widget::Stack::with_children([at(10.25, 10.50, source_plane), at(10.75, 10.25, pane)])
        .into()
}

fn render_window_lattice(
    renderer: fn() -> Renderer,
    tiling: SnapshotTiling,
    reverse: bool,
) -> (Vec<Vec<u8>>, usize) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            reverse_snapshot_windows(false);
            snapshot_tiling(SnapshotTiling::Auto);
        }
    }
    let _reset = Reset;
    snapshot_tiling(tiling);
    reverse_snapshot_windows(reverse);
    let source = TextureCache::new();
    let mut window = Window::new(renderer());
    let shots = (0..3)
        .map(|_| window.frame(window_lattice_scene(&source)))
        .collect::<Vec<_>>();
    let windows = iced_texture_cache::testing::hold_snapshot(&window.renderer, &source).len();
    (shots, windows)
}

/// Immutable snapshot windows are only storage partitions. A
/// translucent source is first composited once in source space, then one
/// coherent blur crosses every window seam at a fractional source/reader
/// phase. Changing one whole texture into actual 64-pixel windows must not
/// double-blend their overlapping gutters or clip the pane/filter reach.
fn assert_snapshot_windows_are_one_filter_lattice(
    renderer: fn() -> Renderer,
    encoded_expected: Option<[u8; 3]>,
) {
    // The source's authored alpha blend is stored in the backend's native
    // compositing space before glass reads it: encoded-space on TinySkia,
    // linear-light on WGPU. Render that ordinary store independently, so
    // the multipart oracle does not bake one backend's encoding into the
    // other's expected bytes.
    let ordinary = Window::new(renderer()).frame(at(10.75, 10.25, window_lattice_content()));
    let expected_store = pixel(&ordinary, 74.0, 25.0);
    if let Some(encoded_expected) = encoded_expected {
        assert_eq!(expected_store, encoded_expected);
    }

    let (whole, whole_windows) = render_window_lattice(renderer, SnapshotTiling::Whole, false);
    let (parts, part_windows) = render_window_lattice(
        renderer,
        SnapshotTiling::Tiles {
            side: 64,
            reuse: false,
        },
        false,
    );
    let (reversed, reversed_windows) = render_window_lattice(
        renderer,
        SnapshotTiling::Tiles {
            side: 64,
            reuse: false,
        },
        true,
    );
    assert_eq!(whole_windows, 1, "the control must be one snapshot texture");
    assert!(
        part_windows >= 2,
        "96x32 source at side 64 must publish actual windows, got {part_windows}"
    );
    assert_eq!(reversed_windows, part_windows);
    for frame in 1..3 {
        if parts[frame] != whole[frame] {
            let first = parts[frame]
                .iter()
                .zip(&whole[frame])
                .position(|(part, whole)| part != whole)
                .expect("unequal frames have a first differing byte");
            let pixel = first / 4;
            let at = pixel * 4;
            panic!(
                "snapshot partition changed frame {frame} at ({}, {}): parts {:?}, whole {:?}",
                pixel % SIZE.0 as usize,
                pixel / SIZE.0 as usize,
                &parts[frame][at..at + 4],
                &whole[frame][at..at + 4],
            );
        }
        assert_eq!(
            reversed[frame], parts[frame],
            "reversing immutable storage windows changed frame {frame}"
        );
        // A constant Gaussian preserves the independently stored source;
        // x=74 crosses the first 64-texel window seam under the half-pixel
        // relative phase.
        assert_eq!(pixel(&parts[frame], 74.0, 25.0), expected_store);
        // The authored rounded pane does not paint outside its box or its
        // top-left corner; the source's deliberately sub-step on-screen
        // opacity leaves the white destination unchanged there.
        assert_eq!(pixel(&parts[frame], 10.0, 10.0), PAGE);
        assert_eq!(pixel(&parts[frame], 107.0, 25.0), PAGE);
    }
}

#[test]
fn snapshot_windows_are_one_filter_lattice() {
    // TinySkia stores this authored source-over in encoded byte space:
    // alpha 128 red over opaque blue is R=128, B=127.
    assert_snapshot_windows_are_one_filter_lattice(headless_tiny_skia, Some([128, 0, 127]));
}

/// A 32-source-texel footprint is integrated as a box for every
/// reader quality. Nearest would choose a black centre texel; the exact
/// footprint contains ten texels of an opaque period-four red stripe and
/// twenty-four opaque black texels, so the independent encoded-storage
/// result is red 64. The 52-texel source and explicit `(14, 14)` input origin
/// pad the filter's input reach and align both selected mip levels; every
/// 32-texel phase has the same integral. This
/// footprint selects a stored mip and
/// crosses several 10-texel snapshot parts.
#[test]
fn minifying_named_snapshot_uses_one_exact_footprint_across_parts() {
    assert_minifying_named_snapshot_uses_one_exact_footprint_across_parts(headless_tiny_skia);
}

#[test]
#[cfg(feature = "wgpu")]
#[ignore = "needs a GPU adapter"]
fn minifying_named_snapshot_uses_one_exact_gpu_footprint_across_parts() {
    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu(192)
    }
    assert_minifying_named_snapshot_uses_one_exact_footprint_across_parts(headless_wgpu);
}

fn assert_minifying_named_snapshot_uses_one_exact_footprint_across_parts(
    renderer: fn() -> Renderer,
) {
    let _runs = CompositionRuns::enabled();
    let render = |tiling| {
        snapshot_tiling(tiling);
        let source = TextureCache::new();
        let scene = |_| {
            let black: El<'static> = shape().width(52.0).height(52.0).fill(Color::BLACK).into();
            let mut stripes = vec![black];
            for x in (0..52).step_by(4) {
                let red: El<'static> = shape().width(1.0).height(52.0).fill(colour(RED)).into();
                stripes.push(at(x as f32, 0.0, red));
            }
            let picture =
                Layer::with_cache(source.clone(), iced::widget::Stack::with_children(stripes))
                    .opacity(FAINT)
                    .filter_quality(FilterQuality::Snap);
            let mapping = Mapping::new(Homography::from(Affine::new(
                32.0, 0.0, 0.0, 32.0, 14.0, 14.0,
            )))
            .expect("the reader-to-source map is invertible");
            let reader = frosted(source.clone())
                .mapping(mapping)
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(1.0)
                .height(1.0);
            iced::widget::Stack::with_children([
                space().width(SIZE.0).height(SIZE.1).into(),
                at(80.0, 10.0, reader),
                at(10.0, 10.0, picture),
            ])
            .into()
        };
        let (frames, _) = with_filter_quality(FilterQuality::Snap, || run(renderer, 3, 0, &scene));
        pixel(frames.last().expect("three frames"), 80.0, 10.0)
    };

    let whole = render(SnapshotTiling::Whole);
    let parts = render(SnapshotTiling::Tiles {
        side: 10,
        reuse: false,
    });
    snapshot_tiling(SnapshotTiling::Auto);
    assert!(
        whole[0] > whole[1] && whole[1] == whole[2],
        "minified striped snapshot must preserve red dominance via mipmaps: {whole:?}"
    );
    assert_eq!(parts, whole);
}

/// Minification is selected per destination pixel, not per
/// plane.  This projective two-pixel reader maps the left pixel to
/// `14.5..15+1/6` (a point reconstruction) and the right pixel to
/// `15+1/6..16.5` (an exact box footprint).  Texels 14 and 16 are red.  The
/// left centre is in texel 14 and must stay point-red; incorrectly applying
/// its area footprint would mix in black.  The right centre is in black
/// texel 15, while its projective box includes the right half of red texel
/// 16.  Its source-space trapezoid weights that red part by exactly 27/64,
/// whose native encoded average is 108.  The result is independent of the
/// immutable snapshot's physical partitioning.
#[test]
fn mixed_point_and_minified_named_snapshot_selects_per_pixel() {
    assert_mixed_point_and_minified_named_snapshot_selects_per_pixel(headless_tiny_skia);
}

#[test]
#[cfg(feature = "wgpu")]
#[ignore = "needs a GPU adapter"]
fn mixed_point_and_minified_named_snapshot_selects_per_pixel_on_gpu() {
    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu(192)
    }
    assert_mixed_point_and_minified_named_snapshot_selects_per_pixel(headless_wgpu);
}

fn assert_mixed_point_and_minified_named_snapshot_selects_per_pixel(renderer: fn() -> Renderer) {
    let _runs = CompositionRuns::enabled();
    let render = |tiling, width| {
        snapshot_tiling(tiling);
        let source = TextureCache::new();
        let scene = |_| {
            let black: El<'static> = shape().width(52.0).height(52.0).fill(Color::BLACK).into();
            let red =
                || -> El<'static> { shape().width(1.0).height(52.0).fill(colour(RED)).into() };
            let picture = Layer::with_cache(
                source.clone(),
                iced::widget::stack![black, at(14.0, 0.0, red()), at(16.0, 0.0, red())],
            )
            .opacity(FAINT)
            .filter_quality(FilterQuality::Snap);
            // sx = 14.5 + 0.5*x/(1 - x/4).  sy has the same projective
            // denominator but only a 0.1-texel vertical footprint.
            let mapping = Mapping::new(Homography::new([
                -3.125, 0.0, 14.5, -3.5, 0.1, 14.0, -0.25, 0.0, 1.0,
            ]))
            .expect("the reader-to-source map is invertible");
            let reader = frosted(source.clone())
                .mapping(mapping)
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(width)
                .height(1.0);
            iced::widget::Stack::with_children([
                space().width(SIZE.0).height(SIZE.1).into(),
                at(80.0, 10.0, reader),
                at(10.0, 10.0, picture),
            ])
            .into()
        };
        let (frames, _) = with_filter_quality(FilterQuality::Snap, || run(renderer, 3, 0, &scene));
        let frame = frames.last().expect("three frames");
        [pixel(frame, 80.0, 10.0), pixel(frame, 81.0, 10.0)]
    };

    let point = render(SnapshotTiling::Whole, 1.0)[0];
    let whole = render(SnapshotTiling::Whole, 2.0);
    let parts = render(
        SnapshotTiling::Tiles {
            side: 10,
            reuse: false,
        },
        2.0,
    );
    snapshot_tiling(SnapshotTiling::Auto);
    assert!(point[0] > 0 && point[1] == 0 && point[2] == 0);
    assert!(whole[0][0] > 0 && whole[0][1] == 0 && whole[0][2] == 0);
    assert_eq!(parts, whole);
}

/// The projective domain classification of reader footprints reaches the public named
/// snapshot consumer. The first destination pixel has no point in front of
/// the eye. The second crosses inverse `w = 0`; because the map is
/// nonsingular, its projected footprint has unbounded area and the exact
/// mean of the finite source plus transparent exterior is transparent. The
/// third pixel is wholly in front and reads the opaque red source. A point-kernel
/// fallback happens to be transparent at the crossing centre too, so the
/// finite control has vertical footprint width16/3, so its positive area
/// counter is a route discriminator without demanding work for zero domains.
#[test]
fn named_snapshot_distinguishes_no_front_unbounded_and_finite_domains() {
    assert_named_snapshot_distinguishes_projective_domains(headless_tiny_skia);
}

#[test]
#[cfg(feature = "wgpu")]
#[ignore = "needs a GPU adapter"]
fn named_snapshot_distinguishes_no_front_unbounded_and_finite_domains_on_gpu() {
    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu(192)
    }
    assert_named_snapshot_distinguishes_projective_domains(headless_wgpu);
}

fn assert_named_snapshot_distinguishes_projective_domains(renderer: fn() -> Renderer) {
    let _runs = CompositionRuns::enabled();
    let render = |tiling| {
        snapshot_tiling(tiling);
        let source = TextureCache::new();
        let scene = |_| {
            let picture = Layer::with_cache(source.clone(), block(RED))
                .opacity(FAINT)
                .filter_quality(FilterQuality::Snap);
            // w=x-1.5. Numerators retain independent x/y terms so
            // the homography is nonsingular while its finite branch stays
            // inside the solid source around (14,14).
            let mapping = Mapping::new(Homography::new([
                14.1, 0.0, -21.0, 14.0, 4.0, -21.0, 1.0, 0.0, -1.5,
            ]))
            .expect("the domain-classification map is invertible");
            let reader = frosted(source.clone())
                .mapping(mapping)
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(3.0)
                .height(1.0);
            iced::widget::Stack::with_children([
                shape()
                    .width(SIZE.0)
                    .height(SIZE.1)
                    .fill(Color::WHITE)
                    .into(),
                at(80.0, 10.0, reader),
                at(10.0, 10.0, picture),
            ])
            .into()
        };
        let (frames, _) = with_filter_quality(FilterQuality::Snap, || run(renderer, 3, 0, &scene));
        let frame = frames.last().expect("three frames");
        let rgba: Vec<_> = (80..83)
            .map(|x| {
                let at = (10 * SIZE.0 as usize + x) * 4;
                <[u8; 4]>::try_from(&frame[at..at + 4]).expect("one pixel")
            })
            .collect();
        let white = (10 * SIZE.0 as usize + 78) * 4;
        assert_eq!(
            &frame[white..white + 4],
            &[255; 4],
            "authored white backdrop control"
        );
        assert!(
            rgba.iter().all(|p| p[3] == 255),
            "named read over authored opaque white: {rgba:?}"
        );
        [
            pixel(frame, 80.0, 10.0),
            pixel(frame, 81.0, 10.0),
            pixel(frame, 82.0, 10.0),
        ]
    };

    let whole = render(SnapshotTiling::Whole);
    let parts = render(SnapshotTiling::Tiles {
        side: 10,
        reuse: false,
    });
    snapshot_tiling(SnapshotTiling::Auto);
    assert_eq!(whole[0], PAGE, "behind-the-eye pixel must remain backdrop");
    assert!(
        whole[2][0] == 255 && whole[2][1] < 200 && whole[2][2] < 200,
        "in-front pixel must sample red source: {whole:?}"
    );
    assert_eq!(parts, whole);
}

/// R2-F retains low alpha through an end-to-end public read. Thirty-two
/// alternating alpha-1/alpha-5 opaque-black storage texels average half-up
/// to alpha 3. Over the opaque white page, Tiny's encoded-space source-over
/// stores 252 while WGPU's linear-light source-over encodes to 254. Both
/// expectations are derived independently from native alpha 3 and are
/// strict across snapshot partitioning. The separate internal operand-bit
/// control is what discriminates llvmpipe's known one-ULP difference between
/// hardware UNORM alpha 3 and a CPU `3 / 255` reconstruction; an 8-bit final
/// store alone cannot.
#[test]
fn low_alpha_named_snapshot_area_is_partition_invariant() {
    assert_low_alpha_named_snapshot_area(headless_tiny_skia, [252; 3], None);
}

#[test]
fn low_alpha_named_snapshot_group_postfilter_preserves_white_prefix() {
    assert_low_alpha_named_snapshot_area(headless_tiny_skia, [252; 3], Some(true));
}

#[test]
fn low_alpha_named_snapshot_group_without_postfilter_preserves_white_prefix() {
    assert_low_alpha_named_snapshot_area(headless_tiny_skia, [252; 3], Some(false));
}

#[test]
#[cfg(feature = "wgpu")]
#[ignore = "needs a GPU adapter"]
fn low_alpha_named_snapshot_gpu_area_is_partition_invariant() {
    assert_low_alpha_named_snapshot_area(low_alpha_headless_wgpu, [254; 3], None);
}

#[test]
#[cfg(feature = "wgpu")]
#[ignore = "needs a GPU adapter"]
fn low_alpha_named_snapshot_gpu_group_postfilter_preserves_white_prefix() {
    assert_low_alpha_named_snapshot_area(low_alpha_headless_wgpu, [254; 3], Some(true));
}

#[test]
#[cfg(feature = "wgpu")]
#[ignore = "needs a GPU adapter"]
fn low_alpha_named_snapshot_gpu_group_without_postfilter_preserves_white_prefix() {
    assert_low_alpha_named_snapshot_area(low_alpha_headless_wgpu, [254; 3], Some(false));
}

#[cfg(feature = "wgpu")]
fn low_alpha_headless_wgpu() -> Renderer {
    luminate_testkit::gpu::wgpu(192)
}

fn low_alpha_snapshot_scene(
    source: &TextureCache,
    grouped: bool,
    postfilter: bool,
    frame_index: usize,
) -> El<'static> {
    let stripes = iced::widget::Row::with_children(
        (0..52)
            .map(|x| -> El<'static> {
                shape()
                    .width(1.0)
                    .height(52.0)
                    .fill(Color::from_rgba8(
                        0,
                        0,
                        0,
                        f32::from(if x % 2 == 0 { 1_u8 } else { 5_u8 }) / 255.0,
                    ))
                    .into()
            })
            .collect::<Vec<_>>(),
    );
    let picture = Layer::with_cache(source.clone(), stripes)
        .opacity(FAINT)
        .filter_quality(FilterQuality::Snap);
    let mapping = Mapping::new(Homography::from(Affine::new(
        32.0, 0.0, 0.0, 32.0, 14.0, 14.0,
    )))
    .expect("the reader-to-source map is invertible");
    let reader: El<'_> = if grouped {
        // Real P content is two pixels away from the low-alpha
        // probe; a genuine G brightness filter leaves black at
        // that probe unchanged while reducing the red member.
        let group = layer(iced::widget::Stack::with_children([
            space().width(3.0).height(1.0).into(),
            layer(
                shape()
                    .width(1.0)
                    .height(1.0)
                    .fill(Color::from_rgb8(255, 0, 0)),
            )
            .translate(Vector::new(2.0, 0.0))
            .into(),
        ]))
        .backdrop_filter(FilterList::new([Filter::Brightness(1.0)]))
        .backdrop(Backdrop::of(source.clone()).mapping(mapping));
        if postfilter {
            group
                .filter(FilterList::new([Filter::Brightness(0.5)]))
                .into()
        } else {
            group.into()
        }
    } else {
        frosted(source.clone())
            .mapping(mapping)
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(1.0)
            .height(1.0)
            .into()
    };
    iced::widget::Stack::with_children([
        shape()
            .width(SIZE.0)
            .height(SIZE.1)
            .fill(if frame_index == 0 {
                Color::from_rgb8(0, 255, 0)
            } else {
                Color::WHITE
            })
            .into(),
        at(80.0, 10.0, reader),
        at(10.0, 10.0, picture),
    ])
    .into()
}

fn assert_low_alpha_named_snapshot_area(
    renderer: fn() -> Renderer,
    expected: [u8; 3],
    group_postfilter: Option<bool>,
) {
    let grouped = group_postfilter.is_some();
    let postfilter = group_postfilter == Some(true);
    let _runs = CompositionRuns::enabled();
    let render = |tiling| {
        snapshot_tiling(tiling);
        let before_groups = iced_texture_cache::testing::group_surface_records();
        let source = TextureCache::new();
        let scene =
            |frame_index| low_alpha_snapshot_scene(&source, grouped, postfilter, frame_index);
        let (frames, _) = with_filter_quality(FilterQuality::Snap, || run(renderer, 3, 0, &scene));
        let frame = frames.last().expect("three frames");
        let white = (10 * SIZE.0 as usize + 78) * 4;
        let at = (10 * SIZE.0 as usize + 80) * 4;
        let first = frames.first().expect("first publication frame");
        // The fresh named source has no previous-frame publication. At
        // probe0 (away from the P member atlocal2), its transparent F
        // contributes nothing, even when a G brightness filter is present.
        // Green distinguishes preservation from the headless white clear.
        assert_eq!(
            &first[white..white + 4],
            &[0, 255, 0, 255],
            "authored green control exists on the first frame"
        );
        assert_eq!(
            &first[at..at + 4],
            &[0, 255, 0, 255],
            "missing named publication must preserve the first-frame green prefix"
        );
        assert_eq!(
            &frame[white..white + 4],
            &[255; 4],
            "authored white backdrop control"
        );
        assert_eq!(
            frame[at + 3],
            255,
            "lowalpha read over authored opaque white"
        );
        if grouped {
            if postfilter {
                assert!(
                    iced_texture_cache::testing::group_surface_records() > before_groups,
                    "the member and postfilter must produce an actual group surface"
                );
            }
            let member = (10 * SIZE.0 as usize + 82) * 4;
            assert_eq!(&frame[member + 1..member + 4], &[0, 0, 255]);
            if postfilter {
                assert!(
                    frame[member] > 0 && frame[member] < 255,
                    "the real opaque P member must pass through the nonidentity G filter"
                );
            } else {
                assert_eq!(frame[member], 255, "unfiltered opaque red P member");
            }
        }
        pixel(frame, 80.0, 10.0)
    };

    let whole = render(SnapshotTiling::Whole);
    let parts = render(SnapshotTiling::Tiles {
        side: 10,
        reuse: false,
    });
    snapshot_tiling(SnapshotTiling::Auto);
    for ch in 0..3 {
        assert!(
            whole[ch].abs_diff(expected[ch])
                <= luminate_testkit::tolerance::GPU_VS_REFERENCE.levels,
            "low-alpha read {whole:?} drifted from {expected:?} past {}",
            luminate_testkit::tolerance::GPU_VS_REFERENCE.reason
        );
    }
    assert_eq!(parts, whole);
}

/// Preserve the valid G20 input whose absolute f32 source quotient
/// collapsed a positive-width, fully visible black footprint.
#[test]
fn narrow_projective_area_retains_the_g20_collapsed_input() {
    assert_g20_narrow_projective_area(headless_tiny_skia);
}

#[test]
#[cfg(feature = "wgpu")]
#[ignore = "needs a GPU adapter"]
fn narrow_projective_area_retains_the_g20_collapsed_input_on_gpu() {
    assert_g20_narrow_projective_area(low_alpha_headless_wgpu);
}

fn assert_g20_narrow_projective_area(renderer: fn() -> Renderer) {
    let _runs = CompositionRuns::enabled();
    let render = |tiling| {
        const A: f32 = 1.0 / 4096.0;
        const W0: f32 = 1_000_000.0 / 1_048_576.0 - A / 8.0;
        snapshot_tiling(tiling);
        let source = TextureCache::new();
        let mapping = Mapping::new(Homography::new([0.0, 0.0, A, 0.0, 2.0, 0.0, A, 0.0, W0]))
            .expect("original G20 nonsingular map");
        let scene = |_| {
            iced::widget::Stack::with_children([
                shape()
                    .width(SIZE.0)
                    .height(SIZE.1)
                    .fill(Color::WHITE)
                    .into(),
                at(
                    80.0,
                    10.0,
                    frosted(source.clone())
                        .mapping(mapping)
                        .filter(FilterList::new([Filter::Brightness(1.0)]))
                        .width(1.0)
                        .height(1.0),
                ),
                Layer::with_cache(
                    source.clone(),
                    shape().width(254.0).height(40.0).fill(Color::BLACK),
                )
                .opacity(FAINT)
                .filter_quality(FilterQuality::Snap)
                .into(),
            ])
            .into()
        };
        let (frames, _) = with_filter_quality(FilterQuality::Snap, || run(renderer, 4, 0, &scene));
        let frame = frames.last().expect("four frames");
        let offset = (10 * SIZE.0 as usize + 80) * 4;
        assert_eq!(frame[offset + 3], 255);
        assert!(
            frame[offset] < 255,
            "narrow projective sample must read from the black source over white: {:?}",
            &frame[offset..offset + 4]
        );
        frame.clone()
    };
    let whole = render(SnapshotTiling::Whole);
    let parts = render(SnapshotTiling::Tiles {
        side: 10,
        reuse: false,
    });
    snapshot_tiling(SnapshotTiling::Auto);
    assert_eq!(whole, parts);
}

/// The corrected, representable visible-eighth fixture is separate from
/// the original G20 narrow-footprint regression above.
/// The centre is outside the geometric near cut; the point kernel's predicate
/// is a separate contract and is not assumed to reject this centre.
#[test]
fn finite_near_cut_reads_area_with_centre_outside_visible_domain() {
    assert_finite_near_cut_visible_area(headless_tiny_skia, [223; 3], 0, true);
}

#[test]
fn finite_near_cut_point_kernel_applies_visibility_once() {
    assert_finite_near_cut_visible_area(
        headless_tiny_skia,
        [223; 3],
        luminate_testkit::tolerance::EXACT.levels,
        false,
    );
}

#[test]
#[cfg(feature = "wgpu")]
#[ignore = "needs a GPU adapter"]
fn finite_near_cut_point_kernel_applies_visibility_once_on_gpu() {
    // In linear-light sRGB the f64 reference is 240.44; in encoded sRGB
    // (`web-colors`) it is 223.125 (matching tiny-skia). The GPU takes the cut
    // as an edge, its coverage the pixel's visible part in f32: within
    // GPU_VS_REFERENCE (2 levels, GPU against an f64 reference).
    let expected = if iced_texture_cache::CACHE_FORMAT.is_srgb() {
        [240; 3]
    } else {
        [223; 3]
    };
    assert_finite_near_cut_visible_area(
        low_alpha_headless_wgpu,
        expected,
        luminate_testkit::tolerance::GPU_VS_REFERENCE.levels,
        false,
    );
}

#[test]
#[cfg(feature = "wgpu")]
#[ignore = "needs a GPU adapter"]
fn finite_near_cut_reads_area_with_centre_outside_visible_domain_on_gpu() {
    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu(192)
    }
    let expected = if iced_texture_cache::CACHE_FORMAT.is_srgb() {
        [240; 3]
    } else {
        [223; 3]
    };
    assert_finite_near_cut_visible_area(
        headless_wgpu,
        expected,
        luminate_testkit::tolerance::GPU_VS_REFERENCE.levels,
        true,
    );
}

fn finite_near_cut_mapping(minifying: bool, source_shift: f32, vertical: f32) -> Mapping {
    // Source width254 plus2-unit bleed gives dyadic far corner256.
    // Inverse u=A/w gives forward W=u/A and relative1e-6 cut
    // w<=A/(256e-6)=1e6/2^20. All authored coefficients and normalized
    // source transforms are dyadic, avoiding cancellation of a tiny
    // non-dyadic offset during the public f32 homography composition.
    // The earlier w=x+1/8 fixture failed before sampling.
    // A wider real viewport prevents layout clipping the authored
    // source, and D = 1/32 keeps its projected x-span above four f32 ULPs
    // after adding the recording bleed. Height1024 keeps the normalized
    // forward homography conditioned with that larger D.
    const D: f32 = 1.0 / 32.0;
    const A: f32 = 1.0 / 4096.0;
    const W0: f32 = 1_000_000.0 / 1_048_576.0 - D / 8.0;
    let h = Homography::new([
        source_shift * D,
        0.0,
        source_shift * W0 + A,
        source_shift * D,
        vertical,
        source_shift * W0,
        D,
        0.0,
        W0,
    ]);
    let upper = f64::from(A) / (256.0 * 1e-6);
    let visible = (upper - f64::from(W0)) / f64::from(D);
    assert!(upper > f64::from(W0) && upper < f64::from(W0) + f64::from(D) / 2.0);
    assert_eq!((visible * 255.0).round(), 32.0, "authored visible alpha");
    let projected = [[0.0_f64, 0.0], [visible, 0.0], [visible, 1.0], [0.0, 1.0]].map(|[x, y]| {
        [
            f64::from(source_shift) + f64::from(A) / (f64::from(W0) + f64::from(D) * x),
            f64::from(source_shift) + f64::from(vertical) * y / (f64::from(W0) + f64::from(D) * x),
        ]
    });
    let vertical_mid_edge =
        (projected[2][1] + projected[3][1] - projected[0][1] - projected[1][1]) / 2.0;
    if minifying {
        assert!(
            vertical_mid_edge > 1.99,
            "independent visible footprint is minifying"
        );
    } else {
        assert!(
            vertical_mid_edge < 0.53,
            "independent visible footprint retains the point kernel"
        );
        let w = f64::from(W0) + f64::from(D) / 2.0;
        let point = [
            f64::from(source_shift) + f64::from(A) / w,
            f64::from(source_shift) + f64::from(vertical) * 0.5 / w,
        ];
        assert!(
            point
                .iter()
                .all(|&coordinate| coordinate > 3.0 && coordinate < 5.0),
            "all point-kernel bilinear taps lie inside opaque black source texels"
        );
    }
    Mapping::new(h).expect("finite near-cut map is invertible")
}

fn assert_finite_near_cut_visible_area(
    renderer: fn() -> Renderer,
    expected: [u8; 3],
    tolerance: u8,
    minifying: bool,
) {
    let _runs = CompositionRuns::enabled();
    // Reducing both source height and inverse vertical scale by four
    // preserves normalized-map conditioning while changing the sampling
    // proxy from>1.99 to<0.53. Horizontal near-cut geometry is identical.
    let source_height = if minifying { 1024.0 } else { 256.0 };
    let vertical = if minifying { 2.0 } else { 0.5 };
    // The point kernel's bilinear taps must lie inside opaque source texels. Shift only
    // the point fixture by4 in both source axes, and widen its source by4:
    // far_source_x - source_shift remains256, preserving the same near cut.
    let source_shift = if minifying { 0.0 } else { 4.0 };
    let source_width = 254.0 + source_shift;
    let view = Size::new(source_width + 2.0, source_height);
    let render = |tiling| {
        snapshot_tiling(tiling);
        let source = TextureCache::new();
        let mapping = finite_near_cut_mapping(minifying, source_shift, vertical);
        let scene = |_| {
            let picture = Layer::with_cache(
                source.clone(),
                shape()
                    .width(source_width)
                    .height(source_height)
                    .fill(Color::BLACK),
            )
            .opacity(FAINT)
            .filter_quality(FilterQuality::Snap);
            let reader = frosted(source.clone())
                .mapping(mapping)
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(1.0)
                .height(1.0);
            iced::widget::Stack::with_children([
                shape()
                    .width(view.width)
                    .height(view.height)
                    .fill(Color::WHITE)
                    .into(),
                at(80.0, 10.0, reader),
                picture.into(),
            ])
            .into()
        };
        let (mut window, frame) = with_filter_quality(FilterQuality::Snap, || {
            let mut window = Window::new(renderer());
            let mut frame = Vec::new();
            for index in 0..4 {
                frame = window.frame_sized(scene(index), view, 1.0);
            }
            (window, frame)
        });
        let held = iced_texture_cache::testing::hold_snapshot_version(&window.renderer, &source)
            .expect("finite fixture source publication");
        let (size, native) =
            iced_texture_cache::testing::held_snapshot_level_bytes(&mut window.renderer, &held, 0)
                .expect("finite fixture's actual native source");
        assert_eq!(
            size,
            Size::new(source_width as u32 + 4, source_height as u32 + 4),
            "actual source extent, not authored width alone"
        );
        let source_pixel = (2 * size.width as usize + 2) * 4;
        assert_eq!(&native[source_pixel..source_pixel + 4], &[0, 0, 0, 255]);
        let white = (10 * view.width as usize + 78) * 4;
        let at = (10 * view.width as usize + 80) * 4;
        assert_eq!(
            &frame[white..white + 4],
            &[255; 4],
            "authored white backdrop control"
        );
        assert_eq!(
            frame[at + 3],
            255,
            "visible-area read over authored opaque white"
        );
        [frame[at], frame[at + 1], frame[at + 2]]
    };
    let whole = render(SnapshotTiling::Whole);
    let parts = render(SnapshotTiling::Tiles {
        side: 64,
        reuse: false,
    });
    snapshot_tiling(SnapshotTiling::Auto);
    if minifying {
        assert!(
            whole[0] < 255 && whole[0] == whole[1] && whole[1] == whole[2],
            "minified finite near-cut must still blend visible black over white: {whole:?}"
        );
    } else {
        // Native black alpha round(255/8)=32: encoded Tiny source-over gives
        // 223; WGPU's linear-light source-over sRGB-encodes 223/255 to 240.
        // `tolerance` is 0 on tiny-skia (exact CPU arithmetic).
        assert!(
            whole
                .iter()
                .zip(expected)
                .all(|(&got, want)| got.abs_diff(want) <= tolerance),
            "visible eighth of black over white: {whole:?}, want {expected:?} within {tolerance}"
        );
    }
    assert_eq!(parts, whole);
}

/// Pane- and Window-anchored mappings describe the same immutable
/// snapshot read when their transforms are equivalent. The input crop is
/// applied before Frost/Replace (the clipped blue half reads transparent),
/// while the destination crop is applied after it (outside stays page).
fn assert_configured_mapping_and_clips(renderer: fn() -> Renderer) {
    let render = |anchor: Anchor, clip_source: bool, right: Color| {
        let source = TextureCache::new();
        // Both maps land in S, measured from the source layout origin.
        let reader_to_source = match anchor {
            Anchor::Pane => Affine::IDENTITY,
            Anchor::Window => Affine::with_translation(Vector::new(-60.0, -10.0)),
            _ => unreachable!("the test covers every current anchor"),
        };
        let destination = match anchor {
            Anchor::Pane => Rectangle::new(iced::Point::new(4.0, 0.0), Size::new(14.0, 20.0)),
            Anchor::Window => Rectangle::new(iced::Point::new(64.0, 10.0), Size::new(14.0, 20.0)),
            _ => unreachable!("the test covers every current anchor"),
        };
        let mut mapping = Mapping::new(Homography::from(reader_to_source))
            .expect("invertible")
            .with_anchor(anchor)
            .with_destination_clip(destination);
        if clip_source {
            mapping = mapping
                .with_source_clip(Rectangle::new(iced::Point::ORIGIN, Size::new(10.0, 20.0)));
        }
        let scene = |_| {
            let red: El<'static> = shape().width(10.0).height(20.0).fill(colour(RED)).into();
            let blue: El<'static> = shape().width(10.0).height(20.0).fill(right).into();
            let source_picture = Layer::with_cache(
                source.clone(),
                iced::widget::Row::with_children([red, blue]),
            )
            .opacity(FAINT)
            .filter_quality(FilterQuality::Bilinear);
            let reader = frosted(source.clone())
                .mapping(mapping)
                .radius(1.0)
                .width(20.0)
                .height(20.0);
            iced::widget::Stack::with_children([
                at(60.0, 10.0, reader),
                // Stack takes its layout size from the first child. Keep
                // the distant reader first so this source is not allowed to
                // constrain it out of the fixture.
                at(10.0, 10.0, source_picture),
            ])
            .into()
        };
        let (frames, _) = run(renderer, 3, 0, &scene);
        frames[2].clone()
    };

    let _runs = CompositionRuns::enabled();
    let pane = render(Anchor::Pane, true, colour(BLUE));
    let window = render(Anchor::Window, true, colour(BLUE));
    let transparent_control = render(Anchor::Pane, false, Color::TRANSPARENT);
    let unclipped = render(Anchor::Pane, false, colour(BLUE));
    assert_eq!(pane, window, "equivalent anchor maps changed the frame");
    assert_eq!(
        pane, transparent_control,
        "source_clip before Frost differs from the same transparent source pixels"
    );
    assert_eq!(pixel(&pane, 66.0, 20.0), RED, "the source crop keeps red");
    assert_eq!(
        pixel(&unclipped, 75.0, 20.0),
        BLUE,
        "without the source crop, the published blue half is visible"
    );
    assert_eq!(
        pixel(&pane, 62.0, 20.0),
        PAGE,
        "the post-filter destination crop leaves S unchanged"
    );
}

#[test]
fn configured_mapping_and_clips_share_one_resolved_read() {
    assert_configured_mapping_and_clips(headless_tiny_skia);
}

#[test]
fn zero_radius_without_filters_draws_nothing() {
    let _runs = CompositionRuns::enabled();
    let source_cache = TextureCache::new();
    let scene = |_| {
        iced::widget::Stack::with_children([
            at(
                60.0,
                10.0,
                frosted(source_cache.clone())
                    .radius(0.0)
                    .width(20.0)
                    .height(20.0),
            ),
            at(10.0, 10.0, source(&source_cache, RED)),
        ])
        .into()
    };
    let (frames, _) = run(headless_tiny_skia, 3, 0, &scene);
    assert_eq!(
        pixel(&frames[2], 66.0, 20.0),
        PAGE,
        "zero radius and no authored filter is the established no-op"
    );
}

/// The reader hidden (opacity 0: not drawn) for some frames while `S`
/// changes: shown again, it reads `S` as the frame before completed it —
/// neither nothing nor the snapshot it last drew.
fn assert_hidden_reader(renderer: fn() -> Renderer) {
    let s = TextureCache::new();
    let reader = |shown: bool| -> El<'static> {
        layer(pane(&s))
            .opacity(if shown { 1.0 } else { 0.0 })
            .into()
    };
    let mut window = Window::new(renderer());
    let mut failures = Vec::new();
    // (S's colour, whether the reader is shown), per frame.
    let frames = [
        (RED, true),
        (RED, true),
        (RED, false),
        (BLUE, false),
        (BLUE, false),
        (GREEN, false),
        (GREEN, true),
        (GREEN, true),
    ];
    for (frame, &(rgb, visible)) in frames.iter().enumerate() {
        if frame > 0 && rgb != frames[frame - 1].0 {
            s.invalidate();
        }
        let shot = window.frame(scenes(vec![source(&s, rgb), reader(visible)]));
        if visible && frame > 0 {
            let want = shown(Some(frames[frame - 1].0));
            let got = centre(&shot);
            if got != want {
                failures.push(format!("frame {frame}: pane {got:?}, want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_hidden_reader_reads_the_latest_snapshot() {
    assert_hidden_reader(headless_tiny_skia);
}

/// `S` removed at frame 4 (removal publishes at N + 1): absence is published at
/// the boundary after the frame that removed it, as any change of the
/// source is. Frame 4 still reads `S` as frame 3 completed it, and asks for
/// the frame that adopts the absence; from frame 5 the reader reads nothing
/// (the page) and the window stops asking. `S` added again at frame 7 (a
/// new layer) is read from the frame after its first. Nothing is kept for
/// a boundary past it (`testing::closing_sources`).
fn assert_source_closure(renderer: fn() -> Renderer) {
    let s = TextureCache::new();
    let mut window = Window::new(renderer());
    let store = window.renderer.frames_of();
    let mut failures = Vec::new();
    let mut asked = Vec::new();
    for frame in 0..10 {
        let with = !(4..7).contains(&frame);
        // In its place, another kind of widget: iced matches widget state by
        // position, so the pane keeps its own.
        let layers = if with {
            vec![source(&s, RED), pane(&s)]
        } else {
            vec![space().width(SIDE).height(SIDE).into(), pane(&s)]
        };
        let shot = window.frame(scenes(layers));
        asked.push(window.asked);
        // When removal published at once this was `0 | 4..=7`: the removal
        // frame read nothing.
        let want = match frame {
            0 | 5..=7 => PAGE,
            _ => invert(RED),
        };
        let got = centre(&shot);
        if got != want {
            failures.push(format!("frame {frame}: pane {got:?}, want {want:?}"));
        }
        let kept = iced_texture_cache::testing::closing_sources(store);
        if kept != 0 {
            failures.push(format!(
                "frame {frame}: {kept} sources kept past the boundary"
            ));
        }
    }
    println!("source closure: asked {asked:?}");
    if !asked[4] {
        failures.push(format!(
            "the removal frame did not ask for the frame that closes the source: {asked:?}"
        ));
    }
    if asked[6] {
        failures.push(format!("still asking with the source closed: {asked:?}"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_closed_source_reads_nothing() {
    assert_source_closure(headless_tiny_skia);
}

/// Two readers of `s`, each a scene of its own: the first at `AT`, the
/// second 15 px right of it, painted after it.
fn readers(s: &TextureCache) -> [El<'static>; 2] {
    [at(0.0, 0.0, pane(s)), at(15.0, 0.0, pane(s))]
}

/// What the two readers of [`readers`] show: at a point over the source
/// only the first covers, and at one where the second lies on top.
fn read_by_both(shot: &[u8]) -> [[u8; 3]; 2] {
    let y = AT.1 + SIDE / 2.0;
    [
        pixel(shot, AT.0 + 2.0, y),
        pixel(shot, AT.0 + SIDE - 2.0, y),
    ]
}

/// Continuity by source identity. `S`'s widget state is made anew at
/// frame 3 under the same renderer, with the same cache — wrapped in a new
/// column, or moved to a later or an earlier `Stack` slot (iced matches
/// widget state by position) — while it turns from red to blue. (Wrapped
/// in a container, it keeps its state: a control.) No boundary
/// publishes it closed: frame 3 reads `S` as frame 2 completed it (red,
/// from the layer that left the tree), frame 4 the new layer's blue, and
/// so on, in both readers; nothing is kept past a boundary, and the window
/// stops asking.
fn assert_source_remade(renderer: fn() -> Renderer) {
    const FRAMES: usize = 8;
    const REMADE: usize = 3;
    type Scene = fn(&TextureCache, [u8; 3], bool) -> El<'static>;
    // A column is a tree level of its own: the layer's state is made anew.
    let wrapped: Scene = |s, rgb, after| {
        let [first, second] = readers(s);
        let source: El<'static> = if after {
            iced::widget::column![source(s, rgb)].into()
        } else {
            source(s, rgb)
        };
        scenes(vec![first, second, source])
    };
    // A control: iced's container hands its content's tree through (its
    // `tag`, `state` and `diff` are the content's), so the layer keeps its
    // state, and this reads on whatever the closure contract.
    let contained: Scene = |s, rgb, after| {
        let [first, second] = readers(s);
        let source: El<'static> = if after {
            container(source(s, rgb)).into()
        } else {
            source(s, rgb)
        };
        scenes(vec![first, second, source])
    };
    let later: Scene = |s, rgb, after| {
        let [first, second] = readers(s);
        let mut layers = vec![first, second];
        if after {
            layers.push(space().width(SIDE).height(SIDE).into());
        }
        layers.push(source(s, rgb));
        scenes(layers)
    };
    let earlier: Scene = |s, rgb, after| {
        let [first, second] = readers(s);
        let mut layers = vec![first, second];
        if !after {
            layers.push(space().width(SIDE).height(SIDE).into());
        }
        layers.push(source(s, rgb));
        scenes(layers)
    };
    let cases: [(&str, Scene); 4] = [
        ("a new column around it", wrapped),
        ("a container around it (state kept)", contained),
        ("a later Stack slot", later),
        ("an earlier Stack slot", earlier),
    ];
    let mut failures = Vec::new();
    for (case, scene) in cases {
        let s = TextureCache::new();
        let mut window = Window::new(renderer());
        let store = window.renderer.frames_of();
        let mut asked = Vec::new();
        for frame in 0..FRAMES + 8 {
            if frame >= FRAMES && !window.asked {
                break;
            }
            let at = frame.min(FRAMES - 1);
            if at > 0 && colours(at) != colours(at - 1) && frame < FRAMES {
                s.invalidate();
            }
            let shot = window.frame(scene(&s, colours(at), frame >= REMADE));
            asked.push(window.asked);
            let want = shown(frame.checked_sub(1).map(|f| colours(f.min(FRAMES - 1))));
            for (reader, got) in read_by_both(&shot).into_iter().enumerate() {
                if got != want {
                    failures.push(format!(
                        "{case}, frame {frame}: reader {reader} shows {got:?}, want {want:?}"
                    ));
                }
            }
            let kept = iced_texture_cache::testing::closing_sources(store);
            if kept != 0 {
                failures.push(format!(
                    "{case}, frame {frame}: {kept} sources kept past the boundary"
                ));
            }
        }
        println!("source remade ({case}): asked {asked:?}");
        if asked.last() != Some(&false) {
            failures.push(format!("{case}: never stopped asking: {asked:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_source_made_anew_reads_on() {
    assert_source_remade(headless_tiny_skia);
}

/// `S` removed for one frame (4) and drawn again from frame 5 (a new
/// layer), red, then blue from frame 3, then green from frame 6, with two
/// readers; a layer and a 3D context's root. Every reader of a frame reads
/// the same state: frame 4 reads `S` as frame 3 completed it (blue, not the
/// red the frame before published), and asks for the next; frame 5 reads it
/// closed (frame 4 completed without it); frame 6 reads the new layer as
/// frame 5 drew it, frame 7 green. Nothing is kept past a boundary.
fn assert_removal_and_return(renderer: fn() -> Renderer) {
    const FRAMES: usize = 8;
    const GONE: usize = 4;
    let mut failures = Vec::new();
    // A layer, and a 3D context's root (`CONTEXTS`), each painted faintly
    // (the root through a layer around it: opacity on the root itself would
    // flatten it), between its readers.
    for (kind, context) in [("a layer", false), ("a 3D context's root", true)] {
        let (s, m) = (TextureCache::new(), TextureCache::new());
        let mut window = Window::new(renderer());
        let store = window.renderer.frames_of();
        let mut asked = Vec::new();
        for frame in 0..FRAMES {
            if frame > 0 && colours(frame) != colours(frame - 1) {
                s.invalidate();
            }
            let [first, second] = readers(&s);
            // In its place while it is gone, another kind of widget: the
            // readers keep their slots, and with them their widget state.
            let middle = if frame == GONE {
                space().width(SIDE).height(SIDE).into()
            } else if context {
                layer(context_root(&s, &m, colours(frame)))
                    .opacity(FAINT)
                    .into()
            } else {
                source(&s, colours(frame))
            };
            let shot = window.frame(scenes(vec![first, middle, second]));
            asked.push(window.asked);
            let want = match frame {
                0 | 5 => PAGE,
                _ => invert(colours(frame - 1)),
            };
            for (reader, got) in read_by_both(&shot).into_iter().enumerate() {
                if got != want {
                    failures.push(format!(
                        "{kind}, frame {frame}: reader {reader} shows {got:?}, want {want:?}"
                    ));
                }
            }
            let kept = iced_texture_cache::testing::closing_sources(store);
            if kept != 0 {
                failures.push(format!(
                    "{kind}, frame {frame}: {kept} sources kept past the boundary"
                ));
            }
        }
        println!("removal and return ({kind}): asked {asked:?}");
        if !asked[GONE] {
            failures.push(format!(
                "{kind}: the removal frame did not ask for the frame that closes the source: \
                 {asked:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_source_removed_then_drawn_again_reads_each_frame_before() {
    assert_removal_and_return(headless_tiny_skia);
}

/// The publisher is the drawing renderer's store. Window A's whole
/// interface is made anew at frame 3 (every widget state, the reader's
/// too) under the same renderer: A reads on, `S` as the frame before
/// completed it, with no frame closed. Window B, a new renderer drawing
/// the same cache in its own colour from frame 3, is a registration of its
/// own: the page on its first frame, then only its own colour — never A's
/// source, nor what A kept of it for its boundary.
fn assert_new_publisher(renderer: fn() -> Renderer) {
    const FRAMES: usize = 8;
    const ANEW: usize = 3;
    const YELLOW: [u8; 3] = [255, 200, 0];
    let s = TextureCache::new();
    let mut a = Window::new(renderer());
    let mut b: Option<Window> = None;
    let store = a.renderer.frames_of();
    let mut failures = Vec::new();
    // Give the preceding frame its own colour: a reused older snapshot and
    // a read of the newly drawn source must both fail on the recreation frame.
    let colour_a = |frame| {
        if frame == ANEW - 1 {
            GREEN
        } else {
            colours(frame)
        }
    };
    for frame in 0..FRAMES {
        if frame > 0 && colour_a(frame) != colour_a(frame - 1) {
            s.invalidate();
        }
        if frame == ANEW {
            a.cache = Some(user_interface::Cache::default());
            b = Some(Window::new(renderer()));
        }
        // Both orders between the windows.
        let b_first = frame % 2 == 1;
        let mut shot_b = None;
        if b_first && let Some(b) = b.as_mut() {
            shot_b = Some(b.frame(scenes(vec![source(&s, YELLOW), pane(&s)])));
        }
        let shot_a = a.frame(scenes(vec![source(&s, colour_a(frame)), pane(&s)]));
        if !b_first && let Some(b) = b.as_mut() {
            shot_b = Some(b.frame(scenes(vec![source(&s, YELLOW), pane(&s)])));
        }
        let want_a = shown(frame.checked_sub(1).map(colour_a));
        let got = centre(&shot_a);
        if got != want_a {
            failures.push(format!(
                "frame {frame}: window A shows {got:?}, want {want_a:?}"
            ));
        }
        if let Some(shot_b) = shot_b {
            let want_b = if frame == ANEW { PAGE } else { invert(YELLOW) };
            let got = centre(&shot_b);
            if got != want_b {
                failures.push(format!(
                    "frame {frame}: window B shows {got:?}, want {want_b:?}"
                ));
            }
        }
        let kept = iced_texture_cache::testing::closing_sources(store);
        if kept != 0 {
            failures.push(format!(
                "frame {frame}: {kept} sources of A kept past the boundary"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_new_interface_reads_on_and_a_new_renderer_starts_anew() {
    assert_new_publisher(headless_tiny_skia);
}

/// What a cross-scene cycle's two panes start from (`assert_cross_scene_cycle`).
///
/// Each source's right half is its pane: `brightness(0.5)` of the other's
/// right half as the frame before completed it. So `A`'s right half on
/// frame `n` is a quarter of its own on frame `n − 2`: two chains, one
/// through `A`'s even frames and `B`'s odd ones, one the other way, which
/// never mix. Each contracts to `x = round(x / 2)`, which holds at 0
/// and at 1 (a half rounds up): where the chains start from different
/// colours they end at different values, and the window alternates between
/// them for ever, a period-2 orbit that runs on, as feedback that does not
/// reach a fixed point does.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Cycle {
    /// `B`'s block `RED`, as `A`'s first one: both chains are one, which
    /// settles.
    Meeting,
    /// `B`'s block `GREEN`: a red chain and a green one, which never settle.
    Apart,
    /// [`Cycle::Apart`] on a backend whose fixed point at one step is not
    /// exact: the chains may also both fade to 0 and settle, but nothing else.
    /// On wgpu the last step of each chain goes through the hardware's sRGB
    /// encode, which is not correctly rounded: on Intel 0.7 of a step stored
    /// 0 (measured, `brightness(0.7)` in place of 0.5), so no contraction
    /// keeps a fixed point above 0 on every adapter.
    ApartOrFaded,
}

/// A cycle across scenes: `A` holds a pane reading `B`, `B` one reading
/// `A`, and a reader `R` shows `A`. Every order of the three scenes draws
/// every frame alike; the window settles when the chains meet ([`Cycle`]),
/// and runs on, alternating between two frames, when they do not.
fn assert_cross_scene_cycle(renderer: fn() -> Renderer, cycle: Cycle) {
    const FRAMES: usize = 6;
    let orders: [[usize; 3]; 3] = [[0, 1, 2], [1, 0, 2], [2, 1, 0]];
    let b_rgb = match cycle {
        Cycle::Meeting => RED,
        Cycle::Apart | Cycle::ApartOrFaded => GREEN,
    };
    let mut runs = Vec::new();
    for order in orders {
        let (a, b) = (TextureCache::new(), TextureCache::new());
        let (a_pane, b_pane) = (TextureCache::new(), TextureCache::new());
        let scene = move |frame: usize| {
            let rgb = if frame < 2 { RED } else { BLUE };
            if frame == 2 {
                a.invalidate();
            }
            let mut layers: Vec<Option<El<'static>>> = vec![
                Some(source_reading(&a, &a_pane, rgb, &b)),
                Some(source_reading(&b, &b_pane, b_rgb, &a)),
                Some(pane(&a)),
            ];
            scenes(
                order
                    .iter()
                    .map(|&i| layers[i].take().expect("once"))
                    .collect(),
            )
        };
        // Each value halves every two frames (A from B, B from A): from 255
        // that is some twenty frames to a fixed point.
        runs.push(run(renderer, FRAMES, 60, &scene));
    }
    let mut failures = Vec::new();
    for (i, (shots, asked)) in runs.iter().enumerate().skip(1) {
        let (first, first_asked) = &runs[0];
        if shots.len() != first.len() {
            failures.push(format!(
                "order {:?}: {} frames, order {:?}: {}",
                orders[i],
                shots.len(),
                orders[0],
                first.len()
            ));
        }
        for (frame, (got, want)) in shots.iter().zip(first).enumerate() {
            if got != want {
                let px = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(0) / 4;
                let w = SIZE.0 as usize;
                let (x, y) = (px % w, px / w);
                failures.push(format!(
                    "order {:?}, frame {frame}: differs, first at ({x}, {y}): {:?} vs {:?}",
                    orders[i],
                    pixel(got, x as f32, y as f32),
                    pixel(want, x as f32, y as f32)
                ));
            }
        }
        if asked != first_asked {
            failures.push(format!(
                "order {:?}: asks {asked:?} vs {first_asked:?}",
                orders[i]
            ));
        }
    }
    let (shots, asked) = &runs[0];
    println!("cross-scene cycle ({cycle:?}): asked {asked:?}");
    match cycle {
        Cycle::Meeting => {
            if asked.last() != Some(&false) {
                failures.push(format!("never stopped asking: {asked:?}"));
            }
        }
        Cycle::ApartOrFaded if asked.last() == Some(&false) => {
            // Settled: only where both chains reached 0, `A`'s right half
            // transparent, which `R` inverts to the page; exact (the
            // settled frames are the same pipeline's bytes).
            let n = shots.len();
            let right = pixel(&shots[n - 1], AT.0 + SIDE * 0.75, AT.1 + SIDE / 2.0);
            if right != PAGE || n < 2 || shots[n - 1] != shots[n - 2] {
                failures.push(format!(
                    "settled at {right:?} over A's pane: the chains met short of 0"
                ));
            }
        }
        Cycle::Apart | Cycle::ApartOrFaded => {
            // Still asking at the cap, the last frames alternating.
            let n = shots.len();
            if asked.last() != Some(&true) {
                failures.push(format!("stopped asking: {asked:?}"));
            }
            if n < 4 || shots[n - 1] != shots[n - 3] || shots[n - 1] == shots[n - 2] {
                failures.push(format!("the last {n} frames are no period-2 orbit"));
            }
        }
    }
    // `R` over `A`'s left half (`A`'s own block) reads it as it settled.
    let left = pixel(
        shots.last().expect("drawn"),
        AT.0 + SIDE / 4.0,
        AT.1 + SIDE / 2.0,
    );
    if left != invert(BLUE) {
        failures.push(format!("settled: R shows {left:?} over A's block"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_cross_scene_cycle_reads_alike_in_any_order() {
    assert_cross_scene_cycle(headless_tiny_skia, Cycle::Meeting);
}

/// The previous-frame read through the production grouped-run path: panes captured inside A
/// and B read the immutable previous-frame source selection. This covers
/// the first transparent read, A changing at frame 2, reversed scene
/// orders and repeated captures; a fresh selection while `CAPTURING` makes
/// the orders diverge instead of preserving the two-step recurrence.
#[test]
fn composition_runs_preserve_cross_scene_capture_history() {
    let _runs = CompositionRuns::enabled();
    assert_cross_scene_cycle(headless_tiny_skia, Cycle::Meeting);
}

#[test]
fn a_cross_scene_cycle_apart_runs_on_alike_in_any_order() {
    assert_cross_scene_cycle(headless_tiny_skia, Cycle::Apart);
}

/// A source of two halves, `RED` then `BLUE`, `2·SIDE` wide, painted
/// faintly.
fn two_halves(cache: &TextureCache) -> El<'static> {
    Layer::with_cache(cache.clone(), iced::widget::row![block(RED), block(BLUE)])
        .opacity(FAINT)
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

/// The snapshot is the source's, over its whole extent. A reader
/// moving over a still source samples it where it lies now, every frame:
/// each pixel of the pane (but a pixel at its edges) shows the inverted
/// colour of the half under it — never the page, as a snapshot covering
/// only what the reader covered before would leave where it moved to.
fn assert_moving_reader(renderer: fn() -> Renderer) {
    let s = TextureCache::new();
    let mut window = Window::new(renderer());
    let mut failures = Vec::new();
    // The pane's offset from the source's corner, per frame.
    let offsets = [0.0, 0.0, 20.0, 40.0, 10.0, 30.0, 0.0];
    for (frame, &dx) in offsets.iter().enumerate() {
        let shot = window.frame(scenes(vec![two_halves(&s), at(dx, 0.0, pane(&s))]));
        if frame == 0 {
            continue;
        }
        for y in (1..SIDE as usize - 1).step_by(3) {
            for x in 1..SIDE as usize - 1 {
                let (px, py) = (AT.0 + dx + x as f32 + 0.5, AT.1 + y as f32 + 0.5);
                let under = if dx + (x as f32) < SIDE { RED } else { BLUE };
                // A pixel against the halves' seam blends both.
                if (dx + x as f32 + 0.5 - SIDE).abs() < 1.0 {
                    continue;
                }
                let got = pixel(&shot, px, py);
                if got != invert(under) {
                    failures.push(format!(
                        "frame {frame}, pane at +{dx}: ({px}, {py}) shows {got:?}, want {:?}",
                        invert(under)
                    ));
                    break;
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_moving_reader_samples_the_whole_snapshot() {
    assert_moving_reader(headless_tiny_skia);
}

/// Every reader of a source shares the source's one snapshot. Three
/// readers at different places read the same version each frame, in
/// whatever order they and the source are drawn, and the window keeps one
/// snapshot and records as many snapshot textures as with a single reader.
fn assert_shared_snapshot(renderer: fn() -> Renderer) {
    const FRAMES: usize = 8;
    let run = |readers: usize, source_first: bool| {
        let s = TextureCache::new();
        let mut window = Window::new(renderer());
        let (_, before) = iced_texture_cache::testing::snapshot_counts(&window.renderer);
        let mut shots = Vec::new();
        let mut live = 0;
        for frame in 0..FRAMES {
            if frame > 0 && colours(frame) != colours(frame - 1) {
                s.invalidate();
            }
            let mut layers = vec![source(&s, colours(frame))];
            for reader in 0..readers {
                let dx = [0.0, 15.0, 30.0][reader];
                layers.push(at(dx, 0.0, pane(&s)));
            }
            if !source_first {
                layers.rotate_left(1);
            }
            shots.push(window.frame(scenes(layers)));
            live = live.max(iced_texture_cache::testing::snapshot_counts(&window.renderer).0);
        }
        let (_, after) = iced_texture_cache::testing::snapshot_counts(&window.renderer);
        (shots, live, after - before)
    };
    let mut failures = Vec::new();
    let (_, one_live, one_records) = run(1, true);
    for source_first in [true, false] {
        let (shots, live, records) = run(3, source_first);
        println!(
            "shared snapshot (source first {source_first}): {live} kept, {records} recorded; \
             one reader: {one_live} kept, {one_records} recorded"
        );
        if live != 1 || one_live != 1 || records != one_records {
            failures.push(format!(
                "source first {source_first}: {live} snapshots kept, {records} recorded; one \
                 reader: {one_live}, {one_records}"
            ));
        }
        for (frame, shot) in shots.iter().enumerate() {
            let want = shown(frame.checked_sub(1).map(colours));
            // Under the first reader alone, under two, under all three.
            for x in [AT.0 + 2.0, AT.0 + 20.0, AT.0 + SIDE - 2.0] {
                let got = pixel(shot, x, AT.1 + SIDE / 2.0);
                if got != want {
                    failures.push(format!(
                        "source first {source_first}, frame {frame}: ({x}) shows {got:?}, want {want:?}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn readers_share_one_snapshot() {
    assert_shared_snapshot(headless_tiny_skia);
}

/// A flat source's translation changes only Vp. The immutable
/// projected pixels and Vc stand, no snapshot texture is recorded or compared
/// again, while the coherent placement version and source frame advance.
#[test]
fn moving_unchanged_snapshot_pixels_updates_only_placement() {
    let source = TextureCache::new();
    let mut window = Window::new(headless_tiny_skia());
    let scene = |x| scenes(vec![source_at(&source, RED, x), pane(&source)]);

    let _ = window.frame(scene(0.0));
    let _ = window.frame(scene(0.0));
    let before = iced_texture_cache::testing::snapshot_version(&window.renderer, &source)
        .expect("the second frame adopts the first completed snapshot");
    let recorded = iced_texture_cache::testing::snapshot_stats(&window.renderer).recorded;

    let _ = window.frame(scene(7.5));
    let _ = window.frame(scene(7.5));
    let after = iced_texture_cache::testing::snapshot_version(&window.renderer, &source)
        .expect("the moved source remains published");
    let recorded_after = iced_texture_cache::testing::snapshot_stats(&window.renderer).recorded;

    assert_eq!(after.0, before.0, "the renderer generation is stable");
    assert_eq!(after.1, before.1, "unchanged projected pixels keep Vc");
    assert_eq!(after.2, before.2 + 1, "one move advances Vp once");
    assert!(after.3 > before.3, "the placement records its source frame");
    assert_eq!(
        recorded_after, recorded,
        "a placement-only move records no pixels"
    );
}

/// A context-root snapshot keeps the texel scale at which the source
/// completed. A reader that has already adopted another window scale reads
/// those immutable projected pixels and their extent; it does not rerender
/// the context at the reader's scale or combine the old pixels with a new
/// placement version.
fn assert_context_snapshot_survives_reader_scale_change(renderer: fn() -> Renderer) {
    const SOURCE_SCALE: f32 = 1.25;
    const READER_SCALE: f32 = 2.0;
    let (source, member) = (TextureCache::new(), TextureCache::new());
    let mut window = Window::new(renderer());

    // Frame 0 completes the projected context at SOURCE_SCALE. The reader
    // also registers its demand but, as a first read of an unpublished source, still sees
    // transparent.
    let _ = window.frame_at_scale(context_scene(&source, &member, RED), SOURCE_SCALE);
    assert_eq!(
        iced_texture_cache::testing::snapshot_version(&window.renderer, &source),
        None,
        "a source has no adopted publication before its next boundary"
    );
    let initial_records = iced_texture_cache::testing::snapshot_stats(&window.renderer).recorded;

    // The reader is deliberately before the current context draw. It must
    // use frame 0's completed 1.25x publication while this frame renders at
    // 2x; the faint current source cannot alter an encoded output byte.
    let shot = window.frame_at_scale(
        scenes(vec![
            pane(&source),
            layer(context_root(&source, &member, RED))
                .opacity(FAINT)
                .into(),
        ]),
        READER_SCALE,
    );
    assert_eq!(
        pixel_at_scale(&shot, READER_SCALE, AT.0 + 4.0, AT.1 + 20.0),
        [0, 255, 255],
        "the completed red context background is read at the new reader scale"
    );
    assert_eq!(
        pixel_at_scale(&shot, READER_SCALE, AT.0 + 20.0, AT.1 + 20.0),
        [255, 0, 255],
        "the completed lifted green member keeps the context snapshot extent"
    );

    let completed = iced_texture_cache::testing::snapshot_version(&window.renderer, &source)
        .expect("frame 1 adopts the context completed at source scale");
    let recorded = iced_texture_cache::testing::snapshot_stats(&window.renderer).recorded;
    assert!(
        recorded > initial_records,
        "the completed projection was recorded"
    );

    // The following boundary adopts the context that frame 1 completed at
    // READER_SCALE. It is a new projection and therefore one new coherent
    // content/placement pair, never the old pixels under a new map.
    let _ = window.frame_at_scale(
        scenes(vec![
            pane(&source),
            layer(context_root(&source, &member, RED))
                .opacity(FAINT)
                .into(),
        ]),
        READER_SCALE,
    );
    let current = iced_texture_cache::testing::snapshot_version(&window.renderer, &source)
        .expect("frame 2 adopts the current-scale context publication");
    assert_eq!(current.0, completed.0, "one renderer generation");
    assert_eq!(
        current.1,
        completed.1 + 1,
        "the new projection advances Vc once"
    );
    assert_eq!(
        current.2,
        completed.2 + 1,
        "Vc and its placement advance together"
    );
    assert!(
        current.3 > completed.3,
        "the pair records its later source frame"
    );
    assert!(
        iced_texture_cache::testing::snapshot_stats(&window.renderer).recorded > recorded,
        "the changed source scale records a new projection, not stale pixels with a new map"
    );
}

#[test]
fn context_snapshot_survives_reader_scale_change() {
    assert_context_snapshot_survives_reader_scale_change(headless_tiny_skia);
}

/// Snapshots live in the renderer's texture store. A dropped
/// renderer's snapshots are freed with it (its store's registry is gone, not
/// kept by the thread), and a renderer created after it — whether or not its
/// store lands at the dropped one's address, which is reported — has a new
/// identity, starts with no snapshot and no record of the dropped one's, and
/// reads the same source handle exactly as a first window does: the page
/// on its first frame, then the frame before.
fn assert_dropped_renderer(renderer: fn() -> Renderer) {
    const FRAMES: usize = 7;
    let s = TextureCache::new();
    let mut failures = Vec::new();
    let drawn = |window: &mut Window, name: &str, failures: &mut Vec<String>| {
        for frame in 0..FRAMES {
            if frame > 0 && colours(frame) != colours(frame - 1) {
                s.invalidate();
            }
            let shot = window.frame(scenes(vec![source(&s, colours(frame)), pane(&s)]));
            let want = shown(frame.checked_sub(1).map(colours));
            let got = centre(&shot);
            if got != want {
                failures.push(format!(
                    "{name} window, frame {frame}: shows {got:?}, want {want:?}"
                ));
            }
        }
    };
    let mut first = Window::new(renderer());
    drawn(&mut first, "first", &mut failures);
    let probe = iced_texture_cache::testing::snapshot_probe(&first.renderer);
    let kept = probe.alive();
    let id = first.renderer.frames_of();
    let address = iced_texture_cache::testing::store_address(&first.renderer);
    drop(first);
    let freed = probe.alive();
    let mut second = Window::new(renderer());
    let reused = iced_texture_cache::testing::store_address(&second.renderer) == address;
    let inherited = iced_texture_cache::testing::snapshot_counts(&second.renderer);
    let second_id = second.renderer.frames_of();
    drawn(&mut second, "second", &mut failures);
    println!(
        "dropped renderer: kept {kept:?} while alive, {freed:?} after the drop; next store \
         at the same address: {reused}; ids {id} then {second_id}; inherited {inherited:?}"
    );
    if kept != Some(1) {
        failures.push(format!(
            "the drawing renderer kept {kept:?} snapshots, want 1"
        ));
    }
    if freed.is_some() {
        failures.push(format!(
            "the dropped renderer's snapshots outlive it: {freed:?}"
        ));
    }
    if second_id == id {
        failures.push(format!(
            "the next renderer has the dropped one's identity {id}"
        ));
    }
    if inherited != (0, 0) {
        failures.push(format!(
            "the next renderer starts with {inherited:?} (snapshots, records)"
        ));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_dropped_renderer_frees_its_snapshots() {
    assert_dropped_renderer(headless_tiny_skia);
}

/// Two windows on one thread, as iced draws
/// them. Window A draws a source `S`; window B names `S` but never draws
/// it, and nothing carries A's snapshots to B (cross-window transport is not
/// built). B's renderer takes and reads only sources it drew itself, so
/// B's pane reads transparent on every frame — never A's pixels placed as
/// if A's logical pixels were B's — and the read is reported once.
fn assert_foreign_source(renderer: fn() -> Renderer) {
    const FRAMES: usize = 6;
    let s = TextureCache::new();
    let mut a = Window::new(renderer());
    let mut b = Window::new(renderer());
    let before = iced_texture_cache::testing::foreign_source_reads();
    let mut failures = Vec::new();
    for frame in 0..FRAMES {
        if frame > 0 && colours(frame) != colours(frame - 1) {
            s.invalidate();
        }
        // Both orders between the windows.
        let shot = if frame % 2 == 0 {
            let _ = a.frame(scenes(vec![source(&s, colours(frame))]));
            b.frame(scenes(vec![pane(&s)]))
        } else {
            let shot = b.frame(scenes(vec![pane(&s)]));
            let _ = a.frame(scenes(vec![source(&s, colours(frame))]));
            shot
        };
        let got = centre(&shot);
        if got != PAGE {
            failures.push(format!(
                "frame {frame}: window B shows {got:?} over a source only A draws, want {PAGE:?}"
            ));
        }
    }
    let reported = iced_texture_cache::testing::foreign_source_reads() - before;
    let (_, recorded) = iced_texture_cache::testing::snapshot_counts(&b.renderer);
    let held = iced_texture_cache::testing::hold_snapshot(&b.renderer, &s).len();
    println!(
        "foreign source: reported {reported} times over {FRAMES} frames; window B recorded \
         {recorded} snapshot textures and holds {held}"
    );
    if recorded != 0 || held != 0 {
        failures.push(format!(
            "window B took a source only A draws: {recorded} snapshot textures recorded, {held} \
             held"
        ));
    }
    if reported != 1 {
        failures.push(format!("reported {reported} times, want once"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_source_of_another_window_reads_nothing() {
    assert_foreign_source(headless_tiny_skia);
}

/// One source cache `S` drawn by two windows'
/// renderers, red in A and blue in B, with a reader in another scene of
/// each. Each reader reads its own renderer's version only — never the
/// other's, whatever order the windows draw in, which window drew `S`
/// first (the registry's insertion order), and with 8 fresh caches per
/// case (fresh ids, so the registry's hash order varies). Each pane shows
/// the page on its first frame, then its own window's colour.
fn assert_shared_cache(renderer: fn() -> Renderer) {
    const FRAMES: usize = 4;
    let mut failures = Vec::new();
    for (a_first, a_draws_first) in [(true, true), (true, false), (false, true), (false, false)] {
        for repeat in 0..8 {
            let s = TextureCache::new();
            let mut a = Window::new(renderer());
            let mut b = Window::new(renderer());
            for frame in 0..FRAMES {
                let scene_a = || scenes(vec![source(&s, RED), pane(&s)]);
                let scene_b = || scenes(vec![source(&s, BLUE), pane(&s)]);
                // On frame 0 the registry's insertion order; then the
                // windows' draw order.
                let a_now = if frame == 0 { a_draws_first } else { a_first };
                let (shot_a, shot_b) = if a_now {
                    let shot_a = a.frame(scene_a());
                    (shot_a, b.frame(scene_b()))
                } else {
                    let shot_b = b.frame(scene_b());
                    (a.frame(scene_a()), shot_b)
                };
                let want = |rgb| if frame == 0 { PAGE } else { invert(rgb) };
                for (name, shot, rgb) in [("A", &shot_a, RED), ("B", &shot_b, BLUE)] {
                    let got = centre(shot);
                    if got != want(rgb) {
                        failures.push(format!(
                            "A first {a_first}, A drew first {a_draws_first}, repeat {repeat}, \
                             frame {frame}: window {name} shows {got:?}, want {:?}",
                            want(rgb)
                        ));
                    }
                }
            }
        }
    }
    println!("shared cache: {} failures", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_cache_drawn_by_two_windows_reads_each_windows_own() {
    assert_shared_cache(headless_tiny_skia);
}

/// A source with a member (`m`), so glass over it reads its flattened
/// picture (the `FLAT` noting), of colour `rgb`, with a frosted pane over
/// it reading it live through `invert(1)`.
fn flat_scene(s: &TextureCache, m: &TextureCache, rgb: [u8; 3]) -> El<'static> {
    let member = Layer::with_cache(
        m.clone(),
        shape().width(16.0).height(16.0).fill(colour(GREEN)),
    )
    .filter_quality(FilterQuality::Bilinear);
    let source = Layer::with_cache(
        s.clone(),
        iced::widget::stack![block(rgb), at(8.0, 8.0, member)],
    )
    .filter_quality(FilterQuality::Bilinear);
    let glass = container(
        iced_texture_cache::frosted(s.clone()).filter(FilterList::new([Filter::Invert(1.0)])),
    )
    .width(SIDE)
    .height(SIDE);
    scenes(vec![source.into(), glass.into()])
}

/// [`flat_scene`] with the glass painted before the source: it reads the
/// source as last noted (the frame before, by this window), never as
/// another window noted it since.
fn flat_scene_glass_first(s: &TextureCache, m: &TextureCache, rgb: [u8; 3]) -> El<'static> {
    let member = Layer::with_cache(
        m.clone(),
        shape().width(16.0).height(16.0).fill(colour(GREEN)),
    )
    .filter_quality(FilterQuality::Bilinear);
    let source = Layer::with_cache(
        s.clone(),
        iced::widget::stack![block(rgb), at(8.0, 8.0, member)],
    )
    .filter_quality(FilterQuality::Bilinear);
    let glass = container(
        iced_texture_cache::frosted(s.clone()).filter(FilterList::new([Filter::Invert(1.0)])),
    )
    .width(SIDE)
    .height(SIDE);
    scenes(vec![glass.into(), source.into()])
}

/// A 3D rendering context's root (the `CONTEXTS` noting) of colour `rgb`,
/// its member lifted towards the eye, read in another scene through
/// `Backdrop::of` (its snapshot, taken as a context).
fn context_scene(s: &TextureCache, m: &TextureCache, rgb: [u8; 3]) -> El<'static> {
    scenes(vec![context_root(s, m, rgb), pane(s)])
}

/// [`context_scene`]'s source: a 3D rendering context's root of colour
/// `rgb`, its member (green, 16 px at (12, 12)) lifted towards the eye.
fn context_root(s: &TextureCache, m: &TextureCache, rgb: [u8; 3]) -> El<'static> {
    let lifted = Layer::with_cache(
        m.clone(),
        shape().width(16.0).height(16.0).fill(colour(GREEN)),
    )
    .transform(iced_texture_cache::transform::TransformList::new().translate_z(30.0))
    .filter_quality(FilterQuality::Bilinear);
    let source = Layer::with_cache(
        s.clone(),
        iced::widget::stack![block(rgb), at(12.0, 12.0, lifted)],
    )
    .perspective(100.0)
    .transform_style(iced_animate::transform::scene::TransformStyle::Preserve3d)
    .filter_quality(FilterQuality::Bilinear);
    source.into()
}

/// One window's scene on a frame: which kind, its caches and colour.
type SceneOf = fn(&TextureCache, &TextureCache, [u8; 3]) -> El<'static>;

/// A window's shots of `scene` with its own colour, drawn alone: the
/// reference a window sharing the caches with others must equal.
fn alone(renderer: fn() -> Renderer, scene: SceneOf, rgb: [u8; 3], frames: usize) -> Vec<Vec<u8>> {
    let (s, m) = (TextureCache::new(), TextureCache::new());
    let mut window = Window::new(renderer());
    (0..frames)
        .map(|_| window.frame(scene(&s, &m, rgb)))
        .collect()
}

/// One source cache drawn by several windows' renderers at once
/// (concurrent publishers), each in its own colour. Glass over it and
/// snapshot reads of it are noted per drawing store (`TILED`, `FLAT`,
/// `CONTEXTS`, `LAYERS`, `TEXTURE_SOURCES`), so each window reads its own
/// drawing — never transparent because another window drew the cache last
/// — and every frame of each window equals that window's scene drawn alone
/// in a fresh renderer, byte for byte. Both draw orders between the
/// windows, on frame 0 and after. Then the second window's renderer is
/// dropped (its notings go at the next boundary: none is left for its
/// store) and a third window starts drawing the cache (re-registration):
/// the first is unaffected throughout and the third equals its scene
/// drawn alone from its own first frame. A flattened picture read by
/// frosted glass, and a 3D context read by `Backdrop::of`.
#[allow(clippy::many_single_char_names)] // windows A, B, C; the source and its member
fn assert_concurrent_publishers(renderer: fn() -> Renderer) {
    const FRAMES: usize = 9;
    const DROP: usize = 3;
    const JOIN: usize = 5;
    let mut failures = Vec::new();
    let kinds: [(&str, SceneOf); 3] = [
        ("flattened", flat_scene),
        ("flattened, glass first", flat_scene_glass_first),
        ("context", context_scene),
    ];
    for (kind, scene) in kinds {
        let want_a = alone(renderer, scene, RED, FRAMES);
        let want_b = alone(renderer, scene, BLUE, DROP);
        let want_c = alone(renderer, scene, [255, 200, 0], FRAMES - JOIN);
        for a_first in [true, false] {
            let case = format!("{kind}, A first {a_first}");
            let (s, m) = (TextureCache::new(), TextureCache::new());
            let mut a = Window::new(renderer());
            let mut b = Some(Window::new(renderer()));
            let mut c: Option<Window> = None;
            let mut b_store = None;
            // B's interface outlives its renderer (its layers live on):
            // only the store's drop can let go of what it noted.
            let mut b_interface = None;
            for frame in 0..FRAMES {
                if frame == DROP {
                    b_store = b.take().map(|mut b| {
                        b_interface = b.cache.take();
                        b.renderer.frames_of()
                    });
                }
                if frame == JOIN {
                    c = Some(Window::new(renderer()));
                }
                let first = (frame % 2 == 0) == a_first;
                let mut others: Vec<(&str, &mut Window, [u8; 3])> = Vec::new();
                if let Some(b) = b.as_mut() {
                    others.push(("B", b, BLUE));
                }
                if let Some(c) = c.as_mut() {
                    others.push(("C", c, [255, 200, 0]));
                }
                let mut shots = Vec::new();
                if first {
                    shots.push(("A", a.frame(scene(&s, &m, RED))));
                }
                for (name, window, rgb) in others {
                    shots.push((name, window.frame(scene(&s, &m, rgb))));
                }
                if !first {
                    shots.push(("A", a.frame(scene(&s, &m, RED))));
                }
                for (name, shot) in shots {
                    let want = match name {
                        "A" => &want_a[frame],
                        "B" => &want_b[frame],
                        _ => &want_c[frame - JOIN],
                    };
                    let differ = shot.iter().zip(want).filter(|(a, b)| a != b).count();
                    if differ > 0 {
                        failures.push(format!(
                            "{case}, frame {frame}: window {name}: {differ} values differ from \
                             its scene drawn alone (centre {:?}, want {:?})",
                            centre(&shot),
                            centre(want)
                        ));
                    }
                }
                if let Some(store) = b_store.filter(|_| frame > DROP) {
                    let left = iced_texture_cache::testing::glass_registrations(store);
                    if left != 0 {
                        failures.push(format!(
                            "{case}, frame {frame}: {left} notings of the dropped window's store \
                             are left"
                        ));
                    }
                }
            }
            drop(b_interface);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn concurrent_publishers_read_each_their_own() {
    assert_concurrent_publishers(headless_tiny_skia);
}

/// The premise every test here rests on: a source painted at [`FAINT`]
/// changes no stored value, over ANY stored value, in the backend's own
/// blending space (encoded bytes on tiny-skia, linear light on wgpu, where
/// the sRGB encode is steepest at black, 12.92). Columns of every grey
/// `0..=255`, one device pixel wide, under a faint white source (top half)
/// and a faint black one (bottom half): the frame must equal the columns
/// alone, byte for byte.
fn assert_faint_paint_is_invisible(renderer: fn() -> Renderer) {
    let width = SIZE.0 as usize;
    let half = SIZE.1 / 2.0;
    let faint = |cache: &TextureCache, rgb: [u8; 3], y: f32| {
        at(
            0.0,
            y,
            Layer::with_cache(
                cache.clone(),
                shape().width(SIZE.0).height(half).fill(colour(rgb)),
            )
            .opacity(FAINT)
            .filter_quality(FilterQuality::Bilinear),
        )
    };
    let mut failures = Vec::new();
    for start in (0..=255_usize).step_by(width) {
        let greys: Vec<u8> = (start..=255.min(start + width - 1))
            .map(|v| v as u8)
            .collect();
        let columns = || -> Vec<El<'static>> {
            greys
                .iter()
                .enumerate()
                .map(|(x, &v)| {
                    at(
                        x as f32,
                        0.0,
                        shape().width(1.0).height(SIZE.1).fill(colour([v; 3])),
                    )
                })
                .collect()
        };
        // A stack takes its first child's size: fill the window instead.
        let window = |layers: Vec<El<'static>>| -> El<'static> {
            iced::widget::Stack::with_children(layers)
                .width(iced::Length::Fill)
                .height(iced::Length::Fill)
                .into()
        };
        let (white, black) = (TextureCache::new(), TextureCache::new());
        let mut plain = Window::new(renderer());
        let mut painted = Window::new(renderer());
        let want = plain.frame(window(columns()));
        let mut layers = columns();
        layers.push(faint(&white, PAGE, 0.0));
        layers.push(faint(&black, [0, 0, 0], half));
        let got = painted.frame(window(layers));
        for (x, &v) in greys.iter().enumerate() {
            for y in [0.0, half] {
                let (w, g) = (pixel(&want, x as f32, y), pixel(&got, x as f32, y));
                if w != [v; 3] {
                    failures.push(format!("grey {v} at ({x}, {y}): drawn alone as {w:?}"));
                }
                if w != g {
                    failures.push(format!("grey {v} at ({x}, {y}): {g:?}, alone {w:?}"));
                }
            }
        }
        if want != got {
            failures.push(format!("greys from {start}: the frames differ"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn faint_paint_is_invisible() {
    assert_faint_paint_is_invisible(headless_tiny_skia);
}

struct ForcedTiles(bool);

impl ForcedTiles {
    fn enabled() -> Self {
        let previous = iced_texture_cache::testing::force_tiles_setting();
        iced_texture_cache::testing::force_tiles(true);
        Self(previous)
    }
}

impl Drop for ForcedTiles {
    fn drop(&mut self) {
        iced_texture_cache::testing::force_tiles(self.0);
    }
}

fn assert_two_publishers_observe_damage(renderer: fn() -> Renderer) {
    use iced_texture_cache::Record;
    use iced_texture_cache::testing::tile_work;

    let mut first = Window::new(renderer());
    let mut second = Window::new(renderer());
    let cache = TextureCache::new();
    let record = |window: &mut Window| window.renderer.record(&cache, Size::new(1, 1), 1., |_| {});
    assert_eq!(record(&mut first), Record::Fresh);
    assert_eq!(record(&mut second), Record::Fresh);
    cache.invalidate();
    assert_eq!(record(&mut first), Record::Fresh);
    assert_eq!(record(&mut first), Record::Reused);
    assert_eq!(record(&mut second), Record::Fresh);

    // An invalidation during the first store's record belongs to its next
    // record, even if the second store acknowledges it before then.
    cache.invalidate();
    assert_eq!(
        first.renderer.record(&cache, Size::new(1, 1), 1., |_| {
            cache.invalidate();
        }),
        Record::Fresh
    );
    assert_eq!(record(&mut second), Record::Fresh);
    assert_eq!(record(&mut first), Record::Fresh);

    let make = |rgb| -> El<'static> { Layer::with_cache(cache.clone(), block(rgb)).into() };
    for _ in 0..3 {
        first.frame(make(RED));
        second.frame(make(RED));
    }
    cache.invalidate();
    for window in [&mut first, &mut second] {
        assert_eq!(pixel(&window.frame(make(GREEN)), 8., 8.), GREEN);
    }

    let _tiles = ForcedTiles::enabled();
    let size = Size::new(2200., 40.);
    let make = |rgb| -> El<'static> {
        Layer::with_cache(
            cache.clone(),
            iced::widget::row![block(rgb), space().width(2100.)],
        )
        .into()
    };
    for _ in 0..3 {
        first.frame_sized(make(RED), size, 1.);
        second.frame_sized(make(RED), size, 1.);
    }
    cache.invalidate_region(Rectangle::with_size(Size::new(SIDE, SIDE)));
    for window in [&mut second, &mut first] {
        let before = tile_work().1;
        let shot = window.frame_sized(make(GREEN), size, 1.);
        let i = (8 * size.width as usize + 8) * 4;
        assert_eq!(&shot[i..i + 3], &GREEN);
        assert_eq!(tile_work().1 - before, 1, "only the first tile was damaged");
    }
}

#[test]
fn two_publishers_observe_damage() {
    assert_two_publishers_observe_damage(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    /// Tests here whose GPU renderer uses more than the default video memory.
    const GPU_MIB: &[(&str, u64)] = &[];

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_for(GPU_MIB, 160)
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn magnified_snapshot_remains_visible() {
        assert_magnified_snapshot(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn two_publishers_observe_damage() {
        assert_two_publishers_observe_damage(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn reversed_scene_order_reads_alike() {
        assert_reversed_order(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn frosted_and_backdrop_share_boundary_versions() {
        assert_frosted_and_backdrop_share_boundary(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn frosted_and_backdrop_share_partitioned_boundary_versions() {
        let _parts = PartitionedSnapshots::enabled();
        assert_frosted_and_backdrop_share_boundary(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn desktop_placement_uses_window_dpi_through_supersampled_recordings() {
        assert_desktop_window_scale(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn cached_desktop_reader_tracks_its_window_placement() {
        assert_cached_desktop_reader(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn foreign_widgets_import_gpu_pixels_while_idle() {
        assert_foreign_widgets_import_explicitly_mapped_pixels(
            headless_wgpu(),
            headless_wgpu(),
            true,
            true,
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn foreign_widgets_convert_gpu_pixels_for_cpu() {
        assert_foreign_widgets_import_explicitly_mapped_pixels(
            headless_wgpu(),
            headless_tiny_skia(),
            true,
            true,
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn foreign_widgets_convert_cpu_pixels_for_gpu() {
        assert_foreign_widgets_import_explicitly_mapped_pixels(
            headless_tiny_skia(),
            headless_wgpu(),
            true,
            true,
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn snapshot_windows_are_one_filter_lattice() {
        assert_snapshot_windows_are_one_filter_lattice(headless_wgpu, None);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn configured_mapping_and_clips_share_one_resolved_read() {
        assert_configured_mapping_and_clips(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn context_snapshot_survives_reader_scale_change() {
        assert_context_snapshot_survives_reader_scale_change(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_hidden_reader_reads_the_latest_snapshot() {
        assert_hidden_reader(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_closed_source_reads_nothing() {
        assert_source_closure(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_source_made_anew_reads_on() {
        assert_source_remade(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_source_removed_then_drawn_again_reads_each_frame_before() {
        assert_removal_and_return(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_new_interface_reads_on_and_a_new_renderer_starts_anew() {
        assert_new_publisher(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_cross_scene_cycle_reads_alike_in_any_order() {
        assert_cross_scene_cycle(headless_wgpu, Cycle::Meeting);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn composition_runs_preserve_cross_scene_capture_history() {
        let _runs = CompositionRuns::enabled();
        assert_cross_scene_cycle(headless_wgpu, Cycle::Meeting);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_cross_scene_cycle_apart_runs_on_alike_in_any_order() {
        assert_cross_scene_cycle(headless_wgpu, Cycle::ApartOrFaded);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_moving_reader_samples_the_whole_snapshot() {
        assert_moving_reader(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn readers_share_one_snapshot() {
        assert_shared_snapshot(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_dropped_renderer_frees_its_snapshots() {
        assert_dropped_renderer(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_source_of_another_window_reads_nothing() {
        assert_foreign_source(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn concurrent_publishers_read_each_their_own() {
        assert_concurrent_publishers(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_cache_drawn_by_two_windows_reads_each_windows_own() {
        assert_shared_cache(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn faint_paint_is_invisible() {
        assert_faint_paint_is_invisible(headless_wgpu);
    }

    /// Sibling windows created from the same GPU device share published
    /// snapshot textures directly on the GPU with zero CPU readbacks, zero
    /// CPU uploads, accurate pixel updates across frames, and zero re-adopts
    /// on Vp-only placement moves.
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)]
    fn same_device_sibling_windows_share_gpu_textures_with_zero_cpu_copies() {
        let publisher_renderer = headless_wgpu();
        let reader_renderer = iced_texture_cache::testing::sibling_window(&publisher_renderer);
        let pub_dev = iced_texture_cache::testing::gpu_device_id(&publisher_renderer);
        let read_dev = iced_texture_cache::testing::gpu_device_id(&reader_renderer);
        assert!(pub_dev.is_some());
        assert_eq!(
            pub_dev, read_dev,
            "sibling windows must share one monotonic GpuDeviceId"
        );

        let scope = PublicationScope::new();
        let publisher = scope.publisher(window::Id::unique());
        let source = TextureCache::new();
        let mut source_window = Window::new(publisher_renderer);
        let mut reader_window = Window::new(reader_renderer);

        let published = |rgb: [u8; 3], x: f32| -> El<'static> {
            publishing(
                publisher,
                Layer::with_cache(source.clone(), block(rgb))
                    .translate(Vector::new(x, 0.0))
                    .filter_quality(FilterQuality::Bilinear),
            )
            .into()
        };
        let readers = || -> El<'static> {
            let frosted_pane: El<'static> = frosted(source.clone())
                .publisher(publisher)
                .mapping(Mapping::at_origin())
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(SIDE)
                .height(SIDE)
                .into();
            let desktop_pane: El<'static> = layer(space().width(SIDE).height(SIDE))
                .backdrop_filter(FilterList::new([Filter::Brightness(1.0)]))
                .backdrop(
                    Backdrop::of(source.clone())
                        .publisher(publisher)
                        .mapping(SourceMapping::Desktop(DesktopOrigins {
                            source: Point::ORIGIN,
                            reader: Point::ORIGIN,
                        }))
                        .edge(BackdropEdge::Surrounding),
                )
                .filter_quality(FilterQuality::Bilinear)
                .into();
            iced::widget::Stack::with_children([
                space().width(SIZE.0).height(SIZE.1).into(),
                at(0.0, 0.0, frosted_pane),
                at(50.0, 0.0, desktop_pane),
            ])
            .into()
        };

        let exports_before = iced_texture_cache::testing::transport_exports();
        let imports_before = iced_texture_cache::testing::transport_imports();
        let shares_before = iced_texture_cache::testing::gpu_transport_shares();
        let adopts_before = iced_texture_cache::testing::gpu_transport_adopts();

        // Establish claim and reader interest.
        let _ = source_window.frame(published(RED, 50.0));
        let first = reader_window.frame(readers());
        assert_eq!(pixel(&first, 20.0, 20.0), PAGE);

        // Publish RED -> BLUE -> GREEN across three frames with zero CPU copies.
        for (idx, rgb) in [RED, BLUE, GREEN].into_iter().enumerate() {
            if idx > 0 {
                source.invalidate();
                // Draw the new content into frame N, then publish it at frame N+1's boundary.
                let _ = source_window.frame(published(rgb, 50.0));
            }
            let _ = source_window.frame(published(rgb, 50.0));
            let shot = reader_window.frame(readers());
            assert_eq!(pixel(&shot, 20.0, 20.0), rgb, "Frosted sibling frame {idx}");
            assert_eq!(
                pixel(&shot, 70.0, 20.0),
                rgb,
                "Backdrop::of Desktop sibling frame {idx}"
            );
        }

        let shares_after_updates = iced_texture_cache::testing::gpu_transport_shares();
        let adopts_after_updates = iced_texture_cache::testing::gpu_transport_adopts();
        assert_eq!(
            iced_texture_cache::testing::transport_exports() - exports_before,
            0,
            "same-device sibling sharing must perform 0 CPU readbacks"
        );
        assert_eq!(
            iced_texture_cache::testing::transport_imports() - imports_before,
            0,
            "same-device sibling sharing must perform 0 CPU uploads"
        );
        assert!(
            shares_after_updates - shares_before >= 3,
            "expected >= 3 zero-copy GPU shares, got {}",
            shares_after_updates - shares_before
        );
        assert!(
            adopts_after_updates - adopts_before >= 3,
            "expected >= 3 zero-copy GPU adopts, got {}",
            adopts_after_updates - adopts_before
        );

        // Vp-only move: move the source away from x=50 without changing pixels.
        let _ = source_window.frame(published(GREEN, 0.0));
        let _ = source_window.frame(published(GREEN, 0.0));
        let moved = reader_window.frame(readers());
        assert_eq!(
            pixel(&moved, 20.0, 20.0),
            GREEN,
            "explicit mapping stays green"
        );
        assert_eq!(
            pixel(&moved, 70.0, 20.0),
            PAGE,
            "Desktop mapping follows the moved placement"
        );
        assert_eq!(
            iced_texture_cache::testing::gpu_transport_shares(),
            shares_after_updates,
            "Vp-only move must reuse existing GPU views without re-sharing"
        );
        assert_eq!(
            iced_texture_cache::testing::gpu_transport_adopts(),
            adopts_after_updates,
            "Vp-only move must reuse existing adopted GPU textures"
        );
        assert_eq!(
            iced_texture_cache::testing::transport_exports() - exports_before,
            0
        );
        assert_eq!(
            iced_texture_cache::testing::transport_imports() - imports_before,
            0
        );
    }

    /// Copy-on-write immutability: when a sibling window freezes frame 1's
    /// shared GPU texture and the publisher overwrites its source across
    /// multiple subsequent frames (recycling spares), the sibling's frame 1
    /// render must remain bit-exact and never be corrupted in place.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn same_device_gpu_share_is_copy_on_write_immutable() {
        let publisher_renderer = headless_wgpu();
        let reader_renderer = iced_texture_cache::testing::sibling_window(&publisher_renderer);

        let scope = PublicationScope::new();
        let publisher = scope.publisher(window::Id::unique());
        let source = TextureCache::new();
        let mut source_window = Window::new(publisher_renderer);
        let mut reader_window = Window::new(reader_renderer);

        let published = |rgb: [u8; 3]| -> El<'static> {
            publishing(
                publisher,
                Layer::with_cache(source.clone(), block(rgb))
                    .filter_quality(FilterQuality::Bilinear),
            )
            .into()
        };
        let reader = || -> El<'static> {
            frosted(source.clone())
                .publisher(publisher)
                .mapping(Mapping::at_origin())
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(SIDE)
                .height(SIDE)
                .into()
        };

        let exports_before = iced_texture_cache::testing::transport_exports();
        let imports_before = iced_texture_cache::testing::transport_imports();

        // Publish V1 (RED) and verify reader sees RED.
        let _ = source_window.frame(published(RED));
        let _ = reader_window.frame(reader());
        let _ = source_window.frame(published(RED));
        let v1_shot = reader_window.frame(reader());
        assert_eq!(pixel(&v1_shot, 20.0, 20.0), RED);

        // Freeze reader's next frame boundary on V1 (RED) BEFORE drawing it.
        let size = Size::new(SIZE.0, SIZE.1);
        let target = FrameTarget::new(Size::new(SIZE.0 as u32, SIZE.1 as u32), 1.0).unwrap();
        reader_window
            .renderer
            .begin_frame(target)
            .expect("not recording");

        // Now advance the publisher through BLUE (V2: V1's texture moves to
        // `spares`) and GREEN (V3: publisher attempts to reuse the spare
        // texture in place). Copy-on-write via `StoredView::is_unshared()`
        // must allocate fresh storage instead of overwriting V1's texture.
        source.invalidate();
        let _ = source_window.frame(published(BLUE));
        let _ = source_window.frame(published(BLUE));
        source.invalidate();
        let _ = source_window.frame(published(GREEN));
        let _ = source_window.frame(published(GREEN));

        // Now finish drawing reader's frozen V1 frame.
        let cache = reader_window.cache.take().unwrap();
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(reader(), size, cache, &mut reader_window.renderer);
        let _ = ui.update(
            &[Event::Window(
                window::Event::RedrawRequested(Instant::now()),
            )],
            mouse::Cursor::Unavailable,
            &mut reader_window.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        reader_window.renderer.reset(Rectangle::with_size(size));
        ui.draw(
            &mut reader_window.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        reader_window.cache = Some(ui.into_cache());
        let frozen_shot = reader_window
            .renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("frozen V1 frame");

        assert_eq!(
            pixel(&frozen_shot, 20.0, 20.0),
            RED,
            "publisher spare reuse must NEVER corrupt a sibling window's immutable GPU snapshot"
        );

        // On its next frame, reader adopts the latest published GREEN cleanly.
        let latest = reader_window.frame(reader());
        assert_eq!(pixel(&latest, 20.0, 20.0), GREEN);
        assert_eq!(
            iced_texture_cache::testing::transport_exports() - exports_before,
            0
        );
        assert_eq!(
            iced_texture_cache::testing::transport_imports() - imports_before,
            0
        );
    }

    /// Multi-part tiled snapshots, non-1.0 scale, GPU mipmap reduction, and
    /// simulated receiver transfer repartitioning (`adopt_gpu_transfer_subrect`)
    /// all operate cleanly with zero CPU readbacks and zero CPU uploads.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn same_device_gpu_share_supports_multipart_tiled_mipmaps_and_repartition() {
        struct RestoreAll;
        impl Drop for RestoreAll {
            fn drop(&mut self) {
                iced_texture_cache::testing::simulate_transfer_texture_size(None);
                snapshot_tiling(SnapshotTiling::Auto);
            }
        }
        let _restore = RestoreAll;

        let publisher_renderer = headless_wgpu();
        let whole_reader_renderer =
            iced_texture_cache::testing::sibling_window(&publisher_renderer);
        let split_reader_renderer =
            iced_texture_cache::testing::sibling_window(&publisher_renderer);

        let scope = PublicationScope::new();
        let publisher = scope.publisher(window::Id::unique());
        let source = TextureCache::new();
        let mut source_window = Window::new(publisher_renderer);
        let mut whole_reader = Window::new(whole_reader_renderer);
        let mut split_reader = Window::new(split_reader_renderer);

        let published = || -> El<'static> {
            let left: El<'static> = shape().width(48.0).height(48.0).fill(colour(RED)).into();
            let right: El<'static> = shape().width(48.0).height(48.0).fill(colour(BLUE)).into();
            let picture = iced::widget::row![left, right];
            publishing(
                publisher,
                Layer::with_cache(source.clone(), picture).filter_quality(FilterQuality::Bilinear),
            )
            .into()
        };
        // Minified 4x so `Pixels::read_mip_window_clipped` runs `reduce_gpu`
        // on the adopted same-device GPU snapshot parts.
        let minified_reader = || -> El<'static> {
            frosted(source.clone())
                .publisher(publisher)
                .mapping(
                    Mapping::new(Homography::from(Affine::with_scale(4.0, 4.0)))
                        .expect("valid scale"),
                )
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(24.0)
                .height(12.0)
                .into()
        };

        let exports_before = iced_texture_cache::testing::transport_exports();
        let imports_before = iced_texture_cache::testing::transport_imports();
        let shares_before = iced_texture_cache::testing::gpu_transport_shares();
        let adopts_before = iced_texture_cache::testing::gpu_transport_adopts();

        // Force multi-part tiled capture at scale 1.5 (144×72 physical texels -> multiple tiles).
        snapshot_tiling(SnapshotTiling::Tiles {
            side: 48,
            reuse: true,
        });
        let _ = source_window.frame_at_scale(published(), 1.5);
        let _ = whole_reader.frame(minified_reader());
        let _ = split_reader.frame(minified_reader());
        let _ = source_window.frame_at_scale(published(), 1.5);

        let ref_shot = whole_reader.frame(minified_reader());
        // Narrow receiver limit forces GPU-to-GPU sub-rect repartitioning.
        iced_texture_cache::testing::simulate_transfer_texture_size(Some(32));
        let split_shot = split_reader.frame(minified_reader());
        iced_texture_cache::testing::simulate_transfer_texture_size(None);

        // Left half of minified pane samples RED; right half samples BLUE.
        assert_eq!(pixel(&ref_shot, 4.0, 6.0), RED, "left half mipmap");
        assert_eq!(pixel(&ref_shot, 20.0, 6.0), BLUE, "right half mipmap");
        assert_eq!(
            split_shot, ref_shot,
            "GPU sub-rect repartition must match unpartitioned same-device GPU read"
        );
        assert_eq!(
            iced_texture_cache::testing::transport_exports() - exports_before,
            0,
            "tiled/mipmapped/repartitioned same-device sharing must perform 0 CPU readbacks"
        );
        assert_eq!(
            iced_texture_cache::testing::transport_imports() - imports_before,
            0,
            "tiled/mipmapped/repartitioned same-device sharing must perform 0 CPU uploads"
        );
        assert!(iced_texture_cache::testing::gpu_transport_shares() > shares_before);
        assert!(iced_texture_cache::testing::gpu_transport_adopts() > adopts_before);
    }

    /// Two independent `WgpuRenderer`s on separate `wgpu::Device` instances
    /// must receive distinct `GpuDeviceId`s (never trusting `wgpu::Device::eq`)
    /// and fall back cleanly to CPU staging transport with accurate pixels.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn cross_device_wgpu_windows_fall_back_cleanly_to_cpu_transport() {
        let dev_a = headless_wgpu();
        let dev_b = headless_wgpu();
        let id_a = iced_texture_cache::testing::gpu_device_id(&dev_a);
        let id_b = iced_texture_cache::testing::gpu_device_id(&dev_b);
        assert!(id_a.is_some() && id_b.is_some());
        assert_ne!(
            id_a, id_b,
            "separate wgpu::Device instances must have distinct monotonic GpuDeviceIds"
        );

        let scope = PublicationScope::new();
        let publisher = scope.publisher(window::Id::unique());
        let source = TextureCache::new();
        let mut source_window = Window::new(dev_a);
        let mut reader_window = Window::new(dev_b);

        let published = |rgb: [u8; 3]| -> El<'static> {
            publishing(
                publisher,
                Layer::with_cache(source.clone(), block(rgb))
                    .filter_quality(FilterQuality::Bilinear),
            )
            .into()
        };
        let reader = || -> El<'static> {
            frosted(source.clone())
                .publisher(publisher)
                .mapping(Mapping::at_origin())
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(SIDE)
                .height(SIDE)
                .into()
        };

        let exports_before = iced_texture_cache::testing::transport_exports();
        let imports_before = iced_texture_cache::testing::transport_imports();
        let shares_before = iced_texture_cache::testing::gpu_transport_shares();
        let adopts_before = iced_texture_cache::testing::gpu_transport_adopts();

        let _ = source_window.frame(published(RED));
        let _ = reader_window.frame(reader());
        let _ = source_window.frame(published(RED));
        iced_test::futures::futures::executor::block_on(
            iced_texture_cache::testing::wait_for_publication(&scope, publisher, source.id()),
        );
        let shot_red = reader_window.frame(reader());
        assert_eq!(pixel(&shot_red, 20.0, 20.0), RED);

        source.invalidate();
        let _ = source_window.frame(published(BLUE));
        let _ = source_window.frame(published(BLUE));
        iced_test::futures::futures::executor::block_on(
            iced_texture_cache::testing::wait_for_publication(&scope, publisher, source.id()),
        );
        let shot_blue = reader_window.frame(reader());
        assert_eq!(pixel(&shot_blue, 20.0, 20.0), BLUE);

        assert_eq!(
            iced_texture_cache::testing::gpu_transport_shares() - shares_before,
            0,
            "cross-device wgpu windows must not attempt same-device GPU sharing"
        );
        assert_eq!(
            iced_texture_cache::testing::gpu_transport_adopts() - adopts_before,
            0
        );
        assert!(
            iced_texture_cache::testing::transport_exports() - exports_before >= 2,
            "cross-device wgpu windows must use host readback"
        );
        assert!(
            iced_texture_cache::testing::transport_imports() - imports_before >= 2,
            "cross-device wgpu windows must use host upload"
        );
    }

    /// Mixed readers: a wgpu publisher serving a same-device wgpu sibling AND
    /// a late-joining `tiny-skia` reader in one `PublicationScope`. The sibling
    /// gets zero-copy GPU sharing immediately; when `tiny-skia` joins late,
    /// the domain triggers host readback for the already-published version and
    /// both readers stay accurate across subsequent updates.
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)]
    fn mixed_same_device_gpu_and_late_tiny_skia_readers_both_receive_accurate_pixels() {
        let publisher_renderer = headless_wgpu();
        let sibling_renderer = iced_texture_cache::testing::sibling_window(&publisher_renderer);
        let cpu_renderer = headless_tiny_skia();

        let scope = PublicationScope::new();
        let publisher = scope.publisher(window::Id::unique());
        let source = TextureCache::new();
        let mut source_window = Window::new(publisher_renderer);
        let mut gpu_reader = Window::new(sibling_renderer);
        let mut cpu_reader = Window::new(cpu_renderer);

        let published = |colour_val: Color| -> El<'static> {
            publishing(
                publisher,
                Layer::with_cache(
                    source.clone(),
                    shape().width(SIDE).height(SIDE).fill(colour_val),
                )
                .filter_quality(FilterQuality::Bilinear),
            )
            .into()
        };
        let reader = || -> El<'static> {
            frosted(source.clone())
                .publisher(publisher)
                .mapping(Mapping::at_origin())
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(SIDE)
                .height(SIDE)
                .into()
        };

        let exports_before = iced_texture_cache::testing::transport_exports();
        let imports_before = iced_texture_cache::testing::transport_imports();
        let shares_before = iced_texture_cache::testing::gpu_transport_shares();
        let adopts_before = iced_texture_cache::testing::gpu_transport_adopts();

        // Phase 1: only same-device GPU sibling reader is active.
        let translucent_red = Color::from_rgba8(255, 0, 0, 0.5);
        let _ = source_window.frame(published(translucent_red));
        let _ = gpu_reader.frame(reader());
        let _ = source_window.frame(published(translucent_red));
        let gpu_v1 = gpu_reader.frame(reader());
        let gpu_v1_px = pixel(&gpu_v1, 20.0, 20.0);
        assert!(
            gpu_v1_px[0] > 240 && gpu_v1_px[1] > 100 && gpu_v1_px[1] < 220,
            "expected translucent red blended over white, got {gpu_v1_px:?}"
        );
        assert_eq!(
            iced_texture_cache::testing::transport_exports() - exports_before,
            0,
            "phase 1 must do 0 host readbacks"
        );
        assert_eq!(
            iced_texture_cache::testing::transport_imports() - imports_before,
            0,
            "phase 1 must do 0 host uploads"
        );
        assert_eq!(
            iced_texture_cache::testing::gpu_transport_shares() - shares_before,
            1
        );
        assert_eq!(
            iced_texture_cache::testing::gpu_transport_adopts() - adopts_before,
            1
        );

        // Phase 2: late-joining tiny-skia reader joins WITHOUT mutating source content.
        let cpu_initial = cpu_reader.frame(reader());
        assert_eq!(pixel(&cpu_initial, 20.0, 20.0), PAGE);
        // Publisher runs its next boundary (same V1!); Domain must see host bytes missing.
        let _ = source_window.frame(published(translucent_red));
        iced_test::futures::futures::executor::block_on(
            iced_texture_cache::testing::wait_for_publication(&scope, publisher, source.id()),
        );
        let cpu_v1 = cpu_reader.frame(reader());
        let cpu_v1_px = pixel(&cpu_v1, 20.0, 20.0);
        // Translucent red over white in tiny-skia's sRGB blending (~[255, 127..128, 127..128]).
        assert!(
            cpu_v1_px[0] > 240 && cpu_v1_px[1] > 100 && cpu_v1_px[1] < 160,
            "late-joining tiny-skia reader must receive converted V1 pixels, got {cpu_v1_px:?}"
        );
        assert_eq!(
            iced_texture_cache::testing::transport_exports() - exports_before,
            1,
            "late-joining tiny-skia reader triggers exactly 1 host readback"
        );
        assert_eq!(
            iced_texture_cache::testing::transport_imports() - imports_before,
            1,
            "only tiny-skia imports host bytes"
        );
        assert_eq!(
            iced_texture_cache::testing::gpu_transport_shares() - shares_before,
            1,
            "GPU share for V1 was already published and must not be duplicated"
        );

        // Phase 3: update content to opaque BLUE while BOTH readers are active.
        // Invalidate after `begin_frame` (as iced's `view()` does) so the
        // first frame draws BLUE and the next frame's boundary publishes V2
        // exactly once.
        let _ = source_window.frame_sized_with(Size::new(SIZE.0, SIZE.1), 1.0, || {
            source.invalidate();
            published(colour(BLUE))
        });
        let _ = source_window.frame(published(colour(BLUE)));
        // Same-device GPU sibling sees BLUE immediately without waiting for TransferPump.
        let gpu_v2 = gpu_reader.frame(reader());
        assert_eq!(pixel(&gpu_v2, 20.0, 20.0), BLUE);
        // Wait for async host readback for tiny-skia.
        iced_test::futures::futures::executor::block_on(
            iced_texture_cache::testing::wait_for_publication(&scope, publisher, source.id()),
        );
        let cpu_v2 = cpu_reader.frame(reader());
        assert_eq!(pixel(&cpu_v2, 20.0, 20.0), BLUE);
        assert_eq!(
            iced_texture_cache::testing::gpu_transport_shares() - shares_before,
            2
        );
        assert_eq!(
            iced_texture_cache::testing::gpu_transport_adopts() - adopts_before,
            2
        );
        assert_eq!(
            iced_texture_cache::testing::transport_exports() - exports_before,
            2
        );
        assert_eq!(
            iced_texture_cache::testing::transport_imports() - imports_before,
            2
        );
    }

    /// Benchmarks 1920x1080 same-device sibling-window frame sharing latency
    /// across 10 steady-state frames, verifying zero CPU readbacks/uploads
    /// and pixel-accurate output on every frame.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn same_device_1080p_frame_sharing_latency_benchmark() {
        let publisher_renderer = headless_wgpu();
        let reader_renderer = iced_texture_cache::testing::sibling_window(&publisher_renderer);

        let scope = PublicationScope::new();
        let publisher = scope.publisher(window::Id::unique());
        let source = TextureCache::new();
        let mut source_window = Window::new(publisher_renderer);
        let mut reader_window = Window::new(reader_renderer);
        let full_hd = Size::new(1920.0, 1080.0);

        let published = |rgb: [u8; 3]| -> El<'static> {
            publishing(
                publisher,
                Layer::with_cache(
                    source.clone(),
                    shape()
                        .width(full_hd.width)
                        .height(full_hd.height)
                        .fill(colour(rgb)),
                )
                .filter_quality(FilterQuality::Bilinear),
            )
            .into()
        };
        let reader = || -> El<'static> {
            frosted(source.clone())
                .publisher(publisher)
                .mapping(Mapping::at_origin())
                .filter(FilterList::new([Filter::Brightness(1.0)]))
                .width(full_hd.width)
                .height(full_hd.height)
                .into()
        };

        // Warmup: establish claim, reader interest, pipelines, and textures,
        // leaving `BLUE` drawn in `source` ready for steady-state iteration 0.
        let _ = source_window.frame_sized(published(RED), full_hd, 1.0);
        let _ = reader_window.frame_sized(reader(), full_hd, 1.0);
        let _ = source_window.frame_sized_with(full_hd, 1.0, || {
            source.invalidate();
            published(BLUE)
        });
        let warm = reader_window.frame_sized(reader(), full_hd, 1.0);
        let center_idx = (540 * 1920 + 960) * 4;
        assert_eq!(&warm[center_idx..center_idx + 3], &RED);

        let exports_before = iced_texture_cache::testing::transport_exports();
        let imports_before = iced_texture_cache::testing::transport_imports();
        let shares_before = iced_texture_cache::testing::gpu_transport_shares();
        let adopts_before = iced_texture_cache::testing::gpu_transport_adopts();

        let palette = [BLUE, GREEN, RED];
        let mut samples_ms = Vec::with_capacity(10);
        for i in 0..10_usize {
            let expected = palette[i % palette.len()];
            let next = palette[(i + 1) % palette.len()];
            let started = Instant::now();
            // Steady-state frame: publisher's boundary publishes `expected` via
            // zero-copy GPU share, then draws `next`; reader draws and reads
            // `expected` at 1920x1080.
            let _ = source_window.frame_sized_with(full_hd, 1.0, || {
                source.invalidate();
                published(next)
            });
            let shot = reader_window.frame_sized(reader(), full_hd, 1.0);
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(&shot[center_idx..center_idx + 3], &expected, "frame {i}");
            samples_ms.push(elapsed_ms);
        }

        let exports = iced_texture_cache::testing::transport_exports() - exports_before;
        let imports = iced_texture_cache::testing::transport_imports() - imports_before;
        let shares = iced_texture_cache::testing::gpu_transport_shares() - shares_before;
        let adopts = iced_texture_cache::testing::gpu_transport_adopts() - adopts_before;

        let mut sorted = samples_ms.clone();
        sorted.sort_by(f64::total_cmp);
        let mean = samples_ms.iter().sum::<f64>() / samples_ms.len() as f64;
        let median = f64::midpoint(sorted[4], sorted[5]);
        let min = sorted[0];
        let max = *sorted.last().unwrap();
        println!(
            "1080p same-device cross-window sharing (10 frames): mean={mean:.2} ms median={median:.2} ms min={min:.2} ms max={max:.2} ms | transport_exports={exports} transport_imports={imports} gpu_shares={shares} gpu_adopts={adopts}"
        );
        assert_eq!(
            exports, 0,
            "1080p same-device sharing must do 0 CPU readbacks"
        );
        assert_eq!(
            imports, 0,
            "1080p same-device sharing must do 0 CPU uploads"
        );
        assert_eq!(shares, 10);
        assert_eq!(adopts, 10);
    }
}
