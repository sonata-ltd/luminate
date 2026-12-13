//! `frosted` end to end: record a source, put a pane of glass over it, read
//! the frame back.
//!
//! The default suite uses headless tiny-skia. The ignored retained-blur
//! counterpart exercises the same publication and movement on wgpu.

#![cfg(feature = "tiny-skia")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::widget::{container, row};
use iced::{Color, Event, Rectangle, Size, Vector, mouse, window};
use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::values::Length;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::Backdrop;
use iced_texture_cache::stack;
use iced_texture_cache::testing::{
    canonical_software_backdrop_filter_runs, filter_runs, group_surface_records,
    headless_tiny_skia, streamed_filter_chunks, transparent_grouped_reads,
};
use iced_texture_cache::{Layer, Renderer, TextureCache, frosted, layer};
use luminate_testkit::tolerance::CATEGORY;

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const FRAME: Duration = Duration::from_millis(16);
const WINDOW: Size = Size::new(80.0, 80.0);
/// A wider window, for `glass_reads_a_layers_members_too`.
const BIG_WINDOW: Size = Size::new(200.0, 60.0);

type El<'a> = iced_texture_cache::Element<'a, ()>;

struct Harness {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    window: Size,
}

/// Keep a focused runs-on proof from changing later tests when it fails.
struct CompositionRuns;

impl CompositionRuns {
    fn enabled() -> Self {
        Self
    }

    fn set(_enabled: bool) -> Self {
        Self
    }
}

impl Harness {
    fn new(window: Size) -> Self {
        Self::with_renderer(window, headless_tiny_skia())
    }

    fn with_renderer(window: Size, renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            window,
        }
    }

    /// One frame; returns the RGBA screenshot at scale 1.
    fn frame<'a>(&mut self, root: impl Into<El<'a>>) -> Vec<u8> {
        self.frame_over(root, Color::WHITE)
    }

    fn frame_over<'a>(&mut self, root: impl Into<El<'a>>, clear: Color) -> Vec<u8> {
        self.now += FRAME;
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.window, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(self.window));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());

        let physical = Size::new(self.window.width as u32, self.window.height as u32);
        self.renderer.screenshot(physical, 1.0, clear)
    }

    /// One explicitly targeted frame at `scale`; used when a coverage edge
    /// must land between device-pixel centres independently of layout's
    /// scale-one crisp placement.
    fn frame_scaled<'a>(&mut self, root: impl Into<El<'a>>, scale: f32) -> Vec<u8> {
        use iced_texture_cache::{FrameTarget, TextureRenderer as _};

        self.now += FRAME;
        let physical = Size::new(
            (self.window.width * scale).round() as u32,
            (self.window.height * scale).round() as u32,
        );
        let target = FrameTarget::new(physical, scale).expect("valid frame target");
        self.renderer.begin_frame(target).expect("not recording");
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.window, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(self.window));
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

fn pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let start = ((y * width + x) * 4) as usize;
    let px = &rgba[start..start + 4];
    [px[0], px[1], px[2], px[3]]
}

fn check_distant_shadow(renderer: Renderer) {
    let _runs = CompositionRuns::enabled();
    let source = TextureCache::new();
    let mut window = Harness::with_renderer(Size::new(1.0, 1.0), renderer);
    let scene = |mapping, filters| {
        stack![
            Layer::with_cache(source.clone(), shape().width(1.).height(1.).fill(RED)),
            shape().width(1.).height(1.).fill(Color::WHITE),
            frosted(source.clone())
                .mapping(mapping)
                .filter(filters)
                .width(1.)
                .height(1.),
        ]
    };
    let origin = iced_texture_cache::effect::SourceMapping::AsDrawn;
    let shadow = |offset| Filter::DropShadow(DropShadow::new(offset, Color::BLACK));
    // A named source becomes readable at the next frame boundary.
    window.frame(scene(
        origin,
        FilterList::new([shadow(Vector::new(16., 0.))]),
    ));
    for offset in [
        Vector::new(16., 0.),
        Vector::new(8192., 0.),
        Vector::new(-8192., 8192.),
        Vector::new(1_000_000., 1_000_000.),
    ] {
        let frame = window.frame(scene(origin, FilterList::new([shadow(offset)])));
        assert_eq!(frame, [255, 0, 0, 255], "shadow offset {offset:?}");
    }
    // The original is outside the pane. Two shadows carry its alpha across
    // the diagonal in separate stages. Only the final shadow reaches (0,0).
    let filters = FilterList::new([
        shadow(Vector::new(32768., 0.)),
        Filter::DropShadow(DropShadow::new(
            Vector::new(0., 32768.),
            Color::from_rgb8(0, 255, 0),
        )),
    ]);
    let remote =
        iced_texture_cache::effect::Mapping::with_translation(Vector::new(-32768., -32768.));
    let frame = window.frame(scene(remote.into(), filters));
    assert_eq!(frame, [0, 255, 0, 255], "two contributing distant shadows");
    // One magnified 1×1 source supplies both the translucent foreground and
    // a genuinely contributing shadow sample far away in the device lattice.
    let mapping =
        iced_texture_cache::effect::Mapping::new(iced_animate::transform::Homography::from(
            iced_animate::transform::Affine::new(1. / 65536., -1., 0., 1., 0.75, 0.5),
        ))
        .unwrap();
    let shifted = |offset| {
        FilterList::new([
            Filter::Opacity(0.5),
            Filter::DropShadow(DropShadow::new(
                Vector::new(offset, offset),
                Color::from_rgb8(0, 255, 0),
            )),
        ])
    };
    let near = window.frame(scene(mapping.into(), shifted(4.)));
    assert!(near[1] > near[2] && near[0] > near[2], "{near:?}");
    assert_eq!(window.frame(scene(mapping.into(), shifted(32768.))), near);
}

#[test]
fn distant_shadow_preserves_foreground() {
    check_distant_shadow(headless_tiny_skia());
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_distant_shadow_preserves_foreground() {
    let renderer = luminate_testkit::gpu::wgpu_default();
    check_distant_shadow(renderer);
}

/// Frosted consumes the same source-owned frame-boundary version as a
/// named Backdrop read. The first unavailable version is transparent, and a
/// source repaint becomes visible only after the following boundary; the
/// mutable live cache is never a fallback.
#[test]
fn frosted_reads_the_boundary_snapshot_not_the_live_source() {
    let _runs = CompositionRuns::enabled();
    let one = Size::new(1.0, 1.0);
    let source = TextureCache::new();
    let scene = |colour| {
        stack![
            Layer::with_cache(source.clone(), shape().width(1.0).height(1.0).fill(colour),),
            shape().width(1.0).height(1.0).fill(Color::WHITE),
            frosted(source.clone())
                .filter(Filter::Brightness(1.0))
                .width(1.0)
                .height(1.0),
        ]
    };
    let mut harness = Harness::new(one);
    let first = harness.frame(scene(RED));
    assert_eq!(first, [255, 255, 255, 255], "no published source yet");

    source.invalidate();
    let changed = harness.frame(scene(Color::from_rgb8(0, 0, 255)));
    assert_eq!(
        changed,
        [255, 0, 0, 255],
        "the boundary selected the completed red version, not live blue"
    );
    let settled = harness.frame(scene(Color::from_rgb8(0, 0, 255)));
    assert_eq!(
        settled,
        [0, 0, 255, 255],
        "the next boundary publishes blue"
    );
}

#[test]
fn retained_frosted_tracks_live_opacity_and_reuses_the_settled_frame() {
    use iced_animate::{Curve, Motion, MotionKey, SpringParams};

    let source = TextureCache::new();
    let group = TextureCache::new();
    let motion = Motion::new();
    let key = MotionKey::unique();
    let spring = Curve::spring(SpringParams::new(0.0, Duration::from_millis(160)));
    let scene = |target| {
        motion.host(stack![
            Layer::with_cache(source.clone(), shape().width(1).height(1).fill(RED)),
            shape().width(1).height(1).fill(Color::WHITE),
            Layer::with_cache(
                group.clone(),
                frosted(source.clone())
                    .filter(Filter::Brightness(1.0))
                    .opacity(motion.to(key, &spring, target))
            )
        ])
    };

    let mut harness = Harness::new(Size::new(1.0, 1.0));
    // Declarations on the harness's synthetic clock, never the wall clock.
    iced_animate::testing::declare_at(&motion, Some(harness.now));
    harness.frame(scene(1.0));
    assert_eq!(harness.frame(scene(1.0)), [255, 0, 0, 255]);
    let mut saw_intermediate = false;
    for _ in 0..64 {
        let frame = harness.frame(scene(0.2));
        let opacity = motion.to(key, &spring, 0.2).get();
        let white = ((1.0 - opacity) * 255.0).round() as u8;
        assert!(
            frame[1].abs_diff(white) <= luminate_testkit::tolerance::ROUNDING.levels
                && frame[2].abs_diff(white) <= luminate_testkit::tolerance::ROUNDING.levels,
            "opacity {opacity} over white produced {frame:?}"
        );
        saw_intermediate |= (0.21..0.99).contains(&opacity);
    }
    assert!(saw_intermediate);
    let records = group.record_count();
    assert_eq!(harness.frame(scene(0.2)), [255, 204, 204, 255]);
    assert_eq!(group.record_count(), records);
}

#[test]
fn retained_frosted_tracks_filter_radius_corners_and_effect_presence() {
    let source = TextureCache::new();
    let group = TextureCache::new();
    let scene = |brightness: Option<f32>, radius, corners| {
        let pane = frosted(source.clone())
            .radius(radius)
            .border_radius(corners);
        let pane = match brightness {
            Some(value) => pane.filter(Filter::Brightness(value)),
            None => pane,
        };
        stack![
            Layer::with_cache(source.clone(), shape().width(16).height(16).fill(RED)),
            shape().width(16).height(16).fill(Color::WHITE),
            Layer::with_cache(group.clone(), pane)
        ]
    };

    let mut harness = Harness::new(Size::new(16.0, 16.0));
    harness.frame(scene(Some(1.0), 0.0, 0.0));
    let red = harness.frame(scene(Some(1.0), 0.0, 0.0));
    assert_eq!(pixel(&red, 16, 0, 0), [255, 0, 0, 255]);
    let black = harness.frame(scene(Some(0.0), 0.0, 0.0));
    assert_eq!(pixel(&black, 16, 0, 0), [0, 0, 0, 255]);
    let blurred = harness.frame(scene(Some(0.0), 2.0, 0.0));
    let edge = pixel(&blurred, 16, 0, 0)[0];
    assert!(edge > 0 && edge < 255);
    let rounded = harness.frame(scene(Some(0.0), 2.0, 8.0));
    assert_eq!(pixel(&rounded, 16, 0, 0), [255; 4]);
    assert_eq!(pixel(&rounded, 16, 8, 8), pixel(&blurred, 16, 8, 8));
    let records = group.record_count();
    assert_eq!(harness.frame(scene(Some(0.0), 2.0, 8.0)), rounded);
    assert_eq!(group.record_count(), records);
    let empty = harness.frame(scene(None, 0.0, 8.0));
    assert_eq!(pixel(&empty, 16, 8, 8), [255; 4]);
    assert_eq!(harness.frame(scene(Some(1.0), 0.0, 0.0)), red);
}

#[test]
fn retained_frosted_keeps_the_slots_of_two_panes_that_trade_visibility() {
    let source = TextureCache::new();
    let group = TextureCache::new();
    let pane = |active| {
        let pane = frosted(source.clone()).width(1).height(1);
        if active {
            pane.filter(Filter::Brightness(1.0))
        } else {
            pane
        }
    };
    let scene = |left: bool| {
        stack![
            Layer::with_cache(source.clone(), shape().width(2).height(1).fill(RED)),
            shape().width(2).height(1).fill(Color::WHITE),
            Layer::with_cache(group.clone(), row![pane(left), pane(!left)])
        ]
    };

    let mut harness = Harness::new(Size::new(2.0, 1.0));
    harness.frame(scene(true));
    let left = harness.frame(scene(true));
    assert_eq!(pixel(&left, 2, 0, 0), [255, 0, 0, 255]);
    assert_eq!(pixel(&left, 2, 1, 0), [255; 4]);
    let right = harness.frame(scene(false));
    assert_eq!(pixel(&right, 2, 0, 0), [255; 4]);
    assert_eq!(pixel(&right, 2, 1, 0), [255, 0, 0, 255]);
}

/// Draw order cannot choose a source version. The white cover prevents
/// the source's own paint from determining the asserted pixel; a leading
/// reader in the source-after case establishes demand before that source is
/// recorded, and both orders still select only their boundary publication.
#[test]
fn frosted_snapshot_is_draw_order_independent() {
    let _runs = CompositionRuns::enabled();
    let one = Size::new(1.0, 1.0);
    let scene = |source: &TextureCache, colour: Color, source_first: bool| -> El<'static> {
        let source_widget: El<'static> =
            Layer::with_cache(source.clone(), shape().width(1.0).height(1.0).fill(colour)).into();
        let pane = || -> El<'static> {
            frosted(source.clone())
                .filter(Filter::Brightness(1.0))
                .width(1.0)
                .height(1.0)
                .into()
        };
        let white = || -> El<'static> { shape().width(1.0).height(1.0).fill(Color::WHITE).into() };
        if source_first {
            stack![source_widget, white(), pane()].into()
        } else {
            // The leading pane establishes a reader before the source is
            // painted; the trailing pane exposes the same boundary-selected
            // version without letting the source itself determine the pixel.
            stack![pane(), source_widget, white(), pane()].into()
        }
    };

    let source_a = TextureCache::new();
    let source_b = TextureCache::new();
    let mut before = Harness::new(one);
    let mut after = Harness::new(one);
    assert_eq!(before.frame(scene(&source_a, RED, true)), [255; 4]);
    assert_eq!(
        after.frame(scene(&source_b, Color::from_rgb8(0, 0, 255), false)),
        [255; 4]
    );
    assert_eq!(before.frame(scene(&source_a, RED, true)), [255, 0, 0, 255]);
    assert_eq!(
        after.frame(scene(&source_b, Color::from_rgb8(0, 0, 255), false)),
        [0, 0, 255, 255]
    );
}

/// The immutable named read preserves the actual target when its source
/// has not published. Once selected, the completed red source is sampled
/// through the graph in both ordinary-run settings.
#[test]
fn composition_run_glass_matches_the_real_frame_over_nontransparent_background() {
    use iced_animate::filter::Filter;

    let one = Size::new(1.0, 1.0);
    let scene = |source: &TextureCache| {
        stack![
            Layer::with_cache(source.clone(), shape().width(1.0).height(1.0).fill(RED)),
            frosted(source.clone())
                .radius(0.0)
                .filter(Filter::Brightness(1.0))
                .width(1.0)
                .height(1.0),
            shape()
                .width(1.0)
                .height(1.0)
                .fill(Color::from_rgba(0.0, 0.0, 1.0, 0.5)),
        ]
    };
    for enabled in [false, true] {
        let _runs = CompositionRuns::set(enabled);
        let source = TextureCache::new();
        let mut harness = Harness::new(one);
        let before = iced_texture_cache::testing::canonical_software_backdrop_filter_runs();

        // The authored red is drawn underneath the unrelated half-blue
        // sibling. With no selected F, named Over leaves the red intact.
        assert_eq!(harness.frame(scene(&source)), [127, 0, 128, 255]);
        assert_eq!(
            iced_texture_cache::testing::hold_snapshot(&harness.renderer, &source),
            Vec::<TextureCache>::new()
        );
        assert_eq!(
            iced_texture_cache::testing::canonical_software_backdrop_filter_runs(),
            before,
            "an unavailable source has no F to filter"
        );

        assert_eq!(harness.frame(scene(&source)), [127, 0, 128, 255]);
        assert_eq!(
            iced_texture_cache::testing::hold_snapshot(&harness.renderer, &source).len(),
            1,
            "the next frame reads the completed red source"
        );
        assert_eq!(
            iced_texture_cache::testing::canonical_software_backdrop_filter_runs() - before,
            1,
            "the immutable source was filtered even with ordinary runs disabled"
        );
    }
}

/// Low-level `TextureRenderer::draw_frosted` routes through the unified glass
/// graph and caches its evaluated output across settled frames.
#[test]
fn direct_frosted_draw_filters_through_the_unified_graph() {
    use iced::advanced::renderer::Quad;
    use iced_animate::transform::Transform;
    use iced_texture_cache::{Composite, FilterQuality, Frost, TextureRenderer as _};

    let mut renderer = headless_tiny_skia();
    let cache = TextureCache::new();
    let size = Size::new(1, 1);
    let bounds = Rectangle::with_size(Size::new(1.0, 1.0));
    let _ = renderer.record(&cache, size, 1.0, |renderer| {
        renderer.fill_quad(
            Quad {
                bounds,
                ..Quad::default()
            },
            RED,
        );
    });
    let before = canonical_software_backdrop_filter_runs();
    renderer.reset(bounds);
    renderer.draw_cached(
        &cache,
        bounds,
        bounds,
        bounds,
        Composite::new(FilterQuality::Bilinear),
    );
    renderer.draw_frosted(
        &cache,
        bounds,
        bounds,
        Transform::IDENTITY,
        1.0,
        Frost::new(0.0).with_filter(FilterList::new([Filter::Invert(1.0)])),
    );
    assert_eq!(
        renderer.screenshot(size, 1.0, Color::WHITE),
        [0, 255, 255, 255]
    );
    assert_eq!(
        canonical_software_backdrop_filter_runs() - before,
        1,
        "direct draw_frosted evaluates through the unified glass graph"
    );
}

/// A named read is the selected source, not whatever the target accumulated
/// before the pane. This distinguishes the source's boundary snapshot from an
/// implicit root backdrop even when both occupy precisely the same pixel.
#[test]
fn composition_run_named_glass_ignores_unrelated_target_prefix() {
    let one = Size::new(1.0, 1.0);
    let scene = |source: &TextureCache| {
        stack![
            Layer::with_cache(source.clone(), shape().width(1.0).height(1.0).fill(RED)),
            shape()
                .width(1.0)
                .height(1.0)
                .fill(Color::from_rgb(0.0, 1.0, 0.0)),
            frosted(source.clone())
                .radius(0.0)
                .filter(Filter::Brightness(1.0))
                .width(1.0)
                .height(1.0),
        ]
    };

    let source = TextureCache::new();
    let mut control = Harness::new(one);
    let _control_runs = CompositionRuns::set(false);
    let expected_first = control.frame(scene(&source));
    let expected = control.frame(scene(&source));
    assert_eq!(
        expected_first,
        [0, 255, 0, 255],
        "first read is transparent"
    );
    assert_eq!(
        expected,
        [255, 0, 0, 255],
        "the published named source is red"
    );

    let source = TextureCache::new();
    let mut run = Harness::new(one);
    let _run_guard = CompositionRuns::set(true);
    let actual_first = run.frame(scene(&source));
    let actual = run.frame(scene(&source));
    assert_eq!(actual_first, expected_first);
    assert_eq!(actual, expected, "the green target prefix is not named B");
}

/// The real grouped-node Root path keeps the backdrop reader and P's
/// painted extent independent, then applies group opacity once. The nested
/// layer is a member translated past the outer layer's 2-pixel border box,
/// so the four pixels are respectively reader-only, reader+P, P-only and
/// neither.
#[test]
fn composition_run_grouped_root_folds_all_four_regions_once() {
    let member_cache = TextureCache::new();
    let group_cache = TextureCache::new();
    let scene = |prefix: Color| {
        let own: El<'static> = row![
            shape().width(1.0).height(1.0).fill(Color::TRANSPARENT),
            shape()
                .width(1.0)
                .height(1.0)
                .fill(Color::from_rgba8(0, 255, 0, 0.5)),
        ]
        .into();
        let member: El<'static> = layer(
            shape()
                .width(1.0)
                .height(1.0)
                .fill(Color::from_rgba8(0, 255, 0, 0.5)),
        )
        .cache(member_cache.clone())
        .translate(Vector::new(2.0, 0.0))
        .into();
        stack![
            shape().width(4.0).height(1.0).fill(prefix),
            container(
                layer(stack![own, member])
                    .cache(group_cache.clone())
                    .opacity(0.5)
                    .backdrop_filter(FilterList::new([Filter::Brightness(0.0)]))
                    .backdrop(Backdrop::root()),
            )
            .width(2.0)
            .height(1.0),
        ]
    };

    let _runs = CompositionRuns::enabled();
    let mut run = Harness::new(Size::new(4.0, 1.0));
    let before_record = group_surface_records();
    let actual = run.frame(scene(Color::from_rgb8(0, 0, 255)));
    assert_eq!(
        group_surface_records() - before_record,
        1,
        "P is recorded once independently of F"
    );

    // In encoded premultiplied steps, S=opaque blue, F=opaque black,
    // P=half-alpha green and group opacity o=1/2:
    // reader only: oF+(1-o)S = [0,0,127.5,255];
    // overlap: o(P+(1-Pa)F)+(1-o)S = [0,64,127.5,255];
    // P only: oP+(1-oPa)S = [0,64,191.25,255]; neither leaves S.
    assert_eq!(
        actual,
        [
            0, 0, 128, 255, 0, 64, 128, 255, 0, 64, 191, 255, 0, 0, 255, 255,
        ]
    );

    let before_record = group_surface_records();
    let changed = run.frame(scene(Color::from_rgb8(255, 0, 0)));
    assert_eq!(
        group_surface_records() - before_record,
        0,
        "changing only the Root prefix must not record P again"
    );
    assert_ne!(
        changed, actual,
        "the new prefix still changes Root B and dst"
    );
}

/// A CSS filter after the backdrop group stores C once at opacity one,
/// filters that store to G, and composites G source-over the destination
/// per W3C Filter Effects Level 2 §2.1 Step 7 (including both Reader-covered
/// texels and G spill outside Reader, with zero clear-colour hole-punching).
#[test]
fn composition_run_post_filter_keeps_reader_and_spill_source_over() {
    let member_cache = TextureCache::new();
    let group_cache = TextureCache::new();
    let scene = || {
        let own: El<'static> = row![
            shape().width(1.0).height(1.0).fill(Color::TRANSPARENT),
            shape().width(1.0).height(1.0).fill(RED),
        ]
        .into();
        let member: El<'static> = layer(shape().width(1.0).height(1.0).fill(RED))
            .cache(member_cache.clone())
            .translate(Vector::new(2.0, 0.0))
            .into();
        stack![
            shape()
                .width(4.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            container(
                layer(stack![own, member])
                    .cache(group_cache.clone())
                    .opacity(0.5)
                    .filter(FilterList::new([Filter::Opacity(1.0 / 3.0)]))
                    .backdrop_filter(FilterList::new([Filter::Brightness(0.0)]))
                    .backdrop(Backdrop::root()),
            )
            .width(2.0)
            .height(1.0),
        ]
    };

    let _runs = CompositionRuns::enabled();
    let mut harness = Harness::new(Size::new(4.0, 1.0));
    let before_records = group_surface_records();
    let actual = harness.frame(scene());
    assert_eq!(
        group_surface_records() - before_records,
        1,
        "P has one intentional group surface before exact C",
    );
    // F is opaque black; P is opaque red at overlap and spill. CSS
    // opacity(1/3) stores G alpha 85 (black at x=0, red at x=1 and x=2).
    // At authored group opacity 1/2, G composites source-over the opaque
    // blue destination with effective alpha 1/6 (keep = 5/6):
    // Reader-only [0,0,213,255], overlap [43,0,213,255], G-only spill
    // [43,0,213,255], and unchanged blue [0,0,255,255].
    assert_eq!(
        actual,
        [
            0, 0, 213, 255, 43, 0, 213, 255, 43, 0, 213, 255, 0, 0, 255, 255,
        ],
    );
    let after_filters = filter_runs();
    let after_records = group_surface_records();
    let settled = harness.frame(scene());
    assert_eq!(settled, actual, "a settled F/G node is byte-stable");
    assert_eq!(
        filter_runs(),
        after_filters,
        "a settled exact node must retain G instead of rerunning C→G",
    );
    assert_eq!(
        group_surface_records(),
        after_records,
        "a settled node must retain its intentional P/C store",
    );
}

/// A later glass node reads the earlier node's authored post-C G, not its
/// P or pre-filter C, and does not rerun that filter on a settled frame.
/// This is the smallest public glass-behind-glass dependency that
/// distinguishes the
/// persistent nested F/G route from the legacy `P over F` adapter.
#[test]
fn composition_run_nested_glass_reads_retained_child_g_once() {
    let child_cache = TextureCache::new();
    let parent_cache = TextureCache::new();
    let scene = || {
        let child = layer(shape().width(1.0).height(1.0).fill(RED))
            .cache(child_cache.clone())
            .filter(FilterList::new([Filter::Opacity(1.0 / 3.0)]))
            .backdrop_filter(FilterList::new([Filter::Brightness(0.0)]))
            .backdrop(Backdrop::root());
        let parent = layer(shape().width(1.0).height(1.0).fill(Color::TRANSPARENT))
            .cache(parent_cache.clone())
            .backdrop_filter(FilterList::new([Filter::Brightness(1.0)]))
            .backdrop(Backdrop::root());
        stack![
            shape()
                .width(1.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            child,
            parent,
        ]
    };

    let _runs = CompositionRuns::enabled();
    let mut harness = Harness::new(Size::new(1.0, 1.0));
    let before_records = group_surface_records();
    let actual = harness.frame(scene());
    // Child C is opaque red. Opacity(1/3) stores premultiplied G as
    // [85,0,0,85], which composites source-over the opaque blue root to
    // [85,0,170,255] (W3C Filter Effects 2 §2.1 Step 7). The transparent
    // parent reads that [85,0,170,255] backdrop with identity Brightness(1.0)
    // and composites it source-over the destination, yielding [85,0,170,255]
    // (distinct from unfiltered child red [255,0,0,255] and blue [0,0,255,255]).
    assert_eq!(actual, [85, 0, 170, 255]);
    // The exact pink byte above proves the child C→G filter ran; the
    // software backend's public filter counter tracks a different retained
    // filter path, so only its settled-frame delta is a cache assertion.
    assert_eq!(
        group_surface_records() - before_records,
        1,
        "the child keeps one intentional P/C surface; the transparent parent reuses its own P",
    );

    let after_filters = filter_runs();
    let after_records = group_surface_records();
    let settled = harness.frame(scene());
    assert_eq!(settled, actual, "the nested F/G graph is byte-stable");
    assert_eq!(filter_runs(), after_filters, "nested G was retained");
    assert_eq!(
        group_surface_records(),
        after_records,
        "settled nested P/C surfaces were retained",
    );
}

/// Two intersecting glass planes reverse their depth order across the
/// screen, so each is behind the other somewhere: a cycle. It is broken by
/// painting order: the earlier-painted (red) plane's backdrop leaves the
/// green plane out; the green plane's backdrop holds red, filtered.
#[test]
fn composition_run_crossing_glass_cycle_is_broken_by_painting_order() {
    use iced::Degrees;
    use iced_texture_cache::transform::TransformList;
    use iced_texture_cache::transform::scene::TransformStyle;

    let root = TextureCache::new();
    let pane = |colour: Color, turn: f32| {
        let own: El<'static> = shape().width(8.0).height(1.0).fill(colour).into();
        layer(own)
            .opacity(0.5)
            .backdrop_filter(FilterList::new([Filter::Brightness(1.0)]))
            .backdrop(Backdrop::root())
            .transform(TransformList::new().rotate_y(Degrees(turn)))
    };
    let scene = || {
        Layer::with_cache(
            root.clone(),
            stack![
                layer(
                    shape()
                        .width(8.0)
                        .height(1.0)
                        .fill(Color::from_rgb8(0, 0, 255)),
                )
                // Keep the opaque backdrop root behind both panes. At z=0
                // it legitimately lies between their rotated halves and
                // hides the farther pane, so the graph cycle is not visible
                // even though both dependency directions exist.
                .transform(TransformList::new().translate_z(-10.0)),
                pane(Color::from_rgba8(255, 0, 0, 0.5), 10.0),
                pane(Color::from_rgba8(0, 255, 0, 0.5), -10.0),
            ],
        )
        .transform_style(TransformStyle::Preserve3d)
    };

    let _runs = CompositionRuns::enabled();
    let mut harness = Harness::new(Size::new(8.0, 1.0));
    let actual = harness.frame(scene());
    let left = pixel(&actual, 8, 2, 0);
    let right = pixel(&actual, 8, 5, 0);
    // Each group has opacity 1/2 and replaces: k·(P over F) + (1 − k)·S.
    // Where green is in front: red over blue gives [64,0,191]; F_green
    // holds that, so green gives [48,64,143]. Where red is in front: green
    // over blue gives [0,64,191]; F_red leaves green out (the cycle is
    // broken there) and is blue, so red gives [64,32,159]. Which side is
    // nearer depends on the transform convention: accept either. Exact:
    // software CPU arithmetic.
    let expected = [[48, 64, 143, 255], [64, 32, 159, 255]];
    assert!(
        expected.contains(&left),
        "unexpected left cycle byte {left:?}"
    );
    assert!(
        expected.contains(&right),
        "unexpected right cycle byte {right:?}"
    );
    assert_ne!(left, right, "the planes did not reverse depth order");

    let settled = harness.frame(scene());
    assert_eq!(settled, actual, "the cyclic graph is stable at rest");
}

/// A glass plane kept inside a 3D context retains unfiltered P and runs its
/// authored CSS filter once as the graph's C→G stage, compositing G
/// source-over per W3C Filter Effects Level 2 §2.1 Step 7: zero-alpha G leaves
/// the blue root untouched regardless of frame clear colour, while
/// semi-transparent G (`Opacity(0.5)`) darkens the blue root cleanly.
#[test]
fn composition_run_context_post_filter_uses_source_over() {
    use iced_texture_cache::transform::scene::TransformStyle;

    let root = TextureCache::new();
    let scene = |filter_opacity: f32| {
        Layer::with_cache(
            root.clone(),
            stack![
                shape()
                    .width(1.0)
                    .height(1.0)
                    .fill(Color::from_rgb8(0, 0, 255)),
                layer(shape().width(1.0).height(1.0).fill(Color::TRANSPARENT))
                    .opacity(0.5)
                    .filter(FilterList::new([Filter::Opacity(filter_opacity)]))
                    .backdrop_filter(FilterList::new([Filter::Brightness(0.0)]))
                    .backdrop(Backdrop::root()),
            ],
        )
        .transform_style(TransformStyle::Preserve3d)
    };

    let _runs = CompositionRuns::enabled();
    let blue = [0_u8, 0, 255, 255];
    let mut harness = Harness::new(Size::new(1.0, 1.0));
    for background in [Color::WHITE, Color::BLACK, Color::TRANSPARENT] {
        // Zero-alpha G composites source-over as a no-op: blue stays untouched
        // with zero clear-colour hole-punching.
        assert_eq!(harness.frame_over(scene(0.0), background), blue);
        // Semi-transparent G (opaque black F * Opacity(0.5) * group opacity 0.5
        // = 0.25 black source-over blue): keeps 3/4 of blue (191.25 -> 191),
        // proving the C→G post-filter stage runs inside Preserve3d.
        assert_eq!(harness.frame_over(scene(0.5), background), [0, 0, 191, 255],);
    }
}

/// A named source has no completed pixels on its first frame. Context glass
/// still emits a logical transparent Reader operation; it must not `continue`
/// into the legacy context bake or draw P as an ordinary unfiltered layer.
#[test]
fn composition_run_context_first_named_frame_is_logical_transparent_glass() {
    use iced_texture_cache::transform::scene::TransformStyle;

    let source = TextureCache::new();
    let context = TextureCache::new();
    let scene = || {
        Layer::with_cache(
            context.clone(),
            stack![
                shape()
                    .width(1.0)
                    .height(1.0)
                    .fill(Color::from_rgb8(0, 255, 0)),
                layer(
                    shape()
                        .width(1.0)
                        .height(1.0)
                        .fill(Color::from_rgba8(0, 0, 255, 0.5)),
                )
                .opacity(0.5)
                .backdrop_filter(FilterList::new([Filter::Brightness(1.0)]))
                // This handle is intentionally not drawn or published anywhere.
                // The first-frame source choice is therefore unambiguously
                // unavailable rather than a same-context live capture.
                .backdrop(Backdrop::of(source.clone())),
            ],
        )
        .transform_style(TransformStyle::Preserve3d)
    };

    let _runs = CompositionRuns::enabled();
    let mut harness = Harness::new(Size::new(1.0, 1.0));
    let before_transparent = transparent_grouped_reads();
    let actual = harness.frame(scene());
    assert_eq!(
        transparent_grouped_reads() - before_transparent,
        1,
        "the unavailable named source must use logical transparent glass",
    );
    // The recorded P is premultiplied half-blue. The unavailable external
    // named source contributes no F. At opacity 1/2, P contributes [0,0,64,64],
    // leaving 191/255 of the unrelated opaque green underneath. Every
    // channel below is integral at the store.
    let picture = [0_u16, 0, 128, 128];
    let under = [0_u16, 255, 0, 255];
    let keep = 255 - picture[3] / 2;
    let expected = std::array::from_fn::<_, 4, _>(|channel| {
        u8::try_from(picture[channel] / 2 + keep * under[channel] / 255).unwrap()
    });
    assert_eq!(expected, [0, 191, 64, 255]);
    assert_eq!(actual, expected);
}

/// Complete rendering: a backdrop-only layer is still one logical Reader/P
/// operation even though no CSS grouping property is set on it. Composition
/// runs must not draw this case through a single backdrop texture, which
/// refuses when the pane is wider than the backend limit.
#[test]
fn composition_run_plain_backdrop_past_limit_uses_bounded_reader() {
    struct RestoreLimits {
        surface_tiles: Option<u32>,
        max_texture_size: Option<u32>,
    }
    impl RestoreLimits {
        fn new() -> Self {
            Self {
                surface_tiles: iced_texture_cache::testing::force_surface_tiles_setting(),
                max_texture_size: iced_texture_cache::testing::simulated_max_texture_size(),
            }
        }
    }
    impl Drop for RestoreLimits {
        fn drop(&mut self) {
            iced_texture_cache::testing::force_surface_tiles(self.surface_tiles);
            iced_texture_cache::testing::simulate_max_texture_size(self.max_texture_size);
        }
    }

    let scene = || {
        stack![
            shape()
                .width(40.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            // Backdrop-filter alone deliberately does not set Picture::grouped.
            // The black opaque F followed by half-red P differs from drawing P
            // directly over blue, so the old refusal cannot pass vacuously.
            layer(
                shape()
                    .width(40.0)
                    .height(1.0)
                    .fill(Color::from_rgba8(255, 0, 0, 0.5)),
            )
            .backdrop_filter(FilterList::new([Filter::Brightness(0.0)]))
            .backdrop(Backdrop::root()),
        ]
    };

    let _runs = CompositionRuns::enabled();
    let _restore = RestoreLimits::new();
    let window = Size::new(40.0, 1.0);
    let mut whole = Harness::new(window);
    let expected = whole.frame(scene());
    assert_eq!(&expected[..4], &[128, 0, 0, 255]);

    iced_texture_cache::testing::force_surface_tiles(Some(8));
    iced_texture_cache::testing::simulate_max_texture_size(Some(16));
    let mut bounded = Harness::new(window);
    let mut actual = Vec::new();
    for _ in 0..6 {
        actual = bounded.frame(scene());
    }
    assert_eq!(actual, expected);
}

/// Partitioning a grouped P surface into storage tiles does not split
/// the logical Reader/P operation or apply group opacity once per tile.
/// Reversing storage policy alone must preserve every final byte.
#[test]
fn composition_run_tiled_picture_surface_matches_one_texture() {
    struct ForcedSurfaceTiles(Option<u32>);
    impl Drop for ForcedSurfaceTiles {
        fn drop(&mut self) {
            iced_texture_cache::testing::force_surface_tiles(self.0);
        }
    }
    let scene = || {
        let own: El<'static> = shape()
            .width(4.0)
            .height(1.0)
            .fill(Color::from_rgba8(255, 0, 0, 0.5))
            .into();
        let transparent: El<'static> =
            layer(shape().width(4.0).height(1.0).fill(Color::TRANSPARENT)).into();
        stack![
            shape()
                .width(4.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            layer(stack![own, transparent])
                .opacity(0.5)
                .backdrop_filter(FilterList::new([Filter::Brightness(1.0)]))
                .backdrop(Backdrop::root()),
        ]
    };

    let _runs = CompositionRuns::enabled();
    let mut whole = Harness::new(Size::new(4.0, 1.0));
    let expected = whole.frame(scene());
    let previous_tiles = iced_texture_cache::testing::force_surface_tiles_setting();
    iced_texture_cache::testing::force_surface_tiles(Some(2));
    let _forced = ForcedSurfaceTiles(previous_tiles);
    let mut tiled = Harness::new(Size::new(4.0, 1.0));
    let actual = tiled.frame(scene());
    assert_eq!(actual, expected);
}

/// Storage tiles are assembled into one C lattice before the authored CSS
/// filter. The green zero-blur shadows at x=2 and x=4 respectively cross a
/// P-window seam and spill beyond Reader support; neither is a tile-local
/// filter or a second application of group opacity.
#[test]
fn composition_run_tiled_post_filter_matches_one_texture_across_seam() {
    struct ForcedSurfaceTiles(Option<u32>);
    impl Drop for ForcedSurfaceTiles {
        fn drop(&mut self) {
            iced_texture_cache::testing::force_surface_tiles(self.0);
        }
    }
    let scene = || {
        let own: El<'static> = row![
            shape().width(1.0).height(1.0).fill(Color::TRANSPARENT),
            shape().width(1.0).height(1.0).fill(RED),
            shape().width(1.0).height(1.0).fill(Color::TRANSPARENT),
            shape().width(1.0).height(1.0).fill(RED),
        ]
        .into();
        stack![
            shape()
                .width(5.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            layer(own)
                .opacity(0.5)
                .filter(FilterList::new([Filter::DropShadow(
                    DropShadow::new(Vector::new(1.0, 0.0), Color::from_rgb8(0, 255, 0))
                        .with_blur(Length::px(0.0)),
                )]))
                .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
                .backdrop(Backdrop::root()),
        ]
    };

    let _runs = CompositionRuns::enabled();
    let mut whole = Harness::new(Size::new(5.0, 1.0));
    let expected = whole.frame(scene());
    assert_eq!(
        expected,
        [
            0, 0, 255, 255, 128, 0, 128, 255, 0, 128, 128, 255, 128, 0, 128, 255, 0, 128, 128, 255,
        ],
    );

    let previous_tiles = iced_texture_cache::testing::force_surface_tiles_setting();
    iced_texture_cache::testing::force_surface_tiles(Some(2));
    let _forced = ForcedSurfaceTiles(previous_tiles);
    let mut tiled = Harness::new(Size::new(5.0, 1.0));
    assert_eq!(tiled.frame(scene()), expected);
}

/// Neither C nor G has to fit one backend texture. The same canonical
/// P windows feed bounded filter jobs whose G windows remain one logical
/// output: the seam, G-only spill and group opacity are byte-identical to a
/// fitting whole-image execution.
#[test]
fn composition_run_oversized_post_filter_streams_c_and_g() {
    struct RestoreLimits {
        surface_tiles: Option<u32>,
        max_texture_size: Option<u32>,
    }
    impl RestoreLimits {
        fn new() -> Self {
            Self {
                surface_tiles: iced_texture_cache::testing::force_surface_tiles_setting(),
                max_texture_size: iced_texture_cache::testing::simulated_max_texture_size(),
            }
        }
    }
    impl Drop for RestoreLimits {
        fn drop(&mut self) {
            iced_texture_cache::testing::force_surface_tiles(self.surface_tiles);
            iced_texture_cache::testing::simulate_max_texture_size(self.max_texture_size);
        }
    }
    let scene = || {
        let own: El<'static> = row![
            shape().width(1023.0).height(1.0).fill(Color::TRANSPARENT),
            shape().width(1.0).height(1.0).fill(RED),
            shape().width(75.0).height(1.0).fill(Color::TRANSPARENT),
            shape().width(1.0).height(1.0).fill(RED),
        ]
        .into();
        stack![
            shape()
                .width(1132.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            layer(own)
                .opacity(0.5)
                .filter(FilterList::new([Filter::DropShadow(
                    DropShadow::new(Vector::new(32.0, 0.0), Color::from_rgb8(0, 255, 0))
                        .with_blur(Length::px(0.0)),
                )]))
                .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
                .backdrop(Backdrop::root()),
        ]
    };

    let _runs = CompositionRuns::enabled();
    let window = Size::new(1131.0, 1.0);
    let mut whole = Harness::new(window);
    let expected = whole.frame(scene());
    assert_eq!(&expected[0..4], &[0, 0, 255, 255]);
    assert_eq!(&expected[1023 * 4..1024 * 4], &[128, 0, 128, 255]);
    assert_eq!(&expected[1055 * 4..1056 * 4], &[0, 128, 128, 255]);
    assert_eq!(&expected[1099 * 4..1100 * 4], &[128, 0, 128, 255]);
    iced_texture_cache::testing::force_surface_tiles(Some(1024));
    // P's 1,024-texel storage windows fit. The whole 1,100-texel C and the
    // 1,131-texel G do not.
    iced_texture_cache::testing::simulate_max_texture_size(Some(1120));
    let _restore = RestoreLimits::new();
    let mut streamed = Harness::new(window);
    // Surface tiles are recorded at frame boundaries. Exercise the stable
    // operation rather than accepting the first ordinary blue placeholder.
    let mut actual = Vec::new();
    for _ in 0..8 {
        actual = streamed.frame(scene());
    }
    assert_eq!(actual, expected);
}

/// The mathematical read window of one output texel may be wider than
/// the backend texture limit even though the actual C support it intersects
/// is small. Planning must clip the read to that finite source support and
/// stream bounded G windows; rejecting the raw filter reach (or drawing P
/// unfiltered) changes the result.
#[test]
fn composition_run_one_texel_extreme_reach_reads_bounded_c() {
    struct RestoreLimit {
        max_texture_size: Option<u32>,
    }
    impl RestoreLimit {
        fn new() -> Self {
            Self {
                max_texture_size: iced_texture_cache::testing::simulated_max_texture_size(),
            }
        }
    }
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            iced_texture_cache::testing::simulate_max_texture_size(self.max_texture_size);
        }
    }
    let scene = || {
        stack![
            shape()
                .width(8.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            layer(shape().width(1.0).height(1.0).fill(RED))
                .filter(FilterList::new([
                    Filter::DropShadow(
                        DropShadow::new(Vector::new(2.0, 0.0), Color::from_rgb8(0, 255, 0))
                            .with_blur(Length::px(40.0)),
                    ),
                    Filter::Invert(1.0),
                ]))
                .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
                .backdrop(Backdrop::root()),
        ]
    };

    let _runs = CompositionRuns::enabled();
    let window = Size::new(8.0, 1.0);
    let mut whole = Harness::new(window);
    let expected = whole.frame(scene());
    assert_eq!(
        &expected[0..4],
        &[0, 255, 255, 255],
        "the filter oracle must invert the preserved red texel to cyan (differing from both blue background and unfiltered red)"
    );

    // The source C is one texel, but this blur's per-output read reach is
    // wider than 64 texels. Only the intersection with C is real input.
    iced_texture_cache::testing::simulate_max_texture_size(Some(64));
    let _restore = RestoreLimit::new();
    let mut bounded = Harness::new(window);
    let mut actual = Vec::new();
    for _ in 0..4 {
        actual = bounded.frame(scene());
    }
    assert_eq!(actual, expected);
}

fn overflowing_post_c_scene() -> El<'static> {
    let own: El<'static> = shape().width(8.0).height(1.0).fill(RED).into();
    // A fixed-width row is constrained by the 8-pixel viewport. Make the
    // remaining C support genuine painted overflow instead: the group's
    // semantic P/C lattice is 40 texels while its Reader remains eight.
    let overflow: El<'static> = layer(
        shape()
            .width(32.0)
            .height(1.0)
            .fill(Color::from_rgb8(0, 255, 0)),
    )
    .translate(Vector::new(8.0, 0.0))
    .into();
    stack![
        shape()
            .width(40.0)
            .height(1.0)
            .fill(Color::from_rgb8(0, 0, 255)),
        layer(stack![own, overflow])
            .filter(FilterList::new([Filter::Blur(Length::px(3.0))]))
            .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
            .backdrop(Backdrop::root()),
    ]
    .into()
}

struct RestoreD4Limits {
    surface_tiles: Option<u32>,
    max_texture_size: Option<u32>,
}

impl RestoreD4Limits {
    fn new() -> Self {
        Self {
            surface_tiles: iced_texture_cache::testing::force_surface_tiles_setting(),
            max_texture_size: iced_texture_cache::testing::simulated_max_texture_size(),
        }
    }
}

impl Drop for RestoreD4Limits {
    fn drop(&mut self) {
        iced_texture_cache::testing::force_surface_tiles(self.surface_tiles);
        iced_texture_cache::testing::simulate_max_texture_size(self.max_texture_size);
    }
}

/// Partition invariance: choosing surface windows may only change
/// storage, never whether a member's painted overflow contributes to C/G.
#[test]
fn composition_run_overflow_is_identical_whole_and_surface_windows() {
    let _runs = CompositionRuns::enabled();
    let _restore = RestoreD4Limits::new();
    let window = Size::new(40.0, 1.0);
    let mut whole = Harness::new(window);
    let mut expected = Vec::new();
    for _ in 0..6 {
        expected = whole.frame(overflowing_post_c_scene());
    }

    iced_texture_cache::testing::force_surface_tiles(Some(8));
    let mut tiled = Harness::new(window);
    let mut actual = Vec::new();
    for _ in 0..6 {
        actual = tiled.frame(overflowing_post_c_scene());
    }
    assert_eq!(actual, expected);
}

/// The second reach boundary: the finite C support itself is wider than a
/// backend texture and one bounded G window reads across it. The software
/// adapter must evaluate C through its immutable P windows; assembling C as
/// one hidden pixmap or drawing P unfiltered is not an allowed fallback.
#[test]
fn composition_run_actual_c_past_limit_uses_streamed_executor() {
    let _runs = CompositionRuns::enabled();
    let window = Size::new(40.0, 1.0);
    // Keep the logical C source identical on both sides of the comparison:
    // surface tiling retains the painted overflow beyond the eight-pixel
    // Reader. Only the simulated texture limit below changes whether that
    // same C input is consumed as one finite image or through the streamed
    // callback executor.
    iced_texture_cache::testing::force_surface_tiles(Some(8));
    let _restore = RestoreD4Limits::new();
    let mut whole = Harness::new(window);
    let mut expected = Vec::new();
    for _ in 0..6 {
        expected = whole.frame(overflowing_post_c_scene());
    }
    assert_ne!(expected, [0, 0, 255, 255].repeat(40));
    assert_ne!(&expected[..8 * 4], &[255, 255, 255, 255].repeat(8));

    iced_texture_cache::testing::simulate_max_texture_size(Some(16));
    let before_streamed = iced_texture_cache::testing::streamed_group_filter_parts();
    let mut streamed = Harness::new(window);
    let mut actual = Vec::new();
    for _ in 0..6 {
        actual = streamed.frame(overflowing_post_c_scene());
    }
    assert!(
        iced_texture_cache::testing::streamed_group_filter_parts() > before_streamed,
        "the fixture must exercise a finite C input wider than the simulated texture limit"
    );
    assert_eq!(actual, expected);
}

/// The ordinary filtered-layer route uses the same finite-support rule as
/// post-C glass. A raw kernel reach wider than the device limit does not
/// justify drawing the layer unfiltered when the real source intersection
/// is one texel.
#[test]
fn flat_filter_extreme_reach_reads_bounded_source() {
    struct RestoreLimit {
        max_texture_size: Option<u32>,
    }
    impl RestoreLimit {
        fn new() -> Self {
            Self {
                max_texture_size: iced_texture_cache::testing::simulated_max_texture_size(),
            }
        }
    }
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            iced_texture_cache::testing::simulate_max_texture_size(self.max_texture_size);
        }
    }
    let scene = || {
        stack![
            shape()
                .width(16.0)
                .height(16.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            layer(shape().width(8.0).height(8.0).fill(RED)).filter(FilterList::new([
                Filter::DropShadow(
                    DropShadow::new(Vector::new(0.0, 0.0), Color::BLACK)
                        .with_blur(Length::px(40.0)),
                ),
            ])),
        ]
    };
    let window = Size::new(16.0, 16.0);
    let mut whole = Harness::new(window);
    let expected = whole.frame(scene());
    assert_ne!(expected, [0, 0, 255, 255].repeat(16 * 16));

    iced_texture_cache::testing::simulate_max_texture_size(Some(64));
    let _restore = RestoreLimit::new();
    let mut bounded = Harness::new(window);
    let mut actual = Vec::new();
    for _ in 0..4 {
        actual = bounded.frame(scene());
    }
    assert_eq!(actual, expected);
}

/// Unlike `flat_filter_extreme_reach_reads_bounded_source`, the finite
/// source intersection itself is wider than the backend limit for one output
/// texel. The ordinary filtered-layer path must stream that C window, not
/// draw the layer unfiltered.
#[test]
fn flat_filter_finite_source_past_limit_streams_instead_of_refusing() {
    struct RestoreLimit {
        max_texture_size: Option<u32>,
    }
    impl RestoreLimit {
        fn new() -> Self {
            Self {
                max_texture_size: iced_texture_cache::testing::simulated_max_texture_size(),
            }
        }
    }
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            iced_texture_cache::testing::simulate_max_texture_size(self.max_texture_size);
        }
    }
    let scene = || {
        stack![
            shape()
                .width(40.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            layer(shape().width(40.0).height(1.0).fill(RED))
                .filter(FilterList::new([Filter::Blur(Length::px(20.0))])),
        ]
    };
    let window = Size::new(40.0, 1.0);
    let mut whole = Harness::new(window);
    let expected = whole.frame(scene());
    assert_ne!(expected, [255, 0, 0, 255].repeat(40));

    iced_texture_cache::testing::simulate_max_texture_size(Some(16));
    let _restore = RestoreLimit::new();
    let before_streamed = streamed_filter_chunks();
    let mut streamed = Harness::new(window);
    let mut actual = Vec::new();
    for _ in 0..6 {
        actual = streamed.frame(scene());
    }
    assert!(
        streamed_filter_chunks() > before_streamed,
        "the fixture must exercise the bounded ordinary streamed input",
    );
    assert_eq!(actual, expected);
}

/// A post-filter that removes every G texel (`Filter::Opacity(0.0)`) leaves
/// the destination untouched under W3C Filter Effects Level 2 §2.1 Step 7
/// source-over, with zero clear-colour hole-punching.
#[test]
fn composition_run_zero_alpha_post_filter_does_not_punch_hole() {
    let scene = || {
        stack![
            shape()
                .width(1.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            container(
                layer(shape().width(1.0).height(1.0).fill(Color::TRANSPARENT))
                    .opacity(0.5)
                    .filter(FilterList::new([Filter::Opacity(0.0)]))
                    .backdrop_filter(FilterList::new([Filter::Brightness(0.0)]))
                    .backdrop(Backdrop::root()),
            )
            .width(1.0)
            .height(1.0),
        ]
    };

    let _runs = CompositionRuns::enabled();
    let mut harness = Harness::new(Size::new(1.0, 1.0));
    let before_records = group_surface_records();
    let actual = harness.frame(scene());
    assert_eq!(group_surface_records() - before_records, 1);
    // G is transparent; source-over leaves the opaque blue destination untouched.
    assert_eq!(actual, [0, 0, 255, 255]);
}

/// Source masking happens before the authored post-filter, while the
/// ancestor destination clip cuts the expanded G support afterwards. A
/// zero-blur shadow makes the expanded texel independently calculable: the
/// red source stays at x=1, its opaque green shadow spills to x=2, and the
/// destination clip removes that spill only after the filter produced it.
#[test]
fn composition_run_post_filter_spill_is_clipped_after_filtering() {
    let scene = || {
        let own: El<'static> = row![
            shape().width(0.5).height(0.5).fill(Color::TRANSPARENT),
            shape().width(0.5).height(0.5).fill(RED),
        ]
        .into();
        let glass = layer(own)
            .opacity(0.5)
            .filter(FilterList::new([Filter::DropShadow(
                DropShadow::new(Vector::new(0.5, 0.0), Color::from_rgb8(0, 255, 0))
                    .with_blur(Length::px(0.0)),
            )]))
            // F is transparent, so C's only ink is the red P texel.
            .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
            .backdrop(Backdrop::root());
        stack![
            shape()
                .width(2.0)
                .height(0.5)
                .fill(Color::from_rgb8(0, 0, 255)),
            // A stack clip is an authored renderer clip. A container's own
            // viewport only constrains layout and would not cut filter spill
            // from a child whose layout already fits.
            stack![
                shape().width(1.0).height(0.5).fill(Color::TRANSPARENT),
                glass,
            ]
            .clip(true),
        ]
    };

    let _runs = CompositionRuns::enabled();
    let mut harness = Harness::new(Size::new(2.0, 0.5));
    let actual = harness.frame_scaled(scene(), 2.0);
    // x0: transparent G under Reader composites source-over and leaves blue
    // untouched. x1: opaque red G under Reader is half red/half blue. The
    // green shadow was produced beyond x1, but the destination clip removes
    // x2 after filtering; x2/x3 stay blue.
    assert_eq!(
        actual,
        [
            0, 0, 255, 255, 128, 0, 128, 255, 0, 0, 255, 255, 0, 0, 255, 255,
        ],
    );
}

/// A grouped named read uses the selected source, not the unrelated target
/// prefix, and agrees byte-for-byte with the established canonical path.
/// The diagnostic is mechanism-sensitive: only the control may run the old
/// pane derivative.
#[test]
fn composition_run_grouped_named_matches_canonical_without_old_filter() {
    let one = Size::new(1.0, 1.0);
    let scene = |source: &TextureCache, pane_cache: &TextureCache| {
        stack![
            Layer::with_cache(source.clone(), shape().width(1.0).height(1.0).fill(RED)),
            shape()
                .width(1.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 255, 0)),
            layer(
                shape()
                    .width(1.0)
                    .height(1.0)
                    .fill(Color::from_rgba8(0, 0, 255, 0.5)),
            )
            .cache(pane_cache.clone())
            .opacity(0.5)
            .backdrop_filter(FilterList::new([Filter::Brightness(1.0)]))
            .backdrop(Backdrop::of(source.clone())),
        ]
    };

    let _control_runs = CompositionRuns::set(false);
    let source = TextureCache::new();
    let pane_cache = TextureCache::new();
    let mut control = Harness::new(one);
    let expected_first = control.frame(scene(&source, &pane_cache));
    let expected_second = control.frame(scene(&source, &pane_cache));

    let _run_guard = CompositionRuns::set(true);
    let source = TextureCache::new();
    let pane_cache = TextureCache::new();
    let mut run = Harness::new(one);
    let before_records = group_surface_records();
    let actual_first = run.frame(scene(&source, &pane_cache));
    let after_first_records = group_surface_records();
    let actual_second = run.frame(scene(&source, &pane_cache));
    assert_eq!(actual_first, expected_first);
    assert_eq!(actual_second, expected_second);
    // The first cross-scene read has transparent B. P=half-blue at group
    // opacity 1/2 over the unrelated opaque-green target is [0,191,64].
    assert_eq!(actual_first, [0, 191, 64, 255]);
    // On frame two the completed selected red source is B. P over B makes
    // C=[128,0,128,255], then group opacity 1/2 over green is exact here.
    assert_eq!(actual_second, [64, 128, 64, 255]);
    assert_eq!(
        group_surface_records() - after_first_records,
        0,
        "publishing selected B must not record the unchanged P surface again"
    );
    assert_eq!(
        after_first_records - before_records,
        1,
        "the grouped P surface is recorded once"
    );
}

/// A deferred segment owns the exact P version present when it was
/// enqueued. Re-recording the same cache before handover must not make the
/// earlier group sample the later bytes; the later group does see them.
#[test]
fn grouped_run_freezes_each_picture_version_before_deferred_handover() {
    use iced::Point;
    use iced::advanced::renderer::Quad;
    use iced_texture_cache::{
        Composite, FilterQuality, FrameTarget, Frost, Record, TextureRenderer as _,
    };

    let mut renderer = headless_tiny_skia();
    let canvas = Rectangle::with_size(Size::new(2.0, 1.0));
    let physical = Size::new(2, 1);
    let target = FrameTarget::new(physical, 1.0).expect("valid frame target");
    let picture = TextureCache::new();
    let identities = [TextureCache::new(), TextureCache::new()];
    let record = |renderer: &mut Renderer, colour: Color, x: f32| {
        picture.invalidate();
        let recorded = renderer.record(&picture, physical, 1.0, |renderer| {
            renderer.fill_quad(
                Quad {
                    bounds: Rectangle::new(Point::new(x, 0.0), Size::new(1.0, 1.0)),
                    ..Quad::default()
                },
                colour,
            );
        });
        assert_eq!(recorded, Record::Fresh);
    };
    let enqueue = |renderer: &mut Renderer, identity: &TextureCache, x: f32| {
        let pane = Rectangle::new(Point::new(x, 0.0), Size::new(1.0, 1.0));
        assert!(iced_texture_cache::testing::draw_grouped_glass(
            renderer,
            identity.id(),
            &picture,
            canvas,
            canvas,
            pane,
            canvas,
            Composite::new(FilterQuality::Bilinear),
            Frost::new(0.0).with_filter(FilterList::new([Filter::Brightness(0.0)])),
            false,
        ));
    };

    let _runs = CompositionRuns::enabled();
    // Establish independently that the exact cache version used as P has
    // the intended bytes before exercising the deferred grouped handover.
    renderer.begin_frame(target).expect("not recording");
    record(&mut renderer, Color::from_rgb8(0, 0, 255), 0.0);
    renderer.draw_cached(
        &picture,
        canvas,
        canvas,
        canvas,
        Composite::new(FilterQuality::Bilinear),
    );
    assert_eq!(
        renderer
            .screenshot_frame(target, Color::BLACK)
            .expect("captured frame"),
        [0, 0, 255, 255, 0, 0, 0, 255]
    );

    renderer.begin_frame(target).expect("not recording");
    renderer.fill_quad(
        Quad {
            bounds: canvas,
            ..Quad::default()
        },
        Color::BLACK,
    );
    record(&mut renderer, Color::from_rgb8(0, 0, 255), 0.0);
    enqueue(&mut renderer, &identities[0], 0.0);
    record(&mut renderer, Color::from_rgb8(0, 255, 0), 1.0);
    enqueue(&mut renderer, &identities[1], 1.0);
    let actual = renderer
        .screenshot_frame(target, Color::BLACK)
        .expect("captured frame");

    assert_eq!(actual, [0, 0, 255, 255, 0, 255, 0, 255]);
}

/// A red square with a pane of glass over it that overhangs its edges.
///
/// The overhang is the whole point, and it is easy to get wrong:
/// `iced_widget::Stack` shrinks to its **first** child, so a pane stacked
/// straight onto the square is clamped to the square's own 40x40 footprint
/// however it is sized — and a blurred red pane over an identically red
/// square is invisible at every coordinate and every threshold, which makes
/// the test vacuous rather than failing. Wrapping the base in a sized
/// `container` gives the stack a 60x60 first child while leaving the square
/// at 40x40, so the 50x50 pane genuinely spills past the edge and there are
/// blurred pixels to measure.
fn glass_over_square(source: &TextureCache, radius: f32) -> El<'_> {
    stack![
        container(Layer::with_cache(
            source.clone(),
            shape().width(40.0).height(40.0).fill(RED)
        ))
        .width(60.0)
        .height(60.0),
        frosted(source.clone())
            .radius(radius)
            .width(50.0)
            .height(50.0),
    ]
    .into()
}

/// Test 6 of the spec.
#[test]
fn a_settled_frame_costs_no_blur_and_moving_the_glass_is_free() {
    assert_retained_blur(
        headless_tiny_skia(),
        iced_texture_cache::testing::canonical_software_backdrop_filter_runs,
    );
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_settled_frame_costs_no_blur_and_moving_the_glass_is_free() {
    let renderer = luminate_testkit::gpu::wgpu_default();
    assert_retained_blur(renderer, iced_texture_cache::testing::named_gpu_filter_runs);
}

fn assert_retained_blur(renderer: Renderer, filter_runs: fn() -> u64) {
    use iced_texture_cache::TextureRenderer as _;

    let _runs = CompositionRuns::enabled();
    let source = TextureCache::new();
    let mut harness = Harness::with_renderer(WINDOW, renderer);
    let scene = |colour, radius, moved| {
        let pane = frosted(source.clone())
            .radius(radius)
            .width(if moved { 32.0 } else { 40.0 })
            .height(40.0)
            .opacity(if moved { 0.5 } else { 1.0 });
        stack![
            Layer::with_cache(
                source.clone(),
                row![
                    shape().width(32.0).height(40.0).fill(colour),
                    shape().width(32.0).height(40.0).fill(Color::WHITE),
                ]
            ),
            shape().width(64.0).height(40.0).fill(Color::WHITE),
            container(pane).padding(iced::Padding::default().left(if moved { 20.0 } else { 0.0 })),
        ]
    };
    let before = filter_runs();
    let runs = || filter_runs() - before;
    let first = harness.frame(scene(RED, 8.0, false));
    assert!(first.iter().all(|&byte| byte == 255));
    assert_eq!(runs(), 0, "the source has no completed publication yet");

    let visible = harness.frame(scene(RED, 8.0, false));
    let sample = |frame: &[u8], x| pixel(frame, WINDOW.width as u32, x, 20);
    let [red, g, b, a] = sample(&visible, 32);
    let rounding = luminate_testkit::tolerance::ROUNDING;
    assert!(
        rounding.holds(red, 255),
        "red stays saturated: {red} ({})",
        rounding.reason
    );
    assert_eq!([b, a], [g, 255]);
    assert!((1..255).contains(&g), "blur crosses the red/white edge");
    assert_eq!(runs(), 1, "the published source blurs once");
    for _ in 0..5 {
        assert_eq!(harness.frame(scene(RED, 8.0, false)), visible);
        assert_eq!(runs(), 1);
    }

    let moved = harness.frame(scene(RED, 8.0, true));
    assert_ne!(sample(&visible, 12), [255; 4]);
    assert_eq!(sample(&moved, 12), [255; 4], "the pane left this pixel");
    assert_eq!(sample(&visible, 42), [255; 4]);
    assert_ne!(
        sample(&moved, 42),
        [255; 4],
        "blur enters the new footprint"
    );
    let [r, faded, b, a] = sample(&moved, 32);
    assert!(
        rounding.holds(r, 255),
        "red stays saturated: {r} ({})",
        rounding.reason
    );
    assert_eq!([b, a], [faded, 255]);
    // The GPU composites into a linear attachment when gamma correction is
    // active, and into encoded RGBA8 under `web-colors` (matching tiny-skia).
    let half = if harness.renderer.backend() == iced_texture_cache::Backend::Wgpu
        && iced_texture_cache::CACHE_FORMAT.is_srgb()
    {
        let linear = Color::from_rgb8(g, g, g).into_linear()[1];
        Color::from_linear_rgba(0.0, linear.midpoint(1.0), 0.0, 1.0).into_rgba8()[1]
    } else {
        g.midpoint(255)
    };
    assert!(
        faded.abs_diff(half) <= luminate_testkit::tolerance::ROUNDING.levels,
        "expected {half}, saw {faded}"
    );
    assert_eq!(runs(), 1, "moving, resizing and fading reuse the blur");

    let blue = Color::from_rgb8(0, 0, 255);
    let version = |h: &Harness| {
        iced_texture_cache::testing::snapshot_version(&h.renderer, &source)
            .expect("published snapshot")
            .1
    };
    let old_version = version(&harness);
    source.invalidate();
    assert_eq!(harness.frame(scene(blue, 8.0, false)), visible);
    // WGPU compares recaptured bytes asynchronously and can publish a new
    // version of the completed red frame before the blue repaint is ready.
    let red_runs = 1 + u64::from(version(&harness) != old_version);
    assert_eq!(runs(), red_runs, "once per published red version");
    let repainted = harness.frame(scene(blue, 8.0, false));
    assert_eq!(sample(&repainted, 32), [g, g, red, 255]);
    assert_eq!(runs(), red_runs + 1, "publishing blue re-blurs once");

    let wider = harness.frame(scene(blue, 16.0, false));
    assert_ne!(sample(&wider, 24), sample(&repainted, 24));
    assert_eq!(runs(), red_runs + 2, "a new radius re-blurs once");
    assert_eq!(harness.frame(scene(blue, 8.0, false)), repainted);
    assert_eq!(
        runs(),
        red_runs + 2,
        "the previous radius is still retained"
    );
}

/// Test 9 of the spec.
#[test]
fn glass_over_a_source_nobody_recorded_draws_nothing() {
    let orphan = TextureCache::new();
    let mut harness = Harness::new(WINDOW);

    let before = canonical_software_backdrop_filter_runs();
    let rgba = harness.frame(frosted(orphan).radius(8.0).width(40.0).height(40.0));

    assert_eq!(
        pixel(&rgba, WINDOW.width as u32, 20, 20),
        [255, 255, 255, 255]
    );
    assert_eq!(canonical_software_backdrop_filter_runs() - before, 0);
}

/// Test 10 of the spec: drawn before its source, the pane shows the
/// previous frame and catches up on the next.
#[test]
fn glass_drawn_before_its_source_shows_the_previous_epoch() {
    use iced_texture_cache::testing::canonical_software_backdrop_filter_runs;

    let _runs = CompositionRuns::enabled();
    let source = TextureCache::new();
    let mut harness = Harness::new(WINDOW);

    // Preserve the original pane-first scene and its two RED frames.
    let inverted = |color| {
        stack![
            frosted(source.clone()).radius(8.0).width(40.0).height(40.0),
            Layer::with_cache(source.clone(), shape().width(40.0).height(40.0).fill(color)),
        ]
    };
    let before = canonical_software_backdrop_filter_runs();
    let first = harness.frame(inverted(RED));
    assert_eq!(
        canonical_software_backdrop_filter_runs() - before,
        0,
        "the first frame has no completed source to filter"
    );
    assert_eq!(pixel(&first, WINDOW.width as u32, 60, 60), [255; 4]);
    let second = harness.frame(inverted(RED));
    assert_eq!(
        canonical_software_backdrop_filter_runs() - before,
        1,
        "the second frame filters the completed source once"
    );
    assert_eq!(first, second, "the opaque source covers its early reader");
    for y in 0..WINDOW.height as u32 {
        for x in 0..WINDOW.width as u32 {
            let expected = if x < 40 && y < 40 {
                [255, 0, 0, 255]
            } else {
                [255; 4]
            };
            assert_eq!(
                pixel(&first, WINDOW.width as u32, x, y),
                expected,
                "({x}, {y})"
            );
        }
    }
    assert_early_reader_exposes_the_previous_epoch();
}

/// A separate exact two-frame witness exposes the early reader instead of
/// covering it with its source. The current blue source and selected old red
/// source occupy distinct, complete pixel footprints.
fn assert_early_reader_exposes_the_previous_epoch() {
    use iced_animate::transform::Homography;
    use iced_texture_cache::effect::Mapping;
    use iced_texture_cache::testing::canonical_software_backdrop_filter_runs;

    let source = TextureCache::new();
    let mut harness = Harness::new(Size::new(2.0, 1.0));
    let scene = |color| {
        row![
            frosted(source.clone())
                .radius(0.0)
                .filter(Filter::Brightness(1.0))
                .mapping(Mapping::new(Homography::IDENTITY).expect("valid pane identity"))
                .width(1.0)
                .height(1.0),
            Layer::with_cache(source.clone(), shape().width(1.0).height(1.0).fill(color)),
        ]
    };
    let before = canonical_software_backdrop_filter_runs();
    assert_eq!(
        harness.frame(scene(RED)),
        [255, 255, 255, 255, 255, 0, 0, 255]
    );
    assert_eq!(canonical_software_backdrop_filter_runs() - before, 0);
    source.invalidate();
    assert_eq!(
        harness.frame(scene(Color::from_rgb8(0, 0, 255))),
        [255, 0, 0, 255, 0, 0, 255, 255],
        "the early pane reads previous red while the later source draws current blue"
    );
    assert_eq!(canonical_software_backdrop_filter_runs() - before, 1);
}

/// Test 2 of the spec, end to end: the halo the card's cube would have hit.
///
/// The window is `34..52`, not the `42..52` first drafted. Dumping the row
/// at this radius (6) shows the edge itself sits at x = 40/41 (partial alpha: green and blue
/// both drop to about 100/108 there) and the buffer runs out immediately
/// past it — every pixel from x = 42 on is already fully transparent
/// (`[255, 255, 255, 255]`, pure background) — a `BLEED`-clamped
/// boundary: a 40x40 square with a 2px `BLEED` margin leaves almost no room past the opaque edge. `42..52` therefore
/// samples only fully-transparent pixels,
/// which are the fast path in `pixmap_to_rgba` (`a == 0`) and never touch
/// the demultiply arithmetic at all — a straight-alpha bug there would not
/// fail this test. Starting the window at 34 instead brings in both the
/// partial-alpha pixels at the edge and the nominally-interior pixels just
/// inside it, which the same bug also darkens (confirmed by injecting it:
/// r dropped to 194-219 across x = 34..41, against the correct 255).
#[test]
fn a_blurred_square_has_no_dark_fringe_on_white() {
    let source = TextureCache::new();
    let mut harness = Harness::new(WINDOW);

    let rgba = harness.frame(glass_over_square(&source, 6.0));

    // From just inside the square's right edge to well past it, on the
    // white background.
    for x in 34..52 {
        let [r, g, b, _] = pixel(&rgba, WINDOW.width as u32, x, 20);
        assert_eq!(r, 255, "red stays saturated at x = {x}");
        assert!(
            luminate_testkit::tolerance::EXACT.holds(g, b),
            "a straight-alpha blur would tint this at x = {x}: {g} against {b} \
             (green and blue blur the same bytes: exact)"
        );
    }
}

/// A source baked into another cache is found where the outer composite puts
/// it on screen, not where it sits inside the outer texture.
#[test]
fn glass_finds_a_source_nested_in_a_translated_cache() {
    let outer = TextureCache::new();
    let source = TextureCache::new();
    let mut harness = Harness::new(BIG_WINDOW);
    let width = BIG_WINDOW.width as u32;

    let view = || -> El<'_> {
        let split = row![
            shape().width(40.0).height(40.0).fill(RED),
            shape().width(40.0).height(40.0).fill(Color::WHITE),
        ];
        // Sized so the stack, which takes its first child's size, gives the
        // pane the whole strip; the translate moves only the picture.
        let base = container(
            Layer::with_cache(outer.clone(), Layer::with_cache(source.clone(), split))
                .translate(iced::Vector::new(60.0, 0.0)),
        )
        .width(200.0)
        .height(40.0);
        stack![
            base,
            frosted(source.clone())
                .radius(6.0)
                .width(200.0)
                .height(40.0),
        ]
        .into()
    };

    let _ = harness.frame(view());
    let rgba = harness.frame(view());

    // The seam is drawn at x = 100: the glass blurs it there...
    let [r, g, _, _] = pixel(&rgba, width, 98, 20);
    assert!(r > 200 && g > 30, "the seam is blurred: {r}, {g}");
    // ...and draws nothing where the source would sit untranslated.
    assert_eq!(pixel(&rgba, width, 20, 20), [255, 255, 255, 255]);
}

/// M3: a layer's texture holds its own plane only, but a pane of glass over
/// it reads what it shows: its own plane and its member layers, flattened.
/// A blue band whose right half is a red member layer, under an opaque white
/// sheet; the glass over the member reads red.
#[test]
fn glass_reads_a_layers_members_too() {
    let (source, member) = (TextureCache::new(), TextureCache::new());
    let view = || -> El<'_> {
        stack![
            Layer::with_cache(
                source.clone(),
                row![
                    shape()
                        .width(40.0)
                        .height(40.0)
                        .fill(Color::from_rgb(0.0, 0.0, 1.0)),
                    Layer::with_cache(member.clone(), shape().width(40.0).height(40.0).fill(RED)),
                ],
            ),
            // An opaque white sheet between the source and the glass: only
            // what the glass reads shows.
            shape().width(80.0).height(40.0).fill(Color::WHITE),
            frosted(source.clone()).radius(1.0).width(80.0).height(40.0),
        ]
        .into()
    };
    let mut harness = Harness::new(WINDOW);
    let mut rgba = Vec::new();
    for _ in 0..3 {
        rgba = harness.frame(view());
    }
    let over_member = pixel(&rgba, WINDOW.width as u32, 60, 20);
    assert!(
        CATEGORY.holds(over_member[0], 255) && CATEGORY.holds(over_member[2], 0),
        "the glass over the member reads red: {over_member:?} ({})",
        CATEGORY.reason
    );
    let over_plane = pixel(&rgba, WINDOW.width as u32, 20, 20);
    assert!(
        CATEGORY.holds(over_plane[2], 255) && CATEGORY.holds(over_plane[0], 0),
        "the glass over the plane reads blue: {over_plane:?} ({})",
        CATEGORY.reason
    );
}

/// Issue #2 (Scenarios A, B, C + overlapping + multi-pass): a distant drop
/// shadow on a backdrop-filtered pane keeps disconnected regions separate and
/// intersects with visible output demand before tiling.
#[test]
fn composition_run_distant_drop_shadow_respects_demand_and_avoids_empty_gap() {
    struct RestoreLimit(Option<u32>);
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            iced_texture_cache::testing::simulate_max_texture_size(self.0);
        }
    }
    let _runs = CompositionRuns::enabled();
    let previous = iced_texture_cache::testing::simulated_max_texture_size();
    let _restore = RestoreLimit(previous);

    let green = Color::from_rgb8(0, 255, 0);
    let blue = Color::from_rgb8(0, 0, 255);

    // Scenario A: 8×8 backdrop-filtered pane in a 32×32 viewport with
    // DropShadow(192, 192) and simulated 64-px texture limit.
    let scene_a = || {
        stack![
            shape().width(32.0).height(32.0).fill(blue),
            layer(shape().width(8.0).height(8.0).fill(RED))
                .opacity(0.5)
                .filter(FilterList::new([Filter::DropShadow(
                    DropShadow::new(Vector::new(192.0, 192.0), green).with_blur(Length::px(0.0)),
                )]))
                .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
                .backdrop(Backdrop::root()),
        ]
    };
    let mut ref_a = Harness::new(Size::new(32.0, 32.0));
    let expected_a = ref_a.frame(scene_a());

    iced_texture_cache::testing::simulate_max_texture_size(Some(64));
    let before_a = iced_texture_cache::testing::planned_group_filter_parts();
    let mut bounded_a = Harness::new(Size::new(32.0, 32.0));
    let actual_a = bounded_a.frame(scene_a());
    let planned_a = iced_texture_cache::testing::planned_group_filter_parts() - before_a;
    assert_eq!(
        planned_a, 1,
        "scenario A must plan 1 output tile covering [0..8, 0..8], not 49 across the gap"
    );
    assert_eq!(actual_a, expected_a, "scenario A pixels must match oracle");
    assert_eq!(pixel(&actual_a, 32, 4, 4), [128, 0, 128, 255]);
    assert_eq!(pixel(&actual_a, 32, 20, 20), [0, 0, 255, 255]);

    // Scenario B: large 220×220 viewport where both the 8×8 pane at (0, 0)
    // and its distant shadow at (192, 192) are visible under 64-px cap.
    let scene_b = || {
        stack![
            shape().width(220.0).height(220.0).fill(blue),
            layer(shape().width(8.0).height(8.0).fill(RED))
                .opacity(0.5)
                .filter(FilterList::new([Filter::DropShadow(
                    DropShadow::new(Vector::new(192.0, 192.0), green).with_blur(Length::px(0.0)),
                )]))
                .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
                .backdrop(Backdrop::root()),
        ]
    };
    iced_texture_cache::testing::simulate_max_texture_size(None);
    let mut ref_b = Harness::new(Size::new(220.0, 220.0));
    let expected_b = ref_b.frame(scene_b());

    iced_texture_cache::testing::simulate_max_texture_size(Some(64));
    let before_b = iced_texture_cache::testing::planned_group_filter_parts();
    let mut bounded_b = Harness::new(Size::new(220.0, 220.0));
    let actual_b = bounded_b.frame(scene_b());
    let planned_b = iced_texture_cache::testing::planned_group_filter_parts() - before_b;
    assert_eq!(
        planned_b, 2,
        "scenario B must plan only 2 tiles (pane + shadow), not 49 across the gap"
    );
    assert_eq!(actual_b, expected_b, "scenario B pixels must match oracle");
    assert_eq!(pixel(&actual_b, 220, 4, 4), [128, 0, 128, 255]);
    assert_eq!(pixel(&actual_b, 220, 100, 100), [0, 0, 255, 255]);
    assert_eq!(pixel(&actual_b, 220, 196, 196), [0, 128, 128, 255]);

    // Scenario C: extreme diagonal offset (16_384, 16_384) on a 32×32 pane
    // renders cleanly without panic/OOM and plans only 1 tile in a 64×64 view.
    let scene_c = || {
        stack![
            shape().width(64.0).height(64.0).fill(blue),
            layer(shape().width(32.0).height(32.0).fill(RED))
                .opacity(0.5)
                .filter(FilterList::new([Filter::DropShadow(
                    DropShadow::new(Vector::new(16_384.0, 16_384.0), green)
                        .with_blur(Length::px(0.0)),
                )]))
                .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
                .backdrop(Backdrop::root()),
        ]
    };
    let before_c = iced_texture_cache::testing::planned_group_filter_parts();
    let mut bounded_c = Harness::new(Size::new(64.0, 64.0));
    let actual_c = bounded_c.frame(scene_c());
    let planned_c = iced_texture_cache::testing::planned_group_filter_parts() - before_c;
    assert_eq!(
        planned_c, 1,
        "scenario C must plan 1 tile in 64×64 viewport"
    );
    assert_eq!(pixel(&actual_c, 64, 16, 16), [128, 0, 128, 255]);
    assert_eq!(pixel(&actual_c, 64, 48, 48), [0, 0, 255, 255]);
}

/// Issue #2 follow-up: multi-pass distant shadow chains (`drop-shadow` + `blur`
/// in either order) and overlapping tiled source+shadow render accurately
/// without empty-gap blowup or double-compositing seams.
#[test]
fn composition_run_distant_shadow_chains_and_overlapping_tiles_are_exact() {
    struct RestoreLimit(Option<u32>);
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            iced_texture_cache::testing::simulate_max_texture_size(self.0);
        }
    }
    let _runs = CompositionRuns::enabled();
    let previous = iced_texture_cache::testing::simulated_max_texture_size();
    let _restore = RestoreLimit(previous);

    let green = Color::from_rgb8(0, 255, 0);
    let blue = Color::from_rgb8(0, 0, 255);

    for filters in [
        FilterList::new([
            Filter::DropShadow(
                DropShadow::new(Vector::new(192.0, 192.0), green).with_blur(Length::px(0.0)),
            ),
            Filter::Blur(Length::px(4.0)),
        ]),
        FilterList::new([
            Filter::Blur(Length::px(4.0)),
            Filter::DropShadow(
                DropShadow::new(Vector::new(192.0, 192.0), green).with_blur(Length::px(0.0)),
            ),
        ]),
    ] {
        let multi = || {
            stack![
                shape().width(220.0).height(220.0).fill(blue),
                layer(shape().width(8.0).height(8.0).fill(RED))
                    .opacity(0.5)
                    .filter(filters.clone())
                    .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
                    .backdrop(Backdrop::root()),
            ]
        };
        iced_texture_cache::testing::simulate_max_texture_size(None);
        let expected = Harness::new(Size::new(220.0, 220.0)).frame(multi());
        iced_texture_cache::testing::simulate_max_texture_size(Some(64));
        let before = iced_texture_cache::testing::planned_group_filter_parts();
        let actual = Harness::new(Size::new(220.0, 220.0)).frame(multi());
        let planned = iced_texture_cache::testing::planned_group_filter_parts() - before;
        assert_eq!(planned, 2, "multi-pass distant shadow must plan 2 regions");
        assert_eq!(actual, expected, "multi-pass distant shadow pixels");
    }

    // Overlapping source + shadow under a tight texture cap: no double-compositing seam.
    let overlap_scene = || {
        stack![
            shape().width(40.0).height(40.0).fill(blue),
            layer(shape().width(16.0).height(16.0).fill(RED))
                .opacity(0.5)
                .filter(FilterList::new([Filter::DropShadow(
                    DropShadow::new(Vector::new(4.0, 4.0), green).with_blur(Length::px(2.0)),
                )]))
                .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
                .backdrop(Backdrop::root()),
        ]
    };
    iced_texture_cache::testing::simulate_max_texture_size(None);
    let expected_overlap = Harness::new(Size::new(40.0, 40.0)).frame(overlap_scene());
    iced_texture_cache::testing::simulate_max_texture_size(Some(16));
    let actual_overlap = Harness::new(Size::new(40.0, 40.0)).frame(overlap_scene());
    assert_eq!(
        actual_overlap, expected_overlap,
        "overlapping tiled source+shadow must have no double-compositing seam"
    );
}

fn check_frosted_source_clip_minification(make_renderer: impl Fn() -> Renderer) {
    use iced_texture_cache::effect::{Fit, FitAlign, Mapping};

    let _runs = CompositionRuns::enabled();
    let green = Color::from_rgb8(0, 255, 0);
    let blue = Color::from_rgb8(0, 0, 255);
    let window = Size::new(80.0, 80.0);

    for &(cx, cy) in &[(16.0_f32, 16.0_f32), (13.0, 17.0)] {
        let render_with_exterior = |exterior: Color| -> Vec<u8> {
            let source = TextureCache::new();
            let src_clip = Rectangle::new(iced::Point::new(cx, cy), Size::new(32.0, 32.0));
            let dst_rect = Rectangle::new(iced::Point::ORIGIN, Size::new(8.0, 8.0));
            let mapping =
                Mapping::fit(src_clip, dst_rect, Fit::Fill, FitAlign::CENTER).expect("fit mapping");
            let scene = || {
                let patch =
                    container(shape().width(32.0).height(32.0).fill(RED)).padding(iced::Padding {
                        top: cy,
                        left: cx,
                        right: 0.0,
                        bottom: 0.0,
                    });
                let src = Layer::with_cache(
                    source.clone(),
                    stack![shape().width(64.0).height(64.0).fill(exterior), patch],
                );
                let pane = container(
                    frosted(source.clone())
                        .filter(Filter::Opacity(1.0))
                        .mapping(mapping)
                        .width(8.0)
                        .height(8.0),
                )
                .padding(iced::Padding {
                    top: 10.0,
                    left: 10.0,
                    right: 0.0,
                    bottom: 0.0,
                });
                stack![
                    src,
                    shape().width(80.0).height(80.0).fill(Color::WHITE),
                    pane
                ]
            };
            let mut harness = Harness::with_renderer(window, make_renderer());
            let _ = harness.frame(scene());
            harness.frame(scene())
        };

        let shot_green = render_with_exterior(green);
        let shot_blue = render_with_exterior(blue);
        for y in 10..18 {
            for x in 10..18 {
                let g = pixel(&shot_green, 80, x, y);
                let b = pixel(&shot_blue, 80, x, y);
                assert_eq!(
                    g, b,
                    "frosted 4x minified crop ({cx},{cy}) at ({x},{y}) differed between green & blue exterior: {g:?} vs {b:?}"
                );
                assert_eq!(
                    g,
                    [255, 0, 0, 255],
                    "frosted 4x minified crop ({cx},{cy}) at ({x},{y}) must be pure red [255,0,0,255], got {g:?}"
                );
            }
        }
    }
}

/// Round 5 Issue #3 reproducer via `frosted()` widget: mapping a solid red
/// `32×32` crop (aligned `(16, 16)` and unaligned `(13, 17)`) into an `8×8`
/// thumbnail must isolate exterior green/blue pixels completely.
#[test]
fn frosted_source_clip_minification_isolates_exterior_colors() {
    check_frosted_source_clip_minification(headless_tiny_skia);
}

/// Issue #3 (TinySkia): A `BackdropEdge::Mirror` pane overhanging the window
/// edge over a solid opaque red scene with a bright contrasting window clear
/// colour must reflect against the captured window edge with ZERO clear-colour
/// or transparent bleed.
#[test]
fn mirror_pane_overhanging_window_edge_has_zero_clear_colour_bleed() {
    use iced::advanced::Renderer as _;
    use iced::advanced::renderer::{self, Headless};
    use iced::widget::container;
    use iced_test::runtime::user_interface::{self, UserInterface};
    use iced_texture_cache::effect::BackdropEdge;

    let _runs = CompositionRuns::enabled();
    let window = Size::new(100.0, 60.0);
    let phys = Size::new(100, 60);
    let magenta = Color::from_rgb(1.0, 0.0, 1.0);

    // Solid opaque red filling the window, with a Mirror root-backdrop pane
    // positioned at x = 50..150 (overhanging the right window edge by 50 px).
    let scene = || -> El<'static> {
        let pane = container(
            layer(shape().width(100.0).height(60.0).fill(Color::TRANSPARENT))
                .backdrop_filter(FilterList::new([Filter::Blur(Length::px(8.0))]))
                .backdrop(Backdrop::root().edge(BackdropEdge::Mirror)),
        )
        .padding(iced::Padding {
            top: 0.0,
            left: 50.0,
            right: 0.0,
            bottom: 0.0,
        });
        stack![shape().width(100.0).height(60.0).fill(RED), pane].into()
    };

    let mut renderer = headless_tiny_skia();
    let mut cache = user_interface::Cache::default();
    let now = Instant::now();
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(scene(), window, std::mem::take(&mut cache), &mut renderer);
    let _ = ui.update(
        &[Event::Window(iced::window::Event::RedrawRequested(now))],
        mouse::Cursor::Unavailable,
        &mut renderer,
        &mut iced::advanced::clipboard::Null,
        &mut Vec::new(),
    );
    renderer.reset(Rectangle::with_size(window));
    ui.draw(
        &mut renderer,
        &iced::Theme::Light,
        &renderer::Style {
            text_color: Color::BLACK,
        },
        mouse::Cursor::Unavailable,
    );
    let shot = renderer.screenshot(phys, 1.0, magenta);
    for y in 0..60_u32 {
        for x in 50..100_u32 {
            let px = pixel(&shot, 100, x, y);
            assert!(
                px[0] >= 253 && px[1] <= 2 && px[2] <= 2 && px[3] == 255,
                "TinySkia overhanging Mirror pane bled at ({x},{y}): got {px:?} (expected pure red [255,0,0,255])"
            );
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_frosted_source_clip_minification_isolates_exterior_colors() {
    check_frosted_source_clip_minification(luminate_testkit::gpu::wgpu_default);
}

/// T4 (end-to-end tiny-skia): An offscreen glass pane whose `post_filter`
/// (`drop_shadow`) casts onto the screen must still render its shadow instead
/// of failing `prepare_with_options(..., full)` with unattributed `InvalidPicture`.
#[test]
fn offscreen_glass_pane_with_onscreen_post_filter_shadow_renders_soft() {
    use iced_texture_cache::transform::TransformList;

    let window = Size::new(80.0, 60.0);
    let scene = || -> El<'static> {
        let pane = layer(
            shape()
                .width(30.0)
                .height(30.0)
                .fill(Color::from_rgb(0.0, 0.0, 1.0)),
        )
        .transform(TransformList::new().translate(-40.0, 15.0))
        .backdrop_filter(FilterList::new([Filter::Blur(Length::px(2.0))]))
        .backdrop(Backdrop::root())
        .filter(FilterList::new([Filter::DropShadow(DropShadow::new(
            Vector::new(60.0, 0.0),
            Color::from_rgb(0.0, 1.0, 0.0),
        ))]));
        pane.into()
    };

    let mut harness = Harness::new(window);
    let shot = harness.frame(scene());
    // Pane is at x = -40..-10; its green drop-shadow (+60) lands at x = 20..50, y = 15..45.
    let px = pixel(&shot, 80, 35, 30);
    assert!(
        px[0] < 10 && px[1] > 240 && px[2] < 10,
        "onscreen drop-shadow of an offscreen glass pane must render green, got {px:?}"
    );
}

/// T5 (tiny-skia): Idle frames of a `Backdrop::root()` glass layer must not
/// advance `SCENE_EPOCH` or defeat sibling group surfaces' fast path.
#[test]
fn idle_root_glass_layer_does_not_advance_scene_epoch_soft() {
    use iced::widget::space;
    use iced_texture_cache::testing::{scene_epoch, surface_evidence_walks};

    luminate_testkit::isolated::run(|| {
        let pane_cache = TextureCache::new();
        let group_cache = TextureCache::new();
        let member_cache = TextureCache::new();
        let view = || -> El<'static> {
            let pane = layer(shape().width(40.0).height(40.0).fill(Color::TRANSPARENT))
                .cache(pane_cache.clone())
                .backdrop_filter(FilterList::new([Filter::Blur(Length::px(4.0))]))
                .backdrop(Backdrop::root());
            let grouped = layer(stack![
                container(space()).width(20.0).height(20.0),
                layer(container(space()).width(10.0).height(10.0)).cache(member_cache.clone()),
            ])
            .cache(group_cache.clone())
            .opacity(0.5);
            stack![shape().width(80.0).height(80.0).fill(RED), pane, grouped].into()
        };

        let mut harness = Harness::new(WINDOW);
        let _ = harness.frame(view());
        let _ = harness.frame(view());

        let before = scene_epoch();
        let walks_before = surface_evidence_walks();
        let _ = harness.frame(view());
        let after = scene_epoch();
        assert_eq!(
            after, before,
            "idle Backdrop::root() glass frame on tiny-skia must not bump SCENE_EPOCH ({before} -> {after})"
        );
        assert_eq!(
            surface_evidence_walks(),
            walks_before,
            "sibling group surfaces must keep unchanged_since_evidence fast path on idle glass frames"
        );
    });
}
