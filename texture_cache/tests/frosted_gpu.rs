//! The wgpu glass blur, measured against the sigma it was asked for.
//!
//! Since item 4 both backends run the shared kernel (`iced_animate::filter`,
//! `shader/effect.wgsl`); `tests/frosted_compat.rs` holds both against an
//! independent true Gaussian. This test, from before, still measures the
//! GPU's profile end to end. The D4 control at the end also exercises the
//! public bounded backdrop and ordinary-filter routes. Ignored by default:
//! these need a real adapter, which CI does not have.

#![cfg(feature = "wgpu")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::row;
use iced::{Color, Event, Font, Pixels, Rectangle, Size, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::transform::{Affine, Homography};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::{Backdrop, BackdropEdge, Mapping};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{
    final_reader_footprint_samples, gpu_filter_executor_fallbacks,
    multipart_gpu_filter_input_assemblies, multipart_gpu_filter_input_fallbacks,
    multipart_gpu_filter_input_host_readbacks, multipart_gpu_filter_input_readback_cache_evictions,
    multipart_gpu_filter_input_readback_cache_hits, multipart_gpu_filter_input_source_parts,
    multipart_gpu_filter_inputs, snapshot_area_windows, snapshot_footprint_samples,
    streamed_filter_chunks, streamed_filter_windows,
};
use iced_texture_cache::transform::{Matrix3d, TransformList, TransformOrigin};
use iced_texture_cache::{Layer, Renderer, TextureCache, frosted, layer};

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);

/// Matches `tests/frosted.rs::BIG_WINDOW`: wide enough that the red/white
/// seam sits far from both the source's `BLEED` margin and the canvas edge.
const WINDOW: Size = Size::new(200.0, 60.0);

type El<'a> = iced_texture_cache::Element<'a, ()>;

const FRAME: Duration = Duration::from_millis(16);

fn headless_wgpu() -> Renderer {
    iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
        Font::DEFAULT,
        Pixels(16.0),
        Some("wgpu"),
    ))
    .expect("a GPU adapter is available")
}

struct Harness {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    window: Size,
}

impl Harness {
    fn new(window: Size) -> Self {
        Self {
            renderer: headless_wgpu(),
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            window,
        }
    }

    fn frame<'a>(&mut self, root: impl Into<El<'a>>) -> Vec<u8> {
        self.now += FRAME;
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.window, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut iced::advanced::clipboard::Null,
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
        self.renderer.screenshot(
            Size::new(self.window.width as u32, self.window.height as u32),
            1.0,
            Color::WHITE,
        )
    }
}

struct RestoreD4 {
    force_tiles: bool,
    snapshot_tiling: iced_texture_cache::testing::SnapshotTiling,
    glass_tiles: Option<u32>,
}

impl RestoreD4 {
    fn new() -> Self {
        Self {
            force_tiles: iced_texture_cache::testing::force_tiles_setting(),
            snapshot_tiling: iced_texture_cache::testing::snapshot_tiling_setting(),
            glass_tiles: iced_texture_cache::testing::force_glass_tiles_setting(),
        }
    }
}

impl Drop for RestoreD4 {
    fn drop(&mut self) {
        iced_texture_cache::testing::force_surface_tiles(None);
        iced_texture_cache::testing::simulate_max_texture_size(None);
        iced_texture_cache::testing::force_tiles(self.force_tiles);
        iced_texture_cache::testing::snapshot_tiling(self.snapshot_tiling);
        iced_texture_cache::testing::force_glass_tiles(self.glass_tiles);
    }
}

/// The red/white seam is 80 pixels from the strip's outer edges, so
/// horizontal sampling across it measures the kernel inside the source.
fn glass_over_split(source: &TextureCache, radius: f32) -> El<'_> {
    let content = row![
        shape().width(80.0).height(40.0).fill(RED),
        shape().width(80.0).height(40.0).fill(Color::WHITE),
    ];
    stack![
        Layer::with_cache(source.clone(), content),
        frosted(source.clone())
            .radius(radius)
            .width(160.0)
            .height(40.0),
    ]
    .into()
}

fn pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let start = ((y * width + x) * 4) as usize;
    [
        rgba[start],
        rgba[start + 1],
        rgba[start + 2],
        rgba[start + 3],
    ]
}

/// Green-channel brightness across the middle of the strip. The unfiltered
/// seam at x = 80 divides the 50 samples into equal red and white halves.
fn edge_profile(rgba: &[u8]) -> Vec<f64> {
    (55..105)
        .map(|x| f64::from(pixel(rgba, WINDOW.width as u32, x, 20)[1]) / 255.0)
        .collect()
}

/// The derivative of the green-channel step is the blur kernel. Its second
/// central moment measures the variance delivered at the seam.
fn measured_sigma(profile: &[f64]) -> f64 {
    let derivative: Vec<f64> = profile.windows(2).map(|w| w[1] - w[0]).collect();
    let mass: f64 = derivative.iter().sum();
    assert!(mass > 0.0, "expected a rising edge, measured mass {mass}");
    let mean: f64 = derivative
        .iter()
        .enumerate()
        .map(|(i, d)| i as f64 * d)
        .sum::<f64>()
        / mass;
    let variance: f64 = derivative
        .iter()
        .enumerate()
        .map(|(i, d)| (i as f64 - mean).powi(2) * d)
        .sum::<f64>()
        / mass;

    variance.sqrt()
}

#[test]
#[ignore = "needs a GPU adapter"]
fn the_gpu_chain_delivers_the_sigma_it_was_asked_for() {
    let mut harness = Harness::new(WINDOW);
    let source = TextureCache::new();
    let sigma = 6.0_f32;

    // The named source is first published at the frame boundary. The
    // publishing frame shows the unfiltered strip beneath the empty pane.
    let input = edge_profile(&harness.frame(glass_over_split(&source, sigma)));
    assert!(input[..25].iter().all(|&v| v == 0.0));
    assert!(input[25..].iter().all(|&v| v == 1.0));

    let profile = edge_profile(&harness.frame(glass_over_split(&source, sigma)));
    let measured = measured_sigma(&profile);
    eprintln!("requested sigma {sigma}, measured {measured}");

    // The 15% tolerance from before the shared kernel, when it made room
    // for two different kernels. The shared kernel is held far tighter by
    // `tests/frosted_compat.rs` (within 0.94 steps of the true Gaussian);
    // this measurement of the profile's second moment over a 50-pixel
    // window is a coarse end-to-end check, its tolerance kept as it was.
    assert!(
        (measured - f64::from(sigma)).abs() <= 0.15 * f64::from(sigma),
        "measured sigma {measured} against the requested {sigma} (more than 15% off)"
    );
}

/// The public WGPU counterparts of the two software D4 controls. This is an
/// end-to-end check, not an internal prepared-plan test: it records tiled P,
/// performs the logical Reader operation, and exercises the ordinary
/// transfer-window executor through the renderer selected by the adapter.
#[test]
#[ignore = "needs a GPU adapter"]
fn bounded_backdrop_and_ordinary_filter_match_whole_frames() {
    let _restore = RestoreD4::new();
    let window = Size::new(40.0, 1.0);

    let backdrop_scene = || {
        stack![
            shape()
                .width(40.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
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
    let ordinary_scene = || {
        stack![
            shape()
                .width(40.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            layer(shape().width(40.0).height(1.0).fill(RED)).filter(FilterList::new([
                Filter::Blur(iced_animate::values::Length::px(20.0))
            ])),
        ]
    };

    let mut whole_backdrop = Harness::new(window);
    let expected_backdrop = whole_backdrop.frame(backdrop_scene());
    assert!(expected_backdrop[0] > 0, "half-red P remains visible");
    assert_eq!(
        &expected_backdrop[1..4],
        &[0, 0, 255],
        "Brightness(0) removes the blue backdrop before P is folded",
    );
    let mut whole_ordinary = Harness::new(window);
    let expected_ordinary = whole_ordinary.frame(ordinary_scene());
    assert_ne!(expected_ordinary, [255, 0, 0, 255].repeat(40));

    iced_texture_cache::testing::force_surface_tiles(Some(8));
    iced_texture_cache::testing::simulate_max_texture_size(Some(16));

    let mut bounded_backdrop = Harness::new(window);
    let mut actual_backdrop = Vec::new();
    for _ in 0..6 {
        actual_backdrop = bounded_backdrop.frame(backdrop_scene());
    }
    assert_eq!(actual_backdrop, expected_backdrop);

    let before_streamed = streamed_filter_chunks();
    let before_windows = streamed_filter_windows();
    let mut bounded_ordinary = Harness::new(window);
    let mut actual_ordinary = Vec::new();
    for _ in 0..6 {
        actual_ordinary = bounded_ordinary.frame(ordinary_scene());
    }
    assert!(
        streamed_filter_chunks() > before_streamed,
        "the WGPU fixture must execute the bounded ordinary input branch",
    );
    let windows = streamed_filter_windows() - before_windows;
    assert!(
        (1..=256).contains(&windows),
        "bounded source windows form a working set instead of one synchronous readback per sample: {windows}",
    );
    assert_eq!(actual_ordinary, expected_ordinary);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn oversized_mirrored_blur_streams_bounded_windows() {
    let _restore = RestoreD4::new();
    let window = Size::new(36.0, 10.0);
    let scene = |pane_width: f32| {
        stack![
            row![
                shape().width(28.0).height(10.0).fill(RED),
                shape().width(4.0).height(10.0).fill(Color::WHITE),
                shape().width(1.0).height(10.0).fill(RED),
                shape().width(3.0).height(10.0).fill(Color::BLACK),
            ],
            layer(
                shape()
                    .width(pane_width)
                    .height(10.0)
                    .fill(Color::TRANSPARENT)
            )
            .backdrop_filter(FilterList::new([Filter::Blur(
                iced_animate::values::Length::px(1.0),
            )]))
            .backdrop(Backdrop::root()),
        ]
    };

    for (width, expected_fallbacks) in [(33.0, 2), (32.0, 0)] {
        iced_texture_cache::testing::simulate_max_texture_size(None);
        let expected = Harness::new(window).frame(scene(width));
        let green = pixel(&expected, 36, 27, 5)[1];
        assert!((1..255).contains(&green), "blur must cross the output seam");

        iced_texture_cache::testing::simulate_max_texture_size(Some(32));
        let before = multipart_gpu_filter_input_fallbacks();
        let actual = Harness::new(window).frame(scene(width));
        let fallbacks = multipart_gpu_filter_input_fallbacks() - before;
        assert_eq!(fallbacks, expected_fallbacks, "width {width}");
        assert_eq!(actual, expected, "width {width}");
    }
}

/// A retained child F wider than the adapter limit remains one logical
/// lattice when a later glass node reads it. The parent's narrow Reader is
/// placed beside a red/green boundary and blurred, so its two output texels
/// require child samples outside the visible parent rectangle. Matching the
/// unconstrained frame is therefore not enough by itself: the branch counter
/// also proves the production graph expanded the child F windows.
#[test]
#[ignore = "needs a GPU adapter"]
fn multipart_child_f_keeps_nested_offscreen_reach() {
    let _restore = RestoreD4::new();
    let window = Size::new(40.0, 1.0);

    for (name, parent) in [
        ("transparent P", Color::TRANSPARENT),
        ("nonzero P", Color::from_rgba8(0, 0, 0, 0.25)),
    ] {
        let mut whole = Harness::new(window);
        let expected = whole.frame(multipart_nested_scene(parent));
        assert_ne!(
            pixel(&expected, 40, 0, 0),
            pixel(&expected, 40, 2, 0),
            "{name}: the parent boundary must make its offscreen blur reach observable",
        );
        assert!(
            pixel(&expected, 40, 0, 0)[1] > 0,
            "{name}: green beyond the two red reader texels must reach the parent",
        );

        iced_texture_cache::testing::force_surface_tiles(Some(8));
        iced_texture_cache::testing::simulate_max_texture_size(Some(16));
        iced_texture_cache::testing::force_glass_tiles(None);
        let before = multipart_gpu_filter_inputs();
        let assemblies_before = multipart_gpu_filter_input_assemblies();
        let source_parts_before = multipart_gpu_filter_input_source_parts();
        let host_readbacks_before = multipart_gpu_filter_input_host_readbacks();
        let cache_hits_before = multipart_gpu_filter_input_readback_cache_hits();
        let cache_evictions_before = multipart_gpu_filter_input_readback_cache_evictions();
        let executor_fallbacks_before = gpu_filter_executor_fallbacks();
        let input_fallbacks_before = multipart_gpu_filter_input_fallbacks();
        let mut bounded = Harness::new(window);
        let mut actual = Vec::new();
        for _ in 0..6 {
            actual = bounded.frame(multipart_nested_scene(parent));
        }
        let multipart_reads = multipart_gpu_filter_inputs() - before;
        let assemblies = multipart_gpu_filter_input_assemblies() - assemblies_before;
        let source_parts = multipart_gpu_filter_input_source_parts() - source_parts_before;
        let host_readbacks = multipart_gpu_filter_input_host_readbacks() - host_readbacks_before;
        let cache_hits = multipart_gpu_filter_input_readback_cache_hits() - cache_hits_before;
        let cache_evictions =
            multipart_gpu_filter_input_readback_cache_evictions() - cache_evictions_before;
        let executor_fallbacks = gpu_filter_executor_fallbacks() - executor_fallbacks_before;
        let input_fallbacks = multipart_gpu_filter_input_fallbacks() - input_fallbacks_before;
        eprintln!(
            "{name}: cap16 multipart deltas reads={multipart_reads} assemblies={assemblies} \
             source_parts={source_parts} host_readbacks={host_readbacks} \
             executor_fallbacks={executor_fallbacks} input_fallbacks={input_fallbacks} \
             cache_hits={cache_hits} cache_evictions={cache_evictions}"
        );
        assert!(
            multipart_reads > 0,
            "{name}: the nested parent must consume the child's bounded retained-F windows",
        );
        assert!(
            assemblies > 0,
            "{name}: native multipart source assembly must run"
        );
        assert!(
            source_parts >= assemblies,
            "{name}: every native assembly must place at least one source part"
        );
        assert!(
            input_fallbacks > 0 && host_readbacks > 0,
            "{name}: cap-16 minimum owned window + halo must use counted exact slow path \
             (fallbacks={input_fallbacks}, host_readbacks={host_readbacks})"
        );
        // The first sample after each transfer also counts as a cache hit.
        assert!(
            cache_hits > 2 * host_readbacks,
            "{name}: streamed sampling must reuse cached parts more often than it reads them back"
        );
        assert_eq!(
            executor_fallbacks, 0,
            "{name}: streamed source fallback must not trigger an additional GPU executor fallback"
        );
        assert_eq!(
            actual, expected,
            "{name}: multipart retained-F reads={multipart_reads}, assemblies={assemblies}",
        );
        iced_texture_cache::testing::force_surface_tiles(None);
        iced_texture_cache::testing::simulate_max_texture_size(None);
        iced_texture_cache::testing::force_glass_tiles(None);

        assert_feasible_nested_input(name, parent, window, &expected);
    }
}

fn multipart_nested_scene(parent: Color) -> El<'static> {
    let child = layer(row![
        shape().width(2.0).height(1.0).fill(RED),
        shape()
            .width(38.0)
            .height(1.0)
            .fill(Color::from_rgb8(0, 255, 0)),
    ])
    .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
    .backdrop(Backdrop::root());
    let parent = layer(shape().width(2.0).height(1.0).fill(parent))
        .backdrop_filter(FilterList::new([Filter::Blur(
            iced_animate::values::Length::px(4.0),
        )]))
        .backdrop(Backdrop::root().edge(BackdropEdge::Surrounding));
    stack![
        shape()
            .width(40.0)
            .height(1.0)
            .fill(Color::from_rgb8(0, 0, 255)),
        child,
        parent,
    ]
    .into()
}

fn assert_feasible_nested_input(name: &str, parent: Color, window: Size, expected: &[u8]) {
    // With a 64-side cap, the same 8-texel source partition is genuinely
    // feasible as one native assembled input. Keep this separate from
    // the cap-16 support counterexample above.
    iced_texture_cache::testing::force_surface_tiles(Some(8));
    iced_texture_cache::testing::simulate_max_texture_size(Some(64));
    iced_texture_cache::testing::force_glass_tiles(Some(8));
    let assemblies_before = multipart_gpu_filter_input_assemblies();
    let source_parts_before = multipart_gpu_filter_input_source_parts();
    let host_readbacks_before = multipart_gpu_filter_input_host_readbacks();
    let executor_fallbacks_before = gpu_filter_executor_fallbacks();
    let mut feasible = Harness::new(window);
    let mut feasible_actual = Vec::new();
    for _ in 0..6 {
        feasible_actual = feasible.frame(multipart_nested_scene(parent));
    }
    let assemblies = multipart_gpu_filter_input_assemblies() - assemblies_before;
    let source_parts = multipart_gpu_filter_input_source_parts() - source_parts_before;
    let host_readbacks = multipart_gpu_filter_input_host_readbacks() - host_readbacks_before;
    let executor_fallbacks = gpu_filter_executor_fallbacks() - executor_fallbacks_before;
    eprintln!(
        "{name}: cap64 multipart deltas assemblies={assemblies} \
         source_parts={source_parts} host_readbacks={host_readbacks} \
         executor_fallbacks={executor_fallbacks}"
    );
    assert!(
        assemblies > 0,
        "{name}: feasible multipart input must assemble natively"
    );
    assert!(source_parts >= assemblies);
    assert_eq!(
        host_readbacks, 0,
        "{name}: feasible native path read back source parts"
    );
    assert_eq!(
        executor_fallbacks, 0,
        "{name}: feasible native path hit executor fallback"
    );
    assert_eq!(
        feasible_actual.as_slice(),
        expected,
        "{name}: feasible native multipart output"
    );
    iced_texture_cache::testing::force_surface_tiles(None);
    iced_texture_cache::testing::simulate_max_texture_size(None);
}

/// Storage partitioning must not reset the authored placement of either P
/// or its Reader. The fractional move also keeps this distinct from an
/// integer storage-window offset: the whole and multipart executions carry
/// the same scene map into the run.
#[test]
#[ignore = "needs a GPU adapter"]
fn multipart_child_f_keeps_fractional_parent_placement() {
    let _restore = RestoreD4::new();
    let window = Size::new(40.0, 1.0);
    let scene = || {
        let child = layer(row![
            shape().width(20.25).height(1.0).fill(RED),
            shape()
                .width(19.75)
                .height(1.0)
                .fill(Color::from_rgb8(0, 255, 0)),
        ])
        .backdrop_filter(FilterList::new([Filter::Opacity(0.0)]))
        .backdrop(Backdrop::root());
        let parent = layer(
            shape()
                .width(2.0)
                .height(1.0)
                .fill(Color::from_rgba8(0, 0, 0, 0.25)),
        )
        .backdrop_filter(FilterList::new([Filter::Blur(
            iced_animate::values::Length::px(4.0),
        )]))
        .backdrop(Backdrop::root())
        .translate(iced::Vector::new(19.25, 0.0));
        stack![
            shape()
                .width(40.0)
                .height(1.0)
                .fill(Color::from_rgb8(0, 0, 255)),
            child,
            parent,
        ]
    };

    let mut whole = Harness::new(window);
    let expected = whole.frame(scene());
    assert_ne!(
        pixel(&expected, 40, 19, 0),
        pixel(&expected, 40, 18, 0),
        "the fractional parent placement must affect its authored destination",
    );

    iced_texture_cache::testing::force_surface_tiles(Some(8));
    iced_texture_cache::testing::simulate_max_texture_size(Some(16));
    let before = multipart_gpu_filter_inputs();
    let mut bounded = Harness::new(window);
    let mut actual = Vec::new();
    for _ in 0..6 {
        actual = bounded.frame(scene());
    }
    let multipart_reads = multipart_gpu_filter_inputs() - before;
    assert!(multipart_reads > 0, "the fixture must read multipart F");
    assert_eq!(
        actual, expected,
        "fractionally moved multipart retained-F reads={multipart_reads}",
    );
}

/// A named finite source read through a mirrored pane whose translated box
/// extends past the source edge. The exterior must remain transparent while
/// the in-source intersection retains exact bytes after native assembly.
#[test]
#[ignore = "needs a GPU adapter"]
fn multipart_named_mirror_exterior_matches_finite_source() {
    let _restore = RestoreD4::new();
    let window = Size::new(16.0, 2.0);
    let scene = |source: TextureCache| {
        stack![
            iced::widget::space()
                .width(window.width)
                .height(window.height),
            Layer::with_cache(
                source.clone(),
                shape()
                    .width(8.0)
                    .height(2.0)
                    .fill(Color::from_rgb8(32, 96, 160)),
            ),
            // The 10-texel reader spans more than one forced 8-texel graph window.
            layer(shape().width(10.0).height(2.0).fill(Color::TRANSPARENT))
                .backdrop_filter(FilterList::new([Filter::Brightness(0.5)]))
                .backdrop(Backdrop::of(source).edge(BackdropEdge::Mirror))
                .translate(iced::Vector::new(6.0, 0.0)),
        ]
    };

    // Named snapshots publish at a frame boundary. Compare the same settled
    // frame on both renderers; a one-frame whole oracle is intentionally
    // transparent while the bounded run has already published its source.
    let whole_source = TextureCache::new();
    let mut whole = Harness::new(window);
    let mut expected_frames = Vec::new();
    for _ in 0..6 {
        expected_frames.push(whole.frame(scene(whole_source.clone())));
    }

    iced_texture_cache::testing::force_surface_tiles(Some(4));
    iced_texture_cache::testing::simulate_max_texture_size(Some(64));
    iced_texture_cache::testing::force_glass_tiles(Some(8));
    let before_assemblies = multipart_gpu_filter_input_assemblies();
    let before_parts = multipart_gpu_filter_input_source_parts();
    let before_reads = multipart_gpu_filter_input_host_readbacks();
    let bounded_source = TextureCache::new();
    let mut bounded = Harness::new(window);
    let mut actual_frames = Vec::new();
    for _ in 0..6 {
        actual_frames.push(bounded.frame(scene(bounded_source.clone())));
    }
    let assemblies = multipart_gpu_filter_input_assemblies() - before_assemblies;
    let source_parts = multipart_gpu_filter_input_source_parts() - before_parts;
    let host_reads = multipart_gpu_filter_input_host_readbacks() - before_reads;
    eprintln!(
        "mirror counters assemblies={assemblies} source_parts={source_parts} host_readbacks={host_reads}"
    );
    for (frame, (actual, expected)) in actual_frames.iter().zip(&expected_frames).enumerate() {
        if frame + 1 == actual_frames.len() {
            for y in 0..window.height as u32 {
                for x in 0..window.width as u32 {
                    let got = pixel(actual, window.width as u32, x, y);
                    let want = pixel(expected, window.width as u32, x, y);
                    if got != want {
                        eprintln!(
                            "mirror diff frame={frame} x={x} y={y} actual={got:?} expected={want:?}"
                        );
                    }
                }
            }
        }
        assert_eq!(
            actual, expected,
            "finite mirror exterior changed output at frame {frame}"
        );
    }
    assert!(assemblies > 0, "mirror fixture must enter native assembly");
    assert!(source_parts >= assemblies);
    assert_eq!(
        host_reads, 0,
        "mirror fixture read back native source parts"
    );
}

/// A translucent named source with a translated reader origin must take the
/// native assembled path and preserve the source's low-alpha contribution.
#[test]
#[ignore = "needs a GPU adapter"]
fn multipart_named_translated_translucent_source_assembles_natively() {
    let _restore = RestoreD4::new();
    let window = Size::new(64.0, 4.0);
    let scene = |source: TextureCache| {
        let stripes = iced::widget::Row::with_children(
            (0..40)
                .map(|x| {
                    shape()
                        .width(1.0)
                        .height(4.0)
                        .fill(Color::from_rgba8(
                            0,
                            0,
                            0,
                            f32::from(if x % 2 == 0 { 1_u8 } else { 5_u8 }) / 255.0,
                        ))
                        .into()
                })
                .collect::<Vec<El<'_>>>(),
        );
        let mapping = Mapping::new(Homography::from(Affine::new(1.0, 0.0, 0.0, 1.0, 18.0, 0.0)))
            .expect("translated source map is invertible");
        stack![
            shape().width(64.0).height(4.0).fill(Color::WHITE),
            Layer::with_cache(source.clone(), stripes),
            layer(shape().width(8.0).height(2.0).fill(Color::TRANSPARENT))
                .backdrop_filter(FilterList::new([Filter::Blur(
                    iced_animate::values::Length::px(1.0),
                )]))
                .backdrop(Backdrop::of(source).mapping(mapping))
                .translate(iced::Vector::new(20.0, 1.0)),
        ]
    };

    let whole_source = TextureCache::new();
    let mut whole = Harness::new(window);
    let mut expected_frames = Vec::new();
    for _ in 0..6 {
        expected_frames.push(whole.frame(scene(whole_source.clone())));
    }

    iced_texture_cache::testing::force_surface_tiles(Some(8));
    iced_texture_cache::testing::simulate_max_texture_size(Some(64));
    iced_texture_cache::testing::force_glass_tiles(Some(8));
    let before_assemblies = multipart_gpu_filter_input_assemblies();
    let before_parts = multipart_gpu_filter_input_source_parts();
    let before_reads = multipart_gpu_filter_input_host_readbacks();
    let bounded_source = TextureCache::new();
    let mut bounded = Harness::new(window);
    let mut actual_frames = Vec::new();
    for _ in 0..6 {
        actual_frames.push(bounded.frame(scene(bounded_source.clone())));
    }
    let assemblies = multipart_gpu_filter_input_assemblies() - before_assemblies;
    let source_parts = multipart_gpu_filter_input_source_parts() - before_parts;
    let host_reads = multipart_gpu_filter_input_host_readbacks() - before_reads;
    eprintln!(
        "translated translucent counters assemblies={assemblies} \
         source_parts={source_parts} host_readbacks={host_reads}"
    );
    assert!(
        assemblies > 0,
        "translated translucent input must assemble natively"
    );
    assert!(source_parts >= assemblies);
    assert_eq!(
        host_reads, 0,
        "translated translucent input read back a source part"
    );
    for (frame, (actual, expected)) in actual_frames.iter().zip(&expected_frames).enumerate() {
        assert_eq!(
            actual, expected,
            "translated translucent output changed at frame {frame}"
        );
    }
    let settled = &expected_frames[5];
    assert!(
        (20..28).any(|x| pixel(settled, 64, x, 2) != [255, 255, 255, 255]),
        "settled translated reader must retain a visible low-alpha source contribution"
    );
}

/// D44 R4: the filtered reader lattice is minified through the same native
/// encoded-storage footprint policy as an initial snapshot read. The CSS
/// filter is an identity in the baseline and invert(1) in the CSS control.
/// A named source first fixes one
/// black/white texel per local F lattice unit; its C store then reads four
/// alternating F texels per output pixel under the authored map
/// `device = (x / 4, (x + y) / 4)`. The nonzero off-diagonal keeps this out
/// of R1's target-lattice special case, while the inverse x coordinate is
/// still exactly `4 * device.x`: every destination pixel spans exactly four
/// one-texel stripes. Native encoded averaging is therefore independently
/// 128 (ordinary linear-light layer mip reduction would be 188), and
/// physical F windows cannot change it.
#[test]
#[ignore = "needs a GPU adapter"]
fn minifying_post_filter_reads_one_native_multipart_f_lattice() {
    assert_minifying_reader_lattice(false, false, None);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn minifying_nonidentity_css_reads_one_native_multipart_f_lattice() {
    assert_minifying_reader_lattice(true, false, None);
}

/// With `target_width1` the actual GPU warp keeps u=x while its pow path
/// moves v nonlinearly. Under axis-aligned quarter projection each mapped
/// footprint is approximately four source texels wide. Native0/254 stripes
/// give mean127 away from rounding ties despite GPU normalization error.
/// This special case assumes no general
/// corner-polygon approximation budget for a squeezing nonlinear warp.
#[test]
#[ignore = "needs a GPU adapter"]
fn active_nonlinear_reader_warp_preserves_the_native_area_oracle() {
    assert_minifying_reader_lattice(false, true, None);
}

#[test]
#[ignore = "diagnostic only: three point-path priming frames then one R4 frame"]
fn native_reader_r4_single_frame_diagnostic() {
    assert_minifying_reader_lattice(false, false, Some(false));
}

#[test]
#[ignore = "diagnostic only: three point-path priming frames then one active R4 frame"]
fn active_reader_r4_single_frame_diagnostic() {
    assert_minifying_reader_lattice(false, true, Some(false));
}

#[test]
#[ignore = "diagnostic only: forced16, three point-path priming frames then one R4 frame"]
fn native_reader_r4_multipart_single_frame_diagnostic() {
    assert_minifying_reader_lattice(false, false, Some(true));
}

fn reader_lattice_map(project: bool, active_warp: bool) -> Matrix3d {
    let map = Matrix3d::new([
        0.25,
        if active_warp { 0.0 } else { 0.25 },
        0.0,
        0.0,
        0.0,
        0.25,
        0.0,
        0.0, // y contributes only to device y
        0.0,
        0.0,
        1.0,
        0.0, // z
        0.0,
        0.0,
        0.0,
        1.0, // homogeneous translation
    ]);
    if project { map } else { Matrix3d::IDENTITY }
}

fn reader_lattice_scene(
    source: &TextureCache,
    project: bool,
    active_warp: bool,
    nonidentity_css: bool,
) -> El<'static> {
    let stripes = row((0..64).map(|index| {
        shape()
            .width(1.0)
            .height(64.0)
            .fill(if index % 2 == 0 {
                Color::BLACK
            } else if active_warp {
                Color::from_rgb8(254, 254, 254)
            } else {
                Color::WHITE
            })
            .into()
    }));
    let map = reader_lattice_map(project, active_warp);
    let pane = layer(
        frosted(source.clone())
            .mapping(Mapping::at_origin())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(64.0)
            .height(64.0),
    )
    .filter(FilterList::new([if nonidentity_css {
        Filter::Invert(1.0)
    } else {
        Filter::Brightness(1.0)
    }]))
    .transform(TransformList::new().matrix_3d(map))
    .transform_origin(TransformOrigin::TOP_LEFT);
    // The software-adapter default snaps padded geometry; requesting
    // Bilinear explicitly gives both adapters the same authored map.
    let pane = if active_warp {
        pane.filter_quality(iced_texture_cache::FilterQuality::Bilinear)
    } else {
        pane
    };
    let pane = if active_warp && project {
        pane.genie(
            0.5,
            iced_texture_cache::GenieShape {
                anchor: iced_texture_cache::Corner::TopLeft,
                target_width: 1.0,
                stretch_power: 2.0,
                ..iced_texture_cache::GenieShape::default()
            },
        )
    } else {
        pane
    };
    // The untransformed peer exposes the exact filtered F texels that
    // R4 must integrate. It uses the same named source and CSS
    // filter, but keeps D43's established centre samples as an
    // independent byte oracle at window x=64..68 (source x=32..36).
    let control = layer(
        frosted(source.clone())
            .mapping(Mapping::at_origin())
            .filter(FilterList::new([Filter::Brightness(1.0)]))
            .width(64.0)
            .height(64.0),
    )
    .filter(FilterList::new([if nonidentity_css {
        Filter::Invert(1.0)
    } else {
        Filter::Brightness(1.0)
    }]))
    .translate(iced::Vector::new(32.0, 0.0));
    let control = if active_warp {
        control.filter_quality(iced_texture_cache::FilterQuality::Bilinear)
    } else {
        control
    };
    let source_picture: El<'_> = if active_warp {
        // A stationary reader would see red at destination(8,2).
        // Active warp moves that footprint beyond source row16 into
        // the stripes, providing a nonzero-warp path discriminator.
        stack![stripes, shape().width(64.0).height(16.0).fill(RED)].into()
    } else {
        stripes.into()
    };
    stack![
        Layer::with_cache(source.clone(), source_picture),
        pane,
        control
    ]
    .into()
}

fn assert_reader_lattice_reference(
    expected: &[u8],
    active_warp: bool,
    nonidentity_css: bool,
    before_warp: u64,
) {
    // Actual final raw F polygon is[[34,50],[38,46],[38,50],[34,54]]:
    // subtract the2-texel recording bleed to get source x32..36 and
    // y44..52, safely inside the source. It spans two full stripe periods.
    // Average the four established D43 F bytes in literal x order. This is
    // independent of the production area integrator and fixes any named
    // source reconstruction phase in the oracle rather than assuming it.
    let f = std::array::from_fn::<_, 4, _>(|x| pixel(expected, 96, 64 + x as u32, 20));
    let bright = if active_warp { 254 } else { 255 };
    let dark = if nonidentity_css { 255 } else { 0 };
    let bright = if nonidentity_css { 0 } else { bright };
    assert_eq!(
        f,
        [
            [dark, dark, dark, 255],
            [bright, bright, bright, 255],
            [dark, dark, dark, 255],
            [bright, bright, bright, 255]
        ],
        "the independent point control must expose the authored F stripe phase"
    );
    // Active GPU normalization measured x=[34,37.9999961853]. Removing
    // <4e-6 of white from 0/254 stripes changes the ideal mean127 by
    // <0.001 byte, far from rounding boundaries126.5/127.5. Ordinary
    // 0/255 retains its exact128 control; no byte tolerance is introduced.
    let reference = std::array::from_fn(|channel| {
        (f.iter().map(|texel| u16::from(texel[channel])).sum::<u16>() + 2) / 4
    })
    .map(|value| value as u8);
    assert_eq!(
        pixel(expected, 96, 8, if active_warp { 6 } else { 20 }),
        reference,
        "F={f:?}"
    );
    if active_warp {
        assert!(
            iced_texture_cache::testing::snapshot_warp_footprints() > before_warp,
            "the actual GPU nonlinear geometry prepass must run"
        );
        // progress=.5 gives k=1 and .4<s<.42. For destination y2,
        // source p.y lies[.125,.1875] and exponent1+2p.y lies[1,2].
        // Therefore p.y+s^exponent lies strictly(.285,.6075), inside
        // the striped rows16..64, without evaluating CPU powf. With k<=1
        // the derivative is>=1-2/e>0, so the image really is a rectangle.
        assert_eq!(
            pixel(expected, 96, 8, 2),
            reference,
            "active warp must move the red source band"
        );
    }
}

fn assert_reader_lattice_frames(actual_frames: &[Vec<u8>], expected_frames: &[Vec<u8>]) {
    for (frame, (actual, reference)) in actual_frames.iter().zip(expected_frames).enumerate() {
        assert_eq!(actual.len(), reference.len(), "R4 frame {frame} dimensions");
        if let Some(channel) = actual.iter().zip(reference).position(|(a, b)| a != b) {
            let pixel = channel / 4;
            assert_eq!(
                &actual[pixel * 4..pixel * 4 + 4],
                &reference[pixel * 4..pixel * 4 + 4],
                "R4 Whole/parts frame {frame} pixel ({}, {})",
                pixel % 96,
                pixel / 96,
            );
        }
    }
}

fn assert_named_work_shared(whole_named: (u64, u64, u64), bounded_named: (u64, u64, u64)) {
    assert!(
        whole_named.1 > 0 && bounded_named.1 > 0,
        "both widget paths must really execute named F"
    );
    assert!(
        bounded_named.0 <= whole_named.0,
        "physical P captures cannot multiply named backdrop construction: bounded={bounded_named:?}, whole={whole_named:?}"
    );
    assert!(
        bounded_named.1 <= whole_named.1,
        "physical P captures cannot multiply named F filter execution: bounded={bounded_named:?}, whole={whole_named:?}"
    );
    assert!(
        bounded_named.2 > whole_named.2,
        "the bounded control must physically store multipart F"
    );
}

fn assert_minifying_reader_lattice(
    nonidentity_css: bool,
    active_warp: bool,
    diagnostic: Option<bool>,
) {
    let _restore = RestoreD4::new();
    if diagnostic == Some(true) {
        iced_texture_cache::testing::force_surface_tiles(Some(8));
        iced_texture_cache::testing::simulate_max_texture_size(Some(16));
    }
    let window = Size::new(96.0, 64.0);
    let scene = |source: &TextureCache, project| {
        reader_lattice_scene(source, project, active_warp, nonidentity_css)
    };

    let before = snapshot_footprint_samples();
    let before_final = final_reader_footprint_samples();
    let before_warp = iced_texture_cache::testing::snapshot_warp_footprints();
    let named_before = named_gpu_work();
    // TextureCache carries source-discovery/invalidation state across its
    // clones. Both partition policies must start with a genuinely cold
    // source, rather than passing the mature Whole handle to a fresh store.
    let whole_source = TextureCache::new();
    let mut whole = Harness::new(window);
    let mut expected = Vec::new();
    let mut expected_frames = Vec::new();
    if diagnostic.is_some() {
        for _ in 0..3 {
            let _ = whole.frame(scene(&whole_source, false));
        }
    }
    let frames = if diagnostic.is_some() { 1 } else { 6 };
    for _ in 0..frames {
        expected = whole.frame(scene(&whole_source, true));
        expected_frames.push(expected.clone());
    }
    let whole_named = (
        iced_texture_cache::testing::named_gpu_backdrop_builds() - named_before.0,
        iced_texture_cache::testing::named_gpu_filter_runs() - named_before.1,
        iced_texture_cache::testing::named_gpu_filter_stores() - named_before.2,
    );
    eprintln!("R4 whole named backdrop/filter/store executions={whole_named:?}");
    assert!(
        snapshot_footprint_samples() > before,
        "the transformed post-filter Reader must enter R4 footprint integration",
    );
    assert!(
        final_reader_footprint_samples() > before_final,
        "the actual final retained role, not an internal F-to-C store, must enter R4",
    );
    assert!(
        final_reader_footprint_samples() - before_final <= 6,
        "one semantic final reader raster per frame; whole storage"
    );
    assert_reader_lattice_reference(&expected, active_warp, nonidentity_css, before_warp);
    if diagnostic.is_some() {
        eprintln!(
            "diagnostic only: one final R4 frame after point-path priming; forced multipart={}; six-frame acceptance not run",
            diagnostic == Some(true)
        );
        return;
    }

    iced_texture_cache::testing::force_surface_tiles(Some(8));
    iced_texture_cache::testing::simulate_max_texture_size(Some(16));
    let before = snapshot_footprint_samples();
    let before_final = final_reader_footprint_samples();
    let before_windows = snapshot_area_windows();
    let named_before = named_gpu_work();
    let bounded_source = TextureCache::new();
    let mut bounded = Harness::new(window);
    let mut actual = Vec::new();
    let mut actual_frames = Vec::new();
    for _ in 0..frames {
        actual = bounded.frame(scene(&bounded_source, true));
        actual_frames.push(actual.clone());
    }
    let bounded_named = (
        iced_texture_cache::testing::named_gpu_backdrop_builds() - named_before.0,
        iced_texture_cache::testing::named_gpu_filter_runs() - named_before.1,
        iced_texture_cache::testing::named_gpu_filter_stores() - named_before.2,
    );
    eprintln!(
        "R4 bounded named backdrop/filter/store executions={bounded_named:?}; whole={whole_named:?}"
    );
    assert_reader_lattice_frames(&actual_frames, &expected_frames);
    assert_named_work_shared(whole_named, bounded_named);
    let samples = snapshot_footprint_samples() - before;
    assert!(samples > 0, "multipart F must enter the same R4 path");
    assert!(
        final_reader_footprint_samples() > before_final,
        "multipart final retained roles must consume the area raster",
    );
    assert!(
        final_reader_footprint_samples() - before_final <= 6,
        "physical target windows must share one final reader raster per frame"
    );
    assert!(
        snapshot_area_windows() - before_windows > 16,
        "the public small-cap route must stream more windows than a shader binding array"
    );
    assert_eq!(actual, expected, "multipart R4 samples={samples}");
    iced_texture_cache::testing::force_surface_tiles(None);
    iced_texture_cache::testing::simulate_max_texture_size(None);
}

fn assert_ordinary_ancestor_mip(
    harness: &Harness,
    frame: &[u8],
    sampled: &[iced_texture_cache::testing::LoggedComposite],
    reader: bool,
    css: bool,
) {
    let quarter = [0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0];
    let ancestors: Vec<_> = sampled.iter().filter(|c| c.to_device == quarter).collect();
    assert_eq!(ancestors.len(), 1, "one final ordinary ancestor composite");
    let ancestor = ancestors[0];
    let (_, whole, scale) = ancestor
        .owned
        .expect("ordinary ancestor uses a reduced mip");
    assert_eq!(
        scale, 0.25,
        "reader provenance must not taint its ordinary ancestor"
    );
    assert_eq!(whole, ancestor.bounds);
    let (size, raw) =
        iced_texture_cache::testing::texture_bytes(&harness.renderer, ancestor.texture)
            .expect("actual sampled ordinary mip");
    assert_eq!(
        size,
        Size::new((whole.width * scale) as u32, (whole.height * scale) as u32)
    );
    // Independently verify the authored four-texel source bands away
    // from the ancestor. Its first half projection makes two-texel
    // bands; every four-unit mip cell spans one complete period.
    for x in 40..48 {
        let value = if (x / 4) % 2 == 0 { 0 } else { 255 };
        assert_eq!(pixel(frame, 96, x, 40), [value, value, value, 255]);
    }
    // Derive the actual bilinear taps from final device centres and
    // logged source bounds, not from a guessed cache row. Mip cells
    // must be interior to the original source under the inner shear.
    // Equal linear black/white mass encodes to188; either invert just
    // swaps their phase. Native encoded reduction would instead be128.
    // reduce.rs halves by2x2 area means: two levels consume exactly
    // the nominal4x4 parent cells, no extra reduction halo. These
    // interior probes also leave at least4 original-source units for
    // the first reader's bilinear/edge support. The earlier cell(2,9)
    // touched sourcey64 and could not establish opaque alpha.
    for (device_x, device_y) in [(3, 7), (4, 7), (3, 8), (4, 8)] {
        let local = [
            (device_x as f32 + 0.5) / 0.25,
            (device_y as f32 + 0.5) / 0.25,
        ];
        let tap = [
            (local[0] - whole.x) * scale - 0.5,
            (local[1] - whole.y) * scale - 0.5,
        ];
        let base = tap.map(|value| value.floor() as i32);
        let fraction = [tap[0] - base[0] as f32, tap[1] - base[1] as f32];
        for y in base[1]..=base[1] + 1 {
            for x in base[0]..=base[0] + 1 {
                let weight_x = if x == base[0] {
                    1.0 - fraction[0]
                } else {
                    fraction[0]
                };
                let weight_y = if y == base[1] {
                    1.0 - fraction[1]
                } else {
                    fraction[1]
                };
                if weight_x * weight_y == 0.0 {
                    continue;
                }
                let low = [whole.x + x as f32 / scale, whole.y + y as f32 / scale];
                for (dx, dy) in [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)] {
                    let source = [
                        2.0 * (low[0] + dx),
                        2.0 * (low[1] + dy) - 2.0 * (low[0] + dx),
                    ];
                    assert!(
                        source.into_iter().all(|v| (4.0..=60.0).contains(&v)),
                        "derived ordinary mip support must have an opaque interior margin"
                    );
                }
                assert_eq!(
                    pixel(&raw, size.width, x as u32, y as u32),
                    [188, 188, 188, 255],
                    "actual ordinary mip operand reader={reader} inner_css={css} cell=({x},{y})"
                );
            }
        }
        assert_eq!(pixel(frame, 96, device_x, device_y), [188, 188, 188, 255]);
    }
}

/// A reader's first projection consumes its native sampling provenance.
/// Its ordinary ancestor still reduces in linear light (Q-R6). Four-unit
/// source bands become two-unit bands inside the ancestor; its quarter
/// projection averages a black and white pair to188. Leaking native
/// provenance into that second projection instead averages encoded bytes
/// to128. A non-reader picture supplies the independent ordinary control.
#[test]
#[ignore = "needs a GPU adapter"]
fn a_reader_projection_does_not_reclassify_an_ordinary_ancestor() {
    let _restore = RestoreD4::new();
    let window = Size::new(96.0, 64.0);
    let render = |reader: bool, css: bool| {
        let source = TextureCache::new();
        let ancestor_cache = TextureCache::new();
        let stripes = || {
            row((0..16).map(|index| {
                shape()
                    .width(4.0)
                    .height(64.0)
                    .fill(if index % 2 == 0 {
                        Color::BLACK
                    } else {
                        Color::WHITE
                    })
                    .into()
            }))
        };
        let scene = || {
            let content: El<'_> = if reader {
                frosted(source.clone())
                    .mapping(Mapping::at_origin())
                    .filter(FilterList::new([Filter::Brightness(1.0)]))
                    .width(64.0)
                    .height(64.0)
                    .into()
            } else {
                stripes().into()
            };
            let mut inner = layer(content);
            if css {
                inner = inner.filter(FilterList::new([Filter::Invert(1.0)]));
            }
            let inner = inner
                .filter_quality(iced_texture_cache::FilterQuality::Bilinear)
                .transform(TransformList::new().matrix_3d(Matrix3d::new([
                    0.5, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ])))
                .transform_origin(TransformOrigin::TOP_LEFT);
            let ancestor = Layer::with_cache(ancestor_cache.clone(), inner)
                .filter(FilterList::new([Filter::Invert(1.0)]))
                .filter_quality(iced_texture_cache::FilterQuality::Bilinear)
                .scale(0.25)
                .transform_origin(TransformOrigin::TOP_LEFT);
            stack![Layer::with_cache(source.clone(), stripes()), ancestor]
        };
        let before = final_reader_footprint_samples();
        let mut harness = Harness::new(window);
        let mut frame = Vec::new();
        for index in 0..6 {
            if index == 5 {
                iced_texture_cache::testing::log_composites(true);
            }
            frame = harness.frame(scene());
        }
        let sampled = iced_texture_cache::testing::take_composites();
        iced_texture_cache::testing::log_composites(false);
        let count = final_reader_footprint_samples() - before;
        assert_eq!(
            count > 0,
            reader,
            "reader={reader} css={css} final samples={count}"
        );
        assert_ordinary_ancestor_mip(&harness, &frame, &sampled, reader, css);
        std::array::from_fn::<_, 4, _>(|x| pixel(&frame, 96, 2 + x as u32, 8))
    };
    for css in [false, true] {
        let ordinary = render(false, css);
        assert_eq!(ordinary, [[188, 188, 188, 255]; 4], "ordinary css={css}");
        assert_eq!(render(true, css), ordinary, "reader css={css}");
    }
}

/// Localizes the cold-frame R4 partition regression to the unchanged source
/// recording/composite before adding either of its named consumers.
#[test]
#[ignore = "needs a GPU adapter"]
fn cap16_source_only_first_frame_matches_whole() {
    let _restore = RestoreD4::new();
    let render = |bounded: bool| {
        iced_texture_cache::testing::force_surface_tiles(bounded.then_some(8));
        iced_texture_cache::testing::simulate_max_texture_size(bounded.then_some(16));
        let source = TextureCache::new();
        let stripes = row((0..64).map(|index| {
            shape()
                .width(1.0)
                .height(64.0)
                .fill(if index % 2 == 0 {
                    Color::BLACK
                } else {
                    Color::WHITE
                })
                .into()
        }));
        Harness::new(Size::new(96., 64.)).frame(Layer::with_cache(source, stripes))
    };
    let whole = render(false);
    let bounded = render(true);
    assert_eq!(whole.len(), 96 * 64 * 4);
    assert_eq!(bounded.len(), whole.len());
    for (name, rgba) in [("Whole", &whole), ("forced16", &bounded)] {
        for (index, actual) in rgba.as_chunks::<4>().0.iter().enumerate() {
            let x = index % 96;
            let value = if x < 64 && x % 2 == 0 { 0 } else { 255 };
            assert_eq!(
                *actual,
                [value, value, value, 255],
                "source-only {name}, first-frame pixel ({x}, {})",
                index / 96
            );
        }
    }
    assert_eq!(
        bounded, whole,
        "source-only cold frame is partition invariant"
    );
}

/// An authored reader declaration whose source has never been published
/// cannot turn ordinary high-frequency content into a native reader image.
fn assert_unpublished_reader_operands(
    renderer: &Renderer,
    composites: &[iced_texture_cache::testing::LoggedComposite],
    reader: bool,
    nested: bool,
) {
    let quarter = [0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0];
    let final_reads: Vec<_> = composites
        .iter()
        .filter(|composite| composite.to_device == quarter)
        .collect();
    assert!(!final_reads.is_empty(), "ordinary final quarter reads");
    let mut opaque_reads = 0;
    for final_read in final_reads {
        let (size, raw) = iced_texture_cache::testing::texture_bytes(renderer, final_read.texture)
            .expect("actual ordinary mip operand");
        // A nested Cached scope can also emit its empty own
        // plane. Verify every stored byte is transparent before
        // treating that ordinary Over operand as the identity.
        if raw.as_chunks::<4>().0.iter().all(|pixel| *pixel == [0; 4]) {
            assert!(
                nested,
                "only the nested scope has an empty own plane: {final_read:?}"
            );
            continue;
        }
        opaque_reads += 1;
        let (_, whole, scale) = final_read.owned.expect("ordinary reduced mip");
        assert_eq!(scale, 0.25, "{final_read:?}");
        for y in 3..13 {
            for x in 3..13 {
                let local = [(x as f32 + 0.5) / 0.25, (y as f32 + 0.5) / 0.25];
                let tap = [
                    (local[0] - whole.x) * scale - 0.5,
                    (local[1] - whole.y) * scale - 0.5,
                ];
                let base = tap.map(|value| value.floor() as i32);
                let fraction = [tap[0] - base[0] as f32, tap[1] - base[1] as f32];
                for row in base[1]..=base[1] + 1 {
                    for column in base[0]..=base[0] + 1 {
                        let wx = if column == base[0] {
                            1.0 - fraction[0]
                        } else {
                            fraction[0]
                        };
                        let wy = if row == base[1] {
                            1.0 - fraction[1]
                        } else {
                            fraction[1]
                        };
                        if wx * wy == 0.0 {
                            continue;
                        }
                        let low = [
                            whole.x + column as f32 / scale,
                            whole.y + row as f32 / scale,
                        ];
                        assert!(
                            low.into_iter()
                                .all(|edge| edge >= 0.0 && edge + 4.0 <= 64.0),
                            "every contributing4×4 mip cell is inside the opaque authored stripes"
                        );
                        assert_eq!(
                            pixel(&raw, size.width, column as u32, row as u32),
                            [188, 188, 188, 255],
                            "equal linear black/white mass in actual mip, reader={reader}, nested={nested}"
                        );
                    }
                }
            }
        }
    }
    assert_eq!(
        opaque_reads, 1,
        "one opaque stripe operand after validating empty scope planes"
    );
}

/// The nearest cached scope and an ordinary cached ancestor both retain
/// their normal linear-light minification, even when storage is tiled.
#[test]
#[ignore = "needs a GPU adapter"]
fn unpublished_reader_keeps_ordinary_minification_in_tiled_scopes() {
    let _restore = RestoreD4::new();
    iced_texture_cache::testing::simulate_max_texture_size(None);
    for nested in [false, true] {
        let render = |reader: bool, tiled: bool| {
            iced_texture_cache::testing::force_tiles(tiled);
            iced_texture_cache::testing::force_surface_tiles(tiled.then_some(8));
            let missing = TextureCache::new();
            let outer = TextureCache::new();
            let inner = TextureCache::new();
            let scene = || {
                let stripes = row((0..64).map(|index| {
                    shape()
                        .width(1.0)
                        .height(64.0)
                        .fill(if index % 2 == 0 {
                            Color::BLACK
                        } else {
                            Color::WHITE
                        })
                        .into()
                }));
                let overlay: El<'_> = if reader {
                    frosted(missing.clone())
                        .filter(FilterList::new([Filter::Brightness(1.0)]))
                        .width(64.0)
                        .height(64.0)
                        .into()
                } else {
                    shape()
                        .width(64.0)
                        .height(64.0)
                        .fill(Color::TRANSPARENT)
                        .into()
                };
                let content: El<'_> = stack![stripes, overlay].into();
                let content: El<'_> = if nested {
                    Layer::with_cache(inner.clone(), content)
                        .filter_quality(iced_texture_cache::FilterQuality::Bilinear)
                        .into()
                } else {
                    content
                };
                Layer::with_cache(outer.clone(), content)
                    .filter_quality(iced_texture_cache::FilterQuality::Bilinear)
                    .scale(0.25)
                    .transform_origin(TransformOrigin::TOP_LEFT)
            };
            let before = iced_texture_cache::testing::final_reader_footprint_samples();
            // Layout happens before the quarter projection. A32×24 window
            // constrained the authored64×64 cache and put the old probes
            // across its right/bottom reconstruction edges.
            let mut harness = Harness::new(Size::new(96.0, 64.0));
            let frames: Vec<_> = (0..3)
                .map(|frame| {
                    if !tiled && frame == 2 {
                        iced_texture_cache::testing::log_composites(true);
                    }
                    harness.frame(scene())
                })
                .collect();
            let composites = iced_texture_cache::testing::take_composites();
            iced_texture_cache::testing::log_composites(false);
            assert_eq!(
                iced_texture_cache::testing::final_reader_footprint_samples(),
                before,
                "an unpublished source produces no native reader: reader={reader}, nested={nested}, tiled={tiled}"
            );
            if !tiled {
                assert_unpublished_reader_operands(&harness.renderer, &composites, reader, nested);
            }
            for (frame, pixels) in frames.iter().enumerate() {
                for y in 3..13 {
                    for x in 3..13 {
                        assert_eq!(
                            pixel(pixels, 96, x, y),
                            [188, 188, 188, 255],
                            "ordinary linear-light mean at ({x},{y}), frame={frame}, reader={reader}, nested={nested}, tiled={tiled}"
                        );
                    }
                }
            }
            frames
        };
        let ordinary = render(false, false);
        for (reader, tiled) in [(true, false), (false, true), (true, true)] {
            let actual = render(reader, tiled);
            for (frame, (want, got)) in ordinary.iter().zip(&actual).enumerate() {
                assert_eq!(
                    got, want,
                    "unpublished reader versus ordinary Whole, frame={frame}, reader={reader}, tiled={tiled}, nested={nested}"
                );
            }
        }
    }
}

fn named_gpu_work() -> (u64, u64, u64) {
    (
        iced_texture_cache::testing::named_gpu_backdrop_builds(),
        iced_texture_cache::testing::named_gpu_filter_runs(),
        iced_texture_cache::testing::named_gpu_filter_stores(),
    )
}

/// Issue #2 on WGPU: distant drop shadow on a backdrop-filtered pane keeps
/// disconnected regions separate, respects viewport demand, avoids empty-gap
/// GPU passes/intermediates, and renders Scenarios A, B, and C cleanly.
#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_distant_drop_shadow_respects_demand_and_avoids_empty_gap() {
    use iced::Vector;
    use iced_animate::filter::DropShadow;
    use iced_animate::values::Length;

    struct RestoreLimit(Option<u32>);
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            iced_texture_cache::testing::simulate_max_texture_size(self.0);
        }
    }
    let previous = iced_texture_cache::testing::simulated_max_texture_size();
    let _restore = RestoreLimit(previous);

    let green = Color::from_rgb8(0, 255, 0);
    let blue = Color::from_rgb8(0, 0, 255);

    // Scenario A: 8×8 pane in 32×32 viewport with (192, 192) shadow & 64-px cap.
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
    let expected_a = Harness::new(Size::new(32.0, 32.0)).frame(scene_a());

    iced_texture_cache::testing::simulate_max_texture_size(Some(64));
    let before_a = iced_texture_cache::testing::planned_group_filter_parts();
    let actual_a = Harness::new(Size::new(32.0, 32.0)).frame(scene_a());
    let planned_a = iced_texture_cache::testing::planned_group_filter_parts() - before_a;
    assert_eq!(planned_a, 1, "GPU scenario A must plan 1 tile");
    assert_eq!(actual_a, expected_a, "GPU scenario A pixels");

    // Scenario B: 220×220 viewport where both pane and distant shadow are visible.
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
    let expected_b = Harness::new(Size::new(220.0, 220.0)).frame(scene_b());

    iced_texture_cache::testing::simulate_max_texture_size(Some(64));
    let before_b = iced_texture_cache::testing::planned_group_filter_parts();
    let actual_b = Harness::new(Size::new(220.0, 220.0)).frame(scene_b());
    let planned_b = iced_texture_cache::testing::planned_group_filter_parts() - before_b;
    assert_eq!(planned_b, 2, "GPU scenario B must plan 2 tiles");
    assert_eq!(actual_b, expected_b, "GPU scenario B pixels");
    assert_eq!(pixel(&actual_b, 220, 100, 100), [0, 0, 255, 255]);
    assert!(
        pixel(&actual_b, 220, 196, 196)[1] > 100,
        "GPU scenario B must render the distant green shadow at (196, 196), got {:?}",
        pixel(&actual_b, 220, 196, 196)
    );

    // Scenario C: extreme diagonal offset (16_384, 16_384) on 32×32 pane.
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
    let actual_c = Harness::new(Size::new(64.0, 64.0)).frame(scene_c());
    let planned_c = iced_texture_cache::testing::planned_group_filter_parts() - before_c;
    assert_eq!(planned_c, 1, "GPU scenario C must plan 1 tile");
    assert_eq!(pixel(&actual_c, 64, 48, 48), [0, 0, 255, 255]);
    assert_ne!(pixel(&actual_c, 64, 16, 16), [0, 0, 255, 255]);
}
