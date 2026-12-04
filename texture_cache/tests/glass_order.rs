//! D84: a reader's backdrop over a source placed off the device lattice, read
//! as glass and in the pane's grid, against an independent `f64` model of
//! D44's canonical order.
//!
//! The source: two opaque halves, `A` | `B`, 20 × 32 logical px each, laid
//! out at `(32, 20)` in a window at scale 1.25 (device 40, 25) and moved
//! 0.4 px across by a transform, so its texels lie half a device pixel off
//! the device's (x 40.5). The reader, `invert(1)` over
//! `Backdrop::of(source)` (`Surrounding`), lies over it.
//!
//! Since D56 glass takes the canonical order itself: the unrouted run is
//! glass, green on every backend (it was red on wgpu, 109 steps, D84).
//!
//! The canonical order (D44 points 1–4, D56): sample the source into the
//! reader's device lattice with the reader's kernel, store 8 bits once, then
//! filter there. With a bilinear reader every device column samples the
//! source half-way between two texel centres (the phase is ½), so the one
//! column that straddles the halves' edge holds `A` and `B` averaged in the
//! backend's space (wgpu: linear light, D62), stored, then inverted
//! (`invert(1)` is `255 − P` on the filter's working values, which for an
//! opaque texel are its stored bytes on both backends, D64). Every other
//! column reads one colour: `255 − A` or `255 − B` exactly.
//!
//! Glass filtered first and resampled after: on wgpu that averages the
//! INVERTED texels in linear light, which `invert` (affine in encoded
//! values) does not commute with: 109 steps off at a 240 | 0 red step
//! (D84). On tiny-skia both work on encoded values, so the orders agree.
//!
//! Each path must hold that model, byte for byte (either byte around an
//! exact value at the one stored resample), and the two paths must agree.
#![cfg(feature = "tiny-skia")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]

mod space;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::widget::space as gap;
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::{Backdrop, BackdropEdge};
use iced_texture_cache::testing::{force_grid_reads, headless_tiny_skia, unrouted_glass};
use iced_texture_cache::{
    FilterQuality, FrameTarget, Renderer, TextureCache, TextureRenderer as _, cached, container,
    layer, row,
};

use space::{Space, stored};

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// The source's opacity: painted, it changes no stored 8-bit value, so the
/// reader alone decides the picture (`cross_scene.rs`).
const FAINT: f32 = 0.0005;
const WINDOW: (f32, f32) = (120.0, 80.0);
const SCALE: f32 = 1.25;
/// The layout place, on whole device pixels at 1.25 (40, 25): a cached
/// layer's layout origin is snapped to whole device pixels
/// (`PixelSnap::LayoutOnly`, D87), so the half texel comes from a
/// transform, [`PHASE`] (build round GLASS: the layout place 30 used to
/// land at 37.5 and now snaps to whole pixels, which left no straddling
/// column and turned the GPU model red on both paths).
const AT: (f32, f32) = (32.0, 20.0);
/// 0.4 logical px: half a device pixel at 1.25, across only.
const PHASE: f32 = 0.4;
/// One half's size, logical: 25 × 40 texels at 1.25.
const HALF: (f32, f32) = (20.0, 32.0);
/// The device pixels checked: inside the source by more than a pixel (the
/// pane's own edges ramp across one device pixel).
const COLUMNS: std::ops::RangeInclusive<usize> = 42..=88;
const ROWS: std::ops::RangeInclusive<usize> = 28..=62;

/// The colour pairs: a red step of 240 against 0 with green and blue
/// against it (the largest gap the two orders make in linear light), and a
/// mid-grey pair.
const PAIRS: [([u8; 3], [u8; 3]); 3] = [
    ([240, 230, 200], [0, 0, 200]),
    ([240, 230, 200], [200, 0, 0]),
    ([128, 64, 32], [32, 160, 224]),
];

fn rgb([r, g, b]: [u8; 3]) -> Color {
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

fn scene(source: &TextureCache, (a, b): ([u8; 3], [u8; 3]), quality: FilterQuality) -> El<'static> {
    let halves = row![
        shape().width(HALF.0).height(HALF.1).fill(rgb(a)),
        shape().width(HALF.0).height(HALF.1).fill(rgb(b)),
    ];
    let source_layer = cached(source.clone(), halves)
        .opacity(FAINT)
        .transform(iced_texture_cache::transform::TransformList::new().translate(PHASE, 0.0))
        .transform_origin(iced_texture_cache::transform::TransformOrigin::TOP_LEFT)
        .filter_quality(FilterQuality::Bilinear);
    let reader = layer(gap().width(2.0 * HALF.0).height(HALF.1))
        .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
        .backdrop(Backdrop::of(source.clone()).with_edge(BackdropEdge::Surrounding))
        .filter_quality(quality);
    iced::widget::Stack::with_children([at(AT.0, AT.1, source_layer), at(AT.0, AT.1, reader)])
        .into()
}

/// Three frames (the first reads nothing, D19), the last read back.
fn shot(renderer: fn() -> Renderer, pair: ([u8; 3], [u8; 3]), quality: FilterQuality) -> Vec<u8> {
    frames(renderer, pair, quality, 3, false).0
}

/// `count` frames, the source's content re-recorded on each with `change`;
/// the last frame read back, and the wall time of the frames after the
/// third (the snapshot published and read from then on).
fn frames(
    renderer: fn() -> Renderer,
    pair: ([u8; 3], [u8; 3]),
    quality: FilterQuality,
    count: usize,
    change: bool,
) -> (Vec<u8>, Duration) {
    let mut renderer = renderer();
    let source = TextureCache::new();
    let mut cache = Some(user_interface::Cache::default());
    let size = Size::new(WINDOW.0, WINDOW.1);
    let physical = Size::new(
        (WINDOW.0 * SCALE).round() as u32,
        (WINDOW.1 * SCALE).round() as u32,
    );
    let target = FrameTarget::new(physical, SCALE).expect("valid");
    let mut now = Instant::now();
    let mut out = Vec::new();
    let mut started = std::time::Instant::now();
    for frame in 0..count {
        if frame == 3 {
            started = std::time::Instant::now();
        }
        if change {
            source.invalidate();
        }
        now += Duration::from_millis(16);
        renderer.begin_frame(target).expect("not recording");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> = UserInterface::build(
            scene(&source, pair, quality),
            size,
            cache.take().expect("returned"),
            &mut renderer,
        );
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            &mut renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = Some(ui.into_cache());
        out = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("drawn for its target");
    }
    (out, started.elapsed())
}

/// The canonical model's bytes, channel by channel, for a device pixel that
/// reads only `colour` (inverted), or `None` for the straddling read:
/// sampled into the lattice half-way (the source's phase is ½: every
/// bilinear read lies half-way between two texel centres), stored once,
/// then inverted. Each is every value a store may hold (one, or two around
/// an exact half).
fn expected(space: Space, (a, b): ([u8; 3], [u8; 3]), colour: Option<bool>) -> [(u8, u8); 3] {
    std::array::from_fn(|c| {
        let (lo, hi) = match colour {
            Some(true) => (a[c], a[c]),
            Some(false) => (b[c], b[c]),
            None => stored(space.average(&[a[c], b[c]])),
        };
        (255 - hi, 255 - lo)
    })
}

fn holds(pixel: &[u8], want: [(u8, u8); 3]) -> bool {
    pixel[3] == 255 && (0..3).all(|c| (want[c].0..=want[c].1).contains(&pixel[c]))
}

/// Every checked row of `picture` against the model: `A` (inverted) up to
/// one column, `B` (inverted) after it. On wgpu, whose recording keeps the
/// halves' edge on a texel boundary, that column is the straddling read
/// and holds the model's sampled-then-inverted value. On tiny-skia the
/// recording puts the edge inside a texel (two abutting anti-aliased
/// shapes: their shared column is part-covered, not a model of the read),
/// so that column is only required to be the same on both paths
/// (`assert_both_paths_hold_the_model`). The failures, the first few lines
/// and how many.
fn check(picture: &[u8], space: Space, pair: ([u8; 3], [u8; 3]), what: &str) -> Vec<String> {
    let width = (WINDOW.0 * SCALE).round() as usize;
    let (inv_a, inv_b, mixed) = (
        expected(space, pair, Some(true)),
        expected(space, pair, Some(false)),
        expected(space, pair, None),
    );
    let mut failures = Vec::new();
    let mut count = 0;
    for y in ROWS {
        let pixel = |x: usize| &picture[(y * width + x) * 4..][..4];
        let first_b = COLUMNS.clone().find(|&x| holds(pixel(x), inv_b));
        let last_a = COLUMNS.clone().rev().find(|&x| holds(pixel(x), inv_a));
        let (Some(first_b), Some(last_a)) = (first_b, last_a) else {
            count += 1;
            if failures.len() < 4 {
                let first = pixel(*COLUMNS.start());
                let last = pixel(*COLUMNS.end());
                failures.push(format!(
                    "{what}: row {y} has no A or B; endpoints {first:?}, {last:?}"
                ));
            }
            continue;
        };
        let between: Vec<usize> = (last_a + 1..first_b).collect();
        let unexpected = COLUMNS.clone().find(|&x| {
            !(between.contains(&x)
                || (x <= last_a && holds(pixel(x), inv_a))
                || (x >= first_b && holds(pixel(x), inv_b)))
        });
        let straddle = match space {
            Space::Linear => between.len() == 1 && holds(pixel(between[0]), mixed),
            Space::Encoded => between.len() <= 2,
        };
        if unexpected.is_some() || !straddle {
            count += 1;
            if failures.len() < 4 {
                let shown: Vec<_> = between.iter().map(|&x| (x, pixel(x).to_vec())).collect();
                let unexpected = unexpected.map(|x| (x, pixel(x)));
                failures.push(format!(
                    "{what}: row {y}: A to {last_a}, B from {first_b}, between {shown:?}, \
                     unexpected outside the straddle {unexpected:?}; expected straddle {mixed:?}"
                ));
            }
        }
    }
    if count > 0 {
        failures.push(format!("{what}: {count} rows off the model"));
    }
    failures
}

/// The pane read as the crate reads it by default (`unrouted` false: D91's
/// interim routing reads it in its grid wherever glass's order differs) or
/// as glass even there (`unrouted`: `testing::unrouted_glass`, the
/// defective order D56 must fix), and forced into its grid: both against
/// the model, and against each other.
fn assert_both_paths_hold_the_model(
    renderer: fn() -> Renderer,
    quality: FilterQuality,
    unrouted: bool,
) {
    let space = Space::of(&renderer());
    let mut failures = Vec::new();
    for pair in PAIRS {
        unrouted_glass(unrouted);
        let glass = shot(renderer, pair, quality);
        unrouted_glass(false);
        force_grid_reads(true);
        let grid = shot(renderer, pair, quality);
        force_grid_reads(false);
        let width = (WINDOW.0 * SCALE).round() as usize;
        for (name, picture) in [("glass", &glass), ("grid", &grid)] {
            let row: Vec<_> = (60..=70)
                .map(|x| format!("{x}:{:?}", &picture[(45 * width + x) * 4..][..3]))
                .collect();
            println!("D84 {pair:?} {quality:?} {name}, row 45: {}", row.join(" "));
        }
        failures.extend(check(&glass, space, pair, &format!("{pair:?} glass")));
        failures.extend(check(&grid, space, pair, &format!("{pair:?} grid")));
        // Where the model leaves the straddling column open (tiny-skia),
        // the two paths still agree byte for byte.
        let differ = ROWS
            .flat_map(|y| COLUMNS.map(move |x| (y * width + x) * 4))
            .filter(|&i| glass[i..i + 4] != grid[i..i + 4])
            .count();
        if differ > 0 {
            failures.push(format!(
                "{pair:?}: glass and the grid differ at {differ} pixels"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_bilinear_reader_holds_the_canonical_order() {
    assert_both_paths_hold_the_model(headless_tiny_skia, FilterQuality::Bilinear, false);
}

/// D91: glass itself, the interim routing off. Green on tiny-skia (both
/// orders work on encoded values); RED on wgpu until D56's canonical glass
/// (known-issues "D84").
#[test]
fn unrouted_glass_holds_the_canonical_order() {
    assert_both_paths_hold_the_model(headless_tiny_skia, FilterQuality::Bilinear, true);
}

/// The interim routing's cost (D91): frame time of the scene read as
/// routed (in the grid) and as unrouted glass, with the source unchanged
/// and re-recorded every frame. Prints only.
fn measure_routing(renderer: fn() -> Renderer, label: &str) {
    const FRAMES: usize = 63;
    let pair = PAIRS[0];
    for change in [false, true] {
        for unrouted in [false, true, false, true] {
            unrouted_glass(unrouted);
            let (_, time) = frames(renderer, pair, FilterQuality::Bilinear, FRAMES, change);
            unrouted_glass(false);
            println!(
                "D91 {label}: {} source, {}: {:.3} ms per frame ({} frames, screenshot \
                 read back each)",
                if change { "changing" } else { "still" },
                if unrouted {
                    "unrouted glass"
                } else {
                    "routed (grid)"
                },
                time.as_secs_f64() * 1e3 / (FRAMES - 3) as f64,
                FRAMES - 3
            );
        }
    }
}

#[test]
#[ignore = "a measurement"]
fn measure_the_routing() {
    measure_routing(headless_tiny_skia, "cpu");
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(&[], 160, || {
            iced_test::futures::futures::executor::block_on(
                <Renderer as iced::advanced::renderer::Headless>::new(
                    iced::Font::DEFAULT,
                    iced::Pixels(16.0),
                    Some("wgpu"),
                ),
            )
        })
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_a_bilinear_reader_holds_the_canonical_order() {
        assert_both_paths_hold_the_model(headless_wgpu, FilterQuality::Bilinear, false);
    }

    /// RED until D56 (D84: glass filters before it resamples).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_unrouted_glass_holds_the_canonical_order() {
        assert_both_paths_hold_the_model(headless_wgpu, FilterQuality::Bilinear, true);
    }

    #[test]
    #[ignore = "a measurement: needs a GPU adapter"]
    fn gpu_measure_the_routing() {
        measure_routing(headless_wgpu, "gpu");
    }
}
