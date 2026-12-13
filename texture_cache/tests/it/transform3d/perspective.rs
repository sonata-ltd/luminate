//! `Cached::transform` with 3D functions end to end: a card under
//! perspective, perspective-correct sampling, the cut at the eye's plane,
//! the pointer through perspective, and a turn without perspective drawn as
//! the 2D map it is. Rendered headless and read back pixel by pixel.
//!
//! Every assertion runs on the software backend. The same assertions run on
//! wgpu in the `#[ignore]`d `gpu` module, with a parity check between the
//! two; run them with
//! `cargo test -p iced_texture_cache --test it -- --include-ignored transform3d::perspective::`.
#![cfg(feature = "tiny-skia")]

use luminate_testkit::space as blending;

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::text;
use iced::widget::{button, container, row};
use iced::{Color, Degrees, Event, Point, Rectangle, Size, mouse, window};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::{FilterQuality, Layer, Renderer, TextureCache};

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const FRAME: Duration = Duration::from_millis(16);
const WINDOW: Size = Size::new(100.0, 80.0);

type El<'a> = iced_texture_cache::Element<'a, Message>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Message {
    Pressed,
    OtherPressed,
}

struct Harness {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    size: Size,
}

impl Harness {
    fn new(renderer: Renderer) -> Self {
        Self::sized(renderer, WINDOW)
    }

    fn sized(renderer: Renderer, size: Size) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            size,
        }
    }

    /// One frame with `events` (after the frame's redraw) at `cursor`;
    /// returns the screenshot at scale 1 and the messages published.
    fn run<'a>(
        &mut self,
        root: impl Into<El<'a>>,
        cursor: mouse::Cursor,
        events: &[Event],
    ) -> (Vec<u8>, Vec<Message>) {
        self.now += FRAME;
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, Message, iced::Theme, Renderer> =
            UserInterface::build(root, self.size, cache, &mut self.renderer);
        let mut messages = Vec::new();
        let mut all = vec![Event::Window(window::Event::RedrawRequested(self.now))];
        all.extend_from_slice(events);
        let _ = ui.update(
            &all,
            cursor,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut messages,
        );
        self.renderer.reset(Rectangle::with_size(self.size));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            cursor,
        );
        self.cache = Some(ui.into_cache());

        let physical = Size::new(self.size.width as u32, self.size.height as u32);
        (
            self.renderer.screenshot(physical, 1.0, Color::WHITE),
            messages,
        )
    }

    fn frame<'a>(&mut self, root: impl Into<El<'a>>) -> Vec<u8> {
        self.run(root, mouse::Cursor::Unavailable, &[]).0
    }

    /// Draws `root` until it has settled, then presses and releases the
    /// left button at `at`; returns what was published.
    fn click<'a>(&mut self, root: impl Fn() -> El<'a>, at: Point) -> Vec<Message> {
        let cursor = mouse::Cursor::Available(at);
        for _ in 0..3 {
            let _ = self.run(
                root(),
                cursor,
                &[Event::Mouse(mouse::Event::CursorMoved { position: at })],
            );
        }
        let (_, mut published) = self.run(
            root(),
            cursor,
            &[Event::Mouse(mouse::Event::ButtonPressed(
                mouse::Button::Left,
            ))],
        );
        let (_, released) = self.run(
            root(),
            cursor,
            &[Event::Mouse(mouse::Event::ButtonReleased(
                mouse::Button::Left,
            ))],
        );
        published.extend(released);
        published
    }
}

fn pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
    let start = ((y * WINDOW.width as u32 + x) * 4) as usize;
    [
        rgba[start],
        rgba[start + 1],
        rgba[start + 2],
        rgba[start + 3],
    ]
}

fn is_red(px: [u8; 4]) -> bool {
    px[0] >= 240 && px[1] <= 15 && px[2] <= 15
}

fn is_blue(px: [u8; 4]) -> bool {
    px[2] >= 240 && px[0] <= 15 && px[1] <= 15
}

fn is_white(px: [u8; 4]) -> bool {
    px[0] >= 250 && px[1] >= 250 && px[2] >= 250
}

/// `content` placed with its top-left corner at (20, 20).
fn at_20<'a>(content: impl Into<El<'a>>) -> El<'a> {
    container(content).padding(20).into()
}

fn bar(width: f32, height: f32, colour: Color) -> El<'static> {
    shape().width(width).height(height).fill(colour).into()
}

/// A context is geometry, not an extra quantising surface.
/// The identity outer layer has the same own recording in both cases;
/// switching its transform style must introduce no subtree store.
#[test]
fn identity_context_preserves_flat_subtree_bytes_and_stores() {
    assert_identity_context_preserves_flat_subtree_bytes_and_stores(headless_tiny_skia);
}

/// An identity context under an extreme `perspective(4.0)` against the flat
/// subtree: a handful of edge pixels where the plane is nearly cut differ,
/// because flat `Resample` ramps its edge in local affine space and the 3D
/// context in projective device space.
const NEAR_CUT: luminate_testkit::Tolerance = luminate_testkit::Tolerance {
    levels: 24,
    outliers: 8,
    reason: "near-cut edges under perspective(4.0): affine against projective edge ramps",
};

#[derive(Clone, Copy, Debug, Default)]
struct IdentityContextCase {
    grouped: bool,
    nested: bool,
    filtered: bool,
    turn: bool,
    rounded_clip: bool,
    near: bool,
}

fn identity_context_tree(
    caches: &[TextureCache; 5],
    preserves: bool,
    case: IdentityContextCase,
) -> El<'static> {
    use iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::transform::TransformOrigin;
    use iced_texture_cache::transform::scene::TransformStyle;
    let IdentityContextCase {
        grouped,
        nested,
        filtered,
        turn,
        rounded_clip,
        near,
    } = case;
    let leaf = |index: usize, color: Color, x: f32| {
        Layer::with_cache(caches[index].clone(), bar(17.5, 13.25, color))
            .transform(
                TransformList::new()
                    .translate(x, 0.375)
                    .rotate(Degrees(7.0))
                    .translate_z(if index == 2 { 9.0 } else { -3.0 }),
            )
            .transform_origin(TransformOrigin::TOP_LEFT)
    };
    let children: El<'static> = iced_texture_cache::stack![
        leaf(2, Color::from_rgba8(107, 53, 191, 0.37), 0.25),
        leaf(3, Color::from_rgba8(19, 211, 73, 0.61), 4.625),
    ]
    .into();
    let children = if nested {
        Layer::with_cache(caches[4].clone(), children)
            .transform_style(TransformStyle::Preserve3d)
            .into()
    } else {
        children
    };
    let flat = Layer::with_cache(caches[1].clone(), children)
        .opacity(if grouped { 0.625 } else { 1.0 })
        .border_radius(if rounded_clip { 3.25 } else { 0.0 })
        .filter(if filtered {
            FilterList::new([Filter::Brightness(0.75)])
        } else {
            FilterList::none()
        })
        .transform(if near {
            TransformList::new()
                .translate(3.375, 2.625)
                .perspective(4.0)
                .rotate_y(Degrees(70.0))
        } else {
            TransformList::new()
                .translate(3.375, 2.625)
                .rotate_y(Degrees(if turn { 27.0 } else { 0.0 }))
        });
    let flat: El<'static> = if rounded_clip {
        container(flat).width(13.25).height(11.5).clip(true).into()
    } else {
        flat.into()
    };
    Layer::with_cache(caches[0].clone(), flat)
        .transform_style(if preserves {
            TransformStyle::Preserve3d
        } else {
            TransformStyle::Flat
        })
        .into()
}

fn assert_identity_context_preserves_flat_subtree_bytes_and_stores(make: impl Fn() -> Renderer) {
    let stores = || {
        [
            iced_texture_cache::testing::group_surface_records(),
            iced_texture_cache::testing::filter_runs(),
            iced_texture_cache::testing::surface_tile_records(),
        ]
    };
    let draw = |preserves: bool, case: IdentityContextCase| {
        let before = stores();
        let mut h = Harness::new(make());
        let caches: [TextureCache; 5] = std::array::from_fn(|_| TextureCache::new());
        let tree = || identity_context_tree(&caches, preserves, case);
        let _ = h.frame(tree());
        let shot = h.frame(tree());
        let after = stores();
        (
            shot,
            std::array::from_fn::<_, 3, _>(|i| after[i] - before[i]),
        )
    };
    for case in [
        IdentityContextCase::default(),
        IdentityContextCase {
            grouped: true,
            ..IdentityContextCase::default()
        },
        IdentityContextCase {
            nested: true,
            ..IdentityContextCase::default()
        },
        IdentityContextCase {
            filtered: true,
            ..IdentityContextCase::default()
        },
        IdentityContextCase {
            turn: true,
            ..IdentityContextCase::default()
        },
        IdentityContextCase {
            nested: true,
            turn: true,
            ..IdentityContextCase::default()
        },
        IdentityContextCase {
            grouped: true,
            nested: true,
            rounded_clip: true,
            ..IdentityContextCase::default()
        },
        IdentityContextCase {
            near: true,
            ..IdentityContextCase::default()
        },
    ] {
        let bare = draw(false, case);
        let wrapped = draw(true, case);
        assert_eq!(bare.1, wrapped.1, "{case:?}: context added a store");
        let max_diff = bare
            .0
            .iter()
            .zip(&wrapped.0)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        let far_pixels = bare
            .0
            .as_chunks::<4>()
            .0
            .iter()
            .zip(wrapped.0.as_chunks::<4>().0.iter())
            .filter(|(a, b)| !luminate_testkit::tolerance::GPU_VS_REFERENCE.holds_px(*a, *b))
            .count();
        if case.near {
            // Extreme `perspective(4.0)` differs slightly along a handful of
            // near-cut edge pixels between flat `Resample`'s local affine edge
            // ramp and 3D `context`'s projective device-space edge distance.
            assert!(
                far_pixels <= NEAR_CUT.outliers && max_diff <= NEAR_CUT.levels,
                "{case:?}: near-cut context diverged ({far_pixels} pixels > 2 LSB, max {max_diff}; {})",
                NEAR_CUT.reason
            );
        } else {
            // The same plane through two shaders on one backend: the GPU's
            // rounding.
            assert!(
                max_diff <= luminate_testkit::tolerance::GPU_VS_REFERENCE.levels,
                "{case:?}: context diverged by {max_diff} LSB ({far_pixels} pixels > 2 LSB; {})",
                luminate_testkit::tolerance::GPU_VS_REFERENCE.reason
            );
        }
    }
}

#[test]
fn live_warp_keeps_one_run_and_the_same_context_stores() {
    assert_live_warp_keeps_one_run_and_the_same_context_stores(headless_tiny_skia);
}

#[test]
fn ordinary_warp_frame_is_independent_of_distant_overflow() {
    assert_ordinary_warp_frame_is_independent_of_distant_overflow(headless_tiny_skia);
}

fn assert_ordinary_warp_frame_is_independent_of_distant_overflow(make: impl Fn() -> Renderer) {
    use iced_texture_cache::transform::scene::TransformStyle;
    use iced_texture_cache::{Corner, GenieShape, stack};

    let mut reference = None;
    for preserves in [false, true] {
        for distance in [60.0, 160.0] {
            let caches: [TextureCache; 3] = std::array::from_fn(|_| TextureCache::new());
            let tree = || -> El<'static> {
                // The border box and visible source stay 24x16. Only a
                // transparent member changes P's distant storage extent.
                let own = iced::widget::mouse_area(bar(24.0, 16.0, RED)).on_press(Message::Pressed);
                let remote =
                    Layer::with_cache(caches[2].clone(), bar(2.0, 2.0, Color::TRANSPARENT))
                        .transform(TransformList::new().translate(distance, distance));
                let warped = Layer::with_cache(caches[1].clone(), stack![own, remote])
                    .genie(
                        0.5,
                        GenieShape {
                            anchor: Corner::BottomRight,
                            target_width: 1.0,
                            stretch_power: 0.0,
                            ..GenieShape::default()
                        },
                    )
                    .transform(TransformList::new().translate(20.0, 20.0));
                Layer::with_cache(
                    caches[0].clone(),
                    container(warped).width(24.0).height(16.0),
                )
                .transform_style(if preserves {
                    TransformStyle::Preserve3d
                } else {
                    TransformStyle::Flat
                })
                .into()
            };
            let mut harness = Harness::new(make());
            let _ = harness.frame(tree());
            let shot = harness.frame(tree());
            assert_eq!(
                pixel(&shot, 38, 32),
                [255, 0, 0, 255],
                "authored bottom-right anchor moved: context={preserves} overflow={distance}"
            );
            assert_eq!(pixel(&shot, 21, 21), [255; 4]);
            assert_eq!(
                harness.click(tree, Point::new(38.5, 32.5)),
                vec![Message::Pressed]
            );
            assert_eq!(harness.click(tree, Point::new(21.5, 21.5)), []);
            if let Some(expected) = &reference {
                assert_eq!(
                    &shot, expected,
                    "overflow/context changed the authored warp frame"
                );
            } else {
                reference = Some(shot);
            }
        }
    }
}

#[test]
fn grouped_backdrop_live_warp_matches_its_affine_fallback() {
    assert_grouped_backdrop_live_warp_matches_its_affine_fallback();
}

fn live_warp_tree(
    caches: &[TextureCache; 5],
    (members, filtered, preserves): (bool, bool, bool),
    (progress, child_x, child_red): (f32, f32, u8),
) -> El<'static> {
    use iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::transform::scene::TransformStyle;
    use iced_texture_cache::{GenieShape, stack};
    let own = bar(23.75, 19.25, Color::from_rgba8(171, 33, 89, 0.43));
    let own: El<'static> = if members {
        stack![
            own,
            Layer::with_cache(
                caches[3].clone(),
                bar(17.5, 13.25, Color::from_rgba8(child_red, 187, 67, 0.61))
            )
            .transform(TransformList::new().translate(child_x, 5.125))
            // Fine-motion invalidation requires a genuinely
            // fractional effective transform on every adapter.
            .filter_quality(FilterQuality::Bilinear)
        ]
        .into()
    } else {
        own
    };
    let warped = Layer::with_cache(caches[2].clone(), own)
        .genie(progress, GenieShape::default())
        .opacity(0.625)
        .border_radius(2.5)
        .filter(if filtered {
            FilterList::new([Filter::Brightness(0.75)])
        } else {
            FilterList::none()
        })
        .transform(TransformList::new().translate(4.25, 3.375));
    Layer::with_cache(
        caches[0].clone(),
        stack![
            Layer::with_cache(
                caches[1].clone(),
                bar(39.25, 31.5, Color::from_rgba8(13, 47, 201, 0.19))
            ),
            warped,
            Layer::with_cache(
                caches[4].clone(),
                bar(35.5, 29.75, Color::from_rgba8(219, 101, 29, 0.07))
            )
            .transform(TransformList::new().translate(0.375, 0.625)),
        ],
    )
    .transform_style(if preserves {
        TransformStyle::Preserve3d
    } else {
        TransformStyle::Flat
    })
    .into()
}

fn assert_live_warp_keeps_one_run_and_the_same_context_stores(make: impl Fn() -> Renderer) {
    for (members, filtered) in [(false, false), (true, false), (true, true)] {
        let draw = |preserves| {
            let caches: [TextureCache; 5] = std::array::from_fn(|_| TextureCache::new());
            let mut harness = Harness::new(make());
            let tree = |progress, child_x, child_red| {
                live_warp_tree(
                    &caches,
                    (members, filtered, preserves),
                    (progress, child_x, child_red),
                )
            };
            let before = live_warp_store_counts();
            let _ = harness.frame(tree(0.63, 9.5, 23));
            let first = harness.frame(tree(0.63, 9.5, 23));
            let recorded = caches.each_ref().map(TextureCache::record_count);
            let warmed = live_warp_store_counts();
            let moved = harness.frame(tree(0.57, 9.5, 23));
            let after = live_warp_store_counts();
            assert_eq!(
                recorded,
                caches.each_ref().map(TextureCache::record_count),
                "members={members} filtered={filtered} context={preserves}: warp rerecorded content"
            );
            if members {
                let _placed = harness.frame(tree(0.57, 9.75, 23));
                let placement_stores = live_warp_store_counts();
                assert_eq!(
                    placement_stores[0] - after[0],
                    1,
                    "members={members} filtered={filtered} context={preserves}: child placement must rebuild P once"
                );
                // A quarter-pixel source movement must invalidate P, but
                // the narrow warped footprint need not sample its changed
                // edge on every adapter. Keep that fine-motion store check
                // and use a larger movement for the visible-change control.
                let placed = harness.frame(tree(0.57, 3.5, 23));
                let visible_placement_stores = live_warp_store_counts();
                assert_eq!(visible_placement_stores[0] - placement_stores[0], 1);
                assert!(
                    placed != moved,
                    "the larger child movement must change pixels"
                );
                caches[3].invalidate();
                let repainted = harness.frame(tree(0.57, 3.5, 201));
                let content_stores = live_warp_store_counts();
                assert_eq!(
                    content_stores[0] - visible_placement_stores[0],
                    1,
                    "child content must rebuild P once"
                );
                assert_ne!(repainted, placed, "child content must change pixels");
                let idle = harness.frame(tree(0.57, 3.5, 201));
                assert_eq!(
                    live_warp_store_counts(),
                    content_stores,
                    "unchanged P and G must remain retained"
                );
                assert_eq!(idle, repainted);
            }
            (
                [first, moved],
                std::array::from_fn::<_, 3, _>(|i| after[i] - before[i]),
                std::array::from_fn::<_, 3, _>(|i| after[i] - warmed[i]),
            )
        };
        let bare = draw(false);
        let wrapped = draw(true);
        let max_diffs: Vec<u8> = bare
            .0
            .iter()
            .zip(&wrapped.0)
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| x.abs_diff(*y))
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        assert_eq!(
            bare.1, wrapped.1,
            "a context changed the live warp's defined stores"
        );
        assert_eq!(
            bare.2, [0; 3],
            "composite-tier warp rerecorded a semantic store"
        );
        assert_eq!(
            wrapped.2, [0; 3],
            "context warp rerecorded a semantic store"
        );
        assert!(
            bare.0[0] != bare.0[1],
            "the warp progress control must change pixels"
        );
        // Two shaders (the context's and the composite's) resample the warp:
        // within 8 levels, the bound for filtered pixels drawn two ways.
        assert!(
            max_diffs
                .iter()
                .all(|&d| d <= luminate_testkit::tolerance::CROSS_BACKEND.levels),
            "a context diverged from bare live warp by {max_diffs:?} LSB ({})",
            luminate_testkit::tolerance::CROSS_BACKEND.reason
        );
    }
}

/// A real grouped backdrop under a live composite-tier warp keeps the
/// authored Reader separate from post-filter G. The warp is deliberately
/// vertical (`target_width = 1`, no row lag), so the first destination row
/// reads the middle of the source and has unit outer coverage. Its four
/// columns therefore remain an independently calculable Reader-only,
/// overlap, G-only spill, and neither sequence. The following row reaches
/// the Reader's rounded bottom-left corner and proves that the Reader mask
/// is not inferred from G alpha.
#[allow(
    clippy::too_many_lines,
    reason = "one fixture: the rounded group, its settled frame and its square, wider and moved controls"
)]
fn assert_grouped_backdrop_live_warp_keeps_reader_and_spill(make: impl Fn() -> Renderer) {
    use iced::Vector;
    use iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::effect::Backdrop;
    use iced_texture_cache::{GenieShape, stack};

    let picture = TextureCache::new();
    let spill_cache = TextureCache::new();
    let tree = |picture: &TextureCache,
                spill_cache: &TextureCache,
                radius: f32,
                spill_x: f32|
     -> El<'static> {
        let own: El<'static> = row![bar(1.0, 8.0, Color::TRANSPARENT), bar(1.0, 8.0, RED),].into();
        let spill: El<'static> = Layer::with_cache(spill_cache.clone(), bar(1.0, 8.0, RED))
            .translate(Vector::new(spill_x, 0.0))
            .into();
        let shape = GenieShape {
            target_width: 1.0,
            stretch_power: 0.0,
            ..GenieShape::default()
        };
        stack![
            bar(4.0, 8.0, BLUE),
            container(
                Layer::with_cache(picture.clone(), stack![own, spill])
                    .opacity(0.5)
                    .border_radius(radius)
                    .filter(FilterList::new([Filter::Opacity(1.0 / 3.0)]))
                    .backdrop_filter(FilterList::new([Filter::Brightness(0.0)]))
                    .backdrop(Backdrop::root())
                    .genie(0.5, shape),
            )
            .width(2.0)
            .height(8.0),
        ]
        .into()
    };

    let stores = || {
        [
            iced_texture_cache::testing::group_surface_records(),
            iced_texture_cache::testing::filter_runs(),
        ]
    };
    let mut harness = Harness::new(make());
    let before = stores();
    let first = harness.frame(tree(&picture, &spill_cache, 1.5, 2.0));
    let after = stores();

    // At y=1 the vertical warp's inverse reads source y ~= 0.599. That is
    // farther than radius 1.5 from both Reader corners, so m=r=1 inside the
    // Reader. The spill member (x=2) lies outside the layer's 2-wide content
    // box: the authored corners round the composited picture, which cuts
    // what overflows that box (C's input mask, as an ordinary rounded
    // composite cuts its overflow; tiny-skia leaves x=2 blue too), so the
    // rounded group leaves x=2 blue. The square control below holds the
    // spill: m=1,r=0 there. F is opaque black; post-filter G is
    // stored as linear-premultiplied red/alpha [156,0,0,85]. Derive the
    // native sRGB target stores independently from IEC 61966-2-1 rather
    // than borrowing the software backend's encoded-space bytes.
    let is_srgb = iced_texture_cache::CACHE_FORMAT.is_srgb();
    let store_colour = |v: f64| {
        let encoded = if is_srgb { blending::encode(v) } else { v };
        (encoded * 255.0).round_ties_even() as u8
    };
    let g_red = if is_srgb {
        blending::decode(156.0 / 255.0)
    } else {
        85.0 / 255.0
    };
    let g_alpha = 85.0 / 255.0;
    // W3C Filter Effects Level 2 §2.1 Step 7: post-filter G (alpha g_alpha,
    // black at x=0 and red at x=1/x=2) composites source-over the opaque blue
    // destination at group opacity 0.5 (effective alpha 0.5 * g_alpha, keep =
    // 1 - 0.5 * g_alpha, zero clear-colour bleed).
    let keep = 1.0 - 0.5 * g_alpha;
    let spill = [store_colour(0.5 * g_red), 0, store_colour(keep), 255];
    let expected = [
        [0, 0, store_colour(keep), 255],
        spill,
        [0, 0, 255, 255],
        [0, 0, 255, 255],
    ];
    let tol = if is_srgb {
        0
    } else {
        // Under `web-colors`, 0.5 * 85/255 = 42.5/255 and 1 - 0.5 * 85/255 =
        // 212.5/255 land on exact half-integers, so GPU UNORM8 conversion may
        // tie-break either way depending on driver rounding.
        luminate_testkit::tolerance::ROUNDING.levels
    };
    let approx =
        |got: [u8; 4], want: [u8; 4]| got.iter().zip(want).all(|(g, w)| g.abs_diff(w) <= tol);
    let row = [
        pixel(&first, 0, 1),
        pixel(&first, 1, 1),
        pixel(&first, 2, 1),
        pixel(&first, 3, 1),
    ];
    assert!(
        row.iter().zip(expected).all(|(&g, w)| approx(g, w)),
        "got {row:?}, expected {expected:?} (tol {tol})",
    );
    assert_eq!(
        after[0] - before[0],
        1,
        "P/C has exactly one intentional group store",
    );

    let settled = harness.frame(tree(&picture, &spill_cache, 1.5, 2.0));
    assert_eq!(settled, first, "a settled live warp is byte-stable");
    assert_eq!(stores(), after, "a settled P and G remain retained");

    // A separate square control differs only by the authored Reader
    // corners. At least one pixel in the warped 4×8 footprint must differ;
    // otherwise the public adapter lost the rounded Reader operand and the
    // exact four-region row above happened to pass only because it lies in
    // the Reader's interior.
    let square_picture = TextureCache::new();
    let square_spill = TextureCache::new();
    let square = Harness::new(make()).frame(tree(&square_picture, &square_spill, 0.0, 2.0));
    assert!(
        (0..8).any(|y| (0..4).any(|x| pixel(&first, x, y) != pixel(&square, x, y))),
        "rounded and square Reader masks produced identical warped bytes",
    );
    assert!(
        approx(pixel(&square, 2, 1), spill),
        "the square group keeps its G-only spill outside the Reader: got {:?}, expected {spill:?} (tol {tol})",
        pixel(&square, 2, 1),
    );

    // Moving only an overflowing member changes P/G allocation and spill,
    // never the authored pane frame. A Reader-only pixel must therefore
    // keep exactly the same warp mask and replacement byte.
    let wider_picture = TextureCache::new();
    let wider_spill = TextureCache::new();
    let wider = Harness::new(make()).frame(tree(&wider_picture, &wider_spill, 1.5, 3.0));
    assert_eq!(
        pixel(&wider, 0, 1),
        pixel(&first, 0, 1),
        "member overflow moved the pane's authored warp frame",
    );
}

fn grouped_backdrop_store_counts() -> [u64; 2] {
    [
        iced_texture_cache::testing::group_surface_records(),
        iced_texture_cache::testing::filter_runs(),
    ]
}

/// `TinySkia`'s documented live-warp fallback is an affine scale about the
/// same anchor at the same progress. A grouped backdrop must apply that
/// fallback only after it has formed pre-warp C = P over F and post-filtered
/// it to G. Comparing the public live-warp path with the identical public
/// group under the explicit affine transform catches both an accidentally
/// warped Reader and a second P/F/G store.
fn assert_grouped_backdrop_live_warp_matches_its_affine_fallback() {
    use iced::Vector;
    use iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::effect::Backdrop;
    use iced_texture_cache::transform::TransformOrigin;
    use iced_texture_cache::{GenieShape, layer, stack};

    let draw = |warped, css_opacity, large| {
        // Keep the original 24×16 acceptance size beside the compact 8×4
        // diagnostic. The member spill grows P/G storage past the authored
        // pane in both; neither allocation is the warp's transform frame.
        let (bar_width, height, spill_x, pane_width, frame_width, radius) = if large {
            (6.0, 16.0, 12.0, 12.0, 24.0, 4.0)
        } else {
            (2.0, 4.0, 4.0, 4.0, 8.0, 1.0)
        };
        let picture = TextureCache::new();
        let own: El<'static> = row![
            bar(bar_width, height, Color::TRANSPARENT),
            bar(bar_width, height, RED),
        ]
        .into();
        let spill: El<'static> = layer(bar(bar_width, height, RED))
            .translate(Vector::new(spill_x, 0.0))
            .into();
        let group = Layer::with_cache(picture, stack![own, spill])
            .opacity(0.5)
            .border_radius(radius)
            .filter(FilterList::new([Filter::Opacity(css_opacity)]))
            .backdrop_filter(FilterList::new([Filter::Brightness(0.0)]))
            .backdrop(Backdrop::root());
        let group: El<'static> = if warped {
            group
                .genie(
                    0.9,
                    GenieShape {
                        target_width: 1.0,
                        stretch_power: 0.0,
                        ..GenieShape::default()
                    },
                )
                .into()
        } else {
            group
                .transform(TransformList::new().scale(0.9, 0.9))
                .transform_origin(TransformOrigin::TOP_LEFT)
                .into()
        };
        let tree: El<'static> = stack![
            bar(frame_width, height, BLUE),
            container(group).width(pane_width).height(height),
        ]
        .into();
        let before = grouped_backdrop_store_counts();
        let shot = Harness::sized(headless_tiny_skia(), Size::new(frame_width, height)).frame(tree);
        let after = grouped_backdrop_store_counts();
        (
            shot,
            std::array::from_fn::<_, 2, _>(|i| after[i] - before[i]),
        )
    };

    for large in [false, true] {
        let without_post = (draw(false, 1.0, large), draw(true, 1.0, large));
        let differing = without_post
            .0
            .0
            .iter()
            .zip(&without_post.1.0)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(8)
            .collect::<Vec<_>>();
        assert!(
            differing.is_empty(),
            "large={large}: the live/fallback divergence begins before post-C filtering: \
             {differing:?}"
        );

        let fallback = draw(false, 1.0 / 3.0, large);
        let live = draw(true, 1.0 / 3.0, large);
        let differing = live
            .0
            .iter()
            .zip(&fallback.0)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(8)
            .collect::<Vec<_>>();
        assert!(
            differing.is_empty(),
            "large={large}: grouped live warp differs from its approved software affine \
             fallback: {differing:?}"
        );
        assert_eq!(
            live.1, fallback.1,
            "large={large}: the fallback changed semantic stores"
        );
        assert_eq!(live.1[0], 1, "large={large}: P/C is stored exactly once");
    }
}

/// Red on the left, blue on the right.
fn halves(side: f32) -> El<'static> {
    row![bar(side / 2.0, side, RED), bar(side / 2.0, side, BLUE)].into()
}

// --- the assertions, each run on both backends ----------------------------

/// `perspective(100px) rotateY(40deg)` about the centre (40, 40) of a 40×40
/// card at (20, 20): the left edge swings 12.9 px towards the eye and grows
/// by 100/87.1, the right one swings away and shrinks by 100/112.9. The
/// left edge lands at x ≈ 22.4 spanning y ≈ 17.0..63.0, the right one at
/// x ≈ 53.6 spanning y ≈ 22.3..57.7.
fn card(content: El<'static>) -> El<'static> {
    at_20(
        Layer::with_cache(TextureCache::new(), content).transform(
            TransformList::new()
                .perspective(100.0)
                .rotate_y(Degrees(40.0)),
        ),
    )
}

fn assert_the_near_edge_grows_and_the_far_one_shrinks(renderer: Renderer) {
    let shot = Harness::new(renderer).frame(card(bar(40.0, 40.0, RED)));
    // Above the laid-out top, near the left edge: the near edge grew.
    for (x, y) in [(24, 19), (24, 61), (30, 40), (52, 24)] {
        assert!(
            is_red(pixel(&shot, x, y)),
            "({x}, {y}): {:?}",
            pixel(&shot, x, y)
        );
    }
    // Inside the laid-out box, beyond the far edge: it shrank.
    for (x, y) in [(52, 20), (56, 40), (52, 59)] {
        assert!(
            is_white(pixel(&shot, x, y)),
            "({x}, {y}): {:?}",
            pixel(&shot, x, y)
        );
    }
}

/// Sampling is perspective-correct: the boundary between the two halves
/// stays at the card's centre, x = 40, which the turn leaves in place.
/// Interpolating the texture linearly across the drawn quad would put it
/// half way between the drawn edges, at x ≈ 38.0, and make (38, 40) blue.
fn assert_sampling_is_perspective_correct(renderer: Renderer) {
    let shot = Harness::new(renderer).frame(card(halves(40.0)));
    assert!(is_red(pixel(&shot, 38, 40)), "{:?}", pixel(&shot, 38, 40));
    assert!(is_red(pixel(&shot, 36, 40)), "{:?}", pixel(&shot, 36, 40));
    assert!(is_blue(pixel(&shot, 41, 40)), "{:?}", pixel(&shot, 41, 40));
}

/// A card turned so that its right part passes behind the eye is cut at the
/// eye's plane: what is in front is drawn, stretched far to the right, and
/// nothing non-finite reaches the backend. A card wholly behind the eye
/// draws nothing.
///
/// The 60×30 card at (20, 20) turns about its centre (50, 35): its left
/// edge swings back to z ≈ −26 (w ≈ 2.3) and lands at x ≈ 43.5; its right
/// half passes z = 20, the eye's plane, and the part in front stretches past
/// the window's right edge.
fn assert_the_part_behind_the_eye_is_cut(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(at_20(
        Layer::with_cache(TextureCache::new(), bar(60.0, 30.0, RED)).transform(
            TransformList::new()
                .perspective(20.0)
                .rotate_y(Degrees(-60.0)),
        ),
    ));
    for x in [60, 90, 99] {
        assert!(
            is_red(pixel(&shot, x, 35)),
            "({x}, 35): {:?}",
            pixel(&shot, x, 35)
        );
    }
    assert!(is_white(pixel(&shot, 35, 35)), "{:?}", pixel(&shot, 35, 35));

    let behind = harness.frame(at_20(
        Layer::with_cache(TextureCache::new(), bar(60.0, 30.0, RED))
            .transform(TransformList::new().perspective(50.0).translate_z(100.0)),
    ));
    assert!(
        behind
            .chunks(4)
            .all(|px| is_white([px[0], px[1], px[2], px[3]]))
    );
}

/// A 40×40 button on the card: a press where it is drawn — above its
/// laid-out top, on the grown near edge — presses it; a press inside its
/// layout box but past the shrunk far edge does not.
fn assert_the_pointer_goes_through_perspective(renderer: Renderer) {
    let view = || {
        at_20(
            Layer::with_cache(
                TextureCache::new(),
                button(text(""))
                    .width(40.0)
                    .height(40.0)
                    .on_press(Message::Pressed),
            )
            .transform(
                TransformList::new()
                    .perspective(100.0)
                    .rotate_y(Degrees(40.0)),
            ),
        )
    };
    let mut harness = Harness::new(renderer);
    assert_eq!(
        harness.click(view, Point::new(24.0, 18.5)),
        vec![Message::Pressed],
        "drawn there, so pressed there"
    );
    assert_eq!(
        harness.click(view, Point::new(57.0, 40.0)),
        Vec::<Message>::new(),
        "laid out there, but no longer drawn there"
    );
}

/// An ordinary flat layer projects its members into its plane, while an
/// opacity group or a backdrop root with a reader paints them together.
/// The button receives input in each case.
fn assert_click_reaches_button_through_flat_layer(make: impl Fn() -> Renderer) {
    use iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::transform::scene::TransformStyle;

    for (opacity, isolate) in [(1.0, false), (0.5, false), (1.0, true)] {
        let [root, middle, leaf] = std::array::from_fn(|_| TextureCache::new());
        let view = || {
            let button = button(bar(32.0, 24.0, RED))
                .padding(0)
                .on_press(Message::Pressed);
            let pane = Layer::with_cache(leaf.clone(), button);
            let pane = if isolate {
                pane.backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
            } else {
                pane
            };
            let middle = Layer::with_cache(middle.clone(), pane)
                .opacity(opacity)
                .transform(TransformList::new().translate(40.0, 20.0));
            let middle = if isolate {
                middle.filter(FilterList::new([Filter::Invert(0.0)]))
            } else {
                middle
            };
            Layer::with_cache(root.clone(), middle)
                .transform_style(TransformStyle::Preserve3d)
                .into()
        };
        let mut harness = Harness::new(make());
        let shot = harness.frame(view());
        assert!(!is_white(pixel(&shot, 56, 32)), "opacity={opacity}");
        assert_eq!(
            harness.click(view, Point::new(56.0, 32.0)),
            [Message::Pressed],
            "opacity={opacity}"
        );
        assert_eq!(harness.click(view, Point::new(16.0, 12.0)), []);
    }
}

#[test]
fn click_reaches_button_through_flat_layer() {
    assert_click_reaches_button_through_flat_layer(headless_tiny_skia);
}

fn assert_filtered_plane_keeps_rounded_hits(renderer: Renderer) {
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    use iced_texture_cache::transform::scene::TransformStyle;

    let [root, lower, upper] = std::array::from_fn(|_| TextureCache::new());
    let view = |radius, filter, lower_width| {
        let button =
            |width, color, message| button(bar(width, 40., color)).padding(0).on_press(message);
        Layer::with_cache(
            root.clone(),
            iced_texture_cache::stack![
                Layer::with_cache(lower.clone(), button(lower_width, RED, Message::Pressed)),
                Layer::with_cache(upper.clone(), button(40., BLUE, Message::OtherPressed))
                    .transform(TransformList::new().translate_z(1.))
                    .border_radius(radius)
                    .filter(FilterList::new([filter])),
            ],
        )
        .transform_style(TransformStyle::Preserve3d)
        .into()
    };
    let mut harness = Harness::new(renderer);
    let corner = Point::new(2., 2.);
    for (radius, invert, at, expected) in [
        (20., 0., corner, Message::Pressed),
        (20., 1., corner, Message::Pressed),
        (20., 1., Point::new(20., 20.), Message::OtherPressed),
        (0., 1., corner, Message::OtherPressed),
        (20., 1., corner, Message::Pressed),
    ] {
        assert_eq!(
            harness.click(|| view(radius, Filter::Invert(invert), 40.), at),
            [expected]
        );
    }
    let shadow = || Filter::DropShadow(DropShadow::new(iced::Vector::new(12., 0.), BLUE));
    assert_eq!(
        harness.click(|| view(20., shadow(), 60.), Point::new(46., 20.)),
        [Message::Pressed]
    );
}

#[test]
fn filtered_plane_keeps_rounded_hits() {
    assert_filtered_plane_keeps_rounded_hits(headless_tiny_skia());
}

#[test]
fn repeated_clicks_follow_the_latest_depth_and_position() {
    use iced_texture_cache::transform::scene::TransformStyle;

    let [root, back, moving] = std::array::from_fn(|_| TextureCache::new());
    let view = |x, z| {
        let button = |color, message| button(bar(12., 12., color)).padding(0).on_press(message);
        Layer::with_cache(
            root.clone(),
            iced_texture_cache::stack![
                Layer::with_cache(back.clone(), button(RED, Message::Pressed)),
                Layer::with_cache(moving.clone(), button(BLUE, Message::OtherPressed))
                    .transform(TransformList::new().translate(x, 0.).translate_z(z)),
            ],
        )
        .transform_style(TransformStyle::Preserve3d)
        .into()
    };
    let mut harness = Harness::new(headless_tiny_skia());
    let at = Point::new(6., 6.);
    for (x, z, at, expected) in [
        (0., 1., at, Message::OtherPressed),
        (0., 1., at, Message::OtherPressed),
        (0., -1., at, Message::Pressed),
        (20., 1., at, Message::Pressed),
        (20., 1., Point::new(26., 6.), Message::OtherPressed),
    ] {
        assert_eq!(harness.click(|| view(x, z), at), [expected]);
    }
}

/// `rotateX(60deg)` without perspective draws as an affine map: the same
/// picture as `scale(1, 0.5)`, through the 2D path.
fn assert_a_turn_without_perspective_is_affine(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let turned = harness.frame(at_20(
        Layer::with_cache(TextureCache::new(), halves(40.0))
            .transform(TransformList::new().rotate_x(Degrees(60.0))),
    ));
    let squashed = harness.frame(at_20(
        Layer::with_cache(TextureCache::new(), halves(40.0))
            .transform(TransformList::new().scale(1.0, 0.5)),
    ));
    let worst = turned
        .iter()
        .zip(&squashed)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    // The same affine picture through two paths: one store's rounding.
    assert!(
        worst <= luminate_testkit::tolerance::ROUNDING.levels,
        "differ by {worst} ({})",
        luminate_testkit::tolerance::ROUNDING.reason
    );
}

/// A parent turned in 3D by `turn`, under `style`, holding a member lifted
/// by `translateZ(depth)`. The parent's content is luminate's `stack`, which
/// opens no clip (iced's `Stack` opens a layer at the parent's bounds, a clip
/// with no CSS counterpart, which cut a member whose depth moved it out of
/// the parent's drawn plane).
fn turned_parent(
    turn: &TransformList,
    depth: f32,
    style: iced_animate::transform::scene::TransformStyle,
) -> El<'static> {
    let lifted = container(
        Layer::with_cache(TextureCache::new(), bar(16.0, 16.0, RED))
            .transform(TransformList::new().translate_z(depth))
            .filter_quality(FilterQuality::Bilinear),
    )
    .padding(iced::Padding {
        top: 12.0,
        left: 22.0,
        right: 0.0,
        bottom: 0.0,
    });
    at_20(
        Layer::with_cache(
            TextureCache::new(),
            iced_texture_cache::stack![bar(60.0, 40.0, BLUE), lifted],
        )
        .transform(turn.clone())
        .transform_style(style)
        .filter_quality(FilterQuality::Bilinear),
    )
}

/// Two exact opposite quarter turns compose to identity in a 3D context.
/// The parent's blue plane remains edge-on while its red child faces us.
fn assert_edge_on_parent_preserves_visible_child(renderer: fn() -> Renderer) {
    use iced_texture_cache::transform::{Matrix3d, scene::TransformStyle};

    let turn = Matrix3d::new([
        0.0, 0.0, -1.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]);
    let shot = |style, opacity, matrix| {
        // Both turns use the same center. The extra width leaves room to
        // see any blue that leaks from the parent's own plane.
        let child = Layer::with_cache(
            TextureCache::new(),
            container(bar(40.0, 30.0, RED)).width(60),
        )
        .transform(TransformList::new().matrix_3d(turn.inverse().unwrap()));
        let parent = Layer::with_cache(
            TextureCache::new(),
            iced_texture_cache::stack![bar(60.0, 30.0, BLUE), child],
        )
        .transform_style(style)
        .opacity(opacity)
        .transform(TransformList::new().matrix_3d(matrix));
        Harness::new(renderer()).frame(at_20(parent))
    };
    let expected = Harness::new(renderer()).frame(at_20(bar(40.0, 30.0, RED)));
    assert!(is_red(pixel(&expected, 40, 35)));
    let visible = shot(TransformStyle::Preserve3d, 1.0, turn);
    let differing = visible
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0)
        .filter(|(actual, expected)| actual != expected)
        .count();
    assert_eq!(differing, 0, "the child's two turns must cancel");
    for hidden in [
        shot(TransformStyle::Flat, 1.0, turn),
        shot(TransformStyle::Preserve3d, 0.5, turn),
        shot(
            TransformStyle::Preserve3d,
            1.0,
            Matrix3d::with_scale(0.0, 1.0, 2.0),
        ),
    ] {
        assert!(hidden.iter().all(|&byte| byte == 255));
    }
}

#[test]
fn edge_on_parent_preserves_visible_child() {
    assert_edge_on_parent_preserves_visible_child(headless_tiny_skia);
}

/// `Matrix3d::flattened`: CSS flattens a flat layer's members into its plane before
/// the layer's own transform applies (CSS Transforms 2, `transform-style:
/// flat`), so a member's `translateZ` under a flat parent turned in 3D
/// moves nothing: the picture is the one without it, byte for byte. Were
/// the member's depth kept through the parent's turn, it would move — by
/// about `40·sin 50°` ≈ 31 px under `rotateY(50deg)` — which is what the
/// same parent with `preserve-3d` draws: checked here to draw the member
/// and to differ, so the comparison tells the two apart.
///
/// Before the fix, the depth was kept through a flat parent's
/// turn, and under iced's `Stack` the member, moved out of the parent's
/// plane, was cut away whole (0 red texels against 152).
fn assert_a_flat_parent_flattens_its_members_depth(renderer: fn() -> Renderer) {
    use iced_animate::transform::scene::TransformStyle;
    let turns = [
        TransformList::new()
            .perspective(200.0)
            .rotate_y(Degrees(50.0)),
        // A 3D turn without perspective: depth kept would shift the member
        // sideways only.
        TransformList::new().rotate_y(Degrees(50.0)),
        TransformList::new()
            .perspective(150.0)
            .rotate_x(Degrees(-35.0))
            .rotate_y(Degrees(20.0)),
    ];
    // Each scene in a fresh window, drawn twice (settled), the second read.
    let shot = |turn: &TransformList, depth: f32, style: TransformStyle| {
        let mut harness = Harness::new(renderer());
        let _ = harness.frame(turned_parent(turn, depth, style));
        harness.frame(turned_parent(turn, depth, style))
    };
    let red = |shot: &[u8]| {
        shot.chunks(4)
            .filter(|px| is_red([px[0], px[1], px[2], px[3]]))
            .count()
    };
    let differ = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    for turn in &turns {
        let flat_level = shot(turn, 0.0, TransformStyle::Flat);
        for depth in [40.0, -40.0] {
            let flat_lifted = shot(turn, depth, TransformStyle::Flat);
            let kept_lifted = shot(turn, depth, TransformStyle::Preserve3d);
            println!(
                "{turn:?} depth {depth}: red texels flat lifted {} level {} preserve-3d {}; flat \
                 lifted vs level {} values; preserve-3d vs flat lifted {} values",
                red(&flat_lifted),
                red(&flat_level),
                red(&kept_lifted),
                differ(&flat_lifted, &flat_level),
                differ(&kept_lifted, &flat_lifted)
            );
            assert!(red(&flat_level) > 100, "{turn:?}: the member is drawn");
            assert!(
                red(&kept_lifted) > 50 && differ(&kept_lifted, &flat_lifted) > 100,
                "{turn:?} depth {depth}: depth kept (preserve-3d) must draw the member elsewhere, \
                 or this cannot tell flattened from kept"
            );
            assert_eq!(
                differ(&flat_lifted, &flat_level),
                0,
                "{turn:?} depth {depth}: a flat parent's member kept its depth through the \
                 parent's turn"
            );
        }
    }
}

/// A parent turned by `perspective(200px) rotateY(50deg)`, under
/// `parent_style`, holding a 3D context (`preserve-3d`) of two overlapping
/// 30×30 planes: red `A` lifted by `translateZ(a)`, painted first, and blue
/// `B`, 10 px right of and below it, lifted by `translateZ(b)`.
fn turned_context(
    a: f32,
    b: f32,
    parent_style: iced_animate::transform::scene::TransformStyle,
) -> El<'static> {
    use iced_animate::transform::scene::TransformStyle;
    let plane = |colour: Color, depth: f32| {
        Layer::with_cache(TextureCache::new(), bar(30.0, 30.0, colour))
            .transform(TransformList::new().translate_z(depth))
            .filter_quality(FilterQuality::Bilinear)
    };
    let shifted = container(plane(BLUE, b)).padding(iced::Padding {
        top: 10.0,
        left: 10.0,
        right: 0.0,
        bottom: 0.0,
    });
    let context = Layer::with_cache(
        TextureCache::new(),
        iced_texture_cache::stack![container(plane(RED, a)), shifted]
            .width(40.0)
            .height(40.0),
    )
    .transform_style(TransformStyle::Preserve3d)
    .filter_quality(FilterQuality::Bilinear);
    at_20(
        Layer::with_cache(
            TextureCache::new(),
            iced_texture_cache::stack![
                bar(70.0, 50.0, Color::from_rgb(0.0, 1.0, 0.0)),
                container(context).padding(5)
            ],
        )
        .transform(
            TransformList::new()
                .perspective(200.0)
                .rotate_y(Degrees(50.0)),
        )
        .transform_style(parent_style)
        .filter_quality(FilterQuality::Bilinear),
    )
}

/// A 3D context inside a flat parent turned in 3D: CSS orders
/// the context in its own space, then flattens it into the parent's plane.
/// Without perspective of its own, the context's picture is its planes seen
/// straight on, so lifting the front plane further moves nothing, byte for
/// byte — while a parent keeping depth (`preserve-3d`, one context with
/// the parent) moves it. And the plane nearer in the context covers the
/// other wherever they overlap, whichever is painted first: red `A` painted
/// first shows the overlap only when it is the nearer.
fn assert_a_context_in_a_flat_parent_is_ordered_then_flattened(renderer: fn() -> Renderer) {
    use iced_animate::transform::scene::TransformStyle;
    let shot = |a: f32, b: f32, style: TransformStyle| {
        let mut harness = Harness::new(renderer());
        let _ = harness.frame(turned_context(a, b, style));
        harness.frame(turned_context(a, b, style))
    };
    let count = |shot: &[u8], is: fn([u8; 4]) -> bool| {
        shot.chunks(4)
            .filter(|px| is([px[0], px[1], px[2], px[3]]))
            .count()
    };
    let differ = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let near = shot(20.0, 0.0, TransformStyle::Flat);
    let nearer = shot(40.0, 0.0, TransformStyle::Flat);
    let behind = shot(-20.0, 0.0, TransformStyle::Flat);
    let kept_near = shot(20.0, 0.0, TransformStyle::Preserve3d);
    let kept_nearer = shot(40.0, 0.0, TransformStyle::Preserve3d);
    println!(
        "context in a turned flat parent: red near {} behind {}; blue near {} behind {}; near vs \
         nearer {} values; kept near vs nearer {} values",
        count(&near, is_red),
        count(&behind, is_red),
        count(&near, is_blue),
        count(&behind, is_blue),
        differ(&near, &nearer),
        differ(&kept_near, &kept_nearer)
    );
    assert!(
        differ(&kept_near, &kept_nearer) > 100,
        "depth kept must move the plane, or this cannot tell flattened from kept"
    );
    assert_eq!(differ(&near, &nearer), 0, "the context kept its depth");
    assert!(
        count(&near, is_red) > count(&behind, is_red) + 100
            && count(&behind, is_blue) > count(&near, is_blue) + 100,
        "the nearer plane must cover the overlap, whichever is painted first"
    );
}

/// Placements at the edges of what `f32` and the eye's plane allow — a
/// vertex just in front of the eye, an overflowing 3D scale, an edge-on
/// turn, a huge perspective term — draw something finite or nothing, never
/// panic, and leave the frame drawable.
fn assert_extreme_placements_are_survived(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let lists = [
        TransformList::new().perspective(1.0).translate_z(0.999_9),
        TransformList::new()
            .perspective(1.0)
            .rotate_y(Degrees(89.999)),
        TransformList::new()
            .scale_3d(1e20, 1e20, 1.0)
            .perspective(10.0)
            .rotate_x(Degrees(10.0)),
        TransformList::new().rotate_y(Degrees(90.0)),
        TransformList::new().matrix_3d(iced_texture_cache::transform::Matrix3d::new([
            1.0, 0.0, 0.0, 1e30, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ])),
        TransformList::new().perspective(0.0).translate_z(-1e30),
    ];
    for list in lists {
        let shot = harness.frame(at_20(
            Layer::with_cache(TextureCache::new(), bar(40.0, 40.0, RED)).transform(list.clone()),
        ));
        assert_eq!(
            shot.len(),
            (WINDOW.width * WINDOW.height * 4.0) as usize,
            "{list:?}"
        );
    }
    // And an ordinary card still draws afterwards.
    let shot = harness.frame(card(bar(40.0, 40.0, RED)));
    assert!(is_red(pixel(&shot, 30, 40)));
}

/// Whether perspective may be drawn as an affine map is
/// judged over what is drawn, not over the layout box. A 1×1 widget at
/// (20, 20) morphed out to a 40×40 frame there turns about its own centre
/// (20.5, 20.5); the frame's right edge, 39.5 px from that centre, swings
/// back to z ≈ −25.4 and lands at x ≈ 44.6 under `perspective(100px)`. An
/// approximation judged over the 1×1 box would draw it unforeshortened, out
/// to x = 60.
fn assert_a_morph_is_judged_where_it_is_drawn(renderer: Renderer) {
    let morph = iced_texture_cache::Morph {
        target: Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0)),
        radius: 0.0,
        target_radius: 0.0,
    };
    let shot = Harness::new(renderer).frame(at_20(
        Layer::with_cache(TextureCache::new(), bar(1.0, 1.0, RED))
            .morph(0.0, morph)
            .transform(
                TransformList::new()
                    .perspective(100.0)
                    .rotate_y(Degrees(40.0)),
            ),
    ));
    // A 1×1 texture magnified forty times is a bilinear gradient, not a
    // solid colour: what is asserted is where it is drawn.
    assert!(
        !is_white(pixel(&shot, 40, 30)),
        "{:?}",
        pixel(&shot, 40, 30)
    );
    assert!(is_white(pixel(&shot, 48, 30)), "{:?}", pixel(&shot, 48, 30));
}

/// A homogeneous matrix scaled by any positive factor
/// is the same map, and draws the same rounded card on both backends,
/// however small or large the factor.
fn assert_a_scaled_matrix_draws_the_same_card(renderer: Renderer) {
    let card_matrix = TransformList::new()
        .perspective(100.0)
        .rotate_y(Degrees(40.0))
        .to_matrix(Size::new(40.0, 40.0));
    let mut harness = Harness::new(renderer);
    for factor in [1.0_f32, 1e-20, 1e20] {
        let scaled = iced_texture_cache::transform::Matrix3d::new(
            card_matrix.to_array().map(|v| v * factor),
        );
        let shot = harness.frame(at_20(
            Layer::with_cache(TextureCache::new(), bar(40.0, 40.0, RED))
                .border_radius(6.0)
                .transform(TransformList::new().matrix_3d(scaled)),
        ));
        assert!(
            is_red(pixel(&shot, 30, 40)),
            "×{factor}: {:?}",
            pixel(&shot, 30, 40)
        );
        assert!(
            is_white(pixel(&shot, 56, 40)),
            "×{factor}: {:?}",
            pixel(&shot, 56, 40)
        );
    }
}

/// What is drawn is what is hit, at the eye's plane
/// too. Over random homographies whose `w` crosses zero inside the box —
/// scaled so the cut in front of the eye lands in the window — every pixel
/// away from a genuine edge is drawn exactly when the hit test finds a
/// point of the texture under its centre.
fn assert_drawing_and_hit_testing_share_the_near_cut(renderer: Renderer) {
    use iced_texture_cache::transform::{Matrix3d, Transform, TransformOrigin};
    let mut harness = Harness::new(renderer);
    let mut next = luminate_testkit::rng::xorshift32(0x51ed_270b);
    // At the window's origin, as in the review's reproduction: the plane's
    // `w` row is then the map's own, with no translation folded into it.
    let content = Rectangle::new(Point::ORIGIN, Size::new(6.0, 6.0));
    // The texture: the content and its two pixels of padding.
    let texture = content.expand(2.0);
    let mut checked = 0;
    for scenario in 0..12 {
        // w = 1 + a·x + b·y crosses zero at x ≈ −1/a, inside the box, its
        // row no larger than one (so the map is not near singular once
        // normalised); the top rows are small enough that the cut, where w
        // is a millionth of its largest, lands in the window — the review's
        // own regime.
        let crossing = 1.0 + 0.5 * next();
        let (a, b) = (-1.0 / crossing, 0.05 * (next() - 0.5));
        // Large enough that the map is not judged singular (det ≥ 1e-8).
        let k = 1.05e-4 + 0.35e-4 * next();
        // Turned well off the axes, so the cut runs across the rectangle
        // the clipped quad is drawn over, as in the review's reproduction.
        let (sin, cos) = (0.4 + 0.8 * next()).sin_cos();
        let h = Matrix3d::new([
            k * cos,
            k * sin,
            0.0,
            a, //
            -k * sin,
            k * cos,
            0.0,
            b, //
            0.0,
            0.0,
            1.0,
            0.0, //
            0.0,
            0.0,
            0.0,
            1.0,
        ]);
        let shot = harness.frame(
            Layer::with_cache(TextureCache::new(), bar(6.0, 6.0, RED))
                .transform(TransformList::new().matrix_3d(h))
                .transform_origin(TransformOrigin::TOP_LEFT),
        );
        let placed = Transform::from(h);
        let found = |x: f32, y: f32| placed.to_local(texture, Point::new(x, y));
        for py in 0..WINDOW.height as u32 {
            for px in 0..WINDOW.width as u32 {
                let (cx, cy) = (px as f32 + 0.5, py as f32 + 0.5);
                let here = found(cx, cy);
                // Away from every genuine edge: the quad's own ramp, the
                // cut, and the content's blurred border in the texture.
                let steady = [
                    (-1.5, 0.0),
                    (1.5, 0.0),
                    (0.0, -1.5),
                    (0.0, 1.5),
                    (-1.5, -1.5),
                    (1.5, 1.5),
                    (-1.5, 1.5),
                    (1.5, -1.5),
                ]
                .iter()
                .all(|(dx, dy)| found(cx + dx, cy + dy).is_some() == here.is_some());
                if !steady {
                    continue;
                }
                let alpha_drawn = 255 - pixel(&shot, px, py)[1];
                match here {
                    None => {
                        checked += 1;
                        assert_eq!(
                            alpha_drawn, 0,
                            "scenario {scenario}: ({px}, {py}) is drawn but not hit"
                        );
                    }
                    Some(local) if content.shrink(1.5).contains(local) => {
                        checked += 1;
                        assert!(
                            alpha_drawn > 0,
                            "scenario {scenario}: ({px}, {py}) is hit but not drawn"
                        );
                    }
                    Some(_) => {}
                }
            }
        }
    }
    assert!(checked > 5_000, "{checked}");
}

/// The review's reproduction: a 2×2 texture under
/// `H = [1e-4, -1e-4, 0; 1e-4, 1e-4, 0; -1, 0, 1]`, whose cut at the eye's
/// plane runs diagonally across the rectangle the clipped quad is drawn
/// over. The texture's two pixels of padding raise the largest `w` to 3, so
/// the cut lands nearer the origin than the reviewer's pixel, (55, 255),
/// and inside the window. Every pixel of the window away from an edge is
/// drawn exactly when the hit test finds the texture under it. (The map
/// can be neither moved nor shrunk into the window: a translation of 200
/// costs its `1e-4` rows their digits, and smaller rows make it singular
/// by `Homography::inverse`'s measure.)
fn assert_the_reviewed_diagonal_cut_is_drawn_as_hit(renderer: Renderer) {
    use iced_texture_cache::transform::{Matrix3d, Transform, TransformOrigin};
    let h = Matrix3d::new([
        1e-4, 1e-4, 0.0, -1.0, //
        -1e-4, 1e-4, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]);
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(
        Layer::with_cache(TextureCache::new(), bar(2.0, 2.0, RED))
            .transform(TransformList::new().matrix_3d(h))
            .transform_origin(TransformOrigin::TOP_LEFT),
    );
    // The texture: the content and its two pixels of padding.
    let texture = Rectangle::new(Point::new(-2.0, -2.0), Size::new(6.0, 6.0));
    let placed = Transform::from(h);
    let found =
        |x: u32, y: u32| placed.to_local(texture, Point::new(x as f32 + 0.5, y as f32 + 0.5));
    let hit = |x: u32, y: u32| found(x, y).is_some();
    // The red content, away from its blurred border.
    let red = Rectangle::new(Point::new(0.25, 0.25), Size::new(1.5, 1.5));
    let (mut drawn, mut empty) = (0, 0);
    for y in 2..78 {
        for x in 2..98 {
            let steady =
                (x - 2..=x + 2).all(|nx| (y - 2..=y + 2).all(|ny| hit(nx, ny) == hit(x, y)));
            if !steady {
                continue;
            }
            let alpha = 255 - pixel(&shot, x, y)[1];
            if let Some(local) = found(x, y) {
                if red.contains(local) {
                    drawn += 1;
                    assert!(alpha > 0, "({x}, {y}) is hit but not drawn");
                }
            } else {
                empty += 1;
                assert_eq!(alpha, 0, "({x}, {y}) is drawn but not hit");
            }
        }
    }
    assert!(drawn > 50 && empty > 50, "{drawn} drawn, {empty} empty");
}

/// A perspective card — red and blue halves, an 8 px radius,
/// `perspective(120px) rotateY(35deg) rotateX(-20deg)` about its centre —
/// against an independent reference, every pixel, in the backend's own
/// blending space. The reference (`space::resample`): the CSS
/// matrices typed from CSS Transforms 2 and seen on the plane z = 0, each
/// device pixel's centre mapped back through their inverse into the
/// `Cached`'s 44 × 44 texture, the kernel, the quad's edge ramp and the
/// rounded mask measured through that inverse's Jacobian at the pixel, over
/// white, each store either way.
fn assert_perspective_matches_the_reference(renderer: fn() -> Renderer) {
    use blending::resample::{
        Composite, Kernel, Texture, around, invert, mul4, perspective, plane, rotate_x, rotate_y,
    };
    let mut texture = Texture::new(44, 44);
    texture.fill(2, 2, 22, 42, [255, 0, 0]);
    texture.fill(22, 2, 42, 42, [0, 0, 255]);
    let map = plane(mul4(
        perspective(120.0),
        mul4(rotate_y(35.0), rotate_x(-20.0)),
    ));
    let mut failures = Vec::new();
    for (filter, kernel) in [
        (FilterQuality::Bilinear, Kernel::Bilinear),
        (FilterQuality::CatmullRom, Kernel::CatmullRom),
    ] {
        let renderer = renderer();
        let space = blending::Space::of(&renderer);
        let shot = Harness::new(renderer).frame(at_20(
            Layer::with_cache(TextureCache::new(), halves(40.0))
                .filter_quality(filter)
                .border_radius(8.0)
                .transform(
                    TransformList::new()
                        .perspective(120.0)
                        .rotate_y(Degrees(35.0))
                        .rotate_x(Degrees(-20.0)),
                ),
        ));
        let composite = Composite {
            to_local: invert(around(map, 40.0, 40.0)),
            bounds: [18.0, 18.0, 44.0, 44.0],
            texture: texture.clone(),
            kernel,
            corners: Some(([20.0, 20.0, 40.0, 40.0], [8.0; 4])),
        };
        let (bad, first) = blending::resample::check(
            &shot,
            WINDOW.width as u32,
            space,
            |x, y| composite.at(space, x, y),
            6,
        );
        if bad > 0 {
            failures.push(format!(
                "{space:?} {filter:?}: {bad} px off, first: {}",
                first.join("; ")
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// --- software -------------------------------------------------------------

#[test]
fn perspective_matches_the_reference() {
    assert_perspective_matches_the_reference(headless_tiny_skia);
}

#[test]
fn the_reviewed_diagonal_cut_is_drawn_as_hit() {
    assert_the_reviewed_diagonal_cut_is_drawn_as_hit(headless_tiny_skia());
}

#[test]
fn drawing_and_hit_testing_share_the_near_cut() {
    assert_drawing_and_hit_testing_share_the_near_cut(headless_tiny_skia());
}

#[test]
fn a_scaled_matrix_draws_the_same_card() {
    assert_a_scaled_matrix_draws_the_same_card(headless_tiny_skia());
}

#[test]
fn a_morph_is_judged_where_it_is_drawn() {
    assert_a_morph_is_judged_where_it_is_drawn(headless_tiny_skia());
}

#[test]
fn extreme_placements_are_survived() {
    assert_extreme_placements_are_survived(headless_tiny_skia());
}

#[test]
fn the_near_edge_grows_and_the_far_one_shrinks() {
    assert_the_near_edge_grows_and_the_far_one_shrinks(headless_tiny_skia());
}

#[test]
fn sampling_is_perspective_correct() {
    assert_sampling_is_perspective_correct(headless_tiny_skia());
}

#[test]
fn the_part_behind_the_eye_is_cut() {
    assert_the_part_behind_the_eye_is_cut(headless_tiny_skia());
}

#[test]
fn the_pointer_goes_through_perspective() {
    assert_the_pointer_goes_through_perspective(headless_tiny_skia());
}

#[test]
fn a_turn_without_perspective_is_affine() {
    assert_a_turn_without_perspective_is_affine(headless_tiny_skia());
}

#[test]
fn a_flat_parent_flattens_its_members_depth() {
    assert_a_flat_parent_flattens_its_members_depth(headless_tiny_skia);
}

#[test]
fn a_context_in_a_flat_parent_is_ordered_then_flattened() {
    assert_a_context_in_a_flat_parent_is_ordered_then_flattened(headless_tiny_skia);
}

fn red_texels(shot: &[u8]) -> usize {
    shot.chunks(4)
        .filter(|px| is_red([px[0], px[1], px[2], px[3]]))
        .count()
}

/// A flat layer in a context with a red member, the layer turned by
/// `layer_turn` with `layer_back`, the member by `member_turn` with
/// `member_back`.
fn flat_layer_in_context(
    layer_turn: f32,
    layer_back: iced_animate::transform::scene::BackfaceVisibility,
    member_turn: f32,
    member_back: iced_animate::transform::scene::BackfaceVisibility,
) -> El<'static> {
    use iced_animate::transform::scene::TransformStyle;
    let member = Layer::with_cache(TextureCache::new(), bar(30.0, 30.0, RED))
        .transform(TransformList::new().rotate_y(Degrees(member_turn)))
        .backface_visibility(member_back);
    let flat = Layer::with_cache(TextureCache::new(), container(member).padding(5))
        .transform(TransformList::new().rotate_y(Degrees(layer_turn)))
        .backface_visibility(layer_back);
    at_20(
        Layer::with_cache(TextureCache::new(), container(flat))
            .transform_style(TransformStyle::Preserve3d),
    )
}

/// CSS paints a flat layer's members into its plane: when that plane is
/// culled as a hidden back, they go with it; and a member's own back is
/// judged in that plane, not through the flattening (which keeps no depth).
/// Red texel counts are categorical: zero, or a whole card (> 400 of 900).
fn assert_backs_are_judged_in_the_flat_plane(renderer: fn() -> Renderer) {
    use iced_animate::transform::scene::BackfaceVisibility::{Hidden, Visible};
    let shot = |view: fn() -> El<'static>| {
        let mut harness = Harness::new(renderer());
        let _ = harness.frame(view());
        harness.frame(view())
    };
    // Controls: the backs shown.
    assert!(
        red_texels(&shot(|| flat_layer_in_context(
            180.0, Visible, 0.0, Visible
        ))) > 400
    );
    assert!(
        red_texels(&shot(|| flat_layer_in_context(
            0.0, Visible, 180.0, Visible
        ))) > 400
    );
    assert_eq!(
        red_texels(&shot(|| flat_layer_in_context(180.0, Hidden, 0.0, Visible))),
        0,
        "the member of a culled flat layer is drawn"
    );
    assert_eq!(
        red_texels(&shot(|| flat_layer_in_context(0.0, Visible, 180.0, Hidden))),
        0,
        "a hidden back flattened into a flat layer is drawn"
    );
    // The member's own front faces the viewer in the layer's plane: drawn,
    // mirrored with the layer, though on screen its back shows; and its
    // own back stays hidden though the layer's turn shows its front.
    assert!(red_texels(&shot(|| flat_layer_in_context(180.0, Visible, 0.0, Hidden))) > 400);
    assert_eq!(
        red_texels(&shot(|| flat_layer_in_context(
            180.0, Visible, 180.0, Hidden
        ))),
        0,
        "a member's back is judged in its flat layer's plane"
    );
}

#[test]
fn backs_are_judged_in_the_flat_plane() {
    assert_backs_are_judged_in_the_flat_plane(headless_tiny_skia);
}

/// A context with perspective: a 60×60 blue plane at `translateZ(40)`,
/// painted first, then a red 20×20 member at `translateZ(80)`, inside a
/// scrollable when `clips`: 30 high over 60 of content, so that it scrolls
/// and clips (one whose content fits draws it unclipped), cutting the
/// member's lower half off (a clip that cuts nothing of it does not
/// group). iced's own
/// `container(..).clip(true)` only narrows the viewport its content is
/// drawn in, and opens no clip.
fn clipped_member_in_context(clips: bool) -> El<'static> {
    use iced_animate::transform::scene::TransformStyle;
    let blue = Layer::with_cache(TextureCache::new(), bar(60.0, 60.0, BLUE))
        .transform(TransformList::new().translate_z(40.0));
    let red = Layer::with_cache(TextureCache::new(), bar(20.0, 20.0, RED))
        .transform(TransformList::new().translate_z(80.0));
    let inner = container(red).padding(20);
    let scroller: El<'static> = if clips {
        iced::widget::scrollable(inner)
            .width(60.0)
            .height(30.0)
            .into()
    } else {
        inner.into()
    };
    container(
        Layer::with_cache(
            TextureCache::new(),
            iced_texture_cache::stack![blue, scroller]
                .width(60.0)
                .height(60.0),
        )
        .perspective(400.0)
        .transform_style(TransformStyle::Preserve3d),
    )
    .padding(10)
    .into()
}

/// A clipping box between a `preserve-3d` layer and its member is a grouping
/// property: the member is flattened into the clip's plane (`z = 0`), so the
/// blue plane at `z = 40` covers it. Unclipped, the member keeps its depth
/// and is in front. Categorical colour checks in the member's upper half, which shows.
fn assert_a_clip_flattens_the_member_into_its_plane(renderer: fn() -> Renderer) {
    let centre = |clips: bool| {
        let mut harness = Harness::new(renderer());
        let _ = harness.frame(clipped_member_in_context(clips));
        pixel(&harness.frame(clipped_member_in_context(clips)), 40, 34)
    };
    let kept = centre(false);
    assert!(is_red(kept), "unclipped, the member is in front: {kept:?}");
    let clipped = centre(true);
    assert!(
        is_blue(clipped),
        "clipped, the member is flattened behind: {clipped:?}"
    );
}

#[test]
fn a_clip_flattens_the_member_into_its_plane() {
    assert_a_clip_flattens_the_member_into_its_plane(headless_tiny_skia);
}

/// Issue #4 regression: a deep (>64-plane) `preserve-3d` stack with a shared
/// support plane at `z = 0` must never cut off `BSP` recursion and dump
/// remaining planes in declaration order. With `z = 70` (red) declared before
/// `z = 69` (blue) — and likewise at 200 planes — red must paint in front.
fn assert_deep_shared_support_stack_orders_front_plane(renderer: fn() -> Renderer) {
    use iced::widget::Stack;
    use iced_texture_cache::transform::scene::TransformStyle;

    for total_planes in [71_usize, 200_usize] {
        let mut children: Vec<El<'static>> = Vec::with_capacity(total_planes);
        // Two in-plane children at z = 0 share `support = Some(IDENTITY)`,
        // routing the block through `bsp_nested_order`.
        for _ in 0..2 {
            children.push(
                Layer::with_cache(
                    TextureCache::new(),
                    bar(40.0, 40.0, Color::from_rgb(0.0, 0.5, 0.0)),
                )
                .into(),
            );
        }
        let mid_count = total_planes - 4;
        for z in 1..=mid_count {
            children.push(
                Layer::with_cache(
                    TextureCache::new(),
                    bar(40.0, 40.0, Color::from_rgb(0.2, 0.2, 0.2)),
                )
                .transform(TransformList::new().translate_z(z as f32))
                .into(),
            );
        }
        // Front-most RED plane declared BEFORE the slightly-behind BLUE plane.
        let z_front = (total_planes - 1) as f32;
        let z_behind = (total_planes - 2) as f32;
        children.push(
            Layer::with_cache(TextureCache::new(), bar(40.0, 40.0, RED))
                .transform(TransformList::new().translate_z(z_front))
                .into(),
        );
        children.push(
            Layer::with_cache(TextureCache::new(), bar(40.0, 40.0, BLUE))
                .transform(TransformList::new().translate_z(z_behind))
                .into(),
        );
        assert_eq!(children.len(), total_planes);

        let root = at_20(
            Layer::with_cache(TextureCache::new(), Stack::with_children(children))
                .transform_style(TransformStyle::Preserve3d),
        );
        let shot = Harness::new(renderer()).frame(root);
        let px = pixel(&shot, 40, 40);
        assert!(
            is_red(px),
            "{total_planes}-plane preserve-3d stack must paint z={z_front} (red) over \
             z={z_behind} (blue); got pixel {px:?}"
        );
    }
}

/// Issue #4 regression: intersecting planes placed past 64 parallel planes in
/// a shared-support `preserve-3d` context must still split and order
/// accurately across their intersection line.
fn assert_deep_shared_support_stack_splits_intersecting_planes(renderer: Renderer) {
    use iced::widget::Stack;
    use iced_texture_cache::transform::scene::TransformStyle;

    let mut children: Vec<El<'static>> = Vec::with_capacity(72);
    for _ in 0..2 {
        children.push(
            Layer::with_cache(
                TextureCache::new(),
                bar(40.0, 40.0, Color::from_rgb(0.2, 0.2, 0.2)),
            )
            .into(),
        );
    }
    for z in 1..=68 {
        children.push(
            Layer::with_cache(
                TextureCache::new(),
                bar(40.0, 40.0, Color::from_rgb(0.2, 0.2, 0.2)),
            )
            .transform(TransformList::new().translate_z(z as f32))
            .into(),
        );
    }
    // Two crossing cards in front of the 70-plane background stack:
    // `rotateY(+45°)` pushes the left half toward +z (closer) and right half toward -z;
    // `rotateY(-45°)` does the opposite.
    children.push(
        Layer::with_cache(TextureCache::new(), bar(40.0, 40.0, RED))
            .transform(
                TransformList::new()
                    .translate_z(150.0)
                    .rotate_y(Degrees(45.0)),
            )
            .into(),
    );
    children.push(
        Layer::with_cache(TextureCache::new(), bar(40.0, 40.0, BLUE))
            .transform(
                TransformList::new()
                    .translate_z(150.0)
                    .rotate_y(Degrees(-45.0)),
            )
            .into(),
    );

    let root = at_20(
        Layer::with_cache(TextureCache::new(), Stack::with_children(children))
            .transform_style(TransformStyle::Preserve3d),
    );
    let shot = Harness::new(renderer).frame(root);
    let left = pixel(&shot, 32, 40);
    let right = pixel(&shot, 48, 40);
    assert!(
        (is_red(left) && is_blue(right)) || (is_blue(left) && is_red(right)),
        "intersecting planes in a 72-plane preserve-3d stack must swap colour across their \
         intersection line; left={left:?}, right={right:?}"
    );
}

#[test]
fn deep_shared_support_stack_orders_front_plane() {
    assert_deep_shared_support_stack_orders_front_plane(headless_tiny_skia);
}

#[test]
fn deep_shared_support_stack_splits_intersecting_planes() {
    assert_deep_shared_support_stack_splits_intersecting_planes(headless_tiny_skia());
}

/// Overlapping buttons at large `|z|` must dispatch clicks to the visible
/// front button (matching drawing's `f64`-precision tie tolerance rather than
/// `1e-5 * |z|`), while exact coplanar buttons still break ties by painting
/// order.
fn assert_large_z_hit_matches_rendered_front_button(make: impl Fn() -> Renderer) {
    use iced_texture_cache::stack;
    use iced_texture_cache::transform::scene::TransformStyle;

    let cases = [
        // Positive large Z: front RED button declared first (Z = 100_000.5)
        // must draw in front of and capture clicks over rear BLUE (Z = 100_000.0).
        (
            0.0_f32,
            100_000.5_f32,
            100_000.0_f32,
            true,
            Message::Pressed,
        ),
        // Negative large Z (world Z = -100_000.0 vs -100_000.5, with root behind
        // at Z = -100_010.0 so the buttons are the front-most planes in the context):
        // front RED button declared first beats rear BLUE.
        (-100_010.0_f32, 10.0_f32, 9.5_f32, true, Message::Pressed),
        // Exact coplanar at large positive Z: painting/declaration order wins
        // (second BLUE button draws on top and receives the click).
        (
            0.0_f32,
            100_000.0_f32,
            100_000.0_f32,
            false,
            Message::OtherPressed,
        ),
        // Exact coplanar at large negative Z (world Z = -100_000.0):
        // painting/declaration order wins.
        (
            -100_010.0_f32,
            10.0_f32,
            10.0_f32,
            false,
            Message::OtherPressed,
        ),
    ];

    for (root_z, first_z, second_z, expect_red, expected_msg) in cases {
        let [root, first, second] = std::array::from_fn(|_| TextureCache::new());
        let tree = || -> El<'static> {
            let first_btn = Layer::with_cache(
                first.clone(),
                button(bar(40.0, 40.0, RED))
                    .padding(0)
                    .on_press(Message::Pressed),
            )
            .transform(TransformList::new().translate_z(first_z));
            let second_btn = Layer::with_cache(
                second.clone(),
                button(bar(40.0, 40.0, BLUE))
                    .padding(0)
                    .on_press(Message::OtherPressed),
            )
            .transform(TransformList::new().translate_z(second_z));
            let mut ctx = Layer::with_cache(root.clone(), stack![first_btn, second_btn])
                .transform_style(TransformStyle::Preserve3d);
            if root_z != 0.0 {
                ctx = ctx.transform(TransformList::new().translate_z(root_z));
            }
            at_20(ctx)
        };

        let mut harness = Harness::new(make());
        let shot = harness.frame(tree());
        let centre = pixel(&shot, 40, 40);
        let world_first = root_z + first_z;
        let world_second = root_z + second_z;
        if expect_red {
            assert!(
                is_red(centre),
                "({world_first}, {world_second}): expected RED front button at centre, got {centre:?}"
            );
        } else {
            assert!(
                is_blue(centre),
                "({world_first}, {world_second}): expected BLUE coplanar second button at centre, got {centre:?}"
            );
        }

        let messages = harness.click(tree, Point::new(40.0, 40.0));
        assert_eq!(
            messages,
            vec![expected_msg],
            "({world_first}, {world_second}): click at centre must reach visible front button"
        );
    }
}

#[test]
fn large_z_hit_matches_rendered_front_button() {
    assert_large_z_hit_matches_rendered_front_button(headless_tiny_skia);
}

struct MaxTextureLimitGuard;

impl MaxTextureLimitGuard {
    fn set(limit: u32) -> Self {
        iced_texture_cache::testing::simulate_max_texture_size(Some(limit));
        Self
    }
}

impl Drop for MaxTextureLimitGuard {
    fn drop(&mut self) {
        iced_texture_cache::testing::simulate_max_texture_size(None);
    }
}

fn assert_preserve_3d_child_keeps_filter_chain_past_texture_limit(make: impl Fn() -> Renderer) {
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    use iced_texture_cache::transform::scene::TransformStyle;

    let size = Size::new(32.0, 32.0);
    // Case 1: 8×8 red child with `invert(1)` + drop shadow at +100px under a
    // simulated 64px texture-side limit. Source (8×8) fits one texture
    // (`in_tiles == false`), combined extent (108×8) exceeds 64px
    // (`PastOneTexture`) without triggering `is_sparse_disconnected` (bbox area
    // 864 <= 65_536). Must fall back to `filtered_chunks` and render cyan!
    {
        let _limit = MaxTextureLimitGuard::set(64);
        let filter = FilterList::new([
            Filter::Invert(1.0),
            Filter::DropShadow(DropShadow::new(iced::Vector::new(100.0, 0.0), Color::BLACK)),
        ]);
        let mut harness = Harness::sized(make(), size);
        let mut pixels = Vec::new();
        for _ in 0..4 {
            let child: El<'static> = Layer::new(shape().width(8.0).height(8.0).fill(RED))
                .filter(filter.clone())
                .into();
            let root: El<'static> = Layer::new(child)
                .transform_style(TransformStyle::Preserve3d)
                .into();
            pixels = harness.frame(root);
        }
        let idx = ((4 * 32 + 4) * 4) as usize;
        let px = [
            pixels[idx],
            pixels[idx + 1],
            pixels[idx + 2],
            pixels[idx + 3],
        ];
        assert!(
            px[0] <= 10 && px[1] >= 245 && px[2] >= 245 && px[3] == 255,
            "preserve-3d child with invert(1) + distant drop-shadow under 64px limit must render cyan, got {px:?}"
        );
    }

    // Case 2: Very distant drop shadow (+10_000px) triggers `is_sparse_disconnected`
    // without any simulated limit. Must still render cyan!
    {
        let filter = FilterList::new([
            Filter::Invert(1.0),
            Filter::DropShadow(DropShadow::new(
                iced::Vector::new(10_000.0, 0.0),
                Color::BLACK,
            )),
        ]);
        let mut harness = Harness::sized(make(), size);
        let mut pixels = Vec::new();
        for _ in 0..4 {
            let child: El<'static> = Layer::new(shape().width(8.0).height(8.0).fill(RED))
                .filter(filter.clone())
                .into();
            let root: El<'static> = Layer::new(child)
                .transform_style(TransformStyle::Preserve3d)
                .into();
            pixels = harness.frame(root);
        }
        let idx = ((4 * 32 + 4) * 4) as usize;
        let px = [
            pixels[idx],
            pixels[idx + 1],
            pixels[idx + 2],
            pixels[idx + 3],
        ];
        assert!(
            px[0] <= 10 && px[1] >= 245 && px[2] >= 245 && px[3] == 255,
            "preserve-3d child with invert(1) + sparse distant drop-shadow must render cyan, got {px:?}"
        );
    }
}

#[test]
fn preserve_3d_child_keeps_filter_chain_past_texture_limit() {
    assert_preserve_3d_child_keeps_filter_chain_past_texture_limit(headless_tiny_skia);
}

/// Issue #7: an `8×8` child with a wide blur (`blur(250)` / `blur(100)`) inside
/// a `preserve-3d` parent in a `32×32` viewport must divert to bounded
/// viewport-windowed chunks (`filter_runs == 0`), matching the flat equivalent
/// pixel-for-pixel without filtering the full `1508×1508` surface.
fn assert_preserve_3d_child_wide_blur_uses_bounded_window(make: impl Fn() -> Renderer) {
    use iced_animate::filter::{Filter, FilterList};
    use iced_texture_cache::transform::scene::TransformStyle;

    let size = Size::new(32.0, 32.0);
    for sigma in [100.0_f32, 250.0_f32] {
        let filter = FilterList::new([Filter::Blur(sigma.into())]);

        let mut flat_harness = Harness::sized(make(), size);
        let flat_root: El<'static> = Layer::new(shape().width(8.0).height(8.0).fill(RED))
            .filter(filter.clone())
            .into();
        let flat_pixels = flat_harness.frame(flat_root);

        let runs_before = iced_texture_cache::testing::filter_runs();
        let chunks_before = iced_texture_cache::testing::planned_filter_chunks();
        let start = std::time::Instant::now();

        let mut p3d_harness = Harness::sized(make(), size);
        let p3d_child: El<'static> = Layer::new(shape().width(8.0).height(8.0).fill(RED))
            .filter(filter)
            .into();
        let p3d_root: El<'static> = Layer::new(p3d_child)
            .transform_style(TransformStyle::Preserve3d)
            .into();
        let p3d_pixels = p3d_harness.frame(p3d_root);

        let elapsed = start.elapsed();
        let runs_delta = iced_texture_cache::testing::filter_runs() - runs_before;
        let chunks_delta = iced_texture_cache::testing::planned_filter_chunks() - chunks_before;

        assert_eq!(
            runs_delta, 0,
            "sigma={sigma}: preserve-3d blur in 32×32 viewport must not run full-extent single-texture filter"
        );
        assert!(
            chunks_delta > 0 && chunks_delta <= 4,
            "sigma={sigma}: preserve-3d blur must use bounded windowed chunks (got {chunks_delta})"
        );
        assert_eq!(
            p3d_pixels, flat_pixels,
            "sigma={sigma}: preserve-3d windowed blur must match flat equivalent pixel-for-pixel (elapsed={elapsed:?})"
        );
    }
}

#[test]
fn preserve_3d_child_wide_blur_uses_bounded_window_on_cpu() {
    assert_preserve_3d_child_wide_blur_uses_bounded_window(headless_tiny_skia);
}

// --- wgpu (ignored without an adapter) -------------------------------------

mod gpu {
    use super::*;

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn filtered_plane_keeps_rounded_hits() {
        assert_filtered_plane_keeps_rounded_hits(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn edge_on_parent_preserves_visible_child() {
        assert_edge_on_parent_preserves_visible_child(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn click_reaches_button_through_flat_layer() {
        assert_click_reaches_button_through_flat_layer(headless_wgpu);
    }

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_default()
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn identity_context_preserves_flat_subtree_bytes_and_stores() {
        assert_identity_context_preserves_flat_subtree_bytes_and_stores(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn live_warp_keeps_one_run_and_the_same_context_stores() {
        assert_live_warp_keeps_one_run_and_the_same_context_stores(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn ordinary_warp_frame_is_independent_of_distant_overflow() {
        assert_ordinary_warp_frame_is_independent_of_distant_overflow(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn grouped_backdrop_live_warp_keeps_reader_and_spill() {
        assert_grouped_backdrop_live_warp_keeps_reader_and_spill(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn warped_context_retains_source_windows_outside_the_unwarped_view() {
        use iced_texture_cache::transform::scene::TransformStyle;
        use iced_texture_cache::{Corner, GenieShape};
        let shot = |tiled| {
            iced_texture_cache::testing::force_tiles(tiled);
            let root = TextureCache::new();
            let source = TextureCache::new();
            let tree = || {
                Layer::with_cache(
                    root.clone(),
                    Layer::with_cache(source.clone(), bar(90., 60., RED))
                        .test_resolution(32.)
                        .genie(
                            0.2,
                            GenieShape {
                                anchor: Corner::TopLeft,
                                target_width: 0.001,
                                ..Default::default()
                            },
                        )
                        .transform_origin(iced_texture_cache::transform::TransformOrigin::TOP_LEFT)
                        .transform(TransformList::new().matrix(
                            iced_animate::transform::Affine::new(32., 0., 0., 32., 80., 0.),
                        )),
                )
                .transform_style(TransformStyle::Preserve3d)
            };
            let mut harness = Harness::new(headless_wgpu());
            let before = iced_texture_cache::testing::tile_work();
            let _ = iced_texture_cache::testing::recorded_tile_levels();
            let _ = harness.frame(tree());
            let pixels = harness.frame(tree());
            let after = iced_texture_cache::testing::tile_work();
            let records = source.record_count();
            let levels = iced_texture_cache::testing::recorded_tile_levels();
            iced_texture_cache::testing::force_tiles(false);
            (pixels, records, after.1 - before.1, levels)
        };
        let whole = shot(false);
        let tiled = shot(true);
        assert!(
            whole.1 > 0 && tiled.1 == 0 && tiled.2 > 1,
            "fixture must use distinct whole/tile stores"
        );
        assert_eq!(
            tiled.3, 1,
            "the partition oracle must retain the full-resolution source lattice"
        );
        assert!(
            whole.0.as_chunks::<4>().0.iter().any(|p| p[0] > p[1]),
            "warped source must remain visible"
        );
        let first = whole
            .0
            .as_chunks::<4>()
            .0
            .iter()
            .zip(tiled.0.as_chunks::<4>().0.iter())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        assert!(
            first.is_none(),
            "inverse warp needs windows outside its unwarped viewport; first mismatch {first:?}"
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_near_edge_grows_and_the_far_one_shrinks() {
        assert_the_near_edge_grows_and_the_far_one_shrinks(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn sampling_is_perspective_correct() {
        assert_sampling_is_perspective_correct(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_part_behind_the_eye_is_cut() {
        assert_the_part_behind_the_eye_is_cut(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_pointer_goes_through_perspective() {
        assert_the_pointer_goes_through_perspective(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_turn_without_perspective_is_affine() {
        assert_a_turn_without_perspective_is_affine(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_flat_parent_flattens_its_members_depth() {
        assert_a_flat_parent_flattens_its_members_depth(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_context_in_a_flat_parent_is_ordered_then_flattened() {
        assert_a_context_in_a_flat_parent_is_ordered_then_flattened(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_morph_is_judged_where_it_is_drawn() {
        assert_a_morph_is_judged_where_it_is_drawn(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_scaled_matrix_draws_the_same_card() {
        assert_a_scaled_matrix_draws_the_same_card(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_reviewed_diagonal_cut_is_drawn_as_hit() {
        assert_the_reviewed_diagonal_cut_is_drawn_as_hit(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn drawing_and_hit_testing_share_the_near_cut() {
        assert_drawing_and_hit_testing_share_the_near_cut(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn extreme_placements_are_survived() {
        assert_extreme_placements_are_survived(headless_wgpu());
    }

    /// The perspective card, exactly, in linear light.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn perspective_matches_the_reference() {
        assert_perspective_matches_the_reference(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn deep_shared_support_stack_orders_front_plane() {
        assert_deep_shared_support_stack_orders_front_plane(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn deep_shared_support_stack_splits_intersecting_planes() {
        assert_deep_shared_support_stack_splits_intersecting_planes(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn large_z_hit_matches_rendered_front_button() {
        assert_large_z_hit_matches_rendered_front_button(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn preserve_3d_child_keeps_filter_chain_past_texture_limit() {
        assert_preserve_3d_child_keeps_filter_chain_past_texture_limit(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn preserve_3d_child_wide_blur_uses_bounded_window_on_gpu() {
        assert_preserve_3d_child_wide_blur_uses_bounded_window(headless_wgpu);
    }
}

fn live_warp_store_counts() -> [u64; 3] {
    [
        iced_texture_cache::testing::group_surface_records(),
        iced_texture_cache::testing::filter_runs(),
        iced_texture_cache::testing::surface_tile_records(),
    ]
}
