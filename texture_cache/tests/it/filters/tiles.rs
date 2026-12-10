//! Filtered pictures past one texture (`draw_filtered_windowed`): a layer
//! in tiles, a group past one surface, and a filter whose extent passes the
//! device limit are filtered in chunks, each from a window holding the
//! filter's whole reach around it. They must show what one filtered texture
//! shows (the same scene drawn without tiles or limits), byte for byte —
//! never the layer unfiltered. Glass over a filtered layer in tiles shows
//! exactly what it shows over one texture.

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
use iced_texture_cache::testing::{self, headless_tiny_skia};
use iced_texture_cache::{FilterQuality, Renderer, layer, stack};

use luminate_testkit::space;

type El<'a> = iced_texture_cache::Element<'a, ()>;

struct CompositionRuns;

impl CompositionRuns {
    fn select(_enabled: bool) -> Self {
        Self
    }
}

fn shot(renderer: &mut Renderer, root: El<'_>, size: Size) -> Vec<u8> {
    shot_then(renderer, root, size, |_| {})
}

/// `shot` without the ordinary two-equal-frames early exit. A deliberately
/// large number of independent cache windows can publish in waves, with an
/// unchanged empty frame before the next wave; that is not settlement.
fn shot_frames(renderer: &mut Renderer, root: El<'_>, size: Size, frames: u64) -> Vec<u8> {
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(root, size, user_interface::Cache::default(), renderer);
    let mut out = Vec::new();
    for frame in 0..frames {
        let now = Instant::now() + Duration::from_millis(16 * (frame + 1));
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        out = renderer.screenshot(
            Size::new(size.width as u32, size.height as u32),
            1.0,
            Color::WHITE,
        );
    }
    out
}

/// `shot`, calling `after` with the renderer before the interface (and the
/// layers' textures with it) is dropped.
fn shot_then(
    renderer: &mut Renderer,
    root: El<'_>,
    size: Size,
    after: impl FnOnce(&Renderer),
) -> Vec<u8> {
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(root, size, user_interface::Cache::default(), renderer);
    let mut out = Vec::new();
    // Tiles arrive over frames: drawn until two frames agree.
    for frame in 0..12_u64 {
        let now = Instant::now() + Duration::from_millis(16 * (frame + 1));
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        let next = renderer.screenshot(
            Size::new(size.width as u32, size.height as u32),
            1.0,
            Color::WHITE,
        );
        if frame >= 2 && next == out {
            break;
        }
        out = next;
    }
    after(renderer);
    out
}

fn block(width: f32, height: f32, color: Color) -> El<'static> {
    shape().width(width).height(height).fill(color).into()
}

const OPAQUE_STRIPE_BYTES: [[u8; 3]; 4] =
    [[200, 30, 40], [20, 160, 60], [30, 40, 220], [240, 200, 20]];

fn opaque_stripes() -> El<'static> {
    row((0..24).map(|i| {
        let [r, g, b] = OPAQUE_STRIPE_BYTES[i % OPAQUE_STRIPE_BYTES.len()];
        block(100.0, 120.0, Color::from_rgb8(r, g, b))
    }))
    .into()
}

/// Stripes of colour 2 400 units wide: past one tile, so in tiles when
/// tiles are forced.
fn stripes() -> El<'static> {
    let colors = [
        Color::from_rgb8(200, 30, 40),
        Color::from_rgb8(20, 160, 60),
        Color::from_rgb8(30, 40, 220),
        Color::from_rgba8(240, 200, 20, 0.6),
    ];
    row((0..24).map(|i| block(100.0, 120.0, colors[i % colors.len()]))).into()
}

fn scenes() -> Vec<(&'static str, El<'static>)> {
    let blur = FilterList::new([Filter::Blur(Length::px(6.0))]);
    let shadow = FilterList::new([
        Filter::DropShadow(
            DropShadow::new(Vector::new(9.0, 7.0), Color::from_rgba(0.0, 0.0, 0.3, 0.8))
                .with_blur(Length::px(5.0)),
        ),
        Filter::Saturate(2.5),
    ]);
    let place = |e: El<'static>| -> El<'static> { container(e).padding(30.0).into() };
    // The filtered layer a plane of its parent's 3D context: filtered before
    // projection, its chunks pieces of the plane.
    let context = |e: El<'static>, turn: f32| -> El<'static> {
        use iced_texture_cache::transform::TransformList;
        use iced_texture_cache::transform::scene::TransformStyle;
        layer(stack![e])
            .transform_style(TransformStyle::Preserve3d)
            .perspective(2000.0)
            .transform(TransformList::new().rotate_x(iced::Degrees(turn)))
            .into()
    };
    let shadow_again = FilterList::new([
        Filter::DropShadow(
            DropShadow::new(Vector::new(9.0, 7.0), Color::from_rgba(0.0, 0.0, 0.3, 0.8))
                .with_blur(Length::px(5.0)),
        ),
        Filter::Saturate(2.5),
    ]);
    let blur_again = FilterList::new([Filter::Blur(Length::px(6.0))]);
    vec![
        (
            "plane, shadow and saturate",
            context(
                place(
                    layer(stripes())
                        .filter_quality(FilterQuality::Bilinear)
                        .filter(shadow_again)
                        .into(),
                ),
                0.0,
            ),
        ),
        (
            "plane turned, group blurred",
            context(
                place(
                    layer(stack![
                        stripes(),
                        container(layer(block(300.0, 60.0, Color::from_rgb8(10, 10, 10)))).padding(
                            iced::Padding {
                                top: 40.0,
                                left: 900.0,
                                right: 0.0,
                                bottom: 0.0,
                            }
                        ),
                    ])
                    .filter_quality(FilterQuality::Bilinear)
                    .filter(blur_again)
                    .into(),
                ),
                12.0,
            ),
        ),
        (
            "layer, blurred",
            place(
                layer(stripes())
                    .filter_quality(FilterQuality::Bilinear)
                    .filter(blur.clone())
                    .into(),
            ),
        ),
        (
            "layer, shadow and saturate",
            place(
                layer(stripes())
                    .filter_quality(FilterQuality::Bilinear)
                    .filter(shadow)
                    .into(),
            ),
        ),
        (
            "group, blurred",
            place(
                layer(stack![
                    stripes(),
                    container(layer(block(300.0, 60.0, Color::from_rgb8(10, 10, 10)))).padding(
                        iced::Padding {
                            top: 40.0,
                            left: 900.0,
                            right: 0.0,
                            bottom: 0.0,
                        }
                    ),
                ])
                .filter_quality(FilterQuality::Bilinear)
                .filter(blur)
                .into(),
            ),
        ),
    ]
}

fn worst(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

/// All 16 by 12 pixel footprints lie within opaque, constant SOURCE and
/// the pane. There is no blur, transform, edge, or partial coverage. The
/// outside sibling is the underlay of the completed authored root; it is
/// not an input to that root's filter.
fn root_reference_picture(
    renderer: fn() -> Renderer,
    source: [u8; 3],
    filter: FilterList,
    underlay: Option<Color>,
) -> Vec<u8> {
    let size = Size::new(16.0, 12.0);
    let root: El<'static> = layer(stack![
        block(
            size.width,
            size.height,
            Color::from_rgb8(source[0], source[1], source[2])
        ),
        layer(block(size.width, size.height, Color::TRANSPARENT))
            .backdrop_filter(filter)
            .backdrop(Backdrop::root()),
    ])
    .into();
    let scene = match underlay {
        Some(color) => stack![block(size.width, size.height, color), root].into(),
        None => root,
    };
    shot(&mut renderer(), scene, size)
}

/// An independent reference for the stores/composites used by the
/// partition tests below. The large fixtures check EVERY output byte
/// against the same backend's one-texture picture; these small constant
/// fixtures separately establish what that backend's one-texture result
/// means. They use only the CSS operations and `space`'s IEC transfer and
/// source-over equations, not either renderer's filter implementation.
fn assert_filter_stores_and_composites_meet_the_reference(renderer: fn() -> Renderer) {
    use iced_texture_cache::{Layer, TextureCache, frosted};

    const SOURCE: [u8; 3] = [200, 30, 40];
    let _runs = CompositionRuns::select(true);
    let size = Size::new(16.0, 12.0);
    let half = FilterList::new([Filter::Opacity(0.5)]);
    let inverted_half = || FilterList::new([Filter::Invert(1.0), Filter::Opacity(0.5)]);
    let space = space::Space::of(&renderer());

    let filtered = shot(
        &mut renderer(),
        layer(block(
            size.width,
            size.height,
            Color::from_rgb8(SOURCE[0], SOURCE[1], SOURCE[2]),
        ))
        .filter(half)
        .into(),
        size,
    );
    let backdrop = root_reference_picture(renderer, SOURCE, inverted_half(), None);
    let white_backdrop =
        root_reference_picture(renderer, SOURCE, inverted_half(), Some(Color::WHITE));
    assert_eq!(
        backdrop, white_backdrop,
        "complete root over explicit versus screenshot white"
    );
    let black_backdrop =
        root_reference_picture(renderer, SOURCE, inverted_half(), Some(Color::BLACK));
    let identity_backdrop = root_reference_picture(
        renderer,
        SOURCE,
        FilterList::new([Filter::Invert(0.0)]),
        None,
    );
    let named = TextureCache::new();
    let glass = shot(
        &mut renderer(),
        stack![
            Layer::with_cache(
                named.clone(),
                block(
                    size.width,
                    size.height,
                    Color::from_rgb8(SOURCE[0], SOURCE[1], SOURCE[2]),
                ),
            ),
            // The named snapshot remains the authored source above. This
            // explicit opaque sibling fixes the pane's current-frame
            // destination independently at white.
            block(size.width, size.height, Color::WHITE),
            frosted(named)
                .filter(inverted_half())
                .width(size.width)
                .height(size.height),
        ]
        .into(),
        size,
    );

    let filtered_expected: [(u8, u8); 3] =
        std::array::from_fn(|channel| space::opaque_over(space, SOURCE[channel], 0.5, 255));
    // A root backdrop reads everything painted before the pane, the clear
    // and any underlay included: here the opaque SOURCE. Per W3C Filter
    // Effects Level 2 §2.1 Step 7, F (inverted SOURCE at half alpha)
    // composites source-over the already-painted destination (SOURCE) rather
    // than replacing it, so an underlay — white or black — never bleeds
    // through opaque SOURCE.
    let inverted_expected: [(u8, u8); 3] = std::array::from_fn(|channel| {
        space::opaque_over(space, 255 - SOURCE[channel], 0.5, SOURCE[channel])
    });
    let black_expected = inverted_expected;
    let named_expected: [(u8, u8); 3] =
        std::array::from_fn(|channel| space::opaque_over(space, 255 - SOURCE[channel], 0.5, 255));
    let check = |name: &str, image: &[u8], expected: [(u8, u8); 3]| {
        assert_eq!(image.len(), size.width as usize * size.height as usize * 4);
        for (pixel, got) in image.as_chunks::<4>().0.iter().enumerate() {
            for channel in 0..3 {
                assert!(
                    (expected[channel].0..=expected[channel].1).contains(&got[channel]),
                    "{name} pixel {pixel} channel {channel}: {} outside {:?} in {space:?}",
                    got[channel],
                    expected[channel],
                );
            }
            assert_eq!(got[3], 255, "{name} pixel {pixel}: alpha {}", got[3]);
        }
    };
    check("opacity filter", &filtered, filtered_expected);
    check("root backdrop", &backdrop, inverted_expected);
    check("root over black", &black_backdrop, black_expected);
    check(
        "identity root",
        &identity_backdrop,
        SOURCE.map(|byte| (byte, byte)),
    );

    check("named glass", &glass, named_expected);
}

/// One texture, then in tiles, then in tiles past a small device limit (so
/// in chunks smaller than the picture's reach would allow at full size).
/// Returns the one-texture pictures.
fn assert_filtered_pictures_match_one_texture(
    renderer: fn() -> Renderer,
) -> Vec<(&'static str, Vec<u8>)> {
    let size = Size::new(2460.0, 180.0);
    let plain: Vec<_> = scenes()
        .into_iter()
        .map(|(name, scene)| (name, shot(&mut renderer(), scene, size)))
        .collect();
    for (setting, tiles, limit) in [
        ("tiles", true, None),
        ("tiles, limit 1100", true, Some(1100)),
    ] {
        testing::force_tiles(tiles);
        testing::simulate_max_texture_size(limit);
        for ((name, scene), (_, want)) in scenes().into_iter().zip(&plain) {
            let got = shot(&mut renderer(), scene, size);
            let diff = worst(&got, want);
            // Exactly: chunks, tiles and one texture
            // run the same filter in the same lattice.
            assert_eq!(diff, 0, "{setting}: {name}: {diff} steps from one texture");
        }
        testing::force_tiles(false);
        testing::simulate_max_texture_size(None);
    }
    // The control: unfiltered differs from filtered by far more.
    let unfiltered = shot(
        &mut renderer(),
        container(layer(stripes()).filter_quality(FilterQuality::Bilinear))
            .padding(30.0)
            .into(),
        size,
    );
    let blurred = &plain
        .iter()
        .find(|(name, _)| *name == "layer, blurred")
        .expect("the blurred layer")
        .1;
    // The blur visibly changes the layer: past CATEGORY.
    let changed = worst(&unfiltered, blurred);
    assert!(
        changed > luminate_testkit::tolerance::CATEGORY.levels,
        "the blur changes the layer by {changed} levels only"
    );
    plain
}

#[test]
fn filtered_pictures_past_one_texture_match_one_texture() {
    let _ = assert_filtered_pictures_match_one_texture(headless_tiny_skia);
}

#[test]
fn software_filter_stores_and_composites_meet_the_reference() {
    assert_filter_stores_and_composites_meet_the_reference(headless_tiny_skia);
}

/// The number of exact filtered windows is a property of the visible
/// picture, not a semantic limit. A 1,100-texel cache limit makes the planner
/// choose 1,024-texel chunks for this blur, so the 67,000-texel picture needs
/// more than the historical 64 chunks. It must still equal the same picture
/// filtered as one texture, byte for byte; drawing it unfiltered is visible
/// throughout the alternating stripes.
#[test]
fn more_than_sixty_four_filter_chunks_match_one_texture() {
    let size = Size::new(67_020.0, 40.0);
    let scene = || -> El<'static> {
        let stripes = row((0..67).map(|i| {
            block(
                1_000.0,
                20.0,
                if i % 2 == 0 {
                    Color::from_rgb8(230, 20, 30)
                } else {
                    Color::from_rgb8(20, 40, 220)
                },
            )
        }));
        layer(stripes)
            .filter_quality(FilterQuality::Bilinear)
            .filter(FilterList::new([Filter::Blur(Length::px(4.0))]))
            .into()
    };

    let expected = shot(&mut headless_tiny_skia(), scene(), size);
    testing::force_tiles(true);
    testing::simulate_max_texture_size(Some(1_100));
    let actual = shot_frames(&mut headless_tiny_skia(), scene(), size, 20);
    testing::simulate_max_texture_size(None);
    testing::force_tiles(false);
    let diff = worst(&actual, &expected);
    let first = actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0.iter())
        .enumerate()
        .find(|(_, (a, b))| a != b)
        .map(|(at, (a, b))| (at, *a, *b));
    assert_eq!(
        diff, 0,
        "more than 64 chunks differ by {diff} steps; first: {first:?}"
    );
}

/// 64 texels was also an arbitrary minimum chunk side. This blur's
/// apron makes a 64-texel output window exceed the simulated 366-texel
/// cache limit, while a 32-texel window fits. The planner must keep halving
/// and filter exactly instead of substituting the unfiltered stripes. The
/// source texture itself is only 304×64 texels and therefore fits this limit;
/// the fixture isolates the filter-read window rather than tile allocation.
#[test]
fn filter_chunks_can_shrink_below_sixty_four_texels() {
    let size = Size::new(320.0, 80.0);
    let scene = || -> El<'static> {
        let stripes = row((0..6).map(|i| {
            block(
                50.0,
                60.0,
                if i % 2 == 0 {
                    Color::from_rgb8(230, 20, 30)
                } else {
                    Color::from_rgb8(20, 40, 220)
                },
            )
        }));
        layer(stripes)
            .filter_quality(FilterQuality::Bilinear)
            .filter(FilterList::new([Filter::Blur(Length::px(32.0))]))
            .into()
    };

    let expected = shot(&mut headless_tiny_skia(), scene(), size);
    testing::simulate_max_texture_size(Some(366));
    let actual = shot_frames(&mut headless_tiny_skia(), scene(), size, 20);
    testing::simulate_max_texture_size(None);
    let diff = worst(&actual, &expected);
    let first = actual
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<4>().0.iter())
        .enumerate()
        .find(|(_, (a, b))| a != b)
        .map(|(at, (a, b))| (at, *a, *b));
    assert_eq!(
        diff, 0,
        "sub-64 chunks differ by {diff} steps; first: {first:?}"
    );
}

/// Glass over a filtered layer with corners, in tiles: its cells are read
/// through the layer's filter with the layer's corners cut first, as the
/// layer cuts them — the picture glass over it shows in one texture
///. Returns the one-texture picture.
/// One scene of glass over a filtered layer: the layer's corner radius and
/// filter, where the layer lies (its padding) and where the pane lies.
#[derive(Clone)]
struct GlassCase {
    name: &'static str,
    radius: f32,
    filter: FilterList,
    layer_at: (f32, f32),
    pane_at: (f32, f32),
}

fn invert_and_shadow() -> FilterList {
    FilterList::new([
        Filter::Invert(1.0),
        Filter::DropShadow(DropShadow::new(
            Vector::new(6.0, 8.0),
            Color::from_rgba(0.0, 0.0, 0.3, 0.8),
        )),
    ])
}

/// `case` drawn in one texture (`tiles` false) or in tiles.
fn glass_shot(renderer: fn() -> Renderer, case: &GlassCase, tiles: bool) -> Vec<u8> {
    use iced_texture_cache::{Layer, TextureCache, frosted};
    let size = Size::new(2460.0, 180.0);
    let source = TextureCache::new();
    let scene: El<'static> = stack![
        container(
            Layer::with_cache(source.clone(), stripes())
                .filter_quality(FilterQuality::Bilinear)
                .border_radius(case.radius)
                .filter(case.filter.clone()),
        )
        .padding(iced::Padding {
            top: case.layer_at.1,
            left: case.layer_at.0,
            right: 0.0,
            bottom: 0.0,
        }),
        container(frosted(source).radius(3.0).width(160.0).height(140.0)).padding(iced::Padding {
            top: case.pane_at.1,
            left: case.pane_at.0,
            right: 0.0,
            bottom: 0.0,
        }),
    ]
    .into();
    testing::force_tiles(tiles);
    let shot = shot(&mut renderer(), scene, size);
    testing::force_tiles(false);
    shot
}

/// The scenes of glass over a filtered layer in tiles: the rounded
/// layer under invert and a shadow (a translucent shadow, so stored
/// intermediates that round), the pane at fractional places, translucent
/// throughout, and through a long repeated chain with blurs, shadows and
/// opacity; and the controls that separated the causes (square corners: the
/// stored filter output alone; invert alone: the corner cut alone).
fn glass_cases() -> Vec<GlassCase> {
    let shadow = |blur: f32| {
        Filter::DropShadow(
            DropShadow::new(Vector::new(6.0, 8.0), Color::from_rgba(0.0, 0.0, 0.3, 0.8))
                .with_blur(Length::px(blur)),
        )
    };
    let base = GlassCase {
        name: "rounded, invert + shadow",
        radius: 24.0,
        filter: invert_and_shadow(),
        layer_at: (30.0, 30.0),
        pane_at: (10.0, 10.0),
    };
    vec![
        base.clone(),
        GlassCase {
            name: "square, invert + shadow",
            radius: 0.0,
            ..base.clone()
        },
        GlassCase {
            name: "rounded, invert",
            filter: FilterList::new([Filter::Invert(1.0)]),
            ..base.clone()
        },
        // The pane at a fractional place (the layer at one:
        // `fractional_layer_cases`).
        GlassCase {
            name: "fractional pane",
            radius: 17.3,
            pane_at: (10.3, 10.7),
            ..base.clone()
        },
        GlassCase {
            name: "translucent",
            filter: FilterList::new([Filter::Opacity(0.55), shadow(0.0), Filter::Sepia(0.6)]),
            ..base.clone()
        },
        GlassCase {
            name: "repeated chain",
            radius: 21.7,
            filter: FilterList::new([
                shadow(0.0),
                Filter::Saturate(2.5),
                Filter::Invert(0.7),
                shadow(4.0),
                Filter::Opacity(0.8),
                Filter::Blur(Length::px(5.0)),
                shadow(2.0),
            ]),
            pane_at: (10.5, 9.25),
            ..base
        },
    ]
}

/// The layer itself at fractional places (with the pane at one too), on
/// every backend.
fn fractional_layer_cases() -> Vec<GlassCase> {
    let base = glass_cases().remove(0);
    vec![
        GlassCase {
            name: "fractional layer and pane",
            radius: 17.3,
            layer_at: (30.4, 29.65),
            pane_at: (10.3, 10.7),
            ..base.clone()
        },
        GlassCase {
            name: "fractional layer, repeated chain",
            layer_at: (30.25, 30.5),
            ..glass_cases().pop().expect("the repeated chain")
        },
    ]
}

fn assert_glass_over_a_rounded_filtered_layer_matches_one_texture(
    renderer: fn() -> Renderer,
    cases: Vec<GlassCase>,
) -> Vec<Vec<u8>> {
    let mut pictures = Vec::new();
    let mut failed = Vec::new();
    for case in cases {
        let want = glass_shot(renderer, &case, false);
        let got = glass_shot(renderer, &case, true);
        let differing = want.iter().zip(&got).filter(|(a, b)| a != b).count();
        if differing != 0 {
            failed.push(case.name);
        }
        pictures.push(want);
    }
    assert!(
        failed.is_empty(),
        "tiles differ from one texture: {failed:?}"
    );
    pictures
}

/// A cached layer of [`stripes`] alone (no filter, no glass, square
/// corners) laid out at `at`, in one texture or in tiles, under `snap`.
fn layer_shot(
    renderer: fn() -> Renderer,
    at: (f32, f32),
    snap: iced_texture_cache::PixelSnap,
    tiles: bool,
) -> Vec<u8> {
    use iced_texture_cache::{Layer, TextureCache};
    let size = Size::new(2460.0, 180.0);
    let scene: El<'static> = container(
        Layer::with_cache(TextureCache::new(), stripes())
            .filter_quality(FilterQuality::Bilinear)
            .pixel_snap(snap),
    )
    .padding(iced::Padding {
        top: at.1,
        left: at.0,
        right: 0.0,
        bottom: 0.0,
    })
    .into();
    testing::force_tiles(tiles);
    let shot = shot(&mut renderer(), scene, size);
    testing::force_tiles(false);
    shot
}

/// The independent model of a resting layer of [`stripes`] laid out at
/// `at` under `PixelSnap::LayoutOnly` (the default), on the software
/// backend at scale 1, over white: its layout origin rounds to the nearest
/// device pixel (halves away from zero, as `f32::round`), the image moves
/// with it unresampled, and each pixel shows the stripe under it weighted
/// by the pixel's area covered, measured in `f64`. Returns the RGBA bytes
/// and the number of pixels the UNSNAPPED place would cover only in part
/// (so the cases tell the two apart).
fn resting_stripes_model(at: (f32, f32)) -> (Vec<u8>, usize) {
    let (width, height) = (2460_usize, 180_usize);
    let origin = (f64::from(at.0).round(), f64::from(at.1).round());
    let overlap = |lo: f64, hi: f64, pixel: usize| {
        let (p0, p1) = (pixel as f64, pixel as f64 + 1.0);
        (hi.min(p1) - lo.max(p0)).max(0.0)
    };
    // The stripes' colours over white, each as the backend stores and
    // composites it: the opaque ones as they are; the 60 % one as tiny-skia
    // blends encoded values: alpha byte 153, its colour premultiplied
    // (`c · 153 / 255`, a whole number for each of 240, 200, 20) over
    // white's `255 − 153`.
    let colours: [[u8; 3]; 4] = [
        [200, 30, 40],
        [20, 160, 60],
        [30, 40, 220],
        [240, 200, 20].map(|c: u8| {
            let premultiplied = u32::from(c) * 153;
            assert_eq!(premultiplied % 255, 0, "an exact premultiplied byte");
            (premultiplied / 255 + 102) as u8
        }),
    ];
    let mut out = vec![255_u8; width * height * 4];
    let mut partial_unsnapped = 0;
    for y in 0..height {
        for x in 0..width {
            // Each stripe's share of the pixel's area.
            let row = overlap(origin.1, origin.1 + 120.0, y);
            let mut colour = [0.0_f64; 3];
            let mut covered = 0.0;
            for (i, rgb) in (0..24).map(|i| (i, colours[i % 4])) {
                let left = origin.0 + 100.0 * i as f64;
                let share = overlap(left, left + 100.0, x) * row;
                covered += share;
                for c in 0..3 {
                    colour[c] += share * f64::from(rgb[c]);
                }
            }
            assert!(
                covered == 0.0 || covered == 1.0,
                "({x}, {y}): a snapped place covers whole pixels ({covered})"
            );
            let at_pixel = (y * width + x) * 4;
            for c in 0..3 {
                let value = colour[c] + (1.0 - covered) * 255.0;
                assert_eq!(value.fract(), 0.0);
                out[at_pixel + c] = value as u8;
            }
            let unsnapped = overlap(f64::from(at.0), f64::from(at.0) + 2400.0, x)
                * overlap(f64::from(at.1), f64::from(at.1) + 120.0, y);
            if unsnapped > 0.0 && unsnapped < 1.0 {
                partial_unsnapped += 1;
            }
        }
    }
    (out, partial_unsnapped)
}

/// A cached layer at a fractional layout place, with no filter and no
/// glass, in tiles shows exactly what it shows in one texture, and both
/// what the model of a resting layer says (its origin snapped, the image
/// moved with it). The tiles used to draw the content at the unsnapped
/// place inside a snapped grid: up to 141 steps along the edges. Unsnapped
/// (`PixelSnap::Never`), tiles still equal one texture.
#[test]
fn a_tiled_layer_at_a_fractional_place_matches_one_texture_and_the_model() {
    use iced_texture_cache::PixelSnap;
    let mut failed = Vec::new();
    for at in [
        (30.0, 30.0),
        (30.4, 29.65),
        (30.25, 30.5),
        (29.5, 30.49),
        (29.75, 29.25),
    ] {
        let (model, partial) = resting_stripes_model(at);
        // Only the whole place covers whole pixels unsnapped: the other
        // cases test the snap.
        assert_eq!(
            partial == 0,
            at == (30.0, 30.0),
            "{at:?}: {partial} partial pixels"
        );
        let one = layer_shot(headless_tiny_skia, at, PixelSnap::LayoutOnly, false);
        let tiles = layer_shot(headless_tiny_skia, at, PixelSnap::LayoutOnly, true);
        let count = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        let (one_model, tiles_model, tiles_one) = (
            count(&one, &model),
            count(&tiles, &model),
            count(&tiles, &one),
        );
        if one_model + tiles_model + tiles_one != 0 {
            failed.push(at);
        }
        let never_one = layer_shot(headless_tiny_skia, at, PixelSnap::Never, false);
        let never_tiles = layer_shot(headless_tiny_skia, at, PixelSnap::Never, true);
        let never = count(&never_tiles, &never_one);
        if never != 0 {
            failed.push(at);
        }
    }
    assert!(failed.is_empty(), "differ at {failed:?}");
}

#[test]
fn glass_over_a_rounded_filtered_layer_matches_one_texture() {
    let mut cases = glass_cases();
    cases.extend(fractional_layer_cases());
    let _ =
        assert_glass_over_a_rounded_filtered_layer_matches_one_texture(headless_tiny_skia, cases);
}

/// A backdrop filter over a root in tiles: what lies behind the pane is the
/// root's tiles there, planned and drawn as they arrive; the result is what
/// a root in one texture gives. Returns the one-texture picture.
fn assert_a_backdrop_over_a_tiled_root_matches_one_texture(renderer: fn() -> Renderer) -> Vec<u8> {
    let size = Size::new(2460.0, 180.0);
    let scene = || -> El<'static> {
        container(
            layer(stack![
                stripes(),
                container(
                    layer(block(700.0, 80.0, Color::TRANSPARENT))
                        .filter_quality(FilterQuality::Bilinear)
                        .backdrop_filter(FilterList::new([
                            Filter::Blur(Length::px(7.0)),
                            Filter::Invert(0.8),
                        ]))
                        .backdrop(Backdrop::root()),
                )
                .padding(iced::Padding {
                    top: 20.0,
                    left: 850.0,
                    right: 0.0,
                    bottom: 0.0,
                }),
            ])
            .filter_quality(FilterQuality::Bilinear),
        )
        .padding(30.0)
        .into()
    };
    let want = shot(&mut renderer(), scene(), size);
    testing::force_tiles(true);
    let got = shot(&mut renderer(), scene(), size);
    testing::force_tiles(false);
    let diff = worst(&got, &want);
    assert_eq!(diff, 0, "{diff} steps from one texture");
    // The pane really filters: inverted there, unlike its surroundings.
    let at = ((60 * 2460 + 1200) * 4) as usize;
    let plain = shot(
        &mut renderer(),
        container(layer(stripes())).padding(30.0).into(),
        size,
    );
    assert!(
        want[at].abs_diff(plain[at]) > luminate_testkit::tolerance::CATEGORY.levels,
        "{} vs {}",
        want[at],
        plain[at]
    );
    want
}

#[test]
fn a_backdrop_over_a_tiled_root_matches_one_texture() {
    let _ = assert_a_backdrop_over_a_tiled_root_matches_one_texture(headless_tiny_skia);
}

/// The planning pass asks for the root's tiles behind a pane even where the
/// root itself shows none of them: here the root is minified to a quarter,
/// so on screen it draws its coarse levels, while the pane — recorded at
/// its own scale, the device's — reads it at full resolution. Only the
/// pane wants the root's level-0 tiles; without the planning step they are
/// never recorded and the pane's backdrop misses the root. Returns the
/// one-texture picture.
type Texels = Option<(iced::Size<u32>, Vec<u8>)>;

fn assert_a_backdrop_over_a_minified_tiled_root_matches_one_texture(
    renderer: fn() -> Renderer,
    runs: bool,
) -> (Vec<u8>, Vec<u8>, Texels) {
    use iced_texture_cache::transform::TransformOrigin;

    let _runs = CompositionRuns::select(runs);
    // Wide enough to lay the root out whole; it shows a quarter as wide.
    let size = Size::new(2460.0, 60.0);
    let scene = || -> El<'static> {
        container(
            layer(stack![
                stripes(),
                container(
                    layer(block(900.0, 100.0, Color::TRANSPARENT))
                        .filter_quality(FilterQuality::Bilinear)
                        .backdrop_filter(FilterList::new([
                            Filter::Blur(Length::px(4.0)),
                            Filter::Invert(0.8),
                        ]))
                        .backdrop(Backdrop::root()),
                )
                .padding(iced::Padding {
                    top: 10.0,
                    left: 400.0,
                    right: 0.0,
                    bottom: 0.0,
                }),
            ])
            .filter_quality(FilterQuality::Bilinear)
            .scale(0.25)
            .transform_origin(TransformOrigin::TOP_LEFT),
        )
        .padding(10.0)
        .into()
    };
    let want = shot(&mut renderer(), scene(), size);

    testing::force_tiles(true);
    let got = shot(&mut renderer(), scene(), size);
    testing::force_tiles(false);
    let diff = worst(&got, &want);
    assert_eq!(diff, 0, "{diff} steps from one texture");
    // The pane really filters: inverted there, unlike its surroundings.
    let plain = shot(
        &mut renderer(),
        container(
            layer(stripes())
                .filter_quality(FilterQuality::Bilinear)
                .scale(0.25)
                .transform_origin(TransformOrigin::TOP_LEFT),
        )
        .padding(10.0)
        .into(),
        size,
    );
    // (280, 15): a blue stripe of the root, under the pane.
    let at = ((15 * 2460 + 280) * 4) as usize;
    assert!(
        want[at].abs_diff(plain[at]) > luminate_testkit::tolerance::CATEGORY.levels,
        "{} vs {}",
        want[at],
        plain[at]
    );
    (want, plain, None)
}

/// The minified-backdrop stage against an independent, per-backend cache
/// reference. This is deliberately separate from the authored blur,
/// translucent stripe and stacked-composite fixture above: simplifying that
/// fixture would lose its coverage. Here all source stripes are opaque and
/// aligned to every selected power-of-two level, and the only filter is an
/// exact invert, so EVERY reduced cache texel has an independently known
/// byte without reproducing the renderer's reduction algorithm.
fn assert_minified_backdrop_reduction_meets_the_reference(renderer: fn() -> Renderer) {
    use iced_texture_cache::transform::TransformOrigin;

    // This inspects the compatibility path's stored filtered_mip allocation.
    // Canonical runs retain their separate complete Whole/tiles comparison.
    let _legacy = CompositionRuns::select(false);

    let size = Size::new(2460.0, 60.0);
    let scene: El<'static> = container(
        layer(stack![
            opaque_stripes(),
            container(
                layer(block(900.0, 96.0, Color::TRANSPARENT))
                    .filter_quality(FilterQuality::Bilinear)
                    .backdrop_filter(FilterList::new([Filter::Invert(1.0)]))
                    .backdrop(Backdrop::root()),
            )
            .padding(iced::Padding {
                // Both pane edges lie on the selected factor-4 lattice;
                // this analytic store probe deliberately has no coverage
                // edge. The original complex fixture above retains its
                // fractional/translucent edges.
                top: 8.0,
                left: 400.0,
                right: 0.0,
                bottom: 0.0,
            }),
        ])
        .filter_quality(FilterQuality::Bilinear)
        .scale(0.25)
        .transform_origin(TransformOrigin::TOP_LEFT),
    )
    .padding(10.0)
    .into();
    let shot = shot(&mut renderer(), scene, size);
    // The outer padding is 10 px, the layer is scaled by 0.25, each stripe is
    // 100 logical px (25 device px) wide, and the pane spans logical x=400..1300
    // (device x=110..335) and y=8..104 (device y=12..36). Check the interior of
    // every stripe covered by the pane against its exact inverted colour.
    for s in 0..9_usize {
        let x = 110 + s * 25 + 12;
        let y = 15;
        let stripe = 4 + s;
        let expected =
            OPAQUE_STRIPE_BYTES[stripe % OPAQUE_STRIPE_BYTES.len()].map(|byte| 255 - byte);
        let at = (y * 2460 + x) * 4;
        assert_eq!(
            &shot[at..at + 4],
            &[expected[0], expected[1], expected[2], 255],
            "inverted stripe {stripe} at ({x}, {y})",
        );
    }
}

#[test]
fn a_backdrop_over_a_minified_tiled_root_matches_one_texture() {
    let _ =
        assert_a_backdrop_over_a_minified_tiled_root_matches_one_texture(headless_tiny_skia, true);
    let _ =
        assert_a_backdrop_over_a_minified_tiled_root_matches_one_texture(headless_tiny_skia, false);

    assert_minified_backdrop_reduction_meets_the_reference(headless_tiny_skia);
}

/// On ordinary filtered layers (`draw_filtered_windowed` /
/// `filtered_chunks`): disconnected drop-shadow regions stay separate, respect
/// viewport demand, and never tile across empty transparent gaps.
#[test]
fn filtered_chunks_skip_empty_gap_and_offscreen_distant_shadows() {
    struct RestoreLimit(Option<u32>);
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            testing::simulate_max_texture_size(self.0);
        }
    }
    let previous = testing::simulated_max_texture_size();
    let _restore = RestoreLimit(previous);

    let green = Color::from_rgb8(0, 255, 0);
    let red = Color::from_rgb8(255, 0, 0);

    let scene = |pane_side: f32, offset: f32| -> El<'static> {
        layer(shape().width(pane_side).height(pane_side).fill(red))
            .filter(FilterList::new([Filter::DropShadow(
                DropShadow::new(Vector::new(offset, offset), green).with_blur(Length::px(0.0)),
            )]))
            .into()
    };

    // Scenario A: 8×8 pane in 32×32 viewport with (192, 192) shadow & 64-px cap.
    let expected_a = shot_frames(
        &mut headless_tiny_skia(),
        scene(8.0, 192.0),
        Size::new(32.0, 32.0),
        1,
    );
    testing::simulate_max_texture_size(Some(64));
    let before_a = testing::planned_filter_chunks();
    let actual_a = shot_frames(
        &mut headless_tiny_skia(),
        scene(8.0, 192.0),
        Size::new(32.0, 32.0),
        1,
    );
    let chunks_a = testing::planned_filter_chunks() - before_a;
    assert_eq!(chunks_a, 1, "scenario A must plan 1 chunk, got {chunks_a}");
    assert_eq!(actual_a, expected_a);

    // Scenario B: 220×220 viewport where both pane and shadow are visible.
    testing::simulate_max_texture_size(None);
    let expected_b = shot_frames(
        &mut headless_tiny_skia(),
        scene(8.0, 192.0),
        Size::new(220.0, 220.0),
        1,
    );
    testing::simulate_max_texture_size(Some(64));
    let before_b = testing::planned_filter_chunks();
    let actual_b = shot_frames(
        &mut headless_tiny_skia(),
        scene(8.0, 192.0),
        Size::new(220.0, 220.0),
        1,
    );
    let chunks_b = testing::planned_filter_chunks() - before_b;
    assert_eq!(chunks_b, 2, "scenario B must plan 2 chunks, got {chunks_b}");
    assert_eq!(actual_b, expected_b);

    // Scenario C: extreme diagonal offset (16_384, 16_384) on 32×32 pane.
    testing::simulate_max_texture_size(None);
    let before_c = testing::planned_filter_chunks();
    let actual_c = shot_frames(
        &mut headless_tiny_skia(),
        scene(32.0, 16_384.0),
        Size::new(64.0, 64.0),
        1,
    );
    let chunks_c = testing::planned_filter_chunks() - before_c;
    assert_eq!(chunks_c, 1, "scenario C must plan 1 chunk, got {chunks_c}");
    assert_eq!(
        &actual_c[(16 * 64 + 16) * 4..(16 * 64 + 17) * 4],
        &[255, 0, 0, 255]
    );
}

fn assert_extreme_finite_blur_does_not_panic(make: impl Fn() -> Renderer) {
    use iced_texture_cache::transform::scene::TransformStyle;

    let size = Size::new(32.0, 32.0);
    let extreme_blur = FilterList::new([Filter::Blur(Length::px(1e19))]);

    // Flat layer with `blur(1e19)`.
    let flat_root: El<'static> = layer(block(8.0, 8.0, Color::from_rgb(1.0, 0.0, 0.0)))
        .filter(extreme_blur.clone())
        .into();
    let flat_pixels = shot(&mut make(), flat_root, size);
    assert_eq!(flat_pixels.len(), 32 * 32 * 4);

    // Same `blur(1e19)` child inside a `preserve-3d` parent.
    let child_3d: El<'static> = layer(block(8.0, 8.0, Color::from_rgb(1.0, 0.0, 0.0)))
        .filter(extreme_blur)
        .into();
    let root_3d: El<'static> = layer(child_3d)
        .transform_style(TransformStyle::Preserve3d)
        .into();
    let pixels_3d = shot(&mut make(), root_3d, size);
    assert_eq!(pixels_3d.len(), 32 * 32 * 4);
}

#[test]
fn extreme_finite_blur_does_not_panic() {
    assert_extreme_finite_blur_does_not_panic(headless_tiny_skia);
}

/// A live genie warp on a filtered layer computes a conservative
/// bounded local demand instead of `OutputDemand::Unbounded`, so `blur(1e19)`
/// completes immediately without hanging and `blur(200)` at a simulated
/// 64-texel limit plans only a bounded number of chunks and matches the
/// unlimited reference.
fn assert_genie_blur_bounded_and_matches_reference(make: impl Fn() -> Renderer, max_diff: u8) {
    use iced_texture_cache::{Corner, GenieShape};

    struct RestoreLimit(Option<u32>);
    impl Drop for RestoreLimit {
        fn drop(&mut self) {
            testing::simulate_max_texture_size(self.0);
        }
    }
    let previous = testing::simulated_max_texture_size();
    let _restore = RestoreLimit(previous);

    let size = Size::new(32.0, 32.0);
    let shape_for = |anchor| GenieShape {
        anchor,
        ..Default::default()
    };

    // 1. `blur(1e19)` + live `genie(0.5, TopLeft)` in 32×32 viewport must
    //    complete rapidly without hanging.
    testing::simulate_max_texture_size(None);
    let extreme_scene: El<'static> = layer(block(8.0, 8.0, Color::from_rgb(1.0, 0.0, 0.0)))
        .filter(FilterList::new([Filter::Blur(Length::px(1e19))]))
        .genie(0.5, shape_for(Corner::TopLeft))
        .into();
    let extreme_pixels = shot_frames(&mut make(), extreme_scene, size, 1);
    assert_eq!(extreme_pixels.len(), 32 * 32 * 4);

    // 2. `blur(200)` + live `genie(0.5, anchor)` across all 4 corners at
    //    simulated 64-texel limit must plan bounded chunks and match the
    //    un-limited reference.
    for anchor in [
        Corner::TopLeft,
        Corner::TopRight,
        Corner::BottomLeft,
        Corner::BottomRight,
    ] {
        let make_scene = || -> El<'static> {
            layer(block(8.0, 8.0, Color::from_rgb(1.0, 0.0, 0.0)))
                .filter(FilterList::new([Filter::Blur(Length::px(200.0))]))
                .genie(0.5, shape_for(anchor))
                .into()
        };
        testing::simulate_max_texture_size(None);
        let reference = shot_frames(&mut make(), make_scene(), size, 1);

        testing::simulate_max_texture_size(Some(64));
        let before = testing::planned_filter_chunks();
        let limited = shot_frames(&mut make(), make_scene(), size, 1);
        let chunks = testing::planned_filter_chunks() - before;
        assert!(
            chunks > 0 && chunks <= 64,
            "anchor={anchor:?}: expected bounded chunk count (<= 64), got {chunks}"
        );
        let diff = worst(&limited, &reference);
        assert!(
            diff <= max_diff,
            "anchor={anchor:?}: limited blur(200)+genie differs from reference by {diff} steps"
        );
    }
}

#[test]
fn genie_blur_extreme_and_limited_matches_reference_without_hanging() {
    assert_genie_blur_bounded_and_matches_reference(headless_tiny_skia, 0);
}

/// 7 doubling diagonal zero-blur shadows (`16..=1024`) on an `8×8`
/// layer in a `32×32` viewport must stay on the sparse windowed path (never
/// densely allocating a `2040×2040` texture) and render exact pixels.
fn assert_seven_doubling_sparse_shadows_bounded_and_exact(make: impl Fn() -> Renderer) {
    let red = Color::from_rgb8(255, 0, 0);
    let blue = Color::from_rgb8(0, 0, 255);
    let filters = FilterList::new(
        [16.0_f32, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0].map(|d| {
            Filter::DropShadow(DropShadow::new(Vector::new(d, d), blue).with_blur(Length::px(0.0)))
        }),
    );
    let size = Size::new(32.0, 32.0);
    let scene: El<'static> = layer(shape().width(8.0).height(8.0).fill(red))
        .filter(filters)
        .into();

    let runs_before = testing::filter_runs();
    let chunks_before = testing::planned_filter_chunks();
    let pixels = shot_frames(&mut make(), scene, size, 1);
    let single_runs = testing::filter_runs() - runs_before;
    let chunks = testing::planned_filter_chunks() - chunks_before;
    assert_eq!(
        single_runs, 0,
        "sparse 7-shadow chain must not run a dense single-texture filter"
    );
    assert!(
        chunks > 0 && chunks <= 4,
        "only the visible shadow clusters in 32×32 should be chunked, got {chunks}"
    );

    let at = |x: usize, y: usize| &pixels[(y * 32 + x) * 4..(y * 32 + x) * 4 + 4];
    for y in 0..32_usize {
        for x in 0..32_usize {
            let expected = if x < 8 && y < 8 {
                [255, 0, 0, 255]
            } else if (16..24).contains(&x) && (16..24).contains(&y) {
                [0, 0, 255, 255]
            } else {
                [255, 255, 255, 255]
            };
            assert_eq!(at(x, y), &expected, "mismatch at ({x}, {y})");
        }
    }
}

#[test]
fn seven_doubling_sparse_shadows_render_fast_and_match_reference() {
    assert_seven_doubling_sparse_shadows_bounded_and_exact(headless_tiny_skia);
}

#[test]
fn large_mostly_offscreen_dense_filter_routes_to_windowed_chunks() {
    let red = Color::from_rgb8(255, 0, 0);
    let make_scene = || -> El<'static> {
        layer(block(8.0, 8.0, red))
            .filter(FilterList::new([Filter::Blur(Length::px(100.0))]))
            .into()
    };
    let small = Size::new(32.0, 32.0);
    let runs_before = testing::filter_runs();
    let chunks_before = testing::planned_filter_chunks();
    let windowed = shot_frames(&mut headless_tiny_skia(), make_scene(), small, 1);
    assert_eq!(
        testing::filter_runs() - runs_before,
        0,
        "large mostly-offscreen dense blur(100) must route to windowed chunks"
    );
    assert!(
        testing::planned_filter_chunks() - chunks_before > 0,
        "windowed chunks should be planned for visible 32×32 region"
    );
    assert_eq!(windowed.len(), 32 * 32 * 4);
}

/// A filtered layer holding a glass pane: the chunks that record the pane are
/// reader-derived, and their gutters reach past the filtered picture's own
/// corner. Drawn in chunks it shows what one filtered texture shows.
fn assert_glass_inside_a_chunked_filtered_layer_matches_one_texture(renderer: fn() -> Renderer) {
    use iced_texture_cache::{Layer, TextureCache, frosted};
    let size = Size::new(2460.0, 200.0);
    let scene = |source: &TextureCache| -> El<'static> {
        stack![
            Layer::with_cache(source.clone(), opaque_stripes()),
            container(
                layer(stack![
                    stripes(),
                    container(
                        frosted(source.clone())
                            .radius(3.0)
                            .width(300.0)
                            .height(100.0)
                    )
                    .padding(iced::Padding {
                        top: 6.0,
                        left: 2.0,
                        right: 0.0,
                        bottom: 0.0,
                    }),
                ])
                .filter_quality(FilterQuality::Bilinear)
                .filter(FilterList::new([Filter::Blur(Length::px(3.0))])),
            )
            .padding(iced::Padding {
                top: 20.3,
                left: 15.6,
                right: 0.0,
                bottom: 0.0,
            }),
        ]
        .into()
    };
    let want = shot(&mut renderer(), scene(&TextureCache::new()), size);
    testing::force_tiles(true);
    testing::simulate_max_texture_size(Some(1100));
    let got = shot(&mut renderer(), scene(&TextureCache::new()), size);
    testing::simulate_max_texture_size(None);
    testing::force_tiles(false);
    let diff = worst(&got, &want);
    // Exact: chunks and one texture run the same filter in the same lattice
    // on one backend.
    assert_eq!(diff, 0, "chunks differ from one texture by {diff} steps");
}

#[test]
fn glass_inside_a_chunked_filtered_layer_matches_one_texture() {
    assert_glass_inside_a_chunked_filtered_layer_matches_one_texture(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_glass_inside_a_chunked_filtered_layer_matches_one_texture() {
        assert_glass_inside_a_chunked_filtered_layer_matches_one_texture(headless_wgpu);
    }

    /// Tests here whose GPU renderer uses more than the default video memory.
    const GPU_MIB: &[(&str, u64)] = &[];

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_for(GPU_MIB, 160)
    }

    /// Glass over a rounded filtered layer in tiles on the GPU: exactly what
    /// one texture gives.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_glass_over_a_rounded_filtered_layer_matches_one_texture() {
        let mut cases = glass_cases();
        cases.extend(fractional_layer_cases());
        let _ =
            assert_glass_over_a_rounded_filtered_layer_matches_one_texture(headless_wgpu, cases);
    }

    /// A cached layer at fractional places, no filter, no
    /// glass, in tiles exactly as in one texture, snapped or not.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_a_tiled_layer_at_a_fractional_place_matches_one_texture() {
        use iced_texture_cache::PixelSnap;
        let mut failed = Vec::new();
        for at in [(30.4, 29.65), (30.25, 30.5), (29.5, 30.49), (29.75, 29.25)] {
            for snap in [PixelSnap::LayoutOnly, PixelSnap::Never] {
                let one = layer_shot(headless_wgpu, at, snap, false);
                let tiles = layer_shot(headless_wgpu, at, snap, true);
                let differing = one.iter().zip(&tiles).filter(|(a, b)| a != b).count();
                if differing != 0 {
                    failed.push((at, snap));
                }
            }
        }
        assert!(failed.is_empty(), "differ at {failed:?}");
    }

    /// Wgpu's filter, backdrop and named-glass stores/composites meet
    /// their independent linear-light references. The complex rounded-glass
    /// scenes are checked at every byte, whole versus tiled, by the test
    /// above; comparing their final bytes to tiny-skia is not their contract.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_filter_stores_and_composites_meet_the_reference() {
        assert_filter_stores_and_composites_meet_the_reference(headless_wgpu);
    }

    /// On the GPU, tiles and chunks give exactly what that backend's one
    /// texture gives. The CPU test establishes the same invariant in its
    /// encoded-byte space; the independent probe above establishes each
    /// backend's own expected store/composite.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_filtered_pictures_past_one_texture_match_one_texture() {
        let _ = assert_filtered_pictures_match_one_texture(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_a_backdrop_over_a_tiled_root_matches_one_texture() {
        let _ = assert_a_backdrop_over_a_tiled_root_matches_one_texture(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_a_backdrop_over_a_minified_tiled_root_matches_one_texture() {
        let _ =
            assert_a_backdrop_over_a_minified_tiled_root_matches_one_texture(headless_wgpu, true);
        let _ =
            assert_a_backdrop_over_a_minified_tiled_root_matches_one_texture(headless_wgpu, false);

        assert_minified_backdrop_reduction_meets_the_reference(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_extreme_finite_blur_does_not_panic() {
        assert_extreme_finite_blur_does_not_panic(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_genie_blur_extreme_and_limited_matches_reference_without_hanging() {
        assert_genie_blur_bounded_and_matches_reference(headless_wgpu, 1);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_seven_doubling_sparse_shadows_render_fast_and_match_reference() {
        assert_seven_doubling_sparse_shadows_bounded_and_exact(headless_wgpu);
    }
}
