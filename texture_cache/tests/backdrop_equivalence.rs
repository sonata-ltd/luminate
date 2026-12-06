//! Backdrop filters in a 3D rendering context against the same scene drawn
//! flat (item 4, outside review round 1, findings 5–9, and their class).
//!
//! A `preserve-3d` context whose planes all lie in its own plane, in paint
//! order, is the flat scene: every backdrop and filter feature must draw
//! alike both ways, on both backends. Each finding's scene is also checked
//! against the colours it must show, worked out independently: an `invert`
//! of an opaque colour `c` is `255 − c`, twice is `c`; a shadow of an opaque
//! stripe offset by `d` is the shadow's colour `d` further on.
//!
//! The scenes are drawn four frames each; every frame must equal the first
//! (what is kept from frame to frame draws what a fresh frame draws) —
//! except where a pane reads a named source of another scene, which reads
//! the source's snapshot (D19): transparent on the window's first frame
//! (no frame of the source is completed yet), then every frame equal to the
//! second, and 3D equal to flat on every frame.
#![cfg(feature = "tiny-skia")]
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::widget::{container, row};
use iced::{Color, Event, Rectangle, Size, Vector, mouse, window};
use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::transform::scene::TransformStyle;
use iced_animate::values::Length;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::effect::{Backdrop, BackdropEdge};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{FilterQuality, Layer, Renderer, TextureCache, layer, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const SIZE: Size = Size::new(160.0, 60.0);
const WIDTH: u32 = 160;
/// The opaque colour the review's scenes invert.
const BACKGROUND: [u8; 3] = [200, 40, 20];

/// `root` drawn four frames running, each read back over white, and the
/// glass derivatives blurred in the last two (at rest: none).
fn frames(
    renderer: &mut Renderer,
    root: &dyn Fn() -> El<'static>,
    clear: Color,
) -> (Vec<Vec<u8>>, u64) {
    let mut cache = user_interface::Cache::default();
    let mut out = Vec::new();
    let canonical_runs = || {
        iced_texture_cache::testing::canonical_software_backdrop_filter_runs()
            + iced_texture_cache::testing::canonical_gpu_backdrop_filter_runs()
    };
    let mut blurs = 0;
    for frame in 0..4_u64 {
        if frame == 2 {
            blurs = canonical_runs();
        }
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root(), SIZE, cache, renderer);
        let now = Instant::now() + Duration::from_millis(16 * (frame + 1));
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(SIZE));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = ui.into_cache();
        out.push(renderer.screenshot(Size::new(WIDTH, SIZE.height as u32), 1.0, clear));
    }
    (out, canonical_runs() - blurs)
}

fn pixel(shot: &[u8], x: u32, y: u32) -> [u8; 3] {
    let at = ((y * WIDTH + x) * 4) as usize;
    [shot[at], shot[at + 1], shot[at + 2]]
}

/// The worst channel difference between two pictures, and how many pixels
/// differ, with the first such pixel.
fn worst(a: &[u8], b: &[u8]) -> (u8, usize, Option<(u32, u32)>) {
    let mut most = (0, 0, None);
    for (index, (pa, pb)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
        let diff = pa.iter().zip(pb).map(|(a, b)| a.abs_diff(*b)).max();
        let diff = diff.unwrap_or(0);
        if diff > 0 {
            most.1 += 1;
            if most.2.is_none() {
                most.2 = Some((index as u32 % WIDTH, index as u32 / WIDTH));
            }
        }
        most.0 = most.0.max(diff);
    }
    most
}

fn rgb([r, g, b]: [u8; 3]) -> Color {
    Color::from_rgb8(r, g, b)
}

fn block(width: f32, height: f32, color: Color) -> El<'static> {
    shape().width(width).height(height).fill(color).into()
}

/// `content` placed at `(x, y)`.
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

const STRIPE_COLOURS: [[u8; 3]; 3] = [[200, 40, 40], [230, 200, 60], [30, 60, 220]];

/// Vertical stripes of 6 px over the window, three opaque colours.
fn stripes() -> El<'static> {
    row((0..27).map(|i| block(6.0, SIZE.height, rgb(STRIPE_COLOURS[i % 3])))).into()
}

/// The window filled with [`BACKGROUND`].
fn background() -> El<'static> {
    block(SIZE.width, SIZE.height, rgb(BACKGROUND))
}

fn invert() -> FilterList {
    FilterList::new([Filter::Invert(1.0)])
}

fn blur(sigma: f32) -> FilterList {
    FilterList::new([Filter::Blur(Length::px(sigma))])
}

/// An unblurred blue shadow offset by `dx`.
fn shadow(dx: f32) -> FilterList {
    FilterList::new([Filter::DropShadow(DropShadow::new(
        Vector::new(dx, 0.0),
        Color::from_rgb8(0, 0, 255),
    ))])
}

/// A pane of `width × height` filled with `fill`, its backdrop filtered.
fn pane(
    width: f32,
    height: f32,
    fill: Color,
    filter: FilterList,
) -> iced_texture_cache::Layer<'static, (), iced::Theme, Renderer> {
    layer(shape().width(width).height(height).fill(fill))
        .filter_quality(FilterQuality::Bilinear)
        .backdrop_filter(filter)
}

/// The scene's outermost layer over `members`: flat, or a `preserve-3d`
/// context whose planes all lie in its plane.
fn scene(three_d: bool, members: Vec<El<'static>>) -> El<'static> {
    let root = layer(stack(members)).filter_quality(FilterQuality::Bilinear);
    if three_d {
        root.transform_style(TransformStyle::Preserve3d).into()
    } else {
        root.into()
    }
}

/// A scene of the matrix: built flat or in 3D, given a named source's
/// cache (kept across the frames of one picture).
type Build = fn(bool, &TextureCache) -> El<'static>;

/// Finding 5: a stripe at x 30–35 beside a pane at x 40–80 whose backdrop
/// casts a shadow 20 px to the right (`Surrounding`): the shadow lies at
/// x 50–55, inside the pane, from source pixels left of it.
fn shadow_right(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            block(SIZE.width, SIZE.height, Color::TRANSPARENT),
            at(30.0, 0.0, block(5.0, SIZE.height, Color::BLACK)),
            at(
                40.0,
                0.0,
                pane(40.0, SIZE.height, Color::TRANSPARENT, shadow(20.0))
                    .backdrop(Backdrop::root().edge(BackdropEdge::Surrounding)),
            ),
        ],
    )
}

/// Finding 5's mirror image: a stripe at x 85–90 right of the pane, its
/// shadow 20 px to the left, at x 65–70.
fn shadow_left(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            block(SIZE.width, SIZE.height, Color::TRANSPARENT),
            at(85.0, 0.0, block(5.0, SIZE.height, Color::BLACK)),
            at(
                40.0,
                0.0,
                pane(40.0, SIZE.height, Color::TRANSPARENT, shadow(-20.0))
                    .backdrop(Backdrop::root().edge(BackdropEdge::Surrounding)),
            ),
        ],
    )
}

/// Finding 6: two overlapping transparent panes inverting their backdrops:
/// where they overlap the background is inverted twice.
fn two_inverts(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            background(),
            at(20.0, 10.0, pane(70.0, 40.0, Color::TRANSPARENT, invert())),
            at(60.0, 20.0, pane(70.0, 30.0, Color::TRANSPARENT, invert())),
        ],
    )
}

/// Finding 7: a transparent pane inverting its backdrop, and its own
/// filter inverting it (backdrop and content one group) back.
fn invert_twice_by_filter(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            background(),
            at(
                40.0,
                10.0,
                pane(60.0, 40.0, Color::TRANSPARENT, invert()).filter(invert()),
            ),
        ],
    )
}

/// Finding 8: a pane inverting a named source drawn before the scene.
fn named_invert(three_d: bool, named: &TextureCache) -> El<'static> {
    stack![
        Layer::with_cache(named.clone(), background()),
        scene(
            three_d,
            vec![at(
                40.0,
                10.0,
                pane(60.0, 40.0, Color::TRANSPARENT, invert())
                    .backdrop(Backdrop::of(named.clone())),
            )],
        ),
    ]
    .into()
}

/// Finding 8, mirrored and blurred, the source holding stripes.
fn named_mirror_blur(three_d: bool, named: &TextureCache) -> El<'static> {
    stack![
        Layer::with_cache(named.clone(), stripes()),
        scene(
            three_d,
            vec![at(
                40.0,
                10.0,
                pane(60.0, 40.0, Color::TRANSPARENT, blur(3.0))
                    .backdrop(Backdrop::of(named.clone()).edge(BackdropEdge::Mirror)),
            )],
        ),
    ]
    .into()
}

/// Finding 8 with the named source a plane of the context itself, before
/// the pane.
fn named_in_context(three_d: bool, named: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            Layer::with_cache(named.clone(), stripes()).into(),
            at(
                40.0,
                10.0,
                pane(60.0, 40.0, Color::TRANSPARENT, invert())
                    .backdrop(Backdrop::of(named.clone())),
            ),
        ],
    )
}

/// Finding 9: the layer with the backdrop filter is itself the context
/// (`preserve-3d` in 3D), a member square inside it.
fn root_backdrop(three_d: bool, _: &TextureCache) -> El<'static> {
    let inner = layer(stack![
        block(80.0, 40.0, Color::TRANSPARENT),
        at(
            10.0,
            10.0,
            layer(block(20.0, 20.0, Color::from_rgb8(20, 120, 60)))
        ),
    ])
    .filter_quality(FilterQuality::Bilinear)
    .backdrop_filter(invert());
    let inner = if three_d {
        inner.transform_style(TransformStyle::Preserve3d)
    } else {
        inner
    };
    layer(stack![background(), at(40.0, 10.0, inner)])
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

/// Finding 9 with a named source.
fn root_named_backdrop(three_d: bool, named: &TextureCache) -> El<'static> {
    let inner = layer(stack![
        block(80.0, 40.0, Color::TRANSPARENT),
        at(
            10.0,
            10.0,
            layer(block(20.0, 20.0, Color::from_rgb8(20, 120, 60)))
        ),
    ])
    .filter_quality(FilterQuality::Bilinear)
    .backdrop_filter(invert())
    .backdrop(Backdrop::of(named.clone()));
    let inner = if three_d {
        inner.transform_style(TransformStyle::Preserve3d)
    } else {
        inner
    };
    stack![
        Layer::with_cache(named.clone(), stripes()),
        at(40.0, 10.0, inner)
    ]
    .into()
}

/// The root with its own backdrop, and a pane inside it reading the root
/// (its backdrop root): the root's own plane only, not the root's backdrop.
fn root_backdrop_and_pane(three_d: bool, _: &TextureCache) -> El<'static> {
    let inner = layer(stack![
        block(80.0, 40.0, Color::from_rgba8(20, 120, 60, 0.4)),
        at(20.0, 10.0, pane(40.0, 20.0, Color::TRANSPARENT, invert())),
    ])
    .filter_quality(FilterQuality::Bilinear)
    .backdrop_filter(blur(2.0));
    let inner = if three_d {
        inner.transform_style(TransformStyle::Preserve3d)
    } else {
        inner
    };
    layer(stack![stripes(), at(40.0, 10.0, inner)])
        .filter_quality(FilterQuality::Bilinear)
        .into()
}

fn invert_mirror(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            stripes(),
            at(40.0, 10.0, pane(60.0, 40.0, Color::TRANSPARENT, invert())),
        ],
    )
}

fn blur_mirror(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            stripes(),
            at(40.0, 10.0, pane(60.0, 40.0, Color::TRANSPARENT, blur(3.0))),
        ],
    )
}

fn blur_surrounding(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            stripes(),
            at(
                40.0,
                10.0,
                pane(60.0, 40.0, Color::TRANSPARENT, blur(3.0))
                    .backdrop(Backdrop::root().edge(BackdropEdge::Surrounding)),
            ),
        ],
    )
}

/// A backdrop and a filter whose extent passes the box (a blur).
fn backdrop_and_blur_filter(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            stripes(),
            at(
                40.0,
                10.0,
                pane(60.0, 40.0, Color::from_rgba8(255, 255, 255, 0.3), invert()).filter(blur(2.0)),
            ),
        ],
    )
}

fn corners(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            stripes(),
            at(
                40.0,
                10.0,
                pane(60.0, 40.0, Color::TRANSPARENT, invert()).border_radius(10.0),
            ),
        ],
    )
}

/// A translucent pane: backdrop and content one group, its opacity once.
fn opacity(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            stripes(),
            at(
                40.0,
                10.0,
                pane(60.0, 40.0, Color::from_rgba8(20, 120, 60, 0.5), invert()).opacity(0.5),
            ),
        ],
    )
}

/// [`corners`] with no backdrop filter: the control.
fn corners_control(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            stripes(),
            at(
                40.0,
                10.0,
                pane(
                    60.0,
                    40.0,
                    Color::from_rgb8(20, 120, 60),
                    FilterList::none(),
                )
                .border_radius(10.0),
            ),
        ],
    )
}

/// [`opacity`] with no backdrop filter: the control.
fn opacity_control(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            stripes(),
            at(
                40.0,
                10.0,
                pane(
                    60.0,
                    40.0,
                    Color::from_rgba8(20, 120, 60, 0.5),
                    FilterList::none(),
                )
                .opacity(0.5),
            ),
        ],
    )
}

/// [`opacity_control`] with opaque content of odd values: what the
/// translucent pane over its opaque inverted backdrop composites, halves
/// that round (an even colour at half opacity rounds nothing).
fn opaque_opacity_control(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            stripes(),
            at(
                40.0,
                10.0,
                pane(
                    60.0,
                    40.0,
                    Color::from_rgb8(37, 167, 137),
                    FilterList::none(),
                )
                .opacity(0.5),
            ),
        ],
    )
}

/// A pane over a plane painted before it that itself has a backdrop (the
/// class of finding 6 with different filters).
fn blur_over_invert(three_d: bool, _: &TextureCache) -> El<'static> {
    scene(
        three_d,
        vec![
            stripes(),
            at(20.0, 10.0, pane(70.0, 40.0, Color::TRANSPARENT, invert())),
            at(60.0, 20.0, pane(70.0, 30.0, Color::TRANSPARENT, blur(2.0))),
        ],
    )
}

/// Glass over a scene holding a backdrop pane: a pane outside it reading
/// it as a named source (`Backdrop::of`, read as glass) sees the scene as
/// drawn, the inner pane's inverted backdrop included (the class of
/// finding 6: what is read of a 3D context is its pieces as drawn).
fn glass_over_backdrop_pane(three_d: bool, named: &TextureCache) -> El<'static> {
    let inner = layer(stack![
        background(),
        at(20.0, 10.0, pane(60.0, 40.0, Color::TRANSPARENT, invert())),
    ])
    .cache(named.clone())
    .filter_quality(FilterQuality::Bilinear);
    let inner = if three_d {
        inner.transform_style(TransformStyle::Preserve3d)
    } else {
        inner
    };
    stack![
        inner,
        at(
            50.0,
            20.0,
            pane(80.0, 30.0, Color::TRANSPARENT, blur(1.0)).backdrop(Backdrop::of(named.clone())),
        ),
    ]
    .into()
}

/// Finding 8 on fractional places (D5): the source and the pane each moved
/// by part of a pixel, the pane mirrored and blurred.
fn named_fractional(three_d: bool, named: &TextureCache) -> El<'static> {
    stack![
        Layer::with_cache(named.clone(), stripes()).translate(Vector::new(0.25, 0.5)),
        scene(
            three_d,
            vec![at(
                40.0,
                10.0,
                pane(60.0, 40.0, Color::TRANSPARENT, blur(2.0))
                    .backdrop(Backdrop::of(named.clone()).edge(BackdropEdge::Mirror))
                    .translate(Vector::new(0.5, 0.75)),
            )],
        ),
    ]
    .into()
}

/// [`named_fractional`]'s pane with opaque content and no backdrop filter:
/// the control.
fn fractional_control(three_d: bool, _: &TextureCache) -> El<'static> {
    stack![
        stripes(),
        scene(
            three_d,
            vec![at(
                40.0,
                10.0,
                pane(
                    60.0,
                    40.0,
                    Color::from_rgb8(37, 167, 137),
                    FilterList::none(),
                )
                .translate(Vector::new(0.5, 0.75)),
            )],
        ),
    ]
    .into()
}

/// [`fractional_control`] with a smooth picture, as the blurred backdrop
/// is (stripes, blurred by the plane's own filter, so no hard edge):
/// resampled at a fractional place, it shows the resampling's rounding
/// inside the plane.
fn fractional_smooth_control(three_d: bool, _: &TextureCache) -> El<'static> {
    stack![
        stripes(),
        scene(
            three_d,
            vec![at(
                40.0,
                10.0,
                layer(row((0..10).map(|i| {
                    block(
                        6.0,
                        40.0,
                        [
                            Color::from_rgb8(37, 167, 137),
                            Color::from_rgb8(211, 53, 99),
                        ][i % 2],
                    )
                })))
                .filter_quality(FilterQuality::Bilinear)
                .filter(blur(2.0))
                .translate(Vector::new(0.5, 0.75)),
            )],
        ),
    ]
    .into()
}

/// How far a case may differ from flat: by its control — the same plane
/// feature with no backdrop filter at all — which shows the context's own
/// compositing, not a backdrop's.
#[derive(Clone, Copy)]
enum Control {
    /// Exactly alike.
    None,
    /// Rounding: anywhere, by no more than the control, itself within a
    /// step. Both software paths round each plane's blend to 8 bits to
    /// nearest (`context::rasterise` since D59), but an exact half step (an
    /// odd colour at half opacity) the context rounds up and the flat path
    /// decides by its own arithmetic (D61, `tests/context_rounding.rs`) — at
    /// pixels that depend on the colours, so not the control's. Measured on
    /// tiny-skia: 1 step (1680 px of the opacity control; 34 px of the
    /// corners control, where the corner's coverage is also taken at four
    /// samples); wgpu exact.
    Rounding(Build),
    /// A plane's edges and resampling: on the pixels where the first
    /// control (opaque) differs, by no more than it; elsewhere by no more
    /// than the second (a smooth picture) differs anywhere. The context covers a pixel by four samples, the flat path
    /// analytically (docs/known-issues.md, "a context plane against the same
    /// plane drawn flat"); and a plane at a fractional place is resampled
    /// by the context's arithmetic, not the flat composite's (measured on
    /// NVIDIA: 1 step at 39 px of the smooth control; llvmpipe 2 steps at
    /// 1647 px; tiny-skia exact).
    Edges(Build, Build),
}

const NAMED_IN_CONTEXT: &str = "named in the context (finding 8)";

/// Every case of the matrix.
const CASES: &[(&str, Build, Control)] = &[
    ("shadow right (finding 5)", shadow_right, Control::None),
    ("shadow left (finding 5)", shadow_left, Control::None),
    ("two inverts (finding 6)", two_inverts, Control::None),
    (
        "invert by filter (finding 7)",
        invert_twice_by_filter,
        Control::None,
    ),
    ("named invert (finding 8)", named_invert, Control::None),
    (
        "named mirror blur (finding 8)",
        named_mirror_blur,
        Control::None,
    ),
    (NAMED_IN_CONTEXT, named_in_context, Control::None),
    (
        "named, fractional (finding 8, D5)",
        named_fractional,
        Control::Edges(fractional_control, fractional_smooth_control),
    ),
    ("root's backdrop (finding 9)", root_backdrop, Control::None),
    (
        "root's named backdrop (finding 9)",
        root_named_backdrop,
        Control::None,
    ),
    (
        "root's backdrop and a pane",
        root_backdrop_and_pane,
        Control::None,
    ),
    ("invert, mirrored", invert_mirror, Control::None),
    ("blur, mirrored", blur_mirror, Control::None),
    ("blur, surrounding", blur_surrounding, Control::None),
    (
        "backdrop and a blur filter",
        backdrop_and_blur_filter,
        Control::None,
    ),
    ("corners", corners, Control::Rounding(corners_control)),
    (
        "opacity",
        opacity,
        Control::Rounding(opaque_opacity_control),
    ),
    ("blur over an invert", blur_over_invert, Control::None),
    (
        "opacity, translucent, no backdrop",
        opacity_control,
        Control::None,
    ),
    (
        "glass over a backdrop pane (the class of finding 6)",
        glass_over_backdrop_pane,
        Control::None,
    ),
];

/// Named reads use completed snapshots even inside the same context
/// (D19/D20). The first read is transparent, and the next boundary
/// publishes the source that was drawn in the first frame.
const SNAPSHOT_READS: &[&str] = &[
    "named invert (finding 8)",
    "named mirror blur (finding 8)",
    NAMED_IN_CONTEXT,
    "named, fractional (finding 8, D5)",
    "root's named backdrop (finding 9)",
    "glass over a backdrop pane (the class of finding 6)",
];

/// Every pixel of the same-context case: the live opaque stripes remain on
/// frame zero, then the pane inverts the prior completed opaque stripe
/// snapshot inside its exact 40..100 × 10..50 authored bounds.
fn assert_named_context_frames(shots: &[Vec<u8>], three_d: bool, failures: &mut Vec<String>) {
    for (frame, actual) in shots.iter().enumerate() {
        let expected: Vec<_> = (0..SIZE.height as u32)
            .flat_map(|y| {
                (0..WIDTH).flat_map(move |x| {
                    let stripe = STRIPE_COLOURS[(x / 6) as usize % STRIPE_COLOURS.len()];
                    let colour = if frame != 0 && (40..100).contains(&x) && (10..50).contains(&y) {
                        stripe.map(|channel| 255 - channel)
                    } else {
                        stripe
                    };
                    [colour[0], colour[1], colour[2], 255]
                })
            })
            .collect();
        assert_eq!(
            actual.len(),
            expected.len(),
            "{NAMED_IN_CONTEXT}, frame {frame}"
        );
        let (diff, pixels, first) = worst(&expected, actual);
        if diff != 0 {
            failures.push(format!(
                "{NAMED_IN_CONTEXT} (3D {three_d}): frame {frame} differs from its authored epoch by {diff} at {pixels} px, first at {first:?}"
            ));
        }
    }
}

/// The case's first and last frames, flat or in 3D, after checking every
/// frame equals the first — for a snapshot read (`snapshot`), every frame
/// from the second equals the second.
fn picture(
    renderer: fn() -> Renderer,
    build: Build,
    three_d: bool,
    failures: &mut Vec<String>,
    name: &str,
    snapshot: bool,
) -> (Vec<u8>, Vec<u8>) {
    let named = TextureCache::new();
    let (shots, blurs) = frames(&mut renderer(), &|| build(three_d, &named), Color::WHITE);
    if name == NAMED_IN_CONTEXT {
        assert_named_context_frames(&shots, three_d, failures);
    }
    if blurs != 0 {
        failures.push(format!(
            "{name} (3D {three_d}): {blurs} glass blurs at rest"
        ));
    }
    let settled = usize::from(snapshot);
    for (frame, shot) in shots.iter().enumerate().skip(settled + 1) {
        let (diff, pixels, first) = worst(&shots[settled], shot);
        if diff != 0 {
            failures.push(format!(
                "{name} (3D {three_d}): frame {frame} differs from frame {settled} by {diff} at {pixels} px, first at {first:?}"
            ));
        }
    }
    (
        shots.first().cloned().unwrap_or_default(),
        shots.last().cloned().unwrap_or_default(),
    )
}

/// The colours each finding's scene must show, flat and in 3D.
fn assert_findings(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    let mut check = |name: &str, build: Build, points: &[((u32, u32), [u8; 3])]| {
        for three_d in [false, true] {
            let (_, shot) = picture(renderer, build, three_d, &mut Vec::new(), name, false);
            for &((x, y), want) in points {
                let got = pixel(&shot, x, y);
                if got != want {
                    failures.push(format!(
                        "{name} (3D {three_d}): ({x}, {y}) is {got:?}, want {want:?}"
                    ));
                }
            }
        }
    };
    let inverted = BACKGROUND.map(|c| 255 - c);
    let blue = [0, 0, 255];
    let white = [255, 255, 255];
    // 5: the shadow at x 50–55 (and none left of it in the pane).
    check(
        "shadow right",
        shadow_right,
        &[((52, 30), blue), ((45, 30), white), ((32, 30), [0, 0, 0])],
    );
    check(
        "shadow left",
        shadow_left,
        &[((67, 30), blue), ((75, 30), white), ((87, 30), [0, 0, 0])],
    );
    // 6: once inverted where one pane lies, twice where both do.
    check(
        "two inverts",
        two_inverts,
        &[
            ((30, 15), inverted),
            ((80, 35), BACKGROUND),
            ((120, 40), inverted),
        ],
    );
    // 7: the filter inverts the inverted backdrop back.
    check(
        "invert by filter",
        invert_twice_by_filter,
        &[((70, 30), BACKGROUND), ((20, 30), BACKGROUND)],
    );
    // 8: the named background inverted under the pane.
    check(
        "named invert",
        named_invert,
        &[((70, 30), inverted), ((20, 30), BACKGROUND)],
    );
    // 9: the root's own backdrop inverted under it, its member over it.
    check(
        "root's backdrop",
        root_backdrop,
        &[
            ((100, 40), inverted),
            ((20, 30), BACKGROUND),
            ((60, 30), [20, 120, 60]),
        ],
    );
    for failure in &failures {
        println!("{failure}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

/// Each case flat and in 3D, alike; every frame like the first.
fn assert_three_d_matches_flat(renderer: fn() -> Renderer) {
    let mut failures = Vec::new();
    for (name, build, control) in CASES {
        let snapshot = SNAPSHOT_READS.contains(name);
        let (flat_first, flat) = picture(renderer, *build, false, &mut failures, name, snapshot);
        let (three_d_first, three_d) =
            picture(renderer, *build, true, &mut failures, name, snapshot);
        // A snapshot read's first frame (transparent, D19) agrees too.
        if snapshot {
            let (diff, pixels, first) = worst(&flat_first, &three_d_first);
            println!("{name}: frame 0, 3D differs from flat by {diff} at {pixels} px");
            if diff != 0 {
                failures.push(format!(
                    "{name}: frame 0, 3D differs from flat by {diff} at {pixels} px, first at {first:?}"
                ));
            }
        }
        let (diff, pixels, first) = worst(&flat, &three_d);
        println!("{name}: 3D differs from flat by {diff} at {pixels} px (first {first:?})");
        // The control's difference: by pixel, and its worst.
        let measured = |control: Build, failures: &mut Vec<String>| {
            let (_, flat) = picture(renderer, control, false, failures, name, false);
            let (_, three_d) = picture(renderer, control, true, failures, name, false);
            let (diff, pixels, first) = worst(&flat, &three_d);
            println!(
                "{name}, control (no backdrop): 3D differs from flat by {diff} at {pixels} px \
                 (first {first:?})"
            );
            let differs: Vec<u8> = flat
                .chunks(4)
                .zip(three_d.chunks(4))
                .map(|(a, b)| {
                    a.iter()
                        .zip(b)
                        .map(|(a, b)| a.abs_diff(*b))
                        .max()
                        .unwrap_or(0)
                })
                .collect();
            (differs, diff)
        };
        match control {
            Control::None => {
                if diff != 0 {
                    failures.push(format!(
                        "{name}: 3D differs from flat by {diff} at {pixels} px, first at {first:?}"
                    ));
                }
            }
            Control::Rounding(control) => {
                let (_, allowed) = measured(*control, &mut failures);
                if allowed > 1 || diff > allowed {
                    failures.push(format!(
                        "{name}: 3D differs from flat by {diff}, its control by {allowed} \
                         (rounding: at most a step); {pixels} px, first at {first:?}"
                    ));
                }
            }
            Control::Edges(edges, smooth) => {
                let (differs, allowed) = measured(*edges, &mut failures);
                let mask: Vec<bool> = differs.iter().map(|d| *d > 0).collect();
                // Not bounded here: the context's own divergence from flat
                // (2 steps on llvmpipe, docs/known-issues.md), which the
                // backdrop must not add to.
                let (_, rounding) = measured(*smooth, &mut failures);
                let (mut off, mut on) = (0_u8, 0_u8);
                for (index, (a, b)) in flat.chunks(4).zip(three_d.chunks(4)).enumerate() {
                    let d = a
                        .iter()
                        .zip(b)
                        .map(|(a, b)| a.abs_diff(*b))
                        .max()
                        .unwrap_or(0);
                    if mask[index] {
                        on = on.max(d);
                    } else {
                        off = off.max(d);
                    }
                }
                println!(
                    "{name}: {off} steps off the control's edges (its rounding {rounding}), \
                     {on} on them (the control {allowed})"
                );
                if off > rounding || on > allowed {
                    failures.push(format!(
                        "{name}: 3D differs from flat by {off} off the control's edges (its \
                         rounding {rounding}), {on} on them (the control {allowed}); first at \
                         {first:?}"
                    ));
                }
            }
        }
    }
    for failure in &failures {
        println!("{failure}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

#[test]
fn findings_draw_their_colours() {
    assert_findings(headless_tiny_skia);
}

#[test]
fn rooted_surrounding_shadows_do_not_read_the_output_clear() {
    let shadows: [(Build, u32, u32, u32); 2] =
        [(shadow_right, 52, 45, 32), (shadow_left, 67, 75, 87)];
    let mut failures = Vec::new();
    for (build, shadow_x, empty_x, stripe_x) in shadows {
        for three_d in [false, true] {
            for (clear, empty) in [
                (Color::TRANSPARENT, [0, 0, 0]),
                (Color::WHITE, [255, 255, 255]),
            ] {
                let named = TextureCache::new();
                let mut renderer = headless_tiny_skia();
                let (shots, _) = frames(&mut renderer, &|| build(three_d, &named), clear);
                for (frame, shot) in shots.iter().enumerate() {
                    for (x, expected) in [
                        (shadow_x, [0, 0, 255]),
                        (empty_x, empty),
                        (stripe_x, [0, 0, 0]),
                    ] {
                        let actual = pixel(shot, x, 30);
                        if actual != expected {
                            failures.push(format!(
                                "x={x}, 3D={three_d}, clear={clear:?}, frame={frame}: {actual:?} != {expected:?}"
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn scoped_shadow_and_nested_readers(three_d: bool) -> El<'static> {
    scene(
        three_d,
        vec![
            block(SIZE.width, SIZE.height, Color::TRANSPARENT),
            at(30., 0., block(5., SIZE.height, Color::BLACK)),
            at(
                40.,
                0.,
                pane(40., SIZE.height, Color::TRANSPARENT, shadow(20.))
                    .backdrop(Backdrop::root().edge(BackdropEdge::Surrounding)),
            ),
            at(100., 0., block(60., SIZE.height, rgb(BACKGROUND))),
            at(
                100.,
                0.,
                pane(40., SIZE.height, Color::TRANSPARENT, invert()),
            ),
            at(
                120.,
                0.,
                pane(35., SIZE.height, Color::TRANSPARENT, invert()),
            ),
        ],
    )
}

fn assert_authored_root_after_stock_underlay(make_renderer: fn() -> Renderer) {
    let green = [0, 255, 0];
    let inverted = BACKGROUND.map(|channel| 255 - channel);
    let samples = [
        (12, green),       // only outside stock content
        (32, [0, 0, 0]),   // the authored stripe
        (45, green),       // transparent scope over outside stock content
        (52, [0, 0, 255]), // the stripe's blue shadow, without the green source
        (110, inverted),   // first reader only
        (130, BACKGROUND), // the second reader inverts the first reader's F
        (150, inverted),   // second reader only, over the authored red source
        (158, BACKGROUND), // outside both invert readers
    ];
    let mut failures = Vec::new();
    for three_d in [false, true] {
        for clear in [Color::TRANSPARENT, Color::WHITE] {
            let mut renderer = make_renderer();
            let root = || -> El<'static> {
                // A stock container draws its background before visiting
                // the authored luminate subtree, after UserInterface::draw resets.
                iced::widget::container(scoped_shadow_and_nested_readers(three_d))
                    .width(SIZE.width)
                    .height(SIZE.height)
                    .style(move |_| {
                        iced::widget::container::Style::default().background(rgb(green))
                    })
                    .into()
            };
            let (shots, _) = frames(&mut renderer, &root, clear);
            for (frame, shot) in shots.iter().enumerate() {
                for (x, expected) in samples {
                    let actual = pixel(shot, x, 30);
                    if actual != expected {
                        failures.push(format!(
                            "x={x}, 3D={three_d}, clear={clear:?}, frame={frame}: {actual:?} != {expected:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn authored_root_after_stock_underlay() {
    assert_authored_root_after_stock_underlay(headless_tiny_skia);
}

fn authored_root_crosses_a_live_member(live: &TextureCache) -> El<'static> {
    let shadow = |offset| {
        pane(20., SIZE.height, Color::TRANSPARENT, shadow(offset))
            .backdrop(Backdrop::root().edge(BackdropEdge::Surrounding))
    };
    let authored = scene(
        false,
        vec![
            block(SIZE.width, SIZE.height, Color::TRANSPARENT),
            at(30., 0., block(5., SIZE.height, Color::BLACK)),
            at(40., 0., shadow(20.)),
            at(
                85.,
                0.,
                Layer::with_cache(live.clone(), block(5., SIZE.height, Color::BLACK))
                    .live_at_rest(true),
            ),
            at(60., 0., shadow(-20.)),
        ],
    );
    iced::widget::container(authored)
        .width(SIZE.width)
        .height(SIZE.height)
        .style(|_| {
            iced::widget::container::Style::default().background(Color::from_rgb8(0, 255, 0))
        })
        .into()
}

fn assert_authored_root_crosses_a_live_stock_segment(
    make_renderer: fn() -> Renderer,
) -> Vec<Vec<u8>> {
    let live = TextureCache::new();
    let (shots, _) = frames(
        &mut make_renderer(),
        &|| authored_root_crosses_a_live_member(&live),
        Color::WHITE,
    );
    assert_eq!(
        live.record_count(),
        0,
        "the stripe was replayed live without a texture"
    );
    let mut failures = Vec::new();
    for (frame, shot) in shots.iter().enumerate() {
        for (x, expected) in [
            (32, [0, 0, 0]),
            (52, [0, 0, 255]),
            (61, [0, 255, 0]),
            (67, [0, 0, 255]),
            (87, [0, 0, 0]),
        ] {
            let actual = pixel(shot, x, 30);
            if actual != expected {
                failures.push(format!("frame={frame}, x={x}: {actual:?} != {expected:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    shots
}

#[test]
fn authored_root_crosses_a_live_stock_segment() {
    let _ = assert_authored_root_crosses_a_live_stock_segment(headless_tiny_skia);
}

#[test]
fn three_d_draws_as_flat() {
    assert_three_d_matches_flat(headless_tiny_skia);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    /// Tests here whose GPU renderer uses more than the default video memory.
    const GPU_MIB: &[(&str, u64)] = &[];

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 160, || {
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
    fn gpu_findings_draw_their_colours() {
        assert_findings(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_authored_root_after_stock_underlay() {
        assert_authored_root_after_stock_underlay(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_authored_root_crosses_a_live_stock_segment() {
        let _ = assert_authored_root_crosses_a_live_stock_segment(headless_wgpu);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_authored_stock_history_is_exact_under_bounded_glass_and_allocation() {
        use iced_texture_cache::testing;
        struct RestoredLimits(Option<u32>, Option<u32>);
        impl Drop for RestoredLimits {
            fn drop(&mut self) {
                testing::force_glass_tiles(self.0);
                testing::simulate_max_texture_size(self.1);
            }
        }
        let _restore = RestoredLimits(
            testing::force_glass_tiles_setting(),
            testing::simulated_max_texture_size(),
        );
        testing::force_glass_tiles(None);
        testing::simulate_max_texture_size(None);
        let full = assert_authored_root_crosses_a_live_stock_segment(headless_wgpu);
        for (glass, allocation) in [(Some(64), None), (None, Some(96)), (Some(64), Some(96))] {
            testing::force_glass_tiles(glass);
            testing::simulate_max_texture_size(allocation);
            let (opening, bounded, replay, copied) = testing::authored_scope_history_metrics();
            let partitioned = assert_authored_root_crosses_a_live_stock_segment(headless_wgpu);
            assert_eq!(
                partitioned, full,
                "glass={glass:?}, allocation={allocation:?}"
            );
            let (end_opening, end_bounded, end_replay, end_copied) =
                testing::authored_scope_history_metrics();
            assert_eq!(
                (
                    end_opening - opening,
                    end_bounded - bounded,
                    end_replay - replay
                ),
                (4, 4, 4)
            );
            assert!(
                end_copied > copied,
                "both physical histories traverse native storage tiles"
            );
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_three_d_draws_as_flat() {
        assert_three_d_matches_flat(headless_wgpu);
    }
}
