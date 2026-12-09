//! Layers end to end: member layers composited separately from their
//! parent's own plane (M3). Rendered headless and read back pixel by pixel.
//!
//! Every assertion runs on the software backend. The same assertions run on
//! wgpu in the `#[ignore]`d `gpu` module; run them with
//! `cargo test -p iced_texture_cache --test it -- --include-ignored scene::layers::`.
#![cfg(feature = "tiny-skia")]

use luminate_testkit::space;
use luminate_testkit::tolerance::{
    CATEGORY, CROSS_BACKEND, EXACT, GPU_VS_REFERENCE, ROUNDING, Tolerance,
};

use space::{Space, clip, opaque_over};
use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::container;
use iced::widget::mouse_area;
use iced::{Color, Degrees, Event, Rectangle, Size, Vector, mouse, window};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::transform::scene::{BackfaceVisibility, TransformStyle};
use iced_texture_cache::{Layer, Renderer, TextureCache, layer};

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const FRAME: Duration = Duration::from_millis(16);
const WINDOW: Size = Size::new(100.0, 80.0);

type El<'a> = iced_texture_cache::Element<'a, Message>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Message {
    Red,
    Blue,
}

struct Harness {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Harness {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    /// One frame; returns the screenshot at scale 1.
    fn frame<'a>(&mut self, root: impl Into<El<'a>>) -> Vec<u8> {
        self.run(root, mouse::Cursor::Unavailable, &[]).0
    }

    /// One frame with `events` after its redraw, at `cursor`; returns the
    /// screenshot and what was published.
    fn run<'a>(
        &mut self,
        root: impl Into<El<'a>>,
        cursor: mouse::Cursor,
        events: &[Event],
    ) -> (Vec<u8>, Vec<Message>) {
        self.now += FRAME;
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, Message, iced::Theme, Renderer> =
            UserInterface::build(root, WINDOW, cache, &mut self.renderer);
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
        self.renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            cursor,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
        (
            self.renderer.screenshot(physical, 1.0, Color::WHITE),
            messages,
        )
    }

    /// Draws `root` a few frames with the pointer at `at`, then clicks there;
    /// returns what was published.
    fn click<'a>(&mut self, root: impl Fn() -> El<'a>, at: iced::Point) -> Vec<Message> {
        let cursor = mouse::Cursor::Available(at);
        for _ in 0..3 {
            let _ = self.run(
                root(),
                cursor,
                &[Event::Mouse(mouse::Event::CursorMoved { position: at })],
            );
        }
        let mut published = self
            .run(
                root(),
                cursor,
                &[Event::Mouse(mouse::Event::ButtonPressed(
                    mouse::Button::Left,
                ))],
            )
            .1;
        published.extend(
            self.run(
                root(),
                cursor,
                &[Event::Mouse(mouse::Event::ButtonReleased(
                    mouse::Button::Left,
                ))],
            )
            .1,
        );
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

fn block(size: f32, colour: Color) -> El<'static> {
    shape().width(size).height(size).fill(colour).into()
}

/// A blue 100×40 band with a red 20×20 member over its left end, moved
/// right by `dx`; the whole parent optionally faded or turned.
fn scene<'a>(outer: &TextureCache, inner: &TextureCache, dx: f32, opacity: f32) -> El<'a> {
    Layer::with_cache(
        outer.clone(),
        stack![
            shape().width(100.0).height(40.0).fill(BLUE),
            Layer::with_cache(inner.clone(), block(20.0, RED)).translate(Vector::new(dx, 0.0)),
        ],
    )
    .opacity(opacity)
    .into()
}

/// Whether `got`'s colour channels are within `tolerance` of `want`.
fn close(got: [u8; 4], want: [u8; 3], tolerance: Tolerance) -> bool {
    tolerance.holds_px(&got[..3], &want)
}

/// An opaque fill's interior against its colour, on either backend (also
/// where the plane is resampled: a constant colour resamples to itself, up
/// to the store's rounding).
const FILL: Tolerance = GPU_VS_REFERENCE
    .because("an opaque fill's interior against its colour: <= 2 levels (rounding)");

/// A plane turned in 3D, against its fill colour: a filtered pixel.
const TURNED: Tolerance = CROSS_BACKEND
    .because("a plane resampled in 3D against its fill colour: filtered pixel, <= 8 levels");

/// Whether `got` is, channel by channel, a store of the opaque `colour`
/// drawn with `weight` over the opaque `under` in `space` (wgpu blends
/// in linear light, tiny-skia in encoded bytes; `space::composite`).
fn holds_over(space: Space, got: [u8; 4], colour: [u8; 3], weight: f64, under: [u8; 3]) -> bool {
    (0..3).all(|i| {
        let (lo, hi) = opaque_over(space, colour[i], weight, under[i]);
        (lo..=hi).contains(&got[i])
    })
}

/// What `holds_over` accepts, for a message.
fn over_range(space: Space, colour: [u8; 3], weight: f64, under: [u8; 3]) -> [(u8, u8); 3] {
    std::array::from_fn(|i| opaque_over(space, colour[i], weight, under[i]))
}

// --- the assertions, each run on both backends ----------------------------

/// A member moves without re-recording anything, and is drawn where it went
/// over its parent's plane.
fn assert_a_member_moves_without_re_recording(renderer: Renderer) {
    let (outer, inner) = (TextureCache::new(), TextureCache::new());
    let mut harness = Harness::new(renderer);
    let _ = harness.frame(scene(&outer, &inner, 0.0, 1.0));
    let _ = harness.frame(scene(&outer, &inner, 0.0, 1.0));
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = harness.frame(scene(&outer, &inner, 50.0, 1.0));
    }
    assert_eq!((outer.record_count(), inner.record_count()), (1, 1));
    assert!(
        close(pixel(&shot, 60, 10), [255, 0, 0], FILL),
        "{:?}",
        pixel(&shot, 60, 10)
    );
    assert!(
        close(pixel(&shot, 10, 10), [0, 0, 255], FILL),
        "{:?}",
        pixel(&shot, 10, 10)
    );
}

/// A faded parent composites its member with its own plane, once: the member
/// shows as red at half opacity over white, and nothing re-records when it
/// moves. Exact in the backend's own space: the group's surface holds the
/// opaque red and blue exactly, its composite at ½ stores once.
fn assert_a_faded_parent_groups_its_member(renderer: Renderer) {
    let (outer, inner) = (TextureCache::new(), TextureCache::new());
    let space = Space::of(&renderer);
    let mut harness = Harness::new(renderer);
    let _ = harness.frame(scene(&outer, &inner, 0.0, 0.5));
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = harness.frame(scene(&outer, &inner, 50.0, 0.5));
    }
    assert_eq!((outer.record_count(), inner.record_count()), (1, 1));
    for ((x, y), colour) in [((60, 10), [255, 0, 0]), ((10, 10), [0, 0, 255])] {
        assert!(
            holds_over(space, pixel(&shot, x, y), colour, 0.5, [255; 3]),
            "({x}, {y}) {:?}, want {:?} ({space:?})",
            pixel(&shot, x, y),
            over_range(space, colour, 0.5, [255; 3])
        );
    }
}

/// Under a rotation a member turns with its parent: the member at the
/// top-right of a 60×60 parent lands at its bottom-right after a quarter
/// turn.
fn assert_a_member_turns_with_its_parent(renderer: Renderer) {
    let (outer, inner) = (TextureCache::new(), TextureCache::new());
    let view = || -> El<'_> {
        Layer::with_cache(
            outer.clone(),
            stack![
                shape().width(60.0).height(60.0).fill(BLUE),
                container(Layer::with_cache(inner.clone(), block(20.0, RED)))
                    .padding(iced::Padding::default().left(40.0)),
            ],
        )
        .transform(TransformList::new().rotate(Degrees(90.0)))
        .into()
    };
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view());
    assert!(
        close(pixel(&shot, 50, 50), [255, 0, 0], FILL),
        "{:?}",
        pixel(&shot, 50, 50)
    );
    assert!(
        close(pixel(&shot, 50, 10), [0, 0, 255], FILL),
        "{:?}",
        pixel(&shot, 50, 10)
    );
}

// --- 3D rendering contexts (M4) -------------------------------------------

/// Two 60×60 cards centred in an 80×80 layer, turned about the vertical axis
/// in opposite directions under a perspective of 200 px: they cross along
/// the vertical line through the centre (40, 40). Each card publishes its
/// colour when pressed.
fn crossing(style: TransformStyle) -> El<'static> {
    let card = |colour: Color, turn: f32, message: Message| -> El<'static> {
        container(
            layer(mouse_area(block(60.0, colour)).on_press(message))
                .transform(TransformList::new().rotate_y(Degrees(turn))),
        )
        .padding(10)
        .into()
    };
    layer(stack![
        shape().width(80.0).height(80.0).fill(Color::TRANSPARENT),
        card(RED, 40.0, Message::Red),
        card(BLUE, -40.0, Message::Blue),
    ])
    .perspective(200.0)
    .transform_style(style)
    .into()
}

/// Flat, the later card covers the earlier one wherever they overlap; kept
/// in 3D, each is in front on its own side of the line where they cross.
fn assert_crossing_planes_cut_each_other(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let flat = harness.frame(crossing(TransformStyle::Flat));
    let (left, right) = ((28, 40), (52, 40));
    assert!(
        close(pixel(&flat, left.0, left.1), [0, 0, 255], TURNED),
        "{:?}",
        pixel(&flat, left.0, left.1)
    );

    let mut harness = Harness::new(harness.renderer);
    let shot = harness.frame(crossing(TransformStyle::Preserve3d));
    let (l, r) = (pixel(&shot, left.0, left.1), pixel(&shot, right.0, right.1));
    // `rotateY` turns a positive angle's right edge away from the viewer:
    // the red card is nearer on the left, the blue one on the right.
    assert!(close(l, [255, 0, 0], TURNED), "left {l:?}");
    assert!(close(r, [0, 0, 255], TURNED), "right {r:?}");
}

/// Along the line where the cards cross and across every seam of the
/// pieces they are cut into, nothing of the background shows through: each
/// pixel is red, blue or a blend of the two, fully opaque.
fn assert_no_crack_along_the_cut(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(crossing(TransformStyle::Preserve3d));
    for y in 24..56 {
        for x in 30..50 {
            let p = pixel(&shot, x, y);
            assert!(
                p[1] <= 8 && u16::from(p[0]) + u16::from(p[2]) >= 247,
                "({x}, {y}) shows the background: {p:?}"
            );
        }
    }
}

/// A pointer on either side of the crossing presses the card in front
/// there, by the order the context is drawn in.
fn assert_the_card_in_front_takes_the_click(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let view = || crossing(TransformStyle::Preserve3d);
    assert_eq!(
        harness.click(view, iced::Point::new(28.5, 40.5)),
        vec![Message::Red]
    );
    assert_eq!(
        harness.click(view, iced::Point::new(52.5, 40.5)),
        vec![Message::Blue]
    );
}

/// A half-transparent card nearer the viewer blends over an opaque one
/// behind it, whatever their order in the tree: exactly red at ½ over blue
/// in the backend's own space.
fn assert_translucent_planes_blend_by_depth(renderer: Renderer) {
    let card = |colour: Color, depth: f32, opacity: f32| -> El<'static> {
        layer(block(40.0, colour))
            .transform(TransformList::new().translate_z(depth))
            .opacity(opacity)
            .into()
    };
    let view = layer(container(stack![card(RED, 20.0, 0.5), card(BLUE, -20.0, 1.0)]).padding(20))
        .perspective(400.0)
        .transform_style(TransformStyle::Preserve3d);
    let space = Space::of(&renderer);
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view);
    let p = pixel(&shot, 40, 40);
    assert!(
        holds_over(space, p, [255, 0, 0], 0.5, [0, 0, 255]),
        "{p:?}, want {:?} ({space:?})",
        over_range(space, [255, 0, 0], 0.5, [0, 0, 255])
    );
}

/// A card turned to show its back is not drawn, nor hit, when its back is
/// hidden.
fn assert_a_hidden_back_is_neither_drawn_nor_hit(renderer: Renderer) {
    let view = || -> El<'static> {
        layer(
            container(
                layer(mouse_area(block(40.0, RED)).on_press(Message::Red))
                    .transform(TransformList::new().rotate_y(Degrees(180.0)))
                    .backface_visibility(BackfaceVisibility::Hidden),
            )
            .padding(20),
        )
        .transform_style(TransformStyle::Preserve3d)
        .into()
    };
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view());
    assert!(
        close(pixel(&shot, 40, 40), [255, 255, 255], FILL),
        "{:?}",
        pixel(&shot, 40, 40)
    );
    assert_eq!(harness.click(view, iced::Point::new(40.5, 40.5)), vec![]);
}

/// A layer's perspective foreshortens its flat members too: a card turned
/// about the vertical axis has its near edge taller than its far one.
fn assert_perspective_foreshortens_a_flat_member(renderer: Renderer) {
    let view = layer(
        container(layer(block(40.0, RED)).transform(TransformList::new().rotate_y(Degrees(40.0))))
            .padding(20),
    )
    .perspective(100.0);
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view);
    let height = |x: u32| (0..80).filter(|y| pixel(&shot, x, *y)[1] < 128).count();
    let (near, far) = (height(25), height(54));
    assert!(near > far + 6, "near {near}, far {far}");
}

/// Two 30×60 panels folded like a book's open pages about the edge they
/// share, at `x = 10 + left + 30`.
fn folded(left: f32) -> El<'static> {
    use iced_texture_cache::transform::{Offset, TransformOrigin};
    let panel = |colour: Color, turn: f32, hinge: f32| -> El<'static> {
        layer(shape().width(30.0).height(60.0).fill(colour))
            .transform(TransformList::new().rotate_y(Degrees(turn)))
            .transform_origin(TransformOrigin::new(
                Offset::with_fraction(hinge),
                Offset::with_fraction(0.5),
            ))
            .into()
    };
    layer(
        container(iced::widget::row![
            panel(RED, 35.0, 1.0),
            panel(BLUE, -35.0, 0.0)
        ])
        .padding(iced::Padding::default().left(10.0 + left).top(10.0)),
    )
    .perspective(150.0)
    .transform_style(TransformStyle::Preserve3d)
    .into()
}

/// Two planes meeting along an edge each anti-alias it on their own (their
/// edges are `Original`, not cuts of one plane), as browsers do: on a
/// pixel boundary nothing shows between them (within 8 levels: two ramps
/// rounding), and across a pixel at most a quarter of the background shows
/// (`(1 - a)·a` at `a = ½`), stated in the backend's own space (within 8
/// levels).
fn assert_no_seam_along_a_shared_edge(renderer: Renderer) {
    let space = Space::of(&renderer);
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(folded(0.0));
    for y in 15..65 {
        for x in 38..42 {
            let p = pixel(&shot, x, y);
            assert!(
                p[1] <= 8 && u16::from(p[0]) + u16::from(p[2]) >= 247,
                "({x}, {y}) shows the background: {p:?}"
            );
        }
    }
    // The fold at x = 40.5, through the middle of column 40.
    let shot = harness.frame(folded(0.5));
    let quarter = space.over(255, 0.25, 0) + 8.0;
    for y in 15..65 {
        let p = pixel(&shot, 40, y);
        assert!(
            f64::from(p[1]) <= quarter,
            "(40, {y}) shows more than a quarter of the background: {p:?}"
        );
    }
}

/// Crossing planes split cleanly along their intersection line, showing both
/// cards on their respective front sides with no crack between them.
fn assert_the_crossing_line_is_anti_aliased(renderer: Renderer) {
    // One card also tilted about the horizontal axis, so the line where
    // they cross is slanted rather than on a pixel boundary.
    let card = |colour: Color, list: TransformList| -> El<'static> {
        container(layer(block(60.0, colour)).transform(list))
            .padding(10)
            .into()
    };
    let view = layer(stack![
        shape().width(80.0).height(80.0).fill(Color::TRANSPARENT),
        card(
            RED,
            TransformList::new()
                .rotate_y(Degrees(40.0))
                .rotate_x(Degrees(20.0))
        ),
        card(BLUE, TransformList::new().rotate_y(Degrees(-40.0))),
    ])
    .perspective(200.0)
    .transform_style(TransformStyle::Preserve3d);
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view);
    let mut reds = 0usize;
    let mut blues = 0usize;
    let mut cracks = 0usize;
    for y in 15..65 {
        for x in 25..56 {
            let p = pixel(&shot, x, y);
            if p[0] > 200 && p[2] < 50 {
                reds += 1;
            } else if p[2] > 200 && p[0] < 50 {
                blues += 1;
            } else if p[1] > 200 {
                cracks += 1;
            }
        }
    }
    assert!(
        reds > 100 && blues > 100,
        "both crossing halves visible ({reds} red, {blues} blue)"
    );
    assert_eq!(
        cracks, 0,
        "no white background crack along the crossing cut"
    );
}

/// Planes whose maps overflow `f32`, or that lie wholly behind the eye, take
/// part in a context without harm: nothing non-finite reaches a backend,
/// and the rest is drawn.
fn assert_extreme_planes_are_survived(renderer: Renderer) {
    let view = layer(
        container(stack![
            // Enormous, but finite and behind the red card. (Its depth is
            // known only to its own rounding, so it comes first in painting
            // order, which a tie keeps.)
            layer(block(40.0, BLUE))
                .transform(TransformList::new().translate_z(-50.0).scale(1e30, 1e30)),
            layer(block(40.0, RED)),
            // Past what `f32` holds on screen: it draws nothing.
            layer(block(40.0, BLUE)).transform(TransformList::new().scale(1e38, 1e38)),
            // Wholly behind the eye: it draws nothing.
            layer(block(40.0, BLUE)).transform(TransformList::new().translate_z(500.0)),
        ])
        .padding(20),
    )
    .perspective(100.0)
    .transform_style(TransformStyle::Preserve3d);
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view);
    assert!(
        close(pixel(&shot, 40, 40), [255, 0, 0], TURNED),
        "{:?}",
        pixel(&shot, 40, 40)
    );
}

// --- review of M3/M4 ------------------------------------------------------

fn style_root<'a>(content: impl Into<El<'a>>, style: TransformStyle) -> El<'a> {
    layer(content).transform_style(style).into()
}

/// A member inside a 20 px-high scrollable is clipped to it, in
/// drawing and in hit testing, flat or kept in 3D.
fn assert_a_clip_between_members_applies(renderer: Renderer, style: TransformStyle) {
    let view = || {
        style_root(
            container(
                iced::widget::scrollable(layer(
                    mouse_area(block(60.0, RED)).on_press(Message::Red),
                ))
                .height(20),
            )
            .width(60),
            style,
        )
    };
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view());
    assert!(
        close(pixel(&shot, 10, 10), [255, 0, 0], FILL),
        "{style:?}: {:?}",
        pixel(&shot, 10, 10)
    );
    assert!(
        close(pixel(&shot, 10, 40), [255, 255, 255], FILL),
        "{style:?}: {:?}",
        pixel(&shot, 10, 40)
    );
    assert_eq!(
        harness.click(view, iced::Point::new(10.5, 40.5)),
        vec![],
        "{style:?}"
    );
}

/// Changing a context's perspective inside a faded layer shows
/// the new picture, as a fresh tree does.
fn assert_a_perspective_change_reaches_an_enclosing_surface(renderer: Renderer) {
    let view = |distance: f32| -> El<'static> {
        layer(
            layer(
                container(
                    layer(block(40.0, RED)).transform(TransformList::new().rotate_y(Degrees(50.0))),
                )
                .padding(20),
            )
            .perspective(distance)
            .transform_style(TransformStyle::Preserve3d),
        )
        .opacity(0.5)
        .into()
    };
    let mut harness = Harness::new(renderer);
    let _ = harness.frame(view(400.0));
    let changed = harness.frame(view(70.0));
    let mut fresh = Harness::new(headless_like(&harness));
    let expected = fresh.frame(view(70.0));
    let differing = (0..80u32)
        .flat_map(|y| (0..100u32).map(move |x| (x, y)))
        .filter(|(x, y)| {
            pixel(&changed, *x, *y)
                .iter()
                .zip(pixel(&expected, *x, *y))
                .any(|(a, b)| a.abs_diff(b) > EXACT.levels)
        })
        .count();
    // The same pipeline, retained against fresh: EXACT.
    assert_eq!(
        differing, 0,
        "{differing} pixels show the old perspective ({})",
        EXACT.reason
    );
}

/// A member's morph is drawn inside a 3D context as it is flat.
fn assert_a_morph_survives_a_context(renderer: Renderer, style: TransformStyle) {
    let morph = iced_texture_cache::Morph {
        target: Rectangle::new(iced::Point::new(50.0, 0.0), Size::new(20.0, 20.0)),
        radius: 0.0,
        target_radius: 0.0,
    };
    let view = style_root(
        container(layer(block(40.0, RED)).morph(0.0, morph))
            .width(100)
            .height(60),
        style,
    );
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view);
    assert!(
        close(pixel(&shot, 60, 10), [255, 0, 0], FILL),
        "{style:?}: {:?}",
        pixel(&shot, 60, 10)
    );
    assert!(
        close(pixel(&shot, 10, 30), [255, 255, 255], FILL),
        "{style:?}: {:?}",
        pixel(&shot, 10, 30)
    );
}

/// A parent off screen does not cull a member that is on it.
fn assert_an_offscreen_parent_keeps_its_member(renderer: Renderer) {
    let view =
        layer(container(layer(block(20.0, RED)).translate(Vector::new(100.0, 0.0))).width(20))
            .translate(Vector::new(-60.0, 0.0));
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view);
    assert!(
        close(pixel(&shot, 50, 10), [255, 0, 0], FILL),
        "{:?}",
        pixel(&shot, 50, 10)
    );
}

/// Findings 5–7: one plane drawn through a context matches the same plane
/// drawn flat, pixel for pixel: rounded with oversized asymmetric radii,
/// rounded and translated by half a pixel, and scaled non-uniformly.
fn assert_a_context_plane_matches_a_flat_one(renderer: Renderer, case: usize) {
    let member = || -> El<'static> {
        let card = shape().width(60.0).height(60.0).fill(Color::BLACK);
        match case {
            0 => layer(card)
                .border_radius(iced::border::Radius::from(0.0).top_left(100.0))
                .into(),
            1 => layer(card)
                .border_radius(5.0)
                .translate(Vector::new(0.5, 0.0))
                .into(),
            _ => layer(card)
                .border_radius(8.0)
                .transform(TransformList::new().scale(1.0, 0.3))
                .into(),
        }
    };
    let view = |style| style_root(container(member()).padding(10), style);
    let flat = Harness::new(headless_tiny_skia_or(&renderer)).frame(view(TransformStyle::Flat));
    let mut harness = Harness::new(renderer);
    let context = harness.frame(view(TransformStyle::Preserve3d));
    let mut worst = (0u8, 0u32, 0u32);
    for y in 0..80u32 {
        for x in 0..100u32 {
            let d = pixel(&flat, x, y)
                .iter()
                .zip(pixel(&context, x, y))
                .map(|(a, b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            if d > worst.0 {
                worst = (d, x, y);
            }
        }
    }
    // tiny-skia flat against the renderer's context: CROSS_BACKEND on the
    // anti-aliased edges.
    assert!(
        worst.0 <= CROSS_BACKEND.levels,
        "case {case}: differs by {} at ({}, {}) ({})",
        worst.0,
        worst.1,
        worst.2,
        CROSS_BACKEND.reason
    );
}

/// Glass reads a preserve-3d layer's whole picture.
fn assert_glass_reads_a_context(renderer: Renderer) {
    use iced_texture_cache::frosted;
    let (source, member) = (TextureCache::new(), TextureCache::new());
    let view = || -> El<'_> {
        stack![
            Layer::with_cache(
                source.clone(),
                iced::widget::row![
                    block(40.0, BLUE),
                    Layer::with_cache(member.clone(), block(40.0, RED)),
                ],
            )
            .transform_style(TransformStyle::Preserve3d),
            shape().width(80.0).height(40.0).fill(Color::WHITE),
            frosted(source.clone()).radius(1.0).width(80.0).height(40.0),
        ]
        .into()
    };
    let mut harness = Harness::new(renderer);
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = harness.frame(view());
    }
    let p = pixel(&shot, 60, 20);
    assert!(p[0] > 240 && p[2] < 15, "{p:?}");
}

/// A renderer of the same backend as `harness`'s.
fn headless_like(harness: &Harness) -> Renderer {
    use iced_texture_cache::TextureRenderer as _;
    match harness.renderer.backend() {
        iced_texture_cache::Backend::TinySkia => headless_tiny_skia(),
        _ => gpu::headless_wgpu(),
    }
}

/// A renderer of the same backend as `renderer`.
fn headless_tiny_skia_or(renderer: &Renderer) -> Renderer {
    use iced_texture_cache::TextureRenderer as _;
    match renderer.backend() {
        iced_texture_cache::Backend::TinySkia => headless_tiny_skia(),
        _ => gpu::headless_wgpu(),
    }
}

#[test]
fn review_a_clip_between_members_applies_flat() {
    assert_a_clip_between_members_applies(headless_tiny_skia(), TransformStyle::Flat);
}

#[test]
fn review_a_clip_between_members_applies_in_3d() {
    assert_a_clip_between_members_applies(headless_tiny_skia(), TransformStyle::Preserve3d);
}

#[test]
fn review_a_perspective_change_reaches_an_enclosing_surface() {
    assert_a_perspective_change_reaches_an_enclosing_surface(headless_tiny_skia());
}

#[test]
fn review_a_morph_survives_flat() {
    assert_a_morph_survives_a_context(headless_tiny_skia(), TransformStyle::Flat);
}

#[test]
fn review_a_morph_survives_a_context() {
    assert_a_morph_survives_a_context(headless_tiny_skia(), TransformStyle::Preserve3d);
}

#[test]
fn review_an_offscreen_parent_keeps_its_member() {
    assert_an_offscreen_parent_keeps_its_member(headless_tiny_skia());
}

#[test]
fn review_a_context_plane_matches_a_flat_one_rounded() {
    assert_a_context_plane_matches_a_flat_one(headless_tiny_skia(), 0);
}

#[test]
fn review_a_context_plane_matches_a_flat_one_half_pixel() {
    assert_a_context_plane_matches_a_flat_one(headless_tiny_skia(), 1);
}

#[test]
fn review_a_context_plane_matches_a_flat_one_stretched() {
    assert_a_context_plane_matches_a_flat_one(headless_tiny_skia(), 2);
}

#[test]
fn review_glass_reads_a_context() {
    assert_glass_reads_a_context(headless_tiny_skia());
}

// --- rendering strategies ---------------------------------------------------

/// A member drawn live (`live_at_rest`) keeps no texture: its content is
/// kept as a display list and drawn at its place. Invalidated, it is kept
/// again — reached through its parent, whose own texture is not recorded
/// again.
fn assert_a_live_member_updates_without_its_parent(renderer: Renderer) {
    let (outer, inner) = (TextureCache::new(), TextureCache::new());
    let view = |colour: Color| -> El<'static> {
        Layer::with_cache(
            outer.clone(),
            stack![
                shape().width(100.0).height(40.0).fill(BLUE),
                Layer::with_cache(inner.clone(), block(20.0, colour)).live_at_rest(true),
            ],
        )
        .into()
    };
    let mut harness = Harness::new(renderer);
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = harness.frame(view(RED));
    }
    assert!(
        close(pixel(&shot, 10, 10), [255, 0, 0], FILL),
        "{:?}",
        pixel(&shot, 10, 10)
    );
    assert_eq!(
        (outer.record_count(), inner.record_count()),
        (1, 0),
        "no texture for the live member"
    );

    inner.invalidate();
    for _ in 0..2 {
        shot = harness.frame(view(Color::from_rgb(0.0, 1.0, 0.0)));
    }
    assert!(
        close(pixel(&shot, 10, 10), [0, 255, 0], FILL),
        "{:?}",
        pixel(&shot, 10, 10)
    );
    assert_eq!(
        (outer.record_count(), inner.record_count()),
        (1, 0),
        "its parent is not recorded again"
    );
}

/// A 17 000 px bar, too long for any texture on either backend, inside a
/// layer turned a quarter and moved 40 px right about its top-left corner:
/// it is recorded in tiles of what is visible and drawn turned, a red strip
/// at x = 20..40 down the whole window.
fn assert_a_tiled_member_turns_with_its_parent(renderer: Renderer) {
    use iced_texture_cache::transform::TransformOrigin;
    let view = layer(Layer::with_cache(
        TextureCache::new(),
        shape().width(17_000.0).height(20.0).fill(RED),
    ))
    .transform(
        TransformList::new()
            .translate(40.0, 0.0)
            .rotate(Degrees(90.0)),
    )
    .transform_origin(TransformOrigin::TOP_LEFT);
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view);
    for y in [5, 40, 75] {
        assert!(
            close(pixel(&shot, 30, y), [255, 0, 0], FILL),
            "(30, {y}): {:?}",
            pixel(&shot, 30, y)
        );
    }
    assert!(
        close(pixel(&shot, 60, 40), [255, 255, 255], FILL),
        "{:?}",
        pixel(&shot, 60, 40)
    );
}

/// A tiled member is a plane of a 3D rendering context like any other: in
/// front of a blue card behind it.
fn assert_a_tiled_member_takes_part_in_a_context(renderer: Renderer) {
    let view = layer(stack![
        layer(block(60.0, BLUE)).transform(TransformList::new().translate_z(-10.0)),
        Layer::with_cache(
            TextureCache::new(),
            shape().width(17_000.0).height(20.0).fill(RED)
        )
        .transform(TransformList::new().translate_z(10.0)),
    ])
    .perspective(400.0)
    .transform_style(TransformStyle::Preserve3d);
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view);
    assert!(
        close(pixel(&shot, 30, 10), [255, 0, 0], FILL),
        "{:?}",
        pixel(&shot, 30, 10)
    );
    assert!(
        close(pixel(&shot, 30, 50), [0, 0, 255], FILL),
        "{:?}",
        pixel(&shot, 30, 50)
    );
}

// --- pages on layers ----------------------------------------------------------

/// A layer inside a pager's page, or a content stack's, is a live member:
/// it moves without its page, or the layer around, being recorded again.
fn assert_a_layer_in_a_page_stays_a_member(renderer: Renderer, stack: bool) {
    use iced_texture_cache::pager;
    let (outer, inner) = (TextureCache::new(), TextureCache::new());
    let view = |dx: f32| -> El<'static> {
        let page = || -> El<'static> {
            iced_texture_cache::stack![
                shape().width(100.0).height(40.0).fill(BLUE),
                Layer::with_cache(inner.clone(), block(20.0, RED)).translate(Vector::new(dx, 0.0)),
            ]
            .into()
        };
        let pages: El<'static> = if stack {
            pager([page()]).fixed_layout(true).width(100.0).into()
        } else {
            pager([page()]).width(100.0).into()
        };
        Layer::with_cache(outer.clone(), pages).into()
    };
    let mut harness = Harness::new(renderer);
    let _ = harness.frame(view(0.0));
    let _ = harness.frame(view(0.0));
    let before = (outer.record_count(), inner.record_count());
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = harness.frame(view(50.0));
    }
    assert_eq!(
        (outer.record_count(), inner.record_count()),
        before,
        "stack {stack}"
    );
    assert!(
        close(pixel(&shot, 60, 10), [255, 0, 0], FILL),
        "stack {stack}: {:?}",
        pixel(&shot, 60, 10)
    );
    assert!(
        close(pixel(&shot, 10, 10), [0, 0, 255], FILL),
        "stack {stack}: {:?}",
        pixel(&shot, 10, 10)
    );
}

#[test]
fn pager_element_constructors_composite_the_same_sliding_pages() {
    use iced_texture_cache::{FilterQuality, PixelSnap, pager, testing::texture_count};

    let slide = |direct: bool, snap: PixelSnap, quality: FilterQuality| {
        let motion = iced_animate::Motion::new();
        let view = |current| {
            let page = || stack![block(80.0, BLUE), block(36.0, RED)];
            let pages = pager([page()])
                .pixel_snap(snap)
                .push(page())
                .filter_quality(quality)
                .current(current)
                .motion(motion.clone());
            motion.host(if direct { El::new(pages) } else { pages.into() })
        };
        let mut harness = Harness::new(headless_tiny_skia());
        harness.frame(view(0));
        // The switch is declared in the next frame's build, at that frame's
        // time: every run slides alike, however long it takes.
        iced_animate::testing::declare_at(&motion, Some(harness.now + FRAME));
        let mut shot = Vec::new();
        for _ in 0..4 {
            shot = harness.frame(view(1));
        }
        assert_eq!(texture_count(&harness.renderer), 2);
        shot
    };

    let fractional = slide(false, PixelSnap::Never, FilterQuality::Bilinear);
    let snapped = slide(false, PixelSnap::Always, FilterQuality::Bilinear);
    assert!(
        fractional != snapped,
        "the sampled slide has fractional phase"
    );
    for (snap, quality, expected) in [
        (
            PixelSnap::Never,
            FilterQuality::Bilinear,
            fractional.as_slice(),
        ),
        (
            PixelSnap::Always,
            FilterQuality::Bilinear,
            snapped.as_slice(),
        ),
        (PixelSnap::Never, FilterQuality::Snap, snapped.as_slice()),
    ] {
        let direct = slide(true, snap, quality);
        assert!(
            direct == expected,
            "direct pager differs with {snap:?} and {quality:?}"
        );
    }
}

#[test]
fn a_layer_in_a_pager_page_stays_a_member() {
    assert_a_layer_in_a_page_stays_a_member(headless_tiny_skia(), false);
}

#[test]
fn a_layer_in_a_content_stack_page_stays_a_member() {
    assert_a_layer_in_a_page_stays_a_member(headless_tiny_skia(), true);
}

// --- property tests -----------------------------------------------------------

// A small xorshift generator (the testkit's): reproducible scenes.
use luminate_testkit::rng::xorshift32 as rng;

/// A random scene of two cards in one layer, each turned and moved in the
/// layer's plane, the second inside a clip (a scrollable of random height)
/// and possibly morphed: drawn flat or kept in 3D. With every plane in one
/// plane and in painting order, the two draw and hit alike.
fn random_scene(seed: u32, style: TransformStyle) -> El<'static> {
    let mut next = rng(seed);
    let mut card = |colour: Color, message: Message| -> (f32, f32, f32) {
        let _ = (colour, message);
        (next() * 30.0, next() * 20.0, (next() - 0.5) * 60.0)
    };
    let (ax, ay, aturn) = card(RED, Message::Red);
    let (bx, by, bturn) = card(BLUE, Message::Blue);
    let clip_height = 20.0 + next() * 40.0;
    let morphed = next() > 0.5;
    let first = layer(mouse_area(block(40.0, RED)).on_press(Message::Red)).transform(
        TransformList::new()
            .translate(ax, ay)
            .rotate(Degrees(aturn)),
    );
    let mut second = layer(mouse_area(block(40.0, BLUE)).on_press(Message::Blue)).transform(
        TransformList::new()
            .translate(bx, by)
            .rotate(Degrees(bturn)),
    );
    if morphed {
        second = second.morph(
            0.5,
            iced_texture_cache::Morph {
                target: Rectangle::new(iced::Point::new(30.0, 10.0), Size::new(30.0, 30.0)),
                radius: 0.0,
                target_radius: 0.0,
            },
        );
    }
    layer(stack![
        shape().width(100.0).height(80.0).fill(Color::TRANSPARENT),
        container(first).padding(10),
        container(iced::widget::scrollable(container(second).padding(10)).height(clip_height))
            .padding(iced::Padding::default().left(30.0)),
    ])
    .transform_style(style)
    .into()
}

/// Flat and kept in 3D, random coplanar scenes draw alike away from the
/// edges (where four coverage samples meet an analytic ramp) and hit alike
/// everywhere a click is unambiguous.
fn assert_flat_and_3d_agree_on_coplanar_scenes(renderer: Renderer) {
    /// A pixel counts as away from the edges when its 3×3 neighbourhood
    /// in the flat picture is within this many levels of it: a selection
    /// of the pixels compared, not a tolerance.
    const UNIFORM_LEVELS: u8 = 4;
    let mut harness = Harness::new(renderer);
    for seed in 1..9_u32 {
        let flat = harness.frame(random_scene(seed, TransformStyle::Flat));
        let deep = harness.frame(random_scene(seed, TransformStyle::Preserve3d));
        // Away from edges: where the flat picture is uniform around a pixel.
        let uniform = |x: u32, y: u32| {
            let centre = pixel(&flat, x, y);
            (x.saturating_sub(1)..=(x + 1).min(99)).all(|nx| {
                (y.saturating_sub(1)..=(y + 1).min(79)).all(|ny| {
                    pixel(&flat, nx, ny)
                        .iter()
                        .zip(centre)
                        .all(|(a, b)| a.abs_diff(b) <= UNIFORM_LEVELS)
                })
            })
        };
        let differing: Vec<(u32, u32)> = (0..80u32)
            .flat_map(|y| (0..100u32).map(move |x| (x, y)))
            .filter(|(x, y)| uniform(*x, *y))
            .filter(|(x, y)| {
                pixel(&flat, *x, *y)
                    .iter()
                    .zip(pixel(&deep, *x, *y))
                    .any(|(a, b)| a.abs_diff(b) > CROSS_BACKEND.levels)
            })
            .collect();
        // The 3D path resamples the planes: filtered pixels, CROSS_BACKEND.
        assert!(
            differing.is_empty(),
            "seed {seed}: {} pixels differ, first {:?} ({})",
            differing.len(),
            differing.first(),
            CROSS_BACKEND.reason
        );

        let mut points = rng(seed.wrapping_mul(7919));
        for _ in 0..6 {
            let at = iced::Point::new(
                (points() * 94.0).floor() + 3.5,
                (points() * 74.0).floor() + 3.5,
            );
            // Only where the picture is unambiguous: the same colour all
            // around the point in both drawings.
            let steady = |shot: &[u8]| {
                let centre = pixel(shot, at.x as u32, at.y as u32);
                [(-2, 0), (2, 0), (0, -2), (0, 2)].iter().all(|(dx, dy)| {
                    let p = pixel(shot, (at.x as i32 + dx) as u32, (at.y as i32 + dy) as u32);
                    CROSS_BACKEND.holds_px(&p, &centre)
                })
            };
            if at.x > 97.0 || at.y > 77.0 || !steady(&flat) || !steady(&deep) {
                continue;
            }
            let a = Harness::new(headless_like(&harness))
                .click(|| random_scene(seed, TransformStyle::Flat), at);
            let b = Harness::new(headless_like(&harness))
                .click(|| random_scene(seed, TransformStyle::Preserve3d), at);
            assert_eq!(a, b, "seed {seed}: a click at {at:?}");
        }
    }
}

/// Inside a 3D rendering context, what a click presses is the plane drawn
/// there: over random crossings of a red and a blue card, a click away from
/// any edge presses the card whose colour is under it.
fn assert_the_hit_is_the_plane_drawn(renderer: Renderer) {
    let scene = |turn: f32, tilt: f32| -> El<'static> {
        let card = |colour: Color, list: TransformList, message: Message| -> El<'static> {
            container(layer(mouse_area(block(60.0, colour)).on_press(message)).transform(list))
                .padding(10)
                .into()
        };
        layer(stack![
            shape().width(80.0).height(80.0).fill(Color::TRANSPARENT),
            card(
                RED,
                TransformList::new()
                    .rotate_y(Degrees(turn))
                    .rotate_x(Degrees(tilt)),
                Message::Red
            ),
            card(
                BLUE,
                TransformList::new().rotate_y(Degrees(-turn)),
                Message::Blue
            ),
        ])
        .perspective(200.0)
        .transform_style(TransformStyle::Preserve3d)
        .into()
    };
    let mut next = rng(4242);
    let mut checked = 0;
    for _ in 0..6 {
        let (turn, tilt) = (10.0 + next() * 60.0, (next() - 0.5) * 40.0);
        let shot = Harness::new(headless_like_renderer(&renderer)).frame(scene(turn, tilt));
        for _ in 0..8 {
            let at = iced::Point::new((next() * 76.0).floor() + 2.5, (next() * 76.0).floor() + 2.5);
            let centre = pixel(&shot, at.x as u32, at.y as u32);
            let steady = [(-2, 0), (2, 0), (0, -2), (0, 2)].iter().all(|(dx, dy)| {
                pixel(&shot, (at.x as i32 + dx) as u32, (at.y as i32 + dy) as u32) == centre
            });
            if !steady {
                continue;
            }
            let expected = match centre {
                [255, 0, 0, _] => vec![Message::Red],
                [0, 0, 255, _] => vec![Message::Blue],
                _ => vec![],
            };
            let got =
                Harness::new(headless_like_renderer(&renderer)).click(|| scene(turn, tilt), at);
            assert_eq!(got, expected, "turn {turn}, tilt {tilt}, at {at:?}");
            checked += 1;
        }
    }
    assert!(checked >= 20, "{checked}");
    drop(renderer);
}

/// A renderer of the same backend as `renderer`.
fn headless_like_renderer(renderer: &Renderer) -> Renderer {
    headless_tiny_skia_or(renderer)
}

/// A member inside a scrollable inside a turned parent is clipped by the
/// turned clip — a polygon luminate applies itself — alike on both
/// backends.
fn turned_clip_scene() -> El<'static> {
    layer(
        container(iced::widget::scrollable(block(80.0, RED).into_layer()).height(30))
            .width(80)
            .padding(10),
    )
    .transform(TransformList::new().rotate(Degrees(25.0)))
    .into()
}

trait IntoLayer {
    fn into_layer(self) -> El<'static>;
}

impl IntoLayer for El<'static> {
    fn into_layer(self) -> El<'static> {
        layer(self).into()
    }
}

fn assert_a_turned_clip_cuts_its_member(renderer: Renderer) {
    let shot = Harness::new(renderer).frame(turned_clip_scene());
    // The clip, 30 px tall from y = 10, turned 25° about the parent's centre:
    // the member is cut there, not 80 px down.
    let red = (0..80u32)
        .flat_map(|y| (0..100u32).map(move |x| (x, y)))
        .filter(|(x, y)| close(pixel(&shot, *x, *y), [255, 0, 0], CATEGORY))
        .count();
    assert!(red > 1_000 && red < 3_200, "{red} red pixels");
}

/// [`turned_clip_scene`] with only the clip at the member's edges: the
/// scrollable's bars hidden (they draw nothing) and the member moved 10 px
/// up and left, so that its own edges lie outside the clip. The clip, the
/// scrollable's 60 × 30 box at (10, 10) of the 80 × 50 parent, is centred
/// on the parent's centre (40, 25), the pivot of its turn.
fn turned_clip_only_scene() -> El<'static> {
    use iced::widget::scrollable::{Direction, Scrollbar};
    let hidden = || Scrollbar::new().width(0).scroller_width(0);
    layer(
        container(
            iced::widget::scrollable(
                layer(block(80.0, RED)).transform(TransformList::new().translate(-10.0, -10.0)),
            )
            .direction(Direction::Both {
                vertical: hidden(),
                horizontal: hidden(),
            })
            .width(60)
            .height(30),
        )
        .width(80)
        .padding(10),
    )
    .transform(TransformList::new().rotate(Degrees(25.0)))
    .into()
}

/// The turned clip's coverage on each backend is the EXACT area of the
/// pixel the turned clip polygon covers (`space::clip::area`): every pixel
/// red at that coverage over white, in the backend's own space.
/// Composition runs cut a plane to its clip by area; the earlier model was the centre ramps' product
/// (`clip::coverage`), which reads 1 where a pixel's corner still lies
/// outside a 25° edge (at (21, 0): ramp 1, area 0.996, stored 1 not 0).
fn assert_the_clip_covers_as_its_rule_says(renderer: Renderer) {
    let space = Space::of(&renderer);
    let shot = Harness::new(renderer).frame(turned_clip_only_scene());
    let polygon = clip::turned_rect((40.0, 25.0), (60.0, 30.0), 25.0, (40.0, 25.0));
    let planes = clip::half_planes(&polygon);
    let (mut misses, mut first, mut partial) = (0, Vec::new(), 0);
    for y in 0..WINDOW.height as u32 {
        for x in 0..WINDOW.width as u32 {
            let covered = clip::coverage(&planes, x, y);
            partial += usize::from(covered > 0.0 && covered < 1.0);
            let got = pixel(&shot, x, y);
            if !holds_over(space, got, [255, 0, 0], covered, [255; 3]) {
                misses += 1;
                if first.len() < 6 {
                    first.push(format!(
                        "({x}, {y}) {got:?} want {:?} (coverage {covered:.4})",
                        over_range(space, [255, 0, 0], covered, [255; 3])
                    ));
                }
            }
        }
    }
    assert!(misses == 0, "{space:?}: {misses} pixels, first {first:?}");
    assert!(partial > 100, "{partial} pixels on the clip's edges");
}

#[test]
fn the_clip_covers_as_its_rule_says() {
    assert_the_clip_covers_as_its_rule_says(headless_tiny_skia());
}

// --- software -------------------------------------------------------------

#[test]
fn flat_and_3d_agree_on_coplanar_scenes() {
    assert_flat_and_3d_agree_on_coplanar_scenes(headless_tiny_skia());
}

#[test]
fn the_hit_is_the_plane_drawn() {
    assert_the_hit_is_the_plane_drawn(headless_tiny_skia());
}

#[test]
fn a_turned_clip_cuts_its_member() {
    assert_a_turned_clip_cuts_its_member(headless_tiny_skia());
}

#[test]
fn a_live_member_updates_without_its_parent() {
    assert_a_live_member_updates_without_its_parent(headless_tiny_skia());
}

#[test]
fn a_tiled_member_turns_with_its_parent() {
    assert_a_tiled_member_turns_with_its_parent(headless_tiny_skia());
}

#[test]
fn a_tiled_member_takes_part_in_a_context() {
    assert_a_tiled_member_takes_part_in_a_context(headless_tiny_skia());
}

#[test]
fn no_seam_along_a_shared_edge() {
    assert_no_seam_along_a_shared_edge(headless_tiny_skia());
}

#[test]
fn the_crossing_line_is_anti_aliased() {
    assert_the_crossing_line_is_anti_aliased(headless_tiny_skia());
}

#[test]
fn extreme_planes_are_survived() {
    assert_extreme_planes_are_survived(headless_tiny_skia());
}

/// A filtered layer is a plane of its parent's 3D context still, filtered
/// before projection (item 4 plan, §2.4): its drop shadow is drawn in the
/// context, in front of the plane behind it, and a press on the shadow
/// reaches that plane — the filter does not change what is hit.
fn assert_a_filtered_plane_is_filtered_in_its_context(renderer: Renderer) {
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    const GREEN: Color = Color::from_rgb(0.0, 1.0, 0.0);
    let view = || -> El<'static> {
        layer(stack![
            shape().width(100.0).height(80.0).fill(Color::TRANSPARENT),
            container(layer(mouse_area(block(60.0, BLUE)).on_press(Message::Blue))).padding(10),
            container(
                layer(mouse_area(block(20.0, RED)).on_press(Message::Red))
                    .filter(FilterList::new([Filter::DropShadow(DropShadow::new(
                        Vector::new(0.0, 25.0),
                        GREEN,
                    ))]))
                    .transform(
                        TransformList::new().translate_z(iced_animate::values::Length::px(10.0))
                    ),
            )
            .padding(15),
        ])
        .transform_style(TransformStyle::Preserve3d)
        .into()
    };
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(view());
    for (at, want) in [
        ((25, 25), [255, 0, 0]),
        ((25, 50), [0, 255, 0]),
        ((60, 50), [0, 0, 255]),
    ] {
        let got = pixel(&shot, at.0, at.1);
        assert!(close(got, want, ROUNDING), "{at:?}: {got:?}, not {want:?}");
    }
    assert_eq!(
        harness.click(view, iced::Point::new(25.5, 25.5)),
        vec![Message::Red]
    );
    assert_eq!(
        harness.click(view, iced::Point::new(25.5, 50.5)),
        vec![Message::Blue]
    );
}

#[test]
fn a_filtered_plane_is_filtered_in_its_context() {
    assert_a_filtered_plane_is_filtered_in_its_context(headless_tiny_skia());
}

#[test]
fn crossing_planes_cut_each_other() {
    assert_crossing_planes_cut_each_other(headless_tiny_skia());
}

#[test]
fn no_crack_along_the_cut() {
    assert_no_crack_along_the_cut(headless_tiny_skia());
}

#[test]
fn the_card_in_front_takes_the_click() {
    assert_the_card_in_front_takes_the_click(headless_tiny_skia());
}

#[test]
fn translucent_planes_blend_by_depth() {
    assert_translucent_planes_blend_by_depth(headless_tiny_skia());
}

#[test]
fn a_hidden_back_is_neither_drawn_nor_hit() {
    assert_a_hidden_back_is_neither_drawn_nor_hit(headless_tiny_skia());
}

#[test]
fn perspective_foreshortens_a_flat_member() {
    assert_perspective_foreshortens_a_flat_member(headless_tiny_skia());
}

#[test]
fn a_member_moves_without_re_recording() {
    assert_a_member_moves_without_re_recording(headless_tiny_skia());
}

#[test]
fn a_faded_parent_groups_its_member() {
    assert_a_faded_parent_groups_its_member(headless_tiny_skia());
}

#[test]
fn a_member_turns_with_its_parent() {
    assert_a_member_turns_with_its_parent(headless_tiny_skia());
}

// --- wgpu -----------------------------------------------------------------

mod gpu {
    use super::*;

    pub(super) fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_default()
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_a_filtered_plane_is_filtered_in_its_context() {
        assert_a_filtered_plane_is_filtered_in_its_context(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn review_a_clip_between_members_applies_in_3d() {
        assert_a_clip_between_members_applies(headless_wgpu(), TransformStyle::Preserve3d);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn review_a_morph_survives_a_context() {
        assert_a_morph_survives_a_context(headless_wgpu(), TransformStyle::Preserve3d);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn review_an_offscreen_parent_keeps_its_member() {
        assert_an_offscreen_parent_keeps_its_member(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn review_a_context_plane_matches_a_flat_one() {
        for case in 0..3 {
            assert_a_context_plane_matches_a_flat_one(headless_wgpu(), case);
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn review_a_perspective_change_reaches_an_enclosing_surface() {
        assert_a_perspective_change_reaches_an_enclosing_surface(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn review_glass_reads_a_context() {
        assert_glass_reads_a_context(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_live_member_updates_without_its_parent() {
        assert_a_live_member_updates_without_its_parent(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_tiled_member_turns_with_its_parent() {
        assert_a_tiled_member_turns_with_its_parent(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_tiled_member_takes_part_in_a_context() {
        assert_a_tiled_member_takes_part_in_a_context(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn flat_and_3d_agree_on_coplanar_scenes() {
        assert_flat_and_3d_agree_on_coplanar_scenes(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_hit_is_the_plane_drawn() {
        assert_the_hit_is_the_plane_drawn(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_turned_clip_cuts_its_member() {
        assert_a_turned_clip_cuts_its_member(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_clip_covers_as_its_rule_says() {
        assert_the_clip_covers_as_its_rule_says(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_layer_in_a_page_stays_a_member() {
        assert_a_layer_in_a_page_stays_a_member(headless_wgpu(), false);
        assert_a_layer_in_a_page_stays_a_member(headless_wgpu(), true);
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn no_seam_along_a_shared_edge() {
        assert_no_seam_along_a_shared_edge(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_crossing_line_is_anti_aliased() {
        assert_the_crossing_line_is_anti_aliased(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn extreme_planes_are_survived() {
        assert_extreme_planes_are_survived(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn crossing_planes_cut_each_other() {
        assert_crossing_planes_cut_each_other(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn no_crack_along_the_cut() {
        assert_no_crack_along_the_cut(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_card_in_front_takes_the_click() {
        assert_the_card_in_front_takes_the_click(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn translucent_planes_blend_by_depth() {
        assert_translucent_planes_blend_by_depth(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_hidden_back_is_neither_drawn_nor_hit() {
        assert_a_hidden_back_is_neither_drawn_nor_hit(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn perspective_foreshortens_a_flat_member() {
        assert_perspective_foreshortens_a_flat_member(headless_wgpu());
    }

    /// The two backends draw a context alike: away from the planes' edges
    /// and the line where they cross, every pixel agrees within a few
    /// levels.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn contexts_draw_alike_on_both_backends() {
        let cpu = Harness::new(headless_tiny_skia()).frame(crossing(TransformStyle::Preserve3d));
        let gpu = Harness::new(headless_wgpu()).frame(crossing(TransformStyle::Preserve3d));
        let mut differing = 0;
        for y in 0..WINDOW.height as u32 {
            for x in 0..WINDOW.width as u32 {
                let (a, b) = (pixel(&cpu, x, y), pixel(&gpu, x, y));
                if !CROSS_BACKEND.holds_px(&a, &b) {
                    differing += 1;
                }
            }
        }
        // CROSS_BACKEND (wgpu against tiny-skia) everywhere but the edges and
        // the crossing line: a few hundred pixels at most.
        assert!(differing < 300, "{differing} pixels differ");
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_member_moves_without_re_recording() {
        assert_a_member_moves_without_re_recording(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_faded_parent_groups_its_member() {
        assert_a_faded_parent_groups_its_member(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_member_turns_with_its_parent() {
        assert_a_member_turns_with_its_parent(headless_wgpu());
    }
}
