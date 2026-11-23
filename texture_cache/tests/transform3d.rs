//! `Cached::transform` with 3D functions end to end: a card under
//! perspective, perspective-correct sampling, the cut at the eye's plane,
//! the pointer through perspective, and a turn without perspective drawn as
//! the 2D map it is. Rendered headless and read back pixel by pixel.
//!
//! Every assertion runs on the software backend. The same assertions run on
//! wgpu in the `#[ignore]`d `gpu` module, with a parity check between the
//! two; run them with
//! `cargo test -p iced_texture_cache --test transform3d -- --include-ignored`.
#![cfg(feature = "tiny-skia")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::text;
use iced::{Color, Degrees, Event, Point, Rectangle, Size, mouse, window};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::{FilterQuality, Renderer, TextureCache, cached};
use iced_texture_cache::{button, container, row};

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const FRAME: Duration = Duration::from_millis(16);
const WINDOW: Size = Size::new(100.0, 80.0);

type El<'a> = iced_texture_cache::Element<'a, Message>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Message {
    Pressed,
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
        cached(TextureCache::new(), content).transform(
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
        cached(TextureCache::new(), bar(60.0, 30.0, RED)).transform(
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
        cached(TextureCache::new(), bar(60.0, 30.0, RED))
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
            cached(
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

/// `rotateX(60deg)` without perspective draws as an affine map: the same
/// picture as `scale(1, 0.5)`, through the 2D path.
fn assert_a_turn_without_perspective_is_affine(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let turned = harness.frame(at_20(
        cached(TextureCache::new(), halves(40.0))
            .transform(TransformList::new().rotate_x(Degrees(60.0))),
    ));
    let squashed = harness.frame(at_20(
        cached(TextureCache::new(), halves(40.0)).transform(TransformList::new().scale(1.0, 0.5)),
    ));
    let worst = turned
        .iter()
        .zip(&squashed)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(worst <= 1, "differ by {worst}");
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
            cached(TextureCache::new(), bar(40.0, 40.0, RED)).transform(list.clone()),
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

/// Review finding 5: whether perspective may be drawn as an affine map is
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
        cached(TextureCache::new(), bar(1.0, 1.0, RED))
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

/// Review 2, finding 6: a homogeneous matrix scaled by any positive factor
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
            cached(TextureCache::new(), bar(40.0, 40.0, RED))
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

/// Review 5, finding 2: what is drawn is what is hit, at the eye's plane
/// too. Over random homographies whose `w` crosses zero inside the box —
/// scaled so the cut in front of the eye lands in the window — every pixel
/// away from a genuine edge is drawn exactly when the hit test finds a
/// point of the texture under its centre.
fn assert_drawing_and_hit_testing_share_the_near_cut(renderer: Renderer) {
    use iced_texture_cache::transform::{Matrix3d, Transform, TransformOrigin};
    let mut harness = Harness::new(renderer);
    let mut seed = 0x51ed_270b_u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / (1 << 24) as f32
    };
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
            cached(TextureCache::new(), bar(6.0, 6.0, RED))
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
    let shot = Harness::new(renderer).frame(
        cached(TextureCache::new(), bar(2.0, 2.0, RED))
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

// --- software -------------------------------------------------------------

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

// --- wgpu (ignored without an adapter) -------------------------------------

mod gpu {
    use super::*;
    use iced::Pixels;

    fn headless_wgpu() -> Renderer {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("a GPU adapter is available")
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

    /// The two backends draw a perspective card with the same arithmetic:
    /// within a few levels per channel, as item 1's 2D parity.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_backends_agree_under_perspective() {
        for filter in [FilterQuality::Bilinear, FilterQuality::CatmullRom] {
            let view = || {
                at_20(
                    cached(TextureCache::new(), halves(40.0))
                        .filter_quality(filter)
                        .border_radius(8.0)
                        .transform(
                            TransformList::new()
                                .perspective(120.0)
                                .rotate_y(Degrees(35.0))
                                .rotate_x(Degrees(-20.0)),
                        ),
                )
            };
            let software = Harness::new(headless_tiny_skia()).frame(view());
            let hardware = Harness::new(headless_wgpu()).frame(view());
            let worst = software
                .iter()
                .zip(&hardware)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            assert!(worst <= 8, "{filter:?}: channels differ by {worst}");
        }
    }
}
