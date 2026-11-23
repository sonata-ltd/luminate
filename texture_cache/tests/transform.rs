//! `Cached::transform` end to end: rotated, skewed, mirrored and nested
//! composites, their anti-aliased edges and the pointer mapped through them,
//! rendered headless and read back pixel by pixel.
//!
//! Every assertion runs on the software backend. The same assertions run on
//! wgpu in the `#[ignore]`d `gpu` module, with a parity check between the
//! two; the CI `gpu` job runs them on lavapipe, or run them locally with
//! `cargo test -p iced_texture_cache --test transform -- --include-ignored`.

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
use iced_texture_cache::testing::{headless_tiny_skia, resample_count};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{FilterQuality, Renderer, TextureCache, cached};
use iced_texture_cache::{button, column, container, row};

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

/// A 40×10 red bar at (20, 20), turned a quarter about its centre (40, 25),
/// stands upright: 10 wide from x = 35, 40 tall from y = 5.
fn assert_a_quarter_turn_stands_the_bar_up(renderer: Renderer) {
    let cache = TextureCache::new();
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(at_20(
        cached(cache, bar(40.0, 10.0, RED)).transform(TransformList::new().rotate(Degrees(90.0))),
    ));

    for (x, y) in [(40, 8), (40, 25), (40, 42), (37, 30), (43, 30)] {
        assert!(
            is_red(pixel(&shot, x, y)),
            "({x}, {y}): {:?}",
            pixel(&shot, x, y)
        );
    }
    // Where the bar was laid out, beyond its turned footprint.
    for (x, y) in [(22, 25), (58, 25), (40, 2), (40, 48)] {
        assert!(
            is_white(pixel(&shot, x, y)),
            "({x}, {y}): {:?}",
            pixel(&shot, x, y)
        );
    }
}

/// `skewX(45deg)` about the centre slides each row by its distance from
/// the centre: the top of a 40×20 bar moves left by 10, the bottom right.
fn assert_a_skew_slides_the_rows(renderer: Renderer) {
    let cache = TextureCache::new();
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(at_20(
        cached(cache, bar(40.0, 20.0, RED)).transform(TransformList::new().skew_x(Degrees(45.0))),
    ));

    // Row y = 21.5 is 8.5 above the centre (30): it spans 11.5..51.5.
    assert!(is_red(pixel(&shot, 13, 21)));
    assert!(is_white(pixel(&shot, 54, 21)));
    // Row y = 38.5 is 8.5 below: it spans 28.5..68.5.
    assert!(is_red(pixel(&shot, 66, 38)));
    assert!(is_white(pixel(&shot, 26, 38)));
}

/// `scale(-1, 1)` mirrors about the centre: red and blue swap sides.
fn assert_a_negative_scale_mirrors(renderer: Renderer) {
    let cache = TextureCache::new();
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(at_20(
        cached(cache, halves(40.0)).transform(TransformList::new().scale(-1.0, 1.0)),
    ));

    assert!(is_blue(pixel(&shot, 25, 40)), "{:?}", pixel(&shot, 25, 40));
    assert!(is_red(pixel(&shot, 55, 40)), "{:?}", pixel(&shot, 55, 40));
}

/// Pixels along the edges of a 40 px red square turned by 30 degrees: how
/// many are partly covered, a mix of red and white.
fn partly_covered(shot: &[u8]) -> usize {
    (0..WINDOW.height as u32)
        .flat_map(|y| (0..WINDOW.width as u32).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            let px = pixel(shot, x, y);
            px[0] >= 240 && (20..=235).contains(&px[1]) && px[1].abs_diff(px[2]) <= 8
        })
        .count()
}

fn turned_square(filter: FilterQuality) -> El<'static> {
    at_20(
        cached(TextureCache::new(), bar(40.0, 40.0, RED))
            .filter_quality(filter)
            .transform(TransformList::new().rotate(Degrees(30.0))),
    )
}

/// The turned square's edges are anti-aliased: well over one partly covered
/// pixel per step of its ~160 px perimeter's staircase, under every filter —
/// `Snap` included, which must not fall back to nearest off the grid.
fn assert_turned_edges_are_anti_aliased(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    for filter in [
        FilterQuality::Bilinear,
        FilterQuality::CatmullRom,
        FilterQuality::Snap,
    ] {
        let shot = harness.frame(turned_square(filter));
        let partial = partly_covered(&shot);
        assert!(
            partial >= 100,
            "{filter:?}: {partial} partly covered pixels"
        );
        // The middle is solid.
        assert!(is_red(pixel(&shot, 40, 40)), "{filter:?}");
    }
}

/// A square with red and blue halves, turned a quarter inside a cache that
/// is itself turned a quarter, looks the same as one turned a half.
fn assert_nested_transforms_compose(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let quarter = || TransformList::new().rotate(Degrees(90.0));
    let nested = harness.frame(at_20(
        cached(
            TextureCache::new(),
            cached(TextureCache::new(), halves(40.0)).transform(quarter()),
        )
        .transform(quarter()),
    ));
    let single = harness.frame(at_20(
        cached(TextureCache::new(), halves(40.0))
            .transform(TransformList::new().rotate(Degrees(180.0))),
    ));

    // Half a turn puts blue on the left.
    assert!(is_blue(pixel(&single, 25, 40)));
    assert!(is_red(pixel(&single, 55, 40)));
    let worst = nested
        .iter()
        .zip(&single)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(worst <= 8, "nested and single differ by up to {worst}");
}

/// A 60×20 button at (20, 20), turned a quarter about its centre (50, 30),
/// stands from y = 0 to 60 between x = 40 and 60. A press where it is drawn
/// presses it; a press where it was laid out does not.
fn assert_the_pointer_follows_the_turned_picture(renderer: Renderer) {
    let cache = TextureCache::new();
    let view = || {
        at_20(
            cached(
                cache.clone(),
                button(text(""))
                    .width(60.0)
                    .height(20.0)
                    .on_press(Message::Pressed),
            )
            .transform(TransformList::new().rotate(Degrees(90.0))),
        )
    };
    let mut harness = Harness::new(renderer);

    assert_eq!(
        harness.click(view, Point::new(50.0, 5.0)),
        vec![Message::Pressed],
        "drawn there, so pressed there"
    );
    assert_eq!(
        harness.click(view, Point::new(25.0, 30.0)),
        Vec::<Message>::new(),
        "laid out there, but no longer drawn there"
    );
}

/// The origin moves the pivot: turned about its top-left corner, the bar
/// hangs down from (20, 20) instead of standing about its centre.
fn assert_the_origin_is_the_pivot(renderer: Renderer) {
    let mut harness = Harness::new(renderer);
    let shot = harness.frame(at_20(
        cached(TextureCache::new(), bar(40.0, 10.0, RED))
            .transform(TransformList::new().rotate(Degrees(90.0)))
            .transform_origin(TransformOrigin::TOP_LEFT),
    ));
    // x from 10 to 20, y from 20 to 60.
    assert!(is_red(pixel(&shot, 15, 50)), "{:?}", pixel(&shot, 15, 50));
    assert!(is_white(pixel(&shot, 30, 25)));
}

// --- software -------------------------------------------------------------

#[test]
fn a_quarter_turn_stands_the_bar_up() {
    assert_a_quarter_turn_stands_the_bar_up(headless_tiny_skia());
}

#[test]
fn a_skew_slides_the_rows() {
    assert_a_skew_slides_the_rows(headless_tiny_skia());
}

#[test]
fn a_negative_scale_mirrors() {
    assert_a_negative_scale_mirrors(headless_tiny_skia());
}

#[test]
fn turned_edges_are_anti_aliased() {
    assert_turned_edges_are_anti_aliased(headless_tiny_skia());
}

#[test]
fn nested_transforms_compose() {
    assert_nested_transforms_compose(headless_tiny_skia());
}

#[test]
fn the_pointer_follows_the_turned_picture() {
    assert_the_pointer_follows_the_turned_picture(headless_tiny_skia());
}

#[test]
fn the_origin_is_the_pivot() {
    assert_the_origin_is_the_pivot(headless_tiny_skia());
}

#[test]
fn a_resting_turned_layer_is_resampled_once() {
    let mut harness = Harness::new(headless_tiny_skia());
    let cache = TextureCache::new();
    let view = || {
        at_20(
            cached(cache.clone(), bar(40.0, 10.0, RED))
                .transform(TransformList::new().rotate(Degrees(20.0))),
        )
    };
    let _ = harness.frame(view());
    let _ = harness.frame(view());
    let settled = resample_count(&harness.renderer);
    for _ in 0..4 {
        let _ = harness.frame(view());
    }
    assert_eq!(resample_count(&harness.renderer), settled);
}

#[test]
fn a_collapsed_transform_draws_nothing_and_hits_nothing() {
    let cache = TextureCache::new();
    let view = || {
        at_20(
            cached(
                cache.clone(),
                column![
                    button(text(""))
                        .width(60.0)
                        .height(20.0)
                        .on_press(Message::Pressed)
                ],
            )
            .transform(TransformList::new().scale(1.0, 0.0)),
        )
    };
    let mut harness = Harness::new(headless_tiny_skia());
    let shot = harness.frame(view());
    assert!(
        shot.chunks(4)
            .all(|px| is_white([px[0], px[1], px[2], px[3]]))
    );
    assert_eq!(
        harness.click(view, Point::new(50.0, 30.0)),
        Vec::<Message>::new()
    );
}

// --- wgpu -----------------------------------------------------------------

#[cfg(feature = "wgpu")]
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
    fn a_quarter_turn_stands_the_bar_up() {
        assert_a_quarter_turn_stands_the_bar_up(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_skew_slides_the_rows() {
        assert_a_skew_slides_the_rows(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_negative_scale_mirrors() {
        assert_a_negative_scale_mirrors(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn turned_edges_are_anti_aliased() {
        assert_turned_edges_are_anti_aliased(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn nested_transforms_compose() {
        assert_nested_transforms_compose(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_pointer_follows_the_turned_picture() {
        assert_the_pointer_follows_the_turned_picture(headless_wgpu());
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_origin_is_the_pivot() {
        assert_the_origin_is_the_pivot(headless_wgpu());
    }

    /// The two backends resample with the same kernels, edge ramps and
    /// corner masks; on the same sub-pixel composite — turned, and merely
    /// shifted — they agree to within a few levels per channel (the GPU's
    /// bilinear weights are quantised). Measured at 1/255 on an Intel Xe
    /// adapter; the bound leaves room for other drivers.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_backends_agree_on_sub_pixel_composites() {
        let lists = [
            TransformList::new()
                .translate(0.3, 0.6)
                .rotate(Degrees(17.0)),
            TransformList::new().translate(0.3, 0.6),
        ];
        for list in lists {
            for filter in [FilterQuality::Bilinear, FilterQuality::CatmullRom] {
                let view = || {
                    at_20(
                        cached(TextureCache::new(), halves(40.0))
                            .filter_quality(filter)
                            .border_radius(8.0)
                            .transform(list.clone()),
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
                assert!(
                    worst <= 6,
                    "{filter:?} {list:?}: channels differ by {worst}"
                );
            }
        }
    }
}
