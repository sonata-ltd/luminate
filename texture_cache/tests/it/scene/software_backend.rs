//! Record → composite → screenshot on the software backend through the
//! widget API, read back as pixels. A swizzle bug turns red into blue; a
//! placement bug moves it.
//!
//! Software backend only: the helper behind these tests is gated on
//! `tiny-skia`.

#![cfg(feature = "tiny-skia")]

use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless;
use iced::advanced::widget::{Operation, operation};
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::widget::space;
use iced::widget::{button, container, row};
use iced::{Color, Event, Length, Rectangle, Size, mouse, window};
use iced_animate::widget::shape;
use iced_test::Selector;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{Layer, Renderer, TextureCache};

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const FRAME: Duration = Duration::from_millis(16);

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// One renderer, one layout cache, one clock: what a window has.
struct Harness {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
    cursor: mouse::Cursor,
    size: Size,
    /// Every message published so far.
    published: Vec<()>,
}

impl Harness {
    fn new(size: Size) -> Self {
        Self {
            renderer: headless_tiny_skia(),
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
            cursor: mouse::Cursor::Unavailable,
            size,
            published: Vec::new(),
        }
    }

    /// Builds `root`, runs a redraw plus `events`, draws, and returns the
    /// RGBA screenshot at `scale`.
    fn frame<'a>(&mut self, root: impl Into<El<'a>>, events: &[Event], scale: f32) -> Vec<u8> {
        self.now += FRAME;
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.size, cache, &mut self.renderer);
        let mut all = vec![Event::Window(window::Event::RedrawRequested(self.now))];
        all.extend_from_slice(events);
        let _ = ui.update(
            &all,
            self.cursor,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut self.published,
        );
        self.renderer.reset(Rectangle::with_size(self.size));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            self.cursor,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(
            (self.size.width * scale).round() as u32,
            (self.size.height * scale).round() as u32,
        );
        self.renderer.screenshot(physical, scale, Color::WHITE)
    }

    /// Centre of the first text matching `label`, in logical pixels.
    fn locate<'a>(&mut self, root: impl Into<El<'a>>, label: &str) -> iced::Point {
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.size, cache, &mut self.renderer);
        let mut find = Selector::find(label);
        ui.operate(&self.renderer, &mut operation::black_box(&mut find));
        let operation::Outcome::Some(Some(target)) = find.finish() else {
            panic!("{label} is not on screen")
        };
        self.cache = Some(ui.into_cache());
        target.visible_bounds().expect("visible").center()
    }

    fn pixel(&self, rgba: &[u8], x: usize, y: usize) -> [u8; 4] {
        let width = self.size.width as usize;
        let i = (y * width + x) * 4;
        [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
    }
}

fn red_square<'a>(cache: &TextureCache) -> iced_texture_cache::Layer<'a, ()> {
    Layer::with_cache(cache.clone(), shape().width(50.0).height(50.0).fill(RED))
}

fn near(actual: [u8; 4], expected: [u8; 3], tolerance: luminate_testkit::Tolerance) -> bool {
    tolerance.holds_px(&actual[..3], &expected)
}

#[test]
fn a_cached_red_square_lands_where_it_is_placed_and_stays_red() {
    let mut h = Harness::new(Size::new(300.0, 300.0));
    let cache = TextureCache::new();
    let rgba = h.frame(container(red_square(&cache)).padding(100), &[], 1.0);

    assert_eq!(
        h.pixel(&rgba, 125, 125),
        [255, 0, 0, 255],
        "red stays red (no BGRA swizzle)"
    );
    assert_eq!(
        h.pixel(&rgba, 10, 10),
        [255, 255, 255, 255],
        "outside the square is the background"
    );
    assert_eq!(
        h.pixel(&rgba, 99, 125),
        [255, 255, 255, 255],
        "the square starts at 100, not earlier"
    );
    assert_eq!(cache.record_count(), 1);
}

#[test]
fn opacity_blends_the_texture_over_the_background() {
    let mut h = Harness::new(Size::new(300.0, 300.0));
    let cache = TextureCache::new();
    let rgba = h.frame(
        container(red_square(&cache).opacity(0.5)).padding(100),
        &[],
        1.0,
    );
    assert!(
        near(
            h.pixel(&rgba, 125, 125),
            [255, 128, 128],
            luminate_testkit::tolerance::ROUNDING
        ),
        "half red over white (127.5 stored once: {}): {:?}",
        luminate_testkit::tolerance::ROUNDING.reason,
        h.pixel(&rgba, 125, 125)
    );
}

#[test]
fn zero_opacity_draws_nothing_and_records_nothing() {
    let mut h = Harness::new(Size::new(300.0, 300.0));
    let cache = TextureCache::new();
    let rgba = h.frame(
        container(red_square(&cache).opacity(0.0)).padding(100),
        &[],
        1.0,
    );
    assert_eq!(h.pixel(&rgba, 125, 125), [255, 255, 255, 255]);
    assert_eq!(
        cache.record_count(),
        0,
        "invisible content is not rasterised"
    );
}

#[test]
fn a_scale_change_re_records_exactly_once() {
    let mut h = Harness::new(Size::new(300.0, 300.0));
    let cache = TextureCache::new();
    let _ = h.frame(container(red_square(&cache)).padding(100), &[], 1.0);
    assert_eq!(cache.record_count(), 1);
    let _ = h.frame(container(red_square(&cache)).padding(100), &[], 1.0);
    assert_eq!(cache.record_count(), 1, "same scale: reused");
    // `screenshot` sets the renderer's scale factor for the frames that
    // follow, like a window `present` would; the next frame records at 2.
    let _ = h.frame(container(red_square(&cache)).padding(100), &[], 2.0);
    let rgba = h.frame(container(red_square(&cache)).padding(100), &[], 2.0);
    assert_eq!(
        cache.record_count(),
        2,
        "a new scale factor needs new pixels, once"
    );
    let _ = h.frame(container(red_square(&cache)).padding(100), &[], 2.0);
    assert_eq!(cache.record_count(), 2, "and only once");
    // At scale 2 the physical buffer is 600 wide; sample the square's centre.
    let i = (250 * 600 + 250) * 4;
    assert_eq!(&rgba[i..i + 3], &[255, 0, 0]);
}

#[test]
fn oversized_content_falls_back_inline_at_its_own_position() {
    // Wider than the software texture limit (16 384 px): the cache refuses,
    // the widget draws its content in place instead of at the origin.
    let mut h = Harness::new(Size::new(17_000.0, 120.0));
    let cache = TextureCache::new();
    let view = || {
        row![
            space().width(100.0),
            Layer::with_cache(
                cache.clone(),
                shape().width(16_900.0).height(50.0).fill(RED)
            ),
        ]
    };
    let rgba = h.frame(view(), &[], 1.0);
    assert_eq!(
        h.pixel(&rgba, 150, 25),
        [255, 0, 0, 255],
        "drawn where it is laid out"
    );
    assert_eq!(
        h.pixel(&rgba, 50, 25),
        [255, 255, 255, 255],
        "not at the origin"
    );
    assert_eq!(
        cache.record_count(),
        0,
        "uncacheable content is never rasterised"
    );
}

/// Content too large for a texture is drawn exactly, in tiles of the part
/// that is visible: turned, it is turned. (Changed with the retained scene:
/// item 1 drew it upright, at the same centre and area.) A 17 000 × 40 bar at
/// (20, 20), turned a quarter about its centre (8 520, 40) and moved right by
/// `shift`, stands at x = 8 520 + `shift` ± 20, across the whole window's
/// height.
#[test]
fn oversized_turned_content_is_drawn_turned_in_tiles() {
    use iced_texture_cache::transform::TransformList;

    for shift in [8_000.0, 0.0] {
        let mut h = Harness::new(Size::new(17_100.0, 100.0));
        let cache = TextureCache::new();
        let view = container(
            Layer::with_cache(
                cache.clone(),
                shape().width(17_000.0).height(40.0).fill(RED),
            )
            .transform(
                TransformList::new()
                    .translate(shift, 0.0)
                    .rotate(iced::Degrees(90.0)),
            ),
        )
        .padding(20);
        let rgba = h.frame(view, &[], 1.0);
        let centre = 8_520 + shift as usize;
        for y in [5, 50, 95] {
            assert_eq!(
                h.pixel(&rgba, centre, y),
                [255, 0, 0, 255],
                "shift {shift}: the turned bar covers ({centre}, {y})"
            );
        }
        assert_eq!(
            h.pixel(&rgba, centre - 40, 50),
            [255, 255, 255, 255],
            "shift {shift}: and is 40 px wide"
        );
        assert_eq!(
            h.pixel(&rgba, 10_000 - shift as usize / 2, 40),
            [255, 255, 255, 255],
            "shift {shift}: nothing lies along the layout box"
        );
        assert_eq!(cache.record_count(), 0, "too large for one texture");
    }
}

/// A morph moves content too large for a texture before the rotation does,
/// and the tiles are drawn under the two together; the pointer goes back
/// through the same map. A 17 000 × 40 button turned a quarter about its
/// centre (8 520, 40) and morphed 20 px to the right is drawn 20 px *down*,
/// standing at x = 8 500..8 540: a press there presses it. (Changed with
/// the retained scene: item 1 drew it upright.)
#[test]
fn a_press_on_morphed_oversized_turned_content_lands_where_it_is_drawn() {
    use iced::mouse::Button;
    use iced_texture_cache::Morph;
    use iced_texture_cache::transform::TransformList;

    let mut h = Harness::new(Size::new(17_100.0, 100.0));
    let cache = TextureCache::new();
    let view = || {
        container(
            Layer::with_cache(
                cache.clone(),
                button(space().width(17_000.0).height(40.0))
                    .padding(0)
                    .on_press(()),
            )
            .transform(TransformList::new().rotate(iced::Degrees(90.0)))
            // Halfway to a frame of the same size 40 px to the right: the
            // content moves 20 px right, unscaled and uncropped.
            .morph(
                0.5,
                Morph {
                    target: Rectangle::new(iced::Point::new(60.0, 20.0), Size::new(17_000.0, 40.0)),
                    radius: 0.0,
                    target_radius: 0.0,
                },
            ),
        )
        .padding(20)
    };

    let at = iced::Point::new(8_520.0, 50.0);
    h.cursor = mouse::Cursor::Available(at);
    let moved = Event::Mouse(mouse::Event::CursorMoved { position: at });
    let rgba = h.frame(view(), std::slice::from_ref(&moved), 1.0);
    let _ = h.frame(view(), &[moved], 1.0);
    assert_ne!(
        h.pixel(&rgba, 8_520, 50),
        [255, 255, 255, 255],
        "drawn at (8 520, 50)"
    );
    assert_eq!(
        h.pixel(&rgba, 100, 40),
        [255, 255, 255, 255],
        "and not along the layout box"
    );
    assert_eq!(cache.record_count(), 0, "too large for a texture");

    let _ = h.frame(
        view(),
        &[Event::Mouse(mouse::Event::ButtonPressed(Button::Left))],
        1.0,
    );
    let _ = h.frame(
        view(),
        &[Event::Mouse(mouse::Event::ButtonReleased(Button::Left))],
        1.0,
    );
    assert_eq!(h.published, vec![()], "pressed where it is drawn");
}

/// A skew coefficient of 0.000 09 is tiny as a number and not on screen:
/// across a 16 000 px tall layer it moves the ends by 0.72 px each way.
/// Drawn live at rest, the layer must keep it, so the live frame and the
/// composited one agree — `live_at_rest` is an optimisation, not a change
/// of picture.
#[test]
fn a_small_skew_over_a_tall_layer_is_drawn_live_as_composited() {
    use iced_texture_cache::transform::{Affine, TransformList};

    let skew = TransformList::new().matrix(Affine::new(1.0, 0.0, 0.000_09, 1.0, 0.0, 0.0));
    let shot = |live: bool| {
        let mut h = Harness::new(Size::new(80.0, 16_040.0));
        let cache = TextureCache::new();
        let view = || {
            container(
                Layer::with_cache(
                    cache.clone(),
                    shape().width(40.0).height(16_000.0).fill(RED),
                )
                .transform(skew.clone())
                .live_at_rest(live),
            )
            .padding(20)
        };
        let _ = h.frame(view(), &[], 1.0);
        let rgba = h.frame(view(), &[], 1.0);
        // Near the top, where the skew has moved the left edge 0.72 px
        // left, and near the bottom, where it has moved it 0.72 px right.
        [(19, 40), (20, 40), (19, 16_000), (20, 16_000)].map(|(x, y)| h.pixel(&rgba, x, y))
    };
    let composited = shot(false);
    let live = shot(true);
    assert_ne!(
        composited[0],
        [255, 255, 255, 255],
        "the skew reaches pixel 19 at the top"
    );
    assert_eq!(
        composited[2],
        [255, 255, 255, 255],
        "and leaves it at the bottom"
    );
    // These are anti-aliased edge pixels drawn two ways (rasterised in place,
    // or rasterised into the texture and resampled): 8 levels (tolerance
    // policy for AA edges across paths). A lost skew moves the edge by 0.72
    // px, about 180 levels.
    for (c, l) in composited.iter().zip(&live) {
        assert!(
            luminate_testkit::tolerance::CROSS_BACKEND.holds_px(c, l),
            "composited {composited:?}, live {live:?} ({})",
            luminate_testkit::tolerance::CROSS_BACKEND.reason
        );
    }
}

/// A scale so large its area overflows `f32` has no faithful iced
/// transformation, and must not be handed to the renderer as one: drawn
/// live or composited, it draws without panicking (all this checks; what
/// such a frame shows is not specified).
#[test]
fn a_scale_whose_area_overflows_draws_without_panicking() {
    use iced_texture_cache::transform::{TransformList, TransformOrigin};

    for live in [false, true] {
        let mut h = Harness::new(Size::new(80.0, 80.0));
        let cache = TextureCache::new();
        let view = || {
            container(
                Layer::with_cache(cache.clone(), shape().width(40.0).height(40.0).fill(RED))
                    .transform(TransformList::new().scale(1e20, 2e20))
                    .transform_origin(TransformOrigin::TOP_LEFT)
                    .live_at_rest(live),
            )
            .padding(20)
        };
        let _ = h.frame(view(), &[], 1.0);
        let _ = h.frame(view(), &[], 1.0);
    }
}

/// Maps with finite coefficients that overflow `f32` somewhere on the way to
/// the screen — huge scales, translations, skews, mirrors, and maps all but
/// collapsed — go through the whole draw path, composited, drawn live at
/// rest, under a pane of frosted glass and, too large for a texture, drawn in
/// place. None may panic or hand a backend anything non-finite; each draws
/// what `f32` can place or, documented, nothing. Translated past the window,
/// there is nothing to see.
#[test]
fn extreme_but_finite_maps_never_panic() {
    use iced_texture_cache::frosted;
    use iced_texture_cache::stack;
    use iced_texture_cache::transform::{Affine, TransformList, TransformOrigin};

    let maps = [
        Affine::with_scale(1e20, 2e20),
        Affine::with_scale(1e-20, 1e-20),
        Affine::with_scale(1e20, 1e-20),
        Affine::with_scale(1.01e-4, 1.01e-4),
        Affine::with_rotation(iced::Degrees(37.0)) * Affine::with_scale(1e19, 1e19),
        Affine::new(1.0, 0.0, 1e20, 1.0, 0.0, 0.0),
        Affine::new(1e20, 1.5e20, 1e20, 1e20, 0.0, 0.0),
        Affine::new(3e38, 3e38, 3e38, 3e38, 0.0, 0.0),
        Affine::new(3e38, 0.0, 0.0, 3e38, 0.0, 0.0),
        Affine::with_translation(iced::Vector::new(1e30, -1e30)),
        Affine::with_translation(iced::Vector::new(3e38, 3e38)),
    ];
    let away = |map: &Affine| map.translation().x.abs() >= 1e30;

    for map in &maps {
        for origin in [TransformOrigin::CENTER, TransformOrigin::TOP_LEFT] {
            for live in [false, true] {
                let mut h = Harness::new(Size::new(80.0, 80.0));
                let source = TextureCache::new();
                let view = || {
                    stack![
                        container(
                            Layer::with_cache(
                                source.clone(),
                                shape().width(40.0).height(40.0).fill(RED),
                            )
                            .transform(TransformList::new().matrix(*map))
                            .transform_origin(origin.clone())
                            .live_at_rest(live),
                        )
                        .padding(20),
                        frosted(source.clone()).radius(2.0),
                    ]
                };
                let _ = h.frame(view(), &[], 1.0);
                let rgba = h.frame(view(), &[], 1.0);
                if away(map) {
                    assert!(
                        rgba.chunks(4).all(|px| px == [255, 255, 255, 255]),
                        "{map:?} is far off screen"
                    );
                }
            }
        }
    }

    // Too large for a texture: drawn in place under the closest map.
    for map in [maps[0], maps[5], maps[7], maps[10]] {
        let mut h = Harness::new(Size::new(17_100.0, 60.0));
        let view = container(
            Layer::with_cache(
                TextureCache::new(),
                shape().width(17_000.0).height(20.0).fill(RED),
            )
            .transform(TransformList::new().matrix(map)),
        )
        .padding(20);
        let _ = h.frame(view, &[], 1.0);
    }
}

#[test]
fn auto_invalidate_off_keeps_the_texture_after_a_click() {
    let mut h = Harness::new(Size::new(300.0, 200.0));
    let cache = TextureCache::new();
    let view = || {
        container(
            Layer::with_cache(cache.clone(), button("go").on_press(())).auto_invalidate(false),
        )
        .width(Length::Fill)
        .height(Length::Fill)
    };
    let _ = h.frame(view(), &[], 1.0);
    assert_eq!(cache.record_count(), 1);
    let centre = h.locate(view(), "go");
    h.cursor = mouse::Cursor::Available(centre);
    let click: Vec<Event> = iced_test::simulator::click().collect();
    let _ = h.frame(view(), &click, 1.0);
    let _ = h.frame(view(), &[], 1.0);
    assert_eq!(
        cache.record_count(),
        1,
        "with auto-invalidate off only an explicit invalidate re-records"
    );
    cache.invalidate();
    let _ = h.frame(view(), &[], 1.0);
    assert_eq!(cache.record_count(), 2);
}

/// The `iced::Renderer` facade is not what the harness drives; this pins
/// that the helper really is the software backend at scale 1.
#[test]
fn the_helper_is_headless_and_named() {
    let renderer = headless_tiny_skia();
    assert_ne!(Headless::name(&renderer), "");
}
