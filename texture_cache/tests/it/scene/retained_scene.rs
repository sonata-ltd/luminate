//! Reproductions of an outside review's findings on the retained scene,
//! each on both backends: what must show, and what must not.
//!
//! Tiles are forced in some of them; settings and counters are the test's
//! thread's (see `testing`), so the tests run in parallel.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

use luminate_testkit::space as blending;

use std::cell::{Cell, RefCell};
use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{canvas, space};
use iced::widget::{container, scrollable};
use iced::{Color, Event, Padding, Point, Rectangle, Size, Vector, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::gradient::{Gradient, Side};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{
    force_surface_tiles, force_surface_tiles_setting, force_tiles, headless_tiny_skia,
};
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::transform::scene::TransformStyle;
use iced_texture_cache::{
    GradientCache, GradientPaint, GradientRenderer as _, Layer, Morph, Renderer, TextureCache,
    TextureRenderer, frosted, gradient, layer, pager,
};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const GREEN: Color = Color::from_rgb(0.0, 0.8, 0.0);

fn set_up() {
    force_tiles(false);
}

fn solid(colour: Color, width: f32, height: f32) -> El<'static> {
    container(space())
        .width(width)
        .height(height)
        .style(move |_| container::Style::default().background(colour))
        .into()
}

fn at(content: impl Into<El<'static>>, x: f32, y: f32) -> El<'static> {
    container(content)
        .padding(Padding::default().left(x).top(y))
        .into()
}

struct Window {
    size: Size,
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer, size: Size) -> Self {
        Self {
            size,
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.frame_at_scale(root, 1.0)
    }

    fn frame_at_scale(&mut self, root: El<'_>, scale: f32) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, self.size, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(self.size));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(
            (self.size.width * scale).round() as u32,
            (self.size.height * scale).round() as u32,
        );
        crate::digest::note(self.renderer.screenshot(physical, scale, Color::WHITE))
    }
}

fn pixel(shot: &[u8], size: Size, x: usize, y: usize) -> [u8; 3] {
    let at = (y * size.width as usize + x) * 4;
    [shot[at], shot[at + 1], shot[at + 2]]
}

fn is(colour: [u8; 3], want: [u8; 3]) -> bool {
    colour
        .iter()
        .zip(want)
        .all(|(a, b)| a.abs_diff(b) <= luminate_testkit::tolerance::CATEGORY.levels)
}

/// Blue at half opacity over green, exactly, in `renderer`'s own blending
/// space, each channel stored either way: the overflow tests'
/// reference. Takeover 35: was `is(.., [0, 102, 128])`, the encoded-space
/// mix within 40, which wgpu's linear-light mix `[0, 149, 187]` is not.
fn half_blue_over_green(renderer: fn() -> Renderer, shown: [u8; 3]) -> Result<(), String> {
    let space = blending::Space::of(&renderer());
    let (blue, green) = ([0, 0, 255], [0, 204, 0]);
    let want: [f64; 3] = std::array::from_fn(|c| space.over(blue[c], 0.5, green[c]));
    if (0..3).all(|c| blending::holds(shown[c], want[c])) {
        Ok(())
    } else {
        Err(format!("{shown:?}, want {want:?} ({space:?})"))
    }
}

fn headless_wgpu() -> Renderer {
    luminate_testkit::gpu::wgpu_default()
}

// 1. A resting fixed-layout Pager page beyond the first.

fn assert_a_resting_second_page_shows(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(80.0, 80.0);
    let scene = || -> El<'static> {
        pager([solid(RED, 80.0, 80.0), solid(BLUE, 80.0, 80.0)])
            .fixed_layout(true)
            .current(1)
            .into()
    };
    let mut window = Window::new(renderer(), size);
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(scene());
    }
    let shown = pixel(&shot, size, 40, 40);
    assert!(is(shown, [0, 0, 255]), "page 1 shows {shown:?}");
}

// A content stack built with `Element::new` rather than `.into()` is the
// same widget: its pages are layers either way (review finding 6).

fn assert_a_fixed_layout_pager_is_the_same_however_built(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(80.0, 80.0);
    let stack = || {
        pager([solid(RED, 80.0, 80.0), solid(BLUE, 80.0, 80.0)])
            .fixed_layout(true)
            .current(1)
    };
    let mut shots = Vec::new();
    for (name, scene) in [
        (
            "into",
            Box::new(|| -> El<'static> { stack().into() }) as Box<dyn Fn() -> El<'static>>,
        ),
        ("new", Box::new(|| -> El<'static> { El::new(stack()) })),
    ] {
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame(scene());
        }
        let shown = pixel(&shot, size, 40, 40);
        assert!(is(shown, [0, 0, 255]), "{name}: page 1 shows {shown:?}");
        shots.push(shot);
    }
    assert!(shots[0] == shots[1], "built either way, the same frame");
}

// 2. A member invalidated by its own content's update.

thread_local! {
    static SHADE: Cell<Color> = const { Cell::new(RED) };
    static FLIP: RefCell<Option<TextureCache>> = const { RefCell::new(None) };
}

/// Fills its bounds with [`SHADE`]; in `update`, when [`FLIP`] holds a
/// cache, turns the shade blue and invalidates it — during the member's
/// own content update.
#[derive(Debug, Clone, Copy)]
struct Flipping;

impl canvas::Program<(), iced::Theme, Renderer> for Flipping {
    type State = ();

    fn update(
        &self,
        _state: &mut (),
        _event: &Event,
        _bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Option<canvas::Action<()>> {
        FLIP.with(|flip| {
            if let Some(cache) = flip.borrow_mut().take() {
                SHADE.with(|shade| shade.set(BLUE));
                cache.invalidate();
            }
        });
        None
    }

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        let mut frame = canvas::Frame::new(renderer, bounds.size());
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), SHADE.with(Cell::get));
        vec![frame.into_geometry()]
    }
}

fn assert_a_member_invalidated_in_its_update_shows_that_frame(renderer: fn() -> Renderer) {
    set_up();
    SHADE.with(|shade| shade.set(RED));
    let size = Size::new(100.0, 100.0);
    let member = TextureCache::new();
    let scene = |member: &TextureCache| -> El<'static> {
        layer(stack![
            solid(Color::WHITE, 100.0, 100.0),
            at(
                Layer::with_cache(member.clone(), canvas(Flipping).width(40.0).height(40.0)),
                20.0,
                20.0
            ),
        ])
        .into()
    };
    let mut window = Window::new(renderer(), size);
    for _ in 0..3 {
        let _ = window.frame(scene(&member));
    }
    let before = member.record_count();
    FLIP.with(|flip| *flip.borrow_mut() = Some(member.clone()));
    let shot = window.frame(scene(&member));
    let shown = pixel(&shot, size, 40, 40);
    assert_eq!(member.record_count(), before + 1, "records of the member");
    assert!(
        is(shown, [0, 0, 255]),
        "the frame of the change shows {shown:?}"
    );
}

// 3. A flat live layer flattened into a preserve-3d context.

fn assert_a_flattened_live_layer_keeps_its_own_content(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(120.0, 120.0);
    let scene = || -> El<'static> {
        layer(stack![
            solid(Color::WHITE, 120.0, 120.0),
            at(
                layer(stack![
                    solid(RED, 80.0, 80.0),
                    at(layer(solid(BLUE, 20.0, 20.0)), 50.0, 50.0),
                ])
                .live_at_rest(true)
                .transform(TransformList::new().translate_z(1.0)),
                10.0,
                10.0
            ),
        ])
        .transform_style(TransformStyle::Preserve3d)
        .into()
    };
    let mut window = Window::new(renderer(), size);
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(scene());
    }
    let background = pixel(&shot, size, 25, 25);
    let child = pixel(&shot, size, 70, 70);
    assert!(
        is(background, [255, 0, 0]),
        "the live layer's own background: {background:?}"
    );
    assert!(is(child, [0, 0, 255]), "its member: {child:?}");
}

// 4. A morph whose frame and its ancestor's clip do not meet: laid out in
// the scrollport (so it is drawn and joins), its frame half way to a target
// far below it (at 0.5, at y 70..110).

fn assert_a_morph_outside_its_scrollport_shows_nothing(renderer: fn() -> Renderer) {
    set_up();
    let port = 40.0;
    let size = Size::new(200.0, 200.0);
    let scene = move || -> El<'static> {
        let morphed = layer(solid(RED, 40.0, 40.0)).morph(
            0.5,
            Morph {
                target: Rectangle::new(Point::new(0.0, 140.0), Size::new(40.0, 40.0)),
                radius: 0.0,
                target_radius: 0.0,
            },
        );
        layer(stack![
            solid(Color::WHITE, 200.0, 200.0),
            container(scrollable(iced::widget::column![
                morphed,
                space().height(100.0)
            ]))
            .height(port)
            .width(port)
            .clip(true),
        ])
        .transform_style(TransformStyle::Preserve3d)
        .into()
    };
    let mut window = Window::new(renderer(), size);
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(scene());
    }
    let outside = shot
        .chunks(4)
        .enumerate()
        .filter(|(index, p)| {
            let (x, y) = (index % 200, index / 200);
            (x >= 40 || y >= 40) && p[0] > 200 && p[1] < 100
        })
        .count();
    assert_eq!(outside, 0, "red pixels outside the 40 × 40 scrollport");
}

// 5. Glass over a source with a member, at the first completed boundary.

fn assert_glass_reads_a_sources_members_after_publication(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(100.0, 100.0);
    let source = TextureCache::new();
    let scene = |source: &TextureCache| -> El<'static> {
        stack![
            Layer::with_cache(
                source.clone(),
                stack![
                    solid(Color::WHITE, 100.0, 100.0),
                    at(layer(solid(RED, 60.0, 60.0)), 20.0, 20.0),
                ]
            ),
            solid(Color::WHITE, 100.0, 100.0),
            frosted(source.clone())
                .radius(2.0)
                .width(100.0)
                .height(100.0),
        ]
        .into()
    };
    let mut window = Window::new(renderer(), size);
    let first = window.frame(scene(&source));
    assert_eq!(pixel(&first, size, 50, 50), [255; 3]);
    let published = window.frame(scene(&source));
    let shown = pixel(&published, size, 50, 50);
    assert!(
        is(shown, [255, 0, 0]),
        "glass over the red member shows {shown:?}"
    );
}

// 6. Overflow under group opacity and in live drawing.

fn overflowing(opacity: f32, live: bool) -> El<'static> {
    // A member at 80..140 of a 100 px parent at (20, 20): 110..160 lies
    // outside the parent's box.
    let parent = layer(stack![
        solid(Color::WHITE, 100.0, 100.0),
        layer(solid(BLUE, 60.0, 60.0)).translate(Vector::new(80.0, 80.0)),
    ])
    .opacity(opacity)
    .live_at_rest(live);
    layer(stack![solid(GREEN, 200.0, 200.0), at(parent, 20.0, 20.0)]).into()
}

fn assert_overflow_survives_opacity_and_live_drawing(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(200.0, 200.0);
    for (name, opacity, live) in [
        ("plain", 1.0, false),
        ("live", 1.0, true),
        ("opacity", 0.999, false),
    ] {
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame(overflowing(opacity, live));
        }
        let shown = pixel(&shot, size, 150, 150);
        assert!(
            is(shown, [0, 0, 255]),
            "{name}: the overflow shows {shown:?}"
        );
    }
}

// 7. Glass after its source leaves tiles for one texture.

fn assert_glass_follows_a_source_that_leaves_tiles(renderer: fn() -> Renderer) {
    set_up();
    force_tiles(true);
    let size = Size::new(100.0, 100.0);
    let source = TextureCache::new();
    let scene = |source: &TextureCache, colour: Color, side: f32| -> El<'static> {
        stack![
            container(
                scrollable(Layer::with_cache(source.clone(), solid(colour, side, side))).direction(
                    scrollable::Direction::Both {
                        vertical: scrollable::Scrollbar::new().width(0).scroller_width(0),
                        horizontal: scrollable::Scrollbar::new().width(0).scroller_width(0),
                    }
                )
            )
            .width(100.0)
            .height(100.0),
            solid(Color::WHITE, 100.0, 100.0),
            frosted(source.clone())
                .radius(2.0)
                .width(100.0)
                .height(100.0),
        ]
        .into()
    };
    let mut window = Window::new(renderer(), size);
    for _ in 0..3 {
        let _ = window.frame(scene(&source, RED, 2000.0));
    }
    source.invalidate();
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(scene(&source, BLUE, 100.0));
    }
    force_tiles(false);
    let shown = pixel(&shot, size, 50, 50);
    assert!(is(shown, [0, 0, 255]), "glass shows {shown:?}");
}

// 11. An unchanged tiled member costs no traversal.

thread_local! {
    static DRAWS: Cell<u64> = const { Cell::new(0) };
}

/// Counts its draws.
#[derive(Debug, Clone, Copy)]
struct Counting;

impl canvas::Program<(), iced::Theme, Renderer> for Counting {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        DRAWS.with(|draws| draws.set(draws.get() + 1));
        let mut frame = canvas::Frame::new(renderer, bounds.size());
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), GREEN);
        vec![frame.into_geometry()]
    }
}

fn assert_an_unchanged_tiled_member_draws_nothing(renderer: fn() -> Renderer) {
    set_up();
    force_tiles(true);
    let size = Size::new(200.0, 200.0);
    let (outer_cache, member_cache) = (TextureCache::new(), TextureCache::new());
    let scene = || -> El<'static> {
        layer(stack![
            solid(Color::WHITE, 200.0, 200.0),
            canvas(Counting).width(10.0).height(10.0),
            scrollable(
                layer(canvas(Counting).width(2000.0).height(150.0)).cache(member_cache.clone())
            )
            .direction(scrollable::Direction::Both {
                vertical: scrollable::Scrollbar::new().width(0).scroller_width(0),
                horizontal: scrollable::Scrollbar::new().width(0).scroller_width(0),
            }),
        ])
        .cache(outer_cache.clone())
        .into()
    };
    let mut window = Window::new(renderer(), size);
    for _ in 0..4 {
        let _ = window.frame(scene());
    }
    let before = DRAWS.with(Cell::get);
    for _ in 0..3 {
        let _ = window.frame(scene());
    }
    let after = DRAWS.with(Cell::get);
    force_tiles(false);
    assert_eq!(
        after - before,
        0,
        "content draws over three unchanged frames"
    );
}

// 12. A display list captured with primitives off around a transformation.

fn assert_a_capture_keeps_its_enclosing_transformation(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(100.0, 100.0);
    let mut renderer = renderer();
    let quad = iced::advanced::renderer::Quad {
        bounds: Rectangle::new(Point::ORIGIN, Size::new(10.0, 10.0)),
        ..iced::advanced::renderer::Quad::default()
    };
    let list = renderer.capture(|r| {
        r.with_primitives(false, |r| {
            r.with_translation(Vector::new(50.0, 50.0), |r| {
                r.with_primitives(true, |r| r.fill_quad(quad, Color::BLACK));
            });
        });
    });
    renderer.reset(Rectangle::with_size(size));
    let _ = renderer.replay(&list);
    let shot = crate::digest::note(renderer.screenshot(
        Size::new(size.width as u32, size.height as u32),
        1.0,
        Color::WHITE,
    ));
    let moved = pixel(&shot, size, 55, 55);
    let corner = pixel(&shot, size, 5, 5);
    assert!(is(moved, [0, 0, 0]), "at its translation: {moved:?}");
    assert!(is(corner, [255, 255, 255]), "not at the origin: {corner:?}");
}

// A live layer drawn before a later sibling it overlaps: the later one
// is on top (the paint order), on both backends.

fn assert_a_live_layer_stays_beneath_a_later_sibling(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(100.0, 100.0);
    let scene = || -> El<'static> {
        layer(stack![
            solid(Color::WHITE, 100.0, 100.0),
            at(layer(solid(RED, 60.0, 60.0)).live_at_rest(true), 10.0, 10.0),
            at(layer(solid(BLUE, 60.0, 60.0)), 30.0, 30.0),
        ])
        .into()
    };
    let mut window = Window::new(renderer(), size);
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(scene());
    }
    let overlap = pixel(&shot, size, 50, 50);
    assert!(is(overlap, [0, 0, 255]), "where they overlap: {overlap:?}");
}

// A live layer with members stays live: its list is replayed, never
// recorded into its texture, with an overflowing member over it and a later
// sibling over both, in paint order — as a fresh window draws it.

fn live_with_members(parent: &TextureCache) -> El<'static> {
    let live = Layer::with_cache(
        parent.clone(),
        stack![
            solid(Color::WHITE, 100.0, 100.0),
            layer(solid(BLUE, 60.0, 60.0)).translate(Vector::new(80.0, 80.0)),
        ],
    )
    .live_at_rest(true);
    layer(stack![
        solid(GREEN, 200.0, 200.0),
        at(live, 20.0, 20.0),
        at(layer(solid(RED, 30.0, 30.0)), 140.0, 140.0),
    ])
    .into()
}

fn assert_a_live_layer_with_members_stays_live(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(200.0, 200.0);
    let parent = TextureCache::new();
    let mut window = Window::new(renderer(), size);
    let mut shot = Vec::new();
    for _ in 0..4 {
        shot = window.frame(live_with_members(&parent));
    }
    let fresh = {
        let mut window = Window::new(renderer(), size);
        window.frame(live_with_members(&TextureCache::new()))
    };
    assert_eq!(
        parent.record_count(),
        0,
        "the live layer recorded its texture"
    );
    assert_eq!(shot, fresh, "differs from a fresh window");
    // In paint order: the member over the live plane, the sibling over it.
    assert!(
        is(pixel(&shot, size, 110, 110), [0, 0, 255]),
        "member over the plane"
    );
    assert!(
        is(pixel(&shot, size, 150, 150), [255, 0, 0]),
        "later sibling on top: {:?}; at 145 {:?}, 165 {:?}, 175 {:?}",
        pixel(&shot, size, 150, 150),
        pixel(&shot, size, 145, 145),
        pixel(&shot, size, 165, 165),
        pixel(&shot, size, 175, 175)
    );
    assert!(
        is(pixel(&shot, size, 130, 105), [0, 0, 255]),
        "overflow beside the sibling"
    );
}

// Overflow of tiled and oversized groups: the surface covers the members'
// footprints, in tiles as needed, with the group's opacity applied once.

/// A group at half opacity over green. `wide`: its own content is 1 500 px
/// (in tiles, forced), its members — blue over red — at (310, 70), wholly
/// below its 60 px height (and the tiles' 4-texel gutter). Otherwise its content is 100 px, its members at
/// (150, 20) overflow it to the right, and another at (1 000, 20) makes its
/// surface, with the overflow, wider than one texture.
fn overflowing_group(wide: bool) -> El<'static> {
    let group = if wide {
        layer(stack![
            solid(Color::WHITE, 1500.0, 60.0),
            layer(solid(RED, 20.0, 20.0)).translate(Vector::new(305.0, 75.0)),
            layer(solid(BLUE, 20.0, 20.0)).translate(Vector::new(310.0, 70.0)),
        ])
    } else {
        layer(stack![
            solid(Color::WHITE, 100.0, 60.0),
            layer(solid(RED, 40.0, 40.0)).translate(Vector::new(145.0, 25.0)),
            layer(solid(BLUE, 40.0, 40.0)).translate(Vector::new(150.0, 20.0)),
            layer(solid(BLUE, 40.0, 40.0)).translate(Vector::new(1000.0, 20.0)),
        ])
    }
    .opacity(0.5);
    // Its box is its content's: 60 px tall, the members overflow it.
    let group = container(group)
        .width(if wide { 1500.0 } else { 100.0 })
        .height(60.0);
    let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
    layer(stack![
        solid(GREEN, 400.0, 100.0),
        // The scrollable spans the window: its clip is not the group's box.
        scrollable(group)
            .direction(scrollable::Direction::Both {
                vertical: hidden(),
                horizontal: hidden(),
            })
            .width(400.0)
            .height(100.0),
    ])
    .into()
}

fn assert_groups_in_tiles_keep_their_overflow(renderer: fn() -> Renderer) {
    set_up();
    force_tiles(true);
    let size = Size::new(400.0, 100.0);
    for (name, wide, overflow) in [("tiled", true, (320, 82)), ("oversized", false, (170, 40))] {
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame(overflowing_group(wide));
        }
        let records = iced_texture_cache::testing::surface_tile_records();
        let fresh = Window::new(renderer(), size).frame(overflowing_group(wide));
        // In surface tiles: the group's surface, with its overflow, is past
        // one texture in both.
        assert!(
            iced_texture_cache::testing::surface_tile_records() > records,
            "{name}: drawn from surface tiles"
        );
        let shown = pixel(&shot, size, overflow.0, overflow.1);
        // Blue over red, the group at half opacity over green: the blue at
        // half — the red beneath does not show, as it would if each member
        // were faded on its own; green alone is (0, 204, 0).
        if let Err(got) = half_blue_over_green(renderer, shown) {
            panic!("{name}: the overflow at {overflow:?} shows {got}");
        }
        assert_eq!(shot, fresh, "{name}: differs from a fresh window");
    }
    force_tiles(false);
}

// Explicit clips the size of the viewport clip; pass-through layers do not.
// A layer's content is drawn for a sentinel viewport (its own grown by
// 1/16 px), so a scrollable exactly the layer's size is told from the layer
// iced's `Stack` opens over the viewport.

/// A blue member at (80, 80), 60 px square, overflowing a 100 px box of
/// white: the member of whatever layer draws `wrap(...)`.
fn overflowing_member() -> El<'static> {
    layer(solid(BLUE, 60.0, 60.0))
        .translate(Vector::new(80.0, 80.0))
        .into()
}

/// A scrollable exactly `side` square whose content is a pixel larger (iced
/// clips a scrollable only when its content overflows).
fn scrolled(content: El<'static>, side: f32) -> El<'static> {
    let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
    scrollable(container(content).padding(Padding::default().right(1).bottom(1)))
        .direction(scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        })
        .width(side)
        .height(side)
        .into()
}

thread_local! {
    /// Whether `in_a_box` makes its box live at rest: its content is then
    /// captured for exactly its box, the viewport a box-sized clip equals.
    static LIVE_BOX: Cell<bool> = const { Cell::new(false) };
}

/// Over green, a 100 px layer at (10, 10) whose content is `content`.
fn in_a_box(content: El<'static>) -> El<'static> {
    layer(stack![
        solid(GREEN, 200.0, 200.0),
        at(
            layer(content).live_at_rest(LIVE_BOX.with(Cell::get)),
            10.0,
            10.0
        ),
    ])
    .into()
}

/// A named scene, and whether the member's overflow shows in it.
type Case = (&'static str, fn() -> El<'static>, bool);

fn assert_viewport_sized_clips_clip_and_pass_throughs_do_not(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(200.0, 200.0);
    // Inside the member, over its own white (90, 90) and past the box
    // (130, 130), in window pixels.
    let (inside, outside) = ((100, 100), (130, 130));
    let cases: [Case; 5] = [
        // A scrollable exactly the layer's size: the overflow is cut.
        (
            "scrollable",
            || {
                in_a_box(scrolled(
                    stack![solid(Color::WHITE, 100.0, 100.0), overflowing_member()].into(),
                    100.0,
                ))
            },
            false,
        ),
        // iced's `Stack` (the member its second child): no clip.
        (
            "stack",
            || in_a_box(stack![solid(Color::WHITE, 100.0, 100.0), overflowing_member()].into()),
            true,
        ),
        // A `Stack` inside pass-through widgets (a column, a container):
        // they hand the viewport down as it is.
        (
            "column",
            || {
                in_a_box(
                    iced::widget::column![container(stack![
                        solid(Color::WHITE, 100.0, 100.0),
                        overflowing_member()
                    ])]
                    .into(),
                )
            },
            true,
        ),
        // `float` at rest draws its content in place, the viewport passed
        // through.
        (
            "float",
            || {
                in_a_box(
                    iced::widget::float(stack![
                        solid(Color::WHITE, 100.0, 100.0),
                        overflowing_member()
                    ])
                    .into(),
                )
            },
            true,
        ),
        // Nested: an outer layer around a box whose own sentinel tells its
        // scrollable apart; the outer one's `Stack` still clips nothing.
        (
            "nested",
            || {
                in_a_box(
                    stack![
                        solid(Color::WHITE, 100.0, 100.0),
                        layer(scrolled(
                            stack![solid(Color::WHITE, 100.0, 100.0), overflowing_member()].into(),
                            100.0
                        ))
                    ]
                    .into(),
                )
            },
            false,
        ),
    ];
    for ((name, scene, overflow_shows), live) in cases
        .into_iter()
        .flat_map(|case| [(case, false), (case, true)])
    {
        LIVE_BOX.with(|cell| cell.set(live));
        let name = format!("{name}{}", if live { ", live" } else { "" });
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame(scene());
        }
        let fresh = Window::new(renderer(), size).frame(scene());
        assert_eq!(shot, fresh, "{name}: differs from a fresh window");
        let member = pixel(&shot, size, inside.0, inside.1);
        assert!(
            is(member, [0, 0, 255]),
            "{name}: the member shows {member:?}"
        );
        let past = pixel(&shot, size, outside.0, outside.1);
        let want = if overflow_shows {
            [0, 0, 255]
        } else {
            [0, 204, 0]
        };
        assert!(
            is(past, want),
            "{name}: past the box shows {past:?}, not {want:?}"
        );
    }
}

// An explicit clip larger than the viewport still clips: a custom widget
// 20 px square clipping its content to 80 px (review finding 3).

/// A widget of `size` that draws its child clipped to `clip` px square
/// about its centre, in a clip layer of its own.
struct Clipping {
    child: El<'static>,
    size: f32,
    clip: f32,
}

impl iced::advanced::Widget<(), iced::Theme, Renderer> for Clipping {
    fn size(&self) -> Size<iced::Length> {
        Size::new(
            iced::Length::Fixed(self.size),
            iced::Length::Fixed(self.size),
        )
    }

    fn children(&self) -> Vec<iced::advanced::widget::Tree> {
        vec![iced::advanced::widget::Tree::new(&self.child)]
    }

    fn diff(&self, tree: &mut iced::advanced::widget::Tree) {
        tree.diff_children(std::slice::from_ref(&self.child));
    }

    fn layout(
        &mut self,
        tree: &mut iced::advanced::widget::Tree,
        renderer: &Renderer,
        _limits: &iced::advanced::layout::Limits,
    ) -> iced::advanced::layout::Node {
        let child = self.child.as_widget_mut().layout(
            &mut tree.children[0],
            renderer,
            &iced::advanced::layout::Limits::new(Size::ZERO, Size::new(1e6, 1e6)),
        );
        iced::advanced::layout::Node::with_children(Size::new(self.size, self.size), vec![child])
    }

    fn draw(
        &self,
        tree: &iced::advanced::widget::Tree,
        renderer: &mut Renderer,
        theme: &iced::Theme,
        style: &renderer::Style,
        layout: iced::advanced::Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        // Around the widget, centred on it.
        let margin = (self.clip - self.size) / 2.0;
        let clip = Rectangle::new(
            bounds.position() - Vector::new(margin, margin),
            Size::new(self.clip, self.clip),
        );
        renderer.with_layer(clip, |renderer| {
            self.child.as_widget().draw(
                &tree.children[0],
                renderer,
                theme,
                style,
                layout.children().next().expect("a child"),
                cursor,
                viewport,
            );
        });
    }
}

fn clipping(child: El<'static>, size: f32, clip: f32) -> El<'static> {
    El::new(Clipping { child, size, clip })
}

fn assert_an_explicit_clip_larger_than_the_viewport_clips(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(200.0, 100.0);
    // The child, 20 px of blue translated 100 px right: past the 80 px clip
    // (which reaches 50 px right of the widget's corner).
    let child = || -> El<'static> {
        layer(solid(BLUE, 20.0, 20.0))
            .translate(Vector::new(100.0, 0.0))
            .into()
    };
    let scene = |wrapped: bool| -> El<'static> {
        let widget = clipping(child(), 20.0, 80.0);
        let widget = if wrapped {
            layer(widget).into()
        } else {
            widget
        };
        layer(stack![solid(GREEN, 200.0, 100.0), at(widget, 10.0, 10.0)]).into()
    };
    for (name, wrapped) in [("direct", false), ("in a layer", true)] {
        for live in [false, true] {
            let scene = || -> El<'static> {
                if live && wrapped {
                    layer(stack![
                        solid(GREEN, 200.0, 100.0),
                        at(
                            layer(clipping(child(), 20.0, 80.0)).live_at_rest(true),
                            10.0,
                            10.0
                        )
                    ])
                    .into()
                } else {
                    scene(wrapped)
                }
            };
            let mut window = Window::new(renderer(), size);
            let mut shot = Vec::new();
            for _ in 0..3 {
                shot = window.frame(scene());
            }
            assert_eq!(
                shot,
                Window::new(renderer(), size).frame(scene()),
                "{name}: fresh"
            );
            let past = pixel(&shot, size, 120, 20);
            assert!(
                is(past, [0, 204, 0]),
                "{name}{}: the child past the clip shows {past:?}",
                if live { ", live" } else { "" }
            );
        }
    }
}

// Removed 3D contexts let their textures go, glass or no glass (review
// finding 8).

fn contexts(count: usize) -> El<'static> {
    let card = |i: usize| -> El<'static> {
        layer(stack![
            solid(Color::WHITE, 30.0, 30.0),
            layer(solid(BLUE, 10.0, 10.0)).translate(Vector::new(5.0, 5.0)),
        ])
        .transform_style(TransformStyle::Preserve3d)
        .transform(TransformList::new().rotate_y(iced::Degrees(20.0 + i as f32)))
        .into()
    };
    layer(stack![
        solid(GREEN, 200.0, 200.0),
        iced::widget::row((0..count).map(card)).spacing(2),
    ])
    .into()
}

fn assert_removed_contexts_let_their_textures_go(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(400.0, 200.0);
    let mut window = Window::new(renderer(), size);
    for _ in 0..3 {
        let _ = window.frame(contexts(0));
    }
    let baseline = iced_texture_cache::testing::texture_count(&window.renderer);
    for _ in 0..2 {
        let _ = window.frame(contexts(10));
    }
    let with = iced_texture_cache::testing::texture_count(&window.renderer);
    assert!(
        with > baseline + 10,
        "ten contexts hold textures: {baseline} → {with}"
    );
    for _ in 0..5 {
        let _ = window.frame(contexts(0));
    }
    let after = iced_texture_cache::testing::texture_count(&window.renderer);
    assert_eq!(after, baseline, "textures left after the contexts went");
}

// Glass follows a source from preserve-3d to flat (review finding 5).

fn assert_glass_follows_a_source_from_3d_to_flat(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(100.0, 100.0);
    let source = TextureCache::new();
    let scene = |source: &TextureCache, preserve: bool, x: f32| -> El<'static> {
        stack![
            Layer::with_cache(
                source.clone(),
                stack![
                    solid(Color::WHITE, 100.0, 100.0),
                    at(layer(solid(RED, 20.0, 20.0)), x, 40.0),
                ]
            )
            .transform_style(if preserve {
                TransformStyle::Preserve3d
            } else {
                TransformStyle::Flat
            }),
            solid(Color::WHITE, 100.0, 100.0),
            frosted(source.clone())
                .radius(1.0)
                .width(100.0)
                .height(100.0),
        ]
        .into()
    };
    let mut window = Window::new(renderer(), size);
    for _ in 0..3 {
        let _ = window.frame(scene(&source, true, 10.0));
    }
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(scene(&source, false, 70.0));
    }
    let old = pixel(&shot, size, 20, 50);
    let new = pixel(&shot, size, 80, 50);
    assert!(
        is(new, [255, 0, 0]),
        "glass over the member's new place shows {new:?}"
    );
    assert!(
        is(old, [255, 255, 255]),
        "glass over its old place shows {old:?}"
    );
}

// Glass over a context at rest blurs nothing again (review finding 10).

fn assert_glass_over_a_static_context_blurs_once(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(100.0, 100.0);
    for preserve in [false, true] {
        let source = TextureCache::new();
        let member_cache = TextureCache::new();
        let scene = || -> El<'static> {
            stack![
                Layer::with_cache(
                    source.clone(),
                    stack![
                        solid(Color::WHITE, 100.0, 100.0),
                        at(
                            layer(solid(RED, 20.0, 20.0)).cache(member_cache.clone()),
                            30.0,
                            40.0
                        ),
                    ]
                )
                .transform_style(if preserve {
                    TransformStyle::Preserve3d
                } else {
                    TransformStyle::Flat
                }),
                solid(Color::WHITE, 100.0, 100.0),
                at(
                    frosted(source.clone()).radius(2.0).width(40.0).height(40.0),
                    10.0,
                    10.0
                ),
                at(
                    frosted(source.clone()).radius(2.0).width(40.0).height(40.0),
                    50.0,
                    50.0
                ),
            ]
            .into()
        };
        let mut window = Window::new(renderer(), size);
        for _ in 0..3 {
            let _ = window.frame(scene());
        }
        let canonical_runs = || {
            iced_texture_cache::testing::canonical_software_backdrop_filter_runs()
                + iced_texture_cache::testing::canonical_gpu_backdrop_filter_runs()
        };
        let blurs = canonical_runs();
        for _ in 0..5 {
            let _ = window.frame(scene());
        }
        assert_eq!(
            canonical_runs() - blurs,
            0,
            "preserve-3d {preserve}: backdrop filter runs at rest"
        );
    }
}

// A live parent out of view still draws its members in view (review
// finding 4).

fn assert_an_offscreen_live_parent_shows_its_members(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(100.0, 100.0);
    for live in [false, true] {
        // The parent, 50 px, moved 60 px left: wholly out of view; its
        // member moved 100 px right of it: at 40..70.
        // Not inside another layer: drawn where it is reached.
        let scene = || -> El<'static> {
            stack![
                solid(Color::WHITE, 100.0, 100.0),
                layer(stack![
                    solid(GREEN, 50.0, 50.0),
                    layer(solid(BLUE, 30.0, 30.0)).translate(Vector::new(100.0, 10.0)),
                ])
                .translate(Vector::new(-60.0, 0.0))
                .live_at_rest(live),
            ]
            .into()
        };
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame(scene());
        }
        let shown = pixel(&shot, size, 55, 25);
        assert!(
            is(shown, [0, 0, 255]),
            "live {live}: the member shows {shown:?}"
        );
        assert_eq!(
            shot,
            Window::new(renderer(), size).frame(scene()),
            "live {live}: fresh"
        );
    }
}

// A preserve-3d member overflowing a group keeps its overflow (review
// finding 1).

fn assert_a_3d_member_overflowing_a_group_shows(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(200.0, 200.0);
    for preserve in [false, true] {
        let scene = || -> El<'static> {
            let member = layer(stack![
                solid(BLUE, 60.0, 60.0),
                layer(solid(BLUE, 10.0, 10.0)).translate(Vector::new(5.0, 5.0)),
            ])
            .transform_style(if preserve {
                TransformStyle::Preserve3d
            } else {
                TransformStyle::Flat
            })
            .translate(Vector::new(80.0, 80.0));
            let parent = layer(stack![solid(Color::WHITE, 100.0, 100.0), member]).opacity(0.5);
            layer(stack![solid(GREEN, 200.0, 200.0), at(parent, 20.0, 20.0)]).into()
        };
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame(scene());
        }
        // Past the parent's box (20..120): blue at half over green.
        let past = pixel(&shot, size, 140, 140);
        if let Err(got) = half_blue_over_green(renderer, past) {
            panic!("preserve-3d {preserve}: the overflow shows {got}");
        }
        assert_eq!(
            shot,
            Window::new(renderer(), size).frame(scene()),
            "preserve-3d {preserve}: fresh"
        );
    }
}

// A flattened plane whose surface with its overflow is past one texture
// still shows its members, in tiles (review finding 2).

fn assert_an_oversized_flattened_plane_keeps_its_members(renderer: fn() -> Renderer) {
    set_up();
    force_tiles(true);
    let size = Size::new(200.0, 200.0);
    for distant in [false, true] {
        let scene = || -> El<'static> {
            let mut members = vec![
                El::from(solid(Color::WHITE, 100.0, 100.0)),
                layer(solid(BLUE, 40.0, 40.0))
                    .translate(Vector::new(80.0, 30.0))
                    .into(),
            ];
            if distant {
                members.push(
                    layer(solid(RED, 20.0, 20.0))
                        .translate(Vector::new(3000.0, 0.0))
                        .into(),
                );
            }
            // A flat plane of a 3D context, its members flattened into it.
            let plane = layer(stack(members));
            layer(stack![solid(GREEN, 200.0, 200.0), at(plane, 20.0, 20.0)])
                .transform_style(TransformStyle::Preserve3d)
                .into()
        };
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame(scene());
        }
        // The blue member past the plane's box (20..120): at 130, 70.
        let past = pixel(&shot, size, 130, 70);
        assert!(
            is(past, [0, 0, 255]),
            "distant member {distant}: the overflow shows {past:?}"
        );
        let inside = pixel(&shot, size, 110, 70);
        assert!(
            is(inside, [0, 0, 255]),
            "distant member {distant}: the member shows {inside:?}"
        );
        assert_eq!(
            shot,
            Window::new(renderer(), size).frame(scene()),
            "distant {distant}: fresh"
        );
    }
    force_tiles(false);
}

// A texture no way of drawing uses is freed, and records again when next
// needed: a group's surface, once the layer is a group no more.

fn assert_unused_textures_are_freed(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(100.0, 100.0);
    let scene = |group: bool| -> El<'static> {
        layer(stack![
            solid(GREEN, 100.0, 100.0),
            at(
                layer(stack![
                    solid(BLUE, 40.0, 40.0),
                    layer(solid(RED, 10.0, 10.0)).translate(Vector::new(5.0, 5.0)),
                ])
                .opacity(if group { 0.5 } else { 1.0 }),
                20.0,
                20.0
            ),
        ])
        .into()
    };
    let mut window = Window::new(renderer(), size);
    for _ in 0..3 {
        let _ = window.frame(scene(false));
    }
    let plain = iced_texture_cache::testing::texture_count(&window.renderer);
    for _ in 0..3 {
        let _ = window.frame(scene(true));
    }
    let grouped = iced_texture_cache::testing::texture_count(&window.renderer);
    assert_eq!(grouped, plain + 1, "a group holds its surface");
    for _ in 0..3 {
        let _ = window.frame(scene(false));
    }
    assert_eq!(
        iced_texture_cache::testing::texture_count(&window.renderer),
        plain,
        "a group no more, its surface is freed"
    );
    // Its surface records again when it is a group again.
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(scene(true));
    }
    assert_eq!(
        iced_texture_cache::testing::texture_count(&window.renderer),
        grouped
    );
    assert_eq!(
        shot,
        Window::new(renderer(), size).frame(scene(true)),
        "fresh"
    );
}

/// Read the completed source from a fresh pane over the white cover.
fn pane_over_previous_source(
    renderer: fn() -> Renderer,
    size: Size,
    scene: impl FnOnce(&TextureCache) -> El<'static>,
    pane: impl FnOnce(&TextureCache) -> El<'static>,
) -> Vec<u8> {
    let mut reference = Window::new(renderer(), size);
    let prior_source = TextureCache::new();
    let first = reference.frame(scene(&prior_source));
    assert!(
        first.iter().all(|&byte| byte == 255),
        "first read over white"
    );

    // Keep the completed source alive through the publication boundary.
    // Only the fresh reader and its white background draw in this frame.
    let _source_tree = reference.cache.replace(user_interface::Cache::default());
    reference.frame(
        stack![
            solid(Color::WHITE, size.width, size.height),
            pane(&prior_source)
        ]
        .into(),
    )
}

// Glass over a layer whose flattened picture is too large for one texture
// reads it in parts, its members' overflow included (round L, item 3).

fn assert_glass_reads_an_oversized_flattened_layers_overflow(renderer: fn() -> Renderer) {
    set_up();
    // Past 1 024 texels counts as too large for one texture.
    force_tiles(true);
    let size = Size::new(200.0, 100.0);
    let source = TextureCache::new();
    let pane = |source: &TextureCache| {
        at(
            frosted(source.clone()).radius(1.0).width(60.0).height(30.0),
            10.0,
            55.0,
        )
    };
    let scene = |source: &TextureCache| -> El<'static> {
        // The first child of a stack gives its size: the window's.
        stack![
            solid(Color::WHITE, 200.0, 100.0),
            Layer::with_cache(
                source.clone(),
                stack![
                    solid(Color::WHITE, 100.0, 50.0),
                    // Overflowing the 50 px height, and a member 3 000 px
                    // away making the flattened picture too large.
                    layer(solid(RED, 40.0, 40.0)).translate(Vector::new(20.0, 40.0)),
                    layer(solid(BLUE, 10.0, 10.0)).translate(Vector::new(3000.0, 0.0)),
                ]
            ),
            // A cover: what the pane shows is what it reads.
            solid(Color::WHITE, 200.0, 100.0),
            pane(source),
        ]
        .into()
    };
    let mut window = Window::new(renderer(), size);
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(scene(&source));
    }
    // Under the pane, the red member's overflow (y 50..80), blurred a little.
    let fresh = pane_over_previous_source(renderer, size, scene, pane);
    force_tiles(false);
    let under = pixel(&shot, size, 40, 70);
    assert!(
        is(under, [255, 0, 0]),
        "glass over the overflow shows {under:?}"
    );
    assert_eq!(shot, fresh, "pane reading the previous source");
}

// Glass over a context drawn into a later surface tile reads that tile's
// part of it (round M, item 3).

fn assert_glass_reads_a_context_in_a_later_surface_tile(renderer: fn() -> Renderer) {
    set_up();
    // Past 1 024 texels counts as too large for one texture, on both
    // backends: the group below is drawn in surface tiles.
    force_tiles(true);
    let size = Size::new(200.0, 100.0);
    let source = TextureCache::new();
    let pane = |source: &TextureCache| {
        at(
            frosted(source.clone()).radius(1.0).width(60.0).height(40.0),
            130.0,
            10.0,
        )
    };
    let scene = |source: &TextureCache| -> El<'static> {
        // A 3D context, 200 px, at x 1 000 of a group whose surface (with a
        // member 10 000 px away) is in tiles: the context lies across the
        // tiles' boundary near x 1 018. The group moved 900 px left: the
        // window shows its x 900..1 100.
        let context = Layer::with_cache(
            source.clone(),
            stack![
                solid(BLUE, 200.0, 60.0),
                layer(solid(RED, 40.0, 40.0)).translate(Vector::new(40.0, 10.0)),
            ],
        )
        .transform_style(TransformStyle::Preserve3d)
        .translate(Vector::new(1000.0, 0.0));
        let group = layer(stack![
            solid(Color::WHITE, 200.0, 100.0),
            context,
            layer(solid(GREEN, 10.0, 10.0)).translate(Vector::new(10_000.0, 0.0)),
        ])
        .opacity(0.9)
        .translate(Vector::new(-900.0, 0.0));
        stack![
            solid(Color::WHITE, 200.0, 100.0),
            group,
            solid(Color::WHITE, 200.0, 100.0),
            // Over the context's x 30..90: the part in the later tile.
            pane(source),
        ]
        .into()
    };
    let mut window = Window::new(renderer(), size);
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(scene(&source));
    }
    let records = iced_texture_cache::testing::surface_tile_records();
    let fresh = pane_over_previous_source(renderer, size, scene, pane);
    let tiled = iced_texture_cache::testing::surface_tile_records() > records;
    force_tiles(false);
    assert!(tiled, "the group is drawn in surface tiles");
    // Under the pane: the red member at x 140..180, on the blue panel.
    let red = pixel(&shot, size, 160, 30);
    let blue = pixel(&shot, size, 135, 45);
    assert!(is(red, [255, 0, 0]), "glass over the member shows {red:?}");
    assert!(is(blue, [0, 0, 255]), "glass over the panel shows {blue:?}");
    assert_eq!(shot, fresh, "pane reading the previous source");
}

// Clip provenance (round N): every renderer clip is a clip, but the
// stacking layers of luminate's `Stack`. Stock iced `Stack` layers clip.

/// The member overflowing a 100 px white box, as `overflowing_member`, but
/// turned 20°.
fn turned_member() -> El<'static> {
    layer(solid(BLUE, 60.0, 60.0))
        .transform(TransformList::new().rotate(iced::Degrees(20.0)))
        .translate(Vector::new(80.0, 80.0))
        .into()
}

fn white() -> El<'static> {
    solid(Color::WHITE, 100.0, 100.0)
}

fn overflowing_first_child() -> iced_texture_cache::Stack<'static, ()> {
    stack![overflowing_member(), space().width(100).height(100)]
        .width(100)
        .height(100)
}

/// A named scene (content of a 100 px layer at (10, 10)), and for each
/// window pixel to check whether the member's blue shows there.
type Provenance = (
    &'static str,
    fn() -> El<'static>,
    &'static [((usize, usize), bool)],
);

fn assert_only_luminate_stacks_pass_through(renderer: fn() -> Renderer) {
    // Inside the box, and past it (the box is 10..110).
    const IN_AND_PAST: [((usize, usize), bool); 2] = [((100, 100), true), ((130, 130), true)];
    const IN_NOT_PAST: [((usize, usize), bool); 2] = [((100, 100), true), ((130, 130), false)];
    set_up();
    let size = Size::new(200.0, 200.0);
    let cases: [Provenance; 11] = [
        (
            "luminate stack",
            || stack![white(), overflowing_member()].into(),
            &IN_AND_PAST,
        ),
        (
            "stock iced stack",
            || iced::widget::stack![white(), overflowing_member()].into(),
            &IN_NOT_PAST,
        ),
        (
            "luminate stack, clip",
            || stack![white(), overflowing_member()].clip(true).into(),
            &IN_NOT_PAST,
        ),
        (
            "luminate stack, overflowing first child",
            || overflowing_first_child().into(),
            &IN_AND_PAST,
        ),
        (
            "luminate stack, clipped first child",
            || overflowing_first_child().clip(true).into(),
            &IN_NOT_PAST,
        ),
        (
            "explicit clip equal to the box",
            || clipping(stack![white(), overflowing_member()].into(), 100.0, 100.0),
            &IN_NOT_PAST,
        ),
        (
            // Clips at -30..130 of the box: 120 in the window.
            "explicit clip larger than the box",
            || clipping(stack![white(), overflowing_member()].into(), 100.0, 160.0),
            &[((100, 100), true), ((135, 135), true), ((145, 145), false)],
        ),
        (
            "scrollable the box's size",
            || scrolled(stack![white(), overflowing_member()].into(), 100.0),
            &IN_NOT_PAST,
        ),
        (
            "nested scrollables",
            || {
                scrolled(
                    scrolled(stack![white(), overflowing_member()].into(), 100.0),
                    100.0,
                )
            },
            &IN_NOT_PAST,
        ),
        (
            "turned overflow, luminate stack",
            || stack![white(), turned_member()].into(),
            &IN_AND_PAST,
        ),
        (
            "turned overflow, stock iced stack",
            || iced::widget::stack![white(), turned_member()].into(),
            &IN_NOT_PAST,
        ),
    ];
    for (name, content, checks) in cases {
        for live in [false, true] {
            LIVE_BOX.with(|cell| cell.set(live));
            let scene = || in_a_box(content());
            let mut window = Window::new(renderer(), size);
            let mut shot = Vec::new();
            for _ in 0..3 {
                shot = window.frame(scene());
            }
            assert_eq!(
                shot,
                Window::new(renderer(), size).frame(scene()),
                "{name}: fresh"
            );
            for &((x, y), shows) in checks {
                let seen = pixel(&shot, size, x, y);
                assert_eq!(
                    is(seen, [0, 0, 255]),
                    shows,
                    "{name} (live {live}): at ({x}, {y}) {seen:?}"
                );
            }
        }
    }
    LIVE_BOX.with(|cell| cell.set(false));
}

// Culling (round N): what content out of view costs — canvas generations
// counted — for a tiled layer, and for a layer partly in view.

thread_local! {
    /// Geometry generations on this test's thread.
    static GENERATED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A canvas that counts its geometry's generation.
struct Generated(Color);

impl canvas::Program<(), iced::Theme, Renderer> for Generated {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        GENERATED.with(|count| count.set(count.get() + 1));
        let mut frame = canvas::Frame::new(renderer, bounds.size());
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), self.0);
        vec![frame.into_geometry()]
    }
}

/// Forty canvases of 100 × 50 in a column, 2 000 px tall, in a layer in a
/// scrollable showing 100 px of it.
fn tall(live: bool, outer_cache: &TextureCache, list_cache: &TextureCache) -> El<'static> {
    let column = iced::widget::column((0..40).map(|i| {
        canvas(Generated(if i % 2 == 0 { RED } else { BLUE }))
            .width(100.0)
            .height(50.0)
            .into()
    }));
    // In a scrollable 100 px tall: the layer's box is the whole 2 000 px.
    let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
    layer(stack![
        solid(GREEN, 200.0, 100.0),
        scrollable(layer(column).cache(list_cache.clone()).live_at_rest(live))
            .direction(scrollable::Direction::Vertical(hidden()))
            .height(100.0),
    ])
    .cache(outer_cache.clone())
    .into()
}

fn assert_content_out_of_view_costs_nothing_at_rest(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(200.0, 100.0);
    for (name, live, tiles) in [
        ("tiled", false, true),
        ("live, partly in view", true, false),
    ] {
        force_tiles(tiles);
        let (outer_cache, list_cache) = (TextureCache::new(), TextureCache::new());
        let mut window = Window::new(renderer(), size);
        GENERATED.with(|count| count.set(0));
        let _ = window.frame(tall(live, &outer_cache, &list_cache));
        let first = GENERATED.with(std::cell::Cell::get);
        GENERATED.with(|count| count.set(0));
        for _ in 0..3 {
            let _ = window.frame(tall(live, &outer_cache, &list_cache));
        }
        let at_rest = GENERATED.with(std::cell::Cell::get);
        force_tiles(false);
        // At rest, nothing is generated again. Open: the frame a layer is
        // first drawn, the passes that find its members (a capture, a reach)
        // traverse all of its content, out of view too — measured 81 and
        // 80 generations of the 40 canvases, the same with or without the
        // shared membership viewport.
        assert_eq!(
            at_rest, 0,
            "{name}: generated again at rest ({first} on the first frame)"
        );
    }
}

struct SurfaceTileGuard(Option<u32>);

impl SurfaceTileGuard {
    fn new(side: Option<u32>) -> Self {
        let previous = force_surface_tiles_setting();
        force_surface_tiles(side);
        Self(previous)
    }
}

impl Drop for SurfaceTileGuard {
    fn drop(&mut self) {
        force_surface_tiles(self.0);
    }
}

fn max_channel_diff(a: &[u8], b: &[u8]) -> (u8, usize, [u8; 4], [u8; 4]) {
    assert_eq!(a.len(), b.len());
    let mut worst = 0_u8;
    let mut worst_px = 0_usize;
    let mut worst_a = [0_u8; 4];
    let mut worst_b = [0_u8; 4];
    for (idx, (pa, pb)) in a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .enumerate()
    {
        let diff = (0..4).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        if diff > worst {
            worst = diff;
            worst_px = idx;
            worst_a = *pa;
            worst_b = *pb;
        }
    }
    (worst, worst_px, worst_a, worst_b)
}

fn red_to_blue_gradient() -> Gradient {
    Gradient::linear(Side::Right).stop(RED).stop(BLUE)
}

fn green_to_blue_gradient() -> Gradient {
    Gradient::linear(Side::Right).stop(GREEN).stop(BLUE)
}

/// A `Live` gradient member overflowing into negative surface-window grid
/// coordinates (both wholly negative and straddling the parent's origin)
/// must render identically to its cached control on both backends.
fn assert_a_live_gradient_in_a_negative_grid_surface_window_shows(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(160.0, 160.0);
    let scene = |live: bool| -> El<'static> {
        let negative_only = layer(
            gradient(red_to_blue_gradient())
                .dither(false)
                .width(40.0)
                .height(40.0),
        )
        .live_at_rest(live)
        .transform(TransformList::new().translate(-50.0, -50.0));

        let straddling = layer(
            gradient(red_to_blue_gradient())
                .dither(false)
                .width(50.0)
                .height(30.0),
        )
        .live_at_rest(live)
        .transform(TransformList::new().translate(-25.0, 10.0));

        let group =
            layer(stack![solid(GREEN, 60.0, 60.0), negative_only, straddling,]).opacity(0.95);

        layer(stack![
            solid(Color::WHITE, size.width, size.height),
            at(group, 60.0, 60.0),
        ])
        .into()
    };

    let render = |live: bool| {
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame(scene(live));
        }
        shot
    };

    let live_shot = render(true);
    let cached_shot = render(false);
    let (diff, idx, pa, pb) = max_channel_diff(&live_shot, &cached_shot);
    assert!(
        diff <= luminate_testkit::tolerance::ROUNDING.levels,
        "negative-grid live gradient differed from cached control by {diff} at pixel {idx}: live={pa:?} cached={pb:?}"
    );

    // Verify expected red -> blue progression in the fully negative-grid gradient [10..50, 10..50].
    // Under linear-light blending (`wgpu`), 5% white background contributes ~63 sRGB levels.
    let neg_left = pixel(&live_shot, size, 12, 30);
    let neg_mid = pixel(&live_shot, size, 30, 30);
    let neg_right = pixel(&live_shot, size, 47, 30);
    assert!(
        neg_left[0] > 200 && neg_left[2] < 90,
        "negative-grid left edge should be red-dominant, got {neg_left:?}"
    );
    assert!(
        neg_mid[0] > 80 && neg_mid[2] > 80,
        "negative-grid midpoint should blend red and blue, got {neg_mid:?}"
    );
    assert!(
        neg_right[2] > 200 && neg_right[0] < 90,
        "negative-grid right edge should be blue-dominant, got {neg_right:?}"
    );

    // Verify expected red -> blue progression in the straddling gradient [35..85, 70..100].
    let strad_left = pixel(&live_shot, size, 37, 85);
    let strad_mid = pixel(&live_shot, size, 60, 85);
    let strad_right = pixel(&live_shot, size, 82, 85);
    assert!(
        strad_left[0] > 200 && strad_left[2] < 90,
        "straddling left edge (negative local x) should be red-dominant, got {strad_left:?}"
    );
    assert!(
        strad_mid[0] > 80 && strad_mid[2] > 80,
        "straddling midpoint (at local x = 0) should blend red and blue, got {strad_mid:?}"
    );
    assert!(
        strad_right[2] > 200 && strad_right[0] < 90,
        "straddling right edge (positive local x) should be blue-dominant, got {strad_right:?}"
    );
}

/// A `Live` gradient member inside non-origin surface tiles (positive `grid`)
/// and straddling tile seams must render identically to both the cached tiled
/// control and the untiled control on both backends.
fn assert_a_live_gradient_in_a_positive_grid_surface_tile_shows(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(200.0, 100.0);
    let scene = |live: bool| -> El<'static> {
        let non_origin = at(
            layer(
                gradient(red_to_blue_gradient())
                    .dither(false)
                    .width(90.0)
                    .height(70.0),
            )
            .live_at_rest(live),
            80.0,
            10.0,
        );
        let seam_straddling = at(
            layer(
                gradient(green_to_blue_gradient())
                    .dither(false)
                    .width(50.0)
                    .height(40.0),
            )
            .live_at_rest(live),
            35.0,
            50.0,
        );
        let group = layer(stack![
            solid(Color::WHITE, size.width, size.height),
            non_origin,
            seam_straddling,
        ])
        .opacity(0.95);
        layer(group).into()
    };

    let render = |live: bool, tile_side: Option<u32>| {
        let _guard = SurfaceTileGuard::new(tile_side);
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame(scene(live));
        }
        shot
    };

    let live_tiled = render(true, Some(64));
    let cached_tiled = render(false, Some(64));
    let live_untiled = render(true, None);

    let (diff_cached, idx_c, pa_c, pb_c) = max_channel_diff(&live_tiled, &cached_tiled);
    assert!(
        diff_cached <= luminate_testkit::tolerance::ROUNDING.levels,
        "positive-grid tiled live gradient differed from tiled cached control by {diff_cached} at pixel {idx_c}: live={pa_c:?} cached={pb_c:?}"
    );
    let (diff_untiled, idx_u, pa_u, pb_u) = max_channel_diff(&live_tiled, &live_untiled);
    assert!(
        diff_untiled <= luminate_testkit::tolerance::ROUNDING.levels,
        "positive-grid tiled live gradient differed from untiled control by {diff_untiled} at pixel {idx_u}: tiled={pa_u:?} untiled={pb_u:?}"
    );

    // Non-origin tiles (64, 0), (128, 0), (128, 64): gradient spans [80..170, 10..80].
    let tile_left = pixel(&live_tiled, size, 85, 30);
    let tile_mid = pixel(&live_tiled, size, 125, 30);
    let tile_right = pixel(&live_tiled, size, 165, 30);
    let lower_right_tile = pixel(&live_tiled, size, 155, 72);
    assert!(
        tile_left[0] > 200 && tile_left[2] < 90,
        "non-origin tile (64,0) left edge should be red-dominant, got {tile_left:?}"
    );
    assert!(
        tile_mid[0] > 80 && tile_mid[2] > 80,
        "non-origin tile seam near x=128 should blend red and blue, got {tile_mid:?}"
    );
    assert!(
        tile_right[2] > 200 && tile_right[0] < 90,
        "non-origin tile (128,0) right edge should be blue-dominant, got {tile_right:?}"
    );
    assert!(
        lower_right_tile[2] > 180 && lower_right_tile[0] < 100,
        "non-origin tile (128,64) should show blue-dominant gradient, got {lower_right_tile:?}"
    );

    // Seam-straddling gradient [35..85, 50..90] across x = 64 and y = 64.
    let seam_left = pixel(&live_tiled, size, 38, 70);
    let seam_right = pixel(&live_tiled, size, 82, 70);
    assert!(
        seam_left[1] > 150 && seam_left[2] < 90,
        "seam-straddling left side (x<64, y>=64) should be green-dominant, got {seam_left:?}"
    );
    assert!(
        seam_right[2] > 200 && seam_right[1] < 90,
        "seam-straddling right side (x>=64, y>=64) should be blue-dominant, got {seam_right:?}"
    );
}

fn check_negative_grid_fractional_scale(
    renderer: fn() -> Renderer,
    size: Size,
    scale: f32,
    dither: bool,
) {
    let scene = |overflow_group: bool| -> El<'static> {
        let make_member = || {
            layer(
                gradient(red_to_blue_gradient())
                    .dither(dither)
                    .width(40.0)
                    .height(32.0),
            )
            .live_at_rest(true)
            .transform(
                TransformList::new()
                    .translate(-42.0, -28.0)
                    .scale(1.25, 1.25),
            )
        };

        if overflow_group {
            let group = layer(stack![solid(GREEN, 56.0, 56.0), make_member()]).opacity(0.95);
            layer(stack![
                solid(Color::WHITE, size.width, size.height),
                at(group, 60.0, 44.0),
            ])
            .into()
        } else {
            let group = layer(stack![
                solid(Color::TRANSPARENT, size.width, size.height),
                at(solid(GREEN, 56.0, 56.0), 60.0, 44.0),
                at(make_member(), 60.0, 44.0),
            ])
            .opacity(0.95);
            layer(stack![solid(Color::WHITE, size.width, size.height), group]).into()
        }
    };

    let render = |overflow_group: bool| {
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame_at_scale(scene(overflow_group), scale);
        }
        shot
    };

    let neg_live = render(true);
    let neg_control = render(false);
    let (diff, idx, pa, pb) = max_channel_diff(&neg_live, &neg_control);
    let limit = luminate_testkit::tolerance::ROUNDING.levels;
    assert!(
        diff <= limit,
        "scale={scale} dither={dither} negative-grid live vs zero-grid live control diff={diff} > {limit} at px {idx}: live={pa:?} control={pb:?}"
    );

    // Check that the translated+scaled gradient actually drew in the negative-grid region
    // [13..63, 12..52] in logical coordinates.
    let phys_w = (size.width * scale).round() as usize;
    let sample = |shot: &[u8], lx: f32, ly: f32| -> [u8; 3] {
        let px = (lx * scale).round() as usize;
        let py = (ly * scale).round() as usize;
        let at = (py * phys_w + px) * 4;
        [shot[at], shot[at + 1], shot[at + 2]]
    };
    let left_px = sample(&neg_live, 16.0, 28.0);
    let right_px = sample(&neg_live, 59.0, 28.0);
    assert!(
        left_px[0] > 200 && left_px[2] < 100,
        "scale={scale} dither={dither} negative-grid left edge expected red, got {left_px:?}"
    );
    assert!(
        right_px[2] > 200 && right_px[0] < 100,
        "scale={scale} dither={dither} negative-grid right edge expected blue, got {right_px:?}"
    );
}

fn check_positive_grid_fractional_scale(
    renderer: fn() -> Renderer,
    size: Size,
    scale: f32,
    dither: bool,
) {
    let scene = || -> El<'static> {
        let tiled_member = layer(
            gradient(red_to_blue_gradient())
                .dither(dither)
                .width(64.0)
                .height(48.0),
        )
        .live_at_rest(true)
        .transform(TransformList::new().translate(74.0, 22.0));

        let group = layer(stack![
            solid(Color::WHITE, size.width, size.height),
            tiled_member,
        ])
        .opacity(0.95);
        layer(group).into()
    };

    let render = |tile_side: Option<u32>| {
        let _guard = SurfaceTileGuard::new(tile_side);
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame_at_scale(scene(), scale);
        }
        shot
    };

    let pos_tiled = render(Some(64));
    let pos_untiled = render(None);
    let (pos_diff, pos_idx, pos_a, pos_b) = max_channel_diff(&pos_tiled, &pos_untiled);
    let pos_limit = luminate_testkit::tolerance::ROUNDING.levels;
    assert!(
        pos_diff <= pos_limit,
        "scale={scale} dither={dither} positive-grid tiled vs untiled diff={pos_diff} > {pos_limit} at px {pos_idx}: tiled={pos_a:?} untiled={pos_b:?}"
    );
}

/// Fractional scale factors (`1.25`, `1.5`) combined with non-zero recording
/// grids (both negative-grid overflow and positive-grid surface tiles),
/// non-identity local transforms, and dithering on/off must neither drop
/// nor misalign gradient strips by a pixel.
fn assert_a_live_gradient_in_a_surface_window_at_fractional_scale_shows(
    renderer: fn() -> Renderer,
) {
    set_up();
    let size = Size::new(180.0, 120.0);
    for scale in [1.25_f32, 1.5_f32] {
        for dither in [false, true] {
            check_negative_grid_fractional_scale(renderer, size, scale, dither);
            check_positive_grid_fractional_scale(renderer, size, scale, dither);
        }
    }
}

/// A gradient drawn inside nested clip layers where the inner layer is wider
/// than the outer clip must still be clipped to the intersection of all open
/// clips, on both backends.
fn assert_a_gradient_honors_nested_clips(renderer: fn() -> Renderer) {
    set_up();
    let size = Size::new(100.0, 100.0);
    let mut r = renderer();
    let outer = Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0));
    let inner = Rectangle::new(Point::ORIGIN, size);
    let paint = GradientPaint::new(red_to_blue_gradient(), inner).with_dither(false);
    let cache = GradientCache::default();

    r.reset(Rectangle::with_size(size));
    r.with_layer(outer, |r| {
        r.with_layer(inner, |r| {
            r.draw_gradient(&paint, &cache);
        });
    });
    let shot = crate::digest::note(r.screenshot(
        Size::new(size.width as u32, size.height as u32),
        1.0,
        Color::WHITE,
    ));

    for (x, y) in [(10, 30), (70, 30), (30, 10), (30, 70)] {
        let p = pixel(&shot, size, x, y);
        assert_eq!(
            p,
            [255, 255, 255],
            "pixel ({x}, {y}) outside outer clip must stay white, got {p:?}"
        );
    }
    let inside_left = pixel(&shot, size, 24, 40);
    let inside_right = pixel(&shot, size, 56, 40);
    assert!(
        inside_left[0] > 150 && inside_left[1] < 30,
        "pixel inside outer clip (24, 40) should show gradient, got {inside_left:?}"
    );
    assert!(
        inside_right[2] > 100 && inside_right[1] < 30,
        "pixel inside outer clip (56, 40) should show gradient, got {inside_right:?}"
    );
}

macro_rules! both {
    ($($name:ident => $assert:ident;)*) => {
        $(
            #[test]
            fn $name() {
                $assert(headless_tiny_skia);
            }
        )*
        mod gpu {
            use super::*;
            $(
                #[test]
                #[ignore = "needs a GPU adapter"]
                fn $name() {
                    $assert(headless_wgpu);
                }
            )*
        }
    };
}

both! {
    a_resting_second_page_shows => assert_a_resting_second_page_shows;
    a_fixed_layout_pager_is_the_same_however_built =>
        assert_a_fixed_layout_pager_is_the_same_however_built;
    a_member_invalidated_in_its_update_shows_that_frame =>
        assert_a_member_invalidated_in_its_update_shows_that_frame;
    a_flattened_live_layer_keeps_its_own_content =>
        assert_a_flattened_live_layer_keeps_its_own_content;
    a_morph_outside_its_scrollport_shows_nothing =>
        assert_a_morph_outside_its_scrollport_shows_nothing;
    glass_reads_a_sources_members_after_publication =>
        assert_glass_reads_a_sources_members_after_publication;
    overflow_survives_opacity_and_live_drawing =>
        assert_overflow_survives_opacity_and_live_drawing;
    glass_follows_a_source_that_leaves_tiles => assert_glass_follows_a_source_that_leaves_tiles;
    an_unchanged_tiled_member_draws_nothing => assert_an_unchanged_tiled_member_draws_nothing;
    a_capture_keeps_its_enclosing_transformation =>
        assert_a_capture_keeps_its_enclosing_transformation;
    a_live_layer_stays_beneath_a_later_sibling =>
        assert_a_live_layer_stays_beneath_a_later_sibling;
    a_live_layer_with_members_stays_live => assert_a_live_layer_with_members_stays_live;
    groups_in_tiles_keep_their_overflow => assert_groups_in_tiles_keep_their_overflow;
    viewport_sized_clips_clip_and_pass_throughs_do_not =>
        assert_viewport_sized_clips_clip_and_pass_throughs_do_not;
    an_explicit_clip_larger_than_the_viewport_clips =>
        assert_an_explicit_clip_larger_than_the_viewport_clips;
    removed_contexts_let_their_textures_go => assert_removed_contexts_let_their_textures_go;
    glass_follows_a_source_from_3d_to_flat => assert_glass_follows_a_source_from_3d_to_flat;
    glass_over_a_static_context_blurs_once => assert_glass_over_a_static_context_blurs_once;
    an_offscreen_live_parent_shows_its_members =>
        assert_an_offscreen_live_parent_shows_its_members;
    a_3d_member_overflowing_a_group_shows => assert_a_3d_member_overflowing_a_group_shows;
    an_oversized_flattened_plane_keeps_its_members =>
        assert_an_oversized_flattened_plane_keeps_its_members;
    unused_textures_are_freed => assert_unused_textures_are_freed;
    glass_reads_an_oversized_flattened_layers_overflow =>
        assert_glass_reads_an_oversized_flattened_layers_overflow;
    glass_reads_a_context_in_a_later_surface_tile =>
        assert_glass_reads_a_context_in_a_later_surface_tile;
    only_luminate_stacks_pass_through => assert_only_luminate_stacks_pass_through;
    content_out_of_view_costs_nothing_at_rest => assert_content_out_of_view_costs_nothing_at_rest;
    a_live_gradient_in_a_negative_grid_surface_window_shows =>
        assert_a_live_gradient_in_a_negative_grid_surface_window_shows;
    a_live_gradient_in_a_positive_grid_surface_tile_shows =>
        assert_a_live_gradient_in_a_positive_grid_surface_tile_shows;
    a_live_gradient_in_a_surface_window_at_fractional_scale_shows =>
        assert_a_live_gradient_in_a_surface_window_at_fractional_scale_shows;
    a_gradient_honors_nested_clips => assert_a_gradient_honors_nested_clips;
}

// 10. `Snap` in a 3D context at a fractional placement: the backends agree.

/// One-pixel stripes, black and white.
#[derive(Debug, Clone, Copy)]
struct Stripes;

impl canvas::Program<(), iced::Theme, Renderer> for Stripes {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: mouse::Cursor,
    ) -> Vec<canvas::Geometry<Renderer>> {
        let mut frame = canvas::Frame::new(renderer, bounds.size());
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), Color::WHITE);
        let mut x = 0.0;
        while x < bounds.width {
            frame.fill_rectangle(
                Point::new(x, 0.0),
                Size::new(1.0, bounds.height),
                Color::BLACK,
            );
            x += 2.0;
        }
        vec![frame.into_geometry()]
    }
}

fn snapped_in_a_context(renderer: Renderer, pixel_snap: iced_texture_cache::PixelSnap) -> Vec<u8> {
    let size = Size::new(80.0, 40.0);
    let scene = || -> El<'static> {
        layer(stack![
            solid(Color::WHITE, 80.0, 40.0),
            layer(canvas(Stripes).width(40.0).height(20.0))
                .pixel_snap(pixel_snap)
                .filter_quality(iced_texture_cache::FilterQuality::Snap)
                .transform(TransformList::new().translate(2.25, 0.0).translate_z(1.0)),
        ])
        .transform_style(TransformStyle::Preserve3d)
        .into()
    };
    let mut window = Window::new(renderer, size);
    let _ = window.frame(scene());
    window.frame(scene())
}

/// The painted stripes occupy [0, 40) × [0, 20) inside the recording's
/// transparent padding. Their edges are texel boundaries. A pixel whose
/// centre selects a black texel lies fully inside the projected plane, so
/// geometric coverage leaves that texel opaque. White and padding both
/// show white over this page.
fn assert_snapped_in_a_context(renderer: fn() -> Renderer) {
    use iced_texture_cache::PixelSnap;
    set_up();
    for policy in [PixelSnap::Auto, PixelSnap::Never] {
        let shot = snapped_in_a_context(renderer(), policy);
        for y in 0..40 {
            for x in 0..80 {
                let texel_x = (f64::from(x) + 0.5 - 2.25).floor() as i32;
                let black = y < 20 && (0..40).contains(&texel_x) && texel_x % 2 == 0;
                let want = if black { 0 } else { 255 };
                let at = ((y * 80 + x) * 4) as usize;
                assert_eq!(
                    shot[at..at + 4],
                    [want, want, want, 255],
                    "{policy:?} at ({x}, {y})"
                );
            }
        }
    }
}

#[test]
fn snap_in_a_context_matches_the_reference() {
    assert_snapped_in_a_context(headless_tiny_skia);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn snap_in_a_context_matches_the_reference_on_the_gpu() {
    assert_snapped_in_a_context(headless_wgpu);
}

// A minified tiled layer shows on its first frame what it shows after.

fn assert_a_minified_tiled_layer_settles_on_its_first_frame(renderer: fn() -> Renderer) {
    set_up();
    force_tiles(true);
    let size = Size::new(160.0, 120.0);
    let scene = || -> El<'static> {
        let wide = layer(canvas(Stripes).width(1400.0).height(50.0)).morph(
            0.5,
            Morph {
                target: Rectangle::new(Point::new(100.0, 70.0), Size::new(40.0, 30.0)),
                radius: 0.0,
                target_radius: 0.0,
            },
        );
        layer(stack![
            solid(Color::WHITE, 160.0, 120.0),
            scrollable(wide).direction(scrollable::Direction::Horizontal(
                scrollable::Scrollbar::new().width(0).scroller_width(0),
            )),
        ])
        .into()
    };
    let mut window = Window::new(renderer(), size);
    let first = window.frame(scene());
    let second = window.frame(scene());
    let third = window.frame(scene());
    force_tiles(false);
    let differ = |a: &[u8], b: &[u8]| a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count();
    assert_eq!(
        (differ(&first, &third), differ(&second, &third)),
        (0, 0),
        "pixels the first and second frames differ from the third by"
    );
}

#[test]
fn a_minified_tiled_layer_settles_on_its_first_frame() {
    assert_a_minified_tiled_layer_settles_on_its_first_frame(headless_tiny_skia);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_a_minified_tiled_layer_settles_on_its_first_frame() {
    assert_a_minified_tiled_layer_settles_on_its_first_frame(headless_wgpu);
}
