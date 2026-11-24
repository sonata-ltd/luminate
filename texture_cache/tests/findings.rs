//! Regression tests for five review findings on round P, each on both
//! backends: (1) a wrapper invisible to every walk, whose drawing depends on
//! the viewport, must not let culled discovery change the picture; (2) a
//! culled pass found unsound must leave the picture a full traversal draws,
//! not its own; (3) report generations that change together must refresh
//! discovery whatever their sum; (4) glass over a 3D context spanning
//! several surface parts reads every part; (5) an unchanged flattened live
//! layer does not record its own texture again frame after frame.
//!
//! The counters are process-wide: one test at a time.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

use std::sync::Mutex;
use std::time::Duration;

use iced::advanced::layout::{self, Layout};
use iced::advanced::renderer::{self, Headless};
use iced::advanced::widget::{Operation, Tree, tree};
use iced::advanced::{Renderer as _, Widget, clipboard};
use iced::time::Instant;
use iced::widget::space;
use iced::{
    Color, Degrees, Element, Event, Length, Padding, Rectangle, Size, Vector, mouse, window,
};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{
    cull_members, discovery_counts, exact_sampling, force_tiles, headless_tiny_skia,
    reset_discovery_counts, simulate_max_texture_size,
};
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::transform::scene::TransformStyle;
use iced_texture_cache::{Renderer, TextureCache, cached, frosted, layer, report, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

static ALONE: Mutex<()> = Mutex::new(());

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const GREEN: Color = Color::from_rgb(0.0, 0.8, 0.0);
const ORANGE: Color = Color::from_rgb(1.0, 0.6, 0.0);

fn alone() -> std::sync::MutexGuard<'static, ()> {
    let guard = ALONE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    exact_sampling(true);
    force_tiles(false);
    simulate_max_texture_size(None);
    cull_members(true);
    guard
}

fn solid(colour: Color, width: f32, height: f32) -> El<'static> {
    iced_texture_cache::container(space())
        .width(width)
        .height(height)
        .style(move |_| iced::widget::container::Style::default().background(colour))
        .into()
}

fn at(content: impl Into<El<'static>>, x: f32, y: f32) -> El<'static> {
    iced_texture_cache::container(content)
        .padding(Padding::default().left(x).top(y))
        .into()
}

fn hidden() -> iced_texture_cache::scrollable::Direction {
    iced_texture_cache::scrollable::Direction::Vertical(
        iced_texture_cache::scrollable::Scrollbar::hidden(),
    )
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
        self.renderer.screenshot(
            Size::new(self.size.width as u32, self.size.height as u32),
            1.0,
            Color::WHITE,
        )
    }
}

fn headless_wgpu() -> Renderer {
    iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
        iced::Font::DEFAULT,
        iced::Pixels(16.0),
        Some("wgpu"),
    ))
    .expect("a GPU adapter is available")
}

fn pixel(shot: &[u8], size: Size, x: usize, y: usize) -> [u8; 3] {
    let at = (y * size.width as usize + x) * 4;
    [shot[at], shot[at + 1], shot[at + 2]]
}

fn is(colour: [u8; 3], want: Color) -> bool {
    let want = [want.r, want.g, want.b].map(|c| (c * 255.0).round() as u8);
    colour.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 40)
}

fn differing(a: &[u8], b: &[u8]) -> usize {
    a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count()
}

/// `frames` of `scene`, culled discovery allowed or not.
fn shots(
    renderer: fn() -> Renderer,
    size: Size,
    culling: bool,
    frames: usize,
    scene: &dyn Fn(usize) -> El<'static>,
) -> Vec<Vec<u8>> {
    cull_members(culling);
    let mut window = Window::new(renderer(), size);
    let shots = (0..frames).map(|i| window.frame(scene(i))).collect();
    cull_members(true);
    shots
}

/// A wrapper invisible to every walk — tag, state, children, diff, layout
/// and `operate` forwarded to its content — that changes how its content is
/// drawn by the viewport it is handed.
struct Forwarding<'a> {
    content: El<'a>,
    behaviour: Behaviour,
}

#[derive(Clone, Copy)]
enum Behaviour {
    /// Clips its content to its bounds only when handed a viewport taller
    /// than 200 px (finding 1).
    ClipsWhenTall,
    /// Hands its content the viewport 20 px shorter (finding 2).
    Shrinks,
}

impl Widget<(), iced::Theme, Renderer> for Forwarding<'_> {
    fn tag(&self) -> tree::Tag {
        self.content.as_widget().tag()
    }
    fn state(&self) -> tree::State {
        self.content.as_widget().state()
    }
    fn children(&self) -> Vec<Tree> {
        self.content.as_widget().children()
    }
    fn diff(&self, tree: &mut Tree) {
        self.content.as_widget().diff(tree);
    }
    fn size(&self) -> Size<Length> {
        self.content.as_widget().size()
    }
    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        self.content.as_widget_mut().layout(tree, renderer, limits)
    }
    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        self.content
            .as_widget_mut()
            .operate(tree, layout, renderer, operation);
    }
    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &iced::Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let content = self.content.as_widget();
        match self.behaviour {
            Behaviour::ClipsWhenTall if viewport.height > 200.0 => {
                renderer.with_layer(layout.bounds(), |renderer| {
                    content.draw(tree, renderer, theme, style, layout, cursor, viewport);
                });
            }
            Behaviour::ClipsWhenTall => {
                content.draw(tree, renderer, theme, style, layout, cursor, viewport);
            }
            Behaviour::Shrinks => {
                let shorter = Rectangle {
                    height: (viewport.height - 20.0).max(0.0),
                    ..*viewport
                };
                content.draw(tree, renderer, theme, style, layout, cursor, &shorter);
            }
        }
    }
}

fn forwarding(content: impl Into<El<'static>>, behaviour: Behaviour) -> El<'static> {
    Element::new(Forwarding {
        content: content.into(),
        behaviour,
    })
}

// 1. A forwarding wrapper that clips only under a tall viewport, around a
// turned member overflowing it, in a list in a live layer: culled discovery
// must not change the picture.

fn clips_when_tall(_: usize) -> El<'static> {
    let member = layer(solid(ORANGE, 40.0, 40.0)).transform(
        TransformList::new()
            .translate(30.0, 30.0)
            .rotate(Degrees(30.0)),
    );
    let wrapped = forwarding(
        iced_texture_cache::container(member)
            .width(60.0)
            .height(40.0),
        Behaviour::ClipsWhenTall,
    );
    let mut rows = vec![wrapped];
    rows.extend((0..39).map(|i| solid(if i % 2 == 0 { RED } else { BLUE }, 100.0, 50.0)));
    layer(
        iced_texture_cache::scrollable(layer(iced_texture_cache::column(rows)).live_at_rest(true))
            .direction(hidden())
            .height(100.0),
    )
    .into()
}

fn assert_an_invisible_viewport_dependent_wrapper_changes_nothing(renderer: fn() -> Renderer) {
    let _alone = alone();
    let size = Size::new(200.0, 100.0);
    reset_discovery_counts();
    let culled = shots(renderer, size, true, 3, &clips_when_tall);
    let counts = discovery_counts();
    let full = shots(renderer, size, false, 3, &clips_when_tall);
    // Not told its content is trusted, the layer traverses in full.
    assert_eq!(counts.culled_passes, 0, "{counts:?}");
    for (frame, (a, b)) in culled.iter().zip(&full).enumerate() {
        assert_eq!(
            differing(a, b),
            0,
            "frame {frame}: the picture differs from a full traversal ({counts:?})"
        );
    }
}

// 2. A forwarding wrapper that shrinks the viewport by 20 px around a column
// (a member, then blue rows), in a layer drawn live in a 100 px scrollable,
// its content trusted to report (so a culled pass runs): the safety net
// finds the pass unsound, and the picture must be the full traversal's.

fn shrinks(_: usize) -> El<'static> {
    let mut rows = vec![El::from(layer(solid(ORANGE, 40.0, 40.0)))];
    rows.extend((0..39).map(|_| solid(BLUE, 100.0, 50.0)));
    let content = forwarding(iced_texture_cache::column(rows), Behaviour::Shrinks);
    iced_texture_cache::scrollable(trusted(layer(content).live_at_rest(true)))
        .direction(hidden())
        .height(100.0)
        .into()
}

fn assert_a_rejected_pass_leaves_the_full_picture(renderer: fn() -> Renderer) {
    let _alone = alone();
    let size = Size::new(200.0, 100.0);
    reset_discovery_counts();
    let culled = shots(renderer, size, true, 3, &shrinks);
    let counts = discovery_counts();
    let full = shots(renderer, size, false, 3, &shrinks);
    assert!(counts.fallbacks >= 1, "the safety net fired: {counts:?}");
    let shown = pixel(&culled[2], size, 50, 95);
    assert!(is(shown, BLUE), "(50, 95) shows {shown:?} ({counts:?})");
    for (frame, (a, b)) in culled.iter().zip(&full).enumerate() {
        assert_eq!(
            differing(a, b),
            0,
            "frame {frame} differs from a full traversal"
        );
    }
}

// 3. Two nested reports whose generations go from (0, 1) to (1, 0): their sum
// stays 1, and the change must still refresh discovery.

fn generations(frame: usize) -> El<'static> {
    let (outer, inner) = if frame < 2 { (0, 1) } else { (1, 0) };
    let rows = iced_texture_cache::column(
        (0..40).map(|i| solid(if i % 2 == 0 { RED } else { BLUE }, 100.0, 50.0)),
    );
    let content = report::reported(report::reported(rows).generation(inner)).generation(outer);
    layer(
        iced_texture_cache::scrollable(trusted(layer(content).live_at_rest(true)))
            .direction(hidden())
            .height(100.0),
    )
    .into()
}

fn assert_generations_that_cancel_still_refresh(renderer: fn() -> Renderer) {
    let _alone = alone();
    let mut window = Window::new(renderer(), Size::new(200.0, 100.0));
    for frame in 0..2 {
        let _ = window.frame(generations(frame));
    }
    reset_discovery_counts();
    let _ = window.frame(generations(2));
    let counts = discovery_counts();
    assert!(
        counts.culled_passes + counts.full_passes >= 1,
        "the generations changed, and nothing was found again: {counts:?}"
    );
}

// 4. Glass over a 3D context whose group surface is in tiles, the pane
// spanning both of the context's surface parts.

fn assert_glass_reads_every_context_part(renderer: fn() -> Renderer) {
    let _alone = alone();
    force_tiles(true);
    let size = Size::new(200.0, 100.0);
    let source = TextureCache::new();
    let scene = || -> El<'static> {
        // As in review.rs: a 3D context, 200 px, at x 1 000 of a group in
        // surface tiles (a member 10 000 px away), across the tiles'
        // boundary near x 1 018; the group moved 900 px left.
        let context = cached(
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
            // Over the context's x 0..90: both parts.
            at(
                frosted(source.clone()).radius(1.0).width(90.0).height(40.0),
                100.0,
                10.0
            ),
        ]
        .into()
    };
    let mut window = Window::new(renderer(), size);
    let mut shot = Vec::new();
    for _ in 0..3 {
        shot = window.frame(scene());
    }
    force_tiles(false);
    let earlier = pixel(&shot, size, 105, 45);
    let red = pixel(&shot, size, 160, 30);
    let later = pixel(&shot, size, 135, 45);
    assert!(
        is(earlier, BLUE),
        "glass over the earlier part shows {earlier:?}"
    );
    assert!(is(red, RED), "glass over the member shows {red:?}");
    assert!(is(later, BLUE), "glass over the later part shows {later:?}");
}

// 4b. The same, the context 1 500 px wide in a window 1 200 px wide, tiles
// forced (so the group's surface is in parts) and a device limit of 1 100
// texels simulated (room for a 1 024-texel tile and its gutters): the parts
// in view together are too large for one texture, so glass reads only the pane and as far around as its blur
// reads. Compared with the same scene drawn from one texture (tiles not
// forced: one part), over the pane.

fn wide_context(source: &TextureCache) -> El<'static> {
    let context = cached(
        source.clone(),
        stack![
            iced_texture_cache::row(
                (0..30).map(|i| { solid(if i % 2 == 0 { BLUE } else { GREEN }, 50.0, 60.0) })
            ),
            layer(solid(RED, 40.0, 40.0)).translate(Vector::new(40.0, 10.0)),
        ],
    )
    .transform_style(TransformStyle::Preserve3d)
    .translate(Vector::new(1000.0, 0.0));
    let group = layer(stack![
        solid(Color::WHITE, 1200.0, 100.0),
        context,
        layer(solid(GREEN, 10.0, 10.0)).translate(Vector::new(10_000.0, 0.0)),
    ])
    .opacity(0.9)
    .translate(Vector::new(-900.0, 0.0));
    stack![
        solid(Color::WHITE, 1200.0, 100.0),
        group,
        solid(Color::WHITE, 1200.0, 100.0),
        // Over the context's x 10..80, across the tiles' boundary near
        // x 1 024 of the group (124 on screen), blurred 6 px.
        at(
            frosted(source.clone()).radius(6.0).width(70.0).height(40.0),
            110.0,
            10.0
        ),
    ]
    .into()
}

fn assert_glass_over_parts_too_large_for_one_texture(renderer: fn() -> Renderer) {
    let _alone = alone();
    let size = Size::new(1200.0, 100.0);
    let shoot = |limited: bool| {
        force_tiles(limited);
        simulate_max_texture_size(limited.then_some(1100));
        let source = TextureCache::new();
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..3 {
            shot = window.frame(wide_context(&source));
        }
        force_tiles(false);
        simulate_max_texture_size(None);
        shot
    };
    let parts = shoot(true);
    let whole = shoot(false);
    let mut worst = (0, (0, 0));
    for y in 10..50 {
        for x in 110..180 {
            let (a, b) = (pixel(&parts, size, x, y), pixel(&whole, size, x, y));
            let d = a
                .iter()
                .zip(b)
                .map(|(a, b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            if d > worst.0 {
                worst = (d, (x, y));
            }
        }
    }
    assert!(
        worst.0 <= 2,
        "glass over the parts differs from glass over one texture by {} at {:?}",
        worst.0,
        worst.1
    );
}

// The simulated device limit itself: past it, `fits` says no and a record
// is refused, on both backends; a layer larger than it is drawn by the
// fallback (in tiles) as it is drawn from one texture without the limit.

fn assert_a_simulated_limit_refuses_oversized_textures(renderer: fn() -> Renderer) {
    use iced_texture_cache::{Record, TextureRenderer};
    let _alone = alone();
    let mut r = renderer();
    simulate_max_texture_size(Some(64));
    assert!(r.fits(Size::new(64, 64)));
    assert!(!r.fits(Size::new(65, 10)));
    let refused = r.record(&TextureCache::new(), Size::new(100, 10), 1.0, |_| {});
    let kept = r.record(&TextureCache::new(), Size::new(64, 64), 1.0, |_| {});
    simulate_max_texture_size(None);
    assert!(matches!(refused, Record::Uncacheable), "{refused:?}");
    assert!(!matches!(kept, Record::Uncacheable), "{kept:?}");
    let size = Size::new(200.0, 100.0);
    let wide = || -> El<'static> {
        layer(iced_texture_cache::row((0..30).map(|i| {
            solid(if i % 2 == 0 { BLUE } else { GREEN }, 50.0, 60.0)
        })))
        .translate(Vector::new(-100.0, 0.0))
        .into()
    };
    let shoot = |max: Option<u32>| {
        simulate_max_texture_size(max);
        let mut window = Window::new(renderer(), size);
        let mut shot = Vec::new();
        for _ in 0..2 {
            shot = window.frame(wide());
        }
        simulate_max_texture_size(None);
        shot
    };
    let limited = shoot(Some(1100));
    let free = shoot(None);
    assert_eq!(differing(&limited, &free), 0, "the fallback draws the same");
}

// 5. A live layer flattened as a plane of a 3D context, unchanged: its own
// texture is not recorded again frame after frame.

fn assert_an_unchanged_flattened_live_layer_records_nothing(renderer: fn() -> Renderer) {
    let _alone = alone();
    let size = Size::new(120.0, 120.0);
    let own = TextureCache::new();
    let scene = || -> El<'static> {
        layer(stack![
            solid(Color::WHITE, 120.0, 120.0),
            at(
                layer(stack![
                    solid(RED, 80.0, 80.0),
                    at(layer(solid(BLUE, 20.0, 20.0)), 50.0, 50.0),
                ])
                .cache(own.clone())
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
    for _ in 0..4 {
        let _ = window.frame(scene());
    }
    let before = own.record_count();
    let mut shot = Vec::new();
    for _ in 0..8 {
        shot = window.frame(scene());
    }
    let recorded = own.record_count() - before;
    assert!(is(pixel(&shot, size, 25, 25), RED), "its own content");
    assert!(is(pixel(&shot, size, 70, 70), BLUE), "its member");
    assert_eq!(
        recorded, 0,
        "own-content records over eight unchanged frames"
    );
}

/// A layer whose content the application trusts to report how it draws.
fn trusted(layer: iced_texture_cache::Layer<'_, ()>) -> iced_texture_cache::Layer<'_, ()> {
    layer.culled_discovery(true)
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
    an_invisible_viewport_dependent_wrapper_changes_nothing =>
        assert_an_invisible_viewport_dependent_wrapper_changes_nothing;
    a_rejected_pass_leaves_the_full_picture => assert_a_rejected_pass_leaves_the_full_picture;
    generations_that_cancel_still_refresh => assert_generations_that_cancel_still_refresh;
    glass_reads_every_context_part => assert_glass_reads_every_context_part;
    glass_over_parts_too_large_for_one_texture =>
        assert_glass_over_parts_too_large_for_one_texture;
    a_simulated_limit_refuses_oversized_textures =>
        assert_a_simulated_limit_refuses_oversized_textures;
    an_unchanged_flattened_live_layer_records_nothing =>
        assert_an_unchanged_flattened_live_layer_records_nothing;
}
