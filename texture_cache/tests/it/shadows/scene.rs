//! Scene-level contracts for shadows and `Layer::ink_overflow`:
//! - `Layer::ink_overflow` expands extent and does not clip overflowing widget
//!   ink on both `live_at_rest(true)` and cached (`live_at_rest(false)`) layers;
//! - Culled discovery keeps an offscreen box whose outer `box_shadow` or
//!   `text_shadow` reaches into the viewport, and drops it once out of view;
//! - Animated `box_shadow` damage covers both old and new shadow areas with no
//!   ghosting on incremental software present and retained parent snapshots,
//!   while `own_cache` record count stays constant;
//! - Pointer clicks on outer `box_shadow`, `text_shadow`, or outside rounded
//!   corners do not activate a button inside the layer; clicks inside the
//!   rounded border box do.

use std::cell::Cell;

use iced::advanced::layout::{self, Layout};
use iced::advanced::renderer::{self, Quad};
use iced::advanced::widget::Tree;
use iced::advanced::{Renderer as _, Widget};
use iced::widget::{button, container, row, scrollable, space};
use iced::{Border, Color, Length, Padding, Point, Rectangle, Size, Vector, mouse};
use iced_animate::shadow::{BoxShadow, BoxShadowList, TextShadow, TextShadowList};
use iced_animate::{Anim, Progress};
use iced_texture_cache::testing::{SoftwarePresent, cull_members, force_tiles};
use iced_texture_cache::{Layer, Renderer, TextureCache, layer};
use luminate_testkit::tolerance::{assert_category, pixel, rgb};

use super::{El, Window, at, solid};

const RED: Color = Color::from_rgb(0.95, 0.1, 0.1);
const BLUE: Color = Color::from_rgb(0.1, 0.2, 0.95);

/// A custom widget whose layout box is `size`, painting `BLUE` inside its
/// layout bounds and a `halo`-pixel `RED` border extending *outside* its layout
/// bounds to verify `Layer::ink_overflow` never clips declared overflow.
struct OverflowBadge {
    size: Size,
    halo: f32,
}

impl Widget<(), iced::Theme, Renderer> for OverflowBadge {
    fn size(&self) -> Size<Length> {
        Size::new(
            Length::Fixed(self.size.width),
            Length::Fixed(self.size.height),
        )
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        layout::Node::new(limits.resolve(
            Length::Fixed(self.size.width),
            Length::Fixed(self.size.height),
            self.size,
        ))
    }

    fn draw(
        &self,
        _tree: &Tree,
        renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        let outer = Rectangle {
            x: bounds.x - self.halo,
            y: bounds.y - self.halo,
            width: bounds.width + 2.0 * self.halo,
            height: bounds.height + 2.0 * self.halo,
        };
        renderer.fill_quad(
            Quad {
                bounds: outer,
                border: Border::default(),
                shadow: iced::Shadow::default(),
                snap: false,
            },
            RED,
        );
        renderer.fill_quad(
            Quad {
                bounds,
                border: Border::default(),
                shadow: iced::Shadow::default(),
                snap: false,
            },
            BLUE,
        );
    }
}

#[test]
fn ink_overflow_unclipped_on_live_at_rest_and_cached_layers() {
    force_tiles(false);
    let win_size = Size::new(120.0, 120.0);
    let w = win_size.width as u32;

    for live in [true, false] {
        let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
        let badge = El::new(OverflowBadge {
            size: Size::new(40.0, 40.0),
            halo: 12.0,
        });
        let root = at(
            layer(badge)
                .live_at_rest(live)
                .ink_overflow(Padding::new(14.0)),
            40.0,
            40.0,
        );
        let shot = win.frame(root);

        // Centre of layout box (60, 60) is BLUE.
        assert_category(
            rgb(pixel(&shot, w, 60, 60)),
            [26, 51, 242],
            &format!("live={live}: layout interior must be blue"),
        );
        // Overflowing red halo outside layout box [40..80, 40..80] at all 4 sides:
        // (32, 60), (86, 60), (60, 32), (60, 86).
        for (x, y) in [(32, 60), (86, 60), (60, 32), (60, 86)] {
            assert_category(
                rgb(pixel(&shot, w, x, y)),
                [242, 26, 26],
                &format!("live={live}: declared ink_overflow at ({x},{y}) must not be clipped"),
            );
        }
    }

    // Control: without ink_overflow on a cached layer, the red halo 10px past
    // the layout edge is clipped by the texture bounds (BLEED is only 2px).
    let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let badge = El::new(OverflowBadge {
        size: Size::new(40.0, 40.0),
        halo: 12.0,
    });
    let shot = win.frame(at(layer(badge).live_at_rest(false), 40.0, 40.0));
    assert_eq!(
        pixel(&shot, w, 30, 60),
        [255, 255, 255, 255],
        "without ink_overflow, cached layer clips ink well outside layout+BLEED"
    );
}

thread_local! {
    static CULL_DRAWS: Cell<usize> = const { Cell::new(0) };
}

struct CountedSolid {
    colour: Color,
    size: Size,
}

impl Widget<(), iced::Theme, Renderer> for CountedSolid {
    fn size(&self) -> Size<Length> {
        Size::new(
            Length::Fixed(self.size.width),
            Length::Fixed(self.size.height),
        )
    }

    fn layout(
        &mut self,
        _tree: &mut Tree,
        _renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        layout::Node::new(limits.resolve(
            Length::Fixed(self.size.width),
            Length::Fixed(self.size.height),
            self.size,
        ))
    }

    fn draw(
        &self,
        _tree: &Tree,
        renderer: &mut Renderer,
        _theme: &iced::Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
        CULL_DRAWS.with(|c| c.set(c.get() + 1));
        renderer.fill_quad(
            Quad {
                bounds: layout.bounds(),
                border: Border::default(),
                shadow: iced::Shadow::default(),
                snap: false,
            },
            self.colour,
        );
    }
}

fn counted_solid(colour: Color, width: f32, height: f32) -> El<'static> {
    El::new(CountedSolid {
        colour,
        size: Size::new(width, height),
    })
}

fn take_cull_draws() -> usize {
    CULL_DRAWS.with(|c| c.replace(0))
}

fn hidden_horizontal_scroll() -> scrollable::Direction {
    scrollable::Direction::Horizontal(scrollable::Scrollbar::new().width(0).scroller_width(0))
}

fn assert_offscreen_shadow_culling(
    label: &str,
    expected_rgb: [u8; 3],
    build: impl Fn(f32) -> El<'static>,
) {
    force_tiles(false);
    cull_members(true);
    let win_size = Size::new(120.0, 80.0);
    let w = win_size.width as u32;

    let _ = take_cull_draws();
    let mut win_in = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let shot_in = win_in.frame(build(126.0));
    assert!(
        take_cull_draws() > 0,
        "{label}: offscreen box whose shadow enters viewport must NOT be culled"
    );
    assert_category(
        rgb(pixel(&shot_in, w, 112, 40)),
        expected_rgb,
        &format!("{label}: shadow of offscreen layer must paint into viewport"),
    );

    let _ = take_cull_draws();
    let mut win_out = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let shot_out = win_out.frame(build(200.0));
    assert_eq!(
        take_cull_draws(),
        0,
        "{label}: offscreen box whose shadow leaves viewport must be culled"
    );
    assert!(
        shot_out
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| *px == [255, 255, 255, 255]),
        "{label}: culled shadow scene must leave viewport clean white"
    );
}

#[test]
fn culling_keeps_offscreen_box_when_box_shadow_or_text_shadow_reaches_viewport() {
    let win_size = Size::new(120.0, 80.0);

    // 1. Outer box_shadow reaching left from an offscreen box at x = 126.
    let box_shadow = BoxShadowList::from(
        BoxShadow::new(Vector::new(-18.0, 0.0), RED)
            .with_spread(4.0)
            .with_blur_radius(4.0),
    );
    assert_offscreen_shadow_culling("box_shadow", [242, 26, 26], move |x| {
        let child = layer(counted_solid(BLUE, 40.0, 40.0))
            .culled_discovery(true)
            .box_shadow(box_shadow.clone());
        let strip = row![
            space().width(x).height(80.0),
            container(child).padding(Padding {
                top: 20.0,
                right: 0.0,
                bottom: 0.0,
                left: 0.0,
            }),
            space().width(40.0).height(80.0),
        ];
        layer(
            scrollable(layer(strip).live_at_rest(true).culled_discovery(true))
                .direction(hidden_horizontal_scroll())
                .width(win_size.width)
                .height(win_size.height),
        )
        .culled_discovery(true)
        .into()
    });

    // 2. text_shadow reaching left from an offscreen box at x = 126.
    let text_shadow =
        TextShadowList::from(TextShadow::new(Vector::new(-20.0, 0.0), BLUE).with_blur_radius(2.0));
    assert_offscreen_shadow_culling("text_shadow", [26, 51, 242], move |x| {
        let child = layer(counted_solid(RED, 40.0, 40.0))
            .culled_discovery(true)
            .text_shadow(text_shadow.clone());
        let strip = row![
            space().width(x).height(80.0),
            container(child).padding(Padding {
                top: 20.0,
                right: 0.0,
                bottom: 0.0,
                left: 0.0,
            }),
            space().width(40.0).height(80.0),
        ];
        layer(
            scrollable(layer(strip).live_at_rest(true).culled_discovery(true))
                .direction(hidden_horizontal_scroll())
                .width(win_size.width)
                .height(win_size.height),
        )
        .culled_discovery(true)
        .into()
    });
}

fn argb_pixel(buf: &[u32], width: u32, x: u32, y: u32) -> [u8; 3] {
    let px = buf[(y * width + x) as usize];
    [
        ((px >> 16) & 0xff) as u8,
        ((px >> 8) & 0xff) as u8,
        (px & 0xff) as u8,
    ]
}

fn driven_moving_box_shadow(progress: &Progress) -> Anim<BoxShadowList> {
    Anim::driven(progress, |p| {
        if p < 0.5 {
            BoxShadowList::from(BoxShadow::new(Vector::new(-24.0, 0.0), RED).with_blur_radius(4.0))
        } else {
            BoxShadowList::from(BoxShadow::new(Vector::new(24.0, 0.0), BLUE).with_blur_radius(4.0))
        }
    })
}

#[test]
fn animated_box_shadow_software_present_damage_clears_old_area_without_rerecording() {
    force_tiles(false);
    let win_size = Size::new(160.0, 100.0);
    let physical = Size::new(160, 100);
    let w = physical.width;

    let progress = Progress::new(0.0);
    let shadow_anim = driven_moving_box_shadow(&progress);
    let own_cache = TextureCache::new();
    let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let mut surface = SoftwarePresent::new(physical, 1.0);

    let make_scene = || {
        at(
            Layer::with_cache(
                own_cache.clone(),
                solid(Color::from_rgb8(180, 180, 180), 40.0, 40.0),
            )
            .box_shadow(shadow_anim.clone()),
            60.0,
            30.0,
        )
    };

    // Frame 1: shadow on the left (x = 36..60).
    progress.set(0.0);
    win.draw_frame(make_scene(), &[], mouse::Cursor::Unavailable);
    let pixels = surface
        .present(&mut win.renderer, Color::WHITE)
        .expect("present frame 1");
    assert_eq!(own_cache.record_count(), 1, "recorded once on frame 1");
    assert_category(
        argb_pixel(pixels, w, 46, 50),
        [242, 26, 26],
        "frame 1 left shadow is red",
    );
    assert_eq!(
        argb_pixel(pixels, w, 114, 50),
        [255, 255, 255],
        "frame 1 right side is white"
    );

    // Frame 2: shadow moves to the right (x = 100..124). Old left shadow MUST
    // be damaged and cleared to white (no ghosting!), new right shadow MUST be
    // blue, and `own_cache` MUST NOT re-record!
    progress.set(1.0);
    win.draw_frame(make_scene(), &[], mouse::Cursor::Unavailable);
    let pixels = surface
        .present(&mut win.renderer, Color::WHITE)
        .expect("present frame 2");
    assert_eq!(
        own_cache.record_count(),
        1,
        "moving animated box_shadow must NEVER re-record own_cache"
    );
    assert_eq!(
        argb_pixel(pixels, w, 46, 50),
        [255, 255, 255],
        "old left shadow area must be damaged and cleared (no ghosting)"
    );
    assert_category(
        argb_pixel(pixels, w, 114, 50),
        [26, 51, 242],
        "frame 2 right shadow is blue",
    );
}

#[test]
fn animated_box_shadow_retained_parent_damage_clears_old_area_without_rerecording() {
    force_tiles(false);
    let win_size = Size::new(160.0, 100.0);
    let w = win_size.width as u32;

    let progress = Progress::new(0.0);
    let shadow_anim = driven_moving_box_shadow(&progress);
    let child_cache = TextureCache::new();
    let parent_cache = TextureCache::new();
    let mut retained = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let make_retained = || {
        Layer::with_cache(
            parent_cache.clone(),
            container(at(
                Layer::with_cache(
                    child_cache.clone(),
                    solid(Color::from_rgb8(180, 180, 180), 40.0, 40.0),
                )
                .box_shadow(shadow_anim.clone()),
                60.0,
                30.0,
            ))
            .width(win_size.width)
            .height(win_size.height),
        )
        .opacity(0.99)
    };

    progress.set(0.0);
    let shot1 = retained.frame(make_retained());
    assert_eq!(child_cache.record_count(), 1);
    assert_category(
        rgb(pixel(&shot1, w, 46, 50)),
        [242, 26, 26],
        "retained frame 1 left shadow",
    );

    progress.set(1.0);
    let shot2 = retained.frame(make_retained());
    assert_eq!(
        child_cache.record_count(),
        1,
        "retained parent update must not re-record child own_cache"
    );
    assert_eq!(
        rgb(pixel(&shot2, w, 46, 50)),
        [255, 255, 255],
        "retained parent damage must clear old shadow region"
    );
    assert_category(
        rgb(pixel(&shot2, w, 114, 50)),
        [26, 51, 242],
        "retained frame 2 right shadow",
    );
}

#[test]
fn pointer_clicks_ignore_shadows_and_hit_only_inside_rounded_border_box() {
    force_tiles(false);
    let win_size = Size::new(160.0, 160.0);

    let build = || -> El<'static> {
        at(
            layer(
                button(space().width(60.0).height(60.0))
                    .width(60.0)
                    .height(60.0)
                    .padding(0)
                    .on_press(()),
            )
            .border_radius(16.0)
            .box_shadow(
                BoxShadow::new(Vector::new(28.0, 0.0), Color::BLACK)
                    .with_spread(12.0)
                    .with_blur_radius(6.0),
            )
            .text_shadow(
                TextShadow::new(Vector::new(0.0, 28.0), Color::BLACK).with_blur_radius(4.0),
            ),
            50.0,
            50.0,
        )
    };

    let click = |pt: Point| -> usize {
        let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
        let _ = win.frame(build());
        win.click_at(build(), pt);
        win.messages.len()
    };

    // Border box is [50..110, 50..110] with corner radius 16.
    // 1. Click on outer box_shadow to the right (x=125, y=80): must NOT activate.
    assert_eq!(
        click(Point::new(125.0, 80.0)),
        0,
        "clicking outer box_shadow must not activate button"
    );
    // 2. Click on text_shadow below (x=80, y=125): must NOT activate.
    assert_eq!(
        click(Point::new(80.0, 125.0)),
        0,
        "clicking text_shadow must not activate button"
    );
    // 3. Click outside the top-left rounded corner arc at (52, 52): distance
    //    from corner centre (66, 66) is sqrt(196 + 196) = 19.8 > 16 -> must NOT activate.
    assert_eq!(
        click(Point::new(52.0, 52.0)),
        0,
        "clicking outside rounded border-box corner must not activate button"
    );
    // 4. Click inside the rounded border box centre (80, 80): MUST activate.
    assert_eq!(
        click(Point::new(80.0, 80.0)),
        1,
        "clicking centre of rounded border box must activate button"
    );
    // 5. Click inside the top-left corner arc at (60, 60): distance from
    //    corner centre (66, 66) is sqrt(36 + 36) = 8.49 < 16 -> MUST activate.
    assert_eq!(
        click(Point::new(60.0, 60.0)),
        1,
        "clicking inside rounded corner arc must activate button"
    );
}
