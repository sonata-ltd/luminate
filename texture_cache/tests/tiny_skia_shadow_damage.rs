//! The software backend's frames: a frame presented over the last one
//! (redrawing only its damage) equals the same frame drawn whole, byte for
//! byte, and a whole frame equals stock `iced_tiny_skia`'s wherever stock
//! is right — quad shadows included.
//!
//! Stock `iced_tiny_skia` 0.14.1 paints a quad's shadow inside the quad's
//! draw, through no clip and outside the quad's damage, and maps text damage
//! with the previous item's transformation (see `tape` and `soft_present`).
//! Each case below fails with the mechanism switched off
//! (`testing::stock_software_frames(true)`, or `LUMINATE_STOCK_SOFTWARE=1`
//! for the whole run): that is iced's own behaviour.
//!
//! Every frame goes through the crate's software [`Renderer`]
//! (`testing::headless_tiny_skia`) and the software compositor's present
//! (`testing::SoftwarePresent`, all of `TinySkiaCompositor::present` but the
//! window). The stock references drive a bare `iced_tiny_skia::Renderer`
//! with the same calls and draw it whole.
#![cfg(feature = "tiny-skia")]

use iced_core::Renderer as _;
#[allow(unused_imports)] // `draw_image`, in builds that draw images
use iced_core::image::{self, Renderer as _};
use iced_core::renderer::Quad;
use iced_core::text;
use iced_core::{
    Background, Border, Color, Font, Pixels, Point, Rectangle, Shadow, Size, Transformation,
    Vector, alignment,
};
use iced_texture_cache::testing::{SoftwarePresent, headless_tiny_skia, stock_software_frames};
use iced_texture_cache::{FrameTarget, Renderer, TextureRenderer};

const BACKGROUND: Color = Color::WHITE;
const BLUE: Color = Color::from_rgb(0.0, 0.4, 1.0);

/// The overview's primary-button glow (`iced_luminate`'s light theme).
fn glow() -> Shadow {
    Shadow {
        color: Color::from_rgba8(50, 145, 233, 0.5),
        offset: Vector::ZERO,
        blur_radius: 10.0,
    }
}

fn quad(x: f32, y: f32, width: f32, height: f32, radius: f32, shadow: Shadow) -> Quad {
    Quad {
        bounds: Rectangle::new(Point::new(x, y), Size::new(width, height)),
        border: Border::default().rounded(radius),
        shadow,
        snap: false,
    }
}

/// Whether the crate's renderer draws images in this build: its wgpu half
/// does only with `image`, and the fallback pair only when both halves do.
const IMAGES: bool = cfg!(any(feature = "image", not(feature = "wgpu")));

/// What a frame draws, on either renderer.
trait Draw: iced_core::Renderer + text::Renderer<Font = Font> {
    /// Draws a red 8×8 image at `at` where this build draws images.
    fn red_image(&mut self, at: Rectangle);
}

fn red() -> image::Image<image::Handle> {
    image::Image {
        handle: image::Handle::from_rgba(8, 8, [255_u8, 0, 0, 255].repeat(64)),
        filter_method: image::FilterMethod::Nearest,
        rotation: iced_core::Radians(0.0),
        border_radius: iced_core::border::Radius::default(),
        opacity: 1.0,
        snap: false,
    }
}

impl Draw for iced_tiny_skia::Renderer {
    fn red_image(&mut self, at: Rectangle) {
        if IMAGES {
            self.draw_image(red(), at, at);
        }
    }
}

impl Draw for Renderer {
    #[cfg(any(feature = "image", not(feature = "wgpu")))]
    fn red_image(&mut self, at: Rectangle) {
        self.draw_image(red(), at, at);
    }

    #[cfg(not(any(feature = "image", not(feature = "wgpu"))))]
    fn red_image(&mut self, _at: Rectangle) {}
}

/// A window and the frames presented into it, through the crate.
struct Window {
    renderer: Renderer,
    present: SoftwarePresent,
    physical: Size<u32>,
    scale: f32,
}

impl Window {
    fn new(physical: Size<u32>, scale: f32) -> Self {
        Self {
            renderer: headless_tiny_skia(),
            present: SoftwarePresent::new(physical, scale),
            physical,
            scale,
        }
    }

    /// Draws `scene` as the next frame and presents it; the window's pixels.
    fn frame(&mut self, scene: impl FnOnce(&mut Renderer)) -> Vec<u32> {
        let target = FrameTarget::new(self.physical, self.scale).expect("a valid target");
        self.renderer.begin_frame(target).expect("not recording");
        scene(&mut self.renderer);
        self.present
            .present(&mut self.renderer, BACKGROUND)
            .expect("drawn for this window")
            .to_vec()
    }
}

/// `scene` drawn whole through the crate: the first present of a window.
fn whole(physical: Size<u32>, scale: f32, scene: impl FnOnce(&mut Renderer)) -> Vec<u32> {
    Window::new(physical, scale).frame(scene)
}

/// `scene` drawn whole by stock `iced_tiny_skia`.
fn stock(
    physical: Size<u32>,
    scale: f32,
    scene: impl FnOnce(&mut iced_tiny_skia::Renderer),
) -> Vec<u32> {
    let viewport = iced_graphics::Viewport::with_physical_size(physical, scale);
    let mut renderer = iced_tiny_skia::Renderer::new(Font::DEFAULT, Pixels(16.0));
    renderer.reset(Rectangle::with_size(viewport.logical_size()));
    scene(&mut renderer);
    let mut pixels = vec![0_u32; physical.width as usize * physical.height as usize];
    let mut mask = tiny_skia::Mask::new(physical.width, physical.height).expect("a mask");
    let mut pixmap = tiny_skia::PixmapMut::from_bytes(
        bytemuck::cast_slice_mut(&mut pixels),
        physical.width,
        physical.height,
    )
    .expect("a pixmap");
    renderer.draw(
        &mut pixmap,
        &mut mask,
        &viewport,
        &[Rectangle::with_size(viewport.logical_size())],
        BACKGROUND,
    );
    pixels
}

/// The pixels that differ, and the first, as `(count, (x, y))`.
fn differing(a: &[u32], b: &[u32], width: u32) -> Option<(usize, (usize, usize))> {
    let width = width as usize;
    let mut first = None;
    let count = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .inspect(|(index, _)| {
            first.get_or_insert((index % width, index / width));
        })
        .count();
    first.map(|first| (count, first))
}

/// Frame `a` then frame `b`, presented one over the other, against `b`
/// drawn whole.
fn over(
    physical: Size<u32>,
    scale: f32,
    a: impl FnOnce(&mut Renderer),
    b: impl Fn(&mut Renderer),
) -> Option<(usize, (usize, usize))> {
    let mut window = Window::new(physical, scale);
    let _ = window.frame(a);
    let presented = window.frame(&b);
    let expected = whole(physical, scale, &b);
    differing(&presented, &expected, physical.width)
}

const SMALL: Size<u32> = Size {
    width: 240,
    height: 200,
};

fn fill(renderer: &mut impl Draw, quad: Quad, color: Color) {
    renderer.fill_quad(quad, Background::Color(color));
}

#[test]
fn a_moved_shadow_leaves_nothing_behind() {
    for scale in [1.0, 1.25, 2.0] {
        let at =
            |y: f32| move |r: &mut Renderer| fill(r, quad(80.0, y, 74.0, 34.0, 8.0, glow()), BLUE);
        assert_eq!(
            over(SMALL, scale, at(120.0), at(80.0)),
            None,
            "scale {scale}"
        );
    }
}

#[test]
fn a_removed_shadow_leaves_nothing_behind() {
    let with = |shadow: Shadow| {
        move |r: &mut Renderer| fill(r, quad(80.0, 80.0, 74.0, 34.0, 8.0, shadow), BLUE)
    };
    assert_eq!(
        over(SMALL, 1.0, with(glow()), with(Shadow::default())),
        None
    );
}

/// A change inside the glowing quad: its damage meets the quad, not all of
/// its shadow, which stock iced paints again whole over pixels not cleared.
#[test]
fn damage_meeting_the_quad_paints_its_shadow_once() {
    let with = |dot: Color| {
        move |r: &mut Renderer| {
            fill(r, quad(80.0, 80.0, 74.0, 34.0, 8.0, glow()), BLUE);
            fill(r, quad(90.0, 90.0, 4.0, 4.0, 0.0, Shadow::default()), dot);
        }
    };
    assert_eq!(
        over(SMALL, 1.0, with(Color::BLACK), with(Color::WHITE)),
        None
    );
}

/// A change inside the shadow only: stock iced culls the quad by its own
/// bounds, so the damage is cleared and the shadow not painted there.
#[test]
fn damage_meeting_only_the_shadow_keeps_it() {
    let with = |dot: Color| {
        move |r: &mut Renderer| {
            fill(r, quad(80.0, 80.0, 74.0, 34.0, 8.0, glow()), BLUE);
            fill(r, quad(156.0, 90.0, 4.0, 4.0, 0.0, Shadow::default()), dot);
        }
    };
    assert_eq!(
        over(
            SMALL,
            1.0,
            with(Color::BLACK),
            with(Color::from_rgb(0.5, 0.5, 0.5))
        ),
        None
    );
}

/// Side observation (b): a neighbour across the glowing quad's edge changes
/// (the overview's Morph button beside its animated gradient): the glow was
/// painted twice at the edge, with a seam where the damage ended.
#[test]
fn a_neighbour_across_the_edge_does_not_double_the_glow() {
    let with = |color: Color| {
        move |r: &mut Renderer| {
            fill(r, quad(80.0, 80.0, 74.0, 34.0, 8.0, glow()), BLUE);
            fill(
                r,
                quad(30.0, 70.0, 70.0, 60.0, 0.0, Shadow::default()),
                color,
            );
        }
    };
    assert_eq!(
        over(
            SMALL,
            1.0,
            with(Color::from_rgb(1.0, 0.3, 0.4)),
            with(Color::from_rgb(0.1, 0.5, 1.0))
        ),
        None
    );
}

/// A glowing quad half out of a clip (a scrolled button): its shadow stays
/// inside the clip, in a whole frame too. Outside the clip the frame is the
/// frame without the quad; inside it, stock iced's.
#[test]
fn a_shadow_stays_inside_its_clip() {
    let clip = Rectangle::new(Point::ORIGIN, Size::new(240.0, 100.0));
    let glowing = quad(80.0, 80.0, 74.0, 34.0, 8.0, glow());
    let ours = whole(SMALL, 1.0, |r| {
        r.with_layer(clip, |r| fill(r, glowing, BLUE));
    });
    let inside = stock(SMALL, 1.0, |r| {
        r.with_layer(clip, |r| fill(r, glowing, BLUE));
    });
    let outside = stock(SMALL, 1.0, |_| {});
    let expected: Vec<u32> = (0..SMALL.height as usize)
        .flat_map(|y| (0..SMALL.width as usize).map(move |x| (x, y)))
        .map(|(x, y)| {
            let index = y * SMALL.width as usize + x;
            if (y as f32) < clip.height {
                inside[index]
            } else {
                outside[index]
            }
        })
        .collect();
    assert_ne!(
        inside, outside,
        "the shadow reaches past the clip in stock iced"
    );
    assert_eq!(differing(&ours, &expected, SMALL.width), None);
}

/// A scene whose order matters everywhere around a shadow: before the
/// glowing quad an image, a nested layer and text overlapping its glow
/// (stock iced draws each above the glow); after it a quad overlapping it
/// (below the image and text, above the glow); several shadows, fractional
/// places, radii, offsets and a transformation.
fn ordered(r: &mut impl Draw) {
    r.red_image(Rectangle::new(Point::new(100.0, 72.0), Size::new(8.0, 8.0)));
    r.with_layer(
        Rectangle::new(Point::ORIGIN, Size::new(240.0, 200.0)),
        |r| {
            fill(
                r,
                quad(72.0, 90.0, 8.0, 8.0, 0.0, Shadow::default()),
                Color::from_rgb(1.0, 0.0, 0.0),
            );
        },
    );
    r.fill_text(
        text::Text {
            content: "\u{e800}\u{f00c}".to_owned(),
            bounds: Size::new(60.0, 30.0),
            size: Pixels(18.0),
            line_height: text::LineHeight::default(),
            font: Font::with_name("Iced-Icons"),
            align_x: text::Alignment::Left,
            align_y: alignment::Vertical::Top,
            shaping: text::Shaping::Basic,
            wrapping: text::Wrapping::None,
        },
        Point::new(140.0, 66.0),
        Color::BLACK,
        Rectangle::new(Point::ORIGIN, Size::new(240.0, 200.0)),
    );
    fill(r, quad(80.3, 79.6, 74.0, 34.0, 8.0, glow()), BLUE);
    // A shadow 25 pixels wide at 0.75, (13.4 + 20) × 0.75: its image is
    // padded with transparent texels (`tape::exact_placement`).
    fill(r, quad(24.0, 30.0, 13.4, 13.4, 3.0, glow()), BLUE);
    fill(
        r,
        quad(140.0, 100.0, 30.0, 30.0, 4.0, Shadow::default()),
        Color::from_rgb(0.2, 0.7, 0.2),
    );
    r.with_transformation(Transformation::translate(10.5, 120.25), |r| {
        let mut offset = glow();
        offset.offset = Vector::new(2.5, 3.0);
        offset.blur_radius = 6.5;
        fill(
            r,
            quad(20.0, 10.0, 50.0, 24.0, 17.0, offset),
            Color::from_rgb(0.9, 0.3, 0.1),
        );
        fill(r, quad(100.25, 5.75, 40.0, 30.0, 0.0, glow()), BLUE);
    });
}

/// Whole frames equal stock iced's wherever stock is right (every shadow
/// inside its layer), draw order included, at whole and fractional scales.
#[test]
fn whole_frames_equal_stock_iced_at_every_scale() {
    for scale in [1.0, 0.75, 1.1, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0] {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let physical = Size::new((240.0 * scale) as u32, (200.0 * scale) as u32);
        let ours = whole(physical, scale, ordered);
        let theirs = stock(physical, scale, ordered);
        let inked = theirs.iter().filter(|&&pixel| pixel != theirs[0]).count();
        assert!(inked > 1000, "scale {scale}: the scene is drawn");
        assert_eq!(
            differing(&ours, &theirs, physical.width),
            None,
            "scale {scale}"
        );
    }
}

/// The same scene presented over a scrolled copy of itself.
#[test]
fn a_scrolled_ordered_scene_is_redrawn_whole() {
    for scale in [1.0, 1.25, 1.75] {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let physical = Size::new((240.0 * scale) as u32, (200.0 * scale) as u32);
        let at = |dy: f32| {
            move |r: &mut Renderer| {
                r.with_translation(Vector::new(0.0, dy), ordered);
            }
        };
        assert_eq!(
            over(physical, scale, at(37.0), at(0.0)),
            None,
            "scale {scale}"
        );
    }
}

/// Side observation (a): a translated canvas text group (here with no text,
/// as the overview's hero icon) at a layer's first text index, followed in
/// the next frame by a label there. Stock iced maps the label's damage with
/// the group's translation, and the label is never drawn where it is.
#[cfg(feature = "canvas")]
#[test]
fn text_after_a_translated_text_group_is_drawn() {
    use iced_core::text::Renderer as _;
    use iced_graphics::geometry::Renderer as _;
    use iced_graphics::geometry::frame::Backend as _;

    let label = |r: &mut Renderer, y: f32| {
        r.fill_text(
            text::Text {
                content: "\u{e800}\u{f00c}\u{e801}".to_owned(),
                bounds: Size::new(200.0, 40.0),
                size: Pixels(20.0),
                line_height: text::LineHeight::default(),
                font: Font::with_name("Iced-Icons"),
                align_x: text::Alignment::Left,
                align_y: alignment::Vertical::Top,
                shaping: text::Shaping::Basic,
                wrapping: text::Wrapping::None,
            },
            Point::new(10.0, y),
            Color::BLACK,
            Rectangle::with_size(Size::new(240.0, 200.0)),
        );
    };
    let first = |r: &mut Renderer| {
        let mut frame = r.new_frame(Rectangle::with_size(Size::new(20.0, 20.0)));
        frame.fill_rectangle(
            Point::ORIGIN,
            Size::new(4.0, 4.0),
            Color::from_rgb(0.0, 0.6, 0.0),
        );
        let geometry = frame.into_geometry();
        r.with_translation(Vector::new(400.0, 0.0), |r| r.draw_geometry(geometry));
        label(r, 150.0);
    };
    let second = |r: &mut Renderer| label(r, 10.0);
    let drawn = whole(SMALL, 1.0, second);
    assert!(
        drawn.iter().filter(|&&pixel| pixel != drawn[0]).count() > 50,
        "the label is drawn"
    );
    assert_eq!(over(SMALL, 1.0, first, second), None);
}

/// The cases above with the mechanism switched off: stock iced's behaviour
/// (what each case guards against) is still what `iced_tiny_skia` does.
#[test]
fn stock_iced_still_fails_them() {
    stock_software_frames(true);
    let at = |y: f32| move |r: &mut Renderer| fill(r, quad(80.0, y, 74.0, 34.0, 8.0, glow()), BLUE);
    let moved = over(SMALL, 1.0, at(120.0), at(80.0));
    stock_software_frames(false);
    assert!(moved.is_some(), "stock iced leaves the moved glow behind");
}
