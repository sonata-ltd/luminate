//! Panes of glass over tiled layers: the blur runs across the layer's
//! tiles, in parts of the pane whose inputs carry a gutter as wide as the
//! blur reads, in the frame the pane is drawn — so a pane larger than one
//! texture reads everything under it, on the first frame, without a seam,
//! and equals the same pane over the layer in one texture, byte for byte.
//!
//! Tiles are forced (every texture past one tile counts as too large, so a
//! 1 300 px pane is cut in parts); process-wide, so one test at a time.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

use std::sync::Mutex;
use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::{canvas, space};
use iced::{Color, Event, Point, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::stack;
use iced_texture_cache::testing::{exact_sampling, force_tiles, headless_tiny_skia};
use iced_texture_cache::{Renderer, TextureCache, cached, frosted};
use iced_texture_cache::{container, scrollable};

static ALONE: Mutex<()> = Mutex::new(());

const WINDOW: Size = Size::new(1300.0, 80.0);

// The same pane over the layer in one texture is matched exactly. The
// blur of a part with its gutter is the blur of the whole there, and every read is made in the layer's texel grid with exact
// weights — the inputs are windows of it (`TextureRenderer::note_window`)
// and the GPU's blur chain reads texel by texel — so textures of other
// sizes compute the same numbers. (Before both, 1/255 at 7 776 pixels on
// the CPU and 4 788 on NVIDIA.)

type El<'a> = iced_texture_cache::Element<'a, ()>;

/// Squares of red and blue, 20 px a side, and a white stripe every 97 px.
#[derive(Debug, Clone, Copy)]
struct Pattern;

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Pattern {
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
        frame.fill_rectangle(Point::ORIGIN, bounds.size(), Color::from_rgb(0.0, 0.0, 1.0));
        for y in (0..bounds.height as usize).step_by(20) {
            for x in (0..bounds.width as usize).step_by(20) {
                if (x / 20 + y / 20) % 2 == 0 {
                    frame.fill_rectangle(
                        Point::new(x as f32, y as f32),
                        Size::new(20.0, 20.0),
                        Color::from_rgb(1.0, 0.0, 0.0),
                    );
                }
            }
        }
        for x in (0..bounds.width as usize).step_by(97) {
            frame.fill_rectangle(
                Point::new(x as f32, 0.0),
                Size::new(3.0, bounds.height),
                Color::WHITE,
            );
        }
        vec![frame.into_geometry()]
    }
}

fn scene(source: &TextureCache) -> El<'static> {
    let hidden = || {
        scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0)
    };
    stack![
        container(
            scrollable(cached(
                source.clone(),
                canvas(Pattern).width(4000.0).height(80.0)
            ))
            .direction(scrollable::Direction::Both {
                vertical: hidden(),
                horizontal: hidden(),
            })
        )
        .width(WINDOW.width)
        .height(WINDOW.height),
        // An opaque sheet between: only what the glass reads shows.
        container(space())
            .width(WINDOW.width)
            .height(WINDOW.height)
            .style(|_| container::Style::default().background(Color::WHITE)),
        frosted(source.clone())
            .radius(6.0)
            .width(WINDOW.width)
            .height(WINDOW.height),
    ]
    .into()
}

/// The frames of `scene` from a fresh window, in order.
fn frames(renderer: Renderer, count: usize) -> Vec<Vec<u8>> {
    let mut renderer = renderer;
    let source = TextureCache::new();
    let mut cache = user_interface::Cache::default();
    let mut now = Instant::now();
    let mut out = Vec::new();
    for _ in 0..count {
        now += Duration::from_millis(16);
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(scene(&source), WINDOW, cache, &mut renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            &mut renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = ui.into_cache();
        let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
        out.push(renderer.screenshot(physical, 1.0, Color::WHITE));
    }
    out
}

fn worst(a: &[u8], b: &[u8]) -> (u8, usize) {
    let worst = a
        .iter()
        .zip(b)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    let pixels = a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a != b).count();
    (worst, pixels)
}

/// Every pixel of the pane, on the first frame and after, equals the pane
/// over the layer in one texture exactly; nothing is left
/// white (unread); and the differences are not on the parts' seams.
fn assert_a_pane_larger_than_one_texture_reads_a_tiled_layer(renderer: fn() -> Renderer) {
    let _alone = ALONE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    exact_sampling(true);
    force_tiles(false);
    let reference = frames(renderer(), 3).pop().expect("frames");
    force_tiles(true);
    let tiled = frames(renderer(), 3);
    force_tiles(false);
    let w = WINDOW.width as usize;
    let white = tiled[0]
        .chunks(4)
        .filter(|p| p[..3] == [255, 255, 255])
        .count();
    assert_eq!(white, 0, "unread pixels on the first frame");
    for (frame, shot) in tiled.iter().enumerate() {
        let (difference, pixels) = worst(shot, &reference);
        eprintln!("GLASS frame {frame}: max {difference}, {pixels} px differ");
        assert_eq!(
            (difference, pixels),
            (0, 0),
            "frame {frame}: differs by {difference} at {pixels} px"
        );
    }
    // No line of differences down the pane (a seam between its parts).
    let columns: Vec<usize> = (0..w)
        .map(|x| {
            (0..WINDOW.height as usize)
                .filter(|y| {
                    let at = (y * w + x) * 4;
                    tiled[2][at..at + 4] != reference[at..at + 4]
                })
                .count()
        })
        .collect();
    let full = columns
        .iter()
        .filter(|count| **count == WINDOW.height as usize)
        .count();
    assert_eq!(full, 0, "{full} columns differ from top to bottom");
}

#[test]
fn a_pane_larger_than_one_texture_reads_a_tiled_layer() {
    assert_a_pane_larger_than_one_texture_reads_a_tiled_layer(headless_tiny_skia);
}

mod gpu {
    use super::*;

    fn headless_wgpu() -> Renderer {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            iced::Font::DEFAULT,
            iced::Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_pane_larger_than_one_texture_reads_a_tiled_layer() {
        assert_a_pane_larger_than_one_texture_reads_a_tiled_layer(headless_wgpu);
    }
}
