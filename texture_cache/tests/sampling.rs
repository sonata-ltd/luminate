//! The contract of wgpu's fast texture reads: a composite of a texture
//! that is all of its layer may be read through the hardware's bilinear
//! filtering (`composite.rs::fast_sampling`), and must then match the
//! texel-by-texel reconstruction (`testing::exact_sampling`) within the
//! tolerance the design note states — over fractional positions, the
//! texture's edges, transparency, scaling, rotation and perspective, for
//! both kernels. Tiles never take the fast path: a tiled layer is the same,
//! byte for byte, either way.
//!
//! Run on each local adapter (`VK_LOADER_DRIVERS_SELECT`); `--nocapture`
//! prints what was measured. The settings are process-wide: one test at a
//! time.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

use std::sync::Mutex;
use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::canvas;
use iced::{Color, Degrees, Event, Point, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::scrollable;
use iced_texture_cache::testing::{exact_sampling, force_tiles};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{FilterQuality, Renderer, layer};

static ALONE: Mutex<()> = Mutex::new(());

const WINDOW: Size = Size::new(96.0, 96.0);

/// The most a channel may differ between the hardware-filtered read and
/// the texel-by-texel one, per kernel: the contract. The hardware rounds
/// each bilinear weight to 1/256 (sub-texel precision 8 bits on the
/// adapters here), at most 1/512 off per axis, at a coordinate it
/// normalises by the texture's size; on a full-contrast pattern that is up
/// to about half a level per axis before the output's own rounding.
/// Measured over this suite on NVIDIA RTX 3050, Intel Iris Xe and llvmpipe:
/// 2 for both kernels, on all three.
const BILINEAR: u8 = 2;
const CATMULL_ROM: u8 = 2;

type El<'a> = iced_texture_cache::Element<'a, ()>;

fn wgpu() -> Renderer {
    iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
        iced::Font::DEFAULT,
        iced::Pixels(16.0),
        Some("wgpu"),
    ))
    .expect("a GPU adapter is available")
}

fn shot(root: &impl Fn() -> El<'static>) -> Vec<u8> {
    let mut renderer = wgpu();
    let mut cache = user_interface::Cache::default();
    let mut now = Instant::now();
    for _ in 0..2 {
        now += Duration::from_millis(16);
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root(), WINDOW, cache, &mut renderer);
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
    }
    let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
    renderer.screenshot(physical, 1.0, Color::from_rgb(0.2, 0.6, 0.3))
}

/// One-pixel checks, a hard edge, a translucent ramp and a transparent hole:
/// the content that shows rounding the most.
#[derive(Debug, Clone, Copy)]
struct Hard(f32);

impl<Message> canvas::Program<Message, iced::Theme, Renderer> for Hard {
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
        for y in 0..40 {
            for x in 0..40 {
                if (x + y) % 2 == 0 {
                    frame.fill_rectangle(
                        Point::new(self.0 + x as f32, y as f32),
                        Size::new(1.0, 1.0),
                        Color::BLACK,
                    );
                }
            }
        }
        frame.fill_rectangle(
            Point::new(self.0 + 40.0, 0.0),
            Size::new(20.0, 40.0),
            Color::from_rgb(1.0, 0.0, 0.0),
        );
        for x in 0..60 {
            frame.fill_rectangle(
                Point::new(self.0 + x as f32, 40.0),
                Size::new(1.0, 20.0),
                Color::from_rgba(0.0, 0.0, 1.0, x as f32 / 60.0),
            );
        }
        vec![frame.into_geometry()]
    }
}

/// The content placed by `map`, read with `filter`: at the window's middle,
/// so its texture's edges show.
fn scene(map: TransformList, filter: FilterQuality) -> El<'static> {
    let hidden = || {
        scrollable::Scrollbar::new()
            .with_width(0)
            .with_scroller_width(0)
    };
    scrollable(
        layer(canvas(Hard(0.0)).width(60.0).height(60.0))
            .filter_quality(filter)
            .transform(map)
            .transform_origin(TransformOrigin::TOP_LEFT),
    )
    .direction(scrollable::Direction::Both {
        vertical: hidden(),
        horizontal: hidden(),
    })
    .into()
}

/// The largest difference of any channel between the fast and the exact
/// read of `root`, and how many pixels differ at all.
fn compare(root: impl Fn() -> El<'static>) -> (u8, usize) {
    exact_sampling(true);
    let exact = shot(&root);
    exact_sampling(false);
    let fast = shot(&root);
    exact_sampling(true);
    let worst = exact
        .iter()
        .zip(&fast)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    let pixels = exact
        .chunks(4)
        .zip(fast.chunks(4))
        .filter(|(a, b)| a != b)
        .count();
    (worst, pixels)
}

fn maps() -> Vec<(String, TransformList)> {
    let mut maps = Vec::new();
    for i in 0..5 {
        for j in 0..5 {
            let (x, y) = (18.0 + i as f32 * 0.23, 17.0 + j as f32 * 0.19);
            maps.push((
                format!("translate {x:.2} {y:.2}"),
                TransformList::new().translate(x, y),
            ));
        }
    }
    for scale in [0.37_f32, 0.5, 0.81, 1.7, 2.3] {
        maps.push((
            format!("scale {scale}"),
            TransformList::new()
                .translate(10.3, 10.6)
                .scale(scale, scale),
        ));
    }
    for degrees in [3.0_f32, 17.0, 45.0, 90.0] {
        maps.push((
            format!("rotate {degrees}"),
            TransformList::new()
                .translate(40.4, 8.7)
                .rotate(Degrees(degrees)),
        ));
    }
    maps.push((
        "perspective".into(),
        TransformList::new()
            .translate(20.0, 20.0)
            .perspective(200.0)
            .rotate_y(Degrees(35.0)),
    ));
    maps
}

#[test]
#[ignore = "needs a GPU adapter"]
fn the_fast_path_keeps_the_contract() {
    let _alone = ALONE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (filter, tolerance) in [
        (FilterQuality::Bilinear, BILINEAR),
        (FilterQuality::CatmullRom, CATMULL_ROM),
    ] {
        let (mut worst, mut pixels, mut cases) = (0, 0, 0);
        for (name, map) in maps() {
            let (difference, count) = compare(move || scene(map.clone(), filter));
            eprintln!("SAMPLING {filter:?} {name}: max {difference}, {count} px");
            assert!(
                difference <= tolerance,
                "{filter:?} {name}: differs by {difference} (contract {tolerance})"
            );
            worst = worst.max(difference);
            pixels += count;
            cases += 1;
        }
        eprintln!("SAMPLING {filter:?}: {cases} maps, max {worst}, {pixels} px differ in all");
    }
}

/// Tiles always read texel by texel: a tiled layer is the same either way,
/// so no tile boundary can round apart.
#[test]
#[ignore = "needs a GPU adapter"]
fn tiles_never_take_the_fast_path() {
    let _alone = ALONE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    force_tiles(true);
    let tiled = || -> El<'static> {
        let hidden = || {
            scrollable::Scrollbar::new()
                .with_width(0)
                .with_scroller_width(0)
        };
        scrollable(
            // The pattern across the boundary of the first two tiles (1022).
            // Turned a little about the layer's corner: 1 000 px along, the
            // pattern drops by under 5 px.
            layer(canvas(Hard(995.0)).width(2000.0).height(60.0))
                .filter_quality(FilterQuality::CatmullRom)
                .transform(
                    TransformList::new()
                        .translate(-990.37, 10.6)
                        .rotate(Degrees(0.25)),
                )
                .transform_origin(TransformOrigin::TOP_LEFT),
        )
        .direction(scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        })
        .into()
    };
    exact_sampling(true);
    let picture = shot(&tiled);
    let drawn = picture
        .chunks(4)
        .filter(|p| p[..3] != [51, 153, 76])
        .count();
    assert!(drawn > 1000, "the pattern is in view: {drawn} px");
    let (difference, count) = compare(tiled);
    force_tiles(false);
    assert_eq!((difference, count), (0, 0));
}
