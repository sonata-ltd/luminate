//! Layers of extreme extent, from twenty thousand pixels to `f32::MAX`:
//! drawn in tiles without a panic, showing what they should where they
//! should, with the work of a frame bounded whatever the extent.
//!
//! Every layer is a square of four vertical stripes (red, green, blue,
//! yellow), viewed whole, at its far end, at half size near its far end and
//! across the boundary between two stripes. What each view shows is worked
//! out in `f64` from the layer's layout; only pixels the `f32` arithmetic of
//! the layout and of the maps cannot place (near a stripe's edge) are left
//! unchecked.
//!
//! Uses the test hooks, which act on the test's thread only (see
//! `testing`), so the tests run in parallel. Every assertion runs on both
//! backends.
#![cfg(all(feature = "tiny-skia", feature = "canvas"))]

// The f64 references (`luminate_testkit::space`), named apart from iced's `space` widget.
use luminate_testkit::space as model;

use model::{Space, opaque_over};
use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::widget::scrollable;
use iced::widget::{container, row, space};
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::{content_draws, force_tiles, headless_tiny_skia, tile_work};
use iced_texture_cache::transform::{TransformList, TransformOrigin};
use iced_texture_cache::{Renderer, layer, stack};

/// Video memory a GPU renderer of a test here is expected to use, in MiB,
/// where it is more than the file's default (`headless_wgpu`); measured
/// per test on an RTX 3050 laptop GPU, with a quarter's headroom.
const GPU_MIB: &[(&str, u64)] = &[
    ("gpu::a_layer_ten_billion_long", 736),
    ("gpu::a_layer_three_billion_long", 384),
    ("gpu::a_layer_nearly_f32_max_long", 352),
];

const WINDOW: Size = Size::new(120.0, 90.0);

/// Per frame, at most: cells of tile grids looked at, own tiles recorded,
/// full-resolution (or base-level) areas drawn. Each is a constant of the
/// tiling (`MAX_TILES`, the levels, the areas a coarse tile is assembled
/// from), not of the layer's extent.
const MAX_VISITS_PER_FRAME: u64 = 40_000;
const MAX_RECORDS_PER_FRAME: u64 = 64;
const MAX_AREAS_PER_FRAME: u64 = 64 * 256;

const COLOURS: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]];

type El<'a> = iced_texture_cache::Element<'a, ()>;

struct Window {
    renderer: Renderer,
    cache: Option<user_interface::Cache>,
    now: Instant,
}

impl Window {
    fn new(renderer: Renderer) -> Self {
        Self {
            renderer,
            cache: Some(user_interface::Cache::default()),
            now: Instant::now(),
        }
    }

    fn frame(&mut self, root: El<'_>) -> Vec<u8> {
        self.now += Duration::from_millis(16);
        let cache = self.cache.take().expect("returned after every frame");
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root, WINDOW, cache, &mut self.renderer);
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(self.now))],
            mouse::Cursor::Unavailable,
            &mut self.renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        self.renderer.reset(Rectangle::with_size(WINDOW));
        ui.draw(
            &mut self.renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        self.cache = Some(ui.into_cache());
        let physical = Size::new(WINDOW.width as u32, WINDOW.height as u32);
        crate::digest::note(self.renderer.screenshot(physical, 1.0, Color::WHITE))
    }
}

/// Content of any size, laid out where it is, the window's size whatever
/// its own.
fn unbounded(content: impl Into<El<'static>>) -> El<'static> {
    let hidden = || scrollable::Scrollbar::new().width(0).scroller_width(0);
    scrollable(content.into())
        .direction(scrollable::Direction::Both {
            vertical: hidden(),
            horizontal: hidden(),
        })
        .into()
}

fn solid(colour: [u8; 3], width: f32, height: f32) -> El<'static> {
    let colour = Color::from_rgb8(colour[0], colour[1], colour[2]);
    container(space().width(width).height(height))
        .style(move |_| container::Style::default().background(colour))
        .into()
}

/// A square layer `side` long of four vertical stripes, drawn under
/// `scale` about its top-left corner and then moved by `(x, y)`.
fn stripes(side: f32, scale: f32, x: f32, y: f32) -> El<'static> {
    let stripe = side / 4.0;
    unbounded(
        layer(row(COLOURS.map(|colour| solid(colour, stripe, side))))
            .transform(TransformList::new().translate(x, y).scale(scale, scale))
            .transform_origin(TransformOrigin::TOP_LEFT),
    )
}

/// A view of a layer `side` long: the layout point at the window's centre
/// and the scale.
#[derive(Debug, Clone, Copy)]
struct View {
    name: &'static str,
    /// The layout point at the window's centre, as fractions of `side`.
    centre: (f64, f64),
    /// The scale; `None` fits the layer in 80 pixels, or is the smallest
    /// a layer is drawn at (see [`smallest`]).
    scale: Option<f64>,
}

const VIEWS: [View; 5] = [
    View {
        name: "its far end at full size",
        centre: (0.9, 0.5),
        scale: Some(1.0),
    },
    View {
        name: "its far end at half size",
        centre: (0.9, 0.5),
        scale: Some(0.5),
    },
    View {
        name: "across the middle stripes' boundary",
        centre: (0.5, 0.5),
        scale: Some(1.0),
    },
    View {
        name: "its far corner at full size",
        centre: (1.0, 1.0),
        scale: Some(1.0),
    },
    View {
        name: "as small as it may be",
        centre: (0.5, 0.5),
        scale: None,
    },
];

/// The scale that fits a layer `side` long in 80 pixels, or the smallest a
/// layer is drawn at if that is smaller: a map whose determinant is below
/// `1e-8` (a uniform scale below `1e-4`) collapses it, and it is hidden
/// (`iced_animate`'s `SINGULAR`, by design).
fn smallest(side: f32) -> f64 {
    (80.0 / f64::from(side)).max(1.25e-4)
}

/// The colours a window pixel may show: the one region under it (a stripe
/// or the background past the layer), or — where `f32` cannot place an
/// edge to within a few pixels — any region within that reach, or a blend
/// of two of them and the background: past `f32`'s exact range iced's own
/// quads meet at rounded edges (`(x + t)·s + w·s` against
/// `(x + w + t)·s`), leaving hairlines a coarse texel spreads.
fn expected(side: f32, view: View, x: u32, y: u32) -> Vec<[u8; 3]> {
    let side64 = f64::from(side);
    let scale = view.scale.unwrap_or_else(|| smallest(side));
    let (cx, cy) = (view.centre.0 * side64, view.centre.1 * side64);
    let centre = (
        f64::from(WINDOW.width) / 2.0,
        f64::from(WINDOW.height) / 2.0,
    );
    // The layout point the pixel's centre shows.
    let px = cx + (f64::from(x) + 0.5 - centre.0) / scale;
    let py = cy + (f64::from(y) + 0.5 - centre.1) / scale;
    // How far `f32` may move what is drawn, in device pixels: its spacing
    // at the layout's magnitude and at the map's translation, a few times
    // over, plus the reconstruction's reach.
    let ulp = |value: f64| {
        let value = value.abs() as f32;
        f64::from(f32::from_bits(value.to_bits() + 1) - value)
    };
    let slack = 4.0 * (ulp(side64) * scale + ulp(cx * scale) + ulp(cy * scale)) + 3.0;
    // And two of the layer's texels: past `2^24` texels a side it is
    // recorded coarser (`geometry::addressable_scale`), its texels wider
    // than a unit.
    let texel = (side64 + 4.0) / f64::from(1_u32 << 24);
    let reach = slack / scale + 2.0 * texel.max(1.0);
    let stripe = side64 / 4.0;
    let region = |px: f64, py: f64| {
        if px < 0.0 || px >= side64 || py < 0.0 || py >= side64 {
            [255, 255, 255]
        } else {
            COLOURS[((px / stripe) as usize).min(3)]
        }
    };
    let mut colours = Vec::new();
    for dx in [-reach, 0.0, reach] {
        for dy in [-reach, 0.0, reach] {
            let colour = region(px + dx, py + dy);
            if !colours.contains(&colour) {
                colours.push(colour);
            }
        }
    }
    // Every stripe edge within reach, in case one lies between the probes.
    for i in 0..=4 {
        let edge = f64::from(i) * stripe;
        if (px - edge).abs() < reach && (0.0..side64).contains(&py) {
            for colour in [
                region(edge - stripe / 2.0, py),
                region(edge + stripe / 2.0, py),
            ] {
                if !colours.contains(&colour) {
                    colours.push(colour);
                }
            }
        }
    }
    colours
}

/// Whether `got` is the one colour of `colours` within two levels, or
/// (among several) within three of a blend of two of them and the
/// background.
fn shows(got: [u8; 3], colours: &[[u8; 3]]) -> bool {
    let near = |a: [f64; 3], tolerance: f64| {
        got.iter()
            .zip(a)
            .all(|(g, a)| (f64::from(*g) - a).abs() <= tolerance)
    };
    let as_f64 = |c: [u8; 3]| c.map(f64::from);
    if colours.iter().any(|c| near(as_f64(*c), 2.5)) {
        return true;
    }
    if colours.len() < 2 {
        return false;
    }
    let white = [255.0; 3];
    let steps = 64;
    // A blend as an edge's coverage makes it (in the target's encoding), or
    // as a prefiltered level averages it (in linear light, `reduce.rs`): a
    // view minified past one texel per pixel is drawn from a coarser level
    // (round 8), whose texels straddling a stripe's edge are such averages.
    let linear = |v: f64| {
        let v = v / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let encoded = |v: f64| {
        let v = if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        v * 255.0
    };
    let srgb_blend = |a: [f64; 3], b: [f64; 3]| {
        (0..=steps).any(|i| {
            let t = f64::from(i) / f64::from(steps);
            (0..=steps).any(|j| {
                let w = f64::from(j) / f64::from(steps);
                near(
                    [0, 1, 2].map(|c| w * white[c] + (1.0 - w) * (a[c] + t * (b[c] - a[c]))),
                    3.5,
                )
            })
        })
    };
    // A prefiltered level averages two stripes in linear light
    // (`reduce.rs`); the composite then interpolates such texels in the
    // texture's encoding and lays the pixel over the white background by
    // its coverage there: `w·white + (1 − w)·(u·m(t₁) + (1 − u)·m(t₂))`,
    // `m(t)` the encoded linear-light mix — for each pair of mixes on a
    // grid, the closest `u` and `w` (least squares over the channels).
    let linear_blend = |from: [f64; 3], to: [f64; 3]| {
        let (from, to) = (from.map(linear), to.map(linear));
        let fine = 32;
        let mix = |step: u32| {
            let along = f64::from(step) / f64::from(fine);
            [0, 1, 2].map(|c| encoded(from[c] + along * (to[c] - from[c])))
        };
        let seen = got.map(f64::from);
        (0..=fine).any(|first| {
            (first..=fine).any(|second| {
                let (one, other) = (mix(first), mix(second));
                // seen − other = u'·(one − other) + w·(white − other),
                // `u' = (1 − w)·u`: linear in `u'` and `w`.
                let toward_one = [0, 1, 2].map(|c| one[c] - other[c]);
                let toward_white = [0, 1, 2].map(|c| white[c] - other[c]);
                let rest = [0, 1, 2].map(|c| seen[c] - other[c]);
                let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
                let (oo, ow, ww) = (
                    dot(toward_one, toward_one),
                    dot(toward_one, toward_white),
                    dot(toward_white, toward_white),
                );
                let (or, wr) = (dot(toward_one, rest), dot(toward_white, rest));
                let det = oo * ww - ow * ow;
                let (share, cover) = if det.abs() > 1e-9 {
                    ((or * ww - wr * ow) / det, (wr * oo - or * ow) / det)
                } else if ww > 1e-9 {
                    (0.0, wr / ww)
                } else if oo > 1e-9 {
                    (or / oo, 0.0)
                } else {
                    (0.0, 0.0)
                };
                let cover = cover.clamp(0.0, 1.0);
                let share = share.clamp(0.0, 1.0 - cover);
                near(
                    [0, 1, 2].map(|c| other[c] + share * toward_one[c] + cover * toward_white[c]),
                    3.5,
                )
            })
        })
    };
    colours.iter().any(|a| {
        colours.iter().any(|b| {
            let (a, b) = (as_f64(*a), as_f64(*b));
            srgb_blend(a, b) || linear_blend(a, b)
        })
    })
}

/// `view` of a layer `side` long on `renderer`, at rest (the first frame
/// records, the second shows it), and the most work a frame of the two
/// did: cells looked at, own tiles recorded, areas drawn.
fn view_of(renderer: fn() -> Renderer, side: f32, view: View) -> (Vec<u8>, (u64, u64, u64)) {
    let side64 = f64::from(side);
    let scale = view.scale.unwrap_or_else(|| smallest(side));
    let (cx, cy) = (view.centre.0 * side64, view.centre.1 * side64);
    let x = f64::from(WINDOW.width) / 2.0 - cx * scale;
    let y = f64::from(WINDOW.height) / 2.0 - cy * scale;
    let scene = || stripes(side, scale as f32, x as f32, y as f32);
    let mut window = Window::new(renderer());
    let mut shot = Vec::new();
    let mut worst = (0, 0, 0);
    for _ in 0..2 {
        let (visits, records) = tile_work();
        let (_, areas, _, _) = content_draws();
        shot = window.frame(scene());
        let (visits_after, records_after) = tile_work();
        let (_, areas_after, _, _) = content_draws();
        worst.0 = worst.0.max(visits_after - visits);
        worst.1 = worst.1.max(records_after - records);
        worst.2 = worst.2.max(areas_after - areas);
    }
    (shot, worst)
}

/// Every view of a layer `side` long, on `renderer`: no panic, the picture
/// it should be, and a bounded amount of work each frame.
fn assert_extreme_layer_shows_what_it_should(renderer: fn() -> Renderer, side: f32) {
    let mut failures = Vec::new();
    for view in VIEWS {
        let (shot, worst) = view_of(renderer, side, view);
        let (mut exact, mut wrong) = (0, 0);
        let mut first_wrong = None;
        for py in 0..WINDOW.height as u32 {
            for px in 0..WINDOW.width as u32 {
                let colours = expected(side, view, px, py);
                if colours.len() == 1 {
                    exact += 1;
                }
                let at = ((py * WINDOW.width as u32 + px) * 4) as usize;
                let got = [shot[at], shot[at + 1], shot[at + 2]];
                if !shows(got, &colours) {
                    wrong += 1;
                    first_wrong.get_or_insert((px, py, colours, got));
                }
            }
        }
        if wrong > 0 {
            failures.push(format!(
                "{}: {wrong} pixels wrong ({exact} placed exactly), first {first_wrong:?}",
                view.name
            ));
        }
        if worst.0 > MAX_VISITS_PER_FRAME
            || worst.1 > MAX_RECORDS_PER_FRAME
            || worst.2 > MAX_AREAS_PER_FRAME
        {
            failures.push(format!(
                "{}: per frame {} cells looked at, {} tiles recorded, {} areas drawn",
                view.name, worst.0, worst.1, worst.2
            ));
        }
    }
    assert!(failures.is_empty(), "side {side}:\n{}", failures.join("\n"));
}

/// A group (opacity with a member) whose member lies three trillion units
/// away: its surface grows to hold it, and its own content still shows,
/// crisp, where it is. (The member is scaled to fifty million units: one
/// shorter than `f32`'s spacing there, 262 144, has no extent at all.)
fn assert_a_group_with_a_far_member_shows_its_content(renderer: fn() -> Renderer) {
    let scene = || -> El<'static> {
        let member = layer(solid([0, 0, 255], 50.0, 50.0))
            .transform(TransformList::new().translate(3e12, 0.0).scale(1e6, 1e6))
            .transform_origin(TransformOrigin::TOP_LEFT);
        unbounded(layer(stack![solid([255, 0, 0], 100.0, 80.0), member]).opacity(0.5))
    };
    let mut window = Window::new(renderer());
    let _ = window.frame(scene());
    let shot = window.frame(scene());
    let pixel = |x: usize, y: usize| {
        let at = (y * WINDOW.width as usize + x) * 4;
        [shot[at], shot[at + 1], shot[at + 2]]
    };
    // Red at half opacity over white, to its edge, as the backend blends
    // (linear light on wgpu, encoded bytes on tiny-skia; the surface's
    // opaque red is stored exactly, its composite once); white past it.
    let space = Space::of(&window.renderer);
    let (lo, hi) = opaque_over(space, 0, 0.5, 255);
    for (x, y) in [(1, 1), (50, 40), (98, 78)] {
        let got = pixel(x, y);
        assert!(
            got[0] == 255 && (lo..=hi).contains(&got[1]) && (lo..=hi).contains(&got[2]),
            "({x}, {y}) is {got:?}, want [255, {lo}..={hi}, {lo}..={hi}] ({space:?})"
        );
    }
    assert_eq!(pixel(110, 40), [255, 255, 255]);
    assert_eq!(pixel(50, 85), [255, 255, 255]);
}

/// Every view of a layer `side` long is the same picture on both
/// backends wherever `f32` places the content exactly: within two levels
/// per channel (the composite's own measured bound between them). At an
/// edge `f32` cannot place, each backend shows what its own rasteriser drew
/// there, magnified when the layer is recorded coarser than its view.
fn backends_disagree(side: f32, wgpu: fn() -> Renderer) -> Vec<String> {
    force_tiles(true);
    let mut failures = Vec::new();
    for view in VIEWS {
        let (software, _) = view_of(headless_tiny_skia, side, view);
        let (gpu, _) = view_of(wgpu, side, view);
        let (mut differing, mut worst) = (0, 0);
        for y in 0..WINDOW.height as u32 {
            for x in 0..WINDOW.width as u32 {
                // Where `f32` places the content's edges exactly: elsewhere
                // each backend's own rasteriser draws the edge iced hands it
                // (see `iced_draws_quads_meeting_at_a_fraction_differently`).
                if expected(side, view, x, y).len() != 1 {
                    continue;
                }
                let at = ((y * WINDOW.width as u32 + x) * 4) as usize;
                for channel in at..at + 4 {
                    let difference = software[channel].abs_diff(gpu[channel]);
                    worst = worst.max(difference);
                    // Away from edges: tiny-skia's raster as the
                    // reference, within the GPU's rounding.
                    differing += usize::from(
                        difference > luminate_testkit::tolerance::GPU_VS_REFERENCE.levels,
                    );
                }
            }
        }
        if differing > 0 {
            failures.push(format!(
                "side {side}, {}: {differing} channels differ by more than 2 (worst {worst}; {})",
                view.name,
                luminate_testkit::tolerance::GPU_VS_REFERENCE.reason
            ));
        }
    }
    force_tiles(false);
    failures
}

/// A one-pixel checkerboard, black and white.
#[derive(Debug, Clone, Copy)]
struct Checks;

impl<Message> iced::widget::canvas::Program<Message, iced::Theme, Renderer> for Checks {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: iced::mouse::Cursor,
    ) -> Vec<iced::widget::canvas::Geometry<Renderer>> {
        let mut frame = iced::widget::canvas::Frame::new(renderer, bounds.size());
        frame.fill_rectangle(iced::Point::ORIGIN, bounds.size(), Color::WHITE);
        for y in 0..bounds.height as u32 {
            for x in (y % 2..bounds.width as u32).step_by(2) {
                frame.fill_rectangle(
                    iced::Point::new(x as f32, y as f32),
                    Size::new(1.0, 1.0),
                    Color::BLACK,
                );
            }
        }
        vec![frame.into_geometry()]
    }
}

/// A one-pixel checkerboard twelve million pixels along a layer (past
/// `2^23`, where `f32` no longer holds a pixel's centre, `x.5`), shown at
/// rest at full size: every pixel black or white as the checkerboard is,
/// as a thousand pixels along — not shifted by a pixel, as it was when the
/// tile was composited in the layer's own coordinates (see
/// `node::draw_tile`).
fn assert_the_far_end_of_a_long_layer_is_crisp(renderer: fn() -> Renderer) {
    force_tiles(true);
    let scene = |away: f32| -> El<'static> {
        unbounded(
            layer(row![
                space().width(away).height(WINDOW.height),
                iced::widget::canvas(Checks).width(100.0).height(40.0)
            ])
            .transform(TransformList::new().translate(10.0 - away, 10.0))
            .transform_origin(TransformOrigin::TOP_LEFT),
        )
    };
    let shot = |away: f32| {
        let mut window = Window::new(renderer());
        let _ = window.frame(scene(away));
        window.frame(scene(away))
    };
    let mut failures = Vec::new();
    for away in [1000.0, 12_000_000.0] {
        let image = shot(away);
        let mut wrong = 0;
        let mut first = None;
        for y in 10..50 {
            for x in 10..110 {
                let black = (x - 10 + y - 10) % 2 == 0;
                let want = if black { [0, 0, 0] } else { [255, 255, 255] };
                let at = (y * WINDOW.width as usize + x) * 4;
                let got = [image[at], image[at + 1], image[at + 2]];
                // A checker square's interior against its colour.
                if !luminate_testkit::tolerance::GPU_VS_REFERENCE.holds_px(&got, &want) {
                    wrong += 1;
                    first.get_or_insert((x, y, got));
                }
            }
        }
        if wrong > 0 {
            failures.push(format!(
                "{away} along: {wrong} pixels wrong, first {first:?}"
            ));
        }
    }
    force_tiles(false);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

macro_rules! sides {
    ($($name:ident => $side:expr),* $(,)?) => {
        $(
            fn $name(renderer: fn() -> Renderer) {
                // Tiles past 1 024 texels on both backends alike, whatever
                // the device's own limit.
                force_tiles(true);
                assert_extreme_layer_shows_what_it_should(renderer, $side);
                force_tiles(false);
            }
        )*
    };
}

sides! {
    twenty_thousand => 2e4,
    three_billion => 3e9,
    ten_billion => 1e10,
    a_trillion => 1e12,
    ten_to_the_twenty => 1e20,
    ten_to_the_thirty => 1e30,
    nearly_f32_max => 3e38,
}

macro_rules! on_both {
    ($($name:ident => $assert:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                $assert(headless_tiny_skia);
            }
        )*
        mod gpu {
            use super::*;
            fn headless_wgpu() -> Renderer {
                luminate_testkit::gpu::wgpu_for(GPU_MIB, 224)
            }
            $(
                #[test]
                #[ignore = "needs a GPU adapter"]
                fn $name() {
                    $assert(headless_wgpu);
                }
            )*

            /// Not this crate: iced's two backends draw two quads that meet
            /// at a fraction of a pixel differently — tiny-skia anti-aliases
            /// both edges and lets the background through, wgpu does not —
            /// with no layer and no tile involved. A layer recorded coarser
            /// than its view (`geometry::addressable_scale`) magnifies that
            /// pixel.
            #[test]
            #[ignore = "needs a GPU adapter"]
            fn iced_draws_quads_meeting_at_a_fraction_differently() {
                let scene = || -> El<'static> {
                    row![solid([0, 255, 0], 10.3, 20.0), solid([0, 0, 255], 10.0, 20.0)].into()
                };
                let shot = |renderer: Renderer| {
                    let mut window = Window::new(renderer);
                    let _ = window.frame(scene());
                    window.frame(scene())
                };
                let (cpu, gpu) = (shot(headless_tiny_skia()), shot(headless_wgpu()));
                let pixel = |image: &[u8], x: usize| {
                    let at = (10 * WINDOW.width as usize + x) * 4;
                    [image[at], image[at + 1], image[at + 2]]
                };
                for x in [8, 9, 11, 12] {
                    assert_eq!(pixel(&cpu, x), pixel(&gpu, x), "x {x}");
                }
                let (a, b) = (pixel(&cpu, 10), pixel(&gpu, 10));
                assert!(
                    !luminate_testkit::tolerance::GPU_VS_REFERENCE.holds_px(&a, &b),
                    "the shared pixel differs past the GPU's rounding: {a:?} against {b:?}"
                );
            }

            /// Both backends draw every view of each extent alike: one test
            /// per extent, so they run in parallel.
            fn assert_both_backends_draw_alike(side: f32) {
                let failures = backends_disagree(side, headless_wgpu);
                assert!(failures.is_empty(), "{}", failures.join("\n"));
            }

            #[test]
            #[ignore = "needs a GPU adapter"]
            fn both_backends_draw_a_layer_twenty_thousand_long_alike() {
                assert_both_backends_draw_alike(2e4);
            }

            #[test]
            #[ignore = "needs a GPU adapter"]
            fn both_backends_draw_a_layer_three_billion_long_alike() {
                assert_both_backends_draw_alike(3e9);
            }

            #[test]
            #[ignore = "needs a GPU adapter"]
            fn both_backends_draw_a_layer_ten_billion_long_alike() {
                assert_both_backends_draw_alike(1e10);
            }

            #[test]
            #[ignore = "needs a GPU adapter"]
            fn both_backends_draw_a_layer_a_trillion_long_alike() {
                assert_both_backends_draw_alike(1e12);
            }

            #[test]
            #[ignore = "needs a GPU adapter"]
            fn both_backends_draw_a_layer_ten_to_the_twenty_long_alike() {
                assert_both_backends_draw_alike(1e20);
            }

            #[test]
            #[ignore = "needs a GPU adapter"]
            fn both_backends_draw_a_layer_ten_to_the_thirty_long_alike() {
                assert_both_backends_draw_alike(1e30);
            }

            #[test]
            #[ignore = "needs a GPU adapter"]
            fn both_backends_draw_a_layer_nearly_f32_max_long_alike() {
                assert_both_backends_draw_alike(3e38);
            }
        }
    };
}

on_both! {
    the_far_end_of_a_long_layer_is_crisp => assert_the_far_end_of_a_long_layer_is_crisp,
    a_layer_twenty_thousand_long => twenty_thousand,
    a_layer_three_billion_long => three_billion,
    a_layer_a_trillion_long => a_trillion,
    a_layer_ten_to_the_twenty_long => ten_to_the_twenty,
    a_layer_ten_to_the_thirty_long => ten_to_the_thirty,
    a_layer_nearly_f32_max_long => nearly_f32_max,
    a_group_with_a_far_member_shows_its_content => assert_a_group_with_a_far_member_shows_its_content,
}

/// Nightly: ten billion takes about 40 s on the CPU; three billion (about
/// 10 s) and a trillion stay in the pull-request tier on either side of it.
mod nightly {
    use super::*;

    #[test]
    #[ignore = "nightly: the slow extent (run with the nightly tier)"]
    fn a_layer_ten_billion_long() {
        ten_billion(headless_tiny_skia);
    }

    mod gpu {
        use super::super::*;

        #[test]
        #[ignore = "nightly: the slow extent, on a GPU adapter"]
        fn a_layer_ten_billion_long() {
            ten_billion(|| luminate_testkit::gpu::wgpu_for(GPU_MIB, 224));
        }
    }
}
