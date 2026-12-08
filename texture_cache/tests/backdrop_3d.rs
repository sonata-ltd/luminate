//! Backdrop filters on planes of a 3D rendering context:
//! each piece of the filtered plane reads what is painted before **that
//! piece** in the context's exact order — the pieces of other planes behind
//! it, cut where planes cross — drawn through the plane's projection,
//! filtered, under its own content.
//!
//! The scenes: a context (`perspective(200px)`, `preserve-3d`) over 6 px
//! stripes, a pane turned one way (`rotateY(40deg)`, `backdrop-filter:
//! invert(1)`) and, crossing it, a card turned the other way, translucent.
//! Where the pane is in front, it shows inverted what lies behind it — the
//! card included; where the card is in front of the pane, the pane's
//! backdrop does not hold the card (it is painted after that piece), so the
//! card shows over the inverted stripes.
#![cfg(feature = "tiny-skia")]

mod space;

use space::{Space, composite, into_transparent};
use std::time::Duration;

use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::widget::{container, row};
use iced::{Color, Degrees, Event, Rectangle, Size, mouse, window};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::transform::scene::TransformStyle;
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::transform::TransformList;
use iced_texture_cache::{FilterQuality, Renderer, layer, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const SIZE: Size = Size::new(200.0, 120.0);
const CARD: Color = Color::from_rgba(0.0, 200.0 / 255.0, 100.0 / 255.0, 0.5);

fn shot(renderer: &mut Renderer, root: impl Fn() -> El<'static>) -> Vec<u8> {
    let mut cache = user_interface::Cache::default();
    let mut out = Vec::new();
    for frame in 0..4_u64 {
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root(), SIZE, cache, renderer);
        let now = Instant::now() + Duration::from_millis(16 * (frame + 1));
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(SIZE));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        cache = ui.into_cache();
        out = renderer.screenshot(
            Size::new(SIZE.width as u32, SIZE.height as u32),
            1.0,
            Color::WHITE,
        );
    }
    out
}

fn pixel(shot: &[u8], x: u32, y: u32) -> [u8; 3] {
    let at = ((y * SIZE.width as u32 + x) * 4) as usize;
    [shot[at], shot[at + 1], shot[at + 2]]
}

fn block(width: f32, height: f32, color: Color) -> El<'static> {
    shape().width(width).height(height).fill(color).into()
}

/// A card of 100 × 80 at (50, 20), brought 60 px towards the viewer (in
/// front of the stripes all over) and turned by `turn` about its centre.
fn card(turn: f32, content: Color, filter: FilterList) -> El<'static> {
    container(
        layer(block(100.0, 80.0, content))
            .filter_quality(FilterQuality::Bilinear)
            .transform(
                TransformList::new()
                    .translate_z(60.0)
                    .rotate_y(Degrees(turn)),
            )
            .backdrop_filter(filter),
    )
    .padding(iced::Padding {
        top: 20.0,
        left: 50.0,
        right: 0.0,
        bottom: 0.0,
    })
    .into()
}

/// The context: stripes, then the pane (if any), then the crossing card
/// (if any).
fn scene(pane: Option<(Color, FilterList)>, crossing: Option<Color>) -> El<'static> {
    let colors = [
        Color::from_rgb8(200, 40, 40),
        Color::from_rgb8(230, 200, 60),
        Color::from_rgb8(30, 60, 220),
    ];
    let mut members: Vec<El<'static>> =
        vec![row((0..34).map(|i| block(6.0, 120.0, colors[i % 3]))).into()];
    if let Some((content, filter)) = pane {
        members.push(card(40.0, content, filter));
    }
    if let Some(color) = crossing {
        members.push(card(-40.0, color, FilterList::none()));
    }
    layer(stack(members))
        .filter_quality(FilterQuality::Bilinear)
        .perspective(200.0)
        .transform_style(TransformStyle::Preserve3d)
        .into()
}

fn invert() -> FilterList {
    FilterList::new([Filter::Invert(1.0)])
}

/// Whether the 5 × 5 neighbourhood of `(x, y)` is `color` in `shot`.
fn around(shot: &[u8], x: u32, y: u32, color: [u8; 3]) -> bool {
    (x - 2..=x + 2).all(|x| (y - 2..=y + 2).all(|y| pixel(shot, x, y) == color))
}

/// Whether `shot` is flat over the 5 × 5 neighbourhood of `(x, y)`: away
/// from every edge, the stripes' and the card's (the backdrop is resampled
/// into the pane's grid and back, which only an edge shows).
fn flat(shot: &[u8], x: u32, y: u32) -> bool {
    around(shot, x, y, pixel(shot, x, y))
}

/// Checks the pane's pixels; returns (pane in front, card in front)
/// pixels checked.
fn assert_the_pane_reads_its_pieces_backdrop(
    renderer: fn() -> Renderer,
    crossing: bool,
) -> (usize, usize) {
    let card = crossing.then_some(CARD);
    let got = shot(&mut renderer(), || {
        scene(Some((Color::TRANSPARENT, invert())), card)
    });
    // Without the pane: what it reads where it is in front.
    let behind = shot(&mut renderer(), || scene(None, card));
    // The stripes alone: what it reads where the card is in front of it.
    let stripes = shot(&mut renderer(), || scene(None, None));
    // Where the pane covers fully (opaque black), and where the card is in
    // front of it (opaque white over the black).
    let pane = shot(&mut renderer(), || {
        scene(Some((Color::BLACK, FilterList::none())), None)
    });
    let both = shot(&mut renderer(), || {
        scene(
            Some((Color::BLACK, FilterList::none())),
            crossing.then_some(Color::WHITE),
        )
    });
    let space = Space::of(&renderer());
    let (mut front, mut covered) = (0, 0);
    for y in 3..117_u32 {
        for x in 3..197_u32 {
            if !around(&pane, x, y, [0, 0, 0]) {
                continue;
            }
            // Each channel's range of bytes, exact in the backend's space.
            let want: [(u8, u8); 3] = if around(&both, x, y, [0, 0, 0]) {
                if !flat(&behind, x, y) {
                    continue;
                }
                front += 1;
                // The inverted backdrop, opaque: `255 − b` exactly (the
                // invert works on the straight encoded byte).
                pixel(&behind, x, y).map(|c| (255 - c, 255 - c))
            } else if around(&both, x, y, [255, 255, 255]) {
                if !flat(&stripes, x, y) {
                    continue;
                }
                covered += 1;
                // The card's colour at alpha ½ stored in its layer's
                // transparent texture, composited whole over the pane's
                // inverted stripes in the backend's space.
                let under = pixel(&stripes, x, y).map(|c| 255 - c);
                let card = [CARD.r, CARD.g, CARD.b].map(|c| (c * 255.0).round() as u8);
                std::array::from_fn(|i| {
                    into_transparent(space, card[i], f64::from(CARD.a))
                        .into_iter()
                        .map(|(k, a)| composite(space, k, a, 1.0, under[i]))
                        .fold((u8::MAX, u8::MIN), |(a, b), (c, d)| (a.min(c), b.max(d)))
                })
            } else {
                continue;
            };
            let got = pixel(&got, x, y);
            assert!(
                (0..3).all(|i| (want[i].0..=want[i].1).contains(&got[i])),
                "({x}, {y}): {got:?}, want {want:?} ({space:?}, {})",
                if around(&both, x, y, [0, 0, 0]) {
                    "pane in front"
                } else {
                    "card in front"
                }
            );
        }
    }
    println!(
        "3D backdrop (crossing {crossing}): {front} pixels with the pane in front, {covered} with the card in front, all exact ({space:?})"
    );
    assert!(front > 300, "{front} pane-in-front pixels checked");
    if crossing {
        assert!(covered > 100, "{covered} card-in-front pixels checked");
    }
    (front, covered)
}

#[test]
fn a_turned_plane_reads_what_lies_behind_it() {
    let _ = assert_the_pane_reads_its_pieces_backdrop(headless_tiny_skia, false);
}

#[test]
fn each_piece_reads_only_what_is_painted_before_it() {
    let _ = assert_the_pane_reads_its_pieces_backdrop(headless_tiny_skia, true);
}

#[cfg(feature = "wgpu")]
mod gpu {
    use super::*;

    /// Tests here whose GPU renderer uses more than the default video memory.
    const GPU_MIB: &[(&str, u64)] = &[];

    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 160, || {
            iced_test::futures::futures::executor::block_on(
                <Renderer as iced::advanced::renderer::Headless>::new(
                    iced::Font::DEFAULT,
                    iced::Pixels(16.0),
                    Some("wgpu"),
                ),
            )
        })
        .expect("a GPU adapter is available")
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_each_piece_reads_only_what_is_painted_before_it() {
        let _ = assert_the_pane_reads_its_pieces_backdrop(headless_wgpu, false);
        let _ = assert_the_pane_reads_its_pieces_backdrop(headless_wgpu, true);
        // And the backends agree (tolerance policy, cross-backend): within
        // 8 levels per channel on outlines and filtered pixels, allowing
        // 1 px of drift on the outlines. On an outline the context's four
        // coverage samples meet the edge, and the backends already differ
        // there without any backdrop (the control below).
        let scene = || super::scene(Some((Color::TRANSPARENT, invert())), Some(CARD));
        // The same pane with an identity backdrop filter: the same backdrop,
        // unfiltered. Where it holds the translucent card over a stripe the
        // backends blend in their own spaces (encoded on tiny-skia, linear
        // on wgpu) and differ by up to about 55 levels before any filter
        // runs; each backend is held exactly to its own space above, so
        // those pixels are not the backdrop filter's.
        let unfiltered = || {
            super::scene(
                Some((Color::TRANSPARENT, FilterList::new([Filter::Invert(0.0)]))),
                Some(CARD),
            )
        };
        let control = || {
            super::scene(
                Some((Color::from_rgb8(90, 140, 30), FilterList::none())),
                Some(CARD),
            )
        };
        // The planes' outlines: where the opaque masks are not uniform.
        let mask = shot(&mut headless_tiny_skia(), || {
            super::scene(Some((Color::BLACK, FilterList::none())), Some(Color::WHITE))
        });
        // The stripes' plane (the context's root) ends at the window's
        // border: its outline, which the turned pane magnifies into its
        // backdrop at the bottom and the top, is an outline too.
        let outline = |i: usize| {
            let (x, y) = ((i / 4) % 200, i / 4 / 200);
            if x < 2 || y < 2 || x > 197 || y > 117 {
                return true;
            }
            let here = pixel(&mask, x as u32, y as u32);
            (x.saturating_sub(1)..=(x + 1).min(199)).any(|x| {
                (y.saturating_sub(1)..=(y + 1).min(119))
                    .any(|y| pixel(&mask, x as u32, y as u32) != here)
            })
        };
        // The difference of `cpu` from `gpu` per channel: off the outlines
        // at the same pixel, on them at the nearest of the pixel's 3 × 3
        // neighbourhood (1 px drift). An outline pixel mixes the colours on
        // either side by its coverage, and the backends mix in different
        // spaces (encoded and linear), which at a high-contrast edge differ
        // by far more than 8 levels (33 measured where the inverted pane
        // meets a red stripe). So on an outline a channel the GPU puts
        // within the range of the CPU's neighbourhood is the same mix and
        // counts as no difference; outside it, the distance to the range.
        let differences = |cpu: &[u8], gpu: &[u8]| -> Vec<u8> {
            (0..cpu.len())
                .map(|i| {
                    let (x, y, c) = ((i / 4) % 200, i / 4 / 200, i % 4);
                    if !outline(i) {
                        return cpu[i].abs_diff(gpu[i]);
                    }
                    let (mut best, mut low, mut high) = (u8::MAX, u8::MAX, 0);
                    for ny in y.saturating_sub(1)..=(y + 1).min(119) {
                        for nx in x.saturating_sub(1)..=(x + 1).min(199) {
                            let at = (ny * 200 + nx) * 4 + c;
                            best = best.min(cpu[i].abs_diff(gpu[at]));
                            low = low.min(cpu[at]);
                            high = high.max(cpu[at]);
                        }
                    }
                    best.min(low.saturating_sub(gpu[i]).max(gpu[i].saturating_sub(high)))
                })
                .collect()
        };
        let control = differences(
            &shot(&mut headless_tiny_skia(), control),
            &shot(&mut headless_wgpu(), control),
        );
        // Same pixel, no drift: where the unfiltered backdrop already
        // differs, the filtered one is not compared.
        let unfiltered: Vec<u8> = {
            let (cpu, gpu) = (
                shot(&mut headless_tiny_skia(), unfiltered),
                shot(&mut headless_wgpu(), unfiltered),
            );
            cpu.iter().zip(&gpu).map(|(a, b)| a.abs_diff(*b)).collect()
        };
        let backdrop = differences(
            &shot(&mut headless_tiny_skia(), scene),
            &shot(&mut headless_wgpu(), scene),
        );
        // The backdrop is held to the policy wherever the backends already
        // agree on the same scene without any backdrop (the control) and on
        // the unfiltered backdrop: a pixel where either differs by more than
        // 8 holds the translucent card blended in the backends' own spaces
        // (encoded and linear, a third of the frame here), not a difference
        // of the backdrop. That the control differs there is not asserted:
        // it is the blending space, and each backend is held exactly to its
        // own space above. About 10 700 of the 24 000 px are compared.
        let compared: Vec<usize> = (0..backdrop.len())
            .filter(|&i| {
                let px = i / 4 * 4..i / 4 * 4 + 4;
                control[px.clone()].iter().all(|d| *d <= 8)
                    && unfiltered[px].iter().all(|d| *d <= 8)
            })
            .collect();
        assert!(
            compared.len() / 4 > 2000,
            "only {} px compared",
            compared.len() / 4
        );
        let worst = compared
            .iter()
            .map(|&i| (backdrop[i], ((i / 4) % 200, i / 4 / 200, i % 4)))
            .max()
            .unwrap_or_default();
        assert!(
            worst.0 <= 8,
            "the backdrop differs by {worst:?} (level, (x, y, channel)) between the backends"
        );
    }
}
