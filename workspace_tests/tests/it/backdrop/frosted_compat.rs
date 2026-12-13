//! `frosted` across the move onto the shared filter kernel (item 4, Q4).
//!
//! Two kinds of evidence:
//! - **the baseline**: each scene's picture from before the move (recorded
//!   with `FROSTED_COMPAT_RECORD=1` on the software backend, in
//!   `tests/data/frosted_compat/`), against which every later picture is
//!   measured: where the pane is, what it reads, its corners and its
//!   opacity are unchanged; what changes is the kernel's shape, by at most
//!   what the old kernel's own error was;
//! - **the reference**: the pane's interior against the independent `f64`
//!   true Gaussian (`filter_reference`) of the source's texels, composited
//!   over what lies beneath — the old kernel's error is measured and
//!   printed (it is what the CHANGELOG reports); the new kernel is held to
//!   its bound.

use std::path::PathBuf;
use std::time::Duration;

use filter_reference as reference;
use iced::advanced::Renderer as _;
use iced::advanced::renderer::Headless;
use iced::advanced::{clipboard, renderer};
use iced::time::Instant;
use iced::widget::{container, row};
use iced::{Color, Event, Rectangle, Size, mouse, window};
use iced_animate::widget::shape;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{Layer, Renderer, TextureCache, frosted, stack};

type El<'a> = iced_texture_cache::Element<'a, ()>;

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);

/// Three frames of `root` (the pane reads the source's texture of the
/// frame before at worst), the last read back.
fn shot(renderer: &mut Renderer, root: impl Fn() -> El<'static>, size: Size) -> Vec<u8> {
    shot_over(renderer, root, size, Color::WHITE)
}

/// [`shot`] read back over `background`.
fn shot_over(
    renderer: &mut Renderer,
    root: impl Fn() -> El<'static>,
    size: Size,
    background: Color,
) -> Vec<u8> {
    let mut cache = user_interface::Cache::default();
    let mut out = Vec::new();
    for frame in 0..3_u64 {
        let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
            UserInterface::build(root(), size, cache, renderer);
        let now = Instant::now() + Duration::from_millis(16 * (frame + 1));
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(now))],
            mouse::Cursor::Unavailable,
            renderer,
            &mut clipboard::Null,
            &mut Vec::new(),
        );
        renderer.reset(Rectangle::with_size(size));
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
            Size::new(size.width as u32, size.height as u32),
            1.0,
            background,
        );
    }
    out
}

/// What a scene's source shows, as rectangles of colour at whole logical
/// pixels (scale 1): the reference rebuilds its texture from them.
#[derive(Debug, Clone, Copy)]
struct Rect {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    color: Color,
}

/// A scene: its picture with the pane, without it, its source's content
/// (laid out from the window's corner), the source's layout size, the
/// pane's rectangle and blur.
struct Scene {
    name: &'static str,
    size: Size,
    with: fn(&TextureCache) -> El<'static>,
    without: fn(&TextureCache) -> El<'static>,
    content: Vec<Rect>,
    source: (usize, usize),
    pane: (usize, usize, usize, usize),
    sigma: f64,
    /// The pane's opacity.
    opacity: f64,
    /// The pane's corner radius (all four).
    corner: f64,
}

fn square(source: &TextureCache) -> El<'static> {
    container(Layer::with_cache(
        source.clone(),
        shape().width(40.0).height(40.0).fill(RED),
    ))
    .width(60.0)
    .height(60.0)
    .into()
}

fn split(source: &TextureCache) -> El<'static> {
    Layer::with_cache(
        source.clone(),
        row![
            shape().width(80.0).height(40.0).fill(RED),
            shape().width(80.0).height(40.0).fill(Color::WHITE),
        ],
    )
    .into()
}

#[allow(clippy::too_many_lines)] // the scenes, one after another
fn scenes() -> Vec<Scene> {
    vec![
        Scene {
            name: "square",
            size: Size::new(60.0, 60.0),
            with: |source| {
                stack![
                    square(source),
                    frosted(source.clone()).radius(6.0).width(50.0).height(50.0)
                ]
                .into()
            },
            without: square,
            content: vec![Rect {
                x: 0,
                y: 0,
                width: 40,
                height: 40,
                color: RED,
            }],
            source: (40, 40),
            pane: (0, 0, 50, 50),
            sigma: 6.0,
            opacity: 1.0,
            corner: 0.0,
        },
        Scene {
            name: "split",
            size: Size::new(200.0, 60.0),
            with: |source| {
                stack![
                    split(source),
                    frosted(source.clone())
                        .radius(8.0)
                        .width(160.0)
                        .height(40.0)
                ]
                .into()
            },
            without: split,
            content: vec![
                Rect {
                    x: 0,
                    y: 0,
                    width: 80,
                    height: 40,
                    color: RED,
                },
                Rect {
                    x: 80,
                    y: 0,
                    width: 80,
                    height: 40,
                    color: Color::WHITE,
                },
            ],
            source: (160, 40),
            pane: (0, 0, 160, 40),
            sigma: 8.0,
            opacity: 1.0,
            corner: 0.0,
        },
        Scene {
            name: "corners",
            size: Size::new(60.0, 60.0),
            with: |source| {
                stack![
                    square(source),
                    frosted(source.clone())
                        .radius(6.0)
                        .border_radius(25.0)
                        .width(50.0)
                        .height(50.0)
                ]
                .into()
            },
            without: square,
            content: vec![Rect {
                x: 0,
                y: 0,
                width: 40,
                height: 40,
                color: RED,
            }],
            source: (40, 40),
            pane: (0, 0, 50, 50),
            sigma: 6.0,
            opacity: 1.0,
            corner: 25.0,
        },
        Scene {
            name: "opacity",
            size: Size::new(60.0, 60.0),
            with: |source| {
                stack![
                    square(source),
                    frosted(source.clone())
                        .radius(3.0)
                        .opacity(0.5)
                        .width(50.0)
                        .height(50.0)
                ]
                .into()
            },
            without: square,
            content: vec![Rect {
                x: 0,
                y: 0,
                width: 40,
                height: 40,
                color: RED,
            }],
            source: (40, 40),
            pane: (0, 0, 50, 50),
            sigma: 3.0,
            opacity: 0.5,
            corner: 0.0,
        },
    ]
}

fn baseline_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../texture_cache/tests/data/frosted_compat")
        .join(format!("{name}.rgba"))
}

/// The source layer pads its texture by this many logical pixels of
/// transparency around its content (`cached.rs`' `BLEED`), which the pane
/// reads too.
const BLEED: usize = 2;

/// The reference picture of the pane's interior: the source's texture
/// rebuilt from its content (premultiplied, encoded bytes / 255), blurred
/// by the `f64` reference, composited source-over the picture without the
/// pane at the pane's opacity: `α·B + (1 − α·B.a)·U`. `None` where it does
/// not apply: past the source's texture or one pixel inside its edge (where
/// the pane's read ramps off), and within 1.5 px of a rounded corner's arc
/// (the anti-aliased cut). Outside an arc by more, the pane draws nothing:
/// `U`.
///
/// With `past`, it applies past the source too (glass's derivative covers
/// the source grown by the blur's reach, so the pane reads the blur's spill
/// there): the texture is padded with transparency far enough
/// (`PAD`) that the reference blur's own edge lies past every pixel read.
fn reference_picture(scene: &Scene, beneath: &[u8], past: bool) -> Vec<Option<f64>> {
    // The source texture's texel (0, 0) is the padded one's (PAD, PAD).
    const PAD: usize = 64;
    let (sw, sh) = (
        scene.source.0 + 2 * BLEED + 2 * PAD,
        scene.source.1 + 2 * BLEED + 2 * PAD,
    );
    let mut texture = reference::Image::new(sw, sh);
    for rect in &scene.content {
        let c = [
            f64::from(rect.color.r),
            f64::from(rect.color.g),
            f64::from(rect.color.b),
            f64::from(rect.color.a),
        ];
        for y in rect.y..rect.y + rect.height {
            for x in rect.x..rect.x + rect.width {
                texture.pixels[(y + BLEED + PAD) * sw + x + BLEED + PAD] =
                    [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]];
            }
        }
    }
    let blurred = reference::blur(&texture, scene.sigma);
    let width = scene.size.width as usize;
    let (px, py, pw, ph) = scene.pane;
    let mut out = vec![None; beneath.len()];
    for y in py..py + ph {
        for x in px..px + pw {
            // Where the pixel's centre lies against the rounded pane: inside
            // by more than 1.5 px, outside by more, or on the cut.
            let r = scene.corner;
            let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
            let (lo_x, hi_x) = (px as f64 + r, (px + pw) as f64 - r);
            let (lo_y, hi_y) = (py as f64 + r, (py + ph) as f64 - r);
            let dx = (lo_x - cx).max(cx - hi_x).max(0.0);
            let dy = (lo_y - cy).max(cy - hi_y).max(0.0);
            let outside_by = (dx * dx + dy * dy).sqrt() - r;
            let inside = r == 0.0 || outside_by < -1.5;
            let away = r > 0.0 && outside_by > 1.5;
            if !inside && !away {
                continue;
            }
            // Past the source's texture, or one pixel inside its edge: where
            // the pane's read ramps off when the spill is not modelled.
            if !past && (x + 1 >= scene.source.0 + BLEED || y + 1 >= scene.source.1 + BLEED) {
                continue;
            }
            let b = blurred.pixels[(y + BLEED + PAD) * sw + x + BLEED + PAD];
            for c in 0..3 {
                let at = (y * width + x) * 4 + c;
                let under = f64::from(beneath[at]) / 255.0;
                let want = if away {
                    under
                } else {
                    let a = scene.opacity;
                    a * b[c] + (1.0 - a * b[3]) * under
                };
                out[at] = Some(want * 255.0);
            }
        }
    }
    out
}

/// The worst difference of `picture` from `reference` where it applies, in
/// steps, and where.
fn from_reference(
    scene: &Scene,
    picture: &[u8],
    reference: &[Option<f64>],
) -> (f64, (usize, usize)) {
    let width = scene.size.width as usize;
    let mut worst = (0.0_f64, (0, 0));
    for (at, want) in reference.iter().enumerate() {
        if let Some(want) = want {
            let diff = (f64::from(picture[at]) - want).abs();
            if diff > worst.0 {
                worst = (diff, ((at / 4) % width, at / 4 / width));
            }
        }
    }
    worst
}

/// Each scene against the picture recorded before the move and against the
/// reference. Recording: `FROSTED_COMPAT_RECORD=1` writes the baseline
/// instead.
///
/// - New against the reference: within `REFERENCE_BOUND`.
/// - Old (the baseline) against the reference: measured and printed — the
///   old kernel's error, which the CHANGELOG reports.
/// - New against old, where the reference applies: within the two measured
///   errors' sum (the triangle inequality; nothing chosen by hand). Where
///   it does not (the source's edge ring, a corner's cut), the difference
///   is printed: there the old kernel extended the source's edge texels
///   outwards, and the true Gaussian reads transparency past the source
///   (`edgeMode="none"`).
#[test]
fn frosted_pictures_against_the_baseline_and_the_reference() {
    let record = std::env::var_os("FROSTED_COMPAT_RECORD").is_some();
    for scene in scenes() {
        let (with, without) = (scene.with, scene.without);
        let source = TextureCache::new();
        let picture = shot(&mut headless_tiny_skia(), || with(&source), scene.size);
        let path = baseline_path(scene.name);
        if record {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, &picture).unwrap();
            println!("frosted compat: {}: recorded", scene.name);
            continue;
        }
        let baseline = std::fs::read(&path).expect("the recorded baseline");
        assert_eq!(baseline.len(), picture.len());
        let source = TextureCache::new();
        let beneath = shot(&mut headless_tiny_skia(), || without(&source), scene.size);
        let reference = reference_picture(&scene, &beneath, false);
        let (new, new_at) = from_reference(&scene, &picture, &reference);
        let (old, old_at) = from_reference(&scene, &baseline, &reference);
        // Over the whole pane, past the source too — the spill the
        // baseline cut off (its error there is the visual correction).
        let everywhere = reference_picture(&scene, &beneath, true);
        let (new_all, new_all_at) = from_reference(&scene, &picture, &everywhere);
        let (old_all, old_all_at) = from_reference(&scene, &baseline, &everywhere);
        let corrected = everywhere
            .iter()
            .enumerate()
            .filter(|(at, want)| {
                want.is_some() && reference[*at].is_none() && picture[*at] != baseline[*at]
            })
            .count();
        println!(
            "frosted compat: {}: over the whole pane (past the source too): new {new_all:.3} \
             (at {new_all_at:?}), baseline {old_all:.3} (at {old_all_at:?}) steps from the \
             true Gaussian; {corrected} channel values past the source changed",
            scene.name
        );
        assert!(
            new_all <= REFERENCE_BOUND,
            "{}: {new_all:.3} steps from the true Gaussian at {new_all_at:?}, past the source",
            scene.name
        );
        let mut inside = 0_u8;
        let mut elsewhere = 0_u8;
        for (at, want) in reference.iter().enumerate() {
            if at % 4 == 3 {
                continue;
            }
            let diff = picture[at].abs_diff(baseline[at]);
            if want.is_some() {
                inside = inside.max(diff);
            } else {
                elsewhere = elsewhere.max(diff);
            }
        }
        // The same, two standard deviations in from the source's edges:
        // the kernels' shapes alone, without what lies past the source.
        let deep: Vec<Option<f64>> = reference
            .iter()
            .enumerate()
            .map(|(at, want)| {
                let (x, y) = (
                    (at / 4) % scene.size.width as usize,
                    at / 4 / scene.size.width as usize,
                );
                let margin = (2.0 * scene.sigma).ceil() as usize;
                let (sx, sy) = scene.source;
                (x >= margin && y >= margin && x + margin < sx && y + margin < sy)
                    .then_some(*want)
                    .flatten()
            })
            .collect();
        let (new_deep, _) = from_reference(&scene, &picture, &deep);
        let (old_deep, old_deep_at) = from_reference(&scene, &baseline, &deep);
        println!(
            "frosted compat: {}: 2σ inside the source: new {new_deep:.3}, old {old_deep:.3} \
             (at {old_deep_at:?}) steps from the true Gaussian",
            scene.name
        );
        println!(
            "frosted compat: {}: new {new:.3} steps from the true Gaussian (at {new_at:?}), \
             old {old:.3} (at {old_at:?}); new vs old {inside} where the reference applies, \
             {elsewhere} elsewhere",
            scene.name
        );
        assert!(
            new <= REFERENCE_BOUND,
            "{}: {new:.3} steps from the true Gaussian at {new_at:?}",
            scene.name
        );
        assert!(
            f64::from(inside) <= new + old + 1e-9,
            "{}: {inside} steps from the baseline, past {new:.3} + {old:.3}",
            scene.name
        );
    }
}

/// The new kernel's bound against the true Gaussian over the pane's
/// interior: the coarsest accuracy level's bound (`Accuracy::Standard`,
/// 0.233 steps measured, 0.29 as the plan's constant), plus half a step for
/// each of the two 8-bit roundings (the filtered texture, the composite).
const REFERENCE_BOUND: f64 = 0.3 + 0.5 + 0.5;

/// A layer whose backdrop filter reads a named source (`Backdrop::of`) is
/// the pane of glass `frosted` draws: byte for byte, blur-only and with a
/// chain, opaque (read past the pane, as glass is).
///
/// With corners the layer is a group, drawn in its own grid, not read
/// as glass. Glass's derivative covers the source grown by the
/// chain's reach, so both draw the blur's spill past the source's 40 px
/// square alike: the grouped layer equals glass with the same corners
/// everywhere but in the corners' squares (where the two cut their arcs
/// each its own way), and the layer without corners everywhere but in the
/// 12 px corner squares, the coverage the corners change. The group composites its surface
/// once more than glass does: within one step (one rounding) of it.
#[test]
#[allow(clippy::too_many_lines)] // two paths, two chains, and what differs, printed
fn a_layer_over_a_named_source_is_frosted_glass() {
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::values::Length;
    use iced_texture_cache::effect::Backdrop;
    use iced_texture_cache::{FilterQuality, layer};
    let chains: [(f32, FilterList); 2] = [
        (6.0, FilterList::none()),
        (
            4.0,
            FilterList::new([Filter::Invert(0.7), Filter::Saturate(2.0)]),
        ),
    ];
    for (radius, chain) in chains {
        // Opaque panes only: a translucent one is a group, its backdrop and
        // content one picture, drawn in the pane's grid
        // (`tests/differential.rs`, `a_named_mirror_matches_the_root`).
        let mut pictures = Vec::new();
        for (corners, opacity) in [(0.0, 1.0), (12.0, 1.0)] {
            let size = Size::new(60.0, 60.0);
            let chain_a = chain.clone();
            let glass = |source: &TextureCache| -> El<'static> {
                stack![
                    square(source),
                    frosted(source.clone())
                        .radius(radius)
                        .filter(chain_a.clone())
                        .border_radius(corners)
                        .opacity(opacity)
                        .width(50.0)
                        .height(50.0)
                ]
                .into()
            };
            let chain_b = chain.clone();
            let pane = |source: &TextureCache| -> El<'static> {
                let mut list = vec![Filter::Blur(Length::px(radius))];
                list.extend(chain_b.filters().iter().copied());
                stack![
                    square(source),
                    layer(shape().width(50.0).height(50.0).fill(Color::TRANSPARENT))
                        .filter_quality(FilterQuality::Bilinear)
                        .border_radius(corners)
                        .opacity(opacity)
                        .backdrop_filter(FilterList::new(list))
                        .backdrop(Backdrop::of(source.clone()))
                ]
                .into()
            };
            let source = TextureCache::new();
            let want = shot(&mut headless_tiny_skia(), || glass(&source), size);
            let source = TextureCache::new();
            let got = shot(&mut headless_tiny_skia(), || pane(&source), size);
            let diff = got
                .iter()
                .zip(&want)
                .enumerate()
                .filter(|(index, _)| !in_corner(*index, corners))
                .map(|(_, (a, b))| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            let differing: Vec<_> = got
                .chunks(4)
                .zip(want.chunks(4))
                .enumerate()
                .filter(|(index, (a, b))| a != b && !in_corner(index * 4, corners))
                .map(|(index, (a, b))| ((index % 60, index / 60), a.to_vec(), b.to_vec()))
                .take(8)
                .collect();
            println!(
                "Backdrop::of: σ {radius}, corners {corners}, opacity {opacity}: {diff} steps from \
                 frosted; first differing (pixel, layer, glass): {differing:?}"
            );
            // A group (corners) composites its surface once more than glass:
            // one rounding apart where the backdrop is translucent — here
            // only in the spill, since the square is opaque. `glass_reach.rs`
            // shows the same step over a translucent source's interior, so
            // it is the composite's rounding, not the edge.
            let group = if corners > 0.0 {
                luminate_testkit::tolerance::ROUNDING
            } else {
                luminate_testkit::tolerance::EXACT
            };
            assert!(
                diff <= group.levels,
                "σ {radius}, corners {corners}, opacity {opacity}: {diff} ({})",
                group.reason
            );
            // The spill past the square, drawn by both.
            let spill = got
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .filter(|(index, pixel)| {
                    !inside(index * 4) && !in_corner(index * 4, corners) && pixel[1] != 255
                })
                .count();
            println!(
                "Backdrop::of: σ {radius}, corners {corners}: {spill} px of spill past the square"
            );
            assert!(spill > 0, "both paths draw the blur's spill");
            pictures.push((corners, got));
        }
        // Adding the corners changes the corners' coverage, and nothing else.
        let [(_, plain), (_, round)] = &pictures[..] else {
            unreachable!("two pictures");
        };
        let changed = plain
            .iter()
            .zip(round)
            .enumerate()
            .filter(|(index, _)| !in_corner(*index, 12.0))
            .map(|(_, (a, b))| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        println!("Backdrop::of: σ {radius}: corners 0 vs 12, outside the corners: {changed} steps");
        // (Within the group's one rounding, above.)
        assert!(
            changed <= luminate_testkit::tolerance::ROUNDING.levels,
            "σ {radius}: corners change only their coverage ({})",
            luminate_testkit::tolerance::ROUNDING.reason
        );
    }
}

/// Area of the pane inside the unit pixel. The independent shape reference
/// integrates the rounded rectangle between its arc crossings of the pixel.
fn pane_coverage(scene: &Scene, (x, y): (usize, usize)) -> f64 {
    let (px, py, pw, ph) = scene.pane;
    if !(px..px + pw).contains(&x) || !(py..py + ph).contains(&y) {
        return 0.0;
    }
    // When the farthest corner is inside, return exactly one, including
    // arc tangencies. Roundoff in the integral could otherwise route a
    // fully covered pixel past the comparison with the square scene.
    let r = scene.corner;
    let dx = (r - (x - px).min(px + pw - x - 1) as f64).max(0.0);
    let dy = (r - (y - py).min(py + ph - y - 1) as f64).max(0.0);
    if dx * dx + dy * dy <= r * r {
        return 1.0;
    }
    let pane = gradient_reference::Placement {
        rect: [px, py, px + pw, py + ph].map(|v| v as f64),
        radii: [[scene.corner; 2]; 4],
        origin: [px as f64, py as f64],
        scale: 1.0,
        opacity: scene.opacity,
    };
    gradient_reference::exact::coverage(&pane, x.try_into().unwrap(), y.try_into().unwrap())
}

/// The source's square: 40 px from the corner, 60 px rows (`index` a byte).
fn inside(index: usize) -> bool {
    (index / 4) % 60 < 40 && (index / 4) / 60 < 40
}

/// Whether byte `index` lies in one of the corner squares of `corners` px
/// of the 50 px pane at the window's corner, 60 px rows.
fn in_corner(index: usize, corners: f32) -> bool {
    let side = corners as usize;
    let (x, y) = ((index / 4) % 60, (index / 4) / 60);
    let near = |v: usize| v < side || (v >= 50 - side && v < 50);
    side > 0 && near(x) && near(y)
}

use luminate_testkit::space;

mod gpu {
    use super::*;

    /// Tests here whose GPU renderer uses more than the default video memory.
    const GPU_MIB: &[(&str, u64)] = &[];

    /// A pixel's candidate stored texels: per alpha, the colours each
    /// channel allows.
    type Candidates = Vec<(u8, Vec<Vec<u8>>)>;

    /// The "square" scene's candidates per pixel, and its software and wgpu
    /// pictures over white and black.
    type Square = (Vec<Option<Candidates>>, [Vec<u8>; 2], [Vec<u8>; 2]);

    /// Whether a wgpu byte is the modelled `f64` composite `want` (in 8-bit
    /// steps) of a candidate texel. The candidate (its alpha and colour) is
    /// inferred from the SOFTWARE picture, so this is a cross-backend
    /// comparison of filtered (blurred) pixels, not an exact store model:
    /// the GPU blurs and stores its own texel (8-bit sRGB premultiplied,
    /// colour capped at its alpha, f32 blending), whose alpha may differ from
    /// the software one by a level. Measured on Intel: 254 against 255 on the opaque square;
    /// in the faint spill (alpha 1..8 of 255) over black 48 against 50,
    /// 31/34, 18/22, 10/13, and 10 against 6.6 under opacity 0.5 (up to
    /// 4 levels, all at the dark end where an alpha level moves the
    /// encoded byte by several). Tolerance: `CROSS_BACKEND` (filtered
    /// pixels), <= 8 levels.
    fn gpu_holds(got: u8, want: f64) -> bool {
        (f64::from(got) - want).abs()
            <= f64::from(luminate_testkit::tolerance::CROSS_BACKEND.levels)
    }

    /// Whether the software pane's alpha `drawn` on a rounded arc is the
    /// square scene's texel alpha `alpha` at the exact area coverage `k`.
    /// tiny-skia's anti-aliased coverage is its rasteriser's, not the exact
    /// area: measured on the 10 px arcs, 58 against 59.9, 63/66.1, 47/49.6,
    /// 0/2.2 (at most 3.2 levels). Tolerance: `CROSS_BACKEND` (a
    /// rasteriser's anti-aliased edge against the exact area), <= 8 levels; the alpha stays pinned by
    /// the square scene's candidates.
    fn arc_holds(drawn: u8, k: f64, alpha: u8) -> bool {
        (f64::from(drawn) - k * f64::from(alpha)).abs()
            <= f64::from(luminate_testkit::tolerance::CROSS_BACKEND.levels)
    }

    fn headless_wgpu() -> Renderer {
        luminate_testkit::gpu::wgpu_for(GPU_MIB, 160)
    }

    /// Per backend: each scene drawn over a white and a black
    /// window, with and without the pane, on each backend. The pane's
    /// stored texel `(P, A)` is what the software backend's two pictures
    /// allow: in each channel a store of `o·P + (255 − o·A)·U/255` over
    /// what lies beneath, `U` (source-over in encoded values at the pane's
    /// opacity `o`), every candidate `A` kept. wgpu filters the same
    /// working values (the source is opaque), so its pane holds `(P, A)`
    /// carried into its storage (`filter_store_into_cache`), and its
    /// pictures must be, for some candidate, within 8 levels of
    /// `encode(o·decode(b) + (1 − o·α)·decode(U))` in every channel over
    /// both windows (`space`; `CROSS_BACKEND`, see [`gpu_holds`]). On a
    /// rounded pane's arc the pane is drawn at its exact area coverage there
    /// (`pane_coverage`) within 8 alpha levels (tiny-skia's rasteriser, see
    /// [`arc_holds`]; wgpu's arc within `GEOMETRIC_DRIFT_PX` of drift), each
    /// backend's stores at that coverage modelled (below); no pixel is left
    /// out.
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)] // the candidates, then the check, per pixel
    fn each_backend_frosts_against_its_own_reference() {
        use iced_texture_cache::testing::filter_store_into_cache;
        // `to_cache` of every (P, A), as the store's hook gives it.
        let carried: Vec<[u8; 256]> = (0..=255_u8)
            .map(|alpha| {
                std::array::from_fn(|stored| {
                    let stored = u8::try_from(stored).unwrap().min(alpha);
                    let working =
                        [stored, stored, stored, alpha].map(|value| f32::from(value) / 255.0);
                    filter_store_into_cache(working)[0]
                })
            })
            .collect();
        let mut wrong = Vec::new();
        // The "square" scene's candidate texels per pixel and its pictures:
        // the "corners" scene's pane reads the SAME derivative (same source,
        // blur, size and place; corners change only the composite), so on
        // its arcs the texel must be one of these too. That pins the texel's
        // alpha wherever the pictures can show it; without it the coverage
        // and the alpha would enter only as their product, and a wrong
        // coverage could pass with another alpha.
        let mut square: Option<Square> = None;
        for scene in scenes() {
            let (with, without) = (scene.with, scene.without);
            let picture = |gpu: bool, root: fn(&TextureCache) -> El<'static>, background| {
                let source = TextureCache::new();
                let mut renderer = if gpu {
                    headless_wgpu()
                } else {
                    headless_tiny_skia()
                };
                shot_over(&mut renderer, || root(&source), scene.size, background)
            };
            let backgrounds = [Color::WHITE, Color::BLACK];
            let cpu = backgrounds.map(|window| picture(false, with, window));
            let cpu_under = backgrounds.map(|window| picture(false, without, window));
            let gpu = backgrounds.map(|window| picture(true, with, window));
            let gpu_under = backgrounds.map(|window| picture(true, without, window));
            let opacity = scene.opacity;
            let width = scene.size.width as usize;
            let (mut checked, mut ambiguous, mut arcs, mut bad) =
                (0_usize, 0_usize, 0_usize, Vec::new());
            let mut these: Vec<Option<Candidates>> = vec![None; cpu[0].len() / 4];
            let same_derivative = (scene.name == "corners").then(|| {
                square
                    .as_ref()
                    .expect("the square scene is checked before the corners scene")
            });
            if let Some((_, square_cpu, square_gpu)) = same_derivative {
                // The premise, shown: off the arcs (full coverage) the two
                // scenes draw the same pixels, on each backend.
                for pixel in 0..cpu[0].len() / 4 {
                    let at = (pixel % width, pixel / width);
                    if pane_coverage(&scene, at) < 1.0 {
                        continue;
                    }
                    let span = pixel * 4..pixel * 4 + 4;
                    for window in 0..2 {
                        if cpu[window][span.clone()] != square_cpu[window][span.clone()]
                            || gpu[window][span.clone()] != square_gpu[window][span.clone()]
                        {
                            bad.push(format!("{at:?}: the square scene draws otherwise"));
                        }
                    }
                }
            }
            for pixel in 0..cpu[0].len() / 4 {
                let at = (pixel % width, pixel / width);
                let byte = |image: &[u8], channel: usize| image[pixel * 4 + channel];
                let k = pane_coverage(&scene, at);
                if k == 0.0 {
                    let span = pixel * 4..pixel * 4 + 4;
                    if (0..2).any(|window| {
                        cpu[window][span.clone()] != cpu_under[window][span.clone()]
                            || gpu[window][span.clone()] != gpu_under[window][span.clone()]
                    }) {
                        bad.push(format!("{at:?}: the pane changed an uncovered pixel"));
                    }
                    checked += 1;
                    continue;
                }
                if k > 0.0 && k < 1.0 {
                    // On a rounded pane's arc: the pane drawn at coverage
                    // `k`. The software backend (`resample::write_straight`,
                    // then `iced_tiny_skia`): the straight colour `s`, a
                    // store of `255·P/A`, and the alpha `a'`, a store of
                    // `k·A`; premultiplied back, `p'` a store of `s·a'/255`;
                    // drawn source-over what lies beneath, here 0 or 255 in
                    // every channel, where it is exact: `p' + U·(255 − a')/255`.
                    // wgpu: `encode(k·decode(b) + (1 − k·α)·decode(U))`,
                    // stored once, `b` the carried texel.
                    assert!(
                        (opacity - 1.0).abs() < f64::EPSILON,
                        "{}: the arc model is for an opaque pane",
                        scene.name
                    );
                    arcs += 1;
                    checked += 1;
                    let under_ok = (0..2).all(|window| {
                        (0..3).all(|channel| matches!(byte(&cpu_under[window], channel), 0 | 255))
                    });
                    if !under_ok {
                        bad.push(format!("{at:?}: beneath is not 0 or 255 in every channel"));
                        continue;
                    }
                    let (mut found, mut holds) = (0_usize, false);
                    // GEOMETRIC_DRIFT_PX: wgpu's arc may sit up to one
                    // device pixel from the exact one.
                    let drift = isize::try_from(luminate_testkit::tolerance::GEOMETRIC_DRIFT_PX)
                        .expect("a small drift");
                    let arc_drift = (-drift..=drift)
                        .flat_map(|dy| (-drift..=drift).map(move |dx| (dx, dy)))
                        .filter_map(|(dx, dy)| {
                            let x = at.0.checked_add_signed(dx)?;
                            let y = at.1.checked_add_signed(dy)?;
                            Some(pane_coverage(&scene, (x, y)))
                        })
                        .fold((k, k), |(lo, hi), c| (lo.min(c), hi.max(c)));
                    for drawn_alpha in 0..=255_u8 {
                        // `p'` per channel: alike over both windows.
                        let premultiplied: Option<Vec<u8>> = (0..3)
                            .map(|channel| {
                                let values: Vec<i32> = (0..2)
                                    .map(|window| {
                                        let over = if byte(&cpu_under[window], channel) == 255 {
                                            255 - i32::from(drawn_alpha)
                                        } else {
                                            0
                                        };
                                        i32::from(byte(&cpu[window], channel)) - over
                                    })
                                    .collect();
                                (values[0] == values[1]
                                    && (0..=i32::from(drawn_alpha)).contains(&values[0]))
                                .then(|| u8::try_from(values[0]).unwrap())
                            })
                            .collect();
                        let Some(premultiplied) = premultiplied else {
                            continue;
                        };
                        for alpha in 0..=255_u8 {
                            if !arc_holds(drawn_alpha, k, alpha) {
                                continue;
                            }
                            let channels: Vec<Vec<u8>> = (0..3)
                                .map(|channel| {
                                    (0..=alpha)
                                        .filter(|&stored| {
                                            if alpha == 0 {
                                                return premultiplied[channel] == 0;
                                            }
                                            let (s0, s1) = space::stored(
                                                255.0 * f64::from(stored) / f64::from(alpha),
                                            );
                                            [s0, s1].into_iter().any(|straight| {
                                                space::holds(
                                                    premultiplied[channel],
                                                    f64::from(straight) * f64::from(drawn_alpha)
                                                        / 255.0,
                                                )
                                            })
                                        })
                                        .collect()
                                })
                                .collect();
                            // The same derivative's texel (see `square`).
                            let channels: Vec<Vec<u8>> = match same_derivative {
                                None => channels,
                                Some((kept, _, _)) => {
                                    let Some((_, theirs)) = kept[pixel]
                                        .as_ref()
                                        .and_then(|c| c.iter().find(|(a, _)| *a == alpha))
                                    else {
                                        continue;
                                    };
                                    channels
                                        .into_iter()
                                        .zip(theirs)
                                        .map(|(mine, theirs)| {
                                            mine.into_iter()
                                                .filter(|p| theirs.contains(p))
                                                .collect()
                                        })
                                        .collect()
                                }
                            };
                            if channels.iter().any(Vec::is_empty) {
                                continue;
                            }
                            found += 1;
                            // wgpu's arc is its own anti-aliasing (a ramp
                            // over the signed distance), not the exact area:
                            // a pixel the arc grazes (k 0.026) is left
                            // undrawn there. `GEOMETRIC_DRIFT_PX` allows 1 px
                            // of drift across backends, so wgpu's coverage may
                            // be any the exact area takes within one pixel
                            // (the 3x3 neighbourhood's least and most), each
                            // composite within 8 levels ([`gpu_holds`]).
                            let (k_lo, k_hi) = arc_drift;
                            let linear = iced_texture_cache::CACHE_FORMAT.is_srgb();
                            holds |= channels.iter().enumerate().all(|(channel, allowed)| {
                                allowed.iter().any(|&stored| {
                                    let light = if linear {
                                        let cache =
                                            carried[usize::from(alpha)][usize::from(stored)];
                                        space::decode(f64::from(cache) / 255.0)
                                    } else {
                                        f64::from(stored) / 255.0
                                    };
                                    (0..2).all(|window| {
                                        let under = if linear {
                                            space::decode(
                                                f64::from(byte(&gpu_under[window], channel))
                                                    / 255.0,
                                            )
                                        } else {
                                            f64::from(byte(&gpu_under[window], channel)) / 255.0
                                        };
                                        let want = |k: f64| {
                                            let coverage = k * f64::from(alpha) / 255.0;
                                            let blended = k * light + (1.0 - coverage) * under;
                                            (if linear {
                                                space::encode(blended)
                                            } else {
                                                blended
                                            }) * 255.0
                                        };
                                        let (a, b) = (want(k_lo), want(k_hi));
                                        let got = byte(&gpu[window], channel);
                                        gpu_holds(got, want(k)) || {
                                            let slack = f64::from(
                                                luminate_testkit::tolerance::CROSS_BACKEND.levels,
                                            );
                                            (a.min(b) - slack..=a.max(b) + slack)
                                                .contains(&f64::from(got))
                                        }
                                    })
                                })
                            });
                        }
                    }
                    if found == 0 {
                        bad.push(format!(
                            "{at:?} (coverage {k:.4}): no stored texel gives the software \
                             pictures {:?} / {:?}",
                            &cpu[0][pixel * 4..pixel * 4 + 3],
                            &cpu[1][pixel * 4..pixel * 4 + 3],
                        ));
                    } else if !holds {
                        bad.push(format!(
                            "{at:?} (coverage {k:.4}): wgpu {:?} / {:?}, software {:?} / {:?}, \
                             {found} candidates",
                            &gpu[0][pixel * 4..pixel * 4 + 3],
                            &gpu[1][pixel * 4..pixel * 4 + 3],
                            &cpu[0][pixel * 4..pixel * 4 + 3],
                            &cpu[1][pixel * 4..pixel * 4 + 3],
                        ));
                    }
                    continue;
                }
                // The candidates: per alpha, per channel, the P the software
                // pictures allow over both windows.
                let mut candidates = Vec::new();
                for alpha in 0..=255_u8 {
                    let steps = f64::from(alpha);
                    let channels: Vec<Vec<u8>> = (0..3)
                        .map(|channel| {
                            let fits = |stored: u8| {
                                (0..2).all(|window| {
                                    let under = f64::from(byte(&cpu_under[window], channel));
                                    let want = opacity * f64::from(stored)
                                        + (255.0 - opacity * steps) * under / 255.0;
                                    space::holds(byte(&cpu[window], channel), want)
                                })
                            };
                            let under = f64::from(byte(&cpu_under[0], channel));
                            let guess = (f64::from(byte(&cpu[0], channel))
                                - (255.0 - opacity * steps) * under / 255.0)
                                / opacity;
                            let lo = (guess - 2.0 / opacity).floor().max(0.0) as i32;
                            let hi = (guess + 2.0 / opacity).ceil().min(steps) as i32;
                            (lo..=hi)
                                .filter_map(|stored| u8::try_from(stored).ok())
                                .filter(|&stored| fits(stored))
                                .collect()
                        })
                        .collect();
                    if channels.iter().all(|allowed| !allowed.is_empty()) {
                        candidates.push((alpha, channels));
                    }
                }
                if candidates.is_empty() {
                    bad.push(format!(
                        "{at:?}: no stored texel gives the software pictures"
                    ));
                    continue;
                }
                these[pixel] = Some(candidates.clone());
                checked += 1;
                ambiguous += usize::from(candidates.len() > 1);
                let linear = iced_texture_cache::CACHE_FORMAT.is_srgb();
                let holds = candidates.iter().any(|(alpha, channels)| {
                    let coverage = f64::from(*alpha) / 255.0;
                    channels.iter().enumerate().all(|(channel, allowed)| {
                        allowed.iter().any(|&stored| {
                            if linear {
                                let cache = carried[usize::from(*alpha)][usize::from(stored)];
                                let light = space::decode(f64::from(cache) / 255.0);
                                (0..2).all(|window| {
                                    let under = space::decode(
                                        f64::from(byte(&gpu_under[window], channel)) / 255.0,
                                    );
                                    let want = space::encode(
                                        opacity * light + (1.0 - opacity * coverage) * under,
                                    ) * 255.0;
                                    gpu_holds(byte(&gpu[window], channel), want)
                                })
                            } else {
                                let light = f64::from(stored) / 255.0;
                                (0..2).all(|window| {
                                    let under =
                                        f64::from(byte(&gpu_under[window], channel)) / 255.0;
                                    let want = (opacity * light
                                        + (1.0 - opacity * coverage) * under)
                                        * 255.0;
                                    gpu_holds(byte(&gpu[window], channel), want)
                                })
                            }
                        })
                    })
                });
                if !holds {
                    let (alpha, channels) = &candidates[0];
                    bad.push(format!(
                        "{at:?}: wgpu {:?} / {:?}, software {:?} / {:?}, candidates {} \
                         (first alpha {alpha}, P {channels:?})",
                        &gpu[0][pixel * 4..pixel * 4 + 3],
                        &gpu[1][pixel * 4..pixel * 4 + 3],
                        &cpu[0][pixel * 4..pixel * 4 + 3],
                        &cpu[1][pixel * 4..pixel * 4 + 3],
                        candidates.len()
                    ));
                }
            }
            println!(
                "gpu: frosted {}: {checked} pixels checked ({ambiguous} with more than one \
                 candidate alpha, {arcs} on an arc), {} wrong{}",
                scene.name,
                bad.len(),
                bad.first()
                    .map_or(String::new(), |f| format!(", first {f}"))
            );
            if !bad.is_empty() {
                wrong.push(format!("{}: {} ({})", scene.name, bad.len(), bad[0]));
            }
            if scene.name == "square" {
                square = Some((these, cpu, gpu));
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }
}
