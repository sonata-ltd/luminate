//! The plan's §4 acceptance targets, measured: each backend's stored
//! pixels (composited over black and over white) against an independent
//! `f64` reference (`gradient_reference`) — the box filter of the point
//! colour times the painted shape, by adaptive cubature — quantised by
//! rounding. Dithering off. Run in release; `GRADIENT_EVIDENCE=1` prints
//! the measurements.
#![cfg(feature = "tiny-skia")]
// One table of cases, targets per class as the plan states them, and pixel
// indices that are small.
#![allow(
    clippy::match_same_arms,
    clippy::too_many_lines,
    clippy::cast_possible_wrap
)]

mod digest;

use std::time::Duration;

use gradient_reference as reference;
use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::{Color, Degrees, Event, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::gradient::{
    CircleSize, ColorSpace, Component, Corner, Extent, Gradient, HueMethod, Interpolation,
    LineOffset, PolarSpace, Position, RadialShape, RectangularSpace, Side, StopColor,
};
use iced_texture_cache::iced_animate::values::LengthPercentage;
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{Renderer, gradient};

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory (`headless_wgpu`): none.
#[cfg(feature = "wgpu")]
const GPU_MIB: &[(&str, u64)] = &[];

type El<'a> = iced_texture_cache::Element<'a, ()>;

const SIZE: Size = Size::new(96.0, 64.0);
const RADIUS: f32 = 13.5;

/// One case: the production gradient and the reference's description of
/// the same thing, and the classes its pixels are measured in.
struct Case {
    name: &'static str,
    gradient: Gradient,
    spec: reference::Spec,
    class: Class,
    /// Where the radial or conic centre is, in box pixels.
    centre: Option<(f64, f64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Class {
    /// Smooth, in gamut, rectangular spaces.
    Smooth,
    /// Polar spaces, or samples that are gamut mapped.
    Polar,
    /// Hard stops, repeat wraps, the conic seam.
    Discontinuous,
    /// Within 2 px of a radial or conic centre.
    Centre,
    /// Minified repeating (≥ 4 periods a pixel).
    Minified,
    /// Shape-coverage pixels in the corners.
    Corners,
    /// Corner pixels a hard colour edge (a stop, the conic seam) also
    /// crosses: the case a single footprint colour times coverage gets
    /// wrong (12 LSB measured before), which sub-pixel integration of
    /// partly covered pixels fixes.
    CornerDiscontinuity,
    /// Corner pixels of a repeating gradient whose period (0.2 px) is below
    /// the 4×4 sub-pixel size: 5 LSB measured with 4×4 sub-pixels, hence
    /// the adaptive finer sub-sampling where the period is that fine.
    CornerMinified,
}

impl Class {
    /// The plan's targets: max error (LSB) and the share of exact bytes.
    fn target(self) -> (u8, f64) {
        match self {
            Self::Smooth => (1, 0.99),
            Self::Polar => (2, 0.95),
            Self::Discontinuous | Self::Corners => (2, 0.0),
            Self::Centre => (3, 0.0),
            Self::Minified => (1, 0.0),
            Self::CornerDiscontinuity => (2, 0.0),
            Self::CornerMinified => (2, 0.0),
        }
    }
}

fn ref_rgb(c: Color) -> reference::Colour {
    reference::Colour::rgb(c.r.into(), c.g.into(), c.b.into(), c.a.into())
}

fn oklch(l: f32, c: f32, h: f32) -> (StopColor, reference::Colour) {
    (
        StopColor::new(
            ColorSpace::Oklch,
            [
                Component::Value(l),
                Component::Value(c),
                Component::Value(h),
            ],
            Component::Value(1.0),
        )
        .unwrap(),
        reference::Colour::of(
            reference::Space::Oklch,
            [Some(l.into()), Some(c.into()), Some(h.into())],
            1.0,
        ),
    )
}

fn cases() -> Vec<Case> {
    use reference::{Item as I, Shape as S, Space as R};
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let white = Color::WHITE;
    let clear = Color::TRANSPARENT;
    let stop = |c: Color| I::Stop(ref_rgb(c), None);
    let stop_at = |c: Color, px: f64, f: f64| I::Stop(ref_rgb(c), Some((px, f)));
    let (green_ok, green_ref) = oklch(0.65, 0.2, 140.0);
    let (blue_ok, blue_ref) = oklch(0.5, 0.25, 265.0);
    vec![
        Case {
            name: "linear 30deg srgb",
            gradient: Gradient::linear(Degrees(30.0)).stop(red).stop(blue),
            spec: reference::Spec {
                shape: S::Linear(30.0),
                items: vec![stop(red), stop(blue)],
                space: None,
                repeating: false,
            },
            class: Class::Smooth,
            centre: None,
        },
        Case {
            name: "linear to top right, oklab, hint 20%",
            gradient: Gradient::linear(Corner::TopRight)
                .stop(red)
                .hint(LineOffset::fraction(0.2))
                .stop(white)
                .with_interpolation(Interpolation::Rectangular(RectangularSpace::Oklab)),
            spec: reference::Spec {
                shape: S::LinearCorner {
                    right: true,
                    top: true,
                },
                items: vec![stop(red), I::Hint((0.0, 0.2)), stop(white)],
                space: Some((R::Oklab, reference::Hue::Shorter)),
                repeating: false,
            },
            class: Class::Smooth,
            centre: None,
        },
        Case {
            name: "linear srgb-linear to transparent",
            gradient: Gradient::linear(Side::Right)
                .stop(red)
                .stop(clear)
                .with_interpolation(Interpolation::Rectangular(RectangularSpace::SrgbLinear)),
            spec: reference::Spec {
                shape: S::Linear(90.0),
                items: vec![stop(red), stop(clear)],
                space: Some((R::SrgbLinear, reference::Hue::Shorter)),
                repeating: false,
            },
            class: Class::Smooth,
            centre: None,
        },
        Case {
            name: "linear oklch longer (gamut mapped)",
            gradient: Gradient::linear(Side::Right)
                .stop(green_ok)
                .stop(blue_ok)
                .with_interpolation(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer)),
            spec: reference::Spec {
                shape: S::Linear(90.0),
                items: vec![I::Stop(green_ref, None), I::Stop(blue_ref, None)],
                space: Some((R::Oklch, reference::Hue::Longer)),
                repeating: false,
            },
            class: Class::Polar,
            centre: None,
        },
        Case {
            name: "linear hsl shorter",
            gradient: Gradient::linear(Degrees(200.0))
                .stop(Color::from_rgb(1.0, 0.8, 0.0))
                .stop(Color::from_rgb(0.1, 0.2, 0.9))
                .with_interpolation(Interpolation::Polar(PolarSpace::Hsl, HueMethod::Shorter)),
            spec: reference::Spec {
                shape: S::Linear(200.0),
                items: vec![
                    stop(Color::from_rgb(1.0, 0.8, 0.0)),
                    stop(Color::from_rgb(0.1, 0.2, 0.9)),
                ],
                space: Some((R::Hsl, reference::Hue::Shorter)),
                repeating: false,
            },
            class: Class::Polar,
            centre: None,
        },
        Case {
            name: "hard stops at 15deg",
            gradient: Gradient::linear(Degrees(15.0))
                .stop_at(red, LineOffset::fraction(0.33))
                .stop_at(blue, LineOffset::fraction(0.33))
                .stop_at(blue, LineOffset::fraction(0.6))
                .stop_at(clear, LineOffset::fraction(0.6)),
            spec: reference::Spec {
                shape: S::Linear(15.0),
                items: vec![
                    stop_at(red, 0.0, 0.33),
                    stop_at(blue, 0.0, 0.33),
                    stop_at(blue, 0.0, 0.6),
                    stop_at(clear, 0.0, 0.6),
                ],
                space: None,
                repeating: false,
            },
            class: Class::Discontinuous,
            centre: None,
        },
        Case {
            name: "repeating radial, circle farthest-corner at 30% 40%",
            gradient: Gradient::radial(
                RadialShape::circle(CircleSize::Extent(Extent::FarthestCorner)).with_center(
                    Position::new(
                        LengthPercentage::fraction(0.3),
                        LengthPercentage::fraction(0.4),
                    ),
                ),
            )
            .stop_at(red, LineOffset::amount(0.0))
            .stop_at(blue, LineOffset::amount(7.0))
            .stop_at(red, LineOffset::amount(14.0))
            .with_repeating(true),
            spec: reference::Spec {
                shape: S::Radial {
                    circle: true,
                    size: reference::Size::FarthestCorner,
                    x: (0.0, 0.3),
                    y: (0.0, 0.4),
                },
                items: vec![
                    stop_at(red, 0.0, 0.0),
                    stop_at(blue, 7.0, 0.0),
                    stop_at(red, 14.0, 0.0),
                ],
                space: None,
                repeating: true,
            },
            class: Class::Smooth,
            centre: Some((0.3 * 96.0, 0.4 * 64.0)),
        },
        Case {
            name: "radial ellipse closest-side",
            gradient: Gradient::radial(RadialShape::ellipse(
                iced_texture_cache::iced_animate::gradient::EllipseSize::Extent(
                    Extent::ClosestSide,
                ),
            ))
            .stop(white)
            .stop(blue),
            spec: reference::Spec {
                shape: S::Radial {
                    circle: false,
                    size: reference::Size::ClosestSide,
                    x: (0.0, 0.5),
                    y: (0.0, 0.5),
                },
                items: vec![stop(white), stop(blue)],
                space: None,
                repeating: false,
            },
            class: Class::Smooth,
            centre: Some((48.0, 32.0)),
        },
        Case {
            name: "repeating linear, period 0.2 px (minified)",
            gradient: Gradient::linear(Side::Right)
                .stop_at(red, LineOffset::amount(0.0))
                .stop_at(blue, LineOffset::amount(0.2))
                .with_repeating(true),
            spec: reference::Spec {
                shape: S::Linear(90.0),
                items: vec![stop_at(red, 0.0, 0.0), stop_at(blue, 0.2, 0.0)],
                space: None,
                repeating: true,
            },
            class: Class::Minified,
            centre: None,
        },
        Case {
            name: "conic from 20deg at 40% 55%",
            gradient: Gradient::conic(
                Degrees(20.0),
                Position::new(
                    LengthPercentage::fraction(0.4),
                    LengthPercentage::fraction(0.55),
                ),
            )
            .stop(red)
            .stop(Color::from_rgb(1.0, 1.0, 0.0))
            .stop(blue),
            spec: reference::Spec {
                shape: S::Conic {
                    from: 20.0,
                    x: (0.0, 0.4),
                    y: (0.0, 0.55),
                },
                items: vec![stop(red), stop(Color::from_rgb(1.0, 1.0, 0.0)), stop(blue)],
                space: None,
                repeating: false,
            },
            class: Class::Discontinuous,
            centre: Some((0.4 * 96.0, 0.55 * 64.0)),
        },
        Case {
            name: "repeating conic checker",
            gradient: Gradient::conic(Degrees(0.0), Position::center())
                .stop_at(Color::BLACK, LineOffset::amount(0.0))
                .stop_at(Color::BLACK, LineOffset::amount(15.0))
                .stop_at(white, LineOffset::amount(15.0))
                .stop_at(white, LineOffset::amount(30.0))
                .with_repeating(true),
            spec: reference::Spec {
                shape: S::Conic {
                    from: 0.0,
                    x: (0.0, 0.5),
                    y: (0.0, 0.5),
                },
                items: vec![
                    stop_at(Color::BLACK, 0.0, 0.0),
                    stop_at(Color::BLACK, 15.0, 0.0),
                    stop_at(white, 15.0, 0.0),
                    stop_at(white, 30.0, 0.0),
                ],
                space: None,
                repeating: true,
            },
            class: Class::Discontinuous,
            centre: Some((48.0, 32.0)),
        },
    ]
}

fn element(g: Gradient) -> El<'static> {
    gradient(g)
        .border_radius(RADIUS)
        .dither(false)
        .width(SIZE.width)
        .height(SIZE.height)
        .into()
}

fn shot(renderer: &mut Renderer, root: El<'_>, scale: f32, background: Color) -> Vec<u8> {
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(root, SIZE, user_interface::Cache::default(), renderer);
    let now = Instant::now() + Duration::from_millis(16);
    let _ = ui.update(
        &[Event::Window(window::Event::RedrawRequested(now))],
        mouse::Cursor::Unavailable,
        renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    // Twice: a screenshot sets the scale factor the next frame draws at,
    // as a window's present does.
    for pass in 0..2 {
        renderer.reset(Rectangle::with_size(SIZE));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        let physical = Size::new(
            (SIZE.width * scale).round() as u32,
            (SIZE.height * scale).round() as u32,
        );
        let shot = crate::digest::note(renderer.screenshot(physical, scale, background));
        if pass == 1 {
            return shot;
        }
    }
    unreachable!()
}

/// The reference frame: each pixel's premultiplied value, and its class.
fn reference_frame(case: &Case, scale: f64) -> (usize, Vec<([f64; 4], Class)>) {
    let (w, h) = (f64::from(SIZE.width), f64::from(SIZE.height));
    let line = reference::resolve(&case.spec, w, h, true);
    let r = f64::from(RADIUS) * scale;
    let place = reference::Placement {
        rect: [0.0, 0.0, w * scale, h * scale],
        radii: [[r, r]; 4],
        origin: [0.0, 0.0],
        scale,
        opacity: 1.0,
    };
    let (pw, ph) = ((w * scale).round() as usize, (h * scale).round() as usize);
    let classify = |x: usize, y: usize| {
        let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
        let in_corner = [
            (r, r),
            (w * scale - r, r),
            (r, h * scale - r),
            (w * scale - r, h * scale - r),
        ]
        .iter()
        .any(|&(kx, ky)| {
            let d = (cx - kx).hypot(cy - ky);
            (d - r).abs() < 1.5 && (cx < r || cx > w * scale - r) && (cy < r || cy > h * scale - r)
        });
        let near_centre = case
            .centre
            .is_some_and(|(px, py)| (cx - px * scale).hypot(cy - py * scale) < 2.0);
        if near_centre {
            Class::Centre
        } else if in_corner && case.class == Class::Minified {
            Class::CornerMinified
        } else if in_corner && case.class == Class::Discontinuous {
            Class::CornerDiscontinuity
        } else if in_corner {
            Class::Corners
        } else {
            case.class
        }
    };
    // Rows in parallel: the cubature is the slow part.
    let rows: Vec<Vec<([f64; 4], Class)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..ph)
            .collect::<Vec<_>>()
            .chunks(ph.div_ceil(16))
            .map(|chunk| {
                let chunk = chunk.to_vec();
                let (line, place, classify) = (&line, &place, &classify);
                scope.spawn(move || {
                    chunk
                        .into_iter()
                        .map(|y| {
                            (0..pw)
                                .map(|x| {
                                    let value = if case.class == Class::Minified {
                                        reference::minified_pixel(
                                            line, place, x as i64, y as i64, 2e-5,
                                        )
                                    } else {
                                        reference::pixel(line, place, x as i64, y as i64, 2e-5)
                                    };
                                    (value, classify(x, y))
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a reference row"))
            .collect()
    });
    let out: Vec<([f64; 4], Class)> = rows.into_iter().flatten().collect();
    (pw, out)
}

#[derive(Debug, Default, Clone)]
struct Tally {
    most: u8,
    bytes: u64,
    exact: u64,
    /// Where the worst byte was: case, scale, background, pixel, channel,
    /// expected, drawn.
    worst: String,
}

fn measure(
    name: &str,
    renderer: fn() -> Renderer,
    backend: &str,
) -> std::collections::BTreeMap<Class, Tally> {
    let mut tallies: std::collections::BTreeMap<Class, Tally> = std::collections::BTreeMap::new();
    let mut lines = Vec::new();
    for case in cases() {
        for scale in [1.0_f32, 1.5] {
            let (_, frame) = reference_frame(&case, f64::from(scale));
            let mut gpu = renderer();
            for background in [0.0_f64, 1.0] {
                let colour = if background == 0.0 {
                    Color::BLACK
                } else {
                    Color::WHITE
                };
                let drawn = shot(&mut gpu, element(case.gradient.clone()), scale, colour);
                let mut case_most = 0;
                for (i, (value, class)) in frame.iter().enumerate() {
                    for c in 0..3 {
                        // Source-over the opaque background.
                        let expected = value[c] + background * (1.0 - value[3]);
                        let expected = (expected.clamp(0.0, 1.0) * 255.0).round() as u8;
                        let got = drawn[i * 4 + c];
                        let d = got.abs_diff(expected);
                        let tally = tallies.entry(*class).or_default();
                        if d > tally.most {
                            tally.worst = format!(
                                "{} @{scale} bg {background} pixel {} channel {c}: expected {expected}, drew {got} (reference {:?})",
                                case.name, i, value
                            );
                        }
                        tally.most = tally.most.max(d);
                        tally.bytes += 1;
                        tally.exact += u64::from(d == 0);
                        case_most = case_most.max(d);
                    }
                }
                lines.push(format!(
                    "{backend} {name}: {} @{scale} over {}: max {case_most}",
                    case.name,
                    if background == 0.0 { "black" } else { "white" }
                ));
            }
        }
    }
    if std::env::var_os("GRADIENT_EVIDENCE").is_some() {
        eprintln!("{}", lines.join("\n"));
        for (class, tally) in &tallies {
            eprintln!(
                "{backend}: {class:?}: max {} LSB, {:.4} exact ({} bytes); worst: {}",
                tally.most,
                tally.exact as f64 / tally.bytes as f64,
                tally.bytes,
                tally.worst
            );
        }
    }
    tallies
}

fn assert_targets(tallies: &std::collections::BTreeMap<Class, Tally>, backend: &str) {
    for (class, tally) in tallies {
        let (most, share) = class.target();
        let exact = tally.exact as f64 / tally.bytes as f64;
        assert!(
            tally.most <= most && exact >= share,
            "{backend} {class:?}: max {} (target {most}), exact {exact:.4} (target {share})",
            tally.most
        );
    }
}

/// The reference is built optimised in every profile (the workspace's
/// `profile.dev.package.gradient_reference`): about a minute on 16 threads.
#[test]
fn the_software_backend_meets_the_targets() {
    let tallies = measure("tiny-skia", headless_tiny_skia, "cpu");
    assert_targets(&tallies, "cpu");
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "needs a GPU adapter"]
fn the_gpu_backend_meets_the_targets() {
    fn headless_wgpu() -> Renderer {
        iced_texture_cache::testing::gpu_permit::weighted(GPU_MIB, 128, || {
            iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
                iced::Font::DEFAULT,
                iced::Pixels(16.0),
                Some("wgpu"),
            ))
        })
        .expect("a GPU adapter is available")
    }
    let tallies = measure("wgpu", headless_wgpu, "gpu");
    assert_targets(&tallies, "gpu");
}

/// Review finding 7's class: random transition hints, extreme ones
/// included, on lines a few pixels long, box filtered over whole and
/// partial pixels: within half a step of the `f64` reference's mean (a
/// fine midpoint sum, which assumes nothing about where the colour is
/// steep).
#[test]
fn hints_filter_within_half_a_step_of_the_reference() {
    let mut seed = 7_u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let hints = [
        0.001, 0.01, 0.03, 0.05, 0.2, 0.5, 0.8, 0.95, 0.97, 0.99, 0.999, 0.9999,
    ];
    let mut worst = 0.0_f64;
    for case in 0..400 {
        let hint = if case % 2 == 0 {
            hints[case / 2 % hints.len()]
        } else {
            0.0005 + 0.999 * next()
        };
        let (a, b) = (
            Color::from_rgb(next() as f32, next() as f32, next() as f32),
            Color::from_rgb(next() as f32, next() as f32, next() as f32),
        );
        let width = 1.0 + (next() * 6.0).floor() as f32;
        let g = Gradient::linear(Side::Right)
            .stop(a)
            .hint(LineOffset::fraction(hint as f32))
            .stop(b);
        let spec = reference::Spec {
            shape: reference::Shape::Linear(90.0),
            items: vec![
                reference::Item::Stop(ref_rgb(a), None),
                reference::Item::Hint((0.0, hint)),
                reference::Item::Stop(ref_rgb(b), None),
            ],
            space: None,
            repeating: false,
        };
        let resolved = g.resolve(Size::new(width, 1.0)).unwrap();
        let line = reference::resolve(&spec, f64::from(width), 1.0, true);
        // Whole pixels, and a footprint offset by a fraction (partial
        // segments at both ends).
        for offset in [0.0, next() as f32 - 0.5] {
            for x in 0..width as i32 {
                let centre = x as f32 + 0.5 + offset;
                let drawn = resolved.pixel([centre, 0.5], [[1.0, 0.0], [0.0, 1.0]]);
                let t0 = f64::from(centre) - 0.5;
                let exact = line.average_fine(t0, t0 + 1.0, 200_000);
                for c in 0..4 {
                    let error = (f64::from(drawn[c]) - exact[c]).abs() * 255.0;
                    worst = worst.max(error);
                    assert!(
                        error <= 0.5,
                        "hint {hint}, width {width}, pixel {x} offset {offset}: channel {c} \
                         {} vs {} ({error:.3} steps)",
                        drawn[c],
                        exact[c]
                    );
                }
            }
        }
    }
    eprintln!("hints: worst {worst:.3} steps");
}
