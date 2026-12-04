//! The CPU share's bounds are conservative: every pixel it leaves to the
//! shader's fast path is one the exact algorithm takes by that path (wholly
//! covered, no term on an exact path), and every pixel it leaves out
//! altogether is one the algorithm leaves transparent.

// One corpus, walked pixel by pixel; rows within `i32`.
#![allow(clippy::too_many_lines, clippy::cast_possible_wrap)]

use std::sync::Arc;

use iced_animate::gradient::{
    CircleSize, EllipseSize, Encoding, Extent, Gradient, LineOffset, Position, RadialShape, Side,
};
use iced_animate::values::LengthPercentage as Lp;
use iced_core::{Color, Degrees, Point, Rectangle, Size, Vector};

use super::super::{Corners, Device, GradientPaint, Local, PaintTerm};

fn hard_stops(g: Gradient, repeating: bool, unit: f32) -> Gradient {
    let at = |v: f32| {
        if repeating {
            LineOffset::amount(v * unit)
        } else {
            LineOffset::fraction(v)
        }
    };
    g.stop_at(Color::from_rgb(0.9, 0.1, 0.1), at(0.0))
        .stop_at(Color::from_rgb(0.9, 0.1, 0.1), at(0.3))
        .stop_at(Color::from_rgb(0.1, 0.2, 0.9), at(0.3))
        .stop_at(Color::from_rgba(0.1, 0.8, 0.3, 0.5), at(0.7))
        .stop_at(Color::BLACK, at(0.7))
        .stop_at(Color::WHITE, at(1.0))
        .with_repeating(repeating)
}

fn gradients() -> Vec<(&'static str, Gradient)> {
    let centre = || Position::new(Lp::fraction(0.4), Lp::fraction(0.55));
    let checker = Gradient::conic(Degrees(0.0), Position::center())
        .stop_at(Color::BLACK, LineOffset::amount(0.0))
        .stop_at(Color::BLACK, LineOffset::amount(15.0))
        .stop_at(Color::WHITE, LineOffset::amount(15.0))
        .stop_at(Color::WHITE, LineOffset::amount(30.0))
        .with_repeating(true);
    let fine = Gradient::conic(Degrees(7.0), centre())
        .stop_at(Color::BLACK, LineOffset::amount(0.0))
        .stop_at(Color::WHITE, LineOffset::amount(0.5))
        .stop_at(Color::BLACK, LineOffset::amount(0.5))
        .stop_at(Color::BLACK, LineOffset::amount(1.0))
        .with_repeating(true);
    vec![
        (
            "linear",
            hard_stops(Gradient::linear(Degrees(30.0)), false, 1.0),
        ),
        (
            "repeating linear",
            hard_stops(Gradient::linear(Side::Right), true, 9.0),
        ),
        (
            "conic",
            hard_stops(Gradient::conic(Degrees(20.0), centre()), false, 1.0),
        ),
        (
            "repeating conic",
            hard_stops(Gradient::conic(Degrees(-40.0), centre()), true, 25.0),
        ),
        ("checker", checker),
        ("fine conic", fine),
        (
            "smooth conic",
            Gradient::conic(Degrees(0.0), Position::center())
                .stop(Color::from_rgb(1.0, 0.0, 0.0))
                .stop(Color::from_rgb(0.0, 0.0, 1.0))
                .stop(Color::from_rgb(1.0, 0.0, 0.0)),
        ),
        (
            "radial",
            hard_stops(
                Gradient::radial(
                    RadialShape::circle(CircleSize::Extent(Extent::FarthestCorner))
                        .with_center(centre()),
                ),
                false,
                1.0,
            ),
        ),
        (
            "repeating ellipse",
            hard_stops(
                Gradient::radial(
                    RadialShape::ellipse(EllipseSize::Radii(Lp::px(40.0), Lp::px(13.0)))
                        .with_center(centre()),
                ),
                true,
                11.0,
            ),
        ),
        (
            "tall ellipse",
            hard_stops(
                Gradient::radial(
                    RadialShape::ellipse(EllipseSize::Radii(Lp::px(6.0), Lp::px(30.0)))
                        .with_center(centre()),
                ),
                false,
                1.0,
            ),
        ),
        (
            "zero width",
            hard_stops(
                Gradient::radial(
                    RadialShape::ellipse(EllipseSize::Radii(Lp::px(0.0), Lp::px(20.0)))
                        .with_center(centre()),
                ),
                false,
                1.0,
            ),
        ),
    ]
}

/// The shader's measurement of a draw over `shown` (`gpu.rs`
/// `GradientPrimitive::localise`).
fn local(device: &Device, terms: &[(f32, PaintTerm)], shown: [i32; 4]) -> Local {
    let centre = |a: i32, b: i32| (i64::from(a) + i64::from(b)).div_euclid(2);
    device.localise_square(
        terms,
        device.square(centre(shown[0], shown[2]), centre(shown[1], shown[3])),
    )
}

/// Checks the share of drawing `local` over `shown` pixel by pixel: each
/// listed pixel holds `shade_local`'s bytes, each unlisted fast pixel is
/// wholly covered and takes no exact path, each pixel left out is
/// transparent. Returns the pixels checked and the pixels listed.
fn assert_share(name: &str, device: &Device, local: &Local, shown: [i32; 4]) -> (u64, u64) {
    let edges = device
        .edges(local, shown)
        .unwrap_or_else(|| panic!("{name}: a share"));
    let mut checked = 0_u64;
    let inverse = 1.0 / device.scale;
    let jacobian = [[inverse, 0.0], [0.0, inverse]];
    for (k, row) in edges.rows.iter().enumerate() {
        let y = edges.top + k as i32;
        let listed = &edges.pixels[row.first as usize..(row.first + row.count) as usize];
        assert!(
            listed.windows(2).all(|w| w[0].0 < w[1].0),
            "{name}: row {y} sorted"
        );
        for x in shown[0]..shown[2] {
            checked += 1;
            if let Ok(at) = listed.binary_search_by_key(&x, |(x, _)| *x) {
                assert_eq!(
                    listed[at].1,
                    device.shade_local(local, x, y),
                    "{name}: listed ({x}, {y})"
                );
                continue;
            }
            let centre = [x as f32 + 0.5, y as f32 + 0.5];
            if x >= row.fast[0] && x < row.fast[1] {
                assert!(
                    device.cover(centre, 1.0) >= 1.0,
                    "{name}: ({x}, {y}) fast but not wholly covered"
                );
                for ((_, term), origin) in local.terms.iter().zip(&local.origins) {
                    let PaintTerm::Gradient(resolved) = term else {
                        continue;
                    };
                    let rel = [
                        (centre[0] - origin[0]) * inverse,
                        (centre[1] - origin[1]) * inverse,
                    ];
                    assert!(
                        !resolved.takes_exact_path(rel, jacobian),
                        "{name}: ({x}, {y}) fast but exact"
                    );
                }
            } else {
                assert_eq!(
                    device.shade_local(local, x, y),
                    [0; 4],
                    "{name}: ({x}, {y}) left out but painted"
                );
            }
        }
    }
    assert_eq!(
        edges.rows.len() as i32,
        shown[3] - shown[1],
        "{name}: a row per shown row"
    );
    (checked, edges.pixels.len() as u64)
}

#[test]
fn every_exact_pixel_is_listed() {
    let shapes: [(Rectangle, Corners, Option<Rectangle>); 5] = [
        (
            Rectangle::new(Point::new(0.0, 0.0), Size::new(70.0, 44.0)),
            Corners::default(),
            None,
        ),
        (
            Rectangle::new(Point::new(0.3, 0.7), Size::new(70.25, 44.5)),
            Corners::from(13.5),
            None,
        ),
        (
            Rectangle::new(Point::new(2.0, 1.0), Size::new(60.0, 40.0)),
            Corners {
                top_left: Vector::new(20.0, 6.0),
                top_right: Vector::new(3.0, 30.0),
                bottom_right: Vector::new(0.4, 0.4),
                bottom_left: Vector::new(40.0, 12.0),
            },
            None,
        ),
        (
            Rectangle::new(Point::new(0.5, 0.25), Size::new(64.0, 21.0)),
            Corners::from(f32::INFINITY),
            None,
        ),
        // A gradient box larger than the shape and offset from it: the
        // straight edges clipped to it, the corners the shape's.
        (
            Rectangle::new(Point::new(1.0, 1.0), Size::new(66.0, 40.0)),
            Corners::from(9.0),
            Some(Rectangle::new(
                Point::new(-5.5, 4.25),
                Size::new(60.0, 50.0),
            )),
        ),
    ];
    let mut checked = 0_u64;
    let mut listed_total = 0_u64;
    for (name, g) in gradients() {
        for (shape, corners, boxed) in shapes {
            for scale in [1.0_f32, 1.25, 3.0] {
                let gradient_box = boxed.unwrap_or(shape);
                let resolved = Arc::new(
                    g.resolve_for(gradient_box.size(), Encoding::Linear)
                        .expect("a valid gradient"),
                );
                let paint = GradientPaint::new(resolved, shape)
                    .with_corners(corners)
                    .with_gradient_box(gradient_box);
                let offset = [0.37, 0.61];
                let Some(device) = paint.device(scale, offset) else {
                    continue;
                };
                let shown = device.pixels;
                let local = local(&device, paint.terms(), shown);
                let (pixels, listed) = assert_share(
                    &format!("{name} @{scale} {shape:?}"),
                    &device,
                    &local,
                    shown,
                );
                checked += pixels;
                listed_total += listed;
            }
        }
    }
    assert!(checked > 100_000, "{checked}");
    assert!(listed_total > 0);
}

/// Shapes and radii over the whole `f32` range (`corner_coverage`'s cases,
/// whose GPU run overflowed `Outline::bands`' `i64` columns), and shapes
/// reaching far past either side of what shows: the share stays exact over
/// a target-sized window.
#[test]
fn huge_shapes_and_radii_share_exactly() {
    // A circle of radius `r` whose top-left arc crosses the window at 45°.
    let arc = |r: f32| {
        let from = 18.0 - f64::from(r) * (1.0 - std::f64::consts::FRAC_1_SQRT_2);
        (
            Rectangle::new(
                Point::new(from as f32, from as f32),
                Size::new(2.0 * r, 2.0 * r),
            ),
            Corners::from(r),
        )
    };
    let shapes: [(Rectangle, Corners); 11] = [
        arc(1e4),
        arc(1e6),
        arc(1e8),
        arc(1e7),
        (
            Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 100.0)),
            Corners::from(f32::MAX),
        ),
        (
            Rectangle::new(Point::new(0.0, 0.0), Size::new(2e23, 2e23)),
            Corners::from(1e23),
        ),
        (
            Rectangle::new(Point::new(0.0, 0.0), Size::new(f32::MAX, f32::MAX)),
            Corners::from(f32::MAX),
        ),
        (
            Rectangle::new(Point::new(1.0, 2.0), Size::new(13.0, 11.0)),
            Corners {
                top_left: Vector::new(f32::MAX, 1.0),
                top_right: Vector::new(3.0, f32::MAX),
                bottom_right: Vector::new(1e-30, 1e30),
                bottom_left: Vector::new(f32::MIN_POSITIVE, 7.0),
            },
        ),
        (
            Rectangle::new(
                Point::new(-f32::MAX, -f32::MAX),
                Size::new(f32::MAX, f32::MAX),
            ),
            Corners::from(f32::MAX),
        ),
        (
            Rectangle::new(Point::new(-1e30, 5.5), Size::new(1e30 + 20.25, 1e30)),
            Corners::from(3.0e29),
        ),
        (
            Rectangle::new(Point::new(-3e38, -3e38), Size::new(f32::MAX, f32::MAX)),
            Corners {
                top_left: Vector::new(0.0, 0.0),
                top_right: Vector::new(f32::MAX, 2.0),
                bottom_right: Vector::new(4.0, 1e38),
                bottom_left: Vector::new(1e38, 1e38),
            },
        ),
    ];
    let window = [-3, -3, 40, 36];
    let mut drawn = 0;
    for (name, g) in [
        (
            "white linear",
            Gradient::linear(Side::Right)
                .stop(Color::WHITE)
                .stop(Color::WHITE),
        ),
        (
            "hard-stop conic",
            hard_stops(
                Gradient::conic(Degrees(20.0), Position::center()),
                false,
                1.0,
            ),
        ),
        (
            "hard-stop radial",
            hard_stops(
                Gradient::radial(
                    RadialShape::circle(CircleSize::Extent(Extent::FarthestCorner))
                        .with_center(Position::new(Lp::px(8.0), Lp::px(9.0))),
                ),
                true,
                6.0,
            ),
        ),
    ] {
        for (k, (shape, corners)) in shapes.into_iter().enumerate() {
            for scale in [1.0_f32, 1.25] {
                let gradient_box = Rectangle::new(Point::new(-10.0, -10.0), Size::new(60.0, 60.0));
                let resolved = Arc::new(
                    g.resolve_for(gradient_box.size(), Encoding::Linear)
                        .expect("a valid gradient"),
                );
                let paint = GradientPaint::new(resolved, shape)
                    .with_corners(corners)
                    .with_gradient_box(gradient_box);
                let Some(device) = paint.device(scale, [0.0, 0.0]) else {
                    continue;
                };
                let Some(shown) = super::super::intersect(device.pixels, window) else {
                    continue;
                };
                let local = local(&device, paint.terms(), shown);
                let (_, listed) = assert_share(
                    &format!("{name} @{scale} {shape:?}"),
                    &device,
                    &local,
                    shown,
                );
                // The arcs cross the window: their pixels are listed.
                assert!(k >= 4 || listed > 0, "{name} @{scale} {shape:?}: no arc");
                drawn += 1;
            }
        }
    }
    assert!(drawn >= 50, "{drawn}");
}

/// Random elliptic arcs of radii `10²`–`10³⁰` placed to cross the window at
/// a random angle, at each corner: the share's slack about `f32` arcs
/// (`Outline::slack`) holds for every pixel.
#[test]
fn random_huge_arcs_share_exactly() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let white = Gradient::linear(Side::Right)
        .stop(Color::WHITE)
        .stop(Color::WHITE);
    let window = [-3, -3, 40, 36];
    let (mut drawn, mut crossing) = (0, 0);
    for _ in 0..300 {
        let rx = 10_f64.powf(2.0 + 28.0 * unit());
        let ry = (rx * 10_f64.powf(-2.0 + 4.0 * unit())).min(1e37);
        let theta = std::f64::consts::FRAC_PI_2 * unit();
        let at = [5.0 + 30.0 * unit(), 5.0 + 30.0 * unit()];
        let corner = (unit() * 4.0) as usize;
        let (left, top) = (corner == 0 || corner == 3, corner < 2);
        // The arc's point at `theta` from its corner's axis is `at`.
        let cx = if left {
            at[0] + rx * theta.cos()
        } else {
            at[0] - rx * theta.cos()
        };
        let cy = if top {
            at[1] + ry * theta.sin()
        } else {
            at[1] - ry * theta.sin()
        };
        let x = if left { cx - rx } else { cx + rx - 2.0 * rx };
        let y = if top { cy - ry } else { cy + ry - 2.0 * ry };
        let shape = Rectangle::new(
            Point::new(x as f32, y as f32),
            Size::new((2.0 * rx) as f32, (2.0 * ry) as f32),
        );
        let radius = Vector::new(rx as f32, ry as f32);
        let corners = Corners {
            top_left: radius,
            top_right: radius,
            bottom_right: radius,
            bottom_left: radius,
        };
        for scale in [1.0_f32, 1.25] {
            let gradient_box = Rectangle::new(Point::new(-10.0, -10.0), Size::new(60.0, 60.0));
            let resolved = Arc::new(
                white
                    .resolve_for(gradient_box.size(), Encoding::Linear)
                    .expect("a valid gradient"),
            );
            let paint = GradientPaint::new(resolved, shape)
                .with_corners(corners)
                .with_gradient_box(gradient_box);
            let Some(device) = paint.device(scale, [0.0, 0.0]) else {
                continue;
            };
            let Some(shown) = super::super::intersect(device.pixels, window) else {
                continue;
            };
            let local = local(&device, paint.terms(), shown);
            let (_, listed) = assert_share(
                &format!("@{scale} {shape:?} {radius:?}"),
                &device,
                &local,
                shown,
            );
            drawn += 1;
            if listed > 0 {
                crossing += 1;
            }
        }
    }
    eprintln!("{drawn} draws, {crossing} with listed pixels");
    assert!(drawn >= 400 && crossing >= 200, "{drawn} {crossing}");
}

/// Conic and radial gradients whose centre is far from what shows (GATE
/// G-R3: the candidates are found in `f64`, the predicates evaluated on
/// `f32` offsets from the centre, which far away err by whole pixels).
#[test]
fn far_centres_share_exactly() {
    let window = [-3, -3, 40, 36];
    let shape = Rectangle::new(Point::new(-2.5, -2.25), Size::new(41.0, 37.5));
    let gradient_box = Rectangle::new(Point::new(-10.0, -10.0), Size::new(60.0, 60.0));
    let mut drawn = 0;
    for far in [1e4_f32, 1e5, 1e6, 3e6, 1e7, 3e7, 1e8] {
        // A ray of the conic, or a circle of the radial, crosses the window.
        let at = |x: f32, y: f32| Position::new(Lp::px(x), Lp::px(y));
        let cases = [
            (
                "conic",
                Gradient::conic(Degrees(0.0), at(far, 20.0))
                    .stop_at(Color::BLACK, LineOffset::amount(0.0))
                    .stop_at(Color::BLACK, LineOffset::amount(90.0))
                    .stop_at(Color::WHITE, LineOffset::amount(90.0))
                    .stop_at(Color::from_rgb(0.2, 0.6, 0.9), LineOffset::amount(270.0))
                    .stop_at(Color::BLACK, LineOffset::amount(270.0)),
            ),
            (
                "conic below",
                Gradient::conic(
                    Degrees(45.0),
                    at(
                        far * std::f32::consts::FRAC_1_SQRT_2,
                        far * std::f32::consts::FRAC_1_SQRT_2 + 18.0,
                    ),
                )
                .stop_at(Color::BLACK, LineOffset::amount(0.0))
                .stop_at(Color::BLACK, LineOffset::amount(270.0))
                .stop_at(Color::WHITE, LineOffset::amount(270.0))
                .stop_at(Color::WHITE, LineOffset::amount(360.0)),
            ),
            (
                "radial",
                Gradient::radial(
                    RadialShape::circle(CircleSize::Radius(Lp::px(2.0 * far)))
                        .with_center(at(far + 20.0, 15.0)),
                )
                .stop_at(Color::BLACK, LineOffset::amount(0.0))
                .stop_at(Color::from_rgb(0.9, 0.1, 0.1), LineOffset::amount(far))
                .stop_at(Color::WHITE, LineOffset::amount(far))
                .stop_at(Color::WHITE, LineOffset::amount(2.0 * far)),
            ),
            (
                "repeating ellipse",
                hard_stops(
                    Gradient::radial(
                        RadialShape::ellipse(EllipseSize::Radii(Lp::px(far), Lp::px(far * 0.3)))
                            .with_center(at(far * 0.5, far * 0.2)),
                    ),
                    true,
                    7.0,
                ),
            ),
        ];
        for (name, g) in cases {
            for scale in [1.0_f32, 1.25] {
                let resolved = Arc::new(
                    g.resolve_for(gradient_box.size(), Encoding::Linear)
                        .expect("a valid gradient"),
                );
                let paint = GradientPaint::new(resolved, shape)
                    .with_corners(Corners::from(6.0))
                    .with_gradient_box(gradient_box);
                let device = paint.device(scale, [0.0, 0.0]).expect("placed");
                let shown = super::super::intersect(device.pixels, window).expect("shown");
                let local = local(&device, paint.terms(), shown);
                assert_share(&format!("{name} {far:e} @{scale}"), &device, &local, shown);
                drawn += 1;
            }
        }
    }
    assert_eq!(drawn, 56);
}

/// A candidate region whose bound is not a finite number (a conic period
/// disk of `1.77/P` at a vanishing `P`, a centre past `f64`) is every
/// pixel, never none (GATE G-R4: `annulus` returned nothing).
#[test]
fn unbounded_candidate_regions_are_every_pixel() {
    let shown = [-2, 3, 9, 7];
    let whole = vec![vec![(-2, 9)]; 4];
    for (name, region) in [
        (
            "infinite disk",
            &(|s: &mut super::Spans| s.disk([1.0, 1.0], f64::INFINITY, 1.0)) as &dyn Fn(&mut _),
        ),
        ("NaN disk", &|s: &mut super::Spans| {
            s.disk([1.0, 1.0], f64::NAN, 1.0);
        }),
        ("zero ratio", &|s: &mut super::Spans| {
            s.disk([1.0, 1.0], 3.0, 0.0);
        }),
        ("centre past f64", &|s: &mut super::Spans| {
            s.annulus([f64::INFINITY, 1.0], 1.0, 3.0, 1.0);
        }),
        ("NaN ray", &|s: &mut super::Spans| {
            s.ray([f64::NAN, 1.0], [0.0, 1.0], 2.5);
        }),
    ] {
        let mut spans = super::Spans::new(shown);
        region(&mut spans);
        assert_eq!(spans.merged(), whole, "{name}");
    }
}

/// A share shaded on several threads counts its refinement on the calling
/// thread exactly as when its pixels are shaded there one by one (GATE
/// G-R2: the workers' counts were dropped).
#[test]
fn a_threaded_share_counts_its_refinement() {
    let g = hard_stops(
        Gradient::conic(Degrees(10.0), Position::center()),
        true,
        10.0,
    );
    let shape = Rectangle::new(Point::new(0.3, 0.6), Size::new(300.0, 260.0));
    let resolved = Arc::new(g.resolve_for(shape.size(), Encoding::Linear).unwrap());
    let paint = GradientPaint::new(resolved, shape).with_corners(Corners::from(90.0));
    let device = paint.device(1.25, [0.0, 0.0]).unwrap();
    let shown = device.pixels;
    let local = local(&device, paint.terms(), shown);
    assert!(
        std::thread::available_parallelism().map_or(1, std::num::NonZero::get) >= 2,
        "needs threads"
    );
    super::super::reset_refinement();
    let edges = device.edges(&local, shown).unwrap();
    let threaded = super::super::refinement();
    assert!(edges.pixels.len() >= 4096, "{}", edges.pixels.len());
    super::super::reset_refinement();
    ALONE.set(true);
    let alone_edges = device.edges(&local, shown).unwrap();
    ALONE.set(false);
    let alone = super::super::refinement();
    assert_eq!(edges, alone_edges);
    assert!(alone.bounded > 0, "{alone:?}");
    assert_eq!(threaded, alone);
}

thread_local! {
    /// While set, `shade_rows` shades on the calling thread alone.
    pub(super) static ALONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The share of a plain, square, whole-pixel paint is nothing: the shader
/// draws it all.
#[test]
fn a_whole_pixel_linear_paint_lists_nothing() {
    let g = hard_stops(Gradient::linear(Degrees(30.0)), false, 1.0);
    let shape = Rectangle::new(Point::new(0.0, 0.0), Size::new(64.0, 32.0));
    let resolved = Arc::new(g.resolve_for(shape.size(), Encoding::Linear).unwrap());
    let paint = GradientPaint::new(resolved, shape);
    let device = paint.device(1.0, [3.0, 5.0]).unwrap();
    let shown = device.pixels;
    let local = local(&device, paint.terms(), shown);
    let edges = device.edges(&local, shown).unwrap();
    assert!(edges.pixels.is_empty(), "{:?}", edges.pixels.len());
    assert!(edges.rows.iter().all(|r| r.fast == [shown[0], shown[2]]));
}
