//! Resolution against CSS Images 3/4's own worked examples. (How a pixel
//! filters the ramp is the renderer's: `iced_texture_cache`'s
//! `gradient/ramp.rs` and its tests.)

use super::*;
use iced_core::{Color, Degrees, Size};

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const WHITE: Color = Color::WHITE;
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const BLACK: Color = Color::BLACK;
const GREEN: Color = Color::from_rgb(0.0, 1.0, 0.0);

const SRGB: Encoding = Encoding::Srgb;
const LINEAR: Encoding = Encoding::Linear;

fn px(v: f32) -> LineOffset {
    LineOffset::px(v)
}
fn pct(v: f32) -> LineOffset {
    LineOffset::fraction(v / 100.0)
}

#[test]
fn appending_to_a_clone_preserves_the_shared_stop_list() {
    let base = Gradient::linear(Side::Right).stop(RED);
    let branch = base.clone();
    assert!(Arc::ptr_eq(&base.items, &branch.items));

    let branch = branch.hint(px(1.0)).stop_between(BLUE, 2.0, 3.0);
    let stop = |color: Color, at| Item::Stop {
        color: color.into(),
        at,
    };
    let expected = [
        stop(RED, None),
        Item::Hint(px(1.0)),
        stop(BLUE, Some(px(2.0))),
        stop(BLUE, Some(px(3.0))),
    ];
    assert_eq!(base.items(), &expected[..1]);
    assert_eq!(branch.items(), &expected);
    assert_eq!(branch, base.with_items(expected));
}

#[test]
fn unique_appends_reuse_the_stop_buffer() {
    let mut gradient = Gradient::linear(Side::Right).stop(RED);
    Arc::get_mut(&mut gradient.items).unwrap().reserve(128);
    let buffer = gradient.items().as_ptr();
    for i in 0..128_u16 {
        gradient = gradient.stop_at(BLUE, px(f32::from(i)));
        assert_eq!(gradient.items().as_ptr(), buffer);
    }
    assert_eq!(gradient.items().len(), 129);
}

/// The fixed-up stop positions on the line of a gradient `to bottom` over
/// a box `length` tall (a line exactly `length` long).
fn positions(gradient: &Gradient, length: f32) -> Vec<f32> {
    // Positions are resolved in `f64` from `f32` lengths (a fraction like
    // 0.2 is not exact): narrowed back, they are what was authored.
    let resolved = gradient.resolve(Size::new(10.0, length)).unwrap();
    let mut out: Vec<f32> = resolved
        .pairs
        .iter()
        .map(|pair| pair.start as f32)
        .collect();
    out.push(resolved.pairs.last().map_or(0.0, |pair| pair.end as f32));
    out
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

/// CSS Images 4 §3.5.3: the seven fix-up examples, verbatim, on a line
/// 200 px long. Exact: every position is a sum of representable values.
#[test]
fn fix_up_follows_the_seven_spec_examples() {
    let down = || Gradient::linear(Side::Bottom);
    let cases: [(Gradient, Vec<f32>); 7] = [
        (
            down().stop(RED).stop_at(WHITE, pct(20.0)).stop(BLUE),
            vec![0.0, 40.0, 200.0],
        ),
        (
            down()
                .stop_at(RED, pct(40.0))
                .stop(WHITE)
                .stop(BLACK)
                .stop(BLUE),
            vec![80.0, 120.0, 160.0, 200.0],
        ),
        (
            down().stop_at(RED, pct(-50.0)).stop(WHITE).stop(BLUE),
            vec![-100.0, 50.0, 200.0],
        ),
        (
            down().stop_at(RED, px(-50.0)).stop(WHITE).stop(BLUE),
            vec![-50.0, 75.0, 200.0],
        ),
        (
            down()
                .stop_at(RED, px(20.0))
                .stop_at(WHITE, px(0.0))
                .stop_at(BLUE, px(40.0)),
            vec![20.0, 20.0, 40.0],
        ),
        (
            down()
                .stop(RED)
                .stop_at(WHITE, pct(-50.0))
                .stop_at(BLACK, pct(150.0))
                .stop(BLUE),
            vec![0.0, 0.0, 300.0, 300.0],
        ),
        (
            down()
                .stop_at(RED, px(80.0))
                .stop_at(WHITE, px(0.0))
                .stop(BLACK)
                .stop_at(BLUE, px(100.0)),
            vec![80.0, 80.0, 90.0, 100.0],
        ),
    ];
    for (i, (gradient, expected)) in cases.iter().enumerate() {
        assert_eq!(&positions(gradient, 200.0), expected, "example {}", i + 1);
    }
}

/// A hint bounds the run of omitted positions it ends, after the clamp
/// (as Chromium does; the spec's text is silent). Exact.
#[test]
fn hints_bound_implicit_stop_runs_after_clamping() {
    let gradient = Gradient::linear(Side::Bottom)
        .stop_at(RED, pct(40.0))
        .hint(pct(20.0))
        .stop(WHITE)
        .stop(BLACK)
        .hint(pct(70.0))
        .stop(WHITE)
        .stop(BLUE);
    assert_eq!(positions(&gradient, 100.0), [40.0, 50.0, 60.0, 85.0, 100.0]);
}

/// Images 3 §3.1.1: `abs(W sin A) + abs(H cos A)`, and `to top right` on
/// 200×100 makes the 50% stop meet the two other corners (within 1e-9:
/// `f64` trigonometry).
#[test]
fn the_linear_gradient_line_follows_css() {
    let size = Size::new(200.0, 100.0);
    for (angle, length) in [
        (0.0, 100.0),
        (90.0, 200.0),
        (180.0, 100.0),
        (45.0, 150.0 * std::f64::consts::SQRT_2),
    ] {
        let g = Gradient::linear(Degrees(angle)).stop(RED).stop(BLUE);
        let got = g.resolve(size).unwrap().line_length();
        assert!(close(got, length, 1e-9), "{angle}: {got}");
    }
    let r = Gradient::linear(Corner::TopRight)
        .stop(RED)
        .stop(WHITE)
        .stop(BLUE)
        .resolve(size)
        .unwrap();
    let g = r.geometry();
    let half = r.line_length() / 2.0;
    assert!(close(g.t([0.0, 0.0]), half, 1e-9));
    assert!(close(g.t([200.0, 100.0]), half, 1e-9));
    assert!(close(g.t([200.0, 0.0]), r.line_length(), 1e-9));
    assert!(close(g.t([0.0, 100.0]), 0.0, 1e-9));
    assert!(close(
        super::resolve::linear_angle(Corner::TopRight.into(), size),
        26.565_051_177_077_99,
        1e-9
    ));
}

/// Images 3 §3.2.1 extents, circle and ellipse, centre inside (within
/// 1e-9: `f64` square roots).
#[test]
#[allow(clippy::items_after_statements)]
fn radial_extents_follow_css() {
    let size = Size::new(200.0, 100.0);
    let at = Position::new(LengthPercentage::px(50.0), LengthPercentage::px(30.0));
    let ring = |shape: RadialShape| {
        Gradient::radial(shape.with_center(at.clone()))
            .stop(RED)
            .stop(BLUE)
            .resolve(size)
            .unwrap()
    };
    use Extent::{ClosestCorner, ClosestSide, FarthestCorner, FarthestSide};
    for (extent, r) in [
        (ClosestSide, 30.0),
        (FarthestSide, 150.0),
        (ClosestCorner, 50.0_f64.hypot(30.0)),
        (FarthestCorner, 150.0_f64.hypot(70.0)),
    ] {
        let got = ring(RadialShape::circle(CircleSize::Extent(extent))).line_length();
        assert!(close(got, r, 1e-9), "{extent:?}: {got}");
    }
    // Ellipses: sides per axis; corners keep the side aspect, ×√2.
    let e = ring(RadialShape::ellipse(EllipseSize::Extent(ClosestSide)));
    assert_eq!(e.line_length(), 50.0);
    assert_eq!(
        e.geometry(),
        Geometry::Radial {
            centre: [50.0, 30.0],
            ratio: 50.0 / 30.0
        }
    );
    let e = ring(RadialShape::ellipse(EllipseSize::Extent(FarthestCorner)));
    assert!(close(
        e.line_length(),
        150.0 * std::f64::consts::SQRT_2,
        1e-9
    ));
    // The closest-corner ellipse passes through the closest corner.
    let e = ring(RadialShape::ellipse(EllipseSize::Extent(ClosestCorner)));
    assert!(close(e.geometry().t([0.0, 0.0]), e.line_length(), 1e-9));
    // A circle's percentage is of the scaled diagonal.
    let c = ring(RadialShape::circle(CircleSize::Radius(
        LengthPercentage::fraction(1.0),
    )));
    assert!(close(
        c.line_length(),
        200.0_f64.hypot(100.0) / std::f64::consts::SQRT_2,
        1e-4
    ));
}

/// Images 3 §3.2.3, row by row of the design note's degenerate table.
#[test]
#[allow(clippy::items_after_statements)]
fn degenerate_radial_gradients_follow_css() {
    let size = Size::new(200.0, 100.0);
    let on_left = Position::new(LengthPercentage::px(0.0), LengthPercentage::px(30.0));
    let on_top = Position::new(LengthPercentage::px(50.0), LengthPercentage::px(0.0));
    let make = |shape: RadialShape| {
        Gradient::radial(shape)
            .stop_at(RED, px(10.0))
            .stop_at(BLUE, pct(100.0))
            .resolve(size)
            .unwrap()
    };
    use Extent::{ClosestCorner, ClosestSide, FarthestCorner, FarthestSide};
    // Circle on a side, closest-side: a tiny circle; % → 0, px kept.
    let c = make(RadialShape::circle(CircleSize::Extent(ClosestSide)).with_center(on_left.clone()));
    assert_eq!(c.line_length(), 0.0);
    assert!(matches!(c.geometry(), Geometry::Radial { ratio, .. } if ratio == 1.0));
    // Ellipse with zero width (closest-side, closest-corner on a left/right
    // line): t = |dx|.
    for extent in [ClosestSide, ClosestCorner] {
        let e =
            make(RadialShape::ellipse(EllipseSize::Extent(extent)).with_center(on_left.clone()));
        assert_eq!(
            e.geometry(),
            Geometry::ZeroWidth { centre_x: 0.0 },
            "{extent:?}"
        );
    }
    // Zero height, non-zero width: the last stop's colour.
    for extent in [ClosestSide, ClosestCorner] {
        let e = make(RadialShape::ellipse(EllipseSize::Extent(extent)).with_center(on_top.clone()));
        assert_eq!(e.geometry(), Geometry::Solid, "{extent:?}");
        assert!(e.is_solid());
        assert_eq!(e.sample(0.0, SRGB), [0.0, 0.0, 1.0, 1.0]);
    }
    // Farthest-* on an edge of a non-empty box is not degenerate.
    for extent in [FarthestSide, FarthestCorner] {
        let e =
            make(RadialShape::ellipse(EllipseSize::Extent(extent)).with_center(on_left.clone()));
        assert!(
            matches!(e.geometry(), Geometry::Radial { .. }),
            "{extent:?}"
        );
        let c = make(RadialShape::circle(CircleSize::Extent(extent)).with_center(on_left.clone()));
        assert!(
            matches!(c.geometry(), Geometry::Radial { .. }),
            "{extent:?}"
        );
    }
    // Explicit zero radii.
    let radii = |x: f32, y: f32| {
        make(RadialShape::ellipse(EllipseSize::Radii(
            LengthPercentage::px(x),
            LengthPercentage::px(y),
        )))
    };
    assert!(matches!(
        radii(0.0, 20.0).geometry(),
        Geometry::ZeroWidth { .. }
    ));
    assert!(
        matches!(radii(0.0, 0.0).geometry(), Geometry::ZeroWidth { .. }),
        "width first"
    );
    assert_eq!(radii(20.0, 0.0).geometry(), Geometry::Solid);
    // An empty box paints nothing.
    let empty = Gradient::radial(RadialShape::default())
        .stop(RED)
        .resolve(Size::new(0.0, 10.0))
        .unwrap();
    assert!(empty.is_empty());
    // Negative explicit radii are invalid.
    assert_eq!(
        Gradient::radial(RadialShape::circle(CircleSize::Radius(
            LengthPercentage::px(-1.0)
        )))
        .stop(RED)
        .resolve(size),
        Err(Invalid::Negative)
    );
}

/// Images 4 §3.3.2's `conic-gradient(red -50%, yellow 150%)`. The draft
/// says it is #f50 at 0° and #fa0 at 360°, but those are a third and two
/// thirds of the way from red to yellow, and 0% and 100% are a quarter and
/// three quarters of the way from −50% to 150%: the draft's numbers fit
/// `red -100%, yellow 200%`. The stop rules (and the draft's own radial
/// example, `red -50px, yellow 100px` → #f50 at the centre, a third) give
/// #f40 and #fb0, which is what is tested (sRGB, the legacy default).
#[test]
fn conic_stops_outside_the_turn_shape_its_colours() {
    let yellow = Color::from_rgb(1.0, 1.0, 0.0);
    let r = Gradient::conic(Degrees(0.0), Position::center())
        .stop_at(RED, pct(-50.0))
        .stop_at(yellow, pct(150.0))
        .resolve(Size::new(100.0, 100.0))
        .unwrap();
    let at = |t: f64| r.sample(t, SRGB).map(|c| (c * 255.0).round() as u8);
    assert_eq!(at(0.0), [255, 64, 0, 255]); // #f40
    assert_eq!(at(359.999), [255, 191, 0, 255]); // #fb0
    // 0° points up, angles turn clockwise (within 1e-9: `atan2`).
    let g = r.geometry();
    assert!(close(g.t([50.0, 0.0]), 0.0, 1e-9));
    assert!(close(g.t([100.0, 50.0]), 90.0, 1e-9));
    assert!(close(g.t([50.0, 100.0]), 180.0, 1e-9));
    assert!(close(g.t([0.0, 50.0]), 270.0, 1e-9));
}

/// Images 3 §3.3: zero distance between first and last stops renders the
/// evenly-spaced average; `red 0, white 0, blue 0` is rgb(75%, 50%, 75%)
/// (within 1e-6: `f32` colours).
#[test]
fn a_zero_period_repeating_gradient_is_its_average() {
    let r = Gradient::linear(Side::Right)
        .stop_at(RED, px(0.0))
        .stop_at(WHITE, px(0.0))
        .stop_at(BLUE, px(0.0))
        .with_repeating(true)
        .resolve(Size::new(100.0, 10.0))
        .unwrap();
    assert!(r.is_solid());
    let solid = r.sample(0.0, SRGB);
    for (got, want) in solid.iter().zip([0.75, 0.5, 0.75, 1.0]) {
        assert!(close(f64::from(*got), want, 1e-6), "{solid:?}");
    }
}

/// Images 3 §3.3: `repeating-linear-gradient(red 10px, blue 50px)` repeats
/// every 40 px from 10 px. Exact: whole periods.
#[test]
fn repeating_gradients_repeat_from_the_first_stop() {
    let r = Gradient::linear(Side::Right)
        .stop_at(RED, px(10.0))
        .stop_at(BLUE, px(50.0))
        .with_repeating(true)
        .resolve(Size::new(100.0, 10.0))
        .unwrap();
    assert_eq!(r.period(), Some(40.0));
    for t in [-30.0, 10.0, 50.0, 90.0] {
        assert_eq!(r.sample(t, SRGB), r.sample(10.0, SRGB), "{t}");
    }
    assert_eq!(r.sample(30.0, SRGB), r.sample(70.0, SRGB));
}

/// Images 4 §3.5.2: the halfway colour lands on the hint; a hint at 50%
/// is linear; the limits at the stops (within 1e-5: `powf` in `f64`,
/// rounded to `f32`).
#[test]
fn hints_place_the_halfway_colour() {
    let at = |hint: f32, t: f64| {
        Gradient::linear(Side::Right)
            .stop_at(BLACK, px(0.0))
            .hint(px(hint))
            .stop_at(WHITE, px(100.0))
            .with_interpolation(Interpolation::Rectangular(RectangularSpace::SrgbLinear))
            .resolve(Size::new(100.0, 10.0))
            .unwrap()
            .sample(t, LINEAR)[0]
    };
    assert!(close(f64::from(at(25.0, 25.0)), 0.5, 1e-5));
    assert!(close(f64::from(at(80.0, 80.0)), 0.5, 1e-5));
    assert!(close(f64::from(at(50.0, 30.0)), 0.3, 1e-5));
    assert_eq!(at(0.0, 0.001), 1.0);
    assert_eq!(at(100.0, 99.999), 0.0);
}

/// Equal positions are a hard stop (right-continuous), not a replacement.
#[test]
fn equal_positions_make_a_hard_stop() {
    let r = Gradient::linear(Side::Right)
        .stop_at(RED, pct(50.0))
        .stop_at(BLUE, pct(50.0))
        .resolve(Size::new(100.0, 10.0))
        .unwrap();
    assert_eq!(r.sample(49.999, SRGB), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(r.sample(50.0, SRGB), [0.0, 0.0, 1.0, 1.0]);
}

/// A legacy pair interpolates in sRGB by default; any modern colour
/// switches the default to Oklab.
#[test]
fn the_default_space_follows_css() {
    let legacy = Gradient::linear(Side::Right).stop(RED).stop(BLUE);
    assert_eq!(legacy.used_interpolation().0, ColorSpace::Srgb);
    let modern = legacy.clone().stop(
        StopColor::new(
            ColorSpace::Srgb,
            [Component::Value(0.0); 3],
            Component::Value(1.0),
        )
        .unwrap(),
    );
    assert_eq!(modern.used_interpolation().0, ColorSpace::Oklab);
}

#[test]
fn invalid_input_is_reported() {
    assert_eq!(
        Gradient::linear(Side::Right).resolve(Size::new(1.0, 1.0)),
        Err(Invalid::NoStops)
    );
    assert_eq!(
        Gradient::linear(Side::Right)
            .stop_at(RED, px(f32::NAN))
            .resolve(Size::new(1.0, 1.0)),
        Err(Invalid::NotFinite)
    );
}

/// The same `Resolved` serves both encodings: legacy mid-grey is 0.5
/// sRGB-encoded and its decoding, ~0.214, in linear light (within 1e-5:
/// the `f32` decode).
#[test]
fn one_resolution_samples_either_encoding() {
    let r = Gradient::linear(Side::Right)
        .stop(BLACK)
        .stop(WHITE)
        .resolve(Size::new(100.0, 10.0))
        .unwrap();
    assert_eq!(Encoding::default(), Encoding::Linear);
    assert!(close(
        f64::from(r.sample(50.0, LINEAR)[0]),
        0.214_041_14,
        1e-5
    ));
    assert!(close(f64::from(r.sample(50.0, SRGB)[0]), 0.5, 1e-5));
}

/// A point just before a repeating gradient's first stop is the end of the
/// previous period, never its start; whole periods land on the start. A
/// hard stop at the end does not make the end the colour after it.
#[test]
fn a_repeating_gradient_wraps_just_before_its_seam() {
    let r = Gradient::linear(Side::Right)
        .stop_at(RED, px(0.0))
        .stop_at(BLUE, px(10.0))
        .with_repeating(true)
        .resolve(Size::new(100.0, 10.0))
        .unwrap();
    // 1e-10 before the seam is 1e-11 of the way back from blue: within
    // 1e-9 of it (far below a level), and nowhere near red.
    let before = r.sample(-1e-10, SRGB);
    assert!(
        before
            .iter()
            .zip([0.0, 0.0, 1.0, 1.0])
            .all(|(a, b)| (a - b).abs() <= 1e-9),
        "{before:?}"
    );
    assert_eq!(r.sample(0.0, SRGB), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(r.sample(10.0, SRGB), [1.0, 0.0, 0.0, 1.0]);

    let hard_end = Gradient::linear(Side::Right)
        .stop_at(RED, px(0.0))
        .stop_at(BLUE, px(10.0))
        .stop_at(GREEN, px(10.0))
        .with_repeating(true)
        .resolve(Size::new(100.0, 10.0))
        .unwrap();
    // Blue (the colour before the hard stop) within 1e-9, as above.
    let before = hard_end.sample(-1e-10, SRGB);
    assert!(
        before
            .iter()
            .zip([0.0, 0.0, 1.0, 1.0])
            .all(|(a, b)| (a - b).abs() <= 1e-9),
        "{before:?}"
    );
    assert_eq!(hard_end.sample(0.0, SRGB), [1.0, 0.0, 0.0, 1.0]);

    // A conic angle just below 0° wraps into [0, 360).
    let conic = Gradient::conic(Degrees(-1e-10), Position::center())
        .stop_at(RED, LineOffset::deg(0.0))
        .stop_at(BLUE, LineOffset::deg(360.0))
        .resolve(Size::new(100.0, 100.0))
        .unwrap();
    let t = conic.geometry().t([50.0 - 1e-10, 0.0]);
    assert!((0.0..360.0).contains(&t), "{t}");
}

/// A period of 1e8 px with its first stop in the box: everything before
/// the seam is the previous period's end (opaque blue), the ramps after it
/// are the authored ones. Exact (the sample is `f64` throughout).
#[test]
fn a_huge_period_keeps_the_colour_before_its_seam() {
    let r = Gradient::linear(Side::Right)
        .stop_at(RED, px(52.0))
        .stop_at(GREEN, px(56.0))
        .stop_at(BLUE, px(60.0))
        .stop_at(BLUE, px(52.0 + 1e8))
        .with_repeating(true)
        .resolve(Size::new(96.0, 4.0))
        .unwrap();
    for encoding in [LINEAR, SRGB] {
        for x in (0..52).chain(60..96) {
            let c = r.sample_at([f64::from(x) + 0.5, 2.0], encoding);
            assert_eq!(c, [0.0, 0.0, 1.0, 1.0], "{encoding:?} x = {x}");
        }
        let c = r.sample_at([53.5, 2.0], encoding);
        assert!(c[0] > 0.0 && c[1] > 0.0 && c[2] == 0.0, "{c:?}");
    }
}

/// Extreme ellipse ratios: one past `f32` is the last colour; its inverse
/// a zero-width band. A centre past `f32` is invalid.
#[test]
fn extreme_radial_axis_ratios_and_overflowing_centre_are_safe() {
    let size = Size::new(100.0, 100.0);
    let ellipse = |x: f32, y: f32| {
        Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
            LengthPercentage::px(x),
            LengthPercentage::px(y),
        )))
        .stop(RED)
        .stop(BLUE)
        .resolve(size)
        .unwrap()
    };
    let wide = ellipse(1e20, 1e-20);
    assert_eq!(wide.geometry(), Geometry::Solid);
    assert_eq!(wide.sample(0.0, SRGB), [0.0, 0.0, 1.0, 1.0]);
    let tall = ellipse(1e-20, 1e20);
    assert!(
        matches!(tall.geometry(), Geometry::ZeroWidth { .. }),
        "{:?}",
        tall.geometry()
    );
    let huge_center = Position::new(
        LengthPercentage::px(f32::MAX) + LengthPercentage::fraction(1.0),
        LengthPercentage::px(0.0),
    );
    let err = Gradient::radial(RadialShape::default().with_center(huge_center))
        .stop(RED)
        .stop(BLUE)
        .resolve(Size::new(f32::MAX, 10.0));
    assert_eq!(err, Err(Invalid::NotFinite));
}

/// A zero-height ellipse draws infinitely dense rings: a repeating one is
/// the average of a period (Images 3 §3.3), even one past `f32` (`f64`
/// holds it). Exact: red and blue average to halves.
#[test]
fn zero_height_repeating_gradient_with_a_huge_period_is_its_average() {
    let r = Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
        LengthPercentage::px(10.0),
        LengthPercentage::px(0.0),
    )))
    .stop_at(RED, px(-f32::MAX))
    .stop_at(BLUE, px(f32::MAX))
    .with_repeating(true)
    .resolve(Size::new(100.0, 100.0))
    .unwrap();
    assert_eq!(r.geometry(), Geometry::Solid);
    assert_eq!(r.sample(0.0, SRGB), [0.5, 0.0, 0.5, 1.0]);
}

#[test]
fn line_offset_explicit_unit_constructors() {
    assert_eq!(
        LineOffset::px(24.0),
        LineOffset::from(LengthPercentage::px(24.0))
    );
    assert_eq!(LineOffset::percent(50.0), LineOffset::fraction(0.5));
    assert_eq!(LineOffset::deg(90.0), LineOffset::from(Degrees(90.0)));
}

/// A small deterministic generator for the property tests.
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub(super) fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub(super) fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub(super) fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize]
    }
}

/// Extreme finite inputs (positions, sizes, angles, hints at the edge of
/// `f32`) never panic, and never sample to a NaN or an infinity.
#[test]
fn extreme_finite_inputs_stay_finite() {
    let extremes = [
        0.0,
        1e-38,
        -1e-38,
        1e-30,
        1.0,
        -1.0,
        1e19,
        -1e19,
        1e30,
        -1e30,
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
    ];
    let mut rng = Rng::new(8);
    for case in 0..3000 {
        let mut g = match rng.below(3) {
            0 => Gradient::linear(Degrees(rng.pick(&extremes))),
            1 => Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
                LengthPercentage::px(rng.pick(&extremes).abs()),
                LengthPercentage::fraction(rng.pick(&extremes).abs()),
            ))),
            _ => Gradient::conic(
                Degrees(rng.pick(&extremes)),
                Position::new(rng.pick(&extremes), rng.pick(&extremes)),
            ),
        };
        let conic = matches!(g.shape(), Shape::Conic { .. });
        for _ in 0..=rng.below(4) {
            let color = Color::from_rgb(rng.unit(), rng.unit(), rng.unit());
            let at = rng.pick(&extremes);
            g = match (rng.below(2), conic) {
                (0, false) => g.stop_at(color, px(at)),
                (0, true) => g.stop_at(color, LineOffset::deg(at)),
                _ => g.stop_at(color, LineOffset::fraction(at)),
            };
            if rng.below(3) == 0 {
                g = g.hint(LineOffset::fraction(
                    rng.pick(&[0.0, 1.0, 1e-30, 0.999_999, 2.0, -1.0]),
                ));
            }
        }
        g = g.with_repeating(rng.below(2) == 0);
        let size = Size::new(
            rng.pick(&[1.0, 100.0, 1e30, f32::MAX]),
            rng.pick(&[1.0, 50.0, 1e19]),
        );
        let Ok(resolved) = g.resolve(size) else {
            continue;
        };
        for encoding in [LINEAR, SRGB] {
            let ramp = resolved.baked_ramp(encoding);
            assert!(
                ramp.segments
                    .iter()
                    .all(|s| s.c0.iter().chain(&s.c1).all(|v| v.is_finite())),
                "case {case}: {g:?}"
            );
            for _ in 0..4 {
                let p = [rng.pick(&extremes), rng.pick(&extremes)].map(f64::from);
                let value = resolved.sample_at(p, encoding);
                assert!(
                    value.iter().all(|v| v.is_finite()),
                    "case {case}: {g:?} at {p:?}: {value:?}"
                );
            }
        }
    }
}
