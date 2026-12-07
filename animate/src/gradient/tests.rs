//! Resolution and filtering against CSS Images 3/4's own worked examples.

use super::*;
use iced_core::{Color, Degrees, Size};

const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const WHITE: Color = Color::WHITE;
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);
const BLACK: Color = Color::BLACK;

fn px(v: f32) -> LineOffset {
    LineOffset::amount(v)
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
        gradient = gradient.stop_at(BLUE, f32::from(i));
        assert_eq!(gradient.items().as_ptr(), buffer);
    }
    assert_eq!(gradient.items().len(), 129);
}

fn positions(gradient: &Gradient, length: f32) -> Vec<f32> {
    // A linear gradient `to bottom` over a box `length` tall: the line is
    // exactly `length` long. Segments are measured from the first stop;
    // `origin_t` places them on the line as CSS does.
    let resolved = gradient.resolve(Size::new(10.0, length)).unwrap();
    let segments = resolved.segments();
    let on_line = |t: f32| (f64::from(t) + resolved.origin_t()) as f32;
    let mut out: Vec<f32> = segments.iter().map(|s| on_line(s.start)).collect();
    out.push(segments.last().map_or(0.0, |s| on_line(s.end)));
    out
}

fn close(a: f32, b: f32, tolerance: f32) -> bool {
    (a - b).abs() <= tolerance
}

/// CSS Images 4 §3.5.3: the seven fix-up examples, verbatim, on a line
/// 200 px long.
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
/// 200×100 makes the 50% stop meet the two other corners.
#[test]
fn the_linear_gradient_line_follows_css() {
    let size = Size::new(200.0, 100.0);
    for (angle, length) in [
        (0.0, 100.0),
        (90.0, 200.0),
        (180.0, 100.0),
        (45.0, 212.132_03),
    ] {
        let g = Gradient::linear(Degrees(angle)).stop(RED).stop(BLUE);
        assert!(
            close(g.resolve(size).unwrap().line_length(), length, 1e-3),
            "{angle}"
        );
    }
    let g = Gradient::linear(Corner::TopRight)
        .stop(RED)
        .stop(WHITE)
        .stop(BLUE);
    let r = g.resolve(size).unwrap();
    let field = r.field();
    // The other two corners are at 50%; the named corner at 100%.
    assert!(close(field.t([0.0, 0.0]), r.line_length() / 2.0, 1e-3));
    assert!(close(field.t([200.0, 100.0]), r.line_length() / 2.0, 1e-3));
    assert!(close(field.t([200.0, 0.0]), r.line_length(), 1e-3));
    assert!(close(field.t([0.0, 100.0]), 0.0, 1e-3));
    assert!(close(
        super::resolve::linear_angle(Corner::TopRight.into(), size) as f32,
        26.565_05,
        1e-4
    ));
}

/// Images 3 §3.2.1 extents, circle and ellipse, centre inside.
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
        (ClosestCorner, 50.0_f32.hypot(30.0)),
        (FarthestCorner, 150.0_f32.hypot(70.0)),
    ] {
        assert!(close(
            ring(RadialShape::circle(CircleSize::Extent(extent))).line_length(),
            r,
            1e-3
        ));
    }
    // Ellipses: sides per axis; corners keep the side aspect, ×√2.
    let e = ring(RadialShape::ellipse(EllipseSize::Extent(ClosestSide)));
    assert!(close(e.line_length(), 50.0, 1e-4));
    assert_eq!(
        e.field(),
        Field::Radial {
            centre: [50.0, 30.0],
            ratio: 50.0 / 30.0
        }
    );
    let e = ring(RadialShape::ellipse(EllipseSize::Extent(FarthestCorner)));
    assert!(close(
        e.line_length(),
        150.0 * std::f32::consts::SQRT_2,
        1e-3
    ));
    // The closest-corner ellipse passes through the closest corner.
    let e = ring(RadialShape::ellipse(EllipseSize::Extent(ClosestCorner)));
    assert!(close(e.field().t([0.0, 0.0]), e.line_length(), 1e-3));
    // A circle's percentage is of the scaled diagonal.
    let c = ring(RadialShape::circle(CircleSize::Radius(
        LengthPercentage::fraction(1.0),
    )));
    assert!(close(
        c.line_length(),
        (200.0_f32.hypot(100.0)) / std::f32::consts::SQRT_2,
        1e-3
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
    assert!(matches!(c.field(), Field::Radial { ratio, .. } if ratio == 1.0));
    // Ellipse with zero width (closest-side, closest-corner on a left/right
    // line): t = |dx|.
    for extent in [ClosestSide, ClosestCorner] {
        let e =
            make(RadialShape::ellipse(EllipseSize::Extent(extent)).with_center(on_left.clone()));
        assert_eq!(e.field(), Field::ZeroWidth { centre: 0.0 }, "{extent:?}");
    }
    // Zero height, non-zero width: the last stop's colour.
    for extent in [ClosestSide, ClosestCorner] {
        let e = make(RadialShape::ellipse(EllipseSize::Extent(extent)).with_center(on_top.clone()));
        assert_eq!(e.field(), Field::Solid, "{extent:?}");
        assert_eq!(e.solid(), Some(e.sample(1e9)));
    }
    // Farthest-* on an edge of a non-empty box is not degenerate.
    for extent in [FarthestSide, FarthestCorner] {
        let e =
            make(RadialShape::ellipse(EllipseSize::Extent(extent)).with_center(on_left.clone()));
        assert!(matches!(e.field(), Field::Radial { .. }), "{extent:?}");
        let c = make(RadialShape::circle(CircleSize::Extent(extent)).with_center(on_left.clone()));
        assert!(matches!(c.field(), Field::Radial { .. }), "{extent:?}");
    }
    // Explicit zero radii.
    let e = make(RadialShape::ellipse(EllipseSize::Radii(
        0.0.into(),
        20.0.into(),
    )));
    assert!(matches!(e.field(), Field::ZeroWidth { .. }));
    let e = make(RadialShape::ellipse(EllipseSize::Radii(
        0.0.into(),
        0.0.into(),
    )));
    assert!(matches!(e.field(), Field::ZeroWidth { .. }), "width first");
    let e = make(RadialShape::ellipse(EllipseSize::Radii(
        20.0.into(),
        0.0.into(),
    )));
    assert_eq!(e.field(), Field::Solid);
    // An empty box paints nothing.
    let empty = Gradient::radial(RadialShape::default())
        .stop(RED)
        .resolve(Size::new(0.0, 10.0))
        .unwrap();
    assert!(empty.is_empty());
    // Negative explicit radii are invalid.
    assert_eq!(
        Gradient::radial(RadialShape::circle(CircleSize::Radius((-1.0).into())))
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
    let g = Gradient::conic(Degrees(0.0), Position::center())
        .stop_at(RED, pct(-50.0))
        .stop_at(yellow, pct(150.0));
    let r = g
        .resolve_for(Size::new(100.0, 100.0), Encoding::Srgb)
        .unwrap();
    let at = |t: f32| r.sample(t).map(|c| (c * 255.0).round() as u8);
    assert_eq!(at(0.0), [255, 64, 0, 255]); // #f40
    assert_eq!(at(359.999), [255, 191, 0, 255]); // #fb0
    // 0° points up, angles turn clockwise.
    let f = r.field();
    assert!(close(f.t([50.0, 0.0]), 0.0, 1e-3));
    assert!(close(f.t([100.0, 50.0]), 90.0, 1e-3));
    assert!(close(f.t([50.0, 100.0]), 180.0, 1e-3));
    assert!(close(f.t([0.0, 50.0]), 270.0, 1e-3));
}

/// Images 3 §3.3: zero distance between first and last stops renders the
/// evenly-spaced average; `red 0, white 0, blue 0` is rgb(75%, 50%, 75%).
#[test]
fn a_zero_period_repeating_gradient_is_its_average() {
    let g = Gradient::linear(Side::Right)
        .stop_at(RED, px(0.0))
        .stop_at(WHITE, px(0.0))
        .stop_at(BLUE, px(0.0))
        .with_repeating(true);
    let r = g
        .resolve_for(Size::new(100.0, 10.0), Encoding::Srgb)
        .unwrap();
    let solid = r.solid().unwrap();
    for (got, want) in solid.iter().zip([0.75, 0.5, 0.75, 1.0]) {
        assert!(close(*got, want, 1e-6), "{solid:?}");
    }
}

/// Images 3 §3.3: `repeating-linear-gradient(red 10px, blue 50px)` repeats
/// every 40 px from 10 px.
#[test]
fn repeating_gradients_repeat_from_the_first_stop() {
    let g = Gradient::linear(Side::Right)
        .stop_at(RED, px(10.0))
        .stop_at(BLUE, px(50.0))
        .with_repeating(true);
    let r = g.resolve(Size::new(100.0, 10.0)).unwrap();
    assert_eq!(r.period(), Some(40.0));
    for t in [-30.0, 10.0, 50.0, 90.0] {
        assert_eq!(r.sample(t), r.sample(10.0), "{t}");
    }
    assert_eq!(r.sample(30.0), r.sample(70.0));
}

/// Images 4 §3.5.2: the halfway colour lands on the hint; a hint at 50%
/// is linear; the limits at the stops.
#[test]
fn hints_place_the_halfway_colour() {
    let at = |hint: f32, t: f32| {
        Gradient::linear(Side::Right)
            .stop_at(BLACK, px(0.0))
            .hint(px(hint))
            .stop_at(WHITE, px(100.0))
            .with_interpolation(Interpolation::Rectangular(RectangularSpace::SrgbLinear))
            .resolve_for(Size::new(100.0, 10.0), Encoding::Linear)
            .unwrap()
            .sample(t)[0]
    };
    assert!(close(at(25.0, 25.0), 0.5, 1e-5));
    assert!(close(at(80.0, 80.0), 0.5, 1e-5));
    assert!(close(at(50.0, 30.0), 0.3, 1e-5));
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
    // `t` from the first stop, at 50%.
    assert_eq!(r.origin_t(), 50.0);
    assert_eq!(r.sample(-0.001), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(r.sample(0.0), [0.0, 0.0, 1.0, 1.0]);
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

/// The filter: a box filter over a pixel straddling a hard stop gives the
/// covered shares of each colour.
#[test]
fn a_pixel_over_a_hard_stop_averages_both_sides() {
    let r = Gradient::linear(Side::Right)
        .stop_at(RED, pct(50.0))
        .stop_at(BLUE, pct(50.0))
        .resolve(Size::new(100.0, 10.0))
        .unwrap();
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    let c = r.pixel([50.25, 5.0], identity);
    assert!(close(c[0], 0.25, 1e-5) && close(c[2], 0.75, 1e-5), "{c:?}");
    // A pixel wholly inside one side is that colour.
    assert_eq!(r.pixel([20.0, 5.0], identity), [1.0, 0.0, 0.0, 1.0]);
}

/// A rotated or anisotropic footprint (a trapezoid of t) integrates exactly
/// for a linear ramp in sRGB: the average of a linear function is its
/// centre value.
#[test]
fn a_linear_ramp_filters_to_its_centre_value_for_any_footprint() {
    let r = Gradient::linear(Side::Right)
        .stop_at(BLACK, px(0.0))
        .stop_at(WHITE, px(100.0))
        .resolve_for(Size::new(100.0, 10.0), Encoding::Srgb)
        .unwrap();
    for jacobian in [
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.7, 0.7], [-0.7, 0.7]],
        [[3.0, 0.0], [0.0, 0.2]],
        [[2.0, 1.0], [0.5, -4.0]],
    ] {
        let c = r.pixel([40.0, 5.0], jacobian);
        // f32 rounding of the interval ends at u ≈ 40: ~1e-5, a few
        // thousandths of a byte.
        assert!(
            close(c[0], 0.4, 2e-5) && close(c[3], 1.0, 2e-5),
            "{jacobian:?}: {c:?}"
        );
    }
}

/// A minified repeating gradient converges to the period's average.
#[test]
fn a_minified_repeating_gradient_is_its_average() {
    let r = Gradient::linear(Side::Right)
        .stop_at(RED, px(0.0))
        .stop_at(BLUE, px(2.0))
        .with_repeating(true)
        .resolve_for(Size::new(100.0, 10.0), Encoding::Srgb)
        .unwrap();
    // A pixel 200 periods wide.
    let c = r.pixel([50.0, 5.0], [[400.0, 0.0], [0.0, 1.0]]);
    let average = super::resolve::average(&r);
    for i in 0..4 {
        assert!(close(c[i], average[i], 1e-4), "{c:?} vs {average:?}");
    }
    assert!(close(average[0], 0.5, 1e-5) && close(average[2], 0.5, 1e-5));
}

/// The conic centre: a pixel on it averages the whole turn.
#[test]
fn a_pixel_on_a_conic_centre_is_the_turns_average() {
    let r = Gradient::conic(Degrees(0.0), Position::center())
        .stop(BLACK)
        .stop(WHITE)
        .resolve_for(Size::new(100.0, 100.0), Encoding::Srgb)
        .unwrap();
    let c = r.pixel([50.0, 50.0], [[1.0, 0.0], [0.0, 1.0]]);
    assert!(close(c[0], 0.5, 0.02), "{c:?}");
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

/// Review finding 7: a steep hint across a whole one-pixel segment is box
/// filtered to the segment's exact average (its moments), within a
/// quarter step.
#[test]
fn a_steep_hint_filters_to_the_exact_average() {
    for hint in [0.97, 0.95, 0.03, 0.5, 0.999, 0.001] {
        let g = Gradient::linear(Side::Right)
            .stop(BLACK)
            .hint(LineOffset::fraction(hint))
            .stop(WHITE);
        let resolved = g.resolve(Size::new(1.0, 1.0)).unwrap();
        // The exact box average over the pixel: a fine midpoint sum.
        let n = 200_000;
        let mut exact = 0.0_f64;
        for i in 0..n {
            exact += f64::from(resolved.sample((i as f32 + 0.5) / n as f32)[0]);
        }
        exact /= f64::from(n);
        let drawn = resolved.pixel([0.5, 0.5], [[1.0, 0.0], [0.0, 1.0]])[0];
        assert!(
            (f64::from(drawn) - exact).abs() < 0.25 / 255.0,
            "hint {hint}: {drawn} vs {exact}"
        );
    }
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

/// Review finding 8's class: extreme finite inputs — positions, sizes,
/// angles, hints, weights at the edge of `f32` — never panic and never let
/// a NaN or an infinity reach quantisation.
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
                crate::values::LengthPercentage::px(rng.pick(&extremes).abs()),
                crate::values::LengthPercentage::fraction(rng.pick(&extremes).abs()),
            ))),
            _ => Gradient::conic(
                Degrees(rng.pick(&extremes)),
                Position::new(rng.pick(&extremes), rng.pick(&extremes)),
            ),
        };
        for _ in 0..=rng.below(4) {
            g = if rng.below(2) == 0 {
                g.stop_at(
                    Color::from_rgb(rng.unit(), rng.unit(), rng.unit()),
                    rng.pick(&extremes),
                )
            } else {
                g.stop_at(
                    Color::from_rgb(rng.unit(), rng.unit(), rng.unit()),
                    LineOffset::fraction(rng.pick(&extremes)),
                )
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
        for _ in 0..4 {
            let p = [rng.pick(&extremes), rng.pick(&extremes)];
            let s = rng.pick(&[1.0, 1e-30, 1e30, f32::MAX]);
            let value = resolved.pixel(p, [[s, 0.0], [0.0, s]]);
            assert!(
                value.iter().all(|v| v.is_finite()),
                "case {case}: {g:?} at {p:?} scale {s}: {value:?}"
            );
            for storage in [
                crate::dither::Storage::AsComputed,
                crate::dither::Storage::Srgb,
            ] {
                let _ = crate::dither::quantise(value, Some([0.5; 4]), storage);
            }
        }
    }
}

/// Review finding 5: a footprint far larger than the line, with finite
/// but large Jacobians, is the trapezoid-weighted pads (here half black,
/// half white), not zero: the filter's weights are formed so they neither
/// overflow nor underflow.
#[test]
fn a_huge_footprint_is_the_weighted_pads() {
    let g = Gradient::linear(Degrees(45.0)).stop(BLACK).stop(WHITE);
    let resolved = g.resolve(Size::new(1.0, 1.0)).unwrap();
    for scale in [1e6_f32, 1e12, 1e20, 1e23, 1e30, 1e36] {
        let value = resolved.pixel([0.5, 0.5], [[scale, 0.0], [0.0, scale]]);
        for (c, expected) in [0.5, 0.5, 0.5, 1.0].iter().enumerate() {
            assert!(
                (value[c] - expected).abs() < 1e-3,
                "scale {scale}: {value:?}"
            );
        }
    }
}

/// The trapezoid's mass below `x` (f64): the box filter of a pixel whose
/// footprint along the line has half-widths `alpha`, `beta` (absolute
/// values), centred at 0.
fn trapezoid_cdf(x: f64, alpha: f64, beta: f64) -> f64 {
    let (a, b) = (alpha.max(beta), alpha.min(beta));
    if b < 1e-4 * a {
        return ((x + 0.5 * a) / a).clamp(0.0, 1.0);
    }
    let (outer, inner) = (f64::midpoint(a, b), 0.5 * (a - b));
    let k = 1.0 / (a * b);
    if x <= -outer {
        0.0
    } else if x <= -inner {
        0.5 * k * (x + outer).powi(2)
    } else if x <= inner {
        0.5 * k * b * b + (x + inner) / a
    } else if x <= outer {
        1.0 - 0.5 * k * (outer - x).powi(2)
    } else {
        1.0
    }
}

/// The class of finding 5 with expected values: Jacobians from tiny to
/// huge, isotropic and not, on random gradients. A footprint far wider than
/// a repeating gradient's period or a conic turn gives the average colour;
/// far wider than a non-repeating line, the pads either side by the
/// trapezoid's mass; a tiny one, the colour at the centre.
#[test]
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_lossless,
    clippy::items_after_statements
)] // a property test, written out
fn footprints_reach_their_limits() {
    let mut rng = Rng::new(55);
    let mut checked = 0;
    for case in 0..2000 {
        let colors: Vec<Color> = (0..2 + rng.below(3))
            .map(|_| Color::from_rgba(rng.unit(), rng.unit(), rng.unit(), 0.2 + 0.8 * rng.unit()))
            .collect();
        let mut g = match rng.below(3) {
            0 => Gradient::linear(Degrees(rng.unit() * 360.0)),
            1 => Gradient::radial(RadialShape::default()),
            _ => Gradient::conic(Degrees(rng.unit() * 90.0), Position::center()),
        };
        for (i, c) in colors.iter().enumerate() {
            g = g.stop_at(
                *c,
                LineOffset::fraction(i as f32 / (colors.len() - 1) as f32),
            );
        }
        let repeating = rng.below(2) == 0;
        g = g.with_repeating(repeating);
        let size = Size::new(1.0 + rng.unit() * 50.0, 1.0 + rng.unit() * 50.0);
        let resolved = g.resolve(size).unwrap();
        if resolved.solid.is_some() {
            continue;
        }
        let p = [rng.unit() * size.width, rng.unit() * size.height];
        // Away from a radial or conic centre (subdivided there).
        if resolved
            .field
            .singular_distance(p)
            .is_some_and(|d| d < 1e-3)
        {
            continue;
        }
        let s = resolved.field.t(p);
        let grad = resolved.field.gradient(p);
        // Huge.
        let (sx, sy) = (
            rng.pick(&[1e8_f32, 1e15, 1e23, 1e30, 1e36]),
            rng.pick(&[1e8_f32, 1e15, 1e23, 1e30, 1e36]),
        );
        // A conic footprint's angular coverage is resolved to `f32`'s
        // angle (about 3·10⁻⁵°): a rectangle 10³ times longer than wide
        // and more, seen from inside, turns through its corners within
        // that, so only aspects up to 10² are checked against the limit.
        if resolved.field.is_conic() && (sx / sy).max(sy / sx) > 100.0 {
            continue;
        }
        let jacobian = [[sx, 0.0], [0.0, sy]];
        let value = resolved.pixel(p, jacobian);
        let alpha = f64::from(grad[0]) * f64::from(sx);
        let beta = f64::from(grad[1]) * f64::from(sy);
        let expected: [f32; 4] = if matches!(
            resolved.field,
            Field::Radial { .. } | Field::ZeroWidth { .. }
        ) && resolved.period.is_none()
        {
            // Past the last stop all but everywhere under the footprint.
            resolved.after
        } else if resolved.field.is_conic() {
            // The rectangle's angular coverage from (all but) its centre.
            // Around 0° and 180° the side met is a horizontal one, where
            // ½r²·dθ = ½h_y²·d(tan θ); around 90° and 270° a vertical
            // one, ½h_x²·d(cot θ): uniform in tan θ over (−h_x/h_y, h_x/h_y),
            // and in cot θ over (−h_y/h_x, h_y/h_x), each region of area
            // h_x·h_y. So the mean over the four, each sampled evenly in its
            // own variable (exact however thin the rectangle).
            let ratio = f64::from(sx) / f64::from(sy);
            let steps = 20_000;
            let mut sum = [0.0_f64; 4];
            for k in 0..steps {
                let u = (k as f64 + 0.5) / steps as f64 * 2.0 - 1.0;
                // From the top (0°) clockwise: around 0° and 180° the
                // horizontal sides (θ = atan(u·ratio)), around 90° and 270°
                // the vertical ones (θ = 90° − atan(u/ratio)).
                let near_top = (u * ratio).atan().to_degrees();
                let near_right = 90.0 - (u / ratio).atan().to_degrees();
                let from = match resolved.field {
                    Field::Conic { from, .. } => f64::from(from),
                    _ => 0.0,
                };
                for theta in [near_top, near_top + 180.0, near_right, near_right + 180.0] {
                    let c = resolved.sample((theta - from).rem_euclid(360.0) as f32);
                    for i in 0..4 {
                        sum[i] += f64::from(c[i]);
                    }
                }
            }
            sum.map(|v| (v / (4.0 * steps as f64)) as f32)
        } else if resolved.period.is_some() {
            crate::gradient::resolve::average(&resolved)
        } else {
            let first = f64::from(resolved.segments[0].start);
            let last = f64::from(resolved.segments.last().unwrap().end);
            let below = trapezoid_cdf(first - f64::from(s), alpha.abs(), beta.abs());
            let above = 1.0 - trapezoid_cdf(last - f64::from(s), alpha.abs(), beta.abs());
            [0, 1, 2, 3].map(|c| {
                (f64::from(resolved.before[c]) * below + f64::from(resolved.after[c]) * above)
                    as f32
            })
        };
        // A footprint along a direction the gradient barely varies in is
        // not "far wider than the line": only when it is.
        if (alpha.abs().max(beta.abs())) < 1e6 * f64::from(resolved.line_length().max(1.0)) {
            continue;
        }
        for c in 0..4 {
            assert!(
                (value[c] - expected[c]).abs() < 2e-3,
                "case {case}: {g:?} at {p:?}, J {sx}, {sy}: {value:?} vs {expected:?}"
            );
        }
        // Tiny: the centre's colour.
        let tiny = resolved.pixel(p, [[1e-30, 0.0], [0.0, 1e-30]]);
        let centre = resolved.sample(s);
        for c in 0..4 {
            assert!(
                (tiny[c] - centre[c]).abs() < 1e-5,
                "case {case}: tiny {tiny:?} vs {centre:?}"
            );
        }
        checked += 1;
    }
    assert!(checked > 500, "{checked}");
}

// ---- review round 4: filter accuracy ----------------------------------------

/// Review finding 1: a red-to-red HSL gradient the longer way round is a
/// whole hue turn; the middle footprint of a 2×1 box is its average over
/// [0.5, 1.5], [0.0833, 0.6667, 0.6667, 1] (the reviewer's reference, and
/// the f64 integral of the decoded colour).
#[test]
fn a_decoded_colour_turn_is_integrated_accurately() {
    let g = Gradient::linear(Side::Right)
        .with_interpolation(Interpolation::Polar(PolarSpace::Hsl, HueMethod::Longer))
        .stop(RED)
        .stop(RED);
    let resolved = g.resolve_for(Size::new(2.0, 1.0), Encoding::Srgb).unwrap();
    let value = resolved.pixel([1.0, 0.5], [[1.0, 0.0], [0.0, 1.0]]);
    let expected = [1.0 / 12.0, 2.0 / 3.0, 2.0 / 3.0, 1.0];
    for c in 0..4 {
        assert!(
            (value[c] - expected[c]).abs() < 1.0 / 512.0,
            "{value:?} vs {expected:?}"
        );
    }
}

/// Review finding 3: a conic wedge sampled at its centre under a stretched
/// footprint covers the angles the footprint does, not every angle
/// equally. White from 0° to 45° (clockwise from the top), black
/// elsewhere; the pixel diag(16, 1) about the centre: the wedge from the
/// top towards the right meets the strip 16 wide and 1 tall in the area
/// between the vertical and the 45° line in its upper half, a triangle of
/// ½·½·½ = 1/8 of… of area 1/8 out of 16: 1/128.
#[test]
fn a_conic_centre_integrates_the_footprints_angles() {
    let g = Gradient::conic(Degrees(0.0), Position::center())
        .stop_at(WHITE, LineOffset::fraction(0.0))
        .stop_at(WHITE, LineOffset::fraction(0.125))
        .stop_at(BLACK, LineOffset::fraction(0.125))
        .stop_at(BLACK, LineOffset::fraction(1.0));
    let resolved = g.resolve(Size::new(40.0, 40.0)).unwrap();
    for (sx, expected) in [(16.0_f32, 1.0 / 128.0), (2.0, 1.0 / 16.0), (1.0, 1.0 / 8.0)] {
        let value = resolved.pixel([20.0, 20.0], [[sx, 0.0], [0.0, 1.0]]);
        assert!(
            (value[0] - expected).abs() < 1e-3 && (value[3] - 1.0).abs() < 1e-4,
            "diag({sx}, 1): {value:?}, expected white share {expected}"
        );
    }
}

/// Review finding 4: far along a long line, `s ± ½` both round to the same
/// `f32`; the footprint is not empty for that. Black at 0 px, white at
/// 1 px, in a 20 000 000 × 1 box, at x = 10 000 000: white, opaque.
#[test]
fn a_footprint_far_along_the_line_keeps_its_width() {
    let g = Gradient::linear(Side::Right)
        .stop_at(BLACK, LineOffset::amount(0.0))
        .stop_at(WHITE, LineOffset::amount(1.0));
    let resolved = g.resolve(Size::new(20_000_000.0, 1.0)).unwrap();
    let value = resolved.pixel([10_000_000.0, 0.5], [[1.0, 0.0], [0.0, 1.0]]);
    assert_eq!(value, [1.0, 1.0, 1.0, 1.0], "{value:?}");
    // And inside one long segment, far from its start: its colour there.
    let long = Gradient::linear(Side::Right)
        .stop_at(BLACK, LineOffset::amount(0.0))
        .stop_at(WHITE, LineOffset::amount(20_000_000.0));
    let resolved = long
        .resolve_for(Size::new(20_000_000.0, 1.0), Encoding::Srgb)
        .unwrap();
    let value = resolved.pixel([10_000_000.0, 0.5], [[1.0, 0.0], [0.0, 1.0]]);
    assert!(
        (value[0] - 0.5).abs() < 1e-3 && (value[3] - 1.0).abs() < 1e-6,
        "{value:?}"
    );
}

/// How the reference integrates: adaptive 4×4 Gauss–Legendre cells over the
/// pixel's parallelogram, each cell's error estimated as the larger
/// difference between the sum of its four quarters and the cell by either
/// of two rules (4×4 Gauss–Legendre, and where `t` reaches a feature, see
/// `feature_depth`, 5×5 Gauss–Lobatto).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Cubature {
    /// Levels refined whatever the estimate says: a feature narrower than
    /// a cell (a thin stripe between two close stops) can fall between
    /// every node of the cell and of its quarters, which then agree.
    pub(super) min_depth: u32,
    /// Levels refined at least in a cell whose `t` (its exact range over
    /// the cell, see [`t_range`]) reaches a stop, the repeat's seam or the
    /// conic's: where the colour's formula changes, so where a hard edge or
    /// a stripe narrower than the node spacing can hide from the estimate.
    pub(super) feature_depth: u32,
    /// Levels refined at most. A leaf stopped here with its estimate above
    /// the tolerance still counts its estimate (see [`Reference`]).
    pub(super) max_depth: u32,
    /// A cell is accepted once its estimate is at most this times its area
    /// (the pixel's is 1), so the accepted cells together are within this.
    pub(super) cell_tolerance: f64,
    /// Cells split at most; past it every cell is accepted as it is and
    /// the result reported unconverged (a pixel across hundreds of
    /// stripes never converges, and would take hours).
    pub(super) budget: usize,
}

impl Cubature {
    /// The property test's default.
    pub(super) const DEFAULT: Self = Self {
        min_depth: 4,
        feature_depth: 7,
        max_depth: 9,
        cell_tolerance: 2e-6,
        budget: 1 << 15,
    };

    /// [`DEFAULT`](Self::DEFAULT), with `FILTER_REFERENCE_MIN_DEPTH`,
    /// `FILTER_REFERENCE_FEATURE_DEPTH` and `FILTER_REFERENCE_DEPTH` (the
    /// maximum) from the environment.
    pub(super) fn from_env() -> Self {
        let var = |name: &str| std::env::var(name).ok().and_then(|v| v.parse().ok());
        Self {
            min_depth: var("FILTER_REFERENCE_MIN_DEPTH").unwrap_or(Self::DEFAULT.min_depth),
            feature_depth: var("FILTER_REFERENCE_FEATURE_DEPTH")
                .unwrap_or(Self::DEFAULT.feature_depth),
            max_depth: var("FILTER_REFERENCE_DEPTH").unwrap_or(Self::DEFAULT.max_depth),
            ..Self::DEFAULT
        }
    }
}

/// The reference's stated tolerance, in 8-bit steps: a case whose error
/// estimate is above it has not converged and is reported, not compared
/// (a tenth of the filter's half-step target).
pub(super) const REFERENCE_TOLERANCE_STEPS: f64 = 0.05;

/// A reference pixel and how far it can be trusted.
#[derive(Debug, Clone, Copy)]
pub(super) struct Reference {
    /// The pixel's mean colour.
    pub(super) value: [f64; 4],
    /// The error estimate, in colour units: the sum over the leaves of the
    /// largest channel difference between the leaf's quarters (the leaf's
    /// value is their sum) and the leaf by either rule. Conservative along
    /// an edge, where the leaves' errors alternate in sign and largely
    /// cancel in the value (taking the sum signed instead underestimated
    /// stripes 3-fold); not a bound for a feature narrower than the nodes'
    /// spacing (hence the feature depth). The analytic cases and
    /// `the_reference_converges` measure it against exact values.
    pub(super) estimate: f64,
    /// Leaves stopped by the maximum depth with their difference above the
    /// cell tolerance (counted in `estimate` all the same).
    pub(super) at_max: usize,
    /// Leaves in all.
    pub(super) leaves: usize,
    /// Whether the budget ran out.
    pub(super) exhausted: bool,
}

impl Reference {
    /// [`estimate`](Self::estimate) in 8-bit steps.
    pub(super) fn estimate_steps(&self) -> f64 {
        self.estimate * 255.0
    }

    /// Whether the estimate is within [`REFERENCE_TOLERANCE_STEPS`], the
    /// budget not exhausted.
    pub(super) fn converged(&self) -> bool {
        !self.exhausted && self.estimate_steps() <= REFERENCE_TOLERANCE_STEPS
    }

    /// The largest channel difference from `value`, in 8-bit steps.
    pub(super) fn off(&self, value: [f64; 4]) -> f64 {
        (0..4)
            .map(|c| (value[c] - self.value[c]).abs())
            .fold(0.0, f64::max)
            * 255.0
    }
}

/// The field's `t` at `x`, in `f64` (the ideal the backends approximate),
/// so far from the origin the reference is not itself quantised.
pub(super) fn field_t(field: Field, x: [f64; 2]) -> f64 {
    match field {
        Field::Linear { origin, direction } => {
            (x[0] - f64::from(origin[0])) * f64::from(direction[0])
                + (x[1] - f64::from(origin[1])) * f64::from(direction[1])
        }
        Field::RadialWindow {
            origin,
            normal,
            inverse_radius,
            ratio,
        } => {
            let radius = f64::from(inverse_radius).recip();
            let dx = x[0] - f64::from(origin[0]);
            let dy = (x[1] - f64::from(origin[1])) * f64::from(ratio);
            (radius * f64::from(normal[0]) + dx).hypot(radius * f64::from(normal[1]) + dy)
                - radius * f64::from(normal[0]).hypot(f64::from(normal[1]))
        }
        Field::Radial { centre, ratio } => {
            let (dx, dy) = (
                x[0] - f64::from(centre[0]),
                (x[1] - f64::from(centre[1])) * f64::from(ratio),
            );
            dx.hypot(dy)
        }
        Field::ZeroWidth { centre } => (x[0] - f64::from(centre)).abs(),
        Field::Solid => 0.0,
        Field::Conic { centre, from } => {
            let angle = (x[0] - f64::from(centre[0]))
                .atan2(f64::from(centre[1]) - x[1])
                .to_degrees();
            (angle - f64::from(from)).rem_euclid(360.0)
        }
    }
}

/// The exact range of the field's `t` over a convex polygon (box
/// coordinates, `f64`), `None` for a solid. A conic range is an unwrapped
/// angle less `from`, possibly outside `[0, 360)`; a polygon about the
/// conic centre spans a whole turn and more.
#[allow(clippy::many_single_char_names)] // geometry, written out
pub(super) fn t_range(field: Field, polygon: &[[f64; 2]]) -> Option<(f64, f64)> {
    let span = |values: &mut dyn Iterator<Item = f64>| {
        values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        })
    };
    // Whether the origin is inside (or on) a convex polygon, and its
    // distance from the polygon's sides.
    let contains_origin = |q: &[[f64; 2]]| {
        let n = q.len();
        let sides: Vec<f64> = (0..n)
            .map(|i| {
                let (a, b) = (q[i], q[(i + 1) % n]);
                a[0] * b[1] - a[1] * b[0]
            })
            .collect();
        sides.iter().all(|c| *c >= 0.0) || sides.iter().all(|c| *c <= 0.0)
    };
    let nearest = |q: &[[f64; 2]]| {
        let n = q.len();
        (0..n)
            .map(|i| {
                let (a, b) = (q[i], q[(i + 1) % n]);
                let d = [b[0] - a[0], b[1] - a[1]];
                let len2 = d[0] * d[0] + d[1] * d[1];
                let k = if len2 > 0.0 {
                    (-(a[0] * d[0] + a[1] * d[1]) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (a[0] + k * d[0]).hypot(a[1] + k * d[1])
            })
            .fold(f64::INFINITY, f64::min)
    };
    match field {
        Field::Solid => None,
        Field::Linear { .. } => Some(span(&mut polygon.iter().map(|x| field_t(field, *x)))),
        Field::RadialWindow { .. } => unreachable!("cubature uses the original radial field"),
        Field::ZeroWidth { centre } => {
            let (lo, hi) = span(&mut polygon.iter().map(|x| x[0] - f64::from(centre)));
            Some(if lo <= 0.0 && hi >= 0.0 {
                (0.0, hi.max(-lo))
            } else {
                (lo.abs().min(hi.abs()), lo.abs().max(hi.abs()))
            })
        }
        Field::Radial { centre, ratio } => {
            let q: Vec<[f64; 2]> = polygon
                .iter()
                .map(|x| {
                    [
                        x[0] - f64::from(centre[0]),
                        (x[1] - f64::from(centre[1])) * f64::from(ratio),
                    ]
                })
                .collect();
            let far = q.iter().map(|v| v[0].hypot(v[1])).fold(0.0, f64::max);
            Some((
                if contains_origin(&q) {
                    0.0
                } else {
                    nearest(&q)
                },
                far,
            ))
        }
        Field::Conic { centre, from } => {
            let q: Vec<[f64; 2]> = polygon
                .iter()
                .map(|x| [x[0] - f64::from(centre[0]), x[1] - f64::from(centre[1])])
                .collect();
            if contains_origin(&q) {
                return Some((0.0, 720.0));
            }
            // Under half a turn about the centre: unwrapped from the
            // first corner.
            let angle = |v: [f64; 2]| v[0].atan2(-v[1]).to_degrees();
            let first = angle(q[0]);
            let (lo, hi) = span(
                &mut q
                    .iter()
                    .map(|v| first + (angle(*v) - first + 180.0).rem_euclid(360.0) - 180.0),
            );
            Some((lo - f64::from(from), hi - f64::from(from)))
        }
    }
}

/// Whether `t` over `range` (see [`t_range`]) reaches a stop, the repeat's
/// seam or the conic's.
pub(super) fn reaches_a_feature(resolved: &Resolved, range: Option<(f64, f64)>) -> bool {
    let Some((mut lo, mut hi)) = range else {
        return false;
    };
    if resolved.field.is_conic() {
        // Across a whole turn, or the seam at 0°: the colour jumps there.
        if hi - lo >= 360.0 || (lo / 360.0).floor() != (hi / 360.0).floor() {
            return true;
        }
        let turns = (lo / 360.0).floor() * 360.0;
        lo -= turns;
        hi -= turns;
    }
    let mut stops = resolved
        .segments
        .iter()
        .flat_map(|s| [f64::from(s.start), f64::from(s.end)]);
    match resolved.period {
        Some(period) => {
            let length = f64::from(period.length);
            stops.any(|s| ((lo - s) / length).ceil() <= ((hi - s) / length).floor())
        }
        None => stops.any(|s| lo <= s && s <= hi),
    }
}

/// The box-filtered pixel by brute force, in `f64`: the mean over the
/// pixel's parallelogram of the decoded colour (`Resolved::sample` of the
/// field's `t`, the function both backends filter, `t` rounded to `f32`
/// only to sample it), by adaptive 4×4 Gauss–Legendre cells, each split in
/// four while it and its quarters disagree (see [`Cubature`]), with its
/// own error estimate (see [`Reference`]).
#[allow(
    clippy::many_single_char_names,
    clippy::cast_lossless,
    clippy::items_after_statements,
    clippy::too_many_lines
)] // a test oracle, written out
pub(super) fn reference(
    resolved: &Resolved,
    p: [f32; 2],
    j: [[f32; 2]; 2],
    cubature: Cubature,
) -> Reference {
    const X: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_3,
        0.339_981_043_584_856_3,
        0.861_136_311_594_052_6,
    ];
    const W: [f64; 4] = [
        0.347_854_845_137_453_9,
        0.652_145_154_862_546_1,
        0.652_145_154_862_546_1,
        0.347_854_845_137_453_9,
    ];
    let f = |dx: f64, dy: f64| -> [f64; 4] {
        let x = [
            f64::from(p[0]) + f64::from(j[0][0]) * dx + f64::from(j[1][0]) * dy,
            f64::from(p[1]) + f64::from(j[0][1]) * dx + f64::from(j[1][1]) * dy,
        ];
        resolved
            .sample(field_t(resolved.field, x) as f32)
            .map(f64::from)
    };
    // A second rule, for the estimate only: 5×5 Gauss–Lobatto points, on
    // the cell's sides and midlines as well as inside. An edge between a
    // cell's side or midline and the nearest Gauss–Legendre nodes is
    // integrated alike by the cell and its quarters (the symmetric
    // weights agree exactly however wrong both are); this rule sees it.
    const X5: [f64; 5] = [
        -1.0,
        -0.654_653_670_707_977_1,
        0.0,
        0.654_653_670_707_977_1,
        1.0,
    ];
    const W5: [f64; 5] = [
        0.1,
        0.544_444_444_444_444_4,
        0.711_111_111_111_111_1,
        0.544_444_444_444_444_4,
        0.1,
    ];
    let rule = |x0: f64, y0: f64, size: f64, nodes: &[f64], weights: &[f64]| -> [f64; 4] {
        let mut out = [0.0; 4];
        let h = size / 2.0;
        for (a, wa) in nodes.iter().zip(weights) {
            for (b, wb) in nodes.iter().zip(weights) {
                let v = f(x0 + h + h * a, y0 + h + h * b);
                for c in 0..4 {
                    out[c] += wa * wb * v[c] * h * h;
                }
            }
        }
        out
    };
    let cell = |x0: f64, y0: f64, size: f64| rule(x0, y0, size, &X, &W);
    let check = |x0: f64, y0: f64, size: f64| rule(x0, y0, size, &X5, &W5);
    let feature = |x0: f64, y0: f64, size: f64| {
        let corner = |dx: f64, dy: f64| {
            [
                f64::from(p[0]) + f64::from(j[0][0]) * dx + f64::from(j[1][0]) * dy,
                f64::from(p[1]) + f64::from(j[0][1]) * dx + f64::from(j[1][1]) * dy,
            ]
        };
        let polygon = [
            corner(x0, y0),
            corner(x0 + size, y0),
            corner(x0 + size, y0 + size),
            corner(x0, y0 + size),
        ];
        reaches_a_feature(resolved, t_range(resolved.field, &polygon))
    };
    struct Walk<'a> {
        cell: &'a dyn Fn(f64, f64, f64) -> [f64; 4],
        check: &'a dyn Fn(f64, f64, f64) -> [f64; 4],
        feature: &'a dyn Fn(f64, f64, f64) -> bool,
        cubature: Cubature,
        estimate: f64,
        at_max: usize,
        leaves: usize,
        splits: usize,
    }
    fn refine(
        walk: &mut Walk<'_>,
        x0: f64,
        y0: f64,
        size: f64,
        whole: [f64; 4],
        depth: u32,
    ) -> [f64; 4] {
        let h = size / 2.0;
        let quarters = [(x0, y0), (x0 + h, y0), (x0, y0 + h), (x0 + h, y0 + h)];
        let parts = quarters.map(|(x, y)| (walk.cell)(x, y, h));
        let sum = [0, 1, 2, 3].map(|c| parts.iter().map(|q| q[c]).sum::<f64>());
        // The second rule only where an edge can hide from the first: a
        // cell without a feature is smooth (its colour one segment's).
        let feature = (walk.feature)(x0, y0, size);
        let other = if feature {
            (walk.check)(x0, y0, size)
        } else {
            whole
        };
        let error = (0..4)
            .map(|c| (sum[c] - whole[c]).abs().max((sum[c] - other[c]).abs()))
            .fold(0.0, f64::max);
        let within = error <= walk.cubature.cell_tolerance * size * size;
        let must =
            depth < walk.cubature.min_depth || (depth < walk.cubature.feature_depth && feature);
        let exhausted = walk.splits >= walk.cubature.budget;
        if depth >= walk.cubature.max_depth || (!must && within) || exhausted {
            walk.estimate += error;
            walk.leaves += 1;
            if !within {
                walk.at_max += 1;
            }
            return sum;
        }
        walk.splits += 1;
        let mut out = [0.0; 4];
        for ((x, y), part) in quarters.iter().zip(parts) {
            let r = refine(walk, *x, *y, h, part, depth + 1);
            for c in 0..4 {
                out[c] += r[c];
            }
        }
        out
    }
    let mut walk = Walk {
        cell: &cell,
        check: &check,
        feature: &feature,
        cubature,
        estimate: 0.0,
        at_max: 0,
        leaves: 0,
        splits: 0,
    };
    let whole = cell(-0.5, -0.5, 1.0);
    let value = refine(&mut walk, -0.5, -0.5, 1.0, whole, 0);
    Reference {
        value,
        estimate: walk.estimate,
        at_max: walk.at_max,
        leaves: walk.leaves,
        exhausted: walk.splits >= cubature.budget,
    }
}

/// How much deeper than its maximum [`reference_to_tolerance`] goes.
pub(super) const ESCALATION: u32 = 3;

/// [`reference`], its maximum depth raised a level at a time, up to
/// [`ESCALATION`] levels, while it has not converged and could (an edge's
/// estimate halves with each level); the last attempt within the budget
/// either way, and the cubature it used.
pub(super) fn reference_to_tolerance(
    resolved: &Resolved,
    p: [f32; 2],
    j: [[f32; 2]; 2],
    cubature: Cubature,
) -> (Reference, Cubature) {
    let (mut cubature, cap) = (cubature, cubature.max_depth + ESCALATION);
    let mut last: Option<(Reference, Cubature)> = None;
    loop {
        let r = reference(resolved, p, j, cubature);
        if r.exhausted {
            // Out of budget, cells were accepted shallow: the attempt
            // before, if any, is the better one.
            return last.unwrap_or((r, cubature));
        }
        // An edge's estimate halves with each level: not worth deepening
        // where even that would not reach the tolerance by the cap.
        let hopeless = r.estimate_steps() / f64::from(1 << (cap - cubature.max_depth))
            > REFERENCE_TOLERANCE_STEPS;
        if r.converged() || cubature.max_depth >= cap || hopeless {
            return (r, cubature);
        }
        last = Some((r, cubature));
        cubature.max_depth += 1;
    }
}

/// [`reference_to_tolerance`] from [`Cubature::from_env`].
pub(super) fn reference_pixel(resolved: &Resolved, p: [f32; 2], j: [[f32; 2]; 2]) -> Reference {
    reference_to_tolerance(resolved, p, j, Cubature::from_env()).0
}

/// The property test's case classes.
pub(super) const CLASSES: [&str; 10] = [
    "linear",
    "radial",
    "conic",
    "zero width",
    "zero height",
    "thin ellipse",
    "huge box",
    "far: near a huge box's origin",
    "far: stops far along the line",
    "far: a distant stop beside those in view",
];

/// One case of [`the_filter_matches_the_reference`].
pub(super) struct PropertyCase {
    pub(super) gradient: Gradient,
    pub(super) resolved: Resolved,
    pub(super) size: Size,
    pub(super) p: [f32; 2],
    pub(super) j: [[f32; 2]; 2],
    /// An index into [`CLASSES`].
    pub(super) class: usize,
    /// Two stops at one position somewhere.
    pub(super) hard: bool,
    /// A repeating gradient whose period, at its narrowest in the box, is
    /// shorter than the footprint's reach.
    pub(super) narrow_repeat: bool,
    /// A hint somewhere.
    pub(super) hint: bool,
    /// A radial pixel within 16 reaches of its centre.
    pub(super) near_centre: bool,
}

/// The next case of the filter-accuracy property, `None` where the
/// gradient does not resolve. Random gradients — every rectangular and
/// polar space, every hue method, hints, hard stops, repeating or not —,
/// random anisotropic footprints (rotated, scaled 1/20 to 20 along each
/// axis), pixels near and at radial and conic centres, and far along very
/// long lines.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)] // a generator, written out
pub(super) fn property_case(rng: &mut Rng) -> Option<PropertyCase> {
    let rect = [
        RectangularSpace::Srgb,
        RectangularSpace::SrgbLinear,
        RectangularSpace::DisplayP3,
        RectangularSpace::Lab,
        RectangularSpace::Oklab,
        RectangularSpace::XyzD65,
    ];
    let polar = [
        PolarSpace::Hsl,
        PolarSpace::Hwb,
        PolarSpace::Lch,
        PolarSpace::Oklch,
    ];
    let hues = [
        HueMethod::Shorter,
        HueMethod::Longer,
        HueMethod::Increasing,
        HueMethod::Decreasing,
    ];
    let interpolation = if rng.below(2) == 0 {
        Interpolation::Rectangular(rng.pick(&rect))
    } else {
        Interpolation::Polar(rng.pick(&polar), rng.pick(&hues))
    };
    let huge = rng.below(5) == 0;
    let size = if huge {
        Size::new(1e5 + rng.unit() * 2e7, 1.0 + rng.unit() * 20.0)
    } else {
        Size::new(4.0 + rng.unit() * 60.0, 4.0 + rng.unit() * 60.0)
    };
    // Far from the origin: linear gradients, and circles (a farthest-
    // corner ellipse in such a box is 10⁶ times wider than tall, where
    // `t` itself is beyond `f32`; a conic gradient's angle there has a
    // few percent of a pixel's angular width as its `f32` resolution).
    let kind = if huge { rng.below(2) } else { rng.below(6) };
    let mut g = match kind {
        0 => Gradient::linear(Degrees(if huge { 90.0 } else { rng.unit() * 360.0 })),
        1 if huge => Gradient::radial(RadialShape::circle(CircleSize::Extent(
            Extent::FarthestSide,
        ))),
        1 => Gradient::radial(RadialShape::default()),
        // Degenerate and thin ellipses: zero width (`t = |x − c|`),
        // zero height (one colour), and up to 10⁴ to 1 either way.
        3 => Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
            LengthPercentage::px(0.0),
            LengthPercentage::px(1.0 + rng.unit() * 30.0),
        ))),
        4 => Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
            LengthPercentage::px(1.0 + rng.unit() * 30.0),
            LengthPercentage::px(0.0),
        ))),
        5 => {
            // Short radii log-uniform from 0.003 px: down to 10⁴ to 1.
            let (long, short) = (
                1.0 + rng.unit() * 30.0,
                0.003 * (0.55_f32 / 0.003).powf(rng.unit()),
            );
            let (rx, ry) = if rng.below(2) == 0 {
                (long, short)
            } else {
                (short, long)
            };
            Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
                LengthPercentage::px(rx),
                LengthPercentage::px(ry),
            )))
        }
        _ => Gradient::conic(Degrees(rng.unit() * 360.0), Position::center()),
    }
    .with_interpolation(interpolation);
    let n = 2 + rng.below(3);
    let mut last_at = 0.0;
    let (mut hard, mut hint) = (false, false);
    for i in 0..n {
        let colour = Color::from_rgba(rng.unit(), rng.unit(), rng.unit(), 0.3 + 0.7 * rng.unit());
        let at = (i as f32 + 0.6 * (rng.unit() - 0.5)).max(0.0) / (n - 1) as f32;
        // Now and then a hard stop: two stops at one position.
        let at = if i > 0 && rng.below(4) == 0 {
            hard = true;
            last_at
        } else {
            at.min(1.0)
        };
        last_at = at;
        g = g.stop_at(colour, LineOffset::fraction(at));
        if i + 1 < n && rng.below(3) == 0 {
            hint = true;
            g = g.hint(LineOffset::fraction(
                (i as f32 + 0.1 + 0.8 * rng.unit()) / (n - 1) as f32,
            ));
        }
    }
    g = g.with_repeating(rng.below(4) == 0);
    let resolved = g.resolve(size).ok()?;
    let centre = [size.width / 2.0, size.height / 2.0];
    let p = match rng.below(4) {
        // At or by a centre.
        0 if kind != 0 => centre,
        1 if kind != 0 => [
            centre[0] + 0.3 * (rng.unit() - 0.5),
            centre[1] + 0.3 * (rng.unit() - 0.5),
        ],
        _ => [rng.unit() * size.width, rng.unit() * size.height],
    };
    let angle = rng.unit() * std::f32::consts::TAU;
    let (s1, s2) = (
        20f32.powf(2.0 * rng.unit() - 1.0),
        20f32.powf(2.0 * rng.unit() - 1.0),
    );
    let (sin, cos) = angle.sin_cos();
    let mut j = [[cos * s1, sin * s1], [-sin * s2, cos * s2]];
    // Along a zero-width field's invariant axis (y), stretched up to
    // 10⁸: nothing may change.
    if kind == 3 && rng.below(2) == 0 {
        let k = 10f32.powf(8.0 * rng.unit());
        j[0][1] *= k;
        j[1][1] *= k;
    }
    let reach = f32::midpoint(j[0][0].hypot(j[0][1]), j[1][0].hypot(j[1][1]));
    let near_centre = matches!(resolved.field, Field::Radial { .. })
        && resolved
            .field
            .singular_distance(p)
            .is_some_and(|d| reach * 16.0 > d);
    // The period's narrowest spacing in the box: `t` changes at most
    // `ratio` times faster than `x` on an ellipse, and `57.3/r` degrees
    // per pixel `r` from a conic centre.
    let stretch = match resolved.field {
        Field::Radial { ratio, .. } => ratio.max(1.0),
        Field::Conic { centre, .. } => {
            let r = (p[0] - centre[0]).hypot(p[1] - centre[1]) - reach;
            57.3 / r.max(1e-3)
        }
        _ => 1.0,
    };
    let narrow_repeat = resolved
        .period()
        .is_some_and(|period| period / stretch < reach);
    Some(PropertyCase {
        gradient: g,
        resolved,
        size,
        p,
        j,
        class: if huge { 6 } else { kind as usize },
        hard,
        narrow_repeat,
        hint,
        near_centre,
    })
}

/// The next case of the filter-accuracy property's far classes (review
/// round 6): `None` where the gradient does not resolve.
///
/// - Near a huge box's origin (class 7): boxes from 5e3 to 3e38 units a
///   side, a linear gradient whose line starts at the box's top-left
///   corner (90° to 180°), a circle or a conic gradient centred there,
///   stops within 64 units of it (detail of a unit and less), the pixel
///   within 64 units of the corner: what the origin-relative field keeps.
/// - Stops far along the line (class 8): a small box, a horizontal line
///   whose stops lie within 64 units past `offset` (1e2 to 1e4), the pixel
///   among them, footprints of 1 to 20 units (so whole segments lie under
///   them, and their ramps), and now and then a long first segment from 0
///   (a large prefix before them): what the moment tree keeps. (Further
///   along, `t` itself is resolved to `f32`'s spacing there — 1/1024 of a
///   unit at 1e4, 1/16 at 1e6 — and the footprint's ends with it, an
///   error of that share of a pixel at a hard stop; constant colours stay
///   exact (to 1e9): `identical_stops_far_along_the_line_stay_their_colour`.)
#[allow(clippy::too_many_lines, clippy::many_single_char_names)] // a generator, written out
pub(super) fn far_property_case(rng: &mut Rng) -> Option<PropertyCase> {
    let offset_class = rng.below(2) == 1;
    let interpolation = if rng.below(2) == 0 {
        Interpolation::Rectangular(rng.pick(&[
            RectangularSpace::Srgb,
            RectangularSpace::Oklab,
            RectangularSpace::SrgbLinear,
        ]))
    } else {
        Interpolation::Polar(
            rng.pick(&[PolarSpace::Hsl, PolarSpace::Oklch]),
            rng.pick(&[HueMethod::Shorter, HueMethod::Longer]),
        )
    };
    let log =
        |rng: &mut Rng, low: f32, high: f32| (low.ln() + rng.unit() * (high.ln() - low.ln())).exp();
    let corner = || Position::new(LengthPercentage::px(0.0), LengthPercentage::px(0.0));
    // Past 1e4 along the line (to 1e9), `to left` in a box just longer
    // than that, the pixel near the box's left edge (so `f32` places it
    // exactly in the box), the stops between two at multiples of 64 (which
    // `f32` holds to 1e9), placed evenly in `f64` between them.
    let mut far = false;
    let (mut g, size, offset) = if offset_class {
        let offset = log(rng, 1e2, 1e9);
        if offset > 1e4 {
            far = true;
            let offset = (offset / 64.0).round() * 64.0;
            (
                Gradient::linear(Side::Left),
                Size::new(offset + 128.0, 64.0),
                offset,
            )
        } else {
            (Gradient::linear(Side::Right), Size::new(64.0, 64.0), offset)
        }
    } else {
        let side = log(rng, 5e3, 3e38);
        let other = if rng.below(2) == 0 {
            side
        } else {
            log(rng, 5e3, 3e38)
        };
        let g = match rng.below(3) {
            // A line no longer than `f32` holds.
            0 if side.max(other) < 1e38 => Gradient::linear(Degrees(90.0 + rng.unit() * 90.0)),
            0 | 1 => Gradient::radial(
                RadialShape::circle(CircleSize::Radius(LengthPercentage::px(
                    1.0 + rng.unit() * 40.0,
                )))
                .with_center(corner()),
            ),
            _ => Gradient::conic(Degrees(rng.unit() * 360.0), corner()),
        };
        (g, Size::new(side, other), 0.0)
    };
    g = g.with_interpolation(interpolation);
    if offset_class && !far && rng.below(3) == 0 {
        g = g.stop_at(Color::from_rgb(0.2, 0.4, 0.6), px(0.0));
    }
    let n = 2 + rng.below(4);
    let (mut hard, mut hint) = (false, false);
    let colour = |rng: &mut Rng| {
        Color::from_rgba(rng.unit(), rng.unit(), rng.unit(), 0.3 + 0.7 * rng.unit())
    };
    if far {
        g = g.stop_at(colour(rng), px(offset));
        for _ in 1..n - 1 {
            g = g.stop(colour(rng));
        }
        g = g.stop_at(colour(rng), px(offset + 64.0));
        g = g.with_repeating(rng.below(4) == 0);
        let resolved = g.resolve(size).ok()?;
        // In the box, `offset` to `offset + 64` from its right edge.
        let x = f64::from(size.width) - (f64::from(offset) + f64::from(rng.unit()) * 64.0);
        let p = [x as f32, rng.unit() * 64.0];
        let angle = rng.unit() * std::f32::consts::TAU;
        let (s1, s2) = (
            20f32.powf(2.0 * (0.5 + 0.5 * rng.unit()) - 1.0),
            20f32.powf(2.0 * (0.5 + 0.5 * rng.unit()) - 1.0),
        );
        let (sin, cos) = angle.sin_cos();
        let j = [[cos * s1, sin * s1], [-sin * s2, cos * s2]];
        let reach = f32::midpoint(j[0][0].hypot(j[0][1]), j[1][0].hypot(j[1][1]));
        let narrow_repeat = resolved.period().is_some_and(|period| period < reach);
        return Some(PropertyCase {
            gradient: g,
            resolved,
            size,
            p,
            j,
            class: 8,
            hard,
            narrow_repeat,
            hint,
            near_centre: false,
        });
    }
    // Within 64 units (64° on a conic gradient), a hard stop now and then.
    let mut at = Vec::new();
    for i in 0..n {
        let last = at.last().copied().unwrap_or(0.0);
        at.push(if i > 0 && rng.below(4) == 0 {
            hard = true;
            last
        } else {
            last + rng.unit() * 64.0 / n as f32
        });
    }
    for i in 0..at.len() {
        g = g.stop_at(colour(rng), px(offset + at[i]));
        if i + 1 < at.len() && at[i + 1] > at[i] && rng.below(3) == 0 {
            hint = true;
            let k = 0.1 + 0.8 * rng.unit();
            g = g.hint(px(offset + at[i] + k * (at[i + 1] - at[i])));
        }
    }
    g = g.with_repeating(rng.below(4) == 0);
    let resolved = g.resolve(size).ok()?;
    let p = [offset + rng.unit() * 64.0, rng.unit() * 64.0];
    let angle = rng.unit() * std::f32::consts::TAU;
    // 1/20 to 20 along each axis; 1 to 20 far along the line.
    let low = if offset_class { 0.5 } else { 0.0 };
    let (s1, s2) = (
        20f32.powf(2.0 * (low + (1.0 - low) * rng.unit()) - 1.0),
        20f32.powf(2.0 * (low + (1.0 - low) * rng.unit()) - 1.0),
    );
    let (sin, cos) = angle.sin_cos();
    let j = [[cos * s1, sin * s1], [-sin * s2, cos * s2]];
    let reach = f32::midpoint(j[0][0].hypot(j[0][1]), j[1][0].hypot(j[1][1]));
    let near_centre = matches!(resolved.field, Field::Radial { .. })
        && resolved
            .field
            .singular_distance(p)
            .is_some_and(|d| reach * 16.0 > d);
    let stretch = match resolved.field {
        Field::Conic { centre, .. } => {
            let r = (p[0] - centre[0]).hypot(p[1] - centre[1]) - reach;
            57.3 / r.max(1e-3)
        }
        _ => 1.0,
    };
    let narrow_repeat = resolved
        .period()
        .is_some_and(|period| period / stretch < reach);
    Some(PropertyCase {
        gradient: g,
        resolved,
        size,
        p,
        j,
        class: if offset_class { 8 } else { 7 },
        hard,
        narrow_repeat,
        hint,
        near_centre,
    })
}

/// The next case of the filter-accuracy property's distant-stop class
/// (review round 8): random stops within 64 units of the view — hard
/// stops, hints, every interpolation the far classes use — beside a stop
/// 1e3 to 1e18 units before or after them, `to right` or at a random
/// angle, in a 64-unit box; the pixel anywhere in it, under a random
/// anisotropic footprint. The gradient is measured from a whole unit near
/// the pixel, as a renderer measures it ([`Resolved::measured_from`]):
/// the stops in view keep their own positions there however far the
/// distant one is, and the filter integrates the segments, whole and
/// partial, from them.
#[allow(clippy::many_single_char_names)] // a generator, written out
pub(super) fn distant_property_case(rng: &mut Rng) -> Option<PropertyCase> {
    let log =
        |rng: &mut Rng, low: f32, high: f32| (low.ln() + rng.unit() * (high.ln() - low.ln())).exp();
    let interpolation = if rng.below(2) == 0 {
        Interpolation::Rectangular(rng.pick(&[
            RectangularSpace::Srgb,
            RectangularSpace::Oklab,
            RectangularSpace::SrgbLinear,
        ]))
    } else {
        Interpolation::Polar(
            rng.pick(&[PolarSpace::Hsl, PolarSpace::Oklch]),
            rng.pick(&[HueMethod::Shorter, HueMethod::Longer]),
        )
    };
    let mut g = if rng.below(2) == 0 {
        Gradient::linear(Side::Right)
    } else {
        Gradient::linear(Degrees(rng.unit() * 360.0))
    }
    .with_interpolation(interpolation);
    let colour = |rng: &mut Rng| {
        Color::from_rgba(rng.unit(), rng.unit(), rng.unit(), 0.3 + 0.7 * rng.unit())
    };
    let distance = log(rng, 1e3, 1e18);
    let before = rng.below(2) == 0;
    if before {
        g = g.stop_at(colour(rng), px(-distance));
    }
    let n = 2 + rng.below(4);
    let (mut hard, mut hint) = (false, false);
    let mut at = Vec::new();
    for i in 0..n {
        let last = at.last().copied().unwrap_or(0.0);
        at.push(if i > 0 && rng.below(4) == 0 {
            hard = true;
            last
        } else {
            last + rng.unit() * 64.0 / n as f32
        });
    }
    for i in 0..at.len() {
        g = g.stop_at(colour(rng), px(at[i]));
        if i + 1 < at.len() && at[i + 1] > at[i] && rng.below(3) == 0 {
            hint = true;
            let k = 0.1 + 0.8 * rng.unit();
            g = g.hint(px(at[i] + k * (at[i + 1] - at[i])));
        }
    }
    if !before {
        g = g.stop_at(colour(rng), px(64.0 + distance));
    }
    let size = Size::new(64.0, 64.0);
    let p = [rng.unit() * 64.0, rng.unit() * 64.0];
    let resolved = g
        .resolve(size)
        .ok()?
        .measured_from(p.map(|v| f64::from(v.round())))?;
    let angle = rng.unit() * std::f32::consts::TAU;
    let (s1, s2) = (
        20f32.powf(2.0 * rng.unit() - 1.0),
        20f32.powf(2.0 * rng.unit() - 1.0),
    );
    let (sin, cos) = angle.sin_cos();
    let j = [[cos * s1, sin * s1], [-sin * s2, cos * s2]];
    Some(PropertyCase {
        gradient: g,
        resolved,
        size,
        p,
        j,
        class: 9,
        hard,
        narrow_repeat: false,
        hint,
        near_centre: false,
    })
}

/// Review round 4's class, as a property: the filter against the brute-force
/// reference on [`property_case`]s. Target: within half an 8-bit step on
/// every channel, radial and conic centres included (reported apart:
/// integrated exactly over the footprint's radii and angles, see
/// `radial_disk`, `conic_fan`). The reference reports its own error
/// estimate; a case whose reference has not converged to
/// [`REFERENCE_TOLERANCE_STEPS`], even [`ESCALATION`] levels deeper, is
/// not compared: it fails the test, named — or, on a repeating gradient
/// whose period is shorter than the footprint (hundreds of stripes across
/// a pixel, which the reference cannot resolve; the oracle's analytic
/// stripes and rings cover them), is listed as not verified. `FILTER_ACCURACY_CASES` sets the count (default 150; `FILTER_FAR_CASES` and `FILTER_DISTANT_CASES`, the far and distant-stop classes', 60 each),
/// `FILTER_ACCURACY_ONLY` runs one case, `FILTER_REFERENCE_MIN_DEPTH` and
/// `FILTER_REFERENCE_DEPTH` set the reference's depths (see [`Cubature`]).
/// Measurements: `docs/design/gradient.md`, filter step 5.
#[test]
#[allow(clippy::cast_lossless, clippy::too_many_lines)] // a property test, written out
fn the_filter_matches_the_reference() {
    let mut rng = Rng::new(4242);
    let cases: usize = std::env::var("FILTER_ACCURACY_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150);
    let only: Option<usize> = std::env::var("FILTER_ACCURACY_ONLY")
        .ok()
        .and_then(|v| v.parse().ok());
    let cubature = Cubature::from_env();
    let mut worst = (0.0_f64, String::new());
    let mut worst_centre = (0.0_f64, String::new());
    // Per class: the worst difference, the worst reference estimate, and
    // the count; then the same per feature (hard stops, narrow repeats,
    // hints).
    let mut by_class = [(0.0_f64, 0.0_f64, 0_usize); 10];
    let mut by_feature = [(0.0_f64, 0.0_f64, 0_usize); 3];
    let (mut unconverged, mut flagged) = (Vec::new(), Vec::new());
    let mut escalated = 0;
    // Then the far classes (review round 6), from their own generator, so
    // the cases above are those of earlier rounds. `FILTER_FAR_CASES` sets
    // their count (default 60).
    let far_cases: usize = std::env::var("FILTER_FAR_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let mut far_rng = Rng::new(0x6f61_7236);
    // Then the distant-stop class (review round 8), from its own
    // generator too. `FILTER_DISTANT_CASES` sets its count (default 60).
    let distant_cases: usize = std::env::var("FILTER_DISTANT_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let mut distant_rng = Rng::new(0x7238_6469);
    for case in 0..cases + far_cases + distant_cases {
        let c = if case < cases {
            property_case(&mut rng)
        } else if case < cases + far_cases {
            far_property_case(&mut far_rng)
        } else {
            distant_property_case(&mut distant_rng)
        };
        let Some(c) = c else {
            continue;
        };
        if only.is_some_and(|only| only != case) {
            continue;
        }
        let value = c.resolved.pixel(c.p, c.j);
        let (want, used) = reference_to_tolerance(&c.resolved, c.p, c.j, cubature);
        if used.max_depth > cubature.max_depth {
            escalated += 1;
        }
        let describe = || {
            format!(
                "case {case} ({}): {:?} {:?} at {:?} J {:?}: {value:?} vs {:?} (estimate {:.4} steps at maximum depth {}, {} of {} leaves there)",
                CLASSES[c.class],
                c.gradient,
                c.size,
                c.p,
                c.j,
                want.value,
                want.estimate_steps(),
                used.max_depth,
                want.at_max,
                want.leaves
            )
        };
        if !want.converged() {
            if c.narrow_repeat {
                flagged.push(describe());
            } else {
                unconverged.push(describe());
            }
            continue;
        }
        let off = want.off(value.map(f64::from));
        let features = [c.hard, c.narrow_repeat, c.hint];
        for (slot, applies) in by_class
            .iter_mut()
            .enumerate()
            .map(|(k, slot)| (slot, k == c.class))
            .chain(by_feature.iter_mut().zip(features))
        {
            if applies {
                slot.0 = slot.0.max(off);
                slot.1 = slot.1.max(want.estimate_steps());
                slot.2 += 1;
            }
        }
        let slot = if c.near_centre {
            &mut worst_centre
        } else {
            &mut worst
        };
        if off > slot.0 {
            *slot = (off, describe());
        }
    }
    for (name, (off, estimate, count)) in CLASSES.iter().zip(by_class).chain(
        ["hard stops", "narrow repeats", "hints"]
            .iter()
            .zip(by_feature),
    ) {
        eprintln!(
            "filter accuracy, {name}: worst {off:.3} steps over {count} cases (reference estimate at most {estimate:.4})"
        );
    }
    eprintln!(
        "filter accuracy: reference {cubature:?}, deepened for {escalated} cases, unconverged for {}",
        unconverged.len() + flagged.len()
    );
    for case in &flagged {
        eprintln!(
            "filter accuracy: NOT VERIFIED, the reference did not converge on a repeat narrower than the footprint (see the oracle's stripes and rings): {case}"
        );
    }
    eprintln!("filter accuracy: worst {:.3} steps; {}", worst.0, worst.1);
    eprintln!(
        "filter accuracy, radial centres: worst {:.3} steps; {}",
        worst_centre.0, worst_centre.1
    );
    assert!(
        unconverged.is_empty(),
        "{} cases whose reference did not converge to {REFERENCE_TOLERANCE_STEPS} steps ({cubature:?}):\n{}",
        unconverged.len(),
        unconverged.join("\n")
    );
    assert!(worst.0 <= 0.5, "worst {:.3} steps: {}", worst.0, worst.1);
    assert!(
        worst_centre.0 <= 0.5,
        "radial centres: worst {:.3} steps: {}",
        worst_centre.0,
        worst_centre.1
    );
}

// ---- review round 5: degenerate fields -------------------------------------

/// A radial gradient of zero width: `t = |x − centre|`.
fn zero_width() -> Gradient {
    Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
        LengthPercentage::px(0.0),
        LengthPercentage::px(20.0),
    )))
    .stop_at(BLACK, LineOffset::amount(0.01))
    .stop_at(WHITE, LineOffset::amount(0.01))
}

/// Review finding 4: across the cusp of `|x|` the filter is exact. The
/// pixel centred 0.03125 right of the centre spans x − c in [−0.46875,
/// 0.53125]; black only where |x − c| < 0.01, a width of 0.02: 0.98 white.
#[test]
fn a_zero_width_radial_is_exact_across_its_cusp() {
    let resolved = zero_width().resolve(Size::new(40.0, 40.0)).unwrap();
    let value = resolved.pixel([20.03125, 20.0], [[1.0, 0.0], [0.0, 1.0]]);
    assert!((value[0] - 0.98).abs() < 1e-3, "{value:?}");
}

/// Review finding 5: a field that varies only along x is filtered by the
/// footprint's x extent alone: stretching the footprint along y changes
/// nothing.
#[test]
fn stretching_along_an_invariant_axis_changes_nothing() {
    let resolved = zero_width().resolve(Size::new(40.0, 40.0)).unwrap();
    let thin = resolved.pixel([20.5, 20.0], [[1.0, 0.0], [0.0, 1.0]]);
    for sy in [10.0_f32, 1e4, 1e8, 1e30] {
        let tall = resolved.pixel([20.5, 20.0], [[1.0, 0.0], [0.0, sy]]);
        for c in 0..4 {
            assert!(
                (thin[c] - tall[c]).abs() < 1e-4,
                "y × {sy}: {tall:?} vs {thin:?}"
            );
        }
    }
}

/// `g` over a box of `size`, the pixel at `p` with Jacobian `j`, within
/// half a step of the `f64` reference.
fn agrees_with_the_reference(g: &Gradient, size: Size, p: [f32; 2], j: [[f32; 2]; 2]) {
    let resolved = g.resolve(size).unwrap();
    let value = resolved.pixel(p, j);
    let want = reference_pixel(&resolved, p, j);
    assert!(want.converged(), "the reference did not converge: {want:?}");
    let off = want.off(value.map(f64::from));
    assert!(off <= 0.5, "{off:.3} steps: {value:?} vs {want:?}");
}

/// Found by the far-class property (review round 8, case 730 of
/// `FILTER_FAR_CASES=600`, 2.054 steps; the reference converged, its
/// value the same to 10⁻⁸ at depths 9, 11 and 13): a repeating Oklch
/// conic gradient, its seam inside a needle-thin footprint 6 units long
/// at 45° to the radius, 62 units (20 reaches) from the centre. The
/// filter took the angle as affine across it, so the seam's ray, tilted
/// against the footprint by its angle from the pixel, crossed the needle
/// at the wrong place (`conic_bends_across`).
#[test]
fn a_conic_seam_across_a_stretched_footprint_matches_the_reference() {
    let g = Gradient::conic(
        Degrees(351.648_04),
        Position::new(LengthPercentage::px(0.0), LengthPercentage::px(0.0)),
    )
    .stop_at(
        Color::from_rgba(0.707_545_1, 0.248_527_41, 0.247_770_25, 0.966_213_6),
        px(3.728_890_7),
    )
    .hint(px(10.517_993))
    .stop_at(
        Color::from_rgba(0.632_007_96, 0.891_113_46, 0.442_546_2, 0.691_071_87),
        px(23.170_055),
    )
    .stop_at(
        Color::from_rgba(0.305_804_07, 0.101_134, 0.448_249_28, 0.428_146_36),
        px(33.825_405),
    )
    .with_interpolation(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Shorter))
    .with_repeating(true);
    let size = Size::new(5.376_586_4e32, 5.376_586_4e32);
    agrees_with_the_reference(
        &g,
        size,
        [2.539_100_6, 62.010_204],
        [[0.063_407_6, -0.062_970_355], [4.362_989, 4.393_284_3]],
    );
}

/// The neighbours of the case above: hard black and white sectors 15°
/// wide (every edge a ray), pixels on circles 20 to 300 reaches out at
/// every 7°, under footprints that are isotropic (rotated against the
/// radius by the pixel's own angle, as every pixel around a centre is),
/// 4:1, and needle-thin at 45° to the radius: within half a step of the
/// reference everywhere, where the affine filter was up to a step off at
/// 20 reaches for a plain pixel and two at 300 for a needle.
#[test]
fn conic_edges_across_footprints_far_from_the_centre_match_the_reference() {
    let g = Gradient::conic(
        Degrees(0.0),
        Position::new(LengthPercentage::px(2048.0), LengthPercentage::px(2048.0)),
    )
    .stop_at(BLACK, px(0.0))
    .stop_at(BLACK, px(15.0))
    .stop_at(WHITE, px(15.0))
    .stop_at(WHITE, px(30.0))
    .with_repeating(true);
    let resolved = g.resolve(Size::new(4096.0, 4096.0)).unwrap();
    // Footprints: (name, length, width, angle of the length from the
    // radius), each turned with the pixel's own radial direction; the
    // isotropic one is the device's square, not turned.
    let footprints = [
        ("isotropic", 1.0_f32, 1.0_f32, None),
        ("4:1 at 30°", 4.0, 1.0, Some(30.0_f32)),
        ("needle at 45°", 6.0, 0.09, Some(45.0)),
        ("needle at 20°", 6.0, 0.09, Some(20.0)),
    ];
    let mut worst = (0.0_f64, String::new());
    for (name, length, width, turn) in footprints {
        for reaches in [20.0_f32, 40.0, 80.0, 300.0] {
            let mut group = 0.0_f64;
            for k in 0..52 {
                let angle = (k as f32).mul_add(7.0, 0.5).to_radians();
                let radial = [angle.sin(), -angle.cos()];
                let jacobian = turn.map_or([[1.0, 0.0], [0.0, 1.0]], |turn: f32| {
                    let (sin, cos) = turn.to_radians().sin_cos();
                    let along = [
                        cos * radial[0] - sin * radial[1],
                        cos * radial[1] + sin * radial[0],
                    ];
                    [
                        [length * along[0], length * along[1]],
                        [-width * along[1], width * along[0]],
                    ]
                });
                let reach = f32::midpoint(
                    jacobian[0][0].hypot(jacobian[0][1]),
                    jacobian[1][0].hypot(jacobian[1][1]),
                );
                let distance = reaches * reach;
                let p = [
                    radial[0].mul_add(distance, 2048.0),
                    radial[1].mul_add(distance, 2048.0),
                ];
                let value = resolved.pixel(p, jacobian);
                let want = reference_pixel(&resolved, p, jacobian);
                assert!(want.converged(), "{name} at {p:?}: {want:?}");
                let off = want.off(value.map(f64::from));
                group = group.max(off);
                if off > worst.0 {
                    worst = (
                        off,
                        format!("{name}, {reaches} reaches, {p:?}: {value:?} vs {want:?}"),
                    );
                }
            }
            eprintln!("conic edges far out: {name}, {reaches} reaches: worst {group:.3} steps");
        }
    }
    eprintln!(
        "conic edges far out: worst {:.3} steps, {}",
        worst.0, worst.1
    );
    assert!(worst.0 <= 0.5, "{:.3} steps: {}", worst.0, worst.1);
}

fn ellipse(rx: f32, ry: f32) -> Gradient {
    Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
        LengthPercentage::px(rx),
        LengthPercentage::px(ry),
    )))
}

/// Found by the filter-accuracy property (2.07 steps): radii of the disk
/// integral that differ but are one `t` once scaled back left a weight of
/// infinite slope, a NaN mass, and the pixel fell back to subdivision.
#[test]
fn coincident_scaled_radii_keep_the_disk_integral() {
    let g = ellipse(10.838_549, 0.193_868_38)
        .stop_at(Color::from_rgb(0.2, 0.1, 0.2), pct(2.8))
        .stop_at(Color::from_rgb(0.4, 0.7, 0.2), pct(37.4))
        .stop_at(Color::from_rgb(0.7, 0.6, 0.9), pct(75.3))
        .stop_at(Color::from_rgb(0.9, 0.7, 0.1), pct(93.3));
    agrees_with_the_reference(
        &g,
        Size::new(26.685_892, 38.649_307),
        [13.474_57, 19.198_275],
        [[-11.945_732, -0.826_050_8], [0.078_837_07, -1.140_083]],
    );
}

/// Found by the filter-accuracy property (0.59 steps): a footprint that is
/// a thin strip through a thin ellipse's centre (in the disk's metric 10⁻⁵
/// of its length thick) covers circles far smaller than its edges'
/// distances from the centre; their crossings taken from the edges' ends
/// lost them to cancellation.
#[test]
fn a_thin_strip_through_a_thin_centre_covers_small_circles() {
    let g = ellipse(0.009_393_629, 17.742_405)
        .stop_at(WHITE, pct(3.5))
        .stop_at(WHITE, pct(23.6))
        .stop_at(BLACK, pct(23.6))
        .stop_at(BLACK, pct(100.0));
    let size = Size::new(22.821_064, 35.797_66);
    agrees_with_the_reference(
        &g,
        size,
        [size.width / 2.0, size.height / 2.0],
        [[-0.089_537_054, 0.100_252_904], [-9.900_682, -8.842_417]],
    );
}

/// Found by the filter-accuracy property (0.75 steps): a repeating
/// ellipse's seam (a hard edge) 16 footprints from the centre, the
/// footprint long along the circle: `t` bows across it by more than the
/// trapezoid allows, so the disk integral takes it (`curves_across`).
#[test]
fn a_hard_ring_bowing_across_the_footprint_is_exact() {
    let g = Gradient::radial(RadialShape::default())
        .stop_at(Color::from_rgba(0.69, 0.91, 0.99, 0.61), pct(26.7))
        .stop_at(Color::from_rgba(0.09, 0.84, 0.47, 0.46), pct(100.0))
        .with_repeating(true);
    agrees_with_the_reference(
        &g,
        Size::new(14.798_323, 39.235_32),
        [9.213_155, 14.201_825],
        [
            [-0.016_369_296, 0.058_258_828],
            [-0.253_155_74, -0.071_130_53],
        ],
    );
}

// ---- review round 6: detail far from the origin ----------------------------

/// One-pixel black and white stripes along `direction`, repeating.
fn pixel_stripes(direction: impl Into<Direction>) -> Gradient {
    Gradient::linear(direction)
        .stop_at(BLACK, px(0.0))
        .stop_at(BLACK, px(1.0))
        .stop_at(WHITE, px(1.0))
        .stop_at(WHITE, px(2.0))
        .with_repeating(true)
}

/// Review round 6, finding 3: a linear gradient's `t` is measured from the
/// line's start corner, so a box billions of pixels across keeps its
/// one-pixel stripes at its near edge, exactly as a 2 048-pixel box does.
/// (Measured from the centre, `p − centre` rounded every pixel near the
/// edge to one value: uniform grey at 5e9.)
#[test]
fn a_huge_box_keeps_one_pixel_stripes_at_its_near_edge() {
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    for side in [5e9_f32, 1e12, 1e20, 1e30, 3e38] {
        for (name, direction, size, along) in [
            (
                "to right",
                Direction::from(Side::Right),
                Size::new(side, 4.0),
                0,
            ),
            (
                "to bottom",
                Direction::from(Side::Bottom),
                Size::new(4.0, side),
                1,
            ),
            // Square: the direction exact along the axis (`cos 90°` in
            // floating point is 6e-17, which tilted the line by 6e-17 of
            // the box's height: 6e13 at 1e30).
            (
                "to right, square",
                Direction::from(Side::Right),
                Size::new(side, side),
                0,
            ),
            (
                "to bottom, square",
                Direction::from(Side::Bottom),
                Size::new(side, side),
                1,
            ),
        ] {
            let resolved = pixel_stripes(direction).resolve(size).unwrap();
            for k in 0..8 {
                let mut p = [0.5, 0.5];
                p[along] = k as f32 + 0.5;
                let value = resolved.pixel(p, identity);
                let want = if k % 2 == 0 { 0.0 } else { 1.0 };
                assert!(
                    (value[0] - want).abs() < 1e-3 && (value[3] - 1.0).abs() < 1e-4,
                    "{name} {side}: pixel {k}: {value:?}, want {want}"
                );
            }
        }
        // At an angle whose line starts at the top-left corner: the same
        // pixels as in a 2 048-pixel square (whose line, under 3e38 a side,
        // is no longer than `f32` holds).
        if side > 1e38 {
            continue;
        }
        for angle in [100.0_f32, 135.0, 170.0] {
            let g = pixel_stripes(Degrees(angle));
            let small = g.resolve(Size::new(2048.0, 2048.0)).unwrap();
            let huge = g.resolve(Size::new(side, side)).unwrap();
            for p in [[0.5, 0.5], [1.5, 0.5], [0.5, 2.5], [3.25, 1.75]] {
                let (a, b) = (small.pixel(p, identity), huge.pixel(p, identity));
                for c in 0..4 {
                    assert!(
                        (a[c] - b[c]).abs() < 1e-3,
                        "{angle}° in {side}: at {p:?} {b:?}, at 2048 {a:?}"
                    );
                }
            }
        }
    }
}

/// Review round 6, finding 4: whole segments far along the line are summed
/// from moments local to them, not as the difference of prefix sums from
/// the line's start (which cancel there). Five identical opaque grey stops
/// at `offset + [0, 19, 22, 25, 31]`, a footprint spanning whole segments:
/// exactly the grey, at offsets to 1e9, with or without a long segment before
/// them.
#[test]
fn identical_stops_far_along_the_line_stay_their_colour() {
    let grey = Color::from_rgb(0.5, 0.5, 0.5);
    for offset in [0.0_f32, 1e6, 1e7, 1e8, 1e9] {
        for lead in [false, true] {
            let mut g = Gradient::linear(Side::Right);
            if lead {
                // A long first segment, so the prefix before the greys is
                // large.
                g = g.stop_at(grey, px(0.0));
            }
            for at in [0.0, 19.0, 22.0, 25.0, 31.0] {
                g = g.stop_at(grey, px(offset + at));
            }
            let resolved = g.resolve(Size::new(64.0, 4.0)).unwrap();
            let want = resolved.sample(offset + 20.0);
            for (x, scale) in [(20.0, 12.0), (21.5, 9.0), (16.0, 20.0), (24.0, 40.0)] {
                // A box, a trapezoid and a triangle (whole segments under
                // the ramps, whose weights are not constant).
                for skew in [0.0, 3.0, scale] {
                    let value = resolved.pixel([offset + x, 1.0], [[scale, 0.0], [skew, 1.0]]);
                    for c in 0..4 {
                        assert!(
                            (value[c] - want[c]).abs() < 1e-5,
                            "offset {offset} (lead {lead}), x {x}, footprint {scale}: {value:?}, want {want:?}"
                        );
                    }
                }
            }
        }
    }
}

// ---- round 7: a linear field measured from its first stop ------------------

/// Stops a unit apart from `first` to `first + 64` along `direction`,
/// cycling through six distinct colours: the first and last positioned,
/// the rest evenly spaced between them (in `f64`, so a unit apart however
/// far along the line `first` is, where positions given in `f32` would
/// round to `f32`'s spacing there).
fn unit_ramps(direction: impl Into<Direction>, first: f32) -> Gradient {
    const COLOURS: [Color; 6] = [
        BLACK,
        WHITE,
        RED,
        BLUE,
        Color::from_rgb(0.0, 0.8, 0.2),
        Color::from_rgb(0.9, 0.9, 0.1),
    ];
    let mut g = Gradient::linear(direction).stop_at(COLOURS[0], px(first));
    for k in 1..64 {
        g = g.stop(COLOURS[k % 6]);
    }
    g.stop_at(COLOURS[64 % 6], px(first + 64.0))
}

/// Round 7, decision 2: a linear gradient's `t` is measured from its first
/// stop's point on the line, not the line's start corner, so stops a
/// unit apart 1e6 to 1e9 along the line resolve to exactly the segments
/// they resolve to at its start, and a pixel among them — handed relative
/// to the field's origin, as a renderer hands it — is the colour it is
/// there. (From the start corner, `t` there was resolved to `f32`'s
/// spacing: 1/16 of a unit at 1e6, 64 at 1e9.) Before the first stop, as
/// far back as the line's start, is its colour.
#[test]
fn a_linear_field_is_measured_from_its_first_stop() {
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    for (name, side) in [("to right", Side::Right), ("to left", Side::Left)] {
        let near = unit_ramps(side, 0.0)
            .resolve(Size::new(128.0, 4.0))
            .unwrap();
        for offset in [1e6_f32, 1e7, 1e8, 1e9] {
            let width = 2.0 * offset;
            let far = unit_ramps(side, offset)
                .resolve(Size::new(width, 4.0))
                .unwrap();
            let corner = if side == Side::Right { 0.0 } else { width };
            let along = if side == Side::Right { 1.0 } else { -1.0 };
            assert_eq!(
                far.field().origin(),
                [corner + along * offset, 0.0],
                "{name} {offset}"
            );
            assert_eq!(far.origin_t(), f64::from(offset), "{name} {offset}");
            assert_eq!(near.origin_t(), 0.0);
            let starts = |r: &Resolved| r.segments().iter().map(|s| s.start).collect::<Vec<_>>();
            assert_eq!(starts(&far), starts(&near), "{name} {offset}");
            for k in -4..70 {
                let t = k as f32 + 0.25;
                let rel = [along * t, 0.5];
                let (a, b) = (
                    near.pixel_local(rel, identity),
                    far.pixel_local(rel, identity),
                );
                assert_eq!(a, b, "{name} {offset}: t {t}");
                assert_eq!(near.sample(t), far.sample(t), "{name} {offset}: t {t}");
            }
            // At the line's start, a long way before the first stop: its
            // colour.
            let start = far.pixel([corner - along * 0.5, 1.0], identity);
            assert_eq!(start, far.sample(-offset), "{name} {offset}");
            assert_eq!(start, near.sample(-1.0), "{name} {offset}");
        }
    }
}

#[test]
fn distant_ellipse_preserves_the_change_in_radius_across_a_tile() {
    let centre = [-1e9_f32, 3e8];
    let gradient = Gradient::radial(
        RadialShape::ellipse(EllipseSize::Radii(73.0.into(), 19.0.into()))
            .with_center(Position::new(centre[0], centre[1])),
    )
    .stop_at(BLACK, px(0.0))
    .stop_at(WHITE, px(4.0))
    .with_repeating(true)
    .resolve(Size::new(640.0, 480.0))
    .unwrap();
    let origin = [128.0, 128.0];
    let local = gradient.measured_for_pixels(origin, 1.0).unwrap();
    let radius = |x: f64, y: f64| {
        (x - f64::from(centre[0])).hypot((y - f64::from(centre[1])) * (73.0 / 19.0))
    };
    for x in [-127.5_f32, 0.5, 127.5] {
        for y in [-127.5_f32, 0.5, 127.5] {
            let expected = radius(origin[0] + f64::from(x), origin[1] + f64::from(y));
            assert!(
                (local.origin_t() + f64::from(local.field().t_at([x, y])) - expected).abs()
                    < 0.0001
            );
        }
    }
}

#[test]
fn distant_calc_hint_keeps_its_position_between_stops() {
    use crate::values::Offset;
    let at = |px| LengthPercentage::affine(Offset::new(px, 0.5));
    let gradient = Gradient::linear(Side::Right)
        .stop_at(BLACK, LineOffset(at(0.0)))
        .hint(LineOffset(LengthPercentage::max([at(3.0), at(4.0)])))
        .stop_at(WHITE, LineOffset(at(16.0)))
        .resolve_for(Size::new(1e9, 2.0), Encoding::Srgb)
        .unwrap()
        .measured_from([5e8, 1.0])
        .unwrap();
    assert!((gradient.sample(4.0)[0] - 0.5).abs() < 1e-6);
}

#[test]
fn diagonal_calc_hard_edge_keeps_its_offset_from_the_box_centre() {
    use crate::values::Offset;
    let size = Size::new(1e9, 1e9);
    let at = LineOffset(LengthPercentage::affine(Offset::new(10.0, 0.5)));
    let local = Gradient::linear(Degrees(135.0))
        .stop_at(BLACK, at.clone())
        .stop_at(WHITE, at)
        .resolve(size)
        .unwrap()
        .measured_from([5e8, 5e8])
        .unwrap();
    assert!((local.segments()[0].start - 10.0).abs() < 1e-4);
}

/// Round 7, decision 2, repeating (round 8: by measuring afresh): a
/// renderer measures a repeating linear gradient from a point near what
/// it draws ([`Resolved::measured_from`]), its positions moved by whole
/// periods to the period nearest it, so one-pixel stripes a billion units
/// from the first stop keep their phase and their edges, as they are near
/// it.
#[test]
fn a_repeating_line_keeps_its_phase_far_from_its_first_stop() {
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    // Sides `f64` places a period exactly in (to 2^53).
    for side in [5e3_f32, 1e9, 1e12, 1e15] {
        for (direction, along) in [(Side::Right, 0), (Side::Bottom, 1)] {
            let mut size = Size::new(4.0, 4.0);
            if along == 0 {
                size.width = side;
            } else {
                size.height = side;
            }
            let resolved = pixel_stripes(direction).resolve(size).unwrap();
            // Near the box's far edge, 2 000 units in from it (whole periods
            // from the start: `side` is even).
            let mut near = [2.0, 2.0];
            near[along] = f64::from(side) - 2000.0;
            let local = resolved.measured_from(near).expect("a linear line");
            assert_eq!(local.origin_t(), near[along], "{side}");
            let period = local.period.expect("repeating");
            assert!(period.first.abs() <= 1.0, "{side}: {period:?}");
            for k in -8..8_i32 {
                let mut rel = [0.5_f32, 0.5];
                rel[along] = k as f32 + 0.5;
                let value = local.pixel_local(rel, identity);
                let want = if k.rem_euclid(2) == 0 { 0.0 } else { 1.0 };
                assert!(
                    (value[0] - want).abs() < 1e-3,
                    "{side} {direction:?}: pixel {k}: {value:?}"
                );
            }
        }
    }
    // Not repeating: its positions measured from the point, in `f64`.
    let plain = Gradient::linear(Side::Right)
        .stop_at(BLACK, px(10.0))
        .stop_at(WHITE, px(20.0))
        .resolve(Size::new(1e9, 4.0))
        .unwrap();
    let local = plain.measured_from([5e8, 1.0]).expect("a linear line");
    assert_eq!(local.field().origin(), [5e8, 1.0]);
    assert_eq!(local.origin_t(), 5e8);
    assert_eq!(local.segments()[0].start, (10.0 - 5e8_f64) as f32);
    // Not linear: measured from its centre.
    let ring = Gradient::radial(RadialShape::circle(CircleSize::Radius(
        LengthPercentage::px(10.0),
    )))
    .stop(BLACK)
    .stop(WHITE)
    .resolve(Size::new(100.0, 100.0))
    .unwrap();
    assert_eq!(ring.measured_from([5.0, 5.0]), None);
}

// ---- round 8: positions measured afresh near what is drawn -----------------

const GREEN: Color = Color::from_rgb(0.0, 128.0 / 255.0, 0.0);
const YELLOW: Color = Color::from_rgb(0.9, 0.9, 0.1);
const PURPLE: Color = Color::from_rgb(0.4, 0.1, 0.6);

/// The reviewer's `linear-gradient(red <distant>, blue 0, green 100px)`
/// (no red stop for `None`), `to right`; `detailed`, with a hint at 30
/// and a hard stop at 55 between blue and green.
fn reviewers(distant: Option<f32>, detailed: bool) -> Gradient {
    let mut g = Gradient::linear(Side::Right);
    if let Some(distant) = distant {
        g = g.stop_at(RED, px(distant));
    }
    g = g.stop_at(BLUE, px(0.0));
    if detailed {
        g = g
            .hint(px(30.0))
            .stop_at(YELLOW, px(55.0))
            .stop_at(PURPLE, px(55.0));
    }
    g.stop_at(GREEN, px(100.0))
}

/// Stops through 2 000 units after a red one 1e9 before them (the
/// reviewer's with a hint and a hard stop, then a hard stop and a hinted
/// ramp every 100 units); without the red one for `distant` false.
fn long_line(distant: bool) -> Gradient {
    let colours = [GREEN, YELLOW, PURPLE, BLUE, WHITE, BLACK];
    let mut g = reviewers(distant.then_some(-1e9), true);
    for k in 1..20_u8 {
        let x = f32::from(k) * 100.0;
        g = g
            .stop_at(colours[usize::from(k) % 6], px(x + 37.0))
            .stop_at(colours[usize::from(k + 1) % 6], px(x + 37.0))
            .hint(px(x + 60.0));
    }
    g
}

/// Review round 8, the regression: a stop 1e3 to 1e18 units before the
/// reviewer's `blue 0, green 100px` (plain, or with a hint and a hard
/// stop) leaves their segments, measured from a point near them, exactly
/// those of the same stops without it — positions, parameters, hints,
/// moments — and every sample and pixel among them the same. Measured
/// from the first stop (round 7's origin), they were 1e9 from it and
/// rounded to multiples of 64.
#[test]
#[allow(clippy::many_single_char_names)] // points, origins and pixels, written out
fn a_distant_stop_keeps_nearby_stops_exact() {
    let size = Size::new(100.0, 10.0);
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    let wide = [[24.0, 0.0], [0.0, 1.0]];
    for detailed in [false, true] {
        let near = reviewers(None, detailed).resolve(size).unwrap();
        for distance in [1e3_f32, 1e6, 1e9, 3e9, 1e12, 1e18] {
            let far = reviewers(Some(-distance), detailed).resolve(size).unwrap();
            if distance == 1e9 {
                // Round 7's frame, from the first stop: green at 128.
                let green = f64::from(far.segments().last().unwrap().end) + far.origin_t();
                assert_eq!(green, 128.0, "the regression, measured from the first stop");
            }
            for ox in [0.0_f32, 37.25, 50.0, 99.5, 1000.0] {
                let o = [f64::from(ox), 5.0];
                let (f, n) = (
                    far.measured_from(o).unwrap(),
                    near.measured_from(o).unwrap(),
                );
                let tail = &f.segments()[f.segments().len() - n.segments().len()..];
                assert_eq!(tail, n.segments(), "{distance} from {ox}");
                // From 0.875 on: the pixel's footprint after blue (before
                // it, a red stop 1e3 away tints it).
                for k in 3..400 {
                    let x = k as f32 * 0.25 + 0.125;
                    let rel = [x - ox, 0.5];
                    let what = format!("{distance} detailed {detailed} from {ox}: x {x}");
                    assert_eq!(f.sample(f.field().t_at(rel)), n.sample(n.field().t_at(rel)));
                    assert_eq!(
                        f.pixel_local(rel, identity),
                        n.pixel_local(rel, identity),
                        "{what}"
                    );
                    if (12.0..88.0).contains(&x) {
                        let (a, b) = (f.pixel_local(rel, wide), n.pixel_local(rel, wide));
                        let off = (0..4).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max);
                        assert!(off <= 2e-6, "{what}: {a:?} {b:?}");
                    }
                }
            }
        }
    }
}

/// Review round 8, origin independence: the same gradient measured from
/// points 0.5 to 4 096 units from a pixel (either side, along and across
/// the line) draws that pixel the same, to `f32`'s rounding of the
/// pixel's offset from the point and of the period the positions span
/// (`2^-23` of them, through a hard stop's coverage: `ulp` below) — hard
/// stops, hints, a distant first stop, and
/// repeats whose first stop is 2^30 units away (their phase kept in
/// `f64`) alike.
#[test]
#[allow(clippy::many_single_char_names)] // points, origins and pixels, written out
fn measuring_from_anywhere_draws_the_same_gradient() {
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    let diagonal = [[0.7, 0.7], [-1.9, 1.9]];
    let far_repeat = |direction: Direction| {
        let first = -(2f32.powi(30));
        let colours = [GREEN, YELLOW, PURPLE, BLUE, WHITE, BLACK, RED];
        let mut g = Gradient::linear(direction).stop_at(colours[0], px(first));
        for k in 1..15 {
            g = g.stop(colours[k % 7]);
        }
        g.stop_at(colours[0], px(first + 128.0))
            .with_repeating(true)
    };
    let stripes = Gradient::linear(Side::Right)
        .stop_at(BLACK, px(-1e9))
        .stop_at(BLACK, px(-1e9 + 64.0))
        .hint(px(-1e9 + 64.0 + 16.0))
        .stop_at(WHITE, px(-1e9 + 128.0))
        .with_repeating(true);
    let cases: [(&str, Gradient); 5] = [
        ("the reviewer's, detailed", reviewers(Some(-1e9), true)),
        ("a long line", long_line(true)),
        ("a repeat 2^30 away", far_repeat(Side::Right.into())),
        (
            "a repeat 2^30 away, 135°",
            far_repeat(Degrees(135.0).into()),
        ),
        ("hinted stripes 1e9 away", stripes),
    ];
    let mut worst = 0.0_f32;
    for (name, g) in cases {
        let resolved = g.resolve(Size::new(2400.0, 2400.0)).unwrap();
        for k in 0..60 {
            let p = [f64::from(k) * 37.7 + 3.3, f64::from(k % 7) * 101.3 + 0.75];
            let reference = resolved.measured_from(p).unwrap();
            for distance in [0.5_f64, 13.7, 256.0, 4096.0] {
                for direction in [[1.0, 0.0], [-1.0, 0.0], [0.6, 0.8], [0.0, -1.0]] {
                    let o = [
                        p[0] + direction[0] * distance,
                        p[1] + direction[1] * distance,
                    ];
                    let local = resolved.measured_from(o).unwrap();
                    let rel = [(p[0] - o[0]) as f32, (p[1] - o[1]) as f32];
                    // `f32`'s spacing at the positions near the pixel: its
                    // offset, and the period the table spans (a repeating
                    // line's positions are within one of the origin).
                    let extent = distance + resolved.period().map_or(0.0, f64::from);
                    let ulp = (extent as f32).max(1.0) * f32::EPSILON;
                    for j in [identity, diagonal] {
                        let (a, b) = (
                            reference.pixel_local([0.0, 0.0], j),
                            local.pixel_local(rel, j),
                        );
                        let off = (0..4).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max);
                        worst = worst.max(off / ulp);
                        assert!(
                            off <= 8.0 * ulp + 1e-6,
                            "{name}: {p:?} from {o:?}: {a:?} vs {b:?} ({off})"
                        );
                    }
                }
            }
        }
    }
    eprintln!("measured from anywhere: worst {worst:.2} ulps of the offset");
}

/// Review round 8, integration moments: a footprint 64 units wide
/// (minified), taking whole segments of [`long_line`] from the moment
/// tree, is the same after a distant stop, measured near it, as without
/// it — the tree's shifts are differences of `f64` positions, and the
/// segments' own positions are measured near. Measured from the distant
/// first stop instead, the positions round to multiples of 64.
#[test]
#[allow(clippy::many_single_char_names)] // points, origins and pixels, written out
fn whole_segment_moments_are_the_same_wherever_measured_from() {
    let size = Size::new(2400.0, 10.0);
    let far = long_line(true).resolve(size).unwrap();
    let near = long_line(false).resolve(size).unwrap();
    let wide = [[64.0, 0.0], [0.0, 1.0]];
    let mut worst = 0.0_f32;
    let mut first_stop = 0.0_f32;
    for k in 0..160 {
        let x = 100.0 + f64::from(k) * 11.3;
        let p = [x, 5.0];
        let (f, n) = (
            far.measured_from(p).unwrap(),
            near.measured_from(p).unwrap(),
        );
        let (a, b) = (
            f.pixel_local([0.0, 0.0], wide),
            n.pixel_local([0.0, 0.0], wide),
        );
        let off = (0..4).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max);
        worst = worst.max(off);
        let default = far.pixel([x as f32, 5.0], wide);
        first_stop = first_stop.max(
            (0..4)
                .map(|c| (default[c] - b[c]).abs())
                .fold(0.0, f32::max),
        );
    }
    eprintln!(
        "whole segments: worst {worst:e} measured near; {first_stop:e} measured from the first stop"
    );
    assert!(worst <= 2e-6, "{worst}");
    assert!(first_stop > 1e-2, "the regression: {first_stop}");
}

#[test]
fn resolve_defaults_to_linear_and_reports_encoding() {
    let g = Gradient::linear(Side::Right).stop(BLACK).stop(WHITE);
    let size = Size::new(100.0, 10.0);

    let default = g.resolve(size).unwrap();
    let linear = g.resolve_for(size, Encoding::Linear).unwrap();
    let srgb = g.resolve_for(size, Encoding::Srgb).unwrap();

    assert_eq!(Encoding::default(), Encoding::Linear);
    assert_eq!(default.encoding(), Encoding::Linear);
    assert_eq!(linear.encoding(), Encoding::Linear);
    assert_eq!(srgb.encoding(), Encoding::Srgb);
    assert_eq!(default.sample(50.0), linear.sample(50.0));
    // Mid-grey in legacy sRGB (0.5) decoded to linear light is ~0.214, not 0.5.
    assert!(close(default.sample(50.0)[0], 0.214_041_14, 1e-5));
    assert!(close(srgb.sample(50.0)[0], 0.5, 1e-5));
}

#[test]
fn repeating_gradient_wraps_tiny_negative_offset_to_period_end() {
    let g = Gradient::linear(Side::Right)
        .stop_at(RED, px(0.0))
        .stop_at(BLUE, px(10.0))
        .with_repeating(true);
    let r = g.resolve(Size::new(100.0, 10.0)).unwrap();
    // `-1e-10` lies strictly before `period.first`, at the end of the previous
    // period (`10 - 1e-10`), so it must sample the end of the last segment
    // (blue) rather than snapping forward across the seam to `period.first`
    // (red). Exact period multiples (`0.0`, `10.0`) still land on `period.first`.
    assert_eq!(r.sample(-1e-10), [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(r.sample(0.0), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(r.sample(10.0), [1.0, 0.0, 0.0, 1.0]);

    // With a zero-length hard stop at `last.end`, a point just before
    // `period.first` still samples the end of the last positive-length segment
    // (blue), never falling through to `self.after` (green) or snapping to red.
    let hard_end = Gradient::linear(Side::Right)
        .stop_at(RED, px(0.0))
        .stop_at(BLUE, px(10.0))
        .stop_at(GREEN, px(10.0))
        .with_repeating(true)
        .resolve(Size::new(100.0, 10.0))
        .unwrap();
    assert_eq!(hard_end.sample(-1e-10), [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(hard_end.sample(0.0), [1.0, 0.0, 0.0, 1.0]);

    // Conic gradient near 0° from below wraps into [0, 360), never exact 360.0.
    let conic = Gradient::conic(Degrees(-1e-10), Position::center())
        .stop_at(RED, LineOffset::amount(0.0))
        .stop_at(BLUE, LineOffset::amount(360.0))
        .resolve(Size::new(100.0, 100.0))
        .unwrap();
    let Field::Conic { from, .. } = conic.field() else {
        panic!("expected conic field");
    };
    assert!(from < 360.0, "from must stay in [0, 360): {from}");
    // Slightly counter-clockwise of straight up (`x = -1e-10, y = -1.0`):
    let t = conic.field().t_at([-1e-10, -1.0]);
    assert!(
        (0.0..360.0).contains(&t),
        "conic t must stay in [0, 360): {t}"
    );
}

/// Issue #4 (CPU): a repeating gradient with a huge period (`1e8`) whose
/// first stop sits inside the box (`52px`) must render pixels immediately
/// before the seam (`0..52`, especially `48..52` within half an `f32` ULP of
/// `1e8`) as solid opaque blue (the end of the last segment) with full alpha,
/// never snapping to `period.first` (red) or collapsing the pre-seam interval
/// width to zero.
#[test]
fn repeating_gradient_large_period_preserves_pre_seam_colour_and_alpha() {
    let g = Gradient::linear(Side::Right)
        .stop_at(RED, px(52.0))
        .stop_at(GREEN, px(56.0))
        .stop_at(BLUE, px(60.0))
        .stop_at(BLUE, px(52.0 + 1e8))
        .with_repeating(true);
    let size = Size::new(96.0, 4.0);
    let jacobian = [[1.0_f32, 0.0], [0.0, 1.0]];
    let to_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;

    for encoding in [Encoding::Linear, Encoding::Srgb] {
        let base = g.resolve_for(size, encoding).unwrap();
        let at_zero = base.measured_from([0.0, 0.0]).unwrap();
        for (label, resolved) in [("default", &base), ("measured_from_0", &at_zero)] {
            for x in 0..96 {
                let cx = x as f32 + 0.5;
                let p = [cx, 2.0];
                let t = resolved.field().t(p);
                let sampled = resolved.sample(t);
                let filtered = resolved.pixel(p, jacobian);

                assert_eq!(
                    to_byte(sampled[3]),
                    255,
                    "{encoding:?} {label} x={x} sampled={sampled:?}"
                );
                assert_eq!(
                    to_byte(filtered[3]),
                    255,
                    "{encoding:?} {label} x={x} filtered={filtered:?}"
                );

                if !(52..60).contains(&x) {
                    // Pixels `0..52` (including `48, 49, 50, 51` right before
                    // the seam) and `60..96` (including pixel 67) are solid
                    // opaque blue.
                    assert_eq!(
                        sampled,
                        [0.0, 0.0, 1.0, 1.0],
                        "{encoding:?} {label} x={x} sampled"
                    );
                    assert_eq!(
                        filtered,
                        [0.0, 0.0, 1.0, 1.0],
                        "{encoding:?} {label} x={x} filtered"
                    );
                    assert!(
                        resolved.is_flat(p, jacobian),
                        "{encoding:?} {label} x={x} should be flat"
                    );
                } else if x < 56 {
                    // `[52, 56]` transitions red -> green, no blue.
                    assert!(
                        filtered[0] > 0.0 && filtered[1] > 0.0 && filtered[2] == 0.0,
                        "{encoding:?} {label} x={x} filtered={filtered:?}"
                    );
                } else {
                    // `[56, 60]` transitions green -> blue, no red.
                    assert!(
                        filtered[0] == 0.0 && filtered[1] > 0.0 && filtered[2] > 0.0,
                        "{encoding:?} {label} x={x} filtered={filtered:?}"
                    );
                }
            }

            // Seam-straddling footprints (both axis-aligned box and rotated
            // trapezoid centred on `x = 52.0`) must keep full alpha and blend
            // the pre-seam blue half with the post-seam red half.
            let rot = [
                [0.707_106_77_f32, 0.707_106_77],
                [-0.707_106_77, 0.707_106_77],
            ];
            for (kind, jac) in [("box", jacobian), ("trapezoid", rot)] {
                let seam = resolved.pixel([52.0, 2.0], jac);
                assert!(
                    close(seam[3], 1.0, 1e-4),
                    "{encoding:?} {label} {kind} seam lost alpha: {seam:?}"
                );
                assert_eq!(to_byte(seam[3]), 255);
                assert!(
                    seam[0] > 0.25 && seam[2] > 0.45,
                    "{encoding:?} {label} {kind} seam missing red or blue half: {seam:?}"
                );
            }
        }
    }
}

#[test]
fn extreme_radial_axis_ratios_and_overflowing_centre_are_safe() {
    let size = Size::new(100.0, 100.0);

    // rx / ry overflows f32 -> Field::Solid with solid colour populated.
    let wide = Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
        LengthPercentage::px(1e20),
        LengthPercentage::px(1e-20),
    )))
    .stop(RED)
    .stop(BLUE)
    .resolve(size)
    .unwrap();
    assert_eq!(wide.field(), Field::Solid);
    assert_eq!(wide.solid(), Some([0.0, 0.0, 1.0, 1.0]));
    let px_wide = wide.pixel([50.0, 50.0], [[1.0, 0.0], [0.0, 1.0]]);
    assert!(px_wide.iter().all(|v| v.is_finite()), "{px_wide:?}");

    // rx / ry underflows f32 (or its reciprocal overflows) -> Field::ZeroWidth.
    let tall = Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
        LengthPercentage::px(1e-20),
        LengthPercentage::px(1e20),
    )))
    .stop(RED)
    .stop(BLUE)
    .resolve(size)
    .unwrap();
    assert!(
        matches!(tall.field(), Field::ZeroWidth { .. }),
        "expected ZeroWidth, got {:?}",
        tall.field()
    );
    let px_tall = tall.pixel([50.0, 50.0], [[1.0, 0.0], [0.0, 1.0]]);
    assert!(px_tall.iter().all(|v| v.is_finite()), "{px_tall:?}");

    // Centre whose f64 sum exceeds f32::MAX is rejected as NotFinite.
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

#[test]
fn zero_height_repeating_gradient_with_overflowing_period_populates_solid() {
    let g = Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
        LengthPercentage::px(10.0),
        LengthPercentage::px(0.0),
    )))
    .stop_at(RED, px(-f32::MAX))
    .stop_at(BLUE, px(f32::MAX))
    .with_repeating(true);
    let r = g.resolve(Size::new(100.0, 100.0)).unwrap();
    assert_eq!(r.field(), Field::Solid);
    assert_eq!(r.period(), None);
    assert_eq!(r.solid(), Some([0.0, 0.0, 1.0, 1.0]));
    assert_eq!(r.sample(0.0), [0.0, 0.0, 1.0, 1.0]);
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
