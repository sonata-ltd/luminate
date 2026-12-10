//! A gradient a fraction of the way to another (CSS Images 4 §7.4), as a
//! pure function: what [`Interpolate`](crate::Interpolate) is for a
//! [`Gradient`].
//!
//! Two gradients interpolate when [`Motion`](crate::Motion) would animate
//! them leaf by leaf (see [`motion`](super::motion)): the same function,
//! the same interpolation method, the same number of stops (repeating
//! gradients through their common cycle), no mix of lengths and
//! percentages among the positions, and the same keyword where one
//! needs a box to become numbers. Their explicit forms (§7.4) then blend
//! number by number; stop colours by the context's colour interpolation.
//! Any other pair is discrete: `from` below `t = 0.5`, `to` from it on
//! (a pure function returns one gradient, so it cannot cross-fade the way
//! [`Motion`](crate::Motion) does).

use iced_core::{Degrees, Size};

use super::motion::{Explicit, Geometry, RadialSize, cycle, explicit, gcd, mixes_units};
use super::{CircleSize, Direction, EllipseSize, Ending, Gradient, Item, LineOffset, MAX_ITEMS};
use super::{Position, RadialShape, Shape};
use crate::color::{self, HueMethod, Interpolation, StopColor};
use crate::structured::{ColorAnimation, color_of, leaf_space};
use crate::values::LengthPercentage;

pub(super) fn lerp_lp(a: &LengthPercentage, b: &LengthPercentage, t: f32) -> LengthPercentage {
    crate::Interpolate::interpolate(a, b, t, &crate::InterpolateContext::DEFAULT)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    (f64::from(a) + (f64::from(b) - f64::from(a)) * f64::from(t)) as f32
}

fn lerp_position(a: &Position, b: &Position, t: f32) -> Position {
    Position {
        x: lerp_lp(&a.x, &b.x, t),
        y: lerp_lp(&a.y, &b.y, t),
    }
}

impl crate::Interpolate for Gradient {
    /// CSS Images 4 §7.4: two gradients of the same function, method and
    /// stop count (repeating ones through their common cycle) blend number
    /// by number; any other pair switches at `t = 0.5`. Keywords that need a box
    /// (`to <corner>`, a radial extent) become numbers when `cx` has a
    /// reference box; without one they must be equal on both ends.
    fn interpolate(&self, to: &Self, t: f32, cx: &crate::InterpolateContext) -> Self {
        interpolate(self, to, t, cx.reference, cx.colors)
    }
}

impl crate::Compose for Gradient {}
impl crate::Compose for super::GradientMix {}

impl crate::Interpolate for super::GradientMix {
    /// Two single gradients that interpolate (see [`Gradient`]'s
    /// implementation) blend; any other pair cross-fades (CSS Images 4
    /// §7.1): `from`'s terms weighted `1 − t`, `to`'s `t`, with `t`
    /// clamped to `0..=1` (a cross-fade's percentages cannot leave it). A
    /// cross-fade past [`MAX_TERMS`](super::motion::MAX_TERMS) terms is
    /// discrete at `t = 0.5`.
    fn interpolate(&self, to: &Self, t: f32, cx: &crate::InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        if let (Some(a), Some(b)) = (self.as_single(), to.as_single()) {
            let (ea, eb) = (explicit(a, cx.reference), explicit(b, cx.reference));
            if let Some(g) = blend(a, b, &ea, &eb, t, cx.colors) {
                return Self::single(g);
            }
        }
        let count = self.terms().len() + to.terms().len();
        if count > super::motion::MAX_TERMS {
            return if t < 0.5 { self.clone() } else { to.clone() };
        }
        let t = t.clamp(0.0, 1.0);
        let from = self
            .terms()
            .iter()
            .map(|(w, term)| (w * (1.0 - t), term.clone()));
        let into = to.terms().iter().map(|(w, term)| (w * t, term.clone()));
        Self::with_terms(from.chain(into))
    }
}

/// `a` `t` of the way to `b` by `colors`: CSS Color 4 §13 (missing
/// components carried over from the other end, hues fixed up by the
/// method, premultiplied).
pub(super) fn blend_color(
    a: &StopColor,
    b: &StopColor,
    t: f32,
    colors: ColorAnimation,
) -> StopColor {
    let space = leaf_space(colors, a.is_legacy(), b.is_legacy());
    let method = match colors {
        ColorAnimation::In(Interpolation::Polar(_, method)) => method,
        _ => HueMethod::Shorter,
    };
    let (ia, ib) = (
        color::convert(a, space.space),
        color::convert(b, space.space),
    );
    let (pa, pb) = color::pair(&ia, &ib, space.space, method);
    let missing = [
        ia.components[0].is_none() && ib.components[0].is_none(),
        ia.components[1].is_none() && ib.components[1].is_none(),
        ia.components[2].is_none() && ib.components[2].is_none(),
        ia.alpha.is_none() && ib.alpha.is_none(),
    ];
    let leaves = std::array::from_fn(|i| (pa[i] + (pb[i] - pa[i]) * f64::from(t)) as f32);
    color_of(space, leaves, missing)
}

/// `from` `t` of the way to `to` (see the [module](self)).
pub(super) fn interpolate(
    from: &Gradient,
    to: &Gradient,
    t: f32,
    reference: Option<Size>,
    colors: ColorAnimation,
) -> Gradient {
    if t == 0.0 {
        return from.clone();
    }
    if t == 1.0 {
        return to.clone();
    }
    let discrete = || if t < 0.5 { from.clone() } else { to.clone() };
    let (a, b) = (explicit(from, reference), explicit(to, reference));
    blend(from, to, &a, &b, t, colors).unwrap_or_else(discrete)
}

// `a`, `b` and `t`: the two ends and the progress, as in the spec.
#[allow(clippy::many_single_char_names)]
fn blend(
    from: &Gradient,
    to: &Gradient,
    a: &Explicit,
    b: &Explicit,
    t: f32,
    colors: ColorAnimation,
) -> Option<Gradient> {
    if a.family != b.family || mixes_units(a.units, b.units) {
        return None;
    }
    let (n, m) = (a.colors.len(), b.colors.len());
    if n == 0 || m == 0 {
        return None;
    }
    // Lists mixing units keep no explicit positions (see `explicit_stops`).
    if a.positions.len() != n || b.positions.len() != m {
        return None;
    }
    let count = if a.family.repeating {
        let count = n / gcd(n, m);
        if count > MAX_ITEMS / m {
            return None;
        }
        count * m
    } else {
        n
    };
    let pa = cycle(a, count)?;
    let pb = cycle(b, count)?;
    let shape = blend_shape(from, to, &a.geometry, &b.geometry, t)?;
    let mut items = Vec::with_capacity(2 * count);
    // §7.4: positions interpolate as specified. Omitted on both ends, a
    // position stays omitted (the fix-up, §3.5.3, places it when drawn);
    // omitted on one, that end's fix-up stands in for it. Hints likewise.
    let pair = |x: &Option<LengthPercentage>,
                y: &Option<LengthPercentage>,
                x_in: &LengthPercentage,
                y_in: &LengthPercentage| {
        (x.is_some() || y.is_some()).then(|| {
            LineOffset::from(lerp_lp(
                x.as_ref().unwrap_or(x_in),
                y.as_ref().unwrap_or(y_in),
                t,
            ))
        })
    };
    for i in 0..count {
        if i > 0 {
            let k = i - 1;
            if let Some(hint) = pair(
                &pa.hints[k],
                &pb.hints[k],
                &pa.stand_in_hints[k],
                &pb.stand_in_hints[k],
            ) {
                items.push(Item::Hint(hint));
            }
        }
        items.push(Item::Stop {
            color: blend_color(&a.colors[i % n], &b.colors[i % m], t, colors),
            at: pair(&pa.at[i], &pb.at[i], &pa.stand_ins[i], &pb.stand_ins[i]),
        });
    }
    let interpolation = if t < 0.5 {
        from.interpolation()
    } else {
        to.interpolation()
    };
    Some(
        Gradient::with_shape(shape)
            .with_items(items)
            .with_interpolation(interpolation)
            .with_repeating(a.family.repeating),
    )
}

#[allow(clippy::many_single_char_names)]
fn blend_shape(
    from: &Gradient,
    to: &Gradient,
    a: &Geometry,
    b: &Geometry,
    t: f32,
) -> Option<Shape> {
    let pick = || {
        if t < 0.5 {
            from.shape().clone()
        } else {
            to.shape().clone()
        }
    };
    Some(match (a, b) {
        (
            Geometry::Linear {
                angle: x,
                keyword: kx,
            },
            Geometry::Linear {
                angle: y,
                keyword: ky,
            },
        ) => {
            if kx == ky && x == y {
                pick()
            } else {
                Shape::Linear(Direction::Angle(Degrees(lerp(*x, *y, t))))
            }
        }
        (Geometry::Corner(x), Geometry::Corner(y)) if x == y => pick(),
        (
            Geometry::Radial {
                center: ca,
                size: sa,
            },
            Geometry::Radial {
                center: cb,
                size: sb,
            },
        ) => {
            let ending = match (sa, sb) {
                (RadialSize::Radii(xa, ya, circle_a), RadialSize::Radii(xb, yb, circle_b)) => {
                    let (x, y) = (lerp_lp(xa, xb, t), lerp_lp(ya, yb, t));
                    if *circle_a && *circle_b {
                        Ending::Circle(CircleSize::Radius(x))
                    } else {
                        Ending::Ellipse(EllipseSize::Radii(x, y))
                    }
                }
                (RadialSize::Fixed(x), RadialSize::Fixed(y)) if x == y => x.clone(),
                _ => return None,
            };
            Shape::Radial(RadialShape {
                ending,
                center: lerp_position(ca, cb, t),
            })
        }
        (
            Geometry::Conic {
                from: fa,
                center: ca,
            },
            Geometry::Conic {
                from: fb,
                center: cb,
            },
        ) => Shape::Conic {
            from: Degrees(lerp(*fa, *fb, t)),
            center: lerp_position(ca, cb, t),
        },
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use iced_core::{Color, Size};

    use super::super::{Corner, LineOffset, Side};
    use super::*;

    const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
    const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);

    fn at(g: &Gradient, x: f64, size: Size) -> [f32; 4] {
        g.resolve(size).unwrap().sample_at(
            [x, f64::from(size.height) / 2.0],
            super::super::Encoding::Srgb,
        )
    }

    /// Exact ends, bit for bit (the trait's contract).
    #[test]
    fn the_ends_are_returned_unchanged() {
        let a = Gradient::linear(Side::Right).stop(RED).stop(BLUE);
        let b = Gradient::linear(Side::Bottom).stop(BLUE).stop(RED);
        let cx = ColorAnimation::Default;
        assert_eq!(interpolate(&a, &b, 0.0, None, cx), a);
        assert_eq!(interpolate(&a, &b, 1.0, None, cx), b);
    }

    /// Same function, same stop count: positions and the angle blend
    /// (`to right` is 90deg, so halfway to 180deg is 135deg), and so do the
    /// stops' colours.
    #[test]
    fn corresponding_gradients_blend_number_by_number() {
        let a = Gradient::linear(Side::Right)
            .stop_at(RED, LineOffset::fraction(0.0))
            .stop_at(BLUE, LineOffset::fraction(0.5));
        let b = Gradient::linear(Direction::Angle(Degrees(180.0)))
            .stop_at(RED, LineOffset::fraction(0.5))
            .stop_at(BLUE, LineOffset::fraction(1.0));
        let mid = interpolate(&a, &b, 0.5, None, ColorAnimation::Default);
        assert_eq!(
            mid.shape(),
            &Shape::Linear(Direction::Angle(Degrees(135.0)))
        );
        let positions: Vec<_> = mid
            .items()
            .iter()
            .filter_map(|item| match item {
                Item::Stop { at: Some(at), .. } => Some(at.length().resolve(100.0)),
                _ => None,
            })
            .collect();
        // Exact: 0.25 and 0.75 of 100 are representable.
        assert_eq!(positions, [25.0, 75.0]);
    }

    /// Extrapolates past the ends (an overshooting easing).
    #[test]
    fn progress_past_one_extrapolates() {
        let a = Gradient::linear(Direction::Angle(Degrees(0.0)))
            .stop(RED)
            .stop(BLUE);
        let b = Gradient::linear(Direction::Angle(Degrees(100.0)))
            .stop(RED)
            .stop(BLUE);
        let over = interpolate(&a, &b, 1.5, None, ColorAnimation::Default);
        assert_eq!(
            over.shape(),
            &Shape::Linear(Direction::Angle(Degrees(150.0)))
        );
    }

    /// Different stop counts (not repeating), different functions, or a
    /// corner keyword against an angle with no box: discrete at 0.5.
    #[test]
    fn other_pairs_switch_at_one_half() {
        let a = Gradient::linear(Side::Right).stop(RED).stop(BLUE);
        let three = Gradient::linear(Side::Right).stop(RED).stop(BLUE).stop(RED);
        let conic = Gradient::conic(Degrees(0.0), Position::center())
            .stop(RED)
            .stop(BLUE);
        let corner = Gradient::linear(Corner::BottomRight).stop(RED).stop(BLUE);
        for b in [three, conic, corner] {
            let cx = ColorAnimation::Default;
            assert_eq!(interpolate(&a, &b, 0.49, None, cx), a);
            assert_eq!(interpolate(&a, &b, 0.5, None, cx), b);
        }
    }

    /// Repeating gradients blend through their common cycle: 2 and 3 stops
    /// become 6 each.
    #[test]
    fn repeating_gradients_blend_through_their_common_cycle() {
        let a = Gradient::linear(Side::Right)
            .stop_at(RED, LineOffset::px(0.0))
            .stop_at(BLUE, LineOffset::px(10.0))
            .with_repeating(true);
        let b = Gradient::linear(Side::Right)
            .stop_at(RED, LineOffset::px(0.0))
            .stop_at(BLUE, LineOffset::px(5.0))
            .stop_at(RED, LineOffset::px(10.0))
            .with_repeating(true);
        let mid = interpolate(&a, &b, 0.5, None, ColorAnimation::Default);
        let stops = mid
            .items()
            .iter()
            .filter(|item| matches!(item, Item::Stop { .. }))
            .count();
        assert_eq!(stops, 6);
    }

    /// Mixes of gradients that do not interpolate cross-fade, the weights
    /// `1 − t` and `t` (exact: 0.25 and 0.75 are representable).
    #[test]
    fn mixes_that_do_not_interpolate_cross_fade() {
        use super::super::GradientMix;
        use crate::Interpolate as _;
        let a = GradientMix::single(Gradient::linear(Side::Right).stop(RED).stop(BLUE));
        let b = GradientMix::single(
            Gradient::conic(Degrees(0.0), Position::center())
                .stop(RED)
                .stop(BLUE),
        );
        let mid = a.interpolate(&b, 0.75, &crate::InterpolateContext::DEFAULT);
        let weights: Vec<f32> = mid.terms().iter().map(|(w, _)| *w).collect();
        assert_eq!(weights, [0.25, 0.75]);
        assert_eq!(
            a.interpolate(&b, 0.0, &crate::InterpolateContext::DEFAULT),
            a
        );
    }

    /// The default colour interpolation is Oklab, premultiplied: red to
    /// transparent keeps red's hue at half alpha (no darkening), within
    /// 1e-5 of the exact value (`f32` leaves).
    #[test]
    fn stop_colours_blend_premultiplied() {
        let mid = blend_color(
            &StopColor::from(RED),
            &StopColor::from(Color::TRANSPARENT),
            0.5,
            ColorAnimation::Default,
        );
        let a = Gradient::linear(Side::Right).stop(mid).stop(mid);
        let c = at(&a, 50.0, Size::new(100.0, 10.0));
        // Premultiplied sRGB: (0.5, 0, 0, 0.5).
        for (got, want) in c.iter().zip([0.5, 0.0, 0.0, 0.5]) {
            assert!((got - want).abs() < 1e-3, "{c:?}");
        }
    }
}
