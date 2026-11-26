//! The filter's oracle checked in its turn: closed-form pixels (exact areas
//! of hard stops, stripes, rings and wedges under the pixel's
//! parallelogram, and the exact mean of a clamped ramp) for both the filter
//! and the brute-force reference, and the reference against itself at
//! increasing depths, its observed error set against its own estimate.

// Geometry and colour channels, written out: points `p`, `q`, `a`, `b`,
// edges `d`, footprints `j`, channels `c`.
#![allow(clippy::many_single_char_names)]

use super::tests::{
    CLASSES, Cubature, REFERENCE_TOLERANCE_STEPS, Reference, Rng, property_case, reference,
    reference_to_tolerance,
};
use super::*;
use iced_core::{Color, Degrees, Size};

type Point = [f64; 2];

const BLACK: Color = Color::BLACK;
const WHITE: Color = Color::WHITE;
const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);

/// The pixel's parallelogram, relative to its centre `p`: `J·(u, v)` for
/// `u, v` in `[−½, ½]`, in order round it.
fn footprint(j: [[f32; 2]; 2]) -> Vec<Point> {
    let corner = |u: f64, v: f64| {
        [
            f64::from(j[0][0]) * u + f64::from(j[1][0]) * v,
            f64::from(j[0][1]) * u + f64::from(j[1][1]) * v,
        ]
    };
    vec![
        corner(-0.5, -0.5),
        corner(0.5, -0.5),
        corner(0.5, 0.5),
        corner(-0.5, 0.5),
    ]
}

fn translate(polygon: &[Point], by: Point) -> Vec<Point> {
    polygon
        .iter()
        .map(|q| [q[0] + by[0], q[1] + by[1]])
        .collect()
}

fn cross(a: Point, b: Point) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

/// The signed area (shoelace).
fn area(polygon: &[Point]) -> f64 {
    let n = polygon.len();
    (0..n)
        .map(|i| cross(polygon[i], polygon[(i + 1) % n]))
        .sum::<f64>()
        / 2.0
}

/// `∫ x dA` over the polygon, signed as [`area`].
fn moment(polygon: &[Point]) -> Point {
    let n = polygon.len();
    let mut m = [0.0; 2];
    for i in 0..n {
        let (a, b) = (polygon[i], polygon[(i + 1) % n]);
        let c = cross(a, b);
        m[0] += (a[0] + b[0]) * c;
        m[1] += (a[1] + b[1]) * c;
    }
    m.map(|v| v / 6.0)
}

/// The part of a convex polygon where `n · x ≤ c` (Sutherland–Hodgman).
fn clip(polygon: &[Point], n: Point, c: f64) -> Vec<Point> {
    let side = |q: Point| n[0] * q[0] + n[1] * q[1] - c;
    let mut out = Vec::new();
    for i in 0..polygon.len() {
        let (a, b) = (polygon[i], polygon[(i + 1) % polygon.len()]);
        let (sa, sb) = (side(a), side(b));
        if sa <= 0.0 {
            out.push(a);
        }
        if (sa < 0.0 && sb > 0.0) || (sa > 0.0 && sb < 0.0) {
            let k = sa / (sa - sb);
            out.push([a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1])]);
        }
    }
    out
}

/// The part of the polygon where `lo ≤ n · x < hi`.
fn band(polygon: &[Point], n: Point, lo: f64, hi: f64) -> Vec<Point> {
    clip(&clip(polygon, n, hi), [-n[0], -n[1]], -lo)
}

/// The signed area of the disk of radius `r` about the origin within the
/// triangle `(0, a, b)`: the edge cut where it crosses the circle, each
/// piece a triangle inside and a sector outside.
fn disk_in_triangle(a: Point, b: Point, r: f64) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let (qa, qb, qc) = (
        d[0] * d[0] + d[1] * d[1],
        a[0] * d[0] + a[1] * d[1],
        a[0] * a[0] + a[1] * a[1] - r * r,
    );
    let mut cuts = vec![0.0];
    let disc = qb * qb - qa * qc;
    if qa > 0.0 && disc > 0.0 {
        let root = disc.sqrt();
        for s in [(-qb - root) / qa, (-qb + root) / qa] {
            if s > 0.0 && s < 1.0 {
                cuts.push(s);
            }
        }
    }
    cuts.push(1.0);
    let at = |s: f64| [a[0] + s * d[0], a[1] + s * d[1]];
    cuts.windows(2)
        .map(|w| {
            let (p, q, mid) = (at(w[0]), at(w[1]), at(f64::midpoint(w[0], w[1])));
            if mid[0] * mid[0] + mid[1] * mid[1] < r * r {
                cross(p, q) / 2.0
            } else {
                r * r / 2.0 * cross(p, q).atan2(p[0] * q[0] + p[1] * q[1])
            }
        })
        .sum()
}

/// The signed area of the disk of radius `r` about the origin within the
/// polygon.
fn disk_area(polygon: &[Point], r: f64) -> f64 {
    let n = polygon.len();
    (0..n)
        .map(|i| disk_in_triangle(polygon[i], polygon[(i + 1) % n], r))
        .sum()
}

fn mix(parts: &[(f64, [f32; 4])]) -> [f64; 4] {
    let mut out = [0.0; 4];
    for (share, colour) in parts {
        for c in 0..4 {
            out[c] += share * f64::from(colour[c]);
        }
    }
    out
}

/// A linear field's position at `p` on the line as CSS measures it (from
/// the line's start, where the field measures `t` from its first stop:
/// `Resolved::origin_t` is the difference), and its direction, in `f64`.
fn linear(resolved: &Resolved, p: [f32; 2]) -> (f64, Point) {
    let Field::Linear { origin, direction } = resolved.field else {
        panic!("not linear: {:?}", resolved.field);
    };
    let n = direction.map(f64::from);
    let s = (f64::from(p[0]) - f64::from(origin[0])) * n[0]
        + (f64::from(p[1]) - f64::from(origin[1])) * n[1];
    (s + resolved.origin_t(), n)
}

/// The reference's integrand rounds `t` to `f32` before sampling, which
/// moves an edge by up to half an `f32` step of `t`: within this (in
/// steps) of the closed form beyond its own estimate.
const F32_ALLOWANCE_STEPS: f64 = 0.002;

/// The deeper reference the analytic cases also check: on their first
/// case each by default, on all with `REFERENCE_DEEP=1` (long).
const DEEP: Cubature = Cubature {
    min_depth: 5,
    feature_depth: 9,
    max_depth: 11,
    cell_tolerance: 2e-7,
    budget: 1 << 18,
};

fn deep_everywhere() -> bool {
    std::env::var("REFERENCE_DEEP").is_ok_and(|v| v == "1")
}

/// The filter, the property's reference (deepened to converge, see
/// [`reference_to_tolerance`]) and, if `deep`, [`DEEP`] against the
/// closed form `exact`: the filter within half a step; each reference
/// within its own estimate, and within the stated tolerance wherever it
/// claims to have converged (an unconverged one is reported).
fn check(
    name: &str,
    resolved: &Resolved,
    p: [f32; 2],
    j: [[f32; 2]; 2],
    exact: [f64; 4],
    deep: bool,
) {
    let off = |v: [f64; 4]| (0..4).map(|c| (v[c] - exact[c]).abs()).fold(0.0, f64::max) * 255.0;
    let filter_value = resolved.pixel(p, j).map(f64::from);
    let filter = off(filter_value);
    let (reference, used) = reference_to_tolerance(resolved, p, j, Cubature::DEFAULT);
    let mut references = vec![(reference, off(reference.value))];
    if deep || deep_everywhere() {
        let deep = super::tests::reference(resolved, p, j, DEEP);
        references.push((deep, off(deep.value)));
    }
    let row: Vec<String> = references
        .iter()
        .map(|(r, observed)| {
            format!(
                "{observed:.4} (estimate {:.4}{})",
                r.estimate_steps(),
                if r.converged() { "" } else { " UNCONVERGED" }
            )
        })
        .collect();
    eprintln!(
        "analytic {name:<48} filter {filter:.4}  reference to depth {} {} steps",
        used.max_depth,
        row.join("  deep ")
    );
    let context =
        || format!("{name}: exact {exact:?}, filter {filter_value:?}, references {references:?}");
    assert!(filter <= 0.5, "filter {filter:.4} steps off: {}", context());
    for (r, observed) in &references {
        // Honest: within its own estimate; and never converged falsely.
        assert!(
            *observed <= r.estimate_steps() + F32_ALLOWANCE_STEPS,
            "reference {observed:.4} steps off, beyond its estimate {:.4}: {}",
            r.estimate_steps(),
            context()
        );
        assert!(
            !r.converged() || *observed <= REFERENCE_TOLERANCE_STEPS,
            "reference converged falsely: {}",
            context()
        );
    }
}

/// The footprints whose cases the deep reference checks by default: the
/// hardest for the reference (long thin edges and slivers).
fn targeted(footprint: &str) -> bool {
    matches!(footprint, "needle along the edge" | "diag(16, 1)")
}

fn rotation(degrees: f32, s1: f32, s2: f32) -> [[f32; 2]; 2] {
    let (sin, cos) = degrees.to_radians().sin_cos();
    [[cos * s1, sin * s1], [-sin * s2, cos * s2]]
}

/// Footprints for the analytic cases: the identity, rotated and
/// anisotropic, sheared, needle-thin, and stretched.
fn footprints() -> [(&'static str, [[f32; 2]; 2]); 6] {
    [
        ("identity", [[1.0, 0.0], [0.0, 1.0]]),
        ("rotated 17° 3×0.4", rotation(17.0, 3.0, 0.4)),
        ("sheared", [[2.0, 1.0], [0.5, -4.0]]),
        ("needle along the edge", rotation(91.0, 9.0, 0.03)),
        ("rotated 63° 0.2×5", rotation(63.0, 0.2, 5.0)),
        ("diag(16, 1)", [[16.0, 0.0], [0.0, 1.0]]),
    ]
}

/// A hard stop under axis-aligned, rotated and anisotropic footprints: the
/// exact area on each side of the edge.
#[test]
fn hard_stops_match_their_areas() {
    for degrees in [90.0, 30.0, 201.0] {
        let resolved = Gradient::linear(Degrees(degrees))
            .stop_at(RED, LineOffset::amount(0.0))
            .stop_at(RED, LineOffset::amount(37.25))
            .stop_at(BLUE, LineOffset::amount(37.25))
            .stop_at(BLUE, LineOffset::amount(80.0))
            .resolve(Size::new(60.0, 50.0))
            .unwrap();
        let (red, blue) = (resolved.sample(20.0), resolved.sample(50.0));
        for (name, j) in footprints() {
            let polygon = footprint(j);
            let whole = area(&polygon);
            // Pixels whose centre is on the edge and a little either side.
            for shift in [0.0_f32, 0.3, -1.1] {
                let centre = [30.0_f32, 25.0];
                let (s, n) = linear(&resolved, centre);
                let to_edge = (37.25 - s) as f32 + shift;
                let p = [
                    centre[0] + to_edge * n[0] as f32,
                    centre[1] + to_edge * n[1] as f32,
                ];
                let (s, n) = linear(&resolved, p);
                let below = area(&clip(&polygon, n, 37.25 - s)) / whole;
                check(
                    &format!("hard stop {degrees}° {name} {shift:+}"),
                    &resolved,
                    p,
                    j,
                    mix(&[(below, red), (1.0 - below, blue)]),
                    targeted(name),
                );
            }
        }
    }
}

/// Stripes far narrower than the footprint: the exact share of each
/// colour over every whole period and the partial ones at the ends.
#[test]
fn narrow_repeats_match_their_areas() {
    for (period, width) in [(0.7_f32, 0.3_f32), (0.05, 0.0125)] {
        let resolved = Gradient::linear(Degrees(70.0))
            .stop_at(RED, LineOffset::amount(0.0))
            .stop_at(RED, LineOffset::amount(width))
            .stop_at(BLUE, LineOffset::amount(width))
            .stop_at(BLUE, LineOffset::amount(period))
            .with_repeating(true)
            .resolve(Size::new(60.0, 50.0))
            .unwrap();
        let (red, blue) = (resolved.sample(width / 2.0), resolved.sample(period - 1e-3));
        let (period, width) = (f64::from(period), f64::from(width));
        for (name, j) in [
            ("20 wide", [[20.0, 0.0], [0.0, 1.0]]),
            ("rotated 160° 7.3×7.3", rotation(160.0, 7.3, 7.3)),
        ] {
            let p = [30.3, 24.1];
            let (s, n) = linear(&resolved, p);
            let polygon = footprint(j);
            let whole = area(&polygon);
            let along: Vec<f64> = polygon
                .iter()
                .map(|q| s + n[0] * q[0] + n[1] * q[1])
                .collect();
            let (lo, hi) = along
                .iter()
                .fold((f64::MAX, f64::MIN), |(lo, hi), t| (lo.min(*t), hi.max(*t)));
            let mut red_share = 0.0;
            let mut k = (lo / period).floor();
            while k * period <= hi {
                red_share += area(&band(&polygon, n, k * period - s, k * period + width - s));
                k += 1.0;
            }
            let red_share = red_share / whole;
            check(
                &format!("stripes {period}/{width} {name}"),
                &resolved,
                p,
                j,
                mix(&[(red_share, red), (1.0 - red_share, blue)]),
                false,
            );
        }
    }
}

/// A linear ramp under trapezoid footprints that reach both pads: the
/// exact mean of the clamped ramp, from the area and first moment of the
/// footprint between its ends.
#[test]
fn clamped_ramps_match_their_means() {
    let resolved = Gradient::linear(Degrees(115.0))
        .stop_at(BLACK, LineOffset::amount(10.0))
        .stop_at(WHITE, LineOffset::amount(13.0))
        .resolve(Size::new(40.0, 30.0))
        .unwrap();
    let (a, b) = (10.0, 13.0);
    let (lo, hi) = (resolved.sample(0.0), resolved.sample(20.0));
    for (name, j) in footprints() {
        for p in [[20.0_f32, 15.0], [18.7, 14.2], [21.9, 13.1]] {
            let (s, n) = linear(&resolved, p);
            let polygon = footprint(j);
            let whole = area(&polygon);
            let below = area(&clip(&polygon, n, a - s)) / whole;
            let ramp = band(&polygon, n, a - s, b - s);
            let ramp_area = area(&ramp);
            // The mean of (t − a)/(b − a) over the ramp's part: `t` is
            // linear, so its value at that part's centroid.
            let ramp_mean = if ramp_area.abs() > 0.0 {
                let m = moment(&ramp);
                let centroid = [m[0] / ramp_area, m[1] / ramp_area];
                (s + n[0] * centroid[0] + n[1] * centroid[1] - a) / (b - a)
            } else {
                0.0
            };
            let ramp_share = ramp_area / whole;
            let above = 1.0 - below - ramp_share;
            let mut exact = mix(&[(below, lo), (above, hi)]);
            for c in 0..4 {
                exact[c] += ramp_share
                    * (f64::from(lo[c]) + (f64::from(hi[c]) - f64::from(lo[c])) * ramp_mean);
            }
            check(
                &format!("clamped ramp {name} at {p:?}"),
                &resolved,
                p,
                j,
                exact,
                targeted(name),
            );
        }
    }
}

/// A zero-width ellipse (`t = |x − c|`) with coincident stops at `d`:
/// black only where `|x − c| < d`, the exact area of that band; at
/// `d = 0` white everywhere.
#[test]
fn a_zero_width_band_matches_its_area() {
    for d in [0.01_f32, 0.0, 0.75] {
        let resolved = Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
            LengthPercentage::px(0.0),
            LengthPercentage::px(20.0),
        )))
        .stop_at(BLACK, LineOffset::amount(d))
        .stop_at(WHITE, LineOffset::amount(d))
        .resolve(Size::new(40.0, 40.0))
        .unwrap();
        let Field::ZeroWidth { centre } = resolved.field else {
            panic!("{:?}", resolved.field);
        };
        let (black, white) = (resolved.sample(d / 2.0 - 1.0), resolved.sample(d + 1.0));
        let mut cases = footprints().to_vec();
        cases.push(("stretched along y by 10⁸", [[1.0, 0.0], [0.3, 1e8]]));
        for (name, j) in cases {
            for x in [20.031_25_f32, 20.0, 20.6, 19.2] {
                let p = [x, 20.0];
                let polygon = translate(&footprint(j), [f64::from(x) - f64::from(centre), 0.0]);
                let whole = area(&polygon);
                let inside = area(&band(&polygon, [1.0, 0.0], -f64::from(d), f64::from(d))) / whole;
                check(
                    &format!("zero width d {d} {name} at {x}"),
                    &resolved,
                    p,
                    j,
                    mix(&[(inside, black), (1.0 - inside, white)]),
                    targeted(name),
                );
            }
        }
    }
}

/// A zero-height ellipse is its last stop's colour under every footprint.
#[test]
fn a_zero_height_ellipse_is_its_last_colour() {
    let resolved = Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
        LengthPercentage::px(12.0),
        LengthPercentage::px(0.0),
    )))
    .stop(RED)
    .stop_at(BLUE, LineOffset::fraction(0.4))
    .stop(WHITE)
    .resolve(Size::new(40.0, 40.0))
    .unwrap();
    let after = resolved.sample(1e9);
    for (name, j) in footprints() {
        check(
            &format!("zero height {name}"),
            &resolved,
            [20.0, 20.0],
            j,
            mix(&[(1.0, after)]),
            true,
        );
    }
}

/// A conic wedge — white over `[from, from + w)`, black elsewhere — under
/// footprints at, by and away from the centre: the exact area of the
/// footprint between the wedge's two rays.
#[test]
fn conic_wedges_match_their_areas() {
    for (from, w) in [(0.0_f32, 45.0_f32), (30.0, 100.0), (200.0, 7.5)] {
        let resolved = Gradient::conic(Degrees(from), Position::center())
            .stop_at(WHITE, LineOffset::fraction(0.0))
            .stop_at(WHITE, LineOffset::fraction(w / 360.0))
            .stop_at(BLACK, LineOffset::fraction(w / 360.0))
            .stop_at(BLACK, LineOffset::fraction(1.0))
            .resolve(Size::new(40.0, 40.0))
            .unwrap();
        let Field::Conic { centre, from } = resolved.field else {
            panic!("{:?}", resolved.field);
        };
        let (white, black) = (resolved.sample(w / 2.0), resolved.sample(359.0));
        // The rays at `from` and `from + w`, `(sin θ, −cos θ)` (0° up,
        // clockwise); the wedge is where `q` turns clockwise from the
        // first and anticlockwise from the second (w ≤ 180°).
        let ray = |deg: f64| {
            let (sin, cos) = deg.to_radians().sin_cos();
            [sin, -cos]
        };
        let (d1, d2) = (ray(f64::from(from)), ray(f64::from(from) + f64::from(w)));
        for (name, j) in footprints() {
            for offset in [[0.0_f32, 0.0], [0.3, -0.2], [1.7, 2.9], [-6.0, 0.4]] {
                let p = [centre[0] + offset[0], centre[1] + offset[1]];
                let polygon = translate(
                    &footprint(j),
                    [
                        f64::from(p[0]) - f64::from(centre[0]),
                        f64::from(p[1]) - f64::from(centre[1]),
                    ],
                );
                let whole = area(&polygon);
                let wedge = clip(&clip(&polygon, [d1[1], -d1[0]], 0.0), [-d2[1], d2[0]], 0.0);
                let share = area(&wedge) / whole;
                check(
                    &format!("conic wedge {from}°+{w}° {name} at {offset:?}"),
                    &resolved,
                    p,
                    j,
                    mix(&[(share, white), (1.0 - share, black)]),
                    targeted(name),
                );
            }
        }
    }
}

/// A hard ring, on a circle and on a 100-to-1 ellipse, plain and
/// repeating far narrower than the footprint: the exact area inside each
/// circle (in the ellipse's metric, where it is a circle).
#[test]
fn hard_rings_match_their_areas() {
    for (rx, ry) in [(10.0_f32, 10.0_f32), (30.0, 0.3)] {
        for repeating in [false, true] {
            // Repeating: rings 0.25 apart across the footprint (in `t`;
            // on the thin ellipse 0.1 px apart vertically).
            let (edge, period) = match (repeating, ry < 1.0) {
                (false, _) => (6.5, 13.0),
                (true, false) => (0.1, 0.25),
                (true, true) => (4.0, 10.0),
            };
            let resolved = Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
                LengthPercentage::px(rx),
                LengthPercentage::px(ry),
            )))
            .stop_at(RED, LineOffset::amount(0.0))
            .stop_at(RED, LineOffset::amount(edge))
            .stop_at(BLUE, LineOffset::amount(edge))
            .stop_at(BLUE, LineOffset::amount(period))
            .with_repeating(repeating)
            .resolve(Size::new(40.0, 40.0))
            .unwrap();
            let Field::Radial { centre, ratio } = resolved.field else {
                panic!("{:?}", resolved.field);
            };
            let (red, blue) = (resolved.sample(edge / 2.0), resolved.sample(edge + 1e-3));
            let ratio = f64::from(ratio);
            // Repeating, each pixel crosses tens of rings: fewer cases (the
            // reference is slow there, and seldom converges).
            let all = footprints();
            let (footprints, offsets): (&[_], &[[f32; 2]]) = if repeating {
                (&all[..3], &[[6.4, 0.0], [0.0, 0.0]])
            } else {
                (&all, &[[6.4, 0.0], [0.2, 0.01], [0.0, 0.0]])
            };
            for &(name, j) in footprints {
                for offset in offsets {
                    let p = [centre[0] + offset[0], centre[1] + offset[1]];
                    // In the metric where `t` is the distance from the
                    // centre.
                    let polygon: Vec<Point> = translate(
                        &footprint(j),
                        [
                            f64::from(p[0]) - f64::from(centre[0]),
                            f64::from(p[1]) - f64::from(centre[1]),
                        ],
                    )
                    .iter()
                    .map(|q| [q[0], q[1] * ratio])
                    .collect();
                    let whole = area(&polygon);
                    let red_share = if repeating {
                        let far = polygon.iter().map(|q| q[0].hypot(q[1])).fold(0.0, f64::max);
                        let (edge, period) = (f64::from(edge), f64::from(period));
                        let mut share = 0.0;
                        let mut k = 0.0;
                        while k * period < far {
                            share += disk_area(&polygon, k * period + edge)
                                - disk_area(&polygon, k * period);
                            k += 1.0;
                        }
                        share / whole
                    } else {
                        disk_area(&polygon, f64::from(edge)) / whole
                    };
                    check(
                        &format!(
                            "ring {rx}×{ry}{} {name} at {offset:?}",
                            if repeating { " repeating" } else { "" }
                        ),
                        &resolved,
                        p,
                        j,
                        mix(&[(red_share, red), (1.0 - red_share, blue)]),
                        !repeating && targeted(name),
                    );
                }
            }
        }
    }
}

// ---- the reference's convergence --------------------------------------------

/// The reference against a far deeper one (the "truth"), per class and
/// per configuration: the observed error against the reference's own
/// estimate, how often the estimate is exceeded, and whether a reference
/// that claims to have converged agrees with the truth to the stated
/// tolerance. `REFERENCE_CONVERGENCE_CASES=n` takes the property's first
/// `n` cases (long: run in release); by default only [`TARGETED`], the
/// cases the long runs found hardest. Fails if the property's reference
/// (deepened as it is there) claims a convergence it has not reached.
#[test]
#[allow(clippy::cast_lossless, clippy::too_many_lines)] // a measurement, written out
fn the_reference_converges() {
    // Per configuration and class.
    #[derive(Clone, Copy, Default)]
    struct Tally {
        cases: usize,
        unconverged: usize,
        /// The worst observed error where the reference claims to have
        /// converged, and its worst estimate there.
        observed: f64,
        estimate: f64,
        /// The worst observed error over every case.
        observed_any: f64,
        /// Cases whose observed error exceeds their estimate.
        beyond_estimate: usize,
        /// Cases claiming convergence more than the tolerance off.
        false_convergence: usize,
        seconds: f64,
    }
    let var = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<u32>().ok());
    let long = std::env::var("REFERENCE_CONVERGENCE_CASES").is_ok();
    let truth_cubature = Cubature {
        min_depth: 6,
        feature_depth: 9,
        max_depth: var("REFERENCE_TRUTH_DEPTH").unwrap_or(if long { 12 } else { 11 }),
        cell_tolerance: 2e-8,
        budget: 1 << var("REFERENCE_TRUTH_BUDGET").unwrap_or(20),
    };
    let property = Cubature::from_env();
    // The last one is deepened as the property does.
    let configurations = [
        (
            "min depth 4, no feature depth (round 4)",
            Cubature {
                feature_depth: 0,
                ..Cubature::DEFAULT
            },
        ),
        (
            "min depth 7, no feature depth",
            Cubature {
                min_depth: 7,
                feature_depth: 0,
                ..Cubature::DEFAULT
            },
        ),
        ("default (feature depth 7)", Cubature::DEFAULT),
        ("the property's, deepened", property),
    ];
    let count: Option<usize> = std::env::var("REFERENCE_CONVERGENCE_CASES")
        .ok()
        .and_then(|v| v.parse().ok());
    let wanted: Vec<usize> = match count {
        Some(n) => (0..n).collect(),
        None => TARGETED.to_vec(),
    };
    let last = wanted.iter().copied().max().unwrap_or(0);
    let mut rng = Rng::new(4242);
    let mut cases = Vec::new();
    for case in 0..=last {
        if let Some(c) = property_case(&mut rng)
            && wanted.contains(&case)
        {
            cases.push((case, c));
        }
    }
    // Each case on its own: the truth, then each configuration's reference
    // and its time.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let measured = std::sync::Mutex::new(Vec::new());
    let threads = var("REFERENCE_CONVERGENCE_THREADS").map_or_else(
        || std::thread::available_parallelism().map_or(1, |n| n.get() / 2),
        |n| n as usize,
    );
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((_, c)) = cases.get(i) else {
                        break;
                    };
                    let truth = reference(&c.resolved, c.p, c.j, truth_cubature);
                    let runs: Vec<(Reference, f64)> = configurations
                        .iter()
                        .enumerate()
                        .map(|(k, (_, cubature))| {
                            let start = std::time::Instant::now();
                            let r = if k + 1 == configurations.len() {
                                reference_to_tolerance(&c.resolved, c.p, c.j, *cubature).0
                            } else {
                                reference(&c.resolved, c.p, c.j, *cubature)
                            };
                            (r, start.elapsed().as_secs_f64())
                        })
                        .collect();
                    let mut measured = measured.lock().unwrap();
                    measured.push((i, truth, runs));
                    if measured.len() % 100 == 0 {
                        eprintln!("{} of {} cases measured", measured.len(), cases.len());
                    }
                }
            });
        }
    });
    let mut measured = measured.into_inner().unwrap();
    measured.sort_by_key(|(i, _, _)| *i);
    let mut tally = vec![[Tally::default(); 7]; configurations.len()];
    let mut filter_worst = [0.0_f64; 7];
    let (mut truth_worst, mut truth_unconverged) = (0.0_f64, 0);
    let mut failures = Vec::new();
    for (i, truth, runs) in measured {
        let (case, c) = &cases[i];
        let class = c.class;
        // A truth not within half the tolerance measures nothing.
        if truth.exhausted || truth.estimate_steps() > REFERENCE_TOLERANCE_STEPS / 2.0 {
            truth_unconverged += 1;
            eprintln!(
                "case {case} ({}): the truth's estimate is {:.4} steps{}; not measured",
                CLASSES[class],
                truth.estimate_steps(),
                if truth.exhausted {
                    ", out of budget"
                } else {
                    ""
                }
            );
            continue;
        }
        truth_worst = truth_worst.max(truth.estimate_steps());
        filter_worst[class] =
            filter_worst[class].max(truth.off(c.resolved.pixel(c.p, c.j).map(f64::from)));
        for (k, ((name, _), (r, seconds))) in configurations.iter().zip(runs).enumerate() {
            let observed = truth.off(r.value);
            let t = &mut tally[k][class];
            t.seconds += seconds;
            t.cases += 1;
            t.observed_any = t.observed_any.max(observed);
            // Beyond what the truth's estimate and `f32` sampling allow.
            let slack = truth.estimate_steps() + F32_ALLOWANCE_STEPS;
            if observed > r.estimate_steps() + slack {
                t.beyond_estimate += 1;
            }
            if r.converged() {
                t.observed = t.observed.max(observed);
                t.estimate = t.estimate.max(r.estimate_steps());
                if observed > REFERENCE_TOLERANCE_STEPS + slack {
                    t.false_convergence += 1;
                    failures.push((
                        k,
                        format!(
                            "{name}: case {case} ({}): {observed:.4} steps from the truth, estimate {:.4} (truth's {:.4}): {:?} at {:?} J {:?}",
                            CLASSES[class],
                            r.estimate_steps(),
                            truth.estimate_steps(),
                            c.gradient,
                            c.p,
                            c.j
                        ),
                    ));
                }
            } else {
                t.unconverged += 1;
            }
        }
    }
    eprintln!(
        "truth {truth_cubature:?}: largest estimate {truth_worst:.5} steps, {truth_unconverged} cases not measured"
    );
    for ((name, cubature), rows) in configurations.iter().zip(&tally) {
        eprintln!("reference {name}: {cubature:?}");
        for (class, t) in CLASSES.iter().zip(rows) {
            if t.cases > 0 {
                eprintln!(
                    "  {class:<13} cases {:>5}  unconverged {:>3}  converged: observed ≤ {:.4}, estimate ≤ {:.4}; any: observed ≤ {:.4}  beyond estimate {}  false convergence {}  {:.1} s",
                    t.cases,
                    t.unconverged,
                    t.observed,
                    t.estimate,
                    t.observed_any,
                    t.beyond_estimate,
                    t.false_convergence,
                    t.seconds
                );
            }
        }
    }
    eprintln!(
        "the filter against the truth, by class ({}): {filter_worst:.4?} steps",
        CLASSES.join(", ")
    );
    for (_, f) in &failures {
        eprintln!("false convergence: {f}");
    }
    let own: Vec<&String> = failures
        .iter()
        .filter(|(k, _)| k + 1 == configurations.len())
        .map(|(_, f)| f)
        .collect();
    assert!(
        own.is_empty(),
        "the property's reference converged falsely: {own:#?}"
    );
    assert!(
        long || truth_unconverged == 0,
        "a targeted case went unmeasured: the truth did not converge"
    );
}

/// The property cases the long convergence runs found hardest for the
/// reference, run by default by [`the_reference_converges`]: thin
/// ellipses on which the round-4 reference (minimum depth 4, no feature
/// depth) claimed convergence 0.11 and 0.084 of a step from the truth
/// (estimates 0.041 and 0.009).
const TARGETED: [usize; 2] = [198, 349];
