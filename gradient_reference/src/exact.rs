//! A pixel's box-filtered value with the painted shape's coverage taken
//! ANALYTICALLY (D73): the pixel is integrated column by column, each
//! column only over the `y` interval the rounded rectangle covers there
//! (its corner arcs solved in closed form), so no sliver of coverage can
//! fall between samples. Both integrals are globally adaptive
//! Gauss–Kronrod (G7–K15) with the stated tolerance, split first at every
//! point where the integrand is known not to be smooth: the shape's edges,
//! its corner zones and where its arcs cross the pixel's rows; and, for
//! linear gradients, every stop (of every period) the pixel sees.
//!
//! Each result carries the integrator's own error ESTIMATE (`|K15 − G7|`,
//! summed). An estimate is not a bound; the bound is demonstrated by the
//! tests: the coverage against its closed form ([`coverage`]), and every
//! evidence pixel against itself at a tolerance a hundred times tighter.

use crate::{Kind, Line, Placement};

/// Kronrod nodes (positive half, the centre last) and weights; Gauss
/// weights for the odd-indexed nodes and the centre (QUADPACK `qk15`).
const XGK: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0,
];
const WGK: [f64; 8] = [
    0.022_935_322_010_529_22,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_2,
    0.140_653_259_715_525_9,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_8,
];
const WG: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_7,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

type V = [f64; 4];

fn add(a: V, b: V, s: f64) -> V {
    [
        a[0] + b[0] * s,
        a[1] + b[1] * s,
        a[2] + b[2] * s,
        a[3] + b[3] * s,
    ]
}

/// One G7–K15 panel: the Kronrod value and `max |K − G|`.
fn panel(f: &mut impl FnMut(f64) -> V, a: f64, b: f64) -> (V, f64) {
    let (c, h) = ((a + b) / 2.0, (b - a) / 2.0);
    let fc = f(c);
    let mut k = [0.0; 4];
    let mut g = [0.0; 4];
    k = add(k, fc, WGK[7]);
    g = add(g, fc, WG[3]);
    for j in 0..7 {
        let x = h * XGK[j];
        let pair = add(f(c - x), f(c + x), 1.0);
        k = add(k, pair, WGK[j]);
        if j % 2 == 1 {
            g = add(g, pair, WG[j / 2]);
        }
    }
    let k = k.map(|v| v * h);
    let err = (0..4).map(|i| (k[i] - g[i] * h).abs()).fold(0.0, f64::max);
    (k, err)
}

/// The integral of `f` over `[a, b]` split at `breaks`: global adaptive
/// G7–K15 (the panel of largest estimated error halved) until the summed
/// estimate is at most `tol` or `limit` panels are used; the value and the
/// summed estimate.
fn integrate(f: &mut impl FnMut(f64) -> V, a: f64, b: f64, breaks: &[f64], tol: f64) -> (V, f64) {
    const LIMIT: usize = 4000;
    let mut cuts = vec![a];
    cuts.extend(breaks.iter().copied().filter(|&x| x > a && x < b));
    cuts.push(b);
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let mut heap: std::collections::BinaryHeap<Panel> = cuts
        .windows(2)
        .filter(|w| w[1] > w[0])
        .map(|w| {
            let (v, e) = panel(f, w[0], w[1]);
            Panel(e, w[0], w[1], v)
        })
        .collect();
    let mut total: f64 = heap.iter().map(|p| p.0).sum();
    while total > tol && heap.len() < LIMIT {
        let Some(worst) = heap.peek() else { break };
        let (x0, x1) = (worst.1, worst.2);
        let m = (x0 + x1) / 2.0;
        if m <= x0 || m >= x1 {
            // Cannot split further in f64: its estimate stays in the total.
            break;
        }
        let worst = heap.pop().unwrap();
        let (l, el) = panel(f, x0, m);
        let (r, er) = panel(f, m, x1);
        total += el + er - worst.0;
        heap.push(Panel(el, x0, m, l));
        heap.push(Panel(er, m, x1, r));
    }
    // Re-summed (the running total drifts by rounding).
    let mut sum = [0.0; 4];
    let mut estimate = 0.0;
    for p in &heap {
        sum = add(sum, p.3, 1.0);
        estimate += p.0;
    }
    (sum, estimate)
}

/// A panel: its estimate (the heap's order), its ends and its value.
struct Panel(f64, f64, f64, V);

impl PartialEq for Panel {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0).is_eq()
    }
}
impl Eq for Panel {}
impl PartialOrd for Panel {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Panel {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

// ---- the shape, column by column -------------------------------------------

/// A corner: index 0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left
/// (as `Placement::radii`), its ellipse centre and radii, if rounded.
fn corner(p: &Placement, i: usize) -> Option<(f64, f64, f64, f64)> {
    let [l, t, r, b] = p.rect;
    let [rx, ry] = p.radii[i];
    if rx <= 0.0 || ry <= 0.0 {
        return None;
    }
    let cx = if i == 0 || i == 3 { l + rx } else { r - rx };
    let cy = if i < 2 { t + ry } else { b - ry };
    Some((cx, cy, rx, ry))
}

/// Whether `x` is in corner `i`'s zone (beyond its ellipse centre).
fn in_zone(i: usize, x: f64, cx: f64) -> bool {
    if i == 0 || i == 3 { x < cx } else { x > cx }
}

/// The ellipse's half-height at `x`: `ry·√(1 − ((x − cx)/rx)²)`.
fn half(x: f64, cx: f64, rx: f64, ry: f64) -> f64 {
    let u = (x - cx) / rx;
    ry * (1.0 - u * u).max(0.0).sqrt()
}

/// The shape's covered `y` interval in column `x`, if any.
fn column(p: &Placement, x: f64) -> Option<(f64, f64)> {
    let [l, t, r, b] = p.rect;
    if x < l || x > r {
        return None;
    }
    let (mut top, mut bottom) = (t, b);
    for i in 0..4 {
        if let Some((cx, cy, rx, ry)) = corner(p, i)
            && in_zone(i, x, cx)
        {
            if i < 2 {
                top = top.max(cy - half(x, cx, rx, ry));
            } else {
                bottom = bottom.min(cy + half(x, cx, rx, ry));
            }
        }
    }
    (bottom > top).then_some((top, bottom))
}

/// Where in `(x0, x1)` the covered interval's ends are not smooth or cross
/// the rows `y0` and `y1`: the rectangle's sides, every corner zone's edge,
/// and every arc's crossings of the two rows (solved in closed form).
fn coverage_breaks(p: &Placement, x0: f64, x1: f64, y0: f64, y1: f64) -> Vec<f64> {
    let [l, _, r, _] = p.rect;
    let mut out = vec![l, r];
    for i in 0..4 {
        if let Some((cx, cy, rx, ry)) = corner(p, i) {
            out.push(cx);
            for y in [y0, y1] {
                // |y − cy| = ry·√(1 − u²) ⇒ u = ±√(1 − ((y − cy)/ry)²).
                let s = (y - cy) / ry;
                if s.abs() <= 1.0 {
                    let u = (1.0 - s * s).sqrt();
                    let x = if i == 0 || i == 3 {
                        cx - rx * u
                    } else {
                        cx + rx * u
                    };
                    out.push(x);
                }
            }
        }
    }
    out.retain(|&x| x > x0 && x < x1);
    out
}

/// The exact covered area of device pixel `(px, py)`: the integral of the
/// covered length of each column, in closed form on each piece between
/// `coverage_breaks` (a flat side's length is linear in `x`; an arc's
/// integral is `rx·ry·(u√(1 − u²) + asin u)/2`).
#[must_use]
pub fn coverage(p: &Placement, px: i64, py: i64) -> f64 {
    let (x0, x1) = (px as f64, px as f64 + 1.0);
    let (y0, y1) = (py as f64, py as f64 + 1.0);
    let mut cuts = vec![x0];
    cuts.extend(coverage_breaks(p, x0, x1, y0, y1));
    cuts.push(x1);
    cuts.sort_by(f64::total_cmp);
    // ∫ of the arc's half-height over [a, b].
    let arc = |a: f64, b: f64, cx: f64, rx: f64, ry: f64| {
        let prim = |x: f64| {
            let u = ((x - cx) / rx).clamp(-1.0, 1.0);
            rx * ry * (u * (1.0 - u * u).max(0.0).sqrt() + u.asin()) / 2.0
        };
        prim(b) - prim(a)
    };
    let mut area = 0.0;
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b <= a {
            continue;
        }
        let m = (a + b) / 2.0;
        let Some((top, bottom)) = column(p, m) else {
            continue;
        };
        let (lo, hi) = (top.max(y0), bottom.min(y1));
        if hi <= lo {
            continue;
        }
        // The active bound on this piece, picked at its midpoint (no two
        // candidates cross inside a piece: their crossings are its ends):
        // the pixel's row, the flat side, or an arc `cy ∓ half`. Each as
        // (value at the midpoint, integral over the piece).
        let edge = |want_top: bool| -> f64 {
            let [_, t, _, bt] = p.rect;
            let width = b - a;
            let row = if want_top { y0 } else { y1 };
            let flat = if want_top { t } else { bt };
            let mut candidates = vec![(row, row * width), (flat, flat * width)];
            for i in 0..4 {
                if (i < 2) != want_top {
                    continue;
                }
                if let Some((cx, cy, rx, ry)) = corner(p, i)
                    && in_zone(i, m, cx)
                {
                    let h = arc(a, b, cx, rx, ry);
                    candidates.push(if want_top {
                        (cy - half(m, cx, rx, ry), cy * width - h)
                    } else {
                        (cy + half(m, cx, rx, ry), cy * width + h)
                    });
                }
            }
            let pick = if want_top {
                candidates.iter().max_by(|x, y| x.0.total_cmp(&y.0))
            } else {
                candidates.iter().min_by(|x, y| x.0.total_cmp(&y.0))
            };
            pick.unwrap().1
        };
        area += edge(false) - edge(true);
    }
    area
}

// ---- the gradient's own discontinuities ------------------------------------

/// The stop positions of `line` (every period's, if repeating) whose `t`
/// lies in `[t0, t1]`; `None` if there would be more than `cap`.
fn stops_between(line: &Line, t0: f64, t1: f64, cap: usize) -> Option<Vec<f64>> {
    let (t0, t1) = (t0.min(t1), t0.max(t1));
    let n = line.stops.len();
    let (first, last) = (line.stops[0].1, line.stops[n - 1].1);
    let period = last - first;
    let mut out = Vec::new();
    if line.repeating && n > 1 && period > 1e-9 {
        let k0 = ((t0 - first) / period).floor() as i64 - 1;
        let k1 = ((t1 - first) / period).ceil() as i64 + 1;
        if (k1 - k0) as usize * n > cap {
            return None;
        }
        for k in k0..=k1 {
            for s in &line.stops {
                let u = s.1 + k as f64 * period;
                if u >= t0 && u <= t1 {
                    out.push(u);
                }
            }
        }
    } else {
        out.extend(
            line.stops
                .iter()
                .map(|s| s.1)
                .filter(|&u| u >= t0 && u <= t1),
        );
    }
    Some(out)
}

/// Below this, a linear gradient's direction component is taken as zero:
/// `Linear(90°)`'s `cos` is `6·10⁻¹⁷`, not 0.
const AXIS: f64 = 1e-12;

/// Where the gradient's own non-smooth curves — every stop's line, circle
/// or ray (every period's), the conic's seam and centre, a radial's centre
/// and its circles' tangents — cross the device segment from `a` to `b`
/// along one axis at the fixed other coordinate `at`: `vertical` for a
/// column (`x = at`, `y` from `a` to `b`), else a row (`y = at`). Device
/// coordinates in and out. A segment that would hold more than 2¹⁶ stop
/// crossings gets none (the adaptive integration then finds them).
fn curve_breaks(line: &Line, p: &Placement, vertical: bool, at: f64, a: f64, b: f64) -> Vec<f64> {
    const CAP: usize = 1 << 16;
    let (o_at, o_run) = if vertical {
        (p.origin[0], p.origin[1])
    } else {
        (p.origin[1], p.origin[0])
    };
    let s = p.scale;
    let fixed = (at - o_at) / s;
    let (r0, r1) = ((a - o_run) / s, (b - o_run) / s);
    let mut out: Vec<f64> = Vec::new();
    match line.kind {
        Kind::Linear {
            cx,
            cy,
            sx,
            sy,
            length,
        } => {
            // t = (bx − cx)·sx + (by − cy)·sy + L/2, linear along the run.
            let (c_fixed, s_fixed, c_run, s_run) = if vertical {
                (cx, sx, cy, sy)
            } else {
                (cy, sy, cx, sx)
            };
            if s_run.abs() >= AXIS {
                let t = |r: f64| (fixed - c_fixed) * s_fixed + (r - c_run) * s_run + length / 2.0;
                if let Some(ts) = stops_between(line, t(r0), t(r1), CAP) {
                    out.extend(
                        ts.into_iter().map(|u| {
                            c_run + (u - length / 2.0 - (fixed - c_fixed) * s_fixed) / s_run
                        }),
                    );
                }
            }
        }
        Kind::Radial { cx, cy, ratio } => {
            // t = hypot(bx − cx, (by − cy)·ratio): in run units, a circle
            // of radius u is at run offset ±√(u² − d²)/k.
            let (d, c_run, k) = if vertical {
                ((fixed - cx).abs(), cy, ratio)
            } else {
                (((fixed - cy) * ratio).abs(), cx, 1.0)
            };
            let far = (r0 - c_run).abs().max((r1 - c_run).abs()) * k;
            out.push(c_run);
            if let Some(ts) = stops_between(line, 0.0, d.hypot(far), CAP) {
                for u in ts {
                    if u >= d {
                        let h = (u * u - d * d).sqrt() / k;
                        out.push(c_run - h);
                        out.push(c_run + h);
                    }
                    if !vertical {
                        // The circle's tangent columns.
                        out.push(cx - u);
                        out.push(cx + u);
                    }
                }
            }
        }
        Kind::ZeroWidth { cx } => {
            if !vertical {
                out.push(cx);
                let far = (r0 - cx).abs().max((r1 - cx).abs());
                if let Some(ts) = stops_between(line, 0.0, far, CAP) {
                    for u in ts {
                        out.push(cx - u);
                        out.push(cx + u);
                    }
                }
            }
        }
        Kind::ZeroHeight => {}
        Kind::Conic { cx, cy, from } => {
            out.push(if vertical { cy } else { cx });
            let mut angles = vec![0.0];
            if let Some(ts) = stops_between(line, 0.0, 360.0, CAP) {
                angles.extend(ts);
            }
            for u in angles {
                // The ray at angle u: (bx, by) = centre + r·(sin ψ, −cos ψ).
                let psi = (u + from).to_radians();
                let (sin, cos) = psi.sin_cos();
                if vertical {
                    if sin.abs() > 1e-15 {
                        let r = (fixed - cx) / sin;
                        if r > 0.0 {
                            out.push(cy - r * cos);
                        }
                    }
                } else if cos.abs() > 1e-15 {
                    let r = (cy - fixed) / cos;
                    if r > 0.0 {
                        out.push(cx + r * sin);
                    }
                }
            }
        }
    }
    let (lo, hi) = (a.min(b), a.max(b));
    out.into_iter()
        .map(|r| o_run + r * s)
        .filter(|&r| r > lo && r < hi && r.is_finite())
        .collect()
}

/// A pixel's value and its integrator's error estimate.
#[derive(Debug, Clone, Copy)]
pub struct Exact {
    /// The box-filtered premultiplied value (times the placement's opacity).
    pub value: [f64; 4],
    /// The summed `|K − G|` estimates of the outer integral plus the
    /// inner integrals' largest (each column at most a pixel tall).
    pub estimate: f64,
}

/// The box-filtered value of device pixel `(px, py)`: `∫∫ colour ×
/// coverage` over the pixel square, with the coverage analytic (see the
/// module), to an estimated absolute error of `tol` (outer) and `tol/100`
/// (each column).
#[must_use]
pub fn pixel_exact(line: &Line, place: &Placement, px: i64, py: i64, tol: f64) -> Exact {
    let (x0, x1) = (px as f64, px as f64 + 1.0);
    let (y0, y1) = (py as f64, py as f64 + 1.0);
    // The columns' integral is not smooth where a curve enters or leaves
    // the pixel's rows, or turns vertical (a radial tangent, a conic's or a
    // radial's centre): those, and the shape's own.
    let mut breaks = coverage_breaks(place, x0, x1, y0, y1);
    for y in [y0, y1] {
        breaks.extend(curve_breaks(line, place, false, y, x0, x1));
    }
    let mut inner_worst = 0.0_f64;
    let mut column_integral = |x: f64| -> V {
        let Some((top, bottom)) = column(place, x) else {
            return [0.0; 4];
        };
        let (lo, hi) = (top.max(y0), bottom.min(y1));
        if hi <= lo {
            return [0.0; 4];
        }
        let cuts = curve_breaks(line, place, true, x, lo, hi);
        let mut f = |y: f64| -> V {
            line.point(
                (x - place.origin[0]) / place.scale,
                (y - place.origin[1]) / place.scale,
            )
        };
        let (v, e) = integrate(&mut f, lo, hi, &cuts, tol / 100.0);
        inner_worst = inner_worst.max(e);
        v
    };
    // The columns' own estimates (each at most tol/100 when converged)
    // are added to the outer one: the outer gets the rest of `tol`.
    let (v, e) = integrate(&mut column_integral, x0, x1, &breaks, tol * 0.99);
    Exact {
        value: v.map(|c| c * place.opacity),
        estimate: e + inner_worst,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(scale: f64, r: f64) -> Placement {
        Placement {
            rect: [0.0, 0.0, 96.0 * scale, 64.0 * scale],
            radii: [[r * scale; 2]; 4],
            origin: [0.0, 0.0],
            scale,
            opacity: 1.0,
        }
    }

    /// The closed-form coverage of every pixel sums to the shape's own
    /// area, `w·h − (4 − π)·r²` for four equal circular corners.
    #[test]
    fn coverage_sums_to_the_area() {
        for (scale, r) in [(1.0, 13.5), (1.5, 13.5), (1.0, 7.25)] {
            let p = place(scale, r);
            let (w, h) = (96.0 * scale, 64.0 * scale);
            let mut sum = 0.0;
            for py in 0..h as i64 {
                for px in 0..w as i64 {
                    let c = coverage(&p, px, py);
                    assert!((0.0..=1.0 + 1e-12).contains(&c), "{px},{py}: {c}");
                    sum += c;
                }
            }
            let rr = r * scale;
            let area = w * h - (4.0 - std::f64::consts::PI) * rr * rr;
            assert!((sum - area).abs() < 1e-9, "scale {scale}: {sum} vs {area}");
        }
    }

    /// The takeover-36 sliver: pixel (0, 13) under a 13.5 px circular
    /// corner. The arc leaves the pixel's top row at x = 13.5 − √(13.5² −
    /// 0.5²) = 0.00926; the uncovered sliver is ∫₀^0.00926 (13.5 − √(13.5² −
    /// (13.5 − x)²) − 13) dx ≈ 0.5·x* − (2/3)·√27·x*^1.5 = 0.00154 (x* =
    /// 0.00926; cross-checked with a 10⁶-step midpoint sum below). The 1/32
    /// px point samples of the old cubature all fall right of it.
    #[test]
    fn a_thin_corner_sliver_is_cut() {
        let p = place(1.0, 13.5);
        let c = coverage(&p, 0, 13);
        let n = 1_000_000;
        let r: f64 = 13.5;
        let mut sum = 0.0;
        for i in 0..n {
            let x = (f64::from(i) + 0.5) / f64::from(n);
            let top = (r - (r * r - (r - x) * (r - x)).max(0.0).sqrt()).max(13.0);
            sum += (14.0 - top).clamp(0.0, 1.0);
        }
        sum /= f64::from(n);
        assert!((c - sum).abs() < 1e-8, "{c} vs {sum}");
        assert!((1.0 - c - 0.001_54).abs() < 2e-5, "{}", 1.0 - c);
        // The old cubature sees no sliver at all.
        let white = crate::resolve(
            &crate::Spec {
                shape: crate::Shape::Linear(90.0),
                items: vec![crate::Item::Stop(
                    crate::Colour::rgb(1.0, 1.0, 1.0, 1.0),
                    None,
                )],
                space: None,
                repeating: false,
            },
            96.0,
            64.0,
            false,
        );
        assert_eq!(crate::pixel(&white, &p, 0, 13, 2e-5)[3], 1.0);
        let exact = pixel_exact(&white, &p, 0, 13, 1e-10);
        assert!((exact.value[3] - c).abs() < 1e-10, "{exact:?} vs {c}");
    }

    /// The integrator against the closed form, every pixel of the shape at
    /// three placements (constant colour: the value is the coverage).
    #[test]
    fn the_integrated_coverage_is_the_closed_form() {
        let white = crate::resolve(
            &crate::Spec {
                shape: crate::Shape::Linear(90.0),
                items: vec![crate::Item::Stop(
                    crate::Colour::rgb(1.0, 1.0, 1.0, 1.0),
                    None,
                )],
                space: None,
                repeating: false,
            },
            96.0,
            64.0,
            false,
        );
        let mut worst = 0.0_f64;
        for (scale, r) in [(1.0, 13.5), (1.5, 13.5), (1.0, 7.25)] {
            let p = place(scale, r);
            for py in 0..(64.0 * scale) as i64 {
                for px in 0..(96.0 * scale) as i64 {
                    let e = pixel_exact(&white, &p, px, py, 1e-10);
                    let d = (e.value[3] - coverage(&p, px, py)).abs();
                    worst = worst.max(d);
                }
            }
        }
        assert!(worst < 1e-10, "{worst}");
    }
}
