//! The area of an axis-aligned cell inside a disc, for the rounded-corner
//! masks: by adaptive Gauss–Legendre quadrature of the disc's chord across
//! the cell, in double-double arithmetic (about 32 significant digits), so
//! no closed-form antiderivative and none of its cancellation: unlike the
//! production code (`CornerMask`), which uses the closed form.
//!
//! Along `x` the cell holds `clamp(cy + h, y0, y1) − clamp(cy − h, y0, y1)`
//! of the disc, `h(x) = √(r² − (x − cx)²)`. That is smooth between the
//! points where `cy ± h` crosses `y0` or `y1` and where `h` reaches 0
//! (a square-root end): the cell is cut there, each piece integrated by a
//! 20-point Gauss–Legendre rule and bisected until its halves agree within
//! [`TOLERANCE`] (which a square-root end needs a few dozen times).

/// The absolute agreement a piece's two levels of quadrature reach before
/// it is accepted, in units of area.
pub const TOLERANCE: f64 = 1e-17;

/// A double-double number: `hi + lo`, `|lo| ≤ ulp(hi)/2`.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
struct Dd(f64, f64);

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

fn quick(a: f64, b: f64) -> Dd {
    let s = a + b;
    Dd(s, b - (s - a))
}

impl Dd {
    fn of(x: f64) -> Self {
        Self(x, 0.0)
    }

    fn add(self, o: Self) -> Self {
        let (s, e) = two_sum(self.0, o.0);
        quick(s, e + self.1 + o.1)
    }

    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }

    fn sub(self, o: Self) -> Self {
        self.add(o.neg())
    }

    fn mul(self, o: Self) -> Self {
        let p = self.0 * o.0;
        let e = self.0.mul_add(o.0, -p);
        quick(p, e + self.0 * o.1 + self.1 * o.0)
    }

    fn half(self) -> Self {
        Self(self.0 * 0.5, self.1 * 0.5)
    }

    fn sqrt(self) -> Self {
        if self.0 <= 0.0 {
            return Self::of(0.0);
        }
        let s = self.0.sqrt();
        let p = s * s;
        let e = s.mul_add(s, -p);
        let residual = ((self.0 - p) - e) + self.1;
        quick(s, residual / (2.0 * s))
    }

    fn value(self) -> f64 {
        self.0 + self.1
    }

    fn min(self, o: Self) -> Self {
        if self < o { self } else { o }
    }

    fn max(self, o: Self) -> Self {
        if self > o { self } else { o }
    }
}

/// The 20-point Gauss–Legendre rule on `[−1, 1]`: nodes and weights, by
/// Newton's method on the Legendre polynomial (to `f64` precision).
fn rule() -> Vec<(f64, f64)> {
    const N: usize = 20;
    let mut out = Vec::with_capacity(N);
    for i in 1..=N {
        let mut z = (std::f64::consts::PI * (i as f64 - 0.25) / (N as f64 + 0.5)).cos();
        let mut derivative = 0.0;
        for _ in 0..100 {
            let (mut p1, mut p2) = (1.0, 0.0);
            for j in 1..=N {
                let p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j as f64 - 1.0) * z * p2 - (j as f64 - 1.0) * p3) / j as f64;
            }
            derivative = N as f64 * (z * p1 - p2) / (z * z - 1.0);
            let step = p1 / derivative;
            z -= step;
            if step.abs() < 1e-17 {
                break;
            }
        }
        out.push((z, 2.0 / ((1.0 - z * z) * derivative * derivative)));
    }
    out
}

struct Cell {
    r: Dd,
    cx: Dd,
    cy: Dd,
    y0: Dd,
    y1: Dd,
}

impl Cell {
    /// The disc's height within `[y0, y1]` at `x`.
    fn chord(&self, x: Dd) -> f64 {
        let q = x.sub(self.cx);
        // r² − q² = (r − q)(r + q).
        let h2 = self.r.sub(q).mul(self.r.add(q));
        if h2.0 <= 0.0 {
            return 0.0;
        }
        let h = h2.sqrt();
        let top = self.cy.add(h).max(self.y0).min(self.y1);
        let bottom = self.cy.sub(h).max(self.y0).min(self.y1);
        top.sub(bottom).value().max(0.0)
    }

    fn gauss(&self, rule: &[(f64, f64)], a: Dd, b: Dd) -> f64 {
        let mid = a.add(b).half();
        let half = b.sub(a).half();
        let mut sum = 0.0;
        for &(t, w) in rule {
            sum += w * self.chord(mid.add(half.mul(Dd::of(t))));
        }
        sum * half.value()
    }

    fn adaptive(&self, rule: &[(f64, f64)], a: Dd, b: Dd, whole: f64, depth: u32) -> f64 {
        let mid = a.add(b).half();
        let (left, right) = (self.gauss(rule, a, mid), self.gauss(rule, mid, b));
        if (left + right - whole).abs() <= TOLERANCE || depth >= 80 {
            return left + right;
        }
        self.adaptive(rule, a, mid, left, depth + 1) + self.adaptive(rule, mid, b, right, depth + 1)
    }
}

/// The area of the cell `[x0, x1] × [y0, y1]` inside the disc of radius `r`
/// about `(cx, cy)`. Every argument is taken as the exact value of its
/// `f64`.
pub fn disc_cell_area(r: f64, cx: f64, cy: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    if r <= 0.0 || x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let cell = Cell {
        r: Dd::of(r),
        cx: Dd::of(cx),
        cy: Dd::of(cy),
        y0: Dd::of(y0),
        y1: Dd::of(y1),
    };
    let (lo, hi) = (Dd::of(x0), Dd::of(x1));
    // Where the integrand is not smooth: h = 0, and cy ± h at y0 or y1.
    let mut cuts = vec![lo, hi, cell.cx.sub(cell.r), cell.cx.add(cell.r)];
    for y in [cell.y0, cell.y1] {
        let d = y.sub(cell.cy);
        let w2 = cell.r.sub(d).mul(cell.r.add(d));
        if w2.0 > 0.0 {
            let w = w2.sqrt();
            cuts.push(cell.cx.sub(w));
            cuts.push(cell.cx.add(w));
        }
    }
    cuts.retain(|c| *c >= lo && *c <= hi);
    cuts.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let rule = rule();
    let mut area = 0.0;
    for pair in cuts.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if b <= a {
            continue;
        }
        let whole = cell.gauss(&rule, a, b);
        area += cell.adaptive(&rule, a, b, whole, 0);
    }
    area
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Analytic cases: a cell wholly inside, wholly outside, the unit
    /// disc's quarter in its square (`π/4`), and half a disc. Within 1e-14:
    /// the rule's nodes and weights are `f64` (its weights sum to 2 within
    /// a few units of `f64` roundoff), which bounds the reference's own
    /// relative error, far below the `f32` steps it is compared with.
    #[test]
    fn analytic_cells() {
        assert!((disc_cell_area(10.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0) - 1.0).abs() < 1e-14);
        assert_eq!(disc_cell_area(1.0, 0.0, 0.0, 2.0, 3.0, 0.0, 1.0), 0.0);
        let quarter = disc_cell_area(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0);
        assert!(
            (quarter - std::f64::consts::FRAC_PI_4).abs() < 1e-14,
            "{quarter}"
        );
        let half = disc_cell_area(3.0, 0.0, 0.0, -3.0, 3.0, 0.0, 3.0);
        let want = 4.5 * std::f64::consts::PI;
        assert!((half - want).abs() < 1e-13, "{half} vs {want}");
        // A circular segment: the cell above the chord y = r/2 of a disc of
        // radius 2: r²·acos(d/r) − d·√(r² − d²), d = 1.
        let segment = disc_cell_area(2.0, 0.0, 0.0, -2.0, 2.0, 1.0, 2.0);
        let want = 4.0 * (0.5_f64).acos() - 3.0_f64.sqrt();
        assert!((segment - want).abs() < 1e-14, "{segment} vs {want}");
    }

    /// Far from the origin and at a huge radius the quadrature still agrees
    /// with a closed form: a thin cell straddling the arc of a disc of
    /// radius 1e8 at the top, where the chord is a parabola to well within
    /// the tolerance: `∫ (√(r² − x²) − y0) dx` over `|x| ≤ w`.
    #[test]
    fn huge_radius_near_the_top() {
        let r = 1e8;
        let y0 = r - 1.0;
        // √(r² − x²) ≥ y0 for |x| ≤ w = √(r² − y0²) = √(2r − 1).
        let w = (2.0 * r - 1.0_f64).sqrt();
        let area = disc_cell_area(r, 0.0, 0.0, -w, w, y0, r);
        // √(r² − x²) − y0 = 1 − x²/(2r) − x⁴/(8r³) − …; over [−w, w]:
        // 2w − w³/(3r) − w⁵/(20r³).
        let want = 2.0 * w - w.powi(3) / (3.0 * r) - w.powi(5) / (20.0 * r.powi(3));
        assert!((area - want).abs() < 1e-9, "{area} vs {want}");
    }
}
