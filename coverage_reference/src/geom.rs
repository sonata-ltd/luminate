//! Exact rational plane geometry: half-planes, convex clipping, areas.

use num_rational::BigRational;
use num_traits::{Signed, Zero};

/// An exact rational number.
pub type Q = BigRational;
/// An exact rational point.
pub(crate) type P = (Q, Q);

/// The half-plane `a·x + b·y + c ≥ 0`.
#[derive(Debug, Clone)]
pub(crate) struct Line {
    pub(crate) a: Q,
    pub(crate) b: Q,
    pub(crate) c: Q,
}

impl Line {
    pub(crate) fn eval(&self, p: &P) -> Q {
        &self.a * &p.0 + &self.b * &p.1 + &self.c
    }

    pub(crate) fn negated(&self) -> Self {
        Self {
            a: -self.a.clone(),
            b: -self.b.clone(),
            c: -self.c.clone(),
        }
    }
}

/// Exact conversion of a finite `f64` (every `f32` is one).
pub(crate) fn q64(x: f64) -> Option<Q> {
    BigRational::from_float(x)
}

/// Exact conversion of a finite `f32`.
pub(crate) fn q32(x: f32) -> Option<Q> {
    q64(f64::from(x))
}

/// Twice the signed area (shoelace).
pub(crate) fn twice_signed_area(poly: &[P]) -> Q {
    let n = poly.len();
    let mut sum = Q::zero();
    for i in 0..n {
        let (p, q) = (&poly[i], &poly[(i + 1) % n]);
        sum += &p.0 * &q.1 - &q.0 * &p.1;
    }
    sum
}

/// The area of a simple polygon.
pub(crate) fn area(poly: &[P]) -> Q {
    if poly.len() < 3 {
        return Q::zero();
    }
    twice_signed_area(poly).abs() / Q::from_integer(2.into())
}

/// Sutherland–Hodgman: the part of a convex polygon with `line ≥ 0`.
pub(crate) fn clip(poly: &[P], line: &Line) -> Vec<P> {
    let n = poly.len();
    if n == 0 {
        return Vec::new();
    }
    let values: Vec<Q> = poly.iter().map(|p| line.eval(p)).collect();
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..n {
        let j = (i + 1) % n;
        let (vi, vj) = (&values[i], &values[j]);
        if !vi.is_negative() {
            out.push(poly[i].clone());
        }
        if (vi.is_negative() && vj.is_positive()) || (vi.is_positive() && vj.is_negative()) {
            let t = vi / (vi - vj);
            let (p, q) = (&poly[i], &poly[j]);
            out.push((&p.0 + (&q.0 - &p.0) * &t, &p.1 + (&q.1 - &p.1) * &t));
        }
    }
    out
}

/// The edges of a convex polygon as inward half-planes; `None` when it has
/// no area (then nothing is inside it).
pub(crate) fn edges(poly: &[P]) -> Option<Vec<Line>> {
    if poly.len() < 3 {
        return None;
    }
    let sign = twice_signed_area(poly);
    if sign.is_zero() {
        return None;
    }
    let positive = sign.is_positive();
    let n = poly.len();
    Some(
        (0..n)
            .map(|i| {
                let (p, q) = (&poly[i], &poly[(i + 1) % n]);
                let a = -(&q.1 - &p.1);
                let b = &q.0 - &p.0;
                let c = -(&a * &p.0 + &b * &p.1);
                let line = Line { a, b, c };
                if positive { line } else { line.negated() }
            })
            .collect(),
    )
}

/// The part of convex `poly` inside convex `by`.
pub(crate) fn clip_convex(poly: &[P], by: &[P]) -> Vec<P> {
    let Some(lines) = edges(by) else {
        return Vec::new();
    };
    let mut out = poly.to_vec();
    for line in &lines {
        out = clip(&out, line);
        if out.is_empty() {
            break;
        }
    }
    out
}

/// Whether `p` lies in the closed convex polygon `poly`.
pub(crate) fn contains(poly: &[P], p: &P) -> bool {
    edges(poly).is_some_and(|lines| lines.iter().all(|l| !l.eval(p).is_negative()))
}

/// A strictly interior point of a convex polygon with area: its vertex mean.
pub(crate) fn centroid(poly: &[P]) -> P {
    let n = Q::from_integer(poly.len().into());
    let (mut x, mut y) = (Q::zero(), Q::zero());
    for p in poly {
        x += &p.0;
        y += &p.1;
    }
    (x / &n, y / n)
}
