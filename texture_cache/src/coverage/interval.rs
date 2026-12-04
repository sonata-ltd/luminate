//! Certified interval arithmetic over exact rationals, rounded outward to
//! `p` significant bits after every operation (so sizes stay bounded while
//! every enclosure stays rigorous), with the one transcendental function the
//! conic area needs:
//!
//! `G(w) = ∫₀¹ dx / (1 + w·x²) = Σ (−w)ⁿ/(2n+1)`, i.e. `atan(√w)/√w` for
//! `w > 0` and `atanh(√−w)/√−w` for `−1 < w < 0`, and its derivative.
//! `G` is decreasing and convex on `(−1, ∞)` and `G'` increasing, so an
//! interval argument is enclosed through its end points.

use crate::coverage::backend::BigInt;
use num_traits::{One, Zero};

use super::Q;

fn two() -> Q {
    Q::from_integer(2.into())
}

fn bits(x: &BigInt) -> i128 {
    super::precision::bit_length(&x.magnitude()) as i128
}

/// `x` rounded to `p` significant bits, down or up.
pub(crate) fn trim(x: &Q, p: u128, up: bool) -> Q {
    if x.is_zero() {
        return Q::zero();
    }
    let p = super::precision::add(p, 0);
    let e = bits(&x.numer()) - bits(&x.denom());
    let shift = p as i128 - e;
    let scaled = if shift >= 0 {
        x * Q::from_integer(BigInt::one() << super::precision::index(shift))
    } else {
        x / Q::from_integer(BigInt::one() << super::precision::index(-shift))
    };
    if scaled.is_integer() {
        return x.clone();
    }
    let r = if up { scaled.ceil() } else { scaled.floor() };
    if shift >= 0 {
        r / Q::from_integer(BigInt::one() << super::precision::index(shift))
    } else {
        r * Q::from_integer(BigInt::one() << super::precision::index(-shift))
    }
}

/// A closed interval `[lo, hi]`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Iv {
    pub(crate) lo: Q,
    pub(crate) hi: Q,
}

impl Iv {
    pub(crate) fn point(x: Q) -> Self {
        Self {
            lo: x.clone(),
            hi: x,
        }
    }

    pub(crate) fn new(lo: Q, hi: Q) -> Self {
        debug_assert!(lo <= hi);
        Self { lo, hi }
    }

    pub(crate) fn zero() -> Self {
        Self::point(Q::zero())
    }

    /// Rounds outward to `p` bits, except an exact point, which stays exact
    /// (exact arithmetic on exact inputs is never rounded).
    fn out(lo: Q, hi: Q, p: u128) -> Self {
        if lo == hi {
            return Self { lo, hi };
        }
        Self {
            lo: trim(&lo, p, false),
            hi: trim(&hi, p, true),
        }
    }

    pub(crate) fn width(&self) -> Q {
        &self.hi - &self.lo
    }

    pub(crate) fn add(&self, o: &Self, p: u128) -> Self {
        Self::out(&self.lo + &o.lo, &self.hi + &o.hi, p)
    }

    pub(crate) fn sub(&self, o: &Self, p: u128) -> Self {
        Self::out(&self.lo - &o.hi, &self.hi - &o.lo, p)
    }

    pub(crate) fn neg(&self) -> Self {
        Self {
            lo: -self.hi.clone(),
            hi: -self.lo.clone(),
        }
    }

    pub(crate) fn mul(&self, o: &Self, p: u128) -> Self {
        let c = [
            &self.lo * &o.lo,
            &self.lo * &o.hi,
            &self.hi * &o.lo,
            &self.hi * &o.hi,
        ];
        let lo = c.iter().min().expect("four").clone();
        let hi = c.iter().max().expect("four").clone();
        Self::out(lo, hi, p)
    }

    pub(crate) fn scale(&self, k: &Q, p: u128) -> Self {
        self.mul(&Self::point(k.clone()), p)
    }

    pub(crate) fn contains_zero(&self) -> bool {
        !self.lo.is_positive() && !self.hi.is_negative()
    }

    /// `None` when the divisor may be zero.
    pub(crate) fn div(&self, o: &Self, p: u128) -> Option<Self> {
        if o.contains_zero() {
            return None;
        }
        let inv = Self::out(Q::one() / &o.hi, Q::one() / &o.lo, p);
        Some(self.mul(&inv, p))
    }

    /// `√x` of a non-negative interval (`None` if it may be negative).
    pub(crate) fn sqrt(&self, p: u128) -> Option<Self> {
        if self.lo.is_negative() {
            return None;
        }
        let k = super::precision::add(p, 8);
        let scale = BigInt::one() << super::precision::add(k, k);
        let den = Q::from_integer(BigInt::one() << k);
        let lo = (&self.lo * Q::from_integer(scale.clone()))
            .floor()
            .to_integer()
            .sqrt();
        let hi_sq = (&self.hi * Q::from_integer(scale)).ceil().to_integer();
        let mut hi = hi_sq.sqrt();
        if &hi * &hi < hi_sq {
            hi += 1;
        }
        Some(Self::out(
            Q::from_integer(lo) / &den,
            Q::from_integer(hi) / den,
            p,
        ))
    }
}

/// `G(w)` at a point `|w| ≤ ½` by its series, with the tail bound.
fn g_series(w: &Q, p: u128) -> Iv {
    if w.is_zero() {
        return Iv::point(Q::one());
    }
    let eps = Q::new(
        BigInt::one(),
        BigInt::one() << (super::precision::add(p, 2)),
    );
    let working = super::precision::add(p, 16);
    let round = |v: Iv| Iv::new(trim(&v.lo, working, false), trim(&v.hi, working, true));
    let mut sum = Iv::zero();
    let mut term = Iv::point(Q::one()); // encloses (−w)^n
    let mut n = crate::coverage::backend::BigUint::zero();
    loop {
        let denominator = BigInt::from(n.clone()) * 2 + 1;
        sum = round(sum.add(
            &term.scale(&Q::new(1.into(), denominator), working),
            working,
        ));
        term = round(term.scale(&-w, working));
        n += 1u8;
        // All rounding is carried by intervals. The omitted exact tail is
        // at most 2*|(-w)^n| for |w|<=1/2; no heuristic padding is needed.
        let tail = term.lo.abs().max(term.hi.abs()) * two();
        if tail < eps {
            return Iv::out(&sum.lo - &tail, &sum.hi + &tail, p);
        }
    }
}

/// `G'(w)` at a point `|w| ≤ ½`: `Σ_{n≥1} n(−1)ⁿ wⁿ⁻¹/(2n+1)`, tail
/// `≤ ½|w|^(N−1)/(1 − |w|)`.
fn g_prime_series(w: &Q, p: u128) -> Iv {
    if w.is_zero() {
        return Iv::point(Q::new((-1).into(), 3.into()));
    }
    let eps = Q::new(
        BigInt::one(),
        BigInt::one() << (super::precision::add(p, 2)),
    );
    let working = super::precision::add(p, 16);
    let round = |v: Iv| Iv::new(trim(&v.lo, working, false), trim(&v.hi, working, true));
    let mut sum = Iv::zero();
    let mut power = Iv::point(Q::one()); // encloses w^(n−1)
    let mut n = crate::coverage::backend::BigUint::one();
    loop {
        let sign = if n.bit(0) { -Q::one() } else { Q::one() };
        let denominator = BigInt::from(n.clone()) * 2 + 1;
        sum = round(sum.add(
            &power.scale(&(sign * Q::new(n.clone().into(), denominator)), working),
            working,
        ));
        power = round(power.scale(w, working));
        n += 1u8;
        let tail = power.lo.abs().max(power.hi.abs());
        if tail < eps {
            return Iv::out(&sum.lo - &tail, &sum.hi + &tail, p);
        }
    }
}

/// `atan(y)/y` (`plus`) or `atanh(y)/y` for an interval `y ≥ 0` (`< 1` for
/// atanh), by argument halving then the series.
fn arc_over(y: &Iv, plus: bool, p: u128) -> Option<Iv> {
    // An upper sqrt enclosure may equal 1 while the exact argument is
    // below it. In atanh halving that endpoint is fixed: refine the outer
    // enclosure instead of looping forever at the domain boundary.
    if !plus && y.hi >= Q::one() {
        return None;
    }
    let quarter = Q::new(1.into(), 4.into());
    let mut yk = y.clone();
    let mut factor = Q::one(); // 2^k
    while yk.hi > quarter {
        let y2 = yk.mul(&yk, super::precision::add(p, 8));
        let inner = if plus {
            Iv::point(Q::one()).add(&y2, super::precision::add(p, 8))
        } else {
            Iv::point(Q::one()).sub(&y2, super::precision::add(p, 8))
        };
        let root = inner.sqrt(super::precision::add(p, 8))?;
        yk = yk.div(
            &Iv::point(Q::one()).add(&root, super::precision::add(p, 8)),
            super::precision::add(p, 8),
        )?;
        factor *= two();
    }
    // atan(y_k) = y_k·G(y_k²), atanh(y_k) = y_k·G(−y_k²)
    let w = yk.mul(&yk, super::precision::add(p, 8));
    let w = if plus { w } else { w.neg() };
    let g = g_monotone(&w, super::precision::add(p, 8))?;
    let num = yk
        .mul(&g, super::precision::add(p, 8))
        .scale(&factor, super::precision::add(p, 8));
    num.div(y, p)
}

/// `G` at a point.
fn g_point(w: &Q, p: u128) -> Option<Iv> {
    let half = Q::new(1.into(), 2.into());
    if w.abs() <= half {
        return Some(g_series(w, p));
    }
    let y = Iv::point(w.abs()).sqrt(super::precision::add(p, 8))?;
    if y.lo.is_zero() {
        return None;
    }
    arc_over(&y, w.is_positive(), p)
}

/// `G` over `[lo, hi]`, through its end points (decreasing).
fn g_monotone(w: &Iv, p: u128) -> Option<Iv> {
    let half = Q::new(1.into(), 2.into());
    if w.hi.abs() <= half && w.lo.abs() <= half {
        let a = g_series(&w.hi, p);
        let b = g_series(&w.lo, p);
        return Some(Iv::new(a.lo, b.hi));
    }
    let a = g_point(&w.hi, p)?;
    let b = g_point(&w.lo, p)?;
    Some(Iv::new(a.lo, b.hi))
}

/// `G(w)` for an interval `w > −1`; `None` when the interval reaches `−1`.
pub(crate) fn g(w: &Iv, p: u128) -> Option<Iv> {
    if w.lo <= -Q::one() {
        return None;
    }
    g_monotone(w, p)
}

/// `G'` at a point.
fn g_prime_point(w: &Q, p: u128) -> Option<Iv> {
    let half = Q::new(1.into(), 2.into());
    if w.abs() <= half {
        return Some(g_prime_series(w, p));
    }
    // G' = (1/(1+w) − G(w)) / (2w)
    let gw = g_point(w, super::precision::add(p, 8))?;
    let inv = Iv::point(Q::one()).div(&Iv::point(Q::one() + w), super::precision::add(p, 8))?;
    inv.sub(&gw, super::precision::add(p, 8))
        .div(&Iv::point(w * two()), p)
}

/// `G'(w)` for an interval `w > −1`, through its end points (increasing).
pub(crate) fn g_prime(w: &Iv, p: u128) -> Option<Iv> {
    if w.lo <= -Q::one() {
        return None;
    }
    let a = g_prime_point(&w.lo, p)?;
    let b = g_prime_point(&w.hi, p)?;
    Some(Iv::new(a.lo, b.hi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::ToPrimitive;

    fn f(x: &Q) -> f64 {
        x.to_f64().unwrap()
    }

    #[test]
    fn g_encloses_atan_and_atanh() {
        for &w in &[0.0_f64, 0.1, -0.3, 0.49, -0.49, 0.7, 3.0, 1e6, -0.9, -0.999] {
            let wq = Q::from_float(w).unwrap();
            let iv = g(&Iv::point(wq), 60).unwrap();
            let want = if w > 0.0 {
                w.sqrt().atan() / w.sqrt()
            } else if w < 0.0 {
                (-w).sqrt().atanh() / (-w).sqrt()
            } else {
                1.0
            };
            let (lo, hi) = (f(&iv.lo), f(&iv.hi));
            // The f64 check's own error grows with atanh's condition near
            // w = −1 (1/(1 + w) ≈ 1000 at −0.999): allow it that much.
            let tol = 1e-14 * (1.0 / (1.0 + w)).max(1.0);
            assert!(
                lo <= want * (1.0 + tol) && want * (1.0 - tol) <= hi,
                "{w}: [{lo}, {hi}] vs {want}"
            );
            assert!(
                hi - lo < 1e-15 * want.abs().max(1.0),
                "{w} width {}",
                hi - lo
            );
        }
    }

    #[test]
    fn g_prime_matches_a_difference_quotient() {
        for &w in &[0.2, -0.4, 2.0, -0.8] {
            let h = 1e-6;
            let gp = g_prime(&Iv::point(Q::from_float(w).unwrap()), 60).unwrap();
            let at = |x: f64| f(&g(&Iv::point(Q::from_float(x).unwrap()), 60).unwrap().lo);
            let dq = (at(w + h) - at(w - h)) / (2.0 * h);
            assert!((f(&gp.lo) - dq).abs() < 1e-6, "{w}: {} vs {dq}", f(&gp.lo));
        }
    }

    #[test]
    fn precision_narrows_the_enclosure() {
        let w = Iv::point(Q::new(7.into(), 3.into()));
        let a = g(&w, 64).unwrap();
        let b = g(&w, 256).unwrap();
        assert!(b.width() < a.width());
        assert!(b.lo >= a.lo && b.hi <= a.hi || b.width() < Q::new(1.into(), BigInt::one() << 200));
    }
}
