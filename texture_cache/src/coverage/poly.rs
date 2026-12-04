//! Exact rational polynomials of low degree: evaluation, Sturm sequences,
//! exact real-root isolation and refinement (the topology of the coverage
//! boundary walk is decided here, never by floating point).

use num_traits::{One, Zero};

use super::Q;

/// A polynomial, coefficients from the constant term up.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Poly(pub(crate) Vec<Q>);

impl Poly {
    pub(crate) fn new(mut c: Vec<Q>) -> Self {
        while c.last().is_some_and(Zero::is_zero) {
            c.pop();
        }
        Self(c)
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn degree(&self) -> usize {
        self.0.len().saturating_sub(1)
    }

    pub(crate) fn eval(&self, x: &Q) -> Q {
        let mut acc = Q::zero();
        for c in self.0.iter().rev() {
            acc = acc * x + c;
        }
        acc
    }

    fn derivative(&self) -> Self {
        Self::new(
            self.0
                .iter()
                .enumerate()
                .skip(1)
                .map(|(i, c)| c * Q::from_integer(i.into()))
                .collect(),
        )
    }

    /// The remainder of `self / d` (`d` non-zero).
    fn rem(&self, d: &Self) -> Self {
        let mut r = self.0.clone();
        let dl = d.0.last().expect("non-zero divisor").clone();
        while r.len() >= d.0.len() && !r.is_empty() {
            let shift = r.len() - d.0.len();
            let f = r.last().expect("non-empty") / &dl;
            for (i, c) in d.0.iter().enumerate() {
                r[shift + i] -= &f * c;
            }
            r.pop();
            while r.last().is_some_and(Zero::is_zero) {
                r.pop();
            }
        }
        Self::new(r)
    }

    /// The exact quotient of `self / d` (`d` non-zero, dividing `self`).
    fn quotient(&self, d: &Self) -> Self {
        let mut r = self.0.clone();
        let dl = d.0.last().expect("non-zero divisor").clone();
        let mut q = vec![Q::zero(); r.len().saturating_sub(d.0.len()) + 1];
        while r.len() >= d.0.len() && !r.is_empty() {
            let shift = r.len() - d.0.len();
            let f = r.last().expect("non-empty") / &dl;
            for (i, c) in d.0.iter().enumerate() {
                r[shift + i] -= &f * c;
            }
            q[shift] = f;
            r.pop();
        }
        Self::new(q)
    }

    /// The monic greatest common divisor.
    pub(crate) fn gcd(&self, other: &Self) -> Self {
        let (mut a, mut b) = (self.clone(), other.clone());
        while !b.is_zero() {
            let r = a.rem(&b);
            a = b;
            b = r;
        }
        if let Some(l) = a.0.last().cloned() {
            for c in &mut a.0 {
                *c /= &l;
            }
        }
        a
    }

    pub(crate) fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self(Vec::new());
        }
        let mut out = vec![Q::zero(); self.0.len() + other.0.len() - 1];
        for (i, a) in self.0.iter().enumerate() {
            for (j, b) in other.0.iter().enumerate() {
                out[i + j] += a * b;
            }
        }
        Self::new(out)
    }

    pub(crate) fn add(&self, other: &Self) -> Self {
        let n = self.0.len().max(other.0.len());
        Self::new(
            (0..n)
                .map(|i| {
                    self.0.get(i).cloned().unwrap_or_else(Q::zero)
                        + other.0.get(i).cloned().unwrap_or_else(Q::zero)
                })
                .collect(),
        )
    }

    pub(crate) fn scale(&self, k: &Q) -> Self {
        Self::new(self.0.iter().map(|c| c * k).collect())
    }

    /// The Sturm chain.
    fn sturm(&self) -> Vec<Self> {
        let mut chain = vec![self.clone(), self.derivative()];
        loop {
            let n = chain.len();
            if chain[n - 1].is_zero() {
                chain.pop();
                break;
            }
            let r = chain[n - 2].rem(&chain[n - 1]);
            if r.is_zero() {
                break;
            }
            chain.push(r.scale(&-Q::one()));
        }
        chain
    }
}

fn variations(chain: &[Poly], x: &Q) -> usize {
    let mut last = 0_i8;
    let mut count = 0;
    for p in chain {
        let v = p.eval(x);
        let s = if v.is_positive() {
            1
        } else if v.is_negative() {
            -1
        } else {
            0
        };
        if s != 0 {
            if last != 0 && s != last {
                count += 1;
            }
            last = s;
        }
    }
    count
}

/// One real root, isolated: the only root of its polynomial in `(lo, hi]`,
/// or exactly `lo` when `lo == hi`.
#[derive(Debug, Clone)]
pub(crate) struct Root {
    pub(crate) lo: Q,
    pub(crate) hi: Q,
    /// Which polynomial (the caller's index).
    pub(crate) of: usize,
}

impl Root {
    pub(crate) fn is_exact(&self) -> bool {
        self.lo == self.hi
    }
}

/// An isolator for one non-zero polynomial.
#[derive(Debug, Clone)]
pub(crate) struct Isolator {
    pub(crate) poly: Poly,
    chain: Vec<Poly>,
}

impl Isolator {
    /// The Sturm chain is built on the square-free part `p / gcd(p, p′)`
    /// (the same distinct roots, each simple): at a multiple root of `p`
    /// every member of `p`'s own chain vanishes and the counts break.
    pub(crate) fn new(poly: Poly) -> Self {
        let chain = if poly.degree() >= 2 {
            let g = poly.gcd(&poly.derivative());
            if g.degree() >= 1 {
                poly.quotient(&g).sturm()
            } else {
                poly.sturm()
            }
        } else {
            poly.sturm()
        };
        Self { poly, chain }
    }

    /// Distinct roots in `(a, b]`.
    fn count(&self, a: &Q, b: &Q) -> usize {
        variations(&self.chain, a).saturating_sub(variations(&self.chain, b))
    }

    /// Every distinct root in `[a, b]`, each isolated.
    pub(crate) fn roots(&self, a: &Q, b: &Q, of: usize) -> Vec<Root> {
        let mut out = Vec::new();
        if self.poly.is_zero() || self.poly.degree() == 0 {
            return out;
        }
        if self.poly.degree() == 1 {
            let x = -(&self.poly.0[0] / &self.poly.0[1]);
            if *a <= x && x <= *b {
                out.push(Root {
                    lo: x.clone(),
                    hi: x,
                    of,
                });
            }
            return out;
        }
        if self.poly.eval(a).is_zero() {
            out.push(Root {
                lo: a.clone(),
                hi: a.clone(),
                of,
            });
        }
        let mut stack = vec![(a.clone(), b.clone())];
        while let Some((lo, hi)) = stack.pop() {
            let n = self.count(&lo, &hi);
            if n == 0 {
                continue;
            }
            if n == 1 {
                if self.poly.eval(&hi).is_zero() {
                    out.push(Root {
                        lo: hi.clone(),
                        hi,
                        of,
                    });
                } else {
                    out.push(Root { lo, hi, of });
                }
                continue;
            }
            let mid = (&lo + &hi) / Q::from_integer(2.into());
            stack.push((mid.clone(), hi));
            stack.push((lo, mid));
        }
        out.sort_by(|x, y| x.lo.cmp(&y.lo));
        out
    }

    /// Halves an isolating interval (keeping exact roots exact).
    pub(crate) fn halve(&self, r: &mut Root) {
        if r.is_exact() {
            return;
        }
        let mid = (&r.lo + &r.hi) / Q::from_integer(2.into());
        if self.poly.eval(&mid).is_zero() {
            r.lo = mid.clone();
            r.hi = mid;
        } else if self.count(&r.lo, &mid) == 1 {
            r.hi = mid;
        } else {
            r.lo = mid;
        }
    }

    /// Whether `x` is a root of this polynomial.
    pub(crate) fn is_root(&self, x: &Q) -> bool {
        self.poly.eval(x).is_zero()
    }

    /// Whether this polynomial and `other` share a root in `(lo, hi]` or at
    /// an exact point: decided exactly through their gcd.
    pub(crate) fn shares_root(&self, other: &Self, lo: &Q, hi: &Q) -> bool {
        let g = self.poly.gcd(&other.poly);
        if g.degree() == 0 {
            return false;
        }
        if lo == hi {
            return g.eval(lo).is_zero();
        }
        let gi = Self::new(g);
        gi.count(lo, hi) > 0 || gi.poly.eval(lo).is_zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64) -> Q {
        Q::from_integer(n.into())
    }

    /// Review GATE F-R2: a double root (two internally tangent arcs: A's
    /// ellipse along B's arc is `−5000(t − 1)²(t² + 1)`) at the end of the
    /// range is found once, and isolation terminates (it bisected forever
    /// when every Sturm chain member vanished at the multiple root).
    #[test]
    fn a_multiple_root_is_isolated_and_terminates() {
        let p = Poly::new(vec![q(-5000), q(10_000), q(-10_000), q(10_000), q(-5000)]);
        assert!(p.eval(&q(1)).is_zero());
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let iso = Isolator::new(p);
            let at_end = iso.roots(&q(0), &q(1), 0);
            let inside = iso.roots(&q(0), &q(2), 0);
            let mut r = Root {
                lo: q(0),
                hi: q(2),
                of: 0,
            };
            for _ in 0..8 {
                iso.halve(&mut r);
            }
            let _ = tx.send((at_end, inside, r));
        });
        let (at_end, inside, halved) = rx
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("root isolation terminates");
        assert_eq!(at_end.len(), 1);
        assert!(at_end[0].lo <= q(1) && q(1) <= at_end[0].hi);
        assert_eq!(inside.len(), 1);
        assert!(halved.lo < q(1) && q(1) <= halved.hi || halved.is_exact());
    }
}
