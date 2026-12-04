//! R1 metadata, not approximate values. See codex-exactness/d111-r1-derivation.md
//! and independent-r1-review.md for the reviewed affine-log representation.
use super::{Q, interval::Iv, poly::Poly};
use crate::coverage::backend::{BigInt, BigUint};
use num_traits::{One, Zero};

/// A containing field degree and absolute logarithmic height upper bound.
#[derive(Debug, Clone)]
pub(crate) struct Algebraic {
    pub(crate) degree: BigUint,
    pub(crate) height: BigUint,
}
impl Algebraic {
    pub(crate) fn rational(q: &Q) -> Self {
        Self {
            degree: BigUint::one(),
            height: super::precision::bit_length(&q.numer().magnitude())
                .max(super::precision::bit_length(&q.denom().magnitude()))
                .into(),
        }
    }
    pub(crate) fn integer(n: i64) -> Self {
        Self::rational(&Q::from_integer(n.into()))
    }
    /// Clear denominators first. For integer `P`,
    /// `h(root) <= log Mahler(P) <= log(sum |P_i|)`.
    /// This bound applies to nonminimal `P` and stays unscaled by `deg(P)`.
    pub(crate) fn root(p: &Poly) -> Self {
        let denominator: BigInt = p.0.iter().map(Q::denom).product();
        let sum: BigUint =
            p.0.iter()
                .map(|q| (q.numer() * (&denominator / q.denom())).magnitude().clone())
                .sum();
        assert!(!sum.is_zero() && p.degree() > 0);
        Self {
            degree: p.degree().into(),
            height: super::precision::bit_length(&sum).into(),
        }
    }
    pub(crate) fn add(&self, other: &Self) -> Self {
        Self {
            degree: &self.degree * &other.degree,
            height: &self.height + &other.height + 1u8,
        }
    }
    pub(crate) fn mul(&self, other: &Self) -> Self {
        Self {
            degree: &self.degree * &other.degree,
            height: &self.height + &other.height,
        }
    }
    // Subtraction has the addition bound; division the multiplication bound.
    pub(crate) fn sub(&self, other: &Self) -> Self {
        self.add(other)
    }
    pub(crate) fn div(&self, other: &Self) -> Self {
        self.mul(other)
    }
    pub(crate) fn sqrt(&self) -> Self {
        Self {
            degree: &self.degree * 2u8,
            height: self.height.clone(),
        }
    }
}

/// An existing expression `beta0 + sum beta_j Log(alpha_j)`. Bounds include
/// `beta0`, all coefficients, all arguments, and their common containing field.
/// Terms are expanded, never counted merely by surviving geometric arcs.
#[derive(Debug, Clone)]
pub(crate) struct Form {
    degree: BigUint,
    coefficient_height: BigUint,
    argument_height: BigUint,
    logs: BigUint,
}
impl Form {
    pub(crate) fn algebraic(a: &Algebraic) -> Self {
        Self {
            degree: a.degree.clone(),
            coefficient_height: a.height.clone(),
            argument_height: BigUint::zero(),
            logs: BigUint::zero(),
        }
    }
    pub(crate) fn rational(q: &Q) -> Self {
        Self::algebraic(&Algebraic::rational(q))
    }
    pub(crate) fn zero() -> Self {
        Self::rational(&Q::zero())
    }
    pub(crate) fn log(argument: &Algebraic, coefficient: &Algebraic) -> Self {
        Self {
            degree: &argument.degree * &coefficient.degree,
            coefficient_height: coefficient.height.clone(),
            argument_height: argument.height.clone(),
            logs: BigUint::one(),
        }
    }
    pub(crate) fn add(&self, other: &Self) -> Self {
        // The algebraic constants add; log terms concatenate. The sum bound
        // also bounds each untouched coefficient, including Mobius signs.
        Self {
            degree: &self.degree * &other.degree,
            coefficient_height: &self.coefficient_height + &other.coefficient_height + 1u8,
            argument_height: self
                .argument_height
                .clone()
                .max(other.argument_height.clone()),
            logs: &self.logs + &other.logs,
        }
    }
    pub(crate) fn scale(&self, coefficient: &Q) -> Self {
        if coefficient.is_zero() {
            return Self::zero();
        }
        Self {
            degree: self.degree.clone(),
            coefficient_height: &self.coefficient_height + Algebraic::rational(coefficient).height,
            argument_height: self.argument_height.clone(),
            logs: self.logs.clone(),
        }
    }
    /// Reviewed integer weakening of Philippon-Waldschmidt Thm2.1, E=e.
    /// d>=D, v>=max(n,1,h(alpha),|principal Log(alpha)|), w>=max(1,h(beta)).
    /// Zero chosen logs may existentially be replaced by 0*Log2; n=0 is
    /// padded identically. Their representation and bounds are unchanged.
    fn separation_bits_below(&self, cap: &BigUint) -> Option<BigUint> {
        if self.logs.is_zero() {
            // Liouville's size inequality: a nonzero algebraic beta0 has
            // |beta0|>=exp(-D*h(beta0)). This needs no logarithm theorem.
            let dh = multiply_capped(&self.degree, &self.coefficient_height, cap);
            let bits = multiply_capped(&dh, &BigUint::from(2u8), cap);
            return (bits < *cap).then_some(bits);
        }
        let n = self.logs.clone().max(BigUint::one());
        let d = &self.degree;
        let v = (d * &self.argument_height + 4u8).max(n.clone());
        let w = self.coefficient_height.clone().max(BigUint::one());
        let mul = |a: &BigUint, b: &BigUint| multiply_capped(a, b, cap);
        let mut result = power_capped(BigUint::from(2u8), &(&n * 8u8 + 51u8), cap);
        if result >= *cap {
            return None;
        }
        for factor in [
            power_capped(n.clone(), &(&n * 2u8), cap),
            power_capped(d.clone(), &(&n + 2u8), cap),
            power_capped(v.clone(), &n, cap),
            (w + 1u8 + mul(d, &v)).min(cap.clone()),
            (d + 1u8).min(cap.clone()),
            2u8.into(),
        ] {
            result = mul(&result, &factor);
            if result >= *cap {
                return None;
            }
        }
        Some(result)
    }
    /// A bound metadata proof may certify zero only by STRICT containment.
    /// Compare rational bit lengths before constructing a potentially huge
    /// power of two; astronomical bounds never allocate that denominator.
    pub(crate) fn proves_zero(&self, enclosure: &Iv) -> bool {
        if !enclosure.contains_zero() {
            return false;
        }
        if enclosure.lo.is_zero() && enclosure.hi.is_zero() {
            return true;
        }
        // For a nonzero rational endpoint, |n/d|>=1/d>2^-bits(d).
        // Thus a theorem exponent at least this cap cannot certify current
        // containment. Saturate only this monotone proof computation;
        // retain all original metadata and retry at the next precision.
        let cap = BigUint::from(
            super::precision::bit_length(&enclosure.lo.denom().magnitude()).max(
                super::precision::bit_length(&enclosure.hi.denom().magnitude()),
            ),
        ) + 1u8;
        let Some(bits) = self.separation_bits_below(&cap) else {
            return false;
        };
        less_than_dyadic(&enclosure.lo, &bits) && less_than_dyadic(&enclosure.hi, &bits)
    }
}

fn multiply_capped(a: &BigUint, b: &BigUint, cap: &BigUint) -> BigUint {
    if a.is_zero() || b.is_zero() {
        return BigUint::zero();
    }
    if a >= cap || b >= cap || a > &(cap / b) {
        return cap.clone();
    }
    (a * b).min(cap.clone())
}

fn power_capped(mut base: BigUint, exponent: &BigUint, cap: &BigUint) -> BigUint {
    let mut exponent = exponent.clone();
    let mut value = BigUint::one();
    while !exponent.is_zero() {
        if exponent.bit(0) {
            value = multiply_capped(&value, &base, cap);
            if value >= *cap {
                return cap.clone();
            }
        }
        exponent >>= 1usize;
        if !exponent.is_zero() {
            base = multiply_capped(&base, &base, cap);
        }
    }
    value
}

fn less_than_dyadic(q: &Q, bits: &BigUint) -> bool {
    if q.is_zero() {
        return true;
    }
    let numerator = q.numer().magnitude();
    let denominator = q.denom().magnitude();
    let total = BigUint::from(super::precision::bit_length(&numerator)) + bits;
    let db = BigUint::from(super::precision::bit_length(&denominator));
    if total < db {
        return true;
    }
    if total > db {
        return false;
    }
    // Equal bit lengths imply this shift is no larger than the already
    // allocated denominator. Conversion cannot impose a semantic cap.
    let shift = u128::try_from(bits).expect("shift no larger than denominator");
    (numerator << shift) < denominator
}

/// Metadata of the exact rational-quadratic antiderivative at an endpoint.
/// W never vanishes on the accepted piece (bounded pixel + invertible H).
pub(crate) fn primitive(xyw: &[Poly; 3], endpoint: &Algebraic) -> Form {
    let q = |p: &Poly, i: usize| p.0.get(i).cloned().unwrap_or_else(Q::zero);
    let derivative = |p: &Poly| {
        Poly::new(
            p.0.iter()
                .enumerate()
                .skip(1)
                .map(|(i, v)| v * Q::from_integer(i.into()))
                .collect(),
        )
    };
    let numerator = xyw[0]
        .mul(&derivative(&xyw[1]))
        .add(&xyw[1].mul(&derivative(&xyw[0])).scale(&-Q::one()));
    let (n0, n1, n2) = (q(&numerator, 0), q(&numerator, 1), q(&numerator, 2));
    let (a, b, c) = (q(&xyw[2], 2), q(&xyw[2], 1), q(&xyw[2], 0));
    let r = Algebraic::rational;
    let one = Algebraic::integer(1);
    let t = endpoint;
    if a.is_zero() && b.is_zero() {
        assert!(!c.is_zero());
        let value = t
            .mul(&r(&n0))
            .add(&t.mul(t).mul(&r(&(n1 / Q::from_integer(2.into())))))
            .add(&t.mul(t).mul(t).mul(&r(&(n2 / Q::from_integer(3.into())))))
            .div(&r(&(&c * &c)));
        return Form::algebraic(&value);
    }
    if a.is_zero() {
        let s = t.mul(&r(&b)).add(&r(&c));
        let b2 = &b * &b;
        let m2 = &n2 / &b2;
        let m1 = &n1 / &b - Q::from_integer(2.into()) * &c * &n2 / &b2;
        let m0 = &n0 - &n1 * &c / &b + &n2 * &c * &c / &b2;
        return Form::algebraic(&s.mul(&r(&m2)).sub(&r(&m0).div(&s)))
            .add(&Form::log(&s, &r(&m1)))
            .scale(&(Q::one() / b));
    }
    let two = Q::from_integer(2.into());
    let four = Q::from_integer(4.into());
    let delta = &four * &a * &c - &b * &b;
    let z = t.mul(&r(&(&two * &a))).add(&r(&b));
    let denominator = z.mul(&z).add(&r(&delta));
    let aa = &a * &a;
    let aa_coef = &n2 / (&four * &aa);
    let bb_coef = &n1 / (&two * &a) - &b * &n2 / (&two * &aa);
    let cc_coef = &n0 - &b * &n1 / (&two * &a) + &b * &b * &n2 / (&four * &aa);
    let (j1, j2) = if delta.is_zero() {
        (
            Form::algebraic(&one.div(&z)),
            Form::algebraic(&one.div(&z.mul(&z).mul(&z).mul(&Algebraic::integer(3)))),
        )
    } else {
        // sqrt(|Delta|) adds at most one quadratic extension. For Delta>0
        // arguments 1 +/- i*z/r lie in the right half-plane. For Delta<0
        // positive |z +/- r| use the real principal logarithm. Signs/abs
        // change no height. There are exactly two logs per endpoint.
        let root = r(&delta).sqrt();
        let j1 = if delta > Q::zero() {
            let imaginary = Algebraic {
                degree: 2u8.into(),
                height: BigUint::zero(),
            };
            let arg = one.add(&imaginary.mul(&z.div(&root)));
            let coefficient = one.div(&Algebraic::integer(2).mul(&imaginary).mul(&root));
            Form::log(&arg, &coefficient).add(&Form::log(&arg, &coefficient))
        } else {
            let coefficient = one.div(&Algebraic::integer(2).mul(&root));
            Form::log(&z.sub(&root), &coefficient).add(&Form::log(&z.add(&root), &coefficient))
        };
        let reciprocal = Q::one() / (&two * &delta);
        let j2 =
            Form::algebraic(&z.div(&denominator).mul(&r(&reciprocal))).add(&j1.scale(&reciprocal));
        (j1, j2)
    };
    j1.scale(&aa_coef)
        .add(&j2.scale(&(cc_coef - aa_coef * &delta)))
        .add(&Form::algebraic(&r(&(-bb_coef / &two)).div(&denominator)))
        .scale(&(Q::from_integer(8.into()) * a))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn root_height_clears_denominators_and_does_not_divide_by_degree() {
        let p = Poly::new(vec![
            Q::from_integer(2.into()),
            Q::from_integer((-3).into()),
            Q::one(),
        ]);
        let a = Algebraic::root(&p);
        assert_eq!(a.degree, BigUint::from(2u8));
        assert_eq!(a.height, BigUint::from(3u8)); // log(sum|coeff|)=log6 <3
        let scaled = p.scale(&Q::new(1.into(), 1000.into()));
        assert!(Algebraic::root(&scaled).height >= a.height);
    }
    #[test]
    fn zero_certificate_is_strict_and_huge_exponent_stays_symbolic() {
        let bits = BigUint::from(7u8);
        let edge = Q::new(1.into(), 128.into());
        assert!(!less_than_dyadic(&edge, &bits));
        assert!(!less_than_dyadic(&-edge.clone(), &bits));
        assert!(less_than_dyadic(
            &(&edge / Q::from_integer(2.into())),
            &bits
        ));
        let enormous = BigUint::one() << 200usize;
        assert!(!less_than_dyadic(&edge, &enormous));
        assert!(less_than_dyadic(&Q::zero(), &enormous));
    }
    #[test]
    fn minimum_pw_parameters_match_reviewed_integer_substitution() {
        // n=d=v=w=1 gives 2U=12*2^59. Our principal-log padding uses v=4,
        // so it deliberately weakens further: 2U=96*2^59.
        let form = Form {
            degree: 1u8.into(),
            coefficient_height: 1u8.into(),
            argument_height: 0u8.into(),
            logs: 1u8.into(),
        };
        let expected = BigUint::from(96u8) << 59usize;
        assert_eq!(
            form.separation_bits_below(&(&expected + 1u8)),
            Some(expected.clone())
        );
        assert_eq!(form.separation_bits_below(&expected), None);
        assert!(!form.proves_zero(&Iv::new(
            Q::new((-1).into(), 1024.into()),
            Q::new(1.into(), 1024.into())
        )));
        assert!(form.proves_zero(&Iv::zero()));
    }
    #[test]
    fn mobius_and_colour_multipliers_include_every_coefficient() {
        let atom = Form::log(&Algebraic::integer(2), &Algebraic::integer(1));
        let sum = atom.add(&atom.scale(&Q::from_integer((-1).into())));
        assert_eq!(sum.logs, BigUint::from(2u8));
        let scaled = sum.scale(&Q::new(1.into(), BigInt::one() << 5000usize));
        assert!(scaled.coefficient_height >= BigUint::from(5000u16));
        assert_eq!(scaled.logs, sum.logs);
    }
    #[test]
    fn algebraic_zero_uses_height_separation_without_logarithm_padding() {
        let form = Form::rational(&Q::zero());
        let epsilon = Q::new(1.into(), 1024.into());
        assert!(form.proves_zero(&Iv::new(-epsilon.clone(), epsilon)));
        let nonzero = Form::rational(&Q::one());
        assert!(!nonzero.proves_zero(&Iv::point(Q::one())));
    }
}
