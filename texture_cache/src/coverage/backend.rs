//! Checked facade for the pinned num-bigint 0.4.8 / num-rational 0.4.2.
//! No inner value/reference escapes. See r1-backend-domain-proof.md for the
//! operation plans, including transitive scratch and allocation growth.
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::cmp::Ordering;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Shl, Shr, ShrAssign, Sub,
    SubAssign,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CapacityLimit {
    BitCount,
    ShiftIndex,
    ScratchLayout,
    PlanArithmetic,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IntegerBackendCapacity {
    pub(crate) operation: &'static str,
    pub(crate) limit: CapacityLimit,
    pub(crate) required: u128,
}
fn fail(operation: &'static str, limit: CapacityLimit, required: u128) -> ! {
    std::panic::panic_any(IntegerBackendCapacity {
        operation,
        limit,
        required,
    })
}
// cfg_digit! in num-bigint selects u64 only on 64-bit targets.
const LIMB_BITS: u128 = if cfg!(target_pointer_width = "64") {
    64
} else {
    32
};
fn plus(a: u128, b: u128) -> u128 {
    a.checked_add(b)
        .unwrap_or_else(|| fail("plan", CapacityLimit::PlanArithmetic, u128::MAX))
}
fn times(a: u128, b: u128) -> u128 {
    a.checked_mul(b)
        .unwrap_or_else(|| fail("plan", CapacityLimit::PlanArithmetic, u128::MAX))
}
fn count_with(op: &'static str, limbs: u128, bits: u128, address: u128) {
    let bit_count = times(limbs, bits);
    if bit_count > u64::MAX as u128 {
        fail(op, CapacityLimit::BitCount, bit_count);
    }
    // Internal Vec push/reserve may double a prior allocation. Every prior
    // allocation's logical capacity request is bounded by `limbs`.
    let bytes = times(times(limbs, 2), bits / 8);
    if bytes > address {
        fail(op, CapacityLimit::ScratchLayout, bytes);
    }
}
fn count(op: &'static str, limbs: u128) {
    count_with(op, limbs, LIMB_BITS, isize::MAX as u128);
}
fn add_plan(a: u128, b: u128) {
    count("add/sub", plus(a.max(b), 1));
}
fn mul_plan(a: u128, b: u128) {
    // mul3 accumulator a+b+1; Toom interpolation at most 2*i+6,
    // i=floor(max/3)+1, and its recursive operands at most i+1.
    // For Toom's min>256, max<2*min branch this is <=a+b+8.
    count("multiply", plus(plus(a, b), 8));
}
fn division_level(n: u128) -> u128 {
    // Normalization can append a limb. Top-level BZ may double its rounded
    // level once again when the high part is >= divisor.
    plus(n, 1)
        .checked_next_power_of_two()
        .and_then(|v| v.checked_mul(2))
        .unwrap_or_else(|| fail("division", CapacityLimit::PlanArithmetic, u128::MAX))
}
fn div_plan(a: u128, b: u128) {
    let level = division_level(a.max(b));
    let shift = times(level, LIMB_BITS);
    if shift > usize::MAX as u128 {
        fail("division", CapacityLimit::ShiftIndex, shift);
    }
    // Two-digit normalization/concatenation and three-half correction:
    // <=3*level+3. Child multiplication uses <=level limbs per operand.
    count("division", plus(times(level, 3), 3));
    mul_plan(level, level);
}
fn shift_plan(a: u128, shift: u128) {
    count("left shift", plus(plus(a, shift / LIMB_BITS), 1));
}
fn gcd_plan(a: u128, b: u128) {
    // Stein only subtracts/right-shifts, then restores common zero bits.
    count("gcd", plus(a.max(b), 1));
}
fn sqrt_plan(a: u128) {
    // Every Newton guess and self/guess is <=self+1; addition adds a limb.
    let n = plus(a, 1);
    add_plan(n, n);
    div_plan(n, n);
}
fn limbs(n: &num_bigint::BigUint) -> u128 {
    let digits = n.iter_u32_digits().len() as u128;
    if LIMB_BITS == 64 {
        digits.div_ceil(2)
    } else {
        digits
    }
}
fn raw_bits(n: &num_bigint::BigUint) -> u128 {
    let mut digits = n.iter_u64_digits();
    let len = digits.len();
    digits.next_back().map_or(0, |last| {
        (len as u128 - 1) * 64 + u128::from(64 - last.leading_zeros())
    })
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct BigInt(num_bigint::BigInt);
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct BigUint(num_bigint::BigUint);
impl BigInt {
    fn limbs(&self) -> u128 {
        limbs(self.0.magnitude())
    }
    pub(crate) fn magnitude(&self) -> BigUint {
        BigUint(self.0.magnitude().clone())
    }
    pub(crate) fn bits(&self) -> u128 {
        raw_bits(self.0.magnitude())
    }
    pub(crate) fn abs(&self) -> Self {
        Self(self.0.abs())
    }
    pub(crate) fn is_negative(&self) -> bool {
        self.0.is_negative()
    }
    pub(crate) fn is_positive(&self) -> bool {
        self.0.is_positive()
    }
    pub(crate) fn sqrt(&self) -> Self {
        sqrt_plan(self.limbs());
        Self(self.0.sqrt())
    }
}
impl BigUint {
    fn limbs(&self) -> u128 {
        limbs(&self.0)
    }
    pub(crate) fn bits(&self) -> u128 {
        raw_bits(&self.0)
    }
    pub(crate) fn bit(&self, n: u64) -> bool {
        self.0.bit(n)
    }
}
macro_rules! identities {
    ($t:ty, $raw:ty) => {
        impl Zero for $t {
            fn zero() -> Self {
                Self(<$raw>::zero())
            }
            fn is_zero(&self) -> bool {
                self.0.is_zero()
            }
        }
        impl One for $t {
            fn one() -> Self {
                Self(<$raw>::one())
            }
        }
        impl std::iter::Sum for $t {
            fn sum<I: Iterator<Item = Self>>(it: I) -> Self {
                it.fold(Self::zero(), |a, b| a + b)
            }
        }
        impl<'a> std::iter::Sum<&'a $t> for $t {
            fn sum<I: Iterator<Item = &'a $t>>(it: I) -> Self {
                it.fold(Self::zero(), |a, b| a + b)
            }
        }
        impl std::iter::Product for $t {
            fn product<I: Iterator<Item = Self>>(it: I) -> Self {
                it.fold(Self::one(), |a, b| a * b)
            }
        }
        impl<'a> std::iter::Product<&'a $t> for $t {
            fn product<I: Iterator<Item = &'a $t>>(it: I) -> Self {
                it.fold(Self::one(), |a, b| a * b)
            }
        }
    };
}
macro_rules! binary {
    ($t:ty, $trait:ident, $method:ident, $assign:ident, $am:ident, $plan:ident) => {
        impl $trait<&$t> for &$t {
            type Output = $t;
            fn $method(self, rhs: &$t) -> $t {
                $plan(self.limbs(), rhs.limbs());
                <$t>::wrap((&self.0).$method(&rhs.0))
            }
        }
        impl $trait<$t> for $t {
            type Output = $t;
            fn $method(self, rhs: $t) -> $t {
                (&self).$method(&rhs)
            }
        }
        impl $trait<&$t> for $t {
            type Output = $t;
            fn $method(self, rhs: &$t) -> $t {
                (&self).$method(rhs)
            }
        }
        impl $trait<$t> for &$t {
            type Output = $t;
            fn $method(self, rhs: $t) -> $t {
                self.$method(&rhs)
            }
        }
        impl $assign<$t> for $t {
            fn $am(&mut self, rhs: $t) {
                *self = (&*self).$method(&rhs);
            }
        }
        impl $assign<&$t> for $t {
            fn $am(&mut self, rhs: &$t) {
                *self = (&*self).$method(rhs);
            }
        }
    };
}
macro_rules! integers {
    ($t:ty, $raw:ty) => {
        impl $t {
            fn wrap(v: $raw) -> Self {
                Self(v)
            }
        }
        identities!($t, $raw);
        binary!($t, Add, add, AddAssign, add_assign, add_plan);
        binary!($t, Sub, sub, SubAssign, sub_assign, add_plan);
        binary!($t, Mul, mul, MulAssign, mul_assign, mul_plan);
        binary!($t, Div, div, DivAssign, div_assign, div_plan);
        binary!($t, Rem, rem, RemAssign, rem_assign, div_plan);
        impl ToPrimitive for $t {
            fn to_i64(&self) -> Option<i64> {
                self.0.to_i64()
            }
            fn to_u64(&self) -> Option<u64> {
                self.0.to_u64()
            }
            fn to_i128(&self) -> Option<i128> {
                self.0.to_i128()
            }
            fn to_u128(&self) -> Option<u128> {
                self.0.to_u128()
            }
            fn to_f64(&self) -> Option<f64> {
                count("integer conversion", self.limbs());
                self.0.to_f64()
            }
        }
    };
}
integers!(BigInt, num_bigint::BigInt);
integers!(BigUint, num_bigint::BigUint);
impl From<BigUint> for BigInt {
    fn from(v: BigUint) -> Self {
        Self(v.0.into())
    }
}
impl TryFrom<&BigUint> for u128 {
    type Error = ();
    fn try_from(v: &BigUint) -> Result<Self, ()> {
        v.0.to_u128().ok_or(())
    }
}
impl Neg for BigInt {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}
impl Neg for &BigInt {
    type Output = BigInt;
    fn neg(self) -> BigInt {
        BigInt(-&self.0)
    }
}
macro_rules! scalar {
    ($t:ty; $($s:ty),*) => {$ (
        impl From<$s> for $t { fn from(v:$s)->Self { Self(v.into()) } }
        impl Add<$s> for $t { type Output=Self; fn add(self,v:$s)->Self { self+Self::from(v) } }
        impl Add<$s> for &$t { type Output=$t; fn add(self,v:$s)->$t { self+<$t>::from(v) } }
        impl Sub<$s> for $t { type Output=Self; fn sub(self,v:$s)->Self { self-Self::from(v) } }
        impl Sub<$s> for &$t { type Output=$t; fn sub(self,v:$s)->$t { self-<$t>::from(v) } }
        impl Mul<$s> for $t { type Output=Self; fn mul(self,v:$s)->Self { self*Self::from(v) } }
        impl Mul<$s> for &$t { type Output=$t; fn mul(self,v:$s)->$t { self*<$t>::from(v) } }
        impl AddAssign<$s> for $t { fn add_assign(&mut self,v:$s) { *self += Self::from(v); } }
    )*}
}
scalar!(BigInt;u8,u16,u32,u64,u128,usize,i8,i16,i32,i64,i128,isize);
scalar!(BigUint;u8,u16,u32,u64,u128,usize);
macro_rules! shifts {
    ($t:ty; $($s:ty),*) => {$ (
        impl Shl<$s> for &$t { type Output=$t; fn shl(self,v:$s)->$t { let shift=u128::try_from(v).expect("nonnegative shift"); shift_plan(self.limbs(),shift); <$t>::wrap(&self.0 << shift) } }
        impl Shl<$s> for $t { type Output=Self; fn shl(self,v:$s)->Self { (&self)<<v } }
        impl Shr<$s> for &$t { type Output=$t; fn shr(self,v:$s)->$t { let shift=u128::try_from(v).expect("nonnegative shift"); add_plan(self.limbs(),0); <$t>::wrap(&self.0 >> shift) } }
        impl Shr<$s> for $t { type Output=Self; fn shr(self,v:$s)->Self { (&self)>>v } }
        impl ShrAssign<$s> for $t { fn shr_assign(&mut self,v:$s) { *self=(&*self)>>v; } }
    )*}
}
shifts!(BigInt;u128,usize,i128,i64,i32);
shifts!(BigUint;u128,usize,i32);

#[derive(Clone, Default)]
pub(crate) struct Q(num_rational::BigRational);
impl Q {
    /// Heap bytes in a fresh clone. Pinned num-bigint 0.4.8 clones a digit
    /// slice of length 0 or 1 inline, and longer slices to an exact-size Vec.
    #[cfg(feature = "wgpu")]
    pub(crate) fn cloned_heap_bytes(&self) -> usize {
        [self.0.numer(), self.0.denom()]
            .into_iter()
            .map(|n| {
                let words = n.magnitude().iter_u32_digits().len();
                let limb = size_of::<usize>();
                let bytes = (words * 4).next_multiple_of(limb);
                if bytes <= limb { 0 } else { bytes }
            })
            .sum()
    }

    pub(crate) fn new(n: BigInt, d: BigInt) -> Self {
        normalize_plan(n.limbs(), d.limbs());
        Self(num_rational::BigRational::new(n.0, d.0))
    }
    pub(crate) fn from_integer(n: BigInt) -> Self {
        Self(num_rational::BigRational::from_integer(n.0))
    }
    pub(crate) fn from_float(v: f64) -> Option<Self> {
        // A finite binary64 has at most 1075 bits in either component;
        // from_float calls new (normalization), never data-dependent growth.
        normalize_plan(1075u128.div_ceil(LIMB_BITS), 1075u128.div_ceil(LIMB_BITS));
        num_rational::BigRational::from_float(v).map(Self)
    }
    pub(crate) fn numer(&self) -> BigInt {
        BigInt(self.0.numer().clone())
    }
    pub(crate) fn denom(&self) -> BigInt {
        BigInt(self.0.denom().clone())
    }
    fn sizes(&self) -> (u128, u128) {
        (
            limbs(self.0.numer().magnitude()),
            limbs(self.0.denom().magnitude()),
        )
    }
    pub(crate) fn abs(&self) -> Self {
        Self(self.0.abs())
    }
    pub(crate) fn is_negative(&self) -> bool {
        self.0.is_negative()
    }
    pub(crate) fn is_positive(&self) -> bool {
        self.0.is_positive()
    }
    pub(crate) fn is_integer(&self) -> bool {
        self.0.is_integer()
    }
    pub(crate) fn to_integer(&self) -> BigInt {
        let (n, d) = self.sizes();
        div_plan(n, d);
        BigInt(self.0.to_integer())
    }
    pub(crate) fn floor(&self) -> Self {
        self.round_plan();
        Self(self.0.floor())
    }
    pub(crate) fn ceil(&self) -> Self {
        self.round_plan();
        Self(self.0.ceil())
    }
    pub(crate) fn round(&self) -> Self {
        self.round_plan();
        Self(self.0.round())
    }
    fn round_plan(&self) {
        let (n, d) = self.sizes();
        let m = plus(n.max(d), 2);
        add_plan(m, m);
        div_plan(m, m);
    }
}
fn normalize_plan(n: u128, d: u128) {
    gcd_plan(n, d);
    div_plan(n, d);
}
fn rational_plan(a: (u128, u128), b: (u128, u128), sum: bool, divide: bool) {
    let (an, ad) = a;
    let (mut bn, mut bd) = b;
    if divide {
        std::mem::swap(&mut bn, &mut bd);
    }
    // GCD cross-cancellation never grows operands. Addition's LCM is <=ad+bd;
    // its quotient by ad (bd) is <=bd (ad), including scratch before reduction.
    let den = plus(ad, bd);
    let num = if sum {
        plus(plus(an, bd).max(plus(bn, ad)), 1)
    } else {
        plus(an, bn)
    };
    mul_plan(ad, bd);
    if sum {
        mul_plan(an, bd);
        mul_plan(bn, ad);
        add_plan(num, num);
    } else {
        mul_plan(an, bn);
    }
    normalize_plan(an.max(ad).max(bn).max(bd).max(num).max(den), den.max(num));
}
macro_rules! rational_binary {
    ($tr:ident,$method:ident,$as:ident,$am:ident,$sum:expr,$div:expr) => {
        impl $tr<&Q> for &Q {
            type Output = Q;
            fn $method(self, rhs: &Q) -> Q {
                rational_plan(self.sizes(), rhs.sizes(), $sum, $div);
                Q((&self.0).$method(&rhs.0))
            }
        }
        impl $tr<Q> for Q {
            type Output = Q;
            fn $method(self, rhs: Q) -> Q {
                (&self).$method(&rhs)
            }
        }
        impl $tr<&Q> for Q {
            type Output = Q;
            fn $method(self, rhs: &Q) -> Q {
                (&self).$method(rhs)
            }
        }
        impl $tr<Q> for &Q {
            type Output = Q;
            fn $method(self, rhs: Q) -> Q {
                self.$method(&rhs)
            }
        }
        impl $as<Q> for Q {
            fn $am(&mut self, rhs: Q) {
                *self = (&*self).$method(&rhs);
            }
        }
        impl $as<&Q> for Q {
            fn $am(&mut self, rhs: &Q) {
                *self = (&*self).$method(rhs);
            }
        }
    };
}
rational_binary!(Add, add, AddAssign, add_assign, true, false);
rational_binary!(Sub, sub, SubAssign, sub_assign, true, false);
rational_binary!(Mul, mul, MulAssign, mul_assign, false, false);
rational_binary!(Div, div, DivAssign, div_assign, false, true);
identities!(Q, num_rational::BigRational);
impl Neg for Q {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}
impl Neg for &Q {
    type Output = Q;
    fn neg(self) -> Q {
        Q(-&self.0)
    }
}
impl PartialEq for Q {
    fn eq(&self, rhs: &Self) -> bool {
        self.0.numer() == rhs.0.numer() && self.0.denom() == rhs.0.denom()
    }
}
impl Eq for Q {}
impl Ord for Q {
    fn cmp(&self, rhs: &Self) -> Ordering {
        let (an, ad) = self.sizes();
        let (bn, bd) = rhs.sizes();
        // Stock Ratio comparison recursively performs continued fractions.
        // Use cross-products to bound both backend scratch and call depth.
        mul_plan(an, bd);
        mul_plan(bn, ad);
        (self.0.numer() * rhs.0.denom()).cmp(&(rhs.0.numer() * self.0.denom()))
    }
}
impl PartialOrd for Q {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.cmp(rhs))
    }
}
impl ToPrimitive for Q {
    fn to_i128(&self) -> Option<i128> {
        self.to_integer().to_i128()
    }
    fn to_u128(&self) -> Option<u128> {
        self.to_integer().to_u128()
    }
    fn to_i64(&self) -> Option<i64> {
        self.to_integer().to_i64()
    }
    fn to_u64(&self) -> Option<u64> {
        self.to_integer().to_u64()
    }
    fn to_f64(&self) -> Option<f64> {
        let (n, d) = self.sizes();
        // ratio_to_f64 grows at most 56 bits beyond max input width.
        let m = plus(n.max(d), 56u128.div_ceil(LIMB_BITS) + 1);
        div_plan(m, m);
        self.0.to_f64()
    }
}
impl TryFrom<BigInt> for u8 {
    type Error = ();
    fn try_from(v: BigInt) -> Result<Self, ()> {
        v.0.to_u8().ok_or(())
    }
}

#[cfg(all(test, workspace_reference_tests))]
impl Q {
    /// One-way import from the independent reference. No production escape.
    pub(crate) fn from_reference(v: num_rational::BigRational) -> Self {
        normalize_plan(limbs(v.numer().magnitude()), limbs(v.denom().magnitude()));
        Self(v)
    }
}

// Debug output is deliberately structural for large integers: backend decimal
// formatting has its own radix-conversion scratch and is not an evaluation API.
impl std::fmt::Debug for BigInt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(n) = self.0.to_i128() {
            return n.fmt(f);
        }
        f.debug_struct("BigInt")
            .field("bits", &self.bits())
            .field("negative", &self.is_negative())
            .finish()
    }
}
impl std::fmt::Debug for BigUint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(n) = self.0.to_u128() {
            return n.fmt(f);
        }
        f.debug_struct("BigUint")
            .field("bits", &self.bits())
            .finish()
    }
}
impl std::fmt::Debug for Q {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Q")
            .field("numerator", &self.numer())
            .field("denominator", &self.denom())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::super::precision::{ResourceError, catch};
    use super::*;
    fn backend_error(f: impl FnOnce()) -> IntegerBackendCapacity {
        match catch(f) {
            Err(ResourceError::IntegerBackendCapacity(e)) => e,
            other => panic!("expected backend error, got {other:?}"),
        }
    }
    #[test]
    fn symbolic_bit_count_and_byte_layout_boundaries() {
        // Concrete RED for the former byte-only precision predicate:
        // 2^(2^64) is byte-addressable on a symbolic 64-bit target.
        let shift = 1u128 << 64;
        assert!(shift / 8 < i64::MAX as u128);
        assert_eq!(
            backend_error(|| count_with("old witness", shift / 64 + 2, 64, i64::MAX as u128)).limit,
            CapacityLimit::BitCount
        );
        let last = u64::MAX as u128 / 64;
        count_with("symbolic", last, 64, u128::MAX);
        assert_eq!(
            backend_error(|| count_with("symbolic", last + 1, 64, u128::MAX)).limit,
            CapacityLimit::BitCount
        );
        // A 32-bit address domain reaches layout capacity first. No arrays.
        let address = i32::MAX as u128;
        let last = address / 8;
        count_with("symbolic", last, 32, address);
        assert_eq!(
            backend_error(|| count_with("symbolic", last + 1, 32, address)).limit,
            CapacityLimit::ScratchLayout
        );
    }
    #[test]
    fn symbolic_shift_product_and_rational_growth_fail_before_work() {
        let last = u64::MAX as u128 / LIMB_BITS;
        assert_eq!(
            backend_error(|| shift_plan(last, LIMB_BITS)).limit,
            CapacityLimit::BitCount
        );
        assert_eq!(
            backend_error(|| mul_plan(last / 2, last / 2)).limit,
            CapacityLimit::BitCount
        );
        assert_eq!(
            backend_error(|| rational_plan(
                (last / 2, last / 2),
                (last / 2, last / 2),
                true,
                false
            ))
            .limit,
            CapacityLimit::BitCount
        );
        assert_eq!(
            backend_error(|| shift_plan(1, u128::MAX)).limit,
            CapacityLimit::PlanArithmetic
        );
    }
    #[test]
    fn symbolic_division_rounding_doubling_and_index_are_checked() {
        assert_eq!(division_level(127), 256);
        assert_eq!(division_level(128), 512);
        assert_eq!(division_level(255), 512);
        assert_eq!(division_level(256), 1024);
        let n = usize::MAX as u128 / LIMB_BITS;
        assert_eq!(
            backend_error(|| div_plan(n, 65)).limit,
            CapacityLimit::ShiftIndex
        );
        assert_eq!(
            backend_error(|| {
                division_level(u128::MAX);
            })
            .limit,
            CapacityLimit::PlanArithmetic
        );
    }
    #[test]
    fn ordinary_arithmetic_keeps_exact_values() {
        let a = Q::new((-7).into(), 12.into());
        let b = Q::new(5.into(), 18.into());
        assert_eq!(&a + &b, Q::new((-11).into(), 36.into()));
        assert_eq!(&a - &b, Q::new((-31).into(), 36.into()));
        assert_eq!(&a * &b, Q::new((-35).into(), 216.into()));
        assert_eq!(&a / &b, Q::new((-21).into(), 10.into()));
        assert!(a < b);
        assert_eq!(a.floor().to_integer(), BigInt::from(-1));
        assert_eq!(a.ceil().to_integer(), BigInt::zero());
        assert_eq!(a.round().to_integer(), BigInt::from(-1));
        assert_eq!(Q::from_float(0.125), Some(Q::new(1.into(), 8.into())));
        assert_eq!(b.to_f64(), Some(5.0 / 18.0));
        let n = (BigInt::one() << 4097usize) + 17u8;
        let squared = &n * &n;
        assert_eq!(squared.sqrt(), n);
        assert_eq!(&squared / &n, n);
    }
}
