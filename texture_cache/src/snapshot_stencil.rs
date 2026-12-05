//! Certified AREA pullback geometry. D43 point arithmetic is deliberately separate.
//!
//! A source cell is clipped in the destination lattice by `nu - edge*w`.
//! Triangle area is proportional to `det(destination)/(w0*w1*w2)`; the common
//! map determinant cancels when normalizing. Consequently a nonsingular thin
//! image never needs to be represented by collapsed source-space f32 vertices.
//!
//! The interval and exact tiers execute the same geometry; ambiguity refines
//! the same canonical decision in exact rationals. Native colour stays with
//! its backend; this module owns geometry, class and rounded weights only.

use crate::coverage::{Q, fast::F, q32};
use num_traits::{ToPrimitive, Zero};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Input {
    pub(crate) h: [f32; 9],
    pub(crate) pixel: [i64; 2],
    pub(crate) source: [i64; 2],
    pub(crate) near: f32,
    pub(crate) logical: [u32; 2],
}

#[derive(Default, Debug)]
pub(crate) struct Work {
    pub(crate) pixels: u64,
    pub(crate) cell_clips: u64,
    pub(crate) exact_refinements: u64,
    pub(crate) template_hits: u64,
    #[cfg(test)]
    pub(crate) interval_nanoseconds: u64,
    #[cfg(test)]
    pub(crate) exact_nanoseconds: u64,
}
impl Work {
    pub(crate) fn record(&self) {
        crate::diagnostics::add(|l| &l.snapshot_area_geometry, self.pixels);
        crate::diagnostics::add(|l| &l.snapshot_area_exact, self.exact_refinements);
        crate::diagnostics::add(|l| &l.snapshot_area_templates, self.template_hits);
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg(test)]
pub(crate) struct Term {
    pub(crate) x: i64,
    pub(crate) y: i64,
    pub(crate) weight: f32,
}

#[derive(Debug, PartialEq)]
#[cfg(test)]
pub(crate) enum Stencil {
    NoFront,
    Unbounded,
    Finite { terms: Vec<Term>, visible: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Class {
    Point,
    Area(crate::snapshot_mip::LevelChoice),
    NoFront,
    Unbounded,
}

#[derive(Clone, Debug)]
pub(crate) struct MipTerm {
    pub(crate) level: u32,
    pub(crate) x: i64,
    pub(crate) y: i64,
    pub(crate) weight: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct Plan {
    pub(crate) class: Class,
    pub(crate) visible: f32,
    pub(crate) first: Vec<MipTerm>,
    pub(crate) second: Vec<MipTerm>,
}

#[cfg(any(feature = "tiny-skia", test))]
pub(crate) fn sample_plan(
    plan: &Plan,
    mut fetch: impl FnMut(u32, i64, i64) -> Option<[u8; 4]>,
) -> Option<[f32; 4]> {
    let Class::Area(choice) = plan.class else {
        return match plan.class {
            Class::Point => None,
            _ => Some([0.; 4]),
        };
    };
    let mut integrate = |terms: &[MipTerm]| -> Option<[f32; 4]> {
        let mut sum = [0_f32; 4];
        for term in terms {
            let native = fetch(term.level, term.x, term.y)?;
            for c in 0..4 {
                sum[c] += term.weight * f32::from(native[c]);
            }
        }
        Some(sum)
    };
    let first = integrate(&plan.first)?;
    let value = if choice.blend > 0. {
        let second = integrate(&plan.second)?;
        std::array::from_fn(|c| first[c] + choice.blend * (second[c] - first[c]))
    } else {
        first
    };
    Some(value.map(|channel| channel * plan.visible))
}

/// Translation template for an integral affine lattice. Mip phases must be
/// unchanged; boundary cells deliberately leave this fast path and use the
/// same pullback geometry, rather than translating a clipped template.
pub(crate) struct MipTemplate {
    input: Input,
    clip: Option<[f32; 4]>,
    plan: Plan,
    linear: [i64; 4],
}
impl MipTemplate {
    pub(crate) fn new(input: &Input, clip: Option<[f32; 4]>, plan: &Plan) -> Option<Self> {
        if input.h[6..] != [0., 0., 1.] || plan.visible != 1. {
            return None;
        }
        if plan.class == Class::Point {
            return Some(Self {
                input: *input,
                clip,
                plan: plan.clone(),
                linear: [0; 4],
            });
        }
        let linear = [input.h[0], input.h[1], input.h[3], input.h[4]];
        if linear.iter().any(|v| {
            v.fract() != 0. || f64::from(*v) < i64::MIN as f64 || f64::from(*v) >= i64::MAX as f64
        }) {
            return None;
        }
        let Class::Area(choice) = plan.class else {
            return (plan.class == Class::Point).then(|| Self {
                input: *input,
                clip,
                plan: plan.clone(),
                linear: linear.map(|v| v as i64),
            });
        };
        if plan.first.iter().any(|term| term.level != choice.level)
            || plan
                .second
                .iter()
                .any(|term| term.level != choice.level + 1)
        {
            return None;
        }
        let step = 1_i64.checked_shl(choice.level.checked_add(u32::from(choice.blend > 0.))?)?;
        let linear = linear.map(|v| v as i64);
        if linear.iter().any(|v| v % step != 0) {
            return None;
        }
        let mut limits = [
            Q::integer(0),
            Q::integer(0),
            Q::integer(i64::from(input.logical[0])),
            Q::integer(i64::from(input.logical[1])),
        ];
        if let Some(clip) = clip {
            for i in 0..4 {
                let value = Q::binary(clip[i])?;
                if (i < 2 && value > limits[i]) || (i >= 2 && value < limits[i]) {
                    limits[i] = value;
                }
            }
        }
        let Domain::Finite(shape) = geometry::<Q>(input)? else {
            return None;
        };
        for point in &shape.polygon {
            for axis in 0..2 {
                let position = eval(&shape.rows[axis], point)
                    .div(&eval(&shape.rows[2], point))?
                    .add(&Q::integer(input.source[axis]));
                if position < limits[axis] || position > limits[axis + 2] {
                    return None;
                }
            }
        }
        let template = Self {
            input: *input,
            clip,
            plan: plan.clone(),
            linear,
        };
        template.at(input, clip, &mut Work::default())?;
        Some(template)
    }
    pub(crate) fn at(
        &self,
        input: &Input,
        clip: Option<[f32; 4]>,
        work: &mut Work,
    ) -> Option<Plan> {
        if input.h != self.input.h
            || input.near != self.input.near
            || input.logical != self.input.logical
            || clip != self.clip
        {
            return None;
        }
        if self.plan.class == Class::Point {
            work.template_hits += 1;
            return Some(self.plan.clone());
        }
        let dx = input.pixel[0].checked_sub(self.input.pixel[0])?;
        let dy = input.pixel[1].checked_sub(self.input.pixel[1])?;
        let shifts: [i64; 2] = [
            self.linear[0]
                .checked_mul(dx)?
                .checked_add(self.linear[1].checked_mul(dy)?)?
                .checked_add(input.source[0].checked_sub(self.input.source[0])?)?,
            self.linear[2]
                .checked_mul(dx)?
                .checked_add(self.linear[3].checked_mul(dy)?)?
                .checked_add(input.source[1].checked_sub(self.input.source[1])?)?,
        ];
        let mut plan = self.plan.clone();
        let mut limits = [
            0_f64,
            0.,
            f64::from(input.logical[0]),
            f64::from(input.logical[1]),
        ];
        if let Some(clip) = clip {
            limits[0] = limits[0].max(f64::from(clip[0]));
            limits[1] = limits[1].max(f64::from(clip[1]));
            limits[2] = limits[2].min(f64::from(clip[2]));
            limits[3] = limits[3].min(f64::from(clip[3]));
        }
        for term in plan.first.iter_mut().chain(&mut plan.second) {
            let step = 1_i64.checked_shl(term.level)?;
            if shifts.iter().any(|shift| shift % step != 0) {
                return None;
            }
            term.x = term.x.checked_add(shifts[0] / step)?;
            term.y = term.y.checked_add(shifts[1] / step)?;
            for (axis, value) in [term.x, term.y].into_iter().enumerate() {
                let lo = value.checked_mul(step)?;
                let hi = lo.checked_add(step)?;
                if (lo as f64) < limits[axis] || (hi as f64) > limits[axis + 2] {
                    return None;
                }
            }
        }
        work.template_hits += 1;
        Some(plan)
    }
}

/// All arithmetic is exact or enclosing. None means the interval tier cannot
/// certify this decision; it never means invisible or a zero contribution.
trait Number: Clone {
    fn integer(v: i64) -> Self;
    fn binary(v: f32) -> Option<Self>;
    fn add(&self, rhs: &Self) -> Self;
    fn sub(&self, rhs: &Self) -> Self;
    fn mul(&self, rhs: &Self) -> Self;
    fn div(&self, rhs: &Self) -> Option<Self>;
    fn sign(&self) -> Option<Ordering>;
    /// Certifies normalized weights/coverage in [0,1]. LOD metric rounding
    /// needs a separate overflow-aware contract before using this operation.
    fn round(&self) -> Option<f32>;
    fn nearest(&self) -> Option<f32>;
    fn floor(&self) -> Option<i64>;
    fn ceil(&self) -> Option<i64>;
}

impl Number for F {
    fn integer(v: i64) -> Self {
        let value = v as f64;
        if v.unsigned_abs() <= 1_u64 << 53 {
            Self::point(value)
        } else {
            Self {
                lo: value.next_down(),
                hi: value.next_up(),
            }
        }
    }
    fn binary(v: f32) -> Option<Self> {
        v.is_finite().then(|| Self::point(f64::from(v)))
    }
    fn add(&self, rhs: &Self) -> Self {
        F::add(*self, *rhs)
    }
    fn sub(&self, rhs: &Self) -> Self {
        F::sub(*self, *rhs)
    }
    fn mul(&self, rhs: &Self) -> Self {
        // Always widen nonzero products. F's fused residual exactness shortcut
        // alone cannot certify an underflowed product.
        if *self == F::ZERO || *rhs == F::ZERO {
            return F::ZERO;
        }
        if self.lo == self.hi && rhs.lo == rhs.hi && residual_safe(self.lo, rhs.lo) {
            let product = self.lo * rhs.lo;
            if self.lo.mul_add(rhs.lo, -product) == 0.0 {
                return F::point(product);
            }
        }
        let p = [
            self.lo * rhs.lo,
            self.lo * rhs.hi,
            self.hi * rhs.lo,
            self.hi * rhs.hi,
        ];
        Self {
            lo: p.into_iter().fold(f64::INFINITY, f64::min).next_down(),
            hi: p.into_iter().fold(f64::NEG_INFINITY, f64::max).next_up(),
        }
    }
    fn div(&self, rhs: &Self) -> Option<Self> {
        if !self.is_finite() || !rhs.is_finite() || (rhs.lo <= 0.0 && rhs.hi >= 0.0) {
            return None;
        }
        if self.lo == self.hi && rhs.lo == rhs.hi {
            let quotient = self.lo / rhs.lo;
            if residual_safe(quotient, rhs.lo) && quotient.mul_add(rhs.lo, -self.lo) == 0.0 {
                return Some(F::point(quotient));
            }
            if self.lo == 0.0 {
                return Some(F::ZERO);
            }
        }
        let p = [
            self.lo / rhs.lo,
            self.lo / rhs.hi,
            self.hi / rhs.lo,
            self.hi / rhs.hi,
        ];
        let out = Self {
            lo: p.into_iter().fold(f64::INFINITY, f64::min).next_down(),
            hi: p.into_iter().fold(f64::NEG_INFINITY, f64::max).next_up(),
        };
        out.is_finite().then_some(out)
    }
    fn sign(&self) -> Option<Ordering> {
        if !self.is_finite() {
            None
        } else if self.lo > 0.0 {
            Some(Ordering::Greater)
        } else if self.hi < 0.0 {
            Some(Ordering::Less)
        } else if self.lo == 0.0 && self.hi == 0.0 {
            Some(Ordering::Equal)
        } else {
            None
        }
    }
    fn round(&self) -> Option<f32> {
        let a = self.lo as f32;
        let b = self.hi as f32;
        (self.is_finite() && a.is_finite() && a.to_bits() == b.to_bits()).then_some(a)
    }
    fn nearest(&self) -> Option<f32> {
        let a = self.lo as f32;
        let b = self.hi as f32;
        (self.is_finite() && a.to_bits() == b.to_bits()).then_some(a)
    }
    fn floor(&self) -> Option<i64> {
        integer_enclosure(self.lo.floor(), self.hi.floor())
    }
    fn ceil(&self) -> Option<i64> {
        integer_enclosure(self.lo.ceil(), self.hi.ceil())
    }
}

fn integer_enclosure(a: f64, b: f64) -> Option<i64> {
    (a == b && a >= i64::MIN as f64 && a < i64::MAX as f64).then_some(a as i64)
}

impl Number for Q {
    fn integer(v: i64) -> Self {
        Self::from_integer(v.into())
    }
    fn binary(v: f32) -> Option<Self> {
        q32(v)
    }
    fn add(&self, rhs: &Self) -> Self {
        self + rhs
    }
    fn sub(&self, rhs: &Self) -> Self {
        self - rhs
    }
    fn mul(&self, rhs: &Self) -> Self {
        self * rhs
    }
    fn div(&self, rhs: &Self) -> Option<Self> {
        (!rhs.is_zero()).then(|| self / rhs)
    }
    fn sign(&self) -> Option<Ordering> {
        Some(self.cmp(&Q::zero()))
    }
    fn round(&self) -> Option<f32> {
        self.nearest().filter(|value| value.is_finite())
    }
    fn nearest(&self) -> Option<f32> {
        if self < &Q::zero() {
            return (-self).nearest().map(|value| -value);
        }
        let overflow = q32(f32::MAX)? + q32(f32::from_bits(230 << 23))?;
        if self >= &overflow {
            return Some(f32::INFINITY);
        }
        // to_f64 supplies only a candidate. Certify against exact binary32
        // midpoint boundaries, including ties-to-even; no refinement cap.
        let mut candidate = self.to_f64()? as f32;
        if !candidate.is_finite() {
            candidate = f32::MAX;
        }
        loop {
            let low = candidate.next_down();
            let high = candidate.next_up();
            if !low.is_finite() {
                return None;
            }
            let two = Q::integer(2);
            let lo = (q32(low)? + q32(candidate)?) / &two;
            let hi = if high.is_finite() {
                (q32(high)? + q32(candidate)?) / &two
            } else {
                overflow.clone()
            };
            let even = candidate.to_bits() & 1 == 0;
            if self < &lo || (self == &lo && !even) {
                candidate = low;
            } else if self > &hi || (self == &hi && !even) {
                candidate = high;
            } else {
                return Some(if candidate == 0.0 { 0.0 } else { candidate });
            }
        }
    }
    fn floor(&self) -> Option<i64> {
        Q::floor(self).to_i64()
    }
    fn ceil(&self) -> Option<i64> {
        Q::ceil(self).to_i64()
    }
}

type Point<N> = [N; 2];
type Line<N> = [N; 3];
fn eval<N: Number>(line: &Line<N>, p: &Point<N>) -> N {
    line[0].mul(&p[0]).add(&line[1].mul(&p[1])).add(&line[2])
}
fn clip<N: Number>(input: Vec<Point<N>>, line: &Line<N>) -> Option<Vec<Point<N>>> {
    let mut out = Vec::with_capacity(input.len() + 1);
    let Some(mut previous) = input.last().cloned() else {
        return Some(out);
    };
    let mut a = eval(line, &previous);
    let mut inside = a.sign()? != Ordering::Less;
    for current in input {
        let b = eval(line, &current);
        let next = b.sign()? != Ordering::Less;
        if inside != next {
            let t = a.div(&a.sub(&b))?;
            out.push(std::array::from_fn(|axis| {
                previous[axis].add(&t.mul(&current[axis].sub(&previous[axis])))
            }));
        }
        if next {
            out.push(current.clone());
        }
        previous = current;
        a = b;
        inside = next;
    }
    Some(out)
}
fn cross<N: Number>(a: &Point<N>, b: &Point<N>, c: &Point<N>) -> N {
    b[0].sub(&a[0])
        .mul(&c[1].sub(&a[1]))
        .sub(&b[1].sub(&a[1]).mul(&c[0].sub(&a[0])))
}
fn measure<N: Number>(polygon: &[Point<N>], w: Option<&Line<N>>) -> Option<N> {
    let mut sum = N::integer(0);
    if polygon.len() < 3 {
        return Some(sum);
    }
    for index in 1..polygon.len() - 1 {
        let a = &polygon[0];
        let b = &polygon[index];
        let c = &polygon[index + 1];
        let mut value = cross(a, b, c);
        if let Some(w) = w {
            value = value.div(&eval(w, a).mul(&eval(w, b)).mul(&eval(w, c)))?;
        }
        sum = sum.add(&value);
    }
    if sum.sign()? == Ordering::Less {
        sum = N::integer(0).sub(&sum);
    }
    Some(sum)
}
fn rows<N: Number>(input: &Input) -> Option<[Line<N>; 3]> {
    let h: Vec<N> = input
        .h
        .iter()
        .map(|v| N::binary(*v))
        .collect::<Option<_>>()?;
    Some(std::array::from_fn(|row| {
        [
            h[3 * row].clone(),
            h[3 * row + 1].clone(),
            h[3 * row]
                .mul(&N::integer(input.pixel[0]))
                .add(&h[3 * row + 1].mul(&N::integer(input.pixel[1])))
                .add(&h[3 * row + 2]),
        ]
    }))
}
fn cell_line<N: Number>(numerator: &Line<N>, w: &Line<N>, edge: &N, greater: bool) -> Line<N> {
    std::array::from_fn(|i| {
        let value = numerator[i].sub(&edge.mul(&w[i]));
        if greater {
            value
        } else {
            N::integer(0).sub(&value)
        }
    })
}

struct Geometry<N> {
    rows: [Line<N>; 3],
    polygon: Vec<Point<N>>,
    determinant: N,
    total: N,
    visible: N,
    rectangle: Option<[N; 4]>,
}
enum Domain<N> {
    Finite(Geometry<N>),
    NoFront,
    Unbounded,
}

fn geometry<N: Number>(input: &Input) -> Option<Domain<N>> {
    let [u, v, w] = rows::<N>(input)?;
    let determinant = u[0]
        .mul(&v[1].mul(&w[2]).sub(&v[2].mul(&w[1])))
        .sub(&u[1].mul(&v[0].mul(&w[2]).sub(&v[2].mul(&w[0]))))
        .add(&u[2].mul(&v[0].mul(&w[1]).sub(&v[1].mul(&w[0]))));
    if determinant.sign()? == Ordering::Equal {
        return None;
    }
    let mut polygon = vec![
        [N::integer(0), N::integer(0)],
        [N::integer(1), N::integer(0)],
        [N::integer(1), N::integer(1)],
        [N::integer(0), N::integer(1)],
    ];
    let signs = polygon
        .iter()
        .map(|point| eval(&w, point).sign())
        .collect::<Option<Vec<_>>>()?;
    if signs.iter().all(|sign| *sign != Ordering::Greater) {
        return Some(Domain::NoFront);
    }
    if signs.iter().any(|sign| *sign != Ordering::Greater) {
        return Some(Domain::Unbounded);
    }
    if input.near > 0. {
        let mut cut = std::array::from_fn(|i| N::integer(0).sub(&w[i]));
        cut[2] = cut[2].add(&N::binary(input.near)?);
        polygon = clip(polygon, &cut)?;
    }
    let visible = measure(&polygon, None)?.div(&N::integer(2))?;
    if visible.sign()? == Ordering::Equal {
        return Some(Domain::NoFront);
    }
    let total = measure(&polygon, Some(&w))?;
    if total.sign()? != Ordering::Greater {
        return None;
    }
    let rectangle = if input.h[1] == 0.
        && input.h[3] == 0.
        && input.h[6] == 0.
        && input.h[7] == 0.
        && polygon.len() == 4
    {
        let coordinates = polygon
            .iter()
            .map(|point| {
                Some([
                    eval(&u, point)
                        .div(&eval(&w, point))?
                        .add(&N::integer(input.source[0])),
                    eval(&v, point)
                        .div(&eval(&w, point))?
                        .add(&N::integer(input.source[1])),
                ])
            })
            .collect::<Option<Vec<_>>>()?;
        axis_rectangle(&coordinates)
    } else {
        None
    };
    Some(Domain::Finite(Geometry {
        rows: [u, v, w],
        polygon,
        determinant,
        total,
        visible,
        rectangle,
    }))
}

fn axis_rectangle<N: Number>(points: &[Point<N>]) -> Option<[N; 4]> {
    if points.len() != 4 {
        return None;
    }
    for i in 0..4 {
        let j = (i + 1) % 4;
        let dx = points[j][0].sub(&points[i][0]).sign()?;
        let dy = points[j][1].sub(&points[i][1]).sign()?;
        if (dx == Ordering::Equal) == (dy == Ordering::Equal) {
            return None;
        }
    }
    let mut bounds = [
        points[0][0].clone(),
        points[0][1].clone(),
        points[0][0].clone(),
        points[0][1].clone(),
    ];
    for p in points {
        for axis in 0..2 {
            if p[axis].sub(&bounds[axis]).sign()? == Ordering::Less {
                bounds[axis] = p[axis].clone();
            }
            if p[axis].sub(&bounds[axis + 2]).sign()? == Ordering::Greater {
                bounds[axis + 2] = p[axis].clone();
            }
        }
    }
    Some(bounds)
}

fn projected_difference<N: Number>(
    numerator: &Line<N>,
    w: &Line<N>,
    a: &Point<N>,
    b: &Point<N>,
) -> Option<N> {
    let aw = eval(w, a);
    let bw = eval(w, b);
    eval(numerator, b)
        .mul(&aw)
        .sub(&eval(numerator, a).mul(&bw))
        .div(&aw.mul(&bw))
}

fn metrics<N: Number>(shape: &Geometry<N>) -> Option<(N, N)> {
    let [horizontal, vertical, denominator] = &shape.rows;
    if shape.visible.sub(&N::integer(1)).sign()? == Ordering::Equal && shape.polygon.len() == 4 {
        let p = &shape.polygon;
        let vector = |a: usize, b: usize, c: usize, d: usize| -> Option<[N; 2]> {
            Some([
                projected_difference(horizontal, denominator, &p[a], &p[b])?
                    .add(&projected_difference(
                        horizontal,
                        denominator,
                        &p[c],
                        &p[d],
                    )?)
                    .div(&N::integer(2))?,
                projected_difference(vertical, denominator, &p[a], &p[b])?
                    .add(&projected_difference(vertical, denominator, &p[c], &p[d])?)
                    .div(&N::integer(2))?,
            ])
        };
        let e1 = vector(0, 1, 3, 2)?;
        let e2 = vector(0, 3, 1, 2)?;
        let sum = e1[0]
            .mul(&e1[0])
            .add(&e1[1].mul(&e1[1]))
            .add(&e2[0].mul(&e2[0]))
            .add(&e2[1].mul(&e2[1]));
        let det = e1[0].mul(&e2[1]).sub(&e1[1].mul(&e2[0]));
        return Some((sum, det.mul(&det)));
    }
    let mut maximum = N::integer(0);
    for index in 0..shape.polygon.len() {
        let a = &shape.polygon[index];
        let b = &shape.polygon[(index + 1) % shape.polygon.len()];
        let dx = b[0].sub(&a[0]);
        let dy = b[1].sub(&a[1]);
        let lattice = dx.mul(&dx).add(&dy.mul(&dy));
        if lattice.sign()? == Ordering::Equal {
            continue;
        }
        let x = projected_difference(horizontal, denominator, a, b)?;
        let y = projected_difference(vertical, denominator, a, b)?;
        let stretch = x.mul(&x).add(&y.mul(&y)).div(&lattice)?;
        if stretch.sub(&maximum).sign()? == Ordering::Greater {
            maximum = stretch;
        }
    }
    if maximum.sign()? != Ordering::Greater {
        return None;
    }
    let det = shape
        .determinant
        .mul(&shape.total)
        .div(&shape.visible.mul(&N::integer(2)))?;
    let det2 = det.mul(&det);
    Some((maximum.add(&det2.div(&maximum)?), det2))
}

fn metric_choice<N: Number>(sum: &N, det2: &N) -> Option<Class> {
    use crate::snapshot_mip::{FootprintLevels, LevelChoice};
    let s = sum.nearest()?;
    let d = det2.nearest()?;
    if s == 0. {
        return Some(Class::Point);
    }
    if s.is_finite() && d.is_finite() {
        match crate::snapshot_mip::choose_metrics(s, d) {
            FootprintLevels::LevelZero => return Some(Class::Point),
            FootprintLevels::Minified(choice) => return Some(Class::Area(choice)),
            FootprintLevels::Invalid => {} // finite metrics can overflow 2*det2
        }
    }
    // Extend the same exponent/mantissa policy when a metric overflows its
    // binary32 transport. Scaling is exact; it is not a maximum-level cap.
    let mut rho = sum.div(&N::integer(512))?;
    let minor = N::integer(2).mul(det2).div(sum)?;
    if minor.sub(&rho).sign()? == Ordering::Greater {
        rho = minor;
    }
    if rho.sub(&N::integer(1)).sign()? == Ordering::Less {
        rho = N::integer(1);
    }
    let mut power = 0_u32;
    while rho.sub(&N::integer(4)).sign()? != Ordering::Less {
        rho = rho.div(&N::integer(4))?;
        power = power.checked_add(1)?;
    }
    let blend = if power < 2 {
        0.
    } else {
        rho.sub(&N::integer(1)).div(&N::integer(3))?.round()?
    };
    Some(Class::Area(LevelChoice {
        level: power.saturating_sub(2),
        blend,
    }))
}

#[cfg(any(feature = "wgpu", test))]
pub(crate) fn classify(input: &Input) -> Option<(Class, f32)> {
    fn run<N: Number>(input: &Input) -> Option<(Class, f32)> {
        match geometry::<N>(input)? {
            Domain::NoFront => Some((Class::NoFront, 0.)),
            Domain::Unbounded => Some((Class::Unbounded, 0.)),
            Domain::Finite(shape) => {
                let (sum, det2) = metrics(&shape)?;
                Some((metric_choice(&sum, &det2)?, shape.visible.round()?))
            }
        }
    }
    if !input.near.is_finite() || input.near < 0. {
        return None;
    }
    run::<F>(input).or_else(|| run::<Q>(input))
}

/// Preserve finite GPU base-polygon LOD operands. If their binary32 metric
/// transport over/underflows, extend that same base geometry with exact
/// arithmetic; n16 quadrature never substitutes a different LOD footprint.
#[cfg(feature = "wgpu")]
pub(crate) fn mapped_class(
    points: &[[f32; 2]],
    lattice: &[[f32; 2]],
    visible: f32,
    sum: f32,
    det2: f32,
) -> Option<Class> {
    fn run<N: Number>(points: &[[f32; 2]], lattice: &[[f32; 2]], visible: f32) -> Option<Class> {
        if points.len() < 3 || points.len() != lattice.len() || !(visible > 0. && visible <= 1.) {
            return None;
        }
        let points = points
            .iter()
            .map(|p| Some([N::binary(p[0])?, N::binary(p[1])?]))
            .collect::<Option<Vec<_>>>()?;
        let input = Input {
            h: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            pixel: [0, 0],
            source: [0, 0],
            near: 0.,
            logical: [1, 1],
        };
        let rows = rows::<N>(&input)?;
        let total = measure(&points, None)?;
        if total.sign()? != Ordering::Greater {
            return Some(Class::Point);
        }
        if visible == 1. && points.len() == 4 {
            let shape = Geometry {
                rows,
                polygon: points,
                total,
                determinant: N::integer(1),
                visible: N::integer(1),
                rectangle: None,
            };
            let (sum, det2) = metrics(&shape)?;
            return metric_choice(&sum, &det2);
        }
        let lattice = lattice
            .iter()
            .map(|p| Some([N::binary(p[0])?, N::binary(p[1])?]))
            .collect::<Option<Vec<_>>>()?;
        let mut maximum = N::integer(0);
        for i in 0..points.len() {
            let j = (i + 1) % points.len();
            let dx = lattice[j][0].sub(&lattice[i][0]);
            let dy = lattice[j][1].sub(&lattice[i][1]);
            let denominator = dx.mul(&dx).add(&dy.mul(&dy));
            if denominator.sign()? == Ordering::Equal {
                continue;
            }
            let x = points[j][0].sub(&points[i][0]);
            let y = points[j][1].sub(&points[i][1]);
            let stretch = x.mul(&x).add(&y.mul(&y)).div(&denominator)?;
            if stretch.sub(&maximum).sign()? == Ordering::Greater {
                maximum = stretch;
            }
        }
        if maximum.sign()? != Ordering::Greater {
            return None;
        }
        let det = total.div(&N::binary(visible)?.mul(&N::integer(2)))?;
        let det2 = det.mul(&det);
        let sum = maximum.add(&det2.div(&maximum)?);
        metric_choice(&sum, &det2)
    }
    match crate::snapshot_mip::choose_metrics(sum, det2) {
        crate::snapshot_mip::FootprintLevels::LevelZero => return Some(Class::Point),
        crate::snapshot_mip::FootprintLevels::Minified(choice) => return Some(Class::Area(choice)),
        crate::snapshot_mip::FootprintLevels::Invalid => {}
    }
    run::<F>(points, lattice, visible).or_else(|| run::<Q>(points, lattice, visible))
}

/// The selected mip pair shares one exact destination domain and denominator.
/// Logical and authored source clips affect mass, never that denominator.
pub(crate) fn mip_plan(
    input: &Input,
    source_clip: Option<[f32; 4]>,
    work: &mut Work,
) -> Option<Plan> {
    if !input.near.is_finite() || input.near < 0.0 {
        return None;
    }
    work.pixels += 1;
    mip_plan_number::<F>(input, source_clip, work).or_else(|| {
        work.exact_refinements += 1;
        mip_plan_number::<Q>(input, source_clip, work)
    })
}

fn mip_plan_number<N: Number>(
    input: &Input,
    source_clip: Option<[f32; 4]>,
    work: &mut Work,
) -> Option<Plan> {
    let shape = match geometry::<N>(input)? {
        Domain::NoFront => {
            return Some(Plan {
                class: Class::NoFront,
                visible: 0.,
                first: vec![],
                second: vec![],
            });
        }
        Domain::Unbounded => {
            return Some(Plan {
                class: Class::Unbounded,
                visible: 0.,
                first: vec![],
                second: vec![],
            });
        }
        Domain::Finite(shape) => shape,
    };
    let (sum, det2) = metrics(&shape)?;
    let class = metric_choice(&sum, &det2)?;
    let visible = shape.visible.round()?;
    integrate_shape(input, source_clip, work, &shape, class, visible)
}

/// Canonical actual-GPU perimeter quadrature. The signed polygon mass is
/// clipped as one boundary; concave fans must not sum absolute triangles.
#[cfg(any(feature = "wgpu", test))]
pub(crate) fn boundary_plan(
    points: &[[f32; 2]],
    class: Class,
    visible: f32,
    logical: [u32; 2],
    source_clip: Option<[f32; 4]>,
    work: &mut Work,
) -> Option<Plan> {
    fn run<N: Number>(
        points: &[[f32; 2]],
        class: Class,
        visible: f32,
        input: &Input,
        clip: Option<[f32; 4]>,
        work: &mut Work,
    ) -> Option<Plan> {
        let polygon = points
            .iter()
            .map(|p| Some([N::binary(p[0])?, N::binary(p[1])?]))
            .collect::<Option<Vec<_>>>()?;
        let rows = rows::<N>(input)?;
        let total = measure(&polygon, Some(&rows[2]))?;
        if total.sign()? != Ordering::Greater {
            // Edge extension can clamp the entire destination cell to a
            // line or a point. Its area mean has no denominator, so retain
            // the primary sampler for this pixel.
            return Some(Plan {
                class: Class::Point,
                visible,
                first: vec![],
                second: vec![],
            });
        }
        let rectangle = axis_rectangle(&polygon);
        let shape = Geometry {
            rows,
            polygon,
            determinant: N::integer(1),
            total,
            visible: N::binary(visible)?,
            rectangle,
        };
        integrate_shape(input, clip, work, &shape, class, visible)
    }
    if !visible.is_finite() || !(0. ..=1.).contains(&visible) {
        return None;
    }
    if !matches!(class, Class::Area(_)) {
        return Some(Plan {
            class,
            visible,
            first: vec![],
            second: vec![],
        });
    }
    let points = simplify_boundary(points);
    let input = Input {
        h: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        pixel: [0, 0],
        source: [0, 0],
        near: 0.,
        logical,
    };
    work.pixels += 1;
    run::<F>(&points, class, visible, &input, source_clip, work).or_else(|| {
        work.exact_refinements += 1;
        run::<Q>(&points, class, visible, &input, source_clip, work)
    })
}

/// Delete only exact axis-collinear intermediate vertices. This changes no
/// edge, winding or area and requires no numerical tolerance. The metric
/// selector still consumes the original base polygon, not this boundary.
#[cfg(any(feature = "wgpu", test))]
pub(crate) fn simplify_boundary(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut result = points.to_vec();
    loop {
        let remove = (0..result.len()).find(|&i| {
            if result.len() <= 3 {
                return false;
            }
            let a = result[(i + result.len() - 1) % result.len()];
            let b = result[i];
            let c = result[(i + 1) % result.len()];
            (0..2).any(|axis| {
                a[axis].to_bits() == b[axis].to_bits()
                    && b[axis].to_bits() == c[axis].to_bits()
                    && b[1 - axis] >= a[1 - axis].min(c[1 - axis])
                    && b[1 - axis] <= a[1 - axis].max(c[1 - axis])
            })
        });
        let Some(index) = remove else {
            break;
        };
        result.remove(index);
    }
    result
}

fn integrate_shape<N: Number>(
    input: &Input,
    source_clip: Option<[f32; 4]>,
    work: &mut Work,
    shape: &Geometry<N>,
    class: Class,
    visible: f32,
) -> Option<Plan> {
    let Class::Area(choice) = class else {
        return Some(Plan {
            class,
            visible,
            first: vec![],
            second: vec![],
        });
    };
    let mut limits = [
        N::integer(0),
        N::integer(0),
        N::integer(i64::from(input.logical[0])),
        N::integer(i64::from(input.logical[1])),
    ];
    if let Some(authored) = source_clip {
        for axis in 0..4 {
            let bound = N::binary(authored[axis])?;
            let ordering = bound.sub(&limits[axis]).sign()?;
            if (axis < 2 && ordering == Ordering::Greater)
                || (axis >= 2 && ordering == Ordering::Less)
            {
                limits[axis] = bound;
            }
        }
    }
    if limits[2].sub(&limits[0]).sign()? != Ordering::Greater
        || limits[3].sub(&limits[1]).sign()? != Ordering::Greater
    {
        return Some(Plan {
            class,
            visible,
            first: vec![],
            second: vec![],
        });
    }
    let level = |level, work: &mut Work| -> Option<Vec<MipTerm>> {
        let mut step = N::integer(1);
        for _ in 0..level {
            step = step.mul(&N::integer(2));
        }
        let mut bounds = [0_i64; 4];
        for axis in 0..2 {
            let mut lo = limits[axis + 2].clone();
            let mut hi = limits[axis].clone();
            for point in &shape.polygon {
                let value = eval(&shape.rows[axis], point)
                    .div(&eval(&shape.rows[2], point))?
                    .add(&N::integer(input.source[axis]));
                if value.sub(&lo).sign()? == Ordering::Less {
                    lo = value.clone();
                }
                if value.sub(&hi).sign()? == Ordering::Greater {
                    hi = value;
                }
            }
            if lo.sub(&limits[axis]).sign()? == Ordering::Less {
                lo = limits[axis].clone();
            }
            if hi.sub(&limits[axis + 2]).sign()? == Ordering::Greater {
                hi = limits[axis + 2].clone();
            }
            if hi.sub(&lo).sign()? != Ordering::Greater {
                return Some(vec![]);
            }
            bounds[axis] = lo.div(&step)?.floor()?;
            bounds[axis + 2] = hi.div(&step)?.ceil()?;
        }
        let mut terms = vec![];
        for y in bounds[1]..bounds[3] {
            for x in bounds[0]..bounds[2] {
                mip_cell(
                    input,
                    shape,
                    &limits,
                    (level, x, y),
                    &step,
                    work,
                    &mut terms,
                )?;
            }
        }
        terms.sort_by_key(|term| (term.level, term.y, term.x));
        Some(terms)
    };
    let first = level(choice.level, work)?;
    let second = if choice.blend > 0. {
        level(choice.level.checked_add(1)?, work)?
    } else {
        vec![]
    };
    Some(Plan {
        class,
        visible,
        first,
        second,
    })
}

fn mip_cell<N: Number>(
    input: &Input,
    shape: &Geometry<N>,
    limits: &[N; 4],
    cell: (u32, i64, i64),
    step: &N,
    work: &mut Work,
    terms: &mut Vec<MipTerm>,
) -> Option<()> {
    let (level, x, y) = cell;
    let edges = [
        N::integer(x).mul(step),
        N::integer(y).mul(step),
        N::integer(x).add(&N::integer(1)).mul(step),
        N::integer(y).add(&N::integer(1)).mul(step),
    ];
    let mut inside = true;
    for axis in 0..2 {
        if edges[axis + 2].sub(&limits[axis]).sign()? != Ordering::Greater
            || limits[axis + 2].sub(&edges[axis]).sign()? != Ordering::Greater
        {
            return Some(());
        }
        inside &= edges[axis].sub(&limits[axis]).sign()? != Ordering::Less
            && limits[axis + 2].sub(&edges[axis + 2]).sign()? != Ordering::Less;
    }
    if let Some(rect) = &shape.rectangle {
        let mut intersection = rect.clone();
        for axis in 0..2 {
            for lower in [&edges[axis], &limits[axis]] {
                if lower.sub(&intersection[axis]).sign()? == Ordering::Greater {
                    intersection[axis] = lower.clone();
                }
            }
            for upper in [&edges[axis + 2], &limits[axis + 2]] {
                if upper.sub(&intersection[axis + 2]).sign()? == Ordering::Less {
                    intersection[axis + 2] = upper.clone();
                }
            }
            if intersection[axis + 2].sub(&intersection[axis]).sign()? != Ordering::Greater {
                return Some(());
            }
        }
        work.cell_clips += 1;
        if level > 0 && !inside {
            mip_children(input, shape, limits, cell, step, work, terms)?;
        } else {
            let area = intersection[2]
                .sub(&intersection[0])
                .mul(&intersection[3].sub(&intersection[1]));
            let total = rect[2].sub(&rect[0]).mul(&rect[3].sub(&rect[1]));
            terms.push(MipTerm {
                level,
                x,
                y,
                weight: area.div(&total)?.round()?,
            });
        }
        return Some(());
    }
    // Reject cells outside the footprint before descending a clipped coarse
    // cell. Each retained leaf starts from the original domain, avoiding
    // recursively rounded vertices or a parent-dependent clipping order.
    let mut polygon = shape.polygon.clone();
    for index in [0, 2, 1, 3] {
        let axis = index % 2;
        let edge = edges[index].sub(&N::integer(input.source[axis]));
        polygon = clip(
            polygon,
            &cell_line(&shape.rows[axis], &shape.rows[2], &edge, index < 2),
        )?;
    }
    work.cell_clips += 1;
    if measure(&polygon, Some(&shape.rows[2]))?.sign()? != Ordering::Greater {
        return Some(());
    }
    if level > 0 && !inside {
        mip_children(input, shape, limits, cell, step, work, terms)?;
        return Some(());
    }
    if !inside {
        for index in [0, 2, 1, 3] {
            let axis = index % 2;
            let edge = limits[index].sub(&N::integer(input.source[axis]));
            polygon = clip(
                polygon,
                &cell_line(&shape.rows[axis], &shape.rows[2], &edge, index < 2),
            )?;
        }
    }
    let area = measure(&polygon, Some(&shape.rows[2]))?;
    if area.sign()? == Ordering::Greater {
        terms.push(MipTerm {
            level,
            x,
            y,
            weight: area.div(&shape.total)?.round()?,
        });
    }
    Some(())
}

fn mip_children<N: Number>(
    input: &Input,
    shape: &Geometry<N>,
    limits: &[N; 4],
    (level, x, y): (u32, i64, i64),
    step: &N,
    work: &mut Work,
    terms: &mut Vec<MipTerm>,
) -> Option<()> {
    let half = step.div(&N::integer(2))?;
    for dy in 0..2 {
        for dx in 0..2 {
            mip_cell(
                input,
                shape,
                limits,
                (
                    level - 1,
                    x.checked_mul(2)?.checked_add(dx)?,
                    y.checked_mul(2)?.checked_add(dy)?,
                ),
                &half,
                work,
                terms,
            )?;
        }
    }
    Some(())
}

/// Level-zero geometry kernel; mip/source-clip recursion and class metadata are
/// integrated after the canonical geometry and its cost have independent tests.
#[cfg(test)]
pub(crate) fn level_zero(input: &Input, work: &mut Work) -> Option<Stencil> {
    evaluate(input, work, true)
}
#[cfg(test)]
fn evaluate(input: &Input, work: &mut Work, clip_logical: bool) -> Option<Stencil> {
    if !input.near.is_finite() || input.near < 0.0 {
        return None;
    }
    work.pixels += 1;
    let start = std::time::Instant::now();
    let interval = plan::<F>(input, work, clip_logical);
    work.interval_nanoseconds += start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
    if let Some(stencil) = interval {
        return Some(stencil);
    }
    work.exact_refinements += 1;
    let start = std::time::Instant::now();
    let exact = plan::<Q>(input, work, clip_logical);
    work.exact_nanoseconds += start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
    exact
}
#[cfg(test)]
#[allow(
    clippy::too_many_lines,
    reason = "the independent interval and exact oracles share each clipping step"
)]
fn plan<N: Number>(input: &Input, work: &mut Work, clip_logical: bool) -> Option<Stencil> {
    let [u, v, w] = rows::<N>(input)?;
    let determinant = u[0]
        .mul(&v[1].mul(&w[2]).sub(&v[2].mul(&w[1])))
        .sub(&u[1].mul(&v[0].mul(&w[2]).sub(&v[2].mul(&w[0]))))
        .add(&u[2].mul(&v[0].mul(&w[1]).sub(&v[1].mul(&w[0]))));
    if determinant.sign()? == Ordering::Equal {
        return None;
    }
    let mut polygon = vec![
        [N::integer(0), N::integer(0)],
        [N::integer(1), N::integer(0)],
        [N::integer(1), N::integer(1)],
        [N::integer(0), N::integer(1)],
    ];
    let signs: Vec<_> = polygon
        .iter()
        .map(|p| eval(&w, p).sign())
        .collect::<Option<_>>()?;
    if signs.iter().all(|sign| *sign != Ordering::Greater) {
        return Some(Stencil::NoFront);
    }
    if signs.iter().any(|sign| *sign != Ordering::Greater) {
        return Some(Stencil::Unbounded);
    }
    if input.near > 0.0 {
        let mut cut = std::array::from_fn(|i| N::integer(0).sub(&w[i]));
        cut[2] = cut[2].add(&N::binary(input.near)?);
        polygon = clip(polygon, &cut)?;
    }
    let visible = measure(&polygon, None)?.div(&N::integer(2))?;
    if visible.sign()? == Ordering::Equal {
        return Some(Stencil::NoFront);
    }
    let total = measure(&polygon, Some(&w))?;
    if total.sign()? != Ordering::Greater {
        return None;
    }
    let bounds = |axis: usize, numerator: &Line<N>| -> Option<(i64, i64)> {
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        for p in &polygon {
            let mut position = eval(numerator, p)
                .div(&eval(&w, p))?
                .add(&N::integer(input.source[axis]));
            if clip_logical {
                if position.sign()? == Ordering::Less {
                    position = N::integer(0);
                } else {
                    let edge = N::integer(i64::from(input.logical[axis]));
                    if position.sub(&edge).sign()? == Ordering::Greater {
                        position = edge;
                    }
                }
            }
            lo = lo.min(position.floor()?);
            hi = hi.max(position.ceil()?);
        }
        Some(if clip_logical {
            (lo.max(0), hi.min(i64::from(input.logical[axis])))
        } else {
            (lo, hi)
        })
    };
    let (x0, x1) = bounds(0, &u)?;
    let (y0, y1) = bounds(1, &v)?;
    let mut terms = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            work.cell_clips += 1;
            let mut cell = polygon.clone();
            for (num, edge, greater) in [
                (&u, N::integer(x).sub(&N::integer(input.source[0])), true),
                (
                    &u,
                    N::integer(x)
                        .add(&N::integer(1))
                        .sub(&N::integer(input.source[0])),
                    false,
                ),
                (&v, N::integer(y).sub(&N::integer(input.source[1])), true),
                (
                    &v,
                    N::integer(y)
                        .add(&N::integer(1))
                        .sub(&N::integer(input.source[1])),
                    false,
                ),
            ] {
                cell = clip(cell, &cell_line(num, &w, &edge, greater))?;
            }
            let area = measure(&cell, Some(&w))?;
            if area.sign()? == Ordering::Greater {
                terms.push(Term {
                    x,
                    y,
                    weight: area.div(&total)?.round()?,
                });
            }
        }
    }
    Some(Stencil::Finite {
        terms,
        visible: visible.round()?,
    })
}

/// One exact translated stencil for an integral affine source step. Native
/// exterior is omitted only when instantiating, so a stencil first built
/// outside the source still works when its image moves inside later.
#[cfg(test)]
pub(crate) struct IntegralTemplate {
    map: [f32; 9],
    base_pixel: [i64; 2],
    base_source: [i64; 2],
    terms: Vec<Term>,
}
#[cfg(test)]
impl IntegralTemplate {
    pub(crate) fn new(input: &Input, work: &mut Work) -> Option<Self> {
        if input.h[6..] != [0.0, 0.0, 1.0]
            || input.near != 0.0
            || [0, 1, 3, 4].into_iter().any(|i| {
                input.h[i].fract() != 0.0
                    || f64::from(input.h[i]) < i64::MIN as f64
                    || f64::from(input.h[i]) >= i64::MAX as f64
            })
        {
            return None;
        }
        let Stencil::Finite { terms, visible } = evaluate(input, work, false)? else {
            return None;
        };
        if visible != 1.0 {
            return None;
        }
        Some(Self {
            map: input.h,
            base_pixel: input.pixel,
            base_source: input.source,
            terms,
        })
    }
    pub(crate) fn at(&self, input: &Input, work: &mut Work) -> Option<Stencil> {
        if input.h != self.map || input.near != 0.0 {
            return None;
        }
        let dx = input.pixel[0].checked_sub(self.base_pixel[0])?;
        let dy = input.pixel[1].checked_sub(self.base_pixel[1])?;
        let shift = |axis: usize| -> Option<i64> {
            let a = self.map[axis * 3] as i64;
            let b = self.map[axis * 3 + 1] as i64;
            a.checked_mul(dx)?
                .checked_add(b.checked_mul(dy)?)?
                .checked_add(input.source[axis].checked_sub(self.base_source[axis])?)
        };
        let sx = shift(0)?;
        let sy = shift(1)?;
        let mut terms = Vec::with_capacity(self.terms.len());
        for term in &self.terms {
            let x = term.x.checked_add(sx)?;
            let y = term.y.checked_add(sy)?;
            if x >= 0
                && y >= 0
                && x < i64::from(input.logical[0])
                && y < i64::from(input.logical[1])
            {
                terms.push(Term {
                    x,
                    y,
                    weight: term.weight,
                });
            }
        }
        work.template_hits += 1;
        Some(Stencil::Finite {
            terms,
            visible: 1.0,
        })
    }
}

/// Each operand's least nonzero bit is at least 2^-502, so the product's
/// least bit is at least 2^-1004. A nonzero fused residual cannot underflow
/// to zero. The upper bound also excludes multiplication overflow. Inputs
/// outside this certificate still use outward intervals and exact refinement.
fn residual_safe(a: f64, b: f64) -> bool {
    const LOW: f64 = f64::from_bits((1023 - 450) << 52);
    const HIGH: f64 = f64::from_bits((1023 + 450) << 52);
    (LOW..=HIGH).contains(&a.abs()) && (LOW..=HIGH).contains(&b.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metric_rounding_preserves_max_finite_until_the_overflow_midpoint() {
        let maximum = q32(f32::MAX).unwrap();
        let half_ulp = q32(f32::from_bits(230 << 23)).unwrap();
        let threshold = &maximum + &half_ulp;
        let tiny = Q::new(
            1.into(),
            crate::coverage::backend::BigInt::from(1) << 300_usize,
        );
        assert_eq!(maximum.nearest(), Some(f32::MAX));
        assert_eq!((&threshold - &tiny).nearest(), Some(f32::MAX));
        assert_eq!(threshold.nearest(), Some(f32::INFINITY));
        assert_eq!((&threshold + &tiny).nearest(), Some(f32::INFINITY));
        assert_eq!(Number::round(&threshold), None);
    }

    #[test]
    fn rational_weights_decide_ties_even_when_f64_loses_the_offset() {
        use crate::coverage::backend::BigInt;
        let tiny = Q::new(1.into(), BigInt::from(1) << 300_usize);
        for (a, b) in [
            (0.5_f32, 0.5_f32.next_up()),
            (0.5_f32.next_up(), 0.5_f32.next_up().next_up()),
            (0.0_f32, f32::from_bits(1)),
            (f32::from_bits(1), f32::from_bits(2)),
        ] {
            let midpoint = (q32(a).unwrap() + q32(b).unwrap()) / Q::integer(2);
            let below = &midpoint - &tiny;
            let above = &midpoint + &tiny;
            assert_eq!(below.to_f64(), midpoint.to_f64());
            assert_eq!(above.to_f64(), midpoint.to_f64());
            assert_eq!(Number::round(&below), Some(a));
            assert_eq!(Number::round(&above), Some(b));
            assert_eq!(
                Number::round(&midpoint),
                Some(if a.to_bits() & 1 == 0 { a } else { b })
            );
        }
        assert_eq!(Number::round(&Q::zero()), Some(0.0));
        assert_eq!(Number::round(&Q::integer(1)), Some(1.0));
    }
    #[test]
    fn original_collapsed_and_half_texel_images_retain_positive_area() {
        for (h, pixel, expected) in [
            (
                [4., 0., -1.5, 4., 16384., -3.5, 2., 0., -1.75],
                [3907, 0],
                2,
            ),
            ([5., 0., -2.375, 0., 4., 0., 2., 0., -1.75], [16384, 1], 2),
        ] {
            let input = Input {
                h,
                pixel,
                source: [0, 0],
                near: 0.,
                logical: [124, 44],
            };
            let mut work = Work::default();
            let result = level_zero(&input, &mut work).unwrap();
            let Stencil::Finite { terms, visible } = result else {
                panic!("positive nonsingular image")
            };
            assert_eq!(visible, 1.0);
            assert!(matches!(terms.as_slice(), [_, ..]));
            assert!(terms.iter().all(|term| term.x == expected));
            assert!(
                (terms.iter().map(|term| term.weight).sum::<f32>() - 1.0).abs()
                    < f32::EPSILON * 2.0
            );
        }
    }
    #[test]
    fn source_integer_translation_changes_indices_only() {
        let input = Input {
            h: [4., 0., -1.5, 4., 16384., -3.5, 2., 0., -1.75],
            pixel: [3907, 0],
            source: [0, 0],
            near: 0.,
            logical: [124, 44],
        };
        let mut translated = input;
        translated.source = [1_000_000, 1_000_000];
        translated.logical = [1_000_124, 1_000_044];
        let mut work = Work::default();
        let Stencil::Finite { terms: a, .. } = level_zero(&input, &mut work).unwrap() else {
            panic!()
        };
        let Stencil::Finite { terms: b, .. } = level_zero(&translated, &mut work).unwrap() else {
            panic!()
        };
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert_eq!(
                (a.x + 1_000_000, a.y + 1_000_000, a.weight.to_bits()),
                (b.x, b.y, b.weight.to_bits())
            );
        }
    }
    #[test]
    fn integral_affine_template_handles_edges_and_changing_maps() {
        let mut template_time = std::time::Duration::ZERO;
        let mut direct_time = std::time::Duration::ZERO;
        let mut work = Work::default();
        let mut direct_work = Work::default();
        for shear in [0., 1., 2., 3.] {
            let base = Input {
                h: [4., shear, 0.25, 0., 4., 0.5, 0., 0., 1.],
                pixel: [-2, -2],
                source: [0, 0],
                near: 0.,
                logical: [32, 32],
            };
            let started = std::time::Instant::now();
            let template = IntegralTemplate::new(&base, &mut work).unwrap();
            template_time += started.elapsed();
            for y in -1..10 {
                for x in -1..10 {
                    let input = Input {
                        pixel: [x, y],
                        ..base
                    };
                    let started = std::time::Instant::now();
                    let actual = template.at(&input, &mut work).unwrap();
                    template_time += started.elapsed();
                    let started = std::time::Instant::now();
                    let expected = level_zero(&input, &mut direct_work).unwrap();
                    direct_time += started.elapsed();
                    assert_eq!(actual, expected);
                }
            }
        }
        assert_eq!(work.pixels, 4);
        assert_eq!(work.template_hits, 484);
        eprintln!(
            "AREA pullback template cold/change-map work={work:?} elapsed={template_time:?}; direct work={direct_work:?} elapsed={direct_time:?}"
        );
    }

    #[test]
    fn changing_projective_maps_report_certified_planning_work() {
        let mut work = Work::default();
        let started = std::time::Instant::now();
        for slope in [1.0 / 4096.0, 1.0 / 1024.0, 1.0 / 256.0, 1.0 / 64.0] {
            for y in 0..4 {
                for x in 0..4 {
                    let input = Input {
                        h: [4., 1., 0.25, 0., 4., 0.5, slope, 0., 1.],
                        pixel: [x, y],
                        source: [0, 0],
                        near: 0.,
                        logical: [32, 32],
                    };
                    let actual = level_zero(&input, &mut work).unwrap();
                    assert!(matches!(actual, Stencil::Finite { .. }));
                }
            }
        }
        assert_eq!(work.pixels, 64);
        eprintln!(
            "AREA changing-projective64 work={work:?} elapsed={:?}",
            started.elapsed()
        );
    }

    #[test]
    fn domain_classification_never_replaces_singular_with_transparency() {
        let mut input = Input {
            h: [4., 0., 0., 0., 4., 0., 1., 0., -0.5],
            pixel: [0, 0],
            source: [0, 0],
            near: 1.,
            logical: [32, 32],
        };
        assert_eq!(
            level_zero(&input, &mut Work::default()),
            Some(Stencil::Unbounded)
        );
        input.pixel = [-2, 0];
        assert_eq!(
            level_zero(&input, &mut Work::default()),
            Some(Stencil::NoFront)
        );
        input.h[0] = 0.;
        input.h[2] = 0.;
        assert_eq!(level_zero(&input, &mut Work::default()), None);
    }

    #[test]
    fn finite_exterior_beyond_integer_indices_is_an_empty_stencil() {
        let input = Input {
            h: [1., 0., 1e30, 0., 1., 1e30, 0., 0., 1e-30],
            pixel: [0, 0],
            source: [0, 0],
            near: 0.,
            logical: [32, 32],
        };
        assert_eq!(
            level_zero(&input, &mut Work::default()),
            Some(Stencil::Finite {
                terms: Vec::new(),
                visible: 1.0
            })
        );
    }

    #[test]
    fn invalid_near_and_extreme_source_anchors_are_explicit() {
        let mut input = Input {
            h: [4., 0., 0., 0., 4., 0., 0., 0., 1.],
            pixel: [0, 0],
            source: [0, 0],
            near: 0.,
            logical: [32, 32],
        };
        for near in [f32::NAN, f32::INFINITY, -1.] {
            input.near = near;
            assert_eq!(level_zero(&input, &mut Work::default()), None);
        }
        input.near = 0.;
        input.source = [i64::MIN, i64::MIN];
        input.h[2] = 9_223_372_036_854_775_808.0;
        input.h[5] = 9_223_372_036_854_775_808.0;
        let Stencil::Finite { terms, visible } = level_zero(&input, &mut Work::default()).unwrap()
        else {
            panic!()
        };
        assert_eq!(visible, 1.0);
        assert_eq!(terms.len(), 16);
        assert!(terms.iter().all(|term| term.x >= 0
            && term.x < 4
            && term.y >= 0
            && term.y < 4
            && term.weight == 0.0625));
    }
}
