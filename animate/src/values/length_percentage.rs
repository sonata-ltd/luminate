//! `<length-percentage>`: an affine `calc(px + %)`, or an expression with
//! `min()`, `max()` and `clamp()`.
//!
//! Animation follows CSS Values 4 §10.14 (Combination of Math Functions):
//! two values mix as `calc((1 − p)·A + p·B)`. A comparison node is a constant of the
//! mix; only its weight moves. So an animated value is its pixels, its
//! fraction and one weight per node, each a leaf of its own.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use super::{Length, Offset};
use crate::structured::{Leaf, Leaves, Reader, Structure};
use crate::{Anim, Curve, Motion, MotionKey, Target};

/// Maximum nesting depth of a [`LengthPercentage`] comparison expression.
///
/// Deeper expressions collapse to an invalid `NaN` value
/// ([`LengthPercentage::is_finite`] is `false`), bounding evaluation depth.
pub const MAX_CALC_DEPTH: usize = 64;

/// Maximum size of a [`LengthPercentage`] comparison expression: its
/// comparison nodes plus their affine operands, counted as a tree (a
/// sub-expression used twice counts twice).
///
/// Larger expressions collapse to an invalid `NaN` value
/// ([`LengthPercentage::is_finite`] is `false`), bounding evaluation work
/// and the leaves an animation of it holds.
pub const MAX_CALC_NODES: usize = 1024;

/// NaN-propagating minimum (CSS Values 4: any `NaN` operand yields `NaN`).
#[inline]
pub(crate) fn min_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.min(b)
    }
}

/// NaN-propagating maximum (CSS Values 4: any `NaN` operand yields `NaN`).
#[inline]
pub(crate) fn max_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// CSS `<length-percentage>`: pixels and a percentage of a reference
/// length, possibly through `min()`, `max()` and `clamp()`.
///
/// The affine case — `calc(px + %)`, including a plain length or a plain
/// percentage — is an [`Offset`] held inline: no allocation, `Copy` to
/// extract ([`as_offset`](Self::as_offset)). Anything else is an immutable
/// shared expression.
///
/// [`resolve`](Self::resolve) takes the reference length a percentage is
/// of; the value itself never assumes one. Every value is a linear
/// combination: an affine part plus weighted `min`/`max`/`clamp` nodes.
/// Interpolating two values (CSS Values 4 mixes them) adds their
/// combinations with the blend's weights, merging nodes that are equal, so
/// retargeting between the same expressions never grows the value; and at
/// exactly `t = 0` and `t = 1` the ends are returned unchanged.
#[derive(Debug, Clone)]
pub struct LengthPercentage(Repr);

#[derive(Debug, Clone)]
enum Repr {
    Affine(Offset),
    Calc(Arc<Calc>),
}

/// `affine + Σ weight · node`, never without a term (that is `Affine`).
#[derive(Debug, Clone)]
struct Calc {
    affine: Offset,
    terms: Vec<(f32, Node)>,
    /// Deepest node nesting.
    depth: u16,
    /// Nodes plus affine operands, counted as a tree (saturating).
    units: u32,
    finite: bool,
    has_nan: bool,
    has_px: bool,
    has_pct: bool,
}

impl Calc {
    fn new(affine: Offset, terms: Vec<(f32, Node)>) -> Self {
        let mut calc = Self {
            affine,
            depth: 0,
            units: 0,
            finite: affine.is_finite(),
            has_nan: offset_has_nan(affine),
            has_px: affine.px != 0.0,
            has_pct: affine.fraction != 0.0,
            terms: Vec::new(),
        };
        for (weight, node) in &terms {
            calc.depth = calc.depth.max(node.depth());
            calc.units = calc.units.saturating_add(node.units());
            calc.finite &= weight.is_finite();
            calc.has_nan |= weight.is_nan();
            for child in node.children() {
                calc.finite &= child.is_finite();
                calc.has_nan |= child.has_nan();
                let (px, pct) = child.parts();
                calc.has_px |= px;
                calc.has_pct |= pct;
            }
        }
        calc.terms = terms;
        calc
    }
}

fn offset_has_nan(offset: Offset) -> bool {
    offset.px.is_nan() || offset.fraction.is_nan()
}

/// A comparison: a constant of the linear combination it is a term of.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Node {
    Min(Arc<[LengthPercentage]>),
    Max(Arc<[LengthPercentage]>),
    Clamp(Arc<[LengthPercentage; 3]>),
}

impl Node {
    fn resolve<const WIDE: bool>(&self, reference: f64) -> f64 {
        match self {
            Self::Min(items) => items
                .iter()
                .map(|item| item.evaluate::<WIDE>(reference))
                .reduce(min_nan)
                .unwrap_or(f64::NAN),
            Self::Max(items) => items
                .iter()
                .map(|item| item.evaluate::<WIDE>(reference))
                .reduce(max_nan)
                .unwrap_or(f64::NAN),
            // CSS: max(MIN, min(VAL, MAX)); MIN wins when they cross.
            Self::Clamp(items) => {
                let [low, value, high] = &**items;
                max_nan(
                    low.evaluate::<WIDE>(reference),
                    min_nan(
                        value.evaluate::<WIDE>(reference),
                        high.evaluate::<WIDE>(reference),
                    ),
                )
            }
        }
    }

    pub(crate) fn children(&self) -> &[LengthPercentage] {
        match self {
            Self::Min(items) | Self::Max(items) => items,
            Self::Clamp(items) => &**items,
        }
    }

    fn depth(&self) -> u16 {
        self.children()
            .iter()
            .map(LengthPercentage::depth)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    fn units(&self) -> u32 {
        self.children()
            .iter()
            .fold(1_u32, |sum, child| sum.saturating_add(child.units()))
    }

    fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Min(a), Self::Min(b)) | (Self::Max(a), Self::Max(b)) => {
                Arc::ptr_eq(a, b)
                    || (a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.exact_eq(y)))
            }
            (Self::Clamp(a), Self::Clamp(b)) => {
                Arc::ptr_eq(a, b) || a.iter().zip(b.iter()).all(|(x, y)| x.exact_eq(y))
            }
            _ => false,
        }
    }

    fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Min(items) => {
                0_u8.hash(state);
                items.len().hash(state);
                for item in items.iter() {
                    item.hash_exact(state);
                }
            }
            Self::Max(items) => {
                1_u8.hash(state);
                items.len().hash(state);
                for item in items.iter() {
                    item.hash_exact(state);
                }
            }
            Self::Clamp(items) => {
                2_u8.hash(state);
                for item in items.iter() {
                    item.hash_exact(state);
                }
            }
        }
    }
}

impl PartialEq for LengthPercentage {
    /// Structural equality; a value holding `NaN` equals nothing.
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Repr::Affine(a), Repr::Affine(b)) => a == b,
            (Repr::Calc(a), Repr::Calc(b)) => {
                !a.has_nan
                    && !b.has_nan
                    && (Arc::ptr_eq(a, b) || (a.affine == b.affine && a.terms == b.terms))
            }
            _ => false,
        }
    }
}

/// The operands of a `min()`/`max()` with duplicates removed (first
/// occurrence kept). `None` for an empty list, a `NaN` operand, or more
/// expression operands than [`MAX_CALC_NODES`] (too large to be valid).
fn dedup_operands(
    items: impl IntoIterator<Item = LengthPercentage>,
) -> Option<Vec<LengthPercentage>> {
    let mut out: Vec<LengthPercentage> = Vec::new();
    let mut affine = std::collections::HashSet::new();
    let mut expressions = 0_usize;
    for item in items {
        if item.has_nan() {
            return None;
        }
        let new = if let Some(offset) = item.as_offset() {
            // `+0` and `-0` are one operand.
            affine.insert((
                (offset.px + 0.0).to_bits(),
                (offset.fraction + 0.0).to_bits(),
            ))
        } else {
            expressions += 1;
            if expressions > MAX_CALC_NODES {
                return None;
            }
            !out.contains(&item)
        };
        if new {
            out.push(item);
        }
    }
    (!out.is_empty()).then_some(out)
}

impl LengthPercentage {
    /// Zero.
    pub const ZERO: Self = Self(Repr::Affine(Offset::ZERO));

    /// Invalid expression result: resolves to `NaN` and is non-finite.
    const NAN: Self = Self(Repr::Affine(Offset::new(f32::NAN, 0.0)));

    /// `px` logical pixels.
    #[must_use]
    pub const fn px(px: f32) -> Self {
        Self(Repr::Affine(Offset::with_px(px)))
    }

    /// `fraction` of the reference length: `0.5` is `50%`.
    #[must_use]
    pub const fn fraction(fraction: f32) -> Self {
        Self(Repr::Affine(Offset::with_fraction(fraction)))
    }

    /// `calc(px + fraction·100%)`.
    #[must_use]
    pub const fn affine(offset: Offset) -> Self {
        Self(Repr::Affine(offset))
    }

    /// CSS `min(…)`; an empty list or an expression exceeding
    /// [`MAX_CALC_DEPTH`] or [`MAX_CALC_NODES`] is invalid and resolves to
    /// `NaN` ([`is_finite`](Self::is_finite) is then `false`).
    #[must_use]
    pub fn min(items: impl IntoIterator<Item = Self>) -> Self {
        dedup_operands(items).map_or(Self::NAN, |items| Self::node(Node::Min(items.into())))
    }

    /// CSS `max(…)`; an empty list or an expression exceeding
    /// [`MAX_CALC_DEPTH`] or [`MAX_CALC_NODES`] is invalid, as for
    /// [`min`](Self::min).
    #[must_use]
    pub fn max(items: impl IntoIterator<Item = Self>) -> Self {
        dedup_operands(items).map_or(Self::NAN, |items| Self::node(Node::Max(items.into())))
    }

    /// CSS `clamp(low, value, high)`.
    #[must_use]
    pub fn clamp(low: Self, value: Self, high: Self) -> Self {
        if low.has_nan() || value.has_nan() || high.has_nan() {
            return Self::NAN;
        }
        if low == value && value == high {
            return low;
        }
        Self::node(Node::Clamp(Arc::new([low, value, high])))
    }

    fn node(node: Node) -> Self {
        let children = node.children();
        // Single-argument `min(x)` / `max(x)` is `x`.
        if matches!(node, Node::Min(_) | Node::Max(_)) && children.len() == 1 {
            return children[0].clone();
        }
        // Comparisons of affine operands with one finite percentage fold:
        // `min(a + f·R, b + f·R) == min(a, b) + f·R`.
        let offsets: Option<Vec<Offset>> = children.iter().map(Self::as_offset).collect();
        if let Some(offsets) = offsets
            && offsets[0].fraction.is_finite()
            && offsets.iter().all(|o| o.fraction == offsets[0].fraction)
        {
            let px = offsets.iter().map(|o| f64::from(o.px));
            let px = match &node {
                Node::Min(_) => px.reduce(min_nan),
                Node::Max(_) => px.reduce(max_nan),
                Node::Clamp(_) => {
                    let [low, value, high] =
                        [offsets[0].px, offsets[1].px, offsets[2].px].map(f64::from);
                    Some(max_nan(low, min_nan(value, high)))
                }
            };
            // `+ 0.0`: no negative zero fraction.
            let fraction = offsets[0].fraction + 0.0;
            return Self::affine(Offset::new(px.unwrap_or(f64::NAN) as f32, fraction));
        }
        Self::from_parts(Offset::ZERO, vec![(1.0, node)])
    }

    /// `affine + Σ weight · node`, collapsed to `NaN` past the limits.
    pub(crate) fn from_parts(affine: Offset, terms: Vec<(f32, Node)>) -> Self {
        if terms.is_empty() {
            return Self::affine(affine);
        }
        let calc = Calc::new(affine, terms);
        if usize::from(calc.depth) > MAX_CALC_DEPTH
            || usize::try_from(calc.units).unwrap_or(usize::MAX) > MAX_CALC_NODES
        {
            return Self::NAN;
        }
        Self(Repr::Calc(Arc::new(calc)))
    }

    pub(crate) fn has_nan(&self) -> bool {
        match &self.0 {
            Repr::Affine(offset) => offset_has_nan(*offset),
            Repr::Calc(calc) => calc.has_nan,
        }
    }

    /// The value in logical pixels, its percentages of `reference`.
    #[must_use]
    pub fn resolve(&self, reference: f32) -> f32 {
        self.evaluate::<false>(f64::from(reference)) as f32
    }

    /// The value in `f64` throughout: what a gradient measures its line
    /// and stop positions with.
    pub(crate) fn resolve_wide(&self, reference: f64) -> f64 {
        self.evaluate::<true>(reference)
    }

    fn evaluate<const WIDE: bool>(&self, reference: f64) -> f64 {
        let affine = |offset: Offset| {
            if WIDE {
                f64::from(offset.fraction).mul_add(reference, f64::from(offset.px))
            } else {
                f64::from(offset.resolve(reference as f32))
            }
        };
        match &self.0 {
            Repr::Affine(offset) => affine(*offset),
            Repr::Calc(calc) => {
                calc.terms
                    .iter()
                    .fold(affine(calc.affine), |sum, (weight, node)| {
                        let value = node.resolve::<WIDE>(reference);
                        if WIDE {
                            f64::from(*weight).mul_add(value, sum)
                        } else {
                            f64::from(sum as f32 + *weight * value as f32)
                        }
                    })
            }
        }
    }

    /// The affine value, when it is one (no `min`, `max` or `clamp`).
    #[must_use]
    pub fn as_offset(&self) -> Option<Offset> {
        match &self.0 {
            Repr::Affine(offset) => Some(*offset),
            Repr::Calc(_) => None,
        }
    }

    /// Nesting depth of comparison nodes (`0` for an affine value).
    pub(crate) fn depth(&self) -> u16 {
        match &self.0 {
            Repr::Affine(_) => 0,
            Repr::Calc(calc) => calc.depth,
        }
    }

    /// Tree size: nodes plus affine operands (`1` for an affine value).
    fn units(&self) -> u32 {
        match &self.0 {
            Repr::Affine(_) => 1,
            Repr::Calc(calc) => calc.units,
        }
    }

    /// Whether every number in it is finite and every `min`/`max` has an
    /// argument.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        match &self.0 {
            Repr::Affine(offset) => offset.is_finite(),
            Repr::Calc(calc) => calc.finite,
        }
    }

    /// Whether any part of it is a percentage (with a non-zero share).
    #[must_use]
    pub fn has_percentage(&self) -> bool {
        self.parts().1
    }

    /// Whether any part of it is an absolute length (non-zero pixels).
    #[must_use]
    pub fn has_length(&self) -> bool {
        self.parts().0
    }

    /// `(has a length, has a percentage)`.
    pub(crate) fn parts(&self) -> (bool, bool) {
        match &self.0 {
            Repr::Affine(offset) => (offset.px != 0.0, offset.fraction != 0.0),
            Repr::Calc(calc) => (calc.has_px, calc.has_pct),
        }
    }

    /// How many comparison nodes it holds, nested ones included: how much
    /// work a [`resolve`](Self::resolve) does. `0` for an affine value.
    #[must_use]
    pub fn node_count(&self) -> usize {
        match &self.0 {
            Repr::Affine(_) => 0,
            Repr::Calc(calc) => calc
                .terms
                .iter()
                .map(|(_, node)| 1 + node.children().iter().map(Self::node_count).sum::<usize>())
                .sum(),
        }
    }

    /// `self · factor`.
    #[must_use]
    pub fn scaled(&self, factor: f32) -> Self {
        self.combine(factor, &Self::ZERO, 0.0)
    }

    /// `self + turns·period`, in one rounding: a value copied `turns`
    /// periods on. Not finite ([`is_finite`](Self::is_finite)) only when
    /// the sum itself is past `f32`, not merely `turns·period`.
    #[must_use]
    pub(crate) fn shifted(&self, period: &Self, turns: f32) -> Self {
        self.combine(1.0, period, turns)
    }

    /// `a·self + b·other`, canonical: equal nodes merged, zero weights
    /// dropped, and no expression left when none remains. Each number is
    /// formed in `f64` and rounded once, so it is past `f32` only when the
    /// combination is, never through an intermediate product: how a copy
    /// ([`shifted`](Self::shifted)) past `f32` is found not representable.
    fn combine(&self, a: f32, other: &Self, b: f32) -> Self {
        self.combine_rounded(a, other, b, round)
    }

    /// [`combine`](Self::combine), each number rounded to `f32` by
    /// `round`.
    fn combine_rounded(&self, a: f32, other: &Self, b: f32, round: fn(f64) -> f32) -> Self {
        self.combine_rounded_f64(f64::from(a), other, f64::from(b), round)
    }

    /// `a·self + b·other` with `f64` coefficients (avoiding precision loss on
    /// large accumulation counts), each number rounded to `f32` by `round`.
    fn combine_rounded_f64(&self, a: f64, other: &Self, b: f64, round: fn(f64) -> f32) -> Self {
        let (affine_a, terms_a) = self.split();
        let (affine_b, terms_b) = other.split();
        let wide = |x: f32, y: f32| f64::from(x) * a + f64::from(y) * b;
        let affine = Offset::new(
            round(wide(affine_a.px, affine_b.px)),
            round(wide(affine_a.fraction, affine_b.fraction)),
        );
        if terms_a.is_empty() && terms_b.is_empty() {
            return Self::affine(affine);
        }
        let mut terms: Vec<(f64, &Node)> = Vec::with_capacity(terms_a.len() + terms_b.len());
        let scaled = terms_a
            .iter()
            .map(|(w, node)| (f64::from(*w) * a, node))
            .chain(terms_b.iter().map(|(w, node)| (f64::from(*w) * b, node)));
        for (weight, node) in scaled {
            match terms.iter_mut().find(|(_, n)| *n == node) {
                Some(existing) => existing.0 += weight,
                None => terms.push((weight, node)),
            }
        }
        let terms = terms
            .into_iter()
            .map(|(weight, node)| (round(weight), node.clone()))
            .filter(|(weight, _)| *weight != 0.0)
            .collect();
        Self::from_parts(affine, terms)
    }

    /// The affine part and the weighted nodes.
    pub(crate) fn split(&self) -> (Offset, &[(f32, Node)]) {
        match &self.0 {
            Repr::Affine(offset) => (*offset, &[]),
            Repr::Calc(calc) => (calc.affine, &calc.terms),
        }
    }

    /// Whether two length-percentages are structurally and bitwise identical
    /// (an equivalence relation suitable for cache keys; `0.0` and `-0.0`
    /// differ).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Repr::Affine(a), Repr::Affine(b)) => a.exact_eq(b),
            (Repr::Calc(a), Repr::Calc(b)) => {
                Arc::ptr_eq(a, b)
                    || (a.affine.exact_eq(&b.affine)
                        && a.terms.len() == b.terms.len()
                        && a.terms.iter().zip(&b.terms).all(|((wa, na), (wb, nb))| {
                            wa.to_bits() == wb.to_bits() && na.exact_eq(nb)
                        }))
            }
            _ => false,
        }
    }

    /// Feeds this value's structure and bits to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match &self.0 {
            Repr::Affine(offset) => {
                0_u8.hash(state);
                offset.hash_exact(state);
            }
            Repr::Calc(calc) => {
                1_u8.hash(state);
                calc.affine.hash_exact(state);
                calc.terms.len().hash(state);
                for (weight, node) in &calc.terms {
                    weight.to_bits().hash(state);
                    node.hash_exact(state);
                }
            }
        }
    }
}

/// `x` rounded to `f32`: past `f32` it is infinite.
const fn round(x: f64) -> f32 {
    x as f32
}

impl Default for LengthPercentage {
    fn default() -> Self {
        Self::ZERO
    }
}

impl From<Offset> for LengthPercentage {
    fn from(offset: Offset) -> Self {
        Self::affine(offset)
    }
}

impl From<Length> for LengthPercentage {
    fn from(length: Length) -> Self {
        Self::px(length.to_px())
    }
}

impl From<f32> for LengthPercentage {
    /// Logical pixels.
    fn from(px: f32) -> Self {
        Self::px(px)
    }
}

impl From<LengthPercentage> for Anim<LengthPercentage> {
    /// A length-percentage that never moves.
    fn from(value: LengthPercentage) -> Self {
        Self::constant(value)
    }
}

impl std::ops::Add for LengthPercentage {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        self.combine(1.0, &other, 1.0)
    }
}

impl std::ops::Sub for LengthPercentage {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self.combine(1.0, &other, -1.0)
    }
}

impl crate::Interpolate for LengthPercentage {
    /// CSS Values 4 mixing: `(1 − t)·self + t·to`, kept as an expression.
    fn interpolate(&self, to: &Self, t: f32, _: &crate::InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        if let (Some(a), Some(b)) = (self.as_offset(), to.as_offset()) {
            // In `f64`, rounded once: finite however far apart the ends.
            return Self::affine(a.lerp(b, t));
        }
        // Saturated: a `t` outside `[0, 1]` that extrapolates a number
        // past `f32` stops at its edge, as `Offset::lerp` does.
        self.combine_rounded(1.0 - t, to, t, crate::spring::saturate)
    }
}

impl crate::Compose for LengthPercentage {
    fn add(&self, underlying: &Self, _cx: &crate::InterpolateContext) -> Self {
        let result = self.combine_rounded_f64(1.0, underlying, 1.0, crate::spring::saturate);
        if result.has_nan() && !self.has_nan() && !underlying.has_nan() {
            self.clone()
        } else {
            result
        }
    }

    fn accumulate(&self, underlying: &Self, count: u32, _cx: &crate::InterpolateContext) -> Self {
        if count == 0 {
            return self.clone();
        }
        let result =
            self.combine_rounded_f64(1.0, underlying, f64::from(count), crate::spring::saturate);
        if result.has_nan() && !self.has_nan() && !underlying.has_nan() {
            self.clone()
        } else {
            result
        }
    }
}

/// A [`LengthPercentage`] animated the CSS Values 4 way: the affine
/// part's pixels and fraction, and one weight per comparison node, each a
/// leaf. The nodes are constants. Retargeting from `A` to `B` sends each
/// weight to its weight in `B` (0 for a node `B` lacks); a node only `B`
/// has enters at weight 0. Under an ease that is exactly
/// `calc((1 − p)·A + p·B)`; under a spring every weight keeps its velocity.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct State {
    pub(crate) px: Leaf,
    pub(crate) fraction: Leaf,
    terms: Vec<(Leaf, Node)>,
}

impl State {
    /// Every leaf it holds.
    pub(crate) fn collect(&self, out: &mut Vec<Leaf>) {
        out.push(self.px);
        out.push(self.fraction);
        out.extend(self.terms.iter().map(|(weight, _)| *weight));
    }

    /// Releases every leaf.
    pub(crate) fn release(self, leaves: &mut Leaves<'_>) {
        leaves.release(self.px);
        leaves.release(self.fraction);
        for (weight, _) in self.terms {
            leaves.release(weight);
        }
    }

    /// How many comparison nodes it holds.
    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.terms.len()
    }
}

/// A leaving node's weight (and its rate, per second) this small changes
/// the value by less than an `f32` rounding of the node's own value
/// (2⁻²⁴ is half of `f32::EPSILON`).
const NEGLIGIBLE: f32 = 1.0 / 16_777_216.0;

impl Structure for LengthPercentage {
    type State = State;
    type Output = Self;

    fn rest(&self, leaves: &mut Leaves<'_>) -> State {
        let (affine, terms) = self.split();
        State {
            px: leaves.rest(affine.px),
            fraction: leaves.rest(affine.fraction),
            terms: terms
                .iter()
                .map(|(weight, node)| (leaves.rest(*weight), node.clone()))
                .collect(),
        }
    }

    fn rest_from_output(&self, output: &Self, leaves: &mut Leaves<'_>) -> State {
        output.rest(leaves)
    }

    fn retarget(&self, state: &mut State, leaves: &mut Leaves<'_>) {
        let (affine, terms) = self.split();
        let mut entering: Vec<_> = terms.iter().map(Some).collect();
        let mut term_targets: Vec<f32> = Vec::with_capacity(state.terms.len() + terms.len());
        for (_, node) in &state.terms {
            let to = entering
                .iter_mut()
                .find(|term| term.is_some_and(|(_, n)| n == node))
                .and_then(Option::take)
                .map_or(0.0, |(w, _)| *w);
            term_targets.push(to);
        }
        for (weight, node) in entering.into_iter().flatten() {
            let leaf = leaves.rest(0.0);
            state.terms.push((leaf, node.clone()));
            term_targets.push(*weight);
        }

        // Enforce `MAX_CALC_NODES`: per-frame retargeting under slow-start
        // curves (`ease-in`, `ease-in-out`, slow linear, delayed curves) can
        // accumulate leaving terms faster than `prune` retires them, which
        // would push `from_parts` past `MAX_CALC_NODES` and collapse reads to
        // `LengthPercentage::NAN`. Evict the smallest-magnitude leaving term
        // first and fold its `(value, velocity)` into a neighbouring leaving
        // term (or a remaining target term when no leaving term remains)
        // before retargeting, keeping Σ weights continuous and leaves bounded.
        let mut total_units: usize = state
            .terms
            .iter()
            .map(|(_, node)| usize::try_from(node.units()).unwrap_or(usize::MAX))
            .fold(0_usize, usize::saturating_add);

        while total_units > MAX_CALC_NODES {
            let Some((victim_idx, _)) = state
                .terms
                .iter()
                .enumerate()
                .filter(|&(i, _)| term_targets[i] == 0.0)
                .min_by(|&(i, &(li, _)), &(j, &(lj, _))| {
                    let score = |leaf| {
                        f64::from(leaves.value(leaf)).abs() + f64::from(leaves.velocity(leaf)).abs()
                    };
                    score(li).total_cmp(&score(lj)).then_with(|| i.cmp(&j))
                })
            else {
                break;
            };

            let (victim_leaf, victim_node) = state.terms.remove(victim_idx);
            let _ = term_targets.remove(victim_idx);
            let victim_units = usize::try_from(victim_node.units()).unwrap_or(usize::MAX);
            total_units = total_units.saturating_sub(victim_units);

            let victim_val = leaves.value(victim_leaf);
            let victim_vel = leaves.velocity(victim_leaf);
            leaves.release(victim_leaf);

            if victim_val != 0.0 || victim_vel != 0.0 {
                let recipient = state
                    .terms
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| term_targets[i] == 0.0)
                    .min_by_key(|&(i, _)| i.abs_diff(victim_idx))
                    .or_else(|| {
                        state.terms.iter().enumerate().max_by(|&(i, _), &(j, _)| {
                            term_targets[i]
                                .abs()
                                .total_cmp(&term_targets[j].abs())
                                .then_with(|| i.cmp(&j))
                        })
                    })
                    .map(|(_, &(leaf, _))| leaf);

                if let Some(leaf) = recipient {
                    let pos = crate::spring::saturate(
                        f64::from(leaves.value(leaf)) + f64::from(victim_val),
                    );
                    let vel = crate::spring::saturate(
                        f64::from(leaves.velocity(leaf)) + f64::from(victim_vel),
                    );
                    leaves.reseat(leaf, pos, vel, pos);
                }
            }
        }

        let mut targets = Vec::with_capacity(2 + state.terms.len());
        targets.push((state.px, affine.px));
        targets.push((state.fraction, affine.fraction));
        for (&(leaf, _), &to) in state.terms.iter().zip(&term_targets) {
            targets.push((leaf, to));
        }

        // One run for every part: an ease then shows exactly
        // `(1 − p)·from + p·to`, its weights summing as the ends' do.
        leaves.retarget_together(&targets);
    }

    /// A node whose weight rests at exactly 0 contributes exactly nothing,
    /// and goes. So does one leaving whose weight is below [`NEGLIGIBLE`]
    /// and all but still: an ease retargeted every frame restarts from what
    /// is shown, so a leaving weight only decays towards 0 and, kept, a new
    /// shape every frame would grow the value without bound.
    fn prune(state: &mut State, leaves: &mut Leaves<'_>) {
        state.terms.retain(|(weight, _)| {
            let negligible = leaves.target(*weight) == 0.0
                && leaves.ends_at_declaration(*weight)
                && leaves.value(*weight).abs() <= NEGLIGIBLE
                && leaves.velocity(*weight).abs() <= NEGLIGIBLE;
            let gone = negligible || leaves.rests_at(*weight, 0.0);
            if gone {
                leaves.release(*weight);
            }
            !gone
        });
    }

    fn read(state: &State, reader: &dyn Reader) -> Self {
        let affine = Offset::new(reader.at(state.px), reader.at(state.fraction));
        // Drop exact zero weights so target reads and unstarted entering terms
        // never count inactive terms against `MAX_CALC_NODES`.
        Self::from_parts(
            affine,
            state
                .terms
                .iter()
                .filter_map(|(weight, node)| {
                    let value = reader.at(*weight);
                    (value != 0.0).then(|| (value, node.clone()))
                })
                .collect(),
        )
    }
}

impl Target for LengthPercentage {
    type Output = Self;
    type Options = ();

    fn animate(self, motion: &Motion, key: MotionKey, curve: &Curve, (): ()) -> Anim<Self> {
        motion.structured(key, curve, self).0
    }
}

impl crate::Playable for LengthPercentage {
    type Output = Self;

    fn play(motion: &Motion, key: MotionKey, curve: &Curve, from: Self, to: Self) -> Anim<Self> {
        motion.play_structured(key, curve, |_| (from, to))
    }

    fn enter(motion: &Motion, key: MotionKey, curve: &Curve, from: Self, to: Self) -> Anim<Self> {
        motion.enter_structured(key, curve, &from, |_| to)
    }

    fn retire(motion: &Motion, key: MotionKey, curve: &Curve, to: Self) -> Anim<Self> {
        motion.retire_structured(key, curve, |_| to)
    }

    fn get(motion: &Motion, key: MotionKey) -> Option<Anim<Self>> {
        motion.get_structured::<Self>(key)
    }
}

/// A length's value with its motion: what [`LengthPercentage`]'s linear
/// combination does to values, done to `(value, velocity)` pairs, so a
/// state made at rest from a combined value can be given the combined
/// motion (a stop copied a period on moves as its source plus the period).
#[derive(Debug, Clone)]
pub(crate) struct Moving {
    px: (f32, f32),
    fraction: (f32, f32),
    terms: Vec<(Node, (f32, f32))>,
}

impl Moving {
    /// `state`'s value and velocity now.
    pub(crate) fn of(state: &State, leaves: &Leaves<'_>) -> Self {
        let pair = |leaf| (leaves.value(leaf), leaves.velocity(leaf));
        Self {
            px: pair(state.px),
            fraction: pair(state.fraction),
            terms: state
                .terms
                .iter()
                .map(|(weight, node)| (node.clone(), pair(*weight)))
                .collect(),
        }
    }

    /// `a·self + b·other`, as [`LengthPercentage::combine`] forms values
    /// (in `f64`, rounded once; equal nodes merged).
    pub(crate) fn combine(&self, a: f32, other: &Self, b: f32) -> Self {
        let wide = |x: f32, y: f32| f64::from(x) * f64::from(a) + f64::from(y) * f64::from(b);
        let pair = |x: (f32, f32), y: (f32, f32)| (round(wide(x.0, y.0)), round(wide(x.1, y.1)));
        let mut terms: Vec<(Node, [f64; 2])> = Vec::new();
        let scaled = self
            .terms
            .iter()
            .map(|(node, w)| (node, a, w))
            .chain(other.terms.iter().map(|(node, w)| (node, b, w)));
        for (node, k, (value, velocity)) in scaled {
            let k = f64::from(k);
            let add = [f64::from(*value) * k, f64::from(*velocity) * k];
            match terms.iter_mut().find(|(n, _)| n == node) {
                Some((_, sum)) => {
                    sum[0] += add[0];
                    sum[1] += add[1];
                }
                None => terms.push((node.clone(), add)),
            }
        }
        Self {
            px: pair(self.px, other.px),
            fraction: pair(self.fraction, other.fraction),
            terms: terms
                .into_iter()
                .map(|(node, [value, velocity])| (node, (round(value), round(velocity))))
                .collect(),
        }
    }

    /// Gives `state` (made at rest from this value) this motion: positions
    /// kept, velocities this one's. `false`, nothing reseated, when a
    /// velocity is past `f32` (or not a number).
    #[must_use]
    pub(crate) fn apply(&self, state: &State, leaves: &mut Leaves<'_>) -> bool {
        let velocity = |node: &Node| {
            self.terms
                .iter()
                .find(|(n, _)| n == node)
                .map_or(0.0, |(_, (_, velocity))| *velocity)
        };
        let plan: Vec<(Leaf, f32)> = [(state.px, self.px.1), (state.fraction, self.fraction.1)]
            .into_iter()
            .chain(
                state
                    .terms
                    .iter()
                    .map(|(weight, node)| (*weight, velocity(node))),
            )
            .collect();
        if !plan.iter().all(|(_, velocity)| velocity.is_finite()) {
            return false;
        }
        for (leaf, velocity) in plan {
            let position = leaves.value(leaf);
            leaves.reseat(leaf, position, velocity, position);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Interpolate as _;

    fn lp(px: f32, fraction: f32) -> LengthPercentage {
        Offset::new(px, fraction).into()
    }

    #[test]
    fn affine_values_resolve_against_the_reference_they_are_given() {
        assert_eq!(lp(10.0, 0.5).resolve(200.0), 110.0);
        assert_eq!(lp(10.0, 0.5).resolve(20.0), 20.0);
        assert_eq!(LengthPercentage::from(Length::px(7.0)).resolve(1e6), 7.0);
        assert_eq!(lp(10.0, 0.5).as_offset(), Some(Offset::new(10.0, 0.5)));
    }

    #[test]
    fn min_max_and_clamp_follow_css() {
        let m = LengthPercentage::min([lp(100.0, 0.0), lp(0.0, 0.5)]);
        assert_eq!(m.resolve(100.0), 50.0);
        assert_eq!(m.resolve(400.0), 100.0);
        let m = LengthPercentage::max([lp(100.0, 0.0), lp(0.0, 0.5)]);
        assert_eq!(m.resolve(100.0), 100.0);
        assert_eq!(m.resolve(400.0), 200.0);
        // clamp(MIN, VAL, MAX): MIN wins when MIN > MAX.
        let c = LengthPercentage::clamp(lp(10.0, 0.0), lp(0.0, 1.0), lp(5.0, 0.0));
        assert_eq!(c.resolve(100.0), 10.0);
        let c = LengthPercentage::clamp(lp(10.0, 0.0), lp(0.0, 1.0), lp(50.0, 0.0));
        assert_eq!(c.resolve(30.0), 30.0);
        assert_eq!(c.resolve(3.0), 10.0);
        assert_eq!(c.resolve(300.0), 50.0);
        assert!(m.as_offset().is_none());
        assert!(!LengthPercentage::min([]).is_finite());
    }

    #[test]
    fn nan_propagates_through_min_max_and_clamp() {
        let nan = LengthPercentage::px(f32::NAN);
        let nan_pct = LengthPercentage::fraction(f32::NAN);
        let calc_nan = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]) + nan.clone();
        let cases = [
            LengthPercentage::min([]),
            LengthPercentage::max([]),
            LengthPercentage::min([nan.clone()]),
            LengthPercentage::max([nan.clone()]),
            LengthPercentage::min([lp(10.0, 0.0), nan.clone()]),
            LengthPercentage::min([nan.clone(), lp(10.0, 0.0)]),
            LengthPercentage::min([lp(0.0, 0.5), nan.clone()]),
            LengthPercentage::max([lp(10.0, 0.0), nan.clone()]),
            LengthPercentage::max([lp(0.0, 0.5), nan.clone()]),
            LengthPercentage::min([lp(10.0, 0.0), LengthPercentage::min([])]),
            LengthPercentage::max([calc_nan.clone(), calc_nan]),
            LengthPercentage::clamp(nan.clone(), lp(15.0, 0.0), lp(20.0, 0.0)),
            LengthPercentage::clamp(lp(10.0, 0.0), nan.clone(), lp(20.0, 0.0)),
            LengthPercentage::clamp(lp(10.0, 0.0), lp(15.0, 0.0), nan),
            LengthPercentage::clamp(nan_pct, lp(0.0, 0.5), lp(20.0, 0.0)),
        ];
        for (index, value) in cases.iter().enumerate() {
            assert!(!value.is_finite(), "case {index} must be non-finite");
            assert!(value.resolve(100.0).is_nan(), "case {index}: resolve");
            assert!(value.resolve_wide(100.0).is_nan(), "case {index}: wide");
        }
        // Raw nodes, bypassing the constructors.
        let raw = Node::Min(Arc::from([lp(0.0, 0.5), lp(f32::NAN, 0.0)]));
        assert!(raw.resolve::<false>(100.0).is_nan());
        assert!(Node::Max(Arc::from([])).resolve::<true>(100.0).is_nan());
    }

    #[test]
    fn constant_folding_collapses_same_fraction_comparisons() {
        let m = LengthPercentage::min([lp(10.0, 0.0), lp(20.0, 0.0)]);
        assert_eq!(m, LengthPercentage::px(10.0));
        assert_eq!(m.node_count(), 0);
        let m = LengthPercentage::max([lp(10.0, 0.0), lp(20.0, 0.0)]);
        assert_eq!(m, LengthPercentage::px(20.0));
        let c = LengthPercentage::clamp(lp(5.0, 0.0), lp(10.0, 0.0), lp(20.0, 0.0));
        assert_eq!(c, LengthPercentage::px(10.0));
        // MIN wins when low > high.
        let c = LengthPercentage::clamp(lp(25.0, 0.0), lp(10.0, 0.0), lp(20.0, 0.0));
        assert_eq!(c, LengthPercentage::px(25.0));
        // An identical non-zero fraction folds too.
        let m = LengthPercentage::min([lp(10.0, 0.5), lp(20.0, 0.5)]);
        assert_eq!(m.as_offset(), Some(Offset::new(10.0, 0.5)));
        let c = LengthPercentage::clamp(lp(5.0, 0.5), lp(30.0, 0.5), lp(20.0, 0.5));
        assert_eq!(c, lp(20.0, 0.5));
        // Distinct fractions cannot fold.
        let mixed = LengthPercentage::min([lp(10.0, 0.0), lp(20.0, 0.5)]);
        assert!(mixed.as_offset().is_none());
        assert_eq!(mixed.node_count(), 1);
        // Duplicates go; `+0` and `-0` are one operand.
        let dup = LengthPercentage::min([lp(0.0, 0.5), lp(-0.0, 0.5), lp(3.0, 0.0), lp(3.0, 0.0)]);
        assert_eq!(dup, LengthPercentage::min([lp(0.0, 0.5), lp(3.0, 0.0)]));
    }

    #[test]
    fn expressions_past_the_limits_are_invalid() {
        // Right at MAX_CALC_DEPTH: finite and exact.
        let mut at_limit = lp(100.0, 0.0);
        for i in 1..=MAX_CALC_DEPTH {
            at_limit = LengthPercentage::min([at_limit, lp(0.0, 1.0 + i as f32 * 0.01)]);
        }
        assert_eq!(usize::from(at_limit.depth()), MAX_CALC_DEPTH);
        assert!(at_limit.is_finite());
        assert_eq!(at_limit.resolve(50.0), 50.5);
        // Deeper: NaN, and it stays bounded however long the chain.
        let mut deep = lp(100.0, 0.0);
        for i in 0..10_000 {
            deep = LengthPercentage::min([deep, lp(0.0, 0.01 * ((i % 99) + 1) as f32)]);
        }
        assert!(usize::from(deep.depth()) <= MAX_CALC_DEPTH);
        assert!(deep.resolve(100.0).is_nan());
        // Wider than MAX_CALC_NODES: NaN.
        let wide = LengthPercentage::min(
            (0..=MAX_CALC_NODES).map(|i| lp(i as f32, 0.001 * (i + 1) as f32)),
        );
        assert!(!wide.is_finite());
        // A tree counts a shared sub-expression each time it is used.
        let tree = |depth: u32| {
            let mut level: Vec<_> = (0..1_usize << depth)
                .map(|seed| {
                    LengthPercentage::min([
                        lp(seed as f32, 0.0),
                        lp(0.0, 0.01 * ((seed % 97) + 1) as f32),
                    ])
                })
                .collect();
            while level.len() > 1 {
                level = level
                    .chunks(2)
                    .map(|pair| LengthPercentage::max(pair.to_vec()))
                    .collect();
            }
            level.pop().expect("one root")
        };
        assert!(tree(7).is_finite());
        assert!(tree(10).resolve(100.0).is_nan());
    }

    #[test]
    fn anim_conversion_and_default_work_for_length_percentage() {
        let constant = Anim::<LengthPercentage>::from(LengthPercentage::px(10.0));
        assert_eq!(constant.get(), LengthPercentage::px(10.0));
        assert!(!constant.is_live());
        assert_eq!(
            Anim::<LengthPercentage>::default().get(),
            LengthPercentage::ZERO
        );
    }

    /// A blend with `t` outside `[0, 1]` whose numbers are past `f32`
    /// saturates them at `±f32::MAX`; within `f32` it is the `f64` mix,
    /// rounded once. A copy a period on (`shifted`) still overflows: past
    /// `f32` is how it is found not representable.
    #[test]
    fn an_overshooting_expression_blend_saturates() {
        let max = f32::MAX;
        let a = LengthPercentage::min([lp(100.0, 0.0), lp(0.0, 0.5)]) + lp(-max, -max);
        let b = lp(max, max);
        for t in [1.5_f32, -0.5, 3.0, 0.5, 0.25] {
            let blend = a.interpolate(&b, t, &crate::InterpolateContext::DEFAULT);
            assert!(blend.is_finite(), "at {t}: {blend:?}");
            let (affine, terms) = blend.split();
            let wide = |x: f32, y: f32| {
                let w = f64::from(x) * f64::from(1.0 - t) + f64::from(y) * f64::from(t);
                w.clamp(-f64::from(max), f64::from(max)) as f32
            };
            assert_eq!(affine.px, wide(-max, max), "px at {t}");
            assert_eq!(affine.fraction, wide(-max, max), "fraction at {t}");
            assert!(terms.iter().all(|(w, _)| w.is_finite()), "at {t}");
        }
        assert!(!lp(max, 0.0).shifted(&lp(max, 0.0), 1.0).is_finite());
    }

    #[test]
    fn affine_blends_stay_affine() {
        let blend =
            lp(0.0, 0.0).interpolate(&lp(10.0, 1.0), 0.25, &crate::InterpolateContext::DEFAULT);
        assert_eq!(blend.as_offset(), Some(Offset::new(2.5, 0.25)));
    }

    /// CSS Values 4 §10.14: a blend is `calc((1 − t)·A + t·B)`, resolved
    /// at whatever reference is current (a resize mid-blend re-evaluates
    /// both ends' `min()`).
    #[test]
    fn a_blend_is_the_mix_of_its_ends_at_the_current_reference() {
        let a = LengthPercentage::min([lp(100.0, 0.0), lp(0.0, 0.5)]);
        let b = lp(0.0, 1.0);
        let mid = a.interpolate(&b, 0.5, &crate::InterpolateContext::DEFAULT);
        for reference in [50.0, 100.0, 400.0, 1000.0] {
            let expected = 0.5 * a.resolve(reference) + 0.5 * b.resolve(reference);
            // 1e-4: f32 evaluation of an exact half-and-half mix.
            assert!(
                (mid.resolve(reference) - expected).abs() < 1e-4,
                "{reference}"
            );
        }
        assert_eq!(
            a.interpolate(&b, 0.0, &crate::InterpolateContext::DEFAULT),
            a
        );
        assert_eq!(
            a.interpolate(&b, 1.0, &crate::InterpolateContext::DEFAULT),
            b
        );
    }

    /// Retargeting back and forth between the same expressions, as a
    /// transition interrupted every frame does, never grows the value.
    #[test]
    fn repeated_retargeting_does_not_grow_the_expression() {
        let a = LengthPercentage::min([lp(100.0, 0.0), lp(0.0, 0.5)]);
        let b = LengthPercentage::max([lp(20.0, 0.0), lp(0.0, 0.25)]);
        let mut pose = a.clone();
        let mut expected_a = 1.0_f64;
        for frame in 0..1000 {
            let (target, p) = if frame % 2 == 0 { (&b, 0.1) } else { (&a, 0.3) };
            pose = pose.interpolate(target, p, &crate::InterpolateContext::DEFAULT);
            expected_a = if frame % 2 == 0 {
                expected_a * 0.9
            } else {
                expected_a * 0.7 + 0.3
            };
            assert!(pose.node_count() <= a.node_count() + b.node_count());
        }
        for reference in [10.0, 200.0, 1000.0] {
            let expected = expected_a * f64::from(a.resolve(reference))
                + (1.0 - expected_a) * f64::from(b.resolve(reference));
            // 1e-3: a thousand f32 roundings of the weights.
            assert!((f64::from(pose.resolve(reference)) - expected).abs() < 1e-3);
        }
    }

    #[test]
    fn parts_report_lengths_and_percentages() {
        assert!(lp(1.0, 0.0).has_length() && !lp(1.0, 0.0).has_percentage());
        assert!(lp(0.0, 0.5).has_percentage() && !lp(0.0, 0.5).has_length());
        let m = LengthPercentage::min([lp(1.0, 0.0), lp(0.0, 0.5)]);
        assert!(m.has_length() && m.has_percentage());
    }

    // `a`, `b`, `c` are the spec's A and B (and a third value), `p` its p.
    #[allow(clippy::many_single_char_names)]
    mod animated {
        use super::*;
        use crate::testing::FrameClock;
        use crate::{SpringParams, TimingFunction, key};
        use iced_core::time::Instant;
        use std::time::Duration;

        fn spring(bounce: f32) -> Curve {
            Curve::spring(SpringParams::new(bounce, Duration::from_millis(400)))
        }

        fn linear(millis: u64) -> Curve {
            Curve::ease(TimingFunction::Linear, Duration::from_millis(millis))
        }

        fn mixed(px: f32) -> LengthPercentage {
            LengthPercentage::min([lp(px, 0.0), lp(0.0, 0.5)])
        }

        fn close(drawn: f32, expected: f64, context: &str) {
            // 1e-4 relative: f32 leaves and f32 evaluation against an f64 mix.
            assert!(
                (f64::from(drawn) - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                "{context}: {drawn} vs {expected}"
            );
        }

        /// CSS Values 4 §10.14 under an ease: every frame shows exactly
        /// `(1 − p)·A + p·B`, `min()` and all, at every reference; and a
        /// retarget mid-flight starts a new mix from what is shown, every
        /// part on one run (their weights keep summing to 1).
        #[test]
        fn an_eased_value_is_the_mix_of_its_ends() {
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let curve = linear(1000);
            let a = LengthPercentage::max([lp(10.0, 0.0), lp(0.0, 0.2)]) + lp(1.0, 0.1);
            let b = LengthPercentage::min([lp(60.0, 0.0), lp(-5.0, 0.6)]) + lp(-3.0, 0.4);
            let c = LengthPercentage::clamp(lp(0.0, 0.1), lp(30.0, 0.0), lp(0.0, 0.5));
            let _ = m.to(k, &curve, a.clone());
            let handle = m.to(k, &curve, b.clone());
            let _ = m.tick(epoch);
            let at = |value: &LengthPercentage, r: f32| f64::from(value.resolve(r));
            for ms in [100_u64, 250, 500] {
                let _ = m.tick(epoch + Duration::from_millis(ms));
                let p = ms as f64 / 1000.0;
                for r in [20.0, 200.0, 900.0] {
                    let expected = (1.0 - p) * at(&a, r) + p * at(&b, r);
                    close(
                        handle.get().resolve(r),
                        expected,
                        &format!("{ms} ms at {r}"),
                    );
                }
            }
            // Mid-flight to a third value: from the half-way mix.
            let handle = m.to(k, &curve, c.clone());
            for ms in [500_u64, 700, 1499] {
                let _ = m.tick(epoch + Duration::from_millis(ms));
                let p = (ms - 500) as f64 / 1000.0;
                for r in [20.0, 200.0, 900.0] {
                    let from = 0.5 * at(&a, r) + 0.5 * at(&b, r);
                    let expected = (1.0 - p) * from + p * at(&c, r);
                    close(
                        handle.get().resolve(r),
                        expected,
                        &format!("{ms} ms at {r}"),
                    );
                }
            }
            let _ = m.tick(epoch + Duration::from_millis(1500));
            assert_eq!(handle.get(), c);
        }

        /// CSS Transitions §3: reversing back to where a running transition
        /// started shortens it, for the value as a whole.
        #[test]
        fn a_reversal_shortens_the_whole_value() {
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let curve = linear(1000);
            let (a, b) = (mixed(10.0), lp(100.0, 0.25));
            let _ = m.to(k, &curve, a.clone());
            let _ = m.to(k, &curve, b);
            let _ = m.tick(epoch);
            let _ = m.tick(epoch + Duration::from_millis(400));
            let handle = m.to(k, &curve, a.clone());
            // Back in 400 ms, not 1 s.
            let _ = m.tick(epoch + Duration::from_millis(800));
            assert_eq!(handle.get().resolve(300.0), a.resolve(300.0));
        }

        /// A retarget to another shape keeps the resolved value and its
        /// velocity continuous: new nodes enter at weight 0, at rest; the
        /// old ones' weights keep their motion.
        #[test]
        fn a_retarget_to_another_shape_is_continuous() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let curve = spring(0.3);
            let _ = m.to(k, &curve, lp(0.0, 0.0));
            let handle = m.to(k, &curve, lp(100.0, 0.25));
            let _ = clock.run(8);
            let reference = 300.0;
            let h = Duration::from_micros(500);
            let mut now = clock.now();
            let before = handle.get().resolve(reference);
            now += h;
            let _ = m.tick(now);
            let here = handle.get().resolve(reference);
            let handle = m.to(k, &curve, mixed(40.0));
            assert_eq!(handle.get().resolve(reference), here, "position continuous");
            now += h;
            let _ = m.tick(now);
            let after = handle.get().resolve(reference);
            let (v0, v1) = (here - before, after - here);
            // 2%: the acceleration's share over half a millisecond.
            assert!((v1 - v0).abs() < 0.02 * v0.abs(), "{v0} then {v1}");
        }

        /// Under a spring every weight moves as its own spring would.
        #[test]
        fn every_weight_moves_as_its_own_spring() {
            use crate::spring::Spring;
            let params = SpringParams::new(0.4, Duration::from_millis(300));
            let curve = Curve::spring(params);
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let a = LengthPercentage::max([lp(10.0, 0.0), lp(0.0, 0.2)]);
            let start = a.clone() + lp(1.0, 0.1);
            let b = LengthPercentage::max([lp(60.0, 0.0), lp(-5.0, 0.6)]);
            let goal = b.clone() + lp(-3.0, 0.4);
            let _ = m.to(k, &curve, start);
            let _ = clock.run(1);
            let handle = m.to(k, &curve, goal);
            // px, fraction, weight of a (1 → 0), weight of b (0 → 1).
            let mut leaves = [(1.0, -3.0), (0.1, 0.4), (1.0, 0.0), (0.0, 1.0)].map(|(from, to)| {
                let mut spring = Spring::new(params, from);
                spring.set_target(to);
                spring
            });
            let dt = crate::testing::FRAME.as_secs_f32();
            for _ in 0..90 {
                let _ = clock.run(1);
                for spring in &mut leaves {
                    spring.tick(dt);
                    if spring.is_settled() {
                        spring.snap();
                    }
                }
                let [px, fraction, wa, wb] = leaves.map(|s| f64::from(s.position()));
                for r in [20.0, 200.0] {
                    let expected = px
                        + fraction * f64::from(r)
                        + wa * f64::from(a.resolve(r))
                        + wb * f64::from(b.resolve(r));
                    close(handle.get().resolve(r), expected, "spring");
                }
            }
        }

        /// Back and forth between two shapes never grows the state beyond
        /// their union; settled, it is exactly the target's.
        #[test]
        fn alternating_two_shapes_is_bounded_and_removal_is_exact() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let curve = spring(0.5);
            let a = mixed(40.0);
            let b =
                LengthPercentage::clamp(lp(10.0, 0.0), lp(0.0, 0.3), lp(80.0, 0.0)) + lp(5.0, 0.0);
            let mut most = 0;
            for frame in 0..600 {
                let target = if (frame / 7) % 2 == 0 {
                    a.clone()
                } else {
                    b.clone()
                };
                let (_, shared) = m.structured(k, &curve, target);
                most = most.max(shared.published.load().state.node_count());
                let _ = clock.run(1);
            }
            assert!(most <= 2, "{most} nodes, union 2");
            let (handle, _) = m.structured(k, &curve, b.clone());
            let _ = clock.run_until_settled();
            let (_, shared) = m.structured(k, &curve, b.clone());
            assert_eq!(shared.published.load().state.node_count(), 1);
            for reference in [0.0, 50.0, 300.0] {
                assert_eq!(handle.get().resolve(reference), b.resolve(reference));
            }
        }

        /// A new node every frame: each stays until its weight rests at 0,
        /// so the state holds at most the nodes seen within a settle time,
        /// and once settled only the target's.
        #[test]
        fn ever_new_shapes_leave_once_their_weight_rests() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let curve = linear(100);
            let mut most = 0;
            let mut last = LengthPercentage::ZERO;
            for frame in 0..120 {
                last = mixed(frame as f32);
                let (_, shared) = m.structured(k, &curve, last.clone());
                most = most.max(shared.published.load().state.node_count());
                let _ = clock.run(1);
            }
            // A leaving weight decays by (1 - frame / 100 ms) a frame until it
            // is negligible (2^-24): ln(2^-24) / ln(1 - frame / 100 ms) frames.
            let step = f64::from(crate::testing::FRAME.as_secs_f32() / 0.1);
            let frames = ((2.0_f64).powi(-24).ln() / (1.0 - step).ln()).ceil() as usize;
            assert!(most <= frames + 2, "{most} nodes, {frames} frames");
            assert!(most < 120, "bounded below one node per frame: {most}");
            let _ = clock.run_until_settled();
            let (handle, shared) = m.structured(k, &curve, last.clone());
            assert_eq!(shared.published.load().state.node_count(), 1);
            assert_eq!(handle.get(), last);
        }

        /// A changed curve with the same target reaches the leaves, as it
        /// does a scalar track.
        #[test]
        fn a_curve_change_alone_reaches_the_leaves() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let (ks, kl) = (key!(), key!());
            let slow = linear(10_000);
            let fast = linear(1);
            let _ = m.to(ks, &slow, 0.0_f32);
            let _ = m.to(kl, &slow, lp(0.0, 0.0));
            let _ = clock.run(1);
            let _ = m.to(ks, &slow, 100.0_f32);
            let _ = m.to(kl, &slow, lp(100.0, 0.0));
            let _ = clock.run(3);
            let scalar = m.to(ks, &fast, 100.0_f32);
            let length = m.to(kl, &fast, lp(100.0, 0.0));
            let _ = clock.run(3);
            assert_eq!(scalar.get(), 100.0);
            assert_eq!(length.get().resolve(0.0), 100.0);
        }

        /// Per-frame retargeting of `clamp(...)` and `min(...)` for 1,000
        /// frames under slow-start and stepped curves (`EASE_IN`,
        /// `EASE_IN_OUT`, slow `LINEAR`, delayed ease, and `steps(jump-end)`):
        /// `get()` and `target()` stay finite, resolved pixels stay within the
        /// target range, and active leaf count stays strictly bounded.
        #[test]
        fn per_frame_retargeting_under_slow_start_curves_stays_finite_and_bounded() {
            use crate::StepPosition;

            let curves: [(&str, Curve); 5] = [
                (
                    "ease-in",
                    Curve::ease(TimingFunction::EASE_IN, Duration::from_secs(1)),
                ),
                (
                    "ease-in-out",
                    Curve::ease(TimingFunction::EASE_IN_OUT, Duration::from_secs(1)),
                ),
                ("slow-linear", linear(10_000)),
                (
                    "delayed-ease",
                    Curve::ease(TimingFunction::EASE_IN_OUT, Duration::from_millis(500))
                        .delayed(Duration::from_millis(250)),
                ),
                (
                    "steps-jump-end",
                    Curve::ease(
                        TimingFunction::Steps {
                            count: 4,
                            position: StepPosition::JumpEnd,
                        },
                        Duration::from_secs(1),
                    ),
                ),
            ];

            let refs = [50.0_f32, 200.0, 1000.0];
            for (name, curve) in curves {
                for use_clamp in [false, true] {
                    let m = Motion::new();
                    let mut clock = FrameClock::new(&m);
                    let k = key!();
                    let make = |frame: usize| {
                        let px = 10.0 + (frame as f32) * 0.25;
                        if use_clamp {
                            LengthPercentage::clamp(lp(px, 0.0), lp(0.0, 0.5), lp(px + 200.0, 0.0))
                        } else {
                            LengthPercentage::min([lp(px, 0.0), lp(0.0, 0.5)])
                        }
                    };
                    let units_per_term = if use_clamp { 4 } else { 3 };
                    let max_leaves = 2 + MAX_CALC_NODES / units_per_term;
                    let mut min_seen = [f32::INFINITY; 3];
                    let mut max_seen = [f32::NEG_INFINITY; 3];
                    let mut last = LengthPercentage::ZERO;

                    for frame in 0..1000 {
                        last = make(frame);
                        for (i, &r) in refs.iter().enumerate() {
                            let v = last.resolve(r);
                            min_seen[i] = min_seen[i].min(v);
                            max_seen[i] = max_seen[i].max(v);
                        }
                        let (handle, shared) = m.structured(k, &curve, last.clone());
                        let _ = clock.run(1);

                        let got = handle.get();
                        let tgt = handle.target();
                        assert!(
                            got.is_finite(),
                            "{name} clamp={use_clamp} frame {frame}: get() became non-finite"
                        );
                        assert!(
                            tgt.is_finite(),
                            "{name} clamp={use_clamp} frame {frame}: target() became non-finite"
                        );
                        assert_eq!(
                            tgt, last,
                            "{name} clamp={use_clamp} frame {frame}: target()"
                        );
                        assert!(
                            shared.leaf_count() <= max_leaves,
                            "{name} clamp={use_clamp} frame {frame}: {} leaves > {max_leaves}",
                            shared.leaf_count()
                        );
                        for (i, &r) in refs.iter().enumerate() {
                            let v = got.resolve(r);
                            assert!(
                                v.is_finite(),
                                "{name} clamp={use_clamp} frame {frame} ref={r}: non-finite"
                            );
                            // 1e-2 slack for f32 accumulation across 256 terms.
                            assert!(
                                v >= min_seen[i] - 1e-2 && v <= max_seen[i] + 1e-2,
                                "{name} clamp={use_clamp} frame {frame} ref={r}: {v} outside [{}, {}]",
                                min_seen[i],
                                max_seen[i]
                            );
                        }
                    }

                    let _ = clock.run_until_settled();
                    let (handle, shared) = m.structured(k, &curve, last.clone());
                    assert_eq!(shared.published.load().state.node_count(), 1);
                    assert_eq!(handle.get(), last);
                }
            }
        }

        /// Retargeting from a leaving term to a target that already uses the
        /// full `MAX_CALC_NODES` budget evicts the leaving term cleanly (no
        /// other leaving term remaining) without producing `NaN`.
        #[test]
        fn retargeting_to_a_max_budget_target_evicts_without_nan() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let curve = Curve::ease(TimingFunction::EASE_IN, Duration::from_secs(1));

            let start = mixed(20.0);
            // 1 `min` node with `MAX_CALC_NODES - 1` operands -> `MAX_CALC_NODES` units.
            let full = LengthPercentage::min(
                (0..(MAX_CALC_NODES - 1)).map(|i| lp(10.0 + i as f32, 0.001 * ((i + 1) as f32))),
            );
            assert!(full.is_finite());

            let _ = m.to(k, &curve, start);
            let (handle, shared) = m.structured(k, &curve, full.clone());
            assert!(handle.get().is_finite());
            assert!(handle.target().is_finite());
            assert_eq!(shared.published.load().state.node_count(), 1);
            let _ = clock.run_until_settled();
            assert_eq!(handle.get(), full);
        }
    }
}
