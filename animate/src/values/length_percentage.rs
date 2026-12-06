//! `<length-percentage>`: an affine `calc(px + %)`, or an expression with
//! `min()`, `max()` and `clamp()`.

use std::sync::Arc;

use super::{Length, Offset};
use crate::gradient::prefix::Prefix;
use crate::structured::{Leaf, Leaves, Reader, Structure};
use crate::transform::Interpolate;
use crate::{Anim, Curve, Motion, MotionKey, Target};

/// Maximum nesting depth of a [`LengthPercentage`] comparison expression.
///
/// Deeper expressions collapse to an invalid `NaN` value
/// ([`LengthPercentage::is_finite`] is `false`), bounding evaluation and
/// structural traversal depth.
pub const MAX_CALC_DEPTH: usize = 64;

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

/// NaN-propagating `f32` minimum for constant folding.
#[inline]
fn min_nan_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.min(b)
    }
}

/// NaN-propagating `f32` maximum for constant folding.
#[inline]
fn max_nan_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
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
/// Interpolating two values (CSS Values 4 §3.7 mixes them) adds their
/// combinations with the blend's weights, merging nodes that are equal, so
/// retargeting between the same expressions never grows the value; and at
/// exactly `t = 0` and `t = 1` the ends are returned unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct LengthPercentage(Repr);

#[derive(Debug, Clone, PartialEq)]
enum Repr {
    Affine(Offset),
    Calc(Arc<Calc>),
}

/// `affine + Σ weight · node`. Never empty of terms (that is `Affine`), no
/// zero weights, and no two equal nodes.
#[derive(Debug, Clone)]
struct Calc {
    affine: Offset,
    depth: u16,
    terms: Vec<(f32, Node)>,
}

impl PartialEq for Calc {
    fn eq(&self, other: &Self) -> bool {
        self.affine == other.affine && self.terms == other.terms
    }
}

impl Drop for Calc {
    fn drop(&mut self) {
        if self.terms.is_empty() {
            return;
        }
        let mut stack: Vec<Node> = self.terms.drain(..).map(|(_, node)| node).collect();
        while let Some(node) = stack.pop() {
            match node {
                Node::Min(mut items) | Node::Max(mut items) => {
                    if let Some(slice) = Arc::get_mut(&mut items) {
                        for item in slice.iter_mut() {
                            drain_calc(item, &mut stack);
                        }
                    }
                }
                Node::Clamp(mut items) => {
                    if let Some(array) = Arc::get_mut(&mut items) {
                        for item in array.iter_mut() {
                            drain_calc(item, &mut stack);
                        }
                    }
                }
                Node::Prefix(mut prefix) => {
                    if let Some(values) = Arc::get_mut(&mut prefix.values) {
                        for mut item in values.operands.drain(..) {
                            drain_calc(&mut item, &mut stack);
                        }
                    }
                }
            }
        }
    }
}

fn drain_calc(item: &mut LengthPercentage, stack: &mut Vec<Node>) {
    let taken = std::mem::replace(item, LengthPercentage::ZERO);
    if let Repr::Calc(mut arc) = taken.0
        && let Some(calc) = Arc::get_mut(&mut arc)
    {
        stack.extend(calc.terms.drain(..).map(|(_, node)| node));
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Node {
    Prefix(Prefix),
    Min(Arc<[LengthPercentage]>),
    Max(Arc<[LengthPercentage]>),
    Clamp(Arc<[LengthPercentage; 3]>),
}

impl Node {
    fn resolve<const WIDE: bool>(&self, reference: f64) -> f64 {
        match self {
            Self::Prefix(prefix) => prefix.values.resolve::<WIDE>(prefix.index, reference),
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
            // A published prefix animated on its own is an ordinary max.
            // Within a gradient, its operands already have shared tracks.
            Self::Prefix(p) if !p.values.bound => p.values.operands_up_to(p.index),
            Self::Prefix(_) => &[],
            Self::Min(items) | Self::Max(items) => items,
            Self::Clamp(items) => &**items,
        }
    }

    fn depth(&self) -> u16 {
        let child_depth = match self {
            Self::Prefix(p) => p.values.summary(p.index).map_or(0, |s| s.max_depth),
            Self::Min(items) | Self::Max(items) => {
                items.iter().map(LengthPercentage::depth).max().unwrap_or(0)
            }
            Self::Clamp(items) => items.iter().map(LengthPercentage::depth).max().unwrap_or(0),
        };
        child_depth.saturating_add(1)
    }

    /// Equality for merging linear-combination terms. Distinct live bound
    /// gradient prefix tables remain separate even if their initial operands
    /// coincide; all other nodes merge by value equality.
    pub(crate) fn same_for_combine(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Prefix(a), Self::Prefix(b)) if a.values.bound || b.values.bound => {
                a.values.bound && b.values.bound && a.same_binding(b)
            }
            _ => self == other,
        }
    }

    fn operator(&self) -> Operator {
        match self {
            Self::Prefix(p) if !p.values.bound => Operator::Max,
            Self::Prefix(p) => Operator::Prefix(p.clone()),
            Self::Min(_) => Operator::Min,
            Self::Max(_) => Operator::Max,
            Self::Clamp(_) => Operator::Clamp,
        }
    }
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
    /// [`MAX_CALC_DEPTH`] is invalid and resolves to `NaN`
    /// ([`is_finite`](Self::is_finite) is then `false`).
    #[must_use]
    pub fn min(items: impl IntoIterator<Item = Self>) -> Self {
        Self::node(Node::Min(items.into_iter().collect()))
    }

    /// CSS `max(…)`; an empty list or an expression exceeding
    /// [`MAX_CALC_DEPTH`] is invalid, as for [`min`](Self::min).
    #[must_use]
    pub fn max(items: impl IntoIterator<Item = Self>) -> Self {
        Self::node(Node::Max(items.into_iter().collect()))
    }

    /// CSS `clamp(low, value, high)`.
    #[must_use]
    pub fn clamp(low: Self, value: Self, high: Self) -> Self {
        Self::node(Node::Clamp(Arc::new([low, value, high])))
    }

    pub(crate) fn from_prefix(prefix: Prefix) -> Self {
        let Some(summary) = prefix.values.summary(prefix.index) else {
            return Self::NAN;
        };
        let depth = summary.max_depth.saturating_add(1);
        if usize::from(depth) > MAX_CALC_DEPTH {
            return Self::NAN;
        }
        Self(Repr::Calc(Arc::new(Calc {
            affine: Offset::ZERO,
            depth,
            terms: vec![(1.0, Node::Prefix(prefix))],
        })))
    }

    pub(crate) fn from_parts(affine: Offset, terms: Vec<(f32, Node)>) -> Self {
        if terms.is_empty() {
            return Self::affine(affine);
        }
        let depth = terms
            .iter()
            .map(|(_, node)| node.depth())
            .max()
            .unwrap_or(0);
        Self(Repr::Calc(Arc::new(Calc {
            affine,
            depth,
            terms,
        })))
    }

    fn is_affine_nan(&self) -> bool {
        matches!(
            self.0,
            Repr::Affine(offset) if offset.px.is_nan() || offset.fraction.is_nan()
        )
    }

    fn node(node: Node) -> Self {
        let children = node.children();
        if children.is_empty() || children.iter().any(Self::is_affine_nan) {
            return Self::NAN;
        }
        // Single-argument `min(x)` / `max(x)` is `x`.
        if matches!(node, Node::Min(_) | Node::Max(_)) && children.len() == 1 {
            return children[0].clone();
        }
        // Fold comparisons whose operands are all affine with the same finite
        // percentage fraction: `min(a + f·R, b + f·R) == min(a, b) + f·R`.
        if let Some(first) = children[0].as_offset()
            && first.fraction.is_finite()
            && children[1..].iter().all(|child| {
                child
                    .as_offset()
                    .is_some_and(|offset| offset.fraction == first.fraction)
            })
        {
            let fraction = if first.fraction == 0.0 {
                0.0
            } else {
                first.fraction
            };
            let px = match &node {
                Node::Min(items) => items
                    .iter()
                    .filter_map(Self::as_offset)
                    .map(|offset| offset.px)
                    .reduce(min_nan_f32)
                    .unwrap_or(f32::NAN),
                Node::Max(items) => items
                    .iter()
                    .filter_map(Self::as_offset)
                    .map(|offset| offset.px)
                    .reduce(max_nan_f32)
                    .unwrap_or(f32::NAN),
                Node::Clamp(items) => {
                    let [low, value, high] = &**items;
                    match (low.as_offset(), value.as_offset(), high.as_offset()) {
                        (Some(low), Some(value), Some(high)) => {
                            max_nan_f32(low.px, min_nan_f32(value.px, high.px))
                        }
                        _ => f32::NAN,
                    }
                }
                Node::Prefix(_) => f32::NAN,
            };
            return Self::affine(Offset::new(px, fraction));
        }
        let depth = node.depth();
        if usize::from(depth) > MAX_CALC_DEPTH {
            return Self::NAN;
        }
        Self(Repr::Calc(Arc::new(Calc {
            affine: Offset::ZERO,
            depth,
            terms: vec![(1.0, node)],
        })))
    }

    /// The value in logical pixels, its percentages of `reference`.
    #[must_use]
    pub fn resolve(&self, reference: f32) -> f32 {
        self.evaluate::<false>(f64::from(reference)) as f32
    }

    /// Keeps both terms of a gradient position until it is measured from
    /// the shown region, including comparisons and animated prefix maxima.
    pub(crate) fn resolve_wide(&self, reference: f64) -> f64 {
        self.evaluate::<true>(reference)
    }

    pub(crate) fn evaluate<const WIDE: bool>(&self, reference: f64) -> f64 {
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

    /// Whether every number in it is finite and every `min`/`max` has an
    /// argument.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        match &self.0 {
            Repr::Affine(offset) => offset.is_finite(),
            Repr::Calc(calc) => {
                calc.affine.is_finite()
                    && calc.terms.iter().all(|(weight, node)| {
                        weight.is_finite()
                            && match node {
                                Node::Prefix(p) => {
                                    p.values.summary(p.index).is_some_and(|s| s.finite)
                                }
                                _ => {
                                    !node.children().is_empty()
                                        && node.children().iter().all(Self::is_finite)
                                }
                            }
                    })
            }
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
            Repr::Calc(calc) => {
                let mut parts = (calc.affine.px != 0.0, calc.affine.fraction != 0.0);
                for (_, node) in &calc.terms {
                    if let Node::Prefix(p) = node {
                        if let Some(summary) = p.values.summary(p.index) {
                            parts.0 |= summary.has_px;
                            parts.1 |= summary.has_pct;
                        }
                        continue;
                    }
                    for child in node.children() {
                        let (length, percentage) = child.parts();
                        parts.0 |= length;
                        parts.1 |= percentage;
                    }
                }
                parts
            }
        }
    }

    /// How many expression nodes it holds, counting nested ones: how much
    /// work a [`resolve`](Self::resolve) does. `0` for an affine value.
    #[must_use]
    pub fn node_count(&self) -> usize {
        match &self.0 {
            Repr::Affine(_) => 0,
            Repr::Calc(calc) => calc
                .terms
                .iter()
                .map(|(_, node)| {
                    1 + match node {
                        Node::Prefix(p) => p.values.summary(p.index).map_or(0, |s| s.node_count),
                        _ => node.children().iter().map(Self::node_count).sum::<usize>(),
                    }
                })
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
        let (affine_a, terms_a) = self.split();
        let (affine_b, terms_b) = other.split();
        let wide = |x: f32, y: f32| f64::from(x) * f64::from(a) + f64::from(y) * f64::from(b);
        let affine = Offset::new(
            round(wide(affine_a.px, affine_b.px)),
            round(wide(affine_a.fraction, affine_b.fraction)),
        );
        let mut terms: Vec<(f64, Node)> = Vec::with_capacity(terms_a.len() + terms_b.len());
        let mut add = |weight: f64, node: &Node| {
            if let Some(existing) = terms.iter_mut().find(|(_, n)| n.same_for_combine(node)) {
                existing.0 += weight;
            } else {
                terms.push((weight, node.clone()));
            }
        };
        for (weight, node) in terms_a {
            add(f64::from(*weight) * f64::from(a), node);
        }
        for (weight, node) in terms_b {
            add(f64::from(*weight) * f64::from(b), node);
        }
        let terms: Vec<(f32, Node)> = terms
            .into_iter()
            .map(|(weight, node)| (round(weight), node))
            .filter(|(weight, _)| *weight != 0.0)
            .collect();
        Self::from_parts(affine, terms)
    }

    pub(crate) fn split(&self) -> (Offset, &[(f32, Node)]) {
        match &self.0 {
            Repr::Affine(offset) => (*offset, &[]),
            Repr::Calc(calc) => (calc.affine, &calc.terms),
        }
    }
}

/// `a·x + b·y`, formed in `f64` and rounded once to `f32`.
pub(crate) fn mix(x: f32, a: f32, y: f32, b: f32) -> f32 {
    round(f64::from(x) * f64::from(a) + f64::from(y) * f64::from(b))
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

impl Interpolate for LengthPercentage {
    /// CSS Values 4 mixing: `(1 − t)·self + t·to`, kept as an expression.
    fn interpolate(&self, to: &Self, t: f32) -> Self {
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

/// The leaves of a [`LengthPercentage`] animated leaf by leaf (R4.1): the
/// affine part's pixels and fraction, and per node its coefficient and its
/// operands, each itself such a state.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct State {
    pub(crate) px: Leaf,
    pub(crate) fraction: Leaf,
    pub(crate) nodes: Vec<NodeState>,
}

impl Drop for State {
    fn drop(&mut self) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = std::mem::take(&mut self.nodes);
        while let Some(mut node) = stack.pop() {
            for mut operand in node.operands.drain(..) {
                stack.append(&mut operand.nodes);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NodeState {
    pub(crate) coefficient: Leaf,
    pub(crate) operator: Operator,
    pub(crate) operands: Vec<State>,
}

impl NodeState {
    pub(crate) fn read_node(&self, reader: &dyn Reader) -> Node {
        let operands = self
            .operands
            .iter()
            .map(|operand| LengthPercentage::read(operand, reader));
        match &self.operator {
            Operator::Prefix(p) => Node::Prefix(p.clone()),
            Operator::Min => Node::Min(operands.collect()),
            Operator::Max => Node::Max(operands.collect()),
            Operator::Clamp => {
                let operands: Vec<LengthPercentage> = operands.collect();
                let [low, value, high]: [LengthPercentage; 3] =
                    operands.try_into().expect("clamp has three operands");
                Node::Clamp(Arc::new([low, value, high]))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Operator {
    Prefix(Prefix),
    Min,
    Max,
    Clamp,
}

impl PartialEq for Operator {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Prefix(a), Self::Prefix(b)) => a.same_binding(b),
            (Self::Min, Self::Min) | (Self::Max, Self::Max) | (Self::Clamp, Self::Clamp) => true,
            _ => false,
        }
    }
}

impl State {
    /// How many nodes the state holds, nested ones included.
    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.nodes
            .iter()
            .map(|node| 1 + node.operands.iter().map(Self::node_count).sum::<usize>())
            .sum()
    }

    /// Every leaf it holds, into `out`.
    pub(crate) fn collect(&self, out: &mut Vec<Leaf>) {
        enum Work<'a> {
            State(&'a State),
            Leaf(Leaf),
        }

        let mut stack = vec![Work::State(self)];
        while let Some(item) = stack.pop() {
            match item {
                Work::Leaf(leaf) => out.push(leaf),
                Work::State(state) => {
                    out.push(state.px);
                    out.push(state.fraction);
                    for node in state.nodes.iter().rev() {
                        for operand in node.operands.iter().rev() {
                            stack.push(Work::State(operand));
                        }
                        stack.push(Work::Leaf(node.coefficient));
                    }
                }
            }
        }
    }

    pub(crate) fn release(mut self, leaves: &mut Leaves<'_>) {
        leaves.release(self.px);
        leaves.release(self.fraction);
        let mut stack = std::mem::take(&mut self.nodes);
        while let Some(mut node) = stack.pop() {
            leaves.release(node.coefficient);
            for mut operand in node.operands.drain(..) {
                leaves.release(operand.px);
                leaves.release(operand.fraction);
                stack.append(&mut operand.nodes);
            }
        }
    }
}

impl Structure for LengthPercentage {
    type State = State;
    type Output = Self;

    fn rest(&self, leaves: &mut Leaves<'_>) -> State {
        let (affine, terms) = self.split();
        State {
            px: leaves.rest(affine.px),
            fraction: leaves.rest(affine.fraction),
            nodes: terms
                .iter()
                .map(|(weight, node)| NodeState {
                    coefficient: leaves.rest(*weight),
                    operator: node.operator(),
                    operands: node
                        .children()
                        .iter()
                        .map(|child| child.rest(leaves))
                        .collect(),
                })
                .collect(),
        }
    }

    /// R4.2–R4.3: the affine leaves always correspond; a node of the state
    /// pairs with the first unpaired node of the target with its operator
    /// and arity (operand by operand, recursively); unpaired nodes of the
    /// state send their coefficient to 0; unpaired nodes of the target
    /// enter at coefficient 0, their operands at rest at the target.
    fn retarget(&self, state: &mut State, leaves: &mut Leaves<'_>) {
        let (affine, terms) = self.split();
        leaves.retarget(state.px, affine.px);
        leaves.retarget(state.fraction, affine.fraction);
        let mut paired = vec![false; terms.len()];
        for node in &mut state.nodes {
            let partner = terms.iter().enumerate().position(|(index, (_, target))| {
                !paired[index]
                    && target.operator() == node.operator
                    && target.children().len() == node.operands.len()
            });
            match partner {
                Some(index) => {
                    paired[index] = true;
                    let (weight, target) = &terms[index];
                    leaves.retarget(node.coefficient, *weight);
                    for (operand, child) in node.operands.iter_mut().zip(target.children()) {
                        child.retarget(operand, leaves);
                    }
                }
                None => leaves.retarget(node.coefficient, 0.0),
            }
        }
        for (index, (weight, target)) in terms.iter().enumerate() {
            if !paired[index] {
                let operands = target
                    .children()
                    .iter()
                    .map(|child| child.rest(leaves))
                    .collect();
                state.nodes.push(NodeState {
                    coefficient: leaves.enter(0.0, *weight),
                    operator: target.operator(),
                    operands,
                });
            }
        }
    }

    /// A node whose coefficient rests at exactly 0 contributes exactly
    /// nothing, and goes.
    fn prune(state: &mut State, leaves: &mut Leaves<'_>) {
        let mut kept = Vec::with_capacity(state.nodes.len());
        for mut node in std::mem::take(&mut state.nodes) {
            if leaves.rests_at(node.coefficient, 0.0) {
                leaves.release(node.coefficient);
                for operand in node.operands.drain(..) {
                    operand.release(leaves);
                }
            } else {
                for operand in &mut node.operands {
                    Self::prune(operand, leaves);
                }
                kept.push(node);
            }
        }
        state.nodes = kept;
    }

    fn read(state: &State, reader: &dyn Reader) -> Self {
        let at = |leaf| reader.at(leaf);
        let affine = Offset::new(at(state.px), at(state.fraction));
        if state.nodes.is_empty() {
            return Self::affine(affine);
        }
        let terms = state
            .nodes
            .iter()
            .map(|node| (at(node.coefficient), node.read_node(reader)))
            .collect();
        // Kept as the state holds it, zero coefficients included: a read
        // is the state's value, not a canonical form.
        Self::from_parts(affine, terms)
    }
}

impl Target for LengthPercentage {
    type Output = Self;
    type Options = ();

    fn animate(self, motion: &Motion, key: MotionKey, curve: &Curve, (): ()) -> Anim<Self> {
        motion.structured(key, curve, self).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gradient::prefix::PrefixValues;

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
    fn nan_propagates_through_min_max_clamp_and_prefix() {
        let nan = LengthPercentage::px(f32::NAN);
        let nan_pct = LengthPercentage::fraction(f32::NAN);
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
            LengthPercentage::min([lp(0.0, 0.5), LengthPercentage::min([])]),
            LengthPercentage::max([lp(10.0, 0.0), LengthPercentage::max([])]),
            LengthPercentage::clamp(nan.clone(), lp(15.0, 0.0), lp(20.0, 0.0)),
            LengthPercentage::clamp(lp(10.0, 0.0), nan.clone(), lp(20.0, 0.0)),
            LengthPercentage::clamp(lp(10.0, 0.0), lp(15.0, 0.0), nan.clone()),
            LengthPercentage::clamp(nan_pct, lp(0.0, 0.5), lp(20.0, 0.0)),
        ];
        for (index, value) in cases.iter().enumerate() {
            assert!(!value.is_finite(), "case {index} must be non-finite");
            assert!(
                value.resolve(100.0).is_nan(),
                "case {index} must resolve to NaN"
            );
            assert!(
                value.resolve_wide(100.0).is_nan(),
                "case {index} must resolve_wide to NaN"
            );
        }

        // Direct Node::resolve on raw nodes (bypassing constant folding).
        let raw_min = Node::Min(Arc::from([lp(0.0, 0.5), nan.clone()]));
        assert!(raw_min.resolve::<false>(100.0).is_nan());
        assert!(raw_min.resolve::<true>(100.0).is_nan());
        let raw_empty_min = Node::Min(Arc::from([]));
        assert!(raw_empty_min.resolve::<false>(100.0).is_nan());
        let raw_empty_max = Node::Max(Arc::from([]));
        assert!(raw_empty_max.resolve::<false>(100.0).is_nan());
        let raw_clamp = Node::Clamp(Arc::new([lp(10.0, 0.0), nan.clone(), lp(0.0, 0.5)]));
        assert!(raw_clamp.resolve::<false>(100.0).is_nan());

        // PrefixValues propagates NaN and guards out-of-bounds indices.
        let prefix = PrefixValues::snapshot(vec![lp(10.0, 0.0), nan, lp(20.0, 0.0)]);
        assert_eq!(prefix.maximum(0).resolve(100.0), 10.0);
        assert!(prefix.maximum(1).resolve(100.0).is_nan());
        assert!(prefix.maximum(2).resolve(100.0).is_nan());
        assert!(prefix.resolve::<true>(99, 100.0).is_nan());
        assert!(prefix.maximum(99).resolve(100.0).is_nan());
    }

    #[test]
    fn constant_folding_collapses_same_fraction_comparisons() {
        let m = LengthPercentage::min([lp(10.0, 0.0), lp(20.0, 0.0)]);
        assert_eq!(m, LengthPercentage::px(10.0));
        assert_eq!(m.as_offset(), Some(Offset::with_px(10.0)));
        assert_eq!(m.node_count(), 0);

        let m = LengthPercentage::max([lp(10.0, 0.0), lp(20.0, 0.0)]);
        assert_eq!(m, LengthPercentage::px(20.0));
        assert_eq!(m.node_count(), 0);

        let c = LengthPercentage::clamp(lp(5.0, 0.0), lp(10.0, 0.0), lp(20.0, 0.0));
        assert_eq!(c, LengthPercentage::px(10.0));
        assert_eq!(c.node_count(), 0);

        // MIN wins when low > high.
        let c = LengthPercentage::clamp(lp(25.0, 0.0), lp(10.0, 0.0), lp(20.0, 0.0));
        assert_eq!(c, LengthPercentage::px(25.0));
        assert_eq!(c.node_count(), 0);

        // Identical non-zero percentage fraction also folds without allocation.
        let m = LengthPercentage::min([lp(10.0, 0.5), lp(20.0, 0.5)]);
        assert_eq!(m, lp(10.0, 0.5));
        assert_eq!(m.as_offset(), Some(Offset::new(10.0, 0.5)));
        assert_eq!(m.node_count(), 0);

        let m = LengthPercentage::max([lp(10.0, 0.5), lp(20.0, 0.5)]);
        assert_eq!(m, lp(20.0, 0.5));
        assert_eq!(m.node_count(), 0);

        let c = LengthPercentage::clamp(lp(5.0, 0.5), lp(30.0, 0.5), lp(20.0, 0.5));
        assert_eq!(c, lp(20.0, 0.5));
        assert_eq!(c.node_count(), 0);

        // Distinct fractions cannot fold.
        let mixed = LengthPercentage::min([lp(10.0, 0.0), lp(20.0, 0.5)]);
        assert!(mixed.as_offset().is_none());
        assert_eq!(mixed.node_count(), 1);
    }

    #[test]
    fn deeply_nested_expressions_stay_bounded_and_drop_safely() {
        // Right at MAX_CALC_DEPTH remains finite and resolves accurately.
        let mut at_limit = lp(100.0, 0.0);
        for i in 1..=MAX_CALC_DEPTH {
            at_limit = LengthPercentage::min([at_limit, lp(0.0, 1.0 + i as f32 * 0.01)]);
        }
        assert_eq!(usize::from(at_limit.depth()), MAX_CALC_DEPTH);
        assert!(at_limit.is_finite());
        assert_eq!(at_limit.resolve(50.0), 50.5);
        drop(at_limit);

        // Exceeding MAX_CALC_DEPTH collapses to NaN and stays bounded.
        let mut deep = lp(100.0, 0.0);
        for i in 0..10_000 {
            deep = LengthPercentage::min([deep, lp(0.0, 0.01 * ((i % 99) + 1) as f32)]);
        }
        assert!(usize::from(deep.depth()) <= MAX_CALC_DEPTH);
        assert!(!deep.is_finite());
        assert!(deep.resolve(100.0).is_nan());
        drop(deep);

        // Directly prove Calc's iterative Drop handles arbitrarily deep chains
        // without overflowing the stack.
        let mut raw = lp(1.0, 0.0);
        for _ in 0..20_000 {
            raw = LengthPercentage(Repr::Calc(Arc::new(Calc {
                affine: Offset::ZERO,
                depth: 1,
                terms: vec![(1.0, Node::Min(Arc::from([raw, lp(0.0, 0.5)])))],
            })));
        }
        drop(raw);
    }

    #[test]
    fn identically_constructed_prefix_values_compare_equal() {
        let operands = || vec![lp(10.0, 0.0), lp(0.0, 0.5), lp(20.0, 0.25)];
        let bound_a = PrefixValues::bound(operands()).maximum(1);
        let bound_b = PrefixValues::bound(operands()).maximum(1);
        assert_eq!(bound_a, bound_b);

        let snap_a = PrefixValues::snapshot(operands()).maximum(2);
        let snap_b = PrefixValues::snapshot(operands()).maximum(2);
        assert_eq!(snap_a, snap_b);
        assert_eq!(bound_a, PrefixValues::snapshot(operands()).maximum(1));

        let different = PrefixValues::bound(vec![lp(10.0, 0.0), lp(0.0, 0.6)]).maximum(1);
        assert_ne!(bound_a, different);

        let with_nan = PrefixValues::bound(vec![lp(f32::NAN, 0.0)]).maximum(0);
        assert_ne!(with_nan, with_nan);
    }

    #[test]
    fn anim_conversion_and_default_work_for_length_percentage() {
        let constant = Anim::<LengthPercentage>::from(LengthPercentage::px(10.0));
        assert_eq!(constant.get(), LengthPercentage::px(10.0));
        assert!(!constant.is_live());

        let default = Anim::<LengthPercentage>::default();
        assert_eq!(default.get(), LengthPercentage::ZERO);
    }

    /// Review round 6: an expression blended with a `t` outside `[0, 1]`
    /// whose numbers (pixels, fraction, coefficients) are past `f32`
    /// saturates them at `±f32::MAX` rather than overflowing; within
    /// `f32` it is the exact `f64` mix, rounded once. A copy a period on
    /// (`shifted`) still overflows: past `f32` is how it is found not
    /// representable.
    #[test]
    fn an_overshooting_expression_blend_saturates() {
        let max = f32::MAX;
        let a = LengthPercentage::min([lp(100.0, 0.0), lp(0.0, 0.5)]) + lp(-max, -max);
        let b = lp(max, max);
        for t in [1.5_f32, -0.5, 3.0, 0.5, 0.25] {
            let blend = a.interpolate(&b, t);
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
        let huge = (LengthPercentage::min([lp(1.0, 0.0), lp(0.0, 1.0)])).scaled(max);
        let blend = huge.interpolate(&lp(0.0, 0.0), -2.0);
        let (_, terms) = blend.split();
        assert_eq!(terms[0].0, max, "a coefficient past f32");
        assert!(!lp(max, 0.0).shifted(&lp(max, 0.0), 1.0).is_finite());
    }

    #[test]
    fn affine_blends_stay_affine_and_allocation_free() {
        let blend = lp(0.0, 0.0).interpolate(&lp(10.0, 1.0), 0.25);
        assert_eq!(blend.as_offset(), Some(Offset::new(2.5, 0.25)));
    }

    /// A resize mid-blend re-evaluates both ends' `min()`, rather than
    /// blending numbers resolved at the old size.
    #[test]
    fn a_mixed_blend_resolves_each_end_at_the_current_reference() {
        let a = LengthPercentage::min([lp(100.0, 0.0), lp(0.0, 0.5)]);
        let b = lp(0.0, 1.0);
        let mid = a.interpolate(&b, 0.5);
        for reference in [50.0, 100.0, 400.0, 1000.0] {
            let expected = 0.5 * a.resolve(reference) + 0.5 * b.resolve(reference);
            assert!(
                (mid.resolve(reference) - expected).abs() < 1e-4,
                "{reference}"
            );
        }
    }

    #[test]
    fn the_ends_of_a_blend_are_returned_unchanged() {
        let a = LengthPercentage::min([lp(100.0, 0.0), lp(0.0, 0.5)]);
        let b = lp(3.0, 0.2);
        assert_eq!(a.interpolate(&b, 0.0), a);
        assert_eq!(a.interpolate(&b, 1.0), b);
    }

    /// Retargeting back and forth between the same expressions, as a
    /// transition interrupted every frame does (`from = from.blend(to, p)`),
    /// never grows the value, and never changes its result.
    #[test]
    fn repeated_retargeting_does_not_grow_the_expression() {
        let a = LengthPercentage::min([lp(100.0, 0.0), lp(0.0, 0.5)]);
        let b = LengthPercentage::max([lp(20.0, 0.0), lp(0.0, 0.25)]);
        let mut pose = a.clone();
        let mut expected_a = 1.0_f64;
        for frame in 0..1000 {
            let (target, p) = if frame % 2 == 0 { (&b, 0.1) } else { (&a, 0.3) };
            pose = pose.interpolate(target, p);
            // Track the weight on `a` exactly, in f64, to check the result.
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
            assert!(
                (f64::from(pose.resolve(reference)) - expected).abs() < 1e-3,
                "{reference}: {} vs {expected}",
                pose.resolve(reference)
            );
        }
    }

    #[test]
    fn parts_report_lengths_and_percentages() {
        assert!(lp(1.0, 0.0).has_length() && !lp(1.0, 0.0).has_percentage());
        assert!(lp(0.0, 0.5).has_percentage() && !lp(0.0, 0.5).has_length());
        let m = LengthPercentage::min([lp(1.0, 0.0), lp(0.0, 0.5)]);
        assert!(m.has_length() && m.has_percentage());
    }

    mod structured {
        use super::*;
        use crate::testing::FrameClock;
        use crate::{SpringParams, key};
        use std::time::Duration;

        fn spring(bounce: f32) -> Curve {
            Curve::spring(SpringParams::new(bounce, Duration::from_millis(400)))
        }

        fn mixed(px: f32) -> LengthPercentage {
            LengthPercentage::min([lp(px, 0.0), lp(0.0, 0.5)])
        }

        /// Value and velocity of `handle` at the reference, by central
        /// difference over one frame either side being impossible, by the
        /// value now and after one more frame.
        fn at(handle: &Anim<LengthPercentage>, reference: f32) -> f32 {
            handle.get().resolve(reference)
        }

        /// R4.3: a retarget to another shape keeps the resolved value and
        /// its velocity continuous: the only new terms enter at 0, at rest.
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
            let h = std::time::Duration::from_micros(500);
            let mut now = clock.now();
            let before = at(&handle, reference);
            now += h;
            let _ = m.tick(now);
            let here = at(&handle, reference);
            let handle = m.to(k, &curve, mixed(40.0));
            assert_eq!(
                at(&handle, reference),
                here,
                "position continuous at the retarget"
            );
            now += h;
            let _ = m.tick(now);
            let after = at(&handle, reference);
            // Velocity: the half-millisecond steps either side agree to the
            // acceleration's share.
            let (v0, v1) = (here - before, after - here);
            assert!((v1 - v0).abs() < 0.02 * v0.abs(), "{v0} then {v1}");
        }

        /// R4.4: back and forth between two shapes never grows the state
        /// beyond their union; once settled it is exactly the target's.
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
            let union = a.node_count() + b.node_count();
            assert!(most <= union, "{most} nodes, union {union}");
            let (handle, _) = m.structured(k, &curve, b.clone());
            let _ = clock.run_until_settled();
            let (_, shared) = m.structured(k, &curve, b.clone());
            assert_eq!(shared.published.load().state.node_count(), b.node_count());
            for reference in [0.0, 50.0, 300.0] {
                assert_eq!(handle.get().resolve(reference), b.resolve(reference));
            }
        }

        /// R4.4: ever-new shapes every frame stay within the settle-time
        /// bound: nodes leave exactly when their coefficient rests at 0.
        #[test]
        fn ever_new_shapes_stay_within_the_settle_bound() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let curve = spring(0.0);
            let mut most = 0;
            for frame in 0..240 {
                // A new structure each frame: min() of ever more operands with
                // distinct fractions so it does not constant-fold away.
                let operands = 2 + frame % 5;
                let target = LengthPercentage::min(
                    (0..operands).map(|i| lp(i as f32 * 3.0 + frame as f32, 0.1 * (i + 1) as f32)),
                );
                let (_, shared) = m.structured(k, &curve, target);
                most = most.max(shared.published.load().state.node_count());
                let _ = clock.run(1);
            }
            // Five structures recur; however long it runs, the state holds
            // at most one node per structure seen within a settle time.
            assert!(most <= 5, "{most}");
        }

        /// Every frame's resolved value is the expression over leaves that
        /// each move as an independent spring of the same curve would.
        #[test]
        fn every_leaf_moves_as_its_own_spring() {
            use crate::spring::Spring;
            let params = SpringParams::new(0.4, Duration::from_millis(300));
            let curve = Curve::spring(params);
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let start = LengthPercentage::max([lp(10.0, 0.0), lp(0.0, 0.2)]) + lp(1.0, 0.1);
            let goal = LengthPercentage::max([lp(60.0, 0.0), lp(-5.0, 0.6)]) + lp(-3.0, 0.4);
            let _ = m.to(k, &curve, start);
            let _ = clock.run(1);
            let handle = m.to(k, &curve, goal);
            let mut leaves = [
                (1.0, -3.0),
                (0.1, 0.4),
                (10.0, 60.0),
                (0.0, 0.0),
                (0.0, -5.0),
                (0.2, 0.6),
            ]
            .map(|(from, to)| {
                let mut spring = Spring::new(params, from);
                spring.set_target(to);
                spring
            });
            let dt = crate::testing::FRAME.as_secs_f32();
            // The engine's clock restarts on the first frame after a rest.
            let _ = clock.run(1);
            for _ in 0..90 {
                let _ = clock.run(1);
                for spring in &mut leaves {
                    spring.tick(dt);
                    if spring.is_settled() {
                        spring.snap();
                    }
                }
                let [px, fraction, a_px, a_fr, b_px, b_fr] = leaves.map(|s| s.position());
                for reference in [20.0, 200.0] {
                    let expected = px
                        + fraction * reference
                        + (a_px + a_fr * reference).max(b_px + b_fr * reference);
                    let drawn = handle.get().resolve(reference);
                    assert!(
                        (drawn - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                        "{drawn} vs {expected}"
                    );
                }
            }
        }

        /// R4.5: where `min` changes branch the resolved velocity jumps by
        /// the difference of the leaf velocities; the position does not.
        #[test]
        fn a_branch_change_jumps_in_velocity_only() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let curve = Curve::ease(crate::Easing::Linear, Duration::from_secs(1));
            // At reference 100 px: a moves 0 → 100 px, b stays 50% (50 px);
            // min(a, b) follows a, then holds at b.
            let _ = m.to(
                k,
                &curve,
                LengthPercentage::min([lp(0.0, 0.0), lp(0.0, 0.5)]),
            );
            let _ = clock.run(1);
            let handle = m.to(
                k,
                &curve,
                LengthPercentage::min([lp(100.0, 0.0), lp(0.0, 0.5)]),
            );
            let mut values = Vec::new();
            for _ in 0..62 {
                let _ = clock.run(1);
                values.push(handle.get().resolve(100.0));
            }
            let steps: Vec<f32> = values.windows(2).map(|w| w[1] - w[0]).collect();
            let largest_jump = values
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0, f32::max);
            assert!(largest_jump < 2.0, "position continuous: {largest_jump}");
            assert!(steps.iter().any(|s| *s > 1.5), "follows a: {steps:?}");
            assert!(
                steps.iter().rev().take(5).all(|s| *s == 0.0),
                "then holds at b: {steps:?}"
            );
        }

        /// Review finding 4: a changed curve with the same target reaches
        /// the leaves, as it does a scalar track.
        #[test]
        fn a_curve_change_alone_reaches_the_leaves() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let (ks, kl) = (key!(), key!());
            let slow = Curve::ease(crate::Easing::Linear, Duration::from_secs(10));
            let fast = Curve::ease(crate::Easing::Linear, Duration::from_millis(1));
            let _ = m.to(ks, &slow, 0.0_f32);
            let _ = m.to(kl, &slow, lp(0.0, 0.0));
            let _ = clock.run(1);
            let scalar = m.to(ks, &slow, 100.0_f32);
            let length = m.to(kl, &slow, lp(100.0, 0.0));
            let _ = clock.run(3);
            let scalar = {
                let _ = scalar;
                m.to(ks, &fast, 100.0_f32)
            };
            let length = {
                let _ = length;
                m.to(kl, &fast, lp(100.0, 0.0))
            };
            let _ = clock.run(3);
            assert_eq!(scalar.get(), 100.0);
            assert_eq!(length.get().resolve(0.0), 100.0);
        }
    }
}
