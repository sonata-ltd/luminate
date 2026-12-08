//! Gradient-specific `<length-percentage>` helpers: shared CSS fix-up prefix
//! maxima, symbolic stop ordering, and cycle-expansion motion transfer.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use crate::structured::{Leaf, Leaves, Reader};
use crate::values::length_percentage::{
    Node, NodeState, Operator, State as LpState, StateRef, max_nan, mix, mix_u64,
};
use crate::values::{LengthPercentage, Offset};

/// Cached per-prefix properties of [`PrefixValues`] up to and including an
/// operand index.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrefixSummary {
    pub(crate) finite: bool,
    pub(crate) has_nan: bool,
    pub(crate) has_px: bool,
    pub(crate) has_pct: bool,
    pub(crate) node_count: usize,
    pub(crate) max_depth: u16,
    pub(crate) tree_units_upper: u32,
    pub(crate) operands_hash: u64,
}

type PrefixCache = ((u64, bool), Vec<f64>);

/// All specified positions of one gradient in CSS fix-up order. Every
/// prefix uses the same operands. A resolution at a new line length
/// computes all of its maxima in one pass.
#[derive(Debug)]
pub(crate) struct PrefixValues {
    pub(crate) operands: Vec<LengthPercentage>,
    summaries: Vec<PrefixSummary>,
    pub(crate) bound: bool,
    resolved: Mutex<Option<PrefixCache>>,
}

impl PrefixValues {
    pub(crate) fn bound(operands: Vec<LengthPercentage>) -> Arc<Self> {
        Self::new(operands, true)
    }

    pub(crate) fn snapshot(operands: Vec<LengthPercentage>) -> Arc<Self> {
        Self::new(operands, false)
    }

    fn new(operands: Vec<LengthPercentage>, bound: bool) -> Arc<Self> {
        let mut summary = PrefixSummary {
            finite: true,
            has_nan: false,
            has_px: false,
            has_pct: false,
            node_count: 0,
            max_depth: 0,
            tree_units_upper: 0,
            operands_hash: 0,
        };
        let summaries = operands
            .iter()
            .map(|value| {
                let (px, pct) = value.parts();
                summary.finite &= value.is_finite();
                summary.has_nan |= value.has_nan();
                summary.has_px |= px;
                summary.has_pct |= pct;
                summary.node_count = summary.node_count.saturating_add(value.node_count());
                summary.max_depth = summary.max_depth.max(value.depth());
                summary.tree_units_upper = summary
                    .tree_units_upper
                    .saturating_add(value.tree_units_upper());
                summary.operands_hash = mix_u64(summary.operands_hash, value.struct_hash());
                summary
            })
            .collect();
        Arc::new(Self {
            operands,
            summaries,
            bound,
            resolved: Mutex::new(None),
        })
    }

    pub(crate) fn summary(&self, index: usize) -> Option<PrefixSummary> {
        self.summaries.get(index).copied()
    }

    pub(crate) fn operands_up_to(&self, index: usize) -> &[LengthPercentage] {
        self.operands.get(..=index).unwrap_or(&[])
    }

    pub(crate) fn maximum(self: &Arc<Self>, index: usize) -> LengthPercentage {
        LengthPercentage::from_prefix(Prefix {
            values: Arc::clone(self),
            index,
        })
    }

    pub(crate) fn resolve<const WIDE: bool>(&self, index: usize, reference: f64) -> f64 {
        if index >= self.operands.len() {
            return f64::NAN;
        }
        let mut cache = self.resolved.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((key, values)) = &*cache
            && *key == (reference.to_bits(), WIDE)
        {
            return values.get(index).copied().unwrap_or(f64::NAN);
        }
        let mut largest: Option<f64> = None;
        let values: Vec<_> = self
            .operands
            .iter()
            .map(|at| {
                let value = at.evaluate::<WIDE>(reference);
                let next = match largest {
                    None => value,
                    Some(previous) => max_nan(previous, value),
                };
                largest = Some(next);
                next
            })
            .collect();
        let value = values.get(index).copied().unwrap_or(f64::NAN);
        *cache = Some(((reference.to_bits(), WIDE), values));
        value
    }
}

/// Reference to the running maximum of `values.operands[..=index]`.
#[derive(Debug, Clone)]
pub(crate) struct Prefix {
    pub(crate) values: Arc<PrefixValues>,
    pub(crate) index: usize,
}

impl Prefix {
    /// Whether two bound prefixes point at the same shared operand table and
    /// slot (used when pairing live animation tracks).
    pub(crate) fn same_binding(&self, other: &Self) -> bool {
        self.index == other.index && Arc::ptr_eq(&self.values, &other.values)
    }
}

impl PartialEq for Prefix {
    fn eq(&self, other: &Self) -> bool {
        if self.index != other.index {
            return false;
        }
        let (Some(sa), Some(sb)) = (
            self.values.summary(self.index),
            other.values.summary(other.index),
        ) else {
            return false;
        };
        if sa.has_nan || sb.has_nan {
            return false;
        }
        if Arc::ptr_eq(&self.values, &other.values) {
            return true;
        }
        let (Some(a), Some(b)) = (
            self.values.operands.get(..=self.index),
            other.values.operands.get(..=other.index),
        ) else {
            return false;
        };
        a == b
    }
}

/// An affine value or one comparison of at most three affine values.
/// Duplicating one of these into a later stop costs constant space.
pub(super) fn small_position(value: &LengthPercentage) -> bool {
    let (_, terms) = value.split();
    match terms {
        [] => true,
        [(_, node)] => {
            let operands = node.children();
            !operands.is_empty()
                && operands.len() <= 3
                && operands.iter().all(|at| at.as_offset().is_some())
        }
        _ => false,
    }
}

/// An affine value equal to `value` on non-negative reference lengths, when
/// its comparisons can be decided symbolically. Used only to order gradient
/// stops: the authored operands themselves still animate.
pub(super) fn ordering_offset(value: &LengthPercentage) -> Option<Offset> {
    if value.depth() <= 1 {
        ordering_offset_inner(value, &mut None)
    } else {
        ordering_offset_inner(value, &mut Some(HashMap::new()))
    }
}

fn ordering_offset_inner(
    value: &LengthPercentage,
    memo: &mut Option<HashMap<usize, Option<Offset>>>,
) -> Option<Offset> {
    if let Some(offset) = value.as_offset() {
        return offset.is_finite().then_some(offset);
    }
    if let Some(id) = value.dag_id()
        && let Some(cache) = memo.as_ref()
        && let Some(&cached) = cache.get(&id)
    {
        return cached;
    }
    let result = (|| {
        let (affine, terms) = value.split();
        let [(1.0, node)] = terms else { return None };
        if affine != Offset::ZERO {
            return None;
        }
        let max = |a: Offset, b| Some(if a.cmp_on_line(b)?.is_ge() { a } else { b });
        let min = |a: Offset, b| Some(if a.cmp_on_line(b)?.is_le() { a } else { b });
        let children = node.children();
        let first = ordering_offset_inner(children.first()?, memo)?;
        match node {
            Node::Prefix(_) => None,
            Node::Min(_) => children[1..].iter().try_fold(first, |a, child| {
                min(a, ordering_offset_inner(child, memo)?)
            }),
            Node::Max(_) => children[1..].iter().try_fold(first, |a, child| {
                max(a, ordering_offset_inner(child, memo)?)
            }),
            Node::Clamp(_) => {
                let mid = ordering_offset_inner(children.get(1)?, memo)?;
                let high = ordering_offset_inner(children.get(2)?, memo)?;
                max(first, min(mid, high)?)
            }
        }
    })();
    if let Some(id) = value.dag_id()
        && let Some(cache) = memo.as_mut()
    {
        let _ = cache.insert(id, result);
    }
    result
}

/// Replaces the gradient's generated prefix operand table on `value`.
/// Generated prefixes remain top-level terms under interpolation and period
/// shifts.
pub(super) fn map_prefixes(
    value: &LengthPercentage,
    mut map: impl FnMut(&Arc<PrefixValues>) -> Option<Arc<PrefixValues>>,
) -> LengthPercentage {
    let (affine, terms) = value.split();
    if terms.is_empty() {
        return value.clone();
    }
    let mut updated: Option<Vec<(f32, Node)>> = None;
    for (i, (_, node)) in terms.iter().enumerate() {
        if let Node::Prefix(prefix) = node
            && let Some(values) = map(&prefix.values)
        {
            let terms = updated.get_or_insert_with(|| terms.to_vec());
            terms[i].1 = Node::Prefix(Prefix {
                values,
                index: prefix.index,
            });
        }
    }
    updated.map_or_else(
        || value.clone(),
        |terms| LengthPercentage::from_parts_unchecked(affine, terms),
    )
}

/// Highest operand index referenced from `bank` in `state`, if any.
pub(super) fn last_prefix_operand(state: &LpState, bank: &Arc<PrefixValues>) -> Option<usize> {
    state
        .root_nodes()
        .iter()
        .filter_map(|node| match &node.operator {
            Operator::Prefix(p) if Arc::ptr_eq(&p.values, bank) => Some(p.index),
            _ => None,
        })
        .max()
}

/// Sets the pixel leaf (at rest where it is) moving at `velocity`.
pub(super) fn move_px(state: &LpState, velocity: f32, leaves: &mut Leaves<'_>) {
    let position = leaves.value(state.px);
    leaves.reseat(state.px, position, velocity, position);
}

/// Gives `copy` — a resting state of `source` shifted `turns` periods
/// (`last − first`) on, as [`LengthPercentage::shifted`] forms it (a stop
/// or hint copied for a common cycle) — the motion that sum has: every leaf,
/// the affine ones and every `min`/`max`/`clamp` node's coefficient and
/// operands, moves as the sum of the corresponding leaves' motions, formed
/// as [`LengthPercentage`]'s arithmetic forms the value (equal nodes merged,
/// zero weights dropped), so the copy shows continuity in position and
/// velocity (R4.3).
///
/// `false`, `copy` left at rest, when a velocity is past `f32`: the motion
/// is not representable.
#[must_use]
pub(super) fn copy_motion(
    source: &LpState,
    copy: &LpState,
    leaves: &mut Leaves<'_>,
    turns: f32,
    first: &LpState,
    last: &LpState,
) -> bool {
    let period =
        Moving::of(last.as_ref(), leaves).combine(1.0, &Moving::of(first.as_ref(), leaves), -1.0);
    let shifted = Moving::of(source.as_ref(), leaves).combine(1.0, &period, turns);
    shifted.apply(copy, leaves)
}

/// Gives `mid` (a resting state at the midpoint of `a` and `b`) the
/// midpoint's motion, leaf by leaf as [`copy_motion`]: the midpoint is
/// `½·a + ½·b`, as `Interpolate` forms it. `false`, `mid` left at rest,
/// as there.
#[must_use]
pub(super) fn mean_motion(
    a: &LpState,
    b: &LpState,
    mid: &LpState,
    leaves: &mut Leaves<'_>,
) -> bool {
    let a = Moving::of(a.as_ref(), leaves);
    let b = Moving::of(b.as_ref(), leaves);
    a.combine(0.5, &b, 0.5).apply(mid, leaves)
}

/// A reader of the leaves' current values.
struct Now<'a, 'b>(&'a Leaves<'b>);

impl Reader for Now<'_, '_> {
    fn at(&self, leaf: Leaf) -> f32 {
        self.0.value(leaf)
    }

    fn at_declaration(&self, leaf: Leaf) -> bool {
        self.0.rests_at_declaration(leaf)
    }

    fn clock(&self) -> u64 {
        self.0.clock
    }
}

/// Reference to a [`NodeState`] inside a specific [`LpState`].
#[derive(Debug, Clone, Copy)]
struct NodeSource<'a> {
    owner: StateRef<'a>,
    node: &'a NodeState,
}

/// A length's value with its motion, in [`LengthPercentage`]'s canonical
/// shape: what `combine` does to values, done to `(value, velocity)` pairs,
/// so a state made from the combined value can be given the combined
/// motion leaf by leaf.
#[derive(Debug, Clone)]
struct Moving<'a> {
    /// Pixels and fraction, each `(value, velocity)`.
    px: (f32, f32),
    fraction: (f32, f32),
    terms: Vec<MovingTerm<'a>>,
}

#[derive(Debug, Clone)]
struct MovingTerm<'a> {
    /// The node's value (what `combine` compares).
    node: Node,
    /// Its weight and the weight's velocity.
    weight: (f32, f32),
    /// The operand states it came from, each with the weight it brought:
    /// a merged node's operands move as their weighted mean.
    sources: Vec<(f32, NodeSource<'a>)>,
}

impl<'a> Moving<'a> {
    fn zero() -> Self {
        Self {
            px: (0.0, 0.0),
            fraction: (0.0, 0.0),
            terms: Vec::new(),
        }
    }

    fn of(state: StateRef<'a>, leaves: &Leaves<'_>) -> Self {
        let pair = |leaf| (leaves.value(leaf), leaves.velocity(leaf));
        let nodes = state.nodes();
        let terms = if nodes.is_empty() {
            Vec::new()
        } else {
            let reader = Now(leaves);
            let mut read = state.read_dag(&reader);
            nodes
                .iter()
                .map(|node| MovingTerm {
                    node: read.read_node(node),
                    weight: pair(node.coefficient),
                    sources: vec![(
                        leaves.value(node.coefficient),
                        NodeSource { owner: state, node },
                    )],
                })
                .collect()
        };
        Self {
            px: pair(state.px()),
            fraction: pair(state.fraction()),
            terms,
        }
    }

    /// `a·self + b·other`, exactly as `LengthPercentage::combine` (in
    /// `f64`, rounded once, so the value's nodes and these match).
    fn combine(&self, a: f32, other: &Self, b: f32) -> Self {
        let pair = |x: (f32, f32), y: (f32, f32)| (mix(x.0, a, y.0, b), mix(x.1, a, y.1, b));
        let mut terms: Vec<(MovingTerm<'a>, [f64; 2])> = Vec::new();
        let mut add = |k: f32, term: &MovingTerm<'a>| {
            let k = f64::from(k);
            let scaled = |w: f32| (f64::from(w) * k) as f32;
            let weight = [f64::from(term.weight.0) * k, f64::from(term.weight.1) * k];
            let sources = term.sources.iter().map(|&(w, s)| (scaled(w), s));
            if let Some((existing, sum)) = terms
                .iter_mut()
                .find(|(t, _)| t.node.same_for_combine(&term.node))
            {
                sum[0] += weight[0];
                sum[1] += weight[1];
                existing.sources.extend(sources);
            } else {
                terms.push((
                    MovingTerm {
                        node: term.node.clone(),
                        weight: (0.0, 0.0),
                        sources: sources.collect(),
                    },
                    weight,
                ));
            }
        };
        for term in &self.terms {
            add(a, term);
        }
        for term in &other.terms {
            add(b, term);
        }
        let terms = terms
            .into_iter()
            .map(|(mut term, sum)| {
                term.weight = (sum[0] as f32, sum[1] as f32);
                term
            })
            .filter(|term| term.weight.0 != 0.0)
            .collect();
        Self {
            px: pair(self.px, other.px),
            fraction: pair(self.fraction, other.fraction),
            terms,
        }
    }

    /// Reseats `state` (made at rest from this value) with this motion:
    /// positions kept, velocities this one's. A state whose shape does not
    /// match (it cannot, made from the same value) is left at rest.
    ///
    /// Every velocity is formed first; if one is past `f32` (or not a
    /// number), nothing is reseated and `false` is returned.
    fn apply(&self, state: &LpState, leaves: &mut Leaves<'_>) -> bool {
        let mut plan = Vec::new();
        let mut visited = vec![false; state.entry_count()];
        self.plan(state.as_ref(), leaves, &mut plan, &mut visited);
        if !plan.iter().all(|(_, velocity)| velocity.is_finite()) {
            return false;
        }
        for (leaf, velocity) in plan {
            let position = leaves.value(leaf);
            leaves.reseat(leaf, position, velocity, position);
        }
        true
    }

    /// The velocity each leaf of `state` takes, into `out`.
    fn plan(
        &self,
        state: StateRef<'_>,
        leaves: &Leaves<'_>,
        out: &mut Vec<(Leaf, f32)>,
        visited: &mut [bool],
    ) {
        if let Some(idx) = state.entry_index() {
            if visited[idx as usize] {
                return;
            }
            visited[idx as usize] = true;
        }
        out.push((state.px(), self.px.1));
        out.push((state.fraction(), self.fraction.1));
        let nodes = state.nodes();
        if nodes.len() != self.terms.len() {
            return;
        }
        for (node, term) in nodes.iter().zip(&self.terms) {
            out.push((node.coefficient, term.weight.1));
            let total: f64 = term.sources.iter().map(|(w, _)| f64::from(*w)).sum();
            for (o, &operand_idx) in state.operands(node).iter().enumerate() {
                if visited[operand_idx as usize] {
                    continue;
                }
                let mut mean = Moving::zero();
                let mut first = true;
                for &(w, source) in &term.sources {
                    let share = if total == 0.0 {
                        1.0 / term.sources.len() as f32
                    } else {
                        (f64::from(w) / total) as f32
                    };
                    let Some(&their_idx) = source.owner.operands(source.node).get(o) else {
                        continue;
                    };
                    let moving = Moving::of(source.owner.operand(their_idx), leaves);
                    mean = if first {
                        first = false;
                        Moving::zero().combine(0.0, &moving, share)
                    } else {
                        mean.combine(1.0, &moving, share)
                    };
                }
                mean.plan(state.operand(operand_idx), leaves, out, visited);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_summary_tree_units_upper_matches_naive_fold() {
        let a = LengthPercentage::px(10.0);
        let b = LengthPercentage::min([
            LengthPercentage::px(4.0),
            LengthPercentage::fraction(0.2),
            LengthPercentage::px(8.0) + LengthPercentage::fraction(0.1),
            LengthPercentage::px(12.0),
        ]);
        let c = LengthPercentage::clamp(
            LengthPercentage::px(0.0),
            LengthPercentage::max([LengthPercentage::px(5.0), LengthPercentage::fraction(0.5)]),
            LengthPercentage::fraction(0.9),
        );
        let d = LengthPercentage::fraction(0.75);
        let operands = vec![a, b, c, d];

        let bound = PrefixValues::bound(operands.clone());
        let snapshot = PrefixValues::snapshot(operands.clone());

        for i in 0..operands.len() {
            let naive_sum: u32 = operands[..=i]
                .iter()
                .fold(0_u32, |acc, v| acc.saturating_add(v.tree_units_upper()));
            assert_eq!(bound.summary(i).unwrap().tree_units_upper, naive_sum);
            assert_eq!(snapshot.summary(i).unwrap().tree_units_upper, naive_sum);

            // Bound prefix counts as 1 unit (shared tracks); unbound snapshot
            // counts `1 + sum(operands[..=i])`.
            assert_eq!(bound.maximum(i).tree_units_upper(), 1);
            assert_eq!(
                snapshot.maximum(i).tree_units_upper(),
                1_u32.saturating_add(naive_sum)
            );
        }
    }
}
