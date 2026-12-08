//! `<length-percentage>`: an affine `calc(px + %)`, or an expression with
//! `min()`, `max()` and `clamp()`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{Length, Offset};
use crate::gradient::prefix::Prefix;
use crate::structured::{Leaf, Leaves, Reader, Structure};
use crate::{Anim, Curve, Motion, MotionKey, Target};

/// Maximum nesting depth of a [`LengthPercentage`] comparison expression.
///
/// Deeper expressions collapse to an invalid `NaN` value
/// ([`LengthPercentage::is_finite`] is `false`), bounding evaluation and
/// structural traversal depth.
pub const MAX_CALC_DEPTH: usize = 64;

/// Maximum number of unique expression terms and affine operands in a
/// [`LengthPercentage`] comparison expression.
///
/// Larger expressions collapse to an invalid `NaN` value
/// ([`LengthPercentage::is_finite`] is `false`), bounding evaluation,
/// equality checks, and animation track allocation. Shared sub-expressions
/// in a DAG are counted once.
pub const MAX_CALC_NODES: usize = 1024;

/// Safety cap on DAG sub-expression entries created when forking shared
/// animation state during retargeting.
const MAX_STATE_ENTRIES: usize = MAX_CALC_NODES * 2;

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
#[derive(Debug, Clone)]
pub struct LengthPercentage(Repr);

#[derive(Debug, Clone)]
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
    finite: bool,
    has_nan: bool,
    has_px: bool,
    has_pct: bool,
    /// Saturating upper bound on expanded tree units (`terms + affine operands`).
    /// When `<= MAX_CALC_NODES`, unique DAG unit counting is skipped in O(1).
    tree_units_upper: u32,
    /// Cached bottom-up structural hash (bound [`Node::Prefix`] tables hashed
    /// by binding pointer + index; all other nodes hashed structurally).
    struct_hash: u64,
    terms: Vec<(f32, Node)>,
}

const HASH_MUL: u64 = 0x517c_c1b7_2722_0a95;
const TAG_AFFINE: u64 = 0x1001;
const TAG_CALC: u64 = 0x2002;
const TAG_MIN: u64 = 0x3003;
const TAG_MAX: u64 = 0x4004;
const TAG_CLAMP: u64 = 0x5005;
const TAG_BOUND_PREFIX: u64 = 0x6006;
const TAG_UNBOUND_PREFIX: u64 = 0x7007;

#[inline]
pub(crate) const fn mix_u64(acc: u64, value: u64) -> u64 {
    let mut x = acc.rotate_left(5) ^ value;
    x = x.wrapping_mul(HASH_MUL);
    x ^ (x >> 32)
}

#[inline]
fn offset_bits(offset: Offset) -> u64 {
    (u64::from(canonical_f32_bits(offset.px)) << 32)
        | u64::from(canonical_f32_bits(offset.fraction))
}

#[inline]
fn calc_ptr(calc: &Arc<Calc>) -> usize {
    Arc::as_ptr(calc).addr()
}

#[inline]
fn offset_has_nan(offset: Offset) -> bool {
    offset.px.is_nan() || offset.fraction.is_nan()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NodeKey {
    Min(usize),
    Max(usize),
    Clamp(usize),
    Prefix(usize, usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum OperandBucket {
    Affine(u32, u32),
    CalcHash(u64),
}

enum BucketIndices {
    One(usize),
    Many(Vec<usize>),
}

impl BucketIndices {
    fn contains_match(
        &self,
        out: &[LengthPercentage],
        item: &LengthPercentage,
        memo: &mut Option<HashSet<(usize, usize)>>,
    ) -> bool {
        match self {
            Self::One(idx) => lp_eq::<true>(&out[*idx], item, memo),
            Self::Many(indices) => indices
                .iter()
                .any(|&idx| lp_eq::<true>(&out[idx], item, memo)),
        }
    }

    fn push(&mut self, index: usize) {
        match self {
            Self::One(existing) => *self = Self::Many(vec![*existing, index]),
            Self::Many(indices) => indices.push(index),
        }
    }
}

#[inline]
fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0_f32.to_bits()
    } else {
        value.to_bits()
    }
}

fn operand_bucket(value: &LengthPercentage) -> OperandBucket {
    match &value.0 {
        Repr::Affine(offset) => OperandBucket::Affine(
            canonical_f32_bits(offset.px),
            canonical_f32_bits(offset.fraction),
        ),
        Repr::Calc(calc) => OperandBucket::CalcHash(calc.struct_hash),
    }
}

fn same_operand(a: &LengthPercentage, b: &LengthPercentage) -> bool {
    lp_eq::<true>(a, b, &mut None)
}

/// Deduplicates structurally identical operands in `min()` / `max()` while
/// preserving first-occurrence order, keeping distinct bound [`Node::Prefix`]
/// tables separate, and propagating `NaN`.
///
/// Returns `None` if the list is empty or any operand contains `NaN`.
fn dedup_operands(
    items: impl IntoIterator<Item = LengthPercentage>,
) -> Option<Vec<LengthPercentage>> {
    use std::collections::hash_map::Entry;

    let mut out: Vec<LengthPercentage> = Vec::new();
    let mut buckets: Option<HashMap<OperandBucket, BucketIndices>> = None;
    let mut memo: Option<HashSet<(usize, usize)>> = None;

    for item in items {
        if item.has_nan() {
            return None;
        }
        let is_new = if let Some(map) = &mut buckets {
            insert_bucket(map, &out, &item, &mut memo)
        } else if out.len() < 8 {
            !out.iter()
                .any(|existing| lp_eq::<true>(existing, &item, &mut memo))
        } else {
            let mut map: HashMap<OperandBucket, BucketIndices> =
                HashMap::with_capacity(out.len() + 1);
            for (idx, existing) in out.iter().enumerate() {
                match map.entry(operand_bucket(existing)) {
                    Entry::Vacant(slot) => {
                        let _ = slot.insert(BucketIndices::One(idx));
                    }
                    Entry::Occupied(mut slot) => slot.get_mut().push(idx),
                }
            }
            let inserted = insert_bucket(&mut map, &out, &item, &mut memo);
            buckets = Some(map);
            inserted
        };
        if is_new {
            out.push(item);
        }
    }
    (!out.is_empty()).then_some(out)
}

fn insert_bucket(
    map: &mut HashMap<OperandBucket, BucketIndices>,
    out: &[LengthPercentage],
    item: &LengthPercentage,
    memo: &mut Option<HashSet<(usize, usize)>>,
) -> bool {
    use std::collections::hash_map::Entry;

    let key = operand_bucket(item);
    match map.entry(key) {
        Entry::Vacant(slot) => {
            let _ = slot.insert(BucketIndices::One(out.len()));
            true
        }
        Entry::Occupied(mut slot) => {
            if matches!(key, OperandBucket::Affine(_, _))
                || slot.get().contains_match(out, item, memo)
            {
                false
            } else {
                slot.get_mut().push(out.len());
                true
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CalcSummary {
    depth: u16,
    finite: bool,
    has_nan: bool,
    has_px: bool,
    has_pct: bool,
    tree_units_upper: u32,
    struct_hash: u64,
}

impl CalcSummary {
    fn from_affine(affine: Offset) -> Self {
        Self {
            depth: 0,
            finite: affine.is_finite(),
            has_nan: offset_has_nan(affine),
            has_px: affine.px != 0.0,
            has_pct: affine.fraction != 0.0,
            tree_units_upper: 0,
            struct_hash: mix_u64(TAG_CALC, offset_bits(affine)),
        }
    }

    fn add_term(&mut self, weight: f32, node: NodeSummary) {
        self.depth = self.depth.max(node.depth);
        self.finite &= weight.is_finite() && node.finite;
        self.has_nan |= weight.is_nan() || node.has_nan;
        self.has_px |= node.has_px;
        self.has_pct |= node.has_pct;
        self.tree_units_upper = self.tree_units_upper.saturating_add(node.tree_units_upper);
        self.struct_hash = mix_u64(self.struct_hash, u64::from(canonical_f32_bits(weight)));
        self.struct_hash = mix_u64(self.struct_hash, node.struct_hash);
    }
}

impl Calc {
    fn new(affine: Offset, depth: u16, terms: Vec<(f32, Node)>) -> Self {
        let mut summary = CalcSummary::from_affine(affine);
        for (weight, node) in &terms {
            summary.add_term(*weight, node.summary());
        }
        let struct_hash = mix_u64(summary.struct_hash, terms.len() as u64);
        Self {
            affine,
            depth,
            finite: summary.finite,
            has_nan: summary.has_nan,
            has_px: summary.has_px,
            has_pct: summary.has_pct,
            tree_units_upper: summary.tree_units_upper,
            struct_hash,
            terms,
        }
    }

    fn from_summary(affine: Offset, summary: CalcSummary, terms: Vec<(f32, Node)>) -> Self {
        let struct_hash = mix_u64(summary.struct_hash, terms.len() as u64);
        Self {
            affine,
            depth: summary.depth,
            finite: summary.finite,
            has_nan: summary.has_nan,
            has_px: summary.has_px,
            has_pct: summary.has_pct,
            tree_units_upper: summary.tree_units_upper,
            struct_hash,
            terms,
        }
    }
}

/// Returns `true` when the DAG rooted at `terms` contains more than `limit`
/// unique expression terms and affine leaf operands.
fn dag_units_exceeds_limit(terms: &[(f32, Node)], limit: usize) -> bool {
    let mut seen_calcs: HashSet<usize> = HashSet::new();
    let mut seen_nodes: HashSet<NodeKey> = HashSet::new();
    let mut stack: Vec<&Node> = Vec::new();
    let mut units: usize = 0;

    for (_, node) in terms {
        units += 1;
        if units > limit {
            return true;
        }
        if seen_nodes.insert(node.key()) {
            stack.push(node);
        }
    }

    while let Some(node) = stack.pop() {
        for child in node.children() {
            match &child.0 {
                Repr::Affine(_) => {
                    units += 1;
                    if units > limit {
                        return true;
                    }
                }
                Repr::Calc(calc) => {
                    if seen_calcs.insert(calc_ptr(calc)) {
                        for (_, sub_node) in &calc.terms {
                            units += 1;
                            if units > limit {
                                return true;
                            }
                            if seen_nodes.insert(sub_node.key()) {
                                stack.push(sub_node);
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

impl PartialEq for LengthPercentage {
    fn eq(&self, other: &Self) -> bool {
        lp_eq::<false>(self, other, &mut None)
    }
}

fn lp_eq<const BOUND_IDENTITY: bool>(
    a: &LengthPercentage,
    b: &LengthPercentage,
    memo: &mut Option<HashSet<(usize, usize)>>,
) -> bool {
    match (&a.0, &b.0) {
        (Repr::Affine(a), Repr::Affine(b)) => a == b,
        (Repr::Calc(a), Repr::Calc(b)) => calc_eq::<BOUND_IDENTITY>(a, b, memo),
        _ => false,
    }
}

fn calc_eq<const BOUND_IDENTITY: bool>(
    a: &Arc<Calc>,
    b: &Arc<Calc>,
    memo: &mut Option<HashSet<(usize, usize)>>,
) -> bool {
    if a.has_nan || b.has_nan {
        return false;
    }
    if Arc::ptr_eq(a, b) {
        return true;
    }
    if BOUND_IDENTITY && a.struct_hash != b.struct_hash {
        return false;
    }
    if a.depth != b.depth || a.affine != b.affine || a.terms.len() != b.terms.len() {
        return false;
    }
    let pair = (calc_ptr(a), calc_ptr(b));
    if a.depth > 1 && memo.get_or_insert_with(HashSet::new).contains(&pair) {
        return true;
    }
    let matched = a
        .terms
        .iter()
        .zip(&b.terms)
        .all(|((wa, na), (wb, nb))| wa == wb && node_eq::<BOUND_IDENTITY>(na, nb, memo));
    if matched && a.depth > 1 {
        let _ = memo.get_or_insert_with(HashSet::new).insert(pair);
    }
    matched
}

fn prefix_eq<const BOUND_IDENTITY: bool>(
    a: &Prefix,
    b: &Prefix,
    memo: &mut Option<HashSet<(usize, usize)>>,
) -> bool {
    if a.index != b.index {
        return false;
    }
    let (Some(sa), Some(sb)) = (a.values.summary(a.index), b.values.summary(b.index)) else {
        return false;
    };
    if sa.has_nan || sb.has_nan {
        return false;
    }
    if BOUND_IDENTITY && sa.operands_hash != sb.operands_hash {
        return false;
    }
    if Arc::ptr_eq(&a.values, &b.values) {
        return true;
    }
    let (Some(ops_a), Some(ops_b)) = (
        a.values.operands.get(..=a.index),
        b.values.operands.get(..=b.index),
    ) else {
        return false;
    };
    ops_a
        .iter()
        .zip(ops_b.iter())
        .all(|(x, y)| lp_eq::<BOUND_IDENTITY>(x, y, memo))
}

fn node_eq<const BOUND_IDENTITY: bool>(
    a: &Node,
    b: &Node,
    memo: &mut Option<HashSet<(usize, usize)>>,
) -> bool {
    match (a, b) {
        (Node::Prefix(pa), Node::Prefix(pb)) => {
            if BOUND_IDENTITY && (pa.values.bound || pb.values.bound) {
                pa.values.bound
                    && pb.values.bound
                    && pa.same_binding(pb)
                    && pa.values.summary(pa.index).is_some_and(|s| !s.has_nan)
            } else {
                prefix_eq::<BOUND_IDENTITY>(pa, pb, memo)
            }
        }
        (Node::Min(a), Node::Min(b)) | (Node::Max(a), Node::Max(b)) => {
            if a.len() != b.len() {
                return false;
            }
            if Arc::ptr_eq(a, b) && !a.iter().any(LengthPercentage::has_nan) {
                return true;
            }
            a.iter()
                .zip(b.iter())
                .all(|(x, y)| lp_eq::<BOUND_IDENTITY>(x, y, memo))
        }
        (Node::Clamp(a), Node::Clamp(b)) => {
            if Arc::ptr_eq(a, b) && !a.iter().any(LengthPercentage::has_nan) {
                return true;
            }
            a.iter()
                .zip(b.iter())
                .all(|(x, y)| lp_eq::<BOUND_IDENTITY>(x, y, memo))
        }
        _ => false,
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

#[derive(Debug, Clone, Copy)]
struct NodeSummary {
    depth: u16,
    finite: bool,
    has_nan: bool,
    has_px: bool,
    has_pct: bool,
    tree_units_upper: u32,
    struct_hash: u64,
}

impl NodeSummary {
    fn from_children(children: &[LengthPercentage]) -> Self {
        let mut max_child_depth = 0_u16;
        let mut finite = !children.is_empty();
        let mut has_nan = false;
        let mut has_px = false;
        let mut has_pct = false;
        let mut tree_units_upper = 1_u32;
        let mut children_hash = mix_u64(0, children.len() as u64);
        for child in children {
            max_child_depth = max_child_depth.max(child.depth());
            finite &= child.is_finite();
            has_nan |= child.has_nan();
            let (px, pct) = child.parts();
            has_px |= px;
            has_pct |= pct;
            tree_units_upper = tree_units_upper.saturating_add(child.tree_units_upper());
            children_hash = mix_u64(children_hash, child.struct_hash());
        }
        Self {
            depth: max_child_depth.saturating_add(1),
            finite,
            has_nan,
            has_px,
            has_pct,
            tree_units_upper,
            struct_hash: children_hash,
        }
    }

    const fn with_tag(mut self, tag: u64) -> Self {
        self.struct_hash = mix_u64(tag, self.struct_hash);
        self
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Node {
    Prefix(Prefix),
    Min(Arc<[LengthPercentage]>),
    Max(Arc<[LengthPercentage]>),
    Clamp(Arc<[LengthPercentage; 3]>),
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        node_eq::<false>(self, other, &mut None)
    }
}

impl Node {
    fn key(&self) -> NodeKey {
        match self {
            Self::Min(items) => NodeKey::Min(Arc::as_ptr(items).cast::<()>().addr()),
            Self::Max(items) => NodeKey::Max(Arc::as_ptr(items).cast::<()>().addr()),
            Self::Clamp(items) => NodeKey::Clamp(Arc::as_ptr(items).cast::<()>().addr()),
            Self::Prefix(prefix) => {
                NodeKey::Prefix(Arc::as_ptr(&prefix.values).addr(), prefix.index)
            }
        }
    }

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

    fn summary(&self) -> NodeSummary {
        match self {
            Self::Prefix(p) => {
                let summary = p.values.summary(p.index);
                let struct_hash = if p.values.bound {
                    mix_u64(
                        mix_u64(TAG_BOUND_PREFIX, Arc::as_ptr(&p.values).addr() as u64),
                        p.index as u64,
                    )
                } else {
                    let operands_hash = summary.map_or(0, |s| s.operands_hash);
                    mix_u64(mix_u64(TAG_UNBOUND_PREFIX, p.index as u64), operands_hash)
                };
                let tree_units_upper = if p.values.bound {
                    1
                } else {
                    1_u32.saturating_add(summary.map_or(0, |s| s.tree_units_upper))
                };
                NodeSummary {
                    depth: summary.map_or(0, |s| s.max_depth).saturating_add(1),
                    finite: summary.is_some_and(|s| s.finite),
                    has_nan: summary.is_some_and(|s| s.has_nan),
                    has_px: summary.is_some_and(|s| s.has_px),
                    has_pct: summary.is_some_and(|s| s.has_pct),
                    tree_units_upper,
                    struct_hash,
                }
            }
            Self::Min(items) => NodeSummary::from_children(items).with_tag(TAG_MIN),
            Self::Max(items) => NodeSummary::from_children(items).with_tag(TAG_MAX),
            Self::Clamp(items) => NodeSummary::from_children(&**items).with_tag(TAG_CLAMP),
        }
    }

    /// Equality for merging linear-combination terms. Distinct live bound
    /// gradient prefix tables remain separate even if their initial operands
    /// coincide; all other nodes merge by value equality.
    pub(crate) fn same_for_combine(&self, other: &Self) -> bool {
        node_eq::<true>(self, other, &mut None)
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

#[inline]
fn evaluate_affine<const WIDE: bool>(offset: Offset, reference: f64) -> f64 {
    if WIDE {
        f64::from(offset.fraction).mul_add(reference, f64::from(offset.px))
    } else {
        f64::from(offset.resolve(reference as f32))
    }
}

fn evaluate_memo<const WIDE: bool>(
    value: &LengthPercentage,
    reference: f64,
    calc_cache: &mut HashMap<usize, f64>,
    node_cache: &mut HashMap<NodeKey, f64>,
) -> f64 {
    match &value.0 {
        Repr::Affine(offset) => evaluate_affine::<WIDE>(*offset, reference),
        Repr::Calc(calc) => evaluate_calc_memo::<WIDE>(calc, reference, calc_cache, node_cache),
    }
}

fn evaluate_calc_memo<const WIDE: bool>(
    calc: &Arc<Calc>,
    reference: f64,
    calc_cache: &mut HashMap<usize, f64>,
    node_cache: &mut HashMap<NodeKey, f64>,
) -> f64 {
    let ptr = calc_ptr(calc);
    if let Some(&cached) = calc_cache.get(&ptr) {
        return cached;
    }
    let result = calc.terms.iter().fold(
        evaluate_affine::<WIDE>(calc.affine, reference),
        |sum, (weight, node)| {
            let value = evaluate_node_memo::<WIDE>(node, reference, calc_cache, node_cache);
            if WIDE {
                f64::from(*weight).mul_add(value, sum)
            } else {
                f64::from(sum as f32 + *weight * value as f32)
            }
        },
    );
    let _ = calc_cache.insert(ptr, result);
    result
}

fn evaluate_node_memo<const WIDE: bool>(
    node: &Node,
    reference: f64,
    calc_cache: &mut HashMap<usize, f64>,
    node_cache: &mut HashMap<NodeKey, f64>,
) -> f64 {
    if let Node::Prefix(prefix) = node {
        return prefix.values.resolve::<WIDE>(prefix.index, reference);
    }
    let key = node.key();
    if let Some(&cached) = node_cache.get(&key) {
        return cached;
    }
    let value = match node {
        Node::Prefix(_) => unreachable!(),
        Node::Min(items) => items
            .iter()
            .map(|item| evaluate_memo::<WIDE>(item, reference, calc_cache, node_cache))
            .reduce(min_nan)
            .unwrap_or(f64::NAN),
        Node::Max(items) => items
            .iter()
            .map(|item| evaluate_memo::<WIDE>(item, reference, calc_cache, node_cache))
            .reduce(max_nan)
            .unwrap_or(f64::NAN),
        Node::Clamp(items) => {
            let [low, val, high] = &**items;
            max_nan(
                evaluate_memo::<WIDE>(low, reference, calc_cache, node_cache),
                min_nan(
                    evaluate_memo::<WIDE>(val, reference, calc_cache, node_cache),
                    evaluate_memo::<WIDE>(high, reference, calc_cache, node_cache),
                ),
            )
        }
    };
    let _ = node_cache.insert(key, value);
    value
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
        let Some(items) = dedup_operands(items) else {
            return Self::NAN;
        };
        Self::node(Node::Min(items.into()))
    }

    /// CSS `max(…)`; an empty list or an expression exceeding
    /// [`MAX_CALC_DEPTH`] or [`MAX_CALC_NODES`] is invalid, as for
    /// [`min`](Self::min).
    #[must_use]
    pub fn max(items: impl IntoIterator<Item = Self>) -> Self {
        let Some(items) = dedup_operands(items) else {
            return Self::NAN;
        };
        Self::node(Node::Max(items.into()))
    }

    /// CSS `clamp(low, value, high)`.
    #[must_use]
    pub fn clamp(low: Self, value: Self, high: Self) -> Self {
        if low.has_nan() || value.has_nan() || high.has_nan() {
            return Self::NAN;
        }
        if same_operand(&low, &value) && same_operand(&value, &high) {
            return low;
        }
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
        Self(Repr::Calc(Arc::new(Calc::new(
            Offset::ZERO,
            depth,
            vec![(1.0, Node::Prefix(prefix))],
        ))))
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
        if usize::from(depth) > MAX_CALC_DEPTH {
            return Self::NAN;
        }
        let calc = Calc::new(affine, depth, terms);
        if usize::try_from(calc.tree_units_upper).unwrap_or(usize::MAX) > MAX_CALC_NODES
            && dag_units_exceeds_limit(&calc.terms, MAX_CALC_NODES)
        {
            return Self::NAN;
        }
        Self(Repr::Calc(Arc::new(calc)))
    }

    pub(crate) fn from_parts_unchecked(affine: Offset, terms: Vec<(f32, Node)>) -> Self {
        if terms.is_empty() {
            return Self::affine(affine);
        }
        let depth = terms
            .iter()
            .map(|(_, node)| node.depth())
            .max()
            .unwrap_or(0);
        Self(Repr::Calc(Arc::new(Calc::new(affine, depth, terms))))
    }

    fn from_parts_with_summary(
        affine: Offset,
        summary: CalcSummary,
        terms: Vec<(f32, Node)>,
    ) -> Self {
        if terms.is_empty() {
            return Self::affine(affine);
        }
        Self(Repr::Calc(Arc::new(Calc::from_summary(
            affine, summary, terms,
        ))))
    }

    pub(crate) fn has_nan(&self) -> bool {
        match &self.0 {
            Repr::Affine(offset) => offset_has_nan(*offset),
            Repr::Calc(calc) => calc.has_nan,
        }
    }

    pub(crate) fn dag_id(&self) -> Option<usize> {
        match &self.0 {
            Repr::Affine(_) => None,
            Repr::Calc(calc) => Some(calc_ptr(calc)),
        }
    }

    pub(crate) fn struct_hash(&self) -> u64 {
        match &self.0 {
            Repr::Affine(offset) => mix_u64(TAG_AFFINE, offset_bits(*offset)),
            Repr::Calc(calc) => calc.struct_hash,
        }
    }

    fn node(node: Node) -> Self {
        let children = node.children();
        if children.is_empty() || children.iter().any(Self::has_nan) {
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
        let calc = Calc::new(Offset::ZERO, depth, vec![(1.0, node)]);
        if usize::try_from(calc.tree_units_upper).unwrap_or(usize::MAX) > MAX_CALC_NODES
            && dag_units_exceeds_limit(&calc.terms, MAX_CALC_NODES)
        {
            return Self::NAN;
        }
        Self(Repr::Calc(Arc::new(calc)))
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
        match &self.0 {
            Repr::Affine(offset) => evaluate_affine::<WIDE>(*offset, reference),
            Repr::Calc(calc) if calc.depth <= 1 => calc.terms.iter().fold(
                evaluate_affine::<WIDE>(calc.affine, reference),
                |sum, (weight, node)| {
                    let value = node.resolve::<WIDE>(reference);
                    if WIDE {
                        f64::from(*weight).mul_add(value, sum)
                    } else {
                        f64::from(sum as f32 + *weight * value as f32)
                    }
                },
            ),
            Repr::Calc(calc) => {
                let mut calc_cache = HashMap::new();
                let mut node_cache = HashMap::new();
                evaluate_calc_memo::<WIDE>(calc, reference, &mut calc_cache, &mut node_cache)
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

    /// Upper bound on tree units (affine leaves + comparison nodes), saturating.
    pub(crate) fn tree_units_upper(&self) -> u32 {
        match &self.0 {
            Repr::Affine(_) => 1,
            Repr::Calc(calc) => calc.tree_units_upper,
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

    /// How many unique expression nodes it holds, counting nested ones: how
    /// much work a [`resolve`](Self::resolve) does. `0` for an affine value.
    #[must_use]
    pub fn node_count(&self) -> usize {
        match &self.0 {
            Repr::Affine(_) => 0,
            Repr::Calc(calc) if calc.depth <= 1 => calc
                .terms
                .iter()
                .map(|(_, node)| {
                    1 + match node {
                        Node::Prefix(p) => p.values.summary(p.index).map_or(0, |s| s.node_count),
                        _ => 0,
                    }
                })
                .sum(),
            Repr::Calc(calc) => {
                let mut seen_calcs: HashSet<usize> = HashSet::new();
                let mut seen_nodes: HashSet<NodeKey> = HashSet::new();
                let mut stack: Vec<&Node> = Vec::new();
                let mut count: usize = 0;

                let _ = seen_calcs.insert(calc_ptr(calc));
                for (_, node) in &calc.terms {
                    if seen_nodes.insert(node.key()) {
                        count += 1;
                        if let Node::Prefix(p) = node {
                            count += p.values.summary(p.index).map_or(0, |s| s.node_count);
                        } else {
                            stack.push(node);
                        }
                    }
                }

                while let Some(node) = stack.pop() {
                    for child in node.children() {
                        if let Repr::Calc(sub) = &child.0
                            && seen_calcs.insert(calc_ptr(sub))
                        {
                            for (_, sub_node) in &sub.terms {
                                if seen_nodes.insert(sub_node.key()) {
                                    count += 1;
                                    if let Node::Prefix(p) = sub_node {
                                        count +=
                                            p.values.summary(p.index).map_or(0, |s| s.node_count);
                                    } else {
                                        stack.push(sub_node);
                                    }
                                }
                            }
                        }
                    }
                }
                count
            }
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

/// The leaves of a [`LengthPercentage`] animated leaf by leaf: the
/// affine part's pixels and fraction, and per node its coefficient and its
/// operands, stored in a compact DAG arena so shared sub-expressions share
/// animation tracks rather than expanding exponentially.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct State {
    pub(crate) px: Leaf,
    pub(crate) fraction: Leaf,
    /// `None` for affine values (zero heap allocation); `Some` holds the
    /// root's comparison terms and the arena of sub-expression states.
    dag: Option<Box<Dag>>,
}

#[derive(Debug, Clone, PartialEq, Default)]
struct Dag {
    root_nodes: Vec<NodeState>,
    /// Sub-expression states in strict bottom-up topological order: every
    /// operand index referenced by `entries[i].nodes` is strictly less than
    /// `i`, and every entry is reachable from `root_nodes`.
    entries: Vec<SubState>,
    /// Deduplicated operand index lists referenced by [`NodeState::operands`].
    operand_lists: Vec<Arc<[u32]>>,
}

#[derive(Debug, Clone, PartialEq)]
struct SubState {
    px: Leaf,
    fraction: Leaf,
    nodes: Vec<NodeState>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NodeState {
    pub(crate) coefficient: Leaf,
    pub(crate) operator: Operator,
    /// Index into [`Dag::operand_lists`], or `None` for bound prefixes that
    /// carry no DAG operands.
    pub(crate) operands: Option<u32>,
}

/// Memoised materialiser for a [`Dag`] read: each sub-expression entry and
/// each shared operand list is constructed at most once, preserving `Arc` and
/// [`NodeKey`] sharing in the returned [`LengthPercentage`].
pub(crate) struct ReadDag<'a> {
    dag: &'a Dag,
    entries: Vec<LengthPercentage>,
    slices: Vec<Option<(Arc<[LengthPercentage]>, NodeSummary)>>,
    clamps: HashMap<u32, (Arc<[LengthPercentage; 3]>, NodeSummary)>,
}

impl<'a> ReadDag<'a> {
    fn new(dag: &'a Dag, reader: &dyn Reader) -> Self {
        let mut read = Self {
            dag,
            entries: Vec::with_capacity(dag.entries.len()),
            slices: vec![None; dag.operand_lists.len()],
            clamps: HashMap::new(),
        };
        for entry in &dag.entries {
            let affine = Offset::new(reader.at(entry.px), reader.at(entry.fraction));
            let value = if entry.nodes.is_empty() {
                LengthPercentage::affine(affine)
            } else {
                let mut terms = Vec::with_capacity(entry.nodes.len());
                let mut summary = CalcSummary::from_affine(affine);
                for node in &entry.nodes {
                    let weight = reader.at(node.coefficient);
                    let (built_node, node_summary) = read.read_node_with_summary(node);
                    summary.add_term(weight, node_summary);
                    terms.push((weight, built_node));
                }
                LengthPercentage::from_parts_with_summary(affine, summary, terms)
            };
            read.entries.push(value);
        }
        read
    }

    pub(crate) fn read_node(&mut self, node: &NodeState) -> Node {
        self.read_node_with_summary(node).0
    }

    fn read_node_with_summary(&mut self, node: &NodeState) -> (Node, NodeSummary) {
        match &node.operator {
            Operator::Prefix(p) => {
                let built = Node::Prefix(p.clone());
                let summary = built.summary();
                (built, summary)
            }
            Operator::Min => {
                let (items, summary) = self.read_slice(node.operands);
                (Node::Min(items), summary.with_tag(TAG_MIN))
            }
            Operator::Max => {
                let (items, summary) = self.read_slice(node.operands);
                (Node::Max(items), summary.with_tag(TAG_MAX))
            }
            Operator::Clamp => {
                let (items, summary) = self.read_clamp(node.operands);
                (Node::Clamp(items), summary.with_tag(TAG_CLAMP))
            }
        }
    }

    fn read_slice(&mut self, list: Option<u32>) -> (Arc<[LengthPercentage]>, NodeSummary) {
        let Some(id) = list else {
            let empty: Arc<[LengthPercentage]> = Arc::from([]);
            let summary = NodeSummary::from_children(&empty);
            return (empty, summary);
        };
        if let Some((items, summary)) = &self.slices[id as usize] {
            return (Arc::clone(items), *summary);
        }
        let items: Arc<[LengthPercentage]> = self.dag.operand_lists[id as usize]
            .iter()
            .map(|&idx| self.entries[idx as usize].clone())
            .collect();
        let summary = NodeSummary::from_children(&items);
        self.slices[id as usize] = Some((Arc::clone(&items), summary));
        (items, summary)
    }

    fn read_clamp(&mut self, list: Option<u32>) -> (Arc<[LengthPercentage; 3]>, NodeSummary) {
        let id = list.expect("clamp has three operands");
        if let Some((items, summary)) = self.clamps.get(&id) {
            return (Arc::clone(items), *summary);
        }
        let ops = &self.dag.operand_lists[id as usize];
        assert_eq!(ops.len(), 3, "clamp has three operands");
        let items = Arc::new([
            self.entries[ops[0] as usize].clone(),
            self.entries[ops[1] as usize].clone(),
            self.entries[ops[2] as usize].clone(),
        ]);
        let summary = NodeSummary::from_children(&*items);
        let _ = self.clamps.insert(id, (Arc::clone(&items), summary));
        (items, summary)
    }
}

/// Lightweight view of either the root of a [`State`] or an entry in its
/// sub-expression arena.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StateRef<'a> {
    state: &'a State,
    entry: Option<u32>,
}

impl<'a> StateRef<'a> {
    pub(crate) fn px(self) -> Leaf {
        match self.entry {
            None => self.state.px,
            Some(idx) => {
                self.state
                    .dag
                    .as_ref()
                    .expect("entry index requires dag")
                    .entries[idx as usize]
                    .px
            }
        }
    }

    pub(crate) fn fraction(self) -> Leaf {
        match self.entry {
            None => self.state.fraction,
            Some(idx) => {
                self.state
                    .dag
                    .as_ref()
                    .expect("entry index requires dag")
                    .entries[idx as usize]
                    .fraction
            }
        }
    }

    pub(crate) fn nodes(self) -> &'a [NodeState] {
        match self.entry {
            None => self.state.root_nodes(),
            Some(idx) => {
                &self
                    .state
                    .dag
                    .as_ref()
                    .expect("entry index requires dag")
                    .entries[idx as usize]
                    .nodes
            }
        }
    }

    pub(crate) fn operands(self, node: &NodeState) -> &'a [u32] {
        match (self.state.dag.as_deref(), node.operands) {
            (Some(dag), Some(id)) => dag.operand_lists[id as usize].as_ref(),
            _ => &[],
        }
    }

    pub(crate) fn operand(self, idx: u32) -> Self {
        Self {
            state: self.state,
            entry: Some(idx),
        }
    }

    pub(crate) fn entry_index(self) -> Option<u32> {
        self.entry
    }

    pub(crate) fn read_dag(self, reader: &dyn Reader) -> ReadDag<'a> {
        let dag = self
            .state
            .dag
            .as_deref()
            .expect("read_dag requires a non-empty dag");
        ReadDag::new(dag, reader)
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
    pub(crate) fn root_nodes(&self) -> &[NodeState] {
        self.dag
            .as_deref()
            .map_or(&[], |dag| dag.root_nodes.as_slice())
    }

    pub(crate) fn as_ref(&self) -> StateRef<'_> {
        StateRef {
            state: self,
            entry: None,
        }
    }

    pub(crate) fn entry_count(&self) -> usize {
        self.dag.as_deref().map_or(0, |dag| dag.entries.len())
    }

    /// How many unique comparison nodes the state holds, nested ones included.
    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.dag.as_deref().map_or(0, |dag| {
            dag.root_nodes.len()
                + dag
                    .entries
                    .iter()
                    .map(|entry| entry.nodes.len())
                    .sum::<usize>()
        })
    }

    /// Total number of operand indices stored across all deduplicated operand
    /// lists in this state's DAG.
    #[cfg(test)]
    pub(crate) fn stored_operand_count(&self) -> usize {
        self.dag.as_deref().map_or(0, |dag| {
            dag.operand_lists.iter().map(|list| list.len()).sum()
        })
    }

    /// Every unique leaf it holds, into `out` (`px` first, `fraction` second).
    pub(crate) fn collect(&self, out: &mut Vec<Leaf>) {
        out.push(self.px);
        out.push(self.fraction);
        let Some(dag) = &self.dag else {
            return;
        };
        for node in &dag.root_nodes {
            out.push(node.coefficient);
        }
        for entry in &dag.entries {
            out.push(entry.px);
            out.push(entry.fraction);
            for node in &entry.nodes {
                out.push(node.coefficient);
            }
        }
    }

    pub(crate) fn release(self, leaves: &mut Leaves<'_>) {
        leaves.release(self.px);
        leaves.release(self.fraction);
        let Some(dag) = self.dag else {
            return;
        };
        for node in dag.root_nodes {
            leaves.release(node.coefficient);
        }
        for entry in dag.entries {
            leaves.release(entry.px);
            leaves.release(entry.fraction);
            for node in entry.nodes {
                leaves.release(node.coefficient);
            }
        }
    }
}

fn intern_operands(
    operand_lists: &mut Vec<Arc<[u32]>>,
    dedup: &mut HashMap<Arc<[u32]>, u32>,
    operands: Arc<[u32]>,
) -> u32 {
    if let Some(&id) = dedup.get(&operands) {
        return id;
    }
    let id = u32::try_from(operand_lists.len()).expect("fewer than 2³² operand lists");
    operand_lists.push(Arc::clone(&operands));
    let _ = dedup.insert(operands, id);
    id
}

struct DagBuilder<'a, 'b> {
    leaves: &'a mut Leaves<'b>,
    entries: Vec<SubState>,
    operand_lists: Vec<Arc<[u32]>>,
    operand_dedup: HashMap<Arc<[u32]>, u32>,
    calc_map: HashMap<usize, u32>,
    node_operands: HashMap<NodeKey, u32>,
}

impl DagBuilder<'_, '_> {
    fn build_node_operands(&mut self, node: &Node) -> Option<u32> {
        let children = node.children();
        if children.is_empty() {
            return None;
        }
        let key = node.key();
        if let Some(&cached) = self.node_operands.get(&key) {
            return Some(cached);
        }
        let operands: Arc<[u32]> = children
            .iter()
            .map(|child| self.build_entry(child))
            .collect();
        let list_id = intern_operands(&mut self.operand_lists, &mut self.operand_dedup, operands);
        let _ = self.node_operands.insert(key, list_id);
        Some(list_id)
    }

    fn build_entry(&mut self, value: &LengthPercentage) -> u32 {
        if let Repr::Calc(calc) = &value.0 {
            let ptr = calc_ptr(calc);
            if let Some(&idx) = self.calc_map.get(&ptr) {
                return idx;
            }
            let nodes: Vec<NodeState> = calc
                .terms
                .iter()
                .map(|(weight, node)| NodeState {
                    coefficient: self.leaves.rest(*weight),
                    operator: node.operator(),
                    operands: self.build_node_operands(node),
                })
                .collect();
            let entry = SubState {
                px: self.leaves.rest(calc.affine.px),
                fraction: self.leaves.rest(calc.affine.fraction),
                nodes,
            };
            let idx = u32::try_from(self.entries.len()).expect("fewer than 2³² state entries");
            self.entries.push(entry);
            let _ = self.calc_map.insert(ptr, idx);
            idx
        } else {
            let (affine, _) = value.split();
            let entry = SubState {
                px: self.leaves.rest(affine.px),
                fraction: self.leaves.rest(affine.fraction),
                nodes: Vec::new(),
            };
            let idx = u32::try_from(self.entries.len()).expect("fewer than 2³² state entries");
            self.entries.push(entry);
            idx
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TargetKey {
    Affine(u32, u32),
    Calc(usize),
}

fn target_key(value: &LengthPercentage) -> TargetKey {
    match &value.0 {
        Repr::Affine(offset) => TargetKey::Affine(
            canonical_f32_bits(offset.px),
            canonical_f32_bits(offset.fraction),
        ),
        Repr::Calc(calc) => TargetKey::Calc(calc_ptr(calc)),
    }
}

fn fork_leaf(leaves: &mut Leaves<'_>, old_leaf: Leaf, target: f32) -> Leaf {
    let leaf = leaves.fork(old_leaf);
    leaves.retarget(leaf, target);
    leaf
}

struct RetargetPlan {
    needed_frozen: Vec<bool>,
    remaining_retargets: Vec<u32>,
}

struct RetargetPlanner<'a> {
    old_entries: &'a [SubState],
    old_operand_lists: &'a [Arc<[u32]>],
    needed_frozen: Vec<bool>,
    remaining_retargets: Vec<u32>,
    visited_entries: HashSet<(u32, TargetKey)>,
    visited_lists: HashSet<(u32, NodeKey)>,
    visited_frozen_lists: HashSet<u32>,
}

impl<'a> RetargetPlanner<'a> {
    fn plan(
        old_root_nodes: &[NodeState],
        old_entries: &'a [SubState],
        old_operand_lists: &'a [Arc<[u32]>],
        root_terms: &[(f32, Node)],
    ) -> RetargetPlan {
        let old_len = old_entries.len();
        let mut planner = Self {
            old_entries,
            old_operand_lists,
            needed_frozen: vec![false; old_len],
            remaining_retargets: vec![0_u32; old_len],
            visited_entries: HashSet::new(),
            visited_lists: HashSet::new(),
            visited_frozen_lists: HashSet::new(),
        };
        planner.visit_nodes(old_root_nodes, root_terms);
        // Entries are in strict bottom-up topological order (`operand < i`), so
        // a single reverse sweep marks every entry reachable from any fading
        // branch.
        for i in (0..old_len).rev() {
            if planner.needed_frozen[i] {
                for node in &planner.old_entries[i].nodes {
                    if let Some(list_id) = node.operands
                        && planner.visited_frozen_lists.insert(list_id)
                    {
                        for &old_op in planner.old_operand_lists[list_id as usize].iter() {
                            planner.needed_frozen[old_op as usize] = true;
                        }
                    }
                }
            }
        }
        RetargetPlan {
            needed_frozen: planner.needed_frozen,
            remaining_retargets: planner.remaining_retargets,
        }
    }

    fn visit_nodes(&mut self, old_nodes: &[NodeState], terms: &[(f32, Node)]) {
        let mut paired_target = vec![false; terms.len()];
        for node in old_nodes {
            let old_ops = node
                .operands
                .map_or(&[][..], |id| self.old_operand_lists[id as usize].as_ref());
            let partner = terms.iter().enumerate().position(|(index, (_, target))| {
                !paired_target[index]
                    && target.operator() == node.operator
                    && target.children().len() == old_ops.len()
            });
            if let Some(target_idx) = partner {
                paired_target[target_idx] = true;
                let (_, target) = &terms[target_idx];
                if let Some(list_id) = node.operands
                    && !self.visited_lists.insert((list_id, target.key()))
                {
                    continue;
                }
                for (&old_op, child) in old_ops.iter().zip(target.children()) {
                    let key = (old_op, target_key(child));
                    if !self.visited_entries.insert(key) {
                        continue;
                    }
                    self.remaining_retargets[old_op as usize] =
                        self.remaining_retargets[old_op as usize].saturating_add(1);
                    let (_, child_terms) = child.split();
                    self.visit_nodes(&self.old_entries[old_op as usize].nodes, child_terms);
                }
            } else if let Some(list_id) = node.operands
                && self.visited_frozen_lists.insert(list_id)
            {
                for &old_op in old_ops {
                    self.needed_frozen[old_op as usize] = true;
                }
            }
        }
    }
}

struct Retargeter<'a, 'b> {
    old_entries: Vec<SubState>,
    old_operand_lists: Vec<Arc<[u32]>>,
    needed_frozen: Vec<bool>,
    remaining_retargets: Vec<u32>,
    claimed: Vec<bool>,
    claimed_new_idx: Vec<Option<u32>>,
    new_entries: Vec<SubState>,
    new_operand_lists: Vec<Arc<[u32]>>,
    operand_dedup: HashMap<Arc<[u32]>, u32>,
    retargeted: HashMap<(u32, TargetKey), u32>,
    retargeted_lists: HashMap<(u32, NodeKey), u32>,
    frozen: HashMap<u32, u32>,
    frozen_lists: HashMap<u32, u32>,
    rest_calcs: HashMap<usize, u32>,
    rest_nodes: HashMap<NodeKey, u32>,
    leaves: &'a mut Leaves<'b>,
}

impl Retargeter<'_, '_> {
    fn intern_operands(&mut self, operands: Arc<[u32]>) -> u32 {
        intern_operands(
            &mut self.new_operand_lists,
            &mut self.operand_dedup,
            operands,
        )
    }

    fn retarget_nodes(
        &mut self,
        old_nodes: &[NodeState],
        terms: &[(f32, Node)],
        forked: bool,
    ) -> Vec<NodeState> {
        let mut paired_target = vec![false; terms.len()];
        let mut pairs: Vec<Option<usize>> = Vec::with_capacity(old_nodes.len());
        let allow_pair = !forked || self.new_entries.len() < MAX_STATE_ENTRIES;
        for node in old_nodes {
            let old_len = node
                .operands
                .map_or(0, |id| self.old_operand_lists[id as usize].len());
            let partner = if allow_pair {
                terms.iter().enumerate().position(|(index, (_, target))| {
                    !paired_target[index]
                        && target.operator() == node.operator
                        && target.children().len() == old_len
                })
            } else {
                None
            };
            if let Some(index) = partner {
                paired_target[index] = true;
            }
            pairs.push(partner);
        }

        let mut results: Vec<Option<NodeState>> = vec![None; old_nodes.len()];
        // Pass 1: paired nodes retarget their subgraphs (forking any entry
        // still needed frozen or by another distinct target).
        for (i, (node, partner)) in old_nodes.iter().zip(&pairs).enumerate() {
            let Some(target_idx) = *partner else {
                continue;
            };
            let (weight, target) = &terms[target_idx];
            let coefficient = if forked {
                fork_leaf(self.leaves, node.coefficient, *weight)
            } else {
                self.leaves.retarget(node.coefficient, *weight);
                node.coefficient
            };
            let operands = node
                .operands
                .map(|list_id| self.retarget_list(list_id, target));
            results[i] = Some(NodeState {
                coefficient,
                operator: node.operator.clone(),
                operands,
            });
        }

        // Pass 2: unpaired nodes fade their coefficient to 0, adopting their
        // untouched operand subgraphs.
        for (i, (node, partner)) in old_nodes.iter().zip(&pairs).enumerate() {
            if partner.is_some() {
                continue;
            }
            let coefficient = if forked {
                fork_leaf(self.leaves, node.coefficient, 0.0)
            } else {
                self.leaves.retarget(node.coefficient, 0.0);
                node.coefficient
            };
            let operands = node.operands.map(|list_id| self.adopt_frozen_list(list_id));
            results[i] = Some(NodeState {
                coefficient,
                operator: node.operator.clone(),
                operands,
            });
        }

        let mut new_nodes: Vec<NodeState> = results.into_iter().flatten().collect();
        for (index, (weight, target)) in terms.iter().enumerate() {
            if !paired_target[index] {
                let operands = self.build_rest_node_operands(target);
                new_nodes.push(NodeState {
                    coefficient: self.leaves.enter(0.0, *weight),
                    operator: target.operator(),
                    operands,
                });
            }
        }
        new_nodes
    }

    fn retarget_list(&mut self, old_list_id: u32, target: &Node) -> u32 {
        let key = (old_list_id, target.key());
        if let Some(&cached) = self.retargeted_lists.get(&key) {
            return cached;
        }
        let old_ops = Arc::clone(&self.old_operand_lists[old_list_id as usize]);
        let new_ops: Arc<[u32]> = old_ops
            .iter()
            .zip(target.children())
            .map(|(&old_op, child)| self.retarget_entry(old_op, child))
            .collect();
        let new_list_id = self.intern_operands(new_ops);
        let _ = self.retargeted_lists.insert(key, new_list_id);
        new_list_id
    }

    fn retarget_entry(&mut self, old_idx: u32, target: &LengthPercentage) -> u32 {
        let key = (old_idx, target_key(target));
        if let Some(&cached) = self.retargeted.get(&key) {
            return cached;
        }
        let old_i = old_idx as usize;
        let remaining = &mut self.remaining_retargets[old_i];
        let is_last_retarget = *remaining <= 1;
        *remaining = remaining.saturating_sub(1);
        let forked = self.claimed[old_i] || self.needed_frozen[old_i] || !is_last_retarget;
        if !forked {
            self.claimed[old_i] = true;
        }
        let (affine, terms) = target.split();
        let (old_px, old_fraction, old_nodes) = {
            let entry = &self.old_entries[old_i];
            (entry.px, entry.fraction, entry.nodes.clone())
        };
        let (px, fraction) = if forked {
            (
                fork_leaf(self.leaves, old_px, affine.px),
                fork_leaf(self.leaves, old_fraction, affine.fraction),
            )
        } else {
            self.leaves.retarget(old_px, affine.px);
            self.leaves.retarget(old_fraction, affine.fraction);
            (old_px, old_fraction)
        };
        let nodes = self.retarget_nodes(&old_nodes, terms, forked);
        let new_idx = u32::try_from(self.new_entries.len()).expect("fewer than 2³² state entries");
        self.new_entries.push(SubState {
            px,
            fraction,
            nodes,
        });
        if !forked {
            self.claimed_new_idx[old_i] = Some(new_idx);
        }
        let _ = self.retargeted.insert(key, new_idx);
        new_idx
    }

    fn adopt_frozen_list(&mut self, old_list_id: u32) -> u32 {
        if let Some(&cached) = self.frozen_lists.get(&old_list_id) {
            return cached;
        }
        let old_ops = Arc::clone(&self.old_operand_lists[old_list_id as usize]);
        let new_ops: Arc<[u32]> = old_ops
            .iter()
            .map(|&old_op| self.adopt_frozen(old_op))
            .collect();
        let new_list_id = self.intern_operands(new_ops);
        let _ = self.frozen_lists.insert(old_list_id, new_list_id);
        new_list_id
    }

    fn adopt_frozen(&mut self, old_idx: u32) -> u32 {
        if let Some(&cached) = self.frozen.get(&old_idx) {
            return cached;
        }
        let old_i = old_idx as usize;
        if self.claimed[old_i] {
            // Only reachable when the `MAX_STATE_ENTRIES` safety cap stopped
            // pairing early inside a forked subgraph. Reuse the already-built
            // entry rather than double-owning `old_i`'s leaves.
            let existing = self.claimed_new_idx[old_i]
                .expect("claimed DAG entry must already have a new index");
            let _ = self.frozen.insert(old_idx, existing);
            return existing;
        }
        self.claimed[old_i] = true;
        let (px, fraction, old_nodes) = {
            let entry = &self.old_entries[old_i];
            (entry.px, entry.fraction, entry.nodes.clone())
        };
        let nodes = old_nodes
            .into_iter()
            .map(|node| NodeState {
                coefficient: node.coefficient,
                operator: node.operator,
                operands: node.operands.map(|list_id| self.adopt_frozen_list(list_id)),
            })
            .collect();
        let new_idx = u32::try_from(self.new_entries.len()).expect("fewer than 2³² state entries");
        self.new_entries.push(SubState {
            px,
            fraction,
            nodes,
        });
        self.claimed_new_idx[old_i] = Some(new_idx);
        let _ = self.frozen.insert(old_idx, new_idx);
        new_idx
    }

    fn build_rest_node_operands(&mut self, node: &Node) -> Option<u32> {
        let children = node.children();
        if children.is_empty() {
            return None;
        }
        let key = node.key();
        if let Some(&cached) = self.rest_nodes.get(&key) {
            return Some(cached);
        }
        let operands: Arc<[u32]> = children
            .iter()
            .map(|child| self.build_rest_entry(child))
            .collect();
        let list_id = self.intern_operands(operands);
        let _ = self.rest_nodes.insert(key, list_id);
        Some(list_id)
    }

    fn build_rest_entry(&mut self, value: &LengthPercentage) -> u32 {
        if let Repr::Calc(calc) = &value.0 {
            let ptr = calc_ptr(calc);
            if let Some(&idx) = self.rest_calcs.get(&ptr) {
                return idx;
            }
            let nodes: Vec<NodeState> = calc
                .terms
                .iter()
                .map(|(weight, node)| NodeState {
                    coefficient: self.leaves.rest(*weight),
                    operator: node.operator(),
                    operands: self.build_rest_node_operands(node),
                })
                .collect();
            let entry = SubState {
                px: self.leaves.rest(calc.affine.px),
                fraction: self.leaves.rest(calc.affine.fraction),
                nodes,
            };
            let idx = u32::try_from(self.new_entries.len()).expect("fewer than 2³² state entries");
            self.new_entries.push(entry);
            let _ = self.rest_calcs.insert(ptr, idx);
            idx
        } else {
            let (affine, _) = value.split();
            let entry = SubState {
                px: self.leaves.rest(affine.px),
                fraction: self.leaves.rest(affine.fraction),
                nodes: Vec::new(),
            };
            let idx = u32::try_from(self.new_entries.len()).expect("fewer than 2³² state entries");
            self.new_entries.push(entry);
            idx
        }
    }
}

fn prune_node_list(nodes: &mut Vec<NodeState>, leaves: &mut Leaves<'_>) -> bool {
    let mut pruned = false;
    let mut kept = Vec::with_capacity(nodes.len());
    for node in std::mem::take(nodes) {
        if leaves.rests_at(node.coefficient, 0.0) {
            leaves.release(node.coefficient);
            pruned = true;
        } else {
            kept.push(node);
        }
    }
    *nodes = kept;
    pruned
}

impl Structure for LengthPercentage {
    type State = State;
    type Output = Self;

    fn rest(&self, leaves: &mut Leaves<'_>) -> State {
        let (affine, terms) = self.split();
        let px = leaves.rest(affine.px);
        let fraction = leaves.rest(affine.fraction);
        if terms.is_empty() {
            return State {
                px,
                fraction,
                dag: None,
            };
        }
        let mut builder = DagBuilder {
            leaves,
            entries: Vec::new(),
            operand_lists: Vec::new(),
            operand_dedup: HashMap::new(),
            calc_map: HashMap::new(),
            node_operands: HashMap::new(),
        };
        let root_nodes = terms
            .iter()
            .map(|(weight, node)| NodeState {
                coefficient: builder.leaves.rest(*weight),
                operator: node.operator(),
                operands: builder.build_node_operands(node),
            })
            .collect();
        State {
            px,
            fraction,
            dag: Some(Box::new(Dag {
                root_nodes,
                entries: builder.entries,
                operand_lists: builder.operand_lists,
            })),
        }
    }

    /// The affine leaves always correspond; a node of the state
    /// pairs with the first unpaired node of the target with its operator
    /// and arity (operand by operand, recursively); unpaired nodes of the
    /// state send their coefficient to 0; unpaired nodes of the target
    /// enter at coefficient 0, their operands at rest at the target.
    fn retarget(&self, state: &mut State, leaves: &mut Leaves<'_>) {
        let (affine, terms) = self.split();
        leaves.retarget(state.px, affine.px);
        leaves.retarget(state.fraction, affine.fraction);
        if terms.is_empty() {
            if let Some(dag) = &state.dag {
                for node in &dag.root_nodes {
                    leaves.retarget(node.coefficient, 0.0);
                }
            }
            return;
        }
        let old_dag = state.dag.take().map(|b| *b).unwrap_or_default();
        let old_len = old_dag.entries.len();
        let plan = RetargetPlanner::plan(
            &old_dag.root_nodes,
            &old_dag.entries,
            &old_dag.operand_lists,
            terms,
        );
        let mut retargeter = Retargeter {
            old_entries: old_dag.entries,
            old_operand_lists: old_dag.operand_lists,
            needed_frozen: plan.needed_frozen,
            remaining_retargets: plan.remaining_retargets,
            claimed: vec![false; old_len],
            claimed_new_idx: vec![None; old_len],
            new_entries: Vec::with_capacity(old_len),
            new_operand_lists: Vec::new(),
            operand_dedup: HashMap::new(),
            retargeted: HashMap::new(),
            retargeted_lists: HashMap::new(),
            frozen: HashMap::new(),
            frozen_lists: HashMap::new(),
            rest_calcs: HashMap::new(),
            rest_nodes: HashMap::new(),
            leaves,
        };
        let root_nodes = retargeter.retarget_nodes(&old_dag.root_nodes, terms, false);
        for (entry, &was_claimed) in retargeter.old_entries.into_iter().zip(&retargeter.claimed) {
            if !was_claimed {
                retargeter.leaves.release(entry.px);
                retargeter.leaves.release(entry.fraction);
                for node in entry.nodes {
                    retargeter.leaves.release(node.coefficient);
                }
            }
        }
        state.dag = (!root_nodes.is_empty()).then(|| {
            Box::new(Dag {
                root_nodes,
                entries: retargeter.new_entries,
                operand_lists: retargeter.new_operand_lists,
            })
        });
    }

    /// A node whose coefficient rests at exactly 0 contributes exactly
    /// nothing, and goes; any sub-expressions rendered unreachable are
    /// released and compacted out of the arena.
    fn prune(state: &mut State, leaves: &mut Leaves<'_>) {
        let Some(dag) = &mut state.dag else {
            return;
        };
        let mut pruned = prune_node_list(&mut dag.root_nodes, leaves);
        for entry in &mut dag.entries {
            pruned |= prune_node_list(&mut entry.nodes, leaves);
        }
        if !pruned {
            return;
        }
        if dag.root_nodes.is_empty() {
            let dag = state.dag.take().expect("dag checked above");
            for entry in dag.entries {
                leaves.release(entry.px);
                leaves.release(entry.fraction);
                for node in entry.nodes {
                    leaves.release(node.coefficient);
                }
            }
            return;
        }
        // Entries are in bottom-up topological order (`operand < i`), so a
        // single reverse sweep marks every transitively reachable entry and
        // operand list.
        let mut reachable = vec![false; dag.entries.len()];
        let mut used_lists = vec![false; dag.operand_lists.len()];
        for node in &dag.root_nodes {
            if let Some(list_id) = node.operands
                && !used_lists[list_id as usize]
            {
                used_lists[list_id as usize] = true;
                for &op in dag.operand_lists[list_id as usize].iter() {
                    reachable[op as usize] = true;
                }
            }
        }
        for i in (0..dag.entries.len()).rev() {
            if reachable[i] {
                for node in &dag.entries[i].nodes {
                    if let Some(list_id) = node.operands
                        && !used_lists[list_id as usize]
                    {
                        used_lists[list_id as usize] = true;
                        for &op in dag.operand_lists[list_id as usize].iter() {
                            reachable[op as usize] = true;
                        }
                    }
                }
            }
        }
        let mut remap = vec![0_u32; dag.entries.len()];
        let mut new_entries = Vec::with_capacity(dag.entries.len());
        for (i, entry) in dag.entries.drain(..).enumerate() {
            if reachable[i] {
                let new_idx =
                    u32::try_from(new_entries.len()).expect("fewer than 2³² state entries");
                remap[i] = new_idx;
                new_entries.push(entry);
            } else {
                leaves.release(entry.px);
                leaves.release(entry.fraction);
                for node in entry.nodes {
                    leaves.release(node.coefficient);
                }
            }
        }
        let mut list_remap = vec![0_u32; dag.operand_lists.len()];
        let mut new_operand_lists = Vec::with_capacity(dag.operand_lists.len());
        for (i, list) in dag.operand_lists.drain(..).enumerate() {
            if used_lists[i] {
                let new_id =
                    u32::try_from(new_operand_lists.len()).expect("fewer than 2³² operand lists");
                list_remap[i] = new_id;
                let remapped: Arc<[u32]> = list.iter().map(|&op| remap[op as usize]).collect();
                new_operand_lists.push(remapped);
            }
        }
        for node in &mut dag.root_nodes {
            if let Some(list_id) = &mut node.operands {
                *list_id = list_remap[*list_id as usize];
            }
        }
        for entry in &mut new_entries {
            for node in &mut entry.nodes {
                if let Some(list_id) = &mut node.operands {
                    *list_id = list_remap[*list_id as usize];
                }
            }
        }
        dag.entries = new_entries;
        dag.operand_lists = new_operand_lists;
    }

    fn read(state: &State, reader: &dyn Reader) -> Self {
        let affine = Offset::new(reader.at(state.px), reader.at(state.fraction));
        let Some(dag) = &state.dag else {
            return Self::affine(affine);
        };
        if dag.root_nodes.is_empty() {
            return Self::affine(affine);
        }
        let mut read = ReadDag::new(dag, reader);
        let mut terms = Vec::with_capacity(dag.root_nodes.len());
        let mut summary = CalcSummary::from_affine(affine);
        for node in &dag.root_nodes {
            let weight = reader.at(node.coefficient);
            let (built_node, node_summary) = read.read_node_with_summary(node);
            summary.add_term(weight, node_summary);
            terms.push((weight, built_node));
        }
        // Kept as the state holds it, zero coefficients included: a read
        // is the state's value, not a canonical form.
        Self::from_parts_with_summary(affine, summary, terms)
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
    use crate::Interpolate as _;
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
            raw = LengthPercentage(Repr::Calc(Arc::new(Calc::new(
                Offset::ZERO,
                1,
                vec![(1.0, Node::Min(Arc::from([raw, lp(0.0, 0.5)])))],
            ))));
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

    /// An expression blended with a `t` outside `[0, 1]`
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
        let huge = (LengthPercentage::min([lp(1.0, 0.0), lp(0.0, 1.0)])).scaled(max);
        let blend = huge.interpolate(&lp(0.0, 0.0), -2.0, &crate::InterpolateContext::DEFAULT);
        let (_, terms) = blend.split();
        assert_eq!(terms[0].0, max, "a coefficient past f32");
        assert!(!lp(max, 0.0).shifted(&lp(max, 0.0), 1.0).is_finite());
    }

    #[test]
    fn affine_blends_stay_affine_and_allocation_free() {
        let blend =
            lp(0.0, 0.0).interpolate(&lp(10.0, 1.0), 0.25, &crate::InterpolateContext::DEFAULT);
        assert_eq!(blend.as_offset(), Some(Offset::new(2.5, 0.25)));
    }

    /// A resize mid-blend re-evaluates both ends' `min()`, rather than
    /// blending numbers resolved at the old size.
    #[test]
    fn a_mixed_blend_resolves_each_end_at_the_current_reference() {
        let a = LengthPercentage::min([lp(100.0, 0.0), lp(0.0, 0.5)]);
        let b = lp(0.0, 1.0);
        let mid = a.interpolate(&b, 0.5, &crate::InterpolateContext::DEFAULT);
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
            pose = pose.interpolate(target, p, &crate::InterpolateContext::DEFAULT);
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

        /// A retarget to another shape keeps the resolved value and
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

        /// Back and forth between two shapes never grows the state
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

        /// Ever-new shapes every frame stay within the settle-time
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

        /// Where `min` changes branch the resolved velocity jumps by
        /// the difference of the leaf velocities; the position does not.
        #[test]
        fn a_branch_change_jumps_in_velocity_only() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let curve = Curve::ease(crate::TimingFunction::Linear, Duration::from_secs(1));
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

        /// A changed curve with the same target reaches
        /// the leaves, as it does a scalar track.
        #[test]
        fn a_curve_change_alone_reaches_the_leaves() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let (ks, kl) = (key!(), key!());
            let slow = Curve::ease(crate::TimingFunction::Linear, Duration::from_secs(10));
            let fast = Curve::ease(crate::TimingFunction::Linear, Duration::from_millis(1));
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

        /// Exact reproducer — `min(10px, 50%)` wrapped 12 and 30
        /// times in `max(x.clone(), x)` simplifies idempotently and binds into
        /// a tiny bounded number of tracks (not 40,958+).
        #[test]
        fn repeated_idempotent_max_dag_binds_with_constant_tracks() {
            for rounds in [12_usize, 30] {
                let mut x = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]);
                for _ in 0..rounds {
                    x = LengthPercentage::max([x.clone(), x]);
                }
                assert!(x.is_finite());
                assert_eq!(x.node_count(), 1);
                assert_eq!(x.resolve(10.0), 5.0);
                assert_eq!(x.resolve(40.0), 10.0);

                let m = Motion::new();
                let curve = spring(0.0);
                let (handle, shared) = m.structured(key!(), &curve, x);
                assert!(
                    shared.leaf_count() <= 16,
                    "rounds={rounds}: got {} leaves",
                    shared.leaf_count()
                );
                assert_eq!(handle.get().resolve(10.0), 5.0);
                assert_eq!(handle.get().resolve(40.0), 10.0);
            }
        }

        /// Non-identical shared diamond DAG
        /// `a = min(x, cap_a); b = min(x, cap_b); x = max(a, b)` wrapped 12–20
        /// times binds in O(unique nodes) tracks, evaluates accurately,
        /// retargets cleanly, and prunes cleanly on settle.
        #[test]
        fn non_identical_shared_dag_binds_retargets_and_prunes_in_linear_tracks() {
            let build_diamond = |rounds: usize, base_px: f32, cap_a: f32, cap_b: f32| {
                let mut x = LengthPercentage::min([lp(base_px, 0.0), lp(0.0, 0.5)]);
                for i in 0..rounds {
                    let a = LengthPercentage::min([x.clone(), lp(cap_a + i as f32, 0.0)]);
                    let b = LengthPercentage::min([x, lp(cap_b + i as f32, 0.0)]);
                    x = LengthPercentage::max([a, b]);
                }
                x
            };

            let start = build_diamond(20, 10.0, 100.0, 200.0);
            let same_start = build_diamond(20, 10.0, 100.0, 200.0);
            let goal = build_diamond(20, 80.0, 150.0, 250.0);

            assert!(start.is_finite());
            assert_eq!(start.node_count(), 61);
            assert_eq!(start, start);
            assert_eq!(start, same_start);
            assert_ne!(start, goal);
            for reference in [10.0_f32, 40.0, 200.0, 1000.0] {
                assert_eq!(start.resolve(reference), (10.0_f32).min(0.5 * reference));
                assert_eq!(goal.resolve(reference), (80.0_f32).min(0.5 * reference));
            }

            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let curve = spring(0.2);

            let (handle, shared) = m.structured(k, &curve, start.clone());
            let initial_leaves = shared.leaf_count();
            assert!(
                initial_leaves < 400,
                "20-round shared DAG must bind in O(unique nodes) leaves, got {initial_leaves}"
            );
            assert_eq!(
                shared.published.load().state.node_count(),
                start.node_count()
            );
            for reference in [10.0_f32, 40.0, 400.0] {
                assert_eq!(handle.get().resolve(reference), start.resolve(reference));
            }

            // Retarget to an isomorphic diamond DAG with updated values: keeps
            // O(unique nodes) leaves without forking or leaking.
            let _ = clock.run(1);
            let (handle, shared) = m.structured(k, &curve, goal.clone());
            assert_eq!(
                shared.leaf_count(),
                initial_leaves,
                "isomorphic DAG retarget must reuse shared tracks"
            );
            let _ = clock.run_until_settled();
            for reference in [10.0_f32, 100.0, 400.0] {
                assert_eq!(handle.get().resolve(reference), goal.resolve(reference));
            }

            // Retarget to a plain affine value and verify every DAG leaf is
            // pruned cleanly on settle.
            let final_affine = lp(42.0, 0.25);
            let (handle, shared) = m.structured(k, &curve, final_affine.clone());
            let _ = clock.run_until_settled();
            let _ = m.structured(k, &curve, final_affine.clone());
            assert_eq!(shared.published.load().state.node_count(), 0);
            assert_eq!(shared.leaf_count(), 2);
            for reference in [0.0_f32, 100.0, 400.0] {
                assert_eq!(
                    handle.get().resolve(reference),
                    final_affine.resolve(reference)
                );
            }
        }

        /// Shared `Node` operands under distinct outer `Calc`s
        /// (`max(x + 1px, x + 2px)`) also stay O(unique nodes).
        #[test]
        fn shared_node_with_offset_shifts_binds_in_linear_tracks() {
            let mut x = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]);
            for _ in 0..20 {
                x = LengthPercentage::max([x.clone() + lp(1.0, 0.0), x + lp(2.0, 0.0)]);
            }
            assert!(x.is_finite());
            assert_eq!(x.resolve(10.0), 5.0 + 40.0);
            assert_eq!(x.resolve(40.0), 10.0 + 40.0);

            let m = Motion::new();
            let curve = spring(0.0);
            let (handle, shared) = m.structured(key!(), &curve, x);
            assert!(
                shared.leaf_count() < 300,
                "expected O(unique nodes) leaves, got {}",
                shared.leaf_count()
            );
            assert_eq!(handle.get().resolve(10.0), 45.0);
            assert_eq!(handle.get().resolve(40.0), 50.0);
        }

        /// When a previously shared sub-DAG diverges into two
        /// different sub-expressions on retarget, each branch forks cleanly
        /// with continuous motion and settles to its own target.
        #[test]
        fn diverging_shared_sub_dag_forks_cleanly_on_retarget() {
            let shared_x = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]);
            let start = LengthPercentage::max([
                LengthPercentage::min([shared_x.clone(), lp(100.0, 0.0)]),
                LengthPercentage::min([shared_x, lp(200.0, 0.0)]),
            ]);
            // Left branch moves 10px -> 30px; right branch moves 10px -> 60px.
            let left_goal = LengthPercentage::min([lp(30.0, 0.0), lp(0.0, 0.5)]);
            let right_goal = LengthPercentage::min([lp(60.0, 0.0), lp(0.0, 0.5)]);
            let goal = LengthPercentage::max([
                LengthPercentage::min([left_goal, lp(100.0, 0.0)]),
                LengthPercentage::min([right_goal, lp(200.0, 0.0)]),
            ]);

            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let curve = spring(0.0);
            let (handle, _) = m.structured(k, &curve, start.clone());
            assert_eq!(handle.get().resolve(200.0), 10.0);
            let _ = clock.run(1);

            let (handle, _) = m.structured(k, &curve, goal.clone());
            // Immediately at retarget, position is continuous.
            assert_eq!(handle.get().resolve(200.0), 10.0);
            let _ = clock.run_until_settled();
            for reference in [20.0_f32, 80.0, 150.0, 400.0] {
                assert_eq!(handle.get().resolve(reference), goal.resolve(reference));
            }
        }

        /// `NaN` propagation still works through deduplication and
        /// idempotent `min`/`max`/`clamp`, and oversized non-shared trees
        /// collapse cleanly to `NaN` at [`MAX_CALC_NODES`].
        #[test]
        fn nan_propagation_and_max_calc_nodes_budget() {
            fn build_tree(depth: usize, seed: usize) -> LengthPercentage {
                if depth == 0 {
                    return LengthPercentage::min([
                        lp(seed as f32, 0.0),
                        lp(0.0, 0.01 * ((seed % 97) + 1) as f32),
                    ]);
                }
                LengthPercentage::max([
                    build_tree(depth - 1, seed * 2 + 1),
                    build_tree(depth - 1, seed * 2 + 2),
                ])
            }

            let nan = LengthPercentage::px(f32::NAN);
            let calc_nan = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]) + lp(f32::NAN, 0.0);
            for expr in [
                LengthPercentage::max([nan.clone(), nan.clone()]),
                LengthPercentage::min([nan.clone(), nan.clone()]),
                LengthPercentage::max([lp(10.0, 0.0), nan.clone()]),
                LengthPercentage::max([calc_nan.clone(), calc_nan]),
                LengthPercentage::clamp(nan.clone(), nan.clone(), nan),
            ] {
                assert!(!expr.is_finite());
                assert!(expr.resolve(100.0).is_nan());
                assert!(expr.resolve_wide(100.0).is_nan());
            }

            // A huge non-shared flat `min()` exceeding MAX_CALC_NODES collapses
            // to NaN rather than allocating thousands of animation tracks.
            let wide = LengthPercentage::min(
                (0..=MAX_CALC_NODES).map(|i| lp(i as f32, 0.001 * (i + 1) as f32)),
            );
            assert!(!wide.is_finite());
            assert!(wide.resolve(100.0).is_nan());

            // A non-shared binary tree exceeding MAX_CALC_NODES also collapses
            // to NaN cleanly.
            let huge_tree = build_tree(10, 0);
            assert!(!huge_tree.is_finite());
            assert!(huge_tree.resolve(100.0).is_nan());
        }

        fn build_shared_branches(count: usize, shift: f32) -> LengthPercentage {
            let inner = LengthPercentage::min(
                (0..count).map(|i| lp(i as f32 + shift, 0.001 * (i + 1) as f32)),
            );
            LengthPercentage::max((0..count).map(|j| inner.clone() + lp(j as f32 + 1.0, 0.0)))
        }

        fn assert_inner_min_arc_shared(value: &LengthPercentage, expected_branches: usize) {
            let (_, terms) = value.split();
            let [(_, Node::Max(branches))] = terms else {
                panic!("expected single outer max node, got {terms:?}");
            };
            assert_eq!(branches.len(), expected_branches);
            let mut first_arc: Option<&Arc<[LengthPercentage]>> = None;
            let mut first_key: Option<NodeKey> = None;
            for branch in branches.iter() {
                let (_, branch_terms) = branch.split();
                let [(_, node @ Node::Min(items))] = branch_terms else {
                    panic!("expected single inner min node, got {branch_terms:?}");
                };
                if let Some(first) = first_arc {
                    assert!(
                        Arc::ptr_eq(first, items),
                        "inner operand Arc must be shared across all branches"
                    );
                    assert_eq!(first_key, Some(node.key()));
                } else {
                    first_arc = Some(items);
                    first_key = Some(node.key());
                }
            }
        }

        /// Reading an animated 32-branch shared-operand expression
        /// preserves `Arc` / `NodeKey` sharing so `.scaled(1.0)` stays finite
        /// at rest, mid-animation, and while fading.
        #[test]
        fn reading_shared_32_branch_expression_stays_finite_at_rest_and_mid_animation() {
            // 1 + 32 + 32 = 65 <= 1024; unshared materialisation would recount
            // 1 + 32 + 32*32 = 1057 > 1024 and collapse to NaN.
            let x32 = build_shared_branches(32, 0.0);
            let y32 = build_shared_branches(32, 20.0);
            assert!(x32.is_finite());
            assert!(x32.scaled(1.0).is_finite());
            assert_eq!(x32.node_count(), 2);

            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let curve = Curve::ease(crate::TimingFunction::Linear, Duration::from_secs(1));
            let (handle, shared) = m.structured(k, &curve, x32);
            assert_eq!(shared.published.load().state.stored_operand_count(), 64);

            let rest_read = handle.get();
            assert!(rest_read.is_finite());
            assert!(rest_read.scaled(1.0).is_finite());
            assert_eq!(rest_read.node_count(), 2);
            assert_inner_min_arc_shared(&rest_read, 32);

            // Mid-animation retarget to another 32-branch shared expression.
            let _ = clock.run(1);
            let (handle, shared) = m.structured(k, &curve, y32);
            assert_eq!(shared.published.load().state.stored_operand_count(), 64);
            let _ = clock.run(15);
            let mid_read = handle.get();
            assert!(mid_read.is_finite());
            assert!(mid_read.scaled(1.0).is_finite());
            assert_eq!(mid_read.node_count(), 2);
            assert_inner_min_arc_shared(&mid_read, 32);

            // Mid-animation retarget to a plain affine value (fading 32-branch).
            let (handle, _) = m.structured(k, &curve, lp(5.0, 0.0));
            let _ = clock.run(10);
            let fading_read = handle.get();
            assert!(fading_read.is_finite());
            assert!(fading_read.scaled(1.0).is_finite());
            assert_eq!(fading_read.node_count(), 2);
        }

        /// A 500-branch expression sharing 500 operands stays
        /// O(1,000) in DAG storage and `read()` (not 250,000), preserves `Arc`
        /// sharing across `min`/`max`/`clamp`, and keeps `.scaled(1.0)` finite.
        #[test]
        fn reading_shared_500_branch_and_clamp_expressions_preserves_arc_sharing() {
            let curve = Curve::ease(crate::TimingFunction::Linear, Duration::from_secs(1));
            let x500 = build_shared_branches(500, 0.0);
            let y500 = build_shared_branches(500, 10.0);
            assert!(x500.is_finite());
            assert!(x500.scaled(1.0).is_finite());
            assert_eq!(x500.node_count(), 2);
            assert!(!dag_units_exceeds_limit(x500.split().1, MAX_CALC_NODES));

            let m500 = Motion::new();
            let mut clock500 = FrameClock::new(&m500);
            let k500 = key!();
            let (handle500, shared500) = m500.structured(k500, &curve, x500.clone());
            assert_eq!(
                shared500.published.load().state.stored_operand_count(),
                1000,
                "500 branches sharing 500 operands must store 1,000 operands, not 250,000"
            );

            let read500 = handle500.get();
            assert!(read500.is_finite());
            assert!(read500.scaled(1.0).is_finite());
            assert_eq!(read500.node_count(), 2);
            assert!(!dag_units_exceeds_limit(read500.split().1, MAX_CALC_NODES));
            assert_inner_min_arc_shared(&read500, 500);
            assert_eq!(read500.resolve(100.0), x500.resolve(100.0));

            let _ = clock500.run(1);
            let (handle500, shared500) = m500.structured(k500, &curve, y500);
            assert_eq!(
                shared500.published.load().state.stored_operand_count(),
                1000
            );
            let _ = clock500.run(10);
            let mid500 = handle500.get();
            assert!(mid500.is_finite());
            assert!(mid500.scaled(1.0).is_finite());
            assert_eq!(mid500.node_count(), 2);
            assert!(!dag_units_exceeds_limit(mid500.split().1, MAX_CALC_NODES));
            assert_inner_min_arc_shared(&mid500, 500);

            // Shared `clamp(...)` operands also preserve Arc sharing on read.
            let clamp_inner = LengthPercentage::clamp(lp(10.0, 0.0), lp(0.0, 0.5), lp(80.0, 0.0));
            let clamp_expr = LengthPercentage::max(
                (0..16).map(|j| clamp_inner.clone() + lp(j as f32 + 1.0, 0.0)),
            );
            let handle_clamp = m500.to(key!(), &curve, clamp_expr.clone());
            let read_clamp = handle_clamp.get();
            assert_eq!(read_clamp.node_count(), clamp_expr.node_count());
            let [(_, Node::Max(clamp_branches))] = read_clamp.split().1 else {
                panic!("expected outer max");
            };
            let [(_, Node::Clamp(first_clamp))] = clamp_branches[0].split().1 else {
                panic!("expected inner clamp");
            };
            for branch in &clamp_branches[1..] {
                let [(_, Node::Clamp(other_clamp))] = branch.split().1 else {
                    panic!("expected inner clamp");
                };
                assert!(Arc::ptr_eq(first_clamp, other_clamp));
            }
        }

        /// Exact reproducer — `min(s, 100%) + max(s, 0%)` with
        /// cloned `s = min(10px, 50%)` retargeted linearly to
        /// `min(min(90px, 50%), 100%)` matches independently constructed trees
        /// identically (midpoint 55 px, not 75 px, at reference 200 px).
        #[test]
        fn cloning_an_expression_does_not_change_its_animation() {
            let s = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]);
            let shared_start = LengthPercentage::min([s.clone(), lp(0.0, 1.0)])
                + LengthPercentage::max([s, lp(0.0, 0.0)]);
            let s1 = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]);
            let s2 = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]);
            let unshared_start = LengthPercentage::min([s1, lp(0.0, 1.0)])
                + LengthPercentage::max([s2, lp(0.0, 0.0)]);
            let goal = LengthPercentage::min([
                LengthPercentage::min([lp(90.0, 0.0), lp(0.0, 0.5)]),
                lp(0.0, 1.0),
            ]);

            let curve = Curve::ease(crate::TimingFunction::Linear, Duration::from_secs(1));
            let m_shared = Motion::new();
            let m_unshared = Motion::new();
            let (k_shared, k_unshared) = (key!(), key!());
            let mut now = std::time::Instant::now();
            m_shared.declare_at(Some(now));
            m_unshared.declare_at(Some(now));

            let _ = m_shared.to(k_shared, &curve, shared_start);
            let _ = m_unshared.to(k_unshared, &curve, unshared_start);
            let _ = m_shared.tick(now);
            let _ = m_unshared.tick(now);

            let h_shared = m_shared.to(k_shared, &curve, goal.clone());
            let h_unshared = m_unshared.to(k_unshared, &curve, goal);
            // A frame at the declarations' instant: nothing spent yet.
            let _ = m_shared.tick(now);
            let _ = m_unshared.tick(now);

            // Advance across t = 0.0, 0.25, 0.5, 0.75, 1.0 in 25 ms steps
            // (staying below the engine's per-frame `dt` clamp).
            for (quarter, expected_at_200) in
                [(0, 20.0_f32), (1, 37.5), (2, 55.0), (3, 72.5), (4, 90.0)]
            {
                if quarter > 0 {
                    for _ in 0..10 {
                        now += Duration::from_millis(25);
                        let _ = m_shared.tick(now);
                        let _ = m_unshared.tick(now);
                    }
                }
                for reference in [50.0_f32, 100.0, 200.0, 400.0] {
                    let a = h_shared.get().resolve(reference);
                    let b = h_unshared.get().resolve(reference);
                    assert_eq!(
                        a, b,
                        "quarter {quarter} at ref {reference}: shared {a} != unshared {b}"
                    );
                }
                let at_200 = h_shared.get().resolve(200.0);
                assert!(
                    (at_200 - expected_at_200).abs() < 1e-4,
                    "quarter {quarter} at ref 200: got {at_200}, expected {expected_at_200}"
                );
            }
        }

        /// Nested shared grandchildren animate identically to
        /// unshared trees when some outer branches pair, some retarget to
        /// affine values, and some inner terms fade out.
        #[test]
        fn nested_shared_subexpressions_animate_identically_to_unshared_trees() {
            let build_nested = |share: bool| {
                let make_g = || LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]);
                let g = make_g();
                let next_g = || if share { g.clone() } else { make_g() };
                let branch_a = LengthPercentage::min([next_g(), lp(0.0, 1.0)])
                    + LengthPercentage::max([next_g(), lp(0.0, 0.0)]);
                let branch_b = LengthPercentage::min([next_g(), lp(0.0, 1.5)]);
                let branch_c = LengthPercentage::min([next_g(), lp(0.0, 2.0)]);
                LengthPercentage::max([branch_a, branch_b, branch_c])
            };
            let nested_goal = LengthPercentage::max([
                LengthPercentage::min([
                    LengthPercentage::min([lp(90.0, 0.0), lp(0.0, 0.5)]),
                    lp(0.0, 1.0),
                ]),
                lp(40.0, 0.0),
                LengthPercentage::min([
                    LengthPercentage::min([lp(70.0, 0.0), lp(0.0, 0.5)]),
                    lp(0.0, 2.0),
                ]),
            ]);

            let curve = Curve::ease(crate::TimingFunction::Linear, Duration::from_secs(1));
            let m_s = Motion::new();
            let m_u = Motion::new();
            let (ks, ku) = (key!(), key!());
            let mut now = std::time::Instant::now();
            m_s.declare_at(Some(now));
            m_u.declare_at(Some(now));
            let _ = m_s.to(ks, &curve, build_nested(true));
            let _ = m_u.to(ku, &curve, build_nested(false));
            let _ = m_s.tick(now);
            let _ = m_u.tick(now);

            let hs = m_s.to(ks, &curve, nested_goal.clone());
            let hu = m_u.to(ku, &curve, nested_goal);
            let _ = m_s.tick(now);
            let _ = m_u.tick(now);
            for quarter in 0..=4 {
                if quarter > 0 {
                    for _ in 0..10 {
                        now += Duration::from_millis(25);
                        let _ = m_s.tick(now);
                        let _ = m_u.tick(now);
                    }
                }
                for reference in [20.0_f32, 80.0, 200.0, 400.0] {
                    assert_eq!(
                        hs.get().resolve(reference),
                        hu.get().resolve(reference),
                        "nested quarter {quarter} at ref {reference}"
                    );
                }
            }
        }

        /// A shared sub-expression already moving mid-flight under
        /// an ease or a bouncy spring that splits into an unchanged branch, a
        /// newly retargeted branch, and a fading branch matches the unshared
        /// tree at every frame.
        #[test]
        fn mid_flight_diverging_shared_subexpression_matches_unshared_tree() {
            for curve in [
                Curve::ease(crate::TimingFunction::Linear, Duration::from_secs(1)),
                spring(0.35),
            ] {
                let make_pose = |px: f32, share: bool| {
                    let make_s = || LengthPercentage::min([lp(px, 0.0), lp(0.0, 0.5)]);
                    let s = make_s();
                    let next_s = || if share { s.clone() } else { make_s() };
                    LengthPercentage::max([
                        LengthPercentage::min([next_s(), lp(0.0, 1.0)]),
                        LengthPercentage::min([next_s(), lp(0.0, 2.0)]),
                    ]) + LengthPercentage::max([next_s(), lp(0.0, 0.0)])
                };

                let m_s = Motion::new();
                let m_u = Motion::new();
                let mut clock_s = FrameClock::new(&m_s);
                let mut clock_u = FrameClock::new(&m_u);
                let (ks, ku) = (key!(), key!());

                let _ = m_s.to(ks, &curve, make_pose(0.0, true));
                let _ = m_u.to(ku, &curve, make_pose(0.0, false));
                let _ = clock_s.run(1);
                let _ = clock_u.run(1);

                // Start moving 0px -> 50px on all three copies of `s`.
                let _ = m_s.to(ks, &curve, make_pose(50.0, true));
                let _ = m_u.to(ku, &curve, make_pose(50.0, false));
                let _ = clock_s.run(18);
                let _ = clock_u.run(18);

                // Mid-flight: branch 1 keeps target 50px (unchanged), branch 2
                // retargets to 120px, and the trailing `+ max(s, 0%)` fades out.
                let split_goal = LengthPercentage::max([
                    LengthPercentage::min([
                        LengthPercentage::min([lp(50.0, 0.0), lp(0.0, 0.5)]),
                        lp(0.0, 1.0),
                    ]),
                    LengthPercentage::min([
                        LengthPercentage::min([lp(120.0, 0.0), lp(0.0, 0.5)]),
                        lp(0.0, 2.0),
                    ]),
                ]);
                let hs = m_s.to(ks, &curve, split_goal.clone());
                let hu = m_u.to(ku, &curve, split_goal);

                for frame in 0..80 {
                    for reference in [40.0_f32, 120.0, 300.0] {
                        let a = hs.get().resolve(reference);
                        let b = hu.get().resolve(reference);
                        assert!(
                            (a - b).abs() <= 1e-5,
                            "frame {frame} ref {reference}: shared {a} != unshared {b}"
                        );
                    }
                    let _ = clock_s.run(1);
                    let _ = clock_u.run(1);
                }
            }
        }

        /// `min`, `max`, and `clamp` must deduplicate
        /// operands by structural equality rather than `Arc` pointer identity,
        /// so cloning vs independently constructing an expression produces
        /// equal values and identical animations (`min(s(10), s(10)) -> s(90)`
        /// at `ref = 40px` gives midpoint `40px`, not `25px`).
        #[test]
        fn structural_operand_deduplication_is_referentially_transparent() {
            let s = |x: f32| LengthPercentage::min([lp(x, 0.0), lp(0.0, 1.0)]);

            let a = s(10.0);
            let min_cloned = LengthPercentage::min([a.clone(), a.clone()]);
            let min_fresh = LengthPercentage::min([s(10.0), s(10.0)]);
            assert_eq!(min_cloned, min_fresh);
            assert_eq!(min_fresh, s(10.0));
            assert_eq!(min_fresh.depth(), 1);

            let max_cloned = LengthPercentage::max([a.clone(), a.clone()]);
            let max_fresh = LengthPercentage::max([s(10.0), s(10.0)]);
            assert_eq!(max_cloned, max_fresh);
            assert_eq!(max_fresh, s(10.0));
            assert_eq!(max_fresh.depth(), 1);

            let clamp_cloned = LengthPercentage::clamp(a.clone(), a.clone(), a);
            let clamp_fresh = LengthPercentage::clamp(s(10.0), s(10.0), s(10.0));
            assert_eq!(clamp_cloned, clamp_fresh);
            assert_eq!(clamp_fresh, s(10.0));
            assert_eq!(clamp_fresh.depth(), 1);

            // Wide list (>8 operands, triggering HashMap bucketing) deduplicates
            // structurally equal independently-constructed expressions while
            // preserving first-occurrence order.
            let wide_fresh = LengthPercentage::max((0..16).map(|i| s((i % 10) as f32 * 5.0)));
            let wide_unique = LengthPercentage::max((0..10).map(|i| s(i as f32 * 5.0)));
            assert_eq!(wide_fresh, wide_unique);

            // Exact animation reproducer: `min(s(10), s(10))` -> `s(90)` at ref 40px.
            let curve = Curve::ease(crate::TimingFunction::Linear, Duration::from_secs(1));
            let m_cloned = Motion::new();
            let m_fresh = Motion::new();
            let (kc, kf) = (key!(), key!());
            let mut now = std::time::Instant::now();
            m_cloned.declare_at(Some(now));
            m_fresh.declare_at(Some(now));

            let _ = m_cloned.to(kc, &curve, min_cloned);
            let _ = m_fresh.to(kf, &curve, min_fresh);
            let _ = m_cloned.tick(now);
            let _ = m_fresh.tick(now);

            let hc = m_cloned.to(kc, &curve, s(90.0));
            let hf = m_fresh.to(kf, &curve, s(90.0));
            let _ = m_cloned.tick(now);
            let _ = m_fresh.tick(now);

            // Advance 500ms in 25ms steps -> exact midpoint t = 0.5.
            for _ in 0..20 {
                now += Duration::from_millis(25);
                let _ = m_cloned.tick(now);
                let _ = m_fresh.tick(now);
            }
            let mid_cloned = hc.get().resolve(40.0);
            let mid_fresh = hf.get().resolve(40.0);
            assert_eq!(mid_cloned, mid_fresh);
            assert!(
                (mid_fresh - 40.0).abs() < 1e-4,
                "expected midpoint 40.0px at ref 40px, got {mid_fresh}"
            );

            // Distinct bound gradient prefix tables must remain separate during
            // dedup (just like `same_for_combine`), whereas unbound snapshot
            // prefixes with equal operands deduplicate structurally.
            let ops = vec![lp(10.0, 0.0), lp(0.0, 0.5)];
            let bound_a = crate::gradient::prefix::PrefixValues::bound(ops.clone()).maximum(1);
            let bound_b = crate::gradient::prefix::PrefixValues::bound(ops.clone()).maximum(1);
            let min_bound = LengthPercentage::min([bound_a, bound_b]);
            assert_eq!(
                min_bound.depth(),
                2,
                "distinct bound prefix tables must not collapse in min()"
            );
            let snap_a = crate::gradient::prefix::PrefixValues::snapshot(ops.clone()).maximum(1);
            let snap_b = crate::gradient::prefix::PrefixValues::snapshot(ops).maximum(1);
            let min_snap = LengthPercentage::min([snap_a.clone(), snap_b]);
            assert_eq!(min_snap, snap_a);
            assert_eq!(min_snap.depth(), 1);
        }
    }
}
