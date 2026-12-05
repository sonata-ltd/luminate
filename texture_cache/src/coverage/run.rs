//! The composition-run evaluator on the CPU (design v4 §3, §4.5–§4.7; D93,
//! D78, D82, D99, D85, D111): partition the pixel, composite each region
//! exactly in its order, weight by area, quantise ONCE per store; refine
//! the certified areas until the stored byte is decided. Dense curved overlaps
//! use the fixed joint visibility samples in `super::sampled`.

use num_traits::{One, Zero};

use super::Q;
use super::fast::F;
use super::geometry::Footprint;
pub(crate) use super::group::{Group, GroupMode, GroupRole};
use super::interval::Iv;
use super::partition::{CoverageError, Partition, Visible, partition};
use super::{sampled, table};

/// The storage a run quantises into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Space {
    /// wgpu: premultiplied linear light, D99 table, D85 sRGB cap.
    Linear,
    /// CPU: premultiplied encoded values, `⌊255·V + ½⌋`, colour ≤ alpha.
    Encoded,
}

/// The native history behind one exact grouped store.
pub(crate) enum GroupDestination<'a, T> {
    Actual(&'a [T; 4]),
    Opening(&'a [T; 4]),
    Continued {
        actual: &'a [T; 4],
        outside: &'a [T; 4],
    },
}

impl<'a, T> GroupDestination<'a, T> {
    fn parts(self) -> (&'a [T; 4], bool, Option<&'a [T; 4]>) {
        match self {
            Self::Actual(actual) => (actual, false, None),
            Self::Opening(outside) => (outside, true, None),
            Self::Continued { actual, outside } => (actual, false, Some(outside)),
        }
    }
}

/// How an element combines with what is behind it where it covers.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ElementOp {
    /// `S ← s + (1 − s_a)·S`.
    Over,
    /// D94/D108: `S ← o·C + (1 − o)·S` (`C` the element's sample).
    Replace { opacity: Q },
}

/// One element of a run.
#[derive(Debug, Clone)]
pub(crate) struct RunElement<'a> {
    pub(crate) footprint: &'a Footprint,
    /// Painting-order block (a 3D context's planes share one).
    pub(crate) block: u32,
    pub(crate) op: ElementOp,
}

/// The geometry/order/group inputs of an unmasked grouped run, prepared once
/// for every pixel it evaluates. Samples and the destination remain
/// per-pixel; only structural validation and allocations are shared.
pub(crate) struct GroupedProgram<'a> {
    visible: Vec<Visible<'a>>,
    ops: Vec<ElementOp>,
    /// Front-to-back order when every same-block pair is provably coplanar
    /// (or the block is painting-ordered).
    static_order: Option<Vec<usize>>,
    groups: Option<Vec<Option<Group>>>,
    masks: Vec<Q>,
    fast_ops: Option<Vec<FastOp>>,
    fast_groups: Option<Vec<Option<FastGroup>>>,
}

#[derive(Clone, Copy)]
enum FastOp {
    Over,
    Replace(F),
}

#[derive(Clone, Copy)]
struct FastGroup {
    identity: usize,
    role: GroupRole,
    mode: GroupMode,
    opacity: F,
}

/// Which procedure decided a pixel (for D82's frequency measurements).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Procedure {
    /// The `f64` area enclosure of one straight-edged crossing decided it.
    Fast,
    /// Every area exact (no arc): one exact evaluation.
    Exact,
    /// Certified refinement at this many bits.
    Refined(u128),
    /// A dense overlap integrated over fixed subpixel strata.
    Sampled,
}

/// A decided pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Decided {
    pub(crate) byte: [u8; 4],
    pub(crate) procedure: Procedure,
}

/// Why a pixel could not be decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecisionError {
    /// Split pieces of one role disagree on their canonical operand/order.
    InconsistentGlassGroup { px: i32, py: i32, identity: usize },
    /// The partition-only glass marker must cover every evaluated region.
    MissingBackdropMarker { px: i32, py: i32, marker: usize },
    /// Only exercises the infallible renderer's explicit failure boundary.
    #[cfg(test)]
    ForcedForTest { px: i32, py: i32 },
    /// D80: a genuine allocation failure in the partition (no scene-size
    /// ceiling exists).
    Allocation { px: i32, py: i32 },
    /// The audited backend operation cannot represent its count, index,
    /// or scratch layout. This does not claim physical allocation failed.
    IntegerBackendCapacity {
        px: i32,
        py: i32,
        capacity: super::backend::IntegerBackendCapacity,
    },
    /// Actual required integer bytes exceed contiguous address capacity.
    AddressCapacity {
        px: i32,
        py: i32,
        minimum_bytes: u128,
    },
}

/// The first certified pass; subsequent passes refine without a chosen cap.
const FIRST_BITS: u128 = 64;

fn fold(order: &[usize], ops: &[ElementOp], samples: &[[Q; 4]], dst: &[Q; 4]) -> [Q; 4] {
    let mut s = dst.clone();
    for &i in order.iter().rev() {
        let (src, keep) = match &ops[i] {
            ElementOp::Over => (samples[i].clone(), Q::one() - &samples[i][3]),
            ElementOp::Replace { opacity } => {
                (samples[i].clone().map(|c| c * opacity), Q::one() - opacity)
            }
        };
        s = std::array::from_fn(|c| &src[c] + &keep * &s[c]);
    }
    s
}

fn stored(space: Space, v: &Q, alpha: u8) -> u8 {
    match space {
        Space::Linear => iced_animate::premultiplied::srgb_store(table::nearest_linear(v), alpha),
        Space::Encoded => table::nearest_255(v).min(alpha),
    }
}

/// The stored texel of an exact value: alpha first, then colour, then D85.
pub(crate) fn quantise(space: Space, v: &[Q; 4]) -> [u8; 4] {
    let a = table::nearest_255(&v[3]);
    [
        stored(space, &v[0], a),
        stored(space, &v[1], a),
        stored(space, &v[2], a),
        a,
    ]
}

fn decide(space: Space, v: &[Iv; 4]) -> Option<[u8; 4]> {
    let a = table::nearest_255(&v[3].lo);
    if a != table::nearest_255(&v[3].hi) {
        return None;
    }
    let mut out = [0, 0, 0, a];
    for c in 0..3 {
        let lo = stored(space, &v[c].lo, a);
        if lo != stored(space, &v[c].hi, a) {
            return None;
        }
        out[c] = lo;
    }
    Some(out)
}

fn value(partition: &Partition, folds: &[[Q; 4]], p: u128) -> [Iv; 4] {
    // `partition` contains every covering-set region, including the empty
    // background region, and those disjoint regions tile the complete pixel:
    // every exact A_i is a measure in [0,1] and ΣA_i=1. Therefore choosing
    // any base fold is the identity V=s_base+ΣA_i(s_i-s_base). We choose the
    // region with greatest certified lower area solely to tighten the
    // enclosure; it cannot change the exact value.
    let base_index = partition
        .regions
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.area.lo.cmp(&b.area.lo))
        .map_or(0, |(index, _)| index);
    std::array::from_fn(|channel| {
        let base = folds
            .get(base_index)
            .map_or_else(Q::zero, |fold| fold[channel].clone());
        let mut value = Iv::point(base.clone());
        for (region, fold) in partition.regions.iter().zip(folds) {
            let delta = &fold[channel] - &base;
            if !delta.is_zero() {
                // A region's area is a measure, exactly in [0, 1]. The
                // analytic enclosure may extend just beyond that range;
                // intersect it with the invariant before weighting a
                // channel. With ΣAᵢ=1 and the dominant base region, the
                // motivating zero-area boundary sliver has a positive
                // delta from its 1/2 base and therefore cannot extend
                // below that byte tie. A negative delta may remain
                // undecided here and is left to refinement/exact proof.
                let area = Iv::new(
                    region.area.lo.clone().max(Q::zero()).min(Q::one()),
                    region.area.hi.clone().max(Q::zero()).min(Q::one()),
                );
                value = value.add(
                    &area.scale(&delta, super::precision::add(p, 64)),
                    super::precision::add(p, 64),
                );
            }
        }
        value
    })
}

/// Snap only proven exact threshold equalities. This is the complete form
/// after every Mobius term and rational channel coefficient, including the
/// algebraic constant and the subtracted threshold, never an arc-count proxy.
fn exact_thresholds(space: Space, partition: &Partition, folds: &[[Q; 4]], values: &mut [Iv; 4]) {
    for c in 0..4 {
        let nearest = |q: &Q| {
            if c == 3 || space == Space::Encoded {
                table::nearest_255(q)
            } else {
                table::nearest_linear(q)
            }
        };
        if nearest(&values[c].lo) == nearest(&values[c].hi) {
            continue;
        }
        // The regions exactly tile one pixel. Express the value relative to
        // one region instead of summing every absolute area: Σ Aᵢ = 1, so
        // V = s₀ + Σ Aᵢ·(sᵢ-s₀). This removes identical channel values
        // before any transcendental separation metadata is formed (the
        // rounded-corner red channel that motivated this is exactly 1/6 in
        // both regions, independent of the arc area).
        let base_index = partition
            .regions
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.area.lo.cmp(&b.area.lo))
            .map_or(0, |(index, _)| index);
        let base = folds
            .get(base_index)
            .map_or_else(Q::zero, |fold| fold[c].clone());
        let mut form = super::separation::Form::rational(&base);
        for (region, fold) in partition.regions.iter().zip(folds) {
            let delta = &fold[c] - &base;
            if !delta.is_zero() {
                form = form.add(&region.form.scale(&delta));
            }
        }
        for k in 0..255 {
            let threshold = if c == 3 || space == Space::Encoded {
                Q::new((2 * k + 1).into(), 510.into())
            } else {
                Q::new(table::MIDPOINT[k].into(), 16777216.into())
            };
            if values[c].lo <= threshold && threshold <= values[c].hi {
                let difference = Iv::new(&values[c].lo - &threshold, &values[c].hi - &threshold);
                let difference_form =
                    form.add(&super::separation::Form::rational(&-threshold.clone()));
                let proves_zero = difference_form.proves_zero(&difference);
                if proves_zero {
                    values[c] = Iv::point(threshold);
                    break;
                }
            }
        }
    }
}

/// The fast tiers: one depth cell, and either every touching element
/// covering the whole pixel (the exact fold, no area at all) or exactly one
/// crossing it with only straight edges near (its `f64` area enclosure).
/// `None` hands the pixel to the certified partition.
fn fast(
    visible: &[Visible<'_>],
    ops: &[ElementOp],
    static_order: Option<&[usize]>,
    samples: &[[Q; 4]],
    dst: &[Q; 4],
    space: Space,
    pixel: (i32, i32),
) -> Option<Decided> {
    use super::geometry::Class;
    let (px, py) = pixel;
    let classes: Vec<Class> = visible
        .iter()
        .map(|v| v.footprint.classify(px, py))
        .collect();
    let present: Vec<usize> = (0..visible.len())
        .filter(|&i| {
            classes[i] != Class::Outside
                && visible[i]
                    .footprint
                    .support
                    .as_ref()
                    .is_none_or(|s| !s.n[2].is_zero())
        })
        .collect();
    let edges: Vec<usize> = present
        .iter()
        .copied()
        .filter(|&i| classes[i] == Class::Edge)
        .collect();
    if edges.len() > 1 {
        return None;
    }
    if static_order.is_none()
        && super::partition::depth_cuts(visible, &present, px, py)
            .next()
            .is_some()
    {
        return None;
    }
    let mut order = if let Some(order) = static_order {
        order
            .iter()
            .copied()
            .filter(|index| present.contains(index))
            .collect()
    } else {
        let half = Q::new(1.into(), 2.into());
        let (cx, cy) = (
            Q::from_integer(px.into()) + &half,
            Q::from_integer(py.into()) + &half,
        );
        let mut order = present;
        order.sort_by(|&i, &j| super::partition::front_first(visible, &cx, &cy, i, j));
        order
    };
    let with = fold(&order, ops, samples, dst);
    let Some(&e) = edges.first() else {
        return Some(Decided {
            byte: quantise(space, &with),
            procedure: Procedure::Exact,
        });
    };
    let area = visible[e].footprint.area_enclosure(px, py, TOLERANCES[2])?;
    let lo = super::q64(area.lo)?;
    let hi = super::q64(area.hi)?;
    order.retain(|&i| i != e);
    let without = fold(&order, ops, samples, dst);
    let v: [Iv; 4] = std::array::from_fn(|c| {
        let d = &with[c] - &without[c];
        let (a, b) = (&without[c] + &d * &lo, &without[c] + &d * &hi);
        if a <= b { Iv::new(a, b) } else { Iv::new(b, a) }
    });
    decide(space, &v).map(|byte| Decided {
        byte,
        procedure: Procedure::Fast,
    })
}

/// Exact grouped fold for a pixel on which every present role has full
/// coverage and one depth order. Dynamic Reader/P masks remain operands of
/// the group fold; only area partitioning (which would be all-or-nothing) is
/// skipped.
fn grouped_full_order(
    visible: &[Visible<'_>],
    static_order: Option<&[usize]>,
    px: i32,
    py: i32,
) -> Option<Vec<usize>> {
    use super::geometry::Class;
    let classes: Vec<_> = visible
        .iter()
        .map(|element| element.footprint.classify(px, py))
        .collect();
    if classes.contains(&Class::Edge) {
        return None;
    }
    let present: Vec<_> = (0..visible.len())
        .filter(|&i| {
            classes[i] == Class::Inside
                && visible[i]
                    .footprint
                    .support
                    .as_ref()
                    .is_none_or(|support| !support.n[2].is_zero())
        })
        .collect();
    if static_order.is_none()
        && super::partition::depth_cuts(visible, &present, px, py)
            .next()
            .is_some()
    {
        return None;
    }
    Some(if let Some(order) = static_order {
        order
            .iter()
            .copied()
            .filter(|index| present.contains(index))
            .collect()
    } else {
        let half = Q::new(1.into(), 2.into());
        let (cx, cy) = (
            Q::from_integer(px.into()) + &half,
            Q::from_integer(py.into()) + &half,
        );
        let mut order = present;
        order.sort_by(|&i, &j| super::partition::front_first(visible, &cx, &cy, i, j));
        order
    })
}

/// Whether two edge footprints have exactly the same covered subset of this
/// pixel. Compare only constraints that can cut its interior. A clipped tile
/// can carry the same rounded boundary as the uncut pane it came from.
fn same_edge_coverage(a: &Footprint, b: &Footprint, px: i32, py: i32) -> bool {
    if a.key == b.key {
        return true;
    }
    let mut a_arcs = a.arcs.iter().filter(|arc| !arc.misses(px, py)).peekable();
    let b_arcs = b.arcs.iter().filter(|arc| !arc.misses(px, py));
    if a_arcs.peek().is_some() && a.h.rows != b.h.rows {
        return false;
    }
    if !a_arcs
        .map(|arc| (&arc.centre, &arc.radii, arc.signs))
        .eq(b_arcs.map(|arc| (&arc.centre, &arc.radii, arc.signs)))
    {
        return false;
    }
    let a_lines: Vec<_> = a
        .lines
        .iter()
        .filter(|line| !line.negated().at_most_zero_on(px, py))
        .collect();
    let b_lines: Vec<_> = b
        .lines
        .iter()
        .filter(|line| !line.negated().at_most_zero_on(px, py))
        .collect();
    let alike = |from: &[&super::geometry::DLine], to: &[&super::geometry::DLine]| {
        from.iter()
            .all(|line| to.iter().any(|other| line.same(other) == Some(true)))
    };
    alike(&a_lines, &b_lines) && alike(&b_lines, &a_lines)
}

/// The certified prepared tier may also take one crossing coverage set.
/// Every role that covers the same exact subset of this pixel crosses
/// together, so folding once with and once without all of them gives the two
/// constant region values. Distinct crossing footprints or a depth split
/// remain on the exact partition path.
fn grouped_fast_order(
    visible: &[Visible<'_>],
    static_order: Option<&[usize]>,
    px: i32,
    py: i32,
) -> Option<(Vec<usize>, Vec<usize>)> {
    use super::geometry::Class;
    let mut present = Vec::with_capacity(visible.len());
    let mut edges: Vec<usize> = Vec::new();
    for (index, element) in visible.iter().enumerate() {
        match element.footprint.classify(px, py) {
            Class::Outside => continue,
            Class::Edge => {
                if let Some(&first) = edges.first()
                    && !same_edge_coverage(visible[first].footprint, element.footprint, px, py)
                {
                    return None;
                }
                edges.push(index);
            }
            Class::Inside => {}
        }
        if element
            .footprint
            .support
            .as_ref()
            .is_some_and(|support| support.n[2].is_zero())
        {
            continue;
        }
        present.push(index);
    }
    if static_order.is_none()
        && super::partition::depth_cuts(visible, &present, px, py)
            .next()
            .is_some()
    {
        return None;
    }
    let order = if let Some(order) = static_order {
        order
            .iter()
            .copied()
            .filter(|index| present.contains(index))
            .collect()
    } else {
        let half = Q::new(1.into(), 2.into());
        let (cx, cy) = (
            Q::from_integer(px.into()) + &half,
            Q::from_integer(py.into()) + &half,
        );
        present.sort_by(|&i, &j| super::partition::front_first(visible, &cx, &cy, i, j));
        present
    };
    Some((order, edges))
}

// The scope fold is affine in its premultiplied result for fixed O.
// Transform each unquantized region before the existing pixel decision.
fn scope_over(scope: [Q; 4], under: Option<&[Q; 4]>) -> [Q; 4] {
    if let Some(under) = under {
        let keep = Q::one() - &scope[3];
        std::array::from_fn(|channel| &scope[channel] + &keep * &under[channel])
    } else {
        scope
    }
}

fn scope_over_fast(scope: [F; 4], under: Option<&[F; 4]>) -> [F; 4] {
    if let Some(under) = under {
        let keep = F::ONE.sub(scope[3]);
        std::array::from_fn(|channel| scope[channel].add(keep.mul(under[channel])))
    } else {
        scope
    }
}

fn rgba_interval(value: &[Q; 4]) -> Option<[F; 4]> {
    Some([
        F::from_q(&value[0])?,
        F::from_q(&value[1])?,
        F::from_q(&value[2])?,
        F::from_q(&value[3])?,
    ])
}

fn group_source_with_scope(
    value: [F; 4],
    coverage: F,
    opacity: F,
    mode: GroupMode,
    outside: Option<&[F; 4]>,
) -> [F; 4] {
    if let Some(outside) = outside
        && matches!(mode, GroupMode::BackdropPicture | GroupMode::FilteredGroup)
    {
        let gap = opacity.mul(coverage.sub(value[3]));
        std::array::from_fn(|c| opacity.mul(value[c]).add(gap.mul(outside[c])))
    } else {
        value.map(|component| opacity.mul(component))
    }
}

#[allow(clippy::too_many_arguments)]
fn fast_grouped_full(
    visible: &[Visible<'_>],
    ops: &[ElementOp],
    static_order: Option<&[usize]>,
    groups: &[Option<Group>],
    masks: &[Q],
    samples: &[[Q; 4]],
    dst: &[Q; 4],
    under: Option<&[Q; 4]>,
    outside: Option<&[Q; 4]>,
    space: Space,
    px: i32,
    py: i32,
) -> Result<Option<Decided>, usize> {
    let Some(order) = grouped_full_order(visible, static_order, px, py) else {
        return Ok(None);
    };
    let convert =
        |value: Option<&[Q; 4]>| value.map_or(Some(None), |value| rgba_interval(value).map(Some));
    if let (Some(under), Some(outside)) = (convert(under), convert(outside))
        && let Some(value) =
            fold_group_fast(&order, ops, samples, masks, groups, dst, outside.as_ref())?
        && let Some(byte) = super::fast::decide(space, &scope_over_fast(value, under.as_ref()))
    {
        return Ok(Some(Decided {
            byte,
            procedure: Procedure::Fast,
        }));
    }
    let value =
        super::group::fold_with_scope_underlay(&order, ops, samples, masks, groups, dst, outside)?;
    Ok(Some(Decided {
        byte: quantise(space, &scope_over(value, under)),
        procedure: Procedure::Exact,
    }))
}

/// `group::fold` as outward-rounded `f64` enclosures. Exact operand/mask
/// consistency and mask ordering are checked before conversion. `None`
/// hands a non-representable rational to the exact fold.
fn fold_group_fast(
    order: &[usize],
    ops: &[ElementOp],
    samples: &[[Q; 4]],
    masks: &[Q],
    groups: &[Option<Group>],
    dst: &[Q; 4],
    outside: Option<&[F; 4]>,
) -> Result<Option<[F; 4]>, usize> {
    let Some(mut out) = rgba_interval(dst) else {
        return Ok(None);
    };
    let mut seen = Vec::new();
    for &index in order.iter().rev() {
        let (source, keep) = if let Some(group) = &groups[index] {
            if seen.contains(&group.identity) {
                continue;
            }
            seen.push(group.identity);
            for &i in order {
                if let Some(candidate) = &groups[i]
                    && candidate.identity == group.identity
                {
                    if candidate.opacity != group.opacity {
                        return Err(group.identity);
                    }
                    for &j in order {
                        if groups[j].as_ref().is_some_and(|other| {
                            other.identity == candidate.identity && other.role == candidate.role
                        }) && (samples[i] != samples[j] || masks[i] != masks[j])
                        {
                            return Err(group.identity);
                        }
                    }
                }
            }
            let role = |which| {
                order.iter().copied().find(|&i| {
                    groups[i].as_ref().is_some_and(|candidate| {
                        candidate.identity == group.identity && candidate.role == which
                    })
                })
            };
            let reader = role(GroupRole::Reader);
            let picture = role(GroupRole::Picture);
            let zero = Q::zero();
            let r = reader.map_or_else(|| zero.clone(), |i| masks[i].clone());
            let m = picture.map_or_else(|| r.clone(), |i| masks[i].clone());
            if r < zero || m < r || m > Q::one() {
                return Err(group.identity);
            }
            let Some(r) = F::from_q(&r) else {
                return Ok(None);
            };
            let Some(m) = F::from_q(&m) else {
                return Ok(None);
            };
            let Some(opacity) = F::from_q(&group.opacity) else {
                return Ok(None);
            };
            let p = match picture {
                Some(i) => {
                    let Some(value) = rgba_interval(&samples[i]) else {
                        return Ok(None);
                    };
                    value
                }
                None => [F::ZERO; 4],
            };
            let f = match reader {
                Some(i) => {
                    let Some(value) = rgba_interval(&samples[i]) else {
                        return Ok(None);
                    };
                    value
                }
                None => [F::ZERO; 4],
            };
            let (value, coverage) = match group.mode {
                GroupMode::BackdropPicture => {
                    let behind = F::ONE.sub(p[3]);
                    let value = std::array::from_fn(|channel| {
                        m.mul(p[channel]).add(r.mul(behind).mul(f[channel]))
                    });
                    let coverage = r.add(m.sub(r).mul(p[3]));
                    (value, coverage)
                }
                GroupMode::FilteredGroup => {
                    let value = std::array::from_fn(|channel| m.mul(p[channel]));
                    let coverage = r.add(m.sub(r).mul(p[3]));
                    (value, coverage)
                }
                GroupMode::NamedFilteredGroup => {
                    let value = std::array::from_fn(|channel| m.mul(p[channel]));
                    let coverage = m.mul(p[3]);
                    (value, coverage)
                }
                GroupMode::NamedBackdropPicture => {
                    let behind = F::ONE.sub(p[3]);
                    let value = std::array::from_fn(|channel| {
                        m.mul(p[channel]).add(r.mul(behind).mul(f[channel]))
                    });
                    let coverage = m.mul(p[3]).add(r.mul(behind).mul(f[3]));
                    (value, coverage)
                }
            };
            (
                group_source_with_scope(value, coverage, opacity, group.mode, outside),
                F::ONE.sub(opacity.mul(coverage)),
            )
        } else {
            let Some(sample) = rgba_interval(&samples[index]) else {
                return Ok(None);
            };
            match &ops[index] {
                ElementOp::Over => (sample, F::ONE.sub(sample[3])),
                ElementOp::Replace { opacity } => {
                    let Some(opacity) = F::from_q(opacity) else {
                        return Ok(None);
                    };
                    (sample.map(|value| value.mul(opacity)), F::ONE.sub(opacity))
                }
            }
        };
        out = std::array::from_fn(|channel| source[channel].add(keep.mul(out[channel])));
    }
    Ok(Some(out))
}

/// The sandwich tolerances of the certified tier (device px² per arc cap),
/// coarse first: a pixel undecided at one is retried at the next.
const TOLERANCES: [f64; 3] = [1e-6, 1e-9, 1e-12];

fn fold_f(order: &[usize], ops: &[ElementOp], samples: &[[F; 4]], dst: &[F; 4]) -> Option<[F; 4]> {
    let mut s = *dst;
    for &i in order.iter().rev() {
        let (src, keep) = match &ops[i] {
            ElementOp::Over => (samples[i], F::ONE.sub(samples[i][3])),
            ElementOp::Replace { opacity } => {
                let o = F::from_q(opacity)?;
                (samples[i].map(|c| c.mul(o)), F::ONE.sub(o))
            }
        };
        s = std::array::from_fn(|c| src[c].add(keep.mul(s[c])));
    }
    s.iter().all(|v| v.is_finite()).then_some(s)
}

/// The certified `f64` tier of [`evaluate_pixel`] (D82): `samples` and
/// `dst` as enclosures (`fast::F`). It decides pixels where every present
/// element is ordered by painting order (no two depth-bearing elements of
/// one block) and at most one partly covers the pixel; the value is then
/// `without + A·(with − without)` for that element's area `A`, enclosed in
/// `f64` (sandwich tolerances refined while undecided). `None`: not a
/// fast-tier pixel, or its enclosure straddles a threshold; the caller runs
/// [`evaluate_pixel`], which decides it exactly.
pub(crate) fn evaluate_pixel_fast(
    elements: &[RunElement<'_>],
    samples: &[[F; 4]],
    dst: &[F; 4],
    space: Space,
    px: i32,
    py: i32,
) -> Option<[u8; 4]> {
    use super::geometry::Class;
    let mut present: Vec<usize> = Vec::with_capacity(elements.len());
    let mut edge: Option<usize> = None;
    for (i, e) in elements.iter().enumerate() {
        let class = e.footprint.classify(px, py);
        if class == Class::Outside {
            continue;
        }
        if let Some(s) = &e.footprint.support {
            if s.n[2].is_zero() {
                continue;
            }
        }
        if class == Class::Edge {
            if edge.is_some() {
                return None;
            }
            edge = Some(i);
        }
        present.push(i);
    }
    for (n, &i) in present.iter().enumerate() {
        for &j in &present[n + 1..] {
            let (a, b) = (&elements[i], &elements[j]);
            if a.block == b.block && a.footprint.support.is_some() && b.footprint.support.is_some()
            {
                return None;
            }
        }
    }
    // Front to back: later blocks first, then later elements.
    present.sort_by(|&i, &j| elements[j].block.cmp(&elements[i].block).then(j.cmp(&i)));
    let ops: Vec<ElementOp> = elements.iter().map(|e| e.op.clone()).collect();
    let with = fold_f(&present, &ops, samples, dst)?;
    let Some(e) = edge else {
        return super::fast::decide(space, &with);
    };
    present.retain(|&i| i != e);
    let without = fold_f(&present, &ops, samples, dst)?;
    let d: [F; 4] = std::array::from_fn(|c| with[c].sub(without[c]));
    for tol in TOLERANCES {
        let area = elements[e].footprint.area_enclosure(px, py, tol)?;
        let v: [F; 4] = std::array::from_fn(|c| without[c].add(area.mul(d[c])));
        if let Some(byte) = super::fast::decide(space, &v) {
            return Some(byte);
        }
    }
    None
}

#[cfg(test)]
thread_local! {
    /// Test hook (F-R11): makes `evaluate_pixel` refuse every pixel on this
    /// thread, solely to exercise explicit failure propagation.
    pub(crate) static FORCE_UNDECIDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Decides one pixel of a run: `samples[i]` is element `i`'s canonical
/// sample at this pixel (exact, premultiplied, backend space, opacity
/// applied), `dst` the destination's value.
pub(crate) fn evaluate_pixel(
    elements: &[RunElement<'_>],
    samples: &[[Q; 4]],
    dst: &[Q; 4],
    space: Space,
    px: i32,
    py: i32,
) -> Result<Decided, DecisionError> {
    evaluate_pixel_scoped(
        elements,
        None,
        None,
        None,
        None,
        samples,
        GroupDestination::Actual(dst),
        space,
        px,
        py,
    )
}

/// Evaluate the content strictly behind a partition-only marker. The
/// caller supplies its full reader-region footprint, supporting plane,
/// block and painting index, and removes excluded glass before this call.
/// The marker's sample and operation are never evaluated. Depth lines
/// against its extended support are part of the ordinary exact partition.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_pixel_behind(
    elements: &[RunElement<'_>],
    marker: usize,
    samples: &[[Q; 4]],
    dst: &[Q; 4],
    space: Space,
    px: i32,
    py: i32,
) -> Result<Decided, DecisionError> {
    evaluate_pixel_scoped(
        elements,
        Some(marker),
        None,
        None,
        None,
        samples,
        GroupDestination::Actual(dst),
        space,
        px,
        py,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_pixel_grouped(
    elements: &[RunElement<'_>],
    paintings: &[usize],
    groups: &[Option<Group>],
    marker: Option<usize>,
    samples: &[[Q; 4]],
    dst: &[Q; 4],
    space: Space,
    px: i32,
    py: i32,
) -> Result<Decided, DecisionError> {
    let masks = vec![Q::from_integer(1.into()); samples.len()];
    evaluate_pixel_grouped_masked(
        elements, paintings, groups, marker, samples, &masks, dst, space, px, py,
    )
}

/// Evaluate grouped glass with one exact role mask per sample. Samples are
/// unmasked canonical operands. A Picture mask is the outer warp mask `m`;
/// a Reader mask is inverse-warp Reader membership `r`, with `0 <= r <= m`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_pixel_grouped_masked(
    elements: &[RunElement<'_>],
    paintings: &[usize],
    groups: &[Option<Group>],
    marker: Option<usize>,
    samples: &[[Q; 4]],
    masks: &[Q],
    dst: &[Q; 4],
    space: Space,
    px: i32,
    py: i32,
) -> Result<Decided, DecisionError> {
    evaluate_pixel_grouped_masked_in_destination(
        elements,
        paintings,
        groups,
        marker,
        samples,
        masks,
        GroupDestination::Actual(dst),
        space,
        px,
        py,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_pixel_grouped_masked_in_destination(
    elements: &[RunElement<'_>],
    paintings: &[usize],
    groups: &[Option<Group>],
    marker: Option<usize>,
    samples: &[[Q; 4]],
    masks: &[Q],
    destination: GroupDestination<'_, Q>,
    space: Space,
    px: i32,
    py: i32,
) -> Result<Decided, DecisionError> {
    assert_eq!(masks.len(), samples.len());
    validate_groups(elements, paintings, groups, px, py)?;
    evaluate_pixel_scoped(
        elements,
        marker,
        Some(paintings),
        Some(groups),
        Some(masks),
        samples,
        destination,
        space,
        px,
        py,
    )
}

/// Prepares the pixel-invariant inputs of grouped evaluation. This is only
/// the unmasked path: every role's semantic mask is exactly one. The masked
/// D93 path keeps supplying its independently evaluated mask per pixel.
fn constant_order(visible: &[Visible<'_>]) -> Option<Vec<usize>> {
    use super::coplanar::same_plane;
    for (i, a) in visible.iter().enumerate() {
        for b in &visible[i + 1..] {
            if a.block != b.block || !super::partition::by_depth(visible, a.block) {
                continue;
            }
            let (Some(sa), Some(sb)) = a.footprint.order_supports(b.footprint) else {
                return None;
            };
            if !same_plane(sa, sb) {
                return None;
            }
        }
    }
    let zero = Q::zero();
    let mut order: Vec<_> = (0..visible.len()).collect();
    order.sort_by(|&i, &j| super::partition::front_first(visible, &zero, &zero, i, j));
    Some(order)
}

pub(crate) fn prepare_grouped_program<'a>(
    elements: &[RunElement<'a>],
    paintings: &[usize],
    groups: &[Option<Group>],
    px: i32,
    py: i32,
) -> Result<GroupedProgram<'a>, DecisionError> {
    validate_groups(elements, paintings, groups, px, py)?;
    let visible: Vec<_> = elements
        .iter()
        .enumerate()
        .map(|(i, element)| Visible {
            footprint: element.footprint,
            block: element.block,
            painting: Some(paintings[i]),
        })
        .collect();
    let ops: Vec<_> = elements.iter().map(|element| element.op.clone()).collect();
    let fast_ops = ops
        .iter()
        .map(|op| match op {
            ElementOp::Over => Some(FastOp::Over),
            ElementOp::Replace { opacity } => Some(FastOp::Replace(F::from_q(opacity)?)),
        })
        .collect::<Option<Vec<_>>>();
    let groups = groups.iter().any(Option::is_some).then(|| groups.to_vec());
    let fast_groups = groups.as_ref().map_or_else(
        || Some(vec![None; elements.len()]),
        |groups| {
            groups
                .iter()
                .map(|group| {
                    group.as_ref().map_or(Some(None), |group| {
                        Some(Some(FastGroup {
                            identity: group.identity,
                            role: group.role,
                            mode: group.mode,
                            opacity: F::from_q(&group.opacity)?,
                        }))
                    })
                })
                .collect::<Option<Vec<_>>>()
        },
    );
    Ok(GroupedProgram {
        static_order: constant_order(&visible),
        visible,
        ops,
        groups,
        masks: vec![Q::one(); elements.len()],
        fast_ops,
        fast_groups,
    })
}

/// Evaluates one pixel with a program returned by
/// [`prepare_grouped_program`]. Exact partitioning, folding and quantisation
/// are the same as [`evaluate_pixel_grouped_masked`]; only invariant setup is
/// omitted from the pixel loop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_grouped_program(
    program: &GroupedProgram<'_>,
    samples: &[[Q; 4]],
    dst: &[Q; 4],
    space: Space,
    px: i32,
    py: i32,
) -> Result<Decided, DecisionError> {
    evaluate_grouped_program_in_destination(
        program,
        samples,
        GroupDestination::Actual(dst),
        space,
        px,
        py,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_grouped_program_in_destination(
    program: &GroupedProgram<'_>,
    samples: &[[Q; 4]],
    destination: GroupDestination<'_, Q>,
    space: Space,
    px: i32,
    py: i32,
) -> Result<Decided, DecisionError> {
    assert_eq!(samples.len(), program.visible.len());
    resource_scope(px, py, || {
        #[cfg(test)]
        if FORCE_UNDECIDED.with(std::cell::Cell::get) {
            return Err(DecisionError::ForcedForTest { px, py });
        }
        evaluate_pixel_refining_prepared(
            &program.visible,
            &program.ops,
            program.static_order.as_deref(),
            None,
            program.groups.as_deref(),
            program.groups.as_ref().map(|_| program.masks.as_slice()),
            samples,
            destination,
            space,
            px,
            py,
        )
    })
}

/// Certified `f64` tier for a prepared unmasked group. Samples and
/// destination are outward enclosures of their exact values. A byte is
/// returned only when the enclosure decides it; edges, depth splits and
/// threshold ties return `None` for the exact path.
pub(crate) fn evaluate_grouped_program_fast(
    program: &GroupedProgram<'_>,
    samples: &[[F; 4]],
    dst: &[F; 4],
    space: Space,
    px: i32,
    py: i32,
) -> Result<Option<[u8; 4]>, DecisionError> {
    evaluate_grouped_program_fast_in_destination(
        program,
        samples,
        GroupDestination::Actual(dst),
        space,
        px,
        py,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_grouped_program_fast_in_destination(
    program: &GroupedProgram<'_>,
    samples: &[[F; 4]],
    destination: GroupDestination<'_, F>,
    space: Space,
    px: i32,
    py: i32,
) -> Result<Option<[u8; 4]>, DecisionError> {
    let (dst, scope_over_target, outside) = destination.parts();
    let fold_dst = if scope_over_target {
        &[F::ZERO; 4]
    } else {
        dst
    };
    let under = scope_over_target.then_some(dst);
    resource_scope(px, py, || {
        let (Some(ops), Some(groups)) = (&program.fast_ops, &program.fast_groups) else {
            return Ok(None);
        };
        let Some((order, edges)) =
            grouped_fast_order(&program.visible, program.static_order.as_deref(), px, py)
        else {
            return Ok(None);
        };
        let with = fold_prepared_group_fast(&order, ops, samples, groups, fold_dst, outside)
            .map(|value| scope_over_fast(value, under))
            .map_err(|identity| DecisionError::InconsistentGlassGroup { px, py, identity })?;
        let Some(&edge) = edges.first() else {
            return Ok(super::fast::decide(space, &with));
        };
        let without_order: Vec<_> = order
            .iter()
            .copied()
            .filter(|index| !edges.contains(index))
            .collect();
        let without =
            fold_prepared_group_fast(&without_order, ops, samples, groups, fold_dst, outside)
                .map(|value| scope_over_fast(value, under))
                .map_err(|identity| DecisionError::InconsistentGlassGroup { px, py, identity })?;
        let delta: [F; 4] = std::array::from_fn(|channel| with[channel].sub(without[channel]));
        for tolerance in TOLERANCES {
            let Some(area) = program.visible[edge]
                .footprint
                .area_enclosure(px, py, tolerance)
            else {
                return Ok(None);
            };
            let value =
                std::array::from_fn(|channel| without[channel].add(area.mul(delta[channel])));
            if let Some(byte) = super::fast::decide(space, &value) {
                return Ok(Some(byte));
            }
        }
        Ok(None)
    })
}

fn fold_prepared_group_fast(
    order: &[usize],
    ops: &[FastOp],
    samples: &[[F; 4]],
    groups: &[Option<FastGroup>],
    dst: &[F; 4],
    outside: Option<&[F; 4]>,
) -> Result<[F; 4], usize> {
    let mut out = *dst;
    let mut seen = Vec::new();
    for &index in order.iter().rev() {
        let (source, keep) = if let Some(group) = groups[index] {
            if seen.contains(&group.identity) {
                continue;
            }
            seen.push(group.identity);
            for &i in order {
                if let Some(candidate) = groups[i]
                    && candidate.identity == group.identity
                    && candidate.role == group.role
                    && samples[i] != samples[index]
                {
                    return Err(group.identity);
                }
            }
            let role = |which| {
                order.iter().copied().find(|&i| {
                    groups[i].is_some_and(|candidate| {
                        candidate.identity == group.identity && candidate.role == which
                    })
                })
            };
            let reader = role(GroupRole::Reader);
            let picture = role(GroupRole::Picture);
            let r = if reader.is_some() { F::ONE } else { F::ZERO };
            let m = if picture.is_some() { F::ONE } else { r };
            let p = picture.map_or([F::ZERO; 4], |i| samples[i]);
            let f = reader.map_or([F::ZERO; 4], |i| samples[i]);
            let (value, coverage) = match group.mode {
                GroupMode::BackdropPicture => {
                    let behind = F::ONE.sub(p[3]);
                    let value = std::array::from_fn(|channel| {
                        m.mul(p[channel]).add(r.mul(behind).mul(f[channel]))
                    });
                    let coverage = r.add(m.sub(r).mul(p[3]));
                    (value, coverage)
                }
                GroupMode::FilteredGroup => {
                    let value = std::array::from_fn(|channel| m.mul(p[channel]));
                    let coverage = r.add(m.sub(r).mul(p[3]));
                    (value, coverage)
                }
                GroupMode::NamedFilteredGroup => {
                    let value = std::array::from_fn(|channel| m.mul(p[channel]));
                    let coverage = m.mul(p[3]);
                    (value, coverage)
                }
                GroupMode::NamedBackdropPicture => {
                    let behind = F::ONE.sub(p[3]);
                    let value = std::array::from_fn(|channel| {
                        m.mul(p[channel]).add(r.mul(behind).mul(f[channel]))
                    });
                    let coverage = m.mul(p[3]).add(r.mul(behind).mul(f[3]));
                    (value, coverage)
                }
            };
            (
                group_source_with_scope(value, coverage, group.opacity, group.mode, outside),
                F::ONE.sub(group.opacity.mul(coverage)),
            )
        } else {
            match ops[index] {
                FastOp::Over => (samples[index], F::ONE.sub(samples[index][3])),
                FastOp::Replace(opacity) => (
                    samples[index].map(|value| value.mul(opacity)),
                    F::ONE.sub(opacity),
                ),
            }
        };
        out = std::array::from_fn(|channel| source[channel].add(keep.mul(out[channel])));
    }
    Ok(out)
}

/// Validate the semantic group before any tier may decide output bytes.
pub(crate) fn validate_groups(
    elements: &[RunElement<'_>],
    paintings: &[usize],
    groups: &[Option<Group>],
    px: i32,
    py: i32,
) -> Result<(), DecisionError> {
    resource_scope(px, py, || {
        validate_groups_inner(elements, paintings, groups, px, py)
    })
}

fn validate_groups_inner(
    elements: &[RunElement<'_>],
    paintings: &[usize],
    groups: &[Option<Group>],
    px: i32,
    py: i32,
) -> Result<(), DecisionError> {
    assert_eq!(paintings.len(), elements.len());
    assert_eq!(groups.len(), elements.len());
    for (i, group) in groups.iter().enumerate() {
        let Some(group) = group else { continue };
        if group.opacity < Q::from_integer(0.into()) || group.opacity > Q::from_integer(1.into()) {
            return Err(DecisionError::InconsistentGlassGroup {
                px,
                py,
                identity: group.identity,
            });
        }
        for j in 0..i {
            let Some(other) = &groups[j] else { continue };
            if group.identity != other.identity {
                continue;
            }
            let same_support = match (
                &elements[i].footprint.support,
                &elements[j].footprint.support,
            ) {
                (None, None) => true,
                (Some(a), Some(b)) => super::coplanar::same_plane(a, b),
                _ => false,
            };
            if paintings[i] != paintings[j]
                || elements[i].block != elements[j].block
                || group.opacity != other.opacity
                || group.mode != other.mode
                || !same_support
                || elements[i].footprint.nested_order.len()
                    != elements[j].footprint.nested_order.len()
                || !elements[i]
                    .footprint
                    .nested_order
                    .iter()
                    .zip(&elements[j].footprint.nested_order)
                    .all(|((a, sa), (b, sb))| a == b && super::coplanar::same_plane(sa, sb))
                || elements[i].footprint.scale != elements[j].footprint.scale
            {
                return Err(DecisionError::InconsistentGlassGroup {
                    px,
                    py,
                    identity: group.identity,
                });
            }
        }
    }
    Ok(())
}

/// Exact geometric dependencies behind an extended glass marker. Each
/// candidate is one convex footprint clipped by the reader pixel and the
/// exact depth half-plane; no subtraction of multi-element mask areas is
/// needed. Exact algebraic boundary-piece existence decides positive area,
/// including tangencies, without an area enclosure or precision ceiling.
pub(crate) fn behind_elements(
    elements: &[RunElement<'_>],
    marker: usize,
    tile: [i32; 4],
) -> Result<Vec<usize>, DecisionError> {
    resource_scope(tile[0], tile[1], || {
        behind_elements_inner(elements, marker, tile)
    })
}

fn behind_elements_inner(
    elements: &[RunElement<'_>],
    marker: usize,
    tile: [i32; 4],
) -> Result<Vec<usize>, DecisionError> {
    use super::geometry::{Class, DLine};
    let [x0, y0, x1, y1] = tile;
    let missing = || DecisionError::MissingBackdropMarker {
        px: x0,
        py: y0,
        marker,
    };
    let mark = elements.get(marker).ok_or_else(missing)?;
    if mark
        .footprint
        .support
        .as_ref()
        .is_some_and(|s| s.n[2].is_zero())
    {
        return Err(missing());
    }
    let visible: Vec<_> = elements
        .iter()
        .map(|e| Visible {
            footprint: e.footprint,
            block: e.block,
            painting: None,
        })
        .collect();
    let q = |v: i32| Q::from_integer(v.into());
    let mut result = Vec::new();
    for (index, element) in elements.iter().enumerate() {
        if index == marker
            || element.block > mark.block
            || element
                .footprint
                .support
                .as_ref()
                .is_some_and(|s| s.n[2].is_zero())
        {
            continue;
        }
        let line =
            if element.block < mark.block || !super::partition::by_depth(&visible, mark.block) {
                if element.block == mark.block && index > marker {
                    continue;
                }
                None
            } else if let (Some(a), Some(b)) = mark.footprint.order_supports(element.footprint) {
                let scale = super::q32(element.footprint.scale).expect("finite footprint scale");
                let line = a.difference(b, &scale).ok_or_else(missing)?;
                if line.a.is_zero() && line.b.is_zero() {
                    if line.c.is_negative() || (line.c.is_zero() && index > marker) {
                        continue;
                    }
                    None
                } else {
                    Some(line)
                }
            } else {
                if index > marker {
                    continue;
                }
                None
            };
        'pixels: for py in y0..y1 {
            for px in x0..x1 {
                if ![(px, py), (px + 1, py), (px + 1, py + 1), (px, py + 1)]
                    .iter()
                    .all(|&(x, y)| mark.footprint.contains(&q(x), &q(y)))
                {
                    return Err(missing());
                }
                if element.footprint.classify(px, py) == Class::Outside {
                    continue;
                }
                let mut lines = vec![
                    DLine {
                        a: q(1),
                        b: q(0),
                        c: -q(px),
                    },
                    DLine {
                        a: q(-1),
                        b: q(0),
                        c: q(px + 1),
                    },
                    DLine {
                        a: q(0),
                        b: q(1),
                        c: -q(py),
                    },
                    DLine {
                        a: q(0),
                        b: q(-1),
                        c: q(py + 1),
                    },
                ];
                if let Some(line) = &line {
                    lines.push(line.clone());
                }
                let Some(region) = super::area::Region::new(&lines, &[element.footprint], px, py)
                else {
                    continue;
                };
                if region.has_positive_area() {
                    result.push(index);
                    break 'pixels;
                }
            }
        }
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_pixel_scoped(
    elements: &[RunElement<'_>],
    marker: Option<usize>,
    paintings: Option<&[usize]>,
    groups: Option<&[Option<Group>]>,
    group_masks: Option<&[Q]>,
    samples: &[[Q; 4]],
    destination: GroupDestination<'_, Q>,
    space: Space,
    px: i32,
    py: i32,
) -> Result<Decided, DecisionError> {
    resource_scope(px, py, || {
        evaluate_pixel_refining(
            elements,
            marker,
            paintings,
            groups,
            group_masks,
            samples,
            destination,
            space,
            px,
            py,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_pixel_refining(
    elements: &[RunElement<'_>],
    marker: Option<usize>,
    paintings: Option<&[usize]>,
    groups: Option<&[Option<Group>]>,
    group_masks: Option<&[Q]>,
    samples: &[[Q; 4]],
    destination: GroupDestination<'_, Q>,
    space: Space,
    px: i32,
    py: i32,
) -> Result<Decided, DecisionError> {
    if let Some(marker) = marker.filter(|&i| i >= elements.len()) {
        return Err(DecisionError::MissingBackdropMarker { px, py, marker });
    }
    #[cfg(test)]
    if FORCE_UNDECIDED.with(std::cell::Cell::get) {
        return Err(DecisionError::ForcedForTest { px, py });
    }
    let visible: Vec<Visible<'_>> = elements
        .iter()
        .enumerate()
        .map(|(i, e)| Visible {
            footprint: e.footprint,
            block: e.block,
            painting: paintings.map(|p| p[i]),
        })
        .collect();
    let ops: Vec<ElementOp> = elements.iter().map(|e| e.op.clone()).collect();
    evaluate_pixel_refining_prepared(
        &visible,
        &ops,
        None,
        marker,
        groups,
        group_masks,
        samples,
        destination,
        space,
        px,
        py,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_pixel_refining_prepared(
    visible: &[Visible<'_>],
    ops: &[ElementOp],
    static_order: Option<&[usize]>,
    marker: Option<usize>,
    groups: Option<&[Option<Group>]>,
    group_masks: Option<&[Q]>,
    samples: &[[Q; 4]],
    destination: GroupDestination<'_, Q>,
    space: Space,
    px: i32,
    py: i32,
) -> Result<Decided, DecisionError> {
    let (dst, scope_over_target, outside) = destination.parts();
    let zero = scope_over_target.then(|| std::array::from_fn(|_| Q::zero()));
    let fold_dst = zero.as_ref().unwrap_or(dst);
    let under = scope_over_target.then_some(dst);
    if marker.is_none()
        && let Some(groups) = groups
        && let Some(decided) = fast_grouped_full(
            visible,
            ops,
            static_order,
            groups,
            group_masks.expect("group masks accompany group metadata"),
            samples,
            fold_dst,
            under,
            outside,
            space,
            px,
            py,
        )
        .map_err(|identity| DecisionError::InconsistentGlassGroup { px, py, identity })?
    {
        return Ok(decided);
    }
    if marker.is_none()
        && groups.is_none()
        && !scope_over_target
        && let Some(decided) = fast(visible, ops, static_order, samples, dst, space, (px, py))
    {
        return Ok(decided);
    }
    let fold_region = |order: &[usize]| {
        let order = if let Some(marker) = marker {
            let at = order
                .iter()
                .position(|&i| i == marker)
                .ok_or(DecisionError::MissingBackdropMarker { px, py, marker })?;
            &order[at + 1..]
        } else {
            order
        };
        let colour = match groups {
            None => fold(order, ops, samples, fold_dst),
            Some(groups) => super::group::fold_with_scope_underlay(
                order,
                ops,
                samples,
                group_masks.expect("group masks accompany group metadata"),
                groups,
                fold_dst,
                outside,
            )
            .map_err(|identity| DecisionError::InconsistentGlassGroup { px, py, identity })?,
        };
        Ok(scope_over(colour, under))
    };
    if sampled::dense(visible.iter().map(|e| e.footprint), px, py)
        || sampled::dense_cuts(visible, px, py)
    {
        let mut total: [Q; 4] = std::array::from_fn(|_| Q::zero());
        for (order, count) in sampled::regions(visible, px, py) {
            let colour = fold_region(&order)?;
            let area = Q::new(count.into(), sampled::SAMPLES.into());
            for (sum, c) in total.iter_mut().zip(colour) {
                *sum += c * &area;
            }
        }
        return Ok(Decided {
            byte: quantise(space, &total),
            procedure: Procedure::Sampled,
        });
    }
    let mut p = FIRST_BITS;
    loop {
        let part = match partition(visible, px, py, p) {
            Ok(part) => part,
            Err(CoverageError::Allocation) => {
                return Err(DecisionError::Allocation { px, py });
            }
            Err(CoverageError::Precision) => {
                p = super::precision::add(p, p);
                continue;
            }
        };
        // The regions tile the pixel. When every region composites to the
        // same value, that value is exact independent of its areas.
        let folds: Vec<_> = part
            .regions
            .iter()
            .map(|r| fold_region(&r.order))
            .collect::<Result<_, _>>()?;
        if let Some(first) = folds.first()
            && folds.iter().all(|f| f == first)
        {
            return Ok(Decided {
                byte: quantise(space, first),
                procedure: Procedure::Exact,
            });
        }
        let mut v = value(&part, &folds, p);
        if decide(space, &v).is_none() {
            exact_thresholds(space, &part, &folds, &mut v);
        }
        if let Some(byte) = decide(space, &v) {
            let procedure = if part.exact {
                Procedure::Exact
            } else {
                Procedure::Refined(p)
            };
            return Ok(Decided { byte, procedure });
        }
        if part.exact {
            // An exact value always decides; unreachable by construction.
            let exact: [Q; 4] = std::array::from_fn(|c| v[c].lo.clone());
            return Ok(Decided {
                byte: quantise(space, &exact),
                procedure: Procedure::Exact,
            });
        }
        p = super::precision::add(p, p);
    }
}

/// The value of a stored byte texel in `space` (premultiplied).
pub(crate) fn decode(space: Space, texel: [u8; 4]) -> [Q; 4] {
    let a = Q::new(i64::from(texel[3]).into(), 255.into());
    match space {
        Space::Linear => {
            let c = |k: u8| {
                Q::new(
                    i64::from(table::LINEAR[usize::from(k)]).into(),
                    (1_i64 << 24).into(),
                )
            };
            [c(texel[0]), c(texel[1]), c(texel[2]), a]
        }
        Space::Encoded => {
            let c = |k: u8| Q::new(i64::from(k).into(), 255.into());
            [c(texel[0]), c(texel[1]), c(texel[2]), a]
        }
    }
}

#[cfg(test)]
mod separation_tests {
    use super::*;
    #[test]
    fn certified_equality_snaps_the_complete_weighted_threshold() {
        // A legitimate conservative enclosure of exact area 1/4. The
        // independent value is (1/4)*(2/255)=1/510, a tie that must go up.
        // This exercises the certificate path without a huge true-log tie.
        let area = Q::new(1.into(), 4.into());
        let epsilon = Q::new(
            1.into(),
            crate::coverage::backend::BigInt::one() << 256usize,
        );
        let remainder = Q::one() - &area;
        let partition = Partition {
            regions: vec![
                super::super::partition::PixelRegion {
                    order: vec![0],
                    area: Iv::new(&area - &epsilon, &area + &epsilon),
                    form: super::super::separation::Form::rational(&area),
                },
                super::super::partition::PixelRegion {
                    order: Vec::new(),
                    area: Iv::new(&remainder - &epsilon, &remainder + &epsilon),
                    form: super::super::separation::Form::rational(&remainder),
                },
            ],
            arcs: 0u8.into(),
            exact: false,
        };
        let folds = [
            [
                Q::zero(),
                Q::zero(),
                Q::zero(),
                Q::new(2.into(), 255.into()),
            ],
            std::array::from_fn(|_| Q::zero()),
        ];
        let mut values = value(&partition, &folds, 256);
        assert!(decide(Space::Encoded, &values).is_none());
        exact_thresholds(Space::Encoded, &partition, &folds, &mut values);
        assert_eq!(decide(Space::Encoded, &values), Some([0, 0, 0, 1]));
        assert_eq!(values[3], Iv::point(Q::new(1.into(), 510.into())));
    }

    #[test]
    fn equal_channels_cancel_partition_areas_before_separation() {
        // The two regions tile the pixel. Their red value is identically
        // 1/6, while alpha differs. Red therefore has no arc/log term at
        // all: Σ Aᵢ·(1/6) = 1/6 exactly, even when neither area is exact.
        let area = Q::new(7.into(), 13.into());
        let epsilon = Q::new(
            1.into(),
            crate::coverage::backend::BigInt::one() << 128usize,
        );
        let remainder = Q::one() - &area;
        let partition = Partition {
            regions: vec![
                super::super::partition::PixelRegion {
                    order: vec![0],
                    area: Iv::new(&area - &epsilon, &area + &epsilon),
                    form: super::super::separation::Form::rational(&area),
                },
                super::super::partition::PixelRegion {
                    order: vec![1, 0],
                    area: Iv::new(&remainder - &epsilon, &remainder + &epsilon),
                    form: super::super::separation::Form::rational(&remainder),
                },
            ],
            arcs: 1u8.into(),
            exact: false,
        };
        let red = Q::new(1.into(), 6.into());
        let folds = [
            [red.clone(), Q::zero(), Q::zero(), Q::one()],
            [
                red.clone(),
                Q::zero(),
                Q::zero(),
                Q::new(2.into(), 3.into()),
            ],
        ];
        let values = value(&partition, &folds, 64);
        assert_eq!(values[0], Iv::point(red));
        assert_ne!(values[3].lo, values[3].hi);
    }

    #[test]
    fn positive_delta_zero_area_boundary_sliver_cannot_cross_a_byte_tie() {
        // A straight/arc cell can leave a formal region exactly on the
        // pixel boundary. Its analytic enclosure straddles zero, but area
        // is nonnegative. Rebase on the dominant region and intersect the
        // sliver with [0,1]: the true blue is at the 1/2 tie or above, so
        // the stored byte is unambiguously 128 without a huge zero proof.
        let epsilon = Q::new(1.into(), crate::coverage::backend::BigInt::one() << 64usize);
        let partition = Partition {
            regions: vec![
                super::super::partition::PixelRegion {
                    order: vec![1],
                    area: Iv::new(-epsilon.clone(), epsilon.clone()),
                    form: super::super::separation::Form::zero(),
                },
                super::super::partition::PixelRegion {
                    order: vec![1, 0],
                    area: Iv::new(&Q::one() - &epsilon, &Q::one() + &epsilon),
                    form: super::super::separation::Form::rational(&Q::one()),
                },
            ],
            arcs: 0u8.into(),
            exact: false,
        };
        let folds = [
            [Q::zero(), Q::zero(), Q::new(5.into(), 6.into()), Q::one()],
            [Q::zero(), Q::zero(), Q::new(1.into(), 2.into()), Q::one()],
        ];
        let values = value(&partition, &folds, 64);
        assert_eq!(decide(Space::Encoded, &values), Some([0, 0, 128, 255]));
    }

    #[test]
    fn a_proven_nonzero_sliver_is_not_snapped_to_the_dominant_tie() {
        // The same dominant 1/2 blue, but now the smaller region has a
        // strictly positive area and a lower value. Its exact contribution
        // must move the result below the tie (exactly 47/96, byte 125); the
        // [0,1] measure intersection is not a zero-area heuristic.
        let area = Q::new(1.into(), 16.into());
        let remainder = Q::one() - &area;
        let partition = |uncertainty: Q| Partition {
            regions: vec![
                super::super::partition::PixelRegion {
                    order: vec![1],
                    area: Iv::new(&area - &uncertainty, &area + &uncertainty),
                    form: super::super::separation::Form::rational(&area),
                },
                super::super::partition::PixelRegion {
                    order: vec![1, 0],
                    area: Iv::new(&remainder - &uncertainty, &remainder + &uncertainty),
                    form: super::super::separation::Form::rational(&remainder),
                },
            ],
            arcs: 0u8.into(),
            exact: false,
        };
        let folds = [
            [Q::zero(), Q::zero(), Q::new(1.into(), 3.into()), Q::one()],
            [Q::zero(), Q::zero(), Q::new(1.into(), 2.into()), Q::one()],
        ];

        // At coarse precision the enclosure still touches the 1/2 byte
        // threshold. The exact form proves the true value is 47/96, not
        // equality with the threshold, so threshold snapping must refuse.
        let broad = partition(Q::new(1.into(), 8.into()));
        let mut broad_values = value(&broad, &folds, 64);
        assert_eq!(decide(Space::Encoded, &broad_values), None);
        exact_thresholds(Space::Encoded, &broad, &folds, &mut broad_values);
        assert_eq!(decide(Space::Encoded, &broad_values), None);

        let partition = partition(Q::new(1.into(), 1024.into()));
        let values = value(&partition, &folds, 64);
        assert_eq!(decide(Space::Encoded, &values), Some([0, 0, 125, 255]));
        assert!(values[2].hi < Q::new(1.into(), 2.into()));
    }
}

/// Statistics of an image evaluation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ImageStats {
    pub(crate) pixels: u64,
    pub(crate) exact: u64,
    pub(crate) refined: u64,
    pub(crate) sampled: u64,
    pub(crate) interior: u64,
}

/// Evaluates a run into `target` (row-major `width × height` texels whose
/// top-left is device pixel `origin`): every pixel any element touches is
/// decided and stored once; the others keep their bytes. `sample(i, x, y)`
/// is element `i`'s canonical sample at device pixel `(x, y)`.
pub(crate) fn evaluate_image(
    elements: &[RunElement<'_>],
    sample: &dyn Fn(usize, i32, i32) -> [Q; 4],
    target: &mut [[u8; 4]],
    width: u32,
    height: u32,
    origin: [i32; 2],
    space: Space,
) -> Result<ImageStats, DecisionError> {
    let mut stats = ImageStats::default();
    let (w, h) = (
        i32::try_from(width).unwrap_or(i32::MAX),
        i32::try_from(height).unwrap_or(i32::MAX),
    );
    // Only pixels some footprint may touch.
    let mut x0 = i32::MAX;
    let mut y0 = i32::MAX;
    let mut x1 = i32::MIN;
    let mut y1 = i32::MIN;
    for e in elements {
        let b = e.footprint.bbox;
        x0 = x0.min(b[0]);
        y0 = y0.min(b[1]);
        x1 = x1.max(b[2]);
        y1 = y1.max(b[3]);
    }
    let x0 = x0.max(origin[0]);
    let y0 = y0.max(origin[1]);
    let x1 = x1.min(origin[0].saturating_add(w));
    let y1 = y1.min(origin[1].saturating_add(h));
    let zero: [Q; 4] = std::array::from_fn(|_| Q::zero());
    for py in y0..y1 {
        for px in x0..x1 {
            let classes: Vec<_> = resource_scope(px, py, || {
                Ok(elements
                    .iter()
                    .map(|e| e.footprint.classify(px, py))
                    .collect())
            })?;
            if classes
                .iter()
                .all(|c| *c == super::geometry::Class::Outside)
            {
                continue;
            }
            // In i64: the row offset of a large image overflows i32 (GATE
            // F-R13); px, py lie inside the clamped target window.
            let idx = (i64::from(py) - i64::from(origin[1])) * i64::from(w)
                + (i64::from(px) - i64::from(origin[0]));
            let idx = usize::try_from(idx).expect("inside the target window");
            let dst = decode(space, target[idx]);
            let samples: Vec<[Q; 4]> = resource_scope(px, py, || {
                Ok((0..elements.len())
                    .map(|i| {
                        if classes[i] == super::geometry::Class::Outside {
                            zero.clone()
                        } else {
                            sample(i, px, py)
                        }
                    })
                    .collect())
            })?;
            let d = evaluate_pixel(elements, &samples, &dst, space, px, py)?;
            target[idx] = d.byte;
            stats.pixels += 1;
            match d.procedure {
                Procedure::Exact | Procedure::Fast => stats.exact += 1,
                Procedure::Refined(_) => stats.refined += 1,
                Procedure::Sampled => stats.sampled += 1,
            }
            if classes.iter().all(|c| *c != super::geometry::Class::Edge) {
                stats.interior += 1;
            }
        }
    }
    Ok(stats)
}

pub(crate) fn resource_scope<T>(
    px: i32,
    py: i32,
    f: impl FnOnce() -> Result<T, DecisionError>,
) -> Result<T, DecisionError> {
    super::precision::catch(f).unwrap_or_else(|error| {
        Err(match error {
            super::precision::ResourceError::AddressCapacity { minimum_bytes } => {
                DecisionError::AddressCapacity {
                    px,
                    py,
                    minimum_bytes,
                }
            }
            super::precision::ResourceError::IntegerBackendCapacity(capacity) => {
                DecisionError::IntegerBackendCapacity { px, py, capacity }
            }
        })
    })
}

#[cfg(test)]
#[test]
fn backend_resource_maps_without_catching_other_panics() {
    let capacity = super::backend::IntegerBackendCapacity {
        operation: "symbolic boundary",
        limit: super::backend::CapacityLimit::BitCount,
        required: u64::MAX as u128 + 1,
    };
    let mapped: Result<(), DecisionError> =
        resource_scope(7, 9, || std::panic::panic_any(capacity));
    assert_eq!(
        mapped,
        Err(DecisionError::IntegerBackendCapacity {
            px: 7,
            py: 9,
            capacity
        })
    );
    let panic =
        std::panic::catch_unwind(|| resource_scope::<()>(7, 9, || std::panic::panic_any(42u32)))
            .unwrap_err();
    assert_eq!(*panic.downcast::<u32>().unwrap(), 42);
}
