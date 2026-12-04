//! One semantic glass operation across independent reader/picture coverage.
use super::{Q, run::ElementOp};
use num_traits::One;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupRole {
    Reader,
    Picture,
}

/// What the two group roles mean at the final semantic store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupMode {
    /// `Picture` is P and `Reader` is F; form P over F before Replace.
    BackdropPicture,
    /// `Picture` is the intentionally stored, post-filter G. `Reader` is
    /// only the backdrop mask which selects Replace rather than Over.
    FilteredGroup,
    /// Named F has an authored post-filter G, but the selected source is an
    /// external backdrop. G therefore composites Over the existing prefix;
    /// unlike [`Self::FilteredGroup`], Reader membership is not Replace.
    NamedFilteredGroup,
    /// Named F with authored P and no post-filter. P over F is an ordinary
    /// external backdrop result, so retention follows the composed source
    /// alpha rather than the Reader membership mask.
    NamedBackdropPicture,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Group {
    pub(crate) identity: usize,
    pub(crate) role: GroupRole,
    pub(crate) mode: GroupMode,
    pub(crate) opacity: Q,
}

#[cfg(test)]
pub(crate) fn fold(
    order: &[usize],
    ops: &[ElementOp],
    samples: &[[Q; 4]],
    masks: &[Q],
    groups: &[Option<Group>],
    dst: &[Q; 4],
) -> Result<[Q; 4], usize> {
    fold_with_scope_underlay(order, ops, samples, masks, groups, dst, None)
}

/// Fold one exact region over the native prefix and, when this is a
/// continued authored Root, preserve the independent outside underlay
/// through the transparent part of the replaced scope.
pub(crate) fn fold_with_scope_underlay(
    order: &[usize],
    ops: &[ElementOp],
    samples: &[[Q; 4]],
    masks: &[Q],
    groups: &[Option<Group>],
    dst: &[Q; 4],
    outside: Option<&[Q; 4]>,
) -> Result<[Q; 4], usize> {
    debug_assert_eq!(samples.len(), masks.len());
    let mut out = dst.clone();
    let mut seen = Vec::new();
    for &index in order.iter().rev() {
        let (source, keep) = if let Some(group) = &groups[index] {
            if seen.contains(&group.identity) {
                continue;
            }
            seen.push(group.identity);
            // A split role is one canonical operand. Overlap may not select
            // different samples according to incidental vector ordering.
            for &i in order {
                if let Some(g) = &groups[i]
                    && g.identity == group.identity
                {
                    if g.opacity != group.opacity {
                        return Err(group.identity);
                    }
                    for &j in order {
                        if groups[j].as_ref().is_some_and(|other| {
                            other.identity == g.identity && other.role == g.role
                        }) && (samples[i] != samples[j] || masks[i] != masks[j])
                        {
                            return Err(group.identity);
                        }
                    }
                }
            }
            let role = |which| {
                order.iter().copied().find(|&i| {
                    groups[i]
                        .as_ref()
                        .is_some_and(|g| g.identity == group.identity && g.role == which)
                })
            };
            let reader = role(GroupRole::Reader);
            let picture = role(GroupRole::Picture);
            let zero = Q::from_integer(0.into());
            let r = reader.map_or_else(|| zero.clone(), |i| masks[i].clone());
            // A Reader-only region has no Picture/G operand, so m cannot
            // affect either formula independently of r. Using m=r keeps
            // the invariant explicit without inventing a missing sample.
            let m = picture.map_or_else(|| r.clone(), |i| masks[i].clone());
            if r < zero || m < r || m > Q::one() {
                return Err(group.identity);
            }
            let p = picture.map_or_else(
                || std::array::from_fn(|_| zero.clone()),
                |i| samples[i].clone(),
            );
            let f = reader.map_or_else(
                || std::array::from_fn(|_| zero.clone()),
                |i| samples[i].clone(),
            );
            let (value, coverage) = match group.mode {
                GroupMode::BackdropPicture => {
                    // P and F stay unmasked in Stage S. The outer warp mask
                    // m applies to P once; Reader membership r selects the
                    // backdrop term and Replace retention independently.
                    let behind = Q::one() - &p[3];
                    let value = std::array::from_fn(|c| &m * &p[c] + &r * &behind * &f[c]);
                    let coverage = &r + (&m - &r) * &p[3];
                    (value, coverage)
                }
                GroupMode::FilteredGroup => {
                    // G is the intentional post-C store. Its alpha controls
                    // only the outer spill (m-r); Reader membership is an
                    // alpha-independent Replace mask, including transparent
                    // G. This prevents both backdrop double-counting and
                    // accidental preservation under an alpha-zero filter.
                    let value = std::array::from_fn(|c| &m * &p[c]);
                    let coverage = &r + (&m - &r) * &p[3];
                    (value, coverage)
                }
                GroupMode::NamedFilteredGroup => {
                    // Named F is external to the target prefix. The retained
                    // post-filter G is one ordinary Over operand; its alpha,
                    // not Reader membership, determines target retention.
                    let value = std::array::from_fn(|c| &m * &p[c]);
                    let coverage = &m * &p[3];
                    (value, coverage)
                }
                GroupMode::NamedBackdropPicture => {
                    let behind = Q::one() - &p[3];
                    let value = std::array::from_fn(|c| &m * &p[c] + &r * &behind * &f[c]);
                    let coverage = &m * &p[3] + &r * &behind * &f[3];
                    (value, coverage)
                }
            };
            let keep = Q::one() - &group.opacity * &coverage;
            let source = if let Some(outside) = outside
                && matches!(
                    group.mode,
                    GroupMode::BackdropPicture | GroupMode::FilteredGroup
                ) {
                // Fill the group alpha missing inside its independently
                // replaced coverage. Never discard prior rounding in dst.
                let gap = (&coverage - &value[3]) * &group.opacity;
                std::array::from_fn(|c| &value[c] * &group.opacity + &gap * &outside[c])
            } else {
                value.map(|v| v * &group.opacity)
            };
            (source, keep)
        } else {
            match &ops[index] {
                ElementOp::Over => (samples[index].clone(), Q::one() - &samples[index][3]),
                ElementOp::Replace { opacity } => (
                    samples[index].clone().map(|v| v * opacity),
                    Q::one() - opacity,
                ),
            }
        };
        out = std::array::from_fn(|c| &source[c] + &keep * &out[c]);
    }
    Ok(out)
}

#[cfg(test)]
mod scoped_history_proof {
    use super::*;
    use crate::coverage::run::{Space, decode, quantise};

    #[test]
    fn paired_root_fold_uses_native_actual_and_outside_values_independently() {
        let quarter = Q::new(1.into(), 4.into());
        let half = Q::new(1.into(), 2.into());
        let three_quarters = Q::new(3.into(), 4.into());
        let zero = Q::from_integer(0.into());
        let order = [1, 0];
        let ops = [ElementOp::Over, ElementOp::Over];
        let groups = [GroupRole::Reader, GroupRole::Picture].map(|role| {
            Some(Group {
                identity: 1,
                role,
                mode: GroupMode::BackdropPicture,
                opacity: half.clone(),
            })
        });
        let samples = [
            [zero.clone(), zero.clone(), half.clone(), half.clone()],
            [quarter.clone(), zero.clone(), zero.clone(), half],
        ];
        let masks = [quarter, three_quarters];
        let outside = decode(Space::Encoded, [0, 128, 0, 128]);
        let actual = decode(Space::Encoded, [0, 96, 0, 160]);
        let direct = fold(&order, &ops, &samples, &masks, &groups, &actual).unwrap();
        assert_eq!(quantise(Space::Encoded, &direct), [24, 72, 8, 176]);

        // The C contribution is (3/32,0,1/32,7/32), N retains 3/4,
        // and the replaced scope owes one thirty-second of O.
        let continued = fold_with_scope_underlay(
            &order,
            &ops,
            &samples,
            &masks,
            &groups,
            &actual,
            Some(&outside),
        )
        .unwrap();
        assert_eq!(quantise(Space::Encoded, &continued), [24, 76, 8, 180]);
    }
}
