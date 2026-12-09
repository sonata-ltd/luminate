//! Gradient-specific `<length-percentage>` helpers: symbolic stop
//! ordering and the motion of a stop copied a period on.

use crate::structured::Leaves;
use crate::values::length_percentage::{Moving, Node, State as LpState};
use crate::values::{LengthPercentage, Offset};

/// An affine value equal to `value` on non-negative reference lengths, when
/// its comparisons can be decided symbolically. Used only to keep a
/// symbolic fix-up maximum small.
pub(super) fn ordering_offset(value: &LengthPercentage) -> Option<Offset> {
    if let Some(offset) = value.as_offset() {
        return offset.is_finite().then_some(offset);
    }
    let (affine, terms) = value.split();
    let [(1.0, node)] = terms else { return None };
    if affine != Offset::ZERO {
        return None;
    }
    let max = |a: Offset, b| Some(if a.cmp_on_line(b)?.is_ge() { a } else { b });
    let min = |a: Offset, b| Some(if a.cmp_on_line(b)?.is_le() { a } else { b });
    let children = node.children();
    let first = ordering_offset(children.first()?)?;
    match node {
        Node::Min(_) => children[1..]
            .iter()
            .try_fold(first, |a, child| min(a, ordering_offset(child)?)),
        Node::Max(_) => children[1..]
            .iter()
            .try_fold(first, |a, child| max(a, ordering_offset(child)?)),
        Node::Clamp(_) => {
            let mid = ordering_offset(children.get(1)?)?;
            let high = ordering_offset(children.get(2)?)?;
            max(first, min(mid, high)?)
        }
    }
}

/// Gives `copy` — a resting state of `source` shifted `turns` periods
/// (`last − first`) on, as [`LengthPercentage::shifted`] forms it (a stop
/// copied for a common cycle) — the motion that sum has, so the copy shows
/// continuity in position and velocity.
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
    let period = Moving::of(last, leaves).combine(1.0, &Moving::of(first, leaves), -1.0);
    let shifted = Moving::of(source, leaves).combine(1.0, &period, turns);
    shifted.apply(copy, leaves)
}

/// Sets the pixel leaf (at rest where it is) moving at `velocity`.
pub(super) fn move_px(state: &LpState, velocity: f32, leaves: &mut Leaves<'_>) {
    let position = leaves.value(state.px);
    leaves.reseat(state.px, position, velocity, position);
}
