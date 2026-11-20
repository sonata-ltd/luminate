//! [`TransformPose`]: a transform at one instant of its transition, resolved
//! against an explicit reference box.

use std::sync::{Arc, OnceLock};

use iced_core::Size;

use super::list::TransformList;

/// Where a transform transition starts.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Start {
    /// A concrete starting list: the authored list a run began from, or the
    /// snapshot an interruption resolved.
    Resolved(TransformList),
    /// An interruption whose pose needed a reference box that was not yet
    /// known. Shared by every handle, pose and later run that starts from
    /// it, with the one snapshot it resolves to.
    Pending(Arc<Pending>),
}

/// An interrupted run's ends and how far it had come, and the snapshot of
/// that pose once a box is known: resolved once, against the first box any
/// reader brings, and kept for as long as anything refers to it — a pose
/// saved before a later retarget included.
#[derive(Debug, PartialEq)]
pub(crate) struct Pending {
    pub(crate) from: TransformList,
    pub(crate) to: TransformList,
    pub(crate) at: f32,
    snapshot: OnceLock<TransformList>,
}

impl Pending {
    pub(crate) fn new(from: TransformList, to: TransformList, at: f32) -> Arc<Self> {
        Arc::new(Self {
            from,
            to,
            at,
            snapshot: OnceLock::new(),
        })
    }

    /// The snapshot, resolved against `reference` if nothing has resolved
    /// it yet; the same list for every reader once it has.
    fn resolve(&self, reference: Size) -> TransformList {
        self.snapshot
            .get_or_init(|| self.from.interpolate_at(&self.to, self.at, reference))
            .clone()
    }
}

/// The two ends of a transform transition, tagged with the run of the
/// progress track they belong to (see `Track::restart_with`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TransformEnds {
    pub(crate) from: Start,
    pub(crate) to: TransformList,
    pub(crate) run: u64,
    /// The progress this run comes to rest at — `1`, or `0` after an even
    /// number of alternating repetitions — published with the ends so that
    /// a target read never pairs these ends with another run's progress.
    pub(crate) rest: f32,
}

impl TransformEnds {
    /// The ends a new run starts from when the transition at `self` is
    /// interrupted at progress `at` and retargeted to `target`, with the
    /// reference box if the caller knows it.
    ///
    /// The interrupted pose becomes the new start and everything before it
    /// is discarded. A pending start is resolved first — by the snapshot it
    /// already has, or against `reference` — and the pose is taken from it.
    /// Where the pose needs a box nobody has given, the interrupted ends are
    /// kept, pending, until the first resolve. A run whose own start is
    /// still pending and is interrupted with no box keeps that pending
    /// start: such a run has not been resolved, so has not been drawn, and
    /// its own progress is not a pose anything has shown.
    pub(crate) fn interrupted(
        &self,
        at: f32,
        target: TransformList,
        run: u64,
        rest: f32,
        reference: Option<Size>,
    ) -> Self {
        let start = match (&self.from, reference) {
            (Start::Resolved(from), _) => Some(from.clone()),
            (Start::Pending(pending), _) if pending.snapshot.get().is_some() => {
                pending.snapshot.get().cloned()
            }
            (Start::Pending(pending), Some(reference)) => Some(pending.resolve(reference)),
            (Start::Pending(_), None) => None,
        };
        let from = match start {
            Some(from) => match from.try_interpolate(&self.to, at, reference) {
                Some(snapshot) => Start::Resolved(snapshot),
                None => Start::Pending(Pending::new(from, self.to.clone(), at)),
            },
            None => self.from.clone(),
        };
        Self {
            from,
            to: target,
            run,
            rest,
        }
    }
}

/// A transform at one instant, waiting for the box it is drawn in.
///
/// What [`Motion::transform`](crate::Motion::transform) animates, read with
/// [`Anim::get`](crate::Anim::get), and what
/// [`TransformList`] converts into. A transform's percentages, and the
/// matrix a mismatched transition blends through, depend on the size of the
/// box it transforms, which the animation does not know; a widget that
/// does — `iced_texture_cache`'s layer, from its layout —
/// [resolves](Self::resolve) the pose against it.
#[derive(Clone)]
pub struct TransformPose {
    repr: Repr,
}

#[derive(Clone)]
enum Repr {
    List(TransformList),
    Blend { ends: Arc<TransformEnds>, t: f32 },
}

impl std::fmt::Debug for TransformPose {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.repr {
            Repr::List(list) => f.debug_tuple("TransformPose").field(list).finish(),
            Repr::Blend { ends, t, .. } => f
                .debug_struct("TransformPose")
                .field("ends", ends)
                .field("t", t)
                .finish(),
        }
    }
}

impl From<TransformList> for TransformPose {
    fn from(list: TransformList) -> Self {
        Self {
            repr: Repr::List(list),
        }
    }
}

impl From<TransformList> for crate::Anim<TransformPose> {
    fn from(list: TransformList) -> Self {
        Self::constant(list.into())
    }
}

impl Default for crate::Anim<TransformPose> {
    fn default() -> Self {
        Self::constant(TransformList::new().into())
    }
}

impl TransformPose {
    pub(crate) fn blend(ends: Arc<TransformEnds>, t: f32) -> Self {
        Self {
            repr: Repr::Blend { ends, t },
        }
    }

    /// The transform list at this instant, resolved against a box of
    /// `reference` size: the authored list itself at rest, the CSS blend
    /// ([`TransformList::interpolate_at`]) in between.
    ///
    /// An interrupted transition starts from its resolved pose at
    /// interruption. Its new authored target continues to resolve against
    /// the current reference box. When the interruption happened where no
    /// box was known — a retarget in `view`, the usual case — the pose is
    /// resolved against the box the first `resolve` after it is given, and
    /// that one snapshot is then shared by every handle on the transition:
    /// a transition read by boxes of different sizes starts each of them
    /// from the pose resolved for the first.
    #[must_use]
    pub fn resolve(&self, reference: Size) -> TransformList {
        let (ends, t) = match &self.repr {
            Repr::List(list) => return list.clone(),
            Repr::Blend { ends, t } => (ends, *t),
        };
        // A pending start resolves once, in the cell every reader of it
        // shares — handles, saved and cloned poses, and later runs that
        // started from it — so all of them read the one snapshot.
        let from = match &ends.from {
            Start::Resolved(from) => from.clone(),
            Start::Pending(pending) => pending.resolve(reference),
        };
        from.interpolate_at(&ends.to, t, reference)
    }
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)] // points, matrices and their coordinates
mod tests {
    use super::*;
    use arc_swap::ArcSwap;
    use iced_core::Degrees;

    #[test]
    fn a_list_resolves_to_itself() {
        let list = TransformList::new().rotate(Degrees(10.0));
        assert_eq!(
            TransformPose::from(list.clone()).resolve(Size::new(1.0, 1.0)),
            list
        );
    }

    #[test]
    fn an_interruption_without_a_box_waits_for_one_and_resolves_once() {
        use super::super::Offset;
        // A mismatched pair with a percentage: its blend needs the box.
        let from = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
        let to = TransformList::new().rotate(Degrees(90.0));
        let running = TransformEnds {
            from: Start::Resolved(from.clone()),
            to: to.clone(),
            run: 1,
            rest: 1.0,
        };
        let target = TransformList::new().scale(2.0, 2.0);
        let next = running.interrupted(0.5, target.clone(), 2, 1.0, None);
        assert!(matches!(next.from, Start::Pending(_)));

        let shared = Arc::new(ArcSwap::from_pointee(next));
        let pose = TransformPose::blend(shared.load_full(), 0.0);
        let reference = Size::new(40.0, 10.0);
        let start = pose.resolve(reference);
        assert_eq!(start, from.interpolate_at(&to, 0.5, reference));
        // Published: every later reader starts from the same snapshot,
        // whatever box it brings.
        let other = TransformPose::blend(shared.load_full(), 0.0);
        assert_eq!(other.resolve(Size::new(400.0, 400.0)), start);
        // The new authored target is kept as authored.
        assert_eq!(shared.load().to, target);
    }

    /// Review finding 4: a pose saved (or cloned) before another handle
    /// resolved the shared snapshot must read that snapshot, not one of its
    /// own against its own box.
    #[test]
    fn a_saved_pose_reads_the_snapshot_another_resolved() {
        use super::super::Offset;
        let from = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
        let to = TransformList::new().rotate(Degrees(90.0));
        let running = TransformEnds {
            from: Start::Resolved(from),
            to,
            run: 1,
            rest: 1.0,
        };
        let next = running.interrupted(0.5, TransformList::new().scale(2.0, 2.0), 2, 1.0, None);
        let shared = Arc::new(ArcSwap::from_pointee(next));
        let first = TransformPose::blend(shared.load_full(), 0.0);
        let saved = first.clone();
        let small = first.resolve(Size::new(40.0, 10.0));
        let large = saved.resolve(Size::new(400.0, 10.0));
        assert_eq!(large, small, "one snapshot, the first one resolved");
    }

    fn percentage_interruption() -> (TransformEnds, TransformList, TransformList) {
        use super::super::Offset;
        let from = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
        let to = TransformList::new().rotate(Degrees(90.0));
        let running = TransformEnds {
            from: Start::Resolved(from.clone()),
            to: to.clone(),
            run: 1,
            rest: 1.0,
        };
        let next = running.interrupted(0.5, TransformList::new().scale(2.0, 2.0), 2, 1.0, None);
        (next, from, to)
    }

    /// Review 2, finding 3: a saved pose keeps the snapshot it was resolved
    /// with even after the transition has been retargeted again.
    #[test]
    fn a_saved_pose_keeps_its_snapshot_past_a_retarget() {
        let (next, _, _) = percentage_interruption();
        let shared = Arc::new(ArcSwap::from_pointee(next));
        let saved = TransformPose::blend(shared.load_full(), 0.0);
        let first = saved.resolve(Size::new(40.0, 10.0));
        // A retarget replaces the shared ends.
        let current = shared.load_full();
        shared.store(Arc::new(current.interrupted(
            0.3,
            TransformList::new().skew_x(Degrees(5.0)),
            3,
            1.0,
            None,
        )));
        assert_eq!(saved.resolve(Size::new(400.0, 10.0)), first);
    }

    /// Review 2, finding 4: an interruption with an explicit box resolves a
    /// pending start against that box, not against whatever box resolves
    /// first afterwards.
    #[test]
    fn an_explicit_box_resolves_a_pending_start() {
        let (pending, from, to) = percentage_interruption();
        let target = TransformList::new().skew_x(Degrees(5.0));
        let small = Size::new(40.0, 10.0);
        let next = pending.interrupted(0.25, target.clone(), 3, 1.0, Some(small));
        let shared = Arc::new(ArcSwap::from_pointee(next));
        let pose = TransformPose::blend(shared.load_full(), 0.0);
        let expected = from.interpolate_at(&to, 0.5, small).interpolate_at(
            &TransformList::new().scale(2.0, 2.0),
            0.25,
            small,
        );
        assert_eq!(pose.resolve(Size::new(400.0, 10.0)), expected);
    }

    #[test]
    fn a_second_interruption_while_pending_keeps_the_pending_start() {
        use super::super::Offset;
        let pending = TransformEnds {
            from: Start::Pending(Pending::new(
                TransformList::new().translate(Offset::with_fraction(1.0), 0.0),
                TransformList::new().rotate(Degrees(90.0)),
                0.3,
            )),
            to: TransformList::new().scale(2.0, 2.0),
            run: 2,
            rest: 1.0,
        };
        let next = pending.interrupted(0.1, TransformList::new(), 3, 1.0, None);
        assert_eq!(next.from, pending.from);
        assert_eq!(next.run, 3);
    }

    /// With a box, or with nothing in the blend that needs one, the
    /// interruption resolves at once and keeps compatible prefixes as
    /// functions.
    #[test]
    fn an_interruption_that_needs_no_box_resolves_at_once() {
        let running = TransformEnds {
            from: Start::Resolved(TransformList::new().rotate(Degrees(0.0))),
            to: TransformList::new().rotate(Degrees(300.0)),
            run: 1,
            rest: 1.0,
        };
        let next = running.interrupted(0.5, TransformList::new(), 2, 1.0, None);
        assert_eq!(
            next.from,
            Start::Resolved(TransformList::new().rotate(Degrees(150.0)))
        );
    }
}
