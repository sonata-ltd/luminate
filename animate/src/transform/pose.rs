//! [`TransformPose`]: a transform at one instant of its transition, resolved
//! against an explicit reference box.

use std::borrow::Borrow;
use std::sync::{Arc, OnceLock};

use iced_core::Size;

use super::list::TransformList;
use crate::compose::{ClockLayerState, LayerKind, sample_clock_layer};
use crate::engine::ComposedKeyframeRun;
use crate::value::{Driver, Reading, StackDrivers};
use crate::{
    Anim, AnimLayer, AnimationOptions, Compose, CompositeOperation, Curve, InterpolateContext,
    Keyframes, Motion, MotionKey,
};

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
    /// The pose shown outside a one-shot's active/filled interval (the value
    /// the key showed before `play`).
    pub(crate) base: Start,
    pub(crate) run: u64,
    /// The progress this run comes to rest at: `1`, or the progress where
    /// an even alternating cycle began. Published with the ends so that a
    /// target read never pairs these ends with another run's progress.
    pub(crate) rest: f32,
    /// Whether this run comes to rest on `base` (a finite one-shot without
    /// forwards fill).
    pub(crate) rest_is_base: bool,
    /// Reference box last supplied via [`Motion::to_with`], preserved across
    /// [`Motion::retire`] / [`Motion::enter`] calls that carry no options.
    pub(crate) reference: Option<Size>,
}

impl TransformEnds {
    /// Captures the pose currently shown at progress `at` (or `self.base` when
    /// `was_outside` is `true`), resolving against `reference` if given or
    /// deferring to a shared [`Start::Pending`] cell otherwise.
    pub(crate) fn snapshot(&self, at: f32, was_outside: bool, reference: Option<Size>) -> Start {
        if was_outside {
            return self.base.clone();
        }
        if at == 1.0 {
            return Start::Resolved(self.to.clone());
        }
        if at == 0.0 {
            return self.from.clone();
        }
        let start = match (&self.from, reference) {
            (Start::Resolved(from), _) => Some(from.clone()),
            (Start::Pending(pending), _) if pending.snapshot.get().is_some() => {
                pending.snapshot.get().cloned()
            }
            (Start::Pending(pending), Some(reference)) => Some(pending.resolve(reference)),
            (Start::Pending(_), None) => None,
        };
        match start {
            Some(from) => match from.try_interpolate(&self.to, at, reference) {
                Some(snapshot) => Start::Resolved(snapshot),
                None => Start::Pending(Pending::new(from, self.to.clone(), at)),
            },
            None => self.from.clone(),
        }
    }

    /// The ends a new run starts from when the transition at `self` is
    /// interrupted at progress `at` and retargeted to `target`, with the
    /// reference box if the caller knows it.
    ///
    /// The interrupted pose becomes the new start and everything before it
    /// is discarded. At `at == 1.0` the run has settled on `self.to`, so
    /// `self.to` becomes the new start directly without touching any pending
    /// previous start. Otherwise, a pending start is resolved first — by the
    /// snapshot it already has, or against `reference` — and the pose is
    /// taken from it. Where the pose needs a box nobody has given, the
    /// interrupted ends are kept, pending, until the first resolve. A run
    /// whose own start is still pending and is interrupted before settling
    /// with no box keeps that pending start: such a run has not been
    /// resolved, so has not been drawn, and its own progress is not a pose
    /// anything has shown.
    pub(crate) fn interrupted(
        &self,
        at: f32,
        was_outside: bool,
        target: TransformList,
        run: u64,
        rest: f32,
        reference: Option<Size>,
    ) -> Self {
        let from = self.snapshot(at, was_outside, reference);
        Self {
            base: from.clone(),
            from,
            to: target,
            run,
            rest,
            rest_is_base: false,
            reference,
        }
    }

    /// The concrete list this run rests on when settled at `progress` (or on
    /// `self.base` when `was_outside`), if known without a reference box.
    pub(crate) fn settled_value(&self, progress: f32, was_outside: bool) -> Option<TransformList> {
        if was_outside {
            return match &self.base {
                Start::Resolved(base) => Some(base.clone()),
                Start::Pending(pending) => pending.snapshot.get().cloned(),
            };
        }
        if progress == 1.0 {
            Some(self.to.clone())
        } else if progress == 0.0 {
            match &self.from {
                Start::Resolved(from) => Some(from.clone()),
                Start::Pending(pending) => pending.snapshot.get().cloned(),
            }
        } else {
            None
        }
    }
}

/// A transform at one instant, waiting for the box it is drawn in.
///
/// What [`Motion::to`](crate::Motion::to) /
/// [`Motion::to_with`](crate::Motion::to_with) animates for a
/// [`TransformList`], read with [`Anim::get`](crate::Anim::get), and what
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
enum LayerSnapshot {
    Clock {
        state: Arc<ClockLayerState<TransformList>>,
        sample: Option<(f32, bool, u64)>,
        context_override: Option<InterpolateContext>,
    },
    Timeline {
        sample: Option<crate::timeline::TimelineSample>,
        keyframes: Keyframes<TransformList>,
        options: crate::timeline::TimelineOptions,
    },
    Anim {
        value: TransformList,
        composite: CompositeOperation,
        context: InterpolateContext,
    },
}

#[derive(Clone)]
enum Repr {
    List(TransformList),
    Start(Start),
    Blend {
        ends: Arc<TransformEnds>,
        t: f32,
    },
    Keyframes {
        sample: Option<crate::timeline::TimelineSample>,
        keyframes: Keyframes<TransformList>,
        base: Option<TransformList>,
        options: crate::timeline::TimelineOptions,
    },
    ClockKeyframes {
        run: Arc<ComposedKeyframeRun<TransformList>>,
        sample: Option<(f32, bool, u64)>,
    },
    Stack {
        base: TransformList,
        layers: Arc<[LayerSnapshot]>,
    },
}

impl std::fmt::Debug for TransformPose {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.repr {
            Repr::List(list) => f.debug_tuple("TransformPose").field(list).finish(),
            Repr::Start(start) => f.debug_tuple("TransformPose").field(start).finish(),
            Repr::Blend { ends, t, .. } => f
                .debug_struct("TransformPose")
                .field("ends", ends)
                .field("t", t)
                .finish(),
            Repr::Keyframes {
                sample,
                keyframes,
                base,
                options,
            } => f
                .debug_struct("TransformPose")
                .field("sample", sample)
                .field("keyframes", keyframes)
                .field("base", base)
                .field("options", options)
                .finish(),
            Repr::ClockKeyframes { sample, .. } => f
                .debug_struct("TransformPose::ClockKeyframes")
                .field("sample", sample)
                .finish_non_exhaustive(),
            Repr::Stack { base, layers } => f
                .debug_struct("TransformPose::Stack")
                .field("base", base)
                .field("layers", &layers.len())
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

impl Default for TransformPose {
    fn default() -> Self {
        TransformList::new().into()
    }
}

impl From<TransformList> for crate::Anim<TransformPose> {
    fn from(list: TransformList) -> Self {
        Self::constant(list.into())
    }
}

impl From<crate::Anim<TransformList>> for crate::Anim<TransformPose> {
    fn from(list: crate::Anim<TransformList>) -> Self {
        list.map(TransformPose::from)
    }
}

impl crate::Target for TransformList {
    type Output = TransformPose;
    type Options = Option<Size>;

    fn animate(
        self,
        motion: &crate::Motion,
        key: crate::MotionKey,
        curve: &crate::Curve,
        options: Option<Size>,
    ) -> crate::Anim<TransformPose> {
        motion.transform_with(key, curve, self, options)
    }
}

impl crate::Playable for TransformList {
    type Output = TransformPose;

    fn play(
        motion: &crate::Motion,
        key: crate::MotionKey,
        curve: &crate::Curve,
        from: Self,
        to: Self,
    ) -> crate::Anim<TransformPose> {
        motion.play_transform(key, curve, from, to)
    }

    fn enter(
        motion: &crate::Motion,
        key: crate::MotionKey,
        curve: &crate::Curve,
        from: Self,
        to: Self,
    ) -> crate::Anim<TransformPose> {
        motion.enter_transform(key, curve, from, to)
    }

    fn retire(
        motion: &crate::Motion,
        key: crate::MotionKey,
        curve: &crate::Curve,
        to: Self,
    ) -> crate::Anim<TransformPose> {
        motion.retire_transform(key, curve, to)
    }

    fn get(motion: &crate::Motion, key: crate::MotionKey) -> Option<crate::Anim<TransformPose>> {
        motion.get_transform(key)
    }
}

impl TransformPose {
    pub(crate) fn blend(ends: Arc<TransformEnds>, t: f32) -> Self {
        Self {
            repr: Repr::Blend { ends, t },
        }
    }

    pub(crate) fn start(start: Start) -> Self {
        Self {
            repr: Repr::Start(start),
        }
    }

    /// Drives a [`TransformPose`] handle from `timeline` and `keyframes` with
    /// [`Fill::Both`](crate::Fill::Both) and linear timing, deferring keyframe
    /// interpolation until [`resolve`](Self::resolve) supplies the widget's
    /// reference box.
    ///
    /// Prefer this over `Anim::from_timeline(timeline, keyframes).into()` when
    /// the keyframes contain mismatched transform lists with percentage
    /// translations, because [`resolve`](Self::resolve) evaluates them against
    /// the widget's real layout size rather than `reference: None`.
    #[must_use]
    pub fn from_timeline(
        timeline: impl Into<crate::timeline::Timeline>,
        keyframes: crate::Keyframes<TransformList>,
    ) -> crate::Anim<Self> {
        let options = crate::timeline::TimelineOptions::default().with_fill(crate::Fill::Both);
        crate::Anim::on_timeline(timeline, move |sample| Self {
            repr: Repr::Keyframes {
                sample,
                keyframes: keyframes.clone(),
                base: None,
                options: options.clone(),
            },
        })
    }

    /// Like [`from_timeline`](Self::from_timeline), with an explicit underlying
    /// `base` transform list and [`TimelineOptions`](crate::timeline::TimelineOptions)
    /// (including composition and iteration composition).
    #[must_use]
    pub fn from_timeline_with(
        timeline: impl Into<crate::timeline::Timeline>,
        keyframes: Keyframes<TransformList>,
        base: TransformList,
        options: crate::timeline::TimelineOptions,
    ) -> Anim<Self> {
        Anim::on_timeline(timeline, move |sample| Self {
            repr: Repr::Keyframes {
                sample,
                keyframes: keyframes.clone(),
                base: Some(base.clone()),
                options: options.clone(),
            },
        })
    }

    /// Plays `keyframes` on `key` under `curve` against `base` with
    /// [`AnimationOptions`], deferring percentage resolution and matrix
    /// decomposition until [`resolve`](Self::resolve) supplies the widget's
    /// reference box.
    ///
    /// Idempotent across rebuilds, following the same restart and in-place
    /// `base`/`context` update rules as [`Motion::animate_with`].
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn animate(
        motion: &Motion,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        keyframes: Keyframes<TransformList>,
        base: TransformList,
        options: AnimationOptions,
    ) -> Anim<Self> {
        let (track, segment) =
            motion.composed_keyframe_track(key, curve.borrow(), keyframes, base, options);
        Anim::derived(track, move |track, reading| {
            let run = track.run();
            let (outside, before, iteration, progress) = match reading {
                Reading::Value => {
                    let outside = track.is_outside();
                    let before = track.before_flag();
                    let iteration = track.iteration();
                    let mut p = [0.0];
                    track.value_into(&mut p);
                    (outside, before, iteration, p[0])
                }
                Reading::Target => {
                    let outside = track.is_rest_outside();
                    let before = track.rest_before();
                    let iteration = track.rest_iteration();
                    let mut p = [0.0];
                    track.target_into(&mut p);
                    (outside, before, iteration, p[0])
                }
            };
            let loaded = segment.load_full();
            let sample = if loaded.run > run {
                Some((0.0, false, 0))
            } else if outside {
                None
            } else {
                Some((progress, before, iteration))
            };
            Self {
                repr: Repr::ClockKeyframes {
                    run: loaded,
                    sample,
                },
            }
        })
    }

    /// Composes `layers` bottom-to-top onto `base`, snapshotting each layer
    /// lock-free on [`Anim::get`] / [`Anim::target`] and deferring percentage
    /// resolution and transform composition until [`resolve`](Self::resolve)
    /// supplies the widget's reference box.
    ///
    /// Inactive, outside-fill, and cancelled layers are skipped transparently.
    #[must_use]
    pub fn compose(
        base: TransformList,
        layers: impl IntoIterator<Item = AnimLayer<TransformList>>,
    ) -> Anim<Self> {
        let layers: Box<[AnimLayer<TransformList>]> = layers.into_iter().collect();
        if layers.is_empty() {
            return Anim::constant(Self::from(base));
        }

        let drivers: Vec<Driver> = layers.iter().filter_map(AnimLayer::driver).collect();
        if drivers.is_empty() {
            let snapshots = snapshot_layers(&layers, Reading::Value);
            return Anim::constant(Self {
                repr: Repr::Stack {
                    base,
                    layers: snapshots,
                },
            });
        }

        let stack_drivers = StackDrivers::new(drivers);
        Anim::stack(stack_drivers, move |reading| Self {
            repr: Repr::Stack {
                base: base.clone(),
                layers: snapshot_layers(&layers, reading),
            },
        })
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
            Repr::Start(start) => {
                return match start {
                    Start::Resolved(list) => list.clone(),
                    Start::Pending(pending) => pending.resolve(reference),
                };
            }
            Repr::Blend { ends, t } => (ends, *t),
            Repr::Keyframes {
                sample,
                keyframes,
                base,
                options,
            } => {
                let mut resolved_options = options.clone();
                if resolved_options.context.reference.is_none() {
                    resolved_options.context = resolved_options.context.with_reference(reference);
                }
                let underlying = base
                    .clone()
                    .unwrap_or_else(|| keyframes.sample(0.0, false, &resolved_options.context));
                return crate::timeline::evaluate_keyframes_composed(
                    *sample,
                    keyframes,
                    &underlying,
                    &resolved_options,
                )
                .unwrap_or(underlying);
            }
            Repr::ClockKeyframes { run, sample } => {
                let Some((progress, before, iteration)) = sample else {
                    return run.base.clone();
                };
                let mut cx = run.options.context;
                if cx.reference.is_none() {
                    cx = cx.with_reference(reference);
                }
                return run.keyframes.sample_composed(
                    *progress,
                    *before,
                    *iteration,
                    &run.base,
                    run.options.composite,
                    run.options.iteration_composite,
                    &cx,
                );
            }
            Repr::Stack { base, layers } => return resolve_stack(base, layers, reference),
        };
        if t == 1.0 {
            return ends.to.clone();
        }
        // A pending start resolves once, in the cell every reader of it
        // shares — handles, saved and cloned poses, and later runs that
        // started from it — so all of them read the one snapshot.
        let from = match &ends.from {
            Start::Resolved(from) => from.clone(),
            Start::Pending(pending) => pending.resolve(reference),
        };
        if t == 0.0 {
            return from;
        }
        from.interpolate_at(&ends.to, t, reference)
    }
}

fn resolve_stack(base: &TransformList, layers: &[LayerSnapshot], reference: Size) -> TransformList {
    let mut acc = base.clone();
    for layer in layers {
        match layer {
            LayerSnapshot::Clock {
                state,
                sample,
                context_override,
            } => {
                if let Some((progress, before, iteration)) = sample {
                    let mut cx = context_override.unwrap_or(state.options.context);
                    if cx.reference.is_none() {
                        cx = cx.with_reference(reference);
                    }
                    acc = state.keyframes.sample_composed(
                        *progress,
                        *before,
                        *iteration,
                        &acc,
                        state.options.composite,
                        state.options.iteration_composite,
                        &cx,
                    );
                }
            }
            LayerSnapshot::Timeline {
                sample,
                keyframes,
                options,
            } => {
                let mut opts = options.clone();
                if opts.context.reference.is_none() {
                    opts.context = opts.context.with_reference(reference);
                }
                if let Some(next) =
                    crate::timeline::evaluate_keyframes_composed(*sample, keyframes, &acc, &opts)
                {
                    acc = next;
                }
            }
            LayerSnapshot::Anim {
                value,
                composite,
                context,
            } => {
                let mut cx = *context;
                if cx.reference.is_none() {
                    cx = cx.with_reference(reference);
                }
                acc = value.composite(&acc, *composite, &cx);
            }
        }
    }
    acc
}

fn snapshot_layers(layers: &[AnimLayer<TransformList>], reading: Reading) -> Arc<[LayerSnapshot]> {
    layers
        .iter()
        .map(|layer| match &layer.kind {
            LayerKind::Clock {
                track,
                segment,
                context_override,
            } => match sample_clock_layer(track, segment, reading) {
                Some((state, progress, before, iteration)) => LayerSnapshot::Clock {
                    state,
                    sample: Some((progress, before, iteration)),
                    context_override: *context_override,
                },
                None => LayerSnapshot::Clock {
                    state: segment.load_full(),
                    sample: None,
                    context_override: *context_override,
                },
            },
            LayerKind::Timeline {
                timeline,
                keyframes,
                options,
            } => LayerSnapshot::Timeline {
                sample: timeline.sample(),
                keyframes: keyframes.clone(),
                options: options.clone(),
            },
            LayerKind::Anim {
                anim,
                composite,
                context,
            } => LayerSnapshot::Anim {
                value: match reading {
                    Reading::Value => anim.get(),
                    Reading::Target => anim.target(),
                },
                composite: *composite,
                context: *context,
            },
        })
        .collect()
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

    fn test_ends(from: Start, to: TransformList, run: u64) -> TransformEnds {
        TransformEnds {
            base: from.clone(),
            from,
            to,
            run,
            rest: 1.0,
            rest_is_base: false,
            reference: None,
        }
    }

    #[test]
    fn an_interruption_without_a_box_waits_for_one_and_resolves_once() {
        use super::super::Offset;
        // A mismatched pair with a percentage: its blend needs the box.
        let from = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
        let to = TransformList::new().rotate(Degrees(90.0));
        let running = test_ends(Start::Resolved(from.clone()), to.clone(), 1);
        let target = TransformList::new().scale(2.0, 2.0);
        let next = running.interrupted(0.5, false, target.clone(), 2, 1.0, None);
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

    /// A pose saved (or cloned) before another handle
    /// resolved the shared snapshot must read that snapshot, not one of its
    /// own against its own box.
    #[test]
    fn a_saved_pose_reads_the_snapshot_another_resolved() {
        use super::super::Offset;
        let from = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
        let to = TransformList::new().rotate(Degrees(90.0));
        let running = test_ends(Start::Resolved(from), to, 1);
        let next = running.interrupted(
            0.5,
            false,
            TransformList::new().scale(2.0, 2.0),
            2,
            1.0,
            None,
        );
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
        let running = test_ends(Start::Resolved(from.clone()), to.clone(), 1);
        let next = running.interrupted(
            0.5,
            false,
            TransformList::new().scale(2.0, 2.0),
            2,
            1.0,
            None,
        );
        (next, from, to)
    }

    /// A saved pose keeps the snapshot it was resolved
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
            false,
            TransformList::new().skew_x(Degrees(5.0)),
            3,
            1.0,
            None,
        )));
        assert_eq!(saved.resolve(Size::new(400.0, 10.0)), first);
    }

    /// An interruption with an explicit box resolves a
    /// pending start against that box, not against whatever box resolves
    /// first afterwards.
    #[test]
    fn an_explicit_box_resolves_a_pending_start() {
        let (pending, from, to) = percentage_interruption();
        let target = TransformList::new().skew_x(Degrees(5.0));
        let small = Size::new(40.0, 10.0);
        let next = pending.interrupted(0.25, false, target.clone(), 3, 1.0, Some(small));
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
        let pending = test_ends(
            Start::Pending(Pending::new(
                TransformList::new().translate(Offset::with_fraction(1.0), 0.0),
                TransformList::new().rotate(Degrees(90.0)),
                0.3,
            )),
            TransformList::new().scale(2.0, 2.0),
            2,
        );
        let next = pending.interrupted(0.1, false, TransformList::new(), 3, 1.0, None);
        assert_eq!(next.from, pending.from);
        assert_eq!(next.run, 3);
    }

    /// With a box, or with nothing in the blend that needs one, the
    /// interruption resolves at once and keeps compatible prefixes as
    /// functions.
    #[test]
    fn an_interruption_that_needs_no_box_resolves_at_once() {
        let running = test_ends(
            Start::Resolved(TransformList::new().rotate(Degrees(0.0))),
            TransformList::new().rotate(Degrees(300.0)),
            1,
        );
        let next = running.interrupted(0.5, false, TransformList::new(), 2, 1.0, None);
        assert_eq!(
            next.from,
            Start::Resolved(TransformList::new().rotate(Degrees(150.0)))
        );
    }

    #[test]
    fn interrupted_at_one_starts_from_settled_target_even_while_pending() {
        use super::super::Offset;
        let pending_cell = Pending::new(
            TransformList::new().translate(Offset::with_fraction(1.0), 0.0),
            TransformList::new().rotate(Degrees(90.0)),
            0.3,
        );
        let settled_to = TransformList::new().scale(2.0, 2.0);
        let ends = test_ends(
            Start::Pending(Arc::clone(&pending_cell)),
            settled_to.clone(),
            2,
        );
        let target = TransformList::new().skew_x(Degrees(15.0));
        let next = ends.interrupted(1.0, false, target.clone(), 3, 1.0, None);
        assert_eq!(next.from, Start::Resolved(settled_to));
        assert_eq!(next.to, target);
        assert!(
            pending_cell.snapshot.get().is_none(),
            "settled retarget must not touch the discarded pending cell"
        );
    }

    #[test]
    fn resolving_at_one_does_not_poison_a_pending_start() {
        let (pending, from, to) = percentage_interruption();
        let expected_target = pending.to.clone();
        let shared = Arc::new(ArcSwap::from_pointee(pending));

        // Reading the target at `Size::ZERO` must return `ends.to` without
        // latching the `OnceLock` with `Size::ZERO`.
        let target_pose = TransformPose::blend(shared.load_full(), 1.0);
        assert_eq!(target_pose.resolve(Size::ZERO), expected_target);

        // A subsequent draw at the real layout size resolves the pending
        // start against that real size, not `Size::ZERO`.
        let real_box = Size::new(200.0, 100.0);
        let start_pose = TransformPose::blend(shared.load_full(), 0.0);
        assert_eq!(
            start_pose.resolve(real_box),
            from.interpolate_at(&to, 0.5, real_box)
        );
    }

    #[test]
    fn anim_target_resolve_with_zero_size_does_not_poison_pending_start() {
        use super::super::Offset;
        use crate::{Curve, Motion, TimingFunction, key};
        use std::time::{Duration, Instant};

        let motion = Motion::new();
        let k = key!();
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));

        let from = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
        let mid_target = TransformList::new().rotate(Degrees(90.0));
        let final_target = TransformList::new().scale(2.0, 2.0);

        // Declared at `t0`, then two 50 ms steps: halfway through the
        // 200 ms linear run (`t = 0.5`).
        let t0 = Instant::now();
        motion.declare_at(Some(t0));
        let _ = motion.to(k, &curve, from.clone());
        let _ = motion.to(k, &curve, mid_target.clone());
        let _ = motion.tick(t0);
        let _ = motion.tick(t0 + Duration::from_millis(50));
        let _ = motion.tick(t0 + Duration::from_millis(100));

        // Retarget mid-flight, at the last frame, without a reference box:
        // Run 2 starts Pending.
        motion.declare_at(Some(t0 + Duration::from_millis(100)));
        let anim = motion.to(k, &curve, final_target.clone());

        // Inspecting `anim.target()` at `Size::ZERO` before the first draw.
        assert_eq!(anim.target().resolve(Size::ZERO), final_target);

        // First draw brings the real widget box: it must resolve the
        // interrupted Run 1 pose against `real_box`, NOT `Size::ZERO`.
        let real_box = Size::new(200.0, 100.0);
        assert_eq!(
            anim.get().resolve(real_box),
            from.interpolate_at(&mid_target, 0.5, real_box)
        );
    }

    #[test]
    fn anim_retarget_after_settling_while_pending_starts_from_settled_target() {
        use super::super::Offset;
        use crate::{Curve, Motion, TimingFunction, key};
        use std::time::{Duration, Instant};

        let motion = Motion::new();
        let k = key!();
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));

        let from = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
        let run1_to = TransformList::new().rotate(Degrees(90.0));
        let run2_to = TransformList::new().scale(2.0, 2.0);
        let run3_to = TransformList::new().skew_x(Degrees(20.0));

        // Run 1 starts, advances halfway, then gets retargeted without a box
        // so Run 2 has a `Pending` start.
        let _ = motion.to(k, &curve, from);
        let _ = motion.to(k, &curve, run1_to);
        let t0 = Instant::now();
        let _ = motion.tick(t0);
        let _ = motion.tick(t0 + Duration::from_millis(50));
        let _ = motion.to(k, &curve, run2_to.clone());

        // Run 2 settles completely without ever being drawn (`Pending` stays
        // uninitialised).
        let _ = motion.tick(t0 + Duration::from_millis(100));
        let _ = motion.tick(t0 + Duration::from_millis(150));
        let _ = motion.tick(t0 + Duration::from_millis(200));

        // Run 3 starts from Run 2's settled `run2_to`, not Run 1's pending pose.
        let anim = motion.to(k, &curve, run3_to);
        assert_eq!(anim.get().resolve(Size::new(200.0, 100.0)), run2_to);
    }

    #[test]
    fn t5_from_timeline_resolves_inactive_base_against_reference_box() {
        use super::super::Offset;
        use crate::timeline::{ScrollAxis, ScrollTimeline};
        use crate::{Keyframe, Keyframes, StepPosition, TimingFunction};

        let tl = ScrollTimeline::new(ScrollAxis::Block); // inactive (`sample() == None`)
        let from = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
        let to = TransformList::new().rotate(Degrees(90.0));
        let reference = Size::new(200.0, 100.0);
        let expected = from.interpolate_at(&to, 0.5, reference);

        // Case 1: first keyframe eased with `steps(2, jump-start)` (output 0.5 at t = 0).
        let step_frames = Keyframes::new([
            Keyframe::new(0.0, from.clone()).eased(TimingFunction::Steps {
                count: 2,
                position: StepPosition::JumpStart,
            }),
            Keyframe::new(1.0, to.clone()),
        ]);
        let step_pose = TransformPose::from_timeline(&tl, step_frames);
        assert_eq!(
            step_pose.get().resolve(reference),
            expected,
            "inactive timeline base must resolve percentage translation against layout reference box"
        );

        // Case 2: first keyframe eased with piecewise linear starting at y(0) = 0.5.
        let linear_half = TimingFunction::linear([(Some(0.0), 0.5), (Some(1.0), 1.0)])
            .expect("valid piecewise linear");
        let linear_frames = Keyframes::new([
            Keyframe::new(0.0, from).eased(linear_half),
            Keyframe::new(1.0, to),
        ]);
        let linear_pose = TransformPose::from_timeline(&tl, linear_frames);
        assert_eq!(
            linear_pose.get().resolve(reference),
            expected,
            "inactive timeline base with non-zero linear(0) must resolve against layout reference box"
        );
    }
}
