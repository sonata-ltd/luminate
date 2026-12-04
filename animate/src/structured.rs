//! Structured springs (design note R4): a value made of numbers arranged in
//! a structure — a [`LengthPercentage`](crate::values::LengthPercentage)
//! expression, a [`TransformOrigin`](crate::transform::TransformOrigin), a
//! [`Gradient`](crate::gradient::Gradient) — animated number by number.
//!
//! Each number (a *leaf*) is its own one-component engine track, so every
//! curve the engine runs applies to it unchanged: a spring keeps its
//! velocity across a retarget, an ease restarts its progress. What the
//! structure adds is the *correspondence* between the leaves of the value
//! the state holds and those of a new target (R4.2): corresponding leaves
//! retarget in place, keeping position and velocity (R4.3); parts of the
//! state the target lacks fade their coefficient to zero and are removed,
//! exactly, once it rests there; parts new in the target enter at
//! coefficient zero, at rest.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use arc_swap::ArcSwap;

use crate::key::MotionKey;
use crate::track::{Curve, Tier, Track};

/// A leaf: an index into the state's tracks.
pub(crate) type Leaf = u32;

/// A value animated leaf by leaf; see the [module](self).
pub(crate) trait Structure: Clone + PartialEq + Send + Sync + 'static {
    /// Its leaves, in the structure the state holds: the union of the
    /// structures retargeted to and not yet removed.
    type State: Clone + Send + Sync + 'static;
    /// What a handle reads.
    type Output: Clone + 'static;

    /// A state resting at `self`.
    fn rest(&self, leaves: &mut Leaves<'_>) -> Self::State;

    /// Points `state` at `self` (R4.2–R4.3).
    fn retarget(&self, state: &mut Self::State, leaves: &mut Leaves<'_>);

    /// Removes, exactly, what rests at no contribution (R4.3 "removal is
    /// exact"); the default removes nothing.
    fn prune(_state: &mut Self::State, _leaves: &mut Leaves<'_>) {}

    /// The leaves that run on a curve of their own (a discrete change's
    /// timeline), which a change of the value's curve does not retune.
    fn timelines(_state: &Self::State) -> Vec<Leaf> {
        Vec::new()
    }

    /// After the value's curve changed: restarts what runs on a curve
    /// derived from it (a pending switch's timeline). The default has none.
    fn restart_timelines(_state: &mut Self::State, _leaves: &mut Leaves<'_>) {}

    /// The value `state` shows, its leaves read through `reader`.
    fn read(state: &Self::State, reader: &dyn Reader) -> Self::Output;
}

/// The leaves as a read sees them.
pub(crate) trait Reader {
    /// The leaf's value (its target, for a target read).
    fn at(&self, leaf: Leaf) -> f32;
    /// Whether the leaf rests at its target (always, for a target read).
    fn rests(&self, leaf: Leaf) -> bool;
    /// The engine's clock, in nanoseconds (`u64::MAX` for a target read:
    /// every pending instant has passed).
    fn clock(&self) -> u64;
}

/// The leaves of one structured value: creates, retargets and releases the
/// tracks behind them, under the engine's track map lock.
pub(crate) struct Leaves<'a> {
    pub(crate) key: MotionKey,
    pub(crate) curve: Curve,
    pub(crate) build: u64,
    /// The engine's clock, in nanoseconds, at this declaration.
    pub(crate) clock: u64,
    pub(crate) map: &'a mut HashMap<MotionKey, Arc<Track>>,
    pub(crate) tracks: &'a mut Vec<Option<Arc<Track>>>,
    pub(crate) salt: &'a mut u64,
}

impl Leaves<'_> {
    /// The curve leaves are retargeted under.
    pub(crate) fn curve(&self) -> Curve {
        self.curve
    }

    /// A new leaf resting at `value`.
    pub(crate) fn rest(&mut self, value: f32) -> Leaf {
        *self.salt += 1;
        let key = self.key.with(&("leaf", *self.salt));
        let track = Arc::new(Track::new(self.curve, &[value], None, self.build));
        let _ = self.map.insert(key, Arc::clone(&track));
        let slot = self.tracks.iter().position(Option::is_none);
        let index = if let Some(index) = slot {
            self.tracks[index] = Some(track);
            index
        } else {
            self.tracks.push(Some(track));
            self.tracks.len() - 1
        };
        Leaf::try_from(index).expect("fewer than 2³² leaves")
    }

    /// A new leaf at `from`, at rest, headed for `to` under the curve.
    pub(crate) fn enter(&mut self, from: f32, to: f32) -> Leaf {
        let leaf = self.rest(from);
        self.retarget(leaf, to);
        leaf
    }

    fn track(&self, leaf: Leaf) -> &Arc<Track> {
        self.tracks[leaf as usize]
            .as_ref()
            .expect("a leaf the state holds")
    }

    /// A new leaf at `from`, at rest, headed for `to` under `curve` rather
    /// than the value's: a discrete change's timeline (R4.8).
    pub(crate) fn enter_with(&mut self, curve: Curve, from: f32, to: f32) -> Leaf {
        let leaf = self.rest(from);
        self.track(leaf).retarget(curve, &[to]);
        leaf
    }

    /// Moves `leaf`, and its target, by `delta`, its motion unchanged.
    pub(crate) fn shift(&mut self, leaf: Leaf, delta: f32) {
        self.track(leaf).shift(&[delta]);
    }

    /// Points `leaf` at `to`, keeping its position and velocity.
    pub(crate) fn retarget(&mut self, leaf: Leaf, to: f32) {
        let curve = self.curve;
        self.track(leaf).retarget(curve, &[to]);
    }

    /// Puts `leaf` at `position`, moving at `velocity`, headed for `to`.
    pub(crate) fn reseat(&mut self, leaf: Leaf, position: f32, velocity: f32, to: f32) {
        let curve = self.curve;
        self.track(leaf)
            .reseat(curve, &[position], &[velocity], &[to]);
    }

    pub(crate) fn value(&self, leaf: Leaf) -> f32 {
        self.track(leaf).value()[0]
    }

    pub(crate) fn target(&self, leaf: Leaf) -> f32 {
        let mut out = [0.0];
        self.track(leaf).target_into(&mut out);
        out[0]
    }

    pub(crate) fn velocity(&self, leaf: Leaf) -> f32 {
        self.track(leaf).velocity()[0]
    }

    pub(crate) fn is_settled(&self, leaf: Leaf) -> bool {
        self.track(leaf).is_settled()
    }

    /// Whether `leaf` rests at exactly `value`: settled there, headed
    /// nowhere else.
    pub(crate) fn rests_at(&self, leaf: Leaf, value: f32) -> bool {
        self.is_settled(leaf) && self.value(leaf) == value && self.target(leaf) == value
    }

    /// Every leaf the state holds, under the value's new curve: each keeps
    /// its target, position and velocity, and the curve applies as a
    /// changed curve does to a scalar track (an ease restarts its progress,
    /// a spring retunes, a repeat or delay starts over) — except `skip`.
    pub(crate) fn recurve(&mut self, skip: &[Leaf]) {
        let curve = self.curve;
        for (index, track) in self.tracks.iter().enumerate() {
            let Some(track) = track else { continue };
            if skip.contains(&(index as Leaf)) {
                continue;
            }
            let mut target = [0.0];
            track.target_into(&mut target);
            track.retarget(curve, &target);
        }
    }

    /// Lets go of `leaf`: it is stopped where it is and left to the
    /// engine's collector.
    pub(crate) fn release(&mut self, leaf: Leaf) {
        if let Some(track) = self.tracks[leaf as usize].take()
            && !track.is_settled()
        {
            let here = track.value();
            track.reseat(self.curve, &here, &[0.0], &here);
        }
    }
}

/// What every handle on a structured key reads: the state and the tracks
/// of its leaves, published together.
pub(crate) struct Published<S> {
    pub(crate) state: S,
    pub(crate) tracks: Arc<[Option<Arc<Track>>]>,
}

struct Reading<'a, S> {
    published: &'a Published<S>,
    target: bool,
    clock: u64,
}

impl<S> Reader for Reading<'_, S> {
    fn at(&self, leaf: Leaf) -> f32 {
        let Some(Some(track)) = self.published.tracks.get(leaf as usize) else {
            return 0.0;
        };
        let mut out = [0.0];
        if self.target {
            track.target_into(&mut out);
        } else {
            track.value_into(&mut out);
        }
        out[0]
    }

    fn rests(&self, leaf: Leaf) -> bool {
        if self.target {
            return true;
        }
        let Some(Some(track)) = self.published.tracks.get(leaf as usize) else {
            return true;
        };
        let (mut value, mut target) = ([0.0], [0.0]);
        track.value_into(&mut value);
        track.target_into(&mut target);
        track.is_settled() && value == target
    }

    fn clock(&self) -> u64 {
        if self.target { u64::MAX } else { self.clock }
    }
}

/// The working state of a structured key, behind its lock, and what it
/// last published.
pub(crate) struct Shared<T: Structure> {
    pub(crate) working: Mutex<Working<T>>,
    pub(crate) published: ArcSwap<Published<T::State>>,
    pub(crate) anchor: Arc<Track>,
    pub(crate) clock: Arc<std::sync::atomic::AtomicU64>,
}

pub(crate) struct Working<T: Structure> {
    pub(crate) state: T::State,
    pub(crate) target: T,
    /// The curve last declared.
    pub(crate) curve: Curve,
    pub(crate) tracks: Vec<Option<Arc<Track>>>,
    pub(crate) salt: u64,
}

impl<T: Structure> Shared<T> {
    pub(crate) fn publish(&self, working: &Working<T>) {
        self.published.store(Arc::new(Published {
            state: working.state.clone(),
            tracks: working.tracks.clone().into(),
        }));
    }

    /// The value, or the target, every leaf at its own.
    pub(crate) fn read(&self, target: bool) -> T::Output {
        let published = self.published.load();
        T::read(
            &published.state,
            &Reading {
                published: &published,
                target,
                clock: self.clock.load(std::sync::atomic::Ordering::Relaxed),
            },
        )
    }

    /// A leaf's current value and velocity: diagnostics and tests.
    #[cfg(test)]
    pub(crate) fn leaf(&self, leaf: Leaf) -> (f32, f32) {
        let published = self.published.load();
        match published.tracks.get(leaf as usize) {
            Some(Some(track)) => (track.value()[0], track.velocity()[0]),
            _ => (0.0, 0.0),
        }
    }

    /// How many leaves the state holds: diagnostics.
    pub(crate) fn leaf_count(&self) -> usize {
        self.published.load().tracks.iter().flatten().count()
    }
}

/// A group of tracks a handle stands on: what `Anim` needs of them.
pub(crate) trait Source: std::any::Any + Send + Sync {
    fn for_each(&self, f: &mut dyn FnMut(&Track));
    fn leaf_count(&self) -> usize;
}

impl<T: Structure> Source for Shared<T> {
    fn for_each(&self, f: &mut dyn FnMut(&Track)) {
        f(&self.anchor);
        for track in self.published.load().tracks.iter().flatten() {
            f(track);
        }
    }

    fn leaf_count(&self) -> usize {
        Shared::leaf_count(self)
    }
}

/// Every leaf of a group settled.
pub(crate) fn settled(source: &dyn Source) -> bool {
    let mut settled = true;
    source.for_each(&mut |track| settled &= track.is_settled());
    settled
}

pub(crate) fn touch(source: &dyn Source) {
    source.for_each(&mut |track| track.touch());
}

pub(crate) fn mark_tier(source: &dyn Source, tier: Tier) {
    source.for_each(&mut |track| track.mark_tier(tier));
}

pub(crate) fn tier(source: &dyn Source) -> Option<Tier> {
    let mut most = None;
    source.for_each(&mut |track| most = most.max(track.tier()));
    most
}

/// The lock of a working state, poisoned or not.
pub(crate) fn lock<T: Structure>(shared: &Shared<T>) -> std::sync::MutexGuard<'_, Working<T>> {
    shared
        .working
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}
