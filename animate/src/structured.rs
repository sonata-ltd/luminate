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
use std::time::Duration;

use arc_swap::ArcSwap;

use crate::color::{self, ColorSpace, Component, HueMethod, Interpolation, StopColor};
use crate::key::{MotionKey, TrackKey};
use crate::timing::TimingFunction;
use crate::track::{Curve, CurveKind, Easing, Tier, Track};

/// The space an animated colour moves through from one value to the next.
///
/// Shared by gradient colour stops, drop-shadow colours, and future
/// colour-bearing CSS properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ColorAnimation {
    /// CSS `<color>` interpolation's default (Color 4 §13.3): Oklab, or
    /// gamma-encoded sRGB when both colours are legacy. Rectangular: no
    /// hue route.
    #[default]
    Default,
    /// Another space (an extension of CSS). A polar space gives hue leaves,
    /// unwrapped on each retarget against their current position by the hue
    /// method; under a bouncy spring the hue need not move monotonically.
    In(Interpolation),
}

/// How a discrete change between non-corresponding structured values (e.g.
/// CSS Images 4 §7.4's abrupt switch at 50% or CSS Filter Effects §14.1's
/// non-matching filter lists) is timed.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Discrete {
    /// Under a spring: a linear timeline over the spring's perceptual
    /// duration (plus its delay), switching once at its middle. Under an
    /// ease: CSS's rule on the curve's own progress (≥ 0.5), which an
    /// overshooting easing can cross more than once.
    #[default]
    Default,
    /// A timeline of `duration` with `easing`, switching once, at the first
    /// instant `easing` reaches 0.5 (found once, when it starts).
    Timeline {
        /// How long the timeline runs.
        duration: Duration,
        /// Its timing function.
        easing: TimingFunction,
    },
    /// The switch follows a progress under the caller's curve itself
    /// (≥ 0.5): a pure threshold, which switches again each time an
    /// overshooting spring crosses back.
    SpringThreshold,
}

/// The space a colour's leaves are in, and its hue method when it is polar
/// (opt-in).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LeafSpace {
    pub(crate) space: ColorSpace,
    hue: Option<HueMethod>,
    /// Read back as a legacy colour (both ends legacy, sRGB).
    legacy: bool,
}

pub(crate) fn leaf_space(colors: ColorAnimation, a_legacy: bool, b_legacy: bool) -> LeafSpace {
    match colors {
        ColorAnimation::Default | ColorAnimation::In(Interpolation::Default) => {
            if a_legacy && b_legacy {
                LeafSpace {
                    space: ColorSpace::Srgb,
                    hue: None,
                    legacy: true,
                }
            } else {
                LeafSpace {
                    space: ColorSpace::Oklab,
                    hue: None,
                    legacy: false,
                }
            }
        }
        ColorAnimation::In(Interpolation::Rectangular(space)) => LeafSpace {
            space: space.into(),
            hue: None,
            legacy: false,
        },
        ColorAnimation::In(Interpolation::Polar(space, method)) => LeafSpace {
            space: space.into(),
            hue: Some(method),
            legacy: false,
        },
    }
}

/// `color` in `space`, components and alpha, missing as `None`.
pub(crate) fn components(color: &StopColor, space: ColorSpace) -> ([Option<f64>; 3], Option<f64>) {
    let converted = color::convert(color, space);
    (converted.components, converted.alpha)
}

/// Premultiplied leaves from plain components (the hue, if any, is not
/// premultiplied).
pub(crate) fn premultiply(space: ColorSpace, c: [f64; 3], alpha: f64) -> [f32; 4] {
    let hue = color::hue_index(space);
    let mut out = [0.0_f32; 4];
    for i in 0..3 {
        out[i] = if Some(i) == hue { c[i] } else { c[i] * alpha } as f32;
    }
    out[3] = alpha as f32;
    out
}

/// Unpremultiplies `leaves` in `space`, keeping any polar hue untouched.
pub(crate) fn unpremultiply(space: ColorSpace, leaves: [f32; 4]) -> ([f64; 3], f64) {
    let hue = color::hue_index(space);
    let alpha = f64::from(leaves[3]);
    let mut c = [0.0; 3];
    for i in 0..3 {
        let v = f64::from(leaves[i]);
        c[i] = if Some(i) == hue || alpha == 0.0 {
            if Some(i) == hue { v } else { 0.0 }
        } else {
            v / alpha
        };
    }
    (c, alpha)
}

/// Converts premultiplied leaves between spaces (rectangular).
fn convert_leaves(from: ColorSpace, to: ColorSpace, leaves: [f32; 4]) -> [f32; 4] {
    if from == to {
        return leaves;
    }
    let (c, alpha) = unpremultiply(from, leaves);
    let converted = color::from_xyz(to, color::to_xyz(from, c));
    premultiply(to, converted, alpha)
}

/// Rebuilds a [`StopColor`] from its premultiplied `leaves` in `space`.
pub(crate) fn color_of(space: LeafSpace, leaves: [f32; 4]) -> StopColor {
    let (c, alpha) = unpremultiply(space.space, leaves);
    let used = |v: f64| Component::Value(v as f32);
    let comps = [used(c[0]), used(c[1]), used(c[2])];
    let alpha = Component::Value((alpha as f32).clamp(0.0, 1.0));
    let made = if space.legacy {
        StopColor::legacy(space.space, comps, alpha)
    } else {
        StopColor::new(space.space, comps, alpha)
    };
    made.unwrap_or_else(|_| StopColor::from(iced_core::Color::TRANSPARENT))
}

/// A colour's retarget (R4.7), formed before any leaf changes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColorPlan {
    space: LeafSpace,
    /// The leaves converted into the new space: (position, velocity).
    converted: Option<[(f32, f32); 4]>,
    /// A powerless hue's jump: the hue leaf and where it rests.
    jump: Option<(usize, f32)>,
    /// Turns taken off the hue leaf (renormalised), and which leaf.
    shift: Option<(usize, f32)>,
    goal: [f32; 4],
}

/// Points a colour's leaves at `color` (R4.7): in the pair's space,
/// converting the state's leaves — position and velocity — when the space
/// changes; a missing target component keeps the leaf's position; polar
/// hues unwrap against the current position.
///
/// `None` when a converted position or velocity, or the goal, is past
/// `f32`: the pair is then not representable leaf by leaf.
pub(crate) fn plan_color(
    stop_color: &[Leaf; 4],
    stop_space: LeafSpace,
    color: &StopColor,
    colors: ColorAnimation,
    leaves: &Leaves<'_>,
) -> Option<ColorPlan> {
    let space = leaf_space(colors, stop_space.legacy, color.is_legacy());
    let mut now = stop_color.map(|leaf| leaves.value(leaf));
    let mut converted = None;
    if space.space != stop_space.space {
        let velocity = stop_color.map(|leaf| leaves.velocity(leaf));
        let to = convert_leaves(stop_space.space, space.space, now);
        let h = 1e-3_f32;
        let ahead: [f32; 4] = std::array::from_fn(|i| now[i] + velocity[i] * h);
        let ahead = convert_leaves(stop_space.space, space.space, ahead);
        let pairs: [(f32, f32); 4] = std::array::from_fn(|i| (to[i], (ahead[i] - to[i]) / h));
        if !pairs.iter().all(|(p, v)| p.is_finite() && v.is_finite()) {
            return None;
        }
        now = to;
        converted = Some(pairs);
    }
    finish_color_plan(space, now, converted, color)
}

/// Plans a retarget from an authored colour that has settled at rest,
/// re-seating the leaves in the pair's space directly from `settled` so no
/// stale [`LeafSpace`] or cross-space round-trip drift carries over.
pub(crate) fn plan_settled_color(
    settled: &StopColor,
    color: &StopColor,
    colors: ColorAnimation,
) -> Option<ColorPlan> {
    let space = leaf_space(colors, settled.is_legacy(), color.is_legacy());
    let (c, alpha) = components(settled, space.space);
    let now = premultiply(
        space.space,
        c.map(|v| v.unwrap_or(0.0)),
        alpha.unwrap_or(0.0),
    );
    if !now.iter().all(|v| v.is_finite()) {
        return None;
    }
    let converted = Some(now.map(|position| (position, 0.0)));
    finish_color_plan(space, now, converted, color)
}

fn finish_color_plan(
    space: LeafSpace,
    mut now: [f32; 4],
    converted: Option<[(f32, f32); 4]>,
    color: &StopColor,
) -> Option<ColorPlan> {
    let (current, current_alpha) = unpremultiply(space.space, now);
    let (target, alpha) = components(color, space.space);
    let alpha = alpha.unwrap_or(current_alpha);
    let mut plain: [f64; 3] = std::array::from_fn(|i| target[i].unwrap_or(current[i]));
    let (mut jump, mut shift) = (None, None);
    if let (Some(method), Some(h)) = (space.hue, color::hue_index(space.space)) {
        let target_powerless = target[h].is_none() || color::is_powerless(space.space, plain);
        let current_powerless = color::is_powerless(space.space, current);
        if target_powerless {
            // The missing hue takes the current one's: carried forward.
            plain[h] = current[h];
        } else if current_powerless {
            // A powerless hue jumps, invisibly: its chroma is within ε.
            let to = target[h].unwrap_or(0.0).rem_euclid(360.0) as f32;
            jump = Some((h, to));
            now[h] = to;
            plain[h] = f64::from(to);
        } else {
            let at = f64::from(now[h]);
            let base = at.rem_euclid(360.0);
            let (a, b) = color::fix_hues(base, target[h].unwrap_or(0.0).rem_euclid(360.0), method);
            plain[h] = at + (b - a);
        }
        // Renormalised far from zero, the motion unchanged.
        let position = f64::from(now[h]);
        if position.abs() > 720.0 || plain[h].abs() > 720.0 {
            let turns = (position / 360.0).trunc() * 360.0;
            shift = Some((h, -(turns as f32)));
            plain[h] -= turns;
        }
    }
    let goal = premultiply(space.space, plain, alpha);
    goal.iter().all(|v| v.is_finite()).then_some(ColorPlan {
        space,
        converted,
        jump,
        shift,
        goal,
    })
}

/// Carries out [`plan_color`]'s plan.
pub(crate) fn apply_color(
    stop_color: &[Leaf; 4],
    stop_space: &mut LeafSpace,
    plan: ColorPlan,
    leaves: &mut Leaves<'_>,
) {
    if let Some(pairs) = plan.converted {
        for (leaf, (position, velocity)) in stop_color.iter().zip(pairs) {
            leaves.reseat(*leaf, position, velocity, position);
        }
    }
    *stop_space = plan.space;
    if let Some((h, to)) = plan.jump {
        leaves.reseat(stop_color[h], to, 0.0, to);
    }
    if let Some((h, delta)) = plan.shift
        && delta != 0.0
    {
        leaves.shift(stop_color[h], delta);
    }
    for (leaf, value) in stop_color.iter().zip(plan.goal) {
        leaves.retarget(*leaf, value);
    }
}

/// The timeline of a discrete switch, the progress it switches at, and,
/// for a monotonic timeline, how long after its start it switches.
pub(crate) fn timeline(curve: &Curve, discrete: &Discrete) -> (Curve, f32, Option<Duration>) {
    match (discrete, curve.kind()) {
        (Discrete::SpringThreshold, _) | (Discrete::Default, CurveKind::Ease { .. }) => {
            (curve.clone().once(), 0.5, None)
        }
        (Discrete::Default, CurveKind::Spring(params)) => (
            Curve::ease(Easing::Linear, params.duration()).delayed(curve.delay()),
            0.5,
            Some(curve.delay() + params.duration() / 2),
        ),
        (Discrete::Timeline { duration, easing }, _) => {
            let half = first_half(easing);
            (
                Curve::ease(Easing::Linear, *duration).delayed(curve.delay()),
                half,
                Some(curve.delay() + duration.mul_f64(f64::from(half))),
            )
        }
    }
}

/// Adds an optional duration to the engine clock in nanoseconds.
pub(crate) fn instant(clock: u64, after: Option<Duration>) -> Option<u64> {
    after.map(|after| clock.saturating_add(u64::try_from(after.as_nanos()).unwrap_or(u64::MAX)))
}

/// The first progress at which `easing` reaches 0.5.
fn first_half(easing: &TimingFunction) -> f32 {
    easing.first_crossing(0.5)
}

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
    /// Whether this read represents the leaf at its authored declaration.
    fn at_declaration(&self, leaf: Leaf) -> bool;
    /// The engine's clock, in nanoseconds (`u64::MAX` for a target read:
    /// every pending instant has passed).
    fn clock(&self) -> u64;
}

/// The leaves of one structured value: creates, retargets and releases the
/// tracks behind them, under the engine's track map lock.
pub(crate) struct Leaves<'a> {
    pub(crate) key: MotionKey,
    pub(crate) group: u64,
    pub(crate) curve: Curve,
    pub(crate) build: u64,
    /// The strongest tier a consumer has marked on this group.
    pub(crate) tier: Option<Tier>,
    /// The engine's clock, in nanoseconds, at this declaration.
    pub(crate) clock: u64,
    pub(crate) map: &'a mut HashMap<TrackKey, Arc<Track>>,
    pub(crate) tracks: &'a mut Vec<Option<Arc<Track>>>,
    /// The `TrackKey::Leaf` ordinal for each occupied slot in `tracks`.
    pub(crate) ordinals: &'a mut Vec<Option<u64>>,
    pub(crate) free: &'a mut Vec<Leaf>,
    pub(crate) salt: &'a mut u64,
    /// Whether any leaf was created or released through this handle.
    pub(crate) mutated: bool,
}

impl Leaves<'_> {
    /// The curve leaves are retargeted under.
    pub(crate) fn curve(&self) -> &Curve {
        &self.curve
    }

    /// A new leaf resting at `value`.
    pub(crate) fn rest(&mut self, value: f32) -> Leaf {
        *self.salt += 1;
        let ordinal = *self.salt;
        let key = TrackKey::Leaf {
            parent: self.key,
            group: self.group,
            ordinal,
        };
        let track = Arc::new(Track::new(&self.curve, &[value], None, self.build));
        if let Some(tier) = self.tier {
            track.mark_tier(tier);
        }
        let _ = self.map.insert(key, Arc::clone(&track));
        self.mutated = true;
        if let Some(leaf) = self.free.pop() {
            self.tracks[leaf as usize] = Some(track);
            self.ordinals[leaf as usize] = Some(ordinal);
            leaf
        } else {
            let leaf = Leaf::try_from(self.tracks.len()).expect("fewer than 2³² leaves");
            self.tracks.push(Some(track));
            self.ordinals.push(Some(ordinal));
            leaf
        }
    }

    /// Creates an independent copy of `leaf` preserving its live solver state,
    /// delay, and cycle progress.
    pub(crate) fn fork(&mut self, leaf: Leaf) -> Leaf {
        *self.salt += 1;
        let ordinal = *self.salt;
        let key = TrackKey::Leaf {
            parent: self.key,
            group: self.group,
            ordinal,
        };
        let track = Arc::new(self.track(leaf).fork(self.build));
        if let Some(tier) = self.tier {
            track.mark_tier(tier);
        }
        let _ = self.map.insert(key, Arc::clone(&track));
        self.mutated = true;
        if let Some(slot) = self.free.pop() {
            self.tracks[slot as usize] = Some(track);
            self.ordinals[slot as usize] = Some(ordinal);
            slot
        } else {
            let slot = Leaf::try_from(self.tracks.len()).expect("fewer than 2³² leaves");
            self.tracks.push(Some(track));
            self.ordinals.push(Some(ordinal));
            slot
        }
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
    pub(crate) fn enter_with(&mut self, curve: &Curve, from: f32, to: f32) -> Leaf {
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
        let curve = self.curve.clone();
        self.track(leaf).retarget(&curve, &[to]);
    }

    /// Puts `leaf` at `position`, moving at `velocity`, headed for `to`.
    pub(crate) fn reseat(&mut self, leaf: Leaf, position: f32, velocity: f32, to: f32) {
        let curve = self.curve.clone();
        self.track(leaf)
            .reseat(&curve, &[position], &[velocity], &[to]);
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

    /// Whether the leaf has settled at a declaration of exactly `value`.
    /// A leaf returned to its origin still needs its declaration if recurved.
    pub(crate) fn rests_at(&self, leaf: Leaf, value: f32) -> bool {
        self.rests_at_declaration(leaf) && self.value(leaf) == value && self.target(leaf) == value
    }

    pub(crate) fn rests_at_declaration(&self, leaf: Leaf) -> bool {
        self.track(leaf).ends_at_declaration() && self.is_settled(leaf)
    }

    /// Every leaf the state holds, under the value's new curve: each keeps
    /// its target, position and velocity, and the curve applies as a
    /// changed curve does to a scalar track (an ease restarts its progress,
    /// a spring retunes, a repeat or delay starts over) — except `skip`.
    pub(crate) fn recurve(&mut self, skip: &[Leaf]) {
        let curve = self.curve.clone();
        for (index, track) in self.tracks.iter().enumerate() {
            let Some(track) = track else { continue };
            if skip.contains(&(index as Leaf)) {
                continue;
            }
            track.recurve(&curve);
        }
    }

    /// Lets go of `leaf`: stops it where it is and removes its track from the
    /// engine map immediately so it is never ticked again.
    pub(crate) fn release(&mut self, leaf: Leaf) {
        if let Some(track) = self.tracks[leaf as usize].take() {
            if let Some(ordinal) = self.ordinals[leaf as usize].take() {
                let _ = self.map.remove(&TrackKey::Leaf {
                    parent: self.key,
                    group: self.group,
                    ordinal,
                });
            }
            self.free.push(leaf);
            self.mutated = true;
            if !track.is_settled() {
                let here = track.value();
                track.reseat(&self.curve, &here, &[0.0], &here);
            }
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

    fn at_declaration(&self, leaf: Leaf) -> bool {
        let Some(Some(track)) = self.published.tracks.get(leaf as usize) else {
            return true;
        };
        track.ends_at_declaration() && (self.target || track.is_settled())
    }

    fn clock(&self) -> u64 {
        if self.target { u64::MAX } else { self.clock }
    }
}

/// The working state of a structured key, behind its lock, and what it
/// last published.
pub(crate) struct Shared<T: Structure> {
    pub(crate) key: MotionKey,
    pub(crate) group: u64,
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
    /// The `TrackKey::Leaf` ordinal for each occupied slot in `tracks`.
    pub(crate) ordinals: Vec<Option<u64>>,
    /// Vacant indices in `tracks`, reusable in constant time.
    pub(crate) free: Vec<Leaf>,
    pub(crate) salt: u64,
}

impl<T: Structure> Shared<T> {
    /// Creates a new structured group resting at `target`, registering its
    /// leaves in `map`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        key: MotionKey,
        group: u64,
        curve: &Curve,
        target: T,
        build: u64,
        anchor: Arc<Track>,
        clock: Arc<std::sync::atomic::AtomicU64>,
        map: &mut HashMap<TrackKey, Arc<Track>>,
    ) -> Arc<Self> {
        let mut tracks = Vec::new();
        let mut ordinals = Vec::new();
        let mut free = Vec::new();
        let mut salt = 0;
        let mut leaves = Leaves {
            key,
            group,
            curve: curve.clone(),
            build,
            tier: None,
            clock: clock.load(std::sync::atomic::Ordering::Relaxed),
            map,
            tracks: &mut tracks,
            ordinals: &mut ordinals,
            free: &mut free,
            salt: &mut salt,
            mutated: false,
        };
        let state = target.rest(&mut leaves);
        let working = Working {
            state,
            target,
            curve: curve.clone(),
            tracks,
            ordinals,
            free,
            salt,
        };
        Arc::new(Self {
            key,
            group,
            published: ArcSwap::from_pointee(Published {
                state: working.state.clone(),
                tracks: working.tracks.clone().into(),
            }),
            working: Mutex::new(working),
            anchor,
            clock,
        })
    }

    /// Prunes, recurves and retargets an existing structured group in place,
    /// publishing if anything changed.
    pub(crate) fn update(
        &self,
        curve: &Curve,
        target: T,
        build: u64,
        map: &mut HashMap<TrackKey, Arc<Track>>,
    ) {
        let mut working = lock(self);
        let working = &mut *working;
        let mut leaves = Leaves {
            key: self.key,
            group: self.group,
            curve: curve.clone(),
            build,
            tier: self.anchor.tier(),
            clock: self.clock.load(std::sync::atomic::Ordering::Relaxed),
            map,
            tracks: &mut working.tracks,
            ordinals: &mut working.ordinals,
            free: &mut working.free,
            salt: &mut working.salt,
            mutated: false,
        };
        T::prune(&mut working.state, &mut leaves);
        let mut dirty = leaves.mutated;
        // A changed curve alone is a retarget, as for a scalar track.
        if working.curve != *curve {
            let skip = T::timelines(&working.state);
            leaves.recurve(&skip);
            T::restart_timelines(&mut working.state, &mut leaves);
            working.curve = curve.clone();
            dirty = true;
        }
        if working.target != target {
            target.retarget(&mut working.state, &mut leaves);
            working.target = target;
            dirty = true;
        }
        if dirty {
            self.publish(working);
        }
    }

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
    fn mark_tier(&self, tier: Tier);
    fn tier(&self) -> Option<Tier>;
    /// Removes all live leaf tracks belonging to this group from `map`.
    fn remove_leaves(&self, map: &mut HashMap<TrackKey, Arc<Track>>);
    /// Runs [`Structure::prune`] on this group, removing dead leaf tracks
    /// from `map` and publishing the pruned state if anything changed.
    ///
    /// Returns `true` when any leaves were released or replaced.
    fn prune(&self, map: &mut HashMap<TrackKey, Arc<Track>>, build: u64, clock: u64) -> bool;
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

    fn mark_tier(&self, tier: Tier) {
        if self.anchor.tier() >= Some(tier) {
            return;
        }
        // Serialize a promotion with leaf creation. Later declarations inherit
        // the mark from the anchor, even after the current leaves are pruned.
        let working = lock(self);
        for track in working.tracks.iter().flatten() {
            track.mark_tier(tier);
        }
        self.anchor.mark_tier(tier);
    }

    fn tier(&self) -> Option<Tier> {
        self.anchor.tier()
    }

    fn remove_leaves(&self, map: &mut HashMap<TrackKey, Arc<Track>>) {
        let working = lock(self);
        for ordinal in working.ordinals.iter().flatten() {
            let _ = map.remove(&TrackKey::Leaf {
                parent: self.key,
                group: self.group,
                ordinal: *ordinal,
            });
        }
    }

    fn prune(&self, map: &mut HashMap<TrackKey, Arc<Track>>, build: u64, clock: u64) -> bool {
        let mut working = lock(self);
        let working = &mut *working;
        let mut leaves = Leaves {
            key: self.key,
            group: self.group,
            curve: working.curve.clone(),
            build,
            tier: self.anchor.tier(),
            clock,
            map,
            tracks: &mut working.tracks,
            ordinals: &mut working.ordinals,
            free: &mut working.free,
            salt: &mut working.salt,
            mutated: false,
        };
        T::prune(&mut working.state, &mut leaves);
        let mutated = leaves.mutated;
        if mutated {
            self.publish(working);
        }
        mutated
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

/// The lock of a working state, poisoned or not.
pub(crate) fn lock<T: Structure>(shared: &Shared<T>) -> std::sync::MutexGuard<'_, Working<T>> {
    shared
        .working
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::Duration;

    use crate::key::{MotionKey, TrackKey};
    use crate::structured::Leaves;
    use crate::track::{Curve, Easing};

    #[test]
    fn release_removes_leaf_track_from_engine_map_immediately() {
        let key = MotionKey::unique();
        let group = 7;
        let curve = Curve::ease(Easing::Linear, Duration::from_millis(100));
        let mut map = HashMap::new();
        let mut tracks = Vec::new();
        let mut ordinals = Vec::new();
        let mut free = Vec::new();
        let mut salt = 0;

        let mut leaves = Leaves {
            key,
            group,
            curve,
            build: 0,
            tier: None,
            clock: 0,
            map: &mut map,
            tracks: &mut tracks,
            ordinals: &mut ordinals,
            free: &mut free,
            salt: &mut salt,
            mutated: false,
        };

        let a = leaves.enter(0.0, 100.0);
        let b = leaves.rest(5.0);
        assert_eq!(leaves.map.len(), 2);
        assert!(!leaves.is_settled(a));

        leaves.mutated = false;
        leaves.release(a);
        assert!(leaves.mutated);
        assert_eq!(
            leaves.map.len(),
            1,
            "released leaf must leave the engine track map immediately"
        );
        assert!(
            !leaves.map.contains_key(&TrackKey::Leaf {
                parent: key,
                group,
                ordinal: 1,
            }),
            "released leaf's exact TrackKey must be removed"
        );
        assert!(
            leaves.map.contains_key(&TrackKey::Leaf {
                parent: key,
                group,
                ordinal: 2,
            }),
            "sibling leaf stays in the engine map"
        );

        // Reusing the freed slot assigns a fresh ordinal and never collides.
        let c = leaves.rest(9.0);
        assert_eq!(c, a, "slot index is recycled from the free list");
        assert_eq!(leaves.map.len(), 2);
        assert!(leaves.map.contains_key(&TrackKey::Leaf {
            parent: key,
            group,
            ordinal: 3,
        }));
        assert_eq!(leaves.value(b), 5.0);
        assert_eq!(leaves.value(c), 9.0);
    }
}
