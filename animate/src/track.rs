//! A single animation track: one property, one curve, any number of
//! components (inline up to four).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

pub use iced_core::animation::Easing;

use crate::repeat::Repeat;
use crate::slots::{AtomicSlots, Slots};
use crate::spring::{Spring, SpringParams, saturate};
use crate::timing::TimingFunction;

/// How a track gets from its current value to its target.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CurveKind {
    /// Physical spring. Carries velocity, so retargeting mid-flight continues
    /// the motion instead of restarting it. The default.
    Spring(SpringParams),
    /// Fixed-duration easing curve. Restarts from the current value on
    /// retarget, which reads as a cut rather than a redirection.
    ///
    /// The value is `from + (to − from)·e`, `e` the timing function's value
    /// at the run's progress, formed in `f64` and saturated at `±f32::MAX`
    /// (so an easing that overshoots, even to an infinity, stops at `f32`'s
    /// edge). Where the timing function returns `NaN` (or the blend is
    /// otherwise not a number, as `0·∞` is for equal ends), the track
    /// **holds the value currently shown** — the value the run started from
    /// on its first frame, else the last one published — until the timing
    /// function is a number again; the run still ends exactly on its target
    /// at its end. See [`Curve::ease`] and [`Curve::timing`].
    Ease {
        /// The timing function.
        timing: TimingFunction,
        /// How long a full transition takes.
        duration: Duration,
    },
}

/// A curve plus an optional lead-in delay.
///
/// Curves are meant to be declared once as constants and shared, see
/// [`crate::curves`].
#[derive(Debug, Clone, PartialEq)]
pub struct Curve {
    kind: CurveKind,
    delay: Duration,
    repeat: Repeat,
}

impl Curve {
    /// A spring curve with no delay.
    #[must_use]
    pub const fn spring(params: SpringParams) -> Self {
        Self {
            kind: CurveKind::Spring(params),
            delay: Duration::ZERO,
            repeat: Repeat::ONCE,
        }
    }

    /// An easing curve of the given duration, with no delay.
    ///
    /// Any [`Easing`] works, a [`Custom`](Easing::Custom) one too: an
    /// easing may overshoot `[0, 1]` (the value blends past its ends, and
    /// stops at `±f32::MAX`), and one that returns `NaN` at some progress
    /// holds the value currently shown there rather than publishing a
    /// `NaN` (see [`CurveKind::Ease`]). Every run ends exactly on its
    /// target, whatever the easing returns at its end.
    #[must_use]
    pub const fn ease(easing: Easing, duration: Duration) -> Self {
        Self::timing(TimingFunction::from_easing(easing), duration)
    }

    /// A fixed-duration curve driven by a crate-owned [`TimingFunction`],
    /// with no delay.
    #[must_use]
    pub const fn timing(timing: TimingFunction, duration: Duration) -> Self {
        Self {
            kind: CurveKind::Ease { timing, duration },
            delay: Duration::ZERO,
            repeat: Repeat::ONCE,
        }
    }

    /// Sets (replaces) the lead-in delay of this curve.
    ///
    /// A delay applies when the track is retargeted: the value holds its
    /// current pose for `delay`, then moves. This is what staggers a
    /// sequence. A retarget while a delayed spring is still moving holds it
    /// where it is for the delay and then continues with the velocity it
    /// had. Calling `delayed` twice keeps only the last delay; it does not
    /// accumulate.
    #[must_use]
    pub const fn delayed(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    /// The interpolation this curve runs.
    #[must_use]
    pub const fn kind(&self) -> &CurveKind {
        &self.kind
    }

    /// How long the curve waits before it starts moving.
    #[must_use]
    pub const fn delay(&self) -> Duration {
        self.delay
    }

    /// Runs this curve more than once; see [`Repeat`].
    #[must_use]
    pub const fn repeat(mut self, repeat: Repeat) -> Self {
        self.repeat = repeat;
        self
    }

    /// How this curve repeats: [`Repeat::ONCE`] unless
    /// [`repeat`](Self::repeat) said otherwise.
    #[must_use]
    pub const fn repetition(&self) -> Repeat {
        self.repeat
    }

    /// The same curve, run once.
    pub(crate) const fn once(mut self) -> Self {
        self.repeat = Repeat::ONCE;
        self
    }
}

impl Default for Curve {
    fn default() -> Self {
        crate::curves::SMOOTH
    }
}

/// What a moving track costs to present, and therefore what the host must
/// invalidate when it moves.
///
/// Set by whichever widget binds the value, and only ever raised, a track
/// read from both a `draw` and a `layout` is treated as [`Tier::Layout`]. A
/// track nobody has marked has no tier ([`Anim::tier`] is `None`); the
/// engine treats it as [`Tier::Paint`], which is correct for any value read
/// in `draw`.
///
/// [`Anim::tier`]: crate::Anim::tier
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Tier {
    /// Consumed by the compositor (transform, opacity). Needs a redraw, and
    /// not even a re-record of a cached texture.
    ///
    /// This crate never produces it: only a compositor-tier widget such as
    /// `Cached` in `iced_texture_cache` marks a track `Composite`.
    Composite = 0,
    /// Read during `draw` (colours, radii, border widths). Needs a redraw.
    Paint = 1,
    /// Read during `layout` (sizes, padding, text size). Needs a relayout on
    /// top of the redraw, so it is the expensive tier.
    Layout = 2,
}

/// Stored tier byte for "no widget has marked this track yet".
const UNMARKED: u8 = 0;

impl Tier {
    /// The byte stored for a marked tier; one above the discriminant so that
    /// `0` can mean unmarked.
    const fn mark(self) -> u8 {
        self as u8 + 1
    }

    /// Decodes a stored byte; `None` for [`UNMARKED`].
    fn from_mark(raw: u8) -> Option<Self> {
        match raw {
            UNMARKED => None,
            1 => Some(Tier::Composite),
            2 => Some(Tier::Paint),
            3 => Some(Tier::Layout),
            _ => unreachable!("corrupted tier byte {raw}"),
        }
    }
}

/// Where a keyed element is in its enter/present/exit life.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Phase {
    Present = 0,
    Entering = 1,
    Exiting = 2,
}

impl Phase {
    fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Phase::Present,
            1 => Phase::Entering,
            2 => Phase::Exiting,
            _ => unreachable!("corrupted phase byte {raw}"),
        }
    }
}

/// Solver state. The curve that produced it is stored alongside, so the two
/// can never disagree.
#[derive(Clone)]
enum Solver {
    Spring {
        params: SpringParams,
        /// One spring per component, each with its own velocity.
        springs: Box<[Spring]>,
    },
    Ease {
        timing: TimingFunction,
        duration: Duration,
        from: Slots,
        elapsed: f32,
        reversed: bool,
    },
}

impl Solver {
    fn new(curve: &Curve, start: &[f32]) -> Self {
        match &curve.kind {
            CurveKind::Spring(params) => Solver::Spring {
                params: *params,
                springs: start.iter().map(|s| Spring::new(*params, *s)).collect(),
            },
            CurveKind::Ease { timing, duration } => Solver::Ease {
                timing: timing.clone(),
                duration: *duration,
                from: Slots::from_slice(start),
                elapsed: 0.0,
                reversed: false,
            },
        }
    }

    fn same_family(&self, kind: &CurveKind) -> bool {
        matches!(
            (self, kind),
            (Solver::Spring { .. }, CurveKind::Spring(_))
                | (Solver::Ease { .. }, CurveKind::Ease { .. })
        )
    }

    fn kind(&self) -> CurveKind {
        match self {
            Solver::Spring { params, .. } => CurveKind::Spring(*params),
            Solver::Ease {
                timing, duration, ..
            } => CurveKind::Ease {
                timing: timing.clone(),
                duration: *duration,
            },
        }
    }
}

#[derive(Clone)]
struct State {
    solver: Solver,
    delay: Duration,
    target: Slots,
    /// Time left before the curve starts moving, in seconds.
    delay_left: f32,
    /// The repeat the caller asked for; what `retarget` compares, so that a
    /// view restating it every build changes nothing.
    requested: Repeat,
    /// The repeat in force: `requested`, or once for a cycle between a
    /// value and itself, which would ask for frames and move nothing.
    repeat: Repeat,
    /// Where the cycle starts and where it was told to go. `target` is where
    /// the run in progress is headed: `declared` on odd runs, `origin` on
    /// the even runs of an alternating cycle.
    origin: Slots,
    declared: Slots,
    /// The run in progress, counted from 1.
    run: u32,
}

/// Replaces every non-finite component of `values` with the matching
/// component of `fallback`.
///
/// Returns whether anything was replaced. The fallback is always a value the
/// track has already published, so it is finite by construction.
fn sanitise(values: &mut [f32], fallback: &[f32]) -> bool {
    let mut replaced = false;

    for (value, fallback) in values.iter_mut().zip(fallback) {
        if !value.is_finite() {
            *value = *fallback;
            replaced = true;
        }
    }

    replaced
}

/// The most runs one tick crosses. Only a very short curve under a long
/// frame gets near it, and an eased repeat drops whole pairs of runs first.
const MAX_RUNS_PER_TICK: u32 = 64;

/// Bit-for-bit equality.
fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// `from + (to − from)·t`, formed in `f64` and rounded once, saturated at
/// `±f32::MAX`: ends so far apart that `to − from` is past `f32` still
/// blend to a finite value, and a `t` that overshoots past `f32` stops at
/// its edge, as a spring's bounce does. For finite ends, `NaN` only for a
/// `NaN` `t` (or an infinite one and equal ends).
///
/// Every interpolation of the animation paths blends through it: eases,
/// and the transform functions and decomposed matrices a transition
/// blends.
pub(crate) fn lerp(from: f32, to: f32, t: f32) -> f32 {
    let from = f64::from(from);
    saturate(from + (f64::from(to) - from) * f64::from(t))
}

/// `a + b` in `f64`, saturated at `±f32::MAX`.
fn saturating_add(a: f32, b: f32) -> f32 {
    saturate(f64::from(a) + f64::from(b))
}

/// Evaluates an eased run at `progress ∈ [0, 1]`, applying CSS's reversed-time
/// and `before`-flag rules (Web Animations §4.8.4 & §4.9.1) and replacing any
/// non-finite component with `fallback`.
fn ease_at(
    timing: &crate::timing::TimingFunction,
    from: &[f32],
    to: &[f32],
    progress: f32,
    reversed: bool,
    fallback: &[f32],
) -> Slots {
    let mut out = Slots::from_slice(fallback);
    if reversed {
        let eased = timing.value(1.0 - progress, true);
        for (i, value) in out.iter_mut().enumerate() {
            *value = lerp(to[i], from[i], eased);
        }
    } else {
        let eased = timing.value(progress, false);
        for (i, value) in out.iter_mut().enumerate() {
            *value = lerp(from[i], to[i], eased);
        }
    }
    // An easing that returns `NaN` holds the fallback value, as a non-finite
    // target does (round 7, decision 1: intended, see `CurveKind::Ease`); an
    // infinite one saturates in `lerp`, or between equal ends is `0·∞`, `NaN`,
    // and held.
    let _ = sanitise(&mut out, fallback);
    out
}

/// Advances the run in progress by `dt`: the new value, whether the run is
/// over, and the time the frame ran past its end — always zero for a
/// spring, whose end is a tolerance rather than an instant.
fn solve(state: &mut State, dt: f32, current: &[f32]) -> (Slots, bool, f32) {
    let mut next = Slots::from_slice(current);
    let goals = state.target.clone();

    match &mut state.solver {
        Solver::Spring { springs, .. } => {
            let mut all_settled = true;

            for (i, spring) in springs.iter_mut().enumerate() {
                spring.tick(dt);

                if spring.is_settled() {
                    spring.snap();
                } else {
                    all_settled = false;
                }

                next[i] = spring.position();
            }

            (next, all_settled, 0.0)
        }
        Solver::Ease {
            timing,
            duration,
            from,
            elapsed,
            reversed,
        } => {
            *elapsed += dt;

            let total = duration.as_secs_f32().max(f32::EPSILON);
            let progress = (*elapsed / total).clamp(0.0, 1.0);
            next = ease_at(timing, from, &goals, progress, *reversed, current);

            (next, progress >= 1.0, (*elapsed - total).max(0.0))
        }
    }
}

/// Sets the solver up for the run after the one that just ended.
/// The repeat a cycle from `origin` to `declared` actually runs — a cycle
/// that goes nowhere runs once — and where it comes to rest: back at
/// `origin` after an even number of alternating runs, else at `declared`.
fn cycle(requested: Repeat, origin: &Slots, declared: &Slots) -> (Repeat, Slots) {
    let repeat = if same(origin, declared) {
        Repeat::ONCE
    } else {
        requested
    };
    let rest = if repeat.rests_at_start() {
        origin.clone()
    } else {
        declared.clone()
    };
    (repeat, rest)
}

fn start_next_run(state: &mut State) {
    // `u32::MAX` is odd, so wrapping to 2 keeps the direction of a forever
    // cycle that outlives the counter.
    state.run = state.run.checked_add(1).unwrap_or(2);

    let repeat = state.repeat;
    let reversed = repeat.is_reversed(state.run);
    let (from, to) = if reversed {
        (state.declared.clone(), state.origin.clone())
    } else {
        (state.origin.clone(), state.declared.clone())
    };
    state.target = to.clone();

    match &mut state.solver {
        Solver::Spring { params, springs } => {
            for (i, spring) in springs.iter_mut().enumerate() {
                // Alternating, the spring is already at rest on `from` and
                // turns round there; otherwise it jumps back and starts over.
                if !repeat.is_alternate() {
                    *spring = Spring::new(*params, from[i]);
                }
                spring.set_target(to[i]);
            }
        }
        Solver::Ease {
            from: start,
            elapsed,
            reversed: backwards,
            ..
        } => {
            *start = from;
            *elapsed = 0.0;
            *backwards = reversed;
        }
    }
}

/// Drops whole pairs of eased runs a long frame swallowed. A pair keeps the
/// direction of the run in progress; a finite repeat also counts the dropped
/// runs, and only drops pairs it still has ahead of the run in progress, so
/// the elapsed time past its last run is not lost.
fn skip_whole_cycles(state: &mut State, leftover: f32) -> f32 {
    let Solver::Ease { duration, .. } = &state.solver else {
        return leftover;
    };

    let pair =
        2.0 * (duration.as_secs_f32().max(f32::EPSILON) + state.repeat.pause().as_secs_f32());

    match state.repeat.runs() {
        None => leftover % pair,
        Some(runs) => {
            let ahead = runs.saturating_sub(state.run) / 2;
            let pairs = ((leftover / pair) as u32).min(ahead);
            state.run += 2 * pairs;
            // `max`: rounding must not leave a hair of negative time.
            (leftover - pairs as f32 * pair).max(0.0)
        }
    }
}

/// What one [`Track::tick`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Step {
    /// The track is still moving (or holding a delay) and wants another frame.
    pub(crate) animating: bool,
    /// A new value was published this frame, including the final value at the
    /// target.
    pub(crate) changed: bool,
    /// The track transitioned from moving to settled on this tick.
    pub(crate) settled: bool,
}

/// One animated property.
///
/// Reads take no lock: `tick` publishes each component into an atomic, and
/// [`value`] loads them. The mutex guards only the solver, which is touched
/// once per frame by the tick and again when the view retargets it.
///
/// Every publication is a `Release` store and every read an `Acquire` load,
/// so a reader that sees a value also sees whatever was written before it
/// was published; [`restart_with`](Self::restart_with) relies on that.
///
/// [`value`]: Self::value
pub(crate) struct Track {
    value: AtomicSlots,
    /// How many times the track has been [restarted](Self::restart): which
    /// run the published value belongs to. Stored after the run's first
    /// value, so a reader that sees a run sees that value, or a later one.
    run: AtomicU64,
    /// What the track means: `None` for a plain value, or the type of the
    /// ends a [`Motion::transition`] or transform target blends through
    /// it, its progress. A key is only ever declared again with the same
    /// meaning; see `engine::reuse_mismatch`.
    ///
    /// [`Motion::transition`]: crate::Motion::transition
    ends: Option<std::any::TypeId>,
    /// The target of [`state`](Self::state), mirrored into atomics so that a
    /// widget can read it in `layout` as cheaply as it reads the value.
    target: AtomicSlots,
    components: usize,
    /// Whether the published endpoint is the declaration (an even alternate
    /// cycle with distinct ends instead publishes its origin).
    ends_at_declaration: AtomicBool,
    settled: AtomicBool,
    /// Set when an out-of-tick publication (`retarget_with`, `restart_with`,
    /// `reseat`, `shift`) changes the published value; consumed on the next
    /// tick or `pending_status` check so layout invalidation is never missed.
    dirty: AtomicBool,
    tier: AtomicU8,
    /// Set by every read or write since the last [`stamp`](Self::stamp).
    touched: AtomicBool,
    /// The last build that touched this track.
    last_touched: AtomicU64,
    phase: AtomicU8,
    warned_non_finite: AtomicBool,
    forever: AtomicBool,
    warned_ignored_repeat: AtomicBool,
    warned_forever_layout: AtomicBool,
    state: Mutex<State>,
}

impl std::fmt::Debug for Track {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Track")
            .field("value", &self.value())
            .field("components", &self.components)
            .field("settled", &self.is_settled())
            .field("tier", &self.tier())
            .field("phase", &self.phase())
            .finish_non_exhaustive()
    }
}

impl Track {
    /// Creates a track resting at `initial`, holding one scalar per
    /// component of it; `ends` is the type of the ends a transition blends
    /// through it, `None` for a plain value.
    ///
    /// A non-finite `initial` rests at `0.0` for that component.
    pub(crate) fn new(
        curve: &Curve,
        initial: &[f32],
        ends: Option<std::any::TypeId>,
        build: u64,
    ) -> Self {
        let mut start = Slots::from_slice(initial);
        let components = start.len();
        let _ = sanitise(&mut start, &Slots::zeroed(components));

        Self {
            value: AtomicSlots::new(&start),
            target: AtomicSlots::new(&start),
            run: AtomicU64::new(0),
            ends,
            components,
            ends_at_declaration: AtomicBool::new(true),
            settled: AtomicBool::new(true),
            dirty: AtomicBool::new(false),
            tier: AtomicU8::new(UNMARKED),
            touched: AtomicBool::new(true),
            last_touched: AtomicU64::new(build),
            phase: AtomicU8::new(Phase::Present as u8),
            warned_non_finite: AtomicBool::new(false),
            forever: AtomicBool::new(false),
            warned_ignored_repeat: AtomicBool::new(false),
            warned_forever_layout: AtomicBool::new(false),
            state: Mutex::new(State {
                solver: Solver::new(curve, &start),
                delay: curve.delay,
                target: start.clone(),
                delay_left: 0.0,
                requested: Repeat::ONCE,
                repeat: Repeat::ONCE,
                origin: start.clone(),
                declared: start,
                run: 1,
            }),
        }
    }

    /// Duplicates this track's live state (published value, target, solver,
    /// delay, and cycle progress) into a new independent track.
    pub(crate) fn fork(&self, build: u64) -> Self {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let value = self.value();
        let mut target = Slots::zeroed(self.components);
        self.target_into(&mut target);

        Self {
            value: AtomicSlots::new(&value),
            target: AtomicSlots::new(&target),
            run: AtomicU64::new(self.run.load(Ordering::Acquire)),
            ends: self.ends,
            components: self.components,
            ends_at_declaration: AtomicBool::new(self.ends_at_declaration.load(Ordering::Relaxed)),
            settled: AtomicBool::new(self.settled.load(Ordering::Acquire)),
            dirty: AtomicBool::new(self.dirty.load(Ordering::Acquire)),
            tier: AtomicU8::new(self.tier.load(Ordering::Relaxed)),
            touched: AtomicBool::new(true),
            last_touched: AtomicU64::new(build),
            phase: AtomicU8::new(self.phase.load(Ordering::Relaxed)),
            warned_non_finite: AtomicBool::new(self.warned_non_finite.load(Ordering::Relaxed)),
            forever: AtomicBool::new(self.forever.load(Ordering::Relaxed)),
            warned_ignored_repeat: AtomicBool::new(
                self.warned_ignored_repeat.load(Ordering::Relaxed),
            ),
            warned_forever_layout: AtomicBool::new(
                self.warned_forever_layout.load(Ordering::Relaxed),
            ),
            state: Mutex::new(state.clone()),
        }
    }

    /// Number of scalars this track holds.
    pub(crate) fn components(&self) -> usize {
        self.components
    }

    /// What the track means; see the field.
    pub(crate) fn ends(&self) -> Option<std::any::TypeId> {
        self.ends
    }

    /// Returns the published value of every component.
    pub(crate) fn value(&self) -> Slots {
        let mut out = Slots::zeroed(self.components);
        self.value_into(&mut out);
        out
    }

    /// [`value`](Self::value) into `out`, which holds at least one slot per
    /// component: how a reader takes a value with no allocation.
    pub(crate) fn value_into(&self, out: &mut [f32]) {
        for (slot, atomic) in out.iter_mut().zip(self.value.iter()) {
            *slot = f32::from_bits(atomic.load(Ordering::Acquire));
        }
    }

    /// The run the published value belongs to: see the field. Read it
    /// *before* [`value`](Self::value); the value is then of this run or a
    /// later one.
    pub(crate) fn run(&self) -> u64 {
        self.run.load(Ordering::Acquire)
    }

    /// The target of every component — where the track is headed, or where
    /// it rests once it has arrived — into `out`; see
    /// [`value_into`](Self::value_into).
    pub(crate) fn target_into(&self, out: &mut [f32]) {
        for (slot, atomic) in out.iter_mut().zip(self.target.iter()) {
            *slot = f32::from_bits(atomic.load(Ordering::Relaxed));
        }
    }

    fn publish(&self, value: &[f32]) {
        for (slot, component) in self.value.iter().zip(value.iter()) {
            slot.store(component.to_bits(), Ordering::Release);
        }
    }

    /// Returns `true` once the track has reached its target and stopped.
    pub(crate) fn is_settled(&self) -> bool {
        self.settled.load(Ordering::Relaxed)
    }

    /// Consumes whether an out-of-tick publication changed this track's
    /// published value since the last tick.
    pub(crate) fn take_dirty(&self) -> bool {
        self.dirty.swap(false, Ordering::AcqRel)
    }

    /// Records that something read or wrote this track since the last build
    /// ended, keeping it out of the engine's garbage collector.
    pub(crate) fn touch(&self) {
        self.touched.store(true, Ordering::Relaxed);
    }

    /// Called once per build by the engine: turns a pending touch into a
    /// build stamp.
    pub(crate) fn stamp(&self, build: u64) {
        if self.touched.swap(false, Ordering::Relaxed) {
            self.last_touched.store(build, Ordering::Relaxed);
        }
    }

    pub(crate) fn last_touched(&self) -> u64 {
        self.last_touched.load(Ordering::Relaxed)
    }

    /// The presentation cost of this track, or `None` if no widget has
    /// marked it yet.
    pub(crate) fn tier(&self) -> Option<Tier> {
        Tier::from_mark(self.tier.load(Ordering::Relaxed))
    }

    /// Raises the track's tier to at least `tier`.
    pub(crate) fn mark_tier(&self, tier: Tier) {
        self.tier.fetch_max(tier.mark(), Ordering::Relaxed);
    }

    pub(crate) fn phase(&self) -> Phase {
        Phase::from_u8(self.phase.load(Ordering::Relaxed))
    }

    pub(crate) fn set_phase(&self, phase: Phase) {
        self.phase.store(phase as u8, Ordering::Relaxed);
    }

    /// A non-finite target is a programming error in the caller; it is
    /// reported once per track and then degraded to "hold the current value".
    fn report_non_finite(&self) {
        if !self.warned_non_finite.swap(true, Ordering::Relaxed) {
            log::error!(
                "a non-finite animation target was replaced by the track's current value; \
                 check the arithmetic that produced it"
            );
        }
    }

    /// Starts a cycle from `origin` to `declared` and publishes where it
    /// will rest, for `Anim::target`.
    fn begin_cycle(
        &self,
        state: &mut State,
        requested: Repeat,
        origin: Slots,
        declared: Slots,
    ) -> Slots {
        let (repeat, rest) = cycle(requested, &origin, &declared);

        state.requested = requested;
        state.repeat = repeat;
        state.origin = origin;
        state.declared = declared;
        state.run = 1;

        for (slot, component) in self.target.iter().zip(rest.iter()) {
            slot.store(component.to_bits(), Ordering::Relaxed);
        }
        self.ends_at_declaration
            .store(!repeat.rests_at_start(), Ordering::Relaxed);
        self.forever.store(repeat.is_forever(), Ordering::Relaxed);
        rest
    }

    /// Whether the track cycles for ever; such a track is never settled, and
    /// the collector treats it as if it were.
    pub(crate) fn is_forever(&self) -> bool {
        self.forever.load(Ordering::Relaxed)
    }

    pub(crate) fn warn_ignored_repeat(&self) {
        if !self.warned_ignored_repeat.swap(true, Ordering::Relaxed) {
            log::warn!(
                "a repeating curve was given to `enter` or `retire`; an entrance and an exit \
                 run once, so the repeat is ignored"
            );
        }
    }

    pub(crate) fn warn_forever_layout(&self) {
        if !self.warned_forever_layout.swap(true, Ordering::Relaxed) {
            log::warn!(
                "a track read during layout repeats for ever: the layout is recomputed on every \
                 frame for as long as it is on screen"
            );
        }
    }

    pub(crate) fn ends_at_declaration(&self) -> bool {
        self.ends_at_declaration.load(Ordering::Relaxed)
    }

    /// Applies a new curve toward the original declaration, even when the
    /// previous curve was set to finish back at its origin.
    pub(crate) fn recurve(&self, curve: &Curve) {
        let declared = self
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .declared
            .clone();
        self.retarget(curve, &declared);
    }

    /// Points the track at a new target, keeping its current motion.
    ///
    /// A no-op when the target and curve are unchanged, so this is safe to
    /// call from `view()` on every rebuild. A change of spring tuning retunes
    /// the springs in place; only a change of *family* (spring ↔ ease)
    /// rebuilds the solver from the current value.
    pub(crate) fn retarget(&self, curve: &Curve, target: &[f32]) {
        self.retarget_with(curve, target, |_| {});
    }

    /// As `retarget`, publishing a changed cycle's rest under the solver lock.
    pub(crate) fn retarget_with(
        &self,
        curve: &Curve,
        target: &[f32],
        publish_rest: impl FnOnce(&[f32]),
    ) {
        let components = self.components;

        debug_assert!(
            target.len() == components && target.iter().all(|v| v.is_finite()),
            "animation target must be finite, one per component"
        );

        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let current = self.value();
        let mut target = Slots::from_slice(target);
        if sanitise(&mut target, &current) {
            self.report_non_finite();
        }

        let unchanged = state.solver.kind() == curve.kind
            && state.delay == curve.delay
            && state.requested == curve.repeat
            && same(&state.declared, &target);

        if unchanged {
            return;
        }

        if !state.solver.same_family(&curve.kind) {
            state.solver = Solver::new(curve, &current);
        }

        state.delay = curve.delay;
        state.delay_left = curve.delay.as_secs_f32();

        let rest = self.begin_cycle(&mut state, curve.repeat, current.clone(), target);

        let run_reversed = state.repeat.is_reversed(1);
        let (run_from, run_to) = if run_reversed {
            (state.declared.clone(), state.origin.clone())
        } else {
            (state.origin.clone(), state.declared.clone())
        };
        state.target = run_to.clone();

        // Taken out of `state` first, which keeps the solver borrow below
        // exclusive.
        let goals = state.target.clone();
        let at_goal = same(&state.origin, &state.declared);
        let no_delay = state.delay_left <= 0.0;

        let already_there = match &mut state.solver {
            Solver::Spring { params, springs } => {
                if let CurveKind::Spring(new_params) = curve.kind
                    && *params != new_params
                {
                    *params = new_params;
                    for spring in springs.iter_mut() {
                        spring.retune(new_params);
                    }
                }

                if run_reversed {
                    for (i, spring) in springs.iter_mut().enumerate() {
                        *spring = Spring::new(*params, run_from[i]);
                        spring.set_target(goals[i]);
                    }
                    if !at_goal && no_delay && !same(&run_from, &current) {
                        self.publish(&run_from);
                        self.dirty.store(true, Ordering::Release);
                    }
                } else {
                    for (spring, goal) in springs.iter_mut().zip(goals.iter()) {
                        spring.set_target(*goal);
                    }
                }

                // A spring already at rest on its target has nothing left to
                // solve: changing its preset or delay must not wake it or burn
                // delay frames. A moving spring passing through `goals` still
                // carries velocity, so `is_settled` stays `false` and it keeps
                // its momentum.
                let settled = at_goal && springs.iter().all(Spring::is_settled);
                if settled {
                    for spring in springs.iter_mut() {
                        spring.snap();
                    }
                }
                settled
            }
            Solver::Ease {
                timing,
                duration,
                from,
                elapsed,
                reversed,
            } => {
                if let CurveKind::Ease {
                    timing: new_timing,
                    duration: new_duration,
                } = &curve.kind
                {
                    *timing = new_timing.clone();
                    *duration = *new_duration;
                }

                *from = run_from;
                *elapsed = 0.0;
                *reversed = run_reversed;

                if !at_goal && no_delay {
                    let initial = ease_at(timing, from, &goals, 0.0, *reversed, from);
                    if !same(&initial, &current) {
                        self.publish(&initial);
                        self.dirty.store(true, Ordering::Release);
                    }
                }

                // An ease asked to go where it already is has nothing to
                // interpolate: holding for the full delay and duration would
                // only cost frames.
                at_goal
            }
        };

        if already_there {
            state.delay_left = 0.0;
        }

        publish_rest(&rest);
        // `Release` pairs with the `Acquire` fast path in `tick`, so a tick
        // that sees "moving" also sees the solver state written above.
        self.settled.store(already_there, Ordering::Release);
    }

    /// The velocity of each component, in units per second: a spring's own;
    /// `0` for an ease (it restarts on retarget and carries none) and while
    /// a delay holds the value.
    pub(crate) fn velocity(&self) -> Slots {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut out = Slots::zeroed(self.components);
        if state.delay_left > 0.0 || self.is_settled() {
            return out;
        }
        if let Solver::Spring { springs, .. } = &state.solver {
            for (slot, spring) in out.iter_mut().zip(springs.iter()) {
                *slot = spring.velocity();
            }
        }
        out
    }

    /// Puts the track at `position` moving at `velocity` (a spring's; an
    /// ease restarts from `position`), headed for `target` under `curve`:
    /// how a structured value rebases a leaf (R4.10).
    pub(crate) fn reseat(&self, curve: &Curve, position: &[f32], velocity: &[f32], target: &[f32]) {
        debug_assert!(position.len() == self.components && target.len() == self.components);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let before = self.value();
        let start = Slots::from_slice(position);
        let goal = Slots::from_slice(target);
        state.solver = Solver::new(curve, &start);
        state.delay = curve.delay;
        state.delay_left = 0.0;
        state.target = goal.clone();
        self.begin_cycle(&mut state, Repeat::ONCE, start.clone(), goal.clone());
        let mut moving = !same(&start, &goal);
        if let Solver::Spring { params, springs } = &mut state.solver {
            for (i, spring) in springs.iter_mut().enumerate() {
                *spring = Spring::new(*params, start[i]).with_velocity(velocity[i]);
                spring.set_target(goal[i]);
                moving |= velocity[i] != 0.0;
            }
        }
        self.publish(&start);
        if !same(&before, &start) {
            self.dirty.store(true, Ordering::Release);
        }
        self.settled.store(!moving, Ordering::Release);
    }

    /// Moves the track and everything it is headed for by `delta`, its
    /// motion unchanged (see `Spring::shift`): a renormalised hue. Each
    /// sum is formed in `f64` and saturated at `±f32::MAX`: a far start or
    /// target the shift takes past `f32` stops at its edge, finite, until
    /// the retarget that follows a renormalisation.
    pub(crate) fn shift(&self, delta: &[f32]) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let add = |slots: &mut Slots| {
            for (slot, d) in slots.iter_mut().zip(delta) {
                *slot = saturating_add(*slot, *d);
            }
        };
        add(&mut state.target);
        add(&mut state.origin);
        add(&mut state.declared);
        match &mut state.solver {
            Solver::Spring { springs, .. } => {
                for (spring, d) in springs.iter_mut().zip(delta) {
                    spring.shift(*d);
                }
            }
            Solver::Ease { from, .. } => add(from),
        }
        let before = self.value();
        let mut value = before.clone();
        add(&mut value);
        let mut target = Slots::zeroed(self.components);
        self.target_into(&mut target);
        add(&mut target);
        for (slot, component) in self.target.iter().zip(target.iter()) {
            slot.store(component.to_bits(), Ordering::Relaxed);
        }
        self.publish(&value);
        if !same(&before, &value) {
            self.dirty.store(true, Ordering::Release);
        }
    }

    /// Restarts the track from an explicit pose.
    ///
    /// Unlike [`retarget`], this discards current motion, it is how an enter
    /// animation or a one-shot sequence is seeded.
    ///
    /// [`retarget`]: Self::retarget
    pub(crate) fn restart(&self, curve: &Curve, from: &[f32], target: &[f32]) {
        self.restart_with(curve, from, target, |_, _, _| {});
    }

    /// [`restart`](Self::restart), calling `before` first with the value
    /// the old run reached, the number of the new run and where the new
    /// run will come to rest (its [`target`](Self::target), which an
    /// alternating repeat brings back to `from`), under the lock that keeps
    /// the tick out.
    ///
    /// This is how a transition publishes its new ends: `before` stores
    /// them tagged with the new run, the old run cannot advance past the
    /// value they start from, and the run number is stored only after the
    /// new run's first value. A reader that loads the run, then the value,
    /// then the ends therefore sees ends at least as new as the value, and
    /// knows when they are newer.
    pub(crate) fn restart_with(
        &self,
        curve: &Curve,
        from: &[f32],
        target: &[f32],
        before: impl FnOnce(&[f32], u64, &[f32]),
    ) {
        debug_assert!(
            from.len() == self.components
                && target.len() == self.components
                && from.iter().chain(target).all(|v| v.is_finite()),
            "animation values must be finite, one per component"
        );

        let mut start = Slots::from_slice(from);
        let replaced = sanitise(&mut start, &self.value());
        let mut goal = Slots::from_slice(target);
        let replaced = sanitise(&mut goal, &start) || replaced;
        if replaced {
            self.report_non_finite();
        }

        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let previous = self.value();

        // Only the lock holder stores the run, so this cannot race.
        let run = self.run.load(Ordering::Relaxed) + 1;
        let (_, rest) = cycle(curve.repeat, &start, &goal);
        before(&previous, run, &rest);

        state.delay = curve.delay;
        state.delay_left = curve.delay.as_secs_f32();

        // Mirrored for `Anim::target`, as `retarget` does; without it an
        // entrance reports its starting pose as its target.
        self.begin_cycle(&mut state, curve.repeat, start.clone(), goal);

        let run_reversed = state.repeat.is_reversed(1);
        let (run_from, run_to) = if run_reversed {
            (state.declared.clone(), state.origin.clone())
        } else {
            (state.origin.clone(), state.declared.clone())
        };
        state.target = run_to.clone();
        state.solver = Solver::new(curve, &run_from);

        let no_delay = state.delay_left <= 0.0;
        let initial = match &mut state.solver {
            Solver::Spring { springs, .. } => {
                for (spring, goal) in springs.iter_mut().zip(run_to.iter()) {
                    spring.set_target(*goal);
                }
                run_from
            }
            Solver::Ease {
                timing, reversed, ..
            } => {
                *reversed = run_reversed;
                if no_delay && !same(&run_from, &run_to) {
                    ease_at(timing, &run_from, &run_to, 0.0, *reversed, &run_from)
                } else {
                    run_from
                }
            }
        };

        self.publish(&initial);
        // For an ended/progress track (`Motion::transition`, `Motion::transform_with`),
        // `before` just re-anchored the new ends to the previous displayed pose at
        // `start = [0.0]`, so the displayed value jumped out-of-tick iff `initial`
        // moved away from `start` (e.g. zero-delay `STEP_START` or a reversed curve).
        // Plain tracks (`Motion::play`, `Motion::enter`) compare against `previous`.
        let baseline = if self.ends.is_some() {
            &start
        } else {
            &previous
        };
        if !same(baseline, &initial) {
            self.dirty.store(true, Ordering::Release);
        }
        self.run.store(run, Ordering::Release);
        self.settled.store(false, Ordering::Release);
    }

    /// Advances the track by `dt` seconds.
    pub(crate) fn tick(&self, dt: f32) -> Step {
        // `Acquire` pairs with the `Release` stores of `settled`, so a track
        // seen as moving here is seen with the retarget that started it.
        if self.settled.load(Ordering::Acquire) {
            return Step {
                animating: false,
                changed: self.take_dirty(),
                settled: false,
            };
        }

        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let dirty = self.take_dirty();

        // Burn the lead-in delay first; a delayed curve holds its pose rather
        // than easing toward the target early.
        if state.delay_left > 0.0 {
            state.delay_left -= dt;

            if state.delay_left > 0.0 {
                return Step {
                    animating: true,
                    changed: dirty,
                    settled: false,
                };
            }

            // Spend only the remainder of this frame on the curve itself.
            let overshoot = -state.delay_left;
            state.delay_left = 0.0;

            let mut step = self.advance(&mut state, overshoot);
            step.changed |= dirty;
            return step;
        }

        let mut step = self.advance(&mut state, dt);
        step.changed |= dirty;
        step
    }

    fn advance(&self, state: &mut State, dt: f32) -> Step {
        let before = self.value();
        let mut dt = dt;
        let mut hops = 0;

        let settled = loop {
            let (mut next, finished, leftover) = solve(state, dt, &self.value());

            if !finished {
                self.publish(&next);
                break false;
            }

            // The run is over: land exactly on its end.
            next.copy_from_slice(&state.target);
            self.publish(&next);

            if !state.repeat.has_run_after(state.run) {
                break true;
            }

            start_next_run(state);

            // What the frame has left pays the gap first, then the next run.
            let gap = state.repeat.pause().as_secs_f32();
            let mut leftover = skip_whole_cycles(state, leftover);
            if leftover < gap {
                state.delay_left = gap - leftover;
                break false;
            }
            leftover -= gap;

            hops += 1;
            if leftover <= 0.0 || hops >= MAX_RUNS_PER_TICK {
                break false;
            }
            dt = leftover;
        };

        self.settled.store(settled, Ordering::Release);

        // An entrance is over the moment its track comes to rest; doing it
        // here (once) rather than in the engine's loop (every frame).
        if settled && self.phase() == Phase::Entering {
            self.set_phase(Phase::Present);
        }

        let changed = !same(&before, &self.value());

        Step {
            animating: !settled,
            changed,
            settled,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{Curve, Easing, Repeat, Track, sanitise};

    /// Every easing `iced` has, and custom ones that overshoot far and
    /// return nothing finite.
    fn easings() -> Vec<Easing> {
        fn far(p: f32) -> f32 {
            p + 3.0 * (std::f32::consts::PI * p).sin()
        }
        fn below(p: f32) -> f32 {
            p - 3.0 * (std::f32::consts::PI * p).sin()
        }
        fn nan(p: f32) -> f32 {
            if p < 1.0 { f32::NAN } else { 1.0 }
        }
        fn infinite(p: f32) -> f32 {
            if p < 1.0 { f32::INFINITY } else { 1.0 }
        }
        vec![
            Easing::Linear,
            Easing::EaseIn,
            Easing::EaseOut,
            Easing::EaseInOut,
            Easing::EaseInQuad,
            Easing::EaseOutQuad,
            Easing::EaseInOutQuad,
            Easing::EaseInCubic,
            Easing::EaseOutCubic,
            Easing::EaseInOutCubic,
            Easing::EaseInQuart,
            Easing::EaseOutQuart,
            Easing::EaseInOutQuart,
            Easing::EaseInQuint,
            Easing::EaseOutQuint,
            Easing::EaseInOutQuint,
            Easing::EaseInExpo,
            Easing::EaseOutExpo,
            Easing::EaseInOutExpo,
            Easing::EaseInCirc,
            Easing::EaseOutCirc,
            Easing::EaseInOutCirc,
            Easing::EaseInBack,
            Easing::EaseOutBack,
            Easing::EaseInOutBack,
            Easing::EaseInElastic,
            Easing::EaseOutElastic,
            Easing::EaseInOutElastic,
            Easing::EaseInBounce,
            Easing::EaseOutBounce,
            Easing::EaseInOutBounce,
            Easing::Custom(far),
            Easing::Custom(below),
            Easing::Custom(nan),
            Easing::Custom(infinite),
        ]
    }

    /// Review finding (P2, round 6): an ease from `−f32::MAX` to
    /// `f32::MAX` formed `from + (goal − from)·eased` in `f32`, and
    /// `goal − from` is past `f32`: infinite values from the first frame.
    /// Blended in `f64` and saturated at `±f32::MAX`, every easing (an
    /// overshooting one too, and repeats either way) publishes finite
    /// values and ends exactly on its ends; an easing that returns
    /// nothing finite holds the value shown.
    #[test]
    fn eases_across_f32_publish_finite_values() {
        let repeats = [
            Repeat::ONCE,
            Repeat::times(3),
            Repeat::times(4).alternate(),
            Repeat::times(3).alternate().gap(Duration::from_millis(30)),
        ];
        for easing in easings() {
            for repeat in repeats {
                for (from, to) in [
                    (-f32::MAX, f32::MAX),
                    (f32::MAX, -f32::MAX),
                    (0.0, f32::MAX),
                ] {
                    let curve = Curve::ease(easing, Duration::from_millis(100)).repeat(repeat);
                    let track = Track::new(&curve, &[from], None, 0);
                    track.retarget(&curve, &[to]);
                    let mut frames = 0;
                    while !track.is_settled() {
                        let _ = track.tick(0.016);
                        let value = track.value()[0];
                        assert!(
                            value.is_finite(),
                            "{easing:?} {repeat:?} {from} → {to}: frame {frames}: {value}"
                        );
                        frames += 1;
                        assert!(frames < 1000, "{easing:?} {repeat:?}: never settles");
                    }
                    let rest = if repeat.rests_at_start() { from } else { to };
                    assert_eq!(
                        track.value()[0],
                        rest,
                        "{easing:?} {repeat:?} {from} → {to}"
                    );
                }
            }
        }
    }

    /// A blend that lands inside `f32` is exact to rounding, an overshoot
    /// past `f32::MAX` saturates there, and one that returns nothing
    /// finite holds the last value shown.
    #[test]
    fn an_ease_past_f32_saturates() {
        fn twice(p: f32) -> f32 {
            if p < 1.0 { 2.0 * p } else { 1.0 }
        }
        let curve = Curve::ease(Easing::Linear, Duration::from_millis(100));
        let track = Track::new(&curve, &[-f32::MAX], None, 0);
        track.retarget(&curve, &[f32::MAX]);
        let _ = track.tick(0.025);
        // A quarter of the way across: −f32::MAX + ¼·2·f32::MAX.
        let want = -0.5 * f32::MAX;
        assert!((track.value()[0] - want).abs() <= 1e-6 * want.abs());

        let curve = Curve::ease(Easing::Custom(twice), Duration::from_millis(100));
        let track = Track::new(&curve, &[-f32::MAX], None, 0);
        track.retarget(&curve, &[f32::MAX]);
        let _ = track.tick(0.08);
        assert_eq!(track.value()[0], f32::MAX);
    }

    /// A shift (a renormalised hue) that takes a far target, start or
    /// value past `f32` saturates it at `±f32::MAX`, the value shown moved
    /// by exactly the shift; a retarget then runs from that value.
    #[test]
    fn a_shift_past_f32_stays_finite() {
        let spring = Curve::spring(crate::spring::SpringParams::new(
            0.3,
            Duration::from_millis(200),
        ));
        let ease = Curve::ease(Easing::Linear, Duration::from_millis(200));
        for curve in [spring, ease] {
            let track = Track::new(&curve, &[-f32::MAX], None, 0);
            track.retarget(&curve, &[f32::MAX]);
            let _ = track.tick(0.016);
            let before = track.value()[0];
            assert!(before < -0.5 * f32::MAX, "{curve:?}: {before}");
            let delta = 0.5 * f32::MAX;
            track.shift(&[delta]);
            let mut target = [0.0];
            track.target_into(&mut target);
            assert!(target[0].is_finite(), "{curve:?}: target {}", target[0]);
            let shifted = track.value()[0];
            assert_eq!(shifted, before + delta, "{curve:?}");
            track.retarget(&curve, &[0.0]);
            let mut frames = 0;
            while !track.is_settled() {
                let _ = track.tick(0.016);
                let value = track.value()[0];
                assert!(value.is_finite(), "{curve:?}: frame {frames}: {value}");
                assert!(track.velocity()[0].is_finite(), "{curve:?}: frame {frames}");
                frames += 1;
                assert!(frames < 1000, "{curve:?}: never settles");
            }
            assert_eq!(track.value()[0], 0.0, "{curve:?}");
        }
    }

    /// Linear, except `NaN` on `[0.3, 0.6)` of the run.
    fn nan_window(p: f32) -> f32 {
        if (0.3..0.6).contains(&p) { f32::NAN } else { p }
    }

    /// `NaN` until the run's end, then 1.
    fn nan_until_the_end(p: f32) -> f32 {
        if p < 1.0 { f32::NAN } else { 1.0 }
    }

    /// `NaN` everywhere, the end included.
    fn always_nan(_: f32) -> f32 {
        f32::NAN
    }

    /// Round 7, decision 1: an easing that returns `NaN` holds the value
    /// currently shown — at the run's start (the value it starts from), in
    /// its middle (the last value published), on every component — and the
    /// run still ends exactly on its target, at its end. Forward and
    /// reversed (an alternating repeat's way back), and from a retarget
    /// mid-flight.
    #[test]
    fn an_easing_returning_nan_holds_the_value_shown() {
        // Progress in exact eighths.
        let duration = Duration::from_secs(1);
        let dt = 0.125;

        // In the middle: linear to 0.25, the value shown there held over
        // [0.3, 0.6) (0.375 and 0.5), linear again from 0.625.
        let curve = Curve::ease(Easing::Custom(nan_window), duration);
        let track = Track::new(&curve, &[0.0, 10.0], None, 0);
        track.retarget(&curve, &[100.0, -10.0]);
        let mut shown = track.value();
        for frame in 1..=8 {
            let _ = track.tick(dt);
            let p = frame as f32 / 8.0;
            let value = track.value();
            if (0.3..0.6).contains(&p) {
                assert_eq!(value, shown, "frame {frame} (progress {p}): held");
            } else if p < 1.0 {
                assert!(
                    (value[0] - 100.0 * p).abs() < 1e-3
                        && (value[1] - (10.0 - 20.0 * p)).abs() < 1e-3,
                    "frame {frame} (progress {p}): {value:?}"
                );
            }
            shown = value;
        }
        assert!(track.is_settled());
        assert_eq!(&track.value()[..], &[100.0, -10.0]);

        // From the start: the value the run starts from, held until the
        // end, where it lands on the target.
        for easing in [nan_until_the_end, always_nan] {
            let curve = Curve::ease(Easing::Custom(easing), duration);
            let track = Track::new(&curve, &[3.0], None, 0);
            track.retarget(&curve, &[7.0]);
            for frame in 1..8 {
                let _ = track.tick(dt);
                assert_eq!(track.value()[0], 3.0, "frame {frame}");
                assert!(!track.is_settled(), "frame {frame}");
            }
            let _ = track.tick(dt);
            assert!(track.is_settled());
            assert_eq!(track.value()[0], 7.0);
        }

        // A retarget mid-flight: the new run starts from the value shown,
        // and holds it.
        let linear = Curve::ease(Easing::Linear, duration);
        let track = Track::new(&linear, &[0.0], None, 0);
        track.retarget(&linear, &[100.0]);
        let _ = track.tick(0.375);
        let midway = track.value()[0];
        assert_eq!(midway, 37.5);
        let nan = Curve::ease(Easing::Custom(nan_until_the_end), duration);
        track.retarget(&nan, &[-100.0]);
        for frame in 1..8 {
            let _ = track.tick(dt);
            assert_eq!(track.value()[0], midway, "frame {frame}");
        }
        let _ = track.tick(dt);
        assert_eq!(track.value()[0], -100.0);

        // Reversed: an alternating repeat's way back holds too.
        let curve =
            Curve::ease(Easing::Custom(nan_window), duration).repeat(Repeat::times(2).alternate());
        let track = Track::new(&curve, &[0.0], None, 0);
        track.retarget(&curve, &[100.0]);
        for _ in 0..8 {
            let _ = track.tick(dt);
        }
        assert_eq!(track.value()[0], 100.0, "the first run's end");
        let mut shown = track.value()[0];
        for frame in 1..=8 {
            let _ = track.tick(dt);
            // Reversed time: the easing is read at 1 − progress.
            let back = 1.0 - frame as f32 / 8.0;
            let value = track.value()[0];
            if frame < 8 && (0.3..0.6).contains(&back) {
                assert_eq!(value, shown, "back, frame {frame}: held");
            } else if frame < 8 {
                assert!(
                    (value - 100.0 * back).abs() < 1e-3,
                    "back, frame {frame}: {value}"
                );
            }
            shown = value;
        }
        assert!(track.is_settled());
        assert_eq!(track.value()[0], 0.0);
    }

    #[test]
    fn non_finite_components_fall_back_to_the_current_value() {
        let current = [1.0, 2.0, 3.0, 4.0];
        let mut target = [f32::NAN, 5.0, f32::INFINITY, f32::NEG_INFINITY];

        assert!(sanitise(&mut target, &current));
        assert_eq!(target, [1.0, 5.0, 3.0, 4.0]);

        let mut clean = [0.5; 4];
        assert!(!sanitise(&mut clean, &current));
        assert_eq!(clean, [0.5; 4]);
    }

    #[test]
    fn settling_tick_reports_changed_without_animating() {
        let curve = Curve::ease(Easing::Linear, Duration::from_millis(50));
        let track = Track::new(&curve, &[0.0], None, 0);
        track.retarget(&curve, &[100.0]);

        let mid = track.tick(0.025);
        assert!(mid.animating);
        assert!(mid.changed);
        assert!(!mid.settled);

        let final_step = track.tick(0.025);
        assert!(!final_step.animating, "track settled on this tick");
        assert!(final_step.changed, "final value was published on this tick");
        assert!(final_step.settled, "track transitioned to settled");
        assert_eq!(track.value()[0], 100.0);

        let idle = track.tick(0.016);
        assert!(!idle.animating);
        assert!(!idle.changed);
        assert!(!idle.settled);
    }

    #[test]
    fn steps_reversal_in_track_uses_css_before_flag() {
        use crate::timing::{StepPosition, TimingFunction};

        // `steps(2, jump-end)` over 1s, alternating twice between 0 and 100.
        // Forward run: [0, 0.5) -> 0, [0.5, 1.0) -> 50, at 1.0 -> 100.
        // Reversed run (directed progress `1 - p`, `before = true`):
        //   p = 0.25 -> directed 0.75 -> 50
        //   p = 0.50 -> directed 0.50 with before=true -> 0 (not 50!)
        //   p = 0.75 -> directed 0.25 -> 0
        //   p = 1.00 -> settles at 0
        let curve = Curve::timing(
            TimingFunction::Steps {
                count: 2,
                position: StepPosition::JumpEnd,
            },
            Duration::from_secs(1),
        )
        .repeat(Repeat::times(2).alternate());
        let track = Track::new(&curve, &[0.0], None, 0);
        track.retarget(&curve, &[100.0]);

        let _ = track.tick(0.25);
        assert_eq!(track.value()[0], 0.0, "forward p=0.25");
        let _ = track.tick(0.25);
        assert_eq!(track.value()[0], 50.0, "forward p=0.50");
        let _ = track.tick(0.25);
        assert_eq!(track.value()[0], 50.0, "forward p=0.75");
        let _ = track.tick(0.25);
        assert_eq!(track.value()[0], 100.0, "forward p=1.00 (end of run 1)");

        let _ = track.tick(0.25);
        assert_eq!(track.value()[0], 50.0, "reversed p=0.25 (directed 0.75)");
        let _ = track.tick(0.25);
        assert_eq!(
            track.value()[0],
            0.0,
            "reversed p=0.50 (directed 0.50, before=true steps down to 0)"
        );
        let _ = track.tick(0.25);
        assert_eq!(track.value()[0], 0.0, "reversed p=0.75 (directed 0.25)");
        let _ = track.tick(0.25);
        assert!(track.is_settled());
        assert_eq!(track.value()[0], 0.0);
    }
}
