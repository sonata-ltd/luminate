//! A single animation track: one property, one curve, any number of
//! components (inline up to four).
//!
//! # Time
//!
//! A track's value is a pure function of its *local time*: the engine time
//! since its run began, held while it is paused. An ease is evaluated
//! there directly (CSS's iteration, direction and fill rules); a spring is
//! evaluated in closed form from the state it had when its run began. A run
//! begins at the engine time of the declaration that started it, so the
//! first frame after a retarget is charged from the retarget, whether the
//! engine was idle or busy.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use crate::key::TrackKey;
use crate::repeat::Repeat;
use crate::slots::{AtomicSlots, Slots};
use crate::spring::{Spring, SpringParams, saturate};
use crate::timing::TimingFunction;

/// Engine time, in nanoseconds.
pub(crate) type Nanos = u64;

/// `nanos` in seconds.
pub(crate) fn seconds(nanos: Nanos) -> f64 {
    nanos as f64 * 1e-9
}

/// How a track gets from its current value to its target.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum CurveKind {
    /// Physical spring. Carries velocity, so retargeting mid-flight continues
    /// the motion instead of restarting it. The default.
    Spring(SpringParams),
    /// Fixed-duration easing curve. Restarts from the current value on
    /// retarget, as a CSS transition does (shortened when it reverses one
    /// still running, see [`Motion::to`](crate::Motion::to)).
    ///
    /// The value is `from + (to − from)·e`, `e` the timing function's value
    /// at the run's progress, formed in `f64` and saturated at `±f32::MAX`
    /// (so an easing that overshoots, even to an infinity, stops at `f32`'s
    /// edge). Where the timing function returns `NaN` (or the blend is
    /// otherwise not a number, as `0·∞` is for equal ends), the track
    /// **holds the value currently shown** until the timing function is a
    /// number again; a run still ends exactly on its target at its end.
    /// A zero duration lands at once: see [`Curve::INSTANT`].
    Ease {
        /// The timing function.
        timing: TimingFunction,
        /// How long one run takes.
        duration: Duration,
    },
}

/// A signed delay before a curve starts moving (CSS `transition-delay`,
/// `animation-delay`).
///
/// A positive delay holds the value for that long. A negative one starts
/// the curve part-way through, as if it had started that long ago: CSS's
/// `animation-delay: -0.5s`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Delay {
    seconds: f64,
}

impl PartialEq for Delay {
    fn eq(&self, other: &Self) -> bool {
        self.seconds.to_bits() == other.seconds.to_bits()
    }
}

impl Delay {
    /// No delay.
    pub const ZERO: Self = Self { seconds: 0.0 };

    /// Holds for `delay`, then starts.
    #[must_use]
    pub const fn after(delay: Duration) -> Self {
        Self {
            seconds: delay.as_secs_f64(),
        }
    }

    /// Starts `advance` into the curve, as if it had started that long ago.
    #[must_use]
    pub const fn before(advance: Duration) -> Self {
        Self {
            seconds: -advance.as_secs_f64(),
        }
    }

    /// A delay of `seconds`, negative for a curve started part-way in. A
    /// non-finite value is treated as zero.
    #[must_use]
    pub const fn from_secs_f64(seconds: f64) -> Self {
        Self {
            seconds: if seconds.is_finite() { seconds } else { 0.0 },
        }
    }

    /// The delay in seconds, negative for a curve started part-way in.
    #[must_use]
    pub const fn as_secs_f64(self) -> f64 {
        self.seconds
    }

    /// The hold before the curve moves, or zero for a negative delay.
    #[must_use]
    pub const fn hold(self) -> Duration {
        if self.seconds > 0.0 {
            Duration::from_nanos((self.seconds * 1e9) as u64)
        } else {
            Duration::ZERO
        }
    }
}

impl From<Duration> for Delay {
    fn from(delay: Duration) -> Self {
        Self::after(delay)
    }
}

/// What a one-shot shows outside the time it runs (CSS
/// `animation-fill-mode`). A closed CSS keyword set.
///
/// *Before* is the delay; *after* is once its last run ended. Where a fill
/// does not cover them, the value is the one the key showed before the
/// one-shot started (CSS's underlying value). Only
/// [`Motion::play`](crate::Motion::play) uses it: a transition
/// ([`Motion::to`](crate::Motion::to)) always fills both ways, as CSS
/// transitions do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Fill {
    /// Neither: the underlying value before and after (`none`).
    None,
    /// Holds the end after the last run (`forwards`).
    Forwards,
    /// Shows the start during the delay (`backwards`).
    Backwards,
    /// Both (`both`). The default, unlike CSS's `none`, because a one-shot
    /// here usually means to stay where it went.
    #[default]
    Both,
}

impl Fill {
    pub(crate) const fn backwards(self) -> bool {
        matches!(self, Self::Backwards | Self::Both)
    }

    pub(crate) const fn forwards(self) -> bool {
        matches!(self, Self::Forwards | Self::Both)
    }
}

/// A curve plus an optional delay, repeat and fill.
///
/// Curves are meant to be declared once as constants and shared, see
/// [`crate::curves`].
#[derive(Debug, Clone, PartialEq)]
pub struct Curve {
    kind: CurveKind,
    delay: Delay,
    repeat: Repeat,
    fill: Fill,
}

impl Curve {
    /// A zero-duration ease: a declaration under it lands at once, with no
    /// frame in between (CSS `transition: none`), and stops any motion.
    /// [`Motion::set`](crate::Motion::set) declares with it.
    pub const INSTANT: Self = Self::ease(TimingFunction::Linear, Duration::ZERO);

    /// A spring curve with no delay.
    #[must_use]
    pub const fn spring(params: SpringParams) -> Self {
        Self {
            kind: CurveKind::Spring(params),
            delay: Delay::ZERO,
            repeat: Repeat::ONCE,
            fill: Fill::Both,
        }
    }

    /// An eased curve of the given duration under a CSS [`TimingFunction`]
    /// (`TimingFunction::EASE_OUT`, `cubic-bezier(..)`, `steps(..)`,
    /// `linear(..)`), with no delay.
    ///
    /// A timing function may overshoot `[0, 1]` (the value blends past its
    /// ends, and stops at `±f32::MAX`), and one that yields `NaN` at some
    /// progress (a `cubic-bezier` with a non-finite control point) holds the
    /// value currently shown there rather than publishing a `NaN` (see
    /// [`CurveKind::Ease`]). Every run ends exactly on its target, whatever
    /// the function yields at its end.
    #[must_use]
    pub const fn ease(timing: TimingFunction, duration: Duration) -> Self {
        Self {
            kind: CurveKind::Ease { timing, duration },
            delay: Delay::ZERO,
            repeat: Repeat::ONCE,
            fill: Fill::Both,
        }
    }

    /// Sets (replaces) the delay of this curve: a [`Duration`] holds, a
    /// [`Delay`] may also be negative.
    ///
    /// A delay applies when the track is retargeted: the value holds its
    /// current pose for the delay, then moves. This is what staggers a
    /// sequence. A retarget while a delayed spring is still moving holds it
    /// where it is for the delay and then continues with the velocity it
    /// had. Calling `delayed` twice keeps only the last delay.
    #[must_use]
    pub fn delayed(self, delay: impl Into<Delay>) -> Self {
        self.with_delay(delay.into())
    }

    /// [`delayed`](Self::delayed), in a `const` context.
    #[must_use]
    pub const fn with_delay(mut self, delay: Delay) -> Self {
        self.delay = delay;
        self
    }

    /// The interpolation this curve runs.
    #[must_use]
    pub const fn kind(&self) -> &CurveKind {
        &self.kind
    }

    /// How long the curve waits before it starts moving; negative when it
    /// starts part-way in.
    #[must_use]
    pub const fn delay(&self) -> Delay {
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

    /// What a one-shot under this curve shows outside the time it runs;
    /// see [`Fill`].
    #[must_use]
    pub const fn fill(mut self, fill: Fill) -> Self {
        self.fill = fill;
        self
    }

    /// The curve's [`Fill`]: [`Fill::Both`] unless [`fill`](Self::fill)
    /// said otherwise.
    #[must_use]
    pub const fn fill_mode(&self) -> Fill {
        self.fill
    }

    /// The same curve, run once.
    pub(crate) const fn once(mut self) -> Self {
        self.repeat = Repeat::ONCE;
        self
    }

    /// The curve a reversed transition runs (CSS Transitions §3): its
    /// duration, and a negative delay, scaled by `factor`.
    pub(crate) fn shortened(mut self, factor: f64) -> Self {
        if let CurveKind::Ease { duration, .. } = &mut self.kind {
            *duration = duration.mul_f64(factor);
        }
        if self.delay.seconds < 0.0 {
            self.delay.seconds *= factor;
        }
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
pub(crate) const UNMARKED: u8 = 0;

impl Tier {
    /// The byte stored for a marked tier; one above the discriminant so that
    /// `0` can mean unmarked.
    pub(crate) const fn mark(self) -> u8 {
        self as u8 + 1
    }

    /// Decodes a stored byte; `None` for [`UNMARKED`].
    pub(crate) fn from_mark(raw: u8) -> Option<Self> {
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

/// The tracks the engine advances on its next frame: every track that
/// moves, or published a value no frame has reported yet. A track adds
/// itself when it starts moving; the engine drops it once it rests.
#[derive(Debug, Default)]
pub(crate) struct Active {
    keys: Mutex<HashSet<TrackKey>>,
}

impl Active {
    fn insert(&self, key: TrackKey) {
        let _ = self
            .keys
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key);
    }

    /// Takes the set, leaving it empty.
    pub(crate) fn take(&self) -> HashSet<TrackKey> {
        std::mem::take(&mut *self.keys.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Puts back what is still active, along with anything added meanwhile.
    pub(crate) fn restore(&self, keys: impl IntoIterator<Item = TrackKey>) {
        self.keys
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(keys);
    }

    /// Keeps only keys matching `keep`.
    pub(crate) fn retain(&self, keep: impl FnMut(&TrackKey) -> bool) {
        self.keys
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(keep);
    }
}

/// What every track of one engine shares: the build counter (the garbage
/// collector's clock) and the set of active tracks.
#[derive(Debug, Clone)]
pub(crate) struct Context {
    pub(crate) build: Arc<AtomicU64>,
    pub(crate) active: Arc<Active>,
}

impl Context {
    /// A context of its own, for a track outside any engine (tests).
    #[cfg(test)]
    pub(crate) fn detached() -> Self {
        Self {
            build: Arc::new(AtomicU64::new(0)),
            active: Arc::new(Active::default()),
        }
    }
}

/// Where a local time falls (Web Animations' phases).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Where {
    /// During the delay.
    Before,
    /// Run `iteration` (from 0), `progress` of the way through.
    Active { iteration: u64, progress: f64 },
    /// Done: the last run ended.
    After,
}

/// A track's run: everything its value at a local time follows from.
#[derive(Clone)]
struct State {
    /// The curve as declared: what a retarget compares.
    requested: Curve,
    /// The curve in force: the declared one, with a repeat dropped where it
    /// cannot apply and a reversal's shortening applied.
    kind: CurveKind,
    delay: f64,
    repeat: Repeat,
    fill: Fill,
    /// Hold `base` through `Where::Before` without marking the sample
    /// `outside` (transitions hold their start pose through any delay, even
    /// under reversed curves).
    hold_before: bool,
    /// Whether the current run is a one-shot (`restart` / `restart_with`),
    /// honouring `curve.fill` and `hold_before = false`.
    one_shot: bool,
    /// The cycle's ends: where the first forward run starts and ends.
    origin: Slots,
    declared: Slots,
    /// The value outside the run where the fill does not cover it.
    base: Slots,
    /// The engine time, in seconds, at local time 0.
    begin: f64,
    /// The local time a pause holds.
    paused: Option<f64>,
    /// A spring run's state when its delay ended.
    springs: Box<[Spring]>,
    /// CSS's reversing-adjusted start value and shortening factor.
    reversing_start: Slots,
    shortening: f64,
    /// What the last evaluation saw, for events.
    seen: Seen,
    /// The local time of the value last published.
    shown_at: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Seen {
    started: bool,
    iteration: u64,
}

/// A track's value at one local time.
struct Sample {
    value: Slots,
    at: Where,
    /// Run over: the value is its rest.
    finished: bool,
    /// The value is the base: outside the run, where the fill does not reach.
    outside: bool,
    /// CSS `before` flag for this sample (for step timing functions and
    /// duplicate keyframe offsets).
    before: bool,
    /// Iteration index (0-based) for this sample.
    iteration: u64,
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
/// Every interpolation of the animation paths blends through it.
pub(crate) fn lerp(from: f32, to: f32, t: f32) -> f32 {
    let from = f64::from(from);
    saturate(from + (f64::from(to) - from) * f64::from(t))
}

/// `a + b` in `f64`, saturated at `±f32::MAX`.
fn saturating_add(a: f32, b: f32) -> f32 {
    saturate(f64::from(a) + f64::from(b))
}

impl State {
    fn new(curve: &Curve, start: &Slots) -> Self {
        let mut state = Self {
            requested: curve.clone(),
            kind: curve.kind.clone(),
            delay: 0.0,
            repeat: Repeat::ONCE,
            fill: Fill::Both,
            hold_before: false,
            one_shot: false,
            origin: start.clone(),
            declared: start.clone(),
            base: start.clone(),
            begin: 0.0,
            paused: None,
            springs: Box::new([]),
            reversing_start: start.clone(),
            shortening: 1.0,
            seen: Seen::default(),
            shown_at: 0.0,
        };
        state.springs = state.springs_at(start, None);
        state
    }

    /// Springs at `position` (zero velocity unless `velocity`), headed for
    /// the declared value, under the curve in force.
    fn springs_at(&self, position: &[f32], velocity: Option<&[f32]>) -> Box<[Spring]> {
        let CurveKind::Spring(params) = self.kind else {
            return Box::new([]);
        };
        position
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let mut spring = Spring::new(params, p);
                if let Some(velocity) = velocity {
                    spring = spring.with_velocity(velocity[i]);
                }
                spring.set_target(self.declared[i]);
                spring
            })
            .collect()
    }

    fn local(&self, now: f64) -> f64 {
        self.paused.unwrap_or(now - self.begin)
    }

    fn duration(&self) -> f64 {
        match &self.kind {
            CurveKind::Ease { duration, .. } => duration.as_secs_f64() * self.shortening,
            CurveKind::Spring(_) => 0.0,
        }
    }

    /// Total active duration in seconds (for eases, including any gaps between
    /// iterations; `INFINITY` for springs and endless repeats).
    fn active_duration(&self) -> f64 {
        match &self.kind {
            CurveKind::Spring(_) => f64::INFINITY,
            CurveKind::Ease { .. } => {
                let count = f64::from(self.repeat.count());
                let duration = self.duration();
                if count <= 0.0 || duration <= 0.0 {
                    0.0
                } else if !count.is_finite() {
                    f64::INFINITY
                } else {
                    let (last_iter, last_progress) = self.repeat.end();
                    let period = duration + self.repeat.pause().as_secs_f64();
                    last_iter as f64 * period + last_progress * duration
                }
            }
        }
    }

    /// Active elapsed time at engine time `now`, clamped to `[0, active_duration]`.
    fn active_elapsed(&self, now: f64) -> f64 {
        let local = self.local(now);
        let active = (local - self.delay).max(0.0);
        match self.kind {
            CurveKind::Ease { .. } => active.min(self.active_duration()),
            CurveKind::Spring(_) => active,
        }
    }

    /// Where an ease's local time falls.
    fn locate(&self, local: f64) -> Where {
        let active = local - self.delay;
        if active < 0.0 {
            return Where::Before;
        }
        let count = f64::from(self.repeat.count());
        let duration = self.duration();
        if count <= 0.0 || duration <= 0.0 {
            return Where::After;
        }
        let period = duration + self.repeat.pause().as_secs_f64();
        let iteration = (active / period).floor();
        let within = active - iteration * period;
        let progress = if within >= duration {
            1.0
        } else {
            within / duration
        };
        if iteration + progress >= count {
            return Where::After;
        }
        Where::Active {
            iteration: iteration as u64,
            progress,
        }
    }

    /// The value of an ease `progress` of the way through run `iteration`,
    /// `before` the timing function's before flag. Web Animations sets it
    /// only outside the active phase: in the before phase going forwards,
    /// in the after phase going backwards.
    fn eased(&self, iteration: u64, progress: f64, before: bool, shown: &[f32]) -> Slots {
        let CurveKind::Ease { timing, .. } = &self.kind else {
            unreachable!("eased is only asked of an ease")
        };
        let reversed = self.repeat.is_reversed(iteration);
        let directed = if reversed { 1.0 - progress } else { progress };
        let eased = timing.value(directed as f32, before);
        if eased == 0.0 {
            return self.origin.clone();
        }
        if eased == 1.0 {
            return self.declared.clone();
        }
        if eased.is_nan() && progress >= 1.0 {
            // A malformed timing function that yields `NaN` even at the end
            // still lands cleanly on its endpoint.
            return if reversed {
                self.origin.clone()
            } else {
                self.declared.clone()
            };
        }
        let mut out = Slots::from_slice(shown);
        for (i, value) in out.iter_mut().enumerate() {
            *value = lerp(self.origin[i], self.declared[i], eased);
        }
        let _ = sanitise(&mut out, shown);
        out
    }

    /// The value at the end of the whole repeat, where the fill holds it.
    fn after(&self, shown: &[f32]) -> Slots {
        if !self.fill.forwards() {
            return self.base.clone();
        }
        match self.kind {
            CurveKind::Spring(_) => self.declared.clone(),
            CurveKind::Ease { .. } => {
                let (iteration, progress) = self.repeat.end();
                self.eased(
                    iteration,
                    progress,
                    self.repeat.is_reversed(iteration),
                    shown,
                )
            }
        }
    }

    /// The value the run comes to rest at: what a target read returns.
    fn rest(&self, shown: &[f32]) -> Slots {
        if self.repeat.is_forever() && matches!(self.kind, CurveKind::Ease { .. }) {
            self.declared.clone()
        } else {
            self.after(shown)
        }
    }

    /// The spring states at local time `local`.
    fn springs_now(&self, local: f64) -> Box<[Spring]> {
        let mut springs = self.springs.clone();
        let active = local - self.delay;
        if active > 0.0 {
            for spring in &mut springs {
                spring.tick(active as f32);
            }
        }
        springs
    }

    fn sample(&self, local: f64, shown: &[f32]) -> Sample {
        match &self.kind {
            CurveKind::Spring(_) => {
                if local < self.delay {
                    if self.hold_before {
                        return Sample {
                            value: self.base.clone(),
                            at: Where::Before,
                            finished: false,
                            outside: false,
                            before: false,
                            iteration: 0,
                        };
                    }
                    let value = if self.fill.backwards() {
                        self.origin.clone()
                    } else {
                        self.base.clone()
                    };
                    return Sample {
                        value,
                        at: Where::Before,
                        finished: false,
                        outside: !self.fill.backwards(),
                        before: self.fill.backwards(),
                        iteration: 0,
                    };
                }
                let springs = self.springs_now(local);
                if springs.iter().all(Spring::is_settled) {
                    return Sample {
                        value: self.after(shown),
                        at: Where::After,
                        finished: true,
                        outside: !self.fill.forwards(),
                        before: false,
                        iteration: 0,
                    };
                }
                // At active time 0 a spring is at its start, exactly: read
                // through its `f64` offset from a far target, the start's
                // low digits would be lost.
                let value = if local <= self.delay {
                    self.origin.clone()
                } else {
                    let mut value = Slots::from_slice(shown);
                    for (slot, spring) in value.iter_mut().zip(springs.iter()) {
                        *slot = spring.position();
                    }
                    value
                };
                Sample {
                    value,
                    at: Where::Active {
                        iteration: 0,
                        progress: 0.0,
                    },
                    finished: false,
                    outside: false,
                    before: false,
                    iteration: 0,
                }
            }
            CurveKind::Ease { .. } => {
                let at = self.locate(local);
                let (value, before, iteration) = match at {
                    Where::Before if self.hold_before => (self.base.clone(), false, 0),
                    Where::Before if self.fill.backwards() => {
                        let before = !self.repeat.is_reversed(0);
                        (self.eased(0, 0.0, before, shown), before, 0)
                    }
                    Where::Before => (self.base.clone(), false, 0),
                    Where::Active {
                        iteration,
                        progress,
                    } => (
                        self.eased(iteration, progress, false, shown),
                        false,
                        iteration,
                    ),
                    Where::After => {
                        let (end_iter, _) = self.repeat.end();
                        let before = self.fill.forwards() && self.repeat.is_reversed(end_iter);
                        (self.after(shown), before, end_iter)
                    }
                };
                Sample {
                    value,
                    at,
                    finished: at == Where::After,
                    outside: match at {
                        Where::Before => !self.hold_before && !self.fill.backwards(),
                        Where::After => !self.fill.forwards(),
                        Where::Active { .. } => false,
                    },
                    before,
                    iteration,
                }
            }
        }
    }

    /// The timing function's output at `local`, for a reversal's shortening:
    /// how far along its single run the ease is (0 in its delay).
    fn eased_progress(&self, local: f64) -> f64 {
        let CurveKind::Ease { timing, .. } = &self.kind else {
            return 1.0;
        };
        match self.locate(local) {
            Where::Before => 0.0,
            Where::After => 1.0,
            Where::Active { progress, .. } => {
                let eased = f64::from(timing.value(progress as f32, false));
                if eased.is_finite() { eased } else { 0.0 }
            }
        }
    }

    /// Takes the curve in force from `curve`: a repeat a spring cannot run
    /// and a cycle between a value and itself are dropped.
    fn adopt(&mut self, curve: &Curve) -> bool {
        self.requested = curve.clone();
        self.kind = curve.kind.clone();
        self.delay = curve.delay.seconds;
        self.fill = curve.fill;
        self.hold_before = false;
        self.shortening = 1.0;
        let spring = matches!(curve.kind, CurveKind::Spring(_));
        let ignored = spring && !curve.repeat.is_once();
        self.repeat = if ignored || same(&self.origin, &self.declared) {
            Repeat::ONCE
        } else {
            curve.repeat
        };
        ignored
    }
}

/// Exact timestamps for one event emitted by [`Track::tick`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StepEvent {
    /// Engine time (in seconds) at which the event occurred, for cross-track
    /// chronological sorting.
    pub(crate) engine_time: f64,
    /// CSS `elapsedTime` (in seconds): active time elapsed, excluding delay.
    pub(crate) elapsed: f64,
}

/// Iteration events crossed on a single [`Track::tick`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StepIterations {
    /// First newly entered iteration index (1-based).
    pub(crate) first: u64,
    /// Number of newly entered iterations on this tick.
    pub(crate) count: u32,
    /// Engine time (in seconds) of active time `0.0` (`state.begin + state.delay`).
    pub(crate) active_origin: f64,
    /// Duration of one iteration including any repeat gap.
    pub(crate) period: f64,
}

/// What one tick did to a track.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Step {
    /// Still moving after this tick.
    pub(crate) animating: bool,
    /// The published value changed since the last tick.
    pub(crate) changed: bool,
    /// Came to rest on this tick.
    pub(crate) settled: bool,
    /// Its delay ended on this tick (CSS `transitionstart` / `animationstart`).
    pub(crate) started: Option<StepEvent>,
    /// Runs that began on this tick (CSS `animationiteration`).
    pub(crate) iterations: Option<StepIterations>,
    /// Exact end timestamp when [`settled`](Self::settled) is `true`.
    pub(crate) ended: Option<StepEvent>,
}

/// Result of [`Track::pause`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PauseOutcome {
    /// Already settled or already paused.
    Unchanged,
    /// Was moving and is now paused.
    Paused,
    /// Was moving, but had already reached its end at `now` and settled instead.
    Settled(Step),
}

/// Monotonic track creation counter for deterministic tie-breaking of
/// simultaneous events across tracks.
static NEXT_TRACK_ORDER: AtomicU64 = AtomicU64::new(1);

/// One animated value's track.
pub(crate) struct Track {
    key: TrackKey,
    order: u64,
    cx: Context,
    value: AtomicSlots,
    /// The number of runs started on this track, for a reader pairing the
    /// value with what belongs to its run (see [`Self::restart_with`]).
    run: AtomicU64,
    /// The type of a transition's ends, `None` for a plain value.
    ends: Option<std::any::TypeId>,
    /// Where the run comes to rest.
    target: AtomicSlots,
    components: usize,
    ends_at_declaration: AtomicBool,
    settled: AtomicBool,
    paused: AtomicBool,
    /// A value published out of a tick that no frame has reported yet.
    dirty: AtomicBool,
    /// The value published is the base (see [`Fill`]).
    outside: AtomicBool,
    /// CSS `before` flag for the current published sample.
    before_flag: AtomicBool,
    /// Current 0-based iteration index for the current published sample.
    iteration: AtomicU64,
    /// CSS `before` flag for the resting (`target`) pose.
    rest_before: AtomicBool,
    /// 0-based iteration index for the resting (`target`) pose.
    rest_iteration: AtomicU64,
    /// Whether the resting (`target`) pose is outside the fill (a one-shot
    /// without forwards fill).
    rest_outside: AtomicBool,
    /// Whether the current run was stopped by [`Motion::cancel`](crate::Motion::cancel).
    cancelled: AtomicBool,
    /// Whether the current run is a one-shot (`restart` / `restart_with`).
    one_shot: AtomicBool,
    /// Whether this track backs an [`AnimLayer::clock`](crate::AnimLayer::clock)
    /// whose forwards-filling settled state can be cancelled back to base.
    clock_layer: AtomicBool,
    tier: AtomicU8,
    last_touched: AtomicU64,
    phase: AtomicU8,
    warned_non_finite: AtomicBool,
    forever: AtomicBool,
    warned_ignored_repeat: AtomicBool,
    warned_spring_repeat: AtomicBool,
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
    /// A track resting at `initial` under `curve`.
    pub(crate) fn new(
        curve: &Curve,
        initial: &[f32],
        ends: Option<std::any::TypeId>,
        key: TrackKey,
        cx: &Context,
    ) -> Self {
        let mut start = Slots::from_slice(initial);
        let components = start.len();
        let _ = sanitise(&mut start, &Slots::zeroed(components));

        Self {
            key,
            order: NEXT_TRACK_ORDER.fetch_add(1, Ordering::Relaxed),
            cx: cx.clone(),
            value: AtomicSlots::new(&start),
            target: AtomicSlots::new(&start),
            run: AtomicU64::new(0),
            ends,
            components,
            ends_at_declaration: AtomicBool::new(true),
            settled: AtomicBool::new(true),
            paused: AtomicBool::new(false),
            dirty: AtomicBool::new(false),
            outside: AtomicBool::new(false),
            before_flag: AtomicBool::new(false),
            iteration: AtomicU64::new(0),
            rest_before: AtomicBool::new(false),
            rest_iteration: AtomicU64::new(0),
            rest_outside: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            one_shot: AtomicBool::new(false),
            clock_layer: AtomicBool::new(false),
            tier: AtomicU8::new(UNMARKED),
            last_touched: AtomicU64::new(cx.build.load(Ordering::Relaxed)),
            phase: AtomicU8::new(Phase::Present as u8),
            warned_non_finite: AtomicBool::new(false),
            forever: AtomicBool::new(false),
            warned_ignored_repeat: AtomicBool::new(false),
            warned_spring_repeat: AtomicBool::new(false),
            warned_forever_layout: AtomicBool::new(false),
            state: Mutex::new(State::new(curve, &start)),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Puts the track in the engine's active set when it moves or has a
    /// value to report.
    fn wake(&self) {
        let moving = !self.settled.load(Ordering::Acquire) && !self.paused.load(Ordering::Relaxed);
        if moving || self.dirty.load(Ordering::Acquire) {
            self.cx.active.insert(self.key);
        }
    }

    pub(crate) fn components(&self) -> usize {
        self.components
    }

    pub(crate) fn ends(&self) -> Option<std::any::TypeId> {
        self.ends
    }

    pub(crate) fn value(&self) -> Slots {
        let mut out = Slots::zeroed(self.components);
        self.value_into(&mut out);
        out
    }

    /// The value into the first [`components`](Self::components) slots of
    /// `out`.
    pub(crate) fn value_into(&self, out: &mut [f32]) {
        for (slot, atomic) in out.iter_mut().zip(self.value.iter()) {
            *slot = f32::from_bits(atomic.load(Ordering::Acquire));
        }
    }

    pub(crate) fn run(&self) -> u64 {
        self.run.load(Ordering::Acquire)
    }

    /// Where the track comes to rest.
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

    /// Publishes `value`, marking the track dirty when it changed.
    fn show(&self, value: &[f32]) {
        if !same(&self.value(), value) {
            self.publish(value);
            self.dirty.store(true, Ordering::Release);
        }
    }

    fn publish_rest(&self, state: &State) -> Slots {
        let rest = state.rest(&self.value());
        for (slot, component) in self.target.iter().zip(rest.iter()) {
            slot.store(component.to_bits(), Ordering::Relaxed);
        }
        let forever = state.repeat.is_forever() && matches!(state.kind, CurveKind::Ease { .. });
        let (rest_iter, rest_before) = match state.kind {
            CurveKind::Ease { .. } if !forever => {
                let (end_iter, _) = state.repeat.end();
                (
                    end_iter,
                    state.fill.forwards() && state.repeat.is_reversed(end_iter),
                )
            }
            _ => (0, false),
        };
        let rest_outside = state.one_shot && !state.fill.forwards() && !forever;
        self.rest_before.store(rest_before, Ordering::Release);
        self.rest_iteration.store(rest_iter, Ordering::Release);
        self.rest_outside.store(rest_outside, Ordering::Release);
        self.ends_at_declaration
            .store(same(&rest, &state.declared), Ordering::Relaxed);
        self.forever.store(forever, Ordering::Relaxed);
        rest
    }

    /// Done moving (paused tracks too have nothing to animate).
    pub(crate) fn is_settled(&self) -> bool {
        self.settled.load(Ordering::Relaxed)
    }

    /// Moving: neither settled nor paused.
    pub(crate) fn is_moving(&self) -> bool {
        !self.is_settled() && !self.is_paused()
    }

    pub(crate) fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    pub(crate) fn take_dirty(&self) -> bool {
        self.dirty.swap(false, Ordering::AcqRel)
    }

    /// A value published out of a tick that no frame has reported yet.
    pub(crate) fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    /// Marks the track as having an unreported visual change and wakes it.
    pub(crate) fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
        self.wake();
    }

    /// Whether the value shown is a one-shot's base: outside its run, where
    /// its [`Fill`] does not reach.
    pub(crate) fn is_outside(&self) -> bool {
        self.outside.load(Ordering::Acquire)
    }

    /// Monotonic creation order, used to tie-break simultaneous events across
    /// tracks deterministically.
    pub(crate) fn order(&self) -> u64 {
        self.order
    }

    /// CSS `before` flag for the current published sample.
    pub(crate) fn before_flag(&self) -> bool {
        self.before_flag.load(Ordering::Acquire)
    }

    /// Current 0-based iteration index for the current published sample.
    pub(crate) fn iteration(&self) -> u64 {
        self.iteration.load(Ordering::Acquire)
    }

    /// CSS `before` flag for the resting (`target`) pose.
    pub(crate) fn rest_before(&self) -> bool {
        self.rest_before.load(Ordering::Acquire)
    }

    /// 0-based iteration index for the resting (`target`) pose.
    pub(crate) fn rest_iteration(&self) -> u64 {
        self.rest_iteration.load(Ordering::Acquire)
    }

    /// Whether the resting (`target`) pose is outside the fill (a one-shot
    /// without forwards fill).
    pub(crate) fn is_rest_outside(&self) -> bool {
        self.rest_outside.load(Ordering::Acquire)
    }

    /// Whether this track was explicitly stopped by `Motion::cancel`.
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Whether the current run is a one-shot (`restart` / `restart_with`).
    pub(crate) fn is_one_shot(&self) -> bool {
        self.one_shot.load(Ordering::Acquire)
    }

    /// Marks this track as backing an [`AnimLayer::clock`](crate::AnimLayer::clock)
    /// layer, allowing cancellation even while settled with forwards fill.
    pub(crate) fn mark_clock_layer(&self) {
        self.clock_layer.store(true, Ordering::Relaxed);
    }

    /// Whether `curve` and `target` are what the track was last declared
    /// with: a declaration that would change nothing.
    pub(crate) fn is_declared(&self, curve: &Curve, target: &[f32]) -> bool {
        let state = self.lock();
        !state.one_shot && state.requested == *curve && same(&state.declared, target)
    }

    /// Active elapsed time at engine time `now`, clamped to `[0, active_duration]`.
    pub(crate) fn active_elapsed(&self, now: Nanos) -> f64 {
        self.lock().active_elapsed(seconds(now))
    }

    /// Records that the current build references this track.
    pub(crate) fn touch(&self) {
        self.last_touched
            .store(self.cx.build.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    pub(crate) fn last_touched(&self) -> u64 {
        self.last_touched.load(Ordering::Relaxed)
    }

    pub(crate) fn tier(&self) -> Option<Tier> {
        Tier::from_mark(self.tier.load(Ordering::Relaxed))
    }

    pub(crate) fn mark_tier(&self, tier: Tier) {
        self.tier.fetch_max(tier.mark(), Ordering::Relaxed);
    }

    pub(crate) fn phase(&self) -> Phase {
        Phase::from_u8(self.phase.load(Ordering::Relaxed))
    }

    pub(crate) fn set_phase(&self, phase: Phase) {
        self.phase.store(phase as u8, Ordering::Relaxed);
    }

    fn report_non_finite(&self) {
        if !self.warned_non_finite.swap(true, Ordering::Relaxed) {
            log::error!(
                "a non-finite animation target was replaced by the track's current value; \
                 check the arithmetic that produced it"
            );
        }
    }

    fn warn_spring_repeat(&self) {
        if !self.warned_spring_repeat.swap(true, Ordering::Relaxed) {
            log::warn!("a repeat on a spring curve is ignored: a spring runs once");
        }
    }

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

    /// Whether the run comes to rest on the value last declared.
    pub(crate) fn ends_at_declaration(&self) -> bool {
        self.ends_at_declaration.load(Ordering::Relaxed)
    }

    /// The value now and the spring states now, at engine time `now`.
    fn current(&self, state: &State, now: f64) -> (Slots, Box<[Spring]>) {
        let shown = self.value();
        if self.is_settled() {
            let springs = state.springs_at(&shown, None);
            return (shown, springs);
        }
        let local = state.local(now);
        let sample = state.sample(local, &shown);
        let springs = match state.kind {
            CurveKind::Spring(_) if !sample.finished => state.springs_now(local),
            _ => state.springs_at(&sample.value, None),
        };
        (sample.value, springs)
    }

    /// Starts the run in `state` at `now`, publishing its first value and
    /// whether it moves.
    fn begin(&self, state: &mut State, now: f64) {
        state.begin = now;
        state.shown_at = 0.0;
        state.paused = None;
        self.paused.store(false, Ordering::Relaxed);
        self.cancelled.store(false, Ordering::Release);
        let _ = self.publish_rest(state);
        let shown = self.value();
        let sample = state.sample(0.0, &shown);
        state.seen = Seen {
            started: sample.finished,
            iteration: match sample.at {
                Where::Active { iteration, .. } => iteration,
                Where::After => state.repeat.end().0,
                Where::Before => 0,
            },
        };
        self.before_flag.store(sample.before, Ordering::Release);
        self.iteration.store(sample.iteration, Ordering::Release);
        self.outside.store(sample.outside, Ordering::Release);
        if sample.finished {
            self.show(&sample.value);
            self.settled.store(true, Ordering::Release);
        } else {
            self.show(&sample.value);
            self.settled.store(false, Ordering::Release);
        }
        self.wake();
    }

    /// Re-runs the track toward its declared value under `curve`.
    pub(crate) fn recurve(&self, curve: &Curve, now: Nanos) {
        let declared = self.lock().declared.clone();
        self.retarget(curve, &declared, now);
    }

    /// Points the track at `target`, from where it is now.
    pub(crate) fn retarget(&self, curve: &Curve, target: &[f32], now: Nanos) {
        self.retarget_with(curve, target, now, |_| {});
    }

    /// [`retarget`](Self::retarget), handing `publish_rest` where the run
    /// comes to rest before the run's first value is published.
    ///
    /// The same target and curve again change nothing. A spring keeps its
    /// velocity; an ease starts a new run from the value now, shortened
    /// when it reverses a run still in progress (CSS Transitions §3).
    /// An instant curve lands at once.
    /// Whether pointing this ease at `target` under `curve` now reverses
    /// the run in progress back to where it started (CSS Transitions
    /// §3's reversing-adjusted start value), which shortens it.
    fn reverses(&self, state: &State, curve: &Curve, target: &[f32]) -> bool {
        !self.is_settled()
            && matches!(state.kind, CurveKind::Ease { .. })
            && matches!(curve.kind, CurveKind::Ease { .. })
            && state.repeat.is_once()
            && curve.repeat.is_once()
            && same(target, &state.reversing_start)
    }

    /// Whether the run would reverse (see [`Self::reverses`]) or is a
    /// still value pointed where it is, for a group deciding together.
    pub(crate) fn reverses_or_holds(&self, curve: &Curve, target: &[f32]) -> bool {
        let state = self.lock();
        self.reverses(&state, curve, target)
            || (self.is_settled() && same(target, &self.value()) && same(target, &state.declared))
    }

    /// Starts a new run of the group this track is one value of: from
    /// where it is to `target`, beginning now even when `target` is
    /// unchanged, and shortened only when the whole group `reversing`. So
    /// every member shares one run, as the parts of one CSS value do.
    pub(crate) fn retarget_in_group(
        &self,
        curve: &Curve,
        target: &[f32],
        now: Nanos,
        reversing: bool,
    ) {
        self.retarget_inner(curve, target, now, Some(reversing), |_| {});
    }

    pub(crate) fn retarget_with(
        &self,
        curve: &Curve,
        target: &[f32],
        now: Nanos,
        publish_rest: impl FnOnce(&[f32]),
    ) {
        self.retarget_inner(curve, target, now, None, publish_rest);
    }

    fn retarget_inner(
        &self,
        curve: &Curve,
        target: &[f32],
        now: Nanos,
        group: Option<bool>,
        publish_rest: impl FnOnce(&[f32]),
    ) {
        debug_assert!(
            target.len() == self.components && target.iter().all(|v| v.is_finite()),
            "animation target must be finite, one per component"
        );

        let mut state = self.lock();
        let now = seconds(now);
        let shown = self.value();
        let mut target = Slots::from_slice(target);
        if sanitise(&mut target, &shown) {
            self.report_non_finite();
        }

        if group.is_none()
            && !state.one_shot
            && state.requested == *curve
            && same(&state.declared, &target)
        {
            return;
        }

        let (current, springs) = self.current(&state, now);
        let reversing = match group {
            Some(reversing) => reversing && self.reverses(&state, curve, &target),
            None => self.reverses(&state, curve, &target),
        };
        let factor = if reversing {
            let previous = state.shortening;
            let eased = state.eased_progress(state.local(now));
            (eased * previous + 1.0 - previous).abs().clamp(0.0, 1.0)
        } else {
            1.0
        };
        let reversing_start = if reversing {
            state.declared.clone()
        } else {
            current.clone()
        };
        let was_spring = matches!(state.kind, CurveKind::Spring(_));

        state.origin = current.clone();
        state.declared = target;
        state.base = current.clone();
        if state.adopt(curve) {
            self.warn_spring_repeat();
        }
        // A transition holds the value it starts from through its delay and
        // its end after it, whatever the curve says (a reversed one too),
        // without reporting `outside`.
        state.fill = Fill::Both;
        state.hold_before = true;
        state.one_shot = false;
        self.one_shot.store(false, Ordering::Release);
        state.reversing_start = reversing_start;
        if reversing {
            state.shortening = factor;
            if state.delay < 0.0 {
                state.delay *= factor;
            }
        }
        state.springs = if was_spring && matches!(state.kind, CurveKind::Spring(_)) {
            // Keep each spring's motion, retuned and pointed at the new
            // target.
            let CurveKind::Spring(params) = state.kind else {
                unreachable!()
            };
            springs
                .iter()
                .zip(state.declared.iter())
                .zip(current.iter())
                .map(|((spring, &goal), &at)| {
                    let mut spring = *spring;
                    spring.retune(params);
                    // A spring whose offset from a far target cannot hold
                    // the value shown starts again from that value, with
                    // its velocity: a retarget never moves what is shown.
                    if spring.position() != at {
                        spring = Spring::new(params, at).with_velocity(spring.velocity());
                    }
                    spring.set_target(goal);
                    spring
                })
                .collect()
        } else {
            state.springs_at(&current, None)
        };

        let rest = state.rest(&current);
        publish_rest(&rest);
        // Already there and still (CSS: an unchanged value starts no
        // transition): at rest at once, whatever the curve.
        let still = state.repeat.is_once()
            && same(&current, &state.declared)
            && state.springs.iter().all(|spring| spring.velocity() == 0.0);
        self.begin(&mut state, now);
        if still && !self.is_settled() {
            self.show(&state.declared.clone());
            self.before_flag.store(false, Ordering::Release);
            self.iteration.store(0, Ordering::Release);
            self.outside.store(false, Ordering::Release);
            state.seen.started = true;
            self.settled.store(true, Ordering::Release);
        }
    }

    /// The velocity of each component now: a spring's, zero otherwise.
    pub(crate) fn velocity(&self) -> Slots {
        let state = self.lock();
        let mut out = Slots::zeroed(self.components);
        if self.is_settled() || !matches!(state.kind, CurveKind::Spring(_)) {
            return out;
        }
        let local = state.paused.unwrap_or(state.shown_at);
        if local < state.delay {
            return out;
        }
        for (slot, spring) in out.iter_mut().zip(state.springs_now(local).iter()) {
            *slot = spring.velocity();
        }
        out
    }

    /// Puts the track at `position`, moving at `velocity`, headed for
    /// `target`, under `curve` with no delay or repeat.
    pub(crate) fn reseat(
        &self,
        curve: &Curve,
        position: &[f32],
        velocity: &[f32],
        target: &[f32],
        now: Nanos,
    ) {
        debug_assert!(position.len() == self.components && target.len() == self.components);
        let mut state = self.lock();
        let start = Slots::from_slice(position);
        state.origin = start.clone();
        state.declared = Slots::from_slice(target);
        state.base = start.clone();
        let _ = state.adopt(&curve.clone().once().with_delay(Delay::ZERO));
        state.requested = curve.clone();
        state.fill = Fill::Both;
        state.one_shot = false;
        self.one_shot.store(false, Ordering::Release);
        state.reversing_start = start.clone();
        state.springs = state.springs_at(&start, Some(velocity));
        self.outside.store(false, Ordering::Release);
        // At `position` from the start, whatever the curve shows first.
        self.show(&start);
        let now = seconds(now);
        state.begin = now;
        state.shown_at = 0.0;
        state.paused = None;
        state.seen = Seen {
            started: true,
            iteration: 0,
        };
        self.paused.store(false, Ordering::Relaxed);
        self.cancelled.store(false, Ordering::Release);
        self.before_flag.store(false, Ordering::Release);
        self.iteration.store(0, Ordering::Release);
        let _ = self.publish_rest(&state);
        let moving = !same(&start, &state.declared) || velocity.iter().any(|v| *v != 0.0);
        self.settled.store(!moving, Ordering::Release);
        if !moving {
            self.show(&state.declared.clone());
        }
        self.wake();
    }

    /// Moves the value, its ends and its target by `delta`, the motion
    /// unchanged: how a hue is renormalised.
    pub(crate) fn shift(&self, delta: &[f32]) {
        let mut state = self.lock();
        let add = |slots: &mut Slots| {
            for (slot, d) in slots.iter_mut().zip(delta) {
                *slot = saturating_add(*slot, *d);
            }
        };
        add(&mut state.origin);
        add(&mut state.declared);
        add(&mut state.base);
        add(&mut state.reversing_start);
        for (spring, d) in state.springs.iter_mut().zip(delta) {
            spring.shift(*d);
        }
        let mut value = self.value();
        add(&mut value);
        let mut target = Slots::zeroed(self.components);
        self.target_into(&mut target);
        add(&mut target);
        for (slot, component) in self.target.iter().zip(target.iter()) {
            slot.store(component.to_bits(), Ordering::Relaxed);
        }
        self.show(&value);
        drop(state);
        self.wake();
    }

    /// Restarts the track at `from`, headed for `to` (a one-shot).
    pub(crate) fn restart(&self, curve: &Curve, from: &[f32], to: &[f32], now: Nanos) {
        self.restart_inner(curve, from, to, now, false, |_, _, _, _| {});
    }

    /// Restarts the track at `from`, headed for `to`, as a transition: holds
    /// `from` through any delay and settles on `to` regardless of `curve`'s
    /// [`Fill`].
    pub(crate) fn restart_transition(&self, curve: &Curve, from: &[f32], to: &[f32], now: Nanos) {
        self.restart_inner(curve, from, to, now, true, |_, _, _, _| {});
    }

    /// [`restart`](Self::restart), calling `before(previous, run, rest)` under
    /// the track's lock before the run's first value is published: `previous`
    /// is the value shown before, `run` the run that starts, `rest` where it
    /// comes to rest. A transition publishes its new ends there, tagged with
    /// `run`, so that a reader that loads the run, then the value, then the
    /// ends never pairs new ends with the old run's progress.
    pub(crate) fn restart_with(
        &self,
        curve: &Curve,
        from: &[f32],
        to: &[f32],
        now: Nanos,
        before: impl FnOnce(&[f32], u64, &[f32]),
    ) {
        self.restart_inner(curve, from, to, now, false, |previous, _, run, rest| {
            before(previous, run, rest);
        });
    }

    /// [`restart_with`](Self::restart_with) for a transition: forces
    /// [`Fill::Both`] and `hold_before = true` after adopting `curve`, and
    /// passes whether the previous run was showing its base (`was_outside`) to
    /// `before`.
    pub(crate) fn restart_transition_with(
        &self,
        curve: &Curve,
        from: &[f32],
        to: &[f32],
        now: Nanos,
        before: impl FnOnce(&[f32], bool, u64, &[f32]),
    ) {
        self.restart_inner(curve, from, to, now, true, before);
    }

    fn restart_inner(
        &self,
        curve: &Curve,
        from: &[f32],
        to: &[f32],
        now: Nanos,
        transition: bool,
        before: impl FnOnce(&[f32], bool, u64, &[f32]),
    ) {
        debug_assert!(
            from.len() == self.components
                && to.len() == self.components
                && from.iter().chain(to).all(|v| v.is_finite()),
            "animation values must be finite, one per component"
        );

        let mut start = Slots::from_slice(from);
        let replaced = sanitise(&mut start, &self.value());
        let mut goal = Slots::from_slice(to);
        let replaced = sanitise(&mut goal, &start) || replaced;
        if replaced {
            self.report_non_finite();
        }

        let mut state = self.lock();
        let previous = self.value();
        let was_outside = self.is_outside();
        let run = self.run.load(Ordering::Relaxed) + 1;

        state.origin = start.clone();
        state.declared = goal;
        // A transition's progress has no value before it: its base is its
        // start. A one-shot's is the value the key showed.
        state.base = if self.ends.is_some() || transition {
            start.clone()
        } else {
            previous.clone()
        };
        if state.adopt(curve) {
            self.warn_spring_repeat();
        }
        state.one_shot = !transition;
        self.one_shot.store(!transition, Ordering::Release);
        if transition {
            // A transition holds the value it starts from through its delay
            // and its end after it, whatever the curve says (a reversed one
            // too), without reporting `outside`.
            state.fill = Fill::Both;
            state.hold_before = true;
        }
        state.reversing_start = start.clone();
        state.springs = state.springs_at(&start, None);

        let rest = state.rest(&start);
        before(&previous, was_outside, run, &rest);
        if self.ends.is_some() {
            // Publish `start` before bumping `run` so a lock-free reader never
            // pairs the new ends with the previous run's progress. For a
            // transition, the ends were just re-anchored on the pose shown so
            // the displayed value has not moved; for a one-shot (`play_blend` /
            // `animate`), the new ends may jump immediately even at progress 0.
            self.publish(&start);
        }
        let still = same(&start, &state.declared);
        self.run.store(run, Ordering::Release);
        self.begin(&mut state, seconds(now));
        // A run between a value and itself changes nothing: at rest at once.
        if still && !self.is_settled() {
            self.show(&rest);
            self.before_flag
                .store(self.rest_before(), Ordering::Release);
            self.iteration
                .store(self.rest_iteration(), Ordering::Release);
            self.outside
                .store(!state.fill.forwards(), Ordering::Release);
            state.seen.started = true;
            self.settled.store(true, Ordering::Release);
        }
        // A one-shot with ends (`animate`, `animate_with`, `AnimLayer::clock`,
        // `play_blend`) may change the displayed pose immediately: either by
        // entering its active or filled interval (`!self.is_outside()`), or by
        // dropping out of a previously active or filled run back to its base
        // (`run > 1 && !was_outside`).
        if self.ends.is_some() && !transition && (!self.is_outside() || (run > 1 && !was_outside)) {
            self.dirty.store(true, Ordering::Release);
            self.wake();
        }
    }

    /// Holds the track where it is at `now`, or settles it immediately if its
    /// run has already finished at `now`.
    pub(crate) fn pause(&self, now: Nanos) -> PauseOutcome {
        let mut state = self.lock();
        if self.is_settled() || state.paused.is_some() {
            return PauseOutcome::Unchanged;
        }
        let now_secs = seconds(now);
        let local = state.local(now_secs);
        let shown = self.value();
        let was_outside = self.is_outside();
        let was_before = self.before_flag();
        let was_iteration = self.iteration();
        let sample = state.sample(local, &shown);

        if sample.finished {
            self.before_flag.store(sample.before, Ordering::Release);
            self.iteration.store(sample.iteration, Ordering::Release);
            self.outside.store(sample.outside, Ordering::Release);
            self.show(&sample.value);
            if was_outside != sample.outside
                || was_before != sample.before
                || was_iteration != sample.iteration
            {
                self.dirty.store(true, Ordering::Release);
            }
            let mut step = Step {
                changed: !same(&shown, &sample.value)
                    || was_outside != sample.outside
                    || was_before != sample.before
                    || was_iteration != sample.iteration,
                ..Step::default()
            };
            self.advance_events(&mut state, &sample, local, now_secs, &mut step);
            let wake_dirty = self.is_dirty();
            drop(state);
            if wake_dirty {
                self.wake();
            }
            return PauseOutcome::Settled(step);
        }

        state.paused = Some(local);
        self.paused.store(true, Ordering::Relaxed);
        let mut wake_dirty = false;
        if local > state.shown_at {
            self.before_flag.store(sample.before, Ordering::Release);
            self.iteration.store(sample.iteration, Ordering::Release);
            self.outside.store(sample.outside, Ordering::Release);
            self.show(&sample.value);
            if was_outside != sample.outside
                || was_before != sample.before
                || was_iteration != sample.iteration
            {
                self.dirty.store(true, Ordering::Release);
            }
            state.shown_at = local;
            wake_dirty = self.is_dirty();
        }
        drop(state);
        if wake_dirty {
            self.wake();
        }
        PauseOutcome::Paused
    }

    /// Lets a paused track run on from where it was held. Returns whether it
    /// was paused.
    pub(crate) fn resume(&self, now: Nanos) -> bool {
        let mut state = self.lock();
        let Some(local) = state.paused.take() else {
            return false;
        };
        state.begin = seconds(now) - local;
        self.paused.store(false, Ordering::Relaxed);
        drop(state);
        self.wake();
        true
    }

    /// Moves the track to local time `local` (its delay included), paused or
    /// not. A local time past the end ends the run.
    pub(crate) fn seek(&self, local: f64, now: Nanos) {
        let mut state = self.lock();
        let now = seconds(now);
        if state.paused.is_some() {
            state.paused = Some(local);
        } else {
            state.begin = now - local;
        }
        state.shown_at = local;
        let was_outside = self.is_outside();
        let was_before = self.before_flag();
        let was_iteration = self.iteration();
        let sample = state.sample(local, &self.value());
        self.before_flag.store(sample.before, Ordering::Release);
        self.iteration.store(sample.iteration, Ordering::Release);
        self.show(&sample.value);
        self.outside.store(sample.outside, Ordering::Release);
        if was_outside != sample.outside
            || was_before != sample.before
            || was_iteration != sample.iteration
        {
            self.dirty.store(true, Ordering::Release);
        }
        state.seen = Seen {
            started: sample.at != Where::Before,
            iteration: match sample.at {
                Where::Active { iteration, .. } => iteration,
                Where::After => state.repeat.end().0,
                Where::Before => 0,
            },
        };
        self.settled.store(sample.finished, Ordering::Release);
        drop(state);
        self.wake();
    }

    /// Ends the run at once as cancelled, returning its active elapsed time
    /// if it was running (or if it is a forwards-filling clock layer that has
    /// not yet been cancelled), or `None` otherwise.
    pub(crate) fn finish_cancelled(&self, now: Nanos) -> Option<f64> {
        let mut state = self.lock();
        let settled_clock_fill = self.is_settled()
            && self.clock_layer.load(Ordering::Relaxed)
            && state.one_shot
            && !self.is_rest_outside()
            && !self.is_cancelled();
        if self.is_settled() && !settled_clock_fill {
            return None;
        }
        let elapsed = state.active_elapsed(seconds(now));
        state.paused = None;
        self.paused.store(false, Ordering::Relaxed);
        self.cancelled.store(true, Ordering::Release);
        if !settled_clock_fill {
            let rest = state.rest(&self.value());
            self.before_flag
                .store(self.rest_before(), Ordering::Release);
            self.iteration
                .store(self.rest_iteration(), Ordering::Release);
            self.show(&rest);
            let now_outside = !state.fill.forwards() && !state.repeat.is_forever();
            self.outside.store(now_outside, Ordering::Release);
            self.settled.store(true, Ordering::Release);
        }
        self.dirty.store(true, Ordering::Release);
        drop(state);
        self.wake();
        Some(elapsed)
    }

    fn advance_events(
        &self,
        state: &mut State,
        sample: &Sample,
        local: f64,
        now_secs: f64,
        step: &mut Step,
    ) {
        if sample.at != Where::Before && !state.seen.started {
            state.seen.started = true;
            let active_dur = state.active_duration();
            step.started = Some(StepEvent {
                engine_time: state.begin + state.delay.max(0.0),
                elapsed: (-state.delay).clamp(0.0, active_dur),
            });
        }
        let iteration = match sample.at {
            Where::Active { iteration, .. } => iteration,
            Where::After => state.repeat.end().0,
            Where::Before => 0,
        };
        if iteration > state.seen.iteration {
            let first = state.seen.iteration + 1;
            let count = u32::try_from(iteration - state.seen.iteration).unwrap_or(u32::MAX);
            let period = state.duration() + state.repeat.pause().as_secs_f64();
            step.iterations = Some(StepIterations {
                first,
                count,
                active_origin: state.begin + state.delay,
                period,
            });
            state.seen.iteration = iteration;
        }
        state.shown_at = local;

        if sample.finished {
            self.settled.store(true, Ordering::Release);
            step.settled = true;
            let (engine_time, elapsed) = match state.kind {
                CurveKind::Ease { .. } => {
                    let active_dur = state.active_duration();
                    (state.begin + state.delay + active_dur, active_dur)
                }
                CurveKind::Spring(_) => (now_secs, (local - state.delay).max(0.0)),
            };
            step.ended = Some(StepEvent {
                engine_time,
                elapsed,
            });
            if self.phase() == Phase::Entering {
                self.set_phase(Phase::Present);
            }
        } else {
            step.animating = true;
        }
    }

    /// Advances the track to engine time `now`.
    pub(crate) fn tick(&self, now: Nanos) -> Step {
        if self.settled.load(Ordering::Acquire) || self.paused.load(Ordering::Relaxed) {
            return Step {
                changed: self.take_dirty(),
                ..Step::default()
            };
        }

        let mut state = self.lock();
        let dirty = self.take_dirty();
        let before = self.value();
        let was_outside = self.is_outside();
        let was_before = self.before_flag();
        let was_iteration = self.iteration();
        let now_secs = seconds(now);
        let local = state.local(now_secs);
        let sample = state.sample(local, &before);
        self.before_flag.store(sample.before, Ordering::Release);
        self.iteration.store(sample.iteration, Ordering::Release);
        self.publish(&sample.value);
        self.outside.store(sample.outside, Ordering::Release);

        let mut step = Step {
            changed: dirty
                || !same(&before, &sample.value)
                || was_outside != sample.outside
                || was_before != sample.before
                || was_iteration != sample.iteration,
            ..Step::default()
        };
        self.advance_events(&mut state, &sample, local, now_secs, &mut step);
        step
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{Context, Curve, Delay, Fill, Nanos, TimingFunction, Track, sanitise};
    use crate::key::{MotionKey, TrackKey};
    use crate::repeat::Repeat;

    fn track(curve: &Curve, initial: &[f32]) -> Track {
        Track::new(
            curve,
            initial,
            None,
            TrackKey::Public(MotionKey::from_raw(1)),
            &Context::detached(),
        )
    }

    fn at(secs: f64) -> Nanos {
        (secs * 1e9).round() as Nanos
    }

    /// A spring retargeted far away shows, at the declaration, exactly the
    /// value it was showing: at active time 0 a spring is at its start. Its
    /// `f64` offset from a target near `f32::MAX` cannot hold the start's
    /// low digits, so it must not be read back through the offset.
    #[test]
    fn a_far_retarget_starts_from_the_value_shown() {
        let curve = Curve::spring(crate::spring::SpringParams::new(
            0.1,
            Duration::from_millis(162),
        ));
        let track = track(&curve, &[100.0]);
        track.retarget(&curve, &[0.0], at(0.0));
        let _ = track.tick(at(0.05));
        let shown = track.value()[0];
        assert!(shown > 1.0 && shown < 100.0, "in flight: {shown}");
        track.retarget(&curve, &[-f32::MAX], at(0.05));
        // Exact: the declaration shows the start of the new run.
        assert_eq!(track.value()[0], shown);
    }

    /// A spring headed for a far target, retargeted home before it moved,
    /// runs from the value it shows: its offset from the far target could
    /// not hold that value, so the new run must not be built from it.
    #[test]
    fn a_retarget_from_a_far_run_runs_from_the_value_shown() {
        let curve = Curve::spring(crate::spring::SpringParams::new(
            0.1,
            Duration::from_millis(300),
        ));
        let track = track(&curve, &[115.0]);
        track.retarget(&curve, &[1e30], at(0.0));
        track.retarget(&curve, &[0.0], at(0.0));
        let _ = track.tick(at(0.001));
        let shown = track.value()[0];
        // A millisecond into a 300 ms spring from 115 to 0 it has barely
        // left 115 (its start, at zero velocity).
        assert!((shown - 115.0).abs() < 1.0, "{shown}");
    }

    /// A reseated spring reports, at once, the velocity it was given: the
    /// new run is at its local time 0, not where the old one last ticked.
    #[test]
    fn a_reseat_reports_its_own_velocity_at_once() {
        let curve = Curve::spring(crate::spring::SpringParams::new(
            0.1,
            Duration::from_millis(162),
        ));
        let track = track(&curve, &[100.0]);
        track.retarget(&curve, &[0.0], at(0.0));
        let _ = track.tick(at(0.05));
        track.reseat(&curve, &[10.0], &[-50.0], &[10.0], at(0.05));
        // Exact: the velocity is stored as given and read at time 0.
        assert_eq!(track.velocity()[0], -50.0);
    }

    /// Ticks `track` every `dt` from `from` until it settles; panics after
    /// `limit` frames. Returns the time it settled at.
    fn settle(
        track: &Track,
        from: f64,
        dt: f64,
        limit: usize,
        mut each: impl FnMut(&Track),
    ) -> f64 {
        let mut now = from;
        for _ in 0..limit {
            if track.is_settled() {
                return now;
            }
            now += dt;
            let _ = track.tick(at(now));
            each(track);
        }
        panic!("never settles");
    }

    fn easings() -> Vec<TimingFunction> {
        vec![
            TimingFunction::Linear,
            TimingFunction::EASE,
            TimingFunction::EASE_IN,
            TimingFunction::EASE_OUT,
            TimingFunction::EASE_IN_OUT,
            // Overshooting `cubic-bezier`s: back in, out, in-out, and far
            // past either end.
            TimingFunction::CubicBezier(0.36, 0.0, 0.66, -0.56),
            TimingFunction::CubicBezier(0.34, 1.56, 0.64, 1.0),
            TimingFunction::CubicBezier(0.68, -0.6, 0.32, 1.6),
            TimingFunction::CubicBezier(0.3, 4.0, 0.7, -3.0),
            TimingFunction::CubicBezier(0.3, -3.0, 0.7, 4.0),
            // A bounce as CSS `linear()`.
            TimingFunction::linear([
                (None, 0.0),
                (None, 1.3),
                (None, 0.8),
                (None, 1.1),
                (None, 1.0),
            ])
            .expect("finite stops"),
            TimingFunction::Steps {
                count: 3,
                position: crate::StepPosition::JumpBoth,
            },
            // Nothing finite until the end.
            NAN_UNTIL_THE_END,
            TimingFunction::CubicBezier(0.5, f32::INFINITY, 0.5, 0.5),
        ]
    }

    /// An ease from `−f32::MAX` to `f32::MAX` blends in `f64` and saturates:
    /// every easing (an overshooting one too, repeats either way) publishes
    /// finite values and ends exactly on its rest; an easing that returns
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
                    let curve =
                        Curve::ease(easing.clone(), Duration::from_millis(100)).repeat(repeat);
                    let track = track(&curve, &[from]);
                    track.retarget(&curve, &[to], 0);
                    let _ = settle(&track, 0.0, 0.016, 1000, |track| {
                        let value = track.value()[0];
                        assert!(
                            value.is_finite(),
                            "{easing:?} {repeat:?} {from} → {to}: {value}"
                        );
                    });
                    let even = (repeat.count() as u32).is_multiple_of(2) && repeat.is_alternate();
                    let rest = if even { from } else { to };
                    assert_eq!(
                        track.value()[0],
                        rest,
                        "{easing:?} {repeat:?} {from} → {to}"
                    );
                }
            }
        }
    }

    #[test]
    fn an_ease_past_f32_saturates() {
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
        let track = self::track(&curve, &[-f32::MAX]);
        track.retarget(&curve, &[f32::MAX], 0);
        let _ = track.tick(at(0.025));
        // A quarter of the way across: −f32::MAX + ¼·2·f32::MAX. Within
        // `f32` rounding of the reference.
        let want = -0.5 * f32::MAX;
        assert!((track.value()[0] - want).abs() <= 1e-6 * want.abs());

        // Twice the progress, as CSS `linear(0, 2)`.
        let twice = TimingFunction::linear([(None, 0.0), (None, 2.0)]).expect("finite stops");
        let curve = Curve::ease(twice, Duration::from_millis(100));
        let track = self::track(&curve, &[-f32::MAX]);
        track.retarget(&curve, &[f32::MAX], 0);
        let _ = track.tick(at(0.08));
        assert_eq!(track.value()[0], f32::MAX);
    }

    /// A shift that takes a far target, start or value past `f32` saturates
    /// at `±f32::MAX`, the value shown moved by exactly the shift; a
    /// retarget then runs from that value.
    #[test]
    fn a_shift_past_f32_stays_finite() {
        let spring = Curve::spring(crate::spring::SpringParams::new(
            0.3,
            Duration::from_millis(200),
        ));
        let ease = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
        for curve in [spring, ease] {
            let track = track(&curve, &[-f32::MAX]);
            track.retarget(&curve, &[f32::MAX], 0);
            let _ = track.tick(at(0.016));
            let before = track.value()[0];
            assert!(before < -0.5 * f32::MAX, "{curve:?}: {before}");
            let delta = 0.5 * f32::MAX;
            track.shift(&[delta]);
            let mut target = [0.0];
            track.target_into(&mut target);
            assert!(target[0].is_finite(), "{curve:?}: target {}", target[0]);
            let shifted = track.value()[0];
            assert_eq!(shifted, before + delta, "{curve:?}");
            track.retarget(&curve, &[0.0], at(0.016));
            let _ = settle(&track, 0.016, 0.016, 1000, |track| {
                assert!(track.value()[0].is_finite(), "{curve:?}");
                assert!(track.velocity()[0].is_finite(), "{curve:?}");
            });
            assert_eq!(track.value()[0], 0.0, "{curve:?}");
        }
    }

    /// `NaN` until the run's end, then 1: a `cubic-bezier` with a `NaN`
    /// control point (its end is fixed by the other one).
    const NAN_UNTIL_THE_END: TimingFunction = TimingFunction::CubicBezier(0.5, f32::NAN, 0.5, 0.5);

    /// A timing function that yields `NaN` holds the value currently shown
    /// (at the run's start, on every component) and the run still ends
    /// exactly on its target at its end; forward and from a retarget
    /// mid-flight.
    #[test]
    fn an_easing_returning_nan_holds_the_value_shown() {
        // Progress in exact eighths.
        let duration = Duration::from_secs(1);
        let dt = 0.125;

        let curve = Curve::ease(NAN_UNTIL_THE_END, duration);
        let track = self::track(&curve, &[3.0, 10.0]);
        track.retarget(&curve, &[7.0, -10.0], 0);
        for frame in 1..8 {
            let _ = track.tick(at(f64::from(frame) * dt));
            assert_eq!(&track.value()[..], &[3.0, 10.0], "frame {frame}");
            assert!(!track.is_settled(), "frame {frame}");
        }
        let _ = track.tick(at(1.0));
        assert!(track.is_settled());
        assert_eq!(&track.value()[..], &[7.0, -10.0]);

        // A retarget mid-flight: the new run starts from the value shown,
        // and holds it.
        let linear = Curve::ease(TimingFunction::Linear, duration);
        let track = self::track(&linear, &[0.0]);
        track.retarget(&linear, &[100.0], 0);
        let _ = track.tick(at(0.375));
        let midway = track.value()[0];
        assert_eq!(midway, 37.5);
        let nan = Curve::ease(NAN_UNTIL_THE_END, duration);
        track.retarget(&nan, &[-100.0], at(0.375));
        for frame in 1..8 {
            let _ = track.tick(at(0.375 + f64::from(frame) * dt));
            assert_eq!(track.value()[0], midway, "frame {frame}");
        }
        let _ = track.tick(at(1.375));
        assert_eq!(track.value()[0], -100.0);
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
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(50));
        let track = track(&curve, &[0.0]);
        track.retarget(&curve, &[100.0], 0);

        let mid = track.tick(at(0.025));
        assert!(mid.animating && mid.changed && !mid.settled && mid.started.is_some());

        let last = track.tick(at(0.05));
        assert!(!last.animating, "track settled on this tick");
        assert!(last.changed, "final value was published on this tick");
        assert!(last.settled, "track came to rest");
        assert_eq!(track.value()[0], 100.0);

        let idle = track.tick(at(0.066));
        assert_eq!(idle, super::Step::default());
    }

    #[test]
    fn steps_reversal_in_track_uses_css_before_flag() {
        use crate::timing::{StepPosition, TimingFunction};

        // `steps(2, jump-end)` over 1s, alternating twice between 0 and 100.
        // Web Animations sets the before flag only outside the active
        // phase, so a reversed run in its active phase takes the right-hand
        // value at a step (directed 0.5 -> 50); only the after phase of a
        // reversed run (directed 0, going backwards) takes the left one.
        let curve = Curve::ease(
            TimingFunction::Steps {
                count: 2,
                position: StepPosition::JumpEnd,
            },
            Duration::from_secs(1),
        )
        .repeat(Repeat::times(2).alternate());
        let track = track(&curve, &[0.0]);
        track.retarget(&curve, &[100.0], 0);

        let expected = [0.0, 50.0, 50.0, 100.0, 50.0, 50.0, 0.0];
        for (quarter, want) in expected.iter().enumerate() {
            let _ = track.tick(at(0.25 * (quarter + 1) as f64));
            assert_eq!(track.value()[0], *want, "quarter {}", quarter + 1);
        }
        let _ = track.tick(at(2.0));
        assert!(track.is_settled());
        assert_eq!(track.value()[0], 0.0);
    }

    /// A negative delay starts the run part-way in.
    #[test]
    fn a_negative_delay_starts_part_way_in() {
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Delay::before(Duration::from_millis(250)));
        let track = track(&curve, &[0.0]);
        track.retarget(&curve, &[100.0], 0);
        // Exact: a quarter of 100, published at the declaration.
        assert_eq!(track.value()[0], 25.0);
        let _ = track.tick(at(0.25));
        assert_eq!(track.value()[0], 50.0);
        let _ = track.tick(at(0.75));
        assert!(track.is_settled());
    }

    /// Fill modes outside the run of a one-shot.
    #[test]
    fn fill_modes_show_the_underlying_value_where_they_do_not_reach() {
        let base = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Duration::from_millis(500));
        for (fill, during, after) in [
            (Fill::None, 7.0, 7.0),
            (Fill::Forwards, 7.0, 100.0),
            (Fill::Backwards, 0.0, 7.0),
            (Fill::Both, 0.0, 100.0),
        ] {
            let curve = base.clone().fill(fill);
            let track = track(&curve, &[7.0]);
            track.restart(&curve, &[0.0], &[100.0], 0);
            assert_eq!(track.value()[0], during, "{fill:?}: during the delay");
            let mut rest = [0.0];
            track.target_into(&mut rest);
            assert_eq!(rest[0], after, "{fill:?}: the rest is known up front");
            let _ = track.tick(at(1.0));
            // Exact: half-way through the run.
            assert_eq!(track.value()[0], 50.0, "{fill:?}: during the run");
            let _ = track.tick(at(1.5));
            assert!(track.is_settled());
            assert_eq!(track.value()[0], after, "{fill:?}: after the run");
        }
    }

    /// CSS Transitions §3 reversing shortening: back to where a
    /// running transition started, the new one takes only as long as the
    /// way already gone.
    #[test]
    fn reversing_a_transition_shortens_it() {
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(300));
        let track = track(&curve, &[0.0]);
        track.retarget(&curve, &[100.0], 0);
        let _ = track.tick(at(0.15));
        assert_eq!(track.value()[0], 50.0);
        track.retarget(&curve, &[0.0], at(0.15));
        // Half of the way went, so half the duration back.
        let _ = track.tick(at(0.225));
        assert!(
            (track.value()[0] - 25.0).abs() < 1e-4,
            "{}",
            track.value()[0]
        );
        let _ = track.tick(at(0.3));
        assert!(track.is_settled(), "150 ms back, not 300 ms");
        assert_eq!(track.value()[0], 0.0);

        // A retarget elsewhere runs the full duration.
        let track = self::track(&curve, &[0.0]);
        track.retarget(&curve, &[100.0], 0);
        let _ = track.tick(at(0.15));
        track.retarget(&curve, &[-100.0], at(0.15));
        let _ = track.tick(at(0.3));
        assert!(!track.is_settled());
    }

    /// A zero-duration curve lands on its declaration.
    #[test]
    fn an_instant_curve_lands_at_once() {
        let track = track(&Curve::INSTANT, &[0.0]);
        track.retarget(&Curve::INSTANT, &[5.0], 0);
        assert!(track.is_settled());
        assert_eq!(track.value()[0], 5.0);
        assert!(track.take_dirty(), "a frame must report it");
    }

    /// Pause holds, seek jumps, resume runs on from where it was held.
    #[test]
    fn pause_seek_and_resume() {
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));
        let track = track(&curve, &[0.0]);
        track.retarget(&curve, &[100.0], 0);
        let _ = track.tick(at(0.25));
        assert_eq!(track.pause(at(0.25)), super::PauseOutcome::Paused);
        let _ = track.tick(at(0.75));
        assert_eq!(track.value()[0], 25.0, "held while paused");
        track.seek(0.5, at(0.75));
        assert_eq!(track.value()[0], 50.0, "seek shows at once");
        assert!(track.resume(at(1.0)));
        let _ = track.tick(at(1.25));
        assert_eq!(track.value()[0], 75.0);
        // A spring seeks along its closed form.
        let spring = Curve::spring(crate::spring::SpringParams::new(
            0.0,
            Duration::from_secs(1),
        ));
        let a = self::track(&spring, &[0.0]);
        let b = self::track(&spring, &[0.0]);
        a.retarget(&spring, &[100.0], 0);
        b.retarget(&spring, &[100.0], 0);
        let _ = a.tick(at(0.1));
        let _ = a.tick(at(0.3));
        b.seek(0.3, at(0.0));
        // Exact: the same closed form at the same local time.
        assert_eq!(a.value()[0], b.value()[0]);
    }

    /// A retarget onto a delayed curve never sets `outside`: it holds the
    /// start pose during the delay (even when reversed) and, when already at
    /// target, settles cleanly with `outside == false`.
    #[test]
    fn delayed_retarget_holds_pose_without_outside() {
        let delayed = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Duration::from_secs(1))
            .repeat(Repeat::ONCE.reverse());

        // Already at target: settled immediately, not outside.
        let t = track(&delayed, &[1.0]);
        t.retarget(&delayed, &[1.0], at(0.0));
        assert!(t.is_settled());
        assert!(!t.is_outside());
        assert_eq!(t.value()[0], 1.0);

        // Mid-flight retarget onto delayed reversed curve: holds base without `outside`.
        let linear = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));
        let t = track(&linear, &[0.0]);
        t.retarget(&linear, &[1.0], at(0.0));
        let _ = t.tick(at(0.4));
        assert_eq!(t.value()[0], 0.4);
        t.retarget(&delayed, &[1.0], at(0.4));
        assert!(!t.is_settled());
        assert!(!t.is_outside());
        assert_eq!(t.value()[0], 0.4);
        let _ = t.tick(at(0.9));
        assert!(!t.is_outside());
        assert_eq!(t.value()[0], 0.4);

        // `restart_with` between equal values with `Fill::None` marks `outside`
        // consistently with `rest` (base).
        let none = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Duration::from_secs(1))
            .fill(Fill::None);
        let t = track(&none, &[7.0]);
        t.restart(&none, &[5.0], &[5.0], at(0.0));
        assert!(t.is_settled());
        assert!(t.is_outside());
        assert_eq!(t.value()[0], 7.0);
    }
}
