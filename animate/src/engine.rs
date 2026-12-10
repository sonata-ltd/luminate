//! The [`Motion`] handle and its engine.

use std::any::Any;
use std::borrow::Borrow;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use arc_swap::ArcSwap;

use iced_core::Size;
use iced_core::time::Instant;

use crate::compose::{AnimLayer, AnimationOptions, ClockLayerState, Compose, LayerKind};
use crate::interpolate::{Interpolate, InterpolateContext};
use crate::key::{MotionKey, TrackKey};
use crate::keyframes::Keyframes;
use crate::set::MotionSet;
use crate::slots::Slots;
use crate::structured::{Shared, Source, Structure};
use crate::timeline::TimelineRegistry;
use crate::track::{self, Curve, CurveKind, Nanos, PauseOutcome, Phase, Tier, Track};
use crate::transform::pose::{Start, TransformEnds};
use crate::transform::{TransformList, TransformPose};
use crate::value::{Anim, Animatable, Reading};

/// How many view builds a settled, unreferenced track survives after the
/// last one that touched it.
///
/// Counted in *builds*, not frames, because that is the unit in which a track
/// can be referenced at all: a value the view holds without binding it into a
/// widget, such as an exit fade on a row that has not left yet, is touched once per
/// `view()` and never in between. A frame-based clock collects it during any
/// idle stretch long enough (a couple of seconds of cursor movement is plenty)
/// and the animation it was holding open then starts from the wrong pose.
///
/// Two would do; three leaves room for a build that bails out early.
pub(crate) const GC_IDLE_BUILDS: u64 = 3;

/// Identifies one [`Host`] widget for the "two hosts" diagnostic.
///
/// A host is rebuilt with every `view()`, so the id changes per build; that
/// is fine, because the diagnostic asks whether two *different* hosts ticked
/// within one build.
///
/// [`Host`]: crate::widget::Host
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostId(u64);

impl HostId {
    /// Allocates the next id. Ids start at 1; `0` means "no host yet".
    pub(crate) fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// Sentinel for "no animation has started yet".
const NEVER: u64 = u64::MAX;

/// How many events the engine keeps for [`Motion::drain_events`]; past it,
/// the oldest go.
const MAX_EVENTS: usize = 1024;

/// What one [`Motion::tick`] changed, and therefore what the host must
/// invalidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct TickStatus {
    /// At least one track is still moving; another frame is needed.
    pub animating: bool,
    /// A track read during `layout` published a new value this frame, so the
    /// layout is stale. `false` while a delayed track is only holding its
    /// pose.
    ///
    /// Kept separate from `animating` so a pure transform or opacity
    /// animation does not drag a relayout along with it every frame.
    pub layout_invalid: bool,
}

/// Whether a keyed element is on screen, and how.
///
/// Used for keyed collections: an element removed from the application's data
/// cannot animate out, because the `Element` that would draw it no longer
/// exists. The application therefore keeps the item while its key reports
/// [`Presence::Exiting`], and drops it on [`Presence::Gone`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Presence {
    /// Playing its enter animation.
    Entering,
    /// Settled and on screen.
    Present,
    /// Playing its exit animation; keep rendering it.
    Exiting,
    /// Finished leaving, or never seen. Safe to drop.
    Gone,
}

/// Where a key's animation is in its life ([`Motion::play_state`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlayState {
    /// Moving (or holding its delay).
    Running,
    /// Held by [`Motion::pause`].
    Paused,
    /// At rest.
    Finished,
}

/// Something that happened to a key's animation: what CSS reports as
/// `transitionrun`, `transitionstart`, `transitionend`, `transitioncancel`
/// and `animationiteration`. Collected with [`Motion::drain_events`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct MotionEvent {
    /// The key it happened to.
    pub key: MotionKey,
    /// What happened.
    pub kind: EventKind,
    /// How long the run had been moving, its delay not included (CSS
    /// `elapsedTime`).
    pub elapsed: Duration,
}

/// What a [`MotionEvent`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EventKind {
    /// A run was declared (it may be holding a delay).
    Run,
    /// Its delay is over: it moves.
    Start,
    /// A repeat began another run.
    Iteration,
    /// It came to rest.
    End,
    /// It was stopped before it ended: retargeted mid-flight,
    /// [`cancel`](Motion::cancel)led, or replaced.
    Cancel,
}

/// The two ends of a blend driven by a progress: its progress runs from
/// `from` at 0 to `to` at 1.
struct Segment<T> {
    from: T,
    to: T,
    /// The run of the progress track these ends belong to; see
    /// [`Track::restart_with`].
    run: u64,
    /// The value where that run comes to rest: the blend at the progress
    /// track's own final value. What [`Anim::target`] reads.
    rest: T,
    /// The value outside a one-shot's run where its fill does not reach
    /// (the key's value before it).
    base: T,
    /// Interpolation context (such as colour space) used for this blend.
    cx: InterpolateContext,
}

/// A key's keyframe animation: its list and what plays it.
struct KeyframeRun<T> {
    keyframes: Keyframes<T>,
    run: u64,
    base: T,
}

/// A key's composed keyframe animation ([`Motion::animate_with`] /
/// [`TransformPose::animate`]): its list, underlying base, and options.
pub(crate) struct ComposedKeyframeRun<T> {
    pub(crate) keyframes: Keyframes<T>,
    pub(crate) run: u64,
    pub(crate) base: T,
    pub(crate) options: AnimationOptions,
}

/// The components of `value`, one slot each.
fn slots_of<T: Animatable>(value: T) -> Slots {
    let mut slots = Slots::zeroed(T::COMPONENTS);
    value.write(&mut slots);
    slots
}

/// How a declaration does not fit the track already under its key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mismatch {
    /// A value of another `Animatable` type: another number of components.
    Shape,
    /// Another meaning: a plain value against a transition's progress, or
    /// the progress of transitions of different end types (a transform
    /// against a transition, one `Interpolate` type against another).
    Kind,
}

/// Whether a declaration of `components`, with the meaning `ends` (the type
/// of a transition's ends, `None` for a plain value), fits `track`: checked
/// before anything about the track is touched, for every declaration — the
/// one check behind every mismatch, so every mismatch degrades the one way.
fn reuse_mismatch(
    track: &Track,
    components: usize,
    ends: Option<std::any::TypeId>,
) -> Option<Mismatch> {
    if track.components() != components {
        Some(Mismatch::Shape)
    } else if track.ends() != ends {
        Some(Mismatch::Kind)
    } else {
        None
    }
}

#[cfg(test)]
thread_local! {
    static ALLOW_REUSE_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Reports a key reused with a value of another shape or kind: a
/// programming error, so a debug assertion and an error in the log. In
/// release the caller then degrades as documented on [`Motion`]: the key is
/// given a fresh track of the new shape.
fn report_reuse(key: MotionKey, mismatch: Mismatch) {
    let message = match mismatch {
        Mismatch::Shape => "was reused with a different `Animatable` type",
        Mismatch::Kind => "was reused with another meaning (a plain track, or another transition)",
    };
    #[cfg(test)]
    let allowed = ALLOW_REUSE_IN_TEST.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let allowed = false;
    debug_assert!(allowed, "{key:?} {message}");
    log::error!("{key:?} {message}; it is given a fresh track");
}

/// Removes any per-key segment or structured group owned by `key`, along with
/// any structured leaf tracks still registered in `tracks`.
fn remove_segment(
    tracks: &mut HashMap<TrackKey, Arc<Track>>,
    segments: &mut HashMap<MotionKey, SegmentState>,
    key: MotionKey,
) {
    if let Some(SegmentState::Structured(old)) = segments.remove(&key) {
        old.remove_leaves(tracks);
    }
}

/// What a blend's progress needs to shorten a reversal (CSS Transitions
/// §3): the reversing-adjusted start value, the shortening factor in force,
/// and the curve as declared (the one in force may be shortened).
struct Reversal<V> {
    start: Option<V>,
    factor: f64,
    curve: Curve,
}

impl<V: PartialEq> Reversal<V> {
    /// Resets reversal state to `start` under `curve` with no shortening.
    fn reset(&mut self, start: Option<V>, curve: &Curve) {
        self.start = start;
        self.factor = 1.0;
        self.curve = curve.clone();
    }

    /// Updates reversal state for a new target and returns the curve to run
    /// (shortened when reversing a running single-iteration ease).
    ///
    /// `old` is the previous run's declared target (kept as the new reversing
    /// start when `reversing`); `settled_start` is the pose the track actually
    /// came to rest on when `!running` (which may differ from `old`, e.g.
    /// after a `Fill::None` one-shot or an even alternating repeat).
    fn advance(
        &mut self,
        curve: &Curve,
        old: V,
        settled_start: Option<V>,
        target: &V,
        running: bool,
        progress: f32,
    ) -> Curve {
        let eased_once =
            |c: &Curve| matches!(c.kind(), CurveKind::Ease { .. }) && c.repetition().is_once();
        let reversing = running
            && eased_once(curve)
            && eased_once(&self.curve)
            && self.start.as_ref() == Some(target);
        let mut run_curve = curve.clone();
        if reversing {
            let eased = f64::from(progress);
            let previous = self.factor;
            let factor = (eased * previous + 1.0 - previous).abs().clamp(0.0, 1.0);
            run_curve = run_curve.shortened(factor);
            self.factor = factor;
            self.start = Some(old);
        } else {
            self.factor = 1.0;
            self.start = if running { None } else { settled_start };
        }
        self.curve = curve.clone();
        run_curve
    }
}

/// Per-key state shared by all handles, so retargets reach earlier handles.
enum SegmentState {
    Ends {
        ends: Arc<dyn Any + Send + Sync>,
        reversal: Box<dyn Any + Send + Sync>,
    },
    Structured(Arc<dyn Source>),
}

/// How an ended-track declaration updates the track's [`Phase`].
#[derive(Clone, Copy)]
enum PhaseMode {
    /// Sets [`Phase::Present`] unconditionally (`to`, `to_with`, `transition`).
    Present,
    /// Keeps [`Phase::Entering`] while unsettled; otherwise sets [`Phase::Present`] (`enter`).
    KeepEntering,
    /// Sets [`Phase::Exiting`] (`retire`).
    Exiting,
}

impl PhaseMode {
    fn apply(self, track: &Track, keep_entering: bool) {
        match self {
            Self::Present => track.set_phase(Phase::Present),
            Self::KeepEntering => {
                if !keep_entering || track.is_settled() {
                    track.set_phase(Phase::Present);
                }
            }
            Self::Exiting => track.set_phase(Phase::Exiting),
        }
    }
}

impl SegmentState {
    fn erased(&self) -> Arc<dyn Any + Send + Sync> {
        match self {
            Self::Ends { ends, .. } => Arc::clone(ends),
            Self::Structured(group) => group.clone(),
        }
    }
}

/// The engine's clock.
///
/// Engine time advances by the real time between frames, however long (as a
/// CSS document timeline does), and stands still across idle stretches, when no frames
/// are drawn. A declaration is stamped with the engine time of the instant
/// it is made, so the first frame of a run is charged from its declaration:
/// while frames flow, the time since the last frame; after an idle stretch,
/// the first frame's own time since the first declaration.
struct Clock {
    /// The last frame's instant.
    last: Option<Instant>,
    /// Whether the last frame left anything moving: the next frame follows
    /// on from it.
    moving: bool,
    /// The first declaration since the engine went idle.
    woke: Option<Instant>,
    /// Tests: the instant declarations are stamped with, instead of now.
    declared_at: Option<Instant>,
}

struct Engine {
    tracks: Mutex<HashMap<TrackKey, Arc<Track>>>,
    segments: Mutex<HashMap<MotionKey, SegmentState>>,
    /// Monotonic id for newly created structured groups so leaves from a
    /// replaced group can never collide with its replacement's ordinals.
    next_group: AtomicU64,
    /// The build counter and the active set every track shares.
    cx: track::Context,
    clock: Mutex<Clock>,
    /// Engine time, in nanoseconds, as of the last frame. What a structured
    /// value's pending discrete switch is compared with.
    time: Arc<AtomicU64>,
    ticked: AtomicBool,
    /// The build during which the first animation started, or [`NEVER`].
    first_start_build: AtomicU64,
    warned_never_ticked: AtomicBool,
    /// The build at which [`Motion::collect`] last ran.
    last_gc_build: AtomicU64,
    /// The host that ticked last (`0` = none) and the build it ticked in.
    last_host: AtomicU64,
    last_host_build: AtomicU64,
    warned_two_hosts: AtomicBool,
    events: Mutex<VecDeque<MotionEvent>>,
    warned_events: AtomicBool,
    timelines: TimelineRegistry,
}

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `duration` in nanoseconds, saturated.
fn nanos(duration: Duration) -> Nanos {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// Appends the `Start`, `Iteration`, and `End` events produced by one public
/// track's [`track::Step`] into `out`, tagged with `(engine_time, order, phase_rank)`.
fn push_public_step_events(
    key: MotionKey,
    order: u64,
    step: track::Step,
    out: &mut Vec<(f64, u64, u8, MotionEvent)>,
) {
    if let Some(ev) = step.started {
        out.push((
            ev.engine_time,
            order,
            0,
            MotionEvent {
                key,
                kind: EventKind::Start,
                elapsed: Duration::from_secs_f64(ev.elapsed.max(0.0)),
            },
        ));
    }
    if let Some(iters) = step.iterations {
        for i in 0..iters.count.min(16) {
            let k = iters.first + u64::from(i);
            let elapsed = k as f64 * iters.period;
            out.push((
                iters.active_origin + elapsed,
                order,
                1,
                MotionEvent {
                    key,
                    kind: EventKind::Iteration,
                    elapsed: Duration::from_secs_f64(elapsed.max(0.0)),
                },
            ));
        }
    }
    if let Some(ev) = step.ended {
        out.push((
            ev.engine_time,
            order,
            2,
            MotionEvent {
                key,
                kind: EventKind::End,
                elapsed: Duration::from_secs_f64(ev.elapsed.max(0.0)),
            },
        ));
    }
}

/// A handle onto the animation engine.
///
/// Cheap to clone. Keep one in application state and clone it wherever the
/// view needs it. Every method takes `&self`, so it works from `view()`.
///
/// # Reusing a key
///
/// A key names one value, with one meaning. Declaring it again with a value
/// of another type (another number of components), or with another meaning
/// — across a plain track and a transition, or across transitions whose
/// ends are of different types ([`transition`](Self::transition) of one
/// `Interpolate` type and of another, or a transition and a
/// [`TransformList`](crate::transform::TransformList)) — is a programming
/// error: a debug assertion, and an error in the log. In release the
/// declaration is checked before the key's track is touched, and every
/// mismatch takes the one path: the key is given a fresh track, as if it
/// had never been seen. A handle on the old track keeps reading it as it
/// was, in its own meaning — that track is never ticked or retargeted
/// again. A *lookup* of another type ([`get`](Self::get)) is not an error:
/// it finds nothing.
///
/// # Time
///
/// The engine runs on one clock: every animation, discrete switch and
/// keyframe list advances by the time between frames, and a run starts at
/// the instant it was declared. Eases and springs are both functions of the
/// time since their run began, so [`pause`](Self::pause) and
/// [`seek`](Self::seek) work on either.
#[derive(Clone)]
pub struct Motion(Arc<Engine>);

impl std::fmt::Debug for Motion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut out = f.debug_struct("Motion");
        match self.0.tracks.try_lock() {
            Ok(tracks) => out.field("tracks", &tracks.len()),
            Err(_) => out.field("tracks", &"<locked>"),
        };
        out.field("build", &self.0.cx.build.load(Ordering::Relaxed))
            .finish()
    }
}

impl Default for Motion {
    fn default() -> Self {
        Self::new()
    }
}

impl Motion {
    /// Creates an engine with no tracks.
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(Engine {
            tracks: Mutex::new(HashMap::new()),
            segments: Mutex::new(HashMap::new()),
            next_group: AtomicU64::new(1),
            cx: track::Context {
                build: Arc::new(AtomicU64::new(0)),
                active: Arc::default(),
            },
            clock: Mutex::new(Clock {
                last: None,
                moving: false,
                woke: None,
                declared_at: None,
            }),
            time: Arc::new(AtomicU64::new(0)),
            ticked: AtomicBool::new(false),
            first_start_build: AtomicU64::new(NEVER),
            warned_never_ticked: AtomicBool::new(false),
            last_gc_build: AtomicU64::new(0),
            last_host: AtomicU64::new(0),
            last_host_build: AtomicU64::new(0),
            warned_two_hosts: AtomicBool::new(false),
            events: Mutex::new(VecDeque::new()),
            warned_events: AtomicBool::new(false),
            timelines: TimelineRegistry::new(),
        }))
    }

    /// The registry of named scroll and view timelines associated with this
    /// engine.
    ///
    /// Updating a [`Tier::Layout`]-marked timeline in this registry sets
    /// [`TickStatus::layout_invalid`] on the next [`tick`](Self::tick) without
    /// requesting continuous frames.
    #[must_use]
    pub fn timelines(&self) -> &TimelineRegistry {
        &self.0.timelines
    }

    fn build(&self) -> u64 {
        self.0.cx.build.load(Ordering::Relaxed)
    }

    /// The engine time of a declaration made now: see [`Clock`].
    pub(crate) fn now(&self) -> Nanos {
        let mut clock = locked(&self.0.clock);
        let at = clock.declared_at.unwrap_or_else(Instant::now);
        let time = self.0.time.load(Ordering::Relaxed);
        match clock.last {
            Some(last) if clock.moving => {
                time.saturating_add(nanos(at.saturating_duration_since(last)))
            }
            _ => {
                if clock.woke.is_none() {
                    clock.woke = Some(at);
                }
                time
            }
        }
    }

    /// Tests: stamps declarations with `at` instead of the instant they are
    /// made (`None` to go back), so that a synthetic clock is deterministic.
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn declare_at(&self, at: Option<Instant>) {
        locked(&self.0.clock).declared_at = at;
    }

    /// Remembers the build in which the first animation started, so a missing
    /// host can be reported once a few builds have passed without a frame.
    ///
    /// Forgetting to wrap the view in a [`Host`] otherwise fails silently:
    /// targets are set, nothing advances, and every animated value simply
    /// holds its first pose. Warning immediately would misfire on a message
    /// handled before the first frame (a startup task result), so the check
    /// is deferred to [`end_build`].
    ///
    /// [`Host`]: crate::widget::Host
    /// [`end_build`]: Self::end_build
    fn note_started(&self) {
        if self.0.ticked.load(Ordering::Relaxed) {
            return;
        }

        let _ = self.0.first_start_build.compare_exchange(
            NEVER,
            self.build(),
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }

    /// `true` when an animation started three or more builds ago and the
    /// engine has still never been ticked (one build is a startup task result
    /// arriving before the first frame; three is a missing host).
    pub(crate) fn never_ticked_stale(&self) -> bool {
        if self.0.ticked.load(Ordering::Relaxed) {
            return false;
        }

        let first = self.0.first_start_build.load(Ordering::Relaxed);
        first != NEVER && self.build().saturating_sub(first) > 2
    }

    /// Whether two distinct hosts have ever ticked this engine in one build.
    #[cfg(test)]
    pub(crate) fn two_hosts_seen(&self) -> bool {
        self.0.warned_two_hosts.load(Ordering::Relaxed)
    }

    fn note_host(&self, host: HostId) {
        let build = self.build();
        let previous = self.0.last_host.swap(host.0, Ordering::Relaxed);
        let previous_build = self.0.last_host_build.swap(build, Ordering::Relaxed);

        if previous != 0
            && previous != host.0
            && previous_build == build
            && !self.0.warned_two_hosts.swap(true, Ordering::Relaxed)
        {
            log::warn!(
                "two `Host` widgets ticked one `Motion` in the same view build; use exactly \
                 one host per view and one `Motion` per window"
            );
        }
    }

    /// Queues an event for [`drain_events`](Self::drain_events).
    fn emit(&self, key: MotionKey, kind: EventKind, elapsed: f64) {
        let mut events = locked(&self.0.events);
        if events.len() == MAX_EVENTS {
            let _ = events.pop_front();
            if !self.0.warned_events.swap(true, Ordering::Relaxed) {
                log::debug!(
                    "the motion event queue is full and drops its oldest events; call \
                     `Motion::drain_events` every frame, or ignore this if events are unused"
                );
            }
        }
        events.push_back(MotionEvent {
            key,
            kind,
            elapsed: Duration::from_secs_f64(elapsed.max(0.0)),
        });
    }

    /// Reports a declaration on a public track: the end of a run it
    /// interrupted, and the run it started.
    fn declared(&self, key: MotionKey, cancel_elapsed: Option<f64>, track: &Track) {
        if let Some(elapsed) = cancel_elapsed {
            self.emit(key, EventKind::Cancel, elapsed);
        }
        if track.is_moving() {
            self.emit(key, EventKind::Run, 0.0);
            self.note_started();
        }
    }

    /// The events since the last call, oldest first: what CSS reports as
    /// transition and animation events. Events are kept for public keys;
    /// a structured value ([`Target`]) reports [`EventKind::Run`],
    /// [`EventKind::Cancel`] and [`EventKind::End`] for its key as a whole.
    ///
    /// The engine keeps at most the last 1024 undrained events.
    #[must_use]
    pub fn drain_events(&self) -> Vec<MotionEvent> {
        locked(&self.0.events).drain(..).collect()
    }

    /// Looks up the plain track at `key`, creating it at `initial` if
    /// absent.
    ///
    /// Returns the track and whether this call created it.
    fn track_for(&self, key: MotionKey, curve: &Curve, initial: &[f32]) -> (Arc<Track>, bool) {
        let mut tracks = locked(&self.0.tracks);
        self.track_in(&mut tracks, None, key, curve, initial, None)
    }

    /// [`track_for`](Self::track_for) on a map the caller has locked, for
    /// a plain track or, with `ends` (the type of its ends), a transition's
    /// progress.
    ///
    /// A key whose track has another shape or meaning is reported and given
    /// a fresh track, which the returned flag says was created: the one
    /// path every mismatch takes. The old track — along with any segment
    /// state or structured leaf tracks belonging to the key — leaves the
    /// engine immediately, so it is never ticked again, and a handle that
    /// holds it keeps reading the value it had, in its own meaning.
    fn track_in(
        &self,
        tracks: &mut HashMap<TrackKey, Arc<Track>>,
        segments: Option<&mut HashMap<MotionKey, SegmentState>>,
        key: MotionKey,
        curve: &Curve,
        initial: &[f32],
        ends: Option<std::any::TypeId>,
    ) -> (Arc<Track>, bool) {
        if let Some(track) = tracks.get(&TrackKey::Public(key)) {
            match reuse_mismatch(track, initial.len(), ends) {
                None => return (Arc::clone(track), false),
                Some(mismatch) => {
                    report_reuse(key, mismatch);
                    if let Some(segments) = segments {
                        remove_segment(tracks, segments, key);
                    } else {
                        remove_segment(tracks, &mut locked(&self.0.segments), key);
                    }
                }
            }
        }

        let track = Arc::new(Track::new(
            curve,
            initial,
            ends,
            TrackKey::Public(key),
            &self.0.cx,
        ));
        let _ = tracks.insert(TrackKey::Public(key), Arc::clone(&track));
        (track, true)
    }

    /// Animates one property toward `target` with default options.
    ///
    /// Equivalent to [`to_with`](Self::to_with) with `T::Options::default()`.
    ///
    /// Idempotent: safe to call from `view()` on every rebuild. A track seen
    /// for the first time starts *at* `target` rather than animating in from
    /// nowhere. Use [`enter`] for that.
    ///
    /// Retargeting mid-flight behaves like a CSS transition: a spring keeps
    /// its velocity; an ease starts a new run from the value now, and one
    /// that goes back to where the run in progress started takes only as
    /// long as the way already gone (CSS's reversing shortening). An
    /// [`INSTANT`](Curve::INSTANT) curve lands at once (see
    /// [`set`](Self::set)).
    ///
    /// Re-declaring a key with `to` cancels a pending exit ([`retire`]) and
    /// ends an entrance ([`enter`]) for the purposes of [`presence`].
    ///
    /// The returned handle is the only thing that keeps the track alive
    /// between builds without re-declaring it: see [`Anim`] for the
    /// lifetime contract.
    ///
    /// [`enter`]: Self::enter
    /// [`retire`]: Self::retire
    /// [`presence`]: Self::presence
    ///
    /// Every [`Target`] animates through this method under any curve, but
    /// in one of two ways (see [`Target`]): plain values and structured
    /// values leaf by leaf, each leaf keeping its velocity across a
    /// retarget; [`TransformList`](crate::transform::TransformList),
    /// [`BoxShadowList`](crate::shadow::BoxShadowList) and
    /// [`TextShadowList`](crate::shadow::TextShadowList) through one progress
    /// that blends their two ends, which starts over on a retarget.
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn to<T: Target>(
        &self,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        target: T,
    ) -> Anim<T::Output> {
        self.to_with(key, curve, target, T::Options::default())
    }

    /// Animates one property toward `target` with explicit per-target
    /// `options` (such as a reference [`Size`] for [`TransformList`],
    /// [`GradientAnimation`](crate::gradient::GradientAnimation) for
    /// [`Gradient`](crate::gradient::Gradient),
    /// [`FilterAnimation`](crate::filter::FilterAnimation) for
    /// [`FilterList`](crate::filter::FilterList), or
    /// [`ColorAnimation`](crate::ColorAnimation) for
    /// [`BoxShadowList`](crate::shadow::BoxShadowList) and
    /// [`TextShadowList`](crate::shadow::TextShadowList)).
    ///
    /// See [`to`](Self::to) for the idempotency and lifetime contracts.
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn to_with<T: Target>(
        &self,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        target: T,
        options: T::Options,
    ) -> Anim<T::Output> {
        target.animate(self, key, curve.borrow(), options)
    }

    /// Jumps `key` to `value` at once, stopping any motion: a declaration
    /// under [`Curve::INSTANT`] (CSS `transition: none`). The next
    /// declaration animates from `value`.
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn set<T: Target>(&self, key: MotionKey, value: T) -> Anim<T::Output> {
        self.to(key, Curve::INSTANT, value)
    }

    /// [`to`](Self::to) for a value whose components are plain numbers.
    pub(crate) fn to_slots<T: Animatable>(
        &self,
        key: MotionKey,
        curve: &Curve,
        target: T,
    ) -> Anim<T> {
        let goal = slots_of(target);
        let (track, _) = self.track_for(key, curve, &goal);

        track.touch();
        track.set_phase(Phase::Present);
        if !track.is_declared(curve, &goal) {
            let now = self.now();
            let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
            track.retarget(curve, &goal, now);
            self.declared(key, cancel_elapsed, &track);
        }

        Anim::live(track)
    }

    /// Maximum active elapsed time across any moving leaves of `group`.
    fn max_active_elapsed(group: &dyn Source, now: Nanos) -> f64 {
        let mut max_elapsed = 0.0_f64;
        group.for_each(&mut |track| {
            if track.is_moving() {
                max_elapsed = max_elapsed.max(track.active_elapsed(now));
            }
        });
        max_elapsed
    }

    /// A handle reading a structured group through its shared state.
    fn read_structured<T: Structure>(shared: Arc<Shared<T>>) -> Anim<T::Output> {
        let read = Arc::clone(&shared);
        Anim::group(shared as Arc<dyn Source>, move |reading| {
            read.read(reading == Reading::Target)
        })
    }

    /// Animates a structured value toward `target` leaf by leaf: see
    /// [`crate::structured`]. Idempotent like [`to`](Self::to).
    pub(crate) fn structured<T: Structure>(
        &self,
        key: MotionKey,
        curve: &Curve,
        target: T,
    ) -> (Anim<T::Output>, Arc<Shared<T>>) {
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let (anchor, created) = self.track_in(
            &mut tracks,
            Some(&mut segments),
            key,
            curve,
            &[0.0],
            Some(std::any::TypeId::of::<Shared<T>>()),
        );
        let existing = (!created)
            .then(|| segments.get(&key))
            .flatten()
            .and_then(|state| state.erased().downcast::<Shared<T>>().ok());
        let (shared, changed) = if let Some(shared) = existing {
            let now = self.now();
            let cancel_elapsed = (!crate::structured::settled(&*shared))
                .then(|| Self::max_active_elapsed(&*shared, now));
            let changed = shared.update(curve, target, now, &self.0.cx, &mut tracks);
            if changed && let Some(elapsed) = cancel_elapsed {
                self.emit(key, EventKind::Cancel, elapsed);
            }
            (Arc::clone(&shared), changed)
        } else {
            let group = self.0.next_group.fetch_add(1, Ordering::Relaxed);
            let shared = Shared::create(
                key,
                group,
                curve,
                target,
                Arc::clone(&anchor),
                Arc::clone(&self.0.time),
                self.now(),
                &self.0.cx,
                &mut tracks,
            );
            let _ = segments.insert(key, SegmentState::Structured(shared.clone()));
            (shared, false)
        };
        drop(segments);
        drop(tracks);

        anchor.touch();
        anchor.set_phase(Phase::Present);
        crate::structured::touch(&*shared);
        if changed && !crate::structured::settled(&*shared) {
            self.emit(key, EventKind::Run, 0.0);
            self.note_started();
        }
        let anim = Self::read_structured(Arc::clone(&shared));
        (anim, shared)
    }

    /// [`enter`](Self::enter) for a structured value.
    pub(crate) fn enter_structured<T: Structure>(
        &self,
        key: MotionKey,
        curve: &Curve,
        from: &T,
        make_to: impl FnOnce(Option<&T>) -> T,
    ) -> Anim<T::Output> {
        let ignored_repeat = !curve.repetition().is_once();
        let curve = curve.clone().once();
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let (anchor, created) = self.track_in(
            &mut tracks,
            Some(&mut segments),
            key,
            &curve,
            &[0.0],
            Some(std::any::TypeId::of::<Shared<T>>()),
        );
        if ignored_repeat {
            anchor.warn_ignored_repeat();
        }
        let existing = (!created)
            .then(|| segments.get(&key))
            .flatten()
            .and_then(|state| state.erased().downcast::<Shared<T>>().ok());
        let (shared, changed, cancel_elapsed) = if let Some(shared) = existing {
            let now = self.now();
            let was_settled = crate::structured::is_settled(&*shared);
            let keep_entering = anchor.phase() == Phase::Entering && !was_settled;
            let cancel_elapsed = (!crate::structured::settled(&*shared))
                .then(|| Self::max_active_elapsed(&*shared, now));
            let changed = shared.update_with(&curve, make_to, now, &self.0.cx, &mut tracks);
            if !keep_entering || crate::structured::is_settled(&*shared) {
                anchor.set_phase(Phase::Present);
            }
            (Arc::clone(&shared), changed, cancel_elapsed)
        } else {
            let now = self.now();
            let group = self.0.next_group.fetch_add(1, Ordering::Relaxed);
            let to = make_to(None);
            let shared = Shared::create_entering(
                key,
                group,
                &curve,
                from,
                to,
                Arc::clone(&anchor),
                Arc::clone(&self.0.time),
                now,
                &self.0.cx,
                &mut tracks,
            );
            let _ = segments.insert(key, SegmentState::Structured(shared.clone()));
            let settled_now = crate::structured::is_settled(&*shared);
            anchor.set_phase(if settled_now {
                Phase::Present
            } else {
                Phase::Entering
            });
            (shared, true, None)
        };
        drop(segments);
        drop(tracks);

        anchor.touch();
        crate::structured::touch(&*shared);
        if changed {
            if let Some(elapsed) = cancel_elapsed {
                self.emit(key, EventKind::Cancel, elapsed);
            }
            if !crate::structured::settled(&*shared) {
                self.emit(key, EventKind::Run, 0.0);
                self.note_started();
            }
        }
        Self::read_structured(shared)
    }

    /// [`play`](Self::play) for a structured value.
    pub(crate) fn play_structured<T: Structure>(
        &self,
        key: MotionKey,
        curve: &Curve,
        make_ends: impl FnOnce(Option<&T>) -> (T, T),
    ) -> Anim<T::Output> {
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let (anchor, created) = self.track_in(
            &mut tracks,
            Some(&mut segments),
            key,
            curve,
            &[0.0],
            Some(std::any::TypeId::of::<Shared<T>>()),
        );
        let existing = (!created)
            .then(|| segments.get(&key))
            .flatten()
            .and_then(|state| state.erased().downcast::<Shared<T>>().ok());
        let (shared, cancel_elapsed, jumped) = if let Some(shared) = existing {
            let now = self.now();
            let cancel_elapsed = (!crate::structured::settled(&*shared))
                .then(|| Self::max_active_elapsed(&*shared, now));
            let jumped = shared.play_in_place(curve, make_ends, now, &self.0.cx, &mut tracks);
            (Arc::clone(&shared), cancel_elapsed, jumped)
        } else {
            let now = self.now();
            let group = self.0.next_group.fetch_add(1, Ordering::Relaxed);
            let (from, to) = make_ends(None);
            let shared = Shared::create_play(
                key,
                group,
                curve,
                &from,
                to,
                Arc::clone(&anchor),
                Arc::clone(&self.0.time),
                now,
                &self.0.cx,
                &mut tracks,
            );
            let _ = segments.insert(key, SegmentState::Structured(shared.clone()));
            (shared, None, false)
        };
        drop(segments);
        drop(tracks);

        anchor.touch();
        anchor.set_phase(Phase::Present);
        if jumped {
            anchor.mark_dirty();
        }
        crate::structured::touch(&*shared);
        if let Some(elapsed) = cancel_elapsed {
            self.emit(key, EventKind::Cancel, elapsed);
        }
        if !crate::structured::settled(&*shared) {
            self.emit(key, EventKind::Run, 0.0);
            self.note_started();
        }
        Self::read_structured(shared)
    }

    /// [`retire`](Self::retire) for a structured value.
    pub(crate) fn retire_structured<T: Structure>(
        &self,
        key: MotionKey,
        curve: &Curve,
        make_target: impl FnOnce(Option<&T>) -> T,
    ) -> Anim<T::Output> {
        let ignored_repeat = !curve.repetition().is_once();
        let curve = curve.clone().once();
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let (anchor, created) = self.track_in(
            &mut tracks,
            Some(&mut segments),
            key,
            &curve,
            &[0.0],
            Some(std::any::TypeId::of::<Shared<T>>()),
        );
        if ignored_repeat {
            anchor.warn_ignored_repeat();
        }
        let existing = (!created)
            .then(|| segments.get(&key))
            .flatten()
            .and_then(|state| state.erased().downcast::<Shared<T>>().ok());
        let (shared, changed, cancel_elapsed) = if let Some(shared) = existing {
            let now = self.now();
            let cancel_elapsed = (!crate::structured::settled(&*shared))
                .then(|| Self::max_active_elapsed(&*shared, now));
            let changed = shared.update_with(&curve, make_target, now, &self.0.cx, &mut tracks);
            (Arc::clone(&shared), changed, cancel_elapsed)
        } else {
            let group = self.0.next_group.fetch_add(1, Ordering::Relaxed);
            let target = make_target(None);
            let shared = Shared::create(
                key,
                group,
                &curve,
                target,
                Arc::clone(&anchor),
                Arc::clone(&self.0.time),
                self.now(),
                &self.0.cx,
                &mut tracks,
            );
            let _ = segments.insert(key, SegmentState::Structured(shared.clone()));
            (shared, false, None)
        };
        drop(segments);
        drop(tracks);

        anchor.touch();
        anchor.set_phase(Phase::Exiting);
        crate::structured::touch(&*shared);
        if changed {
            if let Some(elapsed) = cancel_elapsed {
                self.emit(key, EventKind::Cancel, elapsed);
            }
            if !crate::structured::settled(&*shared) {
                self.emit(key, EventKind::Run, 0.0);
                self.note_started();
            }
        }
        Self::read_structured(shared)
    }

    /// [`get`](Self::get) for a structured value.
    pub(crate) fn get_structured<T: Structure>(&self, key: MotionKey) -> Option<Anim<T::Output>> {
        let anchor = self.public(key)?;
        if anchor.ends() != Some(std::any::TypeId::of::<Shared<T>>()) {
            log::debug!("{key:?}: `get` of another type or meaning finds nothing");
            return None;
        }
        let segments = locked(&self.0.segments);
        let state = segments.get(&key)?;
        let shared = state.erased().downcast::<Shared<T>>().ok()?;
        drop(segments);
        anchor.touch();
        crate::structured::touch(&*shared);
        Some(Self::read_structured(shared))
    }

    /// Animates a whole named property set toward `target`.
    ///
    /// Each field of the set gets its own track under a key derived from
    /// `key` with [`MotionKey::salted`], and they all share `curve`, so the
    /// properties move together as one transition. Idempotent like [`to`].
    ///
    /// [`to`]: Self::to
    #[must_use = "the animated twin is what widgets read; discarding it leaves tracks nothing binds"]
    pub fn to_set<S: MotionSet>(
        &self,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        target: S,
    ) -> S::Animated {
        target.bind(self, key, curve.borrow())
    }

    /// Restarts a property at `from` and animates it to `to`, discarding any
    /// motion in progress.
    ///
    /// This is the one-shot form, the equivalent of a web
    /// `animate(el, { opacity: [0, 1] })`. Combine with [`Curve::delayed`] to
    /// stagger a sequence, and [`Curve::fill`] for what it shows outside its
    /// run. Any [`Playable`] value works, using the same underlying engine
    /// representation as [`to`] so mixing `play`, [`enter`], [`retire`],
    /// [`get`] and [`to`] on one key is always seamless.
    ///
    /// Unlike [`to`] it is **not** idempotent: every call restarts the
    /// sequence. Call it in response to the event that should trigger it,
    /// not from `view()`, where every rebuild would replay it. The handle it
    /// returns is often discarded on purpose; fetch it again in `view()` with
    /// [`get`].
    ///
    /// [`to`]: Self::to
    /// [`enter`]: Self::enter
    /// [`retire`]: Self::retire
    /// [`get`]: Self::get
    pub fn play<T: Playable>(
        &self,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        from: T,
        to: T,
    ) -> Anim<T::Output> {
        T::play(self, key, curve.borrow(), from, to)
    }

    /// [`play`](Self::play) for a plain value.
    pub(crate) fn play_slots<T: Animatable>(
        &self,
        key: MotionKey,
        curve: &Curve,
        from: T,
        to: T,
    ) -> Anim<T> {
        let (start, goal) = (slots_of(from), slots_of(to));
        let (track, _) = self.track_for(key, curve, &start);

        track.touch();
        let now = self.now();
        let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
        track.restart(curve, &start, &goal, now);
        track.set_phase(Phase::Present);
        self.declared(key, cancel_elapsed, &track);

        Anim::live(track)
    }

    /// Animates a structured value toward `target`, the way a CSS
    /// `transition` does: through a progress from 0 to 1, with the value
    /// blending its two ends itself ([`Interpolate`]).
    ///
    /// This is how a value whose blend is not per number is animated: one
    /// whose interpolation follows rules of its own. A
    /// [`TransformList`](crate::transform::TransformList) animates through
    /// [`to`](Self::to) / [`to_with`](Self::to_with) (yielding a
    /// [`TransformPose`]), since its blend also needs the box it transforms.
    ///
    /// Idempotent like [`to`]: safe to call from `view()` on every rebuild.
    /// A key seen for the first time rests at `target`. A `target` that
    /// differs from the last one starts a new transition from wherever the
    /// value is now, so an interrupted transition carries on from its
    /// current pose rather than jumping; the progress restarts at 0 under
    /// `curve`, without the velocity of the previous run (two blends have
    /// no common velocity to keep). Going back to where a running eased
    /// transition started shortens the new one as CSS does. The same
    /// `target` and `curve` again change nothing. Changing only the curve
    /// keeps the blend's two ends and retargets its progress from the
    /// current position.
    ///
    /// Every handle on the key reads the same two ends, held behind a
    /// lock-free [`ArcSwap`]: a handle obtained before a retarget — kept in
    /// a widget's state across rebuilds, say — follows the new transition
    /// from its first frame, never the old ends with the new progress. The
    /// ends are tagged with the run of the progress they belong to, so this
    /// holds even for a read on another thread racing the retarget, and two
    /// threads declaring a new key at once share one pair of ends.
    ///
    /// Reusing a key of another transition type (or of a
    /// [`TransformList`](crate::transform::TransformList)), or a key of a
    /// plain track ([`to`], [`play`], [`enter`], [`retire`]) — or the other
    /// way round — is a programming error: a debug assertion and an error in
    /// the log. In release the transition takes the key over with a fresh
    /// progress track and its ends reset to `target`; see [`Motion`]'s
    /// "Reusing a key".
    ///
    /// [`to`]: Self::to
    /// [`play`]: Self::play
    /// [`enter`]: Self::enter
    /// [`retire`]: Self::retire
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn transition<T: Interpolate + PartialEq>(
        &self,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        target: T,
    ) -> Anim<T> {
        self.transition_inner(
            key,
            curve.borrow(),
            target,
            Some(InterpolateContext::DEFAULT),
            PhaseMode::Present,
        )
    }

    /// [`transition`](Self::transition) with an explicit
    /// [`InterpolateContext`] (such as colour space for shadow lists).
    pub(crate) fn transition_with<T: Interpolate + PartialEq>(
        &self,
        key: MotionKey,
        curve: &Curve,
        target: T,
        cx: InterpolateContext,
    ) -> Anim<T> {
        self.transition_inner(key, curve, target, Some(cx), PhaseMode::Present)
    }

    fn transition_inner<T: Interpolate + PartialEq>(
        &self,
        key: MotionKey,
        curve: &Curve,
        target: T,
        cx: Option<InterpolateContext>,
        phase: PhaseMode,
    ) -> Anim<T> {
        let fresh = target.clone();
        let default_cx = cx.unwrap_or(InterpolateContext::DEFAULT);
        let (track, segment) = self.ended_track(
            key,
            curve,
            target.clone(),
            phase,
            |run| Segment {
                from: fresh.clone(),
                rest: fresh.clone(),
                base: fresh.clone(),
                to: fresh,
                run,
                cx: default_cx,
            },
            |ends: &Segment<T>, target: &T| ends.to == *target,
            |ends: &Segment<T>| ends.to.clone(),
            |ends: &Segment<T>, _progress, was_outside| {
                Some(if was_outside {
                    ends.base.clone()
                } else {
                    ends.rest.clone()
                })
            },
            |ends, rest| {
                let cx = cx.unwrap_or(ends.cx);
                Segment {
                    from: ends.from.clone(),
                    to: ends.to.clone(),
                    run: ends.run,
                    rest: ends.from.interpolate(&ends.to, rest, &cx),
                    base: ends.base.clone(),
                    cx,
                }
            },
            |ends, progress, was_outside, run, end| {
                let cx = cx.unwrap_or(ends.cx);
                let from = if was_outside {
                    ends.base.clone()
                } else {
                    ends.from.interpolate(&ends.to, progress, &ends.cx)
                };
                let rest = from.interpolate(&target, end, &cx);
                Segment {
                    base: from.clone(),
                    from,
                    to: target,
                    run,
                    rest,
                    cx,
                }
            },
        );
        Self::read_segment(track, segment)
    }

    /// A handle reading a blend's segment through its progress track.
    fn read_segment<T: Interpolate>(
        track: Arc<Track>,
        segment: Arc<ArcSwap<Segment<T>>>,
    ) -> Anim<T> {
        Anim::derived(track, move |track, reading| match reading {
            // Stored with the ends, so it is always the rest of the run
            // they belong to.
            Reading::Target => segment.load().rest.clone(),
            Reading::Value => {
                // The run, then the progress, then the ends: the ends are
                // then at least as new as the progress (see
                // `Track::restart_with`). Newer ones belong to a run whose
                // first progress this read just missed, which is 0, where
                // the blend is exactly their `from`.
                let run = track.run();
                let outside = track.is_outside();
                let progress = track.value()[0];
                let ends = segment.load();
                if ends.run > run {
                    ends.from.clone()
                } else if outside {
                    ends.base.clone()
                } else {
                    ends.from.interpolate(&ends.to, progress, &ends.cx)
                }
            }
        })
    }

    /// [`play`](Self::play) for a value that blends by a progress.
    pub(crate) fn play_blend<T: Interpolate + PartialEq>(
        &self,
        key: MotionKey,
        curve: &Curve,
        from: T,
        to: T,
    ) -> Anim<T> {
        self.play_blend_inner(key, curve, from, to, false)
    }

    fn play_blend_inner<T: Interpolate + PartialEq>(
        &self,
        key: MotionKey,
        curve: &Curve,
        from: T,
        to: T,
        transition: bool,
    ) -> Anim<T> {
        let (track, segment) = self.blend_track::<T>(key, curve, &from, transition);
        let cx = segment.load().cx;
        let base = Self::read_segment(Arc::clone(&track), Arc::clone(&segment)).get();
        let now = self.now();
        let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
        let rest_is_base = !(transition
            || curve.fill_mode().forwards()
            || (curve.repetition().is_forever() && matches!(curve.kind(), CurveKind::Ease { .. })));
        let same_ends = from == to;
        let (start, goal) = if same_ends {
            ([1.0], [1.0])
        } else {
            ([0.0], [1.0])
        };
        track.touch();
        let store_segment = |run, rest: &[f32]| {
            let rest = if rest_is_base {
                base.clone()
            } else {
                from.interpolate(&to, rest[0], &cx)
            };
            segment.store(Arc::new(Segment {
                from,
                to,
                run,
                rest,
                base,
                cx,
            }));
        };
        if transition {
            track.restart_transition_with(curve, &start, &goal, now, |_, _, run, rest| {
                store_segment(run, rest);
            });
        } else {
            track.restart_with(curve, &start, &goal, now, |_, run, rest| {
                store_segment(run, rest);
            });
        }
        track.set_phase(if transition && !track.is_settled() {
            Phase::Entering
        } else {
            Phase::Present
        });
        self.declared(key, cancel_elapsed, &track);
        Self::read_segment(track, segment)
    }

    /// The progress track and segment of a blend key, made at `initial` if
    /// absent.
    fn blend_track<T: Interpolate + PartialEq>(
        &self,
        key: MotionKey,
        curve: &Curve,
        initial: &T,
        entering: bool,
    ) -> (Arc<Track>, Arc<ArcSwap<Segment<T>>>) {
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let (track, created) = self.track_in(
            &mut tracks,
            Some(&mut segments),
            key,
            curve,
            &[1.0],
            Some(std::any::TypeId::of::<Segment<T>>()),
        );
        drop(tracks);
        let start = entering.then(|| initial.clone());
        let existing = (!created)
            .then(|| segments.get_mut(&key))
            .flatten()
            .and_then(|state| match state {
                SegmentState::Ends { ends, reversal } => {
                    let segment = Arc::clone(ends).downcast::<ArcSwap<Segment<T>>>().ok()?;
                    if let Some(rev) = reversal.downcast_mut::<Reversal<T>>() {
                        rev.start.clone_from(&start);
                        rev.factor = 1.0;
                        rev.curve = curve.clone();
                    }
                    Some(segment)
                }
                SegmentState::Structured(_) => None,
            });
        let segment = existing.unwrap_or_else(|| {
            let segment = Arc::new(ArcSwap::from_pointee(Segment {
                from: initial.clone(),
                to: initial.clone(),
                rest: initial.clone(),
                base: initial.clone(),
                run: track.run(),
                cx: InterpolateContext::DEFAULT,
            }));
            let _ = segments.insert(
                key,
                SegmentState::Ends {
                    ends: segment.clone(),
                    reversal: Box::new(Reversal::<T> {
                        start,
                        factor: 1.0,
                        curve: curve.clone(),
                    }),
                },
            );
            segment
        });
        (track, segment)
    }

    /// Plays `keyframes` on `key` under `curve` (its duration, delay,
    /// repeat and fill; its timing function eases the whole list, CSS's
    /// `linear` leaving each keyframe's own): the foundation of CSS
    /// animations.
    ///
    /// Idempotent: the same list and curve again change nothing; another
    /// list or curve starts over, as a changed `animation` does in CSS.
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn animate<T: Interpolate + PartialEq>(
        &self,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        keyframes: Keyframes<T>,
    ) -> Anim<T> {
        let curve = curve.borrow();
        let cx = InterpolateContext::DEFAULT;
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let (track, created) = self.track_in(
            &mut tracks,
            Some(&mut segments),
            key,
            curve,
            &[0.0],
            Some(std::any::TypeId::of::<KeyframeRun<T>>()),
        );
        drop(tracks);
        let existing =
            (!created)
                .then(|| segments.get(&key))
                .flatten()
                .and_then(|state| match state {
                    SegmentState::Ends { ends, reversal } => Some((
                        Arc::clone(ends)
                            .downcast::<ArcSwap<KeyframeRun<T>>>()
                            .ok()?,
                        reversal.downcast_ref::<Reversal<()>>()?.curve.clone(),
                    )),
                    SegmentState::Structured(_) => None,
                });
        let base = keyframes.at(0.0);
        let segment = match existing {
            Some((segment, declared))
                if declared == *curve && segment.load().keyframes == keyframes =>
            {
                drop(segments);
                segment
            }
            existing => {
                let prev_shown = existing.as_ref().map(|(segment, _)| {
                    let state = segment.load();
                    if track.is_outside() {
                        state.base.clone()
                    } else {
                        state
                            .keyframes
                            .sample(track.value()[0], track.before_flag(), &cx)
                    }
                });
                let segment = existing.map_or_else(
                    || {
                        Arc::new(ArcSwap::from_pointee(KeyframeRun {
                            keyframes: keyframes.clone(),
                            run: 0,
                            base: base.clone(),
                        }))
                    },
                    |(segment, _)| segment,
                );
                let _ = segments.insert(
                    key,
                    SegmentState::Ends {
                        ends: segment.clone(),
                        reversal: Box::new(Reversal::<()> {
                            start: None,
                            factor: 1.0,
                            curve: curve.clone(),
                        }),
                    },
                );
                drop(segments);
                let now = self.now();
                let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
                let base_changed = prev_shown.as_ref().is_some_and(|prev| *prev != base);
                track.restart_with(curve, &[0.0], &[1.0], now, |_, run, _| {
                    segment.store(Arc::new(KeyframeRun {
                        keyframes,
                        run,
                        base,
                    }));
                });
                if track.is_outside() && base_changed {
                    track.mark_dirty();
                }
                self.declared(key, cancel_elapsed, &track);
                segment
            }
        };
        track.touch();
        track.set_phase(Phase::Present);
        Self::read_keyframes(track, segment, cx)
    }

    fn read_keyframes<T: Interpolate>(
        track: Arc<Track>,
        segment: Arc<ArcSwap<KeyframeRun<T>>>,
        cx: InterpolateContext,
    ) -> Anim<T> {
        Anim::derived(track, move |track, reading| {
            let run = track.run();
            let outside = track.is_outside();
            let before = match reading {
                Reading::Value => track.before_flag(),
                Reading::Target => track.rest_before(),
            };
            let mut progress = [0.0];
            match reading {
                Reading::Value => track.value_into(&mut progress),
                Reading::Target => track.target_into(&mut progress),
            }
            let state = segment.load();
            if state.run > run {
                state.keyframes.sample(0.0, false, &cx)
            } else if outside && reading == Reading::Value {
                state.base.clone()
            } else {
                state.keyframes.sample(progress[0], before, &cx)
            }
        })
    }

    /// Plays `keyframes` on `key` under `curve` with Web Animations composition
    /// ([`CompositeOperation`](crate::CompositeOperation),
    /// [`IterationCompositeOperation`](crate::IterationCompositeOperation), and
    /// implicit neutral endpoints from [`Keyframes::partial`]) against `base`.
    ///
    /// Idempotent across rebuilds: the track restarts only when `curve`,
    /// `keyframes`, `options.composite`, or `options.iteration_composite`
    /// changes. Updating `base` or `options.context` alone applies in place
    /// without restarting the animation.
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn animate_with<T: Compose + PartialEq>(
        &self,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        keyframes: Keyframes<T>,
        base: T,
        options: AnimationOptions,
    ) -> Anim<T> {
        let (track, segment) =
            self.composed_keyframe_track(key, curve.borrow(), keyframes, base, options);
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
            let state = segment.load();
            if state.run > run {
                state.keyframes.sample_composed(
                    0.0,
                    false,
                    0,
                    &state.base,
                    state.options.composite,
                    state.options.iteration_composite,
                    &state.options.context,
                )
            } else if outside {
                state.base.clone()
            } else {
                state.keyframes.sample_composed(
                    progress,
                    before,
                    iteration,
                    &state.base,
                    state.options.composite,
                    state.options.iteration_composite,
                    &state.options.context,
                )
            }
        })
    }

    /// Creates or updates the shared track and [`ComposedKeyframeRun`] behind
    /// [`animate_with`](Self::animate_with) and
    /// [`TransformPose::animate`](crate::transform::TransformPose::animate).
    pub(crate) fn composed_keyframe_track<T: Compose + PartialEq>(
        &self,
        key: MotionKey,
        curve: &Curve,
        keyframes: Keyframes<T>,
        base: T,
        options: AnimationOptions,
    ) -> (Arc<Track>, Arc<ArcSwap<ComposedKeyframeRun<T>>>) {
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let (track, created) = self.track_in(
            &mut tracks,
            Some(&mut segments),
            key,
            curve,
            &[0.0],
            Some(std::any::TypeId::of::<ComposedKeyframeRun<T>>()),
        );
        drop(tracks);
        let existing =
            (!created)
                .then(|| segments.get(&key))
                .flatten()
                .and_then(|state| match state {
                    SegmentState::Ends { ends, reversal } => Some((
                        Arc::clone(ends)
                            .downcast::<ArcSwap<ComposedKeyframeRun<T>>>()
                            .ok()?,
                        reversal.downcast_ref::<Reversal<()>>()?.curve.clone(),
                    )),
                    SegmentState::Structured(_) => None,
                });
        let segment = match existing {
            Some((segment, declared))
                if declared == *curve && {
                    let current = segment.load();
                    current.keyframes == keyframes
                        && current.options.composite == options.composite
                        && current.options.iteration_composite == options.iteration_composite
                } =>
            {
                let current = segment.load();
                let base_changed = current.base != base;
                let context_changed = current.options.context != options.context;
                if base_changed || context_changed {
                    segment.store(Arc::new(ComposedKeyframeRun {
                        keyframes: current.keyframes.clone(),
                        run: current.run,
                        base,
                        options,
                    }));
                    track.mark_dirty();
                }
                drop(segments);
                segment
            }
            existing => {
                let prev_base = existing.as_ref().map(|(segment, _)| {
                    let state = segment.load();
                    state.base.clone()
                });
                let segment = existing.map_or_else(
                    || {
                        Arc::new(ArcSwap::from_pointee(ComposedKeyframeRun {
                            keyframes: keyframes.clone(),
                            run: 0,
                            base: base.clone(),
                            options,
                        }))
                    },
                    |(segment, _)| segment,
                );
                let _ = segments.insert(
                    key,
                    SegmentState::Ends {
                        ends: segment.clone(),
                        reversal: Box::new(Reversal::<()> {
                            start: None,
                            factor: 1.0,
                            curve: curve.clone(),
                        }),
                    },
                );
                drop(segments);
                let now = self.now();
                let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
                let base_changed = prev_base.as_ref().is_some_and(|prev| *prev != base);
                track.restart_with(curve, &[0.0], &[1.0], now, |_, run, _| {
                    segment.store(Arc::new(ComposedKeyframeRun {
                        keyframes,
                        run,
                        base,
                        options,
                    }));
                });
                if track.is_outside() && base_changed {
                    track.mark_dirty();
                }
                self.declared(key, cancel_elapsed, &track);
                segment
            }
        };
        track.touch();
        track.set_phase(Phase::Present);
        (track, segment)
    }

    /// Creates or updates a clock-driven [`AnimLayer::clock`] layer.
    pub(crate) fn clock_layer<T: Compose + PartialEq>(
        &self,
        key: MotionKey,
        curve: &Curve,
        keyframes: Keyframes<T>,
        options: AnimationOptions,
    ) -> AnimLayer<T> {
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let (track, created) = self.track_in(
            &mut tracks,
            Some(&mut segments),
            key,
            curve,
            &[0.0],
            Some(std::any::TypeId::of::<ClockLayerState<T>>()),
        );
        drop(tracks);
        let existing =
            (!created)
                .then(|| segments.get(&key))
                .flatten()
                .and_then(|state| match state {
                    SegmentState::Ends { ends, reversal } => Some((
                        Arc::clone(ends)
                            .downcast::<ArcSwap<ClockLayerState<T>>>()
                            .ok()?,
                        reversal.downcast_ref::<Reversal<()>>()?.curve.clone(),
                    )),
                    SegmentState::Structured(_) => None,
                });
        let segment = match existing {
            Some((segment, declared))
                if declared == *curve && {
                    let current = segment.load();
                    current.keyframes == keyframes
                        && current.options.composite == options.composite
                        && current.options.iteration_composite == options.iteration_composite
                } =>
            {
                let current = segment.load();
                if current.options.context != options.context {
                    segment.store(Arc::new(ClockLayerState {
                        keyframes: current.keyframes.clone(),
                        run: current.run,
                        options,
                    }));
                    track.mark_dirty();
                }
                drop(segments);
                segment
            }
            existing => {
                let segment = existing.map_or_else(
                    || {
                        Arc::new(ArcSwap::from_pointee(ClockLayerState {
                            keyframes: keyframes.clone(),
                            run: 0,
                            options,
                        }))
                    },
                    |(segment, _)| segment,
                );
                let _ = segments.insert(
                    key,
                    SegmentState::Ends {
                        ends: segment.clone(),
                        reversal: Box::new(Reversal::<()> {
                            start: None,
                            factor: 1.0,
                            curve: curve.clone(),
                        }),
                    },
                );
                drop(segments);
                let now = self.now();
                let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
                track.restart_with(curve, &[0.0], &[1.0], now, |_, run, _| {
                    segment.store(Arc::new(ClockLayerState {
                        keyframes,
                        run,
                        options,
                    }));
                });
                self.declared(key, cancel_elapsed, &track);
                segment
            }
        };
        track.mark_clock_layer();
        track.touch();
        track.set_phase(Phase::Present);
        AnimLayer {
            kind: LayerKind::Clock {
                track,
                segment,
                context_override: None,
            },
        }
    }

    /// Animates a transform toward `target` with optional `reference` box;
    /// invoked through [`Target`] for [`TransformList`] ([`to`](Self::to) /
    /// [`to_with`](Self::to_with)).
    pub(crate) fn transform_with(
        &self,
        key: MotionKey,
        curve: &Curve,
        target: TransformList,
        reference: Option<Size>,
    ) -> Anim<TransformPose> {
        self.transform_inner(key, curve, target, reference, PhaseMode::Present, false)
    }

    fn transform_inner(
        &self,
        key: MotionKey,
        curve: &Curve,
        target: TransformList,
        reference: Option<Size>,
        phase: PhaseMode,
        preserve_reference: bool,
    ) -> Anim<TransformPose> {
        let fresh = target.clone();
        let (track, ends) = self.ended_track(
            key,
            curve,
            target.clone(),
            phase,
            |run| TransformEnds {
                base: Start::Resolved(fresh.clone()),
                from: Start::Resolved(fresh.clone()),
                to: fresh,
                run,
                rest: 1.0,
                rest_is_base: false,
                reference,
            },
            |ends: &TransformEnds, target: &TransformList| ends.to == *target,
            |ends: &TransformEnds| ends.to.clone(),
            |ends: &TransformEnds, progress, was_outside| ends.settled_value(progress, was_outside),
            |ends, rest| TransformEnds {
                rest,
                rest_is_base: false,
                reference: if preserve_reference {
                    reference.or(ends.reference)
                } else {
                    reference
                },
                ..ends.clone()
            },
            |ends, progress, was_outside, run, rest| {
                let effective_reference = if preserve_reference {
                    reference.or(ends.reference)
                } else {
                    reference
                };
                ends.interrupted(
                    progress,
                    was_outside,
                    target,
                    run,
                    rest,
                    effective_reference,
                )
            },
        );
        Self::read_transform(track, ends)
    }

    /// A handle reading a transform transition through its progress track.
    fn read_transform(track: Arc<Track>, ends: Arc<ArcSwap<TransformEnds>>) -> Anim<TransformPose> {
        Anim::derived(track, move |track, reading| match reading {
            // Where the run comes to rest is stored with its ends: a target
            // read needs no progress at all, so it can never pair new ends
            // with another run's.
            Reading::Target => {
                let loaded = ends.load_full();
                if loaded.rest_is_base {
                    TransformPose::start(loaded.base.clone())
                } else {
                    let rest = loaded.rest;
                    TransformPose::blend(loaded, rest)
                }
            }
            // As `transition`: the run, `outside`, the progress, then the ends.
            Reading::Value => {
                let run = track.run();
                let outside = track.is_outside();
                let progress = track.value()[0];
                let loaded = ends.load_full();
                if loaded.run > run {
                    TransformPose::blend(loaded, 0.0)
                } else if outside {
                    TransformPose::start(loaded.base.clone())
                } else {
                    TransformPose::blend(loaded, progress)
                }
            }
        })
    }

    /// [`play`](Self::play) for [`TransformList`].
    pub(crate) fn play_transform(
        &self,
        key: MotionKey,
        curve: &Curve,
        from: TransformList,
        to: TransformList,
    ) -> Anim<TransformPose> {
        self.play_transform_inner(key, curve, from, to, false)
    }

    fn play_transform_inner(
        &self,
        key: MotionKey,
        curve: &Curve,
        from: TransformList,
        to: TransformList,
        transition: bool,
    ) -> Anim<TransformPose> {
        let (track, ends, created) = self.transform_track(key, curve, &from, transition);
        let prev = ends.load_full();
        let reference = prev.reference;
        let base = if created {
            Start::Resolved(from.clone())
        } else {
            prev.snapshot(track.value()[0], track.is_outside(), reference)
        };
        let now = self.now();
        let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
        let rest_is_base = !(transition
            || curve.fill_mode().forwards()
            || (curve.repetition().is_forever() && matches!(curve.kind(), CurveKind::Ease { .. })));
        let same_ends = from == to;
        let (start, goal) = if same_ends {
            ([1.0], [1.0])
        } else {
            ([0.0], [1.0])
        };
        track.touch();
        let store_ends = |run, rest: &[f32]| {
            ends.store(Arc::new(TransformEnds {
                from: Start::Resolved(from),
                to,
                base,
                run,
                rest: rest[0],
                rest_is_base,
                reference,
            }));
        };
        if transition {
            track.restart_transition_with(curve, &start, &goal, now, |_, _, run, rest| {
                store_ends(run, rest);
            });
        } else {
            track.restart_with(curve, &start, &goal, now, |_, run, rest| {
                store_ends(run, rest);
            });
        }
        track.set_phase(if transition && !track.is_settled() {
            Phase::Entering
        } else {
            Phase::Present
        });
        self.declared(key, cancel_elapsed, &track);
        Self::read_transform(track, ends)
    }

    /// The progress track and ends of a transform key, made at `initial` if
    /// absent.
    fn transform_track(
        &self,
        key: MotionKey,
        curve: &Curve,
        initial: &TransformList,
        entering: bool,
    ) -> (Arc<Track>, Arc<ArcSwap<TransformEnds>>, bool) {
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let (track, created) = self.track_in(
            &mut tracks,
            Some(&mut segments),
            key,
            curve,
            &[1.0],
            Some(std::any::TypeId::of::<TransformEnds>()),
        );
        drop(tracks);
        let start = entering.then(|| initial.clone());
        let existing = (!created)
            .then(|| segments.get_mut(&key))
            .flatten()
            .and_then(|state| match state {
                SegmentState::Ends { ends, reversal } => {
                    let segment = Arc::clone(ends).downcast::<ArcSwap<TransformEnds>>().ok()?;
                    if let Some(rev) = reversal.downcast_mut::<Reversal<TransformList>>() {
                        rev.start.clone_from(&start);
                        rev.factor = 1.0;
                        rev.curve = curve.clone();
                    }
                    Some(segment)
                }
                SegmentState::Structured(_) => None,
            });
        let ends = existing.unwrap_or_else(|| {
            let segment = Arc::new(ArcSwap::from_pointee(TransformEnds {
                base: Start::Resolved(initial.clone()),
                from: Start::Resolved(initial.clone()),
                to: initial.clone(),
                run: track.run(),
                rest: 1.0,
                rest_is_base: false,
                reference: None,
            }));
            let _ = segments.insert(
                key,
                SegmentState::Ends {
                    ends: segment.clone(),
                    reversal: Box::new(Reversal::<TransformList> {
                        start,
                        factor: 1.0,
                        curve: curve.clone(),
                    }),
                },
            );
            segment
        });
        (track, ends, created)
    }

    /// [`enter`](Self::enter) for [`TransformList`].
    pub(crate) fn enter_transform(
        &self,
        key: MotionKey,
        curve: &Curve,
        from: TransformList,
        to: TransformList,
    ) -> Anim<TransformPose> {
        let ignored_repeat = !curve.repetition().is_once();
        let curve = curve.clone().once();
        let existing_same = self
            .public(key)
            .is_some_and(|track| track.ends() == Some(std::any::TypeId::of::<TransformEnds>()));
        let anim = if existing_same {
            self.transform_inner(key, &curve, to, None, PhaseMode::KeepEntering, true)
        } else {
            self.play_transform_inner(key, &curve, from, to, true)
        };
        if ignored_repeat && let Some(track) = self.public(key) {
            track.warn_ignored_repeat();
        }
        anim
    }

    /// [`retire`](Self::retire) for [`TransformList`].
    pub(crate) fn retire_transform(
        &self,
        key: MotionKey,
        curve: &Curve,
        to: TransformList,
    ) -> Anim<TransformPose> {
        let ignored_repeat = !curve.repetition().is_once();
        let curve = curve.clone().once();
        let anim = self.transform_inner(key, &curve, to, None, PhaseMode::Exiting, true);
        if ignored_repeat && let Some(track) = self.public(key) {
            track.warn_ignored_repeat();
        }
        anim
    }

    /// [`get`](Self::get) for [`TransformList`].
    pub(crate) fn get_transform(&self, key: MotionKey) -> Option<Anim<TransformPose>> {
        let track = self.public(key)?;
        if track.ends() != Some(std::any::TypeId::of::<TransformEnds>()) {
            log::debug!("{key:?}: `get` of another type or meaning finds nothing");
            return None;
        }
        let segments = locked(&self.0.segments);
        let SegmentState::Ends { ends, .. } = segments.get(&key)? else {
            return None;
        };
        let ends = Arc::clone(ends).downcast::<ArcSwap<TransformEnds>>().ok()?;
        drop(segments);
        track.touch();
        Some(Self::read_transform(track, ends))
    }

    /// A one-component progress track for `key` and the two ends it blends,
    /// kept together: what [`transition`](Self::transition) and
    /// [`TransformList`] targets are made of.
    ///
    /// A new key gets `fresh(run)`. An existing one whose declared target
    /// (`target_of` its ends) is not `target` restarts its progress at 0
    /// under `curve`, and the ends `restart(old, progress, run, rest)` makes
    /// go out under the progress track's lock, tagged with the run that
    /// starts from them, so a reader never pairs them with the old run's
    /// progress; `rest` is the progress that run comes to rest at. Going
    /// back to where a running eased run started shortens the new run (CSS
    /// Transitions §3). A curve-only change keeps the blend and run tag,
    /// publishing its new resting progress through `with_rest`.
    #[allow(clippy::too_many_arguments)]
    fn ended_track<S: Send + Sync + 'static, V: PartialEq + Clone + Send + Sync + 'static>(
        &self,
        key: MotionKey,
        curve: &Curve,
        target: V,
        phase: PhaseMode,
        fresh: impl FnOnce(u64) -> S,
        is_target: impl Fn(&S, &V) -> bool,
        target_of: impl Fn(&S) -> V,
        settled_of: impl Fn(&S, f32, bool) -> Option<V>,
        with_rest: impl FnOnce(&S, f32) -> S,
        restart: impl FnOnce(&S, f32, bool, u64, f32) -> S,
    ) -> (Arc<Track>, Arc<ArcSwap<S>>) {
        let declared = [1.0];

        // The track and its ends are found, or made, under both locks at
        // once (in `collect`'s order), so two first declarations of a key
        // cannot each install ends of their own and leave one handle on
        // ends nothing updates. Retargets stay under the ends' lock, one at
        // a time.
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let (track, created) = self.track_in(
            &mut tracks,
            Some(&mut segments),
            key,
            curve,
            &declared,
            Some(std::any::TypeId::of::<S>()),
        );
        drop(tracks);

        let keep_entering = matches!(phase, PhaseMode::KeepEntering)
            && !created
            && track.phase() == Phase::Entering
            && !track.is_settled();

        let existing = if created {
            None
        } else {
            match segments.get_mut(&key) {
                Some(SegmentState::Ends { ends, reversal }) => Some((
                    Arc::clone(ends).downcast::<ArcSwap<S>>(),
                    reversal.downcast_mut::<Reversal<V>>(),
                )),
                _ => None,
            }
        };

        let segment = match existing {
            // `track_in` hands back an existing track only when its ends are
            // of this type: every other case was given a fresh track, and
            // fresh ends below.
            Some((Err(_), _) | (_, None)) => {
                unreachable!("{key:?}: a kept progress track with ends of another type")
            }
            Some((Ok(segment), Some(reversal))) => {
                let ends = segment.load_full();
                if !is_target(&ends, &target) || track.is_outside() {
                    let now = self.now();
                    let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
                    let (running, progress, was_outside) =
                        (!track.is_settled(), track.value()[0], track.is_outside());
                    let current = (!running || was_outside)
                        .then(|| settled_of(&ends, progress, was_outside))
                        .flatten();
                    let (start, run_curve) = if current.as_ref() == Some(&target) {
                        reversal.reset(Some(target.clone()), curve);
                        ([1.0], curve.clone())
                    } else {
                        let settled_start = (!running).then_some(current).flatten();
                        let run_curve = reversal.advance(
                            curve,
                            target_of(&ends),
                            settled_start,
                            &target,
                            running,
                            progress,
                        );
                        ([0.0], run_curve)
                    };
                    track.restart_transition_with(
                        &run_curve,
                        &start,
                        &declared,
                        now,
                        |p, outside, run, end| {
                            segment.store(Arc::new(restart(&ends, p[0], outside, run, end[0])));
                        },
                    );
                    self.declared(key, cancel_elapsed, &track);
                } else if reversal.curve != *curve || track.is_one_shot() {
                    // A changed curve (or a transition taking over an active
                    // one-shot) keeps the blend and starts its cycle at the
                    // current progress. Only its resting pose changes.
                    reversal.curve = curve.clone();
                    reversal.factor = 1.0;
                    let now = self.now();
                    let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
                    track.retarget_with(curve, &declared, now, |rest| {
                        segment.store(Arc::new(with_rest(&ends, rest[0])));
                    });
                    self.declared(key, cancel_elapsed, &track);
                }
                segment
            }
            None => {
                let segment = Arc::new(ArcSwap::from_pointee(fresh(track.run())));
                let _ = segments.insert(
                    key,
                    SegmentState::Ends {
                        ends: segment.clone(),
                        reversal: Box::new(Reversal::<V> {
                            start: Some(target),
                            factor: 1.0,
                            curve: curve.clone(),
                        }),
                    },
                );
                segment
            }
        };
        drop(segments);

        track.touch();
        phase.apply(&track, keep_entering);
        (track, segment)
    }

    /// Animates a property in the first time `key` is seen, then behaves like
    /// [`to`].
    ///
    /// This is how a newly appended list item slides and fades into place
    /// without the application tracking which items are new.
    ///
    /// "First seen" means first seen since the engine last collected the
    /// key: a key whose track settled, that no handle holds, and that no
    /// build declared for a few builds (`GC_IDLE_BUILDS`) is forgotten, and
    /// enters again when it comes back. A row of a virtual list scrolled out
    /// of view and back after that replays its entrance; keep a handle (or
    /// declare the key with [`to`] while it is out of view) to prevent it.
    ///
    /// [`to`]: Self::to
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn enter<T: Playable>(
        &self,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        from: T,
        to: T,
    ) -> Anim<T::Output> {
        T::enter(self, key, curve.borrow(), from, to)
    }

    /// [`enter`](Self::enter) for a plain value.
    pub(crate) fn enter_slots<T: Animatable>(
        &self,
        key: MotionKey,
        curve: &Curve,
        from: T,
        to: T,
    ) -> Anim<T> {
        let ignored_repeat = !curve.repetition().is_once();
        let curve = curve.clone().once();
        let (start, goal) = (slots_of(from), slots_of(to));

        let (track, created) = self.track_for(key, &curve, &start);
        if ignored_repeat {
            track.warn_ignored_repeat();
        }

        track.touch();
        let now = self.now();
        if created {
            track.set_phase(Phase::Entering);
            track.restart_transition(&curve, &start, &goal, now);
            self.declared(key, None, &track);
        } else {
            if !track.is_declared(&curve, &goal) {
                let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
                track.retarget(&curve, &goal, now);
                self.declared(key, cancel_elapsed, &track);
            }
            // A rebuild mid-entrance keeps `Entering`; only an exit is cancelled.
            if track.phase() == Phase::Exiting {
                track.set_phase(Phase::Present);
            }
        }

        Anim::live(track)
    }

    /// [`enter`](Self::enter) for a value that blends by a progress.
    pub(crate) fn enter_blend<T: Interpolate + PartialEq>(
        &self,
        key: MotionKey,
        curve: &Curve,
        from: T,
        to: T,
    ) -> Anim<T> {
        let ignored_repeat = !curve.repetition().is_once();
        let curve = curve.clone().once();
        let existing_same = self
            .public(key)
            .is_some_and(|track| track.ends() == Some(std::any::TypeId::of::<Segment<T>>()));
        let anim = if existing_same {
            self.transition_inner(key, &curve, to, None, PhaseMode::KeepEntering)
        } else {
            self.play_blend_inner(key, &curve, from, to, true)
        };
        if ignored_repeat && let Some(track) = self.public(key) {
            track.warn_ignored_repeat();
        }
        anim
    }

    /// Marks `key` as leaving and animates it toward `to`.
    ///
    /// [`presence`] reports [`Presence::Exiting`] until the animation settles,
    /// then [`Presence::Gone`]. The application must keep rendering the
    /// element until then. The engine animates values; it cannot resurrect an
    /// `Element` the view no longer builds.
    ///
    /// A key the engine has never seen is created *at* `to`, already settled,
    /// so it reports [`Presence::Gone`] at once.
    ///
    /// [`presence`]: Self::presence
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn retire<T: Playable>(
        &self,
        key: MotionKey,
        curve: impl Borrow<Curve>,
        to: T,
    ) -> Anim<T::Output> {
        T::retire(self, key, curve.borrow(), to)
    }

    /// [`retire`](Self::retire) for a plain value.
    pub(crate) fn retire_slots<T: Animatable>(
        &self,
        key: MotionKey,
        curve: &Curve,
        to: T,
    ) -> Anim<T> {
        let ignored_repeat = !curve.repetition().is_once();
        let curve = curve.clone().once();
        let goal = slots_of(to);

        let (track, _) = self.track_for(key, &curve, &goal);
        if ignored_repeat {
            track.warn_ignored_repeat();
        }

        track.touch();
        track.set_phase(Phase::Exiting);
        if !track.is_declared(&curve, &goal) {
            let now = self.now();
            let cancel_elapsed = track.is_moving().then(|| track.active_elapsed(now));
            track.retarget(&curve, &goal, now);
            self.declared(key, cancel_elapsed, &track);
        }

        Anim::live(track)
    }

    /// [`retire`](Self::retire) for a value that blends by a progress.
    pub(crate) fn retire_blend<T: Interpolate + PartialEq>(
        &self,
        key: MotionKey,
        curve: &Curve,
        to: T,
    ) -> Anim<T> {
        let ignored_repeat = !curve.repetition().is_once();
        let curve = curve.clone().once();
        let anim = self.transition_inner(key, &curve, to, None, PhaseMode::Exiting);
        if ignored_repeat && let Some(track) = self.public(key) {
            track.warn_ignored_repeat();
        }
        anim
    }

    /// The public track of `key`, if any.
    fn public(&self, key: MotionKey) -> Option<Arc<Track>> {
        locked(&self.0.tracks).get(&TrackKey::Public(key)).cloned()
    }

    /// Looks a key up without retargeting it.
    ///
    /// The `view()`-side half of a one-shot: call [`play`] from `update` in
    /// response to the triggering event, then bind the handle in `view` with
    /// `get`, which touches the track (keeping it out of the garbage
    /// collector) but never restarts it. Returns `None` for a key the engine
    /// has not seen, and for a key holding a value of another type or
    /// meaning (a lookup is not a declaration: no error).
    ///
    /// ```
    /// use iced_animate::{curves::FADE, key, Motion};
    ///
    /// let m = Motion::new();
    /// let flash = key!();
    ///
    /// // update():
    /// let _ = m.play(flash, FADE, 1.0_f32, 0.0_f32);
    ///
    /// // view(), on every rebuild:
    /// let opacity = m.get::<f32>(flash).unwrap_or_else(|| 0.0.into());
    /// assert_eq!(opacity.get(), 1.0);
    /// ```
    ///
    /// [`play`]: Self::play
    #[must_use]
    pub fn get<T: Playable>(&self, key: MotionKey) -> Option<Anim<T::Output>> {
        T::get(self, key)
    }

    /// [`get`](Self::get) for a plain value.
    pub(crate) fn get_slots<T: Animatable>(&self, key: MotionKey) -> Option<Anim<T>> {
        let tracks = locked(&self.0.tracks);
        let track = tracks.get(&TrackKey::Public(key))?;
        if let Some(mismatch) = reuse_mismatch(track, T::COMPONENTS, None) {
            log::debug!("{key:?}: `get` of another type or meaning ({mismatch:?}) finds nothing");
            return None;
        }
        track.touch();
        Some(Anim::live(Arc::clone(track)))
    }

    /// [`get`](Self::get) for a value that blends by a progress.
    pub(crate) fn get_blend<T: Interpolate>(&self, key: MotionKey) -> Option<Anim<T>> {
        let track = self.public(key)?;
        if track.ends() != Some(std::any::TypeId::of::<Segment<T>>()) {
            log::debug!("{key:?}: `get` of another type or meaning finds nothing");
            return None;
        }
        let segments = locked(&self.0.segments);
        let SegmentState::Ends { ends, .. } = segments.get(&key)? else {
            return None;
        };
        let segment = Arc::clone(ends).downcast::<ArcSwap<Segment<T>>>().ok()?;
        drop(segments);
        track.touch();
        Some(Self::read_segment(track, segment))
    }

    /// Reports whether a keyed element is entering, settled, leaving, or done.
    #[must_use]
    pub fn presence(&self, key: MotionKey) -> Presence {
        let Some(track) = self.public(key) else {
            return Presence::Gone;
        };

        track.touch();

        let settled =
            if let Some(SegmentState::Structured(group)) = locked(&self.0.segments).get(&key) {
                crate::structured::touch(&**group);
                crate::structured::is_settled(&**group)
            } else {
                track.is_settled()
            };

        match (track.phase(), settled) {
            (Phase::Exiting, true) => Presence::Gone,
            (Phase::Exiting, false) => Presence::Exiting,
            (Phase::Entering, false) => Presence::Entering,
            (Phase::Entering, true) | (Phase::Present, _) => Presence::Present,
        }
    }

    /// Every track of `key`: its public track, and a structured value's
    /// leaves.
    fn tracks_of(&self, key: MotionKey) -> Vec<Arc<Track>> {
        let tracks = locked(&self.0.tracks);
        let mut out: Vec<Arc<Track>> = tracks
            .get(&TrackKey::Public(key))
            .cloned()
            .into_iter()
            .collect();
        drop(tracks);
        if let Some(SegmentState::Structured(group)) = locked(&self.0.segments).get(&key) {
            group.for_each_leaf(&mut |track| out.push(track));
        }
        out
    }

    /// Holds `key`'s animation where it is (CSS `animation-play-state:
    /// paused`), until [`resume`](Self::resume). A paused key asks for no
    /// frames. Returns whether anything was paused (a run that had already
    /// reached its end at the current instant settles instead).
    #[allow(clippy::must_use_candidate)] // the answer is optional information
    pub fn pause(&self, key: MotionKey) -> bool {
        let now = self.now();
        let mut any = false;
        let mut tick_events: Vec<(f64, u64, u8, MotionEvent)> = Vec::new();
        let mut settled_leaf: Option<(f64, f64)> = None;

        if let Some(track) = self.public(key) {
            match track.pause(now) {
                PauseOutcome::Paused => any = true,
                PauseOutcome::Settled(step) => {
                    push_public_step_events(key, track.order(), step, &mut tick_events);
                }
                PauseOutcome::Unchanged => {}
            }
        }

        let group = locked(&self.0.segments).get(&key).and_then(|s| match s {
            SegmentState::Structured(group) => Some(Arc::clone(group)),
            SegmentState::Ends { .. } => None,
        });
        if let Some(group) = group {
            let mut leaves = Vec::new();
            group.for_each_leaf(&mut |track| leaves.push(track));
            for track in leaves {
                match track.pause(now) {
                    PauseOutcome::Paused => any = true,
                    PauseOutcome::Settled(step) => {
                        if let Some(ended) = step.ended {
                            settled_leaf = Some(match settled_leaf {
                                Some((max_time, max_elapsed)) => (
                                    max_time.max(ended.engine_time),
                                    max_elapsed.max(ended.elapsed),
                                ),
                                None => (ended.engine_time, ended.elapsed),
                            });
                        }
                    }
                    PauseOutcome::Unchanged => {}
                }
            }
            if let Some((engine_time, elapsed)) = settled_leaf {
                let mut tracks = locked(&self.0.tracks);
                let _ = group.prune(&mut tracks, now, &self.0.cx);
                drop(tracks);
                let mut all_settled = !any;
                group.for_each(&mut |track| all_settled &= track.is_settled());
                if all_settled {
                    let anchor = group.anchor();
                    if anchor.phase() == Phase::Entering {
                        anchor.set_phase(Phase::Present);
                    }
                    tick_events.push((
                        engine_time,
                        group.anchor_order(),
                        2,
                        MotionEvent {
                            key,
                            kind: EventKind::End,
                            elapsed: Duration::from_secs_f64(elapsed.max(0.0)),
                        },
                    ));
                }
            }
        }

        if !tick_events.is_empty() {
            self.flush_tick_events(tick_events);
        }
        any
    }

    /// Lets a [`pause`](Self::pause)d animation run on from where it was
    /// held. Returns whether anything was paused.
    #[allow(clippy::must_use_candidate)] // the answer is optional information
    pub fn resume(&self, key: MotionKey) -> bool {
        let now = self.now();
        let mut any = false;
        for track in self.tracks_of(key) {
            any |= track.resume(now);
        }
        if any {
            self.note_started();
        }
        any
    }

    /// Moves `key`'s animation to `time` into its run, its delay included
    /// (CSS `currentTime`), paused or not: the value there shows at once.
    /// A time past the end ends it. Works on eases and springs alike.
    /// Returns whether the key had anything running.
    #[allow(clippy::must_use_candidate)] // the answer is optional information
    pub fn seek(&self, key: MotionKey, time: Duration) -> bool {
        let now = self.now();
        let tracks = self.tracks_of(key);
        let any_running = tracks
            .iter()
            .any(|track| !track.is_settled() || track.is_paused());
        if !any_running {
            return false;
        }
        let secs = time.as_secs_f64();
        let is_structured = tracks.len() > 1;
        for (i, track) in tracks.iter().enumerate() {
            if is_structured && i == 0 {
                continue;
            }
            track.seek(secs, now);
        }
        true
    }

    /// Stops `key`'s animation at once, at the value it would come to rest
    /// at, and reports [`EventKind::Cancel`].
    ///
    /// For an [`AnimLayer::clock`](crate::AnimLayer::clock) layer with forwards
    /// fill, cancelling also applies once the layer has settled, dropping its
    /// filled effect back to the underlying base value.
    ///
    /// Returns whether an active run (or settled forwards-filling clock layer)
    /// was cancelled.
    #[allow(clippy::must_use_candidate)] // the answer is optional information
    pub fn cancel(&self, key: MotionKey) -> bool {
        let now = self.now();
        let mut elapsed: Option<f64> = None;
        for track in self.tracks_of(key) {
            if let Some(track_elapsed) = track.finish_cancelled(now) {
                elapsed = Some(elapsed.map_or(track_elapsed, |prev| prev.max(track_elapsed)));
            }
        }
        if let Some(elapsed) = elapsed {
            self.emit(key, EventKind::Cancel, elapsed);
            true
        } else {
            false
        }
    }

    /// Where `key`'s animation is: `None` for a key the engine has not seen.
    #[must_use]
    pub fn play_state(&self, key: MotionKey) -> Option<PlayState> {
        let tracks = self.tracks_of(key);
        if tracks.is_empty() {
            return None;
        }
        Some(if tracks.iter().any(|track| track.is_paused()) {
            PlayState::Paused
        } else if tracks.iter().any(|track| track.is_moving()) {
            PlayState::Running
        } else {
            PlayState::Finished
        })
    }

    /// Whether anything is moving: whether the next frame would change a
    /// value.
    #[must_use]
    pub fn is_animating(&self) -> bool {
        self.pending_status().animating
    }

    /// Advances every track to `now`.
    ///
    /// Called once per frame by [`Host`], before the event reaches the rest
    /// of the tree, so every widget reads this frame's values.
    ///
    /// The real time since the previous frame is spent, at any frame rate
    /// and however long the gap: after a stall an animation is where real
    /// time puts it, as on a CSS document timeline. After an idle
    /// stretch — no frames, because nothing moved — the first frame is
    /// charged from the first declaration since, not from the last frame. A
    /// timestamp equal to or older than the last one advances nothing.
    ///
    /// [`Host`]: crate::widget::Host
    #[must_use = "the status says whether to request a redraw and invalidate the layout"]
    pub fn tick(&self, now: Instant) -> TickStatus {
        self.tick_from(now, None)
    }

    /// [`tick`](Self::tick) as called by a [`Host`], which identifies itself
    /// so two hosts in one view can be reported.
    ///
    /// [`Host`]: crate::widget::Host
    pub(crate) fn tick_from(&self, now: Instant, host: Option<HostId>) -> TickStatus {
        if let Some(host) = host {
            self.note_host(host);
        }
        self.0.ticked.store(true, Ordering::Relaxed);

        let time = {
            let mut clock = locked(&self.0.clock);
            let spent = match (clock.last, clock.moving, clock.woke) {
                // A repeated or older timestamp advances nothing. Two redraws
                // can legitimately share an instant; it is not a diagnostic.
                (Some(previous), _, _) if now <= previous => {
                    drop(clock);
                    let mut status = self.pending_status();
                    status.layout_invalid |= self.0.timelines.take_layout_dirty();
                    locked(&self.0.clock).moving = status.animating;
                    return status;
                }
                (Some(previous), true, _) => now.saturating_duration_since(previous),
                (_, false, Some(woke)) => now.saturating_duration_since(woke),
                _ => Duration::ZERO,
            };
            clock.last = Some(now);
            clock.woke = None;
            if clock.declared_at.is_some() {
                clock.declared_at = Some(now);
            }
            let spent = nanos(spent);
            self.0.time.fetch_add(spent, Ordering::Relaxed) + spent
        };

        let keys = self.0.cx.active.take();
        let mut tracks = locked(&self.0.tracks);
        let mut status = TickStatus::default();
        let mut keep = Vec::with_capacity(keys.len());
        let mut settled_parents: HashMap<MotionKey, (f64, f64)> = HashMap::new();
        // `(engine_time, track_order, phase_rank, event)`: only allocates when
        // events actually fire during this tick.
        let mut tick_events: Vec<(f64, u64, u8, MotionEvent)> = Vec::new();

        for key in keys {
            let Some(track) = tracks.get(&key) else {
                continue;
            };
            let step = track.tick(time);
            status.animating |= step.animating;
            if step.animating {
                keep.push(key);
            }
            if step.changed {
                let layout = track.tier() == Some(Tier::Layout);
                // Unmarked reads as Paint: a redraw, never a relayout.
                status.layout_invalid |= layout;
                if layout && track.is_forever() {
                    track.warn_forever_layout();
                }
            }
            match key {
                TrackKey::Public(public) => {
                    push_public_step_events(public, track.order(), step, &mut tick_events);
                }
                TrackKey::Leaf { parent, .. } => {
                    if let Some(ended) = step.ended {
                        let _ = settled_parents
                            .entry(parent)
                            .and_modify(|(max_time, max_elapsed)| {
                                *max_time = max_time.max(ended.engine_time);
                                *max_elapsed = max_elapsed.max(ended.elapsed);
                            })
                            .or_insert((ended.engine_time, ended.elapsed));
                    }
                }
            }
        }
        self.0.cx.active.restore(keep);

        if !settled_parents.is_empty() {
            let segments = locked(&self.0.segments);
            for (parent, (engine_time, elapsed)) in settled_parents {
                if let Some(SegmentState::Structured(group)) = segments.get(&parent) {
                    let _ = group.prune(&mut tracks, time, &self.0.cx);
                    if crate::structured::is_settled(&**group) {
                        let anchor = group.anchor();
                        if anchor.phase() == Phase::Entering {
                            anchor.set_phase(Phase::Present);
                        }
                        tick_events.push((
                            engine_time,
                            group.anchor_order(),
                            2,
                            MotionEvent {
                                key: parent,
                                kind: EventKind::End,
                                elapsed: Duration::from_secs_f64(elapsed.max(0.0)),
                            },
                        ));
                    }
                }
            }
        }
        drop(tracks);

        if !tick_events.is_empty() {
            self.flush_tick_events(tick_events);
        }

        status.layout_invalid |= self.0.timelines.take_layout_dirty();
        locked(&self.0.clock).moving = status.animating;
        status
    }

    fn flush_tick_events(&self, mut tick_events: Vec<(f64, u64, u8, MotionEvent)>) {
        tick_events.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut events = locked(&self.0.events);
        for (_, _, _, event) in tick_events {
            if events.len() == MAX_EVENTS {
                let _ = events.pop_front();
                if !self.0.warned_events.swap(true, Ordering::Relaxed) {
                    log::debug!(
                        "the motion event queue is full and drops its oldest events; call \
                         `Motion::drain_events` every frame, or ignore this if events are unused"
                    );
                }
            }
            events.push_back(event);
        }
    }

    /// The status for a frame that advanced nothing: whether tracks are still
    /// waiting for frames, and whether any layout-tier track already published
    /// a new value out of a tick (a zero-delay `STEP_START`, say).
    fn pending_status(&self) -> TickStatus {
        let keys = self.0.cx.active.take();
        let tracks = locked(&self.0.tracks);
        let mut status = TickStatus::default();
        let mut keep = Vec::with_capacity(keys.len());
        for key in keys {
            let Some(track) = tracks.get(&key) else {
                continue;
            };
            if track.is_moving() {
                status.animating = true;
                keep.push(key);
            }
            if track.tier() == Some(Tier::Layout) && track.take_dirty() {
                status.layout_invalid = true;
                if track.is_forever() {
                    track.warn_forever_layout();
                }
            } else if !track.is_moving() && track.is_dirty() {
                keep.push(key);
            }
        }
        drop(tracks);
        self.0.cx.active.restore(keep);
        status
    }

    /// Records that a `view()` build has finished.
    ///
    /// This is the garbage collector's clock. It ticks per build rather than
    /// per frame because a build is the unit in which the application
    /// declares which tracks it still wants. [`Host::new`] calls it once per
    /// `view()`, so an application using the host never calls it directly;
    /// a custom host or a headless test drives the engine with `end_build`
    /// and [`collect`].
    ///
    /// [`Host::new`]: crate::widget::Host::new
    /// [`collect`]: Self::collect
    pub fn end_build(&self) {
        let _ = self.0.cx.build.fetch_add(1, Ordering::Relaxed);

        if self.never_ticked_stale() && !self.0.warned_never_ticked.swap(true, Ordering::Relaxed) {
            log::warn!(
                "an animation started several view builds ago on a `Motion` that has never been \
                 ticked; wrap the view in `Host` (`motion.host(view)`) or nothing will move"
            );
        }
    }

    /// Drops tracks that have settled, have no [`Anim`] handle referencing
    /// them, and have not been touched for a few builds (`GC_IDLE_BUILDS`).
    ///
    /// An unreferenced running track repeating [`Repeat::forever`] has no
    /// multi-build grace period: it is collected as soon as the build that
    /// touched it closes ([`end_build`]), so removing its widget stops redraws
    /// on the very next frame rather than waiting for further view rebuilds.
    ///
    /// Keys are derived from call sites and runtime data, so a long-running
    /// application would otherwise accumulate a track per element it ever
    /// showed. [`Host`] runs this once per view build; call it yourself only
    /// when driving the engine without a host.
    ///
    /// [`Repeat::forever`]: crate::Repeat::forever
    /// [`end_build`]: Self::end_build
    /// [`Host`]: crate::widget::Host
    pub fn collect(&self) {
        let build = self.build();
        let mut tracks = locked(&self.0.tracks);
        let mut segments = locked(&self.0.segments);
        let tracks_before = tracks.len();
        // A paused finite track is held, not settled: it stays. An unreferenced
        // running endless track has no widget left to read it and would keep
        // requesting frames indefinitely, so it survives only while the build
        // that touched it is still open (covering the `update()` → `view()`
        // handoff before `end_build()`).
        let active_or_recent = |track: &Track| {
            if track.is_forever() && track.is_moving() {
                build <= track.last_touched()
            } else {
                (!track.is_settled() && !track.is_forever())
                    || build.saturating_sub(track.last_touched()) < GC_IDLE_BUILDS
            }
        };
        let keep_track =
            |track: &Arc<Track>| Arc::strong_count(track) > 1 || active_or_recent(track);

        // A group owns its anchor and leaves. Release it before counting
        // track references, once no handle owns it and its tracks can go.
        segments.retain(|key, state| match state {
            SegmentState::Ends { .. } => {
                tracks.get(&TrackKey::Public(*key)).is_some_and(keep_track)
            }
            SegmentState::Structured(group) => {
                if Arc::strong_count(group) > 1 {
                    return true;
                }
                let mut any_moving_forever = false;
                let mut forever_touched_this_build = false;
                let mut any_active_or_recent = false;
                group.for_each(&mut |track| {
                    if track.is_forever() && track.is_moving() {
                        any_moving_forever = true;
                        forever_touched_this_build |= build <= track.last_touched();
                    }
                    any_active_or_recent |= active_or_recent(track);
                });
                let keep = if any_moving_forever {
                    forever_touched_this_build
                } else {
                    any_active_or_recent
                };
                if !keep {
                    group.remove_leaves(&mut tracks);
                    let _ = tracks.remove(&TrackKey::Public(*key));
                }
                keep
            }
        });
        tracks.retain(|_, track| keep_track(track));

        if tracks.len() < tracks_before {
            self.0.cx.active.retain(|key| tracks.contains_key(key));
        }
    }

    /// Runs [`collect`](Self::collect) once per view build rather than once
    /// per frame.
    pub(crate) fn gc_if_built(&self) {
        let build = self.build();
        if self.0.last_gc_build.swap(build, Ordering::Relaxed) != build {
            self.collect();
        }
    }

    /// Returns the number of live tracks. Intended for demos and diagnostics.
    #[must_use]
    pub fn track_count(&self) -> usize {
        locked(&self.0.tracks).len()
    }

    /// Returns the number of per-key segment / structured-group entries.
    #[cfg(test)]
    pub(crate) fn segment_count(&self) -> usize {
        locked(&self.0.segments).len()
    }

    /// How many tracks the next frame advances.
    #[cfg(test)]
    pub(crate) fn active_count(&self) -> usize {
        let keys = self.0.cx.active.take();
        let count = keys.len();
        self.0.cx.active.restore(keys);
        count
    }
}

/// A value [`Motion::to`] / [`Motion::to_with`] animates, in one of two
/// ways:
///
/// * **leaf by leaf**: every [`Animatable`] (its components on one track),
///   and the structured values
///   [`LengthPercentage`](crate::values::LengthPercentage),
///   [`TransformOrigin`](crate::transform::TransformOrigin),
///   [`Gradient`](crate::gradient::Gradient) and
///   [`FilterList`](crate::filter::FilterList) (one track per number). A
///   spring keeps each leaf's velocity across a retarget.
/// * **by one progress**: [`TransformList`],
///   [`BoxShadowList`](crate::shadow::BoxShadowList) and
///   [`TextShadowList`](crate::shadow::TextShadowList), whose blend is driven
///   by a single progress. A retarget starts the progress over from the pose
///   shown, without the previous velocity (as [`Motion::transition`] does for
///   any [`Interpolate`] value).
pub trait Target: Clone + 'static {
    /// What the handle reads.
    type Output: Clone + 'static;

    /// Optional per-declaration settings (defaults to `()` when none apply).
    type Options: Default;

    /// Declares the animation with `options`; see [`Motion::to_with`].
    #[doc(hidden)]
    fn animate(
        self,
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        options: Self::Options,
    ) -> Anim<Self::Output>;
}

impl<T: Animatable> Target for T {
    type Output = T;
    type Options = ();

    fn animate(self, motion: &Motion, key: MotionKey, curve: &Curve, (): ()) -> Anim<T> {
        motion.to_slots(key, curve, self)
    }
}

/// A value the one-shot methods take: [`Motion::play`], [`Motion::enter`],
/// [`Motion::retire`] and [`Motion::get`].
///
/// Every type uses the same underlying animation representation across
/// [`Target`] (`to`, `to_with`, `set`) and [`Playable`] (`play`, `enter`,
/// `retire`, `get`), so all operations interoperate seamlessly on a single
/// [`MotionKey`]:
///
/// * [`Animatable`] values run on a single multi-component track.
/// * Structured CSS values
///   ([`LengthPercentage`](crate::values::LengthPercentage),
///   [`TransformOrigin`](crate::transform::TransformOrigin),
///   [`FilterList`](crate::filter::FilterList),
///   [`Gradient`](crate::gradient::Gradient)) animate leaf by leaf on
///   structured tracks, preserving per-leaf spring velocity across retargets.
/// * [`TransformList`] blends via a box-deferred [`TransformPose`].
/// * Other [`Interpolate`] CSS values
///   ([`BoxShadowList`](crate::shadow::BoxShadowList),
///   [`TextShadowList`](crate::shadow::TextShadowList),
///   [`ClipPath`](crate::compositing::ClipPath),
///   [`MaskList`](crate::compositing::MaskList),
///   [`DashPattern`](crate::path::DashPattern),
///   [`DecorationLine`](crate::decoration::DecorationLine),
///   [`Discrete`](crate::Discrete)) blend their two ends by a progress,
///   sharing the key's [`Motion::transition`].
pub trait Playable: Interpolate + PartialEq {
    /// What the handle reads.
    type Output: Clone + 'static;

    #[doc(hidden)]
    fn play(
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        from: Self,
        to: Self,
    ) -> Anim<Self::Output>;
    #[doc(hidden)]
    fn enter(
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        from: Self,
        to: Self,
    ) -> Anim<Self::Output>;
    #[doc(hidden)]
    fn retire(motion: &Motion, key: MotionKey, curve: &Curve, to: Self) -> Anim<Self::Output>;
    #[doc(hidden)]
    fn get(motion: &Motion, key: MotionKey) -> Option<Anim<Self::Output>>;
}

impl<T: Animatable + PartialEq + Send + Sync> Playable for T {
    type Output = T;

    fn play(motion: &Motion, key: MotionKey, curve: &Curve, from: T, to: T) -> Anim<T> {
        motion.play_slots(key, curve, from, to)
    }

    fn enter(motion: &Motion, key: MotionKey, curve: &Curve, from: T, to: T) -> Anim<T> {
        motion.enter_slots(key, curve, from, to)
    }

    fn retire(motion: &Motion, key: MotionKey, curve: &Curve, to: T) -> Anim<T> {
        motion.retire_slots(key, curve, to)
    }

    fn get(motion: &Motion, key: MotionKey) -> Option<Anim<T>> {
        motion.get_slots(key)
    }
}

/// [`Playable`] through a progress, for values that are not [`Animatable`].
macro_rules! playable_by_blend {
    ($($ty:ty),* $(,)?) => {$(
        impl Playable for $ty {
            type Output = $ty;

            fn play(motion: &Motion, key: MotionKey, curve: &Curve, from: Self, to: Self) -> Anim<Self> {
                motion.play_blend(key, curve, from, to)
            }

            fn enter(motion: &Motion, key: MotionKey, curve: &Curve, from: Self, to: Self) -> Anim<Self> {
                motion.enter_blend(key, curve, from, to)
            }

            fn retire(motion: &Motion, key: MotionKey, curve: &Curve, to: Self) -> Anim<Self> {
                motion.retire_blend(key, curve, to)
            }

            fn get(motion: &Motion, key: MotionKey) -> Option<Anim<Self>> {
                motion.get_blend(key)
            }
        }
    )*};
}

playable_by_blend!(
    crate::shadow::BoxShadowList,
    crate::shadow::TextShadowList,
    crate::compositing::ClipPath,
    crate::compositing::MaskList,
    crate::path::DashPattern,
    crate::decoration::DecorationLine,
);

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use iced::time::Instant;

    use super::{GC_IDLE_BUILDS, HostId};
    use crate::testing::FrameClock;
    use crate::{Curve, Motion, Presence, SpringParams, Tier, key};

    /// A fast spring for tests; not the shipped `curves::SMOOTH`.
    const FAST: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)));

    /// AC-8: a frame advances only the tracks that move, however many rest.
    #[test]
    fn a_frame_advances_only_moving_tracks() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let resting: Vec<_> = (0..1000)
            .map(|i| m.to(crate::MotionKey::unique(), FAST, i as f32))
            .collect();
        let k = key!();
        let _ = m.to(k, FAST, 0.0_f32);
        let moving = m.to(k, FAST, 100.0_f32);
        let _ = clock.run(1);
        assert_eq!(m.active_count(), 1, "only the moving track is visited");
        let _ = clock.run_until_settled();
        assert_eq!(m.active_count(), 0);
        assert_eq!(moving.get(), 100.0);
        drop(resting);
    }

    #[test]
    fn track_settles_at_its_target() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        // First sight starts *at* the target, so move it afterwards.
        let _ = m.to(key, FAST, 0.0_f32);
        let value = m.to(key, FAST, 100.0_f32);

        assert!(value.is_animating(), "a retarget should start the track");

        let _ = clock.run(120);

        assert!(!value.is_animating(), "0.3s spring should settle within 2s");
        assert_eq!(value.get(), 100.0, "a settled track sits exactly on target");
    }

    #[test]
    fn first_sight_does_not_animate() {
        let m = Motion::new();
        let value = m.to(key!(), FAST, 42.0_f32);

        assert_eq!(value.get(), 42.0);
        assert!(
            !value.is_animating(),
            "a value seen for the first time should not fly in from zero"
        );
    }

    #[test]
    fn retargeting_the_same_value_is_a_no_op() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let _ = m.to(key, FAST, 0.0_f32);
        let _ = m.to(key, FAST, 100.0_f32);

        let _ = clock.run(8);

        let mid = m.to(key, FAST, 100.0_f32).get();

        // Re-declaring the same target on every rebuild must not restart the
        // curve, or an animation would never finish while the view is rebuilding.
        for _ in 0..8 {
            let _ = m.to(key, FAST, 100.0_f32);
        }

        let _ = clock.run(8);

        let later = m.to(key, FAST, 100.0_f32).get();

        assert!(
            later > mid,
            "repeated identical targets should keep advancing ({mid} -> {later})"
        );
    }

    #[test]
    fn retargeting_mid_flight_preserves_velocity() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let _ = m.to(key, FAST, 0.0_f32);
        let _ = m.to(key, FAST, 100.0_f32);

        let _ = clock.run(6);

        let at_reversal = m.to(key, FAST, 0.0_f32).get();
        assert!(at_reversal > 0.0, "the spring should have left the origin");

        // A reference spring that starts *at rest* from the same point.
        let fresh = Motion::new();
        let mut fresh_clock = FrameClock::new(&fresh);
        let _ = fresh.to(key, FAST, at_reversal);
        let from_rest = fresh.to(key, FAST, 0.0_f32);
        // The first tick of an engine only starts its clock; the second is the
        // one real frame.
        let _ = fresh_clock.run(2);

        let _ = clock.run(1);
        let after = m.to(key, FAST, 0.0_f32).get();

        assert!(
            after > from_rest.get(),
            "a spring reversed mid-flight keeps its outward momentum \
             ({at_reversal} -> {after}, from rest it would be {}); \
             being no higher than a restarted spring means velocity was lost",
            from_rest.get()
        );
    }

    #[test]
    fn ease_respects_its_duration() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let curve = Curve::ease(crate::TimingFunction::Linear, Duration::from_millis(500));

        let _ = m.to(key, &curve, 0.0_f32);
        let value = m.to(key, &curve, 100.0_f32);

        let _ = clock.run(16); // ~0.25s

        let halfway = value.get();
        assert!(
            (40.0..60.0).contains(&halfway),
            "a linear 500ms ease should be near half way at 250ms, got {halfway}"
        );

        let _ = clock.run(20); // past 500ms

        assert!(!value.is_animating());
        assert_eq!(value.get(), 100.0);
    }

    #[test]
    fn a_delayed_curve_holds_its_pose_first() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let curve = Curve::ease(crate::TimingFunction::Linear, Duration::from_millis(200))
            .delayed(Duration::from_millis(300));

        let _ = m.to(key, &curve, 0.0_f32);
        let value = m.to(key, &curve, 100.0_f32);

        let _ = clock.run(12); // ~0.2s, still inside the delay

        assert_eq!(value.get(), 0.0, "a delayed curve must not move early");
        assert!(value.is_animating(), "but it is still a pending animation");

        let _ = clock.run(40);

        assert_eq!(value.get(), 100.0);
    }

    #[test]
    fn layout_tier_is_reported_separately_from_paint() {
        let m = Motion::new();
        let paint = key!();
        let layout = key!();

        let _ = m.to(paint, FAST, 0.0_f32);
        let _ = m.to(layout, FAST, 0.0_f32);

        let painted = m.to(paint, FAST, 1.0_f32);
        painted.mark_tier(Tier::Paint);

        let start = Instant::now();
        let status = m.tick(start + Duration::from_millis(16));

        assert!(status.animating);
        assert!(
            !status.layout_invalid,
            "a paint-tier animation must not force a relayout every frame"
        );

        let sized = m.to(layout, FAST, 1.0_f32);
        sized.mark_tier(Tier::Layout);

        let status = m.tick(start + Duration::from_millis(32));

        assert!(
            status.layout_invalid,
            "a layout-tier animation must relayout"
        );
    }

    #[test]
    fn gc_collects_settled_tracks_but_keeps_moving_ones() {
        let m = Motion::new();

        let settled = key!();
        let moving = key!();

        let _ = m.to(settled, FAST, 1.0_f32);
        let _ = m.to(moving, FAST, 0.0_f32);
        let _ = m.to(moving, FAST, 1000.0_f32);

        assert_eq!(m.track_count(), 2);

        let mut clock = FrameClock::new(&m);

        // A few frames in, the settled track is already collectable by value but
        // not yet by age. No rebuild has dropped it from the view.
        let _ = clock.run(10);
        m.collect();
        assert_eq!(m.track_count(), 2, "recently touched tracks are kept");

        // Let the moving track finish, then rebuild the view repeatedly without
        // mentioning either key. Builds, not frames, are what age a track out.
        let _ = clock.run(200);

        for _ in 0..GC_IDLE_BUILDS {
            m.end_build();
            m.collect();
        }

        assert_eq!(
            m.track_count(),
            0,
            "both tracks have settled and the view stopped referencing them"
        );
    }

    #[test]
    fn gc_keeps_tracks_the_view_still_reads() {
        let m = Motion::new();
        let key = key!();

        // A widget reads the value during build 0, then the handle is gone.
        let value = m.to(key, FAST, 1.0_f32);
        let _ = value.get();
        drop(value);

        // The read stamps build 0 at `end_build`; the track then survives
        // fewer than `GC_IDLE_BUILDS` idle builds…
        for build in 1..GC_IDLE_BUILDS {
            m.end_build();
            m.collect();
            assert_eq!(
                m.track_count(),
                1,
                "still in the grace period at build {build}"
            );
        }

        // …and is collected once the grace period has passed.
        m.end_build();
        m.collect();
        assert_eq!(
            m.track_count(),
            0,
            "unreferenced and idle past the grace period"
        );
    }

    #[test]
    fn presence_follows_the_enter_and_exit_lifecycle() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        assert_eq!(m.presence(key), Presence::Gone, "an unseen key is Gone");

        let _ = m.enter(key, FAST, 0.0_f32, 1.0_f32);
        assert_eq!(m.presence(key), Presence::Entering);

        let _ = clock.run(120);
        assert_eq!(m.presence(key), Presence::Present);

        let _ = m.retire(key, FAST, 0.0_f32);
        assert_eq!(m.presence(key), Presence::Exiting);

        let _ = clock.run(120);
        assert_eq!(
            m.presence(key),
            Presence::Gone,
            "a settled exit frees the application to drop the item"
        );
    }

    #[test]
    fn enter_only_replays_on_first_sight() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let value = m.enter(key, FAST, 0.0_f32, 100.0_f32);
        let _ = clock.run(120);
        assert_eq!(value.get(), 100.0);

        // A rebuild re-declares the same enter; it must not snap back to 0.
        let value = m.enter(key, FAST, 0.0_f32, 100.0_f32);
        assert_eq!(value.get(), 100.0, "enter must not replay on every rebuild");
    }

    #[test]
    fn a_composite_tier_animation_never_invalidates_the_layout() {
        // Opacity is consumed by the compositor, so a fade must cost a redraw and
        // nothing more. It does not run layout or record the cached texture again.
        let m = Motion::new();
        let key = key!();

        let _ = m.to(key, FAST, 1.0_f32);
        let fade = m.to(key, FAST, 0.0_f32);

        fade.mark_tier(Tier::Composite);

        let start = Instant::now();
        let status = m.tick(start + Duration::from_millis(16));

        assert!(status.animating, "the fade still needs frames");
        assert!(
            !status.layout_invalid,
            "a fade must not drag a relayout along with it"
        );
    }

    #[test]
    fn a_track_only_the_view_references_survives_idle_frames() {
        let m = Motion::new();
        let key = key!();

        // One view build. The track exists, but nothing binds it into a widget.
        // The view holds it for a state it is not currently in (an exit fade on a
        // row that is still present, say), so no `layout` or `draw` reads it.
        m.end_build();
        let _ = m.to(key, FAST, 1.0_f32);
        m.end_build();

        // The window keeps redrawing anyway: the cursor moves over it, a
        // neighbouring animation runs. None of that rebuilds the view.
        let mut clock = FrameClock::new(&m);
        for _ in 0..300 {
            let _ = clock.run(1);
            m.collect();
        }

        assert_eq!(
            m.track_count(),
            1,
            "the view still references this track; only a rebuild without it may collect it"
        );
    }

    #[test]
    fn an_exit_animates_after_the_view_has_been_idle() {
        let m = Motion::new();
        let fade = key!();

        // The row is on screen and opaque.
        m.end_build();
        let _ = m.to(fade, FAST, 1.0_f32);
        m.end_build();

        // Long idle with no rebuild.
        let mut clock = FrameClock::new(&m);
        for _ in 0..300 {
            let _ = clock.run(1);
            m.collect();
        }

        // Now the user removes the row.
        let value = m.retire(fade, FAST, 0.0_f32);

        assert_eq!(
            m.presence(fade),
            Presence::Exiting,
            "a collected track would be recreated already sitting on its exit \
             value, and the row would blink out instead of fading"
        );
        assert_eq!(value.get(), 1.0, "the exit starts from the pose it had");
    }

    #[test]
    fn a_retired_key_can_come_back() {
        let m = Motion::new();
        let key = key!();
        let mut clock = FrameClock::new(&m);
        let _ = m.enter(key, FAST, 0.0_f32, 1.0_f32);
        let _ = clock.run(120);
        assert_eq!(m.presence(key), Presence::Present);

        let _ = m.retire(key, FAST, 0.0_f32);
        assert_eq!(m.presence(key), Presence::Exiting);

        // Undo: the application re-declares the key with `to`.
        let _ = m.to(key, FAST, 1.0_f32);
        assert_eq!(
            m.presence(key),
            Presence::Present,
            "re-declaring cancels the exit"
        );
        let _ = clock.run(120);
        assert_eq!(m.presence(key), Presence::Present);
    }

    #[test]
    fn changing_spring_params_mid_flight_keeps_velocity() {
        let m = Motion::new();
        let key = key!();
        let mut clock = FrameClock::new(&m);
        let slow = Curve::spring(SpringParams::new(0.0, Duration::from_millis(600)));
        let fast = Curve::spring(SpringParams::new(0.0, Duration::from_millis(200)));

        let _ = m.to(key, &slow, 0.0_f32);
        let _ = m.to(key, &slow, 100.0_f32);
        let _ = clock.run(6);
        let before = m.to(key, &slow, 100.0_f32).get();
        assert!(before > 0.0 && before < 100.0);

        // Same target, different tuning: must not snap velocity to zero.
        let retuned = m.to(key, fast, 100.0_f32);
        let _ = clock.run(1);
        let after = retuned.get();
        assert!(
            after > before,
            "the value kept moving toward the target: {before} -> {after}"
        );
    }

    #[test]
    fn a_backwards_timestamp_does_not_rewind_the_clock() {
        let m = Motion::new();
        let start = Instant::now();
        m.declare_at(Some(start));
        let key = key!();
        let _ = m.to(key, FAST, 0.0_f32);
        let value = m.to(key, FAST, 100.0_f32);

        let _ = m.tick(start);
        let _ = m.tick(start + Duration::from_millis(16));
        let after_one_frame = value.get();
        // An older timestamp must be ignored, not stored…
        let _ = m.tick(start);
        assert_eq!(value.get(), after_one_frame);
        // …so the next real frame is a normal 16 ms step, not a 32 ms jump.
        let _ = m.tick(start + Duration::from_millis(32));
        let after_two = value.get();
        let m2 = Motion::new();
        m2.declare_at(Some(start));
        let _ = m2.to(key, FAST, 0.0_f32);
        let reference = m2.to(key, FAST, 100.0_f32);
        let _ = m2.tick(start);
        let _ = m2.tick(start + Duration::from_millis(16));
        let _ = m2.tick(start + Duration::from_millis(32));
        assert!((after_two - reference.get()).abs() < 1e-3);
    }

    #[test]
    fn a_rebuild_during_an_enter_keeps_reporting_entering() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let _ = m.enter(key, FAST, 0.0_f32, 1.0_f32);
        let _ = clock.run(3);
        assert_eq!(m.presence(key), Presence::Entering);
        let _ = m.enter(key, FAST, 0.0_f32, 1.0_f32); // view rebuilt
        assert_eq!(
            m.presence(key),
            Presence::Entering,
            "a rebuild does not end the entrance"
        );
        let _ = clock.run(120);
        assert_eq!(m.presence(key), Presence::Present);
    }

    #[test]
    fn play_restarts_the_sequence_on_every_call() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let value = m.play(key, FAST, 0.0_f32, 100.0_f32);
        let _ = clock.run(10);
        assert!(value.get() > 0.0);
        let _ = m.play(key, FAST, 0.0_f32, 100.0_f32);
        assert_eq!(value.get(), 0.0, "restarted from `from`");
    }

    /// The check every declaration passes before a track is touched: a
    /// track is only ever handed declarations of its own shape and kind.
    #[test]
    fn a_declaration_is_checked_against_its_track_before_anything_is_touched() {
        use super::{Mismatch, reuse_mismatch};
        use crate::track::Track;
        use std::any::TypeId;
        let (scalar, list) = (Some(TypeId::of::<f32>()), Some(TypeId::of::<String>()));
        let pair = Track::new(
            &FAST,
            &[1.0, 2.0],
            None,
            crate::key::TrackKey::Public(key!()),
            &crate::track::Context::detached(),
        );
        assert_eq!(reuse_mismatch(&pair, 2, None), None);
        assert_eq!(reuse_mismatch(&pair, 1, None), Some(Mismatch::Shape));
        assert_eq!(reuse_mismatch(&pair, 2, scalar), Some(Mismatch::Kind));
        let progress = Track::new(
            &FAST,
            &[0.0],
            scalar,
            crate::key::TrackKey::Public(key!()),
            &crate::track::Context::detached(),
        );
        assert_eq!(reuse_mismatch(&progress, 1, scalar), None);
        assert_eq!(reuse_mismatch(&progress, 1, None), Some(Mismatch::Kind));
        // The progress of transitions of different end types.
        assert_eq!(reuse_mismatch(&progress, 1, list), Some(Mismatch::Kind));
    }

    /// A key reused with a value of
    /// another shape is reported and then degrades as documented — the key
    /// is given a fresh track of the new shape — on every path, and nothing
    /// panics, then or on any later frame.
    #[cfg(not(debug_assertions))]
    mod reuse_in_release {
        use std::time::Duration;

        use iced_core::Size;

        use crate::testing::FrameClock;
        use crate::{Curve, Motion, TimingFunction, key};

        const LINEAR: Curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));

        fn declare_size(m: &Motion, k: crate::MotionKey) {
            let _ = m.to(k, LINEAR, Size::new(1.0, 2.0));
            let _ = m.to(k, LINEAR, Size::new(3.0, 4.0));
        }

        #[test]
        fn to() {
            let (m, k) = (Motion::new(), key!());
            let mut clock = FrameClock::new(&m);
            declare_size(&m, k);
            let value = m.to(k, LINEAR, 5.0_f32);
            let _ = clock.run_until_settled();
            assert_eq!(value.get(), 5.0);
        }

        #[test]
        fn enter_and_retire() {
            let (m, k) = (Motion::new(), key!());
            let mut clock = FrameClock::new(&m);
            declare_size(&m, k);
            let entered = m.enter(k, LINEAR, 0.0_f32, 5.0_f32);
            let _ = clock.run(2);
            let retired = m.retire(k, LINEAR, Size::new(0.0, 0.0));
            let _ = clock.run_until_settled();
            let _ = (entered.get(), retired.get());
        }

        #[test]
        fn play() {
            let (m, k) = (Motion::new(), key!());
            let mut clock = FrameClock::new(&m);
            declare_size(&m, k);
            let value = m.play(k, LINEAR, 0.0_f32, 5.0_f32);
            let _ = clock.run_until_settled();
            assert_eq!(value.get(), 5.0);
        }

        #[test]
        fn get() {
            let (m, k) = (Motion::new(), key!());
            let mut clock = FrameClock::new(&m);
            declare_size(&m, k);
            assert!(
                m.get::<f32>(k).is_none(),
                "a value of another shape is not this one"
            );
            let _ = clock.run_until_settled();
        }

        /// A one-number structured value for the transition branches.
        #[derive(Debug, Clone, Copy, PartialEq)]
        struct Scalar(f32);

        impl crate::Interpolate for Scalar {
            fn interpolate(&self, to: &Self, t: f32, _: &crate::InterpolateContext) -> Self {
                Self(self.0 + (to.0 - self.0) * t)
            }
        }

        /// Another, of another type.
        #[derive(Debug, Clone, Copy, PartialEq)]
        struct Other(f32);

        impl crate::Interpolate for Other {
            fn interpolate(&self, to: &Self, t: f32, _: &crate::InterpolateContext) -> Self {
                Self(self.0 + (to.0 - self.0) * t)
            }
        }

        /// A transition replaced by one of another
        /// endpoint type gets a fresh progress track, and the old handle
        /// keeps its own value, whatever the new transition does.
        #[test]
        fn a_transition_of_another_endpoint_type_gets_a_fresh_track() {
            use crate::transform::TransformList;
            let (m, k) = (Motion::new(), key!());
            let mut clock = FrameClock::new(&m);
            let _ = m.transition(k, LINEAR, Scalar(0.0));
            let old = m.transition(k, LINEAR, Scalar(100.0));
            let _ = clock.run(2);
            let before = old.get();
            assert!(before.0 > 0.0 && before.0 < 100.0, "{before:?}");
            let turn = |d: f32| TransformList::new().rotate(iced_core::Degrees(d));
            let _ = m.to(k, LINEAR, turn(10.0));
            let _ = m.to(k, LINEAR, turn(80.0));
            let _ = clock.run(3);
            assert_eq!(
                old.get(),
                before,
                "the old handle never sees the new transition"
            );
        }

        /// Each other mismatch branch, through the same path: plain to
        /// transition, transition to plain, one transition type to another,
        /// transform to transition. The old handle keeps its value; the new
        /// declaration works; nothing panics.
        #[test]
        fn every_mismatch_branch_gives_a_fresh_track() {
            use crate::transform::TransformList;
            let turn = |d: f32| TransformList::new().rotate(iced_core::Degrees(d));

            let (m, k) = (Motion::new(), key!());
            let mut clock = FrameClock::new(&m);
            let _ = m.to(k, LINEAR, 0.0_f32);
            let plain = m.to(k, LINEAR, 50.0_f32);
            let _ = clock.run(2);
            let kept = plain.get();
            let _ = m.transition(k, LINEAR, Scalar(1.0));
            let new = m.transition(k, LINEAR, Scalar(2.0));
            let _ = clock.run_until_settled();
            assert_eq!(plain.get(), kept);
            assert_eq!(new.get(), Scalar(2.0));

            let (m, k) = (Motion::new(), key!());
            let mut clock = FrameClock::new(&m);
            let _ = m.transition(k, LINEAR, Scalar(0.0));
            let progress = m.transition(k, LINEAR, Scalar(10.0));
            let _ = clock.run(2);
            let kept = progress.get();
            let plain = m.to(k, LINEAR, 7.0_f32);
            let _ = m.to(k, LINEAR, 9.0_f32);
            let _ = clock.run_until_settled();
            assert_eq!(progress.get(), kept);
            assert_eq!(plain.get(), 9.0, "the fresh track is the key's now");

            let (m, k) = (Motion::new(), key!());
            let mut clock = FrameClock::new(&m);
            let _ = m.transition(k, LINEAR, Scalar(0.0));
            let scalar = m.transition(k, LINEAR, Scalar(10.0));
            let _ = clock.run(2);
            let kept = scalar.get();
            let _ = m.transition(k, LINEAR, Other(1.0));
            let other = m.transition(k, LINEAR, Other(3.0));
            let _ = clock.run_until_settled();
            assert_eq!(scalar.get(), kept);
            assert_eq!(other.get(), Other(3.0));

            let (m, k) = (Motion::new(), key!());
            let mut clock = FrameClock::new(&m);
            let _ = m.to(k, LINEAR, turn(0.0));
            let transform = m.to(k, LINEAR, turn(90.0));
            let _ = clock.run(2);
            let kept = transform.get().resolve(Size::new(1.0, 1.0));
            let _ = m.transition(k, LINEAR, Scalar(1.0));
            let _ = m.transition(k, LINEAR, Scalar(4.0));
            let _ = clock.run_until_settled();
            assert_eq!(transform.get().resolve(Size::new(1.0, 1.0)), kept);
        }

        #[test]
        fn transition_and_transform() {
            use crate::transform::TransformList;
            let (m, k) = (Motion::new(), key!());
            let mut clock = FrameClock::new(&m);
            declare_size(&m, k);
            let list = TransformList::new().rotate(iced_core::Degrees(5.0));
            let value = m.to(k, LINEAR, list.clone());
            let _ = clock.run_until_settled();
            assert_eq!(value.get().resolve(Size::new(1.0, 1.0)), list);
            // And back to a plain value of yet another shape.
            let plain = m.to(k, LINEAR, 7.0_f32);
            let _ = clock.run_until_settled();
            assert_eq!(plain.get(), 7.0);
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "different `Animatable` type")]
    fn reusing_a_key_with_another_type_is_caught() {
        let m = Motion::new();
        let key = key!();
        let _ = m.to(key, FAST, 1.0_f32);
        let _ = m.to(key, FAST, iced::Color::BLACK);
    }

    #[test]
    fn switching_curve_family_mid_flight_keeps_the_value_continuous() {
        use crate::curves::FADE;
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let _ = m.to(key, FAST, 0.0_f32);
        let _ = m.to(key, FAST, 100.0_f32);
        let _ = clock.run(6);
        let before = m.to(key, FAST, 100.0_f32).get();
        // Same target, ease instead of spring: rebuilt from the current value.
        let value = m.to(key, FADE, 100.0_f32);
        assert!((value.get() - before).abs() < 1e-3, "no jump at the switch");
        let _ = clock.run(1);
        assert!(value.get() > before && value.get() < 100.0);
    }

    #[test]
    fn retiring_an_unseen_key_is_immediately_gone() {
        let m = Motion::new();
        let key = key!();

        let value = m.retire(key, FAST, 0.0_f32);

        assert_eq!(
            value.get(),
            0.0,
            "an unseen key is created at its exit pose"
        );
        assert!(!value.is_animating());
        assert_eq!(m.presence(key), Presence::Gone);
    }

    #[test]
    fn redeclaring_with_to_ends_an_entrance() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let _ = m.enter(key, FAST, 0.0_f32, 1.0_f32);
        let _ = clock.run(3);
        assert_eq!(m.presence(key), Presence::Entering);

        let _ = m.to(key, FAST, 1.0_f32);
        assert_eq!(
            m.presence(key),
            Presence::Present,
            "`to` cancels an entrance for the purposes of `presence`"
        );
    }

    /// In a debug build a non-finite target is a caught programming error.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "must be finite")]
    fn a_non_finite_target_is_caught_in_debug() {
        let m = Motion::new();
        let key = key!();
        let _ = m.to(key, FAST, 10.0_f32);
        let _ = m.to(key, FAST, f32::NAN);
    }

    /// In a release build a bad division in application code must degrade to
    /// "the value stays where it is", never to a track that spins forever.
    #[cfg(not(debug_assertions))]
    #[test]
    fn a_non_finite_target_is_replaced_and_the_track_settles() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let _ = m.to(key, FAST, 10.0_f32);
        let value = m.to(key, FAST, f32::NAN);

        assert_eq!(value.get(), 10.0, "the current value stands in for NaN");
        assert!(!value.is_animating());
        assert!(clock.run_until_settled() < 3);

        let played = m.play(key, FAST, f32::INFINITY, 20.0_f32);
        assert_eq!(played.get(), 10.0, "`from` falls back to the current value");
        let frames = clock.run_until_settled();
        assert!(frames < 200, "settles normally: {frames}");
        assert_eq!(played.get(), 20.0);
    }

    #[test]
    fn a_held_handle_keeps_its_track_alive_and_driven() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        // A widget stores the handle in its `tree::State` and never re-declares
        // the key; the view rebuilds idly many times.
        let held = m.to(key, FAST, 1.0_f32);
        for _ in 0..(GC_IDLE_BUILDS * 3) {
            m.end_build();
            m.collect();
        }
        assert_eq!(m.track_count(), 1, "a referenced track is never collected");

        // The next retarget must animate from the held pose, not restart.
        let again = m.to(key, FAST, 0.0_f32);
        assert!(again.is_animating());
        let _ = clock.run(3);
        let mid = held.get();
        assert!(
            mid > 0.0 && mid < 1.0,
            "the old handle follows the same track: {mid}"
        );

        drop(held);
        drop(again);
        let _ = clock.run_until_settled();
        for _ in 0..GC_IDLE_BUILDS {
            m.end_build();
            m.collect();
        }
        assert_eq!(
            m.track_count(),
            0,
            "unreferenced, settled and idle: collected"
        );
    }

    #[test]
    fn a_holding_delay_does_not_invalidate_the_layout() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let curve = FAST.delayed(Duration::from_millis(300));

        let _ = m.to(key, &curve, 0.0_f32);
        let value = m.to(key, &curve, 100.0_f32);
        value.mark_tier(Tier::Layout);

        let _ = clock.run(1); // starts the clock
        let holding = clock.run(1);
        assert!(holding.animating, "still waiting for the delay");
        assert!(
            !holding.layout_invalid,
            "nothing moved, so nothing to relayout"
        );

        let _ = clock.run(20); // past the 300 ms delay
        let moving = clock.run(1);
        assert!(moving.animating && moving.layout_invalid);
    }

    #[test]
    fn layout_invalid_returns_to_false_once_the_track_settles() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let _ = m.to(key, FAST, 0.0_f32);
        let value = m.to(key, FAST, 100.0_f32);
        value.mark_tier(Tier::Layout);

        let _ = clock.run_until_settled();
        let after = clock.run(1);
        assert!(!after.animating);
        assert!(!after.layout_invalid);
    }

    #[test]
    fn a_repeated_timestamp_is_ignored_without_complaint() {
        let m = Motion::new();
        let key = key!();
        let _ = m.to(key, FAST, 0.0_f32);
        let value = m.to(key, FAST, 100.0_f32);

        let start = Instant::now();
        let _ = m.tick(start);
        let _ = m.tick(start + Duration::from_millis(16));
        let after = value.get();
        let status = m.tick(start + Duration::from_millis(16));

        assert_eq!(value.get(), after);
        assert!(status.animating);
        assert!(!m.two_hosts_seen(), "one timestamp twice is not two hosts");
    }

    #[test]
    fn two_hosts_in_one_build_are_detected() {
        let m = Motion::new();
        let start = Instant::now();

        let a = HostId::next();
        let b = HostId::next();

        m.end_build();
        let _ = m.tick_from(start, Some(a));
        let _ = m.tick_from(start + Duration::from_millis(16), Some(a));
        assert!(!m.two_hosts_seen(), "one host per build is fine");

        let _ = m.tick_from(start + Duration::from_millis(32), Some(b));
        assert!(m.two_hosts_seen(), "a second host in the same build is not");
    }

    #[test]
    fn a_new_host_per_build_is_not_two_hosts() {
        let m = Motion::new();
        let start = Instant::now();

        for frame in 0..5_u64 {
            m.end_build();
            let host = HostId::next();
            let _ = m.tick_from(start + Duration::from_millis(16 * frame), Some(host));
        }

        assert!(!m.two_hosts_seen());
    }

    #[test]
    fn the_never_ticked_warning_waits_two_builds() {
        let m = Motion::new();
        let key = key!();

        let _ = m.to(key, FAST, 0.0_f32);
        let _ = m.to(key, FAST, 1.0_f32); // animation starts in build 0
        m.end_build();
        assert!(
            !m.never_ticked_stale(),
            "one build is a startup task result"
        );
        m.end_build();
        assert!(!m.never_ticked_stale());
        m.end_build();
        assert!(
            m.never_ticked_stale(),
            "three builds without a frame is a missing host"
        );

        let _ = m.tick(Instant::now());
        assert!(!m.never_ticked_stale(), "a tick clears it");
    }

    #[test]
    fn get_looks_up_a_track_without_retargeting_it() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        assert!(m.get::<f32>(key).is_none(), "nothing declared yet");

        // `play` in `update`…
        let _ = m.play(key, FAST, 0.0_f32, 100.0_f32);
        // …`get` in `view`, on every rebuild, without restarting the sequence.
        let _ = clock.run(10);
        let seen = m.get::<f32>(key).expect("the track exists");
        let before = seen.get();
        assert!(before > 0.0);
        let again = m.get::<f32>(key).expect("still there");
        assert_eq!(again.get(), before, "a lookup does not restart or retarget");

        let _ = clock.run_until_settled();
        assert_eq!(seen.get(), 100.0);
    }

    #[test]
    fn a_retarget_during_a_delayed_spring_holds_then_resumes_with_velocity() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let curve = FAST.delayed(Duration::from_millis(100));

        let _ = m.to(key, &curve, 0.0_f32);
        let value = m.to(key, &curve, 100.0_f32);
        let _ = clock.run(1);
        let _ = clock.run(12); // ~100 ms delay burnt, then ~100 ms of motion
        let moving = value.get();
        assert!(moving > 0.0 && moving < 100.0, "in flight: {moving}");

        // A reference spring at rest at the same pose, under the same delayed
        // curve, retargeted at the same moment.
        let rest = Motion::new();
        let mut rest_clock = FrameClock::new(&rest);
        let _ = rest.to(key, &curve, moving);
        let _ = rest_clock.run(1); // start the clock first, so both see the same elapsed time
        let from_rest = rest.to(key, &curve, 0.0_f32);
        // This engine has been sitting at rest, so its next frame only
        // restarts the clock, while `m` has been animating without a break.
        // Spending that frame here leaves both advancing frame for frame.
        let _ = rest_clock.run(1);

        // Retarget mid-flight: the pose holds for the delay…
        let _ = m.to(key, &curve, 0.0_f32);
        let _ = clock.run(3);
        let _ = rest_clock.run(3);
        assert_eq!(value.get(), moving, "held during the new delay");

        // …then continues with the outward velocity it had, so it stays further
        // from the new target than the spring that started from rest.
        let _ = clock.run(4);
        let _ = rest_clock.run(4);
        assert!(
            value.get() > from_rest.get(),
            "momentum carried across the delay: {} vs {} from rest",
            value.get(),
            from_rest.get()
        );
        let _ = clock.run_until_settled();
        assert_eq!(value.get(), 0.0);
    }

    #[test]
    fn a_custom_easing_is_idempotent_across_rebuilds() {
        // A custom `cubic-bezier`, built anew for each declaration.
        let quadratic = || crate::TimingFunction::CubicBezier(0.33, 0.0, 0.67, 0.33);
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let curve = Curve::ease(quadratic(), Duration::from_millis(500));

        let _ = m.to(key, &curve, 0.0_f32);
        let value = m.to(key, &curve, 100.0_f32);
        let _ = clock.run(1);
        let _ = clock.run(8);
        let mid = value.get();
        assert!(mid > 0.0 && mid < 100.0);

        // An equal timing function compares equal, so the rebuild is a no-op.
        let _ = m.to(
            key,
            Curve::ease(quadratic(), Duration::from_millis(500)),
            100.0_f32,
        );
        let _ = clock.run(1);
        assert!(value.get() > mid, "not restarted from zero");
    }

    #[test]
    fn a_zero_duration_ease_completes_on_its_first_frame() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let curve = Curve::ease(crate::TimingFunction::Linear, Duration::ZERO);

        let _ = m.to(key, &curve, 0.0_f32);
        let value = m.to(key, &curve, 100.0_f32);
        let _ = clock.run(1);
        let _ = clock.run(1);
        assert_eq!(value.get(), 100.0);
        assert!(!value.is_animating());
    }

    /// Animation time is real time, as on a CSS document timeline: the frame
    /// after a stall (an occluded window, a pipeline compiling) is charged
    /// the whole stall, so a run shorter than the stall has landed by then.
    #[test]
    fn a_stall_longer_than_the_run_lands_it() {
        let m = Motion::new();
        let key = key!();
        let _ = m.to(key, FAST, 0.0_f32);
        let value = m.to(key, FAST, 100.0_f32);

        // Two real frames, so the clock is running and the spring is moving.
        let start = Instant::now();
        let _ = m.tick(start);
        let _ = m.tick(start + Duration::from_millis(16));
        let before = value.get();
        assert!(before > 0.0 && before < 100.0, "in flight: {before}");

        // Then nothing is drawn for half a minute.
        let status = m.tick(start + Duration::from_secs(30));
        assert!(!status.animating, "the spring has landed");
        // Exact: a settled spring snaps to its target.
        assert_eq!(value.get(), 100.0);
    }

    #[test]
    fn a_pause_before_an_animation_is_not_charged_to_its_first_frame() {
        // The interface sits still with the cursor resting on a button: it is
        // drawing no frames at all. The click then starts an animation, and
        // the frame it arrives on must not be handed the pause — which, for a
        // spring this fast, would be its whole flight. How long the pause was
        // must make no difference whatsoever.
        let key = key!();

        let after_a_pause = |pause: Duration| {
            let m = Motion::new();
            let mut at = Instant::now();
            let _ = m.to(key, FAST, 0.0_f32);

            // Settled frames: a hover, a cursor crossing the button.
            for _ in 0..3 {
                let _ = m.tick(at);
                at += Duration::from_millis(16);
            }

            // Nothing moves, so nothing is drawn, for however long.
            at += pause;

            // The click; its frame comes at the same instant.
            m.declare_at(Some(at));
            let clicked = m.to(key, FAST, 100.0_f32);
            let mut trajectory = Vec::new();
            for _ in 0..6 {
                let _ = m.tick(at);
                trajectory.push(clicked.get());
                at += Duration::from_millis(16);
            }
            trajectory
        };

        let brief = after_a_pause(Duration::from_millis(16));
        assert_eq!(
            brief[0], 0.0,
            "a frame at the click's instant spends nothing"
        );
        assert!(
            brief[1] > 0.0 && brief[1] < 40.0,
            "the frame after it is worth one frame: {brief:?}"
        );
        assert!(
            brief.windows(2).all(|w| w[1] >= w[0]),
            "monotonic: {brief:?}"
        );

        for pause in [200, 400, 5_000] {
            assert_eq!(
                after_a_pause(Duration::from_millis(pause)),
                brief,
                "a {pause} ms pause changed the animation that followed it"
            );
        }
    }

    #[test]
    fn presence_keeps_a_track_out_of_the_collector() {
        let m = Motion::new();
        let key = key!();
        let _ = m.retire(key, FAST, 0.0_f32); // settled at once, handle dropped

        for _ in 0..(GC_IDLE_BUILDS * 2) {
            let _ = m.presence(key); // the view asks every build
            m.end_build();
            m.collect();
        }
        assert_eq!(m.track_count(), 1, "asking about a key touches it");
    }

    #[test]
    fn a_repeated_timestamp_updates_was_moving_when_motion_starts() {
        let m = Motion::new();
        let key = key!();
        let linear = Curve::ease(crate::TimingFunction::Linear, Duration::from_millis(100));

        let _ = m.to(key, &linear, 0.0_f32);
        let t0 = Instant::now();

        // Pass 1 at `t0`: everything is idle, so `was_moving` is `false`.
        let idle = m.tick(t0);
        assert!(!idle.animating);

        // Pass 2 at the same `t0` (e.g. a second `RedrawRequested` pass after
        // a widget starts an animation): must mark the engine as moving so the
        // next frame advances instead of stalling for one frame with `dt = 0`.
        let value = m.to(key, &linear, 100.0_f32);
        let started = m.tick(t0);
        assert!(started.animating);
        assert_eq!(value.get(), 0.0);

        let next = m.tick(t0 + Duration::from_millis(50));
        assert!(next.animating);
        assert!(
            (value.get() - 50.0).abs() < 1e-3,
            "the first frame after pass 2 must advance immediately, got {}",
            value.get()
        );
    }

    #[test]
    fn a_repeated_timestamp_clears_was_moving_when_motion_stops() {
        let m = Motion::new();
        let t0 = Instant::now();
        m.declare_at(Some(t0));
        let key = key!();
        let linear = Curve::ease(crate::TimingFunction::Linear, Duration::from_millis(100));

        let _ = m.to(key, &linear, 0.0_f32);
        let value = m.to(key, &linear, 100.0_f32);
        let _ = m.tick(t0);
        let moving = m.tick(t0 + Duration::from_millis(16));
        assert!(moving.animating);
        let stopped_at = value.get();
        assert!(stopped_at > 0.0 && stopped_at < 100.0);

        // Pass 2 at the same timestamp retargets the track to rest where it
        // stands: `was_moving` must drop back to `false`.
        let _ = m.to(key, &linear, stopped_at);
        let resting = m.tick(t0 + Duration::from_millis(16));
        assert!(!resting.animating);

        // Seconds later a new animation begins, its frame at the same
        // instant: the idle gap is not charged to it.
        let later = t0 + Duration::from_secs(5);
        m.declare_at(Some(later));
        let restarted = m.to(key, &linear, stopped_at + 100.0);
        let first = m.tick(later);
        assert!(first.animating);
        assert_eq!(
            restarted.get(),
            stopped_at,
            "idle time after pass 2 settled must not be charged to the new animation"
        );
    }

    #[test]
    fn settling_on_frame_k_invalidates_layout_without_requesting_another_frame() {
        // Eased layout-tier track: lands on 100.0 on the exact 50 ms frame.
        let m = Motion::new();
        let t0 = Instant::now();
        m.declare_at(Some(t0));
        let key = key!();
        let linear = Curve::ease(crate::TimingFunction::Linear, Duration::from_millis(50));
        let _ = m.to(key, &linear, 0.0_f32);
        let value = m.to(key, &linear, 100.0_f32);
        value.mark_tier(Tier::Layout);

        let start = m.tick(t0);
        assert!(start.animating);
        assert!(!start.layout_invalid);

        let mid = m.tick(t0 + Duration::from_millis(25));
        assert!(mid.animating);
        assert!(mid.layout_invalid);
        assert!((value.get() - 50.0).abs() < 1e-3);

        // Frame K: publishes the final value (100.0) and settles at once.
        let settled = m.tick(t0 + Duration::from_millis(50));
        assert_eq!(value.get(), 100.0);
        assert!(!value.is_animating());
        assert!(
            settled.layout_invalid,
            "layout must still be invalidated on the frame the final value is published"
        );
        assert!(
            !settled.animating,
            "no extra frame K+1 should be requested once the track has settled"
        );

        let after = m.tick(t0 + Duration::from_millis(66));
        assert!(!after.animating);
        assert!(!after.layout_invalid);

        // Spring layout-tier track: likewise settles with `layout_invalid` true
        // and `animating` false on the final snapping frame.
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let spring_key = key!();
        let _ = m.to(spring_key, FAST, 0.0_f32);
        let spring_val = m.to(spring_key, FAST, 100.0_f32);
        spring_val.mark_tier(Tier::Layout);

        let mut prev = spring_val.get();
        let final_status = loop {
            let status = clock.run(1);
            if !status.animating {
                break status;
            }
            prev = spring_val.get();
        };
        assert_eq!(spring_val.get(), 100.0);
        assert_ne!(
            prev, 100.0,
            "the spring should have snapped from an in-flight value onto 100.0"
        );
        assert!(final_status.layout_invalid);
        assert!(!final_status.animating);

        // Paint-tier track settling on frame K neither invalidates layout nor
        // asks for frame K+1.
        let m = Motion::new();
        let paint_key = key!();
        let _ = m.to(paint_key, &linear, 0.0_f32);
        let paint_val = m.to(paint_key, &linear, 100.0_f32);
        paint_val.mark_tier(Tier::Paint);
        let _ = m.tick(t0);
        let _ = m.tick(t0 + Duration::from_millis(25));
        let paint_settled = m.tick(t0 + Duration::from_millis(50));
        assert_eq!(paint_val.get(), 100.0);
        assert!(!paint_settled.animating);
        assert!(!paint_settled.layout_invalid);
    }

    #[test]
    fn changing_curve_or_delay_on_a_settled_spring_does_not_wake_it() {
        let bouncy = Curve::spring(SpringParams::new(0.4, Duration::from_millis(400)));
        let delayed = bouncy.delayed(Duration::from_millis(500));

        // 1. Freshly created spring resting at its target.
        let m = Motion::new();
        let k = key!();
        let _ = m.to(k, FAST, 42.0_f32);
        let value = m.to(k, &delayed, 42.0_f32);
        assert!(!value.is_animating(), "a resting spring must stay settled");
        assert_eq!(value.get(), 42.0);
        // Must not trigger `note_started()` / missing-host warning either.
        for _ in 0..4 {
            m.end_build();
        }
        assert!(
            !m.never_ticked_stale(),
            "retargeting a settled spring to its current pose must not note an animation start"
        );
        let status = m.tick(Instant::now());
        assert!(!status.animating);
        assert!(!status.layout_invalid);

        // 2. Spring that animated and settled, then receives a new curve/delay
        // for the same target.
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let _ = m.to(k, FAST, 0.0_f32);
        let value = m.to(k, FAST, 100.0_f32);
        let _ = clock.run_until_settled();
        assert_eq!(value.get(), 100.0);
        assert!(!value.is_animating());

        let retuned = m.to(k, &delayed, 100.0_f32);
        assert!(
            !retuned.is_animating(),
            "changing curve and delay on a settled spring must not wake it"
        );
        let idle = clock.run(1);
        assert!(
            !idle.animating,
            "zero wake or delay frames should be burned"
        );
        assert!(!idle.layout_invalid);
        assert_eq!(retuned.get(), 100.0);

        // 3. The updated curve and delay do take effect once the target changes.
        let moved = m.to(k, &delayed, 200.0_f32);
        assert!(moved.is_animating());
        let _ = clock.run(1); // restart clock
        let _ = clock.run(5); // ~83 ms, well inside the 500 ms delay
        assert_eq!(moved.get(), 100.0, "new delay applies to the real move");
        let _ = clock.run_until_settled();
        assert_eq!(moved.get(), 200.0);
    }

    #[test]
    fn a_moving_spring_retargeted_to_its_current_position_keeps_momentum() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let bouncy = Curve::spring(SpringParams::new(0.3, Duration::from_millis(300)));

        let _ = m.to(k, FAST, 0.0_f32);
        let value = m.to(k, FAST, 100.0_f32);
        let _ = clock.run(1);
        let _ = clock.run(3);
        let mid = value.get();
        assert!(mid > 0.0 && mid < 100.0, "in flight: {mid}");

        // Retarget to the exact current position with a different spring curve:
        // it still has velocity, so it must NOT snap settled at `mid`.
        let retargeted = m.to(k, bouncy, mid);
        assert!(
            retargeted.is_animating(),
            "a moving spring passing through its target still carries velocity"
        );
        let _ = clock.run(1);
        assert!(
            retargeted.get() > mid,
            "momentum carries it past {mid}: {}",
            retargeted.get()
        );
        let _ = clock.run_until_settled();
        assert_eq!(retargeted.get(), mid);
    }

    #[test]
    fn a_settled_spring_retargeted_within_settling_tolerance_still_lands_on_target() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();

        let _ = m.to(k, FAST, 0.0_f32);
        // 0.0001 is smaller than `Spring::tolerance()` (5e-4), so `is_settled()`
        // is already true, yet `current != goal`: the track must publish the
        // new target rather than stay stuck at 0.0.
        let value = m.to(k, FAST, 0.0001_f32);
        // Exact: a move within the settle tolerance lands on its target.
        assert_eq!(value.get(), 0.0001_f32);
        let _ = clock.run_until_settled();
        assert_eq!(value.get(), 0.0001_f32);
    }

    mod transition {
        use std::time::Duration;

        use iced_core::{Degrees, Radians};

        use crate::testing::FrameClock;
        use iced_core::Size;

        use crate::transform::{TransformFunction, TransformList};
        use crate::{Curve, Motion, Tier, TimingFunction, key};

        const BOX: Size = Size::new(100.0, 50.0);
        const LINEAR: Curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));

        fn angle(list: &TransformList) -> f32 {
            match list.functions() {
                [TransformFunction::Rotate(Radians(angle))] => angle.to_degrees(),
                other => panic!("expected one rotation, got {other:?}"),
            }
        }

        fn rotate(degrees: f32) -> TransformList {
            TransformList::new().rotate(Degrees(degrees))
        }

        #[test]
        fn a_new_key_rests_at_its_target() {
            let m = Motion::new();
            let value = m.to(key!(), LINEAR, rotate(30.0));
            assert!(!value.is_animating());
            assert_eq!(value.get().resolve(BOX), rotate(30.0));
            assert_eq!(value.target().resolve(BOX), rotate(30.0));
        }

        #[test]
        fn a_new_target_blends_from_the_old_one_and_arrives() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let _ = m.to(k, LINEAR, rotate(0.0));
            let value = m.to(k, LINEAR, rotate(90.0));
            assert!(value.is_animating());
            assert_eq!(value.target().resolve(BOX), rotate(90.0));
            assert!(
                angle(&value.get().resolve(BOX)).abs() < 1e-4,
                "it starts where it was"
            );

            let _ = clock.run(3);
            let mid = angle(&value.get().resolve(BOX));
            assert!(mid > 0.0 && mid < 90.0, "{mid}");

            let _ = clock.run_until_settled();
            assert_eq!(value.get().resolve(BOX), rotate(90.0));
        }

        #[test]
        fn the_same_target_again_changes_nothing() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let _ = m.to(k, LINEAR, rotate(0.0));
            let first = m.to(k, LINEAR, rotate(90.0));
            let _ = clock.run(2);
            let before = angle(&first.get().resolve(BOX));
            let again = m.to(k, LINEAR, rotate(90.0));
            assert_eq!(angle(&again.get().resolve(BOX)), before, "no restart");
        }

        #[test]
        fn a_retarget_mid_flight_starts_from_the_current_pose_for_every_handle() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let _ = m.to(k, LINEAR, rotate(0.0));
            // Kept across rebuilds, as a widget's state would keep it.
            let held = m.to(k, LINEAR, rotate(100.0));
            let _ = clock.run(3);
            let before = angle(&held.get().resolve(BOX));

            let fresh = m.to(k, LINEAR, rotate(-50.0));
            assert!(
                (angle(&held.get().resolve(BOX)) - before).abs() < 1e-3,
                "the old handle does not jump on the retarget frame"
            );
            assert!((angle(&fresh.get().resolve(BOX)) - before).abs() < 1e-3);
            assert_eq!(
                held.target().resolve(BOX),
                rotate(-50.0),
                "it heads for the new target"
            );

            let _ = clock.run(1);
            let next = angle(&held.get().resolve(BOX));
            assert!(next < before, "and moves toward it: {before} then {next}");
            assert_eq!(
                angle(&held.get().resolve(BOX)),
                angle(&fresh.get().resolve(BOX))
            );

            let _ = clock.run_until_settled();
            assert_eq!(held.get().resolve(BOX), rotate(-50.0));
        }

        #[test]
        fn a_mismatched_transition_blends_by_matrix_and_lands_exactly() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let from = TransformList::new().rotate(Degrees(10.0));
            let to = TransformList::new().skew_x(Degrees(20.0));
            let _ = m.to(k, LINEAR, from.clone());
            let value = m.to(k, LINEAR, to.clone());
            let _ = clock.run(3);
            assert!(
                matches!(
                    value.get().resolve(BOX).functions(),
                    [TransformFunction::Matrix(_)]
                ),
                "a blended matrix"
            );
            let _ = clock.run_until_settled();
            assert_eq!(value.get().resolve(BOX), to);
            assert_eq!(from.interpolate_at(&to, 1.0, BOX), to);
        }

        #[test]
        fn the_handle_marks_its_progress_and_keeps_its_ends_alive() {
            let m = Motion::new();
            let k = key!();
            let value = m.to(k, LINEAR, rotate(5.0));
            value.mark_tier(Tier::Composite);
            assert_eq!(value.tier(), Some(Tier::Composite));

            for _ in 0..=crate::engine::GC_IDLE_BUILDS {
                m.end_build();
                m.collect();
            }
            assert_eq!(m.track_count(), 1, "the handle holds the track");
            assert_eq!(value.get().resolve(BOX), rotate(5.0));

            drop(value);
            // The read above touched it: a few builds' grace, then it goes.
            for _ in 0..crate::engine::GC_IDLE_BUILDS {
                m.end_build();
            }
            m.collect();
            assert_eq!(m.track_count(), 0);
            // A collected key starts afresh, at rest.
            let again = m.to(k, LINEAR, rotate(7.0));
            assert!(!again.is_animating());
            assert_eq!(again.get().resolve(BOX), rotate(7.0));
        }

        /// A plain `to` track has no ends to blend; reusing its key for a
        /// transition is the same programming error as reusing a key with
        /// another type, and must be reported as one.
        #[test]
        #[cfg(debug_assertions)]
        #[should_panic(expected = "was reused")]
        fn a_plain_key_reused_for_a_transition_is_caught() {
            let m = Motion::new();
            let k = key!();
            let _ = m.to(k, LINEAR, 99.0_f32);
            let _ = m.to(k, LINEAR, rotate(5.0));
        }

        /// And the other way round: a transition's progress is not a value
        /// to drive with `to`.
        #[test]
        #[cfg(debug_assertions)]
        #[should_panic(expected = "was reused")]
        fn a_transition_key_reused_for_a_plain_track_is_caught() {
            let m = Motion::new();
            let k = key!();
            let _ = m.to(k, LINEAR, rotate(5.0));
            let _ = m.to(k, LINEAR, 99.0_f32);
        }

        /// Transitions of different end types are as
        /// much a reuse as a transition and a plain track.
        #[test]
        #[cfg(debug_assertions)]
        #[should_panic(expected = "was reused")]
        fn a_transition_key_reused_for_another_end_type_is_caught() {
            let m = Motion::new();
            let k = key!();
            let _ = m.transition(k, LINEAR, crate::transform::TransformOrigin::TOP_LEFT);
            let _ = m.to(k, LINEAR, rotate(5.0));
        }

        /// In release the transition takes the key over, resting at its
        /// target as documented.
        #[test]
        #[cfg(not(debug_assertions))]
        fn a_plain_key_reused_for_a_transition_rests_at_the_target_in_release() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let _ = m.to(k, LINEAR, 99.0_f32);
            let value = m.to(k, LINEAR, rotate(5.0));
            assert_eq!(value.get().resolve(BOX), rotate(5.0));
            let value = m.to(k, LINEAR, rotate(15.0));
            let _ = clock.run_until_settled();
            assert_eq!(value.get().resolve(BOX), rotate(15.0));
        }

        /// A target read racing retargets is always one
        /// of the declared targets — never the start of a run whose first
        /// progress the read missed.
        #[test]
        fn a_concurrent_target_read_is_always_a_declared_target() {
            use std::sync::Arc;
            use std::sync::atomic::{AtomicBool, Ordering};

            let m = Motion::new();
            let k = key!();
            let _ = m.to(k, LINEAR, rotate(42.0));
            let handle = m.to(k, LINEAR, rotate(100.0));
            let done = Arc::new(AtomicBool::new(false));
            let reader = {
                let (handle, done) = (handle.clone(), Arc::clone(&done));
                std::thread::spawn(move || {
                    let mut wrong = 0_u64;
                    while !done.load(Ordering::Relaxed) {
                        let target = handle.target().resolve(BOX);
                        if target != rotate(100.0) && target != rotate(200.0) {
                            wrong += 1;
                        }
                    }
                    wrong
                })
            };
            for i in 0..20_000 {
                let _ = m.to(k, LINEAR, rotate(if i % 2 == 0 { 200.0 } else { 100.0 }));
            }
            done.store(true, Ordering::Relaxed);
            assert_eq!(reader.join().expect("reader"), 0, "targets read as a start");
        }

        /// An even number of alternating runs ends where it began, and the
        /// target is where the progress comes to rest, not the declared end:
        /// a widget laying out at `target()` must get the final pose.
        #[test]
        fn the_target_is_where_an_alternating_transition_comes_to_rest() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let there_and_back = LINEAR.repeat(crate::Repeat::times(2).alternate());
            let _ = m.transition(k, &there_and_back, Scalar(0.0));
            let value = m.transition(k, &there_and_back, Scalar(10.0));
            let mapped = value.map(|scalar| scalar.0 * 2.0);
            assert_eq!(value.target(), Scalar(0.0), "it will come back");
            assert_eq!(mapped.target(), 0.0);

            let _ = clock.run(4);
            assert!(value.get().0 > 0.0, "it went out first");
            assert_eq!(value.target(), Scalar(0.0));

            let _ = clock.run_until_settled();
            assert_eq!(value.get(), Scalar(0.0));
            assert_eq!(value.target(), Scalar(0.0));
            assert_eq!(mapped.target(), 0.0);

            // An odd number of runs ends at the far end.
            let once_more = LINEAR.repeat(crate::Repeat::times(3).alternate());
            let value = m.transition(k, once_more, Scalar(20.0));
            assert_eq!(value.target(), Scalar(20.0));
            let _ = clock.run_until_settled();
            assert_eq!(value.get(), Scalar(20.0));
        }

        #[test]
        fn alternating_progress_survives_identical_rebuilds() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let (scalar, transform, control) = (key!(), key!(), key!());
            let twice = LINEAR.repeat(crate::Repeat::times(2).alternate());
            let _ = m.transition(scalar, &twice, Scalar(0.0));
            let _ = m.to(transform, &twice, rotate(0.0));
            let _ = m.transition(control, &twice, Scalar(0.0));
            let value = m.transition(scalar, &twice, Scalar(90.0));
            let pose = m.to(transform, &twice, rotate(90.0));
            let expected = m.transition(control, &twice, Scalar(90.0));

            let _ = clock.run(3);
            assert!(expected.get().0 > 0.0);
            while expected.is_animating() {
                let _ = m.transition(scalar, &twice, Scalar(90.0));
                let _ = m.to(transform, &twice, rotate(90.0));
                let _ = clock.run(1);
                assert_eq!(value.get(), expected.get());
                assert!((angle(&pose.get().resolve(BOX)) - expected.get().0).abs() < 1e-4);
            }
            assert!(!value.is_animating() && !pose.is_animating());
            assert_eq!(value.get(), value.target());
            assert_eq!(pose.get().resolve(BOX), pose.target().resolve(BOX));
        }

        #[test]
        fn changing_only_the_curve_updates_the_rest_of_both_transitions() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let (scalar, transform) = (key!(), key!());
            let _ = m.transition(scalar, LINEAR, Scalar(0.0));
            let _ = m.to(transform, LINEAR, rotate(0.0));
            let value = m.transition(scalar, LINEAR, Scalar(90.0));
            let pose = m.to(transform, LINEAR, rotate(90.0));
            let _ = clock.run(3);
            let start = value.get();
            let start_pose = pose.get().resolve(BOX);
            assert!(start.0 > 0.0 && start.0 < 90.0);

            // The new cycle returns to the progress where the curve changed.
            let twice = LINEAR.repeat(crate::Repeat::times(2).alternate());
            let _ = m.transition(scalar, &twice, Scalar(90.0));
            let _ = m.to(transform, &twice, rotate(90.0));
            assert_eq!(value.target(), start);
            assert_eq!(pose.target().resolve(BOX), start_pose);
            let _ = clock.run(2);
            let start = value.get();
            let start_pose = pose.get().resolve(BOX);
            let slower = Curve::ease(TimingFunction::Linear, Duration::from_millis(200))
                .repeat(crate::Repeat::times(2).alternate());
            let _ = m.transition(scalar, &slower, Scalar(90.0));
            let _ = m.to(transform, &slower, rotate(90.0));
            assert_eq!(value.target(), start);
            assert_eq!(pose.target().resolve(BOX), start_pose);
            let _ = clock.run_until_settled();
            assert_eq!(value.get(), start);
            assert_eq!(pose.get().resolve(BOX), start_pose);

            let _ = m.transition(scalar, LINEAR, Scalar(90.0));
            let _ = m.to(transform, LINEAR, rotate(90.0));
            assert_eq!(value.target(), Scalar(90.0));
            assert_eq!(pose.target().resolve(BOX), rotate(90.0));
            let _ = clock.run_until_settled();
            assert_eq!(value.get(), value.target());
            assert_eq!(pose.get().resolve(BOX), pose.target().resolve(BOX));
        }

        /// A one-number `Interpolate` for the stress tests: cheap to blend
        /// and ordered, so a reading that goes backwards is easy to see.
        #[derive(Debug, Clone, Copy, PartialEq)]
        struct Scalar(f32);

        impl crate::Interpolate for Scalar {
            fn interpolate(&self, to: &Self, t: f32, _: &crate::InterpolateContext) -> Self {
                Self(self.0 + (to.0 - self.0) * t)
            }
        }

        /// Two threads declaring the same new key at once must end up with
        /// one shared pair of ends: a handle left holding an abandoned pair
        /// never follows a later retarget.
        ///
        /// Probabilistic: it races the two declarations of each of many
        /// keys, and before the fix lost a handle in most runs, not all.
        #[test]
        fn concurrent_first_declarations_share_one_pair_of_ends() {
            use std::sync::{Arc, Barrier};

            const KEYS: u64 = 50_000;
            // One call site for every key, so the racers and the retarget
            // below name the same ones.
            fn key_of(i: u64) -> crate::MotionKey {
                key!(i)
            }
            let m = Motion::new();
            let start = Arc::new(Barrier::new(2));
            let racer = |m: Motion, start: Arc<Barrier>| {
                move || {
                    (0..KEYS)
                        .map(|i| {
                            let _ = start.wait();
                            m.transition(key_of(i), LINEAR, Scalar(0.0))
                        })
                        .collect::<Vec<_>>()
                }
            };
            let a = std::thread::spawn(racer(m.clone(), Arc::clone(&start)));
            let b = std::thread::spawn(racer(m.clone(), start));
            let (a, b) = (a.join().expect("racer a"), b.join().expect("racer b"));

            for i in 0..KEYS {
                let _ = m.transition(key_of(i), LINEAR, Scalar(1.0));
            }
            let mut clock = FrameClock::new(&m);
            let _ = clock.run_until_settled();

            let detached = a
                .iter()
                .chain(&b)
                .filter(|handle| handle.get() != Scalar(1.0))
                .count();
            assert_eq!(detached, 0, "handles left on abandoned ends");
        }

        /// A reader on another thread sees each retarget whole: never the
        /// new ends with the old progress, which jumps ahead and then back.
        ///
        /// Probabilistic in the same way; before the fix it read backwards
        /// thousands of times per run.
        #[test]
        fn a_concurrent_reader_never_sees_a_half_published_retarget() {
            use std::sync::Arc;
            use std::sync::atomic::{AtomicBool, Ordering};

            let m = Motion::new();
            let k = key!();
            let handle = m.transition(k, LINEAR, Scalar(0.0));
            let done = Arc::new(AtomicBool::new(false));
            let reader = {
                let (handle, done) = (handle.clone(), Arc::clone(&done));
                std::thread::spawn(move || {
                    let (mut last, mut backwards) = (f32::NEG_INFINITY, 0_u64);
                    while !done.load(Ordering::Relaxed) {
                        let now = handle.get().0;
                        if now < last {
                            backwards += 1;
                        }
                        last = now;
                    }
                    backwards
                })
            };

            // Targets that only ever grow, under a linear curve: the value
            // never decreases, so neither may any reading of it.
            let mut clock = FrameClock::new(&m);
            for step in 1..=20_000 {
                let _ = m.transition(k, LINEAR, Scalar(step as f32 * 10.0));
                let _ = clock.run(1);
            }
            done.store(true, Ordering::Relaxed);
            let backwards = reader.join().expect("reader");
            assert_eq!(backwards, 0, "readings went backwards");
        }

        #[test]
        fn a_constant_list_converts_into_a_handle() {
            let value: crate::Anim<crate::transform::TransformPose> = rotate(3.0).into();
            assert_eq!(value.get().resolve(BOX), rotate(3.0));
            assert!(!value.is_live());
            assert!(
                crate::Anim::<crate::transform::TransformPose>::default()
                    .get()
                    .resolve(BOX)
                    .is_none()
            );
        }
    }

    mod lifecycle {
        use std::time::Duration;

        use iced_core::{Color, Degrees};

        use crate::engine::ALLOW_REUSE_IN_TEST;
        use crate::filter::{Filter, FilterList};
        use crate::gradient::{Gradient, MixTerm, Position};
        use crate::testing::FrameClock;
        use crate::transform::{TransformList, TransformOrigin};
        use crate::values::{Length, LengthPercentage};
        use crate::{Curve, Motion, Repeat, TimingFunction, key};

        const LINEAR: Curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));

        /// Exercises the release-mode key-reuse recovery path even when tests
        /// run with `debug_assertions` enabled.
        fn with_reuse_allowed<R>(f: impl FnOnce() -> R) -> R {
            struct Guard(bool);
            impl Drop for Guard {
                fn drop(&mut self) {
                    ALLOW_REUSE_IN_TEST.with(|flag| flag.set(self.0));
                }
            }
            let prev = ALLOW_REUSE_IN_TEST.with(|flag| flag.replace(true));
            let _guard = Guard(prev);
            f()
        }

        fn lp(px: f32, fraction: f32) -> LengthPercentage {
            LengthPercentage::px(px) + LengthPercentage::fraction(fraction)
        }

        #[test]
        fn reusing_a_structured_key_as_a_plain_track_removes_leaves_and_segment() {
            with_reuse_allowed(|| {
                let m = Motion::new();
                let mut clock = FrameClock::new(&m);
                let k = key!();

                let start = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]);
                let goal = LengthPercentage::max([lp(80.0, 0.0), lp(0.0, 0.2)]);
                let _ = m.to(k, LINEAR, start);
                let old = m.to(k, LINEAR, goal);
                let _ = clock.run(3);
                let frozen = old.get().resolve(100.0);
                assert!(m.track_count() > 3, "anchor + multiple moving leaves");
                assert_eq!(m.segment_count(), 1);

                // Replacing with a plain resting track must remove the stale
                // `SegmentState::Structured` and every old leaf track at once.
                let plain = m.to(k, LINEAR, 42.0_f32);
                assert_eq!(m.segment_count(), 0, "stale segment removed immediately");
                assert_eq!(
                    m.track_count(),
                    1,
                    "all old structured leaf tracks removed immediately"
                );
                assert_eq!(plain.get(), 42.0);

                // Ticking must report idle (no ghost leaf ticks) and keep the
                // old handle frozen at its pre-replacement pose.
                let status = clock.run(5);
                assert!(!status.animating, "no ghost leaves left ticking");
                assert_eq!(old.get().resolve(100.0), frozen);
            });
        }

        #[test]
        fn reusing_a_transition_key_as_a_plain_track_removes_stale_segment() {
            with_reuse_allowed(|| {
                let m = Motion::new();
                let mut clock = FrameClock::new(&m);
                let k = key!();

                let _ = m.to(k, LINEAR, TransformList::new().rotate(Degrees(0.0)));
                let old = m.to(k, LINEAR, TransformList::new().rotate(Degrees(90.0)));
                let _ = clock.run(3);
                let frozen = old.get().resolve(iced_core::Size::new(100.0, 100.0));
                assert_eq!(m.segment_count(), 1);

                // Check `to`, `play`, `enter`, and `retire` all clean up segments.
                let plain = m.to(k, LINEAR, 7.0_f32);
                assert_eq!(m.segment_count(), 0, "stale Ends segment removed by `to`");
                assert_eq!(m.track_count(), 1);
                assert!(!clock.run(2).animating);
                assert_eq!(
                    old.get().resolve(iced_core::Size::new(100.0, 100.0)),
                    frozen
                );
                assert_eq!(plain.get(), 7.0);

                let _ = m.to(k, LINEAR, TransformList::new().rotate(Degrees(10.0)));
                assert_eq!(m.segment_count(), 1);
                let _ = m.play(k, LINEAR, 0.0_f32, 1.0_f32);
                assert_eq!(m.segment_count(), 0, "stale segment removed by `play`");

                let _ = m.to(k, LINEAR, TransformList::new().rotate(Degrees(10.0)));
                assert_eq!(m.segment_count(), 1);
                let _ = m.enter(k, LINEAR, 0.0_f32, 1.0_f32);
                assert_eq!(m.segment_count(), 0, "stale segment removed by `enter`");

                let _ = m.to(k, LINEAR, TransformList::new().rotate(Degrees(10.0)));
                assert_eq!(m.segment_count(), 1);
                let _ = m.retire(k, LINEAR, 0.0_f32);
                assert_eq!(m.segment_count(), 0, "stale segment removed by `retire`");
            });
        }

        #[test]
        fn reusing_a_structured_key_as_another_structured_type_never_collides_or_leaks_leaves() {
            with_reuse_allowed(|| {
                let m = Motion::new();
                let mut clock = FrameClock::new(&m);
                let k = key!();

                // Structured type A (`TransformOrigin`) with many moving leaves.
                let origin_a = TransformOrigin::new(
                    LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]),
                    LengthPercentage::max([lp(20.0, 0.0), lp(0.0, 0.3)]),
                )
                .z(Length::px(5.0));
                let origin_b =
                    TransformOrigin::new(LengthPercentage::px(90.0), LengthPercentage::px(80.0))
                        .z(Length::px(50.0));
                let _ = m.to(k, LINEAR, origin_a);
                let old_origin = m.to(k, LINEAR, origin_b);
                let _ = clock.run(3);
                let frozen_x = old_origin.get().x.resolve(100.0);
                let frozen_y = old_origin.get().y.resolve(100.0);
                let frozen_z = old_origin.get().z.to_px();
                assert!(m.track_count() > 6, "many leaves for type A");

                // Replace with smaller structured type B (`LengthPercentage`, 2 leaves).
                let (new_lp, shared_b) = m.structured(k, &LINEAR, LengthPercentage::px(10.0));
                assert_eq!(m.segment_count(), 1);
                assert_eq!(
                    m.track_count(),
                    1 + shared_b.leaf_count(),
                    "only anchor + B's leaves remain in the engine"
                );
                assert!(!clock.run(1).animating, "no leftover A leaves ticking");

                // Drive B to a new target; A's handle must remain completely
                // frozen (no ordinal collision overwriting A's leaves).
                let _ = m.structured(k, &LINEAR, LengthPercentage::px(90.0));
                let _ = clock.run_until_settled();
                assert_eq!(new_lp.get().resolve(100.0), 90.0);
                assert_eq!(old_origin.get().x.resolve(100.0), frozen_x);
                assert_eq!(old_origin.get().y.resolve(100.0), frozen_y);
                assert_eq!(old_origin.get().z.to_px(), frozen_z);
                assert_eq!(m.track_count(), 1 + shared_b.leaf_count());

                // Also replacing structured B with a `transform` removes all B's leaves.
                let _ = m.to(k, LINEAR, TransformList::new().rotate(Degrees(15.0)));
                assert_eq!(m.segment_count(), 1);
                assert_eq!(m.track_count(), 1, "all B leaves removed immediately");
            });
        }

        #[test]
        fn length_percentage_prunes_dead_nodes_on_settle_without_rebuild() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();

            let expr = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]);
            let _ = m.structured(k, &LINEAR, expr);
            let (handle, shared) = m.structured(k, &LINEAR, LengthPercentage::px(20.0));

            assert_eq!(shared.published.load().state.node_count(), 1);
            assert!(shared.leaf_count() > 2);
            assert_eq!(m.track_count(), 1 + shared.leaf_count());

            // Settle with zero further `view()` / `structured()` / `collect()` calls.
            let _ = clock.run_until_settled();

            assert_eq!(
                shared.published.load().state.node_count(),
                0,
                "faded-out expression node pruned automatically on settle"
            );
            assert_eq!(shared.leaf_count(), 2, "only px and fraction leaves remain");
            assert_eq!(
                m.track_count(),
                3,
                "dead leaf tracks removed from engine without a view rebuild"
            );
            assert_eq!(handle.get().resolve(100.0), 20.0);
            assert!(!clock.run(3).animating);
        }

        #[test]
        fn gradient_cross_fade_prunes_dead_terms_and_leaves_on_settle_without_rebuild() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();

            let linear = Gradient::linear(Degrees(90.0))
                .stop(Color::BLACK)
                .stop(Color::WHITE);
            let conic = Gradient::conic(Degrees(0.0), Position::center())
                .stop(Color::from_rgb(1.0, 0.0, 0.0))
                .stop(Color::from_rgb(0.0, 0.0, 1.0));

            // Establish resting leaf count for `conic` alone.
            let m_ref = Motion::new();
            let (_, ref_shared) = m_ref.structured(
                key!(),
                &LINEAR,
                crate::gradient::motion::Animated {
                    gradient: conic.clone(),
                    options: crate::gradient::GradientAnimation::default(),
                },
            );
            let resting_leaves = ref_shared.leaf_count();

            let _ = m.structured(
                k,
                &LINEAR,
                crate::gradient::motion::Animated {
                    gradient: linear,
                    options: crate::gradient::GradientAnimation::default(),
                },
            );
            let (handle, shared) = m.structured(
                k,
                &LINEAR,
                crate::gradient::motion::Animated {
                    gradient: conic.clone(),
                    options: crate::gradient::GradientAnimation::default(),
                },
            );

            // Mid cross-fade holds both terms.
            let _ = clock.run(2);
            assert!(
                shared.leaf_count() > resting_leaves,
                "cross-fade holds both terms while moving"
            );
            assert_eq!(handle.get().terms().len(), 2);

            // Settle with no further view rebuilds.
            let _ = clock.run_until_settled();

            assert_eq!(
                shared.leaf_count(),
                resting_leaves,
                "0-weight cross-fade term and its leaves pruned automatically on settle"
            );
            assert_eq!(
                m.track_count(),
                1 + resting_leaves,
                "dead gradient leaves removed from engine immediately"
            );
            assert_eq!(handle.get().terms().len(), 1);
            assert_eq!(handle.get().terms()[0].1, MixTerm::Gradient(conic));
        }

        #[test]
        fn filter_list_switch_prunes_timeline_on_settle_without_rebuild() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();

            let blur = FilterList::new([Filter::Blur(Length::px(4.0))]);
            let invert = FilterList::new([Filter::Invert(1.0)]);

            let _ = m.to(k, LINEAR, blur);
            let handle = m.to(k, LINEAR, invert.clone());

            // During the discrete switch, the engine holds anchor + next leaf + timeline leaf.
            let mid_tracks = m.track_count();
            assert_eq!(mid_tracks, 3, "anchor + invert leaf + switch timeline leaf");

            // Settle without any further rebuild.
            let _ = clock.run_until_settled();

            assert_eq!(handle.get(), invert);
            assert_eq!(
                m.track_count(),
                2,
                "completed switch timeline leaf pruned and removed without rebuild"
            );
        }

        #[test]
        fn idle_pruning_runs_even_while_an_unrelated_track_keeps_animating() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k_forever = key!();
            let k_struct = key!();

            let forever = LINEAR.repeat(Repeat::forever());
            let _ = m.to(k_forever, &forever, 0.0_f32);
            let _spinner = m.to(k_forever, &forever, 1.0_f32);

            let expr = LengthPercentage::min([lp(10.0, 0.0), lp(0.0, 0.5)]);
            let _ = m.structured(k_struct, &LINEAR, expr);
            let (handle, shared) = m.structured(k_struct, &LINEAR, LengthPercentage::px(20.0));
            assert_eq!(shared.published.load().state.node_count(), 1);

            // Advance until the structured animation settles while the spinner keeps running.
            for _ in 0..20 {
                let status = clock.run(1);
                assert!(status.animating, "spinner keeps the engine animating");
                if !handle.is_animating() {
                    break;
                }
            }
            assert!(!handle.is_animating());
            assert_eq!(
                shared.published.load().state.node_count(),
                0,
                "structured group pruned even while another track keeps animating"
            );
            assert_eq!(shared.leaf_count(), 2);
            assert_eq!(
                m.track_count(),
                4,
                "1 forever track + 1 anchor + 2 remaining leaves"
            );
        }
    }

    #[test]
    fn motion_to_and_to_with_work_uniformly_across_all_target_types() {
        use crate::filter::{Filter, FilterAnimation, FilterList};
        use crate::gradient::{Gradient, GradientAnimation, Side};
        use crate::transform::{Offset, TransformList, TransformOrigin};
        use crate::values::LengthPercentage;
        use iced::{Color, Degrees, Size};

        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let curve = Curve::ease(crate::TimingFunction::Linear, Duration::from_millis(100));

        // f32
        let k_f32 = key!();
        let _ = m.to(k_f32, &curve, 0.0_f32);
        let h_f32 = m.to_with(k_f32, &curve, 10.0_f32, ());

        // TransformList (default None options, and explicit Some(Size) options)
        let k_tf = key!();
        let tf_a = TransformList::new().translate(Offset::with_fraction(0.0), 0.0);
        let tf_b = TransformList::new().translate(Offset::with_fraction(1.0), 20.0);
        let _ = m.to(k_tf, &curve, tf_a.clone());
        let h_tf = m.to(k_tf, &curve, tf_b.clone());

        let k_tf_sized = key!();
        let reference = Size::new(200.0, 100.0);
        let _ = m.to_with(k_tf_sized, &curve, tf_a, Some(reference));
        let h_tf_sized = m.to_with(k_tf_sized, &curve, tf_b, Some(reference));

        // Gradient (default and explicit GradientAnimation)
        let k_grad = key!();
        let g_a = Gradient::linear(Side::Right)
            .stop(Color::BLACK)
            .stop(Color::WHITE);
        let g_b = Gradient::linear(Side::Right)
            .stop(Color::from_rgb(1.0, 0.0, 0.0))
            .stop(Color::from_rgb(0.0, 0.0, 1.0));
        let _ = m.to(k_grad, &curve, g_a.clone());
        let h_grad = m.to_with(k_grad, &curve, g_b.clone(), GradientAnimation::default());

        // FilterList (default and explicit FilterAnimation)
        let k_flt = key!();
        let f_a = FilterList::none().blur(0.0).brightness(1.0);
        let f_b = FilterList::none().blur(12.0).brightness(1.5);
        let _ = m.to(k_flt, &curve, f_a);
        let h_flt = m.to_with(k_flt, &curve, f_b.clone(), FilterAnimation::default());

        // LengthPercentage
        let k_lp = key!();
        let _ = m.to(k_lp, &curve, LengthPercentage::px(0.0));
        let h_lp = m.to(k_lp, &curve, LengthPercentage::px(80.0));

        // TransformOrigin
        let k_org = key!();
        let _ = m.to(k_org, &curve, TransformOrigin::CENTER);
        let h_org = m.to(k_org, &curve, TransformOrigin::TOP_LEFT);

        // Mid-flight check
        let _ = clock.run(1); // start clock
        let _ = clock.run(3); // ~50ms
        assert!(h_f32.get() > 0.0 && h_f32.get() < 10.0);
        assert!(h_tf.is_animating());
        assert!(h_tf_sized.is_animating());
        assert!(h_grad.is_animating());
        assert!(h_flt.is_animating());
        assert!(h_lp.is_animating());
        assert!(h_org.is_animating());

        // Settle check
        let _ = clock.run_until_settled();
        assert_eq!(h_f32.get(), 10.0);
        let expected_tf = crate::transform::TransformPose::from(
            TransformList::new().translate(Offset::with_fraction(1.0), 20.0),
        );
        assert_eq!(
            h_tf.get().resolve(reference),
            expected_tf.resolve(reference)
        );
        assert_eq!(
            h_tf_sized.get().resolve(reference),
            expected_tf.resolve(reference)
        );
        assert_eq!(h_grad.get().as_single(), Some(&g_b));
        assert_eq!(h_flt.get(), f_b);
        assert_eq!(
            h_flt.get().filters()[0],
            Filter::Blur(crate::values::Length::px(12.0))
        );
        assert_eq!(h_lp.get(), LengthPercentage::px(80.0));
        assert_eq!(h_org.get(), TransformOrigin::TOP_LEFT);

        // Verify `Degrees` works in TransformList too
        let k_rot = key!();
        let _ = m.to(k_rot, &curve, TransformList::new().rotate(Degrees(0.0)));
        let h_rot = m.to(k_rot, &curve, TransformList::new().rotate(Degrees(90.0)));
        let _ = clock.run_until_settled();
        assert_eq!(
            h_rot.get().resolve(Size::UNIT),
            crate::transform::TransformPose::from(TransformList::new().rotate(Degrees(90.0)))
                .resolve(Size::UNIT)
        );
    }

    /// A frame is charged the real time since the last one, however long:
    /// one 500 ms frame lands exactly where two 250 ms frames do.
    #[test]
    fn a_long_frame_is_charged_in_full() {
        use crate::curves::SMOOTH;

        let start = Instant::now();
        let run = |frames: &[Duration]| {
            let m = Motion::new();
            m.declare_at(Some(start));
            let k = key!();
            let _ = m.to(k, SMOOTH, 0.0_f32);
            let h = m.to(k, SMOOTH, 100.0_f32);
            let mut at = start;
            let _ = m.tick(at);
            for frame in frames {
                at += *frame;
                let _ = m.tick(at);
            }
            h.get()
        };
        let long = run(&[Duration::from_millis(500)]);
        // Exact: tracks are closed-form in local time, so both engines
        // evaluate the spring at the same 500 ms.
        assert_eq!(long, run(&[Duration::from_millis(250); 2]));
        let quarter = run(&[Duration::from_millis(250)]);
        assert!(
            long > quarter,
            "500 ms moves the spring further than 250 ms: {quarter} -> {long}"
        );
    }

    /// A run declared while frames flow starts at the real instant it is
    /// declared, however long after the last frame that is.
    #[test]
    fn a_declaration_long_after_the_last_frame_starts_when_it_is_made() {
        let m = Motion::new();
        let start = Instant::now();
        m.declare_at(Some(start));
        let linear = Curve::ease(crate::TimingFunction::Linear, Duration::from_secs(2));

        // Something keeps the engine moving.
        let busy = key!();
        let _ = m.to(busy, &linear, 0.0_f32);
        let _ = m.to(busy, &linear, 1.0_f32);
        let _ = m.tick(start);
        let _ = m.tick(start + Duration::from_millis(16));

        // A second after that frame, a 2 s linear run is declared.
        m.declare_at(Some(start + Duration::from_millis(1016)));
        let k = key!();
        let _ = m.to(k, &linear, 0.0_f32);
        let value = m.to(k, &linear, 100.0_f32);

        // Half a second after its declaration it is a quarter of the way.
        let _ = m.tick(start + Duration::from_millis(1516));
        let shown = value.get();
        // Within 1e-3: whole-nanosecond engine time against f32 easing.
        assert!((shown - 25.0).abs() < 1e-3, "{shown}");
    }

    /// `STEP_START` must publish its jumped initial value on the
    /// very first redraw (including after a `dt = 0` idle wakeup tick), while
    /// delayed and reversed step curves respect their CSS boundaries.
    #[test]
    fn step_start_is_observable_immediately_on_first_redraw() {
        use crate::Repeat;
        use crate::timing::TimingFunction;

        let m = Motion::new();
        let start = Instant::now();
        m.declare_at(Some(start));

        let step_start = Curve::ease(TimingFunction::STEP_START, Duration::from_secs(1));
        let played = m.play(key!(), &step_start, 0.0_f32, 100.0);
        assert_eq!(
            played.get(),
            100.0,
            "play with STEP_START must display 100.0 immediately"
        );

        // `Motion::to` with zero-delay STEP_START must also publish 100.0 immediately.
        let k_to = key!();
        let _ = m.to(k_to, &step_start, 0.0_f32);
        let retargeted = m.to(k_to, &step_start, 100.0_f32);
        assert_eq!(
            retargeted.get(),
            100.0,
            "retarget with STEP_START must display 100.0 immediately"
        );

        // Delayed STEP_START must stay at `from` until delay elapses.
        let delayed_curve = step_start.clone().delayed(Duration::from_millis(200));
        let delayed = m.play(key!(), &delayed_curve, 0.0_f32, 100.0);
        assert_eq!(delayed.get(), 0.0, "delayed STEP_START holds `from`");

        // Reversed STEP_START acts like STEP_END: starts at 100.0 and holds until end.
        let rev_start = m.play(
            key!(),
            step_start.repeat(Repeat::ONCE.reverse()),
            0.0_f32,
            100.0,
        );
        assert_eq!(rev_start.get(), 100.0);

        // Reversed STEP_END: directed progress 1 at its very start (100.0,
        // Web Animations sets no before flag in the active phase), 0.0 from
        // the first moment after.
        let rev_end = m.play(
            key!(),
            Curve::ease(TimingFunction::STEP_END, Duration::from_secs(1))
                .repeat(Repeat::ONCE.reverse()),
            0.0_f32,
            100.0,
        );
        assert_eq!(rev_end.get(), 100.0);

        // Tick from idle (`dt = 0.0`): first redraw still observes 100.0.
        let status = m.tick(start);
        assert!(status.animating);
        assert_eq!(played.get(), 100.0);
        assert_eq!(retargeted.get(), 100.0);
        assert_eq!(delayed.get(), 0.0);
        assert_eq!(rev_start.get(), 100.0);
        assert_eq!(rev_end.get(), 100.0);

        // Advance in 50ms frames: still inside the 200ms delay at 150ms.
        let _ = m.tick(start + Duration::from_millis(50));
        assert_eq!(rev_end.get(), 0.0);
        let _ = m.tick(start + Duration::from_millis(100));
        let _ = m.tick(start + Duration::from_millis(150));
        assert_eq!(delayed.get(), 0.0);

        // Once past the 200ms delay, delayed STEP_START jumps to 100.0.
        let _ = m.tick(start + Duration::from_millis(200));
        let _ = m.tick(start + Duration::from_millis(216));
        assert_eq!(delayed.get(), 100.0);
    }

    /// Settling 1,000+ simultaneous structured `LengthPercentage`
    /// animations prunes every parent in linear time without quadratic scans.
    #[test]
    fn settling_many_structured_animations_prunes_cleanly() {
        use crate::values::LengthPercentage;
        use crate::{MotionKey, TimingFunction};

        const COUNT: usize = 1_200;
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(48));

        let mut handles = Vec::with_capacity(COUNT);
        for i in 0..COUNT {
            let k = MotionKey::unique();
            let complex = LengthPercentage::min([
                LengthPercentage::px(i as f32),
                LengthPercentage::fraction(0.5),
            ]);
            let simple = LengthPercentage::px((i as f32) + 10.0);
            let _ = m.to(k, &curve, complex);
            handles.push((m.to(k, &curve, simple.clone()), simple));
        }

        let frames = clock.run_until_settled();
        assert!(frames > 0);
        for (handle, expected) in &handles {
            assert_eq!(handle.get(), *expected);
        }
        // Every retired `min(...)` branch was pruned down to the single simple leaf.
        let tracks = m.0.tracks.lock().unwrap();
        // Each structured key keeps 1 anchor track + 2 scalar leaves (px, %).
        assert_eq!(tracks.len(), COUNT * 3);
    }

    /// A `STEP_START` layout change immediately publishes
    /// its jumped value outside `Track::advance`, and must still report
    /// `layout_invalid: true` whether ticked from idle (`dt == 0`) or directly
    /// with `dt > 0`, for both scalar and structured (`LengthPercentage`)
    /// layout tracks.
    #[test]
    fn step_start_layout_change_invalidates_scalar_and_structured_tracks() {
        use crate::timing::TimingFunction;
        use crate::values::LengthPercentage;

        let step_start = Curve::ease(TimingFunction::STEP_START, Duration::from_secs(1));

        // 1. Scalar layout track from idle (`dt == 0`) and while moving (`dt > 0`).
        let m = Motion::new();
        let k = key!();
        let h = m.to(k, &step_start, 0.0_f32);
        h.mark_tier(Tier::Layout);
        let h = m.to(k, &step_start, 100.0_f32);
        assert_eq!(h.get(), 100.0);

        let t0 = Instant::now();
        let s0 = m.tick(t0);
        assert!(s0.animating);
        assert!(
            s0.layout_invalid,
            "STEP_START scalar layout jump must invalidate layout on dt == 0 tick"
        );

        let s1 = m.tick(t0 + Duration::from_millis(16));
        assert!(s1.animating);
        assert!(!s1.layout_invalid, "holding 100.0 must not relayout again");

        // Now engine is already moving (`dt > 0` path): retarget again.
        let h = m.to(k, &step_start, 200.0_f32);
        assert_eq!(h.get(), 200.0);
        let s2 = m.tick(t0 + Duration::from_millis(32));
        assert!(s2.animating);
        assert!(
            s2.layout_invalid,
            "STEP_START scalar layout jump must invalidate layout on dt > 0 tick"
        );

        // 2. Structured `LengthPercentage` layout track (simple and expression).
        let m = Motion::new();
        let k = key!();
        let h = m.to(k, &step_start, LengthPercentage::px(0.0));
        h.mark_tier(Tier::Layout);
        let h = m.to(k, &step_start, LengthPercentage::px(100.0));
        assert_eq!(h.get(), LengthPercentage::px(100.0));

        let t0 = Instant::now();
        let s0 = m.tick(t0);
        assert!(s0.animating);
        assert!(
            s0.layout_invalid,
            "STEP_START structured layout jump must invalidate layout on dt == 0 tick"
        );

        let s1 = m.tick(t0 + Duration::from_millis(16));
        assert!(!s1.layout_invalid);

        // Expression retarget while moving (`dt > 0`).
        let expr =
            LengthPercentage::min([LengthPercentage::px(100.0), LengthPercentage::fraction(0.5)]);
        let h = m.to(k, &step_start, expr.clone());
        assert_eq!(h.get(), expr);
        let s2 = m.tick(t0 + Duration::from_millis(32));
        assert!(s2.animating);
        assert!(
            s2.layout_invalid,
            "STEP_START structured expression jump must invalidate layout on dt > 0 tick"
        );
    }

    /// `Motion::transition` must invalidate layout when an
    /// ended/progress track jumps out-of-tick (`STEP_START`, mid-flight
    /// `steps(2, jump-start)`) on both `dt == 0` and direct
    /// `dt > 0` ticks, and report `layout_invalid: false` on subsequent
    /// constant frames.
    #[test]
    fn transition_step_start_jumps_invalidate_layout() {
        use crate::timing::{StepPosition, TimingFunction};
        use crate::values::LengthPercentage;

        let step_start = Curve::ease(TimingFunction::STEP_START, Duration::from_secs(1));

        // 1. `Motion::transition`: STEP_START (10px -> 100px), `dt == 0` and `dt > 0`.
        let m = Motion::new();
        let k = key!();
        let h = m.transition(k, &step_start, LengthPercentage::px(10.0));
        h.mark_tier(Tier::Layout);
        let h = m.transition(k, &step_start, LengthPercentage::px(100.0));
        assert_eq!(h.get().resolve(100.0), 100.0);

        let mut now = Instant::now();
        let s0 = m.tick(now);
        assert!(s0.animating);
        assert!(
            s0.layout_invalid,
            "STEP_START transition jump must invalidate layout on dt == 0 tick"
        );

        now += Duration::from_millis(16);
        let s1 = m.tick(now);
        assert!(s1.animating);
        assert!(
            !s1.layout_invalid,
            "holding 100px after STEP_START must not relayout again"
        );

        // Engine is already moving (`dt > 0` path): retarget again to 200px.
        let h = m.transition(k, &step_start, LengthPercentage::px(200.0));
        assert_eq!(h.get().resolve(100.0), 200.0);
        now += Duration::from_millis(16);
        let s2 = m.tick(now);
        assert!(s2.animating);
        assert!(
            s2.layout_invalid,
            "STEP_START transition jump must invalidate layout on dt > 0 tick"
        );

        now += Duration::from_millis(16);
        let s3 = m.tick(now);
        assert!(!s3.layout_invalid);

        // 2. Mid-flight `steps(2, jump-start)`: progress already 0.5 -> new
        // initial 0.5 still represents a jump from `start = 0.0` (old pose).
        let jump_start_2 = Curve::ease(
            TimingFunction::Steps {
                count: 2,
                position: StepPosition::JumpStart,
            },
            Duration::from_secs(1),
        );
        let m_mid = Motion::new();
        let k_mid = key!();
        let hm = m_mid.transition(k_mid, &jump_start_2, LengthPercentage::px(0.0));
        hm.mark_tier(Tier::Layout);
        let hm = m_mid.transition(k_mid, &jump_start_2, LengthPercentage::px(100.0));
        assert_eq!(hm.get().resolve(100.0), 50.0);
        let mut t_mid = Instant::now();
        assert!(m_mid.tick(t_mid).layout_invalid);
        t_mid += Duration::from_millis(16);
        assert!(!m_mid.tick(t_mid).layout_invalid);
        let hm = m_mid.transition(k_mid, &jump_start_2, LengthPercentage::px(200.0));
        assert_eq!(hm.get().resolve(100.0), 125.0);
        t_mid += Duration::from_millis(16);
        assert!(
            m_mid.tick(t_mid).layout_invalid,
            "mid-flight steps(2, jump-start) jump must invalidate layout"
        );
    }

    /// `Motion::transform_with` (`Motion::to` on
    /// `TransformList`) must invalidate layout on `STEP_START` jumps (`dt == 0`
    /// and direct `dt > 0`), and a delayed transition holding its pose at
    /// `start = 0.0` must NOT spuriously set `layout_invalid: true`.
    #[test]
    fn transform_with_step_start_and_delayed_transition_layout_invalidation() {
        use crate::timing::TimingFunction;
        use crate::transform::TransformList;
        use crate::values::LengthPercentage;
        use iced_core::Size;

        let step_start = Curve::ease(TimingFunction::STEP_START, Duration::from_secs(1));

        // 1. `Motion::transform_with`: STEP_START (`dt == 0` and direct `dt > 0`).
        let m_tf = Motion::new();
        let k_tf = key!();
        let tf_a = TransformList::default().translate_x(LengthPercentage::px(10.0));
        let tf_b = TransformList::default().translate_x(LengthPercentage::px(100.0));
        let tf_c = TransformList::default().translate_x(LengthPercentage::px(200.0));
        let h_tf = m_tf.to(k_tf, &step_start, tf_a);
        h_tf.mark_tier(Tier::Layout);
        let h_tf = m_tf.to(k_tf, &step_start, tf_b.clone());
        assert_eq!(h_tf.get().resolve(Size::new(100.0, 100.0)), tf_b);

        let mut t_tf = Instant::now();
        let st0 = m_tf.tick(t_tf);
        assert!(st0.animating);
        assert!(
            st0.layout_invalid,
            "STEP_START transform_with jump must invalidate layout on dt == 0 tick"
        );
        t_tf += Duration::from_millis(16);
        let st1 = m_tf.tick(t_tf);
        assert!(st1.animating);
        assert!(!st1.layout_invalid);

        let h_tf = m_tf.to(k_tf, &step_start, tf_c.clone());
        assert_eq!(h_tf.get().resolve(Size::new(100.0, 100.0)), tf_c);
        t_tf += Duration::from_millis(16);
        let st2 = m_tf.tick(t_tf);
        assert!(st2.animating);
        assert!(
            st2.layout_invalid,
            "STEP_START transform_with jump must invalidate layout on dt > 0 tick"
        );
        t_tf += Duration::from_millis(16);
        assert!(!m_tf.tick(t_tf).layout_invalid);

        // 2. Delayed transition (linear ease and STEP_START): holds old pose at
        // `start = 0.0`, so `dt == 0` and delay frames must NOT spuriously set
        // `layout_invalid: true`.
        for curve in [
            Curve::ease(TimingFunction::Linear, Duration::from_millis(300))
                .delayed(Duration::from_millis(200)),
            step_start.delayed(Duration::from_millis(200)),
        ] {
            let m_del = Motion::new();
            let k_del = key!();
            let h_del = m_del.transition(k_del, &curve, LengthPercentage::px(10.0));
            h_del.mark_tier(Tier::Layout);
            let h_del = m_del.transition(k_del, &curve, LengthPercentage::px(100.0));
            assert_eq!(h_del.get().resolve(100.0), 10.0);

            let mut t_del = Instant::now();
            let sd0 = m_del.tick(t_del);
            assert!(sd0.animating);
            assert!(
                !sd0.layout_invalid,
                "delayed transition holding pose must not spuriously invalidate layout on dt == 0"
            );

            for _ in 0..3 {
                t_del += Duration::from_millis(50);
                let sd = m_del.tick(t_del);
                assert!(sd.animating);
                assert!(
                    !sd.layout_invalid,
                    "delayed transition holding pose must not invalidate layout during delay"
                );
                assert_eq!(h_del.get().resolve(100.0), 10.0);
            }

            t_del += Duration::from_millis(66);
            let sd_after = m_del.tick(t_del);
            assert!(
                sd_after.layout_invalid,
                "transition must invalidate layout once delay finishes and value moves"
            );
            assert!(h_del.get().resolve(100.0) > 10.0);
        }
    }

    /// Changing only the curve of a `Motion::transition` to a delayed curve
    /// must not leave `outside = true`: when settled at `10.0`, `get()` must
    /// stay `10.0` (not snap back to `0.0` forever); when mid-flight, `get()`
    /// must hold the mid-flight pose during the delay rather than snapping
    /// back to the segment's base.
    #[test]
    fn transition_curve_only_change_to_delayed_curve_never_snaps_to_base() {
        use crate::repeat::Repeat;
        use crate::timing::TimingFunction;
        use crate::{Interpolate, InterpolateContext};

        #[derive(Debug, Clone, Copy, PartialEq)]
        struct Scalar(f32);

        impl Interpolate for Scalar {
            fn interpolate(&self, to: &Self, t: f32, _: &InterpolateContext) -> Self {
                Self(self.0 + (to.0 - self.0) * t)
            }
        }

        let linear = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));
        let delayed_ease = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Duration::from_secs(1));
        let delayed_reversed = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Duration::from_secs(1))
            .repeat(Repeat::ONCE.reverse());
        let delayed_spring = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)))
            .delayed(Duration::from_secs(1));

        // 1. Settled transition at 10.0, then curve-only change to a delayed curve.
        for delayed in [&delayed_ease, &delayed_reversed, &delayed_spring] {
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let _ = m.transition(k, &linear, Scalar(0.0));
            let h = m.transition(k, &linear, Scalar(10.0));
            let _ = m.tick(epoch);
            let _ = m.tick(epoch + Duration::from_secs(1));
            assert_eq!(h.get(), Scalar(10.0));
            assert_eq!(h.target(), Scalar(10.0));
            assert!(!h.is_animating());

            // Change ONLY the curve to a delayed one.
            let h = m.transition(k, delayed, Scalar(10.0));
            assert_eq!(h.get(), Scalar(10.0), "immediately after curve change");
            assert_eq!(h.target(), Scalar(10.0));
            assert!(!h.is_animating());

            for step in 1..=5 {
                let _ = m.tick(epoch + Duration::from_secs(1) + Duration::from_millis(step * 400));
                assert_eq!(h.get(), Scalar(10.0), "tick {step}");
                assert_eq!(h.target(), Scalar(10.0), "tick {step}");
                assert!(!h.is_animating(), "tick {step}");
            }
        }

        // 2. Mid-flight transition (at 4.0), then curve-only change to a delayed curve.
        for (delayed, final_target) in [
            (&delayed_ease, Scalar(10.0)),
            (&delayed_reversed, Scalar(4.0)),
            (&delayed_spring, Scalar(10.0)),
        ] {
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let _ = m.transition(k, &linear, Scalar(0.0));
            let h = m.transition(k, &linear, Scalar(10.0));
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(400);
            let _ = m.tick(t_mid);
            assert_eq!(h.get(), Scalar(4.0));
            assert!(h.is_animating());

            let h = m.transition(k, delayed, Scalar(10.0));
            assert_eq!(
                h.get(),
                Scalar(4.0),
                "mid-flight pose held immediately on delayed curve change"
            );
            assert!(h.is_animating());

            // Throughout the 1s delay, pose stays at 4.0 (never snaps to base 0.0).
            for ms in [100_u64, 500, 900] {
                let _ = m.tick(t_mid + Duration::from_millis(ms));
                assert_eq!(
                    h.get(),
                    Scalar(4.0),
                    "mid-flight pose held during delay at +{ms}ms"
                );
            }

            // After delay + active duration, settles on expected rest.
            let _ = m.tick(t_mid + Duration::from_secs(5));
            assert_eq!(h.get(), final_target);
            assert!(!h.is_animating());
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn ended_track_ignores_fill_and_holds_during_delay() {
        use crate::Fill;
        use crate::repeat::Repeat;
        use crate::timing::TimingFunction;
        use crate::transform::TransformList;
        use crate::values::LengthPercentage;
        use iced::Size;

        let size = Size::new(100.0, 100.0);

        // 1a: Fill::None and Fill::Backwards must not snap transitions / TransformList / blend retire back to start.
        for fill in [Fill::None, Fill::Backwards] {
            let curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1)).fill(fill);

            // Motion::transition
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let _ = m.transition(k, &curve, LengthPercentage::px(0.0));
            let h = m.transition(k, &curve, LengthPercentage::px(10.0));
            let _ = m.tick(epoch);
            let _ = m.tick(epoch + Duration::from_secs(2));
            assert_eq!(
                h.get().resolve(100.0),
                10.0,
                "transition settled with {fill:?}"
            );
            assert_eq!(
                h.target().resolve(100.0),
                10.0,
                "transition target with {fill:?}"
            );
            let h = m.transition(k, &curve, LengthPercentage::px(10.0));
            assert_eq!(
                h.get().resolve(100.0),
                10.0,
                "transition re-declared with {fill:?}"
            );

            // Motion::to::<TransformList>
            let kt = key!();
            let from_t = TransformList::new().translate(0.0, 0.0);
            let to_t = TransformList::new().translate(100.0, 0.0);
            let _ = m.to(kt, &curve, from_t);
            let ht = m.to(kt, &curve, to_t.clone());
            let _ = m.tick(epoch + Duration::from_secs(2));
            let _ = m.tick(epoch + Duration::from_secs(4));
            assert_eq!(
                ht.get().resolve(size),
                to_t,
                "TransformList settled with {fill:?}"
            );
            let ht = m.to(kt, &curve, to_t.clone());
            assert_eq!(
                ht.get().resolve(size),
                to_t,
                "TransformList re-declared with {fill:?}"
            );

            // Blend Motion::retire
            let kr = key!();
            let _ = m.transition(
                kr,
                &curve,
                crate::path::DashPattern::solid().with_offset(10.0),
            );
            let hr = m.retire(
                kr,
                &curve,
                crate::path::DashPattern::solid().with_offset(0.0),
            );
            let _ = m.tick(epoch + Duration::from_secs(4));
            let _ = m.tick(epoch + Duration::from_secs(6));
            assert_eq!(hr.get().offset(), 0.0, "blend retire settled with {fill:?}");
            assert_eq!(
                hr.target().offset(),
                0.0,
                "blend retire target with {fill:?}"
            );
        }

        // 1b: Positive delay + RepeatDirection::Reverse holds start pose during delay.
        let delayed_rev = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Duration::from_secs(1))
            .repeat(Repeat::ONCE.reverse());

        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let k = key!();
        let _ = m.transition(k, &delayed_rev, LengthPercentage::px(0.0));
        let h = m.transition(k, &delayed_rev, LengthPercentage::px(10.0));
        assert_eq!(
            h.get().resolve(100.0),
            0.0,
            "transition must hold start pose immediately during positive delay with Reverse"
        );
        let _ = m.tick(epoch);
        let _ = m.tick(epoch + Duration::from_millis(500));
        assert_eq!(
            h.get().resolve(100.0),
            0.0,
            "transition must hold start pose mid-delay with Reverse"
        );

        let kt = key!();
        let from_t = TransformList::new().translate(0.0, 0.0);
        let to_t = TransformList::new().translate(100.0, 0.0);
        let _ = m.to(kt, &delayed_rev, from_t.clone());
        let ht = m.to(kt, &delayed_rev, to_t);
        assert_eq!(
            ht.get().resolve(size),
            from_t,
            "TransformList must hold start pose during positive delay with Reverse"
        );
    }

    #[test]
    fn enter_ignores_fill_and_stays_settled_at_target() {
        use crate::Fill;
        use crate::path::DashPattern;
        use crate::timing::TimingFunction;
        use crate::values::LengthPercentage;

        let dash = |x: f32| DashPattern::solid().with_offset(x);

        for fill in [Fill::None, Fill::Backwards] {
            let curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1)).fill(fill);
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));

            // Plain (slots) enter
            let ks = key!();
            let hs = m.enter(ks, &curve, 0.0_f32, 10.0_f32);
            // Structured enter
            let kst = key!();
            let hst = m.enter(
                kst,
                &curve,
                LengthPercentage::px(0.0),
                LengthPercentage::px(10.0),
            );
            // Blend enter
            let kb = key!();
            let hb = m.enter(kb, &curve, dash(0.0), dash(10.0));

            let _ = m.tick(epoch);
            let _ = m.tick(epoch + Duration::from_secs(2));

            assert_eq!(hs.get(), 10.0, "enter_slots settled with {fill:?}");
            assert_eq!(hs.target(), 10.0, "enter_slots target with {fill:?}");
            assert_eq!(
                hst.get().resolve(100.0),
                10.0,
                "enter_structured settled with {fill:?}"
            );
            assert_eq!(
                hst.target().resolve(100.0),
                10.0,
                "enter_structured target with {fill:?}"
            );
            assert_eq!(hb.get().offset(), 10.0, "enter_blend settled with {fill:?}");
            assert_eq!(
                hb.target().offset(),
                10.0,
                "enter_blend target with {fill:?}"
            );

            // Re-declare on subsequent build: stays at 10.0.
            let hs2 = m.enter(ks, &curve, 0.0_f32, 10.0_f32);
            let hst2 = m.enter(
                kst,
                &curve,
                LengthPercentage::px(0.0),
                LengthPercentage::px(10.0),
            );
            let hb2 = m.enter(kb, &curve, dash(0.0), dash(10.0));
            assert_eq!(hs2.get(), 10.0, "enter_slots re-declared with {fill:?}");
            assert_eq!(
                hst2.get().resolve(100.0),
                10.0,
                "enter_structured re-declared with {fill:?}"
            );
            assert_eq!(
                hb2.get().offset(),
                10.0,
                "enter_blend re-declared with {fill:?}"
            );
        }
    }

    #[test]
    fn enter_blend_preserves_entering_presence_across_rebuilds() {
        use crate::Presence;
        use crate::path::DashPattern;
        use crate::timing::TimingFunction;
        use crate::values::LengthPercentage;

        let dash = |x: f32| DashPattern::solid().with_offset(x);
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));
        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let kb = key!();
        let ks = key!();

        let _ = m.enter(kb, &curve, dash(0.0), dash(10.0));
        let _ = m.enter(
            ks,
            &curve,
            LengthPercentage::px(0.0),
            LengthPercentage::px(10.0),
        );
        assert_eq!(m.presence(kb), Presence::Entering);
        assert_eq!(m.presence(ks), Presence::Entering);

        let _ = m.tick(epoch);
        let _ = m.tick(epoch + Duration::from_millis(300));
        assert_eq!(m.presence(kb), Presence::Entering);
        assert_eq!(m.presence(ks), Presence::Entering);

        // Rebuild mid-entrance must preserve `Presence::Entering`.
        let _ = m.enter(kb, &curve, dash(0.0), dash(10.0));
        let _ = m.enter(
            ks,
            &curve,
            LengthPercentage::px(0.0),
            LengthPercentage::px(10.0),
        );
        assert_eq!(
            m.presence(kb),
            Presence::Entering,
            "re-declaring blend enter mid-entrance must keep Presence::Entering"
        );
        assert_eq!(
            m.presence(ks),
            Presence::Entering,
            "re-declaring structured enter mid-entrance must keep Presence::Entering"
        );

        let _ = m.tick(epoch + Duration::from_secs(2));
        assert_eq!(m.presence(kb), Presence::Present);
        assert_eq!(m.presence(ks), Presence::Present);
    }

    #[test]
    fn play_blend_resets_reversal_for_subsequent_transitions() {
        use crate::path::DashPattern;
        use crate::timing::TimingFunction;

        let dash = |x: f32| DashPattern::solid().with_offset(x);

        // 4a-1: play_blend on existing key resets `reversal.curve` so a subsequent
        // transition switching back to the prior curve is NOT silently ignored.
        let fast = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
        let slow = Curve::ease(TimingFunction::Linear, Duration::from_secs(10));
        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let k = key!();

        let _ = m.transition(k, &fast, dash(0.0));
        let _ = m.play(k, &slow, dash(0.0), dash(100.0));
        let _ = m.tick(epoch);
        let t_switch = epoch + Duration::from_millis(100);
        let _ = m.tick(t_switch);
        crate::testing::declare_at(&m, Some(t_switch));
        let h = m.transition(k, &fast, dash(100.0));
        let _ = m.tick(t_switch + Duration::from_millis(250));
        assert_eq!(
            h.get().offset(),
            100.0,
            "transition switching curve back to pre-play curve must not be ignored due to stale Reversal"
        );

        // 4a-2: play_blend resets `reversal.start`/`factor`/`curve` so a transition
        // mid-flight during a spring play does NOT spuriously shorten against stale ease state.
        let ease_1s = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));
        let spring = Curve::spring(SpringParams::new(0.0, Duration::from_secs(1)));
        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let k = key!();

        let _ = m.transition(k, &ease_1s, dash(0.0));
        let _ = m.play(k, &spring, dash(50.0), dash(100.0));
        let _ = m.tick(epoch);
        let t_mid = epoch + Duration::from_millis(100);
        let _ = m.tick(t_mid);
        crate::testing::declare_at(&m, Some(t_mid));
        let h = m.transition(k, &ease_1s, dash(0.0));
        let _ = m.tick(t_mid + Duration::from_millis(500));
        assert!(
            h.is_animating(),
            "transition after spring play must not spuriously shorten via stale Reversal"
        );
        assert!(
            h.get().offset() > 10.0,
            "expected still ~halfway at 500ms, got {}",
            h.get().offset()
        );
    }

    #[test]
    fn play_blend_fill_none_rest_and_outside_handoff_to_transition() {
        use crate::Fill;
        use crate::path::DashPattern;
        use crate::timing::TimingFunction;

        let dash = |x: f32| DashPattern::solid().with_offset(x);

        // 4b: play_blend with Fill::None sets rest to base, and subsequent transition respects outside.
        let curve2 = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));
        let fill_none =
            Curve::ease(TimingFunction::Linear, Duration::from_secs(1)).fill(Fill::None);
        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let k = key!();

        let _ = m.transition(k, &curve2, dash(50.0));
        let h = m.play(k, &fill_none, dash(0.0), dash(100.0));
        assert_eq!(
            h.target().offset(),
            50.0,
            "Fill::None play_blend rest must match settled base"
        );
        let _ = m.tick(epoch);
        let _ = m.tick(epoch + Duration::from_secs(2));
        assert_eq!(h.get().offset(), 50.0);
        assert_eq!(h.target().offset(), 50.0);

        // Transition to a new target must start from settled base (50.0), not teleport to from (0.0).
        let t_handoff = epoch + Duration::from_secs(2);
        crate::testing::declare_at(&m, Some(t_handoff));
        let h = m.transition(k, &curve2, dash(200.0));
        assert_eq!(
            h.get().offset(),
            50.0,
            "transition after Fill::None play must start from base, not teleport to old from"
        );
        let _ = m.tick(t_handoff + Duration::from_millis(500));
        assert!((h.get().offset() - 125.0).abs() < 1e-3);
        let _ = m.tick(t_handoff + Duration::from_secs(2));
        assert_eq!(h.get().offset(), 200.0);

        // Also: transition targeting the old play's `to` while settled at `base` (outside == true).
        let k2 = key!();
        let t0 = epoch + Duration::from_secs(5);
        crate::testing::declare_at(&m, Some(t0));
        let _ = m.transition(k2, &curve2, dash(50.0));
        let h2 = m.play(k2, &fill_none, dash(0.0), dash(100.0));
        let _ = m.tick(t0);
        let _ = m.tick(t0 + Duration::from_secs(2));
        assert_eq!(h2.get().offset(), 50.0);
        let t1 = t0 + Duration::from_secs(2);
        crate::testing::declare_at(&m, Some(t1));
        let h2 = m.transition(k2, &curve2, dash(100.0));
        assert_eq!(
            h2.get().offset(),
            50.0,
            "transition to play's old `to` while outside must start from base 50.0"
        );
        let _ = m.tick(t1 + Duration::from_secs(2));
        assert_eq!(h2.get().offset(), 100.0);
    }

    #[test]
    fn to_and_retire_after_fill_none_or_backwards_play_same_curve_and_target() {
        use crate::Fill;
        use crate::Presence;
        use crate::timing::TimingFunction;

        for fill in [Fill::None, Fill::Backwards] {
            let curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1)).fill(fill);

            // 1. Plain track: settled after Fill::None/Backwards play back at base (50.0),
            // then `to` with the exact same curve and target (100.0).
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let ks = key!();
            let _ = m.to(ks, &curve, 50.0_f32);
            let hs = m.play(ks, &curve, 0.0_f32, 100.0_f32);
            let _ = m.tick(epoch);
            let t_end = epoch + Duration::from_secs(2);
            let _ = m.tick(t_end);
            assert_eq!(hs.get(), 50.0);

            crate::testing::declare_at(&m, Some(t_end));
            let hs = m.to(ks, &curve, 100.0_f32);
            assert_eq!(
                hs.target(),
                100.0,
                "to() after settled {fill:?} play must update target"
            );
            assert!(
                hs.is_animating(),
                "to() after settled {fill:?} play must start animating"
            );
            let _ = m.tick(t_end + Duration::from_secs(2));
            assert_eq!(
                hs.get(),
                100.0,
                "to() after {fill:?} play must settle at 100.0"
            );

            // Idempotency: re-declaring after conversion does not restart.
            let t_after = t_end + Duration::from_secs(2);
            crate::testing::declare_at(&m, Some(t_after));
            let hs_idem = m.to(ks, &curve, 100.0_f32);
            assert!(!hs_idem.is_animating());
            assert_eq!(hs_idem.get(), 100.0);

            // 2. Plain track: mid-flight `to` with same curve and target converts
            // one-shot into transition so it settles at 100.0 instead of snapping back.
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let ks = key!();
            let _ = m.to(ks, &curve, 50.0_f32);
            let _ = m.play(ks, &curve, 0.0_f32, 100.0_f32);
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(500);
            let _ = m.tick(t_mid);

            crate::testing::declare_at(&m, Some(t_mid));
            let hs = m.to(ks, &curve, 100.0_f32);
            assert_eq!(
                hs.target(),
                100.0,
                "mid-flight to() over {fill:?} play must set target to 100.0"
            );
            let _ = m.tick(t_mid + Duration::from_secs(2));
            assert_eq!(
                hs.get(),
                100.0,
                "mid-flight to() over {fill:?} play must settle at 100.0, not snap back to base"
            );

            // 3. Plain track: `retire` after settled play with same curve and target.
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let kr = key!();
            let _ = m.to(kr, &curve, 50.0_f32);
            let _ = m.play(kr, &curve, 0.0_f32, 100.0_f32);
            let _ = m.tick(epoch);
            let t_end = epoch + Duration::from_secs(2);
            let _ = m.tick(t_end);

            crate::testing::declare_at(&m, Some(t_end));
            let hr = m.retire(kr, &curve, 100.0_f32);
            assert_eq!(m.presence(kr), Presence::Exiting);
            assert_eq!(hr.target(), 100.0);
            let _ = m.tick(t_end + Duration::from_secs(2));
            assert_eq!(hr.get(), 100.0);
            assert_eq!(m.presence(kr), Presence::Gone);
        }
    }

    #[test]
    fn transition_and_retire_after_fill_none_or_backwards_play_blend_same_curve_and_target() {
        use crate::Fill;
        use crate::Presence;
        use crate::path::DashPattern;
        use crate::timing::TimingFunction;

        let dash = |x: f32| DashPattern::solid().with_offset(x);

        for fill in [Fill::None, Fill::Backwards] {
            let curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1)).fill(fill);

            // 1. Blend track: mid-flight `transition` with same curve and target
            // must convert one-shot into transition so it settles at 100.0.
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let kb = key!();
            let _ = m.transition(kb, &curve, dash(50.0));
            let _ = m.play(kb, &curve, dash(0.0), dash(100.0));
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(500);
            let _ = m.tick(t_mid);

            crate::testing::declare_at(&m, Some(t_mid));
            let hb = m.transition(kb, &curve, dash(100.0));
            assert_eq!(
                hb.target().offset(),
                100.0,
                "mid-flight transition() over {fill:?} play_blend must update target to 100"
            );
            let _ = m.tick(t_mid + Duration::from_secs(2));
            assert_eq!(
                hb.get().offset(),
                100.0,
                "mid-flight transition() over {fill:?} play_blend must settle at 100, not snap back"
            );

            // Idempotency: re-declaring after conversion does not restart.
            let t_after = t_mid + Duration::from_secs(2);
            crate::testing::declare_at(&m, Some(t_after));
            let hb_idem = m.transition(kb, &curve, dash(100.0));
            assert!(!hb_idem.is_animating());
            assert_eq!(hb_idem.get().offset(), 100.0);

            // 2. Blend track: mid-flight `retire` with same curve and target.
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let krb = key!();
            let _ = m.transition(krb, &curve, dash(50.0));
            let _ = m.play(krb, &curve, dash(0.0), dash(100.0));
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(500);
            let _ = m.tick(t_mid);

            crate::testing::declare_at(&m, Some(t_mid));
            let hrb = m.retire(krb, &curve, dash(100.0));
            assert_eq!(hrb.target().offset(), 100.0);
            assert_eq!(m.presence(krb), Presence::Exiting);
            let _ = m.tick(t_mid + Duration::from_secs(2));
            assert_eq!(hrb.get().offset(), 100.0);
            assert_eq!(m.presence(krb), Presence::Gone);
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn ended_track_already_at_target_after_outside_or_alternating_rest() {
        use crate::Delay;
        use crate::EventKind;
        use crate::Fill;
        use crate::Presence;
        use crate::Repeat;
        use crate::path::DashPattern;
        use crate::timing::TimingFunction;
        use crate::transform::TransformList;
        use iced_core::Size;

        let dash = |x: f32| DashPattern::solid().with_offset(x);
        let size = Size::new(100.0, 100.0);
        let tf_a = TransformList::new().translate(10.0, 0.0);
        let tf_b = TransformList::new().translate(110.0, 0.0);
        let tf_x = TransformList::new().translate(50.0, 0.0);

        let ease_1s = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));

        // 1. Settled after Fill::None / Fill::Backwards play A -> B (rests at base == A):
        //    - to/transition(A) stays settled, no Run
        //    - enter(X, A) stays settled, no Run
        //    - retire(A) reports Presence::Gone immediately, no Run
        //    - to/transition(B) still animates smoothly A -> B
        for fill in [Fill::None, Fill::Backwards] {
            let play_curve = ease_1s.clone().fill(fill);

            // Blend-backed type (`DashPattern`)
            let m = Motion::new();
            let epoch = Instant::now();
            let t_end = epoch + Duration::from_secs(2);
            let k_to = key!();
            let k_enter = key!();
            let k_retire = key!();
            let k_other = key!();

            crate::testing::declare_at(&m, Some(epoch));
            for k in [k_to, k_enter, k_retire, k_other] {
                let _ = m.transition(k, &ease_1s, dash(10.0));
                let _ = m.play(k, &play_curve, dash(10.0), dash(110.0));
            }
            let _ = m.tick(epoch);
            let _ = m.tick(t_end);
            let _ = m.drain_events();

            crate::testing::declare_at(&m, Some(t_end));
            let h_to = m.transition(k_to, &play_curve, dash(10.0));
            assert!(
                !h_to.is_animating(),
                "{fill:?} blend to(A) must stay settled"
            );
            assert_eq!(h_to.get().offset(), 10.0);
            assert_eq!(h_to.target().offset(), 10.0);

            let h_enter = m.enter(k_enter, &play_curve, dash(50.0), dash(10.0));
            assert!(
                !h_enter.is_animating(),
                "{fill:?} blend enter(X, A) must stay settled"
            );
            assert_eq!(m.presence(k_enter), Presence::Present);
            assert_eq!(h_enter.get().offset(), 10.0);

            let h_retire = m.retire(k_retire, &play_curve, dash(10.0));
            assert!(
                !h_retire.is_animating(),
                "{fill:?} blend retire(A) must stay settled"
            );
            assert_eq!(
                m.presence(k_retire),
                Presence::Gone,
                "{fill:?} blend retire(A) must be Presence::Gone at once"
            );
            assert_eq!(h_retire.get().offset(), 10.0);
            assert!(!m.is_animating());
            assert!(
                m.drain_events().is_empty(),
                "{fill:?} blend targeting resting base must emit no events"
            );

            // Re-declaring is idempotent.
            let h_idem = m.transition(k_to, &play_curve, dash(10.0));
            assert!(!h_idem.is_animating());
            assert_eq!(m.drain_events(), Vec::new());

            // Targeting B (!= A) must still animate smoothly from A to B.
            let h_other = m.transition(k_other, &play_curve, dash(110.0));
            assert!(h_other.is_animating());
            assert_eq!(h_other.get().offset(), 10.0);
            assert_eq!(h_other.target().offset(), 110.0);
            let events = m.drain_events();
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k_other && e.kind == EventKind::Run),
                "{fill:?} blend to(B) must emit Run"
            );
            let _ = m.tick(t_end + Duration::from_millis(500));
            assert!((h_other.get().offset() - 60.0).abs() < 1e-3);
            let _ = m.tick(t_end + Duration::from_secs(2));
            assert_eq!(h_other.get().offset(), 110.0);
            assert!(!h_other.is_animating());

            // `TransformList`
            let m = Motion::new();
            let kt_to = key!();
            let kt_enter = key!();
            let kt_retire = key!();
            let kt_other = key!();

            crate::testing::declare_at(&m, Some(epoch));
            for k in [kt_to, kt_enter, kt_retire, kt_other] {
                let _ = m.to(k, &ease_1s, tf_a.clone());
                let _ = m.play(k, &play_curve, tf_a.clone(), tf_b.clone());
            }
            let _ = m.tick(epoch);
            let _ = m.tick(t_end);
            let _ = m.drain_events();

            crate::testing::declare_at(&m, Some(t_end));
            let ht_to = m.to(kt_to, &play_curve, tf_a.clone());
            assert!(
                !ht_to.is_animating(),
                "{fill:?} transform to(A) must stay settled"
            );
            assert_eq!(ht_to.get().resolve(size), tf_a);
            assert_eq!(ht_to.target().resolve(size), tf_a);

            let ht_enter = m.enter(kt_enter, &play_curve, tf_x.clone(), tf_a.clone());
            assert!(
                !ht_enter.is_animating(),
                "{fill:?} transform enter(X, A) must stay settled"
            );
            assert_eq!(m.presence(kt_enter), Presence::Present);
            assert_eq!(ht_enter.get().resolve(size), tf_a);

            let ht_retire = m.retire(kt_retire, &play_curve, tf_a.clone());
            assert!(
                !ht_retire.is_animating(),
                "{fill:?} transform retire(A) must stay settled"
            );
            assert_eq!(
                m.presence(kt_retire),
                Presence::Gone,
                "{fill:?} transform retire(A) must be Presence::Gone at once"
            );
            assert_eq!(ht_retire.get().resolve(size), tf_a);
            assert!(!m.is_animating());
            assert!(
                m.drain_events().is_empty(),
                "{fill:?} transform targeting resting base must emit no events"
            );

            // Targeting B (!= A) must still animate smoothly from A to B.
            let ht_other = m.to(kt_other, &play_curve, tf_b.clone());
            assert!(ht_other.is_animating());
            assert_eq!(ht_other.get().resolve(size), tf_a);
            assert_eq!(ht_other.target().resolve(size), tf_b);
            let events = m.drain_events();
            assert!(
                events
                    .iter()
                    .any(|e| e.key == kt_other && e.kind == EventKind::Run),
                "{fill:?} transform to(B) must emit Run"
            );
            let _ = m.tick(t_end + Duration::from_millis(500));
            assert_eq!(
                ht_other.get().resolve(size),
                TransformList::new().translate(60.0, 0.0)
            );
            let _ = m.tick(t_end + Duration::from_secs(2));
            assert_eq!(ht_other.get().resolve(size), tf_b);
            assert!(!ht_other.is_animating());
        }

        // 2. Interrupted mid-delay during Fill::None play (running == true, was_outside == true)
        //    while resting at base == A: Cancel must fire, no spurious Run, retire is Gone;
        //    targeting B (!= A) mid-delay emits Cancel + Run and animates A -> B.
        let delayed_none = ease_1s
            .clone()
            .with_delay(Delay::after(Duration::from_millis(500)))
            .fill(Fill::None);
        let m = Motion::new();
        let epoch = Instant::now();
        let t_delay = epoch + Duration::from_millis(200);
        let kb_to = key!();
        let kb_retire = key!();
        let kb_other = key!();
        let kt_to = key!();
        let kt_retire = key!();
        let kt_other = key!();

        crate::testing::declare_at(&m, Some(epoch));
        for k in [kb_to, kb_retire, kb_other] {
            let _ = m.transition(k, &ease_1s, dash(10.0));
            let _ = m.play(k, &delayed_none, dash(50.0), dash(110.0));
        }
        for k in [kt_to, kt_retire, kt_other] {
            let _ = m.to(k, &ease_1s, tf_a.clone());
            let _ = m.play(k, &delayed_none, tf_x.clone(), tf_b.clone());
        }
        let _ = m.tick(epoch);
        let _ = m.tick(t_delay);
        let _ = m.drain_events();

        crate::testing::declare_at(&m, Some(t_delay));
        let hb_to = m.transition(kb_to, &ease_1s, dash(10.0));
        let hb_retire = m.retire(kb_retire, &ease_1s, dash(10.0));
        let ht_to = m.to(kt_to, &ease_1s, tf_a.clone());
        let ht_retire = m.retire(kt_retire, &ease_1s, tf_a.clone());

        assert!(!hb_to.is_animating());
        assert!(!hb_retire.is_animating());
        assert!(!ht_to.is_animating());
        assert!(!ht_retire.is_animating());
        assert_eq!(m.presence(kb_retire), Presence::Gone);
        assert_eq!(m.presence(kt_retire), Presence::Gone);
        assert_eq!(hb_to.get().offset(), 10.0);
        assert_eq!(ht_to.get().resolve(size), tf_a);

        let events = m.drain_events();
        for k in [kb_to, kb_retire, kt_to, kt_retire] {
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k && e.kind == EventKind::Cancel),
                "mid-delay interruption must emit Cancel"
            );
            assert!(
                !events
                    .iter()
                    .any(|e| e.key == k && e.kind == EventKind::Run),
                "mid-delay interruption targeting resting base must not emit Run"
            );
        }

        let hb_other = m.transition(kb_other, &ease_1s, dash(110.0));
        let ht_other = m.to(kt_other, &ease_1s, tf_b.clone());
        assert!(hb_other.is_animating());
        assert!(ht_other.is_animating());
        assert_eq!(hb_other.get().offset(), 10.0);
        assert_eq!(ht_other.get().resolve(size), tf_a);
        let events = m.drain_events();
        for k in [kb_other, kt_other] {
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k && e.kind == EventKind::Cancel)
            );
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k && e.kind == EventKind::Run)
            );
        }
        let _ = m.tick(t_delay + Duration::from_millis(500));
        assert!((hb_other.get().offset() - 60.0).abs() < 1e-3);
        assert_eq!(
            ht_other.get().resolve(size),
            TransformList::new().translate(60.0, 0.0)
        );
        let _ = m.tick(t_delay + Duration::from_secs(2));
        assert_eq!(hb_other.get().offset(), 110.0);
        assert_eq!(ht_other.get().resolve(size), tf_b);

        // 3. Even alternating repeat settled back at A (was_outside == false, ends.to == B):
        //    retire(A) is Presence::Gone with no Run.
        let alt_2 = ease_1s.clone().repeat(Repeat::times(2).alternate());
        let m = Motion::new();
        let epoch = Instant::now();
        let t_end = epoch + Duration::from_secs(3);
        let kb = key!();
        let kt = key!();

        crate::testing::declare_at(&m, Some(epoch));
        let _ = m.transition(kb, &ease_1s, dash(10.0));
        let _ = m.transition(kb, &alt_2, dash(110.0));
        let _ = m.to(kt, &ease_1s, tf_a.clone());
        let _ = m.to(kt, &alt_2, tf_b.clone());
        let _ = m.tick(epoch);
        let _ = m.tick(t_end);
        let _ = m.drain_events();

        crate::testing::declare_at(&m, Some(t_end));
        let hb = m.retire(kb, &ease_1s, dash(10.0));
        let ht = m.retire(kt, &ease_1s, tf_a.clone());
        assert!(!hb.is_animating());
        assert!(!ht.is_animating());
        assert!(!m.is_animating());
        assert_eq!(m.presence(kb), Presence::Gone);
        assert_eq!(m.presence(kt), Presence::Gone);
        assert_eq!(m.drain_events(), Vec::new());

        // 4. TransformList with unresolved Start::Pending base (mismatched percentage
        //    lists interrupted without a box before Fill::None play) must not spuriously
        //    claim equality with a target before resolution.
        let m = Motion::new();
        let epoch = Instant::now();
        let kp = key!();
        let pct =
            TransformList::new().translate(crate::values::LengthPercentage::fraction(0.5), 0.0);
        let rot = TransformList::new().rotate(1.0);
        let play_none = ease_1s.clone().fill(Fill::None);
        crate::testing::declare_at(&m, Some(epoch));
        let _ = m.to(kp, &ease_1s, pct.clone());
        let _ = m.to(kp, &ease_1s, rot);
        let _ = m.tick(epoch);
        let t_mid = epoch + Duration::from_millis(500);
        let _ = m.tick(t_mid);
        crate::testing::declare_at(&m, Some(t_mid));
        let _ = m.play(kp, &play_none, tf_a.clone(), tf_b.clone());
        let t_settled = t_mid + Duration::from_secs(2);
        let _ = m.tick(t_settled);
        let _ = m.drain_events();

        crate::testing::declare_at(&m, Some(t_settled));
        let hp = m.to(kp, &ease_1s, pct.clone());
        assert!(
            hp.is_animating(),
            "unresolved Pending base must not falsely treat target as already settled"
        );
        let _ = m.tick(t_settled + Duration::from_secs(2));
        assert_eq!(hp.get().resolve(size), pct);
        assert!(!hp.is_animating());
    }

    #[test]
    fn ended_track_reversal_from_settled_non_target_pose() {
        use crate::Fill;
        use crate::MotionKey;
        use crate::Repeat;
        use crate::path::DashPattern;
        use crate::timing::TimingFunction;

        let dash = |x: f32| DashPattern::solid().with_offset(x);

        let ease_1s = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));
        let fill_none = ease_1s.clone().fill(Fill::None);
        let alt_2 = ease_1s.clone().repeat(Repeat::times(2).alternate());
        let rev_once = ease_1s.clone().repeat(Repeat::ONCE.reverse());

        // Helper: verify that starting a transition from a settled pose at 50
        // (with stale ends.to == 100) to 200 shortens on reversal to 50
        // and does NOT spuriously shorten when retargeting to 100.
        let check = |label: &str, setup: &dyn Fn(&Motion, MotionKey, Instant) -> Instant| {
            // Reverse back to true start (50) -> MUST shorten to 250ms.
            let m = Motion::new();
            let epoch = Instant::now();
            let k = key!();
            let t_start = setup(&m, k, epoch);

            crate::testing::declare_at(&m, Some(t_start));
            let _ = m.transition(k, &ease_1s, dash(200.0));
            let t_mid = t_start + Duration::from_millis(250);
            let _ = m.tick(t_mid);

            crate::testing::declare_at(&m, Some(t_mid));
            let h = m.transition(k, &ease_1s, dash(50.0));
            let _ = m.tick(t_mid + Duration::from_millis(260));
            assert!(
                !h.is_animating() && h.get().offset() == 50.0,
                "{label}: reversing back to true settled start (50) must shorten to ~250ms, got {} (animating={})",
                h.get().offset(),
                h.is_animating(),
            );

            // Retarget to stale ends.to (100) -> MUST NOT shorten.
            let m = Motion::new();
            let epoch = Instant::now();
            let k = key!();
            let t_start = setup(&m, k, epoch);

            crate::testing::declare_at(&m, Some(t_start));
            let _ = m.transition(k, &ease_1s, dash(200.0));
            let t_mid = t_start + Duration::from_millis(250);
            let _ = m.tick(t_mid);

            crate::testing::declare_at(&m, Some(t_mid));
            let h = m.transition(k, &ease_1s, dash(100.0));
            let _ = m.tick(t_mid + Duration::from_millis(500));
            assert!(
                h.is_animating(),
                "{label}: retargeting to stale ends.to (100) must not spuriously shorten"
            );
        };

        check("fill_none play_blend", &|m, k, epoch| {
            crate::testing::declare_at(m, Some(epoch));
            let _ = m.transition(k, &ease_1s, dash(50.0));
            let _ = m.play(k, &fill_none, dash(0.0), dash(100.0));
            let _ = m.tick(epoch);
            let t_end = epoch + Duration::from_secs(2);
            let _ = m.tick(t_end);
            t_end
        });

        check("alternate_2 transition", &|m, k, epoch| {
            crate::testing::declare_at(m, Some(epoch));
            let _ = m.transition(k, &ease_1s, dash(50.0));
            let _ = m.transition(k, &alt_2, dash(100.0));
            let _ = m.tick(epoch);
            let t_end = epoch + Duration::from_secs(3);
            let _ = m.tick(t_end);
            t_end
        });

        check("reverse_once transition", &|m, k, epoch| {
            crate::testing::declare_at(m, Some(epoch));
            let _ = m.transition(k, &ease_1s, dash(50.0));
            let _ = m.transition(k, &rev_once, dash(100.0));
            let _ = m.tick(epoch);
            let t_end = epoch + Duration::from_secs(2);
            let _ = m.tick(t_end);
            t_end
        });
    }

    #[test]
    fn ended_track_reversal_transform_and_paused_state() {
        use crate::Repeat;
        use crate::timing::TimingFunction;
        use crate::transform::TransformList;
        use crate::values::LengthPercentage;
        use iced_core::Size;

        let ease_1s = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));
        let alt_2 = ease_1s.clone().repeat(Repeat::times(2).alternate());

        // 1. TransformList settled at rest == 0.0 (T0) after Repeat::times(2).alternate():
        // retargeting to stale ends.to (T1) must NOT spuriously shorten, and
        // reversing back to true settled start (T0) MUST shorten.
        let size = Size::new(100.0, 100.0);
        let t0_tf = TransformList::new().translate(50.0, 0.0);
        let t1_tf = TransformList::new().translate(100.0, 0.0);
        let t2_tf = TransformList::new().translate(200.0, 0.0);

        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let kt = key!();
        let _ = m.to(kt, &ease_1s, t0_tf.clone());
        let ht = m.to(kt, &alt_2, t1_tf.clone());
        let _ = m.tick(epoch);
        let t_end = epoch + Duration::from_secs(3);
        let _ = m.tick(t_end);
        assert_eq!(ht.get().resolve(size), t0_tf);

        crate::testing::declare_at(&m, Some(t_end));
        let _ = m.to(kt, &ease_1s, t2_tf.clone());
        let t_mid = t_end + Duration::from_millis(250);
        let _ = m.tick(t_mid);
        crate::testing::declare_at(&m, Some(t_mid));
        let ht = m.to(kt, &ease_1s, t1_tf.clone());
        let _ = m.tick(t_mid + Duration::from_millis(500));
        assert!(
            ht.is_animating(),
            "TransformList retargeting to stale ends.to after alt_2 must not spuriously shorten"
        );

        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let kt_rev = key!();
        let _ = m.to(kt_rev, &ease_1s, t0_tf.clone());
        let _ = m.to(kt_rev, &alt_2, t1_tf);
        let _ = m.tick(epoch);
        let t_end = epoch + Duration::from_secs(3);
        let _ = m.tick(t_end);
        crate::testing::declare_at(&m, Some(t_end));
        let _ = m.to(kt_rev, &ease_1s, t2_tf);
        let t_mid = t_end + Duration::from_millis(250);
        let _ = m.tick(t_mid);
        crate::testing::declare_at(&m, Some(t_mid));
        let ht_rev = m.to(kt_rev, &ease_1s, t0_tf.clone());
        let _ = m.tick(t_mid + Duration::from_millis(260));
        assert!(
            !ht_rev.is_animating() && ht_rev.get().resolve(size) == t0_tf,
            "TransformList reversing back to true settled start (T0) after alt_2 must shorten"
        );

        // 2. Paused blend transition: reversing back to start while paused must shorten,
        // and retargeting to a third target while paused must not record stale ends.to as start.
        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let kp = key!();
        let _ = m.transition(kp, &ease_1s, LengthPercentage::px(0.0));
        let _ = m.transition(kp, &ease_1s, LengthPercentage::px(100.0));
        let _ = m.tick(epoch);
        let t_pause = epoch + Duration::from_millis(250);
        let _ = m.tick(t_pause);
        crate::testing::declare_at(&m, Some(t_pause));
        assert!(m.pause(kp));

        let hp = m.transition(kp, &ease_1s, LengthPercentage::px(0.0));
        let _ = m.tick(t_pause + Duration::from_millis(260));
        assert!(
            !hp.is_animating() && hp.get().resolve(100.0) == 0.0,
            "reversing a paused blend transition back to start must shorten to ~250ms, got {} (animating={})",
            hp.get().resolve(100.0),
            hp.is_animating(),
        );

        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let kp2 = key!();
        let _ = m.transition(kp2, &ease_1s, LengthPercentage::px(0.0));
        let _ = m.transition(kp2, &ease_1s, LengthPercentage::px(100.0));
        let _ = m.tick(epoch);
        let t_pause = epoch + Duration::from_millis(250);
        let _ = m.tick(t_pause);
        crate::testing::declare_at(&m, Some(t_pause));
        assert!(m.pause(kp2));
        let _ = m.transition(kp2, &ease_1s, LengthPercentage::px(200.0));
        let t_mid2 = t_pause + Duration::from_millis(250);
        let _ = m.tick(t_mid2);
        crate::testing::declare_at(&m, Some(t_mid2));
        let hp2 = m.transition(kp2, &ease_1s, LengthPercentage::px(100.0));
        let _ = m.tick(t_mid2 + Duration::from_millis(500));
        assert!(
            hp2.is_animating(),
            "retargeting from a paused blend transition must not record stale old target as Reversal::start"
        );
    }

    #[test]
    fn play_blend_progress_zero_jump_invalidates_layout() {
        use crate::Fill;
        use crate::Repeat;
        use crate::path::DashPattern;
        use crate::timing::TimingFunction;

        let dash = |x: f32| DashPattern::solid().with_offset(x);

        // 1. play_blend with Fill::Backwards + positive delay jumps 50 -> 0 at progress 0.
        let delayed_backwards = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Duration::from_secs(1))
            .fill(Fill::Backwards);
        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let k = key!();
        let h = m.transition(k, &delayed_backwards, dash(50.0));
        h.mark_tier(Tier::Layout);
        let _ = m.tick(epoch);

        let t1 = epoch + Duration::from_millis(16);
        crate::testing::declare_at(&m, Some(t1));
        let h = m.play(k, &delayed_backwards, dash(0.0), dash(100.0));
        assert_eq!(h.get().offset(), 0.0);
        let s1 = m.tick(t1 + Duration::from_millis(16));
        assert!(
            s1.layout_invalid,
            "play_blend Fill::Backwards jump at progress 0 must invalidate layout"
        );
        let s2 = m.tick(t1 + Duration::from_millis(32));
        assert!(
            !s2.layout_invalid,
            "holding progress 0 during delay after initial jump must not re-invalidate layout"
        );

        // 2. play_blend with zero-duration reversed run and 0-iteration Fill::Both run
        // both jump 50 -> 0 and settle immediately.
        let zero_rev =
            Curve::ease(TimingFunction::Linear, Duration::ZERO).repeat(Repeat::ONCE.reverse());
        let zero_iter_both = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .repeat(Repeat::iterations(0.0))
            .fill(Fill::Both);
        for (label, curve) in [
            ("zero-duration reversed", &zero_rev),
            ("0-iteration Fill::Both", &zero_iter_both),
        ] {
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let h = m.transition(k, curve, dash(50.0));
            h.mark_tier(Tier::Layout);
            let _ = m.tick(epoch);

            let t1 = epoch + Duration::from_millis(16);
            crate::testing::declare_at(&m, Some(t1));
            let h = m.play(k, curve, dash(0.0), dash(100.0));
            assert_eq!(h.get().offset(), 0.0, "{label}: jumped to 0");
            let s1 = m.tick(t1 + Duration::from_millis(16));
            assert!(
                s1.layout_invalid,
                "{label} play_blend jump at progress 0 must invalidate layout"
            );
        }

        // 3. play_blend with Fill::None + positive delay holds base (50) without
        // invalidating layout during delay, then invalidates on the exact delay-end
        // frame when `outside` flips from true -> false at progress 0.
        let delayed_none = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Duration::from_secs(1))
            .fill(Fill::None);
        let m = Motion::new();
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let k = key!();
        let h = m.transition(k, &delayed_none, dash(50.0));
        h.mark_tier(Tier::Layout);
        let _ = m.tick(epoch);

        let t1 = epoch + Duration::from_millis(16);
        crate::testing::declare_at(&m, Some(t1));
        let h = m.play(k, &delayed_none, dash(0.0), dash(100.0));
        assert_eq!(h.get().offset(), 50.0);
        let s_delay = m.tick(t1 + Duration::from_millis(500));
        assert!(
            !s_delay.layout_invalid,
            "Fill::None play_blend holding base during delay must not spuriously invalidate layout"
        );
        let s_start = m.tick(t1 + Duration::from_secs(1));
        assert_eq!(h.get().offset(), 0.0);
        assert!(
            s_start.layout_invalid,
            "Fill::None play_blend entering active phase at progress 0 must invalidate layout"
        );
    }

    #[test]
    fn animate_progress_zero_jump_invalidates_layout() {
        use crate::Fill;
        use crate::keyframes::Keyframes;
        use crate::timing::TimingFunction;
        use crate::values::LengthPercentage;

        let delayed_backwards = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Duration::from_secs(1))
            .fill(Fill::Backwards);
        let delayed_none = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
            .delayed(Duration::from_secs(1))
            .fill(Fill::None);

        for (label, curve) in [
            ("Fill::Backwards", &delayed_backwards),
            ("Fill::None", &delayed_none),
        ] {
            let kf1 = Keyframes::between(LengthPercentage::px(50.0), LengthPercentage::px(50.0));
            let kf2 = Keyframes::between(LengthPercentage::px(0.0), LengthPercentage::px(100.0));
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let h = m.animate(k, curve, kf1);
            h.mark_tier(Tier::Layout);
            let _ = m.tick(epoch);
            let t_settled = epoch + Duration::from_secs(3);
            let _ = m.tick(t_settled);
            assert_eq!(h.get().resolve(100.0), 50.0);

            crate::testing::declare_at(&m, Some(t_settled));
            let h = m.animate(k, curve, kf2);
            assert_eq!(h.get().resolve(100.0), 0.0);
            let s1 = m.tick(t_settled + Duration::from_millis(16));
            assert!(
                s1.layout_invalid,
                "Motion::animate ({label}) jump at progress 0 must invalidate layout"
            );
        }
    }

    mod unified_target_playable {
        use std::time::Duration;

        use iced::time::Instant;
        use iced_core::{Color, Degrees, Size, Vector};

        use crate::color::{HueMethod, Interpolation, PolarSpace};
        use crate::compositing::{ClipPath, ClipShape, Inset, MaskLayer, MaskList, MaskSource};
        use crate::decoration::DecorationLine;
        use crate::filter::{DropShadow, Filter, FilterAnimation, FilterList};
        use crate::gradient::{
            Direction, Gradient, GradientAnimation, GradientMix, RadialShape, Shape,
        };
        use crate::path::DashPattern;
        use crate::repeat::Repeat;
        use crate::shadow::{BoxShadow, BoxShadowList, TextShadow, TextShadowList};
        use crate::timing::TimingFunction;
        use crate::transform::{
            Offset, TransformFunction, TransformList, TransformOrigin, TransformPose,
        };
        use crate::values::{Length, LengthPercentage, Position};
        use crate::{
            ColorAnimation, Curve, Discrete, EventKind, Fill, Motion, PlayState, Presence,
            SpringParams, Target, Tier, key,
        };

        fn linear_1s() -> Curve {
            Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
        }

        fn spring_300ms() -> Curve {
            Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)))
        }

        fn grad_linear(angle: f32, a: Color, b: Color) -> Gradient {
            Gradient::linear(Degrees(angle)).stop(a).stop(b)
        }

        fn filter_blur(px: f32) -> FilterList {
            FilterList::none().blur(px)
        }

        fn blur_px(list: &FilterList) -> f32 {
            match list.filters() {
                [Filter::Blur(len)] => len.to_px(),
                [] => 0.0,
                other => panic!("expected single blur filter, got {other:?}"),
            }
        }

        fn linear_angle(gradient: &Gradient) -> f32 {
            match gradient.shape() {
                Shape::Linear(Direction::Angle(deg)) => deg.0,
                other => panic!("expected linear angle gradient, got {other:?}"),
            }
        }

        fn grad_angle(mix: &GradientMix) -> f32 {
            linear_angle(mix.as_single().expect("single gradient"))
        }

        fn tf_translate_x(pose: &TransformPose, size: Size) -> f32 {
            let list = pose.resolve(size);
            match list.functions() {
                [TransformFunction::Translate(x, _)] => x.resolve(size.width),
                [] => 0.0,
                other => panic!("expected single translate, got {other:?}"),
            }
        }

        /// Exercises the full lifecycle matrix for any type implementing both
        /// `Target` and `Playable` with a scalar extractor `measure`.
        #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
        fn check_full_matrix<T>(
            label: &str,
            v0: &T,
            v1: &T,
            v2: &T,
            v_exit: &T,
            measure: impl Fn(&<T as Target>::Output) -> f32,
        ) where
            T: Target + crate::Playable<Output = <T as Target>::Output> + Clone,
        {
            let curve = linear_1s();

            // 1. enter -> mid-flight -> to (C0 continuity, Presence::Entering -> Present)
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let h_enter = m.enter(k, &curve, v0.clone(), v1.clone());
            assert_eq!(m.presence(k), Presence::Entering, "{label}: entering");
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(400);
            let _ = m.tick(t_mid);
            let before = measure(&h_enter.get());
            assert!(
                h_enter.is_animating(),
                "{label}: enter mid-flight animating"
            );

            crate::testing::declare_at(&m, Some(t_mid));
            let h_to = m.to(k, &curve, v2.clone());
            assert_eq!(
                m.presence(k),
                Presence::Present,
                "{label}: to ends Entering"
            );
            assert!(h_to.is_animating(), "{label}: to after enter must animate");
            assert!(
                (measure(&h_to.get()) - before).abs() < 1e-4,
                "{label}: C0 continuity broken on enter -> to ({before} vs {})",
                measure(&h_to.get())
            );
            assert!(
                (measure(&h_enter.get()) - before).abs() < 1e-4,
                "{label}: old handle must follow enter -> to"
            );
            let _ = m.tick(t_mid + Duration::from_millis(500));
            let mid2 = measure(&h_to.get());
            assert!(
                mid2 > before,
                "{label}: must progress smoothly ({before} -> {mid2})"
            );
            let _ = m.tick(t_mid + Duration::from_secs(2));
            assert!(!h_to.is_animating(), "{label}: settled after enter -> to");
            assert!(
                (measure(&h_to.get()) - measure(&h_to.target())).abs() < 1e-3,
                "{label}: reached v2"
            );

            // 2. enter -> settled -> to
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let h = m.enter(k, &curve, v0.clone(), v1.clone());
            let _ = m.tick(epoch);
            let t_settled = epoch + Duration::from_secs(2);
            let _ = m.tick(t_settled);
            assert_eq!(m.presence(k), Presence::Present);
            let settled_val = measure(&h.get());

            crate::testing::declare_at(&m, Some(t_settled));
            let h2 = m.to(k, &curve, v2.clone());
            assert!(
                h2.is_animating(),
                "{label}: enter -> settled -> to animates"
            );
            assert!(
                (measure(&h2.get()) - settled_val).abs() < 1e-4,
                "{label}: no jump on settled enter -> to"
            );
            let _ = m.tick(t_settled + Duration::from_secs(2));
            assert!(!h2.is_animating());

            // 3. to -> mid-flight -> retire (Presence::Present -> Exiting -> Gone, C0 continuity)
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let _ = m.to(k, &curve, v0.clone());
            let h_to = m.to(k, &curve, v2.clone());
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(400);
            let _ = m.tick(t_mid);
            let before = measure(&h_to.get());

            crate::testing::declare_at(&m, Some(t_mid));
            let h_retire = m.retire(k, &curve, v_exit.clone());
            assert_eq!(
                m.presence(k),
                Presence::Exiting,
                "{label}: to -> retire must be Exiting"
            );
            assert!(
                (measure(&h_retire.get()) - before).abs() < 1e-4,
                "{label}: C0 continuity on to -> retire"
            );
            assert!(
                (measure(&h_to.get()) - measure(&h_retire.get())).abs() < 1e-4,
                "{label}: old to handle must follow retire"
            );
            let _ = m.tick(t_mid + Duration::from_secs(2));
            assert_eq!(
                m.presence(k),
                Presence::Gone,
                "{label}: settled retire must be Gone"
            );

            // 4. enter -> mid-flight -> retire
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let _ = m.enter(k, &curve, v0.clone(), v2.clone());
            assert_eq!(m.presence(k), Presence::Entering);
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(300);
            let _ = m.tick(t_mid);
            crate::testing::declare_at(&m, Some(t_mid));
            let _ = m.retire(k, &curve, v_exit.clone());
            assert_eq!(m.presence(k), Presence::Exiting);
            let _ = m.tick(t_mid + Duration::from_secs(2));
            assert_eq!(m.presence(k), Presence::Gone);

            // 5. to -> mid-flight -> play (existing handle follows)
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let _ = m.to(k, &curve, v0.clone());
            let h_to = m.to(k, &curve, v1.clone());
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(300);
            let _ = m.tick(t_mid);
            crate::testing::declare_at(&m, Some(t_mid));
            let h_play = m.play(k, &curve, v0.clone(), v2.clone());
            assert!(
                (measure(&h_to.get()) - measure(&h_play.get())).abs() < 1e-4,
                "{label}: existing to handle follows play"
            );
            let _ = m.tick(t_mid + Duration::from_secs(2));
            assert!((measure(&h_to.get()) - measure(&h_play.get())).abs() < 1e-4);

            // 6. to -> mid-flight -> enter (continuous retarget, does not jump to `from`)
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let _ = m.to(k, &curve, v0.clone());
            let h_to = m.to(k, &curve, v1.clone());
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(500);
            let _ = m.tick(t_mid);
            let before = measure(&h_to.get());
            crate::testing::declare_at(&m, Some(t_mid));
            let h_enter = m.enter(k, &curve, v0.clone(), v2.clone());
            assert!(
                (measure(&h_enter.get()) - before).abs() < 1e-4,
                "{label}: to -> enter must not jump back to `from`"
            );
            assert_eq!(m.presence(k), Presence::Present);

            // 7. enter -> get, to -> get, unseen get, wrong-type get
            let m = Motion::new();
            let k_enter = key!();
            let h_e = m.enter(k_enter, &curve, v0.clone(), v1.clone());
            let g_e = m
                .get::<T>(k_enter)
                .expect("get after enter must return Some");
            assert!(
                (measure(&g_e.get()) - measure(&h_e.get())).abs() < 1e-4,
                "{label}: enter -> get matches"
            );
            assert!(
                m.get::<f32>(k_enter).is_none(),
                "{label}: wrong-type get returns None"
            );

            let k_to = key!();
            let h_t = m.to(k_to, &curve, v1.clone());
            let g_t = m.get::<T>(k_to).expect("get after to must return Some");
            assert!(
                (measure(&g_t.get()) - measure(&h_t.get())).abs() < 1e-4,
                "{label}: to -> get matches"
            );
            assert!(
                m.get::<T>(key!()).is_none(),
                "{label}: unseen get returns None"
            );

            // 8. set -> retire, enter -> set, unseen retire
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k_sr = key!();
            let _ = m.set(k_sr, v1.clone());
            let _ = m.retire(k_sr, &curve, v_exit.clone());
            assert_eq!(m.presence(k_sr), Presence::Exiting);
            let _ = m.tick(epoch);
            let _ = m.tick(epoch + Duration::from_secs(2));
            assert_eq!(m.presence(k_sr), Presence::Gone);

            let k_es = key!();
            let h_es = m.enter(k_es, &curve, v0.clone(), v1.clone());
            assert_eq!(m.presence(k_es), Presence::Entering);
            let h_set = m.set(k_es, v2.clone());
            assert_eq!(m.presence(k_es), Presence::Present);
            assert!(!h_set.is_animating());
            assert!((measure(&h_es.get()) - measure(&h_set.get())).abs() < 1e-4);

            let k_unseen = key!();
            let _ = m.retire(k_unseen, &curve, v_exit.clone());
            assert_eq!(
                m.presence(k_unseen),
                Presence::Gone,
                "{label}: unseen retire is immediately Gone"
            );
        }

        #[test]
        fn enter_to_retire_play_get_unified_for_all_five_previously_split_types() {
            // 1. LengthPercentage
            check_full_matrix(
                "LengthPercentage",
                &LengthPercentage::px(0.0),
                &LengthPercentage::px(100.0),
                &LengthPercentage::px(200.0),
                &LengthPercentage::px(0.0),
                |lp| lp.resolve(100.0),
            );

            // 2. TransformOrigin
            check_full_matrix(
                "TransformOrigin",
                &TransformOrigin::new(LengthPercentage::px(0.0), LengthPercentage::px(0.0)),
                &TransformOrigin {
                    x: LengthPercentage::px(100.0),
                    y: LengthPercentage::px(50.0),
                    z: Length::px(10.0),
                },
                &TransformOrigin {
                    x: LengthPercentage::px(200.0),
                    y: LengthPercentage::px(100.0),
                    z: Length::px(20.0),
                },
                &TransformOrigin::new(LengthPercentage::px(0.0), LengthPercentage::px(0.0)),
                |origin| origin.x.resolve(100.0),
            );

            // 3. FilterList
            check_full_matrix(
                "FilterList",
                &filter_blur(0.0),
                &filter_blur(10.0),
                &filter_blur(20.0),
                &filter_blur(0.0),
                blur_px,
            );

            // 4. Gradient (Output = GradientMix)
            check_full_matrix(
                "Gradient",
                &grad_linear(0.0, Color::BLACK, Color::WHITE),
                &grad_linear(90.0, Color::BLACK, Color::WHITE),
                &grad_linear(180.0, Color::BLACK, Color::WHITE),
                &grad_linear(0.0, Color::BLACK, Color::WHITE),
                grad_angle,
            );

            // 5. TransformList (Output = TransformPose)
            let size = Size::new(100.0, 100.0);
            check_full_matrix(
                "TransformList",
                &TransformList::new().translate(0.0, 0.0),
                &TransformList::new().translate(100.0, 0.0),
                &TransformList::new().translate(200.0, 0.0),
                &TransformList::new().translate(0.0, 0.0),
                |pose| tf_translate_x(pose, size),
            );

            // Bonus: cross-fading Gradient (`enter -> to` across incompatible geometries)
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let g_lin = grad_linear(0.0, Color::from_rgb(1.0, 0.0, 0.0), Color::BLACK);
            let g_rad = Gradient::radial(RadialShape::default())
                .stop(Color::from_rgb(0.0, 0.0, 1.0))
                .stop(Color::WHITE);
            let g_conic = Gradient::conic(Degrees(45.0), Position::center())
                .stop(Color::from_rgb(0.0, 1.0, 0.0))
                .stop(Color::BLACK);
            let h = m.enter(k, linear_1s(), g_lin, g_rad);
            assert_eq!(m.presence(k), Presence::Entering);
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(500);
            let _ = m.tick(t_mid);
            assert!(h.get().terms().len() >= 2, "mid-flight cross-fade");
            crate::testing::declare_at(&m, Some(t_mid));
            let h2 = m.to(k, linear_1s(), g_conic.clone());
            assert_eq!(m.presence(k), Presence::Present);
            let _ = m.tick(t_mid + Duration::from_secs(2));
            assert_eq!(h2.get().as_single(), Some(&g_conic));
        }

        #[test]
        fn structured_spring_velocity_preserved_across_enter_to_and_to_retire() {
            let spring = spring_300ms();

            // Helper: start spring `0 -> 100`, tick 80ms so velocity is strongly positive,
            // then retarget to the exact current position via `to` or `retire`:
            // C1 velocity preservation MUST cause overshoot past `current`.
            // LengthPercentage: enter -> to & to -> retire
            for is_retire in [false, true] {
                let m = Motion::new();
                let epoch = Instant::now();
                crate::testing::declare_at(&m, Some(epoch));
                let k = key!();
                let h = if is_retire {
                    let _ = m.to(k, &spring, LengthPercentage::px(0.0));
                    m.to(k, &spring, LengthPercentage::px(100.0))
                } else {
                    m.enter(
                        k,
                        &spring,
                        LengthPercentage::px(0.0),
                        LengthPercentage::px(100.0),
                    )
                };
                let _ = m.tick(epoch);
                let t1 = epoch + Duration::from_millis(80);
                let _ = m.tick(t1);
                let cur = h.get().resolve(100.0);
                assert!(cur > 10.0 && cur < 90.0, "mid-flight: {cur}");

                crate::testing::declare_at(&m, Some(t1));
                let h2 = if is_retire {
                    m.retire(k, &spring, LengthPercentage::px(cur))
                } else {
                    m.to(k, &spring, LengthPercentage::px(cur))
                };
                assert!(h2.is_animating(), "velocity must keep spring moving");
                if is_retire {
                    assert_eq!(m.presence(k), Presence::Exiting);
                }
                let _ = m.tick(t1 + Duration::from_millis(40));
                assert!(
                    h2.get().resolve(100.0) > cur + 1.0,
                    "LengthPercentage C1 velocity must overshoot {cur}, got {}",
                    h2.get().resolve(100.0)
                );
                let _ = m.tick(t1 + Duration::from_secs(3));
                assert!(!h2.is_animating());
                if is_retire {
                    assert_eq!(m.presence(k), Presence::Gone);
                }
            }

            // FilterList: enter -> to preserves spring velocity
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let h = m.enter(k, &spring, filter_blur(0.0), filter_blur(100.0));
            let _ = m.tick(epoch);
            let t1 = epoch + Duration::from_millis(80);
            let _ = m.tick(t1);
            let cur = blur_px(&h.get());
            crate::testing::declare_at(&m, Some(t1));
            let h2 = m.to(k, &spring, filter_blur(cur));
            let _ = m.tick(t1 + Duration::from_millis(40));
            assert!(
                blur_px(&h2.get()) > cur + 1.0,
                "FilterList C1 velocity must overshoot {cur}, got {}",
                blur_px(&h2.get())
            );

            // Gradient: enter -> to preserves spring velocity
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let h = m.enter(
                k,
                &spring,
                grad_linear(0.0, Color::BLACK, Color::WHITE),
                grad_linear(100.0, Color::BLACK, Color::WHITE),
            );
            let _ = m.tick(epoch);
            let t1 = epoch + Duration::from_millis(80);
            let _ = m.tick(t1);
            let cur = grad_angle(&h.get());
            crate::testing::declare_at(&m, Some(t1));
            let h2 = m.to(k, &spring, grad_linear(cur, Color::BLACK, Color::WHITE));
            let _ = m.tick(t1 + Duration::from_millis(40));
            assert!(
                grad_angle(&h2.get()) > cur + 1.0,
                "Gradient C1 velocity must overshoot {cur}, got {}",
                grad_angle(&h2.get())
            );
        }

        #[test]
        #[allow(clippy::too_many_lines)]
        fn structured_and_transform_play_fill_modes_repeat_delay_and_handoff() {
            let size = Size::new(100.0, 100.0);

            // 1. All 4 Fill modes with positive delay on LengthPercentage (structured) and TransformList
            let base_curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1))
                .delayed(Duration::from_secs(1));
            for (fill, during_delay, after_end) in [
                (Fill::None, 50.0, 50.0),
                (Fill::Forwards, 50.0, 100.0),
                (Fill::Backwards, 0.0, 50.0),
                (Fill::Both, 0.0, 100.0),
            ] {
                let curve = base_curve.clone().fill(fill);
                let m = Motion::new();
                let epoch = Instant::now();
                crate::testing::declare_at(&m, Some(epoch));

                let kl = key!();
                let _ = m.to(kl, &curve, LengthPercentage::px(50.0));
                let hl = m.play(
                    kl,
                    &curve,
                    LengthPercentage::px(0.0),
                    LengthPercentage::px(100.0),
                );

                let kt = key!();
                let _ = m.to(kt, &curve, TransformList::new().translate(50.0, 0.0));
                let ht = m.play(
                    kt,
                    &curve,
                    TransformList::new().translate(0.0, 0.0),
                    TransformList::new().translate(100.0, 0.0),
                );

                assert_eq!(hl.get().resolve(100.0), during_delay, "lp {fill:?} delay");
                assert_eq!(hl.target().resolve(100.0), after_end, "lp {fill:?} target");
                assert_eq!(
                    tf_translate_x(&ht.get(), size),
                    during_delay,
                    "tf {fill:?} delay"
                );
                assert_eq!(
                    tf_translate_x(&ht.target(), size),
                    after_end,
                    "tf {fill:?} target"
                );

                let _ = m.tick(epoch);
                let _ = m.tick(epoch + Duration::from_millis(1500));
                assert!(
                    (hl.get().resolve(100.0) - 50.0).abs() < 1e-3,
                    "lp {fill:?} mid-active"
                );
                assert!(
                    (tf_translate_x(&ht.get(), size) - 50.0).abs() < 1e-3,
                    "tf {fill:?} mid-active"
                );

                let _ = m.tick(epoch + Duration::from_secs(3));
                assert_eq!(hl.get().resolve(100.0), after_end, "lp {fill:?} settled");
                assert_eq!(
                    tf_translate_x(&ht.get(), size),
                    after_end,
                    "tf {fill:?} settled"
                );
            }

            // 2. Spring play with Fill::None + large amplitude (0 -> 1000px) must NOT snap
            // back to base before the spring leaf finishes settling.
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let spring_none = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)))
                .delayed(Duration::from_millis(200))
                .fill(Fill::None);
            let _ = m.to(k, &spring_none, LengthPercentage::px(50.0));
            let h = m.play(
                k,
                &spring_none,
                LengthPercentage::px(0.0),
                LengthPercentage::px(1000.0),
            );
            assert_eq!(h.get().resolve(100.0), 50.0, "spring Fill::None delay");
            assert_eq!(h.target().resolve(100.0), 50.0, "spring Fill::None target");
            let _ = m.tick(epoch);
            let _ = m.tick(epoch + Duration::from_millis(500));
            assert!(
                h.get().resolve(100.0) > 200.0,
                "spring Fill::None active must show spring, got {}",
                h.get().resolve(100.0)
            );
            let _ = m.tick(epoch + Duration::from_secs(5));
            assert!(!h.is_animating());
            assert_eq!(
                h.get().resolve(100.0),
                50.0,
                "spring Fill::None snaps back to base once settled"
            );

            // 3. Repeat::times(2).alternate() on LengthPercentage & TransformList
            let alt2 = linear_1s().repeat(Repeat::times(2).alternate());
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let kl = key!();
            let hl = m.play(
                kl,
                &alt2,
                LengthPercentage::px(10.0),
                LengthPercentage::px(90.0),
            );
            let kt = key!();
            let ht = m.play(
                kt,
                &alt2,
                TransformList::new().translate(10.0, 0.0),
                TransformList::new().translate(90.0, 0.0),
            );
            let _ = m.tick(epoch);
            let _ = m.tick(epoch + Duration::from_secs(1));
            assert!((hl.get().resolve(100.0) - 90.0).abs() < 1e-3);
            assert!((tf_translate_x(&ht.get(), size) - 90.0).abs() < 1e-3);
            let _ = m.tick(epoch + Duration::from_secs(2));
            assert!(!hl.is_animating());
            assert!(!ht.is_animating());
            assert_eq!(hl.get().resolve(100.0), 10.0);
            assert_eq!(tf_translate_x(&ht.get(), size), 10.0);

            // 4. Fill::None / Backwards play -> mid-flight or settled -> to(same curve & target)
            for fill in [Fill::None, Fill::Backwards] {
                let curve = linear_1s().fill(fill);
                let m = Motion::new();
                let epoch = Instant::now();
                crate::testing::declare_at(&m, Some(epoch));

                // Mid-flight handoff
                let kl = key!();
                let _ = m.to(kl, &curve, LengthPercentage::px(50.0));
                let _ = m.play(
                    kl,
                    &curve,
                    LengthPercentage::px(0.0),
                    LengthPercentage::px(100.0),
                );
                let kt = key!();
                let _ = m.to(kt, &curve, TransformList::new().translate(50.0, 0.0));
                let _ = m.play(
                    kt,
                    &curve,
                    TransformList::new().translate(0.0, 0.0),
                    TransformList::new().translate(100.0, 0.0),
                );
                let _ = m.tick(epoch);
                let t_mid = epoch + Duration::from_millis(500);
                let _ = m.tick(t_mid);

                crate::testing::declare_at(&m, Some(t_mid));
                let hl = m.to(kl, &curve, LengthPercentage::px(100.0));
                let ht = m.to(kt, &curve, TransformList::new().translate(100.0, 0.0));
                assert_eq!(hl.target().resolve(100.0), 100.0);
                assert_eq!(tf_translate_x(&ht.target(), size), 100.0);
                let _ = m.tick(t_mid + Duration::from_secs(2));
                assert_eq!(hl.get().resolve(100.0), 100.0);
                assert_eq!(tf_translate_x(&ht.get(), size), 100.0);

                // Settled-at-base handoff
                let kl2 = key!();
                let kt2 = key!();
                let t0 = t_mid + Duration::from_secs(3);
                crate::testing::declare_at(&m, Some(t0));
                let _ = m.to(kl2, &curve, LengthPercentage::px(50.0));
                let _ = m.play(
                    kl2,
                    &curve,
                    LengthPercentage::px(0.0),
                    LengthPercentage::px(100.0),
                );
                let _ = m.to(kt2, &curve, TransformList::new().translate(50.0, 0.0));
                let _ = m.play(
                    kt2,
                    &curve,
                    TransformList::new().translate(0.0, 0.0),
                    TransformList::new().translate(100.0, 0.0),
                );
                let _ = m.tick(t0);
                let t_end = t0 + Duration::from_secs(2);
                let _ = m.tick(t_end);
                crate::testing::declare_at(&m, Some(t_end));
                let hl2 = m.to(kl2, &curve, LengthPercentage::px(100.0));
                let ht2 = m.to(kt2, &curve, TransformList::new().translate(100.0, 0.0));
                assert_eq!(
                    hl2.get().resolve(100.0),
                    50.0,
                    "lp settled-at-base handoff starts at base 50"
                );
                assert_eq!(
                    tf_translate_x(&ht2.get(), size),
                    50.0,
                    "tf settled-at-base handoff starts at base 50"
                );
                let _ = m.tick(t_end + Duration::from_secs(2));
                assert_eq!(hl2.get().resolve(100.0), 100.0);
                assert_eq!(tf_translate_x(&ht2.get(), size), 100.0);
            }

            // 5. play(from == to) -> to(to) produces zero spurious animation
            let m = Motion::new();
            let k_lp = key!();
            let h_lp = m.play(
                k_lp,
                linear_1s(),
                LengthPercentage::px(40.0),
                LengthPercentage::px(40.0),
            );
            assert!(!h_lp.is_animating());
            let h_lp2 = m.to(k_lp, linear_1s(), LengthPercentage::px(40.0));
            assert!(!h_lp2.is_animating());

            let k_tf = key!();
            let tf_40 = TransformList::new().translate(40.0, 0.0);
            let h_tf = m.play(k_tf, linear_1s(), tf_40.clone(), tf_40.clone());
            assert!(!h_tf.is_animating());
            let h_tf2 = m.to(k_tf, linear_1s(), tf_40);
            assert!(!h_tf2.is_animating());

            // 6. Tier::Layout progress-0 jump invalidation for structured LengthPercentage
            let delayed_backwards = linear_1s()
                .delayed(Duration::from_secs(1))
                .fill(Fill::Backwards);
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let h = m.to(k, &delayed_backwards, LengthPercentage::px(50.0));
            h.mark_tier(Tier::Layout);
            let _ = m.tick(epoch);
            let t1 = epoch + Duration::from_millis(16);
            crate::testing::declare_at(&m, Some(t1));
            let h = m.play(
                k,
                &delayed_backwards,
                LengthPercentage::px(0.0),
                LengthPercentage::px(100.0),
            );
            assert_eq!(h.get().resolve(100.0), 0.0);
            let s1 = m.tick(t1 + Duration::from_millis(16));
            assert!(
                s1.layout_invalid,
                "structured Fill::Backwards jump at progress 0 must invalidate layout"
            );
            let s2 = m.tick(t1 + Duration::from_millis(32));
            assert!(
                !s2.layout_invalid,
                "holding during delay after initial jump must not re-invalidate layout"
            );

            // Fill::None holds base during delay without layout invalidation, then invalidates at delay end.
            let delayed_none = linear_1s().delayed(Duration::from_secs(1)).fill(Fill::None);
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let h = m.to(k, &delayed_none, LengthPercentage::px(50.0));
            h.mark_tier(Tier::Layout);
            let _ = m.tick(epoch);
            let t1 = epoch + Duration::from_millis(16);
            crate::testing::declare_at(&m, Some(t1));
            let h = m.play(
                k,
                &delayed_none,
                LengthPercentage::px(0.0),
                LengthPercentage::px(100.0),
            );
            assert_eq!(h.get().resolve(100.0), 50.0);
            let s_delay = m.tick(t1 + Duration::from_millis(500));
            assert!(!s_delay.layout_invalid);
            let s_start = m.tick(t1 + Duration::from_secs(1));
            assert_eq!(h.get().resolve(100.0), 0.0);
            assert!(s_start.layout_invalid);
        }

        #[test]
        fn to_with_options_preserved_across_retire() {
            let polar_longer =
                ColorAnimation::In(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer));
            let curve = linear_1s();
            let red = Color::from_rgb(1.0, 0.0, 0.0);
            let green = Color::from_rgb(0.0, 1.0, 0.0);

            // 1. FilterList preserves FilterAnimation::shadow_colors across retire
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k_polar = key!();
            let k_default = key!();
            let f_red = FilterList::none().drop_shadow(DropShadow::new(Vector::new(2.0, 2.0), red));
            let f_green =
                FilterList::none().drop_shadow(DropShadow::new(Vector::new(2.0, 2.0), green));
            let _ = m.to_with(
                k_polar,
                &curve,
                f_red.clone(),
                FilterAnimation {
                    shadow_colors: polar_longer,
                },
            );
            let _ = m.to(k_default, &curve, f_red);
            let h_polar = m.retire(k_polar, &curve, f_green.clone());
            let h_default = m.retire(k_default, &curve, f_green);
            let _ = m.tick(epoch);
            let _ = m.tick(epoch + Duration::from_millis(500));
            assert_ne!(
                h_polar.get(),
                h_default.get(),
                "FilterList::retire must preserve FilterAnimation from to_with"
            );

            // 2. Gradient preserves GradientAnimation across retire
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k_polar = key!();
            let k_default = key!();
            let g_red = grad_linear(0.0, red, Color::BLACK);
            let g_green = grad_linear(0.0, green, Color::BLACK);
            let _ = m.to_with(
                k_polar,
                &curve,
                g_red.clone(),
                GradientAnimation {
                    reference: None,
                    stops: polar_longer,
                },
            );
            let _ = m.to(k_default, &curve, g_red);
            let h_polar = m.retire(k_polar, &curve, g_green.clone());
            let h_default = m.retire(k_default, &curve, g_green);
            let _ = m.tick(epoch);
            let _ = m.tick(epoch + Duration::from_millis(500));
            assert_ne!(
                h_polar.get(),
                h_default.get(),
                "Gradient::retire must preserve GradientAnimation from to_with"
            );

            // 3. TransformList preserves reference Option<Size> across retire
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let small = Size::new(40.0, 10.0);
            let large = Size::new(400.0, 10.0);
            let from = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
            let mid_target = TransformList::new().rotate(Degrees(90.0));
            let exit_target = TransformList::new().scale(2.0, 2.0);
            let k = key!();
            let _ = m.to_with(k, &curve, from.clone(), Some(small));
            let _ = m.to_with(k, &curve, mid_target.clone(), Some(small));
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(500);
            let _ = m.tick(t_mid);
            crate::testing::declare_at(&m, Some(t_mid));
            let h = m.retire(k, &curve, exit_target);
            // At progress 0 of retire, the snapshot must have resolved against `small`, not `large`.
            assert_eq!(
                h.get().resolve(large),
                from.interpolate_at(&mid_target, 0.5, small),
                "TransformList::retire must preserve reference Size from to_with"
            );

            // 4. BoxShadowList (blend-backed) preserves ColorAnimation across retire
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let s_red = BoxShadowList::from(BoxShadow::new(Vector::new(0.0, 2.0), red));
            let s_green = BoxShadowList::from(BoxShadow::new(Vector::new(0.0, 2.0), green));
            let k_polar = key!();
            let k_default = key!();
            let _ = m.to_with(k_polar, &curve, s_red.clone(), polar_longer);
            let _ = m.to(k_default, &curve, s_red);
            let h_polar = m.retire(k_polar, &curve, s_green.clone());
            let h_default = m.retire(k_default, &curve, s_green);
            let _ = m.tick(epoch);
            let _ = m.tick(epoch + Duration::from_millis(500));
            assert_ne!(
                h_polar.get(),
                h_default.get(),
                "BoxShadowList::retire must preserve ColorAnimation from to_with"
            );
        }

        #[test]
        #[allow(clippy::too_many_lines)]
        fn control_and_events_across_unified_operations() {
            let curve = linear_1s();
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));

            let k_lp = key!();
            let h_lp = m.enter(
                k_lp,
                &curve,
                LengthPercentage::px(0.0),
                LengthPercentage::px(100.0),
            );
            let k_tf = key!();
            let h_tf = m.enter(
                k_tf,
                &curve,
                TransformList::new().translate(0.0, 0.0),
                TransformList::new().translate(100.0, 0.0),
            );

            let events = m.drain_events();
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k_lp && e.kind == EventKind::Run)
            );
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k_tf && e.kind == EventKind::Run)
            );

            let _ = m.tick(epoch);
            let t1 = epoch + Duration::from_millis(300);
            let _ = m.tick(t1);
            let _ = m.drain_events();

            // Pause mid-enter: Presence MUST stay Entering, PlayState::Paused
            crate::testing::declare_at(&m, Some(t1));
            assert!(m.pause(k_lp));
            assert!(m.pause(k_tf));
            assert_eq!(m.play_state(k_lp), Some(PlayState::Paused));
            assert_eq!(m.play_state(k_tf), Some(PlayState::Paused));
            assert_eq!(m.presence(k_lp), Presence::Entering);
            assert_eq!(m.presence(k_tf), Presence::Entering);

            // Seek while paused
            assert!(m.seek(k_lp, Duration::from_millis(500)));
            assert!(m.seek(k_tf, Duration::from_millis(500)));
            assert!((h_lp.get().resolve(100.0) - 50.0).abs() < 1e-3);
            assert!((tf_translate_x(&h_tf.get(), Size::new(100.0, 100.0)) - 50.0).abs() < 1e-3);

            // Resume then retire mid-flight -> emits Cancel + Run
            assert!(m.resume(k_lp));
            assert!(m.resume(k_tf));
            let _ = m.retire(k_lp, &curve, LengthPercentage::px(0.0));
            let _ = m.retire(k_tf, &curve, TransformList::new().translate(0.0, 0.0));
            let events = m.drain_events();
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k_lp && e.kind == EventKind::Cancel)
            );
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k_lp && e.kind == EventKind::Run)
            );
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k_tf && e.kind == EventKind::Cancel)
            );
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k_tf && e.kind == EventKind::Run)
            );

            // Pause mid-exit: Presence MUST stay Exiting (NOT Gone!)
            let t2 = t1 + Duration::from_millis(200);
            let _ = m.tick(t2);
            crate::testing::declare_at(&m, Some(t2));
            assert!(m.pause(k_lp));
            assert!(m.pause(k_tf));
            assert_eq!(
                m.presence(k_lp),
                Presence::Exiting,
                "paused exiting structured key must stay Exiting, not Gone"
            );
            assert_eq!(m.presence(k_tf), Presence::Exiting);

            // Cancel ends exit immediately -> Presence::Gone + EventKind::Cancel
            let _ = m.drain_events();
            assert!(m.cancel(k_lp));
            assert!(m.cancel(k_tf));
            assert_eq!(m.presence(k_lp), Presence::Gone);
            assert_eq!(m.presence(k_tf), Presence::Gone);
            let events = m.drain_events();
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k_lp && e.kind == EventKind::Cancel)
            );
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k_tf && e.kind == EventKind::Cancel)
            );

            // End event on normal enter -> to completion
            let k_end = key!();
            let t3 = t2 + Duration::from_secs(1);
            crate::testing::declare_at(&m, Some(t3));
            let _ = m.enter(
                k_end,
                &curve,
                LengthPercentage::px(0.0),
                LengthPercentage::px(50.0),
            );
            let _ = m.to(k_end, &curve, LengthPercentage::px(100.0));
            let _ = m.drain_events();
            let _ = m.tick(t3);
            let _ = m.tick(t3 + Duration::from_secs(2));
            let events = m.drain_events();
            assert!(
                events
                    .iter()
                    .any(|e| e.key == k_end && e.kind == EventKind::End),
                "structured enter -> to must emit EventKind::End on settle"
            );
        }

        #[test]
        fn blend_backed_css_types_interoperate_across_all_operations() {
            // 1. BoxShadowList
            check_full_matrix(
                "BoxShadowList",
                &BoxShadowList::from(BoxShadow::new(Vector::new(0.0, 0.0), Color::BLACK)),
                &BoxShadowList::from(BoxShadow::new(Vector::new(10.0, 0.0), Color::BLACK)),
                &BoxShadowList::from(BoxShadow::new(Vector::new(20.0, 0.0), Color::BLACK)),
                &BoxShadowList::from(BoxShadow::new(Vector::new(0.0, 0.0), Color::BLACK)),
                |list| list.shadows().first().map_or(0.0, |s| s.offset().x),
            );

            // 2. TextShadowList
            check_full_matrix(
                "TextShadowList",
                &TextShadowList::from(TextShadow::new(Vector::new(0.0, 0.0), Color::BLACK)),
                &TextShadowList::from(TextShadow::new(Vector::new(10.0, 0.0), Color::BLACK)),
                &TextShadowList::from(TextShadow::new(Vector::new(20.0, 0.0), Color::BLACK)),
                &TextShadowList::from(TextShadow::new(Vector::new(0.0, 0.0), Color::BLACK)),
                |list| list.shadows().first().map_or(0.0, |s| s.offset().x),
            );

            // 3. ClipPath
            check_full_matrix(
                "ClipPath",
                &ClipPath::inset(Inset::uniform(LengthPercentage::px(0.0))),
                &ClipPath::inset(Inset::uniform(LengthPercentage::px(10.0))),
                &ClipPath::inset(Inset::uniform(LengthPercentage::px(20.0))),
                &ClipPath::inset(Inset::uniform(LengthPercentage::px(0.0))),
                |clip| match clip.shape() {
                    Some(ClipShape::Inset(inset)) => inset.top().resolve(100.0),
                    other => panic!("expected inset, got {other:?}"),
                },
            );

            // 4. MaskList
            check_full_matrix(
                "MaskList",
                &MaskList::from(MaskLayer::gradient(grad_linear(
                    0.0,
                    Color::BLACK,
                    Color::WHITE,
                ))),
                &MaskList::from(MaskLayer::gradient(grad_linear(
                    90.0,
                    Color::BLACK,
                    Color::WHITE,
                ))),
                &MaskList::from(MaskLayer::gradient(grad_linear(
                    180.0,
                    Color::BLACK,
                    Color::WHITE,
                ))),
                &MaskList::from(MaskLayer::gradient(grad_linear(
                    0.0,
                    Color::BLACK,
                    Color::WHITE,
                ))),
                |masks| match masks.layers()[0].source() {
                    MaskSource::Gradient(g) => linear_angle(g),
                    other => panic!("expected linear gradient mask, got {other:?}"),
                },
            );

            // 5. DashPattern
            check_full_matrix(
                "DashPattern",
                &DashPattern::solid().with_offset(0.0),
                &DashPattern::solid().with_offset(10.0),
                &DashPattern::solid().with_offset(20.0),
                &DashPattern::solid().with_offset(0.0),
                DashPattern::offset,
            );

            // 6. DecorationLine
            check_full_matrix(
                "DecorationLine",
                &DecorationLine::solid(1.0, Color::BLACK),
                &DecorationLine::solid(5.0, Color::BLACK),
                &DecorationLine::solid(10.0, Color::BLACK),
                &DecorationLine::solid(1.0, Color::BLACK),
                DecorationLine::thickness,
            );

            // 7. Discrete<u32>
            let curve = linear_1s();
            let m = Motion::new();
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let h = m.enter(k, &curve, Discrete(0_u32), Discrete(1_u32));
            assert_eq!(m.presence(k), Presence::Entering);
            assert_eq!(
                m.get::<Discrete<u32>>(k).map(|g| g.get()),
                Some(Discrete(0))
            );
            let _ = m.tick(epoch);
            let t_mid = epoch + Duration::from_millis(300);
            let _ = m.tick(t_mid);
            crate::testing::declare_at(&m, Some(t_mid));
            let h2 = m.to(k, &curve, Discrete(2_u32));
            assert_eq!(m.presence(k), Presence::Present);
            let _ = m.tick(t_mid + Duration::from_secs(2));
            assert_eq!(h2.get(), Discrete(2));
            assert_eq!(h.get(), Discrete(2));
            let t_ret = t_mid + Duration::from_secs(2);
            crate::testing::declare_at(&m, Some(t_ret));
            let _ = m.retire(k, &curve, Discrete(0_u32));
            assert_eq!(m.presence(k), Presence::Exiting);
            let _ = m.tick(t_ret + Duration::from_secs(2));
            assert_eq!(m.presence(k), Presence::Gone);
        }
    }
}
