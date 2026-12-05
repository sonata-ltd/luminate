//! The [`Motion`] handle and its engine.

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arc_swap::ArcSwap;

use iced_core::Size;
use iced_core::time::Instant;

use crate::key::{MotionKey, TrackKey};
use crate::set::MotionSet;
use crate::slots::Slots;
use crate::structured::{Leaves, Published, Shared, Source, Structure, Working};
use crate::track::{Curve, Phase, Step, Tier, Track};
use crate::transform::pose::{Start, TransformEnds};
use crate::transform::{Interpolate, TransformList, TransformPose};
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

/// The largest delta one frame may spend, in seconds: about four frames of a
/// 60 Hz display.
///
/// A frame is charged the wall-clock time since the previous one, and that is
/// right up to the point where there *was* no previous frame in any
/// meaningful sense — a stall while a pipeline compiled, a window that came
/// back from behind another one. Passing such a gap through would advance an
/// animation to its end in a single step, which reads as a teleport rather
/// than motion. Capping it makes the animation lose time instead of position:
/// it resumes from where it stopped and still arrives, a little later than
/// wall-clock would say.
///
/// The cap is deliberately generous. A machine genuinely running at 20 FPS is
/// under it, and keeps animating in real time; only an actual hitch is
/// clipped.
pub(crate) const MAX_FRAME: f32 = 1.0 / 15.0;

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

/// The two ends of a [`Motion::transition`]: its progress runs from `from`
/// at 0 to `to` at 1.
struct Segment<T> {
    from: T,
    to: T,
    /// The run of the progress track these ends belong to; see
    /// [`Track::restart_with`].
    run: u64,
    /// The value where that run comes to rest: the blend at the progress
    /// track's own final value. An even alternating cycle returns to the
    /// progress at which it began. What [`Anim::target`] reads.
    rest: T,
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

/// Reports a key reused with a value of another shape or kind: a
/// programming error, so a debug assertion and an error in the log. In
/// release the caller then degrades as documented on [`Motion`]: the key is
/// given a fresh track of the new shape (and [`Motion::get`] finds nothing).
fn report_reuse(key: MotionKey, mismatch: Mismatch) {
    let message = match mismatch {
        Mismatch::Shape => "was reused with a different `Animatable` type",
        Mismatch::Kind => "was reused with another meaning (a plain track, or another transition)",
    };
    debug_assert!(false, "{key:?} {message}");
    log::error!("{key:?} {message}; it is given a fresh track");
}

/// Per-key state shared by all handles, so retargets reach earlier handles.
enum SegmentState {
    Ends(Arc<dyn Any + Send + Sync>),
    Structured(Arc<dyn Source>),
}

impl SegmentState {
    fn erased(&self) -> Arc<dyn Any + Send + Sync> {
        match self {
            Self::Ends(ends) => Arc::clone(ends),
            Self::Structured(group) => group.clone(),
        }
    }
}

struct Engine {
    tracks: Mutex<HashMap<TrackKey, Arc<Track>>>,
    segments: Mutex<HashMap<MotionKey, SegmentState>>,
    /// Counts `view()` builds. This is the garbage collector's clock. See
    /// [`GC_IDLE_BUILDS`].
    build: AtomicU64,
    last_tick: Mutex<Option<Instant>>,
    /// The engine's own time, in nanoseconds: the sum of the frame times it
    /// has advanced its tracks by (each capped as they are). What a
    /// discrete change's switch instant is compared with (R4.8).
    clock: Arc<AtomicU64>,
    ticked: AtomicBool,
    /// Whether the previous tick left anything moving. Frames are produced on
    /// demand, so this is what separates "the last frame was one frame ago"
    /// from "there were no frames at all until now". See [`MAX_FRAME`].
    was_moving: AtomicBool,
    /// The build during which the first animation started, or [`NEVER`].
    first_start_build: AtomicU64,
    warned_never_ticked: AtomicBool,
    /// The build at which [`Motion::collect`] last ran.
    last_gc_build: AtomicU64,
    /// The host that ticked last (`0` = none) and the build it ticked in.
    last_host: AtomicU64,
    last_host_build: AtomicU64,
    warned_two_hosts: AtomicBool,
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
/// `Interpolate` type and of another, or a transition and
/// [`transform`](Self::transform)) — is a programming error: a debug
/// assertion, and an error in the log. In release the declaration is
/// checked before the key's track is touched, and every mismatch takes the
/// one path: the key is given a fresh track, as if it had never been seen.
/// A handle on the old track keeps reading it as it was, in its own
/// meaning — that track is never ticked or retargeted again — and
/// [`get`](Self::get) of the other type finds nothing.
#[derive(Clone)]
pub struct Motion(Arc<Engine>);

impl std::fmt::Debug for Motion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut out = f.debug_struct("Motion");
        match self.0.tracks.try_lock() {
            Ok(tracks) => out.field("tracks", &tracks.len()),
            Err(_) => out.field("tracks", &"<locked>"),
        };
        out.field("build", &self.0.build.load(Ordering::Relaxed))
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
            build: AtomicU64::new(0),
            last_tick: Mutex::new(None),
            clock: Arc::new(AtomicU64::new(0)),
            ticked: AtomicBool::new(false),
            was_moving: AtomicBool::new(false),
            first_start_build: AtomicU64::new(NEVER),
            warned_never_ticked: AtomicBool::new(false),
            last_gc_build: AtomicU64::new(0),
            last_host: AtomicU64::new(0),
            last_host_build: AtomicU64::new(0),
            warned_two_hosts: AtomicBool::new(false),
        }))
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

        let build = self.0.build.load(Ordering::Relaxed);
        let _ = self.0.first_start_build.compare_exchange(
            NEVER,
            build,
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
        let build = self.0.build.load(Ordering::Relaxed);

        first != NEVER && build.saturating_sub(first) > 2
    }

    /// Whether two distinct hosts have ever ticked this engine in one build.
    #[cfg(test)]
    pub(crate) fn two_hosts_seen(&self) -> bool {
        self.0.warned_two_hosts.load(Ordering::Relaxed)
    }

    fn note_host(&self, host: HostId) {
        let build = self.0.build.load(Ordering::Relaxed);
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

    /// Looks up the plain track at `key`, creating it at `initial` if
    /// absent.
    ///
    /// Returns the track and whether this call created it.
    fn track_for(&self, key: MotionKey, curve: Curve, initial: &[f32]) -> (Arc<Track>, bool) {
        let mut tracks = self
            .0
            .tracks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        self.track_in(&mut tracks, key, curve, initial, None)
    }

    /// [`track_for`](Self::track_for) on a map the caller has locked, for
    /// a plain track or, with `ends` (the type of its ends), a transition's
    /// progress.
    ///
    /// A key whose track has another shape or meaning is reported and given
    /// a fresh track, which the returned flag says was created: the one
    /// path every mismatch takes. The old track leaves the engine, so it is
    /// never ticked again, and a handle that holds it keeps reading the
    /// value it had, in its own meaning.
    fn track_in(
        &self,
        tracks: &mut HashMap<TrackKey, Arc<Track>>,
        key: MotionKey,
        curve: Curve,
        initial: &[f32],
        ends: Option<std::any::TypeId>,
    ) -> (Arc<Track>, bool) {
        if let Some(track) = tracks.get(&TrackKey::Public(key)) {
            match reuse_mismatch(track, initial.len(), ends) {
                None => return (Arc::clone(track), false),
                // Never handed a track of another shape: its state is sized
                // by its components, and feeding it this declaration would
                // index past them. The old track stays with any handle that
                // holds it, consistent with itself.
                Some(mismatch) => report_reuse(key, mismatch),
            }
        }

        let track = Arc::new(Track::new(
            curve,
            initial,
            ends,
            self.0.build.load(Ordering::Relaxed),
        ));

        let _ = tracks.insert(TrackKey::Public(key), Arc::clone(&track));

        (track, true)
    }

    /// Animates one property toward `target`.
    ///
    /// Idempotent: safe to call from `view()` on every rebuild. A track seen
    /// for the first time starts *at* `target` rather than animating in from
    /// nowhere. Use [`enter`] for that.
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
    /// A structured value — a
    /// [`LengthPercentage`](crate::values::LengthPercentage), a
    /// [`TransformOrigin`](crate::transform::TransformOrigin), a
    /// [`Gradient`](crate::gradient::Gradient) — animates number by number
    /// the same way, under any curve: see [`Target`] and the design note's
    /// R4 ("structured springs").
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn to<T: Target>(&self, key: MotionKey, curve: Curve, target: T) -> Anim<T::Output> {
        target.animate(self, key, curve)
    }

    /// [`to`](Self::to) for a value whose components are plain numbers.
    pub(crate) fn to_slots<T: Animatable>(
        &self,
        key: MotionKey,
        curve: Curve,
        target: T,
    ) -> Anim<T> {
        let goal = slots_of(target);
        let (track, _) = self.track_for(key, curve, &goal);

        track.touch();
        track.retarget(curve, &goal);
        track.set_phase(Phase::Present);

        if !track.is_settled() {
            self.note_started();
        }

        Anim::live(track)
    }

    /// Animates a structured value toward `target` leaf by leaf (R4): see
    /// [`crate::structured`]. Idempotent like [`to`](Self::to).
    pub(crate) fn structured<T: Structure>(
        &self,
        key: MotionKey,
        curve: Curve,
        target: T,
    ) -> (Anim<T::Output>, Arc<Shared<T>>) {
        let mut tracks = self
            .0
            .tracks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut segments = self
            .0
            .segments
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (anchor, created) = self.track_in(
            &mut tracks,
            key,
            curve,
            &[0.0],
            Some(std::any::TypeId::of::<Shared<T>>()),
        );
        let existing = (!created)
            .then(|| segments.get(&key))
            .flatten()
            .and_then(|state| state.erased().downcast::<Shared<T>>().ok());
        let build = self.0.build.load(Ordering::Relaxed);
        let shared = if let Some(shared) = existing {
            let mut working = crate::structured::lock(&shared);
            let working = &mut *working;
            let mut leaves = Leaves {
                key,
                curve,
                build,
                tier: shared.anchor.tier(),
                clock: self.0.clock.load(Ordering::Relaxed),
                map: &mut tracks,
                tracks: &mut working.tracks,
                free: &mut working.free,
                salt: &mut working.salt,
            };
            T::prune(&mut working.state, &mut leaves);
            // A changed curve alone is a retarget, as for a scalar track.
            if working.curve != curve {
                let skip = T::timelines(&working.state);
                leaves.recurve(&skip);
                T::restart_timelines(&mut working.state, &mut leaves);
                working.curve = curve;
            }
            if working.target != target {
                target.retarget(&mut working.state, &mut leaves);
                working.target = target;
            }
            shared.publish(working);
            Arc::clone(&shared)
        } else {
            let mut list = Vec::new();
            let mut free = Vec::new();
            let mut salt = 0;
            let mut leaves = Leaves {
                key,
                curve,
                build,
                tier: None,
                clock: self.0.clock.load(Ordering::Relaxed),
                map: &mut tracks,
                tracks: &mut list,
                free: &mut free,
                salt: &mut salt,
            };
            let state = target.rest(&mut leaves);
            let working = Working {
                state,
                target,
                curve,
                tracks: list,
                free,
                salt,
            };
            let shared = Arc::new(Shared {
                published: ArcSwap::from_pointee(Published {
                    state: working.state.clone(),
                    tracks: working.tracks.clone().into(),
                }),
                working: Mutex::new(working),
                anchor: Arc::clone(&anchor),
                clock: Arc::clone(&self.0.clock),
            });
            let _ = segments.insert(key, SegmentState::Structured(shared.clone()));
            shared
        };
        drop(segments);
        drop(tracks);

        anchor.touch();
        crate::structured::touch(&*shared);
        if !crate::structured::settled(&*shared) {
            self.note_started();
        }
        let read = Arc::clone(&shared);
        let anim = Anim::group(Arc::clone(&shared) as Arc<dyn Source>, move |reading| {
            read.read(reading == Reading::Target)
        });
        (anim, shared)
    }

    /// Animates a whole named property set toward `target`.
    ///
    /// Each field of the set gets its own track under a key derived from
    /// `key` with [`MotionKey::salted`], and they all share `curve`, so the
    /// properties move together as one transition. Idempotent like [`to`].
    ///
    /// [`to`]: Self::to
    #[must_use = "the animated twin is what widgets read; discarding it leaves tracks nothing binds"]
    pub fn to_set<S: MotionSet>(&self, key: MotionKey, curve: Curve, target: S) -> S::Animated {
        target.bind(self, key, curve)
    }

    /// Restarts a property at `from` and animates it to `to`, discarding any
    /// motion in progress.
    ///
    /// This is the one-shot form, the equivalent of a web
    /// `animate(el, { opacity: [0, 1] })`. Combine with [`Curve::delayed`] to
    /// stagger a sequence.
    ///
    /// Unlike [`to`] it is **not** idempotent: every call restarts the
    /// sequence. Call it in response to the event that should trigger it,
    /// not from `view()`, where every rebuild would replay it. The handle it
    /// returns is often discarded on purpose; fetch it again in `view()` with
    /// [`get`].
    ///
    /// [`to`]: Self::to
    /// [`get`]: Self::get
    pub fn play<T: Animatable>(&self, key: MotionKey, curve: Curve, from: T, to: T) -> Anim<T> {
        let (start, goal) = (slots_of(from), slots_of(to));
        let (track, _) = self.track_for(key, curve, &start);

        track.touch();
        track.restart(curve, &start, &goal);
        track.set_phase(Phase::Present);
        self.note_started();

        Anim::live(track)
    }

    /// Animates a structured value toward `target`, the way a CSS
    /// `transition` does: through a progress from 0 to 1, with the value
    /// blending its two ends itself ([`Interpolate`]).
    ///
    /// This is how a value whose blend is not per number is animated: one
    /// whose interpolation follows rules of its own. A transform list has
    /// its own form of this, [`transform`](Self::transform), since its blend
    /// also needs the box it transforms.
    ///
    /// Idempotent like [`to`]: safe to call from `view()` on every rebuild.
    /// A key seen for the first time rests at `target`. A `target` that
    /// differs from the last one starts a new transition from wherever the
    /// value is now, so an interrupted transition carries on from its
    /// current pose rather than jumping; the progress restarts at 0 under
    /// `curve`, without the velocity of the previous run (two blends have
    /// no common velocity to keep). The same `target` and `curve` again
    /// change nothing. Changing only the curve keeps the blend's two ends
    /// and retargets its progress from the current position.
    ///
    /// Every handle on the key reads the same two ends, held behind a
    /// lock-free [`ArcSwap`]: a handle obtained before a retarget — kept in
    /// a widget's state across rebuilds, say — follows the new transition
    /// from its first frame, never the old ends with the new progress. The
    /// ends are tagged with the run of the progress they belong to, so this
    /// holds even for a read on another thread racing the retarget, and two
    /// threads declaring a new key at once share one pair of ends. A read is
    /// a few atomic loads and the blend itself, which for a
    /// [`TransformList`](crate::transform::TransformList) allocates the
    /// blended list; keep the list short.
    ///
    /// Reusing a key of another transition type (or of a
    /// [`transform`](Self::transform)), or a key of a plain track ([`to`],
    /// [`play`], [`enter`], [`retire`]) — or the other way round — is a
    /// programming error: a debug assertion and an error in the log. In
    /// release the transition takes the key over with a fresh progress
    /// track and its ends reset to `target`; see [`Motion`]'s "Reusing a
    /// key".
    ///
    /// [`to`]: Self::to
    /// [`play`]: Self::play
    /// [`enter`]: Self::enter
    /// [`retire`]: Self::retire
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn transition<T: Interpolate + PartialEq>(
        &self,
        key: MotionKey,
        curve: Curve,
        target: T,
    ) -> Anim<T> {
        let (fresh, compare) = (target.clone(), target.clone());
        let (track, segment) = self.ended_track(
            key,
            curve,
            |run| Segment {
                from: fresh.clone(),
                rest: fresh.clone(),
                to: fresh,
                run,
            },
            move |ends: &Segment<T>| ends.to != compare,
            |ends, rest| Segment {
                from: ends.from.clone(),
                to: ends.to.clone(),
                run: ends.run,
                rest: ends.from.interpolate(&ends.to, rest),
            },
            |ends, progress, run, end| {
                let from = ends.from.interpolate(&ends.to, progress);
                let rest = from.interpolate(&target, end);
                Segment {
                    from,
                    to: target,
                    run,
                    rest,
                }
            },
        );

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
                let progress = track.value()[0];
                let ends = segment.load();
                if ends.run > run {
                    ends.from.clone()
                } else {
                    ends.from.interpolate(&ends.to, progress)
                }
            }
        })
    }

    /// Animates a transform toward `target` the way a CSS `transition` on
    /// `transform` does.
    ///
    /// Like [`transition`](Self::transition) — a progress from 0 to 1 under
    /// `curve`, idempotent in `view()`, every handle reading one pair of ends
    /// — except that a transform cannot be blended without the box it
    /// transforms: its percentages, and the matrix a mismatched pair blends
    /// through, depend on the box's size. The handle therefore yields a
    /// [`TransformPose`], which the widget that knows the box
    /// [resolves](TransformPose::resolve).
    ///
    /// A `target` that differs from the last one interrupts the transition.
    /// The pose it had reached becomes the new start, with every function
    /// that blended as a function kept as authored (percentages, whole turns)
    /// and only a remainder that blended as a matrix resolved; the new
    /// target is kept as authored, and the history before the interruption
    /// is discarded. That snapshot needs a box only when such a remainder
    /// holds a percentage; it is then taken against the first box a resolve
    /// brings, or against the box given to
    /// [`transform_in`](Self::transform_in).
    ///
    /// The resize contract: an interrupted transition starts from its
    /// resolved pose at interruption; its new authored target continues to
    /// resolve against the current reference box.
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn transform(
        &self,
        key: MotionKey,
        curve: Curve,
        target: TransformList,
    ) -> Anim<TransformPose> {
        self.transform_with(key, curve, target, None)
    }

    /// [`transform`](Self::transform), with the reference box the transform
    /// is drawn in known now: an interruption is resolved against it at
    /// once.
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn transform_in(
        &self,
        key: MotionKey,
        curve: Curve,
        target: TransformList,
        reference: Size,
    ) -> Anim<TransformPose> {
        self.transform_with(key, curve, target, Some(reference))
    }

    fn transform_with(
        &self,
        key: MotionKey,
        curve: Curve,
        target: TransformList,
        reference: Option<Size>,
    ) -> Anim<TransformPose> {
        let (fresh, compare) = (target.clone(), target.clone());
        let (track, ends) = self.ended_track(
            key,
            curve,
            |run| TransformEnds {
                from: Start::Resolved(fresh.clone()),
                to: fresh,
                run,
                rest: 1.0,
            },
            move |ends: &TransformEnds| ends.to != compare,
            |ends, rest| TransformEnds {
                rest,
                ..ends.clone()
            },
            |ends, progress, run, rest| ends.interrupted(progress, target, run, rest, reference),
        );

        Anim::derived(track, move |track, reading| match reading {
            // Where the run comes to rest is stored with its ends: a target
            // read needs no progress at all, so it can never pair new ends
            // with another run's.
            Reading::Target => {
                let loaded = ends.load_full();
                let rest = loaded.rest;
                TransformPose::blend(loaded, rest)
            }
            // As `transition`: the run, the progress, then the ends.
            Reading::Value => {
                let run = track.run();
                let progress = track.value()[0];
                let loaded = ends.load_full();
                let t = if loaded.run > run { 0.0 } else { progress };
                TransformPose::blend(loaded, t)
            }
        })
    }

    /// A one-component progress track for `key` and the two ends it blends,
    /// kept together: what [`transition`](Self::transition) and
    /// [`transform`](Self::transform) are made of.
    ///
    /// A new key gets `fresh(run)`. An existing one whose ends are
    /// `changed` restarts its progress at 0 under `curve`, and the ends
    /// `restart(old, progress, run, rest)` makes go out under the progress
    /// track's lock, tagged with the run that starts from them, so a reader
    /// never pairs them with the old run's progress; `rest` is the progress
    /// that run comes to rest at. A curve-only change keeps the blend and
    /// run tag, publishing its new resting progress through `with_rest`.
    fn ended_track<S: Send + Sync + 'static>(
        &self,
        key: MotionKey,
        curve: Curve,
        fresh: impl FnOnce(u64) -> S,
        changed: impl FnOnce(&S) -> bool,
        with_rest: impl FnOnce(&S, f32) -> S,
        restart: impl FnOnce(&S, f32, u64, f32) -> S,
    ) -> (Arc<Track>, Arc<ArcSwap<S>>) {
        let declared = [1.0];

        // The track and its ends are found, or made, under both locks at
        // once (in `collect`'s order), so two first declarations of a key
        // cannot each install ends of their own and leave one handle on
        // ends nothing updates. Retargets stay under the ends' lock, one at
        // a time.
        let mut tracks = self
            .0
            .tracks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut segments = self
            .0
            .segments
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (track, created) = self.track_in(
            &mut tracks,
            key,
            curve,
            &declared,
            Some(std::any::TypeId::of::<S>()),
        );
        drop(tracks);

        let existing = (!created)
            .then(|| segments.get(&key))
            .flatten()
            .map(|state| state.erased().downcast::<ArcSwap<S>>());

        let segment = match existing {
            // `track_in` hands back an existing track only when its ends are
            // of this type: every other case was given a fresh track, and
            // fresh ends below.
            Some(Err(_)) => {
                unreachable!("{key:?}: a kept progress track with ends of another type")
            }
            Some(Ok(segment)) => {
                let ends = segment.load_full();
                if changed(&ends) {
                    track.restart_with(curve, &[0.0], &declared, |progress, run, end| {
                        segment.store(Arc::new(restart(&ends, progress[0], run, end[0])));
                    });
                } else {
                    // A changed curve keeps the blend and starts its cycle
                    // at the current progress. Only its resting pose changes.
                    track.retarget_with(curve, &declared, |rest| {
                        segment.store(Arc::new(with_rest(&ends, rest[0])));
                    });
                }
                segment
            }
            None => {
                let segment = Arc::new(ArcSwap::from_pointee(fresh(track.run())));
                let _ = segments.insert(key, SegmentState::Ends(segment.clone()));
                segment
            }
        };
        drop(segments);

        track.touch();
        track.set_phase(Phase::Present);
        if !track.is_settled() {
            self.note_started();
        }
        (track, segment)
    }

    /// Animates a property in the first time `key` is seen, then behaves like
    /// [`to`].
    ///
    /// This is how a newly appended list item slides and fades into place
    /// without the application tracking which items are new.
    ///
    /// [`to`]: Self::to
    #[must_use = "the handle is what a widget reads; discarding it leaves a track nothing binds"]
    pub fn enter<T: Animatable>(&self, key: MotionKey, curve: Curve, from: T, to: T) -> Anim<T> {
        let requested = curve;
        let curve = curve.once();
        let (start, goal) = (slots_of(from), slots_of(to));

        let (track, created) = self.track_for(key, curve, &start);
        if !requested.repetition().is_once() {
            track.warn_ignored_repeat();
        }

        track.touch();

        if created {
            track.set_phase(Phase::Entering);
            track.restart(curve, &start, &goal);
        } else {
            track.retarget(curve, &goal);
            // A rebuild mid-entrance keeps `Entering`; only an exit is cancelled.
            if track.phase() == Phase::Exiting {
                track.set_phase(Phase::Present);
            }
        }

        if !track.is_settled() {
            self.note_started();
        }

        Anim::live(track)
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
    pub fn retire<T: Animatable>(&self, key: MotionKey, curve: Curve, to: T) -> Anim<T> {
        let requested = curve;
        let curve = curve.once();
        let goal = slots_of(to);

        let (track, _) = self.track_for(key, curve, &goal);
        if !requested.repetition().is_once() {
            track.warn_ignored_repeat();
        }

        track.touch();
        track.set_phase(Phase::Exiting);
        track.retarget(curve, &goal);

        // An unseen key rests at `to` already; that is not a missing host.
        if !track.is_settled() {
            self.note_started();
        }

        Anim::live(track)
    }

    /// Looks a track up without retargeting it.
    ///
    /// The `view()`-side half of a one-shot: call [`play`] from `update` in
    /// response to the triggering event, then bind the handle in `view` with
    /// `get`, which touches the track (keeping it out of the garbage
    /// collector) but never restarts it. Returns `None` for a key the engine
    /// has not seen.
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
    pub fn get<T: Animatable>(&self, key: MotionKey) -> Option<Anim<T>> {
        let tracks = self
            .0
            .tracks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let track = tracks.get(&TrackKey::Public(key))?;

        // A value of another shape or kind is not this one.
        if let Some(mismatch) = reuse_mismatch(track, T::COMPONENTS, None) {
            report_reuse(key, mismatch);
            return None;
        }

        track.touch();

        Some(Anim::live(Arc::clone(track)))
    }

    /// Reports whether a keyed element is entering, settled, leaving, or done.
    #[must_use]
    pub fn presence(&self, key: MotionKey) -> Presence {
        let tracks = self
            .0
            .tracks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let Some(track) = tracks.get(&TrackKey::Public(key)) else {
            return Presence::Gone;
        };

        track.touch();

        match (track.phase(), track.is_settled()) {
            (Phase::Exiting, true) => Presence::Gone,
            (Phase::Exiting, false) => Presence::Exiting,
            (Phase::Entering, false) => Presence::Entering,
            (Phase::Entering, true) | (Phase::Present, _) => Presence::Present,
        }
    }

    /// Advances every track to `now`.
    ///
    /// Called once per frame by [`Host`], before the event reaches the rest
    /// of the tree, so every widget reads this frame's values.
    ///
    /// The real elapsed time is used; springs are evaluated in closed form,
    /// so wall-clock and animation time agree frame by frame. A timestamp
    /// equal to or older than the last one advances nothing and only reports
    /// whether frames are still wanted.
    ///
    /// Two gaps are not animation time and are not spent as such. A frame
    /// that follows a tick which left everything at rest starts the clock and
    /// advances nothing, exactly as the very first tick of an engine does:
    /// frames are produced on demand, so the interval before an animation
    /// began is however long the interface sat still, not motion anybody
    /// missed. Beyond that, a single frame spends at most 1/15 s, so a stall
    /// — a pipeline compiling, a window coming back from behind another —
    /// resumes the animation instead of teleporting it to the end.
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

        let dt = {
            let mut last = self
                .0
                .last_tick
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);

            match *last {
                // A repeated or older timestamp advances nothing. Two redraws
                // can legitimately share an instant; it is not a diagnostic.
                Some(previous) if now <= previous => return self.pending_status(),
                Some(previous) => {
                    *last = Some(now);
                    now.saturating_duration_since(previous)
                }
                None => {
                    *last = Some(now);
                    std::time::Duration::ZERO
                }
            }
        };
        let step = dt.min(std::time::Duration::from_secs_f32(MAX_FRAME));
        let dt = dt.as_secs_f32();

        self.0.ticked.store(true, Ordering::Relaxed);

        // Nothing was moving when the last frame was drawn, so no frames have
        // been produced since: the gap is idle time, not a long frame. The
        // clock restarts, the same as on the engine's first tick ever, and
        // this frame's own delta is the next one's to spend.
        let dt = if self.0.was_moving.load(Ordering::Relaxed) {
            dt.min(MAX_FRAME)
        } else {
            0.0
        };

        if dt > 0.0 {
            let nanos = u64::try_from(step.as_nanos()).unwrap_or(u64::MAX);
            let _ = self.0.clock.fetch_add(nanos, Ordering::Relaxed);
        }

        if dt <= 0.0 {
            // The clock starts (or restarts); nothing advances. A track that
            // was just retargeted reports as animating, so the host asks for
            // the frame that will move it.
            let status = self.pending_status();
            self.0.was_moving.store(status.animating, Ordering::Relaxed);
            return status;
        }

        let tracks = self
            .0
            .tracks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut status = TickStatus::default();

        for track in tracks.values() {
            match track.tick(dt) {
                Step::Settled => {}
                Step::Holding => status.animating = true,
                Step::Moved => {
                    status.animating = true;
                    let layout = track.tier() == Some(Tier::Layout);
                    // Unmarked reads as Paint: a redraw, never a relayout.
                    status.layout_invalid |= layout;
                    if layout && track.is_forever() {
                        track.warn_forever_layout();
                    }
                }
            }
        }

        self.0.was_moving.store(status.animating, Ordering::Relaxed);

        status
    }

    /// The status for a frame that advanced nothing: whether tracks are still
    /// waiting for frames, never a stale layout.
    fn pending_status(&self) -> TickStatus {
        let tracks = self
            .0
            .tracks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        TickStatus {
            animating: tracks.values().any(|track| !track.is_settled()),
            layout_invalid: false,
        }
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
        let ended = self.0.build.fetch_add(1, Ordering::Relaxed);
        let tracks = self
            .0
            .tracks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        for track in tracks.values() {
            track.stamp(ended);
        }
        drop(tracks);

        if self.never_ticked_stale() && !self.0.warned_never_ticked.swap(true, Ordering::Relaxed) {
            log::warn!(
                "an animation started several view builds ago on a `Motion` that has never been \
                 ticked; wrap the view in `Host` (`motion.host(view)`) or nothing will move"
            );
        }
    }

    /// Drops tracks that have settled (a track repeating for ever counts as
    /// settled here), that no [`Anim`] handle references, and that no view
    /// build has touched for a few builds.
    ///
    /// Keys are derived from call sites and runtime data, so a long-running
    /// application would otherwise accumulate a track per element it ever
    /// showed. [`Host`] runs this once per view build; call it yourself only
    /// when driving the engine without a host.
    ///
    /// [`Host`]: crate::widget::Host
    pub fn collect(&self) {
        let build = self.0.build.load(Ordering::Relaxed);
        let mut tracks = self
            .0
            .tracks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut segments = self
            .0
            .segments
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let active_or_recent = |track: &Track| {
            (!track.is_settled() && !track.is_forever())
                || build.saturating_sub(track.last_touched()) < GC_IDLE_BUILDS
        };
        let keep_track =
            |track: &Arc<Track>| Arc::strong_count(track) > 1 || active_or_recent(track);

        // A group owns its anchor and leaves. Release it before counting
        // track references, once no handle owns it and all its tracks can go.
        segments.retain(|key, state| match state {
            SegmentState::Ends(_) => tracks.get(&TrackKey::Public(*key)).is_some_and(keep_track),
            SegmentState::Structured(group) => {
                if Arc::strong_count(group) > 1 {
                    return true;
                }
                let mut keep = false;
                group.for_each(&mut |track| keep |= active_or_recent(track));
                keep
            }
        });
        tracks.retain(|_, track| keep_track(track));
    }

    /// Runs [`collect`](Self::collect) once per view build rather than once
    /// per frame.
    pub(crate) fn gc_if_built(&self) {
        let build = self.0.build.load(Ordering::Relaxed);
        if self.0.last_gc_build.swap(build, Ordering::Relaxed) != build {
            self.collect();
        }
    }

    /// Returns the number of live tracks. Intended for demos and diagnostics.
    #[must_use]
    pub fn track_count(&self) -> usize {
        self.0
            .tracks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

/// A value [`Motion::to`] animates: every [`Animatable`] (component by
/// component, on one track) and the structured values (leaf by leaf, R4):
/// [`LengthPercentage`](crate::values::LengthPercentage),
/// [`TransformOrigin`](crate::transform::TransformOrigin) and
/// [`Gradient`](crate::gradient::Gradient).
pub trait Target: Clone + 'static {
    /// What the handle reads.
    type Output: Clone + 'static;

    /// Declares the animation; see [`Motion::to`].
    #[doc(hidden)]
    fn animate(self, motion: &Motion, key: MotionKey, curve: Curve) -> Anim<Self::Output>;
}

impl<T: Animatable> Target for T {
    type Output = T;

    fn animate(self, motion: &Motion, key: MotionKey, curve: Curve) -> Anim<T> {
        motion.to_slots(key, curve, self)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use iced::time::Instant;

    use super::{GC_IDLE_BUILDS, HostId, MAX_FRAME};
    use crate::testing::FrameClock;
    use crate::{Curve, Motion, Presence, SpringParams, Tier, key};

    /// A fast spring for tests; not the shipped `curves::SMOOTH`.
    const FAST: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)));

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
        let curve = Curve::ease(iced::animation::Easing::Linear, Duration::from_millis(500));

        let _ = m.to(key, curve, 0.0_f32);
        let value = m.to(key, curve, 100.0_f32);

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
        let curve = Curve::ease(iced::animation::Easing::Linear, Duration::from_millis(200))
            .delayed(Duration::from_millis(300));

        let _ = m.to(key, curve, 0.0_f32);
        let value = m.to(key, curve, 100.0_f32);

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
    fn animation_time_tracks_wall_clock_at_any_frame_rate() {
        // Two engines run the same animation over the same wall-clock span, one at
        // 60 FPS and one at 20 FPS, and must land in the same place: springs are
        // evaluated in closed form, so the frame interval does not matter.
        let smooth = Motion::new();
        let choppy = Motion::new();
        let key = key!();

        for m in [&smooth, &choppy] {
            let _ = m.to(key, FAST, 0.0_f32);
            let _ = m.to(key, FAST, 100.0_f32);
        }

        let start = Instant::now();

        for frame in 1..=30_u64 {
            let _ = smooth.tick(start + Duration::from_micros(16_667 * frame));
        }

        for frame in 1..=10_u64 {
            let _ = choppy.tick(start + Duration::from_micros(50_000 * frame));
        }

        let a = smooth.to(key, FAST, 100.0_f32).get();
        let b = choppy.to(key, FAST, 100.0_f32).get();

        assert!(
            (a - b).abs() < 2.0,
            "same elapsed time must give the same progress, got {a} at 60 FPS vs {b} at 20 FPS"
        );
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

        let _ = m.to(key, slow, 0.0_f32);
        let _ = m.to(key, slow, 100.0_f32);
        let _ = clock.run(6);
        let before = m.to(key, slow, 100.0_f32).get();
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
        let key = key!();
        let _ = m.to(key, FAST, 0.0_f32);
        let value = m.to(key, FAST, 100.0_f32);

        let start = Instant::now();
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
        let pair = Track::new(FAST, &[1.0, 2.0], None, 0);
        assert_eq!(reuse_mismatch(&pair, 2, None), None);
        assert_eq!(reuse_mismatch(&pair, 1, None), Some(Mismatch::Shape));
        assert_eq!(reuse_mismatch(&pair, 2, scalar), Some(Mismatch::Kind));
        let progress = Track::new(FAST, &[0.0], scalar, 0);
        assert_eq!(reuse_mismatch(&progress, 1, scalar), None);
        assert_eq!(reuse_mismatch(&progress, 1, None), Some(Mismatch::Kind));
        // The progress of transitions of different end types.
        assert_eq!(reuse_mismatch(&progress, 1, list), Some(Mismatch::Kind));
    }

    /// Review 4, finding 4, in release builds: a key reused with a value of
    /// another shape is reported and then degrades as documented — the key
    /// is given a fresh track of the new shape — on every path, and nothing
    /// panics, then or on any later frame.
    #[cfg(not(debug_assertions))]
    mod reuse_in_release {
        use std::time::Duration;

        use iced_core::Size;

        use crate::testing::FrameClock;
        use crate::{Curve, Easing, Motion, key};

        const LINEAR: Curve = Curve::ease(Easing::Linear, Duration::from_millis(100));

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

        impl crate::transform::Interpolate for Scalar {
            fn interpolate(&self, to: &Self, t: f32) -> Self {
                Self(self.0 + (to.0 - self.0) * t)
            }
        }

        /// Another, of another type.
        #[derive(Debug, Clone, Copy, PartialEq)]
        struct Other(f32);

        impl crate::transform::Interpolate for Other {
            fn interpolate(&self, to: &Self, t: f32) -> Self {
                Self(self.0 + (to.0 - self.0) * t)
            }
        }

        /// Review 5, finding 3: a transition replaced by one of another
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
            let _ = m.transform(k, LINEAR, turn(10.0));
            let _ = m.transform(k, LINEAR, turn(80.0));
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
            let _ = m.transform(k, LINEAR, turn(0.0));
            let transform = m.transform(k, LINEAR, turn(90.0));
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
            let value = m.transform(k, LINEAR, list.clone());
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

        let _ = m.to(key, curve, 0.0_f32);
        let value = m.to(key, curve, 100.0_f32);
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

        let _ = m.to(key, curve, 0.0_f32);
        let value = m.to(key, curve, 100.0_f32);
        let _ = clock.run(1);
        let _ = clock.run(12); // ~100 ms delay burnt, then ~100 ms of motion
        let moving = value.get();
        assert!(moving > 0.0 && moving < 100.0, "in flight: {moving}");

        // A reference spring at rest at the same pose, under the same delayed
        // curve, retargeted at the same moment.
        let rest = Motion::new();
        let mut rest_clock = FrameClock::new(&rest);
        let _ = rest.to(key, curve, moving);
        let _ = rest_clock.run(1); // start the clock first, so both see the same elapsed time
        let from_rest = rest.to(key, curve, 0.0_f32);
        // This engine has been sitting at rest, so its next frame only
        // restarts the clock, while `m` has been animating without a break.
        // Spending that frame here leaves both advancing frame for frame.
        let _ = rest_clock.run(1);

        // Retarget mid-flight: the pose holds for the delay…
        let _ = m.to(key, curve, 0.0_f32);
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
        fn quadratic(x: f32) -> f32 {
            x * x
        }
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let curve = Curve::ease(crate::Easing::Custom(quadratic), Duration::from_millis(500));

        let _ = m.to(key, curve, 0.0_f32);
        let value = m.to(key, curve, 100.0_f32);
        let _ = clock.run(1);
        let _ = clock.run(8);
        let mid = value.get();
        assert!(mid > 0.0 && mid < 100.0);

        // The same fn pointer compares equal, so the rebuild is a no-op.
        let _ = m.to(
            key,
            Curve::ease(crate::Easing::Custom(quadratic), Duration::from_millis(500)),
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
        let curve = Curve::ease(crate::Easing::Linear, Duration::ZERO);

        let _ = m.to(key, curve, 0.0_f32);
        let value = m.to(key, curve, 100.0_f32);
        let _ = clock.run(1);
        let _ = clock.run(1);
        assert_eq!(value.get(), 100.0);
        assert!(!value.is_animating());
    }

    #[test]
    fn a_stalled_frame_resumes_the_animation_instead_of_teleporting_it() {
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

        // Then the window is occluded (or a pipeline compiles) for half a
        // minute. The frame that follows spends `MAX_FRAME`, not the stall.
        let status = m.tick(start + Duration::from_secs(30));
        let after = value.get();
        assert!(status.animating, "the spring is still on its way");
        assert!(
            after > before && after < 100.0,
            "a stall resumes the spring rather than landing it: \
             {before} -> {after}"
        );

        // A capped frame is worth at most `MAX_FRAME` of animation, and the
        // spring still arrives under its own steam.
        let reference = Motion::new();
        let _ = reference.to(key, FAST, 0.0_f32);
        let paced = reference.to(key, FAST, 100.0_f32);
        let mut at = start;
        for _ in 0..2 {
            at += Duration::from_millis(16);
            let _ = reference.tick(at);
        }
        at += Duration::from_secs_f32(MAX_FRAME);
        let _ = reference.tick(at);
        assert_eq!(
            after,
            paced.get(),
            "the stalled frame advanced exactly one `MAX_FRAME`"
        );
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
            "the frame that restarts the clock advances nothing"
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

    mod transition {
        use std::time::Duration;

        use iced_core::{Degrees, Radians};

        use crate::testing::FrameClock;
        use iced_core::Size;

        use crate::transform::{Interpolate, TransformFunction, TransformList};
        use crate::{Curve, Easing, Motion, Tier, key};

        const BOX: Size = Size::new(100.0, 50.0);
        const LINEAR: Curve = Curve::ease(Easing::Linear, Duration::from_millis(100));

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
            let value = m.transform(key!(), LINEAR, rotate(30.0));
            assert!(!value.is_animating());
            assert_eq!(value.get().resolve(BOX), rotate(30.0));
            assert_eq!(value.target().resolve(BOX), rotate(30.0));
        }

        #[test]
        fn a_new_target_blends_from_the_old_one_and_arrives() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let _ = m.transform(k, LINEAR, rotate(0.0));
            let value = m.transform(k, LINEAR, rotate(90.0));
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
            let _ = m.transform(k, LINEAR, rotate(0.0));
            let first = m.transform(k, LINEAR, rotate(90.0));
            let _ = clock.run(2);
            let before = angle(&first.get().resolve(BOX));
            let again = m.transform(k, LINEAR, rotate(90.0));
            assert_eq!(angle(&again.get().resolve(BOX)), before, "no restart");
        }

        #[test]
        fn a_retarget_mid_flight_starts_from_the_current_pose_for_every_handle() {
            let m = Motion::new();
            let mut clock = FrameClock::new(&m);
            let k = key!();
            let _ = m.transform(k, LINEAR, rotate(0.0));
            // Kept across rebuilds, as a widget's state would keep it.
            let held = m.transform(k, LINEAR, rotate(100.0));
            let _ = clock.run(3);
            let before = angle(&held.get().resolve(BOX));

            let fresh = m.transform(k, LINEAR, rotate(-50.0));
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
            let _ = m.transform(k, LINEAR, from.clone());
            let value = m.transform(k, LINEAR, to.clone());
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
            let value = m.transform(k, LINEAR, rotate(5.0));
            value.mark_tier(Tier::Composite);
            assert_eq!(value.tier(), Some(Tier::Composite));

            for _ in 0..=crate::engine::GC_IDLE_BUILDS {
                m.end_build();
                m.collect();
            }
            assert_eq!(m.track_count(), 1, "the handle holds the track");
            assert_eq!(value.get().resolve(BOX), rotate(5.0));

            drop(value);
            m.collect();
            assert_eq!(m.track_count(), 0);
            // A collected key starts afresh, at rest.
            let again = m.transform(k, LINEAR, rotate(7.0));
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
            let _ = m.transform(k, LINEAR, rotate(5.0));
        }

        /// And the other way round: a transition's progress is not a value
        /// to drive with `to`.
        #[test]
        #[cfg(debug_assertions)]
        #[should_panic(expected = "was reused")]
        fn a_transition_key_reused_for_a_plain_track_is_caught() {
            let m = Motion::new();
            let k = key!();
            let _ = m.transform(k, LINEAR, rotate(5.0));
            let _ = m.to(k, LINEAR, 99.0_f32);
        }

        /// Review 5, finding 3: transitions of different end types are as
        /// much a reuse as a transition and a plain track.
        #[test]
        #[cfg(debug_assertions)]
        #[should_panic(expected = "was reused")]
        fn a_transition_key_reused_for_another_end_type_is_caught() {
            let m = Motion::new();
            let k = key!();
            let _ = m.transition(k, LINEAR, crate::transform::TransformOrigin::TOP_LEFT);
            let _ = m.transform(k, LINEAR, rotate(5.0));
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
            let value = m.transform(k, LINEAR, rotate(5.0));
            assert_eq!(value.get().resolve(BOX), rotate(5.0));
            let value = m.transform(k, LINEAR, rotate(15.0));
            let _ = clock.run_until_settled();
            assert_eq!(value.get().resolve(BOX), rotate(15.0));
        }

        /// Review 4, finding 1: a target read racing retargets is always one
        /// of the declared targets — never the start of a run whose first
        /// progress the read missed.
        #[test]
        fn a_concurrent_target_read_is_always_a_declared_target() {
            use std::sync::Arc;
            use std::sync::atomic::{AtomicBool, Ordering};

            let m = Motion::new();
            let k = key!();
            let _ = m.transform(k, LINEAR, rotate(42.0));
            let handle = m.transform(k, LINEAR, rotate(100.0));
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
                let _ = m.transform(k, LINEAR, rotate(if i % 2 == 0 { 200.0 } else { 100.0 }));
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
            let _ = m.transition(k, there_and_back, Scalar(0.0));
            let value = m.transition(k, there_and_back, Scalar(10.0));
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
            let _ = m.transition(scalar, twice, Scalar(0.0));
            let _ = m.transform(transform, twice, rotate(0.0));
            let _ = m.transition(control, twice, Scalar(0.0));
            let value = m.transition(scalar, twice, Scalar(90.0));
            let pose = m.transform(transform, twice, rotate(90.0));
            let expected = m.transition(control, twice, Scalar(90.0));

            let _ = clock.run(3);
            assert!(expected.get().0 > 0.0);
            while expected.is_animating() {
                let _ = m.transition(scalar, twice, Scalar(90.0));
                let _ = m.transform(transform, twice, rotate(90.0));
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
            let _ = m.transform(transform, LINEAR, rotate(0.0));
            let value = m.transition(scalar, LINEAR, Scalar(90.0));
            let pose = m.transform(transform, LINEAR, rotate(90.0));
            let _ = clock.run(3);
            let start = value.get();
            let start_pose = pose.get().resolve(BOX);
            assert!(start.0 > 0.0 && start.0 < 90.0);

            // The new cycle returns to the progress where the curve changed.
            let twice = LINEAR.repeat(crate::Repeat::times(2).alternate());
            let _ = m.transition(scalar, twice, Scalar(90.0));
            let _ = m.transform(transform, twice, rotate(90.0));
            assert_eq!(value.target(), start);
            assert_eq!(pose.target().resolve(BOX), start_pose);
            let _ = clock.run(2);
            let start = value.get();
            let start_pose = pose.get().resolve(BOX);
            let slower = Curve::ease(Easing::Linear, Duration::from_millis(200))
                .repeat(crate::Repeat::times(2).alternate());
            let _ = m.transition(scalar, slower, Scalar(90.0));
            let _ = m.transform(transform, slower, rotate(90.0));
            assert_eq!(value.target(), start);
            assert_eq!(pose.target().resolve(BOX), start_pose);
            let _ = clock.run_until_settled();
            assert_eq!(value.get(), start);
            assert_eq!(pose.get().resolve(BOX), start_pose);

            let _ = m.transition(scalar, LINEAR, Scalar(90.0));
            let _ = m.transform(transform, LINEAR, rotate(90.0));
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

        impl Interpolate for Scalar {
            fn interpolate(&self, to: &Self, t: f32) -> Self {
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
}
