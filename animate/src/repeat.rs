//! Curves that run more than once.

use std::time::Duration;

/// Which way each run of a [`Repeat`] cycle moves (CSS
/// `animation-direction`). A closed CSS keyword set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RepeatDirection {
    /// Every run moves from start to end (`normal`, the default).
    #[default]
    Normal,
    /// Every run moves from end to start (`reverse`).
    Reverse,
    /// Odd runs move start → end, even runs move end → start (`alternate`).
    Alternate,
    /// Odd runs move end → start, even runs move start → end
    /// (`alternate-reverse`).
    AlternateReverse,
}

/// How many times a curve runs, which direction each run moves, and how
/// long it pauses in between (CSS `animation-iteration-count` and
/// `animation-direction`). Attach one with
/// [`Curve::repeat`](crate::Curve::repeat).
///
/// ```
/// use std::time::Duration;
/// use iced_animate::{Curve, TimingFunction, Repeat};
///
/// // A pulse: out and back, for ever.
/// const PULSE: Curve = Curve::ease(TimingFunction::EASE_IN_OUT, Duration::from_millis(600))
///     .repeat(Repeat::forever().alternate());
/// ```
///
/// **A run** (a CSS *iteration*) goes from the start of the cycle to its end
/// (or end to start on a reversed run). For
/// [`Motion::play`](crate::Motion::play) those are `from` and `to`; for
/// [`Motion::to`](crate::Motion::to) the start is the value at the moment of
/// the retarget. A key seen for the first time is created *at* its target,
/// so `to` on a new key has nothing to cycle between and rests: start a
/// pulse that should run from the first frame with `play`.
///
/// **Counting.** [`iterations(n)`](Self::iterations) is the number of runs in
/// total, fractions included, as CSS counts: `iterations(2.5)` runs twice and
/// stops half-way through a third run; `iterations(0.0)` does not run at all.
/// [`times(n)`](Self::times) is the whole-number form; anime.js's `loop: n`
/// is `times(n + 1)`.
///
/// **Direction.** [`RepeatDirection::Normal`] runs every cycle forward;
/// [`RepeatDirection::Reverse`] runs every cycle backwards;
/// [`RepeatDirection::Alternate`] runs odd cycles forward and even cycles
/// backwards (as CSS `alternate`, in reversed time: an ease-out going out is
/// an ease-in coming back, and CSS `steps()` uses the `before` flag);
/// [`RepeatDirection::AlternateReverse`] starts backwards on run 1 and
/// alternates from there.
///
/// **Eases only.** A run of an ease has a length, so the position in a
/// repeat is a pure function of time, and a thousand runs end on time. A
/// spring has no length (it ends when it settles): a repeat on a spring
/// curve is ignored, with a warning, and the spring runs once.
///
/// **Gap** ([`gap`](Self::gap)) is an extension of CSS: a hold at the end of
/// each run before the next one starts.
///
/// **Cost.** A track repeating [`forever`](Self::forever) asks for a frame
/// on every frame while it lives, and one read during `layout` relayouts on
/// every frame (the engine logs a warning once). Unlike a settled track, an
/// unreferenced running endless track has no multi-build grace period: it is
/// collected as soon as the build that touched it closes
/// ([`Motion::end_build`](crate::Motion::end_build)) with no
/// [`Anim`](crate::Anim) handle referencing it, so removing its widget stops
/// redraws on the very next frame.
///
/// `enter` and `retire` ignore a repeat, with a warning: an entrance and an
/// exit must end.
#[derive(Debug, Clone, Copy)]
pub struct Repeat {
    /// Total runs, fractions included; `INFINITY` for ever. Never negative
    /// or `NaN`.
    iterations: f32,
    direction: RepeatDirection,
    gap: Duration,
}

impl PartialEq for Repeat {
    fn eq(&self, other: &Self) -> bool {
        self.iterations.to_bits() == other.iterations.to_bits()
            && self.direction == other.direction
            && self.gap == other.gap
    }
}

impl Eq for Repeat {}

impl std::hash::Hash for Repeat {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.iterations.to_bits().hash(state);
        self.direction.hash(state);
        self.gap.hash(state);
    }
}

impl Repeat {
    /// One run: no repeat.
    pub const ONCE: Self = Self {
        iterations: 1.0,
        direction: RepeatDirection::Normal,
        gap: Duration::ZERO,
    };

    /// `runs` runs in total (`times(1)` is [`ONCE`](Self::ONCE)). `0` is
    /// treated as `1`; [`iterations(0.0)`](Self::iterations) is CSS's zero
    /// iterations.
    #[must_use]
    pub const fn times(runs: u32) -> Self {
        Self {
            iterations: if runs == 0 { 1.0 } else { runs as f32 },
            ..Self::ONCE
        }
    }

    /// `count` runs in total, fractions included (CSS
    /// `animation-iteration-count`). `f32::INFINITY` runs for ever. A
    /// negative or `NaN` count is invalid in CSS and is treated as `1`.
    #[must_use]
    pub const fn iterations(count: f32) -> Self {
        Self {
            iterations: if count >= 0.0 { count } else { 1.0 },
            ..Self::ONCE
        }
    }

    /// Runs for ever.
    #[must_use]
    pub const fn forever() -> Self {
        Self {
            iterations: f32::INFINITY,
            ..Self::ONCE
        }
    }

    /// Sets the direction runs play in.
    #[must_use]
    pub const fn with_direction(mut self, direction: RepeatDirection) -> Self {
        self.direction = direction;
        self
    }

    /// Runs every run backwards ([`RepeatDirection::Reverse`]).
    #[must_use]
    pub const fn reverse(mut self) -> Self {
        self.direction = RepeatDirection::Reverse;
        self
    }

    /// Runs odd runs forward and even runs backwards
    /// ([`RepeatDirection::Alternate`]).
    #[must_use]
    pub const fn alternate(mut self) -> Self {
        self.direction = RepeatDirection::Alternate;
        self
    }

    /// Runs odd runs backwards and even runs forward
    /// ([`RepeatDirection::AlternateReverse`]).
    #[must_use]
    pub const fn alternate_reverse(mut self) -> Self {
        self.direction = RepeatDirection::AlternateReverse;
        self
    }

    /// Holds the end of each run for `pause` before the next one starts (an
    /// extension of CSS).
    #[must_use]
    pub const fn gap(mut self, pause: Duration) -> Self {
        self.gap = pause;
        self
    }

    /// The number of runs, fractions included; `f32::INFINITY` for ever.
    #[must_use]
    pub const fn count(self) -> f32 {
        self.iterations
    }

    /// `true` when it never stops.
    #[must_use]
    pub const fn is_forever(self) -> bool {
        self.iterations == f32::INFINITY
    }

    /// The direction runs play in.
    #[must_use]
    pub const fn direction(self) -> RepeatDirection {
        self.direction
    }

    /// `true` when consecutive runs alternate direction
    /// ([`RepeatDirection::Alternate`] or
    /// [`RepeatDirection::AlternateReverse`]).
    #[must_use]
    pub const fn is_alternate(self) -> bool {
        matches!(
            self.direction,
            RepeatDirection::Alternate | RepeatDirection::AlternateReverse
        )
    }

    /// The pause between runs.
    #[must_use]
    pub const fn pause(self) -> Duration {
        self.gap
    }

    /// One plain forward run.
    pub(crate) const fn is_once(self) -> bool {
        self.iterations == 1.0 && matches!(self.direction, RepeatDirection::Normal)
    }

    /// Whether run `iteration`, counted from 0, moves backwards.
    pub(crate) const fn is_reversed(self, iteration: u64) -> bool {
        match self.direction {
            RepeatDirection::Normal => false,
            RepeatDirection::Reverse => true,
            RepeatDirection::Alternate => !iteration.is_multiple_of(2),
            RepeatDirection::AlternateReverse => iteration.is_multiple_of(2),
        }
    }

    /// The run, counted from 0, and the progress through it, at which the
    /// whole repeat ends (CSS's after phase). For ever has no end: the end
    /// of its first run stands in.
    pub(crate) fn end(self) -> (u64, f64) {
        let count = f64::from(self.iterations);
        if count <= 0.0 {
            (0, 0.0)
        } else if count.is_infinite() {
            (0, 1.0)
        } else if count.fract() == 0.0 {
            (count as u64 - 1, 1.0)
        } else {
            (count.floor() as u64, count.fract())
        }
    }

    /// Whether the repeat, played to its end, rests where its first run
    /// began: an even number of alternating runs, say. Never for ever.
    #[cfg(test)]
    pub(crate) fn ends_at_start(self) -> bool {
        if self.is_forever() {
            return false;
        }
        let (iteration, progress) = self.end();
        if self.is_reversed(iteration) {
            progress == 1.0
        } else {
            progress == 0.0
        }
    }
}

impl Default for Repeat {
    fn default() -> Self {
        Self::ONCE
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{Repeat, RepeatDirection};
    use crate::engine::GC_IDLE_BUILDS;
    use crate::testing::{FRAME, FrameClock};
    use crate::{Curve, Motion, Presence, SpringParams, TimingFunction, key};

    const MS_100: Duration = Duration::from_millis(100);

    fn linear() -> Curve {
        Curve::ease(TimingFunction::Linear, MS_100)
    }

    /// Exact: the frame clock is a whole number of microseconds per frame
    /// and the position is a pure function of time, so only `f32` rounding
    /// of the published value separates it from the reference.
    const EXACT: f32 = 1e-4;

    #[test]
    fn a_thousand_eased_runs_end_on_time_and_stay_in_phase() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let value = m.play(key!(), linear().repeat(Repeat::times(1000)), 0.0_f32, 1.0);

        let _ = clock.run(3001);
        let t = 3001.0 * FRAME.as_secs_f64();
        let expected = (t / 0.1).fract() as f32;
        assert!(
            (value.get() - expected).abs() < EXACT,
            "after {t:.3} s: {} vs {expected}",
            value.get()
        );

        // 100 s at 60 Hz ends during frame 6000.
        let frames = 3001 + clock.run_until_settled();
        assert!(
            (5999..=6001).contains(&frames),
            "settled after {frames} frames"
        );
        assert_eq!(value.get(), 1.0);
    }

    #[test]
    fn many_very_short_runs_stay_in_phase_and_end_on_time() {
        // One 16.7 ms frame spans a hundred-odd 100 µs runs: the position
        // is a function of time, so none of them costs anything.
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_micros(100));
        let value = m.play(key!(), curve.repeat(Repeat::times(1000)), 0.0_f32, 1.0);

        let _ = clock.run(1);
        let expected = (FRAME.as_secs_f64() / 1e-4).fract() as f32;
        assert!(
            (value.get() - expected).abs() < 1e-3,
            "{} vs {expected}",
            value.get()
        );

        // 0.1 s in all: over within seven frames.
        assert!(clock.run_until_settled() <= 6);
        assert_eq!(value.get(), 1.0);
    }

    #[test]
    fn an_alternate_run_comes_back_in_reversed_time() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let curve =
            Curve::ease(TimingFunction::EASE_OUT, MS_100).repeat(Repeat::times(2).alternate());
        let value = m.play(key!(), curve, 0.0_f32, 1.0);

        let _ = clock.run(9);
        let t = 9.0 * FRAME.as_secs_f32();
        let expected = TimingFunction::EASE_OUT.value(1.0 - (t - 0.1) / 0.1, false);
        assert!(
            (value.get() - expected).abs() < EXACT,
            "{} vs {expected}",
            value.get()
        );
    }

    #[test]
    fn a_finite_repeat_rests_where_its_last_run_ends_and_says_so_up_front() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let even = m.play(
            key!(),
            linear().repeat(Repeat::times(2).alternate()),
            0.0_f32,
            10.0,
        );
        let odd = m.play(
            key!(),
            linear().repeat(Repeat::times(3).alternate()),
            0.0_f32,
            10.0,
        );
        let plain = m.play(key!(), linear().repeat(Repeat::times(2)), 0.0_f32, 10.0);

        assert_eq!(even.target(), 0.0);
        assert_eq!(odd.target(), 10.0);
        assert_eq!(plain.target(), 10.0);

        let _ = clock.run_until_settled();
        assert_eq!((even.get(), odd.get(), plain.get()), (0.0, 10.0, 10.0));
    }

    /// CSS `animation-iteration-count: 2.5` stops half-way
    /// through its third run, and says so up front.
    #[test]
    fn a_fractional_count_stops_part_way_through_its_last_run() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let half = m.play(
            key!(),
            linear().repeat(Repeat::iterations(2.5)),
            0.0_f32,
            10.0,
        );
        let back = m.play(
            key!(),
            linear().repeat(Repeat::iterations(1.25).alternate()),
            0.0_f32,
            10.0,
        );
        let none = m.play(
            key!(),
            linear().repeat(Repeat::iterations(0.0)),
            0.0_f32,
            10.0,
        );
        // Exact: a fraction of 10 that `f32` holds exactly.
        assert_eq!(half.target(), 5.0);
        assert_eq!(back.target(), 7.5);
        assert_eq!(none.target(), 0.0);
        assert!(!none.is_animating(), "zero runs: nothing to animate");

        let frames = clock.run_until_settled();
        // 250 ms: done during frame 15.
        assert!((15..=16).contains(&frames), "{frames}");
        assert_eq!((half.get(), back.get(), none.get()), (5.0, 7.5, 0.0));
    }

    #[test]
    fn a_repeat_on_a_spring_is_ignored() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let bouncy = Curve::spring(SpringParams::new(0.3, Duration::from_millis(300)));
        let once = m.play(key!(), &bouncy, 0.0_f32, 100.0);
        let twice = m.play(
            key!(),
            bouncy.repeat(Repeat::times(2).alternate()),
            0.0_f32,
            100.0,
        );
        assert_eq!(twice.target(), 100.0, "a spring rests where it runs to");

        while once.is_animating() {
            let _ = clock.run(1);
            // Exact: the same spring, the same times.
            assert_eq!(once.get(), twice.get());
        }
        assert!(!twice.is_animating());
    }

    #[test]
    fn a_gap_holds_the_end_of_a_run_without_relayout() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let value = m.play(
            key!(),
            linear().repeat(Repeat::times(2).gap(MS_100)),
            0.0_f32,
            1.0,
        );

        let _ = clock.run(6); // 100.002 ms: the first run is over
        for frame in 7..=11 {
            let status = clock.run(1);
            assert_eq!(value.get(), 1.0, "held at frame {frame}");
            assert!(
                status.animating && !status.layout_invalid,
                "frame {frame}: {status:?}"
            );
        }
        let _ = clock.run(2); // 216.7 ms: 16.7 ms into the second run
        assert!((value.get() - 0.166_67).abs() < EXACT, "{}", value.get());
    }

    #[test]
    fn restating_a_repeat_keeps_it_going_and_a_plain_curve_stops_it() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();
        let pulse = linear().repeat(Repeat::forever().alternate());

        let _ = m.to(key, linear(), 0.0_f32);
        let value = m.to(key, &pulse, 10.0_f32);
        let _ = clock.run(8); // 133 ms: a third of the way back
        let mut last = value.get();
        for _ in 0..2 {
            let _ = m.to(key, &pulse, 10.0_f32);
            let _ = clock.run(1);
            assert!(
                value.get() < last,
                "still coming back: {} after {last}",
                value.get()
            );
            last = value.get();
        }

        let _ = m.to(key, linear(), 10.0_f32);
        let _ = clock.run_until_settled();
        assert_eq!(value.get(), 10.0);
        assert!(!value.is_animating());
    }

    #[test]
    fn a_cycle_between_a_value_and_itself_settles_at_once() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let forever = linear().repeat(Repeat::forever().alternate());

        let fresh = m.to(key!(), &forever, 5.0_f32);
        assert!(!fresh.is_animating(), "a new key rests at its target");
        assert!(!clock.run(2).animating);

        let still = m.play(key!(), &forever, 3.0_f32, 3.0);
        assert!(!still.is_animating(), "nothing to cycle between");
        assert!(!clock.run(1).animating);
    }

    #[test]
    fn an_abandoned_endless_track_is_collected_and_a_held_one_is_not() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let forever = linear().repeat(Repeat::forever());

        let held = m.play(key!(), &forever, 0.0_f32, 1.0);
        drop(m.play(key!(), &forever, 0.0_f32, 1.0));
        let _ = clock.run(2);

        // Still inside the declaring build (before `end_build()`): the
        // unreferenced track survives for the `update()` → `view()` handoff.
        m.collect();
        assert_eq!(m.track_count(), 2);

        // Once the build closes with no handle referencing the abandoned track,
        // it is collected immediately on that single build.
        m.end_build();
        m.collect();
        assert_eq!(m.track_count(), 1);
        assert_eq!(m.active_count(), 1);

        // The held track stays alive across arbitrary rebuilds.
        for _ in 0..=GC_IDLE_BUILDS {
            m.end_build();
            m.collect();
        }
        assert_eq!(m.track_count(), 1);
        assert!(m.is_animating());

        // Touch the held track (as a widget `draw()` does), drop the last
        // handle, and close a single build: it must be collected immediately
        // and clear `is_animating()` before the next tick.
        let _ = held.get();
        drop(held);
        m.end_build();
        m.collect();
        assert_eq!(m.track_count(), 0);
        assert_eq!(m.active_count(), 0);
        assert!(!m.is_animating(), "is_animating must clear immediately");
        assert!(!clock.run(2).animating, "nothing left to ask for frames");
    }

    #[test]
    fn abandoned_endless_structured_group_is_collected_with_zero_leaked_tracks() {
        use crate::values::LengthPercentage;

        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let forever = linear().repeat(Repeat::forever().alternate());
        let k = key!();

        // Seed at 0 px (0%) and animate to 100 px (still 0%): this gives a
        // settled anchor, one settled sibling leaf (percent), and one moving
        // forever leaf (px).
        let _ = m.to(k, &forever, LengthPercentage::px(0.0));
        let handle = m.to(k, &forever, LengthPercentage::px(100.0));
        let _ = clock.run(2);
        assert!(m.is_animating());
        assert_eq!(m.segment_count(), 1);
        assert!(m.track_count() >= 3);

        // Held across many builds: stays alive and animating.
        for _ in 0..=GC_IDLE_BUILDS {
            m.end_build();
            m.collect();
        }
        assert!(m.is_animating());
        assert_eq!(m.segment_count(), 1);

        // Touch the handle (as a widget `draw()` does on the final frame before
        // removal), drop it, close a single build, and collect: the anchor,
        // settled sibling leaf, forever leaf, segment, and active entry must
        // all go immediately.
        let _ = handle.get();
        drop(handle);
        m.end_build();
        m.collect();
        assert_eq!(m.segment_count(), 0, "structured group must be dropped");
        assert_eq!(
            m.track_count(),
            0,
            "anchor and all leaves must be removed without leaks"
        );
        assert_eq!(m.active_count(), 0, "active set must be pruned");
        assert!(!m.is_animating());
        assert_eq!(m.presence(k), Presence::Gone);
        assert!(!clock.run(2).animating);
    }

    #[test]
    fn entrances_and_exits_run_once_whatever_the_curve() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let forever = linear().repeat(Repeat::forever());

        let arriving = key!();
        let _ = m.enter(arriving, &forever, 0.0_f32, 1.0);
        assert_eq!(m.presence(arriving), Presence::Entering);

        let leaving = key!();
        let _ = m.to(leaving, linear(), 0.0_f32);
        let _ = m.retire(leaving, &forever, 1.0_f32);
        assert_eq!(m.presence(leaving), Presence::Exiting);

        assert!(clock.run_until_settled() < 20);
        assert_eq!(m.presence(arriving), Presence::Present);
        assert_eq!(m.presence(leaving), Presence::Gone);
    }

    #[test]
    fn repeat_directions_follow_css_semantics() {
        assert_eq!(Repeat::ONCE.direction(), RepeatDirection::Normal);
        assert_eq!(
            Repeat::times(2).reverse().direction(),
            RepeatDirection::Reverse
        );
        assert_eq!(
            Repeat::times(2).alternate().direction(),
            RepeatDirection::Alternate
        );
        assert_eq!(
            Repeat::times(2).alternate_reverse().direction(),
            RepeatDirection::AlternateReverse
        );

        let m = Motion::new();
        let mut clock = FrameClock::new(&m);

        let rev_once = m.play(
            key!(),
            linear().repeat(Repeat::ONCE.reverse()),
            0.0_f32,
            10.0,
        );
        let alt_rev_two = m.play(
            key!(),
            linear().repeat(Repeat::times(2).alternate_reverse()),
            0.0_f32,
            10.0,
        );

        // Both start reversed on run 1, so they begin at `to` (10.0).
        assert_eq!(rev_once.get(), 10.0);
        assert_eq!(alt_rev_two.get(), 10.0);
        // `rev_once` ends at the start; `alt_rev_two` runs back, then out.
        assert_eq!(rev_once.target(), 0.0);
        assert_eq!(alt_rev_two.target(), 10.0);

        let _ = clock.run(3); // 50 ms into run 1, reversed: 5.0
        assert!((rev_once.get() - 5.0).abs() < 1e-3, "{}", rev_once.get());
        assert!((alt_rev_two.get() - 5.0).abs() < 1e-3);

        let _ = clock.run_until_settled();
        assert_eq!(rev_once.get(), 0.0);
        assert_eq!(alt_rev_two.get(), 10.0);
    }

    #[test]
    fn the_end_of_a_repeat_is_its_last_run_and_progress() {
        assert_eq!(Repeat::ONCE.end(), (0, 1.0));
        assert_eq!(Repeat::times(3).end(), (2, 1.0));
        assert_eq!(Repeat::iterations(2.5).end(), (2, 0.5));
        assert_eq!(Repeat::iterations(0.0).end(), (0, 0.0));
        assert_eq!(Repeat::iterations(f32::NAN), Repeat::ONCE);
        assert_eq!(Repeat::iterations(-1.0), Repeat::ONCE);
    }
}
