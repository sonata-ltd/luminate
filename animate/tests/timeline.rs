//! The time model a CSS host builds on: one clock, control (set, cancel,
//! pause, resume, seek), events, signed delays, fractional iterations,
//! keyframes and external progress.

use std::time::Duration;

use iced_animate::testing::{FRAME, FrameClock, declare_at};
use iced_animate::{
    Anim, Curve, Delay, EventKind, Keyframe, Keyframes, Motion, PlayState, Progress, Repeat,
    SpringParams, TimingFunction, key,
};
use iced_core::time::Instant;

/// One second of linear ease: progress is plain time, so values are exact.
const LINEAR: Curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));

const FAST: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)));

fn kinds(m: &Motion) -> Vec<EventKind> {
    m.drain_events()
        .into_iter()
        .map(|event| event.kind)
        .collect()
}

#[test]
fn a_transition_reports_run_start_and_end() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, LINEAR, 0.0_f32);
    let _ = m.drain_events();
    let _ = m.to(k, LINEAR, 100.0_f32);
    let _ = clock.run_until_settled();
    assert_eq!(
        kinds(&m),
        [EventKind::Run, EventKind::Start, EventKind::End],
        "CSS transitionrun, transitionstart, transitionend"
    );
}

#[test]
fn a_retarget_mid_flight_cancels_the_run_it_replaces() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, LINEAR, 0.0_f32);
    let _ = m.to(k, LINEAR, 100.0_f32);
    let _ = clock.run(3);
    let _ = m.drain_events();
    let _ = m.to(k, LINEAR, 0.0_f32);
    let after = kinds(&m);
    assert_eq!(after.first(), Some(&EventKind::Cancel), "{after:?}");
    assert!(after.contains(&EventKind::Run), "{after:?}");
}

#[test]
fn set_jumps_at_once_and_stops_the_motion() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, LINEAR, 0.0_f32);
    let _ = m.to(k, LINEAR, 100.0_f32);
    let _ = clock.run(3);
    let value = m.set(k, 42.0_f32);
    // Exact: a jump, no arithmetic.
    assert_eq!(value.get(), 42.0);
    assert!(!value.is_animating());
    assert!(!m.is_animating());
    // The next declaration animates from there.
    let moving = m.to(k, LINEAR, 142.0_f32);
    let _ = clock.run(1);
    assert!(
        moving.get() > 42.0 && moving.get() < 142.0,
        "{}",
        moving.get()
    );
}

#[test]
fn cancel_lands_on_the_target_and_reports_it() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, LINEAR, 0.0_f32);
    let value = m.to(k, LINEAR, 100.0_f32);
    let _ = clock.run(3);
    let _ = m.drain_events();
    assert!(m.cancel(k));
    assert_eq!(value.get(), 100.0);
    assert_eq!(m.play_state(k), Some(PlayState::Finished));
    assert_eq!(kinds(&m), [EventKind::Cancel]);
    assert!(!m.cancel(k), "nothing left to cancel");
}

#[test]
fn a_paused_animation_holds_and_resumes_where_it_was() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, LINEAR, 0.0_f32);
    let value = m.to(k, LINEAR, 100.0_f32);
    let _ = clock.run(6);
    assert_eq!(m.play_state(k), Some(PlayState::Running));

    assert!(m.pause(k));
    let held = value.get();
    assert_eq!(m.play_state(k), Some(PlayState::Paused));
    assert!(!clock.run(10).animating, "a paused key asks for no frames");
    // Exact: a paused track is not evaluated again.
    assert_eq!(value.get(), held);

    assert!(m.resume(k));
    let _ = clock.run(6);
    // Linear: six frames since the resume, as the six before the pause.
    // Tolerance: frame lengths are whole nanoseconds (1e-4 of a unit).
    assert!(
        (value.get() - 2.0 * held).abs() < 1e-3,
        "{} vs twice {held}",
        value.get()
    );
}

#[test]
fn seek_shows_the_value_at_that_time_for_eases_and_springs() {
    let m = Motion::new();
    let _clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, LINEAR, 0.0_f32);
    let value = m.to(k, LINEAR, 100.0_f32);
    assert!(m.pause(k));
    assert!(m.seek(k, Duration::from_millis(250)));
    // Exact: a quarter of a linear run, formed in f64.
    assert_eq!(value.get(), 25.0);

    let s = key!();
    let _ = m.to(s, FAST, 0.0_f32);
    let spring = m.to(s, FAST, 100.0_f32);
    assert!(m.seek(s, Duration::from_millis(150)));
    let mid = spring.get();
    assert!(mid > 10.0 && mid < 99.0, "half-way through a spring: {mid}");
    assert!(m.seek(s, Duration::from_secs(10)));
    // Tolerance: a spring at rest is within its settle threshold.
    assert!((spring.get() - 100.0).abs() < 1e-2, "{}", spring.get());
}

#[test]
fn a_negative_delay_starts_part_way_in() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = LINEAR.with_delay(Delay::before(Duration::from_millis(500)));
    let value = m.play(k, &curve, 0.0_f32, 100.0_f32);
    let _ = clock.run(1);
    // Half a second in, plus one frame. Tolerance: f32 rounding of the
    // f64 blend (1e-5 here).
    let expected = 50.0 + 100.0 * FRAME.as_secs_f32();
    assert!(
        (value.get() - expected).abs() < 1e-3,
        "{} vs {expected}",
        value.get()
    );
}

#[test]
fn fractional_iterations_stop_part_way_and_count_iterations() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
        .repeat(Repeat::iterations(2.5));
    let value = m.play(k, &curve, 0.0_f32, 100.0_f32);
    let _ = clock.run_until_settled();
    // Exact: the after phase fills at progress 0.5 of the third run.
    assert_eq!(value.get(), 50.0);
    let events = kinds(&m);
    assert_eq!(
        events
            .iter()
            .filter(|kind| **kind == EventKind::Iteration)
            .count(),
        2,
        "{events:?}"
    );
    assert_eq!(events.last(), Some(&EventKind::End));
}

#[test]
fn keyframes_play_over_the_run() {
    let m = Motion::new();
    let _clock = FrameClock::new(&m);
    let k = key!();
    let frames = Keyframes::new([
        Keyframe::new(0.0, 0.0_f32),
        Keyframe::new(0.5, 100.0),
        Keyframe::new(1.0, 0.0),
    ]);
    let value = m.animate(k, LINEAR, frames.clone());
    assert!(m.pause(k));
    assert!(m.seek(k, Duration::from_millis(250)));
    // Exact: half of the first interval.
    assert_eq!(value.get(), 50.0);
    assert!(m.seek(k, Duration::from_millis(750)));
    assert_eq!(value.get(), 50.0);
    // The same list again changes nothing.
    let again = m.animate(k, LINEAR, frames);
    assert_eq!(again.get(), 50.0);
}

#[test]
fn a_driven_value_follows_its_progress() {
    let progress = Progress::new(0.0);
    let value: Anim<f32> = Anim::driven(&progress, |t| 10.0 * t);
    assert_eq!(value.get(), 0.0);
    progress.set(0.5);
    // Exact: 10 · 0.5.
    assert_eq!(value.get(), 5.0);
    progress.set(f32::NAN);
    assert_eq!(value.get(), 0.0, "a progress that is not a number is 0");
}

/// AC-2/AC-12: animation time is real time at any frame rate. Both engines
/// are declared at the same instant (no frame is lost to a restart), and
/// half a second of 10 Hz frames shows what half a second of 60 Hz ones
/// does.
#[test]
fn animation_time_is_real_time_at_any_frame_rate() {
    let start = Instant::now();
    let run = |frame: Duration, frames: u32| {
        let m = Motion::new();
        declare_at(&m, Some(start));
        let k = key!();
        let _ = m.to(k, LINEAR, 0.0_f32);
        let value = m.to(k, LINEAR, 100.0_f32);
        for i in 1..=frames {
            let _ = m.tick(start + frame * i);
        }
        value.get()
    };
    let slow = run(Duration::from_millis(100), 5);
    let fast = run(Duration::from_nanos(16_666_667), 30);
    // Exact at 10 Hz: 0.5 s of a linear second.
    assert_eq!(slow, 50.0);
    // Tolerance: 30 frames of 16 666 667 ns are 10 ns past 0.5 s (1e-6).
    assert!((fast - slow).abs() < 1e-4, "{fast} vs {slow}");
}
