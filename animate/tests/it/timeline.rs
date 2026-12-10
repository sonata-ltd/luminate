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

#[test]
fn cross_track_events_are_ordered_chronologically_with_exact_elapsed_times() {
    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    let k_slow = key!();
    let k_fast = key!();
    let slow = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
    let fast = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));

    // Create `k_slow` first (lower creation order), then `k_fast`.
    let _ = m.play(k_slow, &slow, 0.0_f32, 100.0);
    let _ = m.play(k_fast, &fast, 0.0_f32, 100.0);
    let _ = m.drain_events(); // discard initial Run events

    // One large tick spanning both completions (250 ms).
    let _ = m.tick(start + Duration::from_millis(250));
    let events = m.drain_events();

    let summary: Vec<_> = events
        .iter()
        .map(|e| (e.key, e.kind, e.elapsed.as_millis()))
        .collect();
    assert_eq!(
        summary,
        vec![
            (k_slow, EventKind::Start, 0),
            (k_fast, EventKind::Start, 0),
            (k_fast, EventKind::End, 100),
            (k_slow, EventKind::End, 200),
        ],
        "earlier-finishing track must emit End first; simultaneous Start ties break by creation order"
    );

    // Single repeating track crossing Start, Iteration 1, Iteration 2, and End
    // in one tick reports exact CSS elapsedTime for every event.
    let k_rep = key!();
    let rep = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
        .repeat(Repeat::iterations(2.5));
    declare_at(&m, Some(start + Duration::from_millis(250)));
    let _ = m.play(k_rep, &rep, 0.0_f32, 100.0);
    let _ = m.drain_events();

    let _ = m.tick(start + Duration::from_millis(600));
    let rep_events: Vec<_> = m
        .drain_events()
        .into_iter()
        .map(|e| (e.kind, e.elapsed.as_millis()))
        .collect();
    assert_eq!(
        rep_events,
        vec![
            (EventKind::Start, 0),
            (EventKind::Iteration, 100),
            (EventKind::Iteration, 200),
            (EventKind::End, 250),
        ]
    );
}

#[test]
fn cancel_and_retarget_report_active_elapsed_time() {
    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    let k = key!();
    let _ = m.to(k, LINEAR, 0.0_f32);
    let _ = m.to(k, LINEAR, 100.0_f32);
    let _ = m.tick(start + Duration::from_millis(300));
    let _ = m.drain_events();

    // Explicit cancel at 300 ms reports active elapsed = 300 ms.
    assert!(m.cancel(k));
    let cancelled = m.drain_events();
    assert_eq!(cancelled.len(), 1);
    assert_eq!(cancelled[0].kind, EventKind::Cancel);
    assert_eq!(cancelled[0].elapsed, Duration::from_millis(300));

    // Mid-flight retarget at 250 ms reports Cancel with active elapsed = 250 ms.
    let k2 = key!();
    declare_at(&m, Some(start + Duration::from_millis(300)));
    let _ = m.to(k2, LINEAR, 0.0_f32);
    let _ = m.to(k2, LINEAR, 100.0_f32);
    let _ = m.tick(start + Duration::from_millis(550));
    let _ = m.drain_events();
    let _ = m.to(k2, LINEAR, 50.0_f32);
    let retargeted = m.drain_events();
    assert_eq!(retargeted[0].kind, EventKind::Cancel);
    assert_eq!(retargeted[0].elapsed, Duration::from_millis(250));

    // Cancelling during a positive delay reports elapsed = 0.
    let k3 = key!();
    let delayed = LINEAR.delayed(Duration::from_millis(500));
    let _ = m.play(k3, &delayed, 0.0_f32, 100.0);
    let _ = m.tick(start + Duration::from_millis(700)); // 150 ms into 500 ms delay
    let _ = m.drain_events();
    assert!(m.cancel(k3));
    let during_delay = m.drain_events();
    assert_eq!(during_delay[0].kind, EventKind::Cancel);
    assert_eq!(during_delay[0].elapsed, Duration::ZERO);
}

#[test]
fn negative_delay_suppresses_spurious_iterations_and_reports_start_elapsed() {
    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    // 1 s x 3 with -1.5 s delay starts midway through iteration 1 (active = 1.5 s).
    let k = key!();
    let curve = LINEAR
        .repeat(Repeat::times(3))
        .with_delay(Delay::before(Duration::from_millis(1500)));
    let val = m.play(k, &curve, 0.0_f32, 100.0);
    assert_eq!(val.get(), 50.0);
    let _ = m.drain_events();

    // First tick at +100 ms (active = 1.6 s): Start with elapsed 1500 ms, NO spurious Iteration!
    let _ = m.tick(start + Duration::from_millis(100));
    let first: Vec<_> = m
        .drain_events()
        .into_iter()
        .map(|e| (e.kind, e.elapsed.as_millis()))
        .collect();
    assert_eq!(first, vec![(EventKind::Start, 1500)]);

    // Tick past active = 2.0 s (+600 ms -> active = 2.1 s): one Iteration at 2000 ms.
    let _ = m.tick(start + Duration::from_millis(600));
    let second: Vec<_> = m
        .drain_events()
        .into_iter()
        .map(|e| (e.kind, e.elapsed.as_millis()))
        .collect();
    assert_eq!(second, vec![(EventKind::Iteration, 2000)]);

    // Tick past active = 3.0 s (+1600 ms): End at 3000 ms.
    let _ = m.tick(start + Duration::from_millis(1600));
    let third: Vec<_> = m
        .drain_events()
        .into_iter()
        .map(|e| (e.kind, e.elapsed.as_millis()))
        .collect();
    assert_eq!(third, vec![(EventKind::End, 3000)]);
}

#[test]
fn pause_between_frames_freezes_at_exact_pause_instant_without_jump() {
    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    let k = key!();
    let value = m.play(k, LINEAR, 0.0_f32, 100.0);
    let _ = m.tick(start + Duration::from_millis(100));
    assert_eq!(value.get(), 10.0);

    // Pause 50 ms after the last frame (at 150 ms total): freezes at 15.0 immediately.
    declare_at(&m, Some(start + Duration::from_millis(150)));
    assert!(m.pause(k));
    assert!((value.get() - 15.0).abs() < 1e-4, "{}", value.get());

    // Advance clock while paused: stays frozen at 15.0.
    let _ = m.tick(start + Duration::from_millis(500));
    assert!((value.get() - 15.0).abs() < 1e-4, "{}", value.get());

    // Resume at 500 ms and tick 100 ms later: reaches 25.0 (no 50 ms jump!).
    declare_at(&m, Some(start + Duration::from_millis(500)));
    assert!(m.resume(k));
    let _ = m.tick(start + Duration::from_millis(600));
    assert!((value.get() - 25.0).abs() < 1e-4, "{}", value.get());
}

#[test]
fn eased_track_and_animate_respect_piecewise_end_and_before_flag() {
    use iced_animate::Fill;

    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    // Piecewise linear ending at y(1) = 0.5 with Fill::Forwards must rest at 50.0.
    let half_end = TimingFunction::linear([(Some(0.0), 0.0), (Some(1.0), 0.5)])
        .expect("valid piecewise linear");
    let curve = Curve::ease(half_end, Duration::from_millis(100)).fill(Fill::Forwards);
    let k = key!();
    let value = m.play(k, &curve, 0.0_f32, 100.0);
    let _ = m.tick(start + Duration::from_millis(200));
    assert!(!value.is_animating());
    assert_eq!(value.get(), 50.0);

    // `Motion::animate` forwards `before` flag during backwards fill of a
    // step-end keyframe (duplicate 0.0 keyframes return the first keyframe when
    // `before == true`).
    let k2 = key!();
    let delayed = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
        .delayed(Duration::from_millis(100))
        .fill(Fill::Backwards);
    let dup = Keyframes::new([
        Keyframe::new(0.0, 10.0_f32),
        Keyframe::new(0.0, 20.0),
        Keyframe::new(1.0, 100.0),
    ]);
    let anim = m.animate(k2, &delayed, dup);
    assert_eq!(
        anim.get(),
        10.0,
        "during backwards fill, before == true picks the first duplicate 0.0 keyframe"
    );
}

#[test]
fn motion_animate_with_updates_base_in_place_and_accumulates_iterations() {
    use iced_animate::{
        AnimationOptions, CompositeOperation, Fill, InterpolateContext, IterationCompositeOperation,
    };

    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    let k = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
        .repeat(Repeat::times(3))
        .fill(Fill::Both);
    let frames = Keyframes::between(0.0_f32, 10.0);
    let opts = AnimationOptions::new()
        .with_composite(CompositeOperation::Add)
        .with_iteration_composite(IterationCompositeOperation::Accumulate);

    let handle = m.animate_with(k, &curve, frames.clone(), 5.0_f32, opts);
    assert_eq!(handle.get(), 5.0);
    // Resting target: iteration 2, progress 1.0 -> 5 + (10 + 2*10) = 35.
    assert_eq!(handle.target(), 35.0);

    // Advance 50 ms (iter 0, progress 0.5): 5 + 5 = 10.
    let _ = m.tick(start + Duration::from_millis(50));
    assert!((handle.get() - 10.0).abs() < 1e-4, "{}", handle.get());

    // Update `base` (5 -> 100) and `context` in-place WITHOUT restarting!
    let updated_opts = opts
        .with_context(InterpolateContext::DEFAULT.with_reference(iced_core::Size::new(50.0, 50.0)));
    let handle2 = m.animate_with(k, &curve, frames.clone(), 100.0_f32, updated_opts);
    // Progress is still 0.5 -> 100 + 5 = 105 (did NOT restart to 100!).
    assert!((handle2.get() - 105.0).abs() < 1e-4, "{}", handle2.get());

    // Advance to 150 ms (iter 1, progress 0.5): 100 + 15 = 115.
    let _ = m.tick(start + Duration::from_millis(150));
    assert!((handle2.get() - 115.0).abs() < 1e-4, "{}", handle2.get());

    // Advance to 350 ms (settled, iter 2, progress 1.0): 100 + 30 = 130.
    let _ = m.tick(start + Duration::from_millis(350));
    assert!(!handle2.is_animating());
    assert!((handle2.get() - 130.0).abs() < 1e-4, "{}", handle2.get());
}

#[test]
fn anim_compose_stacks_clock_scroll_view_and_anim_layers_with_metadata_propagation() {
    use iced_animate::timeline::{
        ScrollAxis, ScrollMetrics, ScrollTimeline, TimelineOptions, ViewMetrics, ViewTimeline,
    };
    use iced_animate::{AnimLayer, AnimationOptions, CompositeOperation, Fill, Tier};

    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    let k_clock = key!();
    let clock_curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
        .delayed(Duration::from_millis(50))
        .fill(Fill::None);
    let clock_frames = Keyframes::between(0.0_f32, 20.0);

    let scroll = ScrollTimeline::new(ScrollAxis::Block);
    let view = ViewTimeline::new(ScrollAxis::Block);
    let extra = Progress::new(0.0);

    let clock_layer = AnimLayer::clock(
        &m,
        k_clock,
        &clock_curve,
        clock_frames,
        AnimationOptions::new().with_composite(CompositeOperation::Add),
    );
    let scroll_layer = AnimLayer::timeline(
        &scroll,
        Keyframes::between(0.0_f32, 40.0),
        TimelineOptions::new()
            .with_fill(Fill::None)
            .with_composite(CompositeOperation::Add),
    );
    let view_layer = AnimLayer::timeline(
        &view,
        Keyframes::between(0.0_f32, 100.0),
        TimelineOptions::new()
            .with_fill(Fill::Both)
            .with_composite(CompositeOperation::Accumulate),
    );
    let anim_layer = AnimLayer::anim(Anim::driven(&extra, |p| p * 10.0), CompositeOperation::Add);

    let composed = Anim::compose(
        10.0_f32,
        [clock_layer, scroll_layer, view_layer, anim_layer],
    );
    assert!(composed.is_live());
    assert!(composed.is_animating(), "clock layer is running");

    // Mark tier propagates to clock track, scroll timeline, view timeline, and progress.
    composed.mark_tier(Tier::Layout);
    assert_eq!(composed.tier(), Some(Tier::Layout));
    assert_eq!(scroll.tier(), Some(Tier::Layout));
    assert_eq!(view.tier(), Some(Tier::Layout));
    assert_eq!(extra.tier(), Some(Tier::Layout));

    let v0 = composed.driven_version();
    assert!(v0.is_some());

    // Initially: clock is in delay (Fill::None -> skipped), scroll & view inactive (skipped),
    // extra = 0 -> base 10.0.
    assert_eq!(composed.get(), 10.0);

    // Activate scroll at 50% (scroll 50 of 100 range: content 200, viewport 100) -> +20.
    scroll.update(ScrollMetrics::vertical(50.0, 200.0, 100.0));
    let v1 = composed.driven_version();
    assert_ne!(v1, v0);
    assert!((composed.get() - 30.0).abs() < 1e-4, "{}", composed.get());

    // Activate view timeline at 25% of cover range:
    // viewport = 100, subject y = 200 height = 100 -> cover spans scroll 100..300 (len 200),
    // so scroll = 150 gives 50 / 200 = 25% -> +25.
    view.update(ViewMetrics::new(
        ScrollMetrics::vertical(150.0, 600.0, 100.0),
        iced_core::Rectangle::new(
            iced_core::Point::new(0.0, 200.0),
            iced_core::Size::new(100.0, 100.0),
        ),
    ));
    let v2 = composed.driven_version();
    assert_ne!(v2, v1);
    assert!((composed.get() - 55.0).abs() < 1e-4, "{}", composed.get());

    // Advance clock to 100 ms (50 ms into active = 50% -> +10).
    let _ = m.tick(start + Duration::from_millis(100));
    assert!((composed.get() - 65.0).abs() < 1e-4, "{}", composed.get());

    // Update driven progress -> +5.
    extra.set(0.5);
    assert!((composed.get() - 70.0).abs() < 1e-4, "{}", composed.get());

    // Cancelling the clock layer causes it to be skipped cleanly (-10 -> 60).
    assert!(m.cancel(k_clock));
    assert!(!composed.is_animating());
    assert!((composed.get() - 60.0).abs() < 1e-4, "{}", composed.get());

    // Clock-only stack has `driven_version() == None`.
    let k_only = key!();
    let clock_only = Anim::compose(
        0.0_f32,
        [AnimLayer::clock(
            &m,
            k_only,
            LINEAR,
            Keyframes::between(0.0_f32, 1.0),
            AnimationOptions::new(),
        )],
    );
    assert_eq!(clock_only.driven_version(), None);
}

#[test]
fn transform_pose_animate_compose_and_timeline_defer_percentage_resolution() {
    use iced_animate::timeline::{ScrollAxis, ScrollMetrics, ScrollTimeline, TimelineOptions};
    use iced_animate::transform::{Offset, TransformList, TransformPose};
    use iced_animate::{AnimLayer, AnimationOptions, CompositeOperation, Fill, Tier};
    use iced_core::{Degrees, Size};

    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    // 1. `TransformPose::animate` with partial keyframes + Accumulate resolves % lazily.
    let k1 = key!();
    let base = TransformList::new().translate_x(Offset::with_fraction(0.5));
    let partial_rot = Keyframes::partial([Keyframe::new(
        1.0,
        TransformList::new().rotate(Degrees(90.0)),
    )])
    .unwrap();
    let pose_anim = TransformPose::animate(
        &m,
        k1,
        LINEAR,
        partial_rot,
        base.clone(),
        AnimationOptions::new().with_composite(CompositeOperation::Replace),
    );
    let _ = m.tick(start + Duration::from_millis(500));
    let pose = pose_anim.get();
    let small = Size::new(100.0, 50.0);
    let large = Size::new(400.0, 50.0);
    let m_small = pose.resolve(small).to_affine(small).unwrap();
    let m_large = pose.resolve(large).to_affine(large).unwrap();
    // At t = 0.5 between translateX(50%) and rotate(90deg), translation x is
    // 25 px on a 100 px box and 100 px on a 400 px box.
    assert!((m_small.translation().x - 25.0).abs() < 1e-3, "{m_small:?}");
    assert!(
        (m_large.translation().x - 100.0).abs() < 1e-3,
        "{m_large:?}"
    );

    // 2. `TransformPose::compose` stacks base + additive clock + additive scroll
    // and resolves percentages against the widget reference box.
    let k2 = key!();
    let scroll = ScrollTimeline::new(ScrollAxis::Block);
    scroll.update(ScrollMetrics::vertical(50.0, 200.0, 100.0)); // 50%

    let clock_layer = AnimLayer::clock(
        &m,
        k2,
        LINEAR,
        Keyframes::between(
            TransformList::new().rotate(Degrees(0.0)),
            TransformList::new().rotate(Degrees(90.0)),
        ),
        AnimationOptions::new().with_composite(CompositeOperation::Add),
    );
    let scroll_layer = AnimLayer::timeline(
        &scroll,
        Keyframes::between(
            TransformList::new().translate_x(0.0),
            TransformList::new().translate_x(Offset::with_fraction(0.5)),
        ),
        TimelineOptions::new()
            .with_fill(Fill::Both)
            .with_composite(CompositeOperation::Add),
    );
    let stacked = TransformPose::compose(
        TransformList::new().translate_x(Offset::with_fraction(0.1)),
        [clock_layer, scroll_layer],
    );
    stacked.mark_tier(Tier::Composite);
    assert_eq!(stacked.tier(), Some(Tier::Composite));
    assert!(stacked.is_animating());
    assert!(stacked.driven_version().is_some());

    let _ = m.tick(start + Duration::from_millis(1000));
    let resolved_small = stacked.get().resolve(small);
    // Base translateX(10%) + clock rotate(45deg at 500ms) + scroll translateX(25%).
    assert_eq!(resolved_small.len(), 3);
    // Cancel clock layer -> only base + scroll remain!
    assert!(m.cancel(k2));
    let after_cancel = stacked.get().resolve(large);
    assert_eq!(after_cancel.len(), 2);
    assert!(
        (after_cancel.to_affine(large).unwrap().translation().x - 140.0).abs() < 1e-3,
        "10% + 25% of 400px = 140px"
    );

    // 3. `TransformPose::from_timeline_with` supports CompositeOperation::Add.
    let tl_pose = TransformPose::from_timeline_with(
        &scroll,
        Keyframes::between(
            TransformList::new().translate_x(0.0),
            TransformList::new().translate_x(Offset::with_fraction(0.5)),
        ),
        TransformList::new().translate_x(10.0),
        TimelineOptions::new()
            .with_fill(Fill::Both)
            .with_composite(CompositeOperation::Add),
    );
    let tx = tl_pose
        .get()
        .resolve(large)
        .to_affine(large)
        .unwrap()
        .translation()
        .x;
    assert!(
        (tx - 110.0).abs() < 1e-3,
        "10px + 25% of 400px = 110px, got {tx}"
    );
}

#[test]
fn r3_structured_end_event_uses_settling_leaf_timestamp_and_elapsed() {
    use iced_animate::transform::TransformOrigin;
    use iced_animate::values::LengthPercentage;

    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    // Create a structured `TransformOrigin` with a Spring curve at t = 0 so its
    // anchor track is created with `begin = 0.0` and `Spring`.
    let k_struct = key!();
    let origin0 = TransformOrigin::new(LengthPercentage::px(0.0), LengthPercentage::px(0.0));
    let _ = m.to(k_struct, FAST, origin0);

    // Advance engine uptime to 5.0 s using a dummy track.
    let k_dummy = key!();
    let long = Curve::ease(TimingFunction::Linear, Duration::from_secs(10));
    let _ = m.play(k_dummy, &long, 0.0_f32, 1.0);
    let t5 = start + Duration::from_secs(5);
    let _ = m.tick(t5);
    let _ = m.drain_events();

    // At 5.0 s, animate `k_struct` with a 100 ms ease and `k_plain` with a 110 ms ease.
    declare_at(&m, Some(t5));
    let ease_100 = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let ease_110 = Curve::ease(TimingFunction::Linear, Duration::from_millis(110));
    let origin1 = TransformOrigin::new(LengthPercentage::px(50.0), LengthPercentage::px(0.0));
    let _ = m.to(k_struct, &ease_100, origin1);
    let k_plain = key!();
    let _ = m.play(k_plain, &ease_110, 0.0_f32, 100.0);
    let _ = m.drain_events();

    // Tick at 5120 ms: `k_struct` finishes at 5100 ms (elapsed = 100 ms),
    // BEFORE `k_plain` which finishes at 5110 ms (elapsed = 110 ms).
    let _ = m.tick(t5 + Duration::from_millis(120));
    let ends: Vec<_> = m
        .drain_events()
        .into_iter()
        .filter(|e| e.kind == EventKind::End)
        .map(|e| (e.key, e.elapsed.as_millis()))
        .collect();
    assert_eq!(
        ends,
        vec![(k_struct, 100), (k_plain, 110)],
        "structured End must use settling leaf timestamp and elapsed, not anchor uptime"
    );
}

#[test]
fn r4_pause_after_duration_publishes_end_value_and_invalidates_layout() {
    use iced_animate::Tier;

    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    let k = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let h = m.play(k, &curve, 0.0_f32, 100.0);
    h.mark_tier(Tier::Layout);

    let _ = m.tick(start + Duration::from_millis(50));
    assert_eq!(h.get(), 50.0);
    let _ = m.drain_events();

    // Pause after duration already elapsed (at 200 ms, before next tick).
    declare_at(&m, Some(start + Duration::from_millis(200)));
    let paused = m.pause(k);
    assert_eq!(
        h.get(),
        100.0,
        "pause past animation end must publish end value immediately"
    );
    assert!(
        !paused,
        "already-finished track should settle rather than pause"
    );
    assert_eq!(m.play_state(k), Some(PlayState::Finished));

    // Next tick must report layout_invalid for the Tier::Layout track.
    let status = m.tick(start + Duration::from_millis(216));
    assert!(
        status.layout_invalid,
        "pause publishing end value must wake track and invalidate layout"
    );
    let events: Vec<_> = m
        .drain_events()
        .into_iter()
        .map(|e| (e.kind, e.elapsed.as_millis()))
        .collect();
    assert_eq!(events, vec![(EventKind::End, 100)]);

    // Later resume must NOT emit a past-timestamp End event.
    declare_at(&m, Some(start + Duration::from_millis(500)));
    assert!(!m.resume(k));
    let _ = m.tick(start + Duration::from_millis(516));
    assert_eq!(kinds(&m), []);
}

#[test]
fn r5_iteration_and_before_flag_changes_invalidate_layout_on_tick_seek_and_pause() {
    use iced_animate::{AnimationOptions, Fill, IterationCompositeOperation, Tier};

    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    // 1. `tick`: STEP_END repeating with IterationCompositeOperation::Accumulate stays at
    // progress 0.0 across the iteration boundary, but iteration changes 0 -> 1.
    let k_iter = key!();
    let step_curve = Curve::ease(TimingFunction::STEP_END, Duration::from_millis(100))
        .repeat(Repeat::times(3))
        .fill(Fill::Both);
    let opts =
        AnimationOptions::new().with_iteration_composite(IterationCompositeOperation::Accumulate);
    let h_iter = m.animate_with(
        k_iter,
        &step_curve,
        Keyframes::between(0.0_f32, 10.0),
        0.0,
        opts,
    );
    h_iter.mark_tier(Tier::Layout);

    let _ = m.tick(start + Duration::from_millis(50));
    assert_eq!(h_iter.get(), 0.0);
    let s1 = m.tick(start + Duration::from_millis(150));
    assert_eq!(h_iter.get(), 10.0);
    assert!(
        s1.layout_invalid,
        "iteration change at identical progress must invalidate layout on tick"
    );

    // 2. `tick`: duplicate 0.0 keyframes with delayed Fill::Backwards flip `before` flag
    // true -> false at identical progress 0.0.
    let k_before = key!();
    let delayed_step = Curve::ease(TimingFunction::STEP_END, Duration::from_millis(100))
        .delayed(Duration::from_millis(100))
        .fill(Fill::Backwards);
    let dup = Keyframes::new([
        Keyframe::new(0.0, 10.0_f32),
        Keyframe::new(0.0, 20.0),
        Keyframe::new(1.0, 100.0),
    ]);
    declare_at(&m, Some(start + Duration::from_millis(150)));
    let h_before = m.animate(k_before, &delayed_step, dup);
    h_before.mark_tier(Tier::Layout);
    assert_eq!(h_before.get(), 10.0);
    let _ = m.tick(start + Duration::from_millis(200)); // still in delay; clears initial dirty
    let s2 = m.tick(start + Duration::from_millis(260)); // delay ended: before true -> false
    assert_eq!(h_before.get(), 20.0);
    assert!(
        s2.layout_invalid,
        "before-flag flip at identical progress must invalidate layout on tick"
    );

    // 3. `seek` on paused track changing only iteration.
    let k_seek = key!();
    declare_at(&m, Some(start + Duration::from_millis(260)));
    let h_seek = m.animate_with(
        k_seek,
        &step_curve,
        Keyframes::between(0.0_f32, 10.0),
        0.0,
        opts,
    );
    h_seek.mark_tier(Tier::Layout);
    let _ = m.tick(start + Duration::from_millis(310)); // iter 0, progress 0.0
    declare_at(&m, Some(start + Duration::from_millis(310)));
    assert!(m.pause(k_seek));
    let _ = m.tick(start + Duration::from_millis(320)); // clear any dirty
    assert!(m.seek(k_seek, Duration::from_millis(150))); // iter 1, progress 0.0 -> 10.0
    assert_eq!(h_seek.get(), 10.0);
    let s3 = m.tick(start + Duration::from_millis(330));
    assert!(
        s3.layout_invalid,
        "seek on paused track changing only iteration must wake track and invalidate layout"
    );

    // 4. `pause` between frames when only iteration changed.
    let k_pause = key!();
    declare_at(&m, Some(start + Duration::from_millis(330)));
    let h_pause = m.animate_with(
        k_pause,
        &step_curve,
        Keyframes::between(0.0_f32, 10.0),
        0.0,
        opts,
    );
    h_pause.mark_tier(Tier::Layout);
    let _ = m.tick(start + Duration::from_millis(380)); // 50 ms in: iter 0, progress 0.0
    assert_eq!(h_pause.get(), 0.0);
    declare_at(&m, Some(start + Duration::from_millis(480))); // 150 ms in: iter 1, progress 0.0
    assert!(m.pause(k_pause));
    assert_eq!(h_pause.get(), 10.0);
    let s4 = m.tick(start + Duration::from_millis(496));
    assert!(
        s4.layout_invalid,
        "pause advancing across iteration boundary at identical progress must invalidate layout"
    );
}

#[test]
fn r6_cancel_invalidates_layout_at_rest_and_cancels_settled_forwards_clock_layer() {
    use iced_animate::{AnimLayer, AnimationOptions, CompositeOperation, Fill, Tier};

    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    // Part 1: cancelling a running `Tier::Layout` clock layer whose progress is ALREADY at
    // `rest` (`STEP_START` -> progress 1.0 == rest 1.0, outside false == false) must still
    // mark dirty, wake, and report `layout_invalid: true`.
    let k_step = key!();
    let step_start =
        Curve::ease(TimingFunction::STEP_START, Duration::from_millis(100)).fill(Fill::Both);
    let composed_step = Anim::compose(
        5.0_f32,
        [AnimLayer::clock(
            &m,
            k_step,
            &step_start,
            Keyframes::between(10.0_f32, 10.0),
            AnimationOptions::new().with_composite(CompositeOperation::Add),
        )],
    );
    composed_step.mark_tier(Tier::Layout);
    let _ = m.tick(start + Duration::from_millis(50)); // clears initial dirty; shown == rest == 1.0
    assert_eq!(composed_step.get(), 15.0);
    assert!(m.cancel(k_step));
    assert_eq!(composed_step.get(), 5.0);
    let s_cancel = m.tick(start + Duration::from_millis(66));
    assert!(
        s_cancel.layout_invalid,
        "cancel must invalidate layout even when shown == rest and outside unchanged"
    );

    // Part 2: a settled `Fill::Both` / `Fill::Forwards` `AnimLayer::clock` can be cancelled
    // back to `base`, invalidates layout, emits Cancel, and rejects a second cancel.
    for (i, fill) in [Fill::Both, Fill::Forwards].into_iter().enumerate() {
        let base = start + Duration::from_millis(100 + i as u64 * 300);
        let k_settled = key!();
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100)).fill(fill);
        declare_at(&m, Some(base));
        let composed = Anim::compose(
            10.0_f32,
            [AnimLayer::clock(
                &m,
                k_settled,
                &curve,
                Keyframes::between(0.0_f32, 20.0),
                AnimationOptions::new().with_composite(CompositeOperation::Add),
            )],
        );
        composed.mark_tier(Tier::Layout);
        let _ = m.tick(base + Duration::from_millis(150));
        assert!(!composed.is_animating());
        assert_eq!(composed.get(), 30.0);
        let _ = m.drain_events();

        assert!(
            m.cancel(k_settled),
            "settled {fill:?} AnimLayer::clock must be cancellable back to base"
        );
        assert_eq!(composed.get(), 10.0);
        assert_eq!(kinds(&m), [EventKind::Cancel]);
        let s = m.tick(base + Duration::from_millis(166));
        assert!(
            s.layout_invalid,
            "cancelling settled {fill:?} AnimLayer::clock must invalidate layout"
        );
        assert!(!m.cancel(k_settled), "second cancel must return false");
    }

    // Settled `Fill::None` `AnimLayer::clock` is already outside fill, so cancel returns false.
    let k_none = key!();
    let none_curve =
        Curve::ease(TimingFunction::Linear, Duration::from_millis(100)).fill(Fill::None);
    declare_at(&m, Some(start + Duration::from_millis(700)));
    let _composed_none = Anim::compose(
        10.0_f32,
        [AnimLayer::clock(
            &m,
            k_none,
            &none_curve,
            Keyframes::between(0.0_f32, 20.0),
            AnimationOptions::new().with_composite(CompositeOperation::Add),
        )],
    );
    let _ = m.tick(start + Duration::from_millis(850));
    assert!(!m.cancel(k_none));

    // Settled standalone transition still returns false on cancel.
    let k_plain = key!();
    let _ = m.to(k_plain, LINEAR, 0.0_f32);
    let _ = m.to(k_plain, LINEAR, 50.0_f32);
    let _ = m.tick(start + Duration::from_secs(5));
    assert!(!m.cancel(k_plain));
}

#[test]
fn r7_in_place_base_and_context_updates_invalidate_layout() {
    use iced_animate::values::LengthPercentage;
    use iced_animate::{
        AnimLayer, AnimationOptions, CompositeOperation, Fill, InterpolateContext, Tier,
    };
    use iced_core::Size;

    let start = Instant::now();
    let m = Motion::new();
    declare_at(&m, Some(start));

    // 1. `animate_with` moving on a STEP_END plateau: updating `base` in place must
    // mark dirty so the next tick invalidates layout even though progress did not move.
    let k_base = key!();
    let step_curve = Curve::ease(TimingFunction::STEP_END, Duration::from_millis(200));
    let frames = Keyframes::between(0.0_f32, 10.0);
    let opts = AnimationOptions::new().with_composite(CompositeOperation::Add);
    let h_base = m.animate_with(k_base, &step_curve, frames.clone(), 5.0_f32, opts);
    h_base.mark_tier(Tier::Layout);
    let _ = m.tick(start + Duration::from_millis(50)); // clears initial dirty; progress = 0.0
    assert_eq!(h_base.get(), 5.0);

    let h_base2 = m.animate_with(k_base, &step_curve, frames, 20.0_f32, opts);
    assert_eq!(h_base2.get(), 20.0);
    let s1 = m.tick(start + Duration::from_millis(100)); // still on step plateau (progress = 0.0)
    assert!(
        s1.layout_invalid,
        "in-place base update while moving on a step plateau must invalidate layout"
    );

    // 2. `animate_with` settled: updating `options.context` in place must wake and invalidate layout.
    let k_ctx = key!();
    let ease_100 = Curve::ease(TimingFunction::Linear, Duration::from_millis(100)).fill(Fill::Both);
    let lp_frames = Keyframes::between(LengthPercentage::px(0.0), LengthPercentage::fraction(0.5));
    let ctx1 = InterpolateContext::DEFAULT.with_reference(Size::new(100.0, 100.0));
    let ctx2 = InterpolateContext::DEFAULT.with_reference(Size::new(200.0, 100.0));
    declare_at(&m, Some(start + Duration::from_millis(100)));
    let h_ctx = m.animate_with(
        k_ctx,
        &ease_100,
        lp_frames.clone(),
        LengthPercentage::px(0.0),
        AnimationOptions::new().with_context(ctx1),
    );
    h_ctx.mark_tier(Tier::Layout);
    let _ = m.tick(start + Duration::from_millis(250)); // settled
    assert!(!h_ctx.is_animating());

    let _ = m.animate_with(
        k_ctx,
        &ease_100,
        lp_frames.clone(),
        LengthPercentage::px(0.0),
        AnimationOptions::new().with_context(ctx2),
    );
    let s2 = m.tick(start + Duration::from_millis(266));
    assert!(
        s2.layout_invalid,
        "in-place context update on settled animate_with must wake and invalidate layout"
    );

    // 3. `AnimLayer::clock` settled: updating `options.context` in place must wake and invalidate layout.
    let k_clock_ctx = key!();
    declare_at(&m, Some(start + Duration::from_millis(266)));
    let composed_ctx = Anim::compose(
        LengthPercentage::px(0.0),
        [AnimLayer::clock(
            &m,
            k_clock_ctx,
            &ease_100,
            lp_frames.clone(),
            AnimationOptions::new().with_context(ctx1),
        )],
    );
    composed_ctx.mark_tier(Tier::Layout);
    let _ = m.tick(start + Duration::from_millis(450)); // settled
    assert!(!composed_ctx.is_animating());

    let _ = AnimLayer::clock(
        &m,
        k_clock_ctx,
        &ease_100,
        lp_frames,
        AnimationOptions::new().with_context(ctx2),
    );
    let s3 = m.tick(start + Duration::from_millis(466));
    assert!(
        s3.layout_invalid,
        "in-place context update on settled AnimLayer::clock must wake and invalidate layout"
    );
}

#[test]
fn s1_restart_to_outside_curve_invalidates_layout() {
    use iced_animate::{AnimLayer, AnimationOptions, CompositeOperation, Fill, Tier};

    let start = Instant::now();
    let base = 10.0_f32;
    let frames = Keyframes::between(0.0_f32, 100.0);
    let opts = AnimationOptions::new().with_composite(CompositeOperation::Add);
    let fill_both =
        Curve::ease(TimingFunction::Linear, Duration::from_millis(100)).fill(Fill::Both);
    let delayed_none = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
        .delayed(Duration::from_millis(200))
        .fill(Fill::None);
    let instant_none = Curve::INSTANT.fill(Fill::None);

    let declare = |m: &Motion, as_layer: bool, k, curve: &Curve| {
        if as_layer {
            Anim::compose(base, [AnimLayer::clock(m, k, curve, frames.clone(), opts)])
        } else {
            m.animate_with(k, curve, frames.clone(), base, opts)
        }
    };

    for (api, as_layer) in [("animate_with", false), ("AnimLayer::clock", true)] {
        for (label, outside_curve) in [
            ("delayed Fill::None", &delayed_none),
            ("Curve::INSTANT.fill(Fill::None)", &instant_none),
        ] {
            // Brand-new track starting outside (`run == 1`) must not spuriously invalidate layout.
            let m_fresh = Motion::new();
            declare_at(&m_fresh, Some(start));
            let fresh = declare(&m_fresh, as_layer, key!(), outside_curve);
            fresh.mark_tier(Tier::Layout);
            assert_eq!(fresh.get(), 10.0);
            let s_new = m_fresh.tick(start + Duration::from_millis(16));
            assert!(
                !s_new.layout_invalid,
                "brand-new {api} starting at {label} must not spuriously invalidate layout"
            );

            // Settled `Fill::Both` (110.0, Tier::Layout) re-declared with an outside curve and
            // unchanged `base` must snap 110.0 -> 10.0 and invalidate layout on the next tick.
            let m = Motion::new();
            let k = key!();
            declare_at(&m, Some(start));
            let h = declare(&m, as_layer, k, &fill_both);
            h.mark_tier(Tier::Layout);
            let _ = m.tick(start + Duration::from_millis(150)); // settled at 110.0
            assert!(!h.is_animating());
            assert_eq!(h.get(), 110.0);
            assert!(
                !m.tick(start + Duration::from_millis(166)).layout_invalid,
                "settled tick must be clean"
            );

            declare_at(&m, Some(start + Duration::from_millis(166)));
            let h2 = declare(&m, as_layer, k, outside_curve);
            assert_eq!(
                h2.get(),
                10.0,
                "{api} restarted to {label} must snap 110.0 -> 10.0"
            );
            let status = m.tick(start + Duration::from_millis(182));
            assert!(
                status.layout_invalid,
                "{api} restarted from settled Fill::Both to {label} must invalidate layout"
            );
        }
    }
}
