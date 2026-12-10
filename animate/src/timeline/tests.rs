use std::time::Duration;

use iced_core::{Color, Degrees, Point, Rectangle, Size, Vector};

use super::*;
use crate::compositing::{ClipPath, MaskLayer, MaskList, MaskSource, ShapeRadius};
use crate::decoration::DecorationLine;
use crate::filter::{Filter, FilterList};
use crate::gradient::{Direction, Gradient, Side, StopColor};
use crate::shadow::{BoxShadow, BoxShadowList};
use crate::transform::{Offset, TransformList, TransformPose};
use crate::values::{Length, LengthPercentage, Position};
use crate::{
    Anim, Corners, Fill, Keyframe, Keyframes, Motion, Progress, Repeat, Tier, TimingFunction,
};

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

fn assert_sample(
    sample: Option<TimelineSample>,
    phase: TimelinePhase,
    progress: f32,
    raw: f32,
    label: &str,
) {
    let s = sample.unwrap_or_else(|| panic!("{label}: expected active sample, got None"));
    assert_eq!(s.phase, phase, "{label}: phase mismatch");
    assert!(
        approx(s.progress, progress),
        "{label}: progress {} != {progress}",
        s.progress
    );
    assert!(
        approx(s.raw_progress, raw),
        "{label}: raw_progress {} != {raw}",
        s.raw_progress
    );
}

#[test]
fn scroll_timeline_basic_axes_and_inactive_states() {
    let tl = ScrollTimeline::new(ScrollAxis::Block);
    assert_eq!(tl.axis(), ScrollAxis::Block);
    assert_eq!(tl.range(), &AnimationRange::normal());
    assert!(!tl.is_active());
    assert_eq!(tl.sample(), None);
    assert_eq!(tl.progress(), None);
    assert_eq!(tl.version(), 0);
    assert_eq!(tl.tier(), None);

    // Unscrollable (`content <= viewport`) stays inactive.
    assert!(tl.update(ScrollMetrics::vertical(0.0, 400.0, 400.0)));
    assert_eq!(tl.version(), 1);
    assert!(!tl.is_active());
    // Bitwise-identical update returns false and does not bump version.
    assert!(!tl.update(ScrollMetrics::vertical(0.0, 400.0, 400.0)));
    assert_eq!(tl.version(), 1);

    // Negative or non-finite inputs are inactive.
    assert!(tl.update(ScrollMetrics::vertical(f32::NAN, 1000.0, 400.0)));
    assert!(!tl.is_active());
    assert!(tl.update(ScrollMetrics::vertical(0.0, -10.0, 400.0)));
    assert!(!tl.is_active());
    assert!(tl.update(ScrollMetrics::vertical(0.0, 1000.0, -10.0)));
    assert!(!tl.is_active());
    assert!(tl.update(ScrollMetrics::vertical(0.0, f32::INFINITY, 400.0)));
    assert!(!tl.is_active());

    // Valid scrollable container: content = 1000, viewport = 400 -> scroll_range = 600.
    assert!(tl.update(ScrollMetrics::vertical(0.0, 1000.0, 400.0)));
    assert_sample(tl.sample(), TimelinePhase::Active, 0.0, 0.0, "start");

    assert!(tl.update(ScrollMetrics::vertical(300.0, 1000.0, 400.0)));
    assert_sample(tl.sample(), TimelinePhase::Active, 0.5, 0.5, "mid");

    // Inclusive upper boundary at 100% of timeline stays Active.
    assert!(tl.update(ScrollMetrics::vertical(600.0, 1000.0, 400.0)));
    assert_sample(
        tl.sample(),
        TimelinePhase::Active,
        1.0,
        1.0,
        "end inclusive",
    );

    // Rubber-band overscroll past 100% enters After.
    assert!(tl.update(ScrollMetrics::vertical(660.0, 1000.0, 400.0)));
    assert_sample(
        tl.sample(),
        TimelinePhase::After,
        1.0,
        1.1,
        "overscroll after",
    );

    // Rubber-band underscroll before 0% enters Before.
    assert!(tl.update(ScrollMetrics::vertical(-60.0, 1000.0, 400.0)));
    assert_sample(
        tl.sample(),
        TimelinePhase::Before,
        0.0,
        -0.1,
        "underscroll before",
    );

    // Horizontal axis (`Inline` / `X`).
    let horiz = ScrollTimeline::new(ScrollAxis::Inline);
    assert!(horiz.update(ScrollMetrics::horizontal(150.0, 900.0, 300.0)));
    assert_sample(horiz.sample(), TimelinePhase::Active, 0.25, 0.25, "inline");

    let phys_x = ScrollTimeline::new(ScrollAxis::X);
    assert!(phys_x.update(ScrollMetrics::horizontal(450.0, 900.0, 300.0)));
    assert_sample(phys_x.sample(), TimelinePhase::Active, 0.75, 0.75, "x");

    let phys_y = ScrollTimeline::new(ScrollAxis::Y);
    assert!(phys_y.update(ScrollMetrics::vertical(150.0, 900.0, 300.0)));
    assert_sample(phys_y.sample(), TimelinePhase::Active, 0.25, 0.25, "y");

    // Deactivation clears active state and bumps version once.
    let v_before = tl.version();
    assert!(tl.deactivate());
    assert_eq!(tl.version(), v_before + 1);
    assert!(!tl.is_active());
    assert!(!tl.deactivate());
    assert_eq!(tl.version(), v_before + 1);
}

#[test]
fn scroll_timeline_offsets_and_inclusive_upper_boundary() {
    // scroll_range = 1000 - 200 = 800.
    // Range: 25%..75% -> [200, 600]. end_px (600) < timeline_end (800).
    let partial = ScrollTimeline::new(ScrollAxis::Block).with_offsets(
        LengthPercentage::fraction(0.25),
        LengthPercentage::fraction(0.75),
    );
    partial.update(ScrollMetrics::vertical(100.0, 1000.0, 200.0));
    assert_sample(
        partial.sample(),
        TimelinePhase::Before,
        0.0,
        -0.25,
        "before partial",
    );

    partial.update(ScrollMetrics::vertical(200.0, 1000.0, 200.0));
    assert_sample(
        partial.sample(),
        TimelinePhase::Active,
        0.0,
        0.0,
        "start partial",
    );

    partial.update(ScrollMetrics::vertical(400.0, 1000.0, 200.0));
    assert_sample(
        partial.sample(),
        TimelinePhase::Active,
        0.5,
        0.5,
        "mid partial",
    );

    // Reaching end_px < timeline_end enters After (Web Animations 2 §4.8.3).
    partial.update(ScrollMetrics::vertical(600.0, 1000.0, 200.0));
    assert_sample(
        partial.sample(),
        TimelinePhase::After,
        1.0,
        1.0,
        "end partial -> After",
    );

    // calc(px + %) offsets: start = 10% + 20px = 100px, end = 100% = 800px.
    let calc_end = ScrollTimeline::new(ScrollAxis::Block)
        .with_offsets(Offset::new(20.0, 0.1), LengthPercentage::fraction(1.0));
    calc_end.update(ScrollMetrics::vertical(450.0, 1000.0, 200.0));
    assert_sample(
        calc_end.sample(),
        TimelinePhase::Active,
        0.5,
        0.5,
        "calc mid",
    );
    calc_end.update(ScrollMetrics::vertical(800.0, 1000.0, 200.0));
    assert_sample(
        calc_end.sample(),
        TimelinePhase::Active,
        1.0,
        1.0,
        "end == timeline_end stays Active",
    );
}

#[test]
fn view_timeline_all_six_ranges_subject_smaller_than_viewport() {
    use TimelinePhase::{Active, After, Before};
    use ViewRangeName as R;

    // Viewport V = 500, content = 2000 (scroll_range = 1500), subject at y = 800, S = 100 (< V).
    // Cover [300, 900], Contain [400, 800], Entry/EntryCrossing [300, 400], Exit/ExitCrossing [800, 900].
    let subject = Rectangle::new(Point::new(0.0, 800.0), Size::new(200.0, 100.0));
    let check = |name: R, offset: f32, phase: TimelinePhase, p: f32, raw: f32| {
        let tl = ViewTimeline::new(ScrollAxis::Block).with_range(AnimationRange::named(name));
        tl.update(ViewMetrics::new(
            ScrollMetrics::vertical(offset, 2000.0, 500.0),
            subject,
        ));
        assert_sample(tl.sample(), phase, p, raw, "S < V");
    };

    check(R::Cover, 300.0, Active, 0.0, 0.0);
    check(R::Cover, 600.0, Active, 0.5, 0.5);
    check(R::Cover, 900.0, Active, 1.0, 1.0);
    check(R::Cover, 901.0, After, 1.0, 601.0 / 600.0);

    check(R::Contain, 300.0, Before, 0.0, -0.25);
    check(R::Contain, 400.0, Active, 0.0, 0.0);
    check(R::Contain, 600.0, Active, 0.5, 0.5);
    check(R::Contain, 800.0, After, 1.0, 1.0);

    check(R::Entry, 300.0, Active, 0.0, 0.0);
    check(R::Entry, 350.0, Active, 0.5, 0.5);
    check(R::Entry, 400.0, After, 1.0, 1.0);

    check(R::Exit, 800.0, Active, 0.0, 0.0);
    check(R::Exit, 850.0, Active, 0.5, 0.5);
    check(R::Exit, 900.0, Active, 1.0, 1.0);

    check(R::EntryCrossing, 350.0, Active, 0.5, 0.5);
    check(R::ExitCrossing, 850.0, Active, 0.5, 0.5);
}

#[test]
fn view_timeline_all_six_ranges_subject_equals_viewport() {
    // V = 400, S = 400, subj_y = 600, content = 2000.
    // cover_start = 200, cover_end = 1000.
    // o_end_aligned = 600, o_start_aligned = 600.
    // Contain is [600, 600] (zero-width).
    // Entry = EntryCrossing = [200, 600]; Exit = ExitCrossing = [600, 1000].
    let subject = Rectangle::new(Point::new(0.0, 600.0), Size::new(200.0, 400.0));
    let sample_at = |range: AnimationRange, offset: f32| {
        let tl = ViewTimeline::new(ScrollAxis::Block).with_range(range);
        tl.update(ViewMetrics::new(
            ScrollMetrics::vertical(offset, 2000.0, 400.0),
            subject,
        ));
        tl.sample()
    };

    assert_sample(
        sample_at(AnimationRange::cover(), 600.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S==V cover mid",
    );
    assert_sample(
        sample_at(AnimationRange::contain(), 599.0),
        TimelinePhase::Before,
        0.0,
        0.0,
        "S==V contain before",
    );
    assert_sample(
        sample_at(AnimationRange::contain(), 600.0),
        TimelinePhase::After,
        1.0,
        1.0,
        "S==V contain at/after",
    );
    assert_sample(
        sample_at(AnimationRange::entry(), 400.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S==V entry mid",
    );
    assert_sample(
        sample_at(AnimationRange::exit(), 800.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S==V exit mid",
    );
    assert_sample(
        sample_at(AnimationRange::entry_crossing(), 400.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S==V ec mid",
    );
    assert_sample(
        sample_at(AnimationRange::exit_crossing(), 800.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S==V xc mid",
    );
}

#[test]
fn view_timeline_all_six_ranges_subject_larger_than_viewport() {
    // V = 200, S = 600 (> V), subj_y = 500, content = 2000.
    // cover_start = 500 - 200 = 300, cover_end = 500 + 600 = 1100.
    // o_end_aligned = 300 + 600 = 900, o_start_aligned = 1100 - 600 = 500.
    // Cover:         [300, 1100] (len 800)
    // Contain:       [500, 900]  (len 400, subject covers viewport)
    // Entry:         [300, 500]  (len 200 = V)
    // Exit:          [900, 1100] (len 200 = V)
    // EntryCrossing: [300, 900]  (len 600 = S)
    // ExitCrossing:  [500, 1100] (len 600 = S)
    let subject = Rectangle::new(Point::new(0.0, 500.0), Size::new(200.0, 600.0));
    let sample_at = |range: AnimationRange, offset: f32| {
        let tl = ViewTimeline::new(ScrollAxis::Block).with_range(range);
        tl.update(ViewMetrics::new(
            ScrollMetrics::vertical(offset, 2000.0, 200.0),
            subject,
        ));
        tl.sample()
    };

    assert_sample(
        sample_at(AnimationRange::cover(), 700.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S>V cover 0.5",
    );
    assert_sample(
        sample_at(AnimationRange::contain(), 500.0),
        TimelinePhase::Active,
        0.0,
        0.0,
        "S>V contain 0",
    );
    assert_sample(
        sample_at(AnimationRange::contain(), 700.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S>V contain 0.5",
    );
    assert_sample(
        sample_at(AnimationRange::contain(), 900.0),
        TimelinePhase::After,
        1.0,
        1.0,
        "S>V contain 1",
    );

    assert_sample(
        sample_at(AnimationRange::entry(), 400.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S>V entry 0.5",
    );
    assert_sample(
        sample_at(AnimationRange::entry(), 500.0),
        TimelinePhase::After,
        1.0,
        1.0,
        "S>V entry 1",
    );

    assert_sample(
        sample_at(AnimationRange::exit(), 900.0),
        TimelinePhase::Active,
        0.0,
        0.0,
        "S>V exit 0",
    );
    assert_sample(
        sample_at(AnimationRange::exit(), 1000.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S>V exit 0.5",
    );
    assert_sample(
        sample_at(AnimationRange::exit(), 1100.0),
        TimelinePhase::Active,
        1.0,
        1.0,
        "S>V exit 1 inclusive",
    );

    assert_sample(
        sample_at(AnimationRange::entry_crossing(), 600.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S>V ec 0.5",
    );
    assert_sample(
        sample_at(AnimationRange::exit_crossing(), 800.0),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S>V xc 0.5",
    );
}

#[test]
fn view_timeline_zero_subject_zero_viewport_negative_insets_and_calc_offsets() {
    // 1. S == 0, V == 400 > 0 -> ACTIVE! cover = contain = [subj - 400, subj].
    let zero_subj = Rectangle::new(Point::new(0.0, 600.0), Size::new(100.0, 0.0));
    let tl_zero_s = ViewTimeline::new(ScrollAxis::Block).with_range(AnimationRange::cover());
    tl_zero_s.update(ViewMetrics::new(
        ScrollMetrics::vertical(400.0, 2000.0, 400.0),
        zero_subj,
    ));
    assert_sample(
        tl_zero_s.sample(),
        TimelinePhase::Active,
        0.5,
        0.5,
        "S==0 cover 0.5",
    );

    // 2. V == 0 (inset 50% 50%), S == 200 > 0 -> ACTIVE!
    // viewport = 400, inset_start = 200, inset_end = 200 -> V = 0.
    // cover_start = 600 - (400 - 200) = 400, cover_end = 600 + 200 - 200 = 600.
    let tl_zero_v = ViewTimeline::new(ScrollAxis::Block)
        .with_inset(ViewInset::uniform(LengthPercentage::fraction(0.5)));
    let subj = Rectangle::new(Point::new(0.0, 600.0), Size::new(100.0, 200.0));
    tl_zero_v.update(ViewMetrics::new(
        ScrollMetrics::vertical(500.0, 2000.0, 400.0),
        subj,
    ));
    assert_sample(
        tl_zero_v.sample(),
        TimelinePhase::Active,
        0.5,
        0.5,
        "V==0 inset 50%/50%",
    );

    // 3. V == 0 and S == 0 -> INACTIVE (`V + S <= 0`).
    tl_zero_v.update(ViewMetrics::new(
        ScrollMetrics::vertical(500.0, 2000.0, 400.0),
        zero_subj,
    ));
    assert_eq!(tl_zero_v.sample(), None, "V==0 and S==0 must be inactive");

    // 4. V < 0 (inset 60% 60%) -> INACTIVE.
    let tl_neg_v = ViewTimeline::new(ScrollAxis::Block)
        .with_inset(ViewInset::uniform(LengthPercentage::fraction(0.6)));
    tl_neg_v.update(ViewMetrics::new(
        ScrollMetrics::vertical(500.0, 2000.0, 400.0),
        subj,
    ));
    assert_eq!(tl_neg_v.sample(), None, "V < 0 must be inactive");

    // 5. Negative insets (outsets): viewport = 400, inset = (-100px, -100px) -> V = 600.
    // cover_start = 600 - (400 - (-100)) = 100, cover_end = 600 + 200 - (-100) = 900.
    let tl_outset =
        ViewTimeline::new(ScrollAxis::Block).with_inset(ViewInset::new(-100.0_f32, -100.0_f32));
    tl_outset.update(ViewMetrics::new(
        ScrollMetrics::vertical(500.0, 2000.0, 400.0),
        subj,
    ));
    assert_sample(
        tl_outset.sample(),
        TimelinePhase::Active,
        0.5,
        0.5,
        "negative insets/outsets",
    );

    // 6. RangeOffset with calc(px + %) across mixed named ranges:
    // V = 500, S = 100, subj_y = 800 -> Entry = [300, 400], Exit = [800, 900].
    // start = entry calc(10px + 50%) = 300 + 10 + 50 = 360.
    // end   = exit  calc(-10px + 50%) = 800 - 10 + 50 = 840.
    // span  = 480, midpoint = 600.
    let range = AnimationRange::new(
        RangeOffset::entry(Offset::new(10.0, 0.5)),
        RangeOffset::exit(Offset::new(-10.0, 0.5)),
    );
    let tl_calc = ViewTimeline::new(ScrollAxis::Block).with_range(range);
    tl_calc.update(ViewMetrics::new(
        ScrollMetrics::vertical(600.0, 2000.0, 500.0),
        Rectangle::new(Point::new(0.0, 800.0), Size::new(100.0, 100.0)),
    ));
    assert_sample(
        tl_calc.sample(),
        TimelinePhase::Active,
        0.5,
        0.5,
        "RangeOffset calc(px + %)",
    );
}

#[test]
fn evaluate_keyframes_inactive_and_fill_modes() {
    let kf = Keyframes::between(10.0_f32, 110.0_f32);
    let base = -99.0_f32;

    // Inactive timeline ALWAYS returns `base`, regardless of Fill.
    for fill in [Fill::None, Fill::Forwards, Fill::Backwards, Fill::Both] {
        let opts = TimelineOptions::default().with_fill(fill);
        assert_eq!(evaluate_keyframes(None, &kf, &base, &opts), base);
    }

    // Before / Active / After x Fill matrix.
    let before_s = Some(TimelineSample {
        phase: TimelinePhase::Before,
        progress: 0.0,
        raw_progress: -0.5,
    });
    let active_s = Some(TimelineSample {
        phase: TimelinePhase::Active,
        progress: 0.5,
        raw_progress: 0.5,
    });
    let after_s = Some(TimelineSample {
        phase: TimelinePhase::After,
        progress: 1.0,
        raw_progress: 1.5,
    });

    let cases = [
        (before_s, Fill::None, base),
        (before_s, Fill::Forwards, base),
        (before_s, Fill::Backwards, 10.0),
        (before_s, Fill::Both, 10.0),
        (active_s, Fill::None, 60.0),
        (after_s, Fill::None, base),
        (after_s, Fill::Backwards, base),
        (after_s, Fill::Forwards, 110.0),
        (after_s, Fill::Both, 110.0),
    ];
    for (sample, fill, expected) in cases {
        let opts = TimelineOptions::default().with_fill(fill);
        assert_eq!(evaluate_keyframes(sample, &kf, &base, &opts), expected);
    }
}

#[test]
fn evaluate_keyframes_repeat_direction_and_steps() {
    let kf = Keyframes::between(10.0_f32, 110.0_f32);
    let base = -99.0_f32;
    let before_s = Some(TimelineSample {
        phase: TimelinePhase::Before,
        progress: 0.0,
        raw_progress: -0.5,
    });
    let active_s = Some(TimelineSample {
        phase: TimelinePhase::Active,
        progress: 0.5,
        raw_progress: 0.5,
    });
    let after_s = Some(TimelineSample {
        phase: TimelinePhase::After,
        progress: 1.0,
        raw_progress: 1.5,
    });

    // Fractional repeat (2.5 iterations) + Alternate.
    let frac_opts = TimelineOptions::default()
        .with_repeat(Repeat::iterations(2.5).alternate())
        .with_fill(Fill::Forwards);
    let at = |p: f32| {
        evaluate_keyframes(
            Some(TimelineSample {
                phase: TimelinePhase::Active,
                progress: p,
                raw_progress: p,
            }),
            &kf,
            &base,
            &frac_opts,
        )
    };
    assert!(approx(at(0.2), 60.0));
    assert!(approx(at(0.5), 85.0));
    assert!(approx(at(1.0), 60.0));
    assert!(approx(
        evaluate_keyframes(after_s, &kf, &base, &frac_opts),
        60.0
    ));

    // Repeat::forever() plays one clean finite cycle across 0..=1 without NaN.
    let forever_opts = TimelineOptions::default()
        .with_repeat(Repeat::forever().reverse())
        .with_fill(Fill::Both);
    let mid_rev = evaluate_keyframes(
        Some(TimelineSample {
            phase: TimelinePhase::Active,
            progress: 0.25,
            raw_progress: 0.25,
        }),
        &kf,
        &base,
        &forever_opts,
    );
    assert!(approx(mid_rev, 85.0));
    assert_eq!(
        evaluate_keyframes(before_s, &kf, &base, &forever_opts),
        110.0
    );
    assert_eq!(evaluate_keyframes(after_s, &kf, &base, &forever_opts), 10.0);

    // Repeat::iterations(0.0) holds start on Fill::Forwards or base on Fill::None.
    let zero_opts = TimelineOptions::default()
        .with_repeat(Repeat::iterations(0.0))
        .with_fill(Fill::Forwards);
    assert_eq!(evaluate_keyframes(active_s, &kf, &base, &zero_opts), 10.0);
    assert_eq!(
        evaluate_keyframes(
            active_s,
            &kf,
            &base,
            &TimelineOptions::default().with_repeat(Repeat::iterations(0.0))
        ),
        base
    );
}

#[test]
fn evaluate_keyframes_steps_before_flag_at_boundaries() {
    let kf = Keyframes::between(10.0_f32, 110.0_f32);
    let base = -99.0_f32;
    let before_s = Some(TimelineSample {
        phase: TimelinePhase::Before,
        progress: 0.0,
        raw_progress: -0.5,
    });
    let after_s = Some(TimelineSample {
        phase: TimelinePhase::After,
        progress: 1.0,
        raw_progress: 1.5,
    });

    // Steps before-flag at boundaries (CSS Easing Functions 1 §2.3.1).
    let step_start_opts = TimelineOptions::default()
        .with_timing(TimingFunction::STEP_START)
        .with_fill(Fill::Both);
    assert_eq!(
        evaluate_keyframes(before_s, &kf, &base, &step_start_opts),
        10.0
    );
    assert_eq!(
        evaluate_keyframes(
            Some(TimelineSample {
                phase: TimelinePhase::Active,
                progress: 0.0,
                raw_progress: 0.0,
            }),
            &kf,
            &base,
            &step_start_opts
        ),
        110.0
    );

    // Keyframe-level STEP_END with reversed After phase (before = true at t = 1.0):
    // Reverse + PiecewiseLinear(0 -> 1, 1 -> 0) yields eased = 1.0 in After with before = true.
    let rev_linear = TimingFunction::linear([(Some(0.0), 1.0), (Some(1.0), 0.0)]).unwrap();
    let step_kf = Keyframes::new([
        Keyframe::new(0.0, 0.0_f32).eased(TimingFunction::STEP_END),
        Keyframe::new(1.0, 100.0),
    ]);
    let after_rev_opts = TimelineOptions::default()
        .with_timing(rev_linear)
        .with_repeat(Repeat::ONCE.reverse())
        .with_fill(Fill::Forwards);
    // After + reversed -> directed = 0.0, before = true, rev_linear(0.0, true) = 1.0,
    // step_kf.sample(1.0, true) must take left-hand limit = 0.0 (not 100.0!).
    assert_eq!(
        evaluate_keyframes(after_s, &step_kf, &base, &after_rev_opts),
        0.0
    );
}

#[test]
fn registry_forward_refs_attach_view_cycle_guard_remove_reactivate_and_prune() {
    let reg = TimelineRegistry::new();
    assert!(!reg.contains("main"));
    assert_eq!(reg.version(), 0);

    // Forward references start inactive and do not mark names as registered.
    let scroll_ref = reg.scroll("main", ScrollAxis::Block);
    let view_ref = reg.view("card", ScrollAxis::Block);
    assert!(!reg.contains("main"));
    assert!(!reg.contains("card"));
    assert!(!scroll_ref.is_active());
    assert!(!view_ref.is_active());

    // Self-cycle guard.
    assert!(!reg.attach_view(
        "main",
        "main",
        ScrollAxis::Block,
        Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0)),
        ViewInset::ZERO,
    ));

    // Attach view to forward-referenced scroller, then update scroller -> O(1) propagation!
    let card_rect = Rectangle::new(Point::new(0.0, 500.0), Size::new(200.0, 100.0));
    assert!(reg.attach_view(
        "card",
        "main",
        ScrollAxis::Block,
        card_rect,
        ViewInset::ZERO
    ));
    assert!(reg.contains("card"));
    assert!(!reg.contains("main"));
    assert!(!view_ref.is_active(), "scroller not updated yet");

    // Transitive cycle guard (`main` cannot attach to `card`, which already attaches to `main`).
    assert!(!reg.attach_view(
        "main",
        "card",
        ScrollAxis::Block,
        card_rect,
        ViewInset::ZERO,
    ));

    // Updating `main` activates both `scroll_ref` and `view_ref` AND changes `view_ref.version()`!
    let view_v0 = view_ref.version();
    assert!(reg.update_scroll("main", ScrollMetrics::vertical(300.0, 1500.0, 500.0)));
    assert!(reg.contains("main"));
    assert!(scroll_ref.is_active());
    assert!(view_ref.is_active());
    assert_ne!(view_ref.version(), view_v0);
    // cover_start = 500 - 500 = 0, cover_end = 500 + 100 = 600 -> offset 300 => 0.5!
    assert_sample(
        view_ref.sample(),
        TimelinePhase::Active,
        0.5,
        0.5,
        "attached view O(1)",
    );

    // Scrolling again changes `view_ref.version()` without touching `card`'s slot.
    let view_v1 = view_ref.version();
    assert!(reg.update_scroll("main", ScrollMetrics::vertical(450.0, 1500.0, 500.0)));
    assert_ne!(view_ref.version(), view_v1);
    assert_sample(
        view_ref.sample(),
        TimelinePhase::Active,
        0.75,
        0.75,
        "attached view scrolled",
    );

    // Deactivate makes timeline inactive while keeping registration.
    assert!(reg.deactivate("main"));
    assert!(reg.contains("main"));
    assert!(!scroll_ref.is_active());
    assert!(!view_ref.is_active());

    // Remove drops strong registration, deactivates handles, and re-registration reactivates them!
    assert!(reg.remove("main"));
    assert!(!reg.contains("main"));
    assert!(!reg.remove("main"));
    assert!(!scroll_ref.is_active());

    assert!(reg.update_scroll("main", ScrollMetrics::vertical(600.0, 1500.0, 500.0)));
    assert!(reg.contains("main"));
    assert!(scroll_ref.is_active());
    assert!(view_ref.is_active());
    assert_sample(
        view_ref.sample(),
        TimelinePhase::Active,
        1.0,
        1.0,
        "reactivated after remove",
    );

    // Standalone `update_view`.
    let standalone = reg.view("solo", ScrollAxis::Block);
    assert!(reg.update_view(
        "solo",
        ViewMetrics::new(ScrollMetrics::vertical(300.0, 1500.0, 500.0), card_rect),
    ));
    assert_sample(
        standalone.sample(),
        TimelinePhase::Active,
        0.5,
        0.5,
        "standalone view",
    );

    // Prune drops dead weak entries without disturbing live ones.
    drop(reg.scroll("ephemeral", ScrollAxis::Block));
    reg.prune();
    assert!(!reg.contains("ephemeral"));
    assert!(reg.contains("main"));
}

#[test]
fn motion_timelines_layout_dirty_and_zero_spin() {
    use iced_core::time::Instant;

    let motion = Motion::new();
    let tl = motion.timelines().scroll("scroller", ScrollAxis::Block);
    let view = motion.timelines().view("card", ScrollAxis::Block);

    let width = Anim::from_timeline(&tl, Keyframes::between(40.0_f32, 200.0));
    let card_h = Anim::from_timeline(&view, Keyframes::between(20.0_f32, 80.0));
    assert!(!width.is_animating());
    assert!(!card_h.is_animating());

    // Mark `card_h` as Layout BEFORE attaching `card` to `scroller`: tier must propagate on attach!
    card_h.mark_tier(Tier::Layout);
    assert_eq!(view.tier(), Some(Tier::Layout));

    let rect = Rectangle::new(Point::new(0.0, 400.0), Size::new(100.0, 100.0));
    motion
        .timelines()
        .attach_view("card", "scroller", ScrollAxis::Block, rect, ViewInset::ZERO);
    // Tier propagated to `scroller` automatically!
    assert_eq!(tl.tier(), Some(Tier::Layout));

    let t0 = Instant::now();
    // `is_animating()` calls `pending_status()` and must NOT consume `layout_dirty`!
    assert!(!motion.is_animating());
    let status0 = motion.tick(t0);
    assert!(!status0.animating, "scroll timelines never spin at 60fps");
    assert!(
        status0.layout_invalid,
        "attach_view dirtied a Layout-tier view"
    );

    // Next tick with no scroll update is completely idle.
    let status1 = motion.tick(t0 + Duration::from_millis(16));
    assert!(!status1.animating);
    assert!(!status1.layout_invalid);

    // Updating the scroller sets layout_dirty (because Layout tier propagated from `card`).
    motion
        .timelines()
        .update_scroll("scroller", ScrollMetrics::vertical(200.0, 1200.0, 400.0));
    assert!(!motion.is_animating());
    // Even a repeated timestamp (`now <= previous`) reports `layout_invalid`!
    let status2 = motion.tick(t0 + Duration::from_millis(16));
    assert!(!status2.animating);
    assert!(status2.layout_invalid);

    // And the frame after is idle again.
    let status3 = motion.tick(t0 + Duration::from_millis(32));
    assert!(!status3.animating);
    assert!(!status3.layout_invalid);
}

#[test]
fn view_timeline_from_scroller_o1_propagation_and_insets() {
    let scroller = ScrollTimeline::new(ScrollAxis::Block);
    let view = ViewTimeline::from_scroller(&scroller, ScrollAxis::Block)
        .with_inset(ViewInset::uniform(LengthPercentage::px(50.0)));
    assert!(!view.is_active());

    let rect = Rectangle::new(Point::new(0.0, 500.0), Size::new(100.0, 100.0));
    assert!(view.set_subject(rect));
    assert!(!view.is_active(), "scroller is still inactive");

    // viewport = 400, inset = (50, 50) -> V = 300, S = 100.
    // cover_start = 500 - (400 - 50) = 150, cover_end = 500 + 100 - 50 = 550.
    // mid = 350.
    let v0 = view.version();
    assert!(scroller.update(ScrollMetrics::vertical(350.0, 1500.0, 400.0)));
    assert_ne!(view.version(), v0);
    assert_sample(
        view.sample(),
        TimelinePhase::Active,
        0.5,
        0.5,
        "from_scroller + with_inset",
    );

    // Explicit `set_subject_with_inset` overrides builder inset.
    assert!(view.set_subject_with_inset(rect, ViewInset::ZERO));
    // With zero inset: cover_start = 100, cover_end = 600 -> at 350 => 0.5 too; test at 225 => 0.25.
    assert!(scroller.update(ScrollMetrics::vertical(225.0, 1500.0, 400.0)));
    assert_sample(
        view.sample(),
        TimelinePhase::Active,
        0.25,
        0.25,
        "set_subject_with_inset",
    );

    // Clear subject deactivates, then `set_subject` re-activates cleanly.
    assert!(view.clear_subject());
    assert!(!view.is_active());
    assert!(view.set_subject(rect));
    assert!(view.is_active());
}

#[test]
fn major_interpolate_types_driven_by_timelines() {
    let tl = ScrollTimeline::new(ScrollAxis::Block);
    tl.update(ScrollMetrics::vertical(250.0, 1000.0, 500.0)); // progress = 0.5

    // 1. f32
    let scalar = Anim::from_timeline(&tl, Keyframes::between(10.0_f32, 30.0));
    assert!(approx(scalar.get(), 20.0));

    // 2. Color
    let color = Anim::from_timeline(&tl, Keyframes::between(Color::BLACK, Color::WHITE));
    assert!(approx(color.get().r, 0.5));

    // 3. LengthPercentage
    let lp = Anim::from_timeline(
        &tl,
        Keyframes::between(LengthPercentage::px(0.0), LengthPercentage::px(100.0)),
    );
    assert!(approx(lp.get().resolve(200.0), 50.0));

    // 4. TransformList -> TransformPose (both From<Anim<TransformList>> and TransformPose::from_timeline)
    let tf_list = Anim::from_timeline(
        &tl,
        Keyframes::between(
            TransformList::new().rotate(Degrees(0.0)),
            TransformList::new().rotate(Degrees(90.0)),
        ),
    );
    let tf_pose: Anim<TransformPose> = tf_list.into();
    assert_eq!(tf_pose.driven_version(), Some(tl.version()));
    assert_eq!(
        tf_pose.get().resolve(Size::new(100.0, 100.0)),
        TransformList::new().rotate(Degrees(45.0))
    );

    // Mismatched percentage TransformList deferred until `TransformPose::resolve(reference)`.
    let mismatched_from = TransformList::new().translate(Offset::with_fraction(1.0), 0.0);
    let mismatched_to = TransformList::new().rotate(Degrees(90.0));
    let deferred_pose = TransformPose::from_timeline(
        &tl,
        Keyframes::between(mismatched_from.clone(), mismatched_to.clone()),
    );
    let box_size = Size::new(200.0, 100.0);
    assert_eq!(
        deferred_pose.get().resolve(box_size),
        mismatched_from.interpolate_at(&mismatched_to, 0.5, box_size)
    );

    // 5. FilterList
    let filter = Anim::from_timeline(
        &tl,
        Keyframes::between(
            FilterList::new([Filter::Blur(Length::px(0.0))]),
            FilterList::new([Filter::Blur(Length::px(10.0))]),
        ),
    );
    assert_eq!(
        filter.get(),
        FilterList::new([Filter::Blur(Length::px(5.0))])
    );

    // 6. Gradient
    let g1 = Gradient::linear(Direction::To(Side::Right))
        .stop(StopColor::from(Color::BLACK))
        .stop(StopColor::from(Color::WHITE));
    let g2 = Gradient::linear(Direction::To(Side::Bottom))
        .stop(StopColor::from(Color::WHITE))
        .stop(StopColor::from(Color::BLACK));
    let grad = Anim::from_timeline(&tl, Keyframes::between(g1.clone(), g2.clone()));
    let _ = grad.get();

    // 7. BoxShadowList
    let shadow = Anim::from_timeline(
        &tl,
        Keyframes::between(
            BoxShadowList::new([BoxShadow::new(Vector::ZERO, Color::BLACK).with_blur_radius(0.0)]),
            BoxShadowList::new([
                BoxShadow::new(Vector::new(10.0, 20.0), Color::BLACK).with_blur_radius(8.0)
            ]),
        ),
    );
    assert_eq!(shadow.get().shadows()[0].offset(), Vector::new(5.0, 10.0));

    // 8. ClipPath
    let clip = Anim::from_timeline(
        &tl,
        Keyframes::between(
            ClipPath::circle(
                ShapeRadius::Length(LengthPercentage::px(0.0)),
                Position::center(),
            ),
            ClipPath::circle(
                ShapeRadius::Length(LengthPercentage::px(100.0)),
                Position::center(),
            ),
        ),
    );
    let _ = clip.get();

    // 9. MaskList
    let mask = Anim::from_timeline(
        &tl,
        Keyframes::between(
            MaskList::new([MaskLayer::new(MaskSource::Gradient(g1))]),
            MaskList::new([MaskLayer::new(MaskSource::Gradient(g2))]),
        ),
    );
    let _ = mask.get();

    // 10. DecorationLine
    let deco = Anim::from_timeline(
        &tl,
        Keyframes::between(
            DecorationLine::solid(2.0, Color::BLACK),
            DecorationLine::solid(6.0, Color::WHITE),
        ),
    );
    assert!(approx(deco.get().thickness(), 4.0));

    // 11. Corners
    let corners = Anim::from_timeline(
        &tl,
        Keyframes::between(Corners::uniform(0.0, 0.0), Corners::uniform(20.0, 20.0)),
    );
    assert_eq!(corners.get(), Corners::uniform(10.0, 10.0));
}

#[test]
fn progress_and_anim_map_retype_preserve_driven_version_and_tier() {
    use iced_core::Pixels;

    let p = Progress::new(0.0);
    assert_eq!(p.version(), 0);
    assert_eq!(p.tier(), None);
    assert!(!p.set_checked(0.0), "unchanged value must not bump version");
    assert_eq!(p.version(), 0);
    assert!(p.set_checked(0.5));
    assert_eq!(p.version(), 1);

    let driven = Anim::driven(&p, |t| Pixels(t * 100.0));
    let mapped = driven.map(|px| Pixels(px.0 + 10.0));
    let retyped: Anim<f32> = mapped.retype();
    assert_eq!(retyped.get(), 60.0);
    assert_eq!(retyped.driven_version(), Some(1));
    retyped.mark_tier(Tier::Layout);
    assert_eq!(p.tier(), Some(Tier::Layout));
    assert_eq!(retyped.tier(), Some(Tier::Layout));

    let tl = ScrollTimeline::new(ScrollAxis::Block);
    let handle = Anim::on_timeline(&tl, |sample| {
        Pixels(sample.map_or(0.0, |s| s.progress * 50.0))
    });
    let retyped_tl: Anim<f32> = handle.map(|px| Pixels(px.0 * 2.0)).retype();
    assert_eq!(retyped_tl.driven_version(), Some(0));
    retyped_tl.mark_tier(Tier::Paint);
    assert_eq!(tl.tier(), Some(Tier::Paint));
    assert_eq!(retyped_tl.tier(), Some(Tier::Paint));

    tl.update(ScrollMetrics::vertical(250.0, 1000.0, 500.0));
    assert_eq!(retyped_tl.driven_version(), Some(1));
    assert!(approx(retyped_tl.get(), 50.0));

    // Constants and engine tracks have `driven_version() == None`.
    assert_eq!(Anim::constant(1.0_f32).driven_version(), None);
    let m = Motion::new();
    let track_handle = m.set(crate::key!(), 5.0_f32);
    assert_eq!(track_handle.driven_version(), None);
}

#[test]
fn t1_attach_view_cycle_rejection_does_not_leak_registration() {
    let reg = TimelineRegistry::new();
    let rect = Rectangle::new(Point::new(0.0, 400.0), Size::new(100.0, 100.0));

    // Self-reference must not register the name.
    assert!(!reg.attach_view("self", "self", ScrollAxis::Block, rect, ViewInset::ZERO));
    assert!(!reg.contains("self"));

    // Register `card` attached to unregistered forward-referenced `main`.
    assert!(reg.attach_view("card", "main", ScrollAxis::Block, rect, ViewInset::ZERO));
    assert!(reg.contains("card"));
    assert!(!reg.contains("main"));
    let version_before = reg.version();

    // Closing a cycle (`main -> card`) must fail without registering `main` or bumping version.
    assert!(!reg.attach_view("main", "card", ScrollAxis::Block, rect, ViewInset::ZERO));
    assert!(
        !reg.contains("main"),
        "rejected cyclic attach_view must not promote target to a strong registration"
    );
    assert_eq!(reg.version(), version_before);

    // 3-node transitive cycle (`a -> b -> c`, then `c -> a`) must also leave `c` unregistered.
    assert!(reg.attach_view("a", "b", ScrollAxis::Block, rect, ViewInset::ZERO));
    assert!(reg.attach_view("b", "c", ScrollAxis::Block, rect, ViewInset::ZERO));
    assert!(!reg.contains("c"));
    let v_chain = reg.version();
    assert!(!reg.attach_view("c", "a", ScrollAxis::Block, rect, ViewInset::ZERO));
    assert!(!reg.contains("c"));
    assert_eq!(reg.version(), v_chain);
}

#[test]
fn t2_set_subject_with_inset_overrides_handle_inset_on_standalone_and_update_view() {
    let rect = Rectangle::new(Point::new(0.0, 500.0), Size::new(100.0, 100.0));
    let scroll = ScrollMetrics::vertical(225.0, 1500.0, 400.0);

    // Standalone ViewTimeline with builder-level `with_inset(50px)`.
    let view = ViewTimeline::new(ScrollAxis::Block)
        .with_inset(ViewInset::uniform(LengthPercentage::px(50.0)));
    assert!(view.update(ViewMetrics::new(scroll, rect)));
    // With 50px inset: cover_start = 150, cover_end = 550 -> (225 - 150) / 400 = 0.1875.
    assert_sample(
        view.sample(),
        TimelinePhase::Active,
        0.1875,
        0.1875,
        "standalone builder inset",
    );

    // Explicit `set_subject_with_inset(rect, ViewInset::ZERO)` must report changed AND override builder inset.
    assert!(
        view.set_subject_with_inset(rect, ViewInset::ZERO),
        "setting explicit zero inset after default ViewMetrics::new must report changed"
    );
    // With 0px inset: cover_start = 100, cover_end = 600 -> (225 - 100) / 500 = 0.25.
    assert_sample(
        view.sample(),
        TimelinePhase::Active,
        0.25,
        0.25,
        "standalone set_subject_with_inset ZERO overrides builder inset",
    );

    // Subsequent `set_subject` on standalone ViewTimeline preserves the override.
    let moved = Rectangle::new(Point::new(0.0, 525.0), Size::new(100.0, 100.0));
    assert!(view.set_subject(moved));
    // With 0px inset: cover_start = 125, cover_end = 625 -> (225 - 125) / 500 = 0.20.
    assert_sample(
        view.sample(),
        TimelinePhase::Active,
        0.2,
        0.2,
        "standalone set_subject preserves explicit inset override",
    );

    // Explicit `update(...)` clears the override back to the builder inset.
    assert!(view.update(ViewMetrics::new(scroll, rect)));
    assert_sample(
        view.sample(),
        TimelinePhase::Active,
        0.1875,
        0.1875,
        "standalone update restores builder inset precedence",
    );

    // Registry `update_view` + consumer handle with `.with_inset(50px)`.
    let reg = TimelineRegistry::new();
    let reg_view = reg
        .view("card", ScrollAxis::Block)
        .with_inset(ViewInset::uniform(LengthPercentage::px(50.0)));
    assert!(reg.update_view("card", ViewMetrics::new(scroll, rect)));
    assert_sample(
        reg_view.sample(),
        TimelinePhase::Active,
        0.1875,
        0.1875,
        "registry update_view builder inset",
    );
    assert!(reg_view.set_subject_with_inset(rect, ViewInset::ZERO));
    assert_sample(
        reg_view.sample(),
        TimelinePhase::Active,
        0.25,
        0.25,
        "registry update_view set_subject_with_inset overrides builder inset",
    );
}

#[test]
fn t3_from_scroller_set_subject_preserves_explicit_inset() {
    let scroller = ScrollTimeline::new(ScrollAxis::Block);
    assert!(scroller.update(ScrollMetrics::vertical(225.0, 1500.0, 400.0)));

    let view = ViewTimeline::from_scroller(&scroller, ScrollAxis::Block)
        .with_inset(ViewInset::uniform(LengthPercentage::px(50.0)));
    let rect1 = Rectangle::new(Point::new(0.0, 500.0), Size::new(100.0, 100.0));
    let rect2 = Rectangle::new(Point::new(0.0, 525.0), Size::new(100.0, 100.0));

    // Override builder 50px inset with explicit ZERO inset.
    assert!(view.set_subject_with_inset(rect1, ViewInset::ZERO));
    assert_sample(
        view.sample(),
        TimelinePhase::Active,
        0.25,
        0.25,
        "from_scroller explicit zero inset",
    );

    // Updating subject geometry with `set_subject` must preserve the explicit ZERO inset.
    assert!(view.set_subject(rect2));
    // With 0px inset: cover_start = 125, cover_end = 625 -> (225 - 125) / 500 = 0.20.
    // (If wiped back to 50px inset, it would yield (225 - 175) / 400 = 0.125.)
    assert_sample(
        view.sample(),
        TimelinePhase::Active,
        0.2,
        0.2,
        "from_scroller set_subject preserves explicit inset",
    );

    // Clearing the subject and re-attaching with `set_subject` restores the builder inset.
    assert!(view.clear_subject());
    assert!(view.set_subject(rect1));
    assert_sample(
        view.sample(),
        TimelinePhase::Active,
        0.1875,
        0.1875,
        "from_scroller clear_subject resets to builder inset",
    );
}

#[test]
fn scroll_timeline_fractional_scroll_ranges_reach_exact_100_percent() {
    let pairs: [(f32, f32, &str); 10] = [
        (500.3, 200.0, "frac < 0.5 (500.3 - 200.0)"),
        (500.5, 200.0, "frac == 0.5 (500.5 - 200.0)"),
        (500.7, 200.0, "frac > 0.5 (500.7 - 200.0)"),
        (200.25, 200.0, "sub-pixel 0.25"),
        (200.4, 200.0, "sub-pixel 0.4"),
        (500.99, 200.0, "near-integer 0.99"),
        // f32 subtraction rounds down relative to exact f64 difference.
        (1000.3, 200.1, "f32 round-down (1000.3 - 200.1)"),
        // f32 subtraction rounds up relative to exact f64 difference.
        (1000.0, 0.1, "f32 round-up (1000.0 - 0.1)"),
        (1000.1, 100.3, "f32 round-up (1000.1 - 100.3)"),
        (250.3, 100.1, "f32 round-up (250.3 - 100.1)"),
    ];

    let axes = [
        ScrollAxis::Block,
        ScrollAxis::Y,
        ScrollAxis::Inline,
        ScrollAxis::X,
    ];
    let ranges = [
        ("normal 0%..=100%", AnimationRange::normal()),
        (
            "custom 20%..=100%",
            AnimationRange::offsets(
                LengthPercentage::fraction(0.2),
                LengthPercentage::fraction(1.0),
            ),
        ),
    ];

    let kf = Keyframes::between(10.0_f32, 110.0);
    let base = -99.0_f32;

    for (content, viewport, label) in pairs {
        let max_scroll = content - viewport;
        assert!(max_scroll > 0.0, "{label}: expected positive scroll range");

        for axis in axes {
            let metrics = if axis.is_vertical() {
                ScrollMetrics::vertical(max_scroll, content, viewport)
            } else {
                ScrollMetrics::horizontal(max_scroll, content, viewport)
            };

            for (range_label, range) in &ranges {
                let tl = ScrollTimeline::new(axis).with_range(range.clone());
                tl.update(metrics);

                let sample = tl.sample().unwrap_or_else(|| {
                    panic!("{label} [{axis:?} {range_label}]: expected active sample")
                });
                assert_eq!(
                    sample.phase,
                    TimelinePhase::Active,
                    "{label} [{axis:?} {range_label}]: max_scroll must remain Active, not overshoot to After"
                );
                assert_eq!(
                    sample.progress, 1.0,
                    "{label} [{axis:?} {range_label}]: progress must reach exact 1.0"
                );
                assert_eq!(
                    sample.raw_progress, 1.0,
                    "{label} [{axis:?} {range_label}]: raw_progress must reach exact 1.0"
                );

                // Default `Anim::from_timeline` (`Fill::Both`) reaches 100%.
                let fill_both = Anim::from_timeline(&tl, kf.clone());
                assert_eq!(
                    fill_both.get(),
                    110.0,
                    "{label} [{axis:?} {range_label}]: Fill::Both must reach end"
                );

                // CSS default `Fill::None` must evaluate the 100% keyframe, not revert to `base`.
                let fill_none =
                    Anim::from_timeline_with(&tl, kf.clone(), base, TimelineOptions::default());
                assert_eq!(
                    fill_none.get(),
                    110.0,
                    "{label} [{axis:?} {range_label}]: Fill::None must evaluate 100% keyframe, not base"
                );

                // `STEP_END` only flips to the end value at exact `progress == 1.0`.
                let step_end = Anim::from_timeline_with(
                    &tl,
                    kf.clone(),
                    base,
                    TimelineOptions::default().with_timing(TimingFunction::STEP_END),
                );
                assert_eq!(
                    step_end.get(),
                    110.0,
                    "{label} [{axis:?} {range_label}]: STEP_END must jump to end at 100%"
                );

                // Multi-iteration `Repeat` with `STEP_END` and `Fill::None` requires exact `1.0`.
                let multi_repeat = Anim::from_timeline_with(
                    &tl,
                    kf.clone(),
                    base,
                    TimelineOptions::default()
                        .with_repeat(Repeat::iterations(3.0))
                        .with_timing(TimingFunction::STEP_END),
                );
                assert_eq!(
                    multi_repeat.get(),
                    110.0,
                    "{label} [{axis:?} {range_label}]: multi-iteration STEP_END must reach end"
                );
            }
        }
    }
}

#[test]
fn view_timeline_fractional_scroll_ranges_standalone_and_from_scroller() {
    let kf = Keyframes::between(10.0_f32, 110.0);
    let base = -99.0_f32;

    // Standalone view timeline on a fractional scroll range (500.3 - 200.0 = 300.3).
    // Place the 100 px subject so its trailing edge sits at `max_scroll` (`cover_end == max_scroll`).
    let content = 500.3_f32;
    let viewport = 200.0_f32;
    let max_scroll = content - viewport;
    let subj_h = 100.0_f32;
    let subject = Rectangle::new(
        Point::new(0.0, max_scroll - subj_h),
        Size::new(100.0, subj_h),
    );

    let standalone = ViewTimeline::new(ScrollAxis::Block);
    standalone.update(ViewMetrics::new(
        ScrollMetrics::vertical(max_scroll, content, viewport),
        subject,
    ));
    let sample = standalone.sample().expect("standalone active");
    assert_eq!(sample.phase, TimelinePhase::Active);
    assert_eq!(sample.progress, 1.0);
    let anim = Anim::from_timeline_with(&standalone, kf.clone(), base, TimelineOptions::default());
    assert_eq!(anim.get(), 110.0);

    // Attached `ViewTimeline::from_scroller` sharing fractional-range scrollers.
    for (c, v) in [(500.3_f32, 200.0_f32), (1000.0_f32, 0.1_f32)] {
        let max_s = c - v;
        let scroller = ScrollTimeline::new(ScrollAxis::Block);
        let attached = ViewTimeline::from_scroller(&scroller, ScrollAxis::Block);
        attached.set_subject(Rectangle::new(
            Point::new(0.0, max_s - subj_h),
            Size::new(100.0, subj_h),
        ));
        scroller.update(ScrollMetrics::vertical(max_s, c, v));

        let s_sample = scroller.sample().expect("scroller active");
        assert_eq!(s_sample.phase, TimelinePhase::Active);
        assert_eq!(s_sample.progress, 1.0);

        let v_sample = attached.sample().expect("attached view active");
        assert_eq!(v_sample.phase, TimelinePhase::Active);
        assert_eq!(v_sample.progress, 1.0);
        let attached_anim =
            Anim::from_timeline_with(&attached, kf.clone(), base, TimelineOptions::default());
        assert_eq!(attached_anim.get(), 110.0);
    }
}
