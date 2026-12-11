//! Gradients animated leaf by leaf.
#![allow(clippy::many_single_char_names)] // gradients a, b, c; motion m, key k

use std::borrow::Borrow;
use std::sync::Arc;
use std::time::Duration;

use iced_core::time::Instant;
use iced_core::{Color, Degrees, Size};

use super::*;
use crate::color::{Component, PolarSpace, RectangularSpace};
use crate::gradient::{Encoding, Extent, Side};
use crate::spring::{Spring, SpringParams};
use crate::structured::{ColorAnimation, Shared};
use crate::testing::FrameClock;
use crate::{Motion, Repeat, TimingFunction, key};

fn spring(bounce: f32, millis: u64) -> Curve {
    Curve::spring(SpringParams::new(bounce, Duration::from_millis(millis)))
}

fn rgb(r: f32, g: f32, b: f32) -> Color {
    Color::from_rgb(r, g, b)
}

fn linear(angle: f32, a: Color, b: Color) -> Gradient {
    Gradient::linear(Degrees(angle)).stop(a).stop(b)
}

fn radial(a: Color, b: Color) -> Gradient {
    Gradient::radial(RadialShape::circle(CircleSize::Extent(
        Extent::FarthestCorner,
    )))
    .stop(a)
    .stop(b)
}

fn conic(a: Color, b: Color) -> Gradient {
    Gradient::conic(Degrees(0.0), Position::center())
        .stop(a)
        .stop(b)
}

fn animate(
    m: &Motion,
    k: MotionKey,
    curve: impl Borrow<Curve>,
    g: &Gradient,
) -> (Anim<GradientMix>, Arc<Shared<Animated>>) {
    m.structured(
        k,
        curve.borrow(),
        Animated {
            gradient: g.clone(),
            options: GradientAnimation::default(),
        },
    )
}

fn single(mix: &GradientMix) -> &Gradient {
    mix.as_single().expect("one term")
}

fn stop_color(g: &Gradient, index: usize) -> StopColor {
    g.items()
        .iter()
        .filter_map(|item| match item {
            Item::Stop { color, .. } => Some(*color),
            Item::Hint(_) => None,
        })
        .nth(index)
        .expect("a stop")
}

fn value(c: Component) -> f32 {
    match c {
        Component::Value(v) => v,
        Component::Missing => f32::NAN,
    }
}

fn angle_of(g: &Gradient) -> f32 {
    match g.shape() {
        Shape::Linear(Direction::Angle(a)) => a.0,
        other => panic!("{other:?}"),
    }
}

/// The display as (gradient, weight) with snapshots flattened and equal
/// gradients merged.
fn flat(mix: &GradientMix) -> Vec<(Gradient, f32)> {
    let mut out: Vec<(Gradient, f32)> = Vec::new();
    let mut add = |g: &Gradient, w: f32| {
        if let Some(entry) = out.iter_mut().find(|(e, _)| e == g) {
            entry.1 += w;
        } else {
            out.push((g.clone(), w));
        }
    };
    for (w, term) in mix.terms() {
        match term {
            MixTerm::Gradient(g) => add(g, *w),
            MixTerm::Snapshot(s) => {
                for (inner, g) in s.terms() {
                    add(g, w * inner);
                }
            }
        }
    }
    out
}

fn weight_of(display: &[(Gradient, f32)], g: &Gradient) -> f32 {
    display
        .iter()
        .find(|(e, _)| e == g)
        .map_or(0.0, |(_, w)| *w)
}

/// §7.4: two linear gradients with as many stops interpolate: the angle
/// and colours move, and at rest it is the target exactly.
#[test]
fn corresponding_gradients_move_leaf_by_leaf_and_rest_exactly() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 300);
    let a = linear(0.0, rgb(1.0, 0.0, 0.0), rgb(0.0, 0.0, 1.0));
    let b = linear(90.0, rgb(0.0, 1.0, 0.0), rgb(1.0, 1.0, 1.0));
    let _ = m.to(k, &curve, a);
    let handle = m.to(k, &curve, b.clone());
    let _ = clock.run(6);
    let mid = handle.get();
    let mid = single(&mid);
    assert!((1.0..89.0).contains(&angle_of(mid)), "{mid:?}");
    let _ = clock.run_until_settled();
    let _ = m.to(k, &curve, b.clone());
    assert_eq!(single(&handle.get()), &b);
    // A keyword pair more than 180° apart turns the short way (§7.4).
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let left = Gradient::linear(Side::Left)
        .stop(Color::BLACK)
        .stop(Color::WHITE);
    let top = Gradient::linear(Side::Top)
        .stop(Color::BLACK)
        .stop(Color::WHITE);
    let _ = m.to(k, &curve, left);
    let _ = clock.run(1);
    let handle = m.to(k, &curve, top);
    let _ = clock.run(5);
    let turning = angle_of(single(&handle.get()));
    assert!(
        (270.0..360.0).contains(&turning),
        "a quarter turn clockwise: {turning}"
    );
}

/// The default: a legacy pair moves in gamma-encoded sRGB, each
/// premultiplied component an independent spring.
#[test]
fn legacy_stop_colours_move_in_srgb_as_independent_springs() {
    let params = SpringParams::new(0.3, Duration::from_millis(300));
    let curve = Curve::spring(params);
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let a = linear(0.0, rgb(1.0, 0.0, 0.0), Color::BLACK);
    let b = linear(0.0, rgb(0.0, 0.5, 1.0), Color::BLACK);
    let _ = m.to(k, &curve, a);
    let _ = clock.run(1);
    let handle = m.to(k, &curve, b);
    let mut springs = [(1.0, 0.0), (0.0, 0.5), (0.0, 1.0)].map(|(from, to)| {
        let mut s = Spring::new(params, from);
        s.set_target(to);
        s
    });
    let dt = crate::testing::FRAME.as_secs_f32();
    for _ in 0..40 {
        let _ = clock.run(1);
        for s in &mut springs {
            s.tick(dt);
            if s.is_settled() {
                s.snap();
            }
        }
        let shown = handle.get();
        let color = stop_color(single(&shown), 0);
        assert_eq!(color.space(), ColorSpace::Srgb);
        for (i, s) in springs.iter().enumerate() {
            // Used values clamp into the legacy range; the springs do not.
            let expected = s.position().clamp(0.0, 1.0);
            let drawn = value(color.components()[i]);
            assert!(
                (drawn - expected).abs() < 1e-5,
                "{i}: {drawn} vs {expected}"
            );
        }
    }
}

/// The default otherwise: Oklab, rectangular.
#[test]
fn a_non_legacy_pair_moves_in_oklab() {
    let params = SpringParams::new(0.0, Duration::from_millis(300));
    let curve = Curve::spring(params);
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let method = Interpolation::Rectangular(RectangularSpace::Oklab);
    let lab = |l: f32, a: f32, b: f32| {
        StopColor::new(
            ColorSpace::Oklab,
            [
                Component::Value(l),
                Component::Value(a),
                Component::Value(b),
            ],
            Component::Value(1.0),
        )
        .unwrap()
    };
    let start = Gradient::linear(Degrees(0.0))
        .stop(lab(0.2, 0.1, 0.0))
        .stop(Color::BLACK)
        .with_interpolation(method);
    let end = Gradient::linear(Degrees(0.0))
        .stop(lab(0.8, -0.1, 0.1))
        .stop(Color::BLACK)
        .with_interpolation(method);
    let _ = m.to(k, &curve, start);
    let _ = clock.run(1);
    let handle = m.to(k, &curve, end);
    let mut springs = [(0.2, 0.8), (0.1, -0.1), (0.0, 0.1)].map(|(from, to)| {
        let mut s = Spring::new(params, from);
        s.set_target(to);
        s
    });
    let dt = crate::testing::FRAME.as_secs_f32();
    for _ in 0..30 {
        let _ = clock.run(1);
        for s in &mut springs {
            s.tick(dt);
            if s.is_settled() {
                s.snap();
            }
        }
        let shown = handle.get();
        let Some(g) = shown.as_single() else { continue };
        let color = stop_color(g, 0);
        assert_eq!(color.space(), ColorSpace::Oklab);
        for (i, s) in springs.iter().enumerate() {
            let drawn = value(color.components()[i]);
            assert!(
                (drawn - s.position()).abs() < 1e-4,
                "{i}: {drawn} vs {}",
                s.position()
            );
        }
    }
}

/// §7.4 / §7.1: a different function cross-fades; the weights are
/// continuous across the retarget and it rests as the target alone.
#[test]
fn different_functions_cross_fade_and_rest_as_the_target() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 300);
    let a = linear(0.0, rgb(1.0, 0.0, 0.0), Color::BLACK);
    let b = radial(rgb(0.0, 1.0, 0.0), Color::WHITE);
    let _ = m.to(k, &curve, a.clone());
    let _ = clock.run(1);
    let handle = m.to(k, &curve, b.clone());
    let at_retarget = flat(&handle.get());
    assert_eq!(
        at_retarget,
        vec![(a.clone(), 1.0)],
        "continuous: nothing of b yet"
    );
    let _ = clock.run(8);
    let mid = flat(&handle.get());
    let (wa, wb) = (weight_of(&mid, &a), weight_of(&mid, &b));
    assert!(
        wa > 0.0 && wb > 0.0 && (wa + wb - 1.0).abs() < 1e-6,
        "{mid:?}"
    );
    let _ = clock.run_until_settled();
    let (handle, shared) = animate(&m, k, &curve, &b);
    assert_eq!(single(&handle.get()), &b);
    assert_eq!(shared.published.load().state.term_count(), 1);
}

/// The weight springs unclamped; the blend shows it clamped and
/// holds still while it is beyond; settlement follows the spring.
#[test]
fn an_overshooting_weight_holds_the_blend_but_not_settlement() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.7, 400);
    let a = linear(0.0, rgb(1.0, 0.0, 0.0), Color::BLACK);
    let b = conic(rgb(0.0, 1.0, 0.0), Color::WHITE);
    let _ = animate(&m, k, &curve, &a);
    let _ = clock.run(1);
    let (handle, shared) = animate(&m, k, &curve, &b);
    let mut pinned = 0;
    for _ in 0..120 {
        let _ = clock.run(1);
        let leaves = shared.published.load().state.weight_leaves();
        let new = shared.leaf(*leaves.last().unwrap()).0;
        if new > 1.0 {
            pinned += 1;
            assert_eq!(single(&handle.get()), &b, "pinned at 1: b alone");
            assert!(
                handle.is_animating(),
                "not settled while the spring is beyond 1"
            );
        }
    }
    assert!(pinned > 0, "bounce 0.7 overshoots");
}

/// 200 retargets, each inside a clipped interval: the display is
/// continuous in weight and in velocity, and the terms stay bounded.
#[test]
fn retargeting_while_clipped_is_continuous_and_bounded() {
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let curve = spring(0.7, 300);
    let shapes = [
        linear(10.0, rgb(1.0, 0.0, 0.0), Color::BLACK),
        radial(rgb(0.0, 1.0, 0.0), Color::WHITE),
        conic(rgb(0.0, 0.0, 1.0), Color::BLACK),
        linear(10.0, rgb(1.0, 1.0, 0.0), Color::BLACK).stop(Color::WHITE),
    ];
    let mut now = epoch;
    let h = Duration::from_micros(50);
    let (mut handle, mut shared) = animate(&m, k, &curve, &shapes[0]);
    let _ = m.tick(now);
    let mut retargets = 0;
    let mut frames = 0;
    while retargets < 200 {
        frames += 1;
        assert!(frames < 200_000, "clipped intervals keep coming");
        now += Duration::from_millis(4);
        let _ = m.tick(now);
        let leaves = shared.published.load().state.weight_leaves();
        let clipped = leaves
            .iter()
            .any(|leaf| !(0.0..=1.0).contains(&shared.leaf(*leaf).0));
        if !clipped {
            if !handle.is_animating() {
                // Start the next cross-fade so that it can overshoot.
                let next = &shapes[(retargets + 1) % shapes.len()];
                (handle, shared) = animate(&m, k, &curve, next);
                retargets += 1;
            }
            continue;
        }
        let before = flat(&handle.get());
        now += h;
        let _ = m.tick(now);
        let here = flat(&handle.get());
        let next = &shapes[(retargets + 1) % shapes.len()];
        let (new_handle, new_shared) = animate(&m, k, &curve, next);
        let after_retarget = flat(&new_handle.get());
        for (g, w) in &here {
            let after = weight_of(&after_retarget, g);
            assert!((after - w).abs() < 1e-6, "position: {w} then {after}");
        }
        now += h;
        let _ = m.tick(now);
        let later = flat(&new_handle.get());
        let hs = h.as_secs_f32();
        for (g, w) in &here {
            let v0 = (w - weight_of(&before, g)) / hs;
            let v1 = (weight_of(&later, g) - w) / hs;
            // The step either side differs by the acceleration's share
            // (ω² h ≈ 0.02 at 300 ms) and f32 rounding.
            assert!(
                (v1 - v0).abs() < 0.04 * v0.abs().max(1.0),
                "velocity: {v0} then {v1}"
            );
        }
        handle = new_handle;
        shared = new_shared;
        retargets += 1;
        assert!(shared.published.load().state.term_count() <= MAX_TERMS);
    }
}

/// §7.4's px/% switch happens once, at the first frame at or after
/// the timeline's middle, whatever the frame steps.
#[test]
fn a_unit_mix_switches_once_at_the_timelines_middle() {
    let a = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, LineOffset::fraction(0.0))
        .stop_at(Color::WHITE, LineOffset::fraction(1.0));
    let b = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(Color::WHITE, 100.0);
    let curve = spring(0.0, 250);
    let switch = Duration::from_millis(125);
    let steps: [&[f32]; 5] = [
        &[1.0],
        &[7.0],
        &[16.7],
        &[33.0],
        &[5.0, 40.0, 12.5, 3.0, 61.0],
    ];
    for pattern in steps {
        let m = Motion::new();
        // Declarations are stamped at the first frame: what follows is
        // timed from it, however long building the gradients takes.
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let k = key!();
        // The retarget's timeline starts at the frame after it (the
        // engine's clock restarts there).
        let _ = animate(&m, k, &curve, &a);
        let (handle, _) = animate(&m, k, &curve, &b);
        let start = epoch;
        let _ = m.tick(start);
        let mut now = start;
        let mut first = None;
        let mut switches = 0;
        let mut shown_b = false;
        for step in pattern.iter().cycle().take(400) {
            now += Duration::from_secs_f32(step / 1000.0);
            let _ = m.tick(now);
            let is_b = single(&handle.get()) == &b;
            if is_b != shown_b {
                switches += 1;
                shown_b = is_b;
                if first.is_none() {
                    first = Some(now - start);
                }
            }
        }
        let first = first.expect("switches");
        assert_eq!(switches, 1, "{pattern:?}");
        assert!(first >= switch, "{pattern:?}: {first:?}");
        let longest = Duration::from_secs_f32(pattern.iter().copied().fold(0.0, f32::max) / 1000.0);
        let previous = first.saturating_sub(longest);
        assert!(
            previous < switch,
            "{pattern:?}: the first frame past the middle: {first:?}"
        );
    }
    // A frame exactly at the middle shows the target (62.5 ms steps, exact).
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(&m, k, &curve, &a);
    let (handle, _) = animate(&m, k, &curve, &b);
    let start = epoch;
    let _ = m.tick(start);
    let _ = m.tick(start + Duration::from_micros(62_500));
    assert_eq!(single(&handle.get()), &a);
    let _ = m.tick(start + Duration::from_millis(125));
    assert_eq!(
        single(&handle.get()),
        &b,
        "exactly at the middle: the target"
    );
}

/// Reversal before the switch needs none; after it, a new one.
#[test]
fn reversing_before_the_switch_never_switches() {
    let a = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, LineOffset::fraction(0.0))
        .stop_at(Color::WHITE, LineOffset::fraction(1.0));
    let b = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(Color::WHITE, 100.0);
    let curve = spring(0.0, 250);
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(&m, k, &curve, &a);
    let start = epoch;
    let _ = m.tick(start);
    let _ = animate(&m, k, &curve, &b);
    let _ = m.tick(start);
    let _ = m.tick(start + Duration::from_millis(50));
    let (handle, _) = animate(&m, k, &curve, &a);
    for i in 1..40 {
        let _ = m.tick(start + Duration::from_millis(50 + 16 * i));
        assert_eq!(single(&handle.get()), &a);
    }
    // After the switch, back again: a new switch, on a new timeline.
    let (handle, _) = animate(&m, k, &curve, &b);
    let t = start + Duration::from_millis(50 + 16 * 40);
    let _ = m.tick(t);
    let _ = m.tick(t + Duration::from_millis(60));
    let _ = m.tick(t + Duration::from_millis(120));
    let _ = m.tick(t + Duration::from_millis(130));
    assert_eq!(single(&handle.get()), &b);
    let (handle, _) = animate(&m, k, &curve, &a);
    let _ = m.tick(t + Duration::from_millis(140));
    assert_eq!(
        single(&handle.get()),
        &b,
        "what was shown, until the new middle"
    );
    let _ = m.tick(t + Duration::from_millis(200));
    let _ = m.tick(t + Duration::from_millis(266));
    assert_eq!(single(&handle.get()), &a);
}

#[test]
fn interrupted_switch_eases_from_the_displayed_gradient() {
    let make = |angle, end| {
        Gradient::linear(Degrees(angle))
            .stop(Color::BLACK)
            .stop_at(Color::WHITE, end)
    };
    let pixels = make(0.0, LineOffset::from(LengthPercentage::px(10.0)));
    let percent = make(90.0, LineOffset::fraction(1.0));
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
    for (frames, shown, target) in [
        (
            3,
            &pixels,
            make(60.0, LineOffset::from(LengthPercentage::px(20.0))),
        ),
        (9, &percent, make(150.0, LineOffset::fraction(0.5))),
    ] {
        let motion = Motion::new();
        let mut clock = FrameClock::new(&motion);
        let key = key!();
        let control = key!();
        let handle = motion.to(key, &curve, pixels.clone());
        let expected = motion.to(control, &curve, shown.clone());
        let _ = clock.run(1);
        let _ = motion.to(key, &curve, percent.clone());
        let _ = clock.run(frames);
        assert_eq!(single(&handle.get()), shown);
        let _ = motion.to(key, &curve, target.clone());
        let _ = motion.to(control, &curve, target.clone());
        let _ = clock.run(3);
        assert!(angle_of(single(&handle.get())) > angle_of(shown));
        assert_eq!(single(&handle.get()), single(&expected.get()));
        let _ = clock.run_until_settled();
        assert_eq!(single(&handle.get()), &target);
    }
}

#[test]
fn interrupted_switch_crossfades_from_displayed_repeating_cycle() {
    let make = |count, offset: LineOffset| {
        Gradient::linear(Degrees(0.0))
            .with_items((0..count).map(|_| Item::Stop {
                color: Color::BLACK.into(),
                at: Some(offset.clone()),
            }))
            .with_repeating(true)
    };
    // The displayed and new cycles exceed MAX_ITEMS when expanded together.
    // The pending two-stop cycle could correspond to either one.
    let shown = make(256, LineOffset::from(LengthPercentage::px(10.0)));
    let pending = make(2, LineOffset::fraction(1.0));
    let target = make(257, LineOffset::from(LengthPercentage::px(20.0)));
    let motion = Motion::new();
    let mut clock = FrameClock::new(&motion);
    let key = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
    let handle = motion.to(key, &curve, shown.clone());
    let _ = clock.run(1);
    let _ = motion.to(key, &curve, pending);
    let _ = clock.run(3);
    let _ = motion.to(key, &curve, target.clone());
    let _ = clock.run(6);
    let terms = flat(&handle.get());
    assert_eq!(terms.len(), 2);
    assert_eq!(terms[0].0, shown);
    assert_eq!(terms[1].0, target);
    assert!(
        terms
            .iter()
            .all(|(_, weight)| *weight > 0.0 && *weight < 1.0)
    );
}

/// Mixed-unit placement stays authored through a discrete switch. Its
/// prefix maxima depend on the box size and need no animation leaves.
#[test]
fn long_mixed_stop_lists_switch_without_materialising_prefix_maxima() {
    const COUNT: usize = 160;
    let make = |offset: f32| {
        let items = (0..COUNT).flat_map(|i| {
            let color = if i % 2 == 0 {
                Color::BLACK
            } else {
                Color::WHITE
            };
            let at = match i % 5 {
                0 => None,
                1 | 3 => Some(LineOffset::fraction(i as f32 / COUNT as f32)),
                _ => Some(LineOffset::from(LengthPercentage::px(i as f32 + offset))),
            };
            let hint = (i % 7 == 0 && i + 1 < COUNT)
                .then(|| Item::Hint(LineOffset::from(LengthPercentage::px(i as f32 + 0.5))));
            std::iter::once(Item::Stop {
                color: color.into(),
                at,
            })
            .chain(hint)
        });
        Gradient::linear(Side::Right).with_items(items)
    };
    let (a, b) = (make(0.0), make(10.0));
    let motion = Motion::new();
    let mut clock = FrameClock::new(&motion);
    let key = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
    let handle = motion.to(key, &curve, a.clone());
    assert!(motion.track_count() <= 5 * COUNT);
    let _ = clock.run(1);
    let _ = motion.to(key, &curve, b.clone());
    let _ = clock.run(3);
    assert_eq!(single(&handle.get()), &a);
    assert_eq!(single(&handle.target()), &b);
    let _ = clock.run(8);
    let mix = handle.get();
    let shown = single(&mix);
    for width in [50.0, 500.0] {
        let size = Size::new(width, 100.0);
        assert_eq!(
            shown.resolve(size).unwrap().segments(),
            b.resolve(size).unwrap().segments()
        );
    }
    assert!(motion.track_count() <= 10 * COUNT);
}

/// Under an ease, CSS's threshold on the curve's own progress — an
/// overshooting easing switches as often as it crosses 0.5.
#[test]
fn an_ease_switches_on_its_own_progress() {
    // Crosses 0.5 three times.
    fn wavy(p: f32) -> f32 {
        p + 0.4 * (3.0 * std::f32::consts::PI * p).sin()
    }
    let a = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, LineOffset::fraction(0.0))
        .stop_at(Color::WHITE, LineOffset::fraction(1.0));
    let b = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(Color::WHITE, 100.0);
    // `wavy` as CSS `linear()`, finely sampled (its crossings of 0.5 kept).
    let wavy = TimingFunction::linear((0..=200).map(|i| (None, wavy(i as f32 / 200.0))))
        .expect("finite stops");
    let curve = Curve::ease(wavy.clone(), Duration::from_millis(1000));
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(&m, k, &curve, &a);
    let start = epoch;
    let _ = m.tick(start);
    let (handle, _) = animate(&m, k, &curve, &b);
    let _ = m.tick(start);
    let (mut shown_b, mut switches, mut crossings, mut above) = (false, 0, 0, false);
    for i in 1..=200 {
        let _ = m.tick(start + Duration::from_millis(5 * i));
        let p = wavy.value((5 * i) as f32 / 1000.0, false);
        if (p >= 0.5) != above {
            crossings += 1;
            above = p >= 0.5;
        }
        let is_b = single(&handle.get()) == &b;
        if is_b != shown_b {
            switches += 1;
            shown_b = is_b;
        }
    }
    assert!(crossings >= 3);
    assert_eq!(switches, crossings);
}

/// §7.4: repeating gradients correspond whatever their counts, through
/// the common cycle (lcm), materialised; at rest it is the target again.
#[test]
fn repeating_gradients_meet_in_their_common_cycle() {
    let a = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(Color::WHITE, 10.0)
        .with_repeating(true);
    let b = Gradient::linear(Degrees(0.0))
        .stop_at(rgb(1.0, 0.0, 0.0), 0.0)
        .stop_at(rgb(0.0, 1.0, 0.0), 6.0)
        .stop_at(rgb(0.0, 0.0, 1.0), 12.0)
        .with_repeating(true);
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 300);
    let _ = animate(&m, k, &curve, &a);
    let _ = clock.run(1);
    let (handle, shared) = animate(&m, k, &curve, &b);
    assert_eq!(
        shared.published.load().state.term_count(),
        1,
        "no cross-fade"
    );
    assert_eq!(shared.published.load().state.stop_count(), 6, "lcm(2, 3)");
    // Unchanged at the retarget: the materialised cycle draws as `a`.
    let shown = handle.get();
    let resolved_a = a.resolve(Size::new(100.0, 10.0)).unwrap();
    let resolved = single(&shown).resolve(Size::new(100.0, 10.0)).unwrap();
    for t in [0.0, 3.0, 7.5, 13.0, 27.0, 55.0] {
        let (x, y) = (
            resolved.sample(t, Encoding::Linear),
            resolved_a.sample(t, Encoding::Linear),
        );
        for c in 0..4 {
            assert!((x[c] - y[c]).abs() < 1e-5, "{t}: {x:?} vs {y:?}");
        }
    }
    let _ = clock.run_until_settled();
    let (handle, shared) = animate(&m, k, &curve, &b);
    assert_eq!(single(&handle.get()), &b);
    assert_eq!(
        shared.published.load().state.stop_count(),
        3,
        "the cycle is gone at rest"
    );
}

// ---- opt-in polar stop animation ---------------------------------------

fn oklch(l: f32, c: f32, h: Component) -> StopColor {
    StopColor::new(
        ColorSpace::Oklch,
        [Component::Value(l), Component::Value(c), h],
        Component::Value(1.0),
    )
    .unwrap()
}

fn polar_options(method: HueMethod) -> GradientAnimation {
    GradientAnimation {
        stops: ColorAnimation::In(Interpolation::Polar(PolarSpace::Oklch, method)),
        ..GradientAnimation::default()
    }
}

fn hue_gradient(c: StopColor) -> Gradient {
    Gradient::linear(Degrees(0.0))
        .stop(c)
        .stop(Color::BLACK)
        .with_interpolation(Interpolation::Rectangular(RectangularSpace::Oklab))
}

fn hue_target(method: HueMethod, from: f32, to: f32) -> f32 {
    hue_target_with(method, from, to, 0.5)
}

/// As [`hue_target`], to a colour of another lightness: a target that
/// differs even when its hue does not.
fn hue_target_lightness(method: HueMethod, from: f32, to: f32) -> f32 {
    hue_target_with(method, from, to, 0.6)
}

/// Where the hue leaf of stop 0 is headed after retargeting from `from`
/// to `to` under `method`.
fn hue_target_with(method: HueMethod, from: f32, to: f32, lightness: f32) -> f32 {
    let m = Motion::new();
    let k = key!();
    let curve = spring(0.0, 300);
    let options = polar_options(method);
    let _ = m.to_with(
        k,
        &curve,
        hue_gradient(oklch(0.5, 0.1, Component::Value(from))),
        options.clone(),
    );
    let (_, shared) = m.structured(
        k,
        &curve,
        Animated {
            gradient: hue_gradient(oklch(lightness, 0.1, Component::Value(to))),
            options,
        },
    );
    let leaf = shared.published.load().state.hue_leaf(0).unwrap();
    let published = shared.published.load();
    let track = published.tracks[leaf as usize].as_ref().unwrap();
    let mut out = [0.0];
    track.target_into(&mut out);
    out[0]
}

#[test]
fn hue_methods_unwrap_against_the_current_position() {
    use HueMethod::{Decreasing, Increasing, Longer, Shorter};
    assert_eq!(hue_target(Shorter, 10.0, 350.0), -10.0);
    assert_eq!(hue_target(Shorter, 0.0, 180.0), 180.0, "the tie, as is");
    assert_eq!(hue_target(Longer, 10.0, 350.0), 350.0);
    assert_eq!(
        hue_target_lightness(Longer, 30.0, 30.0) - 30.0,
        360.0,
        "equal hues: a full turn"
    );
    assert_eq!(hue_target(Increasing, 350.0, 10.0), 370.0);
    assert_eq!(hue_target(Decreasing, 10.0, 350.0), -10.0);
}

/// A retarget mid-flight keeps the hue's velocity; the new target is
/// unwrapped against where the hue is now, not where it started.
#[test]
fn a_hue_retarget_keeps_its_velocity() {
    for method in [
        HueMethod::Shorter,
        HueMethod::Longer,
        HueMethod::Increasing,
        HueMethod::Decreasing,
    ] {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = spring(0.2, 400);
        let options = polar_options(method);
        let _ = m.to_with(
            k,
            &curve,
            hue_gradient(oklch(0.5, 0.1, Component::Value(20.0))),
            options.clone(),
        );
        let _ = clock.run(1);
        let (_, shared) = m.structured(
            k,
            &curve,
            Animated {
                gradient: hue_gradient(oklch(0.5, 0.1, Component::Value(100.0))),
                options: options.clone(),
            },
        );
        let _ = clock.run(5);
        let leaf = shared.published.load().state.hue_leaf(0).unwrap();
        let (position, velocity) = shared.leaf(leaf);
        let (_, after) = m.structured(
            k,
            &curve,
            Animated {
                gradient: hue_gradient(oklch(0.5, 0.1, Component::Value(200.0))),
                options,
            },
        );
        let (p2, v2) = after.leaf(leaf);
        assert_eq!((p2, v2), (position, velocity), "{method:?}");
    }
}

/// Bouncy springs overshoot: the hue is not monotone, the chroma leaf goes
/// below zero, and the colour read clamps chroma to zero.
#[test]
fn overshoot_moves_hues_both_ways_and_clamps_only_used_chroma() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.5, 400);
    let options = polar_options(HueMethod::Shorter);
    let _ = m.to_with(
        k,
        &curve,
        hue_gradient(oklch(0.5, 0.2, Component::Value(0.0))),
        options.clone(),
    );
    let _ = clock.run(1);
    let target = hue_gradient(oklch(0.5, 0.0001, Component::Value(90.0)));
    let (handle, shared) = m.structured(
        k,
        &curve,
        Animated {
            gradient: target,
            options,
        },
    );
    let mut hues = Vec::new();
    let mut negative_chroma = false;
    for _ in 0..60 {
        let _ = clock.run(1);
        let shown = handle.get();
        let Some(g) = shown.as_single() else { continue };
        let c = stop_color(g, 0);
        hues.push(value(c.components()[2]));
        assert!(value(c.components()[1]) >= 0.0, "used chroma clamps");
        let state = shared.published.load();
        let MixTerm::Gradient(_) = &shown.terms()[0].1 else {
            continue;
        };
        let _ = state;
        // The chroma leaf is premultiplied by alpha 1: its own value.
        if value(c.components()[1]) == 0.0 {
            negative_chroma = true;
        }
    }
    let rising = hues.windows(2).any(|w| w[1] > w[0]);
    let falling = hues.windows(2).any(|w| w[1] < w[0]);
    assert!(rising && falling, "not monotone under bounce: {hues:?}");
    assert!(negative_chroma, "the chroma spring went below zero");
}

/// A missing target hue keeps the leaf where it is (carried forward); a
/// powerless current hue jumps to the target's at rest.
#[test]
fn missing_and_powerless_hues_carry_forward() {
    let m = Motion::new();
    let k = key!();
    let curve = spring(0.0, 300);
    let options = polar_options(HueMethod::Shorter);
    let _ = m.to_with(
        k,
        &curve,
        hue_gradient(oklch(0.5, 0.1, Component::Value(40.0))),
        options.clone(),
    );
    let (_, shared) = m.structured(
        k,
        &curve,
        Animated {
            gradient: hue_gradient(oklch(0.6, 0.1, Component::Missing)),
            options: options.clone(),
        },
    );
    let leaf = shared.published.load().state.hue_leaf(0).unwrap();
    let published = shared.published.load();
    let mut target = [0.0];
    published.tracks[leaf as usize]
        .as_ref()
        .unwrap()
        .target_into(&mut target);
    assert_eq!(target[0], 40.0, "missing: carried forward");

    let m = Motion::new();
    let _ = m.to_with(
        k,
        &curve,
        hue_gradient(oklch(0.5, 0.0, Component::Value(40.0))),
        options.clone(),
    );
    let (_, shared) = m.structured(
        k,
        &curve,
        Animated {
            gradient: hue_gradient(oklch(0.5, 0.1, Component::Value(250.0))),
            options,
        },
    );
    // An authored hue is never powerless (CSS Color 4: only a hue made by
    // a conversion is): the zero-chroma 40° moves to 250°. Exact: the
    // leaf starts where it was authored.
    let leaf = shared.published.load().state.hue_leaf(0).unwrap();
    let published = shared.published.load();
    let mut target = [0.0];
    published.tracks[leaf as usize]
        .as_ref()
        .unwrap()
        .target_into(&mut target);
    // 250° the shorter way from 40° is −110°.
    assert_eq!(target[0], -110.0, "authored zero-chroma hue: moves");
    assert_eq!(shared.leaf(leaf).0, 40.0, "from where it was authored");
}

/// 100 increasing retargets: renormalisation keeps the hue near zero and
/// the motion that of an unrenormalised spring.
#[test]
fn renormalised_hues_move_as_unrenormalised_ones() {
    let params = SpringParams::new(0.3, Duration::from_millis(300));
    let curve = Curve::spring(params);
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let options = polar_options(HueMethod::Increasing);
    let _ = m.to_with(
        k,
        &curve,
        hue_gradient(oklch(0.5, 0.1, Component::Value(0.0))),
        options.clone(),
    );
    let _ = clock.run(1);
    let mut reference = Spring::new(params, 0.0);
    let mut unwrapped = 0.0_f64;
    let dt = crate::testing::FRAME.as_secs_f32();
    for step in 1..=100 {
        let hue = (step * 77 % 360) as f32;
        let (handle, shared) = m.structured(
            k,
            &curve,
            Animated {
                gradient: hue_gradient(oklch(0.5, 0.1, Component::Value(hue))),
                options: options.clone(),
            },
        );
        // Increasing: the next target is ahead by (hue − current) mod 360.
        let current = f64::from(reference.position());
        let ahead = (f64::from(hue) - current).rem_euclid(360.0);
        unwrapped = current + ahead;
        reference.set_target(unwrapped as f32);
        for _ in 0..3 {
            let _ = clock.run(1);
            reference.tick(dt);
            let leaf = shared.published.load().state.hue_leaf(0).unwrap();
            let drawn = f64::from(shared.leaf(leaf).0);
            assert!(drawn.abs() < 1440.0, "renormalised: {drawn}");
            let expected = f64::from(reference.position());
            let difference = (drawn - expected).rem_euclid(360.0);
            let difference = difference.min(360.0 - difference);
            assert!(difference < 0.05, "step {step}: {drawn} vs {expected}");
            let _ = &handle;
        }
    }
    assert!(
        unwrapped > 720.0,
        "the reference itself went far: {unwrapped}"
    );
}

/// Past [`MAX_TERMS`] cross-fade terms the oldest freeze into one
/// snapshot; what is displayed does not change at that instant.
#[test]
fn a_ninth_term_freezes_the_oldest_into_a_snapshot() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 600);
    // Stop counts 2, 3, 4, …: no two correspond, so each is a new term.
    let gradient = |stops: usize| {
        (0..stops).fold(Gradient::linear(Degrees(stops as f32)), |g, i| {
            g.stop(rgb(
                i as f32 / stops as f32,
                0.5,
                1.0 - i as f32 / stops as f32,
            ))
        })
    };
    let (_, _) = animate(&m, k, &curve, &gradient(2));
    let _ = clock.run(1);
    let before = snapshot_count();
    let mut snapshot_seen = false;
    for stops in 3..14 {
        let (handle, _) = animate(&m, k, &curve, &gradient(stops - 1));
        let shown = flat(&handle.get());
        let (handle, shared) = animate(&m, k, &curve, &gradient(stops));
        let after = flat(&handle.get());
        for (g, w) in &shown {
            assert!(
                (weight_of(&after, g) - w).abs() < 1e-6,
                "{stops}: continuous"
            );
        }
        let state = shared.published.load();
        assert!(state.state.term_count() <= MAX_TERMS);
        snapshot_seen |= handle
            .get()
            .terms()
            .iter()
            .any(|(_, t)| matches!(t, MixTerm::Snapshot(_)));
        let _ = clock.run(1);
    }
    assert!(snapshot_seen, "the bound was reached");
    assert!(snapshot_count() > before);
    // And it all comes to rest as the last target alone.
    let _ = clock.run_until_settled();
    let (handle, shared) = animate(&m, k, &curve, &gradient(13));
    assert_eq!(single(&handle.get()), &gradient(13));
    assert_eq!(shared.published.load().state.term_count(), 1);
}

/// Compare each new snapshot against folding the same pair of outer terms
/// into an exact running pixel sum. The oracle carries every previous
/// contribution, including those the bounded representation has combined.
#[test]
fn interrupted_snapshots_bound_history_and_preserve_pixels() {
    let probes = [
        (64.0, 32.0, 0.36),
        (741.0, 135.0, 0.36),
        (103.0, 253.0, 0.08),
        (403.0, 93.0, 0.91),
        (193.0, 373.0, 0.71),
    ];
    let samples = |g: &Gradient| {
        probes.map(|(w, h, x)| {
            let size = Size::new(w, h);
            g.resolve(size).unwrap().sample_at(
                [f64::from(size.width * x), f64::from(size.height * 0.7)],
                Encoding::Linear,
            )
        })
    };
    for distinct in [false, true] {
        let m = Motion::new();
        // Declarations are stamped at the first frame: what follows is
        // timed from it, however long building the gradients takes.
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let key = key!();
        let t = epoch;
        let mut previous = GradientMix::new([]);
        let mut reference = [[0.0_f64; 4]; 5];
        let mut peak = 0;
        let mut max_error = 0.0_f64;
        let mut squared_error = 0.0;
        let mut measurements = 0;
        // The slower curve keeps more of the distinct history visible.
        let curve = if distinct {
            spring(0.0, 1800)
        } else {
            crate::curves::SMOOTH
        };
        for frame in 0_u32..1500 {
            let kind = frame % 13;
            let id = if distinct { frame } else { kind };
            let n = 2 + kind;
            let g = (0..n).fold(Gradient::linear(Side::Right), |g, j| {
                let color = Color::from_rgba(
                    ((id * 47 + j * 31) % 251) as f32 / 250.0,
                    ((id * 71 + j * 17) % 251) as f32 / 250.0,
                    j as f32 / (n - 1) as f32,
                    0.25 + 0.75 * ((id + j) % 7) as f32 / 6.0,
                );
                let offset = if j == 1 && n > 2 {
                    LineOffset::from(LengthPercentage::px(29.0))
                } else {
                    LineOffset::fraction(j as f32 / (n - 1) as f32)
                };
                g.stop_at(color, offset)
            });
            let handle = m.to(key, &curve, g);
            let _ = m.tick(t + Duration::from_millis(u64::from(frame) * 8));
            let mix = handle.get();
            assert!(mix.terms().len() <= MAX_TERMS);
            if let Some((_, MixTerm::Snapshot(snapshot))) = mix.terms().first() {
                let len = snapshot.terms().len();
                peak = peak.max(len);
                assert!(len <= if distinct { MAX_SNAPSHOT_GRADIENTS } else { 13 });
                let [(a, first), (b, MixTerm::Gradient(second)), ..] = previous.terms() else {
                    panic!("two leaving terms at frame {frame}");
                };
                let first = match first {
                    MixTerm::Snapshot(_) => reference,
                    MixTerm::Gradient(g) => samples(g).map(|c| c.map(f64::from)),
                };
                let second = samples(second);
                let share = f64::from(*a) / (f64::from(*a) + f64::from(*b));
                for (i, pixel) in reference.iter_mut().enumerate() {
                    for (c, channel) in pixel.iter_mut().enumerate() {
                        *channel = first[i][c] * share + f64::from(second[i][c]) * (1.0 - share);
                    }
                }
                if frame % 100 == 0 || frame == 1499 {
                    let mut measured = [[0.0_f64; 4]; 5];
                    for (weight, g) in snapshot.terms() {
                        for (i, pixel) in samples(g).iter().enumerate() {
                            for (c, value) in pixel.iter().enumerate() {
                                measured[i][c] += f64::from(*weight) * f64::from(*value);
                            }
                        }
                    }
                    for (a, b) in measured.iter().flatten().zip(reference.iter().flatten()) {
                        max_error = max_error.max((a - b).abs());
                        squared_error += (a - b).powi(2);
                        measurements += 1;
                    }
                }
            }
            previous = mix;
            m.end_build();
            m.collect();
        }
        let rms = (squared_error / f64::from(measurements)).sqrt();
        assert_eq!(peak, if distinct { MAX_SNAPSHOT_GRADIENTS } else { 13 });
        assert!(max_error < if distinct { 3.0 / 255.0 } else { 1e-5 });
        assert!(rms < 1.0 / 255.0);
    }
}

/// Huge finite weights normalise to a valid cross-fade.
#[test]
fn huge_finite_weights_normalise() {
    let white = linear(0.0, Color::WHITE, Color::WHITE);
    let mix = GradientMix::new([(f32::MAX, white.clone()), (f32::MAX, white)]);
    let weights: Vec<f32> = mix.terms().iter().map(|(w, _)| *w).collect();
    assert_eq!(weights, vec![0.5, 0.5]);
}

/// Keyword directions round and round never take the
/// long way, however many turns the angle has made.
#[test]
fn keyword_directions_keep_turning_the_short_way() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let side = |side: Side| Gradient::linear(side).stop(Color::BLACK).stop(Color::WHITE);
    let tour = [Side::Top, Side::Right, Side::Bottom, Side::Left];
    let _ = m.to(k, &curve, side(Side::Top));
    for s in tour.iter().cycle().skip(1).take(7) {
        let _ = m.to(k, &curve, side(*s));
        let _ = clock.run_until_settled();
    }
    // Now at Left; to Top is a quarter turn clockwise (270° → 360°).
    let handle = m.to(k, &curve, side(Side::Top));
    let _ = clock.run(3);
    let half = angle_of(single(&handle.get())).rem_euclid(360.0);
    assert!((300.0..330.0).contains(&half), "the short way: {half}");
}

/// Converting for animation does not change what is
/// drawn: omitted positions follow the fix-up's order (clamp, then space).
#[test]
fn omitted_stops_convert_without_changing_the_gradient() {
    let g = |angle: f32| {
        Gradient::linear(Degrees(angle))
            .stop_at(Color::BLACK, LineOffset::fraction(0.8))
            .stop(rgb(1.0, 0.0, 0.0))
            .stop_at(Color::WHITE, LineOffset::fraction(0.2))
            .stop(rgb(0.0, 0.0, 1.0))
            .stop_at(Color::BLACK, LineOffset::fraction(1.0))
    };
    let ends = |g: &Gradient| {
        g.resolve(Size::new(100.0, 100.0))
            .unwrap()
            .segments()
            .iter()
            .map(|s| s.end)
            .collect::<Vec<f64>>()
    };
    let m = Motion::new();
    let k = key!();
    let curve = spring(0.0, 300);
    let _ = m.to(k, &curve, g(180.0));
    // Only the angle changes; nothing has ticked.
    let handle = m.to(k, &curve, g(181.0));
    let shown = handle.get();
    let mut shown = single(&shown).clone();
    shown.shape = g(180.0).shape;
    assert_eq!(ends(&shown), ends(&g(180.0)));
}

#[test]
fn retargeted_pixel_hint_spaces_implicit_stops_at_each_box_size() {
    let gradient = |hint| {
        Gradient::linear(Side::Right)
            .stop(Color::BLACK)
            .hint(LineOffset::from(LengthPercentage::px(hint)))
            .stop(Color::WHITE)
            .stop(rgb(1.0, 0.0, 0.0))
            .stop(Color::BLACK)
    };
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let key = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let _ = m.to(key, &curve, gradient(40.0));
    let handle = m.to(key, &curve, gradient(80.0));
    let start = epoch;
    let _ = m.tick(start);
    let _ = m.tick(start + Duration::from_millis(50));
    let check = |shown: &GradientMix, hint: f32| {
        for width in [32.0_f32, 100.0, 200.0] {
            let end = width.max(hint);
            let step = (end - hint) / 3.0;
            let size = Size::new(width, 20.0);
            let actual = single(shown).resolve(size).unwrap();
            let expected = Gradient::linear(Side::Right)
                .stop(Color::BLACK)
                .hint(LineOffset::from(LengthPercentage::px(hint)))
                .stop_at(
                    Color::WHITE,
                    LineOffset::from(LengthPercentage::px(hint + step)),
                )
                .stop_at(
                    rgb(1.0, 0.0, 0.0),
                    LineOffset::from(LengthPercentage::px(hint + 2.0 * step)),
                )
                .stop_at(Color::BLACK, LineOffset::from(LengthPercentage::px(end)))
                .resolve(size)
                .unwrap();
            for (a, b) in actual.segments().iter().zip(expected.segments()) {
                assert!((a.end - b.end).abs() < 0.0001, "{width}: {a:?} {b:?}");
            }
            for x in 0..width as u32 {
                let x = x as f32 + 0.5;
                for (a, b) in actual
                    .sample(f64::from(x), Encoding::Linear)
                    .into_iter()
                    .zip(expected.sample(f64::from(x), Encoding::Linear))
                {
                    assert!((a - b).abs() < 0.0001, "width {width}, x {x}: {a} vs {b}");
                }
            }
        }
    };
    check(&handle.get(), 60.0);
    let handle = m.to(key, &curve, gradient(20.0));
    check(&handle.get(), 60.0);
    let _ = m.tick(start + Duration::from_millis(100));
    check(&handle.get(), 40.0);
}

#[test]
fn maximum_stop_list_keeps_midpoints_implicit() {
    use crate::gradient::MAX_ITEMS;
    let gradient = |shift: f32| {
        Gradient::linear(Side::Right).with_items((0..MAX_ITEMS).map(|i| Item::Stop {
            color: Color::BLACK.into(),
            at: Some(LineOffset::fraction(
                (i as f32 + shift) / (MAX_ITEMS - 1) as f32,
            )),
        }))
    };
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let _ = m.to(k, &curve, gradient(0.0));
    let handle = m.to(k, &curve, gradient(1.0));
    let start = epoch;
    let _ = m.tick(start);
    let _ = m.tick(start + Duration::from_millis(50));
    let shown = handle.get();
    let g = single(&shown);
    assert_eq!(g.items().len(), MAX_ITEMS);
    let Item::Stop {
        at: Some(first), ..
    } = &g.items()[0]
    else {
        panic!("expected a stop")
    };
    assert_eq!(first.length.resolve(1.0), 0.5 / (MAX_ITEMS - 1) as f32);
    g.resolve(Size::new(32.0, 32.0)).unwrap();
}

#[test]
fn disjoint_hints_at_the_item_limit_cross_fade() {
    use crate::gradient::MAX_ITEMS;
    let gradient = |hint_after: usize| {
        let mut items = Vec::with_capacity(MAX_ITEMS);
        for i in 0..MAX_ITEMS - 1 {
            items.push(Item::Stop {
                color: Color::BLACK.into(),
                at: Some(LineOffset::from(LengthPercentage::px(i as f32))),
            });
            if i == hint_after {
                items.push(Item::Hint(LineOffset::from(LengthPercentage::px(
                    i as f32 + 0.25,
                ))));
            }
        }
        Gradient::linear(Side::Right).with_items(items)
    };
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let _ = m.to(k, &curve, gradient(0));
    let handle = m.to(k, &curve, gradient(1));
    let start = epoch;
    let _ = m.tick(start);
    let _ = m.tick(start + Duration::from_millis(50));
    let shown = handle.get();
    assert_eq!(shown.terms().len(), 2);
    for (weight, term) in shown.terms() {
        assert_eq!(*weight, 0.5);
        let MixTerm::Gradient(g) = term else {
            panic!("expected a gradient")
        };
        assert_eq!(g.items().len(), MAX_ITEMS);
        g.resolve(Size::new(32.0, 32.0)).unwrap();
    }
}

#[test]
fn one_sided_hints_survive_a_moving_retarget() {
    let gradient = |first: Option<f32>, second: Option<f32>| {
        let mut g = Gradient::linear(Side::Right).stop_at(Color::BLACK, 0.0);
        if let Some(at) = first {
            g = g.hint(LineOffset::from(LengthPercentage::px(at)));
        }
        g = g.stop_at(Color::WHITE, 100.0);
        if let Some(at) = second {
            g = g.hint(LineOffset::from(LengthPercentage::px(at)));
        }
        g.stop_at(Color::BLACK, 200.0)
    };
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let _ = m.to(k, &curve, gradient(Some(20.0), None));
    let handle = m.to(k, &curve, gradient(None, None));
    let start = epoch;
    let _ = m.tick(start);
    let _ = m.tick(start + Duration::from_millis(50));
    let hints = |mix: &GradientMix| {
        single(mix)
            .items()
            .iter()
            .filter_map(|item| match item {
                Item::Hint(at) => Some(at.length.resolve(200.0)),
                Item::Stop { .. } => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(hints(&handle.get()), [35.0]);
    let handle = m.to(k, &curve, gradient(None, Some(110.0)));
    assert_eq!(hints(&handle.get()), [35.0, 150.0]);
    let _ = m.tick(start + Duration::from_millis(100));
    // The first hint keeps its existing timeline when the target is unchanged.
    assert_eq!(hints(&handle.get()), [50.0, 130.0]);
    let _ = m.tick(start + Duration::from_millis(150));
    assert_eq!(hints(&handle.get()), [110.0]);
}

/// Long lists stay compact through a retarget, and every frame draws the
/// fix-up (Images 4 §3.5.3) of the positions mixed as specified (§7.4;
/// CSS Values 4 §10.14: a `max()` mixes as `(1 − p)·A + p·B`, a constant
/// of the blend, not operand by operand).
#[test]
fn long_stop_lists_keep_box_dependent_positions_through_retarget() {
    const COUNT: usize = 128;
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));
    for pixel_hints in [true, false] {
        let gradient = |a: f32, b: f32, hint_px: f32| {
            let mut items = Vec::new();
            for i in 0..COUNT {
                let base = i as f32 / COUNT as f32;
                let at = if pixel_hints {
                    LengthPercentage::fraction(base)
                } else {
                    LengthPercentage::max([base + a, base + b].map(LengthPercentage::fraction))
                };
                items.push(Item::Stop {
                    color: Color::BLACK.into(),
                    at: Some(LineOffset::from(at)),
                });
                if pixel_hints && i + 1 < COUNT {
                    items.push(Item::Hint(LineOffset::from(LengthPercentage::px(
                        (i + 1) as f32 * hint_px,
                    ))));
                }
            }
            Gradient::linear(Side::Right).with_items(items)
        };
        // `shift`: what the stops' `max()` blend adds to their fraction.
        let check = |g: &Gradient, shift: f32, hint_px: f32| {
            for width in [64.0, 256.0, 512.0] {
                let mut largest = f32::NEG_INFINITY;
                for (index, item) in g.items().iter().enumerate() {
                    let i = if pixel_hints { index / 2 } else { index } as f32;
                    let stop = |i: f32| {
                        let fraction = i / COUNT as f32;
                        if pixel_hints {
                            (fraction * width).max(i * hint_px)
                        } else {
                            (fraction + shift) * width
                        }
                    };
                    let (at, expected) = match item {
                        Item::Stop { at: Some(at), .. } => (at, stop(i)),
                        Item::Hint(at) if pixel_hints => (at, stop(i).max((i + 1.0) * hint_px)),
                        Item::Hint(_) => panic!("unauthored midpoint became a hint item"),
                        Item::Stop { at: None, .. } => panic!("expected explicit positions"),
                    };
                    largest = largest.max(at.length.resolve(width));
                    // 0.001 px: f32 leaves and f32 evaluation at widths up to 512 px.
                    assert!(
                        (largest - expected).abs() < 0.001,
                        "item {index}, width {width}, hints {pixel_hints}: {largest} vs {expected}"
                    );
                }
            }
        };
        let m = Motion::new();
        // Declarations are stamped at the first frame: what follows is
        // timed from it, however long building the gradients takes.
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let k = key!();
        let (_, shared) = animate(&m, k, &curve, &gradient(0.125, 0.0, 1.0));
        let left = shared.leaf_count();
        let (handle, _) = animate(&m, k, &curve, &gradient(0.0, 0.125, 3.0));
        assert!(left < 24 * COUNT && shared.leaf_count() < 24 * COUNT);
        let start = epoch;
        let _ = m.tick(start);
        let mut elapsed = 0;
        let mut advance = |to: u64| {
            while elapsed < to {
                elapsed = (elapsed + 50).min(to);
                let _ = m.tick(start + Duration::from_millis(elapsed));
            }
        };
        // Both ends' `max()` is `base + 0.125`: so is every blend of them.
        for ms in [1_u64, 500] {
            advance(ms);
            let t = ms as f32 / 1000.0;
            check(single(&handle.get()), 0.125, 1.0 + 2.0 * t);
        }
        let (handle, _) = animate(&m, k, &curve, &gradient(0.1875, 0.0625, 4.0));
        check(single(&handle.get()), 0.125, 2.0);
        advance(1499);
        check(
            single(&handle.get()),
            0.001 * 0.125 + 0.999 * 0.1875,
            2.0 + 0.999 * 2.0,
        );
    }
}

#[test]
fn a_single_wide_winning_stop_shares_its_operands() {
    const COUNT: usize = 128;
    let first = LengthPercentage::max((1..=COUNT).map(|i| LengthPercentage::px(i as f32)));
    let items = std::iter::once(first)
        .chain(std::iter::repeat_n(LengthPercentage::px(1.0), COUNT - 1))
        .map(|at| Item::Stop {
            color: Color::BLACK.into(),
            at: Some(LineOffset::from(at)),
        });
    let g = Gradient::linear(Side::Right).with_items(items);
    let m = Motion::new();
    let (_, shared) = animate(&m, key!(), spring(0.0, 300), &g);
    assert!(shared.leaf_count() < 20 * COUNT);
}

/// Mixed affine hints can each win the fix-up maximum at a distinct line
/// length, and a `min()` hint's winning operand can change mid-move: every
/// frame draws the fix-up (Images 4 §3.5.3) of the blend of the specified
/// values (§7.4, CSS Values 4 §10.14).
#[test]
fn mixed_hints_draw_the_fix_up_of_the_blend_and_release_old_layouts() {
    const COUNT: usize = 128;
    let gradient = |stretch: f32, capped: bool, hints: bool| {
        let mut items = Vec::new();
        for i in 0..COUNT {
            let t = i as f32 / (COUNT - 1) as f32;
            items.push(Item::Stop {
                color: Color::BLACK.into(),
                at: Some(LineOffset::fraction(0.1 * t)),
            });
            if hints && i + 1 < COUNT {
                let at = LengthPercentage::px(96.0 * (1.0 - t * t) * stretch)
                    + LengthPercentage::fraction(0.12 + 0.5 * t);
                let at = if capped {
                    LengthPercentage::min([at, LengthPercentage::fraction((0.3 + t) / stretch)])
                } else {
                    at
                };
                items.push(Item::Hint(LineOffset::from(at)));
            }
        }
        Gradient::linear(Side::Right).with_items(items)
    };
    let positions = |g: &Gradient, width| {
        let mut largest = f32::NEG_INFINITY;
        g.items()
            .iter()
            .map(|item| {
                let at = match item {
                    Item::Stop { at: Some(at), .. } | Item::Hint(at) => at,
                    Item::Stop { at: None, .. } => panic!("expected positioned stop"),
                };
                largest = largest.max(at.length.resolve(width));
                largest
            })
            .collect::<Vec<_>>()
    };
    let start = Instant::now();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    for capped in [false, true] {
        let m = Motion::new();
        let k = key!();
        let a = gradient(1.0, capped, true);
        let b = gradient(2.0, capped, true);
        let (_, shared) = animate(&m, k, &curve, &a);
        let (handle, _) = animate(&m, k, &curve, &b);
        assert!(shared.leaf_count() < 24 * COUNT);
        let _ = m.tick(start);
        for ms in [1_u64, 50, 99] {
            let _ = m.tick(start + Duration::from_millis(ms));
            let t = ms as f32 / 100.0;
            let shown = handle.get();
            for width in [12.0, 96.0, 195.0, 382.0, 600.0] {
                let actual = positions(single(&shown), width);
                let mut largest = f32::NEG_INFINITY;
                for (index, at) in actual.into_iter().enumerate() {
                    let j = (index / 2) as f32 / (COUNT - 1) as f32;
                    let authored = if index % 2 == 0 {
                        0.1 * j * width
                    } else {
                        let affine = |stretch: f32| {
                            96.0 * (1.0 - j * j) * stretch + (0.12 + 0.5 * j) * width
                        };
                        if capped {
                            // CSS Values 4 §10.14: the `min()`s mix as
                            // `(1 − t)·A + t·B`, not operand by operand.
                            let capped =
                                |stretch: f32| affine(stretch).min((0.3 + j) / stretch * width);
                            (1.0 - t) * capped(1.0) + t * capped(2.0)
                        } else {
                            affine(1.0 + t)
                        }
                    };
                    largest = largest.max(authored);
                    // 0.001 px: f32 leaves and f32 evaluation of a blended `min()`.
                    assert!(
                        (at - largest).abs() < 0.001,
                        "item {index}, width {width}: {at} vs {largest}"
                    );
                }
            }
        }
        let before = handle.get();
        let plain = gradient(1.0, capped, false);
        let (handle, _) = animate(&m, k, &curve, &plain);
        for width in [64.0, 256.0, 512.0] {
            assert_eq!(
                positions(single(&before), width),
                positions(single(&handle.get()), width)
            );
        }
        let _ = m.tick(start + Duration::from_millis(149));
        let _ = m.tick(start + Duration::from_millis(199));
        let _ = animate(&m, k, &curve, &plain);
        assert_eq!(single(&handle.get()), &plain);
        assert!(shared.leaf_count() < 9 * COUNT);
    }
}

/// A changed curve with
/// the same target reaches every leaf and a transition's progress.
#[test]
fn a_curve_change_alone_reaches_gradients_and_transitions() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let (kg, kt) = (key!(), key!());
    let slow = Curve::ease(TimingFunction::Linear, Duration::from_secs(10));
    let fast = Curve::ease(TimingFunction::Linear, Duration::from_millis(1));
    let a = linear(0.0, rgb(1.0, 0.0, 0.0), Color::BLACK);
    let b = linear(90.0, rgb(0.0, 1.0, 0.0), Color::WHITE);
    let _ = m.to(kg, &slow, a);
    let _ = m.transition(kt, &slow, LengthPercentage::px(0.0));
    let _ = clock.run(1);
    let _ = m.to(kg, &slow, b.clone());
    let _ = m.transition(kt, &slow, LengthPercentage::px(100.0));
    let _ = clock.run(3);
    let g = m.to(kg, &fast, b.clone());
    let t = m.transition(kt, &fast, LengthPercentage::px(100.0));
    let _ = clock.run(3);
    assert_eq!(single(&g.get()), &b);
    assert_eq!(t.get().resolve(0.0), 100.0);
}

struct Numeric<'a>(&'a crate::structured::Published<MixState, GradientMix>);

impl crate::structured::Reader for Numeric<'_> {
    fn at(&self, leaf: Leaf) -> f32 {
        self.0.tracks[leaf as usize]
            .as_ref()
            .map_or(0.0, |track| track.value()[0])
    }

    fn at_declaration(&self, _: Leaf) -> bool {
        false
    }

    fn clock(&self) -> u64 {
        0
    }
}

fn random_gradient(rng: &mut crate::gradient::tests::Rng, missing: bool) -> Gradient {
    use crate::color::{PolarSpace, RectangularSpace};
    let shape = match rng.below(7) {
        0 => Gradient::linear(Degrees(rng.unit() * 720.0 - 360.0)),
        1 => Gradient::linear(rng.pick(&[Side::Top, Side::Right, Side::Bottom, Side::Left])),
        2 => Gradient::linear(Corner::TopRight),
        3 => Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
            LengthPercentage::px(5.0 + rng.unit() * 50.0),
            LengthPercentage::fraction(0.1 + rng.unit()),
        ))),
        4 => Gradient::radial(RadialShape::circle(CircleSize::Radius(
            LengthPercentage::px(3.0 + rng.unit() * 60.0),
        ))),
        5 => Gradient::radial(RadialShape::default()),
        _ => Gradient::conic(
            Degrees(rng.unit() * 90.0),
            Position::new(
                LengthPercentage::fraction(rng.unit()),
                LengthPercentage::px(20.0),
            ),
        ),
    };
    let repeating = rng.below(4) == 0;
    let stops = 1 + rng.below(5) as usize;
    let mut g = shape;
    for i in 0..stops {
        let color = match rng.below(3) {
            0 => StopColor::from(Color::from_rgb(rng.unit(), rng.unit(), rng.unit())),
            1 => StopColor::new(
                ColorSpace::Oklch,
                [
                    Component::Value(rng.unit()),
                    Component::Value(rng.unit() * 0.3),
                    if missing && rng.below(3) == 0 {
                        Component::Missing
                    } else {
                        Component::Value(rng.unit() * 360.0)
                    },
                ],
                Component::Value(0.3 + 0.7 * rng.unit()),
            )
            .unwrap(),
            _ => StopColor::new(
                ColorSpace::DisplayP3,
                [rng.unit(), rng.unit(), rng.unit()].map(Component::Value),
                Component::Value(1.0),
            )
            .unwrap(),
        };
        let at: Option<LineOffset> = match rng.below(if repeating { 3 } else { 4 }) {
            0 => Some(LineOffset::fraction(rng.unit() * 1.2 - 0.1)),
            1 => Some(LineOffset::from(LengthPercentage::px(
                rng.unit() * 140.0 - 10.0,
            ))),
            2 => Some(LineOffset::from(
                LengthPercentage::px(rng.unit() * 30.0)
                    + LengthPercentage::fraction(rng.unit() * 0.5),
            )),
            _ => None,
        };
        g = match at {
            Some(at) => g.stop_at(color, at),
            None => g.stop(color),
        };
        if i + 1 < stops && rng.below(3) == 0 {
            g = g.hint(LineOffset::fraction(0.05 + 0.9 * rng.unit()));
        }
    }
    let method = match rng.below(4) {
        0 => Interpolation::Default,
        1 => Interpolation::Rectangular(RectangularSpace::Oklab),
        2 => Interpolation::Rectangular(RectangularSpace::SrgbLinear),
        _ => Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer),
    };
    g.with_interpolation(method).with_repeating(repeating)
}

/// Converting a gradient to leaves and reading every leaf (as if each
/// were moving, nothing yet ticked) draws the gradient it came from: the
/// explicit form changes nothing (positions fixed up in CSS's order, keyword
/// directions as angles, circles as ellipses, colours through the leaf
/// space).
#[test]
fn every_gradient_converts_to_leaves_unchanged() {
    let mut rng = crate::gradient::tests::Rng::new(5);
    let size = Size::new(120.0, 80.0);
    let mut compared = 0;
    let cases = 400;
    for case in 0..cases {
        let g = random_gradient(&mut rng, false);
        let Ok(original) = g.resolve(size) else {
            continue;
        };
        let m = Motion::new();
        let (_, shared) = animate(&m, key!(), spring(0.0, 300), &g);
        let published = shared.published.load();
        let shown = MixState::read_term(&published.state, &Numeric(&published));
        let converted = shown.resolve(size).expect("the converted form resolves");
        let length = original.line_length().max(1.0);
        let near_a_stop = |t: f64| {
            original
                .segments()
                .iter()
                .any(|s| (s.start - t).abs() < 1e-3 * length || (s.end - t).abs() < 1e-3 * length)
        };
        for i in 0..300 {
            let t = (f64::from(i) / 300.0 * 1.4 - 0.2) * length + 0.37;
            if near_a_stop(t) {
                continue;
            }
            let (a, b) = (
                original.sample(t, Encoding::Linear),
                converted.sample(t, Encoding::Linear),
            );
            for c in 0..4 {
                assert!(
                    (a[c] - b[c]).abs() < 2e-4,
                    "case {case}: at t {t}: {a:?} vs {b:?}\noriginal {:?}\nconverted {:?}\nitems {:?}",
                    original
                        .segments()
                        .iter()
                        .map(|s| (s.start, s.end, s.hint, s.c0, s.c1))
                        .collect::<Vec<_>>(),
                    converted
                        .segments()
                        .iter()
                        .map(|s| (s.start, s.end, s.hint, s.c0, s.c1))
                        .collect::<Vec<_>>(),
                    g.items()
                        .iter()
                        .map(|i| match i {
                            Item::Stop { at, color } => format!(
                                "stop {:?} {:?}",
                                color.space(),
                                at.as_ref().map(|a| a.length.as_offset())
                            ),
                            Item::Hint(h) => format!("hint {:?}", h.length.as_offset()),
                        })
                        .collect::<Vec<_>>()
                );
            }
            compared += 1;
        }
    }
    assert!(compared > 50_000, "{compared}");
}

/// Retargeting one part (here the angle) and reading before any frame
/// shows every other part exactly as authored: omitted positions, hints
/// and missing components included.
#[test]
fn an_untouched_part_reads_as_authored() {
    let mut rng = crate::gradient::tests::Rng::new(6);
    for case in 0..300 {
        let g = random_gradient(&mut rng, true);
        let turned = match g.shape() {
            Shape::Linear(Direction::Angle(a)) => {
                let mut t = g.clone();
                t.shape = Shape::Linear(Direction::Angle(Degrees(a.0 + 10.0)));
                t
            }
            _ => continue,
        };
        let m = Motion::new();
        let k = key!();
        let curve = spring(0.0, 300);
        let _ = m.to(k, &curve, g.clone());
        let shown = m.to(k, &curve, turned).get();
        let shown = single(&shown);
        assert_eq!(shown.items(), g.items(), "case {case}");
    }
}

fn conic_at(x: LengthPercentage) -> Gradient {
    Gradient::conic(Degrees(0.0), Position::new(x, LengthPercentage::px(5.0)))
        .stop(Color::BLACK)
        .stop(Color::WHITE)
}

/// Retired expression nodes in a gradient's geometry,
/// stops and hints go once settled, so returning to a simple target leaves
/// exactly that target's leaves.
#[test]
fn retired_expressions_inside_gradients_are_pruned() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 200);
    let simple = conic_at(LengthPercentage::px(5.0));
    let (_, shared) = animate(&m, k, &curve, &simple);
    let start = shared.leaf_count();
    for arity in 2..15 {
        let target =
            conic_at(LengthPercentage::min((0..arity).map(|i| {
                LengthPercentage::px(i as f32) + LengthPercentage::fraction(0.1)
            })));
        let _ = animate(&m, k, &curve, &target);
        let _ = clock.run_until_settled();
        let _ = animate(&m, k, &curve, &target);
    }
    let _ = animate(&m, k, &curve, &simple);
    let _ = clock.run_until_settled();
    let (_, shared) = animate(&m, k, &curve, &simple);
    assert_eq!(
        shared.leaf_count(),
        start,
        "back to the simple target's leaves"
    );
}

/// Leaves made from existing ones carry
/// their motion. Expanding a repeating gradient to its common cycle copies
/// stops and authored hints with their velocity plus the moving period's
/// share; a boundary between periods holds no hint (it is implicit).
#[test]
fn expanded_cycles_carry_velocity() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 400);
    let two = |end: f32| {
        Gradient::linear(Degrees(90.0))
            .stop_at(Color::BLACK, 0.0)
            .hint(LineOffset::from(LengthPercentage::px(0.5 * end)))
            .stop_at(Color::WHITE, end)
            .with_repeating(true)
    };
    let _ = animate(&m, k, &curve, &two(100.0));
    let _ = clock.run(1);
    let (_, shared) = animate(&m, k, &curve, &two(200.0));
    let _ = clock.run(6);
    let state = shared.published.load();
    let (hint0, first, last) = state.state.motion_probe();
    let v_hint = shared.leaf(hint0.expect("an authored hint")).1;
    let v_period = shared.leaf(last).1 - shared.leaf(first).1;
    assert!(v_period > 10.0, "the period moves: {v_period}");
    // Three stops: the common cycle of 2 and 3 is 6 stops (3 periods).
    let three = Gradient::linear(Degrees(90.0))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(rgb(1.0, 0.0, 0.0), 60.0)
        .stop_at(Color::WHITE, 120.0)
        .with_repeating(true);
    let (_, shared) = animate(&m, k, &curve, &three);
    let state = shared.published.load();
    let copies = state.state.hint_probe();
    // Hint k of the expanded list: k = 2 is hint 0 one period on.
    let (_, v_copy) = shared.leaf(copies[2].expect("an authored hint, copied"));
    assert!(
        (v_copy - (v_hint + v_period)).abs() < 1e-3 * v_copy.abs().max(1.0),
        "copied hint {v_copy} vs {v_hint} + {v_period}"
    );
    // k = 1 is the boundary between periods: no hint is authored there,
    // so none is held (an absent hint is the midpoint when drawn).
    assert_eq!(copies[1], None);
}

/// Finding 4's class: a size keyword converted to lengths once the box is
/// known keeps the motion a moving centre gave it, so the resolved
/// radii are continuous in velocity.
#[test]
fn converted_keyword_radii_keep_their_motion() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 400);
    let at = |x: f32| {
        Gradient::radial(RadialShape::default().with_center(Position::new(
            LengthPercentage::px(x),
            LengthPercentage::px(30.0),
        )))
        .stop(Color::BLACK)
        .stop(Color::WHITE)
    };
    let _ = animate(&m, k, &curve, &at(10.0));
    let _ = clock.run(1);
    let (_, shared) = animate(&m, k, &curve, &at(80.0));
    let _ = clock.run(5);
    let state = shared.published.load();
    let (x_leaf, radii) = state.state.radial_probe();
    assert!(radii.is_none(), "a keyword without the box");
    let (x, vx) = shared.leaf(x_leaf);
    assert!(vx > 10.0, "the centre moves: {vx}");
    let size = Size::new(200.0, 100.0);
    let (_, shared) = m.structured(
        k,
        &curve,
        Animated {
            gradient: at(80.0),
            options: GradientAnimation {
                reference: Some(size),
                ..GradientAnimation::default()
            },
        },
    );
    let state = shared.published.load();
    let (_, radii) = state.state.radial_probe();
    let (rx, ry) = radii.expect("lengths once the box is known");
    let ending = super::super::Ending::Ellipse(super::super::EllipseSize::Extent(
        super::super::Extent::FarthestCorner,
    ));
    let r = |x: f32| {
        let (a, b, _) =
            crate::gradient::resolve::radii(&ending, [f64::from(x), 30.0], size).unwrap();
        [a, b]
    };
    let h = 1e-3;
    let expected =
        [0, 1].map(|i| ((r(x + h * vx)[i] - r(x - h * vx)[i]) / (2.0 * f64::from(h))) as f32);
    for (i, leaf) in [rx, ry].into_iter().enumerate() {
        let (value, velocity) = shared.leaf(leaf);
        assert!(
            (value - r(x)[i] as f32).abs() < 1e-2,
            "radius {i}: {value} at {x}"
        );
        assert!(expected[0].abs() > 1.0, "the radius moves: {expected:?}");
        assert!(
            (velocity - expected[i]).abs() < 1e-2 * expected[i].abs().max(1.0),
            "radius {i}: {velocity} vs {}",
            expected[i]
        );
    }
}

fn random_length(rng: &mut super::super::tests::Rng, depth: u32) -> LengthPercentage {
    let affine =
        LengthPercentage::px(rng.unit() * 40.0) + LengthPercentage::fraction(rng.unit() * 0.5);
    if depth == 0 || rng.below(3) == 0 {
        return affine;
    }
    let arity = 1 + rng.below(4) as usize;
    let kind = rng.below(3);
    let operands: Vec<_> = (0..arity).map(|_| random_length(rng, depth - 1)).collect();
    match kind {
        0 => LengthPercentage::min(operands),
        1 => LengthPercentage::max(operands),
        _ => LengthPercentage::clamp(
            random_length(rng, depth - 1),
            random_length(rng, depth - 1),
            random_length(rng, depth - 1),
        ),
    }
}

fn expression_gradient(rng: &mut super::super::tests::Rng) -> Gradient {
    let position = Position::new(random_length(rng, 2), random_length(rng, 2));
    let mut g = match rng.below(3) {
        0 => Gradient::linear(Degrees(rng.unit() * 360.0)),
        1 => Gradient::radial(RadialShape::default().with_center(position)),
        _ => Gradient::conic(Degrees(rng.unit() * 360.0), position),
    };
    let n = 2 + rng.below(3);
    for i in 0..n {
        let color = rgb(rng.unit(), rng.unit(), rng.unit());
        if rng.below(2) == 0 {
            g = g.stop_at(color, LineOffset::from(random_length(rng, 2)));
        } else {
            g = g.stop(color);
        }
        if i + 1 < n && rng.below(2) == 0 {
            g = g.hint(LineOffset::from(random_length(rng, 2)));
        }
    }
    g.with_repeating(rng.below(4) == 0)
}

/// Audit (3), as a property: whatever targets a gradient passed through —
/// expressions of any shape in its geometry, stops and hints, other
/// families cross-fading, repeating cycles — once settled and back at a
/// simple target it holds exactly the leaves that target needs from rest.
#[test]
fn retired_structure_goes_once_settled() {
    let mut rng = super::super::tests::Rng::new(91);
    let simple = conic_at(LengthPercentage::px(5.0));
    let fresh = {
        let m = Motion::new();
        animate(&m, key!(), spring(0.0, 100), &simple)
            .1
            .leaf_count()
    };
    for case in 0..40 {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = spring(rng.unit() * 0.5, 150);
        let _ = animate(&m, k, &curve, &simple);
        let mut peak = 0;
        for _ in 0..=rng.below(8) {
            let target = expression_gradient(&mut rng);
            let (_, shared) = animate(&m, k, &curve, &target);
            peak = peak.max(shared.leaf_count());
            let _ = clock.run(rng.below(12) as usize);
            if rng.below(3) == 0 {
                let _ = clock.run_until_settled();
                let _ = animate(&m, k, &curve, &target);
            }
        }
        let _ = animate(&m, k, &curve, &simple);
        let _ = clock.run_until_settled();
        let (_, shared) = animate(&m, k, &curve, &simple);
        assert_eq!(shared.leaf_count(), fresh, "case {case} (peak {peak})");
    }
}

/// Reads leaves `dt` seconds on at their current velocities.
struct AheadOf<'a>(&'a Shared<Animated>, f32);

impl crate::structured::Reader for AheadOf<'_> {
    fn at(&self, leaf: crate::structured::Leaf) -> f32 {
        let (value, velocity) = self.0.leaf(leaf);
        value + self.1 * velocity
    }

    fn at_declaration(&self, _: crate::structured::Leaf) -> bool {
        false
    }

    fn clock(&self) -> u64 {
        0
    }
}

/// The displayed velocity of a length state, resolved against `reference`:
/// a central difference of its reads a millisecond either way.
fn displayed_velocity(shared: &Shared<Animated>, state: Option<&LpState>, reference: f32) -> f32 {
    let state = state.expect("an explicit position");
    let h = 1e-3;
    let at = |dt: f32| LengthPercentage::read(state, &AheadOf(shared, dt)).resolve(reference);
    (at(h) - at(-h)) / (2.0 * h)
}

fn expression_end(end: f32) -> LengthPercentage {
    LengthPercentage::min([LengthPercentage::px(end), LengthPercentage::px(1000.0)])
}

/// Copies made by expanding a repeating gradient
/// to its common cycle carry the motion of expression-valued positions —
/// a `min()` endpoint's weight as well as its affine part.
#[test]
fn expression_copies_carry_velocity() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 400);
    let two = |end: f32| {
        Gradient::linear(Degrees(90.0))
            .stop_at(Color::BLACK, LineOffset::from(LengthPercentage::px(0.0)))
            .stop_at(Color::WHITE, LineOffset::from(expression_end(end)))
            .with_repeating(true)
    };
    let _ = animate(&m, k, &curve, &two(100.0));
    let _ = clock.run(1);
    let (_, shared) = animate(&m, k, &curve, &two(200.0));
    let _ = clock.run(6);
    let reference = 1000.0;
    let (stops, _) = shared.published.load().state.position_states();
    let v_end = displayed_velocity(&shared, stops[1].as_ref(), reference);
    let v_first = displayed_velocity(&shared, stops[0].as_ref(), reference);
    assert!(v_end.abs() > 10.0, "the endpoint moves: {v_end}");
    let three = Gradient::linear(Degrees(90.0))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(rgb(1.0, 0.0, 0.0), 60.0)
        .stop_at(Color::WHITE, 120.0)
        .with_repeating(true);
    let (_, shared) = animate(&m, k, &curve, &three);
    let (stops, hints) = shared.published.load().state.position_states();
    let period = v_end - v_first;
    // Stop 3 is stop 1 one period on: v_end + period.
    let v_copy = displayed_velocity(&shared, stops[3].as_ref(), reference);
    assert!(
        (v_copy - (v_end + period)).abs() < 1e-2 * (v_end + period).abs().max(1.0),
        "copied endpoint {v_copy} vs {}",
        v_end + period
    );
    // Hint 1 is the boundary between periods: no hint is authored there,
    // so none is held (an absent hint is the midpoint when drawn).
    assert!(hints[1].is_none());
}

/// As `random_length`, in pixels only (a mix of lengths and percentages
/// would switch discretely rather than move).
fn px_length(rng: &mut super::super::tests::Rng, depth: u32) -> LengthPercentage {
    let affine = LengthPercentage::px(rng.unit() * 30.0);
    if depth == 0 || rng.below(2) == 0 {
        return affine;
    }
    let arity = 1 + rng.below(3) as usize;
    let kind = rng.below(3);
    let operands: Vec<_> = (0..arity).map(|_| px_length(rng, depth - 1)).collect();
    match kind {
        0 => LengthPercentage::min(operands),
        1 => LengthPercentage::max(operands),
        _ => LengthPercentage::clamp(
            px_length(rng, depth - 1),
            px_length(rng, depth - 1),
            px_length(rng, depth - 1),
        ),
    }
}

/// Findings 2 and 7's class, as a property: random repeating gradients
/// with expression-valued stops and hints (`min`/`max`/`clamp` of any
/// shape), moving, retargeted to another stop count: every copy made for
/// the common cycle moves, as displayed, as its source plus its share of
/// the moving period; a boundary between periods holds no hint.
#[test]
fn expanded_expression_cycles_keep_displayed_velocity() {
    let mut rng = super::super::tests::Rng::new(77);
    let reference = 400.0;
    let mut checked = 0;
    for case in 0..60 {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = spring(0.0, 300);
        let make = |rng: &mut super::super::tests::Rng, n: u64| {
            let mut g = Gradient::linear(Degrees(90.0));
            for i in 0..n {
                let at = LengthPercentage::px(40.0 * i as f32) + px_length(rng, 2);
                g = g.stop_at(
                    rgb(rng.unit(), rng.unit(), rng.unit()),
                    LineOffset::from(at),
                );
                if i + 1 < n && rng.below(2) == 0 {
                    g = g.hint(LineOffset::from(
                        LengthPercentage::px(40.0 * i as f32 + 20.0) + px_length(rng, 1),
                    ));
                }
            }
            g.with_repeating(true)
        };
        let n = 2 + rng.below(2);
        let first = make(&mut rng, n);
        let moved = make(&mut rng, n);
        let _ = animate(&m, k, &curve, &first);
        let _ = clock.run(1);
        let _ = animate(&m, k, &curve, &moved);
        let _ = clock.run(3 + rng.below(6) as usize);
        let m_count = n + 1;
        let target = make(&mut rng, m_count);
        let (_, shared) = animate(&m, k, &curve, &target);
        let (stops, hints) = shared.published.load().state.position_states();
        let n = n as usize;
        if stops.len() <= n {
            continue; // Not expanded (it cross-faded instead).
        }
        let v = |s: &Option<LpState>| displayed_velocity(&shared, s.as_ref(), reference);
        let period = v(&stops[n - 1]) - v(&stops[0]);
        let close = |a: f32, b: f32| (a - b).abs() <= 1e-2 * a.abs().max(b.abs()).max(50.0);
        for kk in n..stops.len() {
            let (i, turns) = (kk % n, (kk / n) as f32);
            let want = v(&stops[i]) + turns * period;
            assert!(
                close(v(&stops[kk]), want),
                "case {case}: stop {kk}: {} vs {want}",
                v(&stops[kk])
            );
            checked += 1;
        }
        for kk in n - 1..hints.len() {
            let (i, turns) = (kk % n, (kk / n) as f32);
            // An implicit interval (a boundary between periods, or no hint
            // authored) has nothing to copy.
            if i + 1 == n || hints[i].is_none() || hints[kk].is_none() {
                continue;
            }
            let want = v(&hints[i]) + turns * period;
            assert!(
                close(v(&hints[kk]), want),
                "case {case}: hint {kk}: {} vs {want}",
                v(&hints[kk])
            );
            checked += 1;
        }
    }
    assert!(checked > 100, "{checked}");
}

/// Every leaf the published state holds: (value, velocity, target).
fn published_leaves(shared: &Shared<Animated>) -> Vec<(f32, f32, f32)> {
    shared
        .published
        .load()
        .tracks
        .iter()
        .flatten()
        .map(|track| {
            let mut target = [0.0];
            track.target_into(&mut target);
            (track.value()[0], track.velocity()[0], target[0])
        })
        .collect()
}

fn assert_finite_leaves(shared: &Shared<Animated>, context: &str) {
    for (value, velocity, target) in published_leaves(shared) {
        assert!(
            value.is_finite() && velocity.is_finite() && target.is_finite(),
            "{context}: leaf ({value}, {velocity}, {target})"
        );
    }
}

/// A repeating gradient whose common cycle is not
/// representable in `f32` (its period, `f32::MAX − (−f32::MAX)`, or a stop
/// copied a period on, past `f32`) does not materialise it: as a period
/// past `f32` draws without repeating, the pair does not correspond and
/// cross-fades, the state shown unchanged.
#[test]
fn an_unrepresentable_common_cycle_cross_fades() {
    let wide = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, -f32::MAX)
        .stop_at(Color::WHITE, f32::MAX)
        .with_repeating(true);
    let three = Gradient::linear(Degrees(0.0))
        .stop_at(rgb(1.0, 0.0, 0.0), 0.0)
        .stop_at(rgb(0.0, 1.0, 0.0), 6.0)
        .stop_at(rgb(0.0, 0.0, 1.0), 12.0)
        .with_repeating(true);
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 300);
    let _ = animate(&m, k, &curve, &wide);
    let _ = clock.run(1);
    let (handle, shared) = animate(&m, k, &curve, &three);
    let (stops, _) = shared.published.load().state.position_states();
    let positions: Vec<f32> = stops
        .iter()
        .flatten()
        .map(|s| shared.leaf(s.px).0)
        .collect();
    assert_finite_leaves(&shared, "at the retarget");
    assert_eq!(
        shared.published.load().state.term_count(),
        2,
        "a cross-fade, not a materialised cycle: {positions:?}"
    );
    assert_eq!(positions, [-f32::MAX, f32::MAX], "the state shown is kept");
    assert_eq!(single(&handle.get()), &wide, "unchanged at the retarget");
    let _ = clock.run_until_settled();
    let (handle, shared) = animate(&m, k, &curve, &three);
    assert_finite_leaves(&shared, "settled");
    assert_eq!(single(&handle.get()), &three);
}

/// The period fits but a copy does not: stops at 0 and `f32::MAX` repeat
/// (period `f32::MAX`), and the second stop one period on is past `f32`.
/// The other way round, a representable state retargeted to such a
/// target, likewise cross-fades.
#[test]
fn a_copy_past_f32_cross_fades_either_way() {
    let edge = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(Color::WHITE, f32::MAX)
        .with_repeating(true);
    let three = Gradient::linear(Degrees(0.0))
        .stop_at(rgb(1.0, 0.0, 0.0), 0.0)
        .stop_at(rgb(0.0, 1.0, 0.0), 6.0)
        .stop_at(rgb(0.0, 0.0, 1.0), 12.0)
        .with_repeating(true);
    for (from, to) in [(&edge, &three), (&three, &edge)] {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = spring(0.0, 300);
        let _ = animate(&m, k, &curve, from);
        let _ = clock.run(1);
        let (handle, shared) = animate(&m, k, &curve, to);
        assert_finite_leaves(&shared, "at the retarget");
        assert_eq!(
            shared.published.load().state.term_count(),
            2,
            "a cross-fade"
        );
        assert_eq!(single(&handle.get()), from, "unchanged at the retarget");
        let _ = clock.run(5);
        assert_finite_leaves(&shared, "moving");
        let _ = clock.run_until_settled();
        let (handle, shared) = animate(&m, k, &curve, to);
        assert_finite_leaves(&shared, "settled");
        assert_eq!(single(&handle.get()), to);
    }
}

/// The class of the finding: copies whose positions fit but whose
/// velocities (a source's plus `turns` times the period's) are past `f32`
/// are not representable either, and cross-fade.
#[test]
fn copy_velocities_past_f32_cross_fade() {
    let two = |a: f32, b: f32| {
        Gradient::linear(Degrees(0.0))
            .stop_at(Color::BLACK, a)
            .stop_at(Color::WHITE, b)
            .with_repeating(true)
    };
    let three = Gradient::linear(Degrees(0.0))
        .stop_at(rgb(1.0, 0.0, 0.0), 0.0)
        .stop_at(rgb(0.0, 1.0, 0.0), 6.0)
        .stop_at(rgb(0.0, 0.0, 1.0), 12.0)
        .with_repeating(true);
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    // A short, bouncy spring across 9·10³⁵: velocities near `f32::MAX`.
    let curve = spring(0.9, 10);
    let _ = animate(&m, k, &curve, &two(0.0, 1.0));
    let _ = clock.run(1);
    let (_, shared) = animate(&m, k, &curve, &two(-4.5e35, 4.5e35));
    // A frame where the last copy of stop 1 (two periods on) would move
    // past `f32`, its position well within.
    let mut found = false;
    for _ in 0..60 {
        let _ = clock.run(1);
        let (_, first, last) = shared.published.load().state.motion_probe();
        let ((p0, v0), (p1, v1)) = (shared.leaf(first), shared.leaf(last));
        let [p0, v0, p1, v1] = [p0, v0, p1, v1].map(f64::from);
        let velocity = v1 + 2.0 * (v1 - v0);
        let position = p1 + 2.0 * (p1 - p0);
        if velocity.abs() > f64::from(f32::MAX) && position.abs() < 1e37 {
            found = true;
            break;
        }
    }
    assert!(found, "no frame moves fast enough");
    let (handle, shared) = animate(&m, k, &curve, &three);
    assert_finite_leaves(&shared, "at the retarget");
    assert_eq!(
        shared.published.load().state.term_count(),
        2,
        "a cross-fade"
    );
    assert_finite_display(&handle, &shared, "at the retarget");
}

/// A stop colour whose leaves are past `f32` (here an HSL colour some
/// 10⁶¹ in Oklab) is held whole: shown exactly as authored, at rest and
/// while it cross-fades in or out, its leaves never made.
#[test]
fn an_unrepresentable_colour_is_held_whole() {
    let huge = StopColor::new(
        ColorSpace::Hsl,
        [0.0, f32::MAX, f32::MAX].map(Component::Value),
        Component::Value(1.0),
    )
    .unwrap();
    // Non-legacy colours throughout, so the pair corresponds (one method).
    let srgb = |v: f32| {
        StopColor::new(
            ColorSpace::Srgb,
            [v; 3].map(Component::Value),
            Component::Value(1.0),
        )
        .unwrap()
    };
    let wild = Gradient::linear(Degrees(0.0)).stop(huge).stop(srgb(1.0));
    let tame = Gradient::linear(Degrees(0.0))
        .stop(srgb(0.0))
        .stop(srgb(1.0));
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 300);
    let (handle, shared) = animate(&m, k, &curve, &wild);
    assert_finite_leaves(&shared, "at rest");
    assert_eq!(single(&handle.get()), &wild, "as authored");
    let _ = clock.run(1);
    let (handle, shared) = animate(&m, k, &curve, &tame);
    assert_finite_leaves(&shared, "leaving");
    assert_eq!(
        shared.published.load().state.term_count(),
        2,
        "a cross-fade"
    );
    let _ = clock.run(5);
    let shown = flat(&handle.get());
    assert!(weight_of(&shown, &wild) > 0.0, "{shown:?}");
    let _ = clock.run_until_settled();
    let (handle, shared) = animate(&m, k, &curve, &wild);
    assert_finite_leaves(&shared, "entering");
    let _ = clock.run(5);
    assert!(weight_of(&flat(&handle.get()), &wild) > 0.0);
    let _ = clock.run_until_settled();
    let (handle, _) = animate(&m, k, &curve, &wild);
    assert_eq!(single(&handle.get()), &wild);
}

/// A size keyword whose radii are past `f32` in the box given (a corner of
/// a box some 10³⁸ across) stays a keyword, as with no box: the keyword
/// pair corresponds and the colours move, the radii never non-finite.
#[test]
fn radii_past_f32_stay_keywords() {
    let ring = |c: Color| {
        Gradient::radial(
            RadialShape::circle(CircleSize::Extent(Extent::FarthestCorner)).with_center(
                Position::new(LengthPercentage::ZERO, LengthPercentage::ZERO),
            ),
        )
        .stop(c)
        .stop(Color::WHITE)
    };
    let options = GradientAnimation {
        reference: Some(Size::new(f32::MAX, f32::MAX)),
        ..GradientAnimation::default()
    };
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 300);
    let _ = animate_with(&m, k, &curve, &ring(Color::BLACK), &options);
    let _ = clock.run(1);
    let (handle, shared) = animate_with(&m, k, &curve, &ring(rgb(1.0, 0.0, 0.0)), &options);
    assert_finite_leaves(&shared, "at the retarget");
    assert_eq!(shared.published.load().state.term_count(), 1, "corresponds");
    let _ = clock.run(3);
    assert_finite_leaves(&shared, "moving");
    let shown = handle.get();
    let Shape::Radial(shape) = single(&shown).shape() else {
        panic!("radial")
    };
    assert_eq!(
        shape.ending(),
        &Ending::Circle(CircleSize::Extent(Extent::FarthestCorner)),
        "still the keyword"
    );
}

/// A position omitted between, and a hint's midpoint between, stops so
/// far apart that their difference is past `f32` is their true midpoint
/// (blended in `f64`), not an overflow.
#[test]
fn midpoints_of_far_apart_stops_are_finite() {
    let g = |c: Color| {
        Gradient::linear(Degrees(0.0))
            .stop_at(c, -f32::MAX)
            .stop(Color::WHITE)
            .stop_at(Color::BLACK, 0.5 * f32::MAX)
    };
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 300);
    let _ = animate(&m, k, &curve, &g(Color::BLACK));
    let _ = clock.run(1);
    let (_, shared) = animate(&m, k, &curve, &g(rgb(1.0, 0.0, 0.0)));
    // Omitted on both ends, the position and the midpoint stay implicit
    // (the fix-up places them when drawn); their stand-ins are finite.
    let (stops, hints) = shared.published.load().state.position_states();
    assert!(stops[1].is_none() && hints[0].is_none());
    let form = explicit(&g(Color::BLACK), None);
    let px = |s: &LengthPercentage| s.resolve(0.0);
    let middle = -0.25 * f32::MAX;
    assert_eq!(px(&form.positions[1]), middle, "the omitted stop");
    let hint = px(&form.hints[0]);
    let want = f32::midpoint(-f32::MAX, middle);
    assert!(
        (hint - want).abs() <= 1e-6 * want.abs(),
        "a midpoint hint: {hint} vs {want}"
    );
}

/// An eased gradient whose stops and hints
/// move from `−f32::MAX` to `f32::MAX` blended them in `f32`, and the span
/// is past `f32`: infinite stops and hints by the fourth frame. Blended in
/// `f64`, every frame is finite and it rests exactly on the target.
#[test]
fn an_eased_move_across_f32_stays_finite() {
    let g = |at: f32| {
        Gradient::linear(Degrees(0.0))
            .stop_at(Color::BLACK, at)
            .hint(LineOffset::from(at))
            .stop_at(Color::WHITE, at)
    };
    let (a, b) = (g(-f32::MAX), g(f32::MAX));
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(300));
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = animate(&m, k, &curve, &a);
    let _ = clock.run(1);
    let (handle, shared) = animate(&m, k, &curve, &b);
    for frame in 0..8 {
        let _ = clock.run(1);
        assert_finite_display(&handle, &shared, &format!("frame {frame}"));
    }
    let _ = clock.run_until_settled();
    assert_eq!(single(&handle.get()), &b);
}

const EXTREMES: [f32; 13] = [
    0.0,
    1e-38,
    -1e-38,
    1e-30,
    1.0,
    -1.0,
    1e19,
    -1e19,
    1e30,
    -1e30,
    f32::MAX,
    -f32::MAX,
    f32::MIN_POSITIVE,
];

/// What a case keeps across its retargets: the shape kind (0 linear by
/// angle, 1 linear by side, 2 radial with radii, 3 radial circle, 4
/// conic, 5 radial by keyword, 6 linear to a corner), the positions' units (0 pixels, 1 percentages, 2 either or
/// both), the interpolation method, and whether it repeats.
#[derive(Clone, Copy)]
struct Family {
    kind: u64,
    units: u64,
    method: Interpolation,
    repeating: bool,
}

/// A gradient of `family` with extreme finite positions, hints and angles
/// (from `extremes`, or ordinary) and colour components (from `colours`,
/// or ordinary); `count` stops.
fn extreme_gradient(
    rng: &mut super::super::tests::Rng,
    (extremes, colours): (&[f32], &[f32]),
    family: Family,
    count: usize,
) -> Gradient {
    let Family {
        kind,
        units,
        method,
        repeating,
    } = family;
    let x = |rng: &mut super::super::tests::Rng| {
        if rng.below(2) == 0 {
            rng.pick(extremes)
        } else {
            rng.unit() * 200.0 - 50.0
        }
    };
    let lp = |rng: &mut super::super::tests::Rng| match if units < 2 { units } else { rng.below(3) }
    {
        0 => LengthPercentage::px(x(rng)),
        1 => LengthPercentage::fraction(x(rng)),
        _ => LengthPercentage::px(x(rng)) + LengthPercentage::fraction(x(rng)),
    };
    let mut g = match kind {
        0 => Gradient::linear(Degrees(x(rng))),
        1 => Gradient::linear(rng.pick(&[Side::Top, Side::Right, Side::Bottom, Side::Left])),
        2 => Gradient::radial(
            RadialShape::ellipse(EllipseSize::Radii(
                LengthPercentage::px(x(rng).abs()),
                LengthPercentage::fraction(x(rng).abs()),
            ))
            .with_center(Position::new(lp(rng), lp(rng))),
        ),
        3 => Gradient::radial(RadialShape::circle(CircleSize::Radius(
            LengthPercentage::px(x(rng).abs()),
        ))),
        4 => Gradient::conic(Degrees(x(rng)), Position::new(lp(rng), lp(rng))),
        5 => Gradient::radial(
            RadialShape::circle(CircleSize::Extent(
                rng.pick(&[Extent::ClosestSide, Extent::FarthestCorner]),
            ))
            .with_center(Position::new(lp(rng), lp(rng))),
        ),
        _ => Gradient::linear(rng.pick(&[Corner::TopLeft, Corner::BottomRight])),
    };
    let spaces = [
        ColorSpace::Srgb,
        ColorSpace::SrgbLinear,
        ColorSpace::Oklab,
        ColorSpace::Oklch,
        ColorSpace::Lab,
        ColorSpace::DisplayP3,
        ColorSpace::Hsl,
    ];
    let c = |rng: &mut super::super::tests::Rng| {
        if rng.below(2) == 0 {
            rng.pick(colours)
        } else {
            rng.unit() * 200.0 - 50.0
        }
    };
    for i in 0..count {
        let color = StopColor::new(
            rng.pick(&spaces),
            [c(rng), c(rng), c(rng)].map(Component::Value),
            Component::Value(rng.unit()),
        )
        .unwrap();
        g = match rng.below(4) {
            0 => g.stop(color),
            _ => g.stop_at(color, LineOffset::from(lp(rng))),
        };
        if i + 1 < count && rng.below(3) == 0 {
            g = g.hint(LineOffset::from(lp(rng)));
        }
    }
    g.with_interpolation(method).with_repeating(repeating)
}

fn gradient_finite(g: &Gradient) -> bool {
    let shape = match g.shape() {
        Shape::Linear(Direction::Angle(a)) => a.0.is_finite(),
        Shape::Linear(_) => true,
        Shape::Radial(shape) => {
            let ending = match shape.ending() {
                Ending::Ellipse(EllipseSize::Radii(a, b)) => a.is_finite() && b.is_finite(),
                Ending::Circle(CircleSize::Radius(r)) => r.is_finite(),
                _ => true,
            };
            ending && shape.center().x.is_finite() && shape.center().y.is_finite()
        }
        Shape::Conic { from, center } => {
            from.0.is_finite() && center.x.is_finite() && center.y.is_finite()
        }
    };
    let component = |c: Component| match c {
        Component::Value(v) => v.is_finite(),
        Component::Missing => true,
    };
    shape
        && g.items().iter().all(|item| match item {
            Item::Stop { color, at } => {
                color.components().into_iter().all(component)
                    && component(color.alpha())
                    && at.as_ref().is_none_or(|at| at.length.is_finite())
            }
            Item::Hint(at) => at.length.is_finite(),
        })
}

/// `animate` with `options`.
fn animate_with(
    m: &Motion,
    k: MotionKey,
    curve: impl Borrow<Curve>,
    g: &Gradient,
    options: impl Borrow<GradientAnimation>,
) -> (Anim<GradientMix>, Arc<Shared<Animated>>) {
    m.structured(
        k,
        curve.borrow(),
        Animated {
            gradient: g.clone(),
            options: options.borrow().clone(),
        },
    )
}

/// Every published leaf and every read gradient finite.
fn assert_finite_display(handle: &Anim<GradientMix>, shared: &Shared<Animated>, context: &str) {
    assert_finite_leaves(shared, context);
    for (g, w) in flat(&handle.get()) {
        assert!(w.is_finite(), "{context}: weight {w}");
        assert!(gradient_finite(&g), "{context}: {g:?}");
    }
}

/// Copy kk of a materialised cycle of `n` stops sits at stop kk mod n
/// shifted ⌊kk/n⌋ periods (pixels and fraction), to `f32` rounding.
fn assert_copies_shifted(
    shared: &Shared<Animated>,
    stops: &[Option<LpState>],
    n: usize,
    context: &str,
) {
    let leaves = |s: &Option<LpState>| {
        let s = s.as_ref().expect("a materialised cycle is explicit");
        [
            f64::from(shared.leaf(s.px).0),
            f64::from(shared.leaf(s.fraction).0),
        ]
    };
    let (a, b) = (leaves(&stops[0]), leaves(&stops[n - 1]));
    for kk in n..stops.len() {
        let (i, turns) = (kk % n, (kk / n) as f64);
        let (source, copy) = (leaves(&stops[i]), leaves(&stops[kk]));
        for c in 0..2 {
            let want = source[c] + turns * (b[c] - a[c]);
            let scale = want.abs().max(source[c].abs()).max(1.0);
            assert!(
                (copy[c] - want).abs() <= 1e-6 * scale,
                "{context}: copy {kk} component {c}: {} vs {want}",
                copy[c]
            );
        }
    }
}

/// The class of the above, as a property: random gradients
/// with extreme finite positions, hints, colours and angles, retargeted
/// across shape changes and stop counts (repeating ones through their
/// common cycle). Every published leaf (value, velocity, target) and every
/// read gradient is finite, and a materialised cycle's copies sit where
/// their sources are, a period on.
///
/// With `frames`, frames run between retargets (so copies are made from
/// moving states) and it settles, at rest the display the last target;
/// without, every retarget is at one instant.
fn extreme_retargets(
    seed: u64,
    (extremes, colours, boxes): (&[f32], &[f32], &[f32]),
    frames: bool,
    curves: Curves,
) {
    let mut rng = super::super::tests::Rng::new(seed);
    let cases = 300;
    let mut expanded = 0;
    for case in 0..cases {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = curves.pick(&mut rng, frames);
        let mut family = Family {
            kind: rng.below(7),
            units: rng.below(3),
            method: match rng.below(3) {
                0 => Interpolation::Default,
                1 => Interpolation::Rectangular(RectangularSpace::Oklab),
                _ => Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer),
            },
            repeating: rng.below(4) != 0,
        };
        let repeating = family.repeating;
        let n = 1 + rng.below(3) as usize;
        let first = extreme_gradient(&mut rng, (extremes, colours), family, n);
        // The stops' space and the box, sometimes changing on a retarget.
        let options_of = |rng: &mut super::super::tests::Rng| GradientAnimation {
            reference: match rng.below(4) {
                0 => None,
                1 => Some(Size::new(120.0, 80.0)),
                2 => Some(Size::new(rng.pick(boxes).abs(), rng.pick(boxes).abs())),
                _ => Some(Size::new(rng.pick(boxes).abs(), 50.0)),
            },
            stops: match rng.below(4) {
                0 | 1 => ColorAnimation::Default,
                2 => ColorAnimation::In(Interpolation::Rectangular(RectangularSpace::SrgbLinear)),
                _ => {
                    ColorAnimation::In(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Shorter))
                }
            },
        };
        let mut options = options_of(&mut rng);
        let (handle, shared) = animate_with(&m, k, &curve, &first, &options);
        assert_finite_display(&handle, &shared, &format!("case {case}: at rest"));
        let mut last = first;
        for step in 0..4 {
            if frames {
                let _ = clock.run(rng.below(4) as usize);
            }
            if rng.below(5) == 0 {
                family.kind = rng.below(7);
            }
            let count = 1 + rng.below(4) as usize;
            let target = extreme_gradient(&mut rng, (extremes, colours), family, count);
            if rng.below(4) == 0 {
                options = options_of(&mut rng);
            }
            let before = shared.published.load().state.stop_count();
            let alone = shared.published.load().state.term_count() == 1;
            let (handle, shared) = animate_with(&m, k, &curve, &target, &options);
            let context = format!("case {case} step {step} under {curve:?}: {last:?} → {target:?}");
            assert_finite_display(&handle, &shared, &context);
            for (g, _) in flat(&shared.read(true)) {
                assert!(gradient_finite(&g), "{context}: target read {g:?}");
            }
            // A materialised cycle (one term, retargeted in place): copy kk
            // is stop kk mod n a period on.
            let (stops, _) = shared.published.load().state.position_states();
            let terms = shared.published.load().state.term_count();
            // Only while the leaves still show the retarget instant's values:
            // a timing function that jumps at its start (`steps(1,
            // jump-start)`) shows each leaf's new target at once, so a copy
            // and its source no longer sit a period apart in what is shown.
            let shows_retarget_instant = match curve.kind() {
                crate::CurveKind::Ease { timing, .. } => timing.value(0.0, false) == 0.0,
                crate::CurveKind::Spring(_) => true,
            };
            if alone
                && terms == 1
                && repeating
                && before > 0
                && stops.len() > before
                && shows_retarget_instant
            {
                expanded += 1;
                assert_copies_shifted(&shared, &stops, before, &context);
            }
            if frames {
                for _ in 0..3 {
                    let _ = clock.run(1 + rng.below(3) as usize);
                    assert_finite_display(&handle, &shared, &format!("{context}: moving"));
                }
            }
            last = target;
        }
        if frames {
            let endpoint = handle.target();
            let settle = clock.run_until_settled();
            assert!(settle < 10_000, "case {case}: {curve:?} never settles");
            assert_eq!(handle.get(), endpoint, "case {case}: {curve:?} endpoint");
            let (handle, shared) = animate_with(&m, k, &curve, &last, &options);
            assert_finite_display(&handle, &shared, &format!("case {case}: settled"));
            // An even number of alternating runs comes back to where the
            // last cycle started, as a scalar track does; any other rests
            // at the target.
            if !curve.repetition().ends_at_start() {
                assert_eq!(single(&handle.get()), &last, "case {case}: at rest");
            }
        }
    }
    assert!(expanded > 10, "{expanded} cycles materialised");
}

/// The curves an [`extreme_retargets`] case runs under.
#[derive(Clone, Copy)]
enum Curves {
    /// Springs of up to 0.5 bounce, run once.
    Springs,
    /// Every curve family — springs of every bounce up to
    /// the 0.9 maximum, the CSS timing functions and custom ones that
    /// overshoot far either way, delays — each run once or repeated
    /// (counted, alternating, with gaps; for ever when no frame runs).
    Every,
}

impl Curves {
    fn pick(self, rng: &mut super::super::tests::Rng, frames: bool) -> Curve {
        // CSS keywords, overshooting `cubic-bezier`s (back in, out, in-out,
        // and far past either end), steps, and `linear()` bounces.
        let easings = [
            TimingFunction::Linear,
            TimingFunction::EASE,
            TimingFunction::EASE_IN,
            TimingFunction::EASE_OUT,
            TimingFunction::EASE_IN_OUT,
            TimingFunction::CubicBezier(0.36, 0.0, 0.66, -0.56),
            TimingFunction::CubicBezier(0.34, 1.56, 0.64, 1.0),
            TimingFunction::CubicBezier(0.68, -0.6, 0.32, 1.6),
            TimingFunction::CubicBezier(0.3, 4.0, 0.7, -3.0),
            TimingFunction::CubicBezier(0.3, -3.0, 0.7, 4.0),
            TimingFunction::STEP_START,
            TimingFunction::STEP_END,
            TimingFunction::linear([
                (None, 0.0),
                (None, 1.3),
                (None, 0.8),
                (None, 1.1),
                (None, 1.0),
            ])
            .expect("finite stops"),
            TimingFunction::linear([
                (None, 0.0),
                (None, 0.9),
                (None, 0.1),
                (None, 0.7),
                (None, 1.0),
            ])
            .expect("finite stops"),
        ];
        match self {
            Curves::Springs => spring(rng.unit() * 0.5, 100 + rng.below(300)),
            Curves::Every => {
                let millis = 50 + rng.below(300);
                let base = if rng.below(3) == 0 {
                    spring(rng.pick(&[0.0, 0.3, 0.6, 0.9]), millis)
                } else {
                    Curve::ease(
                        easings[rng.below(easings.len() as u64) as usize].clone(),
                        Duration::from_millis(millis),
                    )
                };
                let base = if rng.below(4) == 0 {
                    base.delayed(Duration::from_millis(rng.below(50)))
                } else {
                    base
                };
                let repeat = match rng.below(if frames { 6 } else { 7 }) {
                    0 | 1 => Repeat::ONCE,
                    2 => Repeat::times(2 + rng.below(2) as u32),
                    3 => Repeat::times(2 + rng.below(3) as u32).alternate(),
                    4 => Repeat::times(3).alternate(),
                    5 => Repeat::times(2 + rng.below(2) as u32)
                        .alternate()
                        .gap(Duration::from_millis(rng.below(40))),
                    _ => Repeat::forever().alternate(),
                };
                base.repeat(repeat)
            }
        }
    }
}

/// [`extreme_retargets`] across all of `f32`'s range, every retarget at
/// one instant: the animation state built is representable.
#[test]
fn extreme_retargets_build_finite_state() {
    extreme_retargets(
        4242,
        (&EXTREMES, &EXTREMES, &EXTREMES),
        false,
        Curves::Springs,
    );
}

/// [`extreme_retargets`] across all of `f32`'s range, moving, then
/// settled.
#[test]
fn extreme_retargets_move_and_settle_finite() {
    extreme_retargets(
        4343,
        (&EXTREMES, &EXTREMES, &EXTREMES),
        true,
        Curves::Springs,
    );
}

/// [`extreme_retargets_build_finite_state`] under every curve family,
/// eased and repeating ones too.
#[test]
fn extreme_retargets_build_finite_state_under_every_curve() {
    extreme_retargets(
        4444,
        (&EXTREMES, &EXTREMES, &EXTREMES),
        false,
        Curves::Every,
    );
}

/// [`extreme_retargets_move_and_settle_finite`] under every curve family,
/// eased and repeating ones too: an eased move across
/// `f32` blends in `f64`, an overshoot past it saturates.
#[test]
fn extreme_retargets_move_and_settle_finite_under_every_curve() {
    extreme_retargets(4545, (&EXTREMES, &EXTREMES, &EXTREMES), true, Curves::Every);
}

/// Through a gradient animation: a timing function that yields `NaN` (a
/// `cubic-bezier` with a `NaN` control point) holds the gradient
/// currently shown, the one it moves from, and comes to rest on the target.
#[test]
fn an_easing_returning_nan_holds_the_gradient_shown() {
    let a = linear(0.0, rgb(1.0, 0.0, 0.0), rgb(0.0, 0.0, 1.0));
    let b = linear(80.0, rgb(0.0, 1.0, 0.0), rgb(1.0, 1.0, 1.0));
    for (easing, window) in [(
        TimingFunction::CubicBezier(0.5, f32::NAN, 0.5, 0.5),
        0.0..1.0,
    )] {
        // Progress in exact eighths (frames of 1/16 s, under the longest
        // frame the engine spends).
        let curve = Curve::ease(easing.clone(), Duration::from_millis(500));
        let m = Motion::new();
        // Declarations are stamped at the first frame: what follows is
        // timed from it, however long building the gradients takes.
        let epoch = Instant::now();
        crate::testing::declare_at(&m, Some(epoch));
        let k = key!();
        let _ = animate(&m, k, &curve, &a);
        let start = epoch;
        let _ = m.tick(start);
        let (handle, _) = animate(&m, k, &curve, &b);
        let _ = m.tick(start);
        // What is shown at the start: `a` (in the interpolation it moves
        // in).
        let mut shown = single(&handle.get()).clone();
        assert_eq!(angle_of(&shown), 0.0);
        // The second tick at `start` starts the run: frame `f` shows progress
        // `f/8`.
        for frame in 1..=8_u32 {
            let _ = m.tick(start + Duration::from_micros(62_500 * u64::from(frame)));
            let p = frame as f32 / 8.0;
            let now = single(&handle.get()).clone();
            if p < 1.0 && window.contains(&p) {
                assert_eq!(now, shown, "{easing:?}: frame {frame} (progress {p}): held");
            } else if p < 1.0 {
                let angle = angle_of(&now);
                assert!(
                    (angle - 80.0 * p).abs() < 1e-3,
                    "{easing:?}: frame {frame} (progress {p}): {now:?}"
                );
            }
            shown = now;
        }
        assert_eq!(single(&handle.get()), &b, "{easing:?}: at rest");
    }
}

#[test]
fn gradient_angle_and_target_follow_the_scalar_through_finite_repeats() {
    for repeat in [
        Repeat::ONCE,
        Repeat::times(2),
        Repeat::times(2).alternate(),
        Repeat::times(3).alternate(),
    ] {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let (k, scalar_key) = (key!(), key!());
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100)).repeat(repeat);
        let gradient = |angle| linear(angle, Color::BLACK, Color::WHITE);
        let handle = m.to(k, &curve, gradient(0.0));
        let scalar = m.to(scalar_key, &curve, 0.0);
        let _ = m.to(k, &curve, gradient(90.0));
        let _ = m.to(scalar_key, &curve, 90.0);
        assert_eq!(angle_of(single(&handle.target())), scalar.target());
        for _ in 0..25 {
            let _ = clock.run(1);
            assert_eq!(angle_of(single(&handle.get())), scalar.get());
        }
        assert!(!handle.is_animating());
        if !repeat.ends_at_start() {
            assert_eq!(single(&handle.get()), &gradient(90.0));
        }
    }
}

#[test]
fn rebuilding_a_returned_repeating_gradient_keeps_its_common_cycle() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
        .repeat(Repeat::times(2).alternate());
    let start = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(Color::WHITE, 10.0)
        .with_repeating(true);
    let goal = start.clone().stop_at(Color::BLACK, 12.0);
    let _ = m.to(k, &curve, start);
    let handle = m.to(k, &curve, goal.clone());
    let endpoint = handle.target();
    let stops = single(&endpoint)
        .items()
        .iter()
        .filter(|item| matches!(item, Item::Stop { .. }))
        .count();
    assert_eq!(stops, 6);
    let _ = clock.run_until_settled();
    assert_eq!(handle.get(), endpoint);
    let _ = m.to(k, &curve, goal);
    assert_eq!(handle.get(), endpoint);
}

#[test]
fn a_returned_crossfade_can_recurve_toward_its_declaration() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let once = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let alternate = once.clone().repeat(Repeat::times(2).alternate());
    let start = linear(0.0, Color::BLACK, Color::WHITE);
    let goal = radial(Color::WHITE, Color::BLACK);
    let _ = m.to(k, &alternate, start.clone());
    let handle = m.to(k, &alternate, goal.clone());
    let _ = clock.run_until_settled();
    assert_eq!(single(&handle.get()), &start);
    let _ = m.to(k, &once, goal.clone());
    assert_eq!(single(&handle.target()), &goal);
    let _ = clock.run_until_settled();
    assert_eq!(single(&handle.get()), &goal);
}

fn length_stop_rings(shape: RadialShape, center_x: f32) -> Gradient {
    Gradient::radial(shape.with_center(Position::new(center_x, 30.0)))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(Color::WHITE, 10.0)
}

fn check_ring_samples(shown: &GradientMix, expected: &Gradient, center_x: f32) {
    let size = Size::new(100.0, 60.0);
    let actual = single(shown).resolve(size).unwrap();
    let expected = expected.resolve(size).unwrap();
    assert!((actual.line_length() - expected.line_length()).abs() < 1e-4);
    for [dx, dy] in [[0.0, 15.0], [0.0, 4.0], [3.0, 4.0], [5.0, 0.0]] {
        let point = [center_x + dx, 30.0 + dy];
        let actual = actual.sample_at(point.map(f64::from), Encoding::Linear);
        let expected = expected.sample_at(point.map(f64::from), Encoding::Linear);
        for (a, b) in actual.into_iter().zip(expected) {
            assert!(
                (a - b).abs() < 1e-4,
                "at {point:?}: {actual:?} vs {expected:?}"
            );
        }
    }
}

#[test]
fn moving_zero_radius_circles_keep_their_length_stop_rings() {
    let circle = |r: f32| RadialShape::circle(CircleSize::Radius(r.into()));
    for initial_radius in [0.0, 8.0] {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = spring(0.7, 400);
        let _ = animate(
            &m,
            k,
            &curve,
            &length_stop_rings(circle(initial_radius), 20.0),
        );
        let (handle, shared) = animate(&m, k, &curve, &length_stop_rings(circle(0.0), 60.0));
        let (x, radii) = shared.published.load().state.radial_probe();
        let rx = radii.unwrap().0;
        let mut crossed_zero = false;
        for _ in 0..120 {
            let _ = clock.run(1);
            let x = shared.leaf(x).0;
            let r = shared.leaf(rx).0;
            crossed_zero |= r < 0.0;
            check_ring_samples(&handle.get(), &length_stop_rings(circle(r.max(0.0)), x), x);
        }
        assert_eq!(crossed_zero, initial_radius > 0.0);
    }
}

#[test]
fn circle_and_ellipse_interpolate_both_axes_and_keep_their_endpoints() {
    let circle = RadialShape::circle(CircleSize::Radius(0.0.into()));
    let ellipse = |rx: f32, ry: f32| RadialShape::ellipse(EllipseSize::Radii(rx.into(), ry.into()));
    for (rx, ry) in [(0.0, 0.0), (20.0, 10.0)] {
        for reverse in [false, true] {
            let m = Motion::new();
            // Declarations are stamped at the first frame: what follows is
            // timed from it, however long building the gradients takes.
            let epoch = Instant::now();
            crate::testing::declare_at(&m, Some(epoch));
            let k = key!();
            let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
            let expected = |t| {
                let shape = if t == 0.0 {
                    circle.clone()
                } else {
                    ellipse(rx * t, ry * t)
                };
                length_stop_rings(shape, 20.0 + 40.0 * t)
            };
            let progress = |ms: u64| {
                if reverse {
                    1.0 - ms as f32 / 100.0
                } else {
                    ms as f32 / 100.0
                }
            };
            let _ = m.to(k, &curve, expected(progress(0)));
            let handle = m.to(k, &curve, expected(progress(100)));
            let start = epoch;
            for ms in [0, 25, 50, 75, 100] {
                let _ = m.tick(start + Duration::from_millis(ms));
                let t = progress(ms);
                check_ring_samples(&handle.get(), &expected(t), 20.0 + 40.0 * t);
            }
        }
    }
}

#[test]
fn vivid_hwb_and_hsl_colours_animate_their_hue() {
    let hwb = |h: f32, w: f32, b: f32| {
        StopColor::new(
            ColorSpace::Hwb,
            [h, w, b].map(Component::Value),
            Component::Value(1.0),
        )
        .unwrap()
    };
    let a = Gradient::linear(Side::Right)
        .stop(hwb(120.0, 10.0, 10.0))
        .stop(Color::BLACK);
    let b = Gradient::linear(Side::Right)
        .stop(hwb(240.0, 10.0, 10.0))
        .stop(Color::BLACK);
    let options = GradientAnimation {
        stops: ColorAnimation::In(Interpolation::Polar(
            super::super::PolarSpace::Hwb,
            HueMethod::Shorter,
        )),
        ..Default::default()
    };
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let k = key!();
    let start = epoch;
    let _ = animate_with(&m, k, &curve, &a, &options);
    let (handle, shared) = animate_with(&m, k, &curve, &b, &options);
    let _ = m.tick(start);
    let _ = m.tick(start + Duration::from_millis(50));
    let hue_leaf = shared.published.load().state.hue_leaf(0).unwrap();
    let mid_hue = shared.leaf(hue_leaf).0;
    assert!(
        (mid_hue - 180.0).abs() < 1.0,
        "vivid HWB hue should animate through 180°, got {mid_hue}"
    );
    let _ = m.tick(start + Duration::from_millis(100));
    let end_hue = shared.leaf(hue_leaf).0;
    assert!(
        (end_hue - 240.0).abs() < 1e-3,
        "vivid HWB hue should reach 240°, got {end_hue}"
    );
    assert_eq!(single(&handle.get()), &b);

    // HSL with lightness 0 (black): its authored hue is not powerless (only
    // a converted one is), so it turns from 10° to 200° the shorter way,
    // down through 0°.
    let hsl = |h: f32, s: f32, l: f32| {
        StopColor::new(
            ColorSpace::Hsl,
            [h, s, l].map(Component::Value),
            Component::Value(1.0),
        )
        .unwrap()
    };
    let dark = Gradient::linear(Side::Right)
        .stop(hsl(10.0, 100.0, 0.0))
        .stop(Color::BLACK);
    let vivid = Gradient::linear(Side::Right)
        .stop(hsl(200.0, 80.0, 50.0))
        .stop(Color::BLACK);
    let hsl_opts = GradientAnimation {
        stops: ColorAnimation::In(Interpolation::Polar(
            super::super::PolarSpace::Hsl,
            HueMethod::Shorter,
        )),
        ..Default::default()
    };
    let k2 = key!();
    let _ = animate_with(&m, k2, &curve, &dark, &hsl_opts);
    let (_, shared2) = animate_with(&m, k2, &curve, &vivid, &hsl_opts);
    let _ = m.tick(start + Duration::from_millis(100));
    let _ = m.tick(start + Duration::from_millis(120));
    let hue_leaf2 = shared2.published.load().state.hue_leaf(0).unwrap();
    let jumped_hue = shared2.leaf(hue_leaf2).0;
    assert!(
        (-160.0..10.0).contains(&jumped_hue),
        "authored HSL l=0 hue should turn the short way from 10°, got {jumped_hue}"
    );
}

#[test]
fn prune_never_leaves_terms_empty() {
    use std::collections::HashMap;

    use crate::structured::{Leaves, Structure};

    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let mut map = HashMap::new();
    let mut tracks = Vec::new();
    let mut ordinals = Vec::new();
    let mut free = Vec::new();
    let mut salt = 0;
    let cx = crate::track::Context::detached();
    let mut leaves = Leaves {
        key: key!(),
        group: 1,
        curve,
        tier: None,
        clock: 0,
        cx: &cx,
        map: &mut map,
        tracks: &mut tracks,
        ordinals: &mut ordinals,
        free: &mut free,
        salt: &mut salt,
        mutated: false,
        one_shot: false,
    };
    let anim = Animated {
        gradient: linear(0.0, rgb(1.0, 0.0, 0.0), Color::BLACK),
        options: GradientAnimation::default(),
    };
    let mut state = anim.rest(&mut leaves);
    // Force the sole term's weight to rest at 0.0 (synthesising the
    // all-terms-prunable edge case).
    let w = state.terms[0].weight;
    leaves.reseat(w, 0.0, 0.0, 0.0);
    assert!(leaves.rests_at(w, 0.0));

    Animated::prune(&mut state, &mut leaves);
    assert_eq!(
        state.terms.len(),
        1,
        "prune must preserve at least one surviving term"
    );
    let mix = Animated::read(&state, &Live_Now(&leaves));
    assert_eq!(mix.terms().len(), 1);
}

#[test]
fn rebase_if_clipped_preserves_anticipating_active_term() {
    // `t·(2t − 1)` exactly, as a `cubic-bezier` (its x linear in its
    // parameter): dips to -0.125 at t = 0.25 before rising to 1.0 at t = 1.0.
    let anticipate = TimingFunction::CubicBezier(1.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0, 0.0);

    let m = Motion::new();

    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let ease = Curve::ease(anticipate, Duration::from_millis(200));
    let start_grad = conic(rgb(1.0, 0.0, 0.0), Color::BLACK);
    let linear_0 = linear(0.0, rgb(0.0, 1.0, 0.0), Color::WHITE);
    let linear_90 = linear(90.0, rgb(0.0, 1.0, 0.0), Color::WHITE);

    let _ = animate(&m, k, &ease, &start_grad);
    let start = epoch;
    let _ = m.tick(start);

    // Cross-fade from conic to linear_0 under an anticipating easing.
    let (_, shared) = animate(&m, k, &ease, &linear_0);
    let _ = m.tick(start + Duration::from_millis(1)); // anchor the entering leaf
    let _ = m.tick(start + Duration::from_millis(51)); // t = 0.25 -> weight = -0.125

    let weights = shared.published.load().state.weight_leaves();
    assert_eq!(weights.len(), 2);
    let entering_weight = shared.leaf(weights[1]).0;
    assert!(
        entering_weight < 0.0,
        "expected anticipating weight < 0, got {entering_weight}"
    );

    // Retarget to linear_90 (corresponds to the anticipating term linear_0!).
    // If rebase_if_clipped dropped the active anticipating term, linear_90 would
    // start from scratch at 90° instead of animating from 0° -> 90°.
    let (_, shared2) = animate(
        &m,
        k,
        Curve::ease(TimingFunction::Linear, Duration::from_millis(100)),
        &linear_90,
    );
    let _ = m.tick(start + Duration::from_millis(51));
    let state = shared2.published.load();
    assert_eq!(state.state.term_count(), 2);
    let live_angle = state
        .state
        .terms
        .iter()
        .find_map(|term| match &term.body {
            Body::Live(Live {
                geometry: GeometryState::Linear { angle, .. },
                ..
            }) => Some(shared2.leaf(*angle).0),
            _ => None,
        })
        .expect("expected a live linear term");
    assert!(
        live_angle.abs() < 1.0,
        "anticipating linear term should be matched and start near 0°, got {live_angle}°"
    );
}

#[test]
fn non_positive_reference_keeps_corner_as_keyword() {
    let g = Gradient::linear(Corner::TopRight)
        .stop(Color::BLACK)
        .stop(Color::WHITE);
    for bad in [
        Size::ZERO,
        Size::new(0.0, 100.0),
        Size::new(100.0, 0.0),
        Size::new(-10.0, 20.0),
    ] {
        let form = explicit(&g, Some(bad));
        assert_eq!(
            form.geometry,
            Geometry::Corner(Corner::TopRight),
            "bad reference {bad:?} should not produce a linear angle"
        );
    }
    let valid = explicit(&g, Some(Size::new(100.0, 100.0)));
    assert!(matches!(
        valid.geometry,
        Geometry::Linear { keyword: true, .. }
    ));
}

/// Settling on a legacy colour after a Display-P3 transition must
/// refresh `LeafSpace` back to legacy sRGB so a subsequent legacy→legacy
/// transition matches a fresh key bit-for-bit.
#[test]
fn settled_legacy_stop_after_wide_gamut_interpolates_in_srgb_like_a_fresh_key() {
    let p3_green = StopColor::new(
        ColorSpace::DisplayP3,
        [
            Component::Value(0.0),
            Component::Value(1.0),
            Component::Value(0.0),
        ],
        Component::Value(1.0),
    )
    .expect("valid Display-P3 colour");
    let legacy_red = StopColor::from(rgb(1.0, 0.0, 0.0));
    let legacy_blue = StopColor::from(rgb(0.0, 0.0, 1.0));

    let g_p3 = Gradient::linear(Degrees(90.0))
        .stop(p3_green)
        .stop(Color::WHITE);
    let g_red = Gradient::linear(Degrees(90.0))
        .stop(legacy_red)
        .stop(Color::WHITE);
    let g_blue = Gradient::linear(Degrees(90.0))
        .stop(legacy_blue)
        .stop(Color::WHITE);

    let ease = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));

    let m = Motion::new();

    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k_reused = key!();
    let k_fresh = key!();

    // 1. Transition Display-P3 green → legacy red, then settle completely.
    let _ = animate(&m, k_reused, &ease, &g_p3);
    let _ = animate(&m, k_reused, &ease, &g_red);
    let mut t = epoch;
    let _ = m.tick(t);
    for _ in 0..4 {
        t += Duration::from_millis(40);
        let _ = m.tick(t);
    }

    // 2. Now seed a fresh key at legacy red, and retarget both to legacy blue.
    let _ = animate(&m, k_fresh, &ease, &g_red);
    let (h_reused, _) = animate(&m, k_reused, &ease, &g_blue);
    let (h_fresh, _) = animate(&m, k_fresh, &ease, &g_blue);

    // 3. Advance to exact t = 0.5 (50ms): declarations made while idle
    // are stamped at the last frame.
    t += Duration::from_millis(50);
    let _ = m.tick(t);

    let reused_mid = stop_color(single(&h_reused.get()), 0);
    let fresh_mid = stop_color(single(&h_fresh.get()), 0);
    assert_eq!(reused_mid.space(), ColorSpace::Srgb);
    assert!(reused_mid.is_legacy());
    assert_eq!(
        reused_mid, fresh_mid,
        "midpoint after settled P3→legacy transition must match fresh legacy→legacy bit-for-bit"
    );

    // 4. Defensive retarget path: a key settled on legacy red under explicit
    // Oklab that switches back to `ColorAnimation::Default` on retarget to
    // legacy blue must also interpolate in sRGB identically to `fresh_mid`.
    let m_opt = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m_opt, Some(epoch));
    let k_opt = key!();
    let oklab_opts = GradientAnimation {
        stops: ColorAnimation::In(Interpolation::Rectangular(RectangularSpace::Oklab)),
        ..GradientAnimation::default()
    };
    let _ = m_opt.to_with(k_opt, &ease, g_red, oklab_opts);
    let h_opt = m_opt.to_with(k_opt, &ease, g_blue, GradientAnimation::default());
    let t_opt = epoch;
    let _ = m_opt.tick(t_opt);
    let _ = m_opt.tick(t_opt + Duration::from_millis(50));
    assert_eq!(
        stop_color(single(&h_opt.get()), 0),
        fresh_mid,
        "retargeting settled stop after options.stops reset must also match fresh legacy→legacy"
    );
}

/// Switching a moving red stop
/// near the `0°/360°` hue boundary into a polar space unwraps its hue velocity
/// (no yellow flash, no cross-fade fallback).
#[test]
fn gradient_stop_polar_space_switch_unwraps_hue_velocity() {
    let stop_grad = |c: Color| Gradient::linear(Degrees(90.0)).stop(c).stop(Color::WHITE);

    for polar in [PolarSpace::Hsl, PolarSpace::Hwb] {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = spring(0.2, 300);
        let opts_polar = GradientAnimation {
            stops: ColorAnimation::In(Interpolation::Polar(polar, HueMethod::Shorter)),
            ..GradientAnimation::default()
        };

        let _ = m.to_with(
            k,
            &curve,
            stop_grad(rgb(1.0, 0.05, 0.16)),
            GradientAnimation::default(),
        );
        let (handle, _) = m.structured(
            k,
            &curve,
            Animated {
                gradient: stop_grad(rgb(1.0, 0.16, 0.05)),
                options: GradientAnimation::default(),
            },
        );

        let mut reached = false;
        for _ in 0..40 {
            let _ = clock.run(1);
            let c = stop_color(single(&handle.get()), 0);
            let [
                Component::Value(_),
                Component::Value(g),
                Component::Value(b),
            ] = c.components()
            else {
                panic!("expected sRGB values");
            };
            if g < b && (b - g) < 0.03 {
                reached = true;
                break;
            }
        }
        assert!(reached, "{polar:?}: failed to reach hue wrap boundary");

        let (handle, shared) = m.structured(
            k,
            &curve,
            Animated {
                gradient: stop_grad(rgb(1.0, 0.12, 0.10)),
                options: opts_polar,
            },
        );
        assert_eq!(
            shared.published.load().state.term_count(),
            1,
            "{polar:?}: must stay live (1 term), not cross-fade"
        );
        let hue_leaf = shared.published.load().state.hue_leaf(0).unwrap();
        let (_, hue_vel) = shared.leaf(hue_leaf);
        assert!(
            hue_vel.abs() < 1000.0,
            "{polar:?}: hue velocity blew up across 0°/360° wrap: {hue_vel}°/s"
        );
        for frame in 0..40 {
            let _ = clock.run(1);
            let c = stop_color(single(&handle.get()), 0);
            let [Component::Value(h), _, _] = c.components() else {
                panic!("expected polar components");
            };
            let dist_from_red = (h.rem_euclid(360.0)).min(360.0 - h.rem_euclid(360.0));
            assert!(
                dist_from_red < 30.0,
                "{polar:?} frame {frame}: hue flashed away from red: {h}°"
            );
        }
    }
}

/// Switching a moving achromatic
/// stop into any polar space keeps one live term without `NaN` cross-fade
/// fallback.
#[test]
fn gradient_stop_achromatic_polar_space_switch_stays_live() {
    let stop_grad = |c: Color| Gradient::linear(Degrees(90.0)).stop(c).stop(Color::WHITE);

    for polar in [
        PolarSpace::Hsl,
        PolarSpace::Hwb,
        PolarSpace::Lch,
        PolarSpace::Oklch,
    ] {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = spring(0.0, 400);
        let opts_polar = GradientAnimation {
            stops: ColorAnimation::In(Interpolation::Polar(polar, HueMethod::Shorter)),
            ..GradientAnimation::default()
        };

        let _ = m.to_with(
            k,
            &curve,
            stop_grad(rgb(0.3, 0.3, 0.3)),
            GradientAnimation::default(),
        );
        let _ = m.to_with(
            k,
            &curve,
            stop_grad(rgb(0.7, 0.7, 0.7)),
            GradientAnimation::default(),
        );
        let _ = clock.run(4);

        let (_, shared) = m.structured(
            k,
            &curve,
            Animated {
                gradient: stop_grad(rgb(1.0, 0.0, 0.0)),
                options: opts_polar,
            },
        );
        assert_eq!(
            shared.published.load().state.term_count(),
            1,
            "{polar:?}: moving achromatic stop must not bail out into cross-fade"
        );
        assert_finite_leaves(&shared, "achromatic cross-space switch");
    }
}

/// Helper: animates stop 0 linearly over 100ms from `from` to
/// `to` and returns stop 0's colour at exact `t = 0.5`.
fn linear_midpoint_stop_color(from: StopColor, to: StopColor) -> StopColor {
    let grad = |c: StopColor| {
        Gradient::linear(Degrees(90.0))
            .stop(c)
            .stop(StopColor::oklab(1.0, 0.0, 0.0))
    };
    let ease = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(&m, k, &ease, &grad(from));
    let (h, _) = animate(&m, k, &ease, &grad(to));
    let t0 = epoch;
    let _ = m.tick(t0);
    let _ = m.tick(t0 + Duration::from_millis(50));
    stop_color(single(&h.get()), 0)
}

/// Missing gradient-stop components and missing alpha on a
/// settled stop must carry forward per CSS Color 4 §13.4–13.5 for same-space,
/// missing-alpha, and cross-space analogous missing transitions.
#[test]
fn missing_gradient_stop_components_and_alpha_carry_forward() {
    let oklab_c =
        |l, a, b, alpha| StopColor::new(ColorSpace::Oklab, [l, a, b], alpha).expect("valid Oklab");
    let lab_c =
        |l, a, b, alpha| StopColor::new(ColorSpace::Lab, [l, a, b], alpha).expect("valid Lab");

    // 1. Exact reproducer: `Oklab(0.5, none, 0) -> Oklab(0.6, 0.2, 0)` gives
    // `(0.55, 0.20, 0)` at t = 0.5, NOT `(0.55, 0.10, 0)`.
    let mid = linear_midpoint_stop_color(
        oklab_c(
            Component::Value(0.5),
            Component::Missing,
            Component::Value(0.0),
            Component::Value(1.0),
        ),
        oklab_c(
            Component::Value(0.6),
            Component::Value(0.2),
            Component::Value(0.0),
            Component::Value(1.0),
        ),
    );
    assert_eq!(mid.space(), ColorSpace::Oklab);
    let [
        Component::Value(l),
        Component::Value(a),
        Component::Value(b),
    ] = mid.components()
    else {
        panic!("expected present midpoint components, got {mid:?}");
    };
    assert!((l - 0.55).abs() < 1e-4, "expected L = 0.55, got {l}");
    assert!((a - 0.20).abs() < 1e-4, "expected a = 0.20, got {a}");
    assert!(b.abs() < 1e-4, "expected b = 0.0, got {b}");
    assert_eq!(mid.alpha(), Component::Value(1.0));

    // 2. Missing alpha carry-forward: `alpha: none -> 0.8` keeps colour intact
    // at alpha `0.8` instead of darkening via zero premultiplication.
    let mid = linear_midpoint_stop_color(
        oklab_c(
            Component::Value(0.5),
            Component::Value(0.1),
            Component::Value(0.0),
            Component::Missing,
        ),
        oklab_c(
            Component::Value(0.6),
            Component::Value(0.2),
            Component::Value(0.0),
            Component::Value(0.8),
        ),
    );
    let [
        Component::Value(l),
        Component::Value(a),
        Component::Value(b),
    ] = mid.components()
    else {
        panic!("expected present components, got {mid:?}");
    };
    let Component::Value(alpha) = mid.alpha() else {
        panic!("expected carried alpha 0.8, got {:?}", mid.alpha());
    };
    assert!((l - 0.55).abs() < 1e-4, "expected L = 0.55, got {l}");
    assert!((a - 0.15).abs() < 1e-4, "expected a = 0.15, got {a}");
    assert!(b.abs() < 1e-4, "expected b = 0.0, got {b}");
    assert!(
        (alpha - 0.8).abs() < 1e-4,
        "expected alpha = 0.8, got {alpha}"
    );

    // 3. Cross-space analogous missing: `Lab(50, none, 0) -> Oklab(0.6, 0.2, 0)`.
    let mid = linear_midpoint_stop_color(
        lab_c(
            Component::Value(50.0),
            Component::Missing,
            Component::Value(0.0),
            Component::Value(1.0),
        ),
        oklab_c(
            Component::Value(0.6),
            Component::Value(0.2),
            Component::Value(0.0),
            Component::Value(1.0),
        ),
    );
    assert_eq!(mid.space(), ColorSpace::Oklab);
    let [_, Component::Value(a), _] = mid.components() else {
        panic!("expected present midpoint components, got {mid:?}");
    };
    assert!(
        (a - 0.20).abs() < 1e-4,
        "Lab(50, none, 0) -> Oklab(0.6, 0.2, 0) must carry a = 0.20, got {a}"
    );
}

/// Mid-flight doubly-missing colour channel `a` stays
/// `Component::Missing` on read and carries forward cleanly when retargeted to
/// a present target.
#[test]
fn mid_flight_doubly_missing_gradient_stop_channel_carries_forward() {
    let oklab_c =
        |l, a, b, alpha| StopColor::new(ColorSpace::Oklab, [l, a, b], alpha).expect("valid Oklab");
    let grad_of = |c: StopColor| {
        Gradient::linear(Degrees(90.0))
            .stop(c)
            .stop(StopColor::oklab(1.0, 0.0, 0.0))
    };
    let ease = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));

    let m = Motion::new();

    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(
        &m,
        k,
        &ease,
        &grad_of(oklab_c(
            Component::Value(0.5),
            Component::Missing,
            Component::Value(0.0),
            Component::Value(1.0),
        )),
    );
    let (h, _) = animate(
        &m,
        k,
        &ease,
        &grad_of(oklab_c(
            Component::Value(0.6),
            Component::Missing,
            Component::Value(0.0),
            Component::Value(1.0),
        )),
    );
    let mut t = epoch;
    let _ = m.tick(t);
    t += Duration::from_millis(50);
    let _ = m.tick(t);

    let mid1 = stop_color(single(&h.get()), 0);
    assert_eq!(mid1.components()[1], Component::Missing);
    let Component::Value(l1) = mid1.components()[0] else {
        panic!("expected present L");
    };
    assert!((l1 - 0.55).abs() < 1e-4, "expected L = 0.55, got {l1}");

    let (h, _) = animate(
        &m,
        k,
        &ease,
        &grad_of(oklab_c(
            Component::Value(0.7),
            Component::Value(0.2),
            Component::Value(0.0),
            Component::Value(1.0),
        )),
    );
    t += Duration::from_millis(50);
    let _ = m.tick(t);
    let mid2 = stop_color(single(&h.get()), 0);
    let [
        Component::Value(l2),
        Component::Value(a2),
        Component::Value(b2),
    ] = mid2.components()
    else {
        panic!("expected present components after retarget, got {mid2:?}");
    };
    assert!((l2 - 0.625).abs() < 1e-4, "expected L = 0.625, got {l2}");
    assert!((a2 - 0.20).abs() < 1e-4, "expected a = 0.20, got {a2}");
    assert!(b2.abs() < 1e-4);
}

/// Mid-flight doubly-missing alpha stays `Component::Missing`
/// (unpremultiplied) on read, then carries forward and re-premultiplies cleanly
/// when retargeted to a present alpha.
#[test]
fn mid_flight_doubly_missing_gradient_stop_alpha_carries_forward() {
    let oklab_c =
        |l, a, b, alpha| StopColor::new(ColorSpace::Oklab, [l, a, b], alpha).expect("valid Oklab");
    let grad_of = |c: StopColor| {
        Gradient::linear(Degrees(90.0))
            .stop(c)
            .stop(StopColor::oklab(1.0, 0.0, 0.0))
    };
    let ease = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));

    let m = Motion::new();

    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(
        &m,
        k,
        &ease,
        &grad_of(oklab_c(
            Component::Value(0.5),
            Component::Value(0.1),
            Component::Value(0.0),
            Component::Missing,
        )),
    );
    let (h, _) = animate(
        &m,
        k,
        &ease,
        &grad_of(oklab_c(
            Component::Value(0.6),
            Component::Value(0.1),
            Component::Value(0.0),
            Component::Missing,
        )),
    );
    let mut t = epoch;
    let _ = m.tick(t);
    t += Duration::from_millis(50);
    let _ = m.tick(t);

    let mid1 = stop_color(single(&h.get()), 0);
    assert_eq!(mid1.alpha(), Component::Missing);
    let [Component::Value(l1), Component::Value(a1), _] = mid1.components() else {
        panic!("expected present components, got {mid1:?}");
    };
    assert!((l1 - 0.55).abs() < 1e-4, "expected L = 0.55, got {l1}");
    assert!((a1 - 0.10).abs() < 1e-4, "expected a = 0.10, got {a1}");

    let (h, _) = animate(
        &m,
        k,
        &ease,
        &grad_of(oklab_c(
            Component::Value(0.7),
            Component::Value(0.2),
            Component::Value(0.0),
            Component::Value(0.8),
        )),
    );
    t += Duration::from_millis(50);
    let _ = m.tick(t);
    let mid2 = stop_color(single(&h.get()), 0);
    let [Component::Value(l2), Component::Value(a2), _] = mid2.components() else {
        panic!("expected present components, got {mid2:?}");
    };
    let Component::Value(alpha2) = mid2.alpha() else {
        panic!("expected carried alpha 0.8, got {:?}", mid2.alpha());
    };
    assert!((l2 - 0.625).abs() < 1e-4, "expected L = 0.625, got {l2}");
    assert!((a2 - 0.15).abs() < 1e-4, "expected a = 0.15, got {a2}");
    assert!(
        (alpha2 - 0.8).abs() < 1e-4,
        "expected alpha = 0.8, got {alpha2}"
    );
}

/// Mixed-unit gradient discrete switches respect
/// `Repeat::ONCE.reverse()`, delayed reversal, and
/// `Repeat::times(2).alternate()`.
#[test]
fn reversed_and_alternating_mixed_unit_gradient_switch_respects_direction() {
    let a = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, LineOffset::fraction(0.0))
        .stop_at(Color::WHITE, LineOffset::fraction(1.0));
    let b = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(Color::WHITE, 100.0);

    // 1. Reversed linear ease: starts at `b` at t = 0, stays `b` at 25 ms,
    // switches to `a` past 50 ms, settles at `a` at 100 ms.
    let rev = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
        .repeat(Repeat::ONCE.reverse());
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = m.to(k, &rev, a.clone());
    let handle = m.to(k, &rev, b.clone());
    assert_eq!(single(&handle.target()), &a);
    assert_eq!(single(&handle.get()), &b, "t = 0 must show target `b`");
    let t0 = epoch;
    let _ = m.tick(t0);
    let _ = m.tick(t0 + Duration::from_millis(25));
    assert_eq!(single(&handle.get()), &b, "at 25 ms must still show `b`");
    let _ = m.tick(t0 + Duration::from_millis(60));
    assert_eq!(single(&handle.get()), &a, "at 60 ms must switch to `a`");
    let _ = m.tick(t0 + Duration::from_millis(100));
    assert_eq!(single(&handle.get()), &a, "at 100 ms must settle at `a`");
    assert!(!handle.is_animating());

    // 2. Delayed reversed: holds `a` during 50 ms delay, then `b -> a`.
    let delayed_rev = rev.clone().delayed(Duration::from_millis(50));
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = m.to(k, &delayed_rev, a.clone());
    let handle = m.to(k, &delayed_rev, b.clone());
    assert_eq!(single(&handle.get()), &a);
    let t0 = epoch;
    let _ = m.tick(t0);
    let _ = m.tick(t0 + Duration::from_millis(40));
    assert_eq!(single(&handle.get()), &a, "holds `a` during delay");
    let _ = m.tick(t0 + Duration::from_millis(51));
    assert_eq!(single(&handle.get()), &b, "jumps to `b` when delay ends");
    let _ = m.tick(t0 + Duration::from_millis(110));
    assert_eq!(
        single(&handle.get()),
        &a,
        "switches back to `a` past 100 ms"
    );
    let _ = m.tick(t0 + Duration::from_millis(151));
    assert_eq!(single(&handle.get()), &a);
    assert!(!handle.is_animating());

    // 3. Alternating 2-run: `a -> b -> a`.
    let alt = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
        .repeat(Repeat::times(2).alternate());
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = m.to(k, &alt, a.clone());
    let handle = m.to(k, &alt, b.clone());
    assert_eq!(single(&handle.target()), &a);
    let mut t = epoch;
    let _ = m.tick(t);
    t += Duration::from_millis(25);
    let _ = m.tick(t);
    assert_eq!(single(&handle.get()), &a);
    t += Duration::from_millis(50);
    let _ = m.tick(t);
    assert_eq!(single(&handle.get()), &b);
    t += Duration::from_millis(50);
    let _ = m.tick(t);
    assert_eq!(single(&handle.get()), &b);
    t += Duration::from_millis(50);
    let _ = m.tick(t);
    assert_eq!(single(&handle.get()), &a);
    t += Duration::from_millis(30);
    let _ = m.tick(t);
    assert_eq!(single(&handle.get()), &a);
    assert!(!handle.is_animating());
}

/// Curve-only update mid-reversed-switch, and a switch under a reversed
/// spring, for mixed-unit gradients.
#[test]
fn curve_only_update_and_discrete_modes_for_reversed_mixed_unit_gradient() {
    use crate::timing::TimingFunction;

    let a = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, LineOffset::fraction(0.0))
        .stop_at(Color::WHITE, LineOffset::fraction(1.0));
    let b = Gradient::linear(Degrees(0.0))
        .stop_at(Color::BLACK, 0.0)
        .stop_at(Color::WHITE, 100.0);
    let rev = Curve::ease(TimingFunction::Linear, Duration::from_millis(100))
        .repeat(Repeat::ONCE.reverse());
    let rev_200 = Curve::ease(TimingFunction::Linear, Duration::from_millis(200))
        .repeat(Repeat::ONCE.reverse());

    // 1. Curve-only update mid-reversed-switch does not abort.
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = m.to(k, &rev, a.clone());
    let handle = m.to(k, &rev, b.clone());
    let mut t = epoch;
    let _ = m.tick(t);
    t += Duration::from_millis(25);
    let _ = m.tick(t);
    assert_eq!(single(&handle.get()), &b);
    let _ = m.to(k, &rev_200, b.clone());
    assert!(handle.is_animating());
    assert_eq!(single(&handle.get()), &b);
    for _ in 0..3 {
        t += Duration::from_millis(25);
        let _ = m.tick(t);
    }
    assert_eq!(single(&handle.get()), &b, "still `b` before 100 ms");
    for _ in 0..2 {
        t += Duration::from_millis(25);
        let _ = m.tick(t);
    }
    assert_eq!(single(&handle.get()), &a, "switches to `a` past 100 ms");
    for _ in 0..4 {
        t += Duration::from_millis(25);
        let _ = m.tick(t);
    }
    assert_eq!(single(&handle.get()), &a);
    assert!(!handle.is_animating());

    // 2. A switch under a spring that asks for a reversal: a spring has no
    // iterations, so its repeat and direction are ignored and the switch
    // plays forwards, from `a` to `b`.
    let curve = spring(0.0, 100).repeat(Repeat::ONCE.reverse());
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, &curve, a.clone());
    let handle = m.to(k, &curve, b.clone());
    assert_eq!(single(&handle.target()), &b);
    assert_eq!(single(&handle.get()), &a);
    let _ = clock.run_until_settled();
    assert_eq!(single(&handle.get()), &b);
}

/// Advances `motion` from `*t` by `total` in 25 ms steps.
fn advance_by(motion: &Motion, t: &mut Instant, total: Duration) {
    let step = Duration::from_millis(25);
    let mut left = total;
    while !left.is_zero() {
        let dt = left.min(step);
        *t += dt;
        let _ = motion.tick(*t);
        left -= dt;
    }
}

/// Samples a solid gradient at its midpoint in linear sRGB.
fn sample_linear_rgb(g: &Gradient) -> [f32; 4] {
    let resolved = g.resolve(Size::new(100.0, 100.0)).expect("resolvable");
    resolved.sample(0.5, Encoding::Linear)
}

/// Retargeting `oklab(0.5 none 0)` -> `oklab(0.6 0.2 0)` with
/// a 1 s delay must keep linear sRGB at `(0.125, 0.125, 0.125)` throughout the
/// entire delay, then smoothly interpolate `L: 0.5 -> 0.6` with carried `a = 0.2`.
#[test]
fn delayed_missing_oklab_component_holds_displayed_color_during_delay() {
    let oklab_c =
        |l, a, b, alpha| StopColor::new(ColorSpace::Oklab, [l, a, b], alpha).expect("valid Oklab");
    let solid = |c: StopColor| Gradient::linear(Degrees(90.0)).stop(c).stop(c);

    let from = oklab_c(
        Component::Value(0.5),
        Component::Missing,
        Component::Value(0.0),
        Component::Value(1.0),
    );
    let to = oklab_c(
        Component::Value(0.6),
        Component::Value(0.2),
        Component::Value(0.0),
        Component::Value(1.0),
    );
    let curve =
        Curve::ease(TimingFunction::Linear, Duration::from_secs(1)).delayed(Duration::from_secs(1));

    let m = Motion::new();

    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let (_, shared) = animate(&m, k, &curve, &solid(from));
    let baseline_leaves = shared.leaf_count();
    let (handle, shared) = animate(&m, k, &curve, &solid(to));

    // Target already reports `to`.
    assert_eq!(stop_color(single(&handle.target()), 0), to);

    let mut t = epoch;
    let _ = m.tick(t); // t = 0

    let check_neutral_grey = |label: &str, mix: &GradientMix| {
        let g = single(mix);
        assert_eq!(
            stop_color(g, 0),
            from,
            "{label}: stop colour must remain `oklab(0.5 none 0)` during delay"
        );
        let [r, gr, b, a] = sample_linear_rgb(g);
        for (ch, v) in [("r", r), ("g", gr), ("b", b)] {
            assert!(
                (v - 0.125).abs() < 1e-4,
                "{label}: linear sRGB {ch} jumped to {v} (expected 0.125)"
            );
        }
        assert!((a - 1.0).abs() < 1e-4);
    };

    check_neutral_grey("t = 0", &handle.get());
    advance_by(&m, &mut t, Duration::from_millis(500));
    check_neutral_grey("t = 0.5s", &handle.get());
    advance_by(&m, &mut t, Duration::from_millis(490));
    check_neutral_grey("t = 0.99s", &handle.get());

    // Advance to t = 1.5s (midpoint of interpolation).
    advance_by(&m, &mut t, Duration::from_millis(510));
    let mid = stop_color(single(&handle.get()), 0);
    let [
        Component::Value(l),
        Component::Value(a),
        Component::Value(b),
    ] = mid.components()
    else {
        panic!("expected present Oklab components at t = 1.5s, got {mid:?}");
    };
    assert!((l - 0.55).abs() < 1e-3, "t = 1.5s L = {l}");
    assert!((a - 0.20).abs() < 1e-3, "t = 1.5s a = {a}");
    assert!(b.abs() < 1e-3, "t = 1.5s b = {b}");

    // Advance to t = 2.0s (+ small margin for float accumulation) -> settles at `to`.
    advance_by(&m, &mut t, Duration::from_millis(525));
    assert!(!handle.is_animating());
    assert_eq!(stop_color(single(&handle.get()), 0), to);
    assert_eq!(
        shared.leaf_count(),
        baseline_leaves,
        "delay gate leaves must be pruned once elapsed"
    );
}

/// When ONLY a missing component changes under a 1 s delay
/// (`oklab(0.5 none 0)` -> `oklab(0.5 0.2 0)`), the animation stays alive and
/// unchanged for the full 1 s delay and transitions only once the delay expires.
#[test]
fn delayed_only_missing_component_change_waits_for_full_delay() {
    let oklab_c =
        |l, a, b, alpha| StopColor::new(ColorSpace::Oklab, [l, a, b], alpha).expect("valid Oklab");
    let solid = |c: StopColor| Gradient::linear(Degrees(90.0)).stop(c).stop(c);

    let from = oklab_c(
        Component::Value(0.5),
        Component::Missing,
        Component::Value(0.0),
        Component::Value(1.0),
    );
    let to = oklab_c(
        Component::Value(0.5),
        Component::Value(0.2),
        Component::Value(0.0),
        Component::Value(1.0),
    );
    let curve =
        Curve::ease(TimingFunction::Linear, Duration::from_secs(1)).delayed(Duration::from_secs(1));

    let m = Motion::new();

    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(&m, k, &curve, &solid(from));
    let (handle, _) = animate(&m, k, &curve, &solid(to));

    assert!(
        handle.is_animating(),
        "must not settle in 0 ms while delay is pending"
    );
    assert_eq!(stop_color(single(&handle.target()), 0), to);

    let mut t = epoch;
    let _ = m.tick(t);
    advance_by(&m, &mut t, Duration::from_millis(500));
    assert!(handle.is_animating());
    assert_eq!(stop_color(single(&handle.get()), 0), from);

    advance_by(&m, &mut t, Duration::from_millis(490));
    assert!(handle.is_animating());
    assert_eq!(stop_color(single(&handle.get()), 0), from);

    advance_by(&m, &mut t, Duration::from_millis(35));
    assert_eq!(stop_color(single(&handle.get()), 0), to);
    assert!(!handle.is_animating());
}

/// Retargeting mid-delay from `oklab(0.5 none 0) -> oklab(0.6 0.2 0)`
/// to `oklab(0.6 -0.1 0)` preserves the original `missing` mask and carries
/// `-0.1` (never `0.2`!).
#[test]
fn mid_delay_retarget_preserves_original_missing_mask() {
    let oklab_c =
        |l, a, b, alpha| StopColor::new(ColorSpace::Oklab, [l, a, b], alpha).expect("valid Oklab");
    let solid = |c: StopColor| Gradient::linear(Degrees(90.0)).stop(c).stop(c);

    let from = oklab_c(
        Component::Value(0.5),
        Component::Missing,
        Component::Value(0.0),
        Component::Value(1.0),
    );
    let first_to = oklab_c(
        Component::Value(0.6),
        Component::Value(0.2),
        Component::Value(0.0),
        Component::Value(1.0),
    );
    let second_to = oklab_c(
        Component::Value(0.6),
        Component::Value(-0.1),
        Component::Value(0.0),
        Component::Value(1.0),
    );
    let delayed =
        Curve::ease(TimingFunction::Linear, Duration::from_secs(1)).delayed(Duration::from_secs(1));
    let immediate = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));

    // Case 1: second retarget is also delayed (1 s).
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(&m, k, &delayed, &solid(from));
    let (handle, _) = animate(&m, k, &delayed, &solid(first_to));
    let mut t = epoch;
    let _ = m.tick(t);
    advance_by(&m, &mut t, Duration::from_millis(500));
    assert_eq!(stop_color(single(&handle.get()), 0), from);

    let _ = animate(&m, k, &delayed, &solid(second_to));
    // Still holds `from` throughout the new 1 s delay.
    advance_by(&m, &mut t, Duration::from_millis(950));
    assert_eq!(stop_color(single(&handle.get()), 0), from);

    // At 1.5 s after second retarget (midpoint of interpolation): L = 0.55, a = -0.1.
    advance_by(&m, &mut t, Duration::from_millis(550));
    let mid = stop_color(single(&handle.get()), 0);
    let [
        Component::Value(l),
        Component::Value(a),
        Component::Value(b),
    ] = mid.components()
    else {
        panic!("expected present components, got {mid:?}");
    };
    assert!((l - 0.55).abs() < 1e-3, "expected L = 0.55, got {l}");
    assert!(
        (a - (-0.10)).abs() < 1e-3,
        "expected carried a = -0.10 (not 0.20), got {a}"
    );
    assert!(b.abs() < 1e-3);

    // Case 2: second retarget has zero delay -> immediately carries `-0.1`.
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(&m, k, &delayed, &solid(from));
    let (handle, _) = animate(&m, k, &delayed, &solid(first_to));
    let mut t = epoch;
    let _ = m.tick(t);
    advance_by(&m, &mut t, Duration::from_millis(500));
    let _ = animate(&m, k, &immediate, &solid(second_to));
    advance_by(&m, &mut t, Duration::from_millis(500));
    let mid = stop_color(single(&handle.get()), 0);
    let [Component::Value(l), Component::Value(a), _] = mid.components() else {
        panic!("expected present components, got {mid:?}");
    };
    assert!((l - 0.55).abs() < 1e-3, "expected L = 0.55, got {l}");
    assert!(
        (a - (-0.10)).abs() < 1e-3,
        "expected carried a = -0.10, got {a}"
    );

    // Case 3: curve-only update mid-delay (delay 1 s -> 0 s) releases the gate cleanly.
    let m = Motion::new();
    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(&m, k, &delayed, &solid(from));
    let (handle, _) = animate(&m, k, &delayed, &solid(first_to));
    let mut t = epoch;
    let _ = m.tick(t);
    advance_by(&m, &mut t, Duration::from_millis(500));
    assert_eq!(stop_color(single(&handle.get()), 0), from);
    let _ = animate(&m, k, &immediate, &solid(first_to));
    advance_by(&m, &mut t, Duration::from_millis(500));
    let mid = stop_color(single(&handle.get()), 0);
    let [Component::Value(l), Component::Value(a), _] = mid.components() else {
        panic!("expected present components, got {mid:?}");
    };
    assert!((l - 0.55).abs() < 1e-3, "expected L = 0.55, got {l}");
    assert!(
        (a - 0.20).abs() < 1e-3,
        "expected carried a = 0.20, got {a}"
    );
}

/// Missing alpha (`oklab(0.5 0.2 0 / none)`) -> present alpha
/// (`oklab(0.6 0.2 0 / 0.8)`) with a 1 s delay holds the prior colour during
/// the delay and interpolates cleanly with carried alpha afterwards.
#[test]
fn delayed_missing_alpha_holds_prior_color_during_delay() {
    let oklab_c =
        |l, a, b, alpha| StopColor::new(ColorSpace::Oklab, [l, a, b], alpha).expect("valid Oklab");
    let solid = |c: StopColor| Gradient::linear(Degrees(90.0)).stop(c).stop(c);

    let from = oklab_c(
        Component::Value(0.5),
        Component::Value(0.2),
        Component::Value(0.0),
        Component::Missing,
    );
    let to = oklab_c(
        Component::Value(0.6),
        Component::Value(0.2),
        Component::Value(0.0),
        Component::Value(0.8),
    );
    let curve =
        Curve::ease(TimingFunction::Linear, Duration::from_secs(1)).delayed(Duration::from_secs(1));

    let m = Motion::new();

    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(&m, k, &curve, &solid(from));
    let (handle, _) = animate(&m, k, &curve, &solid(to));

    let mut t = epoch;
    let _ = m.tick(t);
    assert_eq!(stop_color(single(&handle.get()), 0), from);

    advance_by(&m, &mut t, Duration::from_millis(500));
    assert_eq!(stop_color(single(&handle.get()), 0), from);

    advance_by(&m, &mut t, Duration::from_millis(490));
    assert_eq!(stop_color(single(&handle.get()), 0), from);

    // At t = 1.5s: midpoint with carried alpha 0.8.
    advance_by(&m, &mut t, Duration::from_millis(510));
    let mid = stop_color(single(&handle.get()), 0);
    let [
        Component::Value(l),
        Component::Value(a),
        Component::Value(b),
    ] = mid.components()
    else {
        panic!("expected present components at t = 1.5s, got {mid:?}");
    };
    let Component::Value(alpha) = mid.alpha() else {
        panic!("expected carried alpha 0.8, got {:?}", mid.alpha());
    };
    assert!((l - 0.55).abs() < 1e-3, "expected L = 0.55, got {l}");
    assert!((a - 0.20).abs() < 1e-3, "expected a = 0.20, got {a}");
    assert!(b.abs() < 1e-3, "expected b = 0.0, got {b}");
    assert!(
        (alpha - 0.8).abs() < 1e-3,
        "expected alpha = 0.8, got {alpha}"
    );

    advance_by(&m, &mut t, Duration::from_millis(525));
    assert!(!handle.is_animating());
    assert_eq!(stop_color(single(&handle.get()), 0), to);
}

/// Reading an animated gradient with thousands of stops and
/// one 4-operand `min()` (activating `PrefixValues`) must run in `O(N)` time
/// rather than `O(N^2)` inside `PrefixValues::snapshot` / `Node::summary`.
#[test]
fn reading_large_animated_gradient_with_prefix_is_linear_time() {
    let build = |shift: f32, n: usize| {
        let mut g = Gradient::linear(Degrees(90.0));
        for i in 0..n {
            let color = if i % 2 == 0 {
                Color::from_rgb(1.0, 0.0, 0.0)
            } else {
                Color::from_rgb(0.0, 0.0, 1.0)
            };
            let pos = if i == 1 {
                // 4-operand `min()` activates `PrefixValues` on the gradient.
                LengthPercentage::min([
                    LengthPercentage::px(10.0 + shift),
                    LengthPercentage::fraction(0.01),
                    LengthPercentage::px(20.0) + LengthPercentage::fraction(0.005),
                    LengthPercentage::px(30.0),
                ])
            } else {
                LengthPercentage::fraction((i as f32 + shift * 0.001) / n as f32)
            };
            g = g.stop_at(color, LineOffset::from(pos));
        }
        g
    };

    let n = 4_096;
    let from = build(0.0, n);
    let to = build(10.0, n);
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_secs(1));

    let m = Motion::new();

    // Declarations are stamped at the first frame: what follows is
    // timed from it, however long building the gradients takes.
    let epoch = Instant::now();
    crate::testing::declare_at(&m, Some(epoch));
    let k = key!();
    let _ = animate(&m, k, &curve, &from);
    let (handle, _) = animate(&m, k, &curve, &to);

    let mut t = epoch;
    let _ = m.tick(t);
    advance_by(&m, &mut t, Duration::from_millis(500));

    let start = Instant::now();
    let mix = handle.get();
    let elapsed = start.elapsed();

    let shown = single(&mix);
    assert_eq!(shown.items().len(), n);
    // Verify the midpoint stop positions resolve sensibly (including the
    // 4-operand `min()` stop and the final stop).
    let resolved = shown.resolve(Size::new(1000.0, 10.0)).expect("resolves");
    assert!(resolved.sample(500.0, Encoding::Linear)[3].is_finite());

    // Previously O(N^2) took ~11 ms in release and >100 ms in debug; O(N) is
    // a tiny fraction of a second even in unoptimised debug builds.
    assert!(
        elapsed < Duration::from_secs(2),
        "4096-stop Anim::get() took {elapsed:?}"
    );
}

/// `Snapshot::parent()` is `None` for manually frozen mixes and for the
/// initial snapshot formed from live gradients, and records the immediate
/// predecessor `(parent_id, parent_weight, added)` with normalised weights
/// summing to `1.0` on every subsequent incremental fold.
#[test]
fn snapshot_parent_tracks_predecessor_and_normalises_weights() {
    let gradient = |i: usize| {
        let stops = 2 + (i % 11);
        (0..stops).fold(Gradient::linear(Degrees((i * 23) as f32)), |g, s| {
            g.stop(rgb(
                ((i * 37 + s * 19) % 251) as f32 / 250.0,
                ((i * 53 + s * 29) % 251) as f32 / 250.0,
                s as f32 / (stops - 1) as f32,
            ))
        })
    };

    // Manually frozen snapshots have no parent.
    let frozen = GradientMix::frozen([(0.4, gradient(0)), (0.6, gradient(1))]);
    let MixTerm::Snapshot(manual) = &frozen.terms()[0].1 else {
        panic!("expected snapshot");
    };
    assert!(manual.parent().is_none());

    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 500);

    let mut prev_mix = GradientMix::default();
    let mut prev_snapshot_id: Option<u64> = None;
    let mut initial_seen = false;
    let mut incremental_count = 0_usize;

    for step in 0..24 {
        let (handle, _) = animate(&m, k, &curve, &gradient(step));
        let _ = clock.run(1);
        let mix = handle.get();
        if let Some((_, MixTerm::Snapshot(snapshot))) = mix.terms().first() {
            match prev_snapshot_id {
                None => {
                    // First snapshot folds live gradients only: no parent.
                    assert!(snapshot.parent().is_none());
                    initial_seen = true;
                }
                Some(prev_id) => {
                    let (parent_id, parent_weight, added) = snapshot
                        .parent()
                        .expect("subsequent snapshot must record its immediate parent");
                    assert_eq!(parent_id, prev_id);
                    assert!(
                        parent_weight.is_finite() && parent_weight > 0.0 && parent_weight < 1.0,
                        "unexpected parent_weight: {parent_weight}"
                    );
                    assert_eq!(added.len(), 1);
                    let total = parent_weight + added.iter().map(|(w, _)| *w).sum::<f32>();
                    assert!(
                        (total - 1.0).abs() < 1e-6,
                        "parent + added weights must sum to 1.0, got {total}"
                    );
                    let [
                        (a, MixTerm::Snapshot(prev_s)),
                        (b, MixTerm::Gradient(evicted)),
                        ..,
                    ] = prev_mix.terms()
                    else {
                        panic!("expected previous snapshot + evicted live gradient at step {step}");
                    };
                    assert_eq!(prev_s.id(), prev_id);
                    let expected_parent_w = *a / (*a + *b);
                    assert!(
                        (parent_weight - expected_parent_w).abs() < 1e-5,
                        "parent weight mismatch: {parent_weight} vs {expected_parent_w}"
                    );
                    assert_eq!(&added[0].1, evicted);
                    incremental_count += 1;
                }
            }
            prev_snapshot_id = Some(snapshot.id());
        }
        prev_mix = mix;
    }

    assert!(initial_seen, "initial snapshot must be created");
    assert!(
        incremental_count >= 10,
        "expected repeated incremental snapshots, saw {incremental_count}"
    );
}

/// When `bound()` folds an existing snapshot together with newly evicted
/// term(s) whose displayed weight is zero, the existing `Snapshot` (and its
/// cache id) is reused directly without allocating or minting a new id.
#[test]
fn snapshot_is_reused_when_evicted_term_has_zero_weight() {
    let gradient = |i: usize| {
        let stops = 2 + (i % 13);
        (0..stops).fold(Gradient::linear(Degrees((i * 17) as f32)), |g, s| {
            g.stop(rgb(
                ((i * 41 + s * 13) % 251) as f32 / 250.0,
                0.4,
                s as f32 / (stops - 1) as f32,
            ))
        })
    };

    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 500);

    // Advance one frame per retarget until a snapshot exists at index 0.
    for step in 0..=MAX_TERMS {
        let _ = animate(&m, k, &curve, &gradient(step));
        let _ = clock.run(1);
    }

    // Retarget MAX_TERMS times at the same instant (zero elapsed time) so
    // every remaining live term has weight 0.0 and only the snapshot carries
    // weight 1.0.
    let mut handle = animate(&m, k, &curve, &gradient(100)).0;
    for step in 101..100 + MAX_TERMS {
        handle = animate(&m, k, &curve, &gradient(step)).0;
    }
    let mix_before = handle.get();
    let MixTerm::Snapshot(before_snap) = &mix_before.terms()[0].1 else {
        panic!("expected snapshot at index 0");
    };
    let before_snap = before_snap.clone();
    let before_id = before_snap.id();

    // Additional same-instant retargets evict zero-weight terms onto the
    // existing snapshot and must reuse it (exact same `Arc` and id) without
    // allocating or minting a new snapshot id.
    for step in 200..205 {
        handle = animate(&m, k, &curve, &gradient(step)).0;
        let mix = handle.get();
        let MixTerm::Snapshot(after_snap) = &mix.terms()[0].1 else {
            panic!("expected snapshot at index 0");
        };
        assert_eq!(
            after_snap.id(),
            before_id,
            "zero-weight eviction at step {step} must reuse existing snapshot id"
        );
        assert_eq!(
            after_snap, &before_snap,
            "zero-weight eviction at step {step} must reuse the same Snapshot Arc"
        );
    }
}
