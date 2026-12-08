//! Filter lists animated function by function (§14.1) under the
//! structured engine (R4): correspondence, padding with identities,
//! discrete switches, exact removal, clamping, colours.
#![allow(clippy::many_single_char_names)] // motion m, key k, lists a, b, progress p

use std::borrow::Borrow;
use std::sync::Arc;
use std::time::Duration;

use iced_core::{Color, Degrees, Vector};

use super::motion::{Animated, FilterAnimation};
use super::tests::Rng;
use super::{DropShadow, Filter, FilterList};
use crate::color::{HueMethod, Interpolation, PolarSpace};
use crate::spring::SpringParams;
use crate::structured::{ColorAnimation, Shared};
use crate::testing::FrameClock;
use crate::values::Length;
use crate::{Anim, Curve, Motion, MotionKey, TimingFunction, key};
use crate::{Interpolate, InterpolateContext};

fn spring(bounce: f32, millis: u64) -> Curve {
    Curve::spring(SpringParams::new(bounce, Duration::from_millis(millis)))
}

fn linear(millis: u64) -> Curve {
    Curve::ease(TimingFunction::Linear, Duration::from_millis(millis))
}

fn blur(px: f32) -> Filter {
    Filter::Blur(Length::px(px))
}

fn shadow(x: f32, y: f32, sigma: f32, color: Color) -> Filter {
    Filter::DropShadow(DropShadow::new(Vector::new(x, y), color).with_blur(Length::px(sigma)))
}

fn list<const N: usize>(filters: [Filter; N]) -> FilterList {
    FilterList::new(filters)
}

fn animate(
    m: &Motion,
    k: MotionKey,
    curve: impl Borrow<Curve>,
    target: &FilterList,
) -> (Anim<FilterList>, Arc<Shared<Animated>>) {
    animate_with(m, k, curve, target, &FilterAnimation::default())
}

fn animate_with(
    m: &Motion,
    k: MotionKey,
    curve: impl Borrow<Curve>,
    target: &FilterList,
    options: &FilterAnimation,
) -> (Anim<FilterList>, Arc<Shared<Animated>>) {
    m.structured(
        k,
        curve.borrow(),
        Animated {
            list: target.clone(),
            options: options.clone(),
        },
    )
}

fn amount(f: &Filter) -> f32 {
    match f {
        Filter::Blur(l) => l.to_px(),
        Filter::Brightness(a)
        | Filter::Contrast(a)
        | Filter::Grayscale(a)
        | Filter::Invert(a)
        | Filter::Opacity(a)
        | Filter::Saturate(a)
        | Filter::Sepia(a) => *a,
        Filter::HueRotate(d) => d.0,
        Filter::DropShadow(s) => s.offset().x,
    }
}

/// Leaf by leaf under an ease: every function at the same progress, the
/// shorter list padded with identities (§14.1), and the rest exactly the
/// target.
#[test]
fn corresponding_lists_move_together_and_rest_exactly() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let a = list([blur(4.0)]);
    let b = list([blur(8.0), Filter::Grayscale(1.0), Filter::Brightness(3.0)]);
    let _ = m.to(k, linear(1000), a);
    let handle = m.to(k, linear(1000), b.clone());
    let _ = clock.run(20);
    let mid = handle.get();
    assert_eq!(mid.filters().len(), 3, "{mid:?}");
    let p = (amount(&mid.filters()[0]) - 4.0) / 4.0;
    assert!(p > 0.05 && p < 0.95, "{mid:?}");
    assert!((amount(&mid.filters()[1]) - p).abs() < 1e-5, "{mid:?}");
    assert!(
        (amount(&mid.filters()[2]) - (1.0 + 2.0 * p)).abs() < 1e-5,
        "{mid:?}"
    );
    let _ = clock.run_until_settled();
    assert_eq!(handle.get(), b);
}

/// The engine under a linear ease agrees with [`Interpolate`] at the
/// progress it shows, for a mixed list with a shadow and a hue.
#[test]
fn the_engine_agrees_with_interpolate() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let a = list([
        Filter::HueRotate(Degrees(10.0)),
        shadow(1.0, 2.0, 0.0, Color::from_rgba(1.0, 0.0, 0.0, 0.5)),
    ]);
    let b = list([
        Filter::HueRotate(Degrees(360.0)),
        shadow(5.0, -2.0, 4.0, Color::from_rgb(0.0, 0.0, 1.0)),
        Filter::Sepia(1.0),
    ]);
    let _ = m.to(k, linear(1000), a.clone());
    let handle = m.to(k, linear(1000), b.clone());
    for _ in 0..5 {
        let _ = clock.run(9);
        let shown = handle.get();
        // Hue-rotate is never normalised: 10° → 360° passes 185°.
        let p = (amount(&shown.filters()[0]) - 10.0) / 350.0;
        let want = a.interpolate(&b, p, &InterpolateContext::DEFAULT);
        assert_eq!(shown.filters().len(), want.filters().len());
        let (Filter::DropShadow(got), Filter::DropShadow(exp)) =
            (shown.filters()[1], want.filters()[1])
        else {
            panic!("{shown:?}")
        };
        assert!(
            (got.offset() - exp.offset()).x.abs() < 1e-4,
            "{got:?} {exp:?}"
        );
        assert!((got.blur().to_px() - exp.blur().to_px()).abs() < 1e-4);
        for (g, e) in [
            (got.color().r, exp.color().r),
            (got.color().b, exp.color().b),
            (got.color().a, exp.color().a),
        ] {
            assert!((g - e).abs() < 1e-4, "{got:?} {exp:?}");
        }
        assert!((amount(&shown.filters()[2]) - amount(&want.filters()[2])).abs() < 1e-5);
    }
    let _ = clock.run_until_settled();
    assert_eq!(handle.get(), b);
}

/// A corresponding retarget keeps each leaf's position and velocity.
#[test]
fn corresponding_retargets_keep_velocity() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 400);
    let (_, shared) = animate(&m, k, &curve, &list([Filter::Brightness(0.0)]));
    let _ = animate(&m, k, &curve, &list([Filter::Brightness(1.0)]));
    let _ = clock.run(5);
    let before = shared.leaf(0);
    assert!(before.1 > 0.0, "{before:?}");
    let _ = animate(
        &m,
        k,
        &curve,
        &list([Filter::Brightness(2.0), Filter::Invert(1.0)]),
    );
    let after = shared.leaf(0);
    assert_eq!(before, after);
}

/// Functions the target lacks go to their identities and are removed,
/// exactly, once they rest there; `none` ends as `none`, with no leaves.
#[test]
fn identities_left_behind_are_removed_exactly() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.0, 300);
    let (_, shared) = animate(
        &m,
        k,
        &curve,
        &list([
            blur(4.0),
            Filter::Grayscale(1.0),
            shadow(4.0, 4.0, 2.0, Color::BLACK),
        ]),
    );
    let (handle, _) = animate(&m, k, &curve, &list([blur(2.0)]));
    let _ = clock.run(3);
    assert_eq!(handle.get().filters().len(), 3);
    let _ = clock.run_until_settled();
    let _ = animate(&m, k, &curve, &list([blur(2.0)]));
    assert_eq!(handle.get(), list([blur(2.0)]));
    assert_eq!(shared.leaf_count(), 1);
    let (handle, _) = animate(&m, k, &curve, &FilterList::none());
    let _ = clock.run_until_settled();
    let _ = animate(&m, k, &curve, &FilterList::none());
    assert!(handle.get().is_none(), "{:?}", handle.get());
    assert_eq!(shared.leaf_count(), 0);
    // A target that keeps an explicit identity keeps it.
    let (handle, _) = animate(&m, k, &curve, &list([Filter::Grayscale(0.0)]));
    let _ = clock.run_until_settled();
    let _ = animate(&m, k, &curve, &list([Filter::Grayscale(0.0)]));
    assert_eq!(handle.get(), list([Filter::Grayscale(0.0)]));
}

#[test]
fn shortening_a_filter_list_exposes_the_declared_target() {
    let motion = Motion::new();
    let mut clock = FrameClock::new(&motion);
    let key = MotionKey::unique();
    let curve = linear(300);
    let _ = motion.to(
        key,
        &curve,
        list([Filter::Brightness(2.0), Filter::Contrast(2.0)]),
    );
    let target = list([Filter::Brightness(1.5)]);
    let handle = motion.to(key, &curve, target.clone());
    assert_eq!(handle.target(), target);
    let _ = clock.run(3);
    let sample = handle.get();
    let [_, Filter::Contrast(contrast)] = sample.filters() else {
        panic!("expected the outgoing contrast during interpolation: {sample:?}");
    };
    assert!(*contrast > 1.0 && *contrast < 2.0);
    let _ = clock.run_until_settled();
    assert_eq!(handle.get(), target);
}

/// §14.1's discrete case under an ease: the old list until progress ½,
/// the new one from it, nothing in between.
#[test]
fn mismatched_lists_switch_at_half_under_an_ease() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let gray = list([Filter::Grayscale(1.0)]);
    let invert = list([Filter::Invert(1.0)]);
    let _ = m.to(k, linear(1000), gray.clone());
    let handle = m.to(k, linear(1000), invert.clone());
    let mut switched_at = None;
    for frame in 0..80 {
        let _ = clock.run(1);
        let shown = handle.get();
        assert!(shown == gray || shown == invert, "{shown:?}");
        if shown == invert && switched_at.is_none() {
            switched_at = Some(frame);
        }
        if switched_at.is_some() {
            assert_eq!(shown, invert, "switched back at frame {frame}");
        }
    }
    // One second at 60 frames: the middle is near frame 30.
    let at = switched_at.expect("a switch");
    assert!((28..=33).contains(&at), "{at}");
}

/// Under a spring the switch happens once, on a monotonic timeline,
/// whatever the spring does.
#[test]
fn mismatched_lists_switch_once_under_a_bouncy_spring() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.6, 500);
    let a = list([blur(4.0), Filter::Invert(1.0)]);
    let b = list([Filter::Invert(0.0)]);
    let _ = m.to(k, &curve, a.clone());
    let handle = m.to(k, &curve, b.clone());
    let mut changes = 0;
    let mut last = handle.get();
    for _ in 0..200 {
        let _ = clock.run(1);
        let shown = handle.get();
        if shown != last {
            changes += 1;
        }
        last = shown;
    }
    assert_eq!(changes, 1);
    assert_eq!(handle.get(), b);
}

/// Going back to the list shown before a pending switch needs no switch.
#[test]
fn returning_to_the_shown_list_never_switches() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let gray = list([Filter::Grayscale(1.0)]);
    let _ = m.to(k, linear(1000), gray.clone());
    let _ = m.to(k, linear(1000), list([Filter::Invert(1.0)]));
    let _ = clock.run(10);
    let handle = m.to(k, linear(1000), gray.clone());
    for _ in 0..80 {
        let _ = clock.run(1);
        assert_eq!(handle.get(), gray);
    }
}

/// A retarget during a switch to a list that corresponds to the shown one
/// animates from it, smoothly.
#[test]
fn a_pending_switch_redirected_to_a_corresponding_list_animates() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, linear(1000), list([Filter::Grayscale(1.0)]));
    let _ = m.to(k, linear(1000), list([Filter::Invert(1.0)]));
    let _ = clock.run(10);
    let handle = m.to(k, linear(1000), list([Filter::Grayscale(0.0)]));
    let _ = clock.run(20);
    let shown = handle.get();
    assert_eq!(shown.filters().len(), 1);
    let Filter::Grayscale(a) = shown.filters()[0] else {
        panic!("{shown:?}")
    };
    assert!(a > 0.05 && a < 0.95, "{a}");
}

/// Leaves are never clamped (a spring overshoots below 0) but what
/// is read is the used value; the value settles on the springs.
#[test]
fn overshooting_leaves_read_clamped() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let curve = spring(0.7, 400);
    let (handle, shared) = animate(&m, k, &curve, &list([Filter::Opacity(1.0)]));
    let _ = animate(&m, k, &curve, &list([Filter::Opacity(0.0)]));
    let mut overshot = false;
    for _ in 0..120 {
        let _ = clock.run(1);
        let (leaf, _) = shared.leaf(0);
        let Filter::Opacity(shown) = handle.get().filters()[0] else {
            panic!()
        };
        assert!((0.0..=1.0).contains(&shown), "{shown}");
        if leaf < 0.0 {
            overshot = true;
            assert_eq!(shown, 0.0);
        }
    }
    assert!(overshot);
}

/// A target past 1 clamps before it is animated to: grayscale(.5) →
/// grayscale(2) passes .75 halfway, and rests at 1.
#[test]
fn targets_clamp_before_animating() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, linear(1000), list([Filter::Grayscale(0.5)]));
    let handle = m.to(k, linear(1000), list([Filter::Grayscale(2.0)]));
    let _ = clock.run_until_settled();
    assert_eq!(handle.get(), list([Filter::Grayscale(1.0)]));
}

/// A shadow entering from `none` grows from a transparent, unshifted,
/// unblurred shadow, its colour premultiplied: red's alpha rises, its
/// colour stays red (browsers: `drop-shadow(rgba(255,0,0,.5) 2px 2px 1px)`
/// halfway).
#[test]
fn entering_shadows_fade_in_premultiplied() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, linear(1000), FilterList::none());
    let handle = m.to(
        k,
        linear(1000),
        list([shadow(4.0, 4.0, 2.0, Color::from_rgb(1.0, 0.0, 0.0))]),
    );
    let _ = clock.run(25);
    let Filter::DropShadow(s) = handle.get().filters()[0] else {
        panic!()
    };
    let p = s.offset().x / 4.0;
    assert!(p > 0.1 && p < 0.9, "{s:?}");
    assert!((s.blur().to_px() - 2.0 * p).abs() < 1e-5);
    assert!((s.color().a - p).abs() < 1e-5, "{s:?}");
    assert!(
        (s.color().r - 1.0).abs() < 1e-5 && s.color().g == 0.0,
        "{s:?}"
    );
}

/// An opt-in polar space for shadow colours moves the hue and rests
/// exactly on the target.
#[test]
fn shadow_colours_in_a_polar_space_rest_exactly() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let options = FilterAnimation {
        shadow_colors: ColorAnimation::In(Interpolation::Polar(
            PolarSpace::Oklch,
            HueMethod::Shorter,
        )),
    };
    let from = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(1.0, 0.0, 0.0))]);
    let to = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(0.0, 0.0, 1.0))]);
    let _ = animate_with(&m, k, linear(500), &from, &options);
    let (handle, _) = animate_with(&m, k, linear(500), &to, &options);
    let _ = clock.run(15);
    let Filter::DropShadow(mid) = handle.get().filters()[0] else {
        panic!()
    };
    let c = mid.color();
    assert!(
        [c.r, c.g, c.b].iter().all(|v| (0.0..=1.0).contains(v)),
        "{c:?}"
    );
    // Through Oklch red → blue passes magenta, not grey.
    assert!(c.r > 0.3 && c.b > 0.3, "{c:?}");
    let _ = clock.run_until_settled();
    let _ = animate_with(&m, k, linear(500), &to, &options);
    assert_eq!(handle.get(), to);
}

/// R4's "removal is exact" under churn: 200 random retargets, mixing
/// corresponding and mismatched lists, never grow the state; once settled
/// it holds exactly the last target's leaves and shows it exactly.
#[test]
fn random_retargets_never_grow_the_state() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let mut rng = Rng::new(42);
    let curve = spring(0.3, 250);
    let pick = |rng: &mut Rng| -> FilterList {
        let n = rng.below(4) as usize;
        FilterList::new((0..n).map(|_| match rng.below(4) {
            0 => blur((rng.unit() * 8.0) as f32),
            1 => Filter::Grayscale(rng.unit() as f32),
            2 => Filter::HueRotate(Degrees((rng.unit() * 720.0) as f32)),
            _ => shadow(
                (rng.unit() * 10.0) as f32,
                2.0,
                (rng.unit() * 3.0) as f32,
                Color::from_rgba(rng.unit() as f32, 0.2, 0.4, rng.unit() as f32),
            ),
        }))
    };
    let mut target = pick(&mut rng);
    let (handle, shared) = animate(&m, k, &curve, &target);
    let mut most = 0;
    for _ in 0..200 {
        target = pick(&mut rng);
        let _ = animate(&m, k, &curve, &target);
        let _ = clock.run(rng.below(12) as usize);
        most = most.max(shared.leaf_count());
    }
    let _ = clock.run_until_settled();
    let _ = animate(&m, k, &curve, &target);
    let leaves: usize = target
        .filters()
        .iter()
        .map(|f| {
            if matches!(f, Filter::DropShadow(_)) {
                7
            } else {
                1
            }
        })
        .sum();
    assert_eq!(shared.leaf_count(), leaves, "{target:?}");
    assert_eq!(handle.get(), target);
    // At most 3 functions (a corresponding retarget keeps the longer
    // list's length; a switch holds its next list and a timeline), each
    // at most a shadow's 7 leaves.
    assert!(most <= 3 * 7 + 1, "{most}");
}

#[test]
fn a_dropped_settled_filter_is_collected() {
    let motion = Motion::new();
    for _ in 0..100 {
        let handle = motion.to(
            MotionKey::unique(),
            crate::curves::QUICK,
            list([Filter::Brightness(2.0)]),
        );
        drop(handle);
    }
    for _ in 0..100 {
        motion.end_build();
        motion.collect();
    }
    assert_eq!(motion.track_count(), 0);
}

#[test]
fn brightness_and_its_target_follow_the_scalar_through_alternate_retargets() {
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let (k, scalar_key) = (key!(), key!());
    let once = linear(100);
    let alternate = once.clone().repeat(crate::Repeat::times(2).alternate());
    let brightness = |v| list([Filter::Brightness(v)]);
    let handle = m.to(k, &alternate, brightness(1.0));
    let scalar = m.to(scalar_key, &alternate, 1.0);
    for (curve, goal, frames) in [
        (&alternate, 2.0, 15),
        (&alternate, 3.0, 4),
        (&alternate, 4.0, 15),
        (&once, 4.0, 10),
    ] {
        let _ = m.to(k, curve, brightness(goal));
        let _ = m.to(scalar_key, curve, goal);
        assert_eq!(handle.target(), brightness(scalar.target()));
        for _ in 0..frames {
            let _ = clock.run(1);
            assert_eq!(handle.get(), brightness(scalar.get()));
        }
    }
    assert!(!handle.is_animating());
    assert_eq!(handle.get(), brightness(4.0));
}

#[test]
fn authored_filter_endpoints_survive_padding_and_alternation() {
    type Declare = fn(&Motion, MotionKey, &Curve, FilterList) -> Anim<FilterList>;

    let once = linear(100);
    let alternate = once.clone().repeat(crate::Repeat::times(2).alternate());
    let transparent_red = list([shadow(0.0, 0.0, 0.0, Color::from_rgba(1.0, 0.0, 0.0, 0.0))]);
    let declarers: [Declare; 2] = [
        |m, k, c, t| m.to(k, c, t),
        |m, k, c, t| m.transition(k, c, t),
    ];
    for (from, to) in [
        (FilterList::none(), transparent_red.clone()),
        (transparent_red, FilterList::none()),
        (FilterList::none(), list([Filter::Invert(1.0)])),
        (list([Filter::Invert(1.0)]), FilterList::none()),
        (FilterList::none(), list([Filter::Invert(0.0)])),
        (list([blur(2.0)]), list([blur(4.0), Filter::Invert(0.0)])),
        (list([blur(2.0), Filter::Invert(0.0)]), list([blur(4.0)])),
    ] {
        for declare in declarers {
            let motion = Motion::new();
            let mut clock = FrameClock::new(&motion);
            let key = MotionKey::unique();
            let _ = declare(&motion, key, &alternate, from.clone());
            let handle = declare(&motion, key, &alternate, to.clone());
            assert_eq!(handle.get(), from);
            assert_eq!(handle.target(), from);
            let _ = clock.run(3);
            assert_eq!(
                handle.get().filters().len(),
                from.filters().len().max(to.filters().len())
            );
            let _ = clock.run_until_settled();
            assert_eq!(handle.get(), from);
            assert!(!handle.is_animating());
            let _ = declare(&motion, key, &once, to.clone());
            assert_eq!(handle.target(), to);
            let _ = clock.run_until_settled();
            assert_eq!(handle.get(), to);
        }
    }
}

#[test]
fn padded_filter_interpolation_preserves_endpoints_and_extrapolates() {
    let short = list([Filter::Brightness(2.0)]);
    let long = list([Filter::Brightness(3.0), Filter::Contrast(2.0)]);
    assert_eq!(
        short.interpolate(&long, 0.0, &InterpolateContext::DEFAULT),
        short
    );
    assert_eq!(
        long.interpolate(&short, 1.0, &InterpolateContext::DEFAULT),
        short
    );
    assert_eq!(
        short.interpolate(&long, -0.5, &InterpolateContext::DEFAULT),
        list([Filter::Brightness(1.5), Filter::Contrast(0.5)])
    );
    assert_eq!(
        short.interpolate(&long, 1.5, &InterpolateContext::DEFAULT),
        list([Filter::Brightness(3.5), Filter::Contrast(2.5)])
    );
}

#[test]
fn interrupted_filter_length_changes_use_the_visible_list_as_origin() {
    type Declare = fn(&Motion, MotionKey, &Curve, FilterList) -> Anim<FilterList>;

    let once = linear(100);
    let alternate = once.clone().repeat(crate::Repeat::times(2).alternate());
    let declarers: [Declare; 2] = [
        |m, k, c, t| m.to(k, c, t),
        |m, k, c, t| m.transition(k, c, t),
    ];
    for declare in declarers {
        let motion = Motion::new();
        let mut clock = FrameClock::new(&motion);
        let key = MotionKey::unique();
        let _ = declare(&motion, key, &once, FilterList::none());
        let handle = declare(&motion, key, &once, list([Filter::Invert(1.0)]));
        let _ = clock.run(3);
        let interrupted = handle.get();
        let _ = declare(&motion, key, &alternate, FilterList::none());
        assert_eq!(handle.target(), interrupted);
        let _ = clock.run_until_settled();
        assert_eq!(handle.get(), interrupted);

        let _ = declare(&motion, key, &once, FilterList::none());
        let _ = clock.run_until_settled();
        let _ = declare(&motion, key, &alternate, list([Filter::Invert(1.0)]));
        let _ = clock.run_until_settled();
        let _ = declare(&motion, key, &once, list([Filter::Sepia(1.0)]));
        let _ = clock.run(2);
        assert!(
            matches!(handle.get().filters(), [Filter::Sepia(value)] if *value > 0.0 && *value < 0.5)
        );
    }
}

/// A settled `Filter::DropShadow` must not retain a stale
/// `LeafSpace` (`legacy = false`) from an earlier `ColorAnimation::In(...)`
/// transition. Once settled at legacy red, retargeting to legacy blue under
/// `ColorAnimation::Default` must blend in gamma-encoded sRGB (`g == 0.0`),
/// NOT Oklab (`g ≈ 0.326`) — both before and after `prune` runs.
#[test]
fn settled_drop_shadow_does_not_leak_earlier_color_space_into_default_transition() {
    use crate::color::RectangularSpace;

    let red = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(1.0, 0.0, 0.0))]);
    let green = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(0.0, 1.0, 0.0))]);
    let blue = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(0.0, 0.0, 1.0))]);

    let earlier_spaces = [
        ColorAnimation::In(Interpolation::Rectangular(RectangularSpace::Oklab)),
        ColorAnimation::In(Interpolation::Rectangular(RectangularSpace::Srgb)),
        ColorAnimation::In(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Shorter)),
    ];

    for earlier in earlier_spaces {
        // Case 1: settle under `earlier`, then retarget immediately to blue under Default.
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let opts_in = FilterAnimation {
            shadow_colors: earlier,
        };
        let opts_default = FilterAnimation::default();

        let _ = m.to_with(k, linear(100), green.clone(), opts_in.clone());
        let _ = m.to_with(k, linear(100), red.clone(), opts_in);
        let _ = clock.run_until_settled();

        // Retarget red -> blue under `ColorAnimation::Default` over 1000ms.
        let handle = m.to_with(k, linear(1000), blue.clone(), opts_default);
        let _ = clock.run(31); // ~500ms -> midpoint
        let Filter::DropShadow(mid) = handle.get().filters()[0] else {
            panic!("expected drop-shadow");
        };
        assert!(
            mid.color().g < 1e-5,
            "{earlier:?} leaked into Default sRGB blend: midpoint color = {:?}",
            mid.color()
        );
        assert!(
            (mid.color().r - 0.5).abs() < 0.05 && (mid.color().b - 0.5).abs() < 0.05,
            "{earlier:?}: unexpected midpoint = {:?}",
            mid.color()
        );
        let _ = clock.run_until_settled();
        assert_eq!(handle.get(), blue);
    }

    // Case 2: mid-flight switch from Oklab to Default, settle (so `Live::prune`
    // refreshes the settled shadow's `LeafSpace`), then retarget to blue under Default.
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let opts_oklab = FilterAnimation {
        shadow_colors: ColorAnimation::In(Interpolation::Rectangular(RectangularSpace::Oklab)),
    };
    let opts_default = FilterAnimation::default();

    let _ = m.to_with(k, linear(200), green, opts_oklab.clone());
    let _ = m.to_with(k, linear(200), blue.clone(), opts_oklab);
    let _ = clock.run(4); // mid-flight in Oklab (`legacy = false`)
    let _ = m.to_with(k, linear(100), red, opts_default.clone());
    let _ = clock.run_until_settled(); // `Live::prune` runs on settle

    let handle = m.to_with(k, linear(1000), blue, opts_default);
    let _ = clock.run(31); // ~500ms
    let Filter::DropShadow(mid) = handle.get().filters()[0] else {
        panic!("expected drop-shadow");
    };
    assert!(
        mid.color().g < 1e-5,
        "after prune, Default blend must be gamma-encoded sRGB (g == 0), got {:?}",
        mid.color()
    );
}

/// Retargeting a moving red drop-shadow whose hue is
/// crossing `0°/360°` into any polar space (`Hsl`, `Hwb`, `Lch`, `Oklch`)
/// must unwrap the finite-difference hue delta rather than imparting a
/// `~360_000°/s` velocity that flashes yellow.
#[test]
fn polar_space_switch_across_hue_wrap_stays_smooth() {
    use crate::color::RectangularSpace;

    // 1. Exact reproducer for HSL & HWB: red moving across `g == b` near
    // `RGB(1.0, 0.106, 0.107)` (`~359.93° -> ~0.07°`) under a spring.
    let red_below = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(1.0, 0.05, 0.16))]);
    let red_above = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(1.0, 0.16, 0.05))]);
    let red_goal = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(1.0, 0.12, 0.10))]);

    for polar in [PolarSpace::Hsl, PolarSpace::Hwb] {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = spring(0.2, 300);
        let opts_srgb = FilterAnimation::default();
        let opts_polar = FilterAnimation {
            shadow_colors: ColorAnimation::In(Interpolation::Polar(polar, HueMethod::Shorter)),
        };

        let _ = m.to_with(k, &curve, red_below.clone(), opts_srgb.clone());
        let handle = m.to_with(k, &curve, red_above.clone(), opts_srgb);

        let mut crossed = false;
        for _ in 0..40 {
            let _ = clock.run(1);
            let Filter::DropShadow(cur) = handle.get().filters()[0] else {
                panic!("expected drop-shadow");
            };
            let c = cur.color();
            if c.g < c.b && (c.b - c.g) < 0.03 {
                crossed = true;
                break;
            }
        }
        assert!(crossed, "{polar:?}: failed to reach hue wrap boundary");

        let handle = m.to_with(k, &curve, red_goal.clone(), opts_polar);
        for frame in 0..60 {
            let _ = clock.run(1);
            let Filter::DropShadow(cur) = handle.get().filters()[0] else {
                panic!("expected drop-shadow");
            };
            let c = cur.color();
            assert!(
                c.r > 0.85 && c.g < 0.30 && c.b < 0.30,
                "{polar:?} frame {frame}: yellow/hue flash detected: {c:?}"
            );
        }
    }

    // 2. LCH & Oklch hue wrap across 0°/360° (magenta-red crossing `b = 0`).
    let pink_below = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(0.95, 0.15, 0.45))]);
    let pink_above = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(0.95, 0.25, 0.20))]);
    let pink_goal = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(0.95, 0.20, 0.30))]);

    for polar in [PolarSpace::Lch, PolarSpace::Oklch] {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = spring(0.2, 300);
        let opts_oklab = FilterAnimation {
            shadow_colors: ColorAnimation::In(Interpolation::Rectangular(RectangularSpace::Oklab)),
        };
        let opts_polar = FilterAnimation {
            shadow_colors: ColorAnimation::In(Interpolation::Polar(polar, HueMethod::Shorter)),
        };

        let _ = m.to_with(k, &curve, pink_below.clone(), opts_oklab.clone());
        let _ = m.to_with(k, &curve, pink_above.clone(), opts_oklab);
        let _ = clock.run(5);

        let handle = m.to_with(k, &curve, pink_goal.clone(), opts_polar);
        for frame in 0..60 {
            let _ = clock.run(1);
            let Filter::DropShadow(cur) = handle.get().filters()[0] else {
                panic!("expected drop-shadow");
            };
            let c = cur.color();
            assert!(
                c.r > 0.75 && c.g < 0.45,
                "{polar:?} frame {frame}: hue flash detected: {c:?}"
            );
        }
    }
}

/// Retargeting a moving achromatic (powerless-hue)
/// drop-shadow into any polar space must transition smoothly without snapping
/// on `NaN`.
#[test]
fn achromatic_drop_shadow_cross_space_switch_does_not_snap() {
    let grey_a = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(0.3, 0.3, 0.3))]);
    let grey_b = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(0.7, 0.7, 0.7))]);
    let target_red = list([shadow(0.0, 0.0, 0.0, Color::from_rgb(1.0, 0.0, 0.0))]);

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
        let opts_polar = FilterAnimation {
            shadow_colors: ColorAnimation::In(Interpolation::Polar(polar, HueMethod::Shorter)),
        };

        let _ = m.to_with(k, &curve, grey_a.clone(), FilterAnimation::default());
        let handle = m.to_with(k, &curve, grey_b.clone(), FilterAnimation::default());
        let _ = clock.run(4);
        let Filter::DropShadow(before) = handle.get().filters()[0] else {
            panic!("expected drop-shadow");
        };

        let handle = m.to_with(k, &curve, target_red.clone(), opts_polar);
        let Filter::DropShadow(immediately) = handle.get().filters()[0] else {
            panic!("expected drop-shadow");
        };
        assert!(
            (immediately.color().r - before.color().r).abs() < 0.05
                && (immediately.color().g - before.color().g).abs() < 0.05
                && (immediately.color().b - before.color().b).abs() < 0.05,
            "{polar:?}: achromatic cross-space retarget snapped from {:?} to {:?}",
            before.color(),
            immediately.color()
        );
        let _ = clock.run_until_settled();
        assert_eq!(handle.get(), target_red);
    }
}

/// A reversed discrete filter transition plays backwards —
/// starting at `contrast(0.2)` at `t = 0`, holding it at `25 ms`, switching to
/// `blur(8)` past `50 ms`, and settling at `blur(8)` at `100 ms` — matching
/// reversed scalar / `blur -> blur` semantics and invalidating layout at `t = 0`.
#[test]
fn reversed_discrete_filter_plays_backwards_and_matches_scalar_reversal() {
    use iced_core::time::Instant;

    use crate::Repeat;
    use crate::track::Tier;

    let from = list([blur(8.0)]);
    let to = list([Filter::Contrast(0.2)]);
    let rev = linear(100).repeat(Repeat::ONCE.reverse());

    let t0 = Instant::now();
    let m = Motion::new();
    let k = key!();
    let k_scalar = key!();
    let k_blur = key!();
    m.declare_at(Some(t0));

    let _ = m.to(k, &rev, from.clone());
    let _ = m.to(k_scalar, &rev, 0.0_f32);
    let _ = m.to(k_blur, &rev, list([blur(8.0)]));

    let handle = m.to(k, &rev, to.clone());
    handle.mark_tier(Tier::Layout);
    let scalar = m.to(k_scalar, &rev, 1.0_f32);
    let blur_h = m.to(k_blur, &rev, list([blur(0.0)]));

    // At t = 0, reversed curve immediately jumps to the end and reports origin as target.
    assert_eq!(handle.target(), from);
    assert_eq!(blur_h.target(), list([blur(8.0)]));
    assert_eq!(scalar.target(), 0.0);
    assert_eq!(handle.get(), to, "t = 0 must start at contrast(0.2)");
    assert_eq!(scalar.get(), 1.0);

    let status0 = m.tick(t0);
    assert!(status0.animating);
    assert!(
        status0.layout_invalid,
        "zero-delay reversed discrete switch must invalidate layout at t = 0"
    );
    assert_eq!(handle.get(), to);

    let _ = m.tick(t0 + Duration::from_millis(25));
    assert_eq!(handle.get(), to, "at 25 ms must still show contrast(0.2)");
    assert!((scalar.get() - 0.75).abs() < 1e-4);

    let _ = m.tick(t0 + Duration::from_millis(50));
    assert_eq!(
        handle.get(),
        to,
        "at exact 50 ms directed progress is 0.5 >= 0.5 -> contrast(0.2)"
    );

    let _ = m.tick(t0 + Duration::from_millis(60));
    assert_eq!(
        handle.get(),
        from,
        "past 50 ms (60 ms) must switch to blur(8)"
    );
    assert!((scalar.get() - 0.40).abs() < 1e-4);

    let _ = m.tick(t0 + Duration::from_millis(100));
    assert_eq!(handle.get(), from, "at 100 ms must settle at blur(8)");
    assert!(!handle.is_animating());
    assert_eq!(blur_h.get(), list([blur(8.0)]));
}

/// A delayed reversed discrete filter holds `blur(8)` during
/// the 50 ms delay, jumps to `contrast(0.2)` when the delay expires, switches
/// back to `blur(8)` past 100 ms, and settles at `blur(8)` at 150 ms.
#[test]
fn delayed_reversed_discrete_filter_holds_origin_during_delay() {
    use iced_core::time::Instant;

    use crate::Repeat;

    let from = list([blur(8.0)]);
    let to = list([Filter::Contrast(0.2)]);
    let curve = linear(100)
        .repeat(Repeat::ONCE.reverse())
        .delayed(Duration::from_millis(50));

    let t0 = Instant::now();
    let m = Motion::new();
    m.declare_at(Some(t0));
    let k = key!();
    let _ = m.to(k, &curve, from.clone());
    let handle = m.to(k, &curve, to.clone());

    assert_eq!(handle.target(), from);
    assert_eq!(handle.get(), from, "t = 0 during delay must hold blur(8)");

    let _ = m.tick(t0);
    assert_eq!(handle.get(), from);

    let _ = m.tick(t0 + Duration::from_millis(25));
    assert_eq!(
        handle.get(),
        from,
        "at 25 ms during delay must hold blur(8)"
    );

    let _ = m.tick(t0 + Duration::from_millis(50));
    assert_eq!(
        handle.get(),
        to,
        "at 50 ms (delay end) must jump to contrast(0.2)"
    );

    let _ = m.tick(t0 + Duration::from_millis(75));
    assert_eq!(handle.get(), to, "at 75 ms must still show contrast(0.2)");

    let _ = m.tick(t0 + Duration::from_millis(110));
    assert_eq!(handle.get(), from, "at 110 ms must switch back to blur(8)");

    let _ = m.tick(t0 + Duration::from_millis(150));
    assert_eq!(handle.get(), from, "at 150 ms must settle at blur(8)");
    assert!(!handle.is_animating());
}

/// Alternating multi-run discrete switches, and a switch under a reversed
/// spring, respect direction and repetition.
#[test]
fn alternating_and_discrete_modes_respect_direction_and_repeats() {
    use iced_core::time::Instant;

    use crate::Repeat;

    let from = list([blur(8.0)]);
    let to = list([Filter::Contrast(0.2)]);

    // 1. Alternating 2-run ease: from -> to -> from.
    let alt = linear(100).repeat(Repeat::times(2).alternate());
    let mut t = Instant::now();
    let m = Motion::new();
    m.declare_at(Some(t));
    let k = key!();
    let _ = m.to(k, &alt, from.clone());
    let handle = m.to(k, &alt, to.clone());
    assert_eq!(handle.target(), from);
    assert_eq!(handle.get(), from);
    let _ = m.tick(t);
    t += Duration::from_millis(25);
    let _ = m.tick(t);
    assert_eq!(handle.get(), from, "run 1 at 25 ms: from");
    t += Duration::from_millis(50);
    let _ = m.tick(t);
    assert_eq!(handle.get(), to, "run 1 at 75 ms: to");
    t += Duration::from_millis(50);
    let _ = m.tick(t);
    assert_eq!(handle.get(), to, "run 2 at 125 ms: still to");
    t += Duration::from_millis(50);
    let _ = m.tick(t);
    assert_eq!(handle.get(), from, "run 2 at 175 ms: back to from");
    t += Duration::from_millis(30);
    let _ = m.tick(t);
    assert_eq!(handle.get(), from, "settled at from");
    assert!(!handle.is_animating());

    // 2. A spring with Spring + Repeat::ONCE.reverse(): repeat and
    // direction on a spring are ignored (a spring runs once, forwards), so
    // the switch plays forwards, as a scalar under the same spring does.
    let rev_spring = spring(0.0, 100).repeat(Repeat::ONCE.reverse());
    let m = Motion::new();
    let mut clock = FrameClock::new(&m);
    let k = key!();
    let _ = m.to(k, &rev_spring, from.clone());
    let handle = m.to(k, &rev_spring, to.clone());
    assert_eq!(handle.target(), to, "a spring ignores the reversal");
    assert_eq!(handle.get(), from, "Spring Default starts at from");
    let _ = clock.run_until_settled();
    assert_eq!(handle.get(), to, "Spring Default settles at to");
    assert!(!handle.is_animating());
}

/// A curve-only update mid-switch on a reversed discrete
/// filter must restart the switch timeline instead of collapsing immediately
/// into `Body::Live(next)`.
#[test]
fn curve_only_update_mid_reversed_discrete_filter_does_not_abort() {
    use iced_core::time::Instant;

    use crate::Repeat;

    let from = list([blur(8.0)]);
    let to = list([Filter::Contrast(0.2)]);
    let rev_100 = linear(100).repeat(Repeat::ONCE.reverse());
    let rev_200 = linear(200).repeat(Repeat::ONCE.reverse());
    let fwd_100 = linear(100);

    let mut t = Instant::now();
    let m = Motion::new();
    m.declare_at(Some(t));
    let k = key!();
    let _ = m.to(k, &rev_100, from.clone());
    let handle = m.to(k, &rev_100, to.clone());

    let _ = m.tick(t);
    t += Duration::from_millis(25);
    let _ = m.tick(t);
    assert_eq!(handle.get(), to);

    // Curve-only update (same target `to`) while `switched == true` on a reversed run.
    m.declare_at(Some(t));
    let _ = m.to(k, &rev_200, to.clone());
    assert!(
        handle.is_animating(),
        "curve-only update must not collapse reversed switch into settled Live(next)"
    );
    assert_eq!(handle.get(), to);
    assert_eq!(handle.target(), from);

    // Advance 75 ms (< 100 ms midpoint of 200 ms): still `to`.
    for _ in 0..3 {
        t += Duration::from_millis(25);
        let _ = m.tick(t);
    }
    assert_eq!(handle.get(), to);

    // Advance another 50 ms (total 125 ms > 100 ms): switches to `from`.
    for _ in 0..2 {
        t += Duration::from_millis(25);
        let _ = m.tick(t);
    }
    assert_eq!(handle.get(), from);

    // Advance to settle at `from`.
    for _ in 0..4 {
        t += Duration::from_millis(25);
        let _ = m.tick(t);
    }
    assert_eq!(handle.get(), from);
    assert!(!handle.is_animating());

    // Now recurve to forward `once` (same target `to`): switches forward to `to`!
    m.declare_at(Some(t));
    let _ = m.to(k, &fwd_100, to.clone());
    assert_eq!(handle.target(), to);
    assert!(handle.is_animating());
    t += Duration::from_millis(1);
    let _ = m.tick(t); // wake from idle
    assert_eq!(handle.get(), from);
    for _ in 0..4 {
        t += Duration::from_millis(25);
        let _ = m.tick(t);
    }
    assert_eq!(handle.get(), to);
    assert!(!handle.is_animating());
}
