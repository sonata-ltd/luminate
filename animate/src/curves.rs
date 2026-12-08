//! Shared animation curve presets.
//!
//! Declared in one place so that everything built on the engine moves with
//! one voice, and retuning the feel of an interface is an edit in one file.
//!
//! Spring durations here are *perceptual* durations, calibrated exactly as
//! `SwiftUI`'s `Spring(duration:bounce:)` is (see [`SpringParams::new`]), so
//! these presets and Apple's are directly comparable — and this set runs a
//! little shorter than Apple's own, which are tuned for touch, where a finger
//! has already told the eye where things are going. A pointer-driven desktop
//! interface reads the same motion as unhurried at these lengths. Apple's
//! numbers (`.smooth` 0.5 s, `.snappy` 0.5 s / bounce 0.15, `.bouncy` 0.5 s /
//! bounce 0.3) can be typed in directly wherever they suit better.

use std::time::Duration;

use crate::TimingFunction;

use crate::{Curve, Delay, SpringParams};

/// Parameters behind [`SMOOTH`]; also [`SpringParams::default`].
pub(crate) const SMOOTH_PARAMS: SpringParams = SpringParams::new(0.0, Duration::from_millis(400));

/// The default transition: settles quickly, does not overshoot.
///
/// Use this unless there is a reason not to. It is a spring, so a value
/// retargeted mid-flight continues from its current motion. Apple's
/// `Spring.smooth` with a fifth off the duration: 99 % of the way there in
/// 430 ms rather than 535 ms.
pub const SMOOTH: Curve = Curve::spring(SMOOTH_PARAMS);

/// A brisker [`SMOOTH`], for small elements that should feel immediate.
///
/// Between Apple's `.smooth` and its `.interactiveSpring`: short enough that
/// a control answers a click without ceremony, long enough to still read as
/// movement rather than a cut.
pub const QUICK: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(220)));

/// Overshoots slightly on arrival, for something appearing, not adjusting.
///
/// Apple's `Spring.bouncy` with a touch more bounce: a 7 % overshoot, which
/// is plenty. Keep it for small elements — a chip, a badge, a toggle.
/// Overshoot on something large,
/// and especially on something carrying text through
/// [`Cached`](https://docs.rs/iced_texture_cache), spends extra frames off
/// the pixel grid, where the compositor has to resample and the text softens.
pub const BOUNCY: Curve = Curve::spring(SpringParams::new(0.35, Duration::from_millis(500)));

/// Structural motion: a panel collapsing, a stack sliding between pages.
///
/// Slower and heavier than [`SMOOTH`] because it moves a large area, where a
/// fast transition reads as a jump rather than a movement. No bounce, for the
/// reason given on [`BOUNCY`].
pub const STRUCTURAL: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(450)));

/// How long [`FADE`] takes.
///
/// Named so [`COLLAPSE`] can wait exactly that long rather than repeating a
/// number that would drift out of step the first time the fade is retuned.
const FADE_MS: u64 = 180;

/// Closing the space an element leaves behind, once it has faded out.
///
/// Delayed by the full length of [`FADE`], on purpose. A collapse clips what
/// it shrinks, so overlapping the two cuts the element in half against
/// whatever lies below while it is still visible. Waiting means the clip only
/// ever eats something already invisible.
pub const COLLAPSE: Curve = Curve::ease(TimingFunction::EASE_IN_OUT, Duration::from_millis(220))
    .with_delay(Delay::after(Duration::from_millis(FADE_MS)));

/// A plain fade, where spring physics would be meaningless.
///
/// Opacity has no momentum to preserve, so a duration curve is both cheaper
/// and more predictable than a spring.
pub const FADE: Curve = Curve::ease(TimingFunction::EASE_OUT, Duration::from_millis(FADE_MS));

#[cfg(test)]
mod tests {
    use super::{QUICK, SMOOTH, STRUCTURAL};
    use crate::testing::{FRAME, FrameClock};
    use crate::{Curve, Motion, key};

    /// Seconds until a track under `curve` covers 99 % of a 0 → 100 move.
    fn arrival(curve: &Curve) -> f32 {
        let m = Motion::new();
        let k = key!();
        let mut clock = FrameClock::new(&m);

        let _ = m.to(k, curve, 0.0_f32);
        let _ = clock.run(1);
        let value = m.to(k, curve, 100.0_f32);

        for frame in 1..10_000 {
            let _ = clock.run(1);

            if value.get() >= 99.0 {
                return frame as f32 * FRAME.as_secs_f32();
            }
        }

        f32::INFINITY
    }

    #[test]
    fn a_spring_arrives_within_its_perceptual_duration() {
        // The calibration in one assertion: a no-bounce spring is 99 % done
        // when its duration elapses. One 60 Hz frame is 6 % of the shortest
        // preset here, hence the 15 % bound.
        for (name, curve, duration) in [
            ("SMOOTH", SMOOTH, 0.4),
            ("QUICK", QUICK, 0.22),
            ("STRUCTURAL", STRUCTURAL, 0.45),
        ] {
            let arrived = arrival(&curve);
            assert!(
                (arrived - duration).abs() <= duration * 0.15,
                "{name}: duration {duration} s, arrived at {arrived} s"
            );
        }
    }
}
