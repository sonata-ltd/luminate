//! Unattended captures: flip a demo on a timer instead of on a click.

use std::time::{Duration, Instant};

use iced::Subscription;

/// The environment variable that enables autoplay when set to `1`.
pub const ENV: &str = "ANIM_AUTOPLAY";

const PERIOD: Duration = Duration::from_millis(1500);

/// Fires once every 1.5 s while enabled.
///
/// Read the environment once ([`Autoplay::from_env`]) in `main` or in the
/// application's constructor. Do not read it inside `subscription()`, which runs on
/// every update cycle.
#[derive(Debug, Clone, Copy)]
pub struct Autoplay {
    enabled: bool,
    last: Option<Instant>,
}

impl Autoplay {
    /// Autoplay that is on when `enabled` is `true`.
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            last: None,
        }
    }

    /// Reads [`ENV`] once.
    #[must_use]
    pub fn from_env() -> Self {
        Self::new(std::env::var(ENV).is_ok_and(|value| value == "1"))
    }

    /// Whether autoplay is on.
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Frame timestamps while enabled; nothing otherwise.
    ///
    /// Map the `Instant` to the example's own message and hand it to
    /// [`Autoplay::tick`].
    pub fn subscription(&self) -> Subscription<Instant> {
        if self.enabled {
            iced::window::frames()
        } else {
            Subscription::none()
        }
    }

    /// Returns `true` the first time and then once per period. The periods
    /// keep their cadence (the next is due a period after the last was due,
    /// not after the frame that noticed it), so the pace does not depend on
    /// the frame rate; after a stall of two periods or more it starts again
    /// from `now`.
    pub fn tick(&mut self, now: Instant) -> bool {
        let due = self
            .last
            .is_none_or(|last| now.duration_since(last) >= PERIOD);
        if due {
            self.last = Some(self.last.map_or(now, |last| {
                if now.duration_since(last) >= 2 * PERIOD {
                    now
                } else {
                    last + PERIOD
                }
            }));
        }
        due
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames every 160 ms overshoot each due time by up to a frame; the
    /// periods still fall on the 1.5 s cadence instead of drifting by the
    /// overshoot (which would give 0, 1600, 3200, 4800, 6400).
    #[test]
    fn the_period_keeps_its_cadence_at_a_slow_frame_rate() {
        let start = Instant::now();
        let mut autoplay = Autoplay::new(true);
        let fired: Vec<u64> = (0..=40_u64)
            .map(|frame| frame * 160)
            .filter(|&ms| autoplay.tick(start + Duration::from_millis(ms)))
            .collect();
        // Exact (CPU arithmetic): due at 0, 1500, 3000, 4500, 6000 ms; the
        // first frame at or after each.
        assert_eq!(fired, [0, 1600, 3040, 4640, 6080]);
    }

    /// After a stall of two periods or more, the cadence restarts from now.
    #[test]
    fn a_stall_restarts_the_cadence() {
        let start = Instant::now();
        let mut autoplay = Autoplay::new(true);
        assert!(autoplay.tick(start));
        assert!(autoplay.tick(start + Duration::from_millis(5000)));
        assert!(!autoplay.tick(start + Duration::from_millis(6400)));
        assert!(autoplay.tick(start + Duration::from_millis(6500)));
    }
}
