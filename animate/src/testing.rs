//! Drives a [`Motion`] engine through synthetic frames in tests.
//!
//! Hidden from the documentation because it is not part of the animation
//! API, but public and stable so that downstream crates can test their own
//! widgets against the engine without a window.

use std::time::Duration;

use iced_core::time::Instant;

use crate::{Motion, TickStatus};

/// The interval between two frames of a [`FrameClock`]: 60 Hz.
pub const FRAME: Duration = Duration::from_micros(16_667);

/// How many frames [`FrameClock::run_until_settled`] tries before giving up.
const MAX_FRAMES: usize = 10_000;

/// Stamps `motion`'s declarations with `at` instead of the instant they
/// are made (`None`: the real instant again), so a test that drives the
/// engine with synthetic instants decides when its declarations happen.
/// [`FrameClock`] does this for you.
pub fn declare_at(motion: &Motion, at: Option<Instant>) {
    motion.declare_at(at);
}

/// Makes [`scale_factor`](crate::scale_factor) return `scale_factor` on
/// this thread until the guard is dropped, whatever renderers set
/// process-wide meanwhile — so that a test laying out at one factor is not
/// disturbed by tests drawing at another in parallel (a screenshot sets the
/// process-wide factor it was taken at). Other threads see the
/// process-wide factor as before.
#[must_use = "the factor is in force until the guard is dropped"]
pub fn scale_factor_on_this_thread(scale_factor: f32) -> ScaleFactorGuard {
    ScaleFactorGuard(crate::pixel::set_on_this_thread(Some(scale_factor)))
}

/// Restores, when dropped, the factor in force on this thread before
/// [`scale_factor_on_this_thread`].
#[derive(Debug)]
pub struct ScaleFactorGuard(Option<f32>);

impl Drop for ScaleFactorGuard {
    fn drop(&mut self) {
        let _ = crate::pixel::set_on_this_thread(self.0);
    }
}

#[cfg(feature = "geometry")]
thread_local! {
    static PATH_BUILDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// How many times a path widget has built its geometry on this thread.
///
/// Diagnostics only: tests use it to prove that a frame whose values did not
/// change reuses the cached geometry.
#[cfg(feature = "geometry")]
#[must_use]
pub fn path_geometry_builds() -> u64 {
    PATH_BUILDS.with(std::cell::Cell::get)
}

#[cfg(feature = "geometry")]
pub(crate) fn note_path_geometry_build() {
    PATH_BUILDS.with(|builds| builds.set(builds.get() + 1));
}

#[cfg(all(feature = "wgpu", feature = "geometry"))]
thread_local! {
    static PATH_PROJECTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// How many times a path widget has projected its mesh on this thread.
///
/// Diagnostics only: projecting also re-strokes the plan's strokes along
/// the projected centrelines, so tests use it to prove that a redraw whose
/// values did not change reuses the projected mesh too, not just the flat
/// tessellation that [`path_geometry_builds`] counts.
#[cfg(all(feature = "wgpu", feature = "geometry"))]
#[must_use]
pub fn path_mesh_projections() -> u64 {
    PATH_PROJECTIONS.with(std::cell::Cell::get)
}

#[cfg(all(feature = "wgpu", feature = "geometry"))]
pub(crate) fn note_path_mesh_projection() {
    PATH_PROJECTIONS.with(|projections| projections.set(projections.get() + 1));
}

/// A monotonic 60 Hz clock bound to one engine.
///
/// The engine derives its delta from the timestamps it is handed, so a helper
/// that restarted from `Instant::now()` on each call would feed it timestamps
/// older than its last tick, and a zero delta advances nothing.
///
/// The clock also stamps every declaration made between its frames with the
/// last frame's instant (the engine otherwise stamps a declaration with the
/// real instant it is made), so a run declared between frames is charged
/// exactly one frame on the next one, whether the engine was idle or not.
#[derive(Debug)]
pub struct FrameClock {
    motion: Motion,
    now: Instant,
}

impl FrameClock {
    /// Creates a clock for `motion`, starting now. Nothing is ticked yet.
    #[must_use]
    pub fn new(motion: &Motion) -> Self {
        let now = Instant::now();
        motion.declare_at(Some(now));
        Self {
            motion: motion.clone(),
            now,
        }
    }

    /// The timestamp the next frame will be one [`FRAME`] after.
    #[must_use]
    pub fn now(&self) -> Instant {
        self.now
    }

    /// Advances the engine by `frames` frames and returns the status of the
    /// last one (`TickStatus::default()` for zero frames).
    #[must_use]
    pub fn run(&mut self, frames: usize) -> TickStatus {
        let mut status = TickStatus::default();

        for _ in 0..frames {
            self.now += FRAME;
            status = self.motion.tick(self.now);
        }

        status
    }

    /// Runs frames until the engine reports nothing animating, returning how
    /// many it took (at most `10_000`).
    #[must_use]
    pub fn run_until_settled(&mut self) -> usize {
        for frame in 1..=MAX_FRAMES {
            if !self.run(1).animating {
                return frame;
            }
        }

        MAX_FRAMES
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::FrameClock;
    use crate::{Curve, Motion, SpringParams, key};

    /// A fast spring for tests; not the shipped `curves::SMOOTH`.
    const FAST: Curve = Curve::spring(SpringParams::new(0.0, Duration::from_millis(300)));

    #[test]
    fn the_frame_clock_reports_the_last_status_and_counts_to_settle() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let key = key!();

        let _ = m.to(key, FAST, 0.0_f32);
        let value = m.to(key, FAST, 100.0_f32);

        let _ = clock.run(1);
        assert!(
            value.get() > 0.0 && value.get() < 100.0,
            "the first frame after a declaration moves it: {}",
            value.get()
        );
        assert!(clock.run(1).animating);

        let frames = clock.run_until_settled();
        assert!(
            frames > 5 && frames < 120,
            "a 300 ms spring settles in well under 2 s: {frames}"
        );
        assert!(!value.is_animating());
        assert!(!clock.run(1).animating, "settled engines report no work");
    }
}
