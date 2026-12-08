//! The device pixel: what a layout that moves is snapped to.
//!
//! Text in iced sits on whole device pixels vertically — cosmic-text
//! truncates a line's position — while quads, borders and images are drawn
//! wherever the layout puts them, fractions included. A layout that glides
//! by fractions of a pixel therefore moves its boxes smoothly and its text in
//! whole-pixel jumps, a little out of step with them: the text visibly snaps
//! against its own background. Moving the layout itself in whole device
//! pixels puts everything on the same steps, which is what a browser does
//! when it snaps its boxes to the pixel grid.
//!
//! Layout is measured in logical pixels. A widget that receives its renderer
//! during layout asks [`DeviceGrid`] for that window's scale;
//! `iced_texture_cache` implements it with the scale adopted for the frame.
//! Enable this crate's matching `wgpu` and/or `tiny-skia` features for raw
//! iced renderers. They use the legacy process-wide [`scale_factor`]
//! fallback. The window's `Rescaled` event alone
//! is no substitute for the renderer value — it carries the window factor
//! without an application's own scale and would put the grid off device
//! pixels whenever the two differ. An application on another renderer either
//! implements [`DeviceGrid`] or calls [`set_scale_factor`] for the fallback.
//!
//! A test can put a factor in force on its own thread alone
//! (`testing::scale_factor_on_this_thread`), so that tests drawing at other
//! factors in parallel do not move its grid.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

/// `1.0_f32.to_bits()`: until a frame says otherwise, a device pixel is a
/// logical one.
static SCALE_FACTOR: AtomicU32 = AtomicU32::new(0x3F80_0000);

/// Who put [`SCALE_FACTOR`] in force: nobody yet, a [`Host`](crate::Host)
/// from its window's `Rescaled` event, or the application.
static SOURCE: AtomicU8 = AtomicU8::new(UNSET);
const UNSET: u8 = 0;
const WINDOW: u8 = 1;
const APPLICATION: u8 = 2;

/// Whether the unset fallback has been warned about.
static WARNED: AtomicBool = AtomicBool::new(false);

/// The device-pixel grid belonging to one renderer.
///
/// Widget layout receives the window's renderer, so a multi-window
/// application must ask it for the scale instead of observing whichever
/// window last updated the legacy process-wide fallback. Renderers that do
/// not expose a grid return `None`; animated layout then uses
/// [`scale_factor`], preserving the existing integration contract.
pub trait DeviceGrid {
    /// Device pixels per logical pixel for this renderer's current frame.
    fn device_scale(&self) -> Option<f32> {
        None
    }
}

impl DeviceGrid for () {}

#[cfg(feature = "wgpu")]
impl DeviceGrid for iced_wgpu::Renderer {}

#[cfg(feature = "tiny-skia")]
impl DeviceGrid for iced_tiny_skia::Renderer {}

#[cfg(any(feature = "wgpu", feature = "tiny-skia"))]
impl<A, B> DeviceGrid for iced_renderer::fallback::Renderer<A, B>
where
    A: DeviceGrid,
    B: DeviceGrid,
{
    fn device_scale(&self) -> Option<f32> {
        match self {
            Self::Primary(renderer) => renderer.device_scale(),
            Self::Secondary(renderer) => renderer.device_scale(),
        }
    }
}

thread_local! {
    /// A factor in force on this thread alone, over the process-wide one:
    /// see `testing::scale_factor_on_this_thread`.
    static ON_THIS_THREAD: std::cell::Cell<Option<f32>> = const { std::cell::Cell::new(None) };
}

/// The number of device pixels per logical pixel, as last set.
#[must_use]
pub fn scale_factor() -> f32 {
    ON_THIS_THREAD
        .with(std::cell::Cell::get)
        .unwrap_or_else(|| f32::from_bits(SCALE_FACTOR.load(Ordering::Relaxed)))
}

/// Puts `scale_factor` in force on this thread alone (`None`: the
/// process-wide one again); returns what was in force here before.
#[cfg(any(test, feature = "testing"))]
pub(crate) fn set_on_this_thread(scale_factor: Option<f32>) -> Option<f32> {
    ON_THIS_THREAD.with(|on| on.replace(scale_factor))
}

/// Records how many device pixels there are per logical pixel. Anything not
/// finite and positive is ignored.
pub fn set_scale_factor(scale_factor: f32) {
    if scale_factor.is_finite() && scale_factor > 0.0 {
        SCALE_FACTOR.store(scale_factor.to_bits(), Ordering::Relaxed);
        SOURCE.store(APPLICATION, Ordering::Relaxed);
    }
}

/// The window's own factor, from its `Rescaled` event: in force unless the
/// application set one ([`set_scale_factor`]), which knows its own scale too.
pub(crate) fn adopt_window_scale(scale_factor: f32) {
    if scale_factor.is_finite()
        && scale_factor > 0.0
        && SOURCE.load(Ordering::Relaxed) != APPLICATION
    {
        SCALE_FACTOR.store(scale_factor.to_bits(), Ordering::Relaxed);
        SOURCE.store(WINDOW, Ordering::Relaxed);
    }
}

/// [`scale_factor`], for a layout whose renderer has no [`DeviceGrid`]:
/// warns once when nothing ever put a factor in force, so a snap to
/// logical pixels on a `HiDPI` display does not pass silently.
pub(crate) fn fallback_scale_factor() -> f32 {
    if SOURCE.load(Ordering::Relaxed) == UNSET
        && ON_THIS_THREAD.with(std::cell::Cell::get).is_none()
        && !WARNED.swap(true, Ordering::Relaxed)
    {
        log::warn!(
            "iced_animate: pixel snapping with no scale factor known; snapping to \
             logical pixels. Call `iced_animate::set_scale_factor` or implement \
             `DeviceGrid` for the renderer"
        );
    }
    scale_factor()
}

/// `value` moved to a whole number of device pixels away from `target`, at
/// `scale_factor` device pixels per logical one.
///
/// The grid is anchored at the target, for the reason the kit anchors every
/// grid there: a value that has arrived is exactly its target, not the
/// nearest pixel to it, so snapping a motion never moves where it rests.
/// Only the way there is quantised: every frame of it differs from the next
/// by whole device pixels, the steps text takes anyway.
#[must_use]
pub fn snap_toward(value: f32, target: f32, scale_factor: f32) -> f32 {
    let sane = value.is_finite() && target.is_finite() && scale_factor.is_finite();

    if sane && scale_factor > 0.0 {
        ((value - target) * scale_factor).round() / scale_factor + target
    } else {
        value
    }
}

/// `value`, on its way from `from` to `target`, moved to a whole number of
/// device pixels from whichever of the two it is nearer.
///
/// A grid anchored at the target alone ([`snap_toward`]) is off the start by
/// a fraction of a pixel whenever the distance is not whole device pixels,
/// and the first frame of the motion jumps by that fraction — on the frame
/// the eye is watching for the motion to begin, while it is still slow.
/// Anchored at the start for the first half and at the target for the
/// second, the motion leaves exactly from where it rested and lands exactly
/// where it is going, and the one step that is not a whole pixel falls in
/// the middle, where the motion is fastest and a fraction goes unseen.
#[must_use]
pub fn snap_between(value: f32, from: f32, target: f32, scale_factor: f32) -> f32 {
    let anchor = if from.is_finite() && (value - from).abs() < (value - target).abs() {
        from
    } else {
        target
    };

    snap_toward(value, anchor, scale_factor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapped_value_is_whole_device_pixels_from_its_target() {
        for scale_factor in [1.0_f32, 1.25, 1.5, 2.0] {
            for tenth in -300..300 {
                let value = 18.3 + tenth as f32 / 10.0;
                let snapped = snap_toward(value, 18.3, scale_factor);
                let steps = (snapped - 18.3) * scale_factor;

                assert!(
                    (steps - steps.round()).abs() < 1e-3,
                    "{value} at {scale_factor}x lands {steps} device px from the target"
                );
                assert!(
                    (snapped - value).abs() * scale_factor <= 0.5 + 1e-3,
                    "moved by more than half a device pixel"
                );
            }
        }
    }

    #[test]
    fn a_value_at_its_target_is_left_exactly_there() {
        for target in [0.0, 5.0, 18.3, 27.77] {
            assert_eq!(snap_toward(target, target, 1.25), target);
        }
    }

    /// The first half of a snapped motion is whole pixels from where it
    /// started, the second whole pixels from where it ends, and both ends
    /// are exact.
    #[test]
    fn a_motion_snapped_between_its_ends_leaves_and_lands_exactly() {
        let (from, target, scale) = (40.0_f32, 18.3_f32, 1.25_f32);

        assert_eq!(snap_between(from, from, target, scale), from);
        assert_eq!(snap_between(target, from, target, scale), target);

        for hundredth in 0..=100 {
            let value = from + (target - from) * hundredth as f32 / 100.0;
            let snapped = snap_between(value, from, target, scale);
            let anchor = if (value - from).abs() < (value - target).abs() {
                from
            } else {
                target
            };
            let steps = (snapped - anchor) * scale;

            assert!(
                (steps - steps.round()).abs() < 1e-3,
                "{value} landed {steps} device px from {anchor}"
            );
        }

        assert_eq!(
            snap_between(3.3, f32::NAN, 10.0, 1.0),
            snap_toward(3.3, 10.0, 1.0),
            "an unknown start falls back to the target"
        );
    }

    #[test]
    fn nonsense_is_left_alone() {
        assert!(snap_toward(f32::NAN, 1.0, 1.0).is_nan());
        assert_eq!(snap_toward(3.3, f32::INFINITY, 1.0), 3.3);
        assert_eq!(snap_toward(3.3, 1.0, 0.0), 3.3);
    }
}
