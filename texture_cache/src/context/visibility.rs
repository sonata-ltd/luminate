//! D110: the supporting plane's provenance along a 3D context walk.
//!
//! (Finish pass GPUK: the build round's `f64` tile plan, sweep and chord
//! footprints that lived here are gone; wgpu draws from `gpu_plan.rs`, the
//! CPU from `certified.rs` and the same plan, both from the exact
//! footprints.)

use iced_animate::transform::Matrix3d;

use crate::coverage::coplanar;

/// `Π`'s provenance (D110) along a context walk: the matrix whose `z = 0`
/// image is the plane of the layer at the end of `steps` when every step is
/// in-plane; else `None` (the layer defines its own plane).
pub(crate) fn support_through(start: Matrix3d, steps: &[Matrix3d]) -> Option<Matrix3d> {
    steps
        .iter()
        .all(|step| coplanar::is_in_plane_step(&step.to_array()))
        .then_some(start)
}
