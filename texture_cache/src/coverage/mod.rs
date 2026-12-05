//! D71: the exact per-plane coverage and visibility core (design v4,
//! `scratchpad/i4/d71-design-v4.md`; build plan `d71-build-plan.md`).
//!
//! - [`geometry`]: exact canonical geometry from the declared `f32` inputs
//!   (D97): exact device half-planes, corner arcs, a certified `f64` pixel
//!   classifier (the fast path) and exact containment.
//! - [`coplanar`]: D110 supporting planes, exact ties, exact depth.
//! - [`area`]: certified area of a region bounded by lines and conic arcs
//!   (exact roots, closed-form arcs refined to any precision).
//! - [`partition`]: the per-pixel visibility partition (D77/D78) and the
//!   exact hit test.
//! - [`run`]: the composition-run evaluator (D93), one quantisation per
//!   store (D99, D85), refine until decided (D82), D111's explicit error for
//!   unproven multi-arc ties.
//! - [`table`]: D99's committed quantiser table, version 1.
//!
//! Independent reference: the `coverage_reference` crate (tests only).
#![allow(dead_code)] // the 3D and glass paths wire more of it in (d71-build-plan.md)
#![allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::unreadable_literal,
    clippy::needless_range_loop,
    clippy::cast_lossless,
    clippy::needless_pass_by_value,
    clippy::missing_panics_doc,
    clippy::collapsible_if,
    clippy::cast_possible_wrap,
    clippy::manual_is_multiple_of,
    clippy::unnecessary_to_owned,
    clippy::cloned_ref_to_slice_refs
)]

pub(crate) mod area;
pub(crate) mod backend;
pub(crate) mod coplanar;
pub(crate) mod fast;
pub(crate) mod geometry;
mod group;
pub(crate) mod interval;
pub(crate) mod partition;
pub(crate) mod poly;
mod precision;
pub(crate) mod run;
pub(crate) mod sampled;
mod separation;
pub(crate) mod table;

#[cfg(test)]
mod bench;
#[cfg(test)]
mod tests;

/// An exact rational.
pub(crate) use backend::Q;

/// Exact conversion of a finite `f32`.
pub(crate) fn q32(x: f32) -> Option<Q> {
    Q::from_float(f64::from(x))
}

/// Exact conversion of a finite `f64`.
pub(crate) fn q64(x: f64) -> Option<Q> {
    Q::from_float(x)
}

/// The current renderer/resampler API is infallible. Stop at that boundary
/// when exact evaluation fails; an enclosure endpoint or centre sample
/// must never become an apparently successful exact frame.
pub(crate) fn undecided(error: run::DecisionError) -> ! {
    crate::diagnostics::add(|local| &local.undecided_pixels, 1);
    log::error!("exact pixel evaluation failed: {error:?}");
    panic!("exact pixel evaluation failed: {error:?}");
}
