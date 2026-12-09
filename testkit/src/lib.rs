//! Helpers shared by the workspace's integration test harnesses
//! (`<crate>/tests/it/main.rs`): workspace-only, never published.
//!
//! - [`tolerance`]: the tolerance policy as named constants, and the pixel
//!   comparisons every pixel assertion goes through;
//! - [`gpu`]: headless renderers (`wgpu` under the cross-process GPU budget,
//!   and `tiny-skia`);
//! - [`isolated`]: tests of process-wide state, each in a process of its own;
//! - [`rng`]: small deterministic generators;
//! - [`digest`]: per-frame digests for comparing two runs (`TEST_DIGEST`);
//! - [`space`]: the independent `f64` model of the two blending spaces;
//! - [`sweep`]: long sweeps split between the pull-request and nightly tiers.
#![allow(
    missing_docs,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::return_self_not_must_use,
    clippy::cast_possible_wrap
)]

pub mod digest;
pub mod gpu;
pub mod isolated;
pub mod rng;
pub mod space;
pub mod sweep;
pub mod tolerance;

pub use sweep::Sweep;
pub use tolerance::{
    Diff, Tolerance, assert_category, assert_close, assert_exact, compare, pixel, rgb,
};
