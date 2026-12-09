//! Workspace-only reference tests: the renderers against the independent
//! `f64` references (`gradient_reference`, `filter_reference`) and the
//! blending-space model (`luminate_testkit::space`). One harness, one module
//! per feature; tiers as in `texture_cache/tests/it/main.rs` (GPU tests are
//! `#[ignore]`d, long ones sit in a `nightly` module).

use luminate_testkit::digest;

mod backdrop;
mod backend;
mod corner_mask;
mod filters;
mod gradients;
