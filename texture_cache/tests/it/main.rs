//! `iced_texture_cache`'s integration tests: one harness, one module per
//! feature. Shared helpers (the tolerance policy, renderer builders,
//! generators, digests and the f64 blending-space model) come from
//! `luminate_testkit`.
//!
//! Tiers (`ci.sh`, `.github/workflows/ci.yml`):
//! - fast: everything not `#[ignore]`d, on tiny-skia (`cargo nextest run`);
//! - GPU: the `#[ignore]`d tests that need an adapter, except the nightly ones
//!   (`--run-ignored only -E 'not test(/(^|::)nightly::/)'`);
//! - nightly: tests in a `nightly` module (long sweeps and measurements), in
//!   release (`--run-ignored all -E 'test(/(^|::)nightly::/)'`).
//!
//! Each module's header states the contract it checks, and each pixel
//! assertion the tolerance it holds a picture to (`luminate_testkit::tolerance`).

use luminate_testkit::digest;

mod backdrop;
mod compositing;
mod composition;
mod decorations;
mod filters;
mod gpu;
mod gradients;
mod nightly;
mod presentation;
mod retention;
mod sampling;
mod scene;
mod shadows;
mod tiling;
mod timeline;
mod transform2d;
mod transform3d;
