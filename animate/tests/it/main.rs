//! `iced_animate`'s integration tests: one harness, one module per feature.
//! The time model (`timeline`, `engine_edges`), gradients against recorded
//! browser vectors, the host's frame loop, and the widgets.

mod browser_vectors;
mod engine_edges;
mod host;
#[cfg(all(feature = "geometry", feature = "wgpu", feature = "tiny-skia"))]
mod path_widget;
// The simulator uses iced's fallback renderer, whose DeviceGrid
// implementation needs both stock backends enabled on this crate.
#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
mod sized;
mod timeline;
