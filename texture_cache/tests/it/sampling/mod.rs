//! How composites read and blend their textures: the kernels against an
//! f64 model, sharpness at rest, Snap reads, hardware source-over, the exact
//! division shader, the shader compiler's f32 arithmetic and the cache format.
mod blending;
mod cache_format;
mod divide;
mod flat_composites;
mod kernels;
mod shader_compiler;
mod sharpness_ab;
mod snap_reads;
