//! Backend-free CSS compositing, clipping, and masking arithmetic:
//!
//! - [`blend`]: CSS Compositing and Blending Level 1 (§9–11) — [`BlendMode`],
//!   [`Isolation`], and exact gamma-encoded sRGB blending and Porter–Duff
//!   `source-over` compositing.
//! - [`clip_path`]: CSS Masking 1 §5 & CSS Shapes 1 §2.2 / §6 — [`ClipPath`],
//!   [`ClipShape`], [`Inset`], [`ShapeRadius`], [`FillRule`],
//!   [`ResolvedClipPath`], exact point-in-shape hit testing, and a
//!   zero-dependency analytic anti-aliased coverage rasteriser.
//! - [`mask`]: CSS Masking 1 §7 & CSS Backgrounds 3 §3.4 / §3.6 / §3.9 —
//!   [`MaskList`], [`MaskLayer`], [`MaskSource`], [`MaskMode`],
//!   [`MaskComposite`], [`MaskClip`], [`MaskRepeat`], [`MaskRepeatAxis`],
//!   [`MaskSize`], [`MaskDimension`], [`ResolvedMaskTile`], encoded-sRGB
//!   Rec. 709 luminance extraction, and mask layer compositing.

pub mod blend;
pub mod clip_path;
pub mod mask;
pub(crate) mod raster;

pub use crate::values::Position;
pub use blend::{BlendMode, Isolation};
pub use clip_path::{ClipPath, ClipShape, FillRule, Inset, ResolvedClipPath, ShapeRadius};
pub use mask::{
    MaskClip, MaskComposite, MaskDimension, MaskLayer, MaskList, MaskMode, MaskRepeat,
    MaskRepeatAxis, MaskSize, MaskSource, ResolvedMaskTile,
};
