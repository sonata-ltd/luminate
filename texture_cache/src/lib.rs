#![doc = include_str!("../README.md")]

mod ancestors;
mod cached;
#[cfg(feature = "wgpu")]
mod change_gpu;
mod clip;
#[cfg(feature = "wgpu")]
mod composite;
mod compositor;
mod context;
#[cfg(feature = "wgpu")]
mod context_gpu;
#[path = "decoration/mod.rs"]
pub(crate) mod decoration_paint;
mod diagnostics;
mod discovery;
mod display_list;
pub mod effect;
mod filter;
mod frame;
mod frosted;
mod geometry;
mod glass_graph;
#[cfg(all(feature = "wgpu", any(test, feature = "internal-testing")))]
mod gpu_permit;
mod gradient;
#[cfg(any(feature = "tiny-skia", test))]
mod hash;
#[cfg(feature = "wgpu")]
mod hash_gpu;
mod layer_context;
mod mask;
mod morph;
mod node;
mod pager;
mod pointer;
mod publication;
mod reaction;
mod read;
mod record;
mod reduce;
#[cfg(feature = "wgpu")]
mod reduce_gpu;
mod renderer;
#[cfg(any(feature = "tiny-skia", test))]
mod resample;
mod sampling;
#[path = "shadow/mod.rs"]
pub(crate) mod shadow_paint;
mod snapshot;
#[cfg(feature = "tiny-skia")]
mod soft_present;
mod stack;
#[cfg(feature = "wgpu")]
mod stored_view;
#[cfg(feature = "tiny-skia")]
mod tape;
#[cfg(all(test, feature = "tiny-skia"))]
mod test_support;
#[doc(hidden)]
#[cfg(any(test, feature = "internal-testing"))]
pub mod testing;
mod texture_cache;
#[cfg(feature = "wgpu")]
mod timing;
mod wake;
mod warp;

#[cfg(not(any(feature = "wgpu", feature = "tiny-skia")))]
compile_error!(
    "iced_texture_cache needs at least one backend: enable the `wgpu` or the `tiny-skia` \
     feature (or both)"
);

/// The format of every cache texture on wgpu: recorded layers, group surfaces,
/// snapshots, filtered pictures, reductions and a 3D context's samples.
///
/// Matches `iced_wgpu`'s colour space: `Rgba8UnormSrgb` (8-bit, premultiplied,
/// sRGB-encoded storage of gamma-correct linear colour) when
/// [`iced_graphics::color::GAMMA_CORRECTION`] is `true` (the default), and
/// `Rgba8Unorm` when `iced`'s `web-colors` feature is enabled. A window's
/// swapchain format (`Bgra8UnormSrgb`, `Rgb10a2Unorm`, float, …) changes only
/// the final composite onto it, never a cache's bytes.
#[cfg(feature = "wgpu")]
pub const CACHE_FORMAT: wgpu::TextureFormat = if iced_graphics::color::GAMMA_CORRECTION {
    wgpu::TextureFormat::Rgba8UnormSrgb
} else {
    wgpu::TextureFormat::Rgba8Unorm
};

/// Native transport encoding matching [`CACHE_FORMAT`] on wgpu.
#[cfg(feature = "wgpu")]
pub(crate) const WGPU_TRANSFER_ENCODING: publication::TransferEncoding =
    if iced_graphics::color::GAMMA_CORRECTION {
        publication::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8
    } else {
        publication::TransferEncoding::EncodedSrgbPremultipliedRgba8
    };

// Crate-internal re-exports so internal modules share canonical names without
// leaking implementation types into the public crate root.
pub(crate) use node::SnapshotStore;
pub(crate) use publication::{
    PublicationDemand, PublicationInterest, ResolvedTransfer, TransferEncoding, TransferImage,
    TransferNeed, TransferSnapshot,
};
pub(crate) use snapshot::Sampling as ReaderSampling;

pub use iced_animate;
/// CSS compositing, blending, clipping and masking: `iced_animate::compositing`,
/// re-exported so a host styling [`Layer::mix_blend_mode`],
/// [`Layer::isolation`], [`Layer::clip_path`], and [`Layer::mask`] names the
/// same types.
pub use iced_animate::compositing;
pub use iced_animate::compositing::{
    BlendMode, ClipPath, ClipShape, FillRule, Inset, Isolation, MaskClip, MaskComposite,
    MaskDimension, MaskLayer, MaskList, MaskMode, MaskRepeat, MaskRepeatAxis, MaskSize, MaskSource,
    Position, ShapeRadius,
};
/// Decorative strokes: `iced_animate::decoration`, re-exported so a host
/// styling [`DecorationLayer`] names the same types.
pub use iced_animate::decoration;
pub use iced_animate::decoration::{DecorationLine, DecorationStyle, StrokeCap, Wave};
pub use iced_animate::path::DashPattern;
/// CSS box shadows and text shadows: `iced_animate::shadow`, re-exported so a
/// host styling [`Layer::box_shadow`] and [`Layer::text_shadow`] names the
/// same types.
pub use iced_animate::shadow;
/// Scroll- and view-progress timelines: `iced_animate::timeline`, re-exported
/// so a host driving [`Layer`], [`Frosted`], [`DecorationLayer`], or
/// [`GradientLayer`] from scroll progress names the same types.
pub use iced_animate::timeline;
pub use iced_animate::timeline::{
    AnimationRange, RangeOffset, ScrollAxis, ScrollMetrics, ScrollTimeline, Timeline, TimelineName,
    TimelineOptions, TimelinePhase, TimelineRegistry, TimelineSample, ViewInset, ViewMetrics,
    ViewRangeName, ViewTimeline,
};
/// 2D transforms: `iced_animate::transform`, re-exported, so a host
/// compositing through this crate names the same types it places and
/// hit-tests with.
pub use iced_animate::transform;
pub use iced_animate::transform::TransformPose;
pub use iced_animate::{
    AnimLayer, AnimationOptions, Compose, CompositeOperation, Discrete, IterationCompositeOperation,
};

pub use cached::{Layer, PixelSnap, layer};
pub use compositor::Compositor;
pub use context::ContextPlane;
pub use decoration_paint::{
    DecorationCache, DecorationLayer, DecorationPaint, DecorationRenderer, decoration,
};
pub use display_list::DisplayList;
pub use filter::{FilterQuality, filter_quality, set_filter_quality};
pub use frame::{FrameError, FrameTarget};
pub use frosted::{Frosted, frosted};
pub use gradient::{
    Corners, GradientCache, GradientLayer, GradientPaint, GradientRenderer, gradient,
};
pub use morph::{Morph, MorphFrame, MorphPath};
pub use pager::{Pager, pager};
pub use publication::{PublicationScope, Publishing, publishing};
pub use record::{Composite, Frost, Record, SnapshotRenderer, TextureRenderer};
pub use renderer::{Backend, Renderer};
pub use stack::{Stack, stack};
pub use texture_cache::{TextureCache, TextureCacheId};
pub use warp::{Corner, Genie, GenieShape, MAX_STRETCH_POWER, Warp};

#[doc(hidden)]
pub mod __private {
    pub use crate::pointer::translate_pointer_event;
    pub use iced_core::Element;
}

// The halves are nameable because the aliases mention them, but they have
// no public constructors: use `Renderer`/`Compositor`.
#[doc(hidden)]
#[cfg(feature = "tiny-skia")]
pub use compositor::TinySkiaCompositor;
#[doc(hidden)]
#[cfg(feature = "wgpu")]
pub use compositor::WgpuCompositor;
#[doc(hidden)]
#[cfg(feature = "tiny-skia")]
pub use renderer::TinySkiaRenderer;
#[doc(hidden)]
#[cfg(feature = "wgpu")]
pub use renderer::WgpuRenderer;

/// An iced element rendered by this crate's [`Renderer`].
pub type Element<'a, Message, Theme = iced_core::Theme> =
    iced_core::Element<'a, Message, Theme, Renderer>;
