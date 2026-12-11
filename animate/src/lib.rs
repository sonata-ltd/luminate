#![doc = include_str!("../README.md")]

pub mod color;
pub mod compositing;
pub mod curves;
pub mod decoration;
pub mod filter;
pub mod gradient;
pub mod path;
pub mod shadow;
pub mod structured;
pub mod timeline;
pub mod transform;
pub mod values;
pub mod widget;

/// Test harness helpers (a deterministic frame clock, declaration instants,
/// scoped scale factors), for tests of widgets built on this crate. Behind
/// the `testing` feature: never in a production build.
#[cfg(any(test, feature = "testing"))]
pub mod testing;

mod compose;
mod decay;
#[cfg(feature = "geometry")]
mod decoration_widget;
mod dither;
mod engine;
mod geometry;
mod host;
mod interpolate;
mod key;
mod keyframes;
mod length;
#[cfg(feature = "geometry")]
mod path_render;
#[cfg(feature = "geometry")]
mod path_widget;
mod pixel;
mod premultiplied;
mod repeat;
mod set;
pub mod settle;
mod shape;
mod sized;
mod slots;
mod spring;
mod timing;
mod track;
mod value;

pub use compose::{
    AnimLayer, AnimationOptions, Compose, CompositeOperation, Discrete, IterationCompositeOperation,
};
pub use decay::Decay;
pub use engine::{
    EventKind, Motion, MotionEvent, PlayState, Playable, Presence, Target, TickStatus,
};
pub use geometry::Corners;
pub use interpolate::{Interpolate, InterpolateContext};
pub use key::MotionKey;
pub use keyframes::{Keyframe, Keyframes};
pub use length::AnimLength;
pub use pixel::{DeviceGrid, scale_factor, set_scale_factor, snap_between, snap_toward};
pub use repeat::{Repeat, RepeatDirection};
pub use set::MotionSet;
pub use spring::{Spring, SpringParams};
pub use structured::ColorAnimation;
pub use timing::{LinearStops, StepPosition, TimingFunction};
pub use track::{Curve, CurveKind, Delay, Fill, Tier};
pub use value::{Anim, Animatable, INLINE_COMPONENTS, Progress};

/// Render arithmetic `iced_texture_cache` shares (dithering, premultiplied
/// storage, rounded-rectangle coverage).
///
/// Not part of the public API: anything here may change without notice;
/// the workspace pins the two crates to the same version (`=`).
#[doc(hidden)]
pub mod __internal {
    /// Blue-noise dithering and quantisation.
    pub mod dither {
        pub use crate::dither::*;
    }
    /// Device-pixel rounded-rectangle geometry and coverage.
    pub mod geometry {
        pub use crate::geometry::*;
    }
    /// sRGB premultiplied validity caps.
    pub mod premultiplied {
        pub use crate::premultiplied::*;
    }
    /// Closed-form rounded-rectangle box-shadow evaluation and spread geometry.
    pub mod shadow {
        pub use crate::shadow::eval::*;
    }
    /// Analytic device-space decoration stroke evaluation and bounds.
    pub mod decoration {
        pub use crate::decoration::eval::*;
    }
    /// Target-local GPU clip-path geometry extraction.
    pub mod clip_path {
        pub use crate::compositing::raster::{ClipPathGpuData, ClipPathGpuEdge, extract_gpu_data};
    }
}

/// Support items the `key!` and `motion_set!` macros expand to.
///
/// Not part of the public API: anything here may change without notice.
#[doc(hidden)]
pub mod __private {
    pub use crate::key::site_hash;
}
