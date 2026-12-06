#![doc = include_str!("../README.md")]

pub mod color;
pub mod curves;
pub mod dither;
pub mod filter;
pub mod geometry;
pub mod gradient;
pub mod path;
pub mod premultiplied;
pub mod structured;
pub mod transform;
pub mod values;
pub mod widget;

#[doc(hidden)]
pub mod testing;

mod decay;
mod engine;
mod host;
mod key;
mod length;
#[cfg(feature = "geometry")]
mod path_render;
#[cfg(feature = "geometry")]
mod path_widget;
mod pixel;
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

pub use decay::Decay;
pub use engine::{Motion, Presence, Target, TickStatus};
pub use key::MotionKey;
pub use length::AnimLength;
pub use pixel::{DeviceGrid, scale_factor, set_scale_factor, snap_between, snap_toward};
pub use repeat::{Repeat, RepeatDirection};
pub use set::MotionSet;
pub use spring::{Spring, SpringParams};
pub use structured::{ColorAnimation, Discrete};
pub use timing::{StepPosition, TimingFunction};
pub use track::{Curve, CurveKind, Easing, Tier};
pub use transform::Interpolate;
pub use value::{Anim, Animatable, INLINE_COMPONENTS};

/// Support items the `key!` and `motion_set!` macros expand to.
///
/// Not part of the public API: anything here may change without notice.
#[doc(hidden)]
pub mod __private {
    pub use crate::key::site_hash;
}
