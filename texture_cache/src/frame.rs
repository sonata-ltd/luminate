//! The target a frame is drawn for: see
//! [`TextureRenderer::begin_frame`](crate::TextureRenderer::begin_frame).

use std::fmt;

use iced_core::{Rectangle, Size};

/// The target a frame is drawn for: its size in physical pixels and the
/// scale factor it is presented at.
///
/// Both decide what a frame rasterises: the scale how finely, the size how
/// much (a raster computes only what the target shows). Built through
/// [`FrameTarget::new`], which refuses a target nothing can be drawn for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameTarget {
    physical: Size<u32>,
    scale_factor: f32,
}

impl FrameTarget {
    /// The target of `physical` pixels at `scale_factor`.
    ///
    /// # Errors
    ///
    /// [`FrameError::InvalidScale`] for a scale factor that is not positive
    /// and finite, [`FrameError::EmptyTarget`] for a size with a zero side
    /// or whose logical size is not finite.
    pub fn new(physical: Size<u32>, scale_factor: f32) -> Result<Self, FrameError> {
        if !(scale_factor.is_finite() && scale_factor > 0.0) {
            return Err(FrameError::InvalidScale(scale_factor));
        }
        let target = Self {
            physical,
            scale_factor,
        };
        let logical = target.logical();
        if physical.width == 0
            || physical.height == 0
            || !(logical.width.is_finite() && logical.height.is_finite())
        {
            return Err(FrameError::EmptyTarget(physical));
        }
        Ok(target)
    }

    /// The size in physical pixels.
    #[must_use]
    pub const fn physical(&self) -> Size<u32> {
        self.physical
    }

    /// The scale factor: physical pixels per logical one.
    #[must_use]
    pub const fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    /// The target in logical pixels, at the origin: what a frame drawn for
    /// it can show.
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // a target's side, exact below 2^24
    pub fn logical(&self) -> Rectangle {
        Rectangle::with_size(Size::new(
            self.physical.width as f32 / self.scale_factor,
            self.physical.height as f32 / self.scale_factor,
        ))
    }
}

/// Why a frame could not be begun, or could not be presented or captured as
/// drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum FrameError {
    /// A scale factor that is not positive and finite.
    InvalidScale(f32),
    /// A target with a zero side, or one too large for its scale.
    EmptyTarget(Size<u32>),
    /// A checked capture of a frame that was not begun
    /// ([`TextureRenderer::begin_frame`](crate::TextureRenderer::begin_frame)).
    NotBegun,
    /// A frame begun inside a record: a record draws into its texture, at
    /// the texture's own scale, never a frame of its own.
    InsideRecord,
    /// The frame was begun for one target and presented or captured for
    /// another. Nothing is presented or captured; the renderer adopts the
    /// requested scale, so the next frame is drawn for it.
    TargetMismatch {
        /// The target the frame was begun for.
        begun: FrameTarget,
        /// The target it was presented or captured for.
        requested: FrameTarget,
    },
    /// A frame not begun for a target was drawn at one scale and presented
    /// or captured at another: everything scale-dependent in it (recorded
    /// textures, composites, gradients, glass) was rasterised for the wrong
    /// scale. Nothing is presented or captured; the renderer adopts the
    /// requested scale, so the next frame is drawn at it.
    ScaleMismatch {
        /// The scale the frame was drawn at.
        drawn: f32,
        /// The scale it was presented or captured at.
        requested: f32,
    },
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScale(scale) => {
                write!(f, "scale factor {scale} is not positive and finite")
            }
            Self::EmptyTarget(size) => {
                write!(
                    f,
                    "a {}x{} target can show nothing",
                    size.width, size.height
                )
            }
            Self::NotBegun => f.write_str("no frame was begun for a target"),
            Self::InsideRecord => f.write_str("a frame cannot be begun inside a record"),
            Self::TargetMismatch { begun, requested } => write!(
                f,
                "the frame was begun for {}x{} at {} and requested for {}x{} at {}",
                begun.physical.width,
                begun.physical.height,
                begun.scale_factor,
                requested.physical.width,
                requested.physical.height,
                requested.scale_factor
            ),
            Self::ScaleMismatch { drawn, requested } => write!(
                f,
                "the frame was drawn at scale {drawn} and requested at scale {requested}"
            ),
        }
    }
}

impl std::error::Error for FrameError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_target_needs_a_positive_finite_scale_and_a_size() {
        let size = Size::new(10, 10);
        for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                FrameTarget::new(size, scale),
                Err(FrameError::InvalidScale(_))
            ));
        }
        assert_eq!(
            FrameTarget::new(Size::new(0, 10), 1.0),
            Err(FrameError::EmptyTarget(Size::new(0, 10)))
        );
        assert_eq!(
            FrameTarget::new(Size::new(u32::MAX, 1), f32::MIN_POSITIVE),
            Err(FrameError::EmptyTarget(Size::new(u32::MAX, 1)))
        );
        let target = FrameTarget::new(Size::new(15, 30), 1.5).expect("valid");
        assert_eq!(
            target.logical(),
            Rectangle::with_size(Size::new(10.0, 20.0))
        );
    }
}
