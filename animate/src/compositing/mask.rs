//! CSS Masking Level 1 (§7): [`MaskList`], [`MaskLayer`], [`MaskSource`],
//! [`MaskMode`], [`MaskComposite`], [`MaskClip`], [`MaskRepeat`],
//! [`MaskRepeatAxis`], [`MaskSize`], [`MaskDimension`], placement and tiling
//! ([`ResolvedMaskTile`]), encoded-sRGB Rec. 709 luminance conversion, and
//! Porter–Duff mask compositing.
//!
//! - **Luminance.** Following CSS Masking 1 §7.4 and SVG's default
//!   `color-interpolation: sRGB` (matching Chromium/Skia `SkLumaColorFilter`,
//!   Firefox, and WPT `mask-mode-*`), [`luminance_from_srgb_straight`] and
//!   [`luminance_from_srgb_premul`] apply Rec. 709 weights
//!   `(0.2126, 0.7152, 0.0722)` directly in gamma-encoded sRGB.
//! - **Layer order.** Layers in a [`MaskList`] are ordered front-to-back as
//!   CSS specifies; [`composite_mask_stack`] folds them bottom-to-top,
//!   ignoring the bottommost layer's [`MaskComposite`].
//! - **Animation.** [`MaskList`] implements [`Interpolate`], [`Target`] (with
//!   [`ColorAnimation`] options), and [`Playable`](crate::Playable); gradient
//!   sources blend smoothly into [`MaskSource::Gradient`] or
//!   [`MaskSource::GradientMix`].

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use iced_core::{Size, image};

use crate::engine::Target;
use crate::gradient::{Gradient, GradientMix};
use crate::key::MotionKey;
use crate::structured::ColorAnimation;
use crate::track::Curve;
use crate::values::{Length, LengthPercentage, Offset, Position};
use crate::{Anim, Interpolate, InterpolateContext, Motion};

/// Encoded sRGB Rec. 709 luminance weights (CSS Masking 1 / SVG
/// `color-interpolation: sRGB`).
const LUMA_R: f64 = 0.2126;
const LUMA_G: f64 = 0.7152;
const LUMA_B: f64 = 0.0722;

/// Sanitises a scalar to `0.0..=1.0`, mapping non-finite values to `0.0`.
#[inline]
fn sanitise_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// How a mask layer's pixel values become mask coverage (CSS Masking 1 §7.4
/// `mask-mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum MaskMode {
    /// Uses the source's natural channel: alpha for raster images and CSS
    /// gradients (CSS default).
    #[default]
    MatchSource,
    /// Uses the source's alpha channel directly.
    Alpha,
    /// Uses encoded sRGB Rec. 709 luminance multiplied by alpha.
    Luminance,
}

/// How a mask layer combines with the accumulated layers beneath it (CSS
/// Masking 1 §7.10 `mask-composite`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum MaskComposite {
    /// `add` (Porter–Duff `source-over`): `s + d · (1 − s)`.
    #[default]
    Add,
    /// `subtract` (Porter–Duff `source-out`): `s · (1 − d)`.
    Subtract,
    /// `intersect` (Porter–Duff `source-in`): `s · d`.
    Intersect,
    /// `exclude` (Porter–Duff `xor`): `s · (1 − d) + d · (1 − s)`.
    Exclude,
}

/// Which box clips a mask layer's painting area (CSS Masking 1 §7.6
/// `mask-clip`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum MaskClip {
    /// Clips mask painting to the element's border box (CSS default).
    #[default]
    BorderBox,
    /// Does not clip mask painting to the border box.
    NoClip,
}

/// Tiling behaviour along one axis (CSS Backgrounds 3 §3.4, CSS Masking 1
/// §7.5 `mask-repeat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum MaskRepeatAxis {
    /// Repeats indefinitely along the axis (CSS default).
    #[default]
    Repeat,
    /// Places a single unrepeated tile.
    NoRepeat,
    /// Repeats whole tiles spaced evenly across the box without clipping; falls
    /// back to a single positioned tile if fewer than two fit.
    Space,
    /// Rescales the tile so an integer number of copies fits the box exactly,
    /// then repeats.
    Round,
}

/// Horizontal and vertical tiling behaviour for a [`MaskLayer`] (CSS
/// `mask-repeat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MaskRepeat {
    /// Horizontal tiling mode.
    pub x: MaskRepeatAxis,
    /// Vertical tiling mode.
    pub y: MaskRepeatAxis,
}

impl MaskRepeat {
    /// `repeat`: repeats on both axes (CSS default).
    pub const REPEAT: Self = Self::new(MaskRepeatAxis::Repeat, MaskRepeatAxis::Repeat);
    /// `no-repeat`: single tile on both axes.
    pub const NO_REPEAT: Self = Self::new(MaskRepeatAxis::NoRepeat, MaskRepeatAxis::NoRepeat);
    /// `repeat-x`: repeats horizontally only.
    pub const REPEAT_X: Self = Self::new(MaskRepeatAxis::Repeat, MaskRepeatAxis::NoRepeat);
    /// `repeat-y`: repeats vertically only.
    pub const REPEAT_Y: Self = Self::new(MaskRepeatAxis::NoRepeat, MaskRepeatAxis::Repeat);
    /// `space`: evenly spaced unclipped tiles on both axes.
    pub const SPACE: Self = Self::new(MaskRepeatAxis::Space, MaskRepeatAxis::Space);
    /// `round`: integer-fitted tiles on both axes.
    pub const ROUND: Self = Self::new(MaskRepeatAxis::Round, MaskRepeatAxis::Round);

    /// Creates a repeat mode with independent horizontal and vertical axes.
    #[must_use]
    pub const fn new(x: MaskRepeatAxis, y: MaskRepeatAxis) -> Self {
        Self { x, y }
    }
}

impl Default for MaskRepeat {
    fn default() -> Self {
        Self::REPEAT
    }
}

/// One axis of an explicit [`MaskSize`] (CSS `<length-percentage> | auto`).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum MaskDimension {
    /// Derived from the source's intrinsic aspect ratio, or the reference box
    /// if the source has no intrinsic size.
    #[default]
    Auto,
    /// An explicit length or percentage of the reference box's axis.
    Length(LengthPercentage),
}

impl MaskDimension {
    /// Whether two dimensions are structurally and bitwise identical (suitable
    /// for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Auto, Self::Auto) => true,
            (Self::Length(a), Self::Length(b)) => a.exact_eq(b),
            _ => false,
        }
    }

    /// Feeds this dimension to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Auto => 0_u8.hash(state),
            Self::Length(lp) => {
                1_u8.hash(state);
                lp.hash_exact(state);
            }
        }
    }

    fn interpolate_dim(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        match (self, to) {
            (Self::Auto, Self::Auto) => Self::Auto,
            (Self::Length(a), Self::Length(b)) => Self::Length(a.interpolate(b, t, cx)),
            _ if t < 0.5 => self.clone(),
            _ => to.clone(),
        }
    }
}

impl From<LengthPercentage> for MaskDimension {
    fn from(value: LengthPercentage) -> Self {
        Self::Length(value)
    }
}

impl From<Length> for MaskDimension {
    fn from(value: Length) -> Self {
        Self::Length(value.into())
    }
}

impl From<Offset> for MaskDimension {
    fn from(value: Offset) -> Self {
        Self::Length(value.into())
    }
}

impl From<f32> for MaskDimension {
    /// Logical pixels.
    fn from(px: f32) -> Self {
        Self::Length(LengthPercentage::px(px))
    }
}

/// How a mask layer's image is sized within the mask positioning area (CSS
/// Backgrounds 3 §3.9, CSS Masking 1 §7.8 `mask-size`).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum MaskSize {
    /// Intrinsic image size, or the reference box when the source has no
    /// intrinsic dimensions (CSS default).
    #[default]
    Auto,
    /// Largest size preserving aspect ratio that fits completely inside the
    /// reference box.
    Contain,
    /// Smallest size preserving aspect ratio that completely covers the
    /// reference box.
    Cover,
    /// Explicit `(width, height)` dimensions, each either a length-percentage
    /// or `auto`.
    Explicit(MaskDimension, MaskDimension),
}

impl MaskSize {
    /// Explicit `(width, height)`.
    #[must_use]
    pub fn explicit(width: impl Into<MaskDimension>, height: impl Into<MaskDimension>) -> Self {
        Self::Explicit(width.into(), height.into())
    }

    /// Explicit width with `auto` height.
    #[must_use]
    pub fn width(width: impl Into<MaskDimension>) -> Self {
        Self::Explicit(width.into(), MaskDimension::Auto)
    }

    /// `auto` width with explicit height.
    #[must_use]
    pub fn height(height: impl Into<MaskDimension>) -> Self {
        Self::Explicit(MaskDimension::Auto, height.into())
    }

    /// Whether two mask sizes are structurally and bitwise identical (suitable
    /// for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Auto, Self::Auto)
            | (Self::Contain, Self::Contain)
            | (Self::Cover, Self::Cover) => true,
            (Self::Explicit(aw, ah), Self::Explicit(bw, bh)) => aw.exact_eq(bw) && ah.exact_eq(bh),
            _ => false,
        }
    }

    /// Feeds this size to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Auto => 0_u8.hash(state),
            Self::Contain => 1_u8.hash(state),
            Self::Cover => 2_u8.hash(state),
            Self::Explicit(w, h) => {
                3_u8.hash(state);
                w.hash_exact(state);
                h.hash_exact(state);
            }
        }
    }

    fn interpolate_size(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        match (self, to) {
            (Self::Auto, Self::Auto) => Self::Auto,
            (Self::Contain, Self::Contain) => Self::Contain,
            (Self::Cover, Self::Cover) => Self::Cover,
            (Self::Explicit(aw, ah), Self::Explicit(bw, bh)) => {
                Self::Explicit(aw.interpolate_dim(bw, t, cx), ah.interpolate_dim(bh, t, cx))
            }
            _ if t < 0.5 => self.clone(),
            _ => to.clone(),
        }
    }
}

/// The image source of a [`MaskLayer`] (CSS Masking 1 §7.3 `mask-image`).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum MaskSource {
    /// Explicit CSS `mask-image: none` layer: contributes `0.0` (transparent)
    /// inside a multi-layer stack; a single-layer list containing only `None`
    /// disables masking altogether ([`MaskList::is_none`]).
    #[default]
    None,
    /// A raster image handle.
    Image(image::Handle),
    /// A CSS gradient (no intrinsic size; defaults to the mask positioning
    /// area).
    Gradient(Gradient),
    /// An interpolated or cross-faded CSS gradient mix (produced automatically
    /// when animating between incompatible gradient mask sources).
    GradientMix(GradientMix),
}

impl MaskSource {
    /// Whether two mask sources are structurally and bitwise identical
    /// (suitable for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::None, Self::None) => true,
            (Self::Image(a), Self::Image(b)) => a == b,
            (Self::Gradient(a), Self::Gradient(b)) => a.exact_eq(b),
            (Self::GradientMix(a), Self::GradientMix(b)) => a.exact_eq(b),
            _ => false,
        }
    }

    /// Feeds this source to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::None => 0_u8.hash(state),
            Self::Image(handle) => {
                1_u8.hash(state);
                handle.id().hash(state);
            }
            Self::Gradient(gradient) => {
                2_u8.hash(state);
                gradient.hash_exact(state);
            }
            Self::GradientMix(mix) => {
                3_u8.hash(state);
                mix.hash_exact(state);
            }
        }
    }

    fn as_gradient_mix(&self) -> Option<GradientMix> {
        match self {
            Self::Gradient(g) => Some(GradientMix::single(g.clone())),
            Self::GradientMix(m) => Some(m.clone()),
            Self::None | Self::Image(_) => None,
        }
    }

    fn interpolate_source(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        if let (Some(a), Some(b)) = (self.as_gradient_mix(), to.as_gradient_mix()) {
            let mixed = a.interpolate(&b, t, cx);
            return if let Some(single) = mixed.as_single()
                && matches!((self, to), (Self::Gradient(_), Self::Gradient(_)))
            {
                Self::Gradient(single.clone())
            } else {
                Self::GradientMix(mixed)
            };
        }
        if self == to {
            return self.clone();
        }
        if t < 0.5 { self.clone() } else { to.clone() }
    }
}

impl From<image::Handle> for MaskSource {
    fn from(handle: image::Handle) -> Self {
        Self::Image(handle)
    }
}

impl From<Gradient> for MaskSource {
    fn from(gradient: Gradient) -> Self {
        Self::Gradient(gradient)
    }
}

impl From<GradientMix> for MaskSource {
    fn from(mix: GradientMix) -> Self {
        Self::GradientMix(mix)
    }
}

/// One layer of a CSS `mask` stack (CSS Masking 1 §7).
///
/// Defaults follow CSS Masking 1 initial values: `position = 0% 0%`
/// ([`Position::zero`]), `size = auto`, `repeat = repeat`,
/// `mode = match-source`, `composite = add`, `clip = border-box`.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskLayer {
    source: MaskSource,
    mode: MaskMode,
    position: Position,
    size: MaskSize,
    repeat: MaskRepeat,
    composite: MaskComposite,
    clip: MaskClip,
}

impl Default for MaskLayer {
    fn default() -> Self {
        Self::none()
    }
}

impl MaskLayer {
    /// Creates a mask layer for `source` with CSS initial values
    /// (`position = 0% 0%`, `size = auto`, `repeat = repeat`,
    /// `mode = match-source`, `composite = add`, `clip = border-box`).
    #[must_use]
    pub fn new(source: impl Into<MaskSource>) -> Self {
        Self {
            source: source.into(),
            mode: MaskMode::MatchSource,
            position: Position::zero(),
            size: MaskSize::Auto,
            repeat: MaskRepeat::REPEAT,
            composite: MaskComposite::Add,
            clip: MaskClip::BorderBox,
        }
    }

    /// An explicit `mask-image: none` layer.
    #[must_use]
    pub fn none() -> Self {
        Self::new(MaskSource::None)
    }

    /// A raster image mask layer.
    #[must_use]
    pub fn image(handle: impl Into<image::Handle>) -> Self {
        Self::new(MaskSource::Image(handle.into()))
    }

    /// A CSS gradient mask layer.
    #[must_use]
    pub fn gradient(gradient: Gradient) -> Self {
        Self::new(MaskSource::Gradient(gradient))
    }

    /// Sets the [`MaskMode`].
    #[must_use]
    pub const fn with_mode(mut self, mode: MaskMode) -> Self {
        self.mode = mode;
        self
    }

    /// Sets the mask placement [`Position`].
    #[must_use]
    pub fn with_position(mut self, position: Position) -> Self {
        self.position = position;
        self
    }

    /// Sets the [`MaskSize`].
    #[must_use]
    pub fn with_size(mut self, size: MaskSize) -> Self {
        self.size = size;
        self
    }

    /// Sets the [`MaskRepeat`] tiling mode.
    #[must_use]
    pub const fn with_repeat(mut self, repeat: MaskRepeat) -> Self {
        self.repeat = repeat;
        self
    }

    /// Sets the [`MaskComposite`] operator.
    #[must_use]
    pub const fn with_composite(mut self, composite: MaskComposite) -> Self {
        self.composite = composite;
        self
    }

    /// Sets the [`MaskClip`] painting clip box.
    #[must_use]
    pub const fn with_clip(mut self, clip: MaskClip) -> Self {
        self.clip = clip;
        self
    }

    /// The mask image source.
    #[must_use]
    pub fn source(&self) -> &MaskSource {
        &self.source
    }

    /// The mask interpretation mode.
    #[must_use]
    pub const fn mode(&self) -> MaskMode {
        self.mode
    }

    /// The mask placement position.
    #[must_use]
    pub fn position(&self) -> &Position {
        &self.position
    }

    /// The mask sizing rule.
    #[must_use]
    pub fn size(&self) -> &MaskSize {
        &self.size
    }

    /// The mask repeat mode.
    #[must_use]
    pub const fn repeat(&self) -> MaskRepeat {
        self.repeat
    }

    /// The mask composite operator.
    #[must_use]
    pub const fn composite(&self) -> MaskComposite {
        self.composite
    }

    /// The mask clip box.
    #[must_use]
    pub const fn clip(&self) -> MaskClip {
        self.clip
    }

    /// Whether two mask layers are structurally and bitwise identical (suitable
    /// for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.mode == other.mode
            && self.repeat == other.repeat
            && self.composite == other.composite
            && self.clip == other.clip
            && self.source.exact_eq(&other.source)
            && self.position.exact_eq(&other.position)
            && self.size.exact_eq(&other.size)
    }

    /// Feeds every field of this layer to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.source.hash_exact(state);
        self.mode.hash(state);
        self.position.hash_exact(state);
        self.size.hash_exact(state);
        self.repeat.hash(state);
        self.composite.hash(state);
        self.clip.hash(state);
    }

    /// Resolves this layer's concrete tile size, placement origin, and repeat
    /// pattern against `box_size` and optional `intrinsic` image dimensions
    /// (CSS Backgrounds 3 §3.4, §3.6, §3.9).
    ///
    /// Pass `intrinsic = None` for sources with no intrinsic dimensions (such
    /// as CSS gradients). Returns `None` when the source is [`MaskSource::None`],
    /// `box_size` is non-positive or non-finite, `intrinsic` is `Some` with
    /// non-positive or non-finite dimensions, or the resolved tile size or
    /// position is invalid.
    #[must_use]
    pub fn resolve_tile(
        &self,
        box_size: Size,
        intrinsic: Option<Size>,
    ) -> Option<ResolvedMaskTile> {
        if matches!(self.source, MaskSource::None) {
            return None;
        }
        let bw = f64::from(box_size.width);
        let bh = f64::from(box_size.height);
        if !(bw.is_finite() && bh.is_finite() && bw > 0.0 && bh > 0.0) {
            return None;
        }
        let intrinsic_dims = match intrinsic {
            None => None,
            Some(s) => {
                let (iw, ih) = (f64::from(s.width), f64::from(s.height));
                if !(iw.is_finite() && ih.is_finite() && iw > 0.0 && ih > 0.0) {
                    return None;
                }
                Some((iw, ih))
            }
        };

        // Step 1: resolve `mask-size` (CSS Backgrounds 3 §3.9).
        let (mut tw, mut th, x_auto, y_auto) = match &self.size {
            MaskSize::Auto => {
                let (w, h) = intrinsic_dims.unwrap_or((bw, bh));
                (w, h, true, true)
            }
            MaskSize::Contain => {
                let (w, h) = if let Some((iw, ih)) = intrinsic_dims {
                    let s = (bw / iw).min(bh / ih);
                    (iw * s, ih * s)
                } else {
                    (bw, bh)
                };
                (w, h, false, false)
            }
            MaskSize::Cover => {
                let (w, h) = if let Some((iw, ih)) = intrinsic_dims {
                    let s = (bw / iw).max(bh / ih);
                    (iw * s, ih * s)
                } else {
                    (bw, bh)
                };
                (w, h, false, false)
            }
            MaskSize::Explicit(w_dim, h_dim) => match (w_dim, h_dim) {
                (MaskDimension::Auto, MaskDimension::Auto) => {
                    let (w, h) = intrinsic_dims.unwrap_or((bw, bh));
                    (w, h, true, true)
                }
                (MaskDimension::Length(lw), MaskDimension::Length(lh)) => {
                    (lw.resolve_wide(bw), lh.resolve_wide(bh), false, false)
                }
                (MaskDimension::Length(lw), MaskDimension::Auto) => {
                    let w = lw.resolve_wide(bw);
                    let h = intrinsic_dims.map_or(bh, |(iw, ih)| w * (ih / iw));
                    (w, h, false, true)
                }
                (MaskDimension::Auto, MaskDimension::Length(lh)) => {
                    let h = lh.resolve_wide(bh);
                    let w = intrinsic_dims.map_or(bw, |(iw, ih)| h * (iw / ih));
                    (w, h, true, false)
                }
            },
        };

        if !(tw.is_finite() && th.is_finite() && tw > 0.0 && th > 0.0) {
            return None;
        }

        // Step 2: `mask-repeat: round` integer fitting & coupled-axis aspect
        // ratio preservation (CSS Backgrounds 3 §3.9).
        let round_dim = |box_len: f64, tile_len: f64| -> f64 {
            let n = (box_len / tile_len).round().max(1.0);
            box_len / n
        };
        let round_x = self.repeat.x == MaskRepeatAxis::Round;
        let round_y = self.repeat.y == MaskRepeatAxis::Round;
        if round_x && round_y {
            tw = round_dim(bw, tw);
            th = round_dim(bh, th);
        } else if round_x {
            let new_tw = round_dim(bw, tw);
            if y_auto && let Some((iw, ih)) = intrinsic_dims {
                th = new_tw * (ih / iw);
            }
            tw = new_tw;
        } else if round_y {
            let new_th = round_dim(bh, th);
            if x_auto && let Some((iw, ih)) = intrinsic_dims {
                tw = new_th * (iw / ih);
            }
            th = new_th;
        }

        if !(tw.is_finite() && th.is_finite() && tw > 0.0 && th > 0.0) {
            return None;
        }

        // Step 3: position and repeat per axis (CSS Backgrounds 3 §3.4 & §3.6).
        let pos_x = self.position.x.resolve_wide(bw - tw);
        let pos_y = self.position.y.resolve_wide(bh - th);
        if !(pos_x.is_finite() && pos_y.is_finite()) {
            return None;
        }

        Some(ResolvedMaskTile {
            x: resolve_axis(self.repeat.x, bw, tw, pos_x),
            y: resolve_axis(self.repeat.y, bh, th, pos_y),
        })
    }
}

impl crate::Compose for MaskLayer {}

impl Interpolate for MaskLayer {
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        Self {
            source: self.source.interpolate_source(&to.source, t, cx),
            mode: if t < 0.5 { self.mode } else { to.mode },
            position: self.position.interpolate(&to.position, t, cx),
            size: self.size.interpolate_size(&to.size, t, cx),
            repeat: if t < 0.5 { self.repeat } else { to.repeat },
            composite: if t < 0.5 {
                self.composite
            } else {
                to.composite
            },
            clip: if t < 0.5 { self.clip } else { to.clip },
        }
    }
}

/// Resolved placement and tiling along one axis.
#[derive(Debug, Clone, Copy, PartialEq)]
struct AxisTiling {
    tile: f64,
    origin: f64,
    step: Option<f64>,
}

impl AxisTiling {
    fn map(self, coord: f64) -> Option<f64> {
        let local = coord - self.origin;
        match self.step {
            None => {
                if local >= 0.0 && local < self.tile {
                    Some((local / self.tile).clamp(0.0, 1.0))
                } else {
                    None
                }
            }
            Some(step) => {
                let rem = local.rem_euclid(step);
                let rem = if rem >= step { 0.0 } else { rem };
                if rem < self.tile {
                    Some((rem / self.tile).clamp(0.0, 1.0))
                } else {
                    None
                }
            }
        }
    }
}

fn resolve_axis(axis: MaskRepeatAxis, box_len: f64, tile: f64, pos: f64) -> AxisTiling {
    match axis {
        MaskRepeatAxis::Repeat | MaskRepeatAxis::Round => AxisTiling {
            tile,
            origin: pos,
            step: Some(tile),
        },
        MaskRepeatAxis::NoRepeat => AxisTiling {
            tile,
            origin: pos,
            step: None,
        },
        MaskRepeatAxis::Space => {
            let n = (box_len / tile).floor();
            if n >= 2.0 {
                let gap = ((box_len - n * tile) / (n - 1.0)).max(0.0);
                AxisTiling {
                    tile,
                    origin: 0.0,
                    step: Some(tile + gap),
                }
            } else {
                AxisTiling {
                    tile,
                    origin: pos,
                    step: None,
                }
            }
        }
    }
}

/// Resolved mask tile geometry for one [`MaskLayer`], produced by
/// [`MaskLayer::resolve_tile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedMaskTile {
    x: AxisTiling,
    y: AxisTiling,
}

impl ResolvedMaskTile {
    /// The resolved `[width, height]` of a single tile in logical pixels.
    #[must_use]
    pub const fn tile_size(&self) -> [f64; 2] {
        [self.x.tile, self.y.tile]
    }

    /// The anchor origin `[x, y]` of the primary tile in logical box-local
    /// pixels.
    #[must_use]
    pub const fn origin(&self) -> [f64; 2] {
        [self.x.origin, self.y.origin]
    }

    /// The repeat period `[step_x, step_y]` along each axis (`None` for
    /// unrepeated axes).
    #[must_use]
    pub const fn step(&self) -> [Option<f64>; 2] {
        [self.x.step, self.y.step]
    }

    /// Maps a box-local logical point `[x, y]` into normalised tile UV
    /// coordinates `[u, v] ∈ [0, 1]²`, or returns `None` if the point lies
    /// outside a `no-repeat` tile or inside a `space` gap.
    #[must_use]
    pub fn map_point(&self, point: [f64; 2]) -> Option<[f64; 2]> {
        if !point[0].is_finite() || !point[1].is_finite() {
            return None;
        }
        Some([self.x.map(point[0])?, self.y.map(point[1])?])
    }
}

/// A CSS `mask` layer list: `none` (empty) or a front-to-back sequence of
/// [`MaskLayer`]s. Cheap to clone.
///
/// Implements [`Interpolate`], [`Target`] (with [`ColorAnimation`] options),
/// and [`Playable`](crate::Playable).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MaskList(Arc<[MaskLayer]>);

impl MaskList {
    /// `none`: no mask layers.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Creates a mask list from an iterator of layers ordered front-to-back.
    #[must_use]
    pub fn new(layers: impl IntoIterator<Item = MaskLayer>) -> Self {
        Self(layers.into_iter().collect())
    }

    /// Appends `layer` to the back of the list (beneath existing layers,
    /// following CSS order).
    #[must_use]
    pub fn push(self, layer: MaskLayer) -> Self {
        Self(
            self.0
                .iter()
                .cloned()
                .chain(std::iter::once(layer))
                .collect(),
        )
    }

    /// The layers, ordered front-to-back.
    #[must_use]
    pub fn layers(&self) -> &[MaskLayer] {
        &self.0
    }

    /// How many layers are in the list.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the list contains zero layers.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether this mask list disables masking: `true` if empty or if it
    /// contains a single layer whose source is [`MaskSource::None`].
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.0.is_empty()
            || matches!(&*self.0, [layer] if matches!(layer.source(), MaskSource::None))
    }

    /// Whether two mask lists contain bitwise-equal layers in the same order
    /// ([`MaskLayer::exact_eq`]).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.len() == other.0.len()
                && self
                    .0
                    .iter()
                    .zip(other.0.iter())
                    .all(|(a, b)| a.exact_eq(b)))
    }

    /// Feeds the list to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for layer in self.0.iter() {
            layer.hash_exact(state);
        }
    }
}

impl From<MaskLayer> for MaskList {
    fn from(layer: MaskLayer) -> Self {
        Self::new([layer])
    }
}

impl From<Vec<MaskLayer>> for MaskList {
    fn from(layers: Vec<MaskLayer>) -> Self {
        Self(layers.into())
    }
}

impl<const N: usize> From<[MaskLayer; N]> for MaskList {
    fn from(layers: [MaskLayer; N]) -> Self {
        Self::new(layers)
    }
}

impl FromIterator<MaskLayer> for MaskList {
    fn from_iter<I: IntoIterator<Item = MaskLayer>>(iter: I) -> Self {
        Self::new(iter)
    }
}

impl From<MaskList> for Anim<MaskList> {
    /// A mask list that never moves.
    fn from(list: MaskList) -> Self {
        Self::constant(list)
    }
}

impl From<MaskLayer> for Anim<MaskList> {
    /// A single mask layer that never moves.
    fn from(layer: MaskLayer) -> Self {
        Self::constant(MaskList::from(layer))
    }
}

impl crate::Compose for MaskList {}

impl Interpolate for MaskList {
    /// Interpolates layer-by-layer when both lists have the same length
    /// (blending positions, explicit size lengths, and gradient sources into
    /// [`MaskSource::Gradient`] / [`MaskSource::GradientMix`], switching
    /// mismatched images or keywords discretely at `t = 0.5`). Lists of
    /// differing lengths switch discretely at `t = 0.5`.
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }
        if self.0.len() != to.0.len() {
            return if t < 0.5 { self.clone() } else { to.clone() };
        }
        let layers: Arc<[MaskLayer]> = self
            .0
            .iter()
            .zip(to.0.iter())
            .map(|(a, b)| a.interpolate(b, t, cx))
            .collect();
        Self(layers)
    }
}

impl Target for MaskList {
    type Output = Self;
    type Options = ColorAnimation;

    fn animate(
        self,
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        options: ColorAnimation,
    ) -> Anim<Self> {
        motion.transition_with(
            key,
            curve,
            self,
            InterpolateContext::DEFAULT.with_colors(options),
        )
    }
}

/// Computes the CSS Masking 1 §7.4 luminance mask value of a straight
/// (unpremultiplied) gamma-encoded sRGB colour `[r, g, b, a]` using Rec. 709
/// weights `(0.2126, 0.7152, 0.0722)`, multiplied by alpha.
#[must_use]
pub fn luminance_from_srgb_straight(rgba: [f32; 4]) -> f32 {
    let [r, g, b, a] = rgba.map(sanitise_unit);
    let lum =
        (LUMA_R * f64::from(r) + LUMA_G * f64::from(g) + LUMA_B * f64::from(b)).clamp(0.0, 1.0);
    (lum * f64::from(a)).clamp(0.0, 1.0) as f32
}

/// Computes the CSS Masking 1 §7.4 luminance mask value of a premultiplied
/// gamma-encoded sRGB colour `[r_p, g_p, b_p, a]` using Rec. 709 weights
/// `(0.2126, 0.7152, 0.0722)`, without unpremultiplying (preserving edge
/// accuracy near `a = 0`).
#[must_use]
pub fn luminance_from_srgb_premul(rgba: [f32; 4]) -> f32 {
    let a = sanitise_unit(rgba[3]);
    let r = sanitise_unit(rgba[0]).min(a);
    let g = sanitise_unit(rgba[1]).min(a);
    let b = sanitise_unit(rgba[2]).min(a);
    (LUMA_R * f64::from(r) + LUMA_G * f64::from(g) + LUMA_B * f64::from(b)).clamp(0.0, f64::from(a))
        as f32
}

/// Extracts the scalar mask coverage (`0.0..=1.0`) of a premultiplied sRGB
/// pixel under `mode` ([`MaskMode::MatchSource`] resolves to alpha).
#[must_use]
pub fn mask_value_srgb_premul(rgba: [f32; 4], mode: MaskMode) -> f32 {
    match mode {
        MaskMode::MatchSource | MaskMode::Alpha => sanitise_unit(rgba[3]),
        MaskMode::Luminance => luminance_from_srgb_premul(rgba),
    }
}

/// Extracts the scalar mask coverage (`0.0..=1.0`) of a straight sRGB pixel
/// under `mode` ([`MaskMode::MatchSource`] resolves to alpha).
#[must_use]
pub fn mask_value_srgb_straight(rgba: [f32; 4], mode: MaskMode) -> f32 {
    match mode {
        MaskMode::MatchSource | MaskMode::Alpha => sanitise_unit(rgba[3]),
        MaskMode::Luminance => luminance_from_srgb_straight(rgba),
    }
}

/// Combines a source mask value `src` over an accumulated destination mask
/// value `dst` using `op` (CSS Masking 1 §7.10).
#[must_use]
pub fn combine_mask(op: MaskComposite, src: f32, dst: f32) -> f32 {
    let s = f64::from(sanitise_unit(src));
    let d = f64::from(sanitise_unit(dst));
    let out = match op {
        MaskComposite::Add => s + d * (1.0 - s),
        MaskComposite::Subtract => s * (1.0 - d),
        MaskComposite::Intersect => s * d,
        MaskComposite::Exclude => s * (1.0 - d) + d * (1.0 - s),
    };
    out.clamp(0.0, 1.0) as f32
}

/// Folds a CSS front-to-back mask layer stack bottom-to-top, ignoring the
/// bottommost layer's [`MaskComposite`] operator (CSS Masking 1 §7.10).
///
/// Returns `1.0` (unmasked) when `layers` is empty.
#[must_use]
pub fn composite_mask_stack(layers: &[(MaskComposite, f32)]) -> f32 {
    let Some((_, bottom)) = layers.last() else {
        return 1.0;
    };
    let mut acc = sanitise_unit(*bottom);
    for &(op, src) in layers[..layers.len() - 1].iter().rev() {
        acc = combine_mask(op, src, acc);
    }
    acc
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hasher;
    use std::time::Duration;

    use iced_core::{Color, Size};

    use super::*;
    use crate::color::{Interpolation, RectangularSpace};
    use crate::gradient::Side;
    use crate::testing::FrameClock;
    use crate::{Curve, Motion, TimingFunction, key};

    fn hash_exact(list: &MaskList) -> u64 {
        let mut h = DefaultHasher::new();
        list.hash_exact(&mut h);
        h.finish()
    }

    #[test]
    fn layer_defaults_and_is_none() {
        let layer = MaskLayer::none();
        assert_eq!(layer.position(), &Position::zero());
        assert_eq!(layer.mode(), MaskMode::MatchSource);
        assert_eq!(layer.size(), &MaskSize::Auto);
        assert_eq!(layer.repeat(), MaskRepeat::REPEAT);
        assert_eq!(layer.composite(), MaskComposite::Add);
        assert_eq!(layer.clip(), MaskClip::BorderBox);

        assert!(MaskList::none().is_none());
        assert!(MaskList::from(MaskLayer::none()).is_none());
        // Multi-layer list starting with `none` is NOT `is_none()`
        let multi = MaskList::new([MaskLayer::none(), MaskLayer::none()]);
        assert!(!multi.is_none());
    }

    #[test]
    fn sizing_modes_auto_contain_cover_explicit() {
        let box_size = Size::new(200.0, 100.0);
        let img = Size::new(40.0, 40.0);
        let dummy = MaskLayer::gradient(
            Gradient::linear(Side::Right)
                .stop(Color::WHITE)
                .stop(Color::TRANSPARENT),
        );

        // Auto with intrinsic size -> intrinsic
        let t = dummy.resolve_tile(box_size, Some(img)).unwrap();
        assert_eq!(t.tile_size(), [40.0, 40.0]);
        // Auto without intrinsic size (gradient) -> box_size
        let t = dummy.resolve_tile(box_size, None).unwrap();
        assert_eq!(t.tile_size(), [200.0, 100.0]);

        // Contain: 40x40 in 200x100 -> 100x100
        let contain = dummy.clone().with_size(MaskSize::Contain);
        assert_eq!(
            contain
                .resolve_tile(box_size, Some(img))
                .unwrap()
                .tile_size(),
            [100.0, 100.0]
        );
        // Cover: 40x40 in 200x100 -> 200x200
        let cover = dummy.clone().with_size(MaskSize::Cover);
        assert_eq!(
            cover.resolve_tile(box_size, Some(img)).unwrap().tile_size(),
            [200.0, 200.0]
        );
        // Explicit width + auto height preserves aspect ratio (40x20 -> width 80 => height 40)
        let w_only = dummy.clone().with_size(MaskSize::width(80.0));
        assert_eq!(
            w_only
                .resolve_tile(box_size, Some(Size::new(40.0, 20.0)))
                .unwrap()
                .tile_size(),
            [80.0, 40.0]
        );
        // Explicit percentage width & height
        let pct = dummy.clone().with_size(MaskSize::explicit(
            LengthPercentage::fraction(0.25),
            LengthPercentage::fraction(0.5),
        ));
        assert_eq!(
            pct.resolve_tile(box_size, Some(img)).unwrap().tile_size(),
            [50.0, 50.0]
        );
    }

    #[test]
    fn repeat_no_repeat_space_round_and_position() {
        let box_size = Size::new(100.0, 100.0);
        let grad = Gradient::linear(Side::Right)
            .stop(Color::WHITE)
            .stop(Color::TRANSPARENT);

        // NoRepeat positioned at 50% 50% with 40x20 tile -> origin (30, 40)
        let nr = MaskLayer::gradient(grad.clone())
            .with_size(MaskSize::explicit(40.0, 20.0))
            .with_position(Position::center())
            .with_repeat(MaskRepeat::NO_REPEAT);
        let tile = nr.resolve_tile(box_size, None).unwrap();
        assert_eq!(tile.origin(), [30.0, 40.0]);
        assert_eq!(tile.map_point([29.9, 50.0]), None);
        assert_eq!(tile.map_point([50.0, 50.0]), Some([0.5, 0.5]));
        assert_eq!(tile.map_point([70.0, 50.0]), None);

        // Repeat wraps across boundaries
        let rep = MaskLayer::gradient(grad.clone())
            .with_size(MaskSize::explicit(40.0, 40.0))
            .with_repeat(MaskRepeat::REPEAT);
        let tile = rep.resolve_tile(box_size, None).unwrap();
        let uv = tile.map_point([50.0, 90.0]).unwrap();
        assert!((uv[0] - 0.25).abs() < 1e-12);
        assert!((uv[1] - 0.25).abs() < 1e-12);

        // Space: 30px tile in 100px -> n = 3, gap = (100 - 90) / 2 = 5, step = 35
        // Tiles at [0, 30), [35, 65), [70, 100); gaps at [30, 35) and [65, 70)
        let spaced = MaskLayer::gradient(grad.clone())
            .with_size(MaskSize::explicit(30.0, 30.0))
            .with_repeat(MaskRepeat::SPACE);
        let tile = spaced.resolve_tile(box_size, None).unwrap();
        assert_eq!(tile.origin(), [0.0, 0.0]);
        assert_eq!(tile.step(), [Some(35.0), Some(35.0)]);
        assert_eq!(tile.map_point([15.0, 15.0]), Some([0.5, 0.5]));
        assert_eq!(tile.map_point([32.0, 15.0]), None); // inside gap
        let uv2 = tile.map_point([50.0, 85.0]).unwrap();
        assert!((uv2[0] - 0.5).abs() < 1e-12);
        assert!((uv2[1] - 0.5).abs() < 1e-12);

        // Space with n < 2 (tile = 60px in 100px): falls back to positioned single tile
        let spaced_single = MaskLayer::gradient(grad.clone())
            .with_size(MaskSize::explicit(60.0, 60.0))
            .with_position(Position::center())
            .with_repeat(MaskRepeat::SPACE);
        let tile = spaced_single.resolve_tile(box_size, None).unwrap();
        assert_eq!(tile.origin(), [20.0, 20.0]);
        assert_eq!(tile.step(), [None, None]);
        assert_eq!(tile.map_point([10.0, 50.0]), None);
        assert_eq!(tile.map_point([50.0, 50.0]), Some([0.5, 0.5]));

        // Round on X only with Auto Y and 2:1 intrinsic size (40x20 in 100x100):
        // round(100 / 40) = round(2.5) = 3 => tw = 100/3, th = (100/3) * (20/40) = 50/3
        let round_x = MaskLayer::gradient(grad)
            .with_size(MaskSize::Auto)
            .with_repeat(MaskRepeat::new(
                MaskRepeatAxis::Round,
                MaskRepeatAxis::Repeat,
            ));
        let tile = round_x
            .resolve_tile(box_size, Some(Size::new(40.0, 20.0)))
            .unwrap();
        assert!((tile.tile_size()[0] - 100.0 / 3.0).abs() < 1e-12);
        assert!((tile.tile_size()[1] - 50.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn encoded_srgb_luminance_and_mask_compositing() {
        // #808080 opaque -> ~128/255 ≈ 0.50196
        let g = 128.0_f32 / 255.0;
        let lum_grey = luminance_from_srgb_straight([g, g, g, 1.0]);
        assert!((lum_grey - g).abs() < 1e-5, "{lum_grey}");
        // #0000ff opaque -> 0.0722
        let lum_blue = luminance_from_srgb_straight([0.0, 0.0, 1.0, 1.0]);
        assert!((lum_blue - 0.0722).abs() < 1e-5, "{lum_blue}");
        // Premultiplied matches straight with zero edge loss
        let a = 0.25_f32;
        let straight = luminance_from_srgb_straight([0.8, 0.4, 0.2, a]);
        let premul = luminance_from_srgb_premul([0.8 * a, 0.4 * a, 0.2 * a, a]);
        assert!((straight - premul).abs() < 1e-6);

        // MaskMode selection
        assert_eq!(
            mask_value_srgb_straight([0.0, 0.0, 1.0, 0.6], MaskMode::MatchSource),
            0.6
        );
        assert_eq!(
            mask_value_srgb_straight([0.0, 0.0, 1.0, 0.6], MaskMode::Alpha),
            0.6
        );
        assert!(
            (mask_value_srgb_straight([0.0, 0.0, 1.0, 0.6], MaskMode::Luminance) - 0.0722 * 0.6)
                .abs()
                < 1e-5
        );

        // All 4 MaskComposite ops
        assert!((combine_mask(MaskComposite::Add, 0.5, 0.4) - 0.7).abs() < 1e-6);
        assert!((combine_mask(MaskComposite::Subtract, 0.5, 0.4) - 0.3).abs() < 1e-6);
        assert!((combine_mask(MaskComposite::Intersect, 0.5, 0.4) - 0.2).abs() < 1e-6);
        assert!((combine_mask(MaskComposite::Exclude, 0.5, 0.4) - 0.5).abs() < 1e-6);

        // Bottom-to-top folding ignores bottommost op
        assert_eq!(composite_mask_stack(&[]), 1.0);
        assert_eq!(composite_mask_stack(&[(MaskComposite::Subtract, 0.4)]), 0.4);
        // Top=0.5 (Subtract) over Bottom=0.4 (Intersect ignored) -> 0.5 * (1 - 0.4) = 0.3
        let stacked = composite_mask_stack(&[
            (MaskComposite::Subtract, 0.5),
            (MaskComposite::Intersect, 0.4),
        ]);
        assert!((stacked - 0.3).abs() < 1e-6);
    }

    #[test]
    fn mask_list_interpolation_and_motion_with_color_animation() {
        let cx = InterpolateContext::DEFAULT;
        let linear = Gradient::linear(Side::Right)
            .stop(Color::WHITE)
            .stop(Color::TRANSPARENT);
        let radial = Gradient::radial(crate::gradient::RadialShape::default())
            .stop(Color::WHITE)
            .stop(Color::TRANSPARENT);

        let a = MaskList::from(
            MaskLayer::gradient(linear.clone())
                .with_position(Position::zero())
                .with_size(MaskSize::explicit(20.0, 40.0)),
        );
        let b = MaskList::from(
            MaskLayer::gradient(radial.clone())
                .with_position(Position::center())
                .with_size(MaskSize::explicit(60.0, 80.0)),
        );

        // Incompatible gradients cross-fade into MaskSource::GradientMix
        let mid = a.interpolate(&b, 0.5, &cx);
        let layer = &mid.layers()[0];
        assert!(matches!(layer.source(), MaskSource::GradientMix(_)));
        assert_eq!(
            layer.position().resolve(Size::new(200.0, 100.0)),
            iced_core::Point::new(50.0, 25.0)
        );
        assert_eq!(layer.size(), &MaskSize::explicit(40.0, 60.0));

        // Endpoints preserved bit-for-bit
        assert!(a.interpolate(&b, 0.0, &cx).exact_eq(&a));
        assert!(a.interpolate(&b, 1.0, &cx).exact_eq(&b));
        assert_eq!(hash_exact(&a), hash_exact(&a.clone()));
        assert!(!a.exact_eq(&b));

        // Motion::to_with with ColorAnimation
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
        let opts = ColorAnimation::In(Interpolation::Rectangular(RectangularSpace::Srgb));
        let _ = m.to_with(k, &curve, a.clone(), opts);
        let handle = m.to_with(k, &curve, b.clone(), opts);
        let _ = clock.run(6);
        assert!(matches!(
            handle.get().layers()[0].source(),
            MaskSource::GradientMix(_)
        ));
        let _ = clock.run_until_settled();
        assert_eq!(handle.get(), b);

        // Compatible linear gradients interpolate into a single Gradient
        let linear_b = Gradient::linear(Side::Bottom)
            .stop(Color::BLACK)
            .stop(Color::TRANSPARENT);
        let la = MaskList::from(MaskLayer::gradient(linear));
        let lb = MaskList::from(MaskLayer::gradient(linear_b));
        let lmid = la.interpolate(&lb, 0.5, &cx);
        assert!(matches!(lmid.layers()[0].source(), MaskSource::Gradient(_)));

        // Image handle exact_eq, hash_exact, and discrete interpolation
        let img_a = MaskList::from(MaskLayer::image(image::Handle::from_rgba(
            1,
            1,
            vec![255, 255, 255, 255],
        )));
        let img_b = MaskList::from(MaskLayer::image(image::Handle::from_rgba(
            1,
            1,
            vec![0, 0, 0, 0],
        )));
        assert!(img_a.exact_eq(&img_a.clone()));
        assert_eq!(hash_exact(&img_a), hash_exact(&img_a.clone()));
        assert!(!img_a.exact_eq(&img_b));
        assert_eq!(img_a.interpolate(&img_b, 0.49, &cx), img_a);
        assert_eq!(img_a.interpolate(&img_b, 0.5, &cx), img_b);

        // Differing list lengths switch discretely
        assert_eq!(
            MaskList::none().interpolate(&la, 0.49, &cx),
            MaskList::none()
        );
        assert_eq!(MaskList::none().interpolate(&la, 0.5, &cx), la);

        // Playable integration
        let k2 = key!();
        let played = m.play(k2, &curve, la, lb.clone());
        let _ = clock.run_until_settled();
        assert_eq!(played.get(), lb);
    }

    #[test]
    fn round_y_coupled_and_degenerate_tile_resolution() {
        let box_size = Size::new(100.0, 100.0);
        let grad = Gradient::linear(Side::Right)
            .stop(Color::WHITE)
            .stop(Color::TRANSPARENT);

        // Round on Y only with Auto X and 1:2 intrinsic size (20x40 in 100x100):
        // round(100 / 40) = 3 => th = 100/3, tw = (100/3) * (20/40) = 50/3
        let round_y = MaskLayer::gradient(grad.clone())
            .with_size(MaskSize::Auto)
            .with_repeat(MaskRepeat::new(
                MaskRepeatAxis::Repeat,
                MaskRepeatAxis::Round,
            ));
        let tile = round_y
            .resolve_tile(box_size, Some(Size::new(20.0, 40.0)))
            .unwrap();
        assert!((tile.tile_size()[1] - 100.0 / 3.0).abs() < 1e-12);
        assert!((tile.tile_size()[0] - 50.0 / 3.0).abs() < 1e-12);

        // Round on both axes
        let round_both = MaskLayer::gradient(grad.clone())
            .with_size(MaskSize::height(40.0))
            .with_repeat(MaskRepeat::ROUND);
        let tile = round_both
            .resolve_tile(box_size, Some(Size::new(20.0, 40.0)))
            .unwrap();
        // Initial: th = 40, tw = 20 -> round(100/20)=5 => tw=20, round(100/40)=3 => th=100/3
        assert!((tile.tile_size()[0] - 20.0).abs() < 1e-12);
        assert!((tile.tile_size()[1] - 100.0 / 3.0).abs() < 1e-12);

        // Degenerate cases return None
        assert!(MaskLayer::none().resolve_tile(box_size, None).is_none());
        assert!(
            MaskLayer::gradient(grad.clone())
                .resolve_tile(Size::ZERO, None)
                .is_none()
        );
        assert!(
            MaskLayer::gradient(grad)
                .resolve_tile(box_size, Some(Size::ZERO))
                .is_none()
        );
    }
}
