//! Analytic decorative stroke rendering ([`iced_animate::decoration`]) on both
//! backends.
//!
//! Both backends evaluate the same device-space analytic SDF
//! ([`iced_animate::__internal::decoration`]) with `f64` endpoint projection
//! and phase folding relative to a local reference pixel so scrolled strokes
//! remain drift-free:
//!
//! - `wgpu` runs `shader/decoration.wgsl` directly inside iced's active render
//!   pass with hardware `PREMULTIPLIED_ALPHA_BLENDING` and a single uniform
//!   buffer (zero storage buffers, zero textures — compatible with WebGL2 /
//!   GLES 3.0 downlevel limits). Overflow dash arrays exceeding 16 segments
//!   fall back cleanly to cached CPU-rasterised strip textures.
//! - `tiny-skia` evaluates the same Rust arithmetic into retained strip images
//!   cached on [`DecorationCache`] and drawn 1:1 with nearest sampling.

use std::cell::RefCell;
use std::rc::Rc;

#[cfg(feature = "wgpu")]
use iced_animate::__internal::decoration::MAX_GPU_DASH_SEGMENTS;
use iced_animate::__internal::decoration::{
    DeviceStroke, coverage, device_bounds_f64, prepare_device_stroke,
};
use iced_animate::__internal::dither;
use iced_animate::decoration::DecorationLine;
#[cfg(feature = "wgpu")]
use iced_animate::decoration::DecorationStyle;
use iced_animate::gradient::Encoding;
use iced_animate::{Anim, Tier};
use iced_core::widget::{Tree, Widget, tree};
use iced_core::{Element, Event, Length, Point, Rectangle, Shell, Size, layout, mouse, renderer};

use crate::gradient::{CELL, intersect};

#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
#[cfg(feature = "tiny-skia")]
pub(crate) mod software;

fn drawable_bounds(rect: Rectangle) -> bool {
    [rect.x, rect.y, rect.width, rect.height]
        .iter()
        .all(|value| value.is_finite())
        && rect.width > 0.0
        && rect.height > 0.0
}

fn sanitise_opacity(opacity: f32) -> f32 {
    if opacity.is_finite() {
        opacity.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Maps a logical visibility clip [`Rectangle`] into device pixels in `f64`,
/// preserving unbounded infinite extents (such as [`Rectangle::INFINITE`])
/// without `(-∞) + (+∞) = NaN` arithmetic and rejecting `NaN` or non-positive
/// spans as `None`.
pub(crate) fn map_visible_rect_f64(
    rect: Rectangle,
    scale: f64,
    offset: [f64; 2],
) -> Option<[f64; 4]> {
    if rect.x.is_nan()
        || rect.y.is_nan()
        || !(rect.width > 0.0 && rect.height > 0.0)
        || !scale.is_finite()
        || scale <= 0.0
        || !offset[0].is_finite()
        || !offset[1].is_finite()
    {
        return None;
    }
    let map_axis = |origin: f32, span: f32, off: f64| -> (f64, f64) {
        let lo = if origin.is_infinite() && origin.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            f64::from(origin) * scale + off
        };
        let hi = if span.is_infinite() && span.is_sign_positive() {
            f64::INFINITY
        } else if origin.is_infinite() && origin.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            (f64::from(origin) + f64::from(span)) * scale + off
        };
        (lo, hi)
    };
    let (x0, x1) = map_axis(rect.x, rect.width, offset[0]);
    let (y0, y1) = map_axis(rect.y, rect.height, offset[1]);
    Some([x0, y0, x1, y1])
}

/// Converts a device-pixel `f64` rectangle into outward whole-pixel bounds.
pub(crate) fn f64_rect_to_pixels(r: [f64; 4]) -> [i32; 4] {
    let clamp_i32 = |v: f64| v.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    [
        clamp_i32(r[0].floor()),
        clamp_i32(r[1].floor()),
        clamp_i32(r[2].ceil()),
        clamp_i32(r[3].ceil()),
    ]
}

/// Converts a logical visibility clip [`Rectangle`] into outward whole-pixel
/// device bounds, returning `None` for empty, non-positive-span, or `NaN`
/// clips.
pub(crate) fn visible_rect_to_pixels(
    rect: Rectangle,
    scale: f64,
    offset: [f64; 2],
) -> Option<[i32; 4]> {
    let mapped = map_visible_rect_f64(rect, scale, offset)?;
    let pixels = f64_rect_to_pixels(mapped);
    (pixels[2] > pixels[0] && pixels[3] > pixels[1]).then_some(pixels)
}

/// One decorative stroke draw call ready for a [`DecorationRenderer`]: a
/// [`DecorationLine`] placed along `(start -> end)` in logical coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct DecorationPaint {
    line: DecorationLine,
    start: Point,
    end: Point,
    opacity: f32,
    visible: Option<Rectangle>,
}

impl DecorationPaint {
    /// Creates a decoration paint for `line` from `start` to `end` at full
    /// opacity with no extra visibility clip.
    #[must_use]
    pub fn new(line: DecorationLine, start: Point, end: Point) -> Self {
        Self {
            line,
            start,
            end,
            opacity: 1.0,
            visible: None,
        }
    }

    /// Creates a horizontal decoration paint starting at `origin` and extending
    /// to `(origin.x + width, origin.y)`.
    #[must_use]
    pub fn horizontal(line: DecorationLine, origin: Point, width: f32) -> Self {
        Self::new(line, origin, Point::new(origin.x + width, origin.y))
    }

    /// Creates a vertical decoration paint starting at `origin` and extending
    /// to `(origin.x, origin.y + height)`.
    #[must_use]
    pub fn vertical(line: DecorationLine, origin: Point, height: f32) -> Self {
        Self::new(line, origin, Point::new(origin.x, origin.y + height))
    }

    /// Returns the same paint at `opacity` (clamped to `0.0..=1.0`; non-finite
    /// values become `0.0`).
    #[must_use]
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = sanitise_opacity(opacity);
        self
    }

    /// Returns the same paint restricted to pixels intersecting `visible` (a
    /// culling hint in logical coordinates; stroke geometry and caps are
    /// unaffected).
    #[must_use]
    pub fn with_visible(mut self, visible: Rectangle) -> Self {
        self.visible = Some(visible);
        self
    }

    /// The styled decoration line.
    #[must_use]
    pub fn line(&self) -> &DecorationLine {
        &self.line
    }

    /// The start endpoint in logical coordinates.
    #[must_use]
    pub fn start(&self) -> Point {
        self.start
    }

    /// The end endpoint in logical coordinates.
    #[must_use]
    pub fn end(&self) -> Point {
        self.end
    }

    /// The paint opacity in `0.0..=1.0`.
    #[must_use]
    pub fn opacity(&self) -> f32 {
        self.opacity
    }

    /// The optional logical visibility clip.
    #[must_use]
    pub fn visible(&self) -> Option<Rectangle> {
        self.visible
    }

    /// Conservative axis-aligned ink bounding rectangle in logical coordinates.
    #[must_use]
    pub fn bounds(&self) -> Rectangle {
        self.line.ink_bounds(self.start, self.end)
    }

    /// Rasterises the decoration over `bounds` at `scale` into premultiplied
    /// sRGB RGBA8 bytes in row-major order.
    ///
    /// Logical `(bounds.x, bounds.y)` maps to device pixel `(0, 0)`, and the
    /// output image size is `(ceil(bounds.width * scale), ceil(bounds.height * scale))`.
    /// Any configured [`visible`](Self::visible) rectangle restricts which
    /// pixels inside `bounds` are shaded while preserving the output dimensions.
    ///
    /// Returns `None` when the line is invisible, `bounds` or `scale` is
    /// invalid, or no inked pixel intersects `bounds` (and `visible`, if set).
    #[must_use]
    pub fn rasterize(&self, bounds: Rectangle, scale: f32) -> Option<(Size<u32>, Vec<u8>)> {
        if !self.drawable() || !drawable_bounds(bounds) || !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let scale64 = f64::from(scale);
        let w_f = (f64::from(bounds.width) * scale64).ceil();
        let h_f = (f64::from(bounds.height) * scale64).ceil();
        if !(w_f.is_finite() && h_f.is_finite() && w_f >= 1.0 && h_f >= 1.0) {
            return None;
        }
        let w = u32::try_from(w_f as i64).ok()?;
        let h = u32::try_from(h_f as i64).ok()?;
        let byte_len =
            usize::try_from(u64::from(w).checked_mul(u64::from(h))?.checked_mul(4)?).ok()?;

        let offset = [
            -f64::from(bounds.x) * scale64,
            -f64::from(bounds.y) * scale64,
        ];
        let device = self.device_f64(scale64, offset)?;
        let target = [0, 0, i32::try_from(w).ok()?, i32::try_from(h).ok()?];
        let mut shade_rect = intersect(device.pixels, target)?;
        if let Some(visible) = self.visible {
            let vis_pixels = visible_rect_to_pixels(visible, scale64, offset)?;
            shade_rect = intersect(shade_rect, vis_pixels)?;
        }

        let shaded = device.shade_rect(
            &self.line,
            shade_rect,
            Encoding::Srgb,
            dither::Storage::AsComputed,
        );
        let mut out = vec![0_u8; byte_len];
        let shade_w = usize::try_from(i64::from(shade_rect[2]) - i64::from(shade_rect[0])).ok()?;
        let shade_h = usize::try_from(i64::from(shade_rect[3]) - i64::from(shade_rect[1])).ok()?;
        let dst_x0 = usize::try_from(shade_rect[0]).ok()?;
        let dst_y0 = usize::try_from(shade_rect[1]).ok()?;
        let stride = w as usize;

        for row in 0..shade_h {
            let src_row = &shaded[row * shade_w..(row + 1) * shade_w];
            let dst_start = ((dst_y0 + row) * stride + dst_x0) * 4;
            let dst_row = &mut out[dst_start..dst_start + shade_w * 4];
            for (dst_px, src_px) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(src_row) {
                *dst_px = *src_px;
            }
        }

        Some((Size::new(w, h), out))
    }

    /// Whether two paints have bitwise-identical fields (suitable for state
    /// diffing).
    pub(crate) fn exact_eq(&self, other: &Self) -> bool {
        let opt_rect_eq = |a: Option<Rectangle>, b: Option<Rectangle>| match (a, b) {
            (Some(x), Some(y)) => {
                x.x.to_bits() == y.x.to_bits()
                    && x.y.to_bits() == y.y.to_bits()
                    && x.width.to_bits() == y.width.to_bits()
                    && x.height.to_bits() == y.height.to_bits()
            }
            (None, None) => true,
            _ => false,
        };
        self.line.exact_eq(&other.line)
            && self.start.x.to_bits() == other.start.x.to_bits()
            && self.start.y.to_bits() == other.start.y.to_bits()
            && self.end.x.to_bits() == other.end.x.to_bits()
            && self.end.y.to_bits() == other.end.y.to_bits()
            && self.opacity.to_bits() == other.opacity.to_bits()
            && opt_rect_eq(self.visible, other.visible)
    }

    /// Whether anything can be painted at all.
    pub(crate) fn drawable(&self) -> bool {
        !self.line.is_invisible()
            && self.opacity.is_finite()
            && self.opacity > 0.0
            && self.start.x.is_finite()
            && self.start.y.is_finite()
            && self.end.x.is_finite()
            && self.end.y.is_finite()
            && self.start != self.end
    }

    /// `true` when the line is dashed with an even-expanded segment array
    /// exceeding [`MAX_GPU_DASH_SEGMENTS`], requiring the CPU strip fallback
    /// on `wgpu`.
    #[cfg(feature = "wgpu")]
    pub(crate) fn has_ext_dash(&self) -> bool {
        if let DecorationStyle::Dashed {
            pattern: Some(pat), ..
        } = self.line.style()
            && !pat.is_solid()
        {
            let len = pat.segments().len();
            let expanded = if len % 2 == 1 { len * 2 } else { len };
            return expanded > MAX_GPU_DASH_SEGMENTS;
        }
        false
    }

    /// Places the paint in device pixels under `d = p * scale + offset` in
    /// `f64`, returning `None` when nothing is drawn.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn device(&self, scale: f32, offset: [f32; 2]) -> Option<Device> {
        self.device_f64(f64::from(scale), offset.map(f64::from))
    }

    /// Places the paint in device pixels under `d = p * scale + offset` in
    /// full `f64` precision (avoiding `f32` offset rounding at far scrolled
    /// coordinates), returning `None` when nothing is drawn.
    pub(crate) fn device_f64(&self, scale: f64, offset: [f64; 2]) -> Option<Device> {
        if !self.drawable() {
            return None;
        }
        let bounds = device_bounds_f64(&self.line, self.start, self.end, scale, offset)?;
        let pixels = f64_rect_to_pixels(bounds);
        if !(pixels[2] > pixels[0] && pixels[3] > pixels[1]) {
            return None;
        }
        Some(Device {
            start: self.start,
            end: self.end,
            scale,
            offset,
            pixels,
            opacity: sanitise_opacity(self.opacity),
        })
    }
}

/// A decoration paint placed in device pixels (`f64` until re-anchored at a
/// cell or viewport reference pixel).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Device {
    pub(crate) start: Point,
    pub(crate) end: Point,
    pub(crate) scale: f64,
    pub(crate) offset: [f64; 2],
    /// Whole device pixels touched: `[left, top, right, bottom)`.
    pub(crate) pixels: [i32; 4],
    pub(crate) opacity: f32,
}

struct CellDraw {
    reference: [f64; 2],
    stroke: Option<DeviceStroke>,
}

impl Device {
    /// Bitwise equality suitable for retained raster cache keys.
    pub(crate) fn exact_eq(&self, other: &Self) -> bool {
        self.start.x.to_bits() == other.start.x.to_bits()
            && self.start.y.to_bits() == other.start.y.to_bits()
            && self.end.x.to_bits() == other.end.x.to_bits()
            && self.end.y.to_bits() == other.end.y.to_bits()
            && self.scale.to_bits() == other.scale.to_bits()
            && self.offset.map(f64::to_bits) == other.offset.map(f64::to_bits)
            && self.pixels == other.pixels
            && self.opacity.to_bits() == other.opacity.to_bits()
    }

    /// Evaluates the stored premultiplied RGBA8 bytes of `line` over device
    /// pixels `rect` (`[left, top, right, bottom)`), row by row.
    ///
    /// Each pixel is measured from the centre of its [`CELL`]-pixel device cell
    /// so split strips produce bit-identical bytes.
    #[allow(
        clippy::cast_possible_wrap,
        reason = "pixel and cell indices are far below i64::MAX"
    )]
    pub(crate) fn shade_rect(
        &self,
        line: &DecorationLine,
        rect: [i32; 4],
        encoding: Encoding,
        storage: dither::Storage,
    ) -> Vec<[u8; 4]> {
        use rayon::prelude::*;

        let width = usize::try_from(i64::from(rect[2]) - i64::from(rect[0])).unwrap_or(0);
        let height = usize::try_from(i64::from(rect[3]) - i64::from(rect[1])).unwrap_or(0);
        let mut out = vec![[0_u8; 4]; width * height];
        if out.is_empty() {
            return out;
        }

        let encode_channel = |v: f32| match encoding {
            Encoding::Linear => crate::effect::srgb_to_linear(v),
            _ => v,
        };
        let c = line.color();
        let rgb = [
            encode_channel(c.r),
            encode_channel(c.g),
            encode_channel(c.b),
        ];
        let color_a = (c.a * self.opacity).clamp(0.0, 1.0);
        if color_a <= 0.0 {
            return out;
        }

        let cell = |v: i64| v.div_euclid(CELL);
        let (cx0, cy0) = (cell(i64::from(rect[0])), cell(i64::from(rect[1])));
        let columns = (cell(i64::from(rect[2]) - 1) - cx0 + 1) as usize;
        let rows = (cell(i64::from(rect[3]) - 1) - cy0 + 1) as usize;
        let centre = |c: i64| (c * CELL + CELL / 2) as f64;

        let draws: Vec<CellDraw> = (0..columns * rows)
            .map(|k| {
                let reference = [
                    centre(cx0 + (k % columns) as i64),
                    centre(cy0 + (k / columns) as i64),
                ];
                let stroke = prepare_device_stroke(
                    line,
                    self.start,
                    self.end,
                    self.scale,
                    self.offset,
                    reference,
                );
                CellDraw { reference, stroke }
            })
            .collect();

        let shade_row = |row: usize, pixels: &mut [[u8; 4]]| {
            let y = i64::from(rect[1]) + row as i64;
            let cy = (cell(y) - cy0) as usize;
            for (i, pixel) in pixels.iter_mut().enumerate() {
                let x = i64::from(rect[0]) + i as i64;
                let draw = &draws[cy * columns + (cell(x) - cx0) as usize];
                let Some(stroke) = &draw.stroke else {
                    continue;
                };
                let p_rel = [
                    (x as f64 + 0.5 - draw.reference[0]) as f32,
                    (y as f64 + 0.5 - draw.reference[1]) as f32,
                ];
                let cov = coverage(stroke, p_rel);
                if cov <= 0.0 {
                    continue;
                }
                let src_a = (color_a * cov).clamp(0.0, 1.0);
                if src_a > 0.0 {
                    *pixel = dither::quantise(
                        [rgb[0] * src_a, rgb[1] * src_a, rgb[2] * src_a, src_a],
                        None,
                        storage,
                    );
                }
            }
        };

        if out.len() < 4096 {
            for (row, pixels) in out.chunks_mut(width).enumerate() {
                shade_row(row, pixels);
            }
        } else {
            out.par_chunks_mut(width)
                .enumerate()
                .for_each(|(row, pixels)| shade_row(row, pixels));
        }
        out
    }
}

/// Per-widget retained raster storage for [`DecorationRenderer`]
/// implementations: the software backend retains its last strip images here
/// (and `wgpu` retains uploaded fallback tiles for overflow dash patterns
/// exceeding 16 segments). Cloning shares the underlying cache slot.
#[derive(Debug, Clone, Default)]
pub struct DecorationCache {
    #[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
    pub(crate) raster: Rc<RefCell<Option<RasterSlot>>>,
    #[cfg(feature = "wgpu")]
    pub(crate) gpu_raster: Rc<RefCell<Option<gpu::ExtDashRaster>>>,
}

impl DecorationCache {
    /// Creates an empty decoration cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Drops any retained raster strips held by this cache.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn clear(&self) {
        *self.raster.borrow_mut() = None;
        #[cfg(feature = "wgpu")]
        {
            *self.gpu_raster.borrow_mut() = None;
        }
    }
}

/// A retained software decoration raster.
#[derive(Debug)]
#[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
pub(crate) struct RasterSlot {
    #[cfg(feature = "tiny-skia")]
    pub(crate) raster: software::Raster,
}

/// Backend operations required by [`DecorationLayer`]. Separate from
/// [`crate::TextureRenderer`], so third-party renderer wrappers delegate only
/// what they support.
pub trait DecorationRenderer: renderer::Renderer {
    /// Draws `paint`, under the renderer's current clip and transformation.
    /// `cache` belongs to the drawing widget (or the display list that
    /// captured it) and may retain a software raster. Backends can draw every
    /// paint with [`DecorationPaint::rasterize`].
    fn draw_decoration(&mut self, paint: &DecorationPaint, cache: &DecorationCache);

    /// While drawing into a layer's texture, the map from the current space
    /// into that layer's layout space (scrolls and transformations between
    /// included): where a decoration tells its layer it painted. `None` (the
    /// default) when unknown; the decoration then invalidates what it is drawn
    /// into whole.
    fn to_layer(&self) -> Option<iced_core::Transformation> {
        None
    }
}

/// A decorative, non-interactive styled line: solid, double, dotted, dashed,
/// or $G^2$ wavy.
///
/// Its line and opacity are read in `draw` and marked [`Tier::Paint`]: an
/// animated decoration requests frames only while it moves, and a change
/// invalidates only its own area of an enclosing [`crate::Layer`]'s texture.
#[derive(Debug, Clone)]
pub struct DecorationLayer {
    line: Anim<DecorationLine>,
    opacity: Anim<f32>,
    width: Option<Length>,
    height: Option<Length>,
    vertical: bool,
    endpoints: Option<(Point, Point)>,
}

/// Creates a decorative stroke layer. No events are captured and no messages
/// are emitted.
///
/// By default the line runs horizontally along the vertical centreline, fills
/// its width, and shrinks its height to fit the stroke's perpendicular extent.
#[must_use]
pub fn decoration(line: impl Into<Anim<DecorationLine>>) -> DecorationLayer {
    DecorationLayer::new(line)
}

impl DecorationLayer {
    /// Creates a horizontal decoration layer for `line`.
    #[must_use]
    pub fn new(line: impl Into<Anim<DecorationLine>>) -> Self {
        let line = line.into();
        line.mark_tier(Tier::Paint);
        Self {
            line,
            opacity: 1.0.into(),
            width: None,
            height: None,
            vertical: false,
            endpoints: None,
        }
    }

    /// Animated opacity. Non-finite or non-positive opacity paints nothing.
    #[must_use]
    pub fn opacity(mut self, opacity: impl Into<Anim<f32>>) -> Self {
        self.opacity = opacity.into();
        self.opacity.mark_tier(Tier::Paint);
        self
    }

    /// Sets the widget width. When unset, defaults to [`Length::Fill`] for
    /// horizontal or explicit-endpoint lines and [`Length::Shrink`] (sized to
    /// the stroke's perpendicular extent) for vertical lines.
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = Some(width.into());
        self
    }

    /// Sets the widget height. When unset, defaults to [`Length::Shrink`]
    /// (sized to the stroke's perpendicular extent) for horizontal lines and
    /// [`Length::Fill`] for vertical or explicit-endpoint lines.
    #[must_use]
    pub fn height(mut self, height: impl Into<Length>) -> Self {
        self.height = Some(height.into());
        self
    }

    /// Orients the stroke vertically along the horizontal centreline (ignored
    /// when explicit [`endpoints`](Self::endpoints) are configured).
    #[must_use]
    pub const fn vertical(mut self) -> Self {
        self.vertical = true;
        self
    }

    /// Draws the stroke between explicit widget-local endpoints `start` and
    /// `end`, overriding the default horizontal/vertical axis.
    #[must_use]
    pub const fn endpoints(mut self, start: Point, end: Point) -> Self {
        self.endpoints = Some((start, end));
        self
    }

    /// `true` while the decoration line or opacity animation is in motion.
    #[must_use]
    pub fn is_animating(&self) -> bool {
        self.line.is_animating() || self.opacity.is_animating()
    }

    fn default_cross_extent(&self) -> f32 {
        (2.0 * self.line.target().perpendicular_extent())
            .ceil()
            .max(1.0)
    }

    fn shrink_intrinsic(&self) -> Option<[u32; 2]> {
        let size = self.resolved_lengths();
        if let Some((start, end)) = self.endpoints {
            if size.width != Length::Shrink && size.height != Length::Shrink {
                return None;
            }
            let b = self.line.target().ink_bounds(start, end);
            let w = if size.width == Length::Shrink {
                (b.x + b.width).max(0.0).ceil().max(1.0)
            } else {
                0.0
            };
            let h = if size.height == Length::Shrink {
                (b.y + b.height).max(0.0).ceil().max(1.0)
            } else {
                0.0
            };
            Some([w.to_bits(), h.to_bits()])
        } else {
            let cross_shrink = if self.vertical {
                size.width == Length::Shrink
            } else {
                size.height == Length::Shrink
            };
            if !cross_shrink {
                return None;
            }
            let cross = self.default_cross_extent().to_bits();
            Some(if self.vertical {
                [cross, 0]
            } else {
                [0, cross]
            })
        }
    }

    fn resolved_lengths(&self) -> Size<Length> {
        let default_w = if self.endpoints.is_none() && self.vertical {
            Length::Shrink
        } else {
            Length::Fill
        };
        let default_h = if self.endpoints.is_none() && !self.vertical {
            Length::Shrink
        } else {
            Length::Fill
        };
        Size::new(
            self.width.unwrap_or(default_w),
            self.height.unwrap_or(default_h),
        )
    }

    fn resolve_endpoints(&self, bounds: Rectangle) -> (Point, Point) {
        if let Some((start, end)) = self.endpoints {
            return (
                Point::new(bounds.x + start.x, bounds.y + start.y),
                Point::new(bounds.x + end.x, bounds.y + end.y),
            );
        }
        if self.vertical {
            let cx = bounds.x + bounds.width * 0.5;
            (
                Point::new(cx, bounds.y),
                Point::new(cx, bounds.y + bounds.height),
            )
        } else {
            let cy = bounds.y + bounds.height * 0.5;
            (
                Point::new(bounds.x, cy),
                Point::new(bounds.x + bounds.width, cy),
            )
        }
    }

    fn build_paint(&self, bounds: Rectangle) -> Option<DecorationPaint> {
        let opacity = sanitise_opacity(self.opacity.get());
        if opacity <= 0.0 || !drawable_bounds(bounds) {
            return None;
        }
        let line = self.line.get();
        let (start, end) = self.resolve_endpoints(bounds);
        let paint = DecorationPaint::new(line, start, end).with_opacity(opacity);
        paint.drawable().then_some(paint)
    }
}

/// Widget state for [`DecorationLayer`]: tracks the enclosing layer and last
/// painted region for selective invalidation, plus the retained raster cache.
#[derive(Debug, Default)]
struct State {
    painted: Option<crate::TextureCache>,
    drawn: std::cell::Cell<Option<(iced_core::Transformation, Rectangle)>>,
    #[allow(clippy::option_option)]
    paint: Option<Option<DecorationPaint>>,
    #[allow(clippy::option_option)]
    shrink_extent: Option<Option<[u32; 2]>>,
    cache: DecorationCache,
}

impl Drop for State {
    fn drop(&mut self) {
        if let Some(cache) = self.painted.take() {
            match self.drawn.get() {
                Some((_, region)) => cache.invalidate_region(region),
                None => cache.invalidate(),
            }
        }
    }
}

impl<Message, Theme, Renderer: DecorationRenderer> Widget<Message, Theme, Renderer>
    for DecorationLayer
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::default())
    }

    fn size(&self) -> Size<Length> {
        self.resolved_lengths()
    }

    fn layout(&mut self, tree: &mut Tree, _: &Renderer, limits: &layout::Limits) -> layout::Node {
        if tree.tag == <Self as Widget<Message, Theme, Renderer>>::tag(self) {
            tree.state.downcast_mut::<State>().shrink_extent = Some(self.shrink_intrinsic());
        }
        let size = self.resolved_lengths();
        let intrinsic = if let Some((start, end)) = self.endpoints {
            let b = self.line.target().ink_bounds(start, end);
            Size::new(
                (b.x + b.width).max(0.0).ceil().max(1.0),
                (b.y + b.height).max(0.0).ceil().max(1.0),
            )
        } else {
            let cross = self.default_cross_extent();
            if self.vertical {
                Size::new(cross, 0.0)
            } else {
                Size::new(0.0, cross)
            }
        };
        layout::Node::new(limits.resolve(size.width, size.height, intrinsic))
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        _: &Event,
        layout: layout::Layout<'_>,
        _: mouse::Cursor,
        _: &Renderer,
        _: &mut dyn iced_core::Clipboard,
        shell: &mut Shell<'_, Message>,
        _: &Rectangle,
    ) {
        let state = tree.state.downcast_mut::<State>();
        let bounds = layout.bounds();
        let paint = self.build_paint(bounds);
        let changed = match (&state.paint, &paint) {
            (Some(Some(prev)), Some(next)) => !prev.exact_eq(next),
            (Some(None), None) => false,
            _ => true,
        };
        let shrink_extent = self.shrink_intrinsic();
        let layout_changed = state
            .shrink_extent
            .is_some_and(|previous| previous != shrink_extent);
        state.shrink_extent = Some(shrink_extent);
        if changed || layout_changed {
            if changed {
                let new_region = paint
                    .as_ref()
                    .map_or(bounds, |p| bounds.union(&p.bounds().expand(1.0)));
                match state.drawn.get() {
                    Some((map, old)) => {
                        crate::ancestors::invalidate_ancestors_region(
                            old.union(&(new_region * map)),
                        );
                    }
                    None => crate::ancestors::invalidate_ancestors_whole(),
                }
                state.paint = Some(paint);
            }
            if layout_changed {
                shell.invalidate_layout();
            }
            shell.request_redraw();
        }
        state.painted = if matches!(state.paint, Some(Some(_))) {
            crate::ancestors::innermost_cache()
        } else {
            None
        };
        if self.is_animating() {
            shell.request_redraw();
        }
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        _: &Theme,
        _: &renderer::Style,
        layout: layout::Layout<'_>,
        _: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        let state = tree.state.downcast_ref::<State>();
        if let Some(paint) = self.build_paint(bounds) {
            let ink = paint.bounds().expand(1.0);
            if ink.intersection(viewport).is_some() {
                renderer.draw_decoration(&paint.with_visible(*viewport), &state.cache);
                let region = bounds.union(&ink);
                state
                    .drawn
                    .set(renderer.to_layer().map(|map| (map, region * map)));
            }
        }
    }
}

impl<'a, Message: 'a, Theme: 'a, Renderer: DecorationRenderer + 'a> From<DecorationLayer>
    for Element<'a, Message, Theme, Renderer>
{
    fn from(layer: DecorationLayer) -> Self {
        Self::new(layer)
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2, TAU};

    use super::{
        DecorationCache, DecorationLayer, DecorationPaint, DecorationRenderer, decoration,
        visible_rect_to_pixels,
    };
    use crate::FrameTarget;
    use crate::record::TextureRenderer;
    use iced_animate::Anim;
    use iced_animate::decoration::{DecorationLine, DecorationStyle, StrokeCap, Wave};
    use iced_animate::path::DashPattern;
    use iced_core::renderer::Headless;
    use iced_core::widget::{Tree, Widget};
    use iced_core::{
        Color, Event, Font, Length, Pixels, Point, Rectangle, Shell, Size, layout, mouse, renderer,
    };

    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    const PIXEL_HALF_DIAG: f64 = FRAC_1_SQRT_2 + 1e-6;

    fn oracle_srgb_to_linear(e: f64) -> f64 {
        if e <= 0.040_45 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        }
    }

    fn oracle_linear_to_srgb(l: f64) -> f64 {
        if l <= 0.003_130_8 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        }
    }

    fn oracle_to_u8(v: f64) -> u8 {
        (v.clamp(0.0, 1.0) * 255.0).round() as u8
    }

    fn overlap_1d(a0: f64, a1: f64, b0: f64, b1: f64) -> f64 {
        (a1.min(b1) - a0.max(b0)).max(0.0)
    }

    fn union_measure_1d(intervals: &mut Vec<(f64, f64)>, lo: f64, hi: f64) -> f64 {
        if hi <= lo || intervals.is_empty() {
            return 0.0;
        }
        intervals.retain_mut(|(a, b)| {
            *a = a.max(lo);
            *b = b.min(hi);
            *b > *a
        });
        if intervals.is_empty() {
            return 0.0;
        }
        intervals.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        let mut total = 0.0;
        let (mut cur_a, mut cur_b) = intervals[0];
        for &(a, b) in &intervals[1..] {
            if a <= cur_b {
                cur_b = cur_b.max(b);
            } else {
                total += cur_b - cur_a;
                cur_a = a;
                cur_b = b;
            }
        }
        total + (cur_b - cur_a)
    }

    enum OracleStyle {
        Solid,
        Double {
            sep: f64,
        },
        Dotted {
            pitch: f64,
            offset: f64,
        },
        Dashed {
            pairs: Vec<(f64, f64)>,
            period: f64,
            offset: f64,
        },
        Wavy {
            amp: f64,
            lam: f64,
            omega: f64,
            phase_rad: f64,
            max_speed: f64,
        },
    }

    struct OracleStroke {
        sx: f64,
        sy: f64,
        ux: f64,
        uy: f64,
        nx: f64,
        ny: f64,
        len: f64,
        t: f64,
        half_t: f64,
        cap: StrokeCap,
        clip_ends: bool,
        style: OracleStyle,
        axis_aligned: bool,
    }

    fn build_oracle_style(
        line: &DecorationLine,
        cap: StrokeCap,
        t: f64,
        scale64: f64,
    ) -> Option<OracleStyle> {
        let style = match line.style() {
            DecorationStyle::Double { gap } => {
                let g = gap.map_or(t, |v| f64::from(v.max(0.0)) * scale64);
                OracleStyle::Double {
                    sep: f64::midpoint(t, g),
                }
            }
            DecorationStyle::Dotted { gap, offset } => {
                if cap == StrokeCap::Butt {
                    return None;
                }
                let g = gap.map_or(t, |v| f64::from(v.max(0.0)) * scale64);
                OracleStyle::Dotted {
                    pitch: t + g,
                    offset: f64::from(*offset) * scale64,
                }
            }
            DecorationStyle::Dashed { pattern, offset } => {
                let resolved = match pattern {
                    Some(p) => p.clone(),
                    None => DashPattern::dashed(3.0 * line.thickness(), 2.0 * line.thickness()),
                };
                if resolved.is_solid() {
                    OracleStyle::Solid
                } else {
                    let segs = resolved.segments();
                    let expanded: Vec<f64> = if segs.len() % 2 == 1 {
                        segs.iter()
                            .chain(segs.iter())
                            .map(|&v| f64::from(v) * scale64)
                            .collect()
                    } else {
                        segs.iter().map(|&v| f64::from(v) * scale64).collect()
                    };
                    let period: f64 = expanded.iter().sum();
                    let pairs = expanded
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&[on, off]| (on, off))
                        .collect();
                    OracleStyle::Dashed {
                        pairs,
                        period,
                        offset: (f64::from(resolved.offset()) + f64::from(*offset)) * scale64,
                    }
                }
            }
            DecorationStyle::Wavy { wave } => {
                let w = wave.unwrap_or_else(|| Wave::for_thickness(line.thickness()));
                let amp = f64::from(w.amplitude()) * scale64;
                let lam = f64::from(w.wavelength()) * scale64;
                if amp <= 0.0 || lam <= 0.0 {
                    OracleStyle::Solid
                } else {
                    let omega = TAU / lam;
                    OracleStyle::Wavy {
                        amp,
                        lam,
                        omega,
                        phase_rad: f64::from(w.phase()).rem_euclid(1.0) * TAU,
                        max_speed: 1.0_f64.hypot(amp * omega),
                    }
                }
            }
            _ => OracleStyle::Solid,
        };
        Some(style)
    }

    impl OracleStroke {
        fn build(paint: &DecorationPaint, scale: f32) -> Option<Self> {
            let line = paint.line();
            let scale64 = f64::from(scale);
            let start = paint.start();
            let end = paint.end();
            if line.is_invisible() || !scale64.is_finite() || scale64 <= 0.0 {
                return None;
            }
            let sx = f64::from(start.x) * scale64;
            let sy = f64::from(start.y) * scale64;
            let dx = (f64::from(end.x) - f64::from(start.x)) * scale64;
            let dy = (f64::from(end.y) - f64::from(start.y)) * scale64;
            let len = dx.hypot(dy);
            if !(len.is_finite() && len > 0.0) {
                return None;
            }
            let t = f64::from(line.thickness()) * scale64;
            let half_t = 0.5 * t;
            let ux = dx / len;
            let uy = dy / len;
            let cap = line.effective_cap();
            let style = build_oracle_style(line, cap, t, scale64)?;
            Some(Self {
                sx,
                sy,
                ux,
                uy,
                nx: -uy,
                ny: ux,
                len,
                t,
                half_t,
                cap,
                clip_ends: line.clip_ends(),
                style,
                axis_aligned: ux.abs() < 1e-12 || uy.abs() < 1e-12,
            })
        }

        fn to_local(&self, gx: f64, gy: f64) -> (f64, f64) {
            let rx = gx - self.sx;
            let ry = gy - self.sy;
            (rx * self.ux + ry * self.uy, rx * self.nx + ry * self.ny)
        }

        fn pixel_coverage(&self, px: i32, py: i32) -> f64 {
            let x0 = f64::from(px);
            let y0 = f64::from(py);
            if self.axis_aligned
                && let Some(exact) = self.exact_rect_coverage(x0, y0)
            {
                return exact;
            }
            let (uc, vc) = self.to_local(x0 + 0.5, y0 + 0.5);
            let max_v = match self.style {
                OracleStyle::Double { sep } => sep + self.half_t,
                OracleStyle::Wavy { amp, .. } => amp + self.half_t * SQRT_2,
                _ => self.half_t,
            };
            let cap_ext = if self.clip_ends {
                0.0
            } else if matches!(self.style, OracleStyle::Wavy { .. }) {
                self.half_t * SQRT_2
            } else {
                self.half_t
            };
            if vc.abs() > max_v + PIXEL_HALF_DIAG
                || uc < -cap_ext - PIXEL_HALF_DIAG
                || uc > self.len + cap_ext + PIXEL_HALF_DIAG
            {
                return 0.0;
            }
            let grid: u32 = if matches!(self.style, OracleStyle::Wavy { .. }) {
                16
            } else {
                32
            };
            let inv_n = 1.0 / f64::from(grid);
            let mut inside = 0_u32;
            for iy in 0..grid {
                let gy = y0 + (f64::from(iy) + 0.5) * inv_n;
                for ix in 0..grid {
                    let gx = x0 + (f64::from(ix) + 0.5) * inv_n;
                    let (u, v) = self.to_local(gx, gy);
                    if self.point_inside(u, v) {
                        inside += 1;
                    }
                }
            }
            f64::from(inside) / f64::from(grid * grid)
        }

        fn exact_rect_coverage(&self, x0: f64, y0: f64) -> Option<f64> {
            let (ua, va) = self.to_local(x0, y0);
            let (ub, vb) = self.to_local(x0 + 1.0, y0 + 1.0);
            let (u_lo, u_hi) = (ua.min(ub), ua.max(ub));
            let (v_lo, v_hi) = (va.min(vb), va.max(vb));
            match &self.style {
                OracleStyle::Solid if self.clip_ends || self.cap != StrokeCap::Round => {
                    let ext = if !self.clip_ends && self.cap == StrokeCap::Square {
                        self.half_t
                    } else {
                        0.0
                    };
                    Some(
                        overlap_1d(u_lo, u_hi, -ext, self.len + ext)
                            * overlap_1d(v_lo, v_hi, -self.half_t, self.half_t),
                    )
                }
                OracleStyle::Double { sep } if u_lo >= 0.0 && u_hi <= self.len => {
                    let v_ov = overlap_1d(v_lo, v_hi, -sep - self.half_t, -sep + self.half_t)
                        + overlap_1d(v_lo, v_hi, sep - self.half_t, sep + self.half_t);
                    Some(v_ov.min(1.0))
                }
                OracleStyle::Dashed {
                    pairs,
                    period,
                    offset,
                } if self.cap != StrokeCap::Round => {
                    let v_ov = overlap_1d(v_lo, v_hi, -self.half_t, self.half_t);
                    if v_ov <= 0.0 {
                        return Some(0.0);
                    }
                    let cap_ext = if self.cap == StrokeCap::Square {
                        self.half_t
                    } else {
                        0.0
                    };
                    let (clip_lo, clip_hi) = if self.clip_ends || self.cap == StrokeCap::Butt {
                        (u_lo.max(0.0), u_hi.min(self.len))
                    } else {
                        (u_lo, u_hi)
                    };
                    let cyc_lo = ((clip_lo - cap_ext + offset) / period).floor() as i64 - 1;
                    let cyc_hi = ((clip_hi + cap_ext + offset) / period).floor() as i64 + 1;
                    let mut ivs = Vec::new();
                    for cyc in cyc_lo..=cyc_hi {
                        let mut cur = (cyc as f64) * period - offset;
                        for &(on_len, off_len) in pairs {
                            let (ra, rb) = (cur, cur + on_len);
                            cur += on_len + off_len;
                            if self.clip_ends {
                                ivs.push((ra - cap_ext, rb + cap_ext));
                            } else {
                                let (a, b) = (ra.max(0.0), rb.min(self.len));
                                if b > a {
                                    ivs.push((a - cap_ext, b + cap_ext));
                                }
                            }
                        }
                    }
                    Some((union_measure_1d(&mut ivs, clip_lo, clip_hi) * v_ov).min(1.0))
                }
                _ => None,
            }
        }

        fn point_inside(&self, u: f64, v: f64) -> bool {
            if self.clip_ends && (u < 0.0 || u > self.len) {
                return false;
            }
            let in_seg = |u: f64, v: f64, a: f64, b: f64, clip: bool| -> bool {
                if v.abs() > self.half_t {
                    return false;
                }
                if clip {
                    return u >= a && u <= b;
                }
                match self.cap {
                    StrokeCap::Butt => b > a && u >= a && u <= b,
                    StrokeCap::Square => u >= a - self.half_t && u <= b + self.half_t,
                    StrokeCap::Round => {
                        let du = u - u.clamp(a, b);
                        du * du + v * v <= self.half_t * self.half_t
                    }
                    _ => false,
                }
            };
            match &self.style {
                OracleStyle::Solid => in_seg(u, v, 0.0, self.len, self.clip_ends),
                OracleStyle::Double { sep } => {
                    in_seg(u, v - sep, 0.0, self.len, self.clip_ends)
                        || in_seg(u, v + sep, 0.0, self.len, self.clip_ends)
                }
                OracleStyle::Dotted { pitch, offset } => {
                    if v.abs() > self.half_t {
                        return false;
                    }
                    if self.clip_ends {
                        let k0 = ((u + offset) / pitch).round() as i64;
                        ((k0 - 1)..=(k0 + 1)).any(|k| {
                            let d = (k as f64) * pitch - offset;
                            in_seg(u, v, d, d, false)
                        })
                    } else if self.len <= self.t {
                        let m = 0.5 * self.len;
                        in_seg(u, v, m, m, false)
                    } else {
                        let k_min = (offset / pitch - 1e-4).ceil() as i64;
                        let k_max = ((self.len - self.t + offset) / pitch + 1e-4).floor() as i64;
                        let k0 = ((u - self.half_t + offset) / pitch).round() as i64;
                        (k0 - 1).max(k_min) <= (k0 + 1).min(k_max)
                            && ((k0 - 1).max(k_min)..=(k0 + 1).min(k_max)).any(|k| {
                                let d = self.half_t + (k as f64) * pitch - offset;
                                in_seg(u, v, d, d, false)
                            })
                    }
                }
                OracleStyle::Dashed {
                    pairs,
                    period,
                    offset,
                } => {
                    if v.abs() > self.half_t {
                        return false;
                    }
                    let cap_ext = if self.cap == StrokeCap::Butt {
                        0.0
                    } else {
                        self.half_t
                    };
                    let cyc_lo = ((u - cap_ext + offset) / period).floor() as i64 - 1;
                    let cyc_hi = ((u + cap_ext + offset) / period).floor() as i64 + 1;
                    for cyc in cyc_lo..=cyc_hi {
                        let mut cur = (cyc as f64) * period - offset;
                        for &(on_len, off_len) in pairs {
                            let (ra, rb) = (cur, cur + on_len);
                            cur += on_len + off_len;
                            if self.clip_ends {
                                if in_seg(u, v, ra, rb, false) {
                                    return true;
                                }
                            } else {
                                let (a, b) = (ra.max(0.0), rb.min(self.len));
                                if b > a && in_seg(u, v, a, b, false) {
                                    return true;
                                }
                            }
                        }
                    }
                    false
                }
                OracleStyle::Wavy {
                    amp,
                    lam,
                    omega,
                    phase_rad,
                    max_speed,
                } => self.point_in_wavy(u, v, *amp, *lam, *omega, *phase_rad, *max_speed),
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn point_in_wavy(
            &self,
            u: f64,
            v: f64,
            amp: f64,
            lam: f64,
            omega: f64,
            phase_rad: f64,
            max_speed: f64,
        ) -> bool {
            let (w_lo, w_hi) = if self.clip_ends {
                (u - self.half_t, u + self.half_t)
            } else {
                ((u - self.half_t).max(0.0), (u + self.half_t).min(self.len))
            };
            if w_hi < w_lo {
                return false;
            }
            let half_t2 = self.half_t * self.half_t;
            let dist_sq = |param: f64| -> f64 {
                let du = param - u;
                let dv = amp * (omega * param + phase_rad).sin() - v;
                du * du + dv * dv
            };
            if dist_sq(u.clamp(w_lo, w_hi)) <= half_t2 {
                return true;
            }
            let span = w_hi - w_lo;
            let steps = ((span / (lam / 16.0))
                .ceil()
                .max((span * max_speed / self.half_t.max(0.25)).ceil())
                .max(8.0) as usize)
                .min(256);
            let step = span / (steps as f64);
            let prune = self.half_t + 0.5 * step * max_speed;
            for idx in 0..steps {
                let mut lo = w_lo + (idx as f64) * step;
                let mut hi = if idx + 1 == steps { w_hi } else { lo + step };
                let mid = f64::midpoint(lo, hi);
                let dm = dist_sq(mid).sqrt();
                if dm <= self.half_t {
                    return true;
                }
                if dm > prune {
                    continue;
                }
                let mut left = hi - INV_PHI * (hi - lo);
                let mut right = lo + INV_PHI * (hi - lo);
                let (mut f_left, mut f_right) = (dist_sq(left), dist_sq(right));
                for _ in 0..24 {
                    if f_left < f_right {
                        hi = right;
                        right = left;
                        f_right = f_left;
                        left = hi - INV_PHI * (hi - lo);
                        f_left = dist_sq(left);
                    } else {
                        lo = left;
                        left = right;
                        f_left = f_right;
                        right = lo + INV_PHI * (hi - lo);
                        f_right = dist_sq(right);
                    }
                }
                if dist_sq(f64::midpoint(lo, hi)) <= half_t2 {
                    return true;
                }
            }
            false
        }
    }

    /// Computes an independent geometric `f64` reference RGBA8 image for
    /// `paint` composited over opaque `bg` in linear or encoded space, without
    /// calling any product SDF evaluation or colour-transfer helper.
    fn reference_frame(
        paint: &DecorationPaint,
        size: Size<u32>,
        scale: f32,
        bg: Color,
        linear: bool,
    ) -> Vec<u8> {
        let to_work = |v: f64| {
            if linear { oracle_srgb_to_linear(v) } else { v }
        };
        let from_work = |v: f64| {
            if linear { oracle_linear_to_srgb(v) } else { v }
        };
        let bg_px = [
            oracle_to_u8(f64::from(bg.r)),
            oracle_to_u8(f64::from(bg.g)),
            oracle_to_u8(f64::from(bg.b)),
            oracle_to_u8(f64::from(bg.a)),
        ];
        let mut out = Vec::with_capacity((size.width * size.height * 4) as usize);
        let oracle = OracleStroke::build(paint, scale);
        let c = paint.line().color();
        let color_a = (f64::from(c.a) * f64::from(paint.opacity())).clamp(0.0, 1.0);
        let src_w = [
            to_work(f64::from(c.r)),
            to_work(f64::from(c.g)),
            to_work(f64::from(c.b)),
        ];
        let bg_w = [
            to_work(f64::from(bg.r)),
            to_work(f64::from(bg.g)),
            to_work(f64::from(bg.b)),
        ];

        for y in 0..size.height.cast_signed() {
            for x in 0..size.width.cast_signed() {
                let cov = oracle.as_ref().map_or(0.0, |o| o.pixel_coverage(x, y));
                let alpha = (color_a * cov).clamp(0.0, 1.0);
                if alpha <= 0.0 {
                    out.extend_from_slice(&bg_px);
                } else {
                    let inv = 1.0 - alpha;
                    let r = oracle_to_u8(from_work(
                        (src_w[0] * alpha + bg_w[0] * inv).clamp(0.0, 1.0),
                    ));
                    let g = oracle_to_u8(from_work(
                        (src_w[1] * alpha + bg_w[1] * inv).clamp(0.0, 1.0),
                    ));
                    let b = oracle_to_u8(from_work(
                        (src_w[2] * alpha + bg_w[2] * inv).clamp(0.0, 1.0),
                    ));
                    out.extend_from_slice(&[r, g, b, 255]);
                }
            }
        }
        out
    }

    fn diff_stats(a: &[u8], b: &[u8], level_cap: u8) -> (u8, usize) {
        assert_eq!(a.len(), b.len());
        let mut max_d = 0_u8;
        let mut over = 0_usize;
        for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            let d = pa
                .iter()
                .zip(pb.iter())
                .map(|(&x, &y)| x.abs_diff(y))
                .max()
                .unwrap_or(0);
            max_d = max_d.max(d);
            if d > level_cap {
                over += 1;
            }
        }
        (max_d, over)
    }

    /// Returns `(max_levels, max_outliers_over_16)` comparing the single-sample
    /// isotropic 1 px SDF renderer against the independent 2D geometric area
    /// oracle: axis-aligned rectangular strokes match to `<= 2` levels, whereas
    /// tight curved/diagonal strokes differ by up to `~10–20` levels on curved
    /// edges and concave crest cusps.
    fn geometric_oracle_tolerance(label: &str) -> (u8, usize) {
        match label {
            "solid horizontal"
            | "double with round caps"
            | "dashed default with square caps"
            | "ext_dash >16 segments" => (2, 0),
            "dotted default" => (12, 0),
            "wavy diagonal with clip_ends" => (22, 4),
            _ => (16, 0),
        }
    }

    fn decoration_test_cases() -> Vec<(&'static str, DecorationPaint, Color)> {
        let white = Color::WHITE;
        let warm_bg = Color::from_rgb8(245, 238, 228);
        let red = Color::from_rgba(0.85, 0.15, 0.15, 0.9);
        let blue = Color::from_rgba(0.1, 0.35, 0.85, 1.0);
        let green = Color::from_rgba(0.1, 0.65, 0.3, 0.75);

        let long_pattern = DashPattern::new([
            4.0, 2.0, 2.0, 2.0, 6.0, 2.0, 1.0, 2.0, 3.0, 2.0, 5.0, 2.0, 2.0, 3.0, 4.0, 2.0, 2.0,
            2.0,
        ]);

        vec![
            (
                "solid horizontal",
                DecorationPaint::horizontal(
                    DecorationLine::solid(3.0, blue),
                    Point::new(8.0, 24.0),
                    80.0,
                ),
                white,
            ),
            (
                "double with round caps",
                DecorationPaint::horizontal(
                    DecorationLine::double(2.0, red).with_cap(StrokeCap::Round),
                    Point::new(12.0, 24.0),
                    72.0,
                ),
                warm_bg,
            ),
            (
                "dotted default",
                DecorationPaint::horizontal(
                    DecorationLine::dotted(4.0, green),
                    Point::new(10.0, 24.0),
                    76.0,
                ),
                white,
            ),
            (
                "dashed default with square caps",
                DecorationPaint::horizontal(
                    DecorationLine::dashed(3.0, blue).with_cap(StrokeCap::Square),
                    Point::new(10.0, 24.0),
                    76.0,
                ),
                white,
            ),
            (
                "wavy diagonal with clip_ends",
                DecorationPaint::new(
                    DecorationLine::wavy(2.5, red)
                        .with_style(DecorationStyle::wavy_with(
                            Wave::new(14.0, 4.0).with_phase(0.25),
                        ))
                        .with_clip_ends(true),
                    Point::new(10.0, 14.0),
                    Point::new(86.0, 34.0),
                )
                .with_opacity(0.8),
                warm_bg,
            ),
            (
                "wavy horizontal default round caps",
                DecorationPaint::horizontal(
                    DecorationLine::wavy(2.0, red),
                    Point::new(10.0, 24.0),
                    76.0,
                ),
                white,
            ),
            (
                "ext_dash >16 segments",
                DecorationPaint::horizontal(
                    DecorationLine::dashed(3.0, blue)
                        .with_style(DecorationStyle::dashed_with_pattern(long_pattern)),
                    Point::new(6.0, 24.0),
                    84.0,
                ),
                white,
            ),
        ]
    }

    #[test]
    fn paint_builders_clamping_and_rasterize_smoke() {
        let line = DecorationLine::solid(4.0, Color::from_rgb(1.0, 0.0, 0.0));
        let h = DecorationPaint::horizontal(line.clone(), Point::new(4.0, 10.0), 20.0);
        assert_eq!(h.start(), Point::new(4.0, 10.0));
        assert_eq!(h.end(), Point::new(24.0, 10.0));
        assert_eq!(h.opacity(), 1.0);
        assert_eq!(h.visible(), None);

        let v =
            DecorationPaint::vertical(line.clone(), Point::new(10.0, 4.0), 20.0).with_opacity(2.5);
        assert_eq!(v.end(), Point::new(10.0, 24.0));
        assert_eq!(v.opacity(), 1.0);

        let nan_op = h.clone().with_opacity(f32::NAN);
        assert_eq!(nan_op.opacity(), 0.0);
        assert!(
            nan_op
                .rasterize(Rectangle::with_size(Size::new(32.0, 20.0)), 1.0)
                .is_none()
        );

        let bounds = Rectangle::with_size(Size::new(32.0, 20.0));
        let (size, bytes) = h.rasterize(bounds, 1.0).expect("rasterize solid");
        assert_eq!(size, Size::new(32, 20));
        assert_eq!(bytes.len(), 32 * 20 * 4);
        // Interior pixel (14, 10) must be full opaque red.
        let idx = (10 * 32 + 14) * 4;
        assert_eq!(&bytes[idx..idx + 4], &[255, 0, 0, 255]);
        // Far away pixel (0, 0) must be transparent.
        assert_eq!(&bytes[0..4], &[0, 0, 0, 0]);

        // Visibility crop suppresses pixels outside `visible`.
        let cropped = h.with_visible(Rectangle::new(Point::new(0.0, 0.0), Size::new(12.0, 20.0)));
        let (_, crop_bytes) = cropped.rasterize(bounds, 1.0).expect("cropped");
        let inside = (10 * 32 + 8) * 4;
        let outside = (10 * 32 + 18) * 4;
        assert_eq!(&crop_bytes[inside..inside + 4], &[255, 0, 0, 255]);
        assert_eq!(&crop_bytes[outside..outside + 4], &[0, 0, 0, 0]);

        // Every style rasterises cleanly.
        for (label, paint, _) in decoration_test_cases() {
            let (sz, px) = paint
                .rasterize(Rectangle::with_size(Size::new(96.0, 48.0)), 1.0)
                .unwrap_or_else(|| panic!("{label}: rasterize returned None"));
            assert_eq!(sz, Size::new(96, 48));
            assert!(
                px.as_chunks::<4>().0.iter().any(|p| p[3] > 0),
                "{label}: rasterize produced all-transparent pixels"
            );
        }
    }

    #[test]
    fn visible_rect_to_pixels_handles_infinite_empty_and_nan_clips() {
        // Rectangle::INFINITE maps cleanly to full i32 bounds without NaN.
        assert_eq!(
            visible_rect_to_pixels(Rectangle::INFINITE, 1.5, [10.0, -20.0]),
            Some([i32::MIN, i32::MIN, i32::MAX, i32::MAX])
        );
        // Half-infinite right/bottom extent preserves finite origin and unbounded max.
        assert_eq!(
            visible_rect_to_pixels(
                Rectangle::new(
                    Point::new(10.0, 5.0),
                    Size::new(f32::INFINITY, f32::INFINITY)
                ),
                2.0,
                [0.0, 0.0],
            ),
            Some([20, 10, i32::MAX, i32::MAX])
        );
        // Zero, negative, NaN, and degenerate infinite-origin-finite-span clips are empty.
        for empty in [
            Rectangle::new(Point::new(10.3, 0.0), Size::new(0.0, 20.0)),
            Rectangle::new(Point::new(10.7, 0.0), Size::new(-0.3, 20.0)),
            Rectangle::new(Point::new(0.0, 10.3), Size::new(20.0, 0.0)),
            Rectangle::new(Point::new(0.0, 10.7), Size::new(20.0, -0.3)),
            Rectangle::new(Point::new(f32::NAN, 0.0), Size::new(20.0, 20.0)),
            Rectangle::new(Point::new(0.0, 0.0), Size::new(f32::NAN, 20.0)),
            Rectangle::new(Point::new(f32::NEG_INFINITY, 0.0), Size::new(20.0, 20.0)),
            Rectangle::new(
                Point::new(f32::INFINITY, 0.0),
                Size::new(f32::INFINITY, 20.0),
            ),
        ] {
            assert_eq!(
                visible_rect_to_pixels(empty, 1.0, [0.0, 0.0]),
                None,
                "expected None for {empty:?}"
            );
        }
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn decoration_layer_layout_shrinks_cross_axis_and_converts_to_element() {
        let wavy = DecorationLine::wavy(2.0, Color::BLACK);
        // perpendicular_extent = 1.5*2 + 1 = 4.0 -> 2 * 4 = 8.0
        let mut h = decoration(wavy.clone());
        let mut tree = Tree::new(&h as &dyn Widget<(), iced_core::Theme, crate::Renderer>);
        let renderer = crate::testing::headless_tiny_skia();
        let limits = layout::Limits::new(Size::ZERO, Size::new(200.0, 100.0));
        let h_size = <DecorationLayer as Widget<(), iced_core::Theme, crate::Renderer>>::size(&h);
        assert_eq!(h_size, Size::new(Length::Fill, Length::Shrink));
        let node = <DecorationLayer as Widget<(), iced_core::Theme, crate::Renderer>>::layout(
            &mut h, &mut tree, &renderer, &limits,
        );
        assert_eq!(node.size(), Size::new(200.0, 8.0));

        let mut v = decoration(wavy.clone()).vertical();
        let v_size = <DecorationLayer as Widget<(), iced_core::Theme, crate::Renderer>>::size(&v);
        assert_eq!(v_size, Size::new(Length::Shrink, Length::Fill));
        let v_node = <DecorationLayer as Widget<(), iced_core::Theme, crate::Renderer>>::layout(
            &mut v, &mut tree, &renderer, &limits,
        );
        assert_eq!(v_node.size(), Size::new(8.0, 100.0));

        assert!(!h.is_animating());
        let _el: crate::Element<'_, ()> =
            decoration(wavy).opacity(0.5).width(120).height(12).into();
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn driven_shrink_cross_extent_invalidates_layout_only_on_change() {
        use iced_animate::Keyframes;
        use iced_animate::timeline::{ScrollAxis, ScrollMetrics, ScrollTimeline};
        use iced_core::window::RedrawRequest;
        use iced_core::{clipboard, window};

        let renderer = crate::testing::headless_tiny_skia();
        let viewport = Rectangle::with_size(Size::new(200.0, 100.0));
        let limits = layout::Limits::new(Size::ZERO, viewport.size());
        let outer_cache = crate::TextureCache::new();
        let outer_surface = crate::TextureCache::new();
        let outer_node = std::rc::Rc::new(crate::node::Node::new(outer_cache.clone()));

        let timeline = ScrollTimeline::new(ScrollAxis::Block);
        timeline.update(ScrollMetrics::vertical(0.0, 500.0, 100.0));
        let line = Anim::from_timeline(
            &timeline,
            Keyframes::between(
                DecorationLine::solid(2.0, Color::BLACK),
                DecorationLine::solid(10.0, Color::BLACK),
            ),
        );

        let mut widget = decoration(line.clone());
        let mut tree = Tree::new(&widget as &dyn Widget<(), iced_core::Theme, crate::Renderer>);
        let mut node = <DecorationLayer as Widget<(), iced_core::Theme, crate::Renderer>>::layout(
            &mut widget,
            &mut tree,
            &renderer,
            &limits,
        );
        assert_eq!(node.size(), Size::new(200.0, 2.0));

        let run_update = |widget: &mut DecorationLayer, tree: &mut Tree, node: &layout::Node| {
            let _ = outer_cache.take_damage();
            let event = Event::Window(window::Event::RedrawRequested(
                iced_core::time::Instant::now(),
            ));
            let mut messages: Vec<()> = Vec::new();
            let mut shell = Shell::new(&mut messages);
            let mut null = clipboard::Null;
            crate::ancestors::with_layer(&outer_cache, &outer_surface, &outer_node, || {
                <DecorationLayer as Widget<(), iced_core::Theme, crate::Renderer>>::update(
                    widget,
                    tree,
                    &event,
                    layout::Layout::new(node),
                    mouse::Cursor::Unavailable,
                    &renderer,
                    &mut null,
                    &mut shell,
                    &viewport,
                );
            });
            (
                shell.redraw_request(),
                shell.is_layout_invalid(),
                outer_cache.take_damage(),
            )
        };

        // First update records initial paint without a spurious layout invalidation.
        let (_, layout_invalid, _) = run_update(&mut widget, &mut tree, &node);
        assert!(!layout_invalid);
        // Stationary second update is completely idle.
        let (req, layout_invalid, damage) = run_update(&mut widget, &mut tree, &node);
        assert_eq!(req, RedrawRequest::Wait);
        assert!(!layout_invalid);
        assert_eq!(damage, None);

        // Scroll timeline grows line thickness (2 -> 10 px): layout + redraw + ancestor invalidation.
        assert!(timeline.update(ScrollMetrics::vertical(400.0, 500.0, 100.0)));
        let (req, layout_invalid, damage) = run_update(&mut widget, &mut tree, &node);
        assert_eq!(req, RedrawRequest::NextFrame);
        assert!(layout_invalid);
        assert!(damage.is_some());

        // Relayout adopts the new Shrink cross-axis extent (10 px) and settles idle.
        node = <DecorationLayer as Widget<(), iced_core::Theme, crate::Renderer>>::layout(
            &mut widget,
            &mut tree,
            &renderer,
            &limits,
        );
        assert_eq!(node.size(), Size::new(200.0, 10.0));
        let (_, layout_invalid, _) = run_update(&mut widget, &mut tree, &node);
        assert!(!layout_invalid);
        let (req, layout_invalid, damage) = run_update(&mut widget, &mut tree, &node);
        assert_eq!(req, RedrawRequest::Wait);
        assert!(!layout_invalid);
        assert_eq!(damage, None);

        // Fixed cross-axis height must NOT invalidate layout when thickness changes.
        let mut fixed = decoration(line).height(24.0);
        let mut fixed_tree =
            Tree::new(&fixed as &dyn Widget<(), iced_core::Theme, crate::Renderer>);
        let fixed_node = <DecorationLayer as Widget<(), iced_core::Theme, crate::Renderer>>::layout(
            &mut fixed,
            &mut fixed_tree,
            &renderer,
            &limits,
        );
        assert_eq!(fixed_node.size(), Size::new(200.0, 24.0));
        let _ = run_update(&mut fixed, &mut fixed_tree, &fixed_node);
        assert!(timeline.update(ScrollMetrics::vertical(0.0, 500.0, 100.0)));
        let (req, layout_invalid, _) = run_update(&mut fixed, &mut fixed_tree, &fixed_node);
        assert_eq!(req, RedrawRequest::NextFrame);
        assert!(!layout_invalid);
    }

    #[cfg(feature = "tiny-skia")]
    fn render_decoration_cpu(
        paint: &DecorationPaint,
        size: Size<u32>,
        scale: f32,
        bg: Color,
    ) -> Vec<u8> {
        let mut renderer = iced_test::futures::futures::executor::block_on(
            <crate::TinySkiaRenderer as Headless>::new(
                Font::DEFAULT,
                Pixels(16.0),
                Some("tiny-skia"),
            ),
        )
        .expect("tiny-skia renderer");
        let target = FrameTarget::new(size, scale).expect("valid target");
        renderer.begin_frame(target).expect("begin_frame");
        let cache = DecorationCache::new();
        renderer.draw_decoration(paint, &cache);
        renderer.screenshot_frame(target, bg).expect("screenshot")
    }

    #[cfg(feature = "wgpu")]
    fn render_decoration_gpu(
        renderer: &mut crate::WgpuRenderer,
        paint: &DecorationPaint,
        size: Size<u32>,
        scale: f32,
        bg: Color,
    ) -> Vec<u8> {
        let target = FrameTarget::new(size, scale).expect("valid target");
        renderer.begin_frame(target).expect("begin_frame");
        let cache = DecorationCache::new();
        renderer.draw_decoration(paint, &cache);
        renderer.screenshot_frame(target, bg).expect("screenshot")
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn cpu_decoration_matches_exact_formula_all_styles_and_replays() {
        let size = Size::new(96, 48);
        for (label, paint, bg) in decoration_test_cases() {
            let pixels = render_decoration_cpu(&paint, size, 1.0, bg);
            let expected = reference_frame(&paint, size, 1.0, bg, false);
            let (limit, max_over16) = geometric_oracle_tolerance(label);
            let (diff, over16) = diff_stats(&pixels, &expected, 16);
            assert!(
                diff <= limit && over16 <= max_over16,
                "{label}: CPU vs independent 2D geometric oracle max diff {diff} (limit {limit}), \
                 {over16} px > 16 (limit {max_over16})"
            );
        }

        // Verify cache hit on idle frame and DisplayList capture/replay parity.
        let (_, paint, bg) = &decoration_test_cases()[5];
        let cache = DecorationCache::new();
        let device = paint.device(1.0, [0.0, 0.0]).expect("drawable");
        let first = cache.strips(paint, device, device.pixels);
        let second = cache.strips(paint, device, device.pixels);
        assert_eq!(first.len(), second.len());
        assert_eq!(
            first[0].0.id(),
            second[0].0.id(),
            "idle frame must hit cache"
        );
        cache.clear();
        assert!(cache.raster.borrow().is_none());

        let mut renderer = iced_test::futures::futures::executor::block_on(
            <crate::TinySkiaRenderer as Headless>::new(
                Font::DEFAULT,
                Pixels(16.0),
                Some("tiny-skia"),
            ),
        )
        .expect("tiny-skia renderer");
        let target = FrameTarget::new(size, 1.0).expect("valid target");
        let direct = render_decoration_cpu(paint, size, 1.0, *bg);
        renderer.begin_frame(target).expect("begin_frame");
        let list = renderer.capture(|r| {
            r.draw_decoration(paint, &cache);
        });
        assert!(list.is_replayable());
        assert!(renderer.replay(&list));
        let replayed = renderer.screenshot_frame(target, *bg).expect("shot");
        assert_eq!(replayed, direct);

        // Unbounded draw is logged, counted, and skipped.
        let mut unbounded = iced_test::futures::futures::executor::block_on(
            <crate::TinySkiaRenderer as Headless>::new(
                Font::DEFAULT,
                Pixels(16.0),
                Some("tiny-skia"),
            ),
        )
        .expect("tiny-skia renderer");
        let before = crate::testing::unbounded_rasters();
        unbounded.draw_decoration(paint, &cache);
        assert_eq!(crate::testing::unbounded_rasters(), before + 1);
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn decoration_layer_inside_layer_renders_and_invalidates_on_change_and_drop() {
        use iced_core::{Theme, clipboard, window};
        use iced_runtime::user_interface::{self, UserInterface};

        let size = Size::new(80, 32);
        let logical = Size::new(80.0, 32.0);
        let cache = crate::TextureCache::new();
        let mut renderer = crate::testing::headless_tiny_skia();

        let render_step = |renderer: &mut crate::Renderer,
                           ui_cache: user_interface::Cache,
                           el: crate::Element<'_, ()>|
         -> (user_interface::Cache, Vec<u8>) {
            let mut ui = UserInterface::build(el, logical, ui_cache, renderer);
            let mut messages = Vec::new();
            let _ = ui.update(
                &[Event::Window(window::Event::RedrawRequested(
                    iced_core::time::Instant::now(),
                ))],
                mouse::Cursor::Unavailable,
                renderer,
                &mut clipboard::Null,
                &mut messages,
            );
            let target = FrameTarget::new(size, 1.0).expect("target");
            renderer.begin_frame(target).expect("begin_frame");
            ui.draw(
                renderer,
                &Theme::Light,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                mouse::Cursor::Unavailable,
            );
            let shot = renderer
                .screenshot_frame(target, Color::WHITE)
                .expect("shot");
            (ui.into_cache(), shot)
        };

        let red_el: crate::Element<'_, ()> = crate::layer(
            decoration(DecorationLine::solid(6.0, Color::from_rgb(1.0, 0.0, 0.0)))
                .width(80)
                .height(32),
        )
        .cache(cache.clone())
        .into();
        let (ui_cache, shot_red) =
            render_step(&mut renderer, user_interface::Cache::default(), red_el);
        let centre = (16 * 80 + 40) * 4;
        assert_eq!(&shot_red[centre..centre + 4], &[255, 0, 0, 255]);

        // Change colour: DecorationLayer selectively invalidates its region in `Layer`.
        let blue_el: crate::Element<'_, ()> = crate::layer(
            decoration(DecorationLine::solid(6.0, Color::from_rgb(0.0, 0.0, 1.0)))
                .width(80)
                .height(32),
        )
        .cache(cache.clone())
        .into();
        let (ui_cache, shot_blue) = render_step(&mut renderer, ui_cache, blue_el);
        assert_eq!(&shot_blue[centre..centre + 4], &[0, 0, 255, 255]);

        // Remove the decoration widget: State::drop invalidates the layer region.
        let empty_el: crate::Element<'_, ()> =
            crate::layer(iced::widget::Space::new().width(80).height(32))
                .cache(cache)
                .into();
        let (_, shot_empty) = render_step(&mut renderer, ui_cache, empty_el);
        assert_eq!(&shot_empty[centre..centre + 4], &[255, 255, 255, 255]);
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn cpu_decoration_preserves_open_isolation_scope() {
        use crate::record::InternalRenderer;

        let mut renderer = iced_test::futures::futures::executor::block_on(
            <crate::TinySkiaRenderer as Headless>::new(
                Font::DEFAULT,
                Pixels(16.0),
                Some("tiny-skia"),
            ),
        )
        .expect("tiny-skia renderer");
        let size = Size::new(64, 32);
        let target = FrameTarget::new(size, 1.0).expect("valid target");
        let paint = DecorationPaint::horizontal(
            DecorationLine::solid(6.0, Color::from_rgb(0.0, 0.5, 1.0)),
            Point::new(8.0, 16.0),
            48.0,
        );
        let cache = DecorationCache::new();

        renderer.begin_frame(target).expect("begin_frame");
        renderer.begin_isolation();
        assert!(renderer.in_isolation());
        renderer.draw_decoration(&paint, &cache);
        assert!(
            renderer.in_isolation(),
            "draw_decoration must preserve an open isolation scope"
        );
        renderer.end_isolation();
        let pixels = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("shot");
        let centre = (16 * 64 + 32) * 4;
        assert_eq!(&pixels[centre..centre + 4], &[0, 128, 255, 255]);
    }

    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_decoration_matches_exact_formula_and_cpu() {
        use crate::record::InternalRenderer;

        let _permit = crate::gpu_permit::acquire();
        let mut gpu = iced_test::futures::futures::executor::block_on(
            <crate::WgpuRenderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let size = Size::new(96, 48);
        let linear = iced_graphics::color::GAMMA_CORRECTION;

        for (label, paint, bg) in decoration_test_cases() {
            let gpu_pixels = render_decoration_gpu(&mut gpu, &paint, size, 1.0, bg);
            let expected_gpu = reference_frame(&paint, size, 1.0, bg, linear);
            let (limit, max_over16) = geometric_oracle_tolerance(label);
            let (ref_diff, over16) = diff_stats(&gpu_pixels, &expected_gpu, 16);
            assert!(
                ref_diff <= limit && over16 <= max_over16,
                "{label} (linear={linear}): GPU vs independent 2D geometric oracle max diff \
                 {ref_diff} (limit {limit}), {over16} px > 16 (limit {max_over16})"
            );

            if !linear {
                let cpu_pixels = render_decoration_cpu(&paint, size, 1.0, bg);
                let (cross_diff, _) = diff_stats(&gpu_pixels, &cpu_pixels, 0);
                assert!(
                    cross_diff <= 2,
                    "{label} (web-colors): GPU vs CPU max diff {cross_diff} > 2"
                );
            }
        }

        // Verify GPU mid-isolation draw preserves isolation scope and renders.
        let iso_size = Size::new(64, 32);
        let iso_target = FrameTarget::new(iso_size, 1.0).expect("valid target");
        let iso_paint = DecorationPaint::horizontal(
            DecorationLine::solid(6.0, Color::from_rgb(0.0, 0.5, 1.0)),
            Point::new(8.0, 16.0),
            48.0,
        );
        let iso_cache = DecorationCache::new();
        gpu.begin_frame(iso_target).expect("begin_frame");
        gpu.begin_isolation();
        assert!(gpu.in_isolation());
        gpu.draw_decoration(&iso_paint, &iso_cache);
        assert!(
            gpu.in_isolation(),
            "wgpu draw_decoration must preserve an open isolation scope"
        );
        gpu.end_isolation();
        let iso_pixels = gpu
            .screenshot_frame(iso_target, Color::WHITE)
            .expect("shot");
        let centre = (16 * 64 + 32) * 4;
        assert!(
            iso_pixels[centre] <= 2
                && iso_pixels[centre + 1].abs_diff(128) <= 2
                && iso_pixels[centre + 2] >= 253
                && iso_pixels[centre + 3] == 255,
            "wgpu mid-isolation draw_decoration pixel mismatch: {:?}",
            &iso_pixels[centre..centre + 4]
        );
    }
}
