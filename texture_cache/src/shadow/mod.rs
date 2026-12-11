//! Analytic CSS `box-shadow` rendering ([`iced_animate::shadow`]) on both
//! backends.
//!
//! Both backends evaluate the same closed-form Gaussian rounded-rectangle
//! integral ([`iced_animate::__internal::shadow`]) with border-box knockout
//! (for outer shadows) or border-box clipping (for inset shadows), back-to-front
//! premultiplied source-over accumulation across arbitrary shadow counts, and
//! deterministic blue-noise dithering:
//!
//! - `wgpu` runs `shader/shadow.wgsl` directly inside iced's active render pass
//!   with hardware `PREMULTIPLIED_ALPHA_BLENDING`.
//! - `tiny-skia` evaluates the same Rust arithmetic into a retained strip image
//!   cached on [`ShadowCache`] and drawn 1:1 with nearest sampling.

use std::cell::RefCell;
use std::rc::Rc;

use iced_animate::__internal::dither;
use iced_animate::__internal::geometry::{self, RoundedRect};
use iced_animate::__internal::shadow::{ShadowRowPlan, spread_shape_f64};
use iced_animate::Corners;
use iced_animate::gradient::Encoding;
use iced_animate::shadow::{BLUR_OUTSET_SIGMAS, BoxShadow, BoxShadowList};
use iced_core::Rectangle;

use crate::gradient::{CELL, dither_phase, pixel_phase};

#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
#[cfg(feature = "tiny-skia")]
pub(crate) mod software;

/// Safe coordinate clamp in `f64` before narrowing to `f32` so CPU and GPU
/// shadow preparation agree bit-for-bit on extreme spreads, offsets, and blurs.
pub(crate) const SAFE_F32_LIMIT: f64 = 1e35;

/// Clamps an `f64` coordinate or shadow length into `[-SAFE_F32_LIMIT, SAFE_F32_LIMIT]`
/// before narrowing to `f32` (mapping `NaN` to `0.0`).
pub(crate) fn clamp_f32(v: f64) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(-SAFE_F32_LIMIT, SAFE_F32_LIMIT) as f32
    }
}

/// Which pass of a layer's CSS `box-shadow` list is being painted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ShadowMode {
    /// Outer shadows painted behind the layer's border box (knocked out inside
    /// the border box).
    Outer,
    /// Inset shadows painted inside the layer's border box (clipped to the
    /// border box).
    Inset,
}

/// One box-shadow draw call: a CSS [`BoxShadowList`] painted for a rounded
/// border box in logical coordinates.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShadowPaint {
    shadows: BoxShadowList,
    border_box: Rectangle,
    corners: Corners,
    mode: ShadowMode,
    dither: bool,
    clip: Option<Rectangle>,
}

fn drawable_bounds(rect: Rectangle) -> bool {
    [rect.x, rect.y, rect.width, rect.height]
        .iter()
        .all(|value| value.is_finite())
        && rect.width > 0.0
        && rect.height > 0.0
}

impl ShadowPaint {
    /// Creates a shadow paint for `shadows` around or inside `border_box` in
    /// `mode`, with square corners, dithering enabled, and no extra clip.
    #[must_use]
    pub(crate) fn new(shadows: BoxShadowList, border_box: Rectangle, mode: ShadowMode) -> Self {
        Self {
            shadows,
            border_box,
            corners: Corners::ZERO,
            mode,
            dither: true,
            clip: None,
        }
    }

    /// Sets the border box's corner radii.
    #[must_use]
    pub(crate) fn with_corners(mut self, corners: impl Into<Corners>) -> Self {
        self.corners = corners.into();
        self
    }

    /// Sets whether blue-noise dithering is enabled (on by default).
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn with_dither(mut self, dither: bool) -> Self {
        self.dither = dither;
        self
    }

    /// Sets an optional logical clip rectangle.
    #[must_use]
    pub(crate) fn with_clip(mut self, clip: Rectangle) -> Self {
        self.clip = Some(clip);
        self
    }

    /// The CSS box-shadow list (front-to-back order).
    #[must_use]
    pub(crate) fn shadows(&self) -> &BoxShadowList {
        &self.shadows
    }

    /// The border box in logical coordinates.
    #[must_use]
    #[cfg_attr(not(any(feature = "wgpu", test)), allow(dead_code))]
    pub(crate) fn border_box(&self) -> Rectangle {
        self.border_box
    }

    /// The border box's corners.
    #[must_use]
    #[cfg_attr(not(any(feature = "wgpu", test)), allow(dead_code))]
    pub(crate) fn corners(&self) -> Corners {
        self.corners
    }

    /// Outer or inset mode.
    #[must_use]
    #[cfg_attr(not(any(feature = "wgpu", test)), allow(dead_code))]
    pub(crate) fn mode(&self) -> ShadowMode {
        self.mode
    }

    /// Whether blue-noise dithering is enabled.
    #[must_use]
    #[cfg_attr(not(any(feature = "wgpu", test)), allow(dead_code))]
    pub(crate) fn dither(&self) -> bool {
        self.dither
    }

    /// Optional logical clip rectangle.
    #[must_use]
    pub(crate) fn clip(&self) -> Option<Rectangle> {
        self.clip
    }

    /// Whether this paint can produce any visible pixels.
    #[must_use]
    pub(crate) fn drawable(&self) -> bool {
        if !drawable_bounds(self.border_box) {
            return false;
        }
        let want_inset = self.mode == ShadowMode::Inset;
        self.shadows
            .shadows()
            .iter()
            .any(|s| s.is_inset() == want_inset && !s.is_invisible())
    }

    /// Places the shadow paint into device pixels under `d = p * scale + offset`
    /// in `f64`, returning `None` when nothing is drawn.
    #[must_use]
    pub(crate) fn device(&self, scale: f32, offset: [f32; 2]) -> Option<Device> {
        if !self.drawable() || !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        if !offset.iter().all(|v| v.is_finite()) {
            return None;
        }
        let scale64 = f64::from(scale);
        let offset64 = offset.map(f64::from);
        let border_box = map_rect_f64(self.border_box, scale64, offset64);
        if !(border_box[2] > border_box[0] && border_box[3] > border_box[1]) {
            return None;
        }
        let bounds = paint_bounds_f64(&self.shadows, border_box, scale64, self.mode)?;
        let pixels = f64_rect_to_pixels(bounds);
        if !(pixels[2] > pixels[0] && pixels[3] > pixels[1]) {
            return None;
        }
        let radii = border_radii_f64(border_box, self.corners, scale64);
        Some(Device {
            border_box,
            radii,
            scale: scale64,
            pixels,
            anchor: [0, 1].map(|i| dither_phase(border_box[i])),
            mode: self.mode,
            dither: self.dither,
        })
    }
}

/// Normalises border-box corner radii in device-pixel `f64` coordinates before
/// any `f32` clamping so huge boxes and large scale factors keep exact corner
/// ratios.
pub(crate) fn border_radii_f64(
    border_box_f64: [f64; 4],
    corners: Corners,
    scale: f64,
) -> [[f64; 2]; 4] {
    let w = border_box_f64[2] - border_box_f64[0];
    let h = border_box_f64[3] - border_box_f64[1];
    let raw = corners.radii().map(|r| r.map(|v| f64::from(v) * scale));
    geometry::normalise_radii_f64(w, h, raw)
}

/// Computes both the unclamped `f64` border-box edges relative to `reference`
/// (for [`spread_term_shape`]) and the clamped `f32` [`RoundedRect`] used for
/// border-box clipping/knockout.
pub(crate) fn relative_border_box(
    border_f64: [f64; 4],
    radii_f64: [[f64; 2]; 4],
    reference: [f64; 2],
) -> ([f64; 4], RoundedRect) {
    let rel_f64 = [
        border_f64[0] - reference[0],
        border_f64[1] - reference[1],
        border_f64[2] - reference[0],
        border_f64[3] - reference[1],
    ];
    let rect = rel_f64.map(clamp_f32);
    let w = f64::from(rect[2]) - f64::from(rect[0]);
    let h = f64::from(rect[3]) - f64::from(rect[1]);
    let radii = geometry::normalise_radii_f64(w, h, radii_f64).map(|r| r.map(clamp_f32));
    (rel_f64, RoundedRect { rect, radii })
}

/// Evaluates the spread-adjusted and offset shadow shape in unclamped `f64`
/// relative device pixels before clamping the combined result into
/// `[-SAFE_F32_LIMIT, SAFE_F32_LIMIT]`.
pub(crate) fn spread_term_shape(
    border_rel_f64: [f64; 4],
    radii_f64: [[f64; 2]; 4],
    shadow: &BoxShadow,
    scale: f64,
    is_inset: bool,
) -> Option<RoundedRect> {
    let offset_dev = [
        f64::from(shadow.offset().x) * scale,
        f64::from(shadow.offset().y) * scale,
    ];
    let spread_dev = f64::from(shadow.spread()) * scale;
    spread_shape_f64(border_rel_f64, radii_f64, offset_dev, spread_dev, is_inset)
}

/// Maps a logical [`Rectangle`] into device pixels in `f64`.
pub(crate) fn map_rect_f64(rect: Rectangle, scale: f64, offset: [f64; 2]) -> [f64; 4] {
    [
        f64::from(rect.x) * scale + offset[0],
        f64::from(rect.y) * scale + offset[1],
        (f64::from(rect.x) + f64::from(rect.width)) * scale + offset[0],
        (f64::from(rect.y) + f64::from(rect.height)) * scale + offset[1],
    ]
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

/// Sums three `f64` values, combining the two largest-magnitude terms first so
/// opposing huge coordinates, offsets, or spreads cancel cleanly before adding
/// the smaller residual.
#[inline]
fn sum3_f64(a: f64, b: f64, c: f64) -> f64 {
    let (aa, ab, ac) = (a.abs(), b.abs(), c.abs());
    if aa <= ab && aa <= ac {
        (b + c) + a
    } else if ab <= ac {
        (a + c) + b
    } else {
        (a + b) + c
    }
}

/// Computes the tight device-pixel `f64` bounding box for all matching visible
/// shadows in `shadows` around or inside `border_box`. Returns `None` when
/// every matching shadow is invisible or collapsed.
pub(crate) fn paint_bounds_f64(
    shadows: &BoxShadowList,
    border_box: [f64; 4],
    scale: f64,
    mode: ShadowMode,
) -> Option<[f64; 4]> {
    match mode {
        ShadowMode::Inset => shadows
            .shadows()
            .iter()
            .any(|s| s.is_inset() && !s.is_invisible())
            .then_some(border_box),
        ShadowMode::Outer => {
            let mut acc: Option<[f64; 4]> = None;
            for shadow in shadows.shadows() {
                if shadow.is_inset() || shadow.is_invisible() {
                    continue;
                }
                let ox = f64::from(shadow.offset().x) * scale;
                let oy = f64::from(shadow.offset().y) * scale;
                let d = f64::from(shadow.spread()) * scale;
                let nl = sum3_f64(border_box[0], ox, -d);
                let nt = sum3_f64(border_box[1], oy, -d);
                let nr = sum3_f64(border_box[2], ox, d);
                let nb = sum3_f64(border_box[3], oy, d);
                if !(nr > nl
                    && nb > nt
                    && nl.is_finite()
                    && nt.is_finite()
                    && nr.is_finite()
                    && nb.is_finite())
                {
                    continue;
                }
                let sigma = f64::from(shadow.sigma()) * scale;
                let reach = if sigma > 1e-4 {
                    0.5 + f64::from(BLUR_OUTSET_SIGMAS) * sigma
                } else {
                    0.0
                };
                let rect = [nl - reach, nt - reach, nr + reach, nb + reach];
                acc = Some(match acc {
                    Some(prev) => [
                        prev[0].min(rect[0]),
                        prev[1].min(rect[1]),
                        prev[2].max(rect[2]),
                        prev[3].max(rect[3]),
                    ],
                    None => rect,
                });
            }
            acc
        }
    }
}

/// A shadow paint placed in device pixels (`f64` until measured relative to a
/// reference pixel so far-translated boxes keep full `f32` precision).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Device {
    /// Border box in device pixels: `[left, top, right, bottom]`.
    pub(crate) border_box: [f64; 4],
    /// Normalised border-box corner radii in device pixels (`f64`, prior to any
    /// `f32` clamping so spread shapes evaluate in full `f64` precision).
    pub(crate) radii: [[f64; 2]; 4],
    /// Device pixels per logical pixel.
    pub(crate) scale: f64,
    /// Whole device pixels touched: `[left, top, right, bottom)`.
    pub(crate) pixels: [i32; 4],
    /// Dither pattern anchor phase (`0..64`) from the border box's rounded origin.
    pub(crate) anchor: [i32; 2],
    /// Outer or inset mode.
    pub(crate) mode: ShadowMode,
    /// Whether dithering is enabled.
    pub(crate) dither: bool,
}

#[cfg_attr(not(any(feature = "tiny-skia", test)), allow(dead_code))]
struct CellTerm {
    shape: Option<RoundedRect>,
    sigma: f32,
    /// Unpremultiplied `[r, g, b, a]` in the cell's blend encoding.
    color: [f32; 4],
}

#[cfg_attr(not(any(feature = "tiny-skia", test)), allow(dead_code))]
struct CellDraw {
    reference: [f64; 2],
    border_box: RoundedRect,
    terms: Vec<CellTerm>,
}

#[cfg_attr(not(any(feature = "tiny-skia", test)), allow(dead_code))]
fn build_cell_draw(
    device: &Device,
    shadows: &BoxShadowList,
    reference: [f64; 2],
    encoding: Encoding,
) -> CellDraw {
    let is_inset = device.mode == ShadowMode::Inset;
    let encode_channel = |v: f32| match encoding {
        Encoding::Linear => crate::effect::srgb_to_linear(v),
        _ => v,
    };
    let (border_rel_f64, border_box) =
        relative_border_box(device.border_box, device.radii, reference);
    // Back-to-front order (reverse of CSS front-to-back list).
    let mut terms = Vec::new();
    for s in shadows.shadows().iter().rev() {
        if s.is_inset() != is_inset || s.is_invisible() {
            continue;
        }
        let shape = spread_term_shape(border_rel_f64, device.radii, s, device.scale, is_inset);
        if !is_inset && shape.is_none() {
            continue;
        }
        let c = s.color();
        terms.push(CellTerm {
            shape,
            sigma: clamp_f32(f64::from(s.sigma()) * device.scale),
            color: [
                encode_channel(c.r),
                encode_channel(c.g),
                encode_channel(c.b),
                c.a,
            ],
        });
    }
    CellDraw {
        reference,
        border_box,
        terms,
    }
}

/// Scanline-hoisted border-box coverage helper for `shade_rect`.
#[cfg_attr(not(any(feature = "tiny-skia", test)), allow(dead_code))]
struct BorderRowInfo<'a> {
    border_box: &'a RoundedRect,
    py: f32,
    l: f32,
    r: f32,
    max_l_rx: f32,
    max_r_rx: f32,
    box_y_cov: f32,
    straight_y: bool,
}

#[cfg_attr(not(any(feature = "tiny-skia", test)), allow(dead_code))]
impl<'a> BorderRowInfo<'a> {
    #[inline]
    fn new(border_box: &'a RoundedRect, py: f32) -> Self {
        let [l, t, r, b] = border_box.rect;
        let box_y_cov = ((py + 0.5).min(b) - (py - 0.5).max(t)).clamp(0.0, 1.0);
        let finite_rad = |rad: [f32; 2]| -> [f32; 2] {
            if rad[0].is_finite()
                && rad[1].is_finite()
                && rad[0].min(rad[1]) > geometry::SQUARE_CORNER
            {
                rad
            } else {
                [0.0, 0.0]
            }
        };
        let tl = finite_rad(border_box.radii[0]);
        let tr = finite_rad(border_box.radii[1]);
        let br = finite_rad(border_box.radii[2]);
        let bl = finite_rad(border_box.radii[3]);
        let max_l_rx = tl[0].max(bl[0]);
        let max_r_rx = tr[0].max(br[0]);
        let max_top_ry = tl[1].max(tr[1]);
        let max_bot_ry = bl[1].max(br[1]);
        let is_square = max_l_rx == 0.0 && max_r_rx == 0.0;
        let straight_y = is_square || (py - 0.5 >= t + max_top_ry && py + 0.5 <= b - max_bot_ry);
        Self {
            border_box,
            py,
            l,
            r,
            max_l_rx,
            max_r_rx,
            box_y_cov,
            straight_y,
        }
    }

    #[inline]
    fn eval_x(&self, px: f32) -> f32 {
        if self.box_y_cov <= 0.0 {
            return 0.0;
        }
        if self.straight_y {
            let cx = ((px + 0.5).min(self.r) - (px - 0.5).max(self.l)).clamp(0.0, 1.0);
            return (cx * self.box_y_cov).clamp(0.0, 1.0);
        }
        if px - 0.5 >= self.l + self.max_l_rx && px + 0.5 <= self.r - self.max_r_rx {
            return self.box_y_cov;
        }
        geometry::coverage(self.border_box, [px, self.py], 1.0)
    }

    /// Conservative relative-X interval `[lo, hi]` where `eval_x(px) == 1.0`.
    #[inline]
    fn interior_x_range(&self) -> Option<(f32, f32)> {
        if self.box_y_cov < 1.0 {
            return None;
        }
        let (lo, hi) = if self.straight_y {
            (self.l + 0.5, self.r - 0.5)
        } else {
            (self.l + self.max_l_rx + 0.5, self.r - self.max_r_rx - 0.5)
        };
        (lo <= hi).then_some((lo, hi))
    }
}

/// Converts a relative-X interval `[lo_rel, hi_rel]` into a clamped slice index
/// range `[skip_lo, skip_hi)` within a horizontal cell span starting at device
/// pixel `span_x0` of length `span_len`.
#[cfg_attr(not(any(feature = "tiny-skia", test)), allow(dead_code))]
#[inline]
fn rel_range_to_indices(
    range: Option<(f32, f32)>,
    ref_x: f64,
    span_x0: i64,
    span_len: usize,
) -> (usize, usize) {
    let Some((lo_rel, hi_rel)) = range else {
        return (0, 0);
    };
    if !(lo_rel.is_finite() && hi_rel.is_finite() && lo_rel <= hi_rel) {
        return (0, 0);
    }
    // Pixel index `i` has `px = (span_x0 + i) + 0.5 - ref_x`.
    // Require `px >= lo_rel` and `px <= hi_rel` with a 1e-3 guard against f32 rounding.
    let start_f = (f64::from(lo_rel) + ref_x - 0.5 - span_x0 as f64 + 1e-3).ceil();
    let end_f = (f64::from(hi_rel) + ref_x - 0.5 - span_x0 as f64 - 1e-3).floor() + 1.0;
    let lo = start_f.clamp(0.0, span_len as f64) as usize;
    let hi = end_f.clamp(0.0, span_len as f64) as usize;
    if lo < hi { (lo, hi) } else { (0, 0) }
}

/// Shades a single horizontal cell span (`[span_x0 .. span_x0 + span_len)`) on
/// row `y`, writing only non-zero pixels via `write_pixel(local_idx, rgba8)`.
#[cfg_attr(not(any(feature = "tiny-skia", test)), allow(dead_code))]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    reason = "cell span length is bounded by CELL (4096)"
)]
fn shade_cell_span<F: FnMut(usize, [u8; 4])>(
    device: &Device,
    draw: &CellDraw,
    y: i64,
    span_x0: i64,
    span_len: usize,
    is_inset: bool,
    storage: dither::Storage,
    mut write_pixel: F,
) {
    if draw.terms.is_empty() || span_len == 0 {
        return;
    }
    let py = (y as f64 + 0.5 - draw.reference[1]) as f32;
    let border_row = BorderRowInfo::new(&draw.border_box, py);
    let ref_x = draw.reference[0];
    let y_i32 = y as i32;

    let mut emit = |idx: usize, x: i64, c: [f32; 4], flat: bool| {
        if c[3] > 0.0 {
            let noise = (device.dither && !flat).then(|| device.noise(x as i32, y_i32));
            let q = dither::quantise(c, noise, storage);
            if q[3] > 0 || q[0] > 0 || q[1] > 0 || q[2] > 0 {
                write_pixel(idx, q);
            }
        }
    };

    if let [only] = draw.terms.as_slice() {
        let plan = only
            .shape
            .as_ref()
            .map(|shape| ShadowRowPlan::new(shape, py, only.sigma));

        if is_inset {
            if border_row.box_y_cov <= 0.0 {
                return;
            }
            // Clamp active indices to pixels overlapping the border box horizontally.
            let bx0 = ((f64::from(border_row.l) + ref_x - 0.5 - span_x0 as f64).floor() - 1.0)
                .clamp(0.0, span_len as f64) as usize;
            let bx1 = ((f64::from(border_row.r) + ref_x - 0.5 - span_x0 as f64).ceil() + 2.0)
                .clamp(0.0, span_len as f64) as usize;
            if bx0 >= bx1 {
                return;
            }
            let interior = plan.as_ref().and_then(ShadowRowPlan::full_interior_x_range);
            let (raw_skip_lo, raw_skip_hi) =
                rel_range_to_indices(interior, ref_x, span_x0, span_len);
            let skip_lo = raw_skip_lo.clamp(bx0, bx1);
            let skip_hi = raw_skip_hi.clamp(bx0, bx1);
            let segs: [(usize, usize); 2] = if skip_lo < skip_hi {
                [(bx0, skip_lo), (skip_hi, bx1)]
            } else {
                [(bx0, bx1), (0, 0)]
            };
            let color = only.color;
            for (s0, s1) in segs {
                for idx in s0..s1 {
                    let x = span_x0 + idx as i64;
                    let px = (x as f64 + 0.5 - ref_x) as f32;
                    let box_cov = border_row.eval_x(px);
                    if box_cov <= 0.0 {
                        continue;
                    }
                    let inner = match &plan {
                        Some(p) => (1.0 - p.eval_x(px)).clamp(0.0, 1.0),
                        None => 1.0,
                    };
                    let a_final = (inner * box_cov).clamp(0.0, 1.0);
                    if a_final <= 0.0 {
                        continue;
                    }
                    let src_a = (color[3] * a_final).clamp(0.0, 1.0);
                    emit(
                        idx,
                        x,
                        [color[0] * src_a, color[1] * src_a, color[2] * src_a, src_a],
                        a_final == 1.0,
                    );
                }
            }
        } else {
            let Some(plan) = plan else {
                return;
            };
            if plan.is_empty() {
                return;
            }
            let (skip_lo, skip_hi) =
                rel_range_to_indices(border_row.interior_x_range(), ref_x, span_x0, span_len);
            let segs: [(usize, usize); 2] = if skip_lo < skip_hi {
                [(0, skip_lo), (skip_hi, span_len)]
            } else {
                [(0, span_len), (0, 0)]
            };
            let color = only.color;
            for (s0, s1) in segs {
                for idx in s0..s1 {
                    let x = span_x0 + idx as i64;
                    let px = (x as f64 + 0.5 - ref_x) as f32;
                    let outside = 1.0 - border_row.eval_x(px);
                    if outside <= 0.0 {
                        continue;
                    }
                    let a_shadow = plan.eval_x(px);
                    let a_final = (a_shadow * outside).clamp(0.0, 1.0);
                    if a_final <= 0.0 {
                        continue;
                    }
                    let src_a = (color[3] * a_final).clamp(0.0, 1.0);
                    emit(
                        idx,
                        x,
                        [color[0] * src_a, color[1] * src_a, color[2] * src_a, src_a],
                        a_final == 1.0,
                    );
                }
            }
        }
        return;
    }

    // Multi-term path.
    if is_inset && border_row.box_y_cov <= 0.0 {
        return;
    }
    let plans: Vec<Option<ShadowRowPlan>> = draw
        .terms
        .iter()
        .map(|term| {
            term.shape
                .as_ref()
                .map(|shape| ShadowRowPlan::new(shape, py, term.sigma))
        })
        .collect();

    if !is_inset
        && plans
            .iter()
            .all(|p| p.as_ref().is_none_or(ShadowRowPlan::is_empty))
    {
        return;
    }

    let (active_lo, active_hi, skip_range) = if is_inset {
        let bx0 = ((f64::from(border_row.l) + ref_x - 0.5 - span_x0 as f64).floor() - 1.0)
            .clamp(0.0, span_len as f64) as usize;
        let bx1 = ((f64::from(border_row.r) + ref_x - 0.5 - span_x0 as f64).ceil() + 2.0)
            .clamp(0.0, span_len as f64) as usize;
        let mut inter: Option<(f32, f32)> = Some((f32::NEG_INFINITY, f32::INFINITY));
        for plan in &plans {
            if let Some((lo, hi)) = plan.as_ref().and_then(ShadowRowPlan::full_interior_x_range) {
                if let Some((cur_lo, cur_hi)) = inter {
                    let nl = cur_lo.max(lo);
                    let nh = cur_hi.min(hi);
                    inter = (nl <= nh).then_some((nl, nh));
                }
            } else {
                inter = None;
                break;
            }
        }
        (bx0, bx1, inter)
    } else {
        (0, span_len, border_row.interior_x_range())
    };
    if active_lo >= active_hi {
        return;
    }
    let (raw_skip_lo, raw_skip_hi) = rel_range_to_indices(skip_range, ref_x, span_x0, span_len);
    let skip_lo = raw_skip_lo.clamp(active_lo, active_hi);
    let skip_hi = raw_skip_hi.clamp(active_lo, active_hi);
    let segs: [(usize, usize); 2] = if skip_lo < skip_hi {
        [(active_lo, skip_lo), (skip_hi, active_hi)]
    } else {
        [(active_lo, active_hi), (0, 0)]
    };

    for (s0, s1) in segs {
        for idx in s0..s1 {
            let x = span_x0 + idx as i64;
            let px = (x as f64 + 0.5 - ref_x) as f32;
            let box_cov = border_row.eval_x(px);
            let mask = if is_inset { box_cov } else { 1.0 - box_cov };
            if mask <= 0.0 {
                continue;
            }
            let mut acc = [0.0_f32; 4];
            let mut flat = mask == 1.0;
            for (term, plan) in draw.terms.iter().zip(&plans) {
                let a_shadow = if is_inset {
                    match plan {
                        Some(p) => (1.0 - p.eval_x(px)).clamp(0.0, 1.0),
                        None => 1.0,
                    }
                } else {
                    match plan {
                        Some(p) => p.eval_x(px),
                        None => 0.0,
                    }
                };
                if a_shadow > 0.0 && a_shadow < 1.0 {
                    flat = false;
                }
                let src_a = (term.color[3] * a_shadow).clamp(0.0, 1.0);
                if src_a > 0.0 {
                    let inv = 1.0 - src_a;
                    acc[0] = term.color[0] * src_a + acc[0] * inv;
                    acc[1] = term.color[1] * src_a + acc[1] * inv;
                    acc[2] = term.color[2] * src_a + acc[2] * inv;
                    acc[3] = src_a + acc[3] * inv;
                }
            }
            emit(
                idx,
                x,
                [acc[0] * mask, acc[1] * mask, acc[2] * mask, acc[3] * mask],
                flat,
            );
        }
    }
}

impl Device {
    /// Bitwise equality suitable for software raster cache keys.
    #[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
    pub(crate) fn exact_eq(&self, other: &Self) -> bool {
        self.border_box.map(f64::to_bits) == other.border_box.map(f64::to_bits)
            && self.radii.map(|r| r.map(f64::to_bits)) == other.radii.map(|r| r.map(f64::to_bits))
            && self.scale.to_bits() == other.scale.to_bits()
            && self.pixels == other.pixels
            && self.anchor == other.anchor
            && self.mode == other.mode
            && self.dither == other.dither
    }

    #[cfg_attr(not(any(feature = "tiny-skia", test)), allow(dead_code))]
    fn noise(&self, x: i32, y: i32) -> [f32; 4] {
        let u = pixel_phase(x, self.anchor[0]);
        let v = pixel_phase(y, self.anchor[1]);
        [0, 1, 2, 3].map(|c| dither::noise(u, v, c))
    }

    /// Evaluates the stored premultiplied RGBA8 bytes of `shadows` over device
    /// pixels `rect` (`[left, top, right, bottom)`), row by row.
    ///
    /// Each pixel is measured from the centre of its [`CELL`]-pixel device cell
    /// so split strips produce bit-identical bytes.
    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(
        clippy::cast_possible_wrap,
        reason = "pixel and cell indices are far below i64::MAX"
    )]
    pub(crate) fn shade_rect(
        &self,
        shadows: &BoxShadowList,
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
        let is_inset = self.mode == ShadowMode::Inset;
        let cell = |v: i64| v.div_euclid(CELL);
        let (x0, x1) = (i64::from(rect[0]), i64::from(rect[2]));
        let (cx0, cy0) = (cell(x0), cell(i64::from(rect[1])));
        let columns = (cell(x1 - 1) - cx0 + 1) as usize;
        let rows = (cell(i64::from(rect[3]) - 1) - cy0 + 1) as usize;
        let centre = |c: i64| (c * CELL + CELL / 2) as f64;

        let draws: Vec<CellDraw> = (0..columns * rows)
            .map(|k| {
                let reference = [
                    centre(cx0 + (k % columns) as i64),
                    centre(cy0 + (k / columns) as i64),
                ];
                build_cell_draw(self, shadows, reference, encoding)
            })
            .collect();

        let shade_row = |row: usize, pixels: &mut [[u8; 4]]| {
            let y = i64::from(rect[1]) + row as i64;
            let cy = (cell(y) - cy0) as usize;
            for col in 0..columns {
                let span_x0 = x0.max((cx0 + col as i64) * CELL);
                let span_x1 = x1.min((cx0 + col as i64 + 1) * CELL);
                if span_x1 <= span_x0 {
                    continue;
                }
                let off = (span_x0 - x0) as usize;
                let len = (span_x1 - span_x0) as usize;
                let slice = &mut pixels[off..off + len];
                let draw = &draws[cy * columns + col];
                shade_cell_span(self, draw, y, span_x0, len, is_inset, storage, |idx, q| {
                    slice[idx] = q;
                });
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

    /// Evaluates straight (unpremultiplied) RGBA8 bytes of `shadows` over
    /// device pixels `rect` directly into a flat `Vec<u8>` inside the parallel
    /// row loop, avoiding a second allocation and single-threaded post-pass
    /// when uploading strips to `tiny-skia`.
    #[cfg(feature = "tiny-skia")]
    #[allow(
        clippy::cast_possible_wrap,
        reason = "pixel and cell indices are far below i64::MAX"
    )]
    pub(crate) fn shade_rect_straight(
        &self,
        shadows: &BoxShadowList,
        rect: [i32; 4],
        encoding: Encoding,
        storage: dither::Storage,
    ) -> Vec<u8> {
        use rayon::prelude::*;

        let width = usize::try_from(i64::from(rect[2]) - i64::from(rect[0])).unwrap_or(0);
        let height = usize::try_from(i64::from(rect[3]) - i64::from(rect[1])).unwrap_or(0);
        let pixel_count = width * height;
        let mut out = vec![0_u8; pixel_count * 4];
        if out.is_empty() {
            return out;
        }
        let is_inset = self.mode == ShadowMode::Inset;
        let cell = |v: i64| v.div_euclid(CELL);
        let (x0, x1) = (i64::from(rect[0]), i64::from(rect[2]));
        let (cx0, cy0) = (cell(x0), cell(i64::from(rect[1])));
        let columns = (cell(x1 - 1) - cx0 + 1) as usize;
        let rows = (cell(i64::from(rect[3]) - 1) - cy0 + 1) as usize;
        let centre = |c: i64| (c * CELL + CELL / 2) as f64;

        let draws: Vec<CellDraw> = (0..columns * rows)
            .map(|k| {
                let reference = [
                    centre(cx0 + (k % columns) as i64),
                    centre(cy0 + (k / columns) as i64),
                ];
                build_cell_draw(self, shadows, reference, encoding)
            })
            .collect();

        let shade_row = |row: usize, row_bytes: &mut [u8]| {
            let y = i64::from(rect[1]) + row as i64;
            let cy = (cell(y) - cy0) as usize;
            for col in 0..columns {
                let span_x0 = x0.max((cx0 + col as i64) * CELL);
                let span_x1 = x1.min((cx0 + col as i64 + 1) * CELL);
                if span_x1 <= span_x0 {
                    continue;
                }
                let off = (span_x0 - x0) as usize;
                let len = (span_x1 - span_x0) as usize;
                let slice = &mut row_bytes[off * 4..(off + len) * 4];
                let draw = &draws[cy * columns + col];
                shade_cell_span(
                    self,
                    draw,
                    y,
                    span_x0,
                    len,
                    is_inset,
                    storage,
                    |idx, [r, g, b, a]| {
                        let base = idx * 4;
                        slice[base] = software::unpremultiply(r, a);
                        slice[base + 1] = software::unpremultiply(g, a);
                        slice[base + 2] = software::unpremultiply(b, a);
                        slice[base + 3] = a;
                    },
                );
            }
        };

        let row_stride = width * 4;
        if pixel_count < 4096 {
            for (row, row_bytes) in out.chunks_mut(row_stride).enumerate() {
                shade_row(row, row_bytes);
            }
        } else {
            out.par_chunks_mut(row_stride)
                .enumerate()
                .for_each(|(row, row_bytes)| shade_row(row, row_bytes));
        }
        out
    }
}

/// Per-layer retained raster storage for box shadows: the software backend
/// keeps its last rasterised strip images here so idle frames do zero work.
#[derive(Debug, Clone, Default)]
pub(crate) struct ShadowCache {
    #[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
    pub(crate) raster: Rc<RefCell<Option<RasterSlot>>>,
}

impl ShadowCache {
    /// Drops any retained software raster strips held by this cache.
    pub(crate) fn clear(&self) {
        *self.raster.borrow_mut() = None;
    }

    /// Whether this cache currently retains no software raster strips.
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.raster.borrow().is_none()
    }
}

/// A retained software box-shadow raster.
#[derive(Debug)]
#[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
pub(crate) struct RasterSlot {
    #[cfg(feature = "tiny-skia")]
    pub(crate) raster: software::Raster,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrameTarget;
    use crate::record::{InternalRenderer, TextureRenderer};
    use iced_animate::shadow::BoxShadow;
    use iced_core::renderer::Headless;
    use iced_core::{Color, Font, Pixels, Point, Size, Vector};

    /// Independent IEC 61966-2-1 sRGB-to-linear transfer in `f64`.
    fn ref_srgb_to_linear(encoded: f64) -> f64 {
        let e = encoded.clamp(0.0, 1.0);
        if e <= 0.040_45 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        }
    }

    /// Independent IEC 61966-2-1 linear-to-sRGB transfer in `f64`.
    fn ref_linear_to_srgb(linear: f64) -> f64 {
        let lin = linear.clamp(0.0, 1.0);
        if lin <= 0.003_130_8 {
            lin * 12.92
        } else {
            1.055 * lin.powf(1.0 / 2.4) - 0.055
        }
    }

    /// Independent rounded rectangle in device pixels (`[left, top, right,
    /// bottom]`, radii `[tl, tr, br, bl]` each `[rx, ry]`).
    #[derive(Clone, Copy)]
    struct RefRect {
        rect: [f64; 4],
        radii: [[f64; 2]; 4],
    }

    /// Independent W3C CSS Backgrounds 3 §5.5 radius overlap normalisation in
    /// `f64`.
    fn ref_normalise_radii(width: f64, height: f64, raw: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
        let mut radii = raw.map(|corner| [corner[0].max(0.0), corner[1].max(0.0)]);
        if !(width.is_finite() && width > 0.0 && height.is_finite() && height > 0.0) {
            return [[0.0; 2]; 4];
        }
        let top_sum = radii[0][0] + radii[1][0];
        let bottom_sum = radii[3][0] + radii[2][0];
        let left_sum = radii[0][1] + radii[3][1];
        let right_sum = radii[1][1] + radii[2][1];
        let mut factor = 1.0_f64;
        if top_sum > width {
            factor = factor.min(width / top_sum);
        }
        if bottom_sum > width {
            factor = factor.min(width / bottom_sum);
        }
        if left_sum > height {
            factor = factor.min(height / left_sum);
        }
        if right_sum > height {
            factor = factor.min(height / right_sum);
        }
        if factor < 1.0 {
            for corner in &mut radii {
                corner[0] *= factor;
                corner[1] *= factor;
            }
        }
        radii
    }

    /// Independent W3C CSS Backgrounds 3 §7.1.1 spread shape in `f64`.
    fn ref_spread_shape(
        border: &RefRect,
        offset: [f64; 2],
        spread: f64,
        inset: bool,
    ) -> Option<RefRect> {
        let [left, top, right, bottom] = border.rect;
        let width = right - left;
        let height = bottom - top;
        if width <= 0.0 || height <= 0.0 {
            return None;
        }
        let delta = if inset { -spread } else { spread };
        let new_left = left + offset[0] - delta;
        let new_top = top + offset[1] - delta;
        let new_right = right + offset[0] + delta;
        let new_bottom = bottom + offset[1] + delta;
        let new_width = new_right - new_left;
        let new_height = new_bottom - new_top;
        if new_width <= 0.0 || new_height <= 0.0 {
            return None;
        }
        let base = ref_normalise_radii(width, height, border.radii);
        let adjust = |radius: f64| -> f64 {
            if delta > 0.0 {
                if radius <= 0.0 {
                    0.0
                } else if radius < delta {
                    let ratio_minus_one = radius / delta - 1.0;
                    radius + delta * (1.0 + ratio_minus_one.powi(3))
                } else {
                    radius + delta
                }
            } else {
                (radius + delta).max(0.0)
            }
        };
        let adjusted = base.map(|corner| corner.map(adjust));
        Some(RefRect {
            rect: [new_left, new_top, new_right, new_bottom],
            radii: ref_normalise_radii(new_width, new_height, adjusted),
        })
    }

    /// Exact point-in-rounded-rectangle membership in `f64`.
    fn ref_point_in_rounded_rect(shape: &RefRect, px: f64, py: f64) -> bool {
        let [left, top, right, bottom] = shape.rect;
        if px < left || px > right || py < top || py > bottom {
            return false;
        }
        let [tl, tr, br, bl] = shape.radii;
        if tl[0] > 0.0 && tl[1] > 0.0 && px < left + tl[0] && py < top + tl[1] {
            let dx = (left + tl[0] - px) / tl[0];
            let dy = (top + tl[1] - py) / tl[1];
            if dx * dx + dy * dy > 1.0 {
                return false;
            }
        }
        if tr[0] > 0.0 && tr[1] > 0.0 && px > right - tr[0] && py < top + tr[1] {
            let dx = (px - (right - tr[0])) / tr[0];
            let dy = (top + tr[1] - py) / tr[1];
            if dx * dx + dy * dy > 1.0 {
                return false;
            }
        }
        if br[0] > 0.0 && br[1] > 0.0 && px > right - br[0] && py > bottom - br[1] {
            let dx = (px - (right - br[0])) / br[0];
            let dy = (py - (bottom - br[1])) / br[1];
            if dx * dx + dy * dy > 1.0 {
                return false;
            }
        }
        if bl[0] > 0.0 && bl[1] > 0.0 && px < left + bl[0] && py > bottom - bl[1] {
            let dx = (left + bl[0] - px) / bl[0];
            let dy = (py - (bottom - bl[1])) / bl[1];
            if dx * dx + dy * dy > 1.0 {
                return false;
            }
        }
        true
    }

    /// Horizontal cross-section `[x_left, x_right]` of `shape` at row `py` in
    /// `f64`.
    fn ref_row_span(shape: &RefRect, py: f64) -> (f64, f64) {
        let [left, top, right, bottom] = shape.rect;
        let [tl, tr, br, bl] = shape.radii;
        let corner_inset = |dy: f64, rx: f64, ry: f64| -> f64 {
            if dy <= 0.0 {
                rx
            } else if dy >= ry {
                0.0
            } else {
                let u = (ry - dy) / ry;
                rx * (1.0 - (1.0 - u * u).max(0.0).sqrt())
            }
        };
        let x_left = if tl[0] > 0.0 && tl[1] > 0.0 && py < top + tl[1] {
            left + corner_inset(py - top, tl[0], tl[1])
        } else if bl[0] > 0.0 && bl[1] > 0.0 && py > bottom - bl[1] {
            left + corner_inset(bottom - py, bl[0], bl[1])
        } else {
            left
        };
        let x_right = if tr[0] > 0.0 && tr[1] > 0.0 && py < top + tr[1] {
            right - corner_inset(py - top, tr[0], tr[1])
        } else if br[0] > 0.0 && br[1] > 0.0 && py > bottom - br[1] {
            right - corner_inset(bottom - py, br[0], br[1])
        } else {
            right
        };
        (x_left, x_right)
    }

    /// High-accuracy `f64` area coverage of `shape` over square
    /// `[cx - half, cx + half] × [cy - half, cy + half]`.
    fn ref_cell_coverage(shape: &RefRect, cx: f64, cy: f64, half: f64, slices: usize) -> f64 {
        let [left, top, right, bottom] = shape.rect;
        let x0 = cx - half;
        let x1 = cx + half;
        let y0 = cy - half;
        let y1 = cy + half;
        if x1 <= left || x0 >= right || y1 <= top || y0 >= bottom {
            return 0.0;
        }
        let c00 = ref_point_in_rounded_rect(shape, x0, y0);
        let c10 = ref_point_in_rounded_rect(shape, x1, y0);
        let c01 = ref_point_in_rounded_rect(shape, x0, y1);
        let c11 = ref_point_in_rounded_rect(shape, x1, y1);
        if c00 && c10 && c01 && c11 {
            return 1.0;
        }
        let ya = y0.max(top);
        let yb = y1.min(bottom);
        if yb <= ya {
            return 0.0;
        }
        let dy = (yb - ya) / slices as f64;
        let mut area = 0.0_f64;
        for slice in 0..slices {
            let py = ya + (slice as f64 + 0.5) * dy;
            let (xl, xr) = ref_row_span(shape, py);
            let lo = xl.max(x0);
            let hi = xr.min(x1);
            if hi > lo {
                area += (hi - lo) * dy;
            }
        }
        (area / (4.0 * half * half)).clamp(0.0, 1.0)
    }

    /// Brute-force supersampled `f64` separable 2D discrete Gaussian
    /// convolution of `shape` over `[0..width) × [0..height)`.
    fn ref_convolve_shape_grid(
        shape: &RefRect,
        width: usize,
        height: usize,
        sigma: f64,
    ) -> Vec<f64> {
        if sigma <= 1e-4 {
            let mut out = vec![0.0_f64; width * height];
            for row in 0..height {
                for col in 0..width {
                    out[row * width + col] =
                        ref_cell_coverage(shape, col as f64 + 0.5, row as f64 + 0.5, 0.5, 64);
                }
            }
            return out;
        }

        let sub: usize = if sigma <= 0.5 {
            8
        } else if sigma <= 2.5 {
            4
        } else if sigma <= 6.0 {
            2
        } else {
            1
        };
        let inv_sub = 1.0 / sub as f64;
        let sigma_sub = sigma * sub as f64;
        let radius_sub = (5.0 * sigma_sub).ceil() as usize;

        let kernel_len = 2 * radius_sub + 1;
        let mut kernel = vec![0.0_f64; kernel_len];
        let mut kernel_sum = 0.0_f64;
        for (idx, slot) in kernel.iter_mut().enumerate() {
            let dist = idx as f64 - radius_sub as f64;
            let weight = (-0.5 * (dist / sigma_sub).powi(2)).exp();
            *slot = weight;
            kernel_sum += weight;
        }
        for slot in &mut kernel {
            *slot /= kernel_sum;
        }

        let sub_width = width * sub;
        let sub_height = height * sub;
        let pad_width = sub_width + 2 * radius_sub;
        let pad_height = sub_height + 2 * radius_sub;

        let half_cell = 0.5 * inv_sub;
        let mut mask = vec![0.0_f64; pad_width * pad_height];
        for py in 0..pad_height {
            let cy = (py as f64 - radius_sub as f64 + 0.5) * inv_sub;
            let row_off = py * pad_width;
            for px in 0..pad_width {
                let cx = (px as f64 - radius_sub as f64 + 0.5) * inv_sub;
                mask[row_off + px] = ref_cell_coverage(shape, cx, cy, half_cell, 12);
            }
        }

        let mut horiz = vec![0.0_f64; sub_width * pad_height];
        for py in 0..pad_height {
            let in_row = &mask[py * pad_width..(py + 1) * pad_width];
            let out_row = &mut horiz[py * sub_width..(py + 1) * sub_width];
            for (sx, dst) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (k, &kw) in kernel.iter().enumerate() {
                    acc += in_row[sx + k] * kw;
                }
                *dst = acc;
            }
        }

        let inv_area = 1.0 / (sub * sub) as f64;
        let mut out = vec![0.0_f64; width * height];
        for row in 0..height {
            for col in 0..width {
                let mut sum = 0.0_f64;
                for sy in 0..sub {
                    let y_idx = row * sub + sy;
                    for sx in 0..sub {
                        let x_idx = col * sub + sx;
                        let mut acc = 0.0_f64;
                        for (k, &kw) in kernel.iter().enumerate() {
                            acc += horiz[(y_idx + k) * sub_width + x_idx] * kw;
                        }
                        sum += acc;
                    }
                }
                out[row * width + col] = sum * inv_area;
            }
        }
        out
    }

    /// Independent from-first-principles `f64` 2D discrete Gaussian convolution
    /// reference image for `paint` composited over opaque `bg` (`linear == true`
    /// for `GAMMA_CORRECTION` `wgpu`, `linear == false` for `tiny-skia` and
    /// `web-colors`). Shares zero shadow evaluation, geometry, transfer, or
    /// dithering code with the product implementation.
    #[allow(clippy::too_many_lines)]
    fn reference_shadow_image(
        paint: &ShadowPaint,
        size: Size<u32>,
        scale: f32,
        bg: Color,
        linear: bool,
    ) -> Vec<u8> {
        let to_work = |value: f64| {
            if linear {
                ref_srgb_to_linear(value)
            } else {
                value
            }
        };
        let from_work = |value: f64| {
            if linear {
                ref_linear_to_srgb(value)
            } else {
                value
            }
        };

        let width = size.width as usize;
        let height = size.height as usize;
        let scale_f64 = f64::from(scale);
        let bb = paint.border_box();
        let raw_radii = paint
            .corners()
            .radii()
            .map(|corner| [f64::from(corner[0]), f64::from(corner[1])]);
        let norm_radii = ref_normalise_radii(f64::from(bb.width), f64::from(bb.height), raw_radii);
        let border = RefRect {
            rect: [
                f64::from(bb.x) * scale_f64,
                f64::from(bb.y) * scale_f64,
                (f64::from(bb.x) + f64::from(bb.width)) * scale_f64,
                (f64::from(bb.y) + f64::from(bb.height)) * scale_f64,
            ],
            radii: norm_radii.map(|corner| [corner[0] * scale_f64, corner[1] * scale_f64]),
        };

        let is_inset = paint.mode() == ShadowMode::Inset;
        let pixel_count = width * height;
        let mut box_cov = vec![0.0_f64; pixel_count];
        for row in 0..height {
            for col in 0..width {
                box_cov[row * width + col] =
                    ref_cell_coverage(&border, col as f64 + 0.5, row as f64 + 0.5, 0.5, 64);
            }
        }

        let mut layers: Vec<([f64; 4], Option<Vec<f64>>)> = Vec::new();
        for shadow in paint.shadows().shadows().iter().rev() {
            let color = shadow.color();
            if shadow.is_inset() != is_inset || !color.a.is_finite() || color.a <= 0.0 {
                continue;
            }
            let offset = [
                f64::from(shadow.offset().x) * scale_f64,
                f64::from(shadow.offset().y) * scale_f64,
            ];
            let spread = f64::from(shadow.spread()) * scale_f64;
            // W3C CSS Backgrounds 3 §7.1: Gaussian standard deviation is half
            // the CSS blur radius.
            let blur_radius = f64::from(shadow.blur_radius());
            let sigma = if blur_radius.is_finite() && blur_radius > 0.0 {
                0.5 * blur_radius * scale_f64
            } else {
                0.0
            };
            let work_color = [
                to_work(f64::from(color.r)),
                to_work(f64::from(color.g)),
                to_work(f64::from(color.b)),
                f64::from(color.a),
            ];
            let shape = ref_spread_shape(&border, offset, spread, is_inset);
            let grid = shape.map(|sh| ref_convolve_shape_grid(&sh, width, height, sigma));
            layers.push((work_color, grid));
        }

        let bg_a = f64::from(bg.a);
        let bg_pre = [
            to_work(f64::from(bg.r)) * bg_a,
            to_work(f64::from(bg.g)) * bg_a,
            to_work(f64::from(bg.b)) * bg_a,
            bg_a,
        ];

        let mut out = Vec::with_capacity(pixel_count * 4);
        for (idx, &cov) in box_cov.iter().enumerate() {
            let mask = if is_inset { cov } else { 1.0 - cov };
            let mut acc = [0.0_f64; 4];
            if mask > 0.0 {
                for (work_color, grid) in &layers {
                    let shadow_alpha = if is_inset {
                        match grid {
                            Some(g) => (1.0 - g[idx]).clamp(0.0, 1.0),
                            None => 1.0,
                        }
                    } else {
                        match grid {
                            Some(g) => g[idx].clamp(0.0, 1.0),
                            None => 0.0,
                        }
                    };
                    let src_a = (work_color[3] * shadow_alpha).clamp(0.0, 1.0);
                    if src_a > 0.0 {
                        let inv = 1.0 - src_a;
                        acc[0] = work_color[0] * src_a + acc[0] * inv;
                        acc[1] = work_color[1] * src_a + acc[1] * inv;
                        acc[2] = work_color[2] * src_a + acc[2] * inv;
                        acc[3] = src_a + acc[3] * inv;
                    }
                }
                for ch in &mut acc {
                    *ch *= mask;
                }
            }

            let inv_s = 1.0 - acc[3];
            let out_pre = [
                (acc[0] + bg_pre[0] * inv_s).clamp(0.0, 1.0),
                (acc[1] + bg_pre[1] * inv_s).clamp(0.0, 1.0),
                (acc[2] + bg_pre[2] * inv_s).clamp(0.0, 1.0),
                (acc[3] + bg_pre[3] * inv_s).clamp(0.0, 1.0),
            ];
            out.extend_from_slice(&[
                (from_work(out_pre[0]) * 255.0).round().clamp(0.0, 255.0) as u8,
                (from_work(out_pre[1]) * 255.0).round().clamp(0.0, 255.0) as u8,
                (from_work(out_pre[2]) * 255.0).round().clamp(0.0, 255.0) as u8,
                (out_pre[3] * 255.0).round().clamp(0.0, 255.0) as u8,
            ]);
        }
        out
    }

    fn max_channel_diff(a: &[u8], b: &[u8]) -> u8 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| x.abs_diff(y))
            .max()
            .unwrap_or(0)
    }

    #[allow(clippy::too_many_lines)]
    fn shadow_test_cases() -> Vec<(&'static str, ShadowPaint, Color)> {
        let box_rect = Rectangle::new(Point::new(24.0, 24.0), Size::new(48.0, 48.0));
        let round = Corners::from(12.0);
        let white = Color::WHITE;
        let warm_bg = Color::from_rgb8(240, 232, 220);

        vec![
            (
                "outer blurred rounded",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::new(4.0, 6.0), Color::from_rgba(0.0, 0.0, 0.0, 0.5))
                            .with_blur_radius(10.0),
                    ),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_corners(round)
                .with_dither(false),
                white,
            ),
            (
                "inset blurred rounded",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::new(3.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.6))
                            .with_blur_radius(8.0)
                            .inset(),
                    ),
                    box_rect,
                    ShadowMode::Inset,
                )
                .with_corners(round)
                .with_dither(false),
                white,
            ),
            (
                "outer positive spread",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::ZERO, Color::from_rgba(0.1, 0.2, 0.7, 0.75))
                            .with_blur_radius(6.0)
                            .with_spread(6.0),
                    ),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_corners(round)
                .with_dither(false),
                warm_bg,
            ),
            (
                "outer negative spread offset",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(
                            Vector::new(10.0, 8.0),
                            Color::from_rgba(0.0, 0.0, 0.0, 0.8),
                        )
                        .with_blur_radius(4.0)
                        .with_spread(-6.0),
                    ),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_corners(round)
                .with_dither(false),
                white,
            ),
            (
                "outer collapsed negative spread",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::new(6.0, 6.0), Color::BLACK)
                            .with_blur_radius(6.0)
                            .with_spread(-30.0),
                    ),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_corners(round)
                .with_dither(false),
                white,
            ),
            (
                "inset collapsed solid fill",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::ZERO, Color::from_rgba(0.2, 0.5, 0.8, 0.5))
                            .with_blur_radius(8.0)
                            .with_spread(30.0)
                            .inset(),
                    ),
                    box_rect,
                    ShadowMode::Inset,
                )
                .with_corners(round)
                .with_dither(false),
                white,
            ),
            (
                "multiple sharp square outer CSS front-to-back order",
                ShadowPaint::new(
                    BoxShadowList::new([
                        BoxShadow::new(Vector::new(8.0, 0.0), Color::from_rgb8(220, 30, 30))
                            .with_spread(4.0),
                        BoxShadow::new(Vector::new(8.0, 0.0), Color::from_rgb8(30, 60, 220))
                            .with_spread(10.0),
                    ]),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_dither(false),
                white,
            ),
            (
                "multiple outer CSS front-to-back order",
                ShadowPaint::new(
                    BoxShadowList::new([
                        // First in list: red, paints ON TOP of blue.
                        BoxShadow::new(Vector::new(8.0, 0.0), Color::from_rgb8(220, 30, 30))
                            .with_spread(4.0),
                        // Second in list: blue, wider spread underneath red.
                        BoxShadow::new(Vector::new(8.0, 0.0), Color::from_rgb8(30, 60, 220))
                            .with_spread(10.0),
                    ]),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_corners(round)
                .with_dither(false),
                white,
            ),
            (
                "multiple inset CSS front-to-back order",
                ShadowPaint::new(
                    BoxShadowList::new([
                        BoxShadow::new(Vector::new(10.0, 10.0), Color::from_rgb8(220, 30, 30))
                            .inset(),
                        BoxShadow::new(Vector::new(18.0, 18.0), Color::from_rgb8(30, 60, 220))
                            .inset(),
                    ]),
                    box_rect,
                    ShadowMode::Inset,
                )
                .with_corners(round)
                .with_dither(false),
                white,
            ),
            (
                "outer knockout preserves interior background",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::ZERO, Color::from_rgba(0.0, 0.0, 0.0, 0.9))
                            .with_blur_radius(12.0)
                            .with_spread(8.0),
                    ),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_corners(round)
                .with_dither(false),
                Color::from_rgb8(100, 180, 220),
            ),
            (
                "twelve outer shadows (no 8-shadow cap)",
                ShadowPaint::new(
                    BoxShadowList::new((0..12).map(|i| {
                        BoxShadow::new(
                            Vector::new((i as f32 - 5.0) * 1.5, (i as f32) * 1.0),
                            Color::from_rgba(0.0, 0.0, 0.0, 0.12),
                        )
                        .with_blur_radius(4.0)
                    })),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_corners(round)
                .with_dither(false),
                white,
            ),
        ]
    }

    #[cfg(feature = "tiny-skia")]
    fn render_shadow_cpu(paint: &ShadowPaint, size: Size<u32>, scale: f32, bg: Color) -> Vec<u8> {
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
        let cache = ShadowCache::default();
        renderer.draw_box_shadow(paint, &cache);
        renderer.screenshot_frame(target, bg).expect("screenshot")
    }

    #[cfg(feature = "wgpu")]
    fn render_shadow_gpu(
        renderer: &mut crate::WgpuRenderer,
        paint: &ShadowPaint,
        size: Size<u32>,
        scale: f32,
        bg: Color,
    ) -> Vec<u8> {
        let target = FrameTarget::new(size, scale).expect("valid target");
        renderer.begin_frame(target).expect("begin_frame");
        let cache = ShadowCache::default();
        renderer.draw_box_shadow(paint, &cache);
        renderer.screenshot_frame(target, bg).expect("screenshot")
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn cpu_shadow_matches_exact_formula_and_css_order() {
        let size = Size::new(96, 96);
        for (label, paint, bg) in shadow_test_cases() {
            let pixels = render_shadow_cpu(&paint, size, 1.0, bg);
            let expected = reference_shadow_image(&paint, size, 1.0, bg, false);
            let diff = max_channel_diff(&pixels, &expected);
            assert!(
                diff <= 2,
                "{label}: CPU vs independent 2D Gaussian convolution reference max diff {diff} > 2"
            );
        }

        // Verify outer knockout: interior centre pixel (48, 48) is completely untouched.
        let box_rect = Rectangle::new(Point::new(24.0, 24.0), Size::new(48.0, 48.0));
        let bg = Color::from_rgb8(100, 180, 220);
        let paint = ShadowPaint::new(
            BoxShadowList::from(
                BoxShadow::new(Vector::ZERO, Color::BLACK)
                    .with_blur_radius(12.0)
                    .with_spread(8.0),
            ),
            box_rect,
            ShadowMode::Outer,
        )
        .with_dither(false);
        let pixels = render_shadow_cpu(&paint, size, 1.0, bg);
        let centre = &pixels[(48 * 96 + 48) * 4..(48 * 96 + 48) * 4 + 4];
        assert_eq!(centre, &[100, 180, 220, 255], "outer knockout failed");

        // Verify CSS front-to-back order: red (first) covers blue (second) at (78, 48).
        let multi = ShadowPaint::new(
            BoxShadowList::new([
                BoxShadow::new(Vector::new(8.0, 0.0), Color::from_rgb8(220, 30, 30))
                    .with_spread(4.0),
                BoxShadow::new(Vector::new(8.0, 0.0), Color::from_rgb8(30, 60, 220))
                    .with_spread(10.0),
            ]),
            box_rect,
            ShadowMode::Outer,
        )
        .with_dither(false);
        let pixels = render_shadow_cpu(&multi, size, 1.0, Color::WHITE);
        // Box right edge is 72; red extends to 72 + 8 + 4 = 84; blue extends to 72 + 8 + 10 = 90.
        let on_red = &pixels[(48 * 96 + 78) * 4..(48 * 96 + 78) * 4 + 4];
        let on_blue = &pixels[(48 * 96 + 87) * 4..(48 * 96 + 87) * 4 + 4];
        assert_eq!(on_red, &[220, 30, 30, 255], "first shadow must be on top");
        assert_eq!(
            on_blue,
            &[30, 60, 220, 255],
            "second shadow shows beyond first"
        );

        // Verify `with_clip` restricts the shadow to the clip rectangle.
        let clipped = multi.with_clip(Rectangle::new(Point::new(0.0, 0.0), Size::new(82.0, 96.0)));
        let clipped_pixels = render_shadow_cpu(&clipped, size, 1.0, Color::WHITE);
        let inside_clip = &clipped_pixels[(48 * 96 + 78) * 4..(48 * 96 + 78) * 4 + 4];
        let outside_clip = &clipped_pixels[(48 * 96 + 87) * 4..(48 * 96 + 87) * 4 + 4];
        assert_eq!(inside_clip, &[220, 30, 30, 255], "inside clip draws shadow");
        assert_eq!(
            outside_clip,
            &[255, 255, 255, 255],
            "outside clip stays background"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn cpu_shadow_cache_reuses_strips_and_display_list_replays() {
        let size = Size::new(64, 64);
        let box_rect = Rectangle::new(Point::new(16.0, 16.0), Size::new(32.0, 32.0));
        let paint = ShadowPaint::new(
            BoxShadowList::from(
                BoxShadow::new(Vector::new(2.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.5))
                    .with_blur_radius(6.0),
            ),
            box_rect,
            ShadowMode::Outer,
        )
        .with_corners(Corners::from(8.0))
        .with_dither(false);

        // Cache hit on identical key returns the same handle(s).
        let cache = ShadowCache::default();
        let device = paint.device(1.0, [0.0, 0.0]).expect("drawable");
        let first = cache.strips(&paint, device, device.pixels);
        let second = cache.strips(&paint, device, device.pixels);
        assert_eq!(first.len(), second.len());
        assert_eq!(
            first[0].0.id(),
            second[0].0.id(),
            "idle frame must hit cache"
        );

        // Display list capture & replay produces identical pixels.
        let mut renderer = iced_test::futures::futures::executor::block_on(
            <crate::TinySkiaRenderer as Headless>::new(
                Font::DEFAULT,
                Pixels(16.0),
                Some("tiny-skia"),
            ),
        )
        .expect("tiny-skia renderer");
        let target = FrameTarget::new(size, 1.0).expect("valid target");
        let direct = render_shadow_cpu(&paint, size, 1.0, Color::WHITE);
        renderer.begin_frame(target).expect("begin_frame");
        let list = renderer.capture(|r| {
            r.draw_box_shadow(&paint, &cache);
        });
        assert!(list.is_replayable());
        assert!(renderer.replay(&list));
        let replayed = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("shot");
        assert_eq!(replayed, direct);
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn unbounded_shadow_draw_is_counted_and_skipped() {
        let mut renderer = iced_test::futures::futures::executor::block_on(
            <crate::TinySkiaRenderer as Headless>::new(
                Font::DEFAULT,
                Pixels(16.0),
                Some("tiny-skia"),
            ),
        )
        .expect("tiny-skia renderer");
        let paint = ShadowPaint::new(
            BoxShadowList::from(BoxShadow::new(Vector::new(2.0, 2.0), Color::BLACK)),
            Rectangle::new(Point::new(10.0, 10.0), Size::new(20.0, 20.0)),
            ShadowMode::Outer,
        );
        let cache = ShadowCache::default();
        let before = crate::testing::unbounded_rasters();
        renderer.draw_box_shadow(&paint, &cache);
        assert_eq!(crate::testing::unbounded_rasters(), before + 1);
    }

    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_shadow_matches_exact_formula_and_cpu() {
        let mut gpu = iced_test::futures::futures::executor::block_on(
            <crate::WgpuRenderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let size = Size::new(96, 96);
        let linear = iced_graphics::color::GAMMA_CORRECTION;

        for (label, paint, bg) in shadow_test_cases() {
            let gpu_pixels = render_shadow_gpu(&mut gpu, &paint, size, 1.0, bg);
            let expected_gpu = reference_shadow_image(&paint, size, 1.0, bg, linear);
            let ref_diff = max_channel_diff(&gpu_pixels, &expected_gpu);
            assert!(
                ref_diff <= 2,
                "{label} (linear={linear}): GPU vs independent 2D Gaussian convolution reference max diff {ref_diff} > 2"
            );

            // Under `web-colors` (`!GAMMA_CORRECTION`), both backends blend in
            // encoded sRGB, so GPU and CPU must match on EVERY pixel of EVERY
            // case within <= 2 levels! Under default gamma correction, integer
            // sharp square shadows and collapsed shadows have no fractional
            // blending and match CPU identically on every pixel, while blurred
            // and anti-aliased rounded shadows intentionally blend in linear
            // light on wgpu vs encoded sRGB on tiny-skia (already verified
            // against `expected_gpu` above).
            if !linear || label.contains("sharp square") || label.contains("collapsed negative") {
                let cpu_pixels = render_shadow_cpu(&paint, size, 1.0, bg);
                let cross_diff = max_channel_diff(&gpu_pixels, &cpu_pixels);
                assert!(
                    cross_diff <= 2,
                    "{label} (linear={linear}): GPU vs CPU max diff {cross_diff} > 2"
                );
            }
        }
    }

    #[cfg(feature = "tiny-skia")]
    fn render_element_cpu(element: crate::Element<'_, ()>, size: Size<u32>, bg: Color) -> Vec<u8> {
        use iced_core::{Event, Theme, clipboard, mouse, renderer, window};
        use iced_runtime::user_interface::{self, UserInterface};

        let mut renderer = crate::testing::headless_tiny_skia();
        let logical = Size::new(size.width as f32, size.height as f32);
        let mut ui = UserInterface::build(
            element,
            logical,
            user_interface::Cache::default(),
            &mut renderer,
        );
        let mut messages = Vec::new();
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(
                iced_core::time::Instant::now(),
            ))],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard::Null,
            &mut messages,
        );
        let target = FrameTarget::new(size, 1.0).expect("valid target");
        renderer.begin_frame(target).expect("begin_frame");
        ui.draw(
            &mut renderer,
            &Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        renderer.screenshot_frame(target, bg).expect("screenshot")
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn layer_box_shadow_and_text_shadow_smoke_cpu() {
        use crate::shadow::{BoxShadow, BoxShadowList, TextShadow, TextShadowList};
        use crate::{TextureCache, layer, stack};
        use iced::widget::{container, space};
        use iced_animate::filter::{Filter, FilterList};
        use iced_animate::transform::TransformList;
        use iced_core::{Degrees, Length, Theme};

        let size = Size::new(128, 128);
        let bg = Color::WHITE;
        let card = || {
            container(
                space()
                    .width(Length::Fixed(40.0))
                    .height(Length::Fixed(40.0)),
            )
            .style(|_theme: &Theme| container::Style {
                background: Some(Color::from_rgb8(240, 240, 240).into()),
                ..Default::default()
            })
        };

        // 1. Direct fast path: outer + inset box shadow.
        let direct_cache = TextureCache::new();
        let direct_shadow = BoxShadowList::new([
            BoxShadow::new(Vector::new(8.0, 0.0), Color::from_rgb8(220, 30, 30)).with_spread(4.0),
            BoxShadow::new(Vector::new(6.0, 6.0), Color::from_rgb8(30, 60, 220)).inset(),
        ]);
        let direct_el: crate::Element<'_, ()> =
            container(layer(card()).cache(direct_cache).box_shadow(direct_shadow))
                .padding(32)
                .into();
        let pixels = render_element_cpu(direct_el, size, bg);
        // Box sits at (32..72, 32..72). Outer red shadow reaches x=84; pixel (78, 52) is red.
        let outer_px = &pixels[(52 * 128 + 78) * 4..(52 * 128 + 78) * 4 + 4];
        assert_eq!(
            outer_px,
            &[220, 30, 30, 255],
            "outer box shadow on direct path"
        );
        // Inset blue shadow covers top-left interior (34, 34).
        let inset_px = &pixels[(34 * 128 + 34) * 4..(34 * 128 + 34) * 4 + 4];
        assert_eq!(
            inset_px,
            &[30, 60, 220, 255],
            "inset box shadow on direct path"
        );

        // 2. Surface path: rotated + opacity + rounded corners with members.
        let surface_el: crate::Element<'_, ()> = container(
            layer(stack![card(), layer(space().width(20).height(20))])
                .border_radius(10.0)
                .opacity(0.8)
                .transform(TransformList::new().rotate(Degrees(15.0)))
                .box_shadow(
                    BoxShadow::new(Vector::new(6.0, 6.0), Color::from_rgba(0.0, 0.0, 0.0, 0.6))
                        .with_blur_radius(8.0),
                ),
        )
        .padding(32)
        .into();
        let surface_pixels = render_element_cpu(surface_el, size, bg);
        assert!(
            surface_pixels
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] < 200 && px[3] == 255),
            "surface-path box shadow must paint visible darkened pixels"
        );

        // 3. Text shadow matches equivalent Filter::DropShadow pixel-for-pixel.
        let ts = TextShadow::new(Vector::new(5.0, 4.0), Color::from_rgb8(20, 40, 180))
            .with_blur_radius(6.0);
        let text_shadow_el: crate::Element<'_, ()> =
            container(layer(card()).text_shadow(TextShadowList::from(ts)))
                .padding(32)
                .into();
        let drop_shadow_el: crate::Element<'_, ()> = container(
            layer(card()).filter(FilterList::from(Filter::DropShadow(ts.to_drop_shadow()))),
        )
        .padding(32)
        .into();
        let ts_pixels = render_element_cpu(text_shadow_el, size, bg);
        let ds_pixels = render_element_cpu(drop_shadow_el, size, bg);
        assert_eq!(
            ts_pixels, ds_pixels,
            "single text_shadow must match Filter::DropShadow exactly"
        );

        // 4. Combined box_shadow + text_shadow + filter renders cleanly.
        let combined_el: crate::Element<'_, ()> = container(
            layer(card())
                .border_radius(8.0)
                .box_shadow(
                    BoxShadow::new(Vector::new(4.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.5))
                        .with_blur_radius(6.0),
                )
                .text_shadow(ts)
                .filter(FilterList::from(Filter::Opacity(0.9))),
        )
        .padding(32)
        .into();
        let combined_pixels = render_element_cpu(combined_el, size, bg);
        assert!(
            combined_pixels
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| *px != [255, 255, 255, 255]),
            "combined box_shadow + text_shadow + filter must render"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn layer_ink_overflow_and_shadow_hit_test_smoke_cpu() {
        use crate::shadow::BoxShadow;
        use crate::{Layer, TextureCache};
        use iced::widget::{button, container, space};
        use iced_core::{Length, Padding, Theme};

        let card = || {
            container(
                space()
                    .width(Length::Fixed(40.0))
                    .height(Length::Fixed(40.0)),
            )
            .style(|_theme: &Theme| container::Style {
                background: Some(Color::from_rgb8(240, 240, 240).into()),
                ..Default::default()
            })
        };

        // Shadows never capture clicks outside layout bounds.
        let cache = TextureCache::new();
        let make_button = |shadow: BoxShadow| {
            container(
                Layer::new(button("hit").on_press(()).width(40).height(40))
                    .cache(cache.clone())
                    .ink_overflow(Padding::new(10.0))
                    .box_shadow(shadow),
            )
            .padding(30)
        };
        let t0 = iced_core::time::Instant::now();
        let mut harness = crate::test_support::Harness::new(
            Size::new(160.0, 160.0),
            make_button(BoxShadow::new(Vector::new(20.0, 0.0), Color::BLACK).with_spread(10.0)),
        );
        harness.frame(t0);
        assert_eq!(cache.record_count(), 1);
        harness.click_at(Point::new(80.0, 50.0));
        assert!(
            harness.into_messages().is_empty(),
            "outer box shadow must never capture pointer clicks"
        );

        // Click inside the button (at x=50, y=50): MUST fire.
        let mut harness = crate::test_support::Harness::new(
            Size::new(160.0, 160.0),
            make_button(BoxShadow::new(Vector::new(20.0, 0.0), Color::BLACK).with_spread(10.0)),
        );
        harness.frame(t0);
        harness.click_at(Point::new(50.0, 50.0));
        assert_eq!(harness.into_messages().len(), 1);

        // Changing box_shadow on rebuild must NOT re-record `own_cache`.
        let anim_cache = TextureCache::new();
        let make_box = |shadow: BoxShadow| -> crate::Element<'_, ()> {
            container(
                Layer::new(card())
                    .cache(anim_cache.clone())
                    .ink_overflow(Padding::new(10.0))
                    .box_shadow(shadow),
            )
            .padding(30)
            .into()
        };
        let mut harness = crate::test_support::Harness::new(
            Size::new(160.0, 160.0),
            make_box(BoxShadow::new(Vector::new(10.0, 4.0), Color::BLACK).with_blur_radius(6.0)),
        );
        harness.frame(t0);
        assert_eq!(anim_cache.record_count(), 1);
        let mut harness = harness.rebuild(make_box(
            BoxShadow::new(Vector::new(18.0, 12.0), Color::from_rgb8(0, 120, 240))
                .with_blur_radius(12.0),
        ));
        harness.frame(t0);
        assert_eq!(
            anim_cache.record_count(),
            1,
            "changing box_shadow must not re-record own_cache"
        );
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn layer_box_shadow_and_text_shadow_smoke_gpu() {
        use crate::layer;
        use crate::shadow::{BoxShadow, BoxShadowList, TextShadow, TextShadowList};
        use iced::widget::{container, space};
        use iced_animate::transform::TransformList;
        use iced_core::{Degrees, Event, Length, Theme, clipboard, mouse, renderer, window};
        use iced_runtime::user_interface::{self, UserInterface};

        let mut renderer = iced_test::futures::futures::executor::block_on(
            <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let size = Size::new(128, 128);
        let logical = Size::new(128.0, 128.0);
        let card = container(
            space()
                .width(Length::Fixed(40.0))
                .height(Length::Fixed(40.0)),
        )
        .style(|_theme: &Theme| container::Style {
            background: Some(Color::from_rgb8(230, 230, 230).into()),
            ..Default::default()
        });
        let el: crate::Element<'_, ()> = container(
            layer(card)
                .border_radius(8.0)
                .transform(TransformList::new().rotate(Degrees(10.0)))
                .box_shadow(BoxShadowList::new([
                    BoxShadow::new(Vector::new(6.0, 6.0), Color::from_rgb8(200, 20, 20))
                        .with_blur_radius(8.0),
                    BoxShadow::new(Vector::new(2.0, 2.0), Color::from_rgb8(20, 40, 200))
                        .with_blur_radius(4.0)
                        .inset(),
                ]))
                .text_shadow(TextShadowList::from(
                    TextShadow::new(Vector::new(2.0, 3.0), Color::from_rgba(0.0, 0.0, 0.0, 0.5))
                        .with_blur_radius(4.0),
                )),
        )
        .padding(32)
        .into();
        let mut ui =
            UserInterface::build(el, logical, user_interface::Cache::default(), &mut renderer);
        let mut messages = Vec::new();
        let _ = ui.update(
            &[Event::Window(window::Event::RedrawRequested(
                iced_core::time::Instant::now(),
            ))],
            mouse::Cursor::Unavailable,
            &mut renderer,
            &mut clipboard::Null,
            &mut messages,
        );
        let target = FrameTarget::new(size, 1.0).expect("valid target");
        renderer.begin_frame(target).expect("begin_frame");
        ui.draw(
            &mut renderer,
            &Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        let pixels = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("shot");
        assert!(
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] > 180 && px[1] < 180),
            "GPU layer box_shadow + text_shadow must render visible shadow pixels"
        );
    }

    #[test]
    fn s1_s3_extreme_spread_and_blur_cpu_stays_consistent() {
        let box_rect = Rectangle::new(Point::new(16.0, 16.0), Size::new(16.0, 16.0));
        let scale = 3.0_f32;
        let sample_rect = [0, 0, 144, 144];

        // 1. Huge expanding outer spread at scale = 3.0 must NOT overflow
        //    `spread_dev` to `+inf` and collapse to 0.0 alpha outside the box.
        for spread in [2e38_f32, f32::MAX] {
            let paint = ShadowPaint::new(
                BoxShadowList::from(BoxShadow::new(Vector::ZERO, Color::BLACK).with_spread(spread)),
                box_rect,
                ShadowMode::Outer,
            )
            .with_dither(false);
            let dev = paint.device(scale, [0.0, 0.0]).expect("drawable");
            let px = dev.shade_rect(
                paint.shadows(),
                sample_rect,
                Encoding::Srgb,
                dither::Storage::AsComputed,
            );
            // (10, 10) is well outside [48..96, 48..96].
            assert_eq!(
                px[10 * 144 + 10],
                [0, 0, 0, 255],
                "outer huge spread={spread:e} at scale={scale} must paint solid outside border box"
            );
            // (72, 72) is inside border box -> knocked out.
            assert_eq!(
                px[72 * 144 + 72],
                [0, 0, 0, 0],
                "outer huge spread={spread:e} must still knock out border box"
            );
        }

        // 2. Huge shrinking outer spread at scale = 3.0 must collapse to 0 alpha
        //    (not fall back to spread = 0 and draw a blurred shadow!).
        let shrink_outer = ShadowPaint::new(
            BoxShadowList::from(
                BoxShadow::new(Vector::ZERO, Color::BLACK)
                    .with_blur_radius(10.0)
                    .with_spread(-2e38),
            ),
            box_rect,
            ShadowMode::Outer,
        )
        .with_dither(false);
        assert!(
            shrink_outer.device(scale, [0.0, 0.0]).is_none()
                || shrink_outer
                    .device(scale, [0.0, 0.0])
                    .unwrap()
                    .shade_rect(
                        shrink_outer.shadows(),
                        sample_rect,
                        Encoding::Srgb,
                        dither::Storage::AsComputed,
                    )
                    .iter()
                    .all(|&p| p[3] == 0),
            "outer shrinking spread=-2e38 must collapse to transparent"
        );

        // 3. Huge expanding inset cutout (spread = -2e38) at scale = 3.0 must
        //    yield 0 alpha everywhere inside the border box (not spread = 0).
        let expand_inset = ShadowPaint::new(
            BoxShadowList::from(
                BoxShadow::new(Vector::ZERO, Color::BLACK)
                    .with_blur_radius(10.0)
                    .with_spread(-2e38)
                    .inset(),
            ),
            box_rect,
            ShadowMode::Inset,
        )
        .with_dither(false);
        let dev = expand_inset.device(scale, [0.0, 0.0]).expect("drawable");
        let px = dev.shade_rect(
            expand_inset.shadows(),
            sample_rect,
            Encoding::Srgb,
            dither::Storage::AsComputed,
        );
        assert!(
            px.iter().all(|&p| p[3] == 0),
            "inset spread=-2e38 must produce 0 alpha everywhere, got max alpha {}",
            px.iter().map(|p| p[3]).max().unwrap_or(0)
        );

        // 4. Huge blur (`f32::MAX`) + huge spread (`f32::MAX`) at scale = 3.0
        //    must match `scale = 1.0` (both clamped to the same finite limit,
        //    not collapsing to 0 when `sigma` overflows `f32`).
        let both_max = ShadowPaint::new(
            BoxShadowList::from(
                BoxShadow::new(Vector::ZERO, Color::BLACK)
                    .with_blur_radius(f32::MAX)
                    .with_spread(f32::MAX),
            ),
            box_rect,
            ShadowMode::Outer,
        )
        .with_dither(false);
        let dev3 = both_max.device(scale, [0.0, 0.0]).expect("drawable");
        let px3 = dev3.shade_rect(
            both_max.shadows(),
            [0, 0, 16, 16],
            Encoding::Srgb,
            dither::Storage::AsComputed,
        );
        assert!(
            px3[0][3] > 100,
            "outer spread=MAX, blur=MAX at scale=3.0 must match clamped finite evaluation (alpha ~119), got {}",
            px3[0][3]
        );
    }

    #[cfg(all(feature = "tiny-skia", feature = "wgpu"))]
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)]
    fn s1_s3_extreme_spread_and_blur_cpu_gpu_parity() {
        let mut gpu = iced_test::futures::futures::executor::block_on(
            <crate::WgpuRenderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let box_rect = Rectangle::new(Point::new(10.0, 10.0), Size::new(12.0, 12.0));
        let size = Size::new(96, 96);
        let scale = 3.0_f32;
        let cases = [
            (
                "outer spread=2e38 sharp",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::ZERO, Color::BLACK).with_spread(2e38),
                    ),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_dither(false),
            ),
            (
                "outer spread=MAX blur=MAX",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::ZERO, Color::BLACK)
                            .with_spread(f32::MAX)
                            .with_blur_radius(f32::MAX),
                    ),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_dither(false),
            ),
            (
                "outer spread=0 blur=MAX",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::ZERO, Color::BLACK).with_blur_radius(f32::MAX),
                    ),
                    box_rect,
                    ShadowMode::Outer,
                )
                .with_dither(false),
            ),
            (
                "inset spread=-2e38 blur=10",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::ZERO, Color::BLACK)
                            .with_spread(-2e38)
                            .with_blur_radius(10.0)
                            .inset(),
                    ),
                    box_rect,
                    ShadowMode::Inset,
                )
                .with_dither(false),
            ),
            (
                "inset spread=0 blur=MAX",
                ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::ZERO, Color::BLACK)
                            .with_blur_radius(f32::MAX)
                            .inset(),
                    ),
                    box_rect,
                    ShadowMode::Inset,
                )
                .with_dither(false),
            ),
        ];
        for (label, paint) in cases {
            let gpu_px = render_shadow_gpu(&mut gpu, &paint, size, scale, Color::WHITE);
            let cpu_px = if iced_graphics::color::GAMMA_CORRECTION {
                // Under linear blending, compare GPU output directly against CPU
                // `Device::shade_rect` evaluated in `Encoding::Linear` and
                // composited over opaque white.
                let dev = paint.device(scale, [0.0, 0.0]);
                let raw = match dev {
                    Some(d) => d.shade_rect(
                        paint.shadows(),
                        [0, 0, size.width.cast_signed(), size.height.cast_signed()],
                        Encoding::Linear,
                        dither::Storage::AsComputed,
                    ),
                    None => vec![[0; 4]; (size.width * size.height) as usize],
                };
                let mut out = Vec::with_capacity(raw.len() * 4);
                for [r, g, b, a] in raw {
                    let al = f32::from(a) / 255.0;
                    let inv = 1.0 - al;
                    let comp = |c: u8| {
                        let lin = (f64::from(c) / 255.0 + f64::from(inv)).clamp(0.0, 1.0);
                        (ref_linear_to_srgb(lin) * 255.0).round().clamp(0.0, 255.0) as u8
                    };
                    out.extend_from_slice(&[comp(r), comp(g), comp(b), 255]);
                }
                out
            } else {
                render_shadow_cpu(&paint, size, scale, Color::WHITE)
            };
            let diff = max_channel_diff(&cpu_px, &gpu_px);
            assert!(diff <= 2, "{label}: CPU vs GPU max channel diff {diff} > 2");
        }
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn s9_huge_ink_overflow_does_not_blank_live_or_cached_layers() {
        use crate::Layer;
        use iced::widget::{container, space};
        use iced_core::{Length, Padding, Theme};

        let red_card = || {
            container(
                space()
                    .width(Length::Fixed(40.0))
                    .height(Length::Fixed(40.0)),
            )
            .style(|_theme: &Theme| container::Style {
                background: Some(Color::from_rgb8(220, 20, 20).into()),
                ..Default::default()
            })
        };

        let t0 = iced_core::time::Instant::now();
        for (label, padding) in [
            ("f32::MAX", Padding::new(f32::MAX)),
            ("2e38", Padding::new(2e38)),
        ] {
            for live in [true, false] {
                let mut l = Layer::new(red_card()).ink_overflow(padding);
                if live {
                    l = l.live_at_rest(true);
                }
                let el: crate::Element<'_, ()> = container(l).padding(40).into();
                let mut harness = crate::test_support::Harness::new(Size::new(120.0, 120.0), el);
                harness.frame(t0);
                let shot = harness.screenshot(1.0);
                let px = shot.pixel(60, 60);
                assert!(
                    px[0] > 180 && px[1] < 60 && px[2] < 60,
                    "ink_overflow({label}) live_at_rest={live} blanked layer content: centre pixel = {px:?}"
                );
            }
        }
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn s10_ink_overflow_with_box_and_text_shadows_renders_unclipped() {
        use crate::Layer;
        use crate::shadow::{BoxShadow, TextShadow};
        use iced::widget::{container, space};
        use iced_core::{Length, Padding, Theme};

        let box_el: crate::Element<'_, ()> = container(
            Layer::new(
                container(
                    space()
                        .width(Length::Fixed(40.0))
                        .height(Length::Fixed(40.0)),
                )
                .style(|_theme: &Theme| container::Style {
                    background: Some(Color::from_rgb8(200, 200, 200).into()),
                    ..Default::default()
                }),
            )
            .ink_overflow(Padding::new(20.0))
            .box_shadow(BoxShadow::new(
                Vector::new(30.0, 0.0),
                Color::from_rgb8(220, 0, 0),
            )),
        )
        .padding(40)
        .into();
        let t0 = iced_core::time::Instant::now();
        let mut harness = crate::test_support::Harness::new(Size::new(160.0, 120.0), box_el);
        harness.frame(t0);
        let shot = harness.screenshot(1.0);
        // Content is at [40..80, 40..80]; box shadow extends to [70..110, 40..80].
        // Sample at (105, 60) which is beyond ink_overflow (80 + 20 = 100).
        let px = shot.pixel(105, 60);
        assert!(
            px[0] > 180 && px[1] < 40 && px[2] < 40,
            "outer box shadow beyond ink_overflow must render unclipped at (105, 60), got {px:?}"
        );

        let text_el: crate::Element<'_, ()> = container(
            Layer::new(
                container(
                    space()
                        .width(Length::Fixed(40.0))
                        .height(Length::Fixed(40.0)),
                )
                .style(|_theme: &Theme| container::Style {
                    background: Some(Color::from_rgb8(200, 200, 200).into()),
                    ..Default::default()
                }),
            )
            .ink_overflow(Padding::new(20.0))
            .text_shadow(TextShadow::new(
                Vector::new(15.0, 0.0),
                Color::from_rgb8(0, 0, 220),
            )),
        )
        .padding(40)
        .into();
        let mut harness = crate::test_support::Harness::new(Size::new(160.0, 120.0), text_el);
        harness.frame(t0);
        let shot = harness.screenshot(1.0);
        // Content is at [40..80, 40..80]; text shadow extends to [55..95, 40..80].
        let px = shot.pixel(90, 60);
        assert!(
            px[2] > 180 && px[0] < 40 && px[1] < 40,
            "text shadow with ink_overflow must render unclipped at (90, 60), got {px:?}"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn s11_named_snapshot_source_includes_outer_inset_and_text_shadows() {
        use crate::effect::{Backdrop, Mapping};
        use crate::shadow::{BoxShadow, BoxShadowList, TextShadow};
        use crate::{Layer, TextureCache};
        use iced::widget::{container, row, space};
        use iced_animate::filter::{Filter, FilterList};
        use iced_core::{Length, Theme};

        let source = TextureCache::new();
        // Source box is at local [0..40, 0..40] (placed at [20..60, 20..60] in row's left half).
        // Content is a 20x20 white square at top-left [0..20, 0..20] inside the 40x40 layer
        // so:
        // - outer box_shadow (offset +16, 0, red) paints at local [40..56, 0..40]
        // - inset box_shadow (offset +12, 0, green) paints at local [0..12, 0..40]
        // - text_shadow (offset 0, +24, blue) paints at local [0..20, 24..44] (bottom-left)
        let make_scene = || -> crate::Element<'_, ()> {
            let src_content = container(
                container(
                    space()
                        .width(Length::Fixed(20.0))
                        .height(Length::Fixed(20.0)),
                )
                .style(|_theme: &Theme| container::Style {
                    background: Some(Color::from_rgb8(240, 240, 240).into()),
                    ..Default::default()
                }),
            )
            .width(Length::Fixed(40.0))
            .height(Length::Fixed(40.0));

            let src_layer = container(
                Layer::new(src_content)
                    .cache(source.clone())
                    .box_shadow(BoxShadowList::new([
                        BoxShadow::new(Vector::new(16.0, 0.0), Color::from_rgb8(220, 0, 0)),
                        BoxShadow::new(Vector::new(12.0, 0.0), Color::from_rgb8(0, 200, 0)).inset(),
                    ]))
                    .text_shadow(TextShadow::new(
                        Vector::new(0.0, 24.0),
                        Color::from_rgb8(0, 0, 220),
                    )),
            )
            .padding(20)
            .width(Length::Fixed(100.0))
            .height(Length::Fixed(100.0));

            // Reader pane of size 100x100 on the right, placing source `(0, 0)` at
            // pane-local `(20, 20)` so source-local `(x, y)` appears at window `(120 + x, 20 + y)`.
            let mapping = Mapping::with_translation(Vector::new(20.0, 20.0));
            let reader_layer = Layer::new(
                space()
                    .width(Length::Fixed(100.0))
                    .height(Length::Fixed(100.0)),
            )
            .backdrop(Backdrop::of(source.clone()).mapping(mapping))
            .backdrop_filter(FilterList::new([Filter::Invert(0.0)]));

            row![src_layer, reader_layer].into()
        };

        let t0 = iced_core::time::Instant::now();
        let mut harness = crate::test_support::Harness::new(Size::new(200.0, 100.0), make_scene());
        // Frame 1 draws and hits the frame boundary (`screenshot`) to publish
        // the named snapshot; frame 2 reads the published snapshot.
        harness.redraw(t0);
        let _ = harness.screenshot(1.0);
        let mut harness = harness.rebuild(make_scene());
        harness.redraw(t0);
        let shot = harness.screenshot(1.0);

        // Sanity check: the source's own 20x20 square at local (15, 10) -> window (135, 30)
        // is present in the snapshot (not pure background white [255, 255, 255]).
        let own_px = shot.pixel(135, 30);
        assert!(
            own_px[0] >= 230 && own_px[0] <= 248 && own_px[1] >= 230 && own_px[1] <= 248,
            "named snapshot must contain source own plane at (135, 30), got {own_px:?}"
        );

        // Outer box shadow at source-local (48, 20) -> window (168, 40): red!
        let outer_px = shot.pixel(168, 40);
        assert!(
            outer_px[0] > 180 && outer_px[1] < 40 && outer_px[2] < 40,
            "named snapshot must include source outer box_shadow at (168, 40), got {outer_px:?}"
        );

        // Inset box shadow at source-local (6, 10) -> window (126, 30): green!
        let inset_px = shot.pixel(126, 30);
        assert!(
            inset_px[1] > 160 && inset_px[0] < 40 && inset_px[2] < 40,
            "named snapshot must include source inset box_shadow at (126, 30), got {inset_px:?}"
        );

        // Text shadow at source-local (15, 32) -> window (135, 52): blue!
        // (x=15 avoids inset shadow [0..12], y=32 is inside [24..44] and outside content [0..20]).
        let text_px = shot.pixel(135, 52);
        assert!(
            text_px[2] > 180 && text_px[0] < 40 && text_px[1] < 40,
            "named snapshot must include source text_shadow at (135, 52), got {text_px:?}"
        );
    }

    struct R2Case {
        label: &'static str,
        paint: ShadowPaint,
        px: (i32, i32),
        want: [u8; 4],
    }

    fn r2_trigger_cases() -> [R2Case; 3] {
        [
            R2Case {
                label: "outer offset=1e35 spread=2e35",
                paint: ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::new(1e35, 0.0), Color::BLACK).with_spread(2e35),
                    ),
                    Rectangle::new(Point::new(16.0, 16.0), Size::new(16.0, 16.0)),
                    ShadowMode::Outer,
                )
                .with_dither(false),
                px: (8, 24),
                want: [0, 0, 0, 255],
            },
            R2Case {
                label: "inset offset=2e35 spread=-1.5e35",
                paint: ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::new(2e35, 0.0), Color::BLACK)
                            .with_spread(-1.5e35)
                            .inset(),
                    ),
                    Rectangle::new(Point::new(16.0, 16.0), Size::new(16.0, 16.0)),
                    ShadowMode::Inset,
                )
                .with_dither(false),
                px: (24, 24),
                want: [0, 0, 0, 255],
            },
            R2Case {
                label: "inset huge box -2e35..2e35 spread=1.5e35",
                paint: ShadowPaint::new(
                    BoxShadowList::from(
                        BoxShadow::new(Vector::ZERO, Color::BLACK)
                            .with_spread(1.5e35)
                            .inset(),
                    ),
                    Rectangle::new(Point::new(-2e35, -2e35), Size::new(4e35, 4e35)),
                    ShadowMode::Inset,
                )
                .with_dither(false),
                px: (0, 0),
                want: [0, 0, 0, 0],
            },
        ]
    }

    #[test]
    fn r2_extreme_offset_spread_border_box_cpu() {
        for R2Case {
            label,
            paint,
            px: (px, py),
            want,
        } in r2_trigger_cases()
        {
            let dev = paint
                .device(1.0, [0.0, 0.0])
                .unwrap_or_else(|| panic!("{label}: paint must produce a Device"));
            let out = dev.shade_rect(
                paint.shadows(),
                [px, py, px + 1, py + 1],
                Encoding::Srgb,
                dither::Storage::AsComputed,
            );
            assert_eq!(
                out[0], want,
                "{label}: CPU pixel ({px}, {py}) expected {want:?}, got {:?}",
                out[0]
            );
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn r2_extreme_offset_spread_border_box_gpu() {
        let mut gpu = iced_test::futures::futures::executor::block_on(
            <crate::WgpuRenderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let size = Size::new(48, 48);
        for R2Case {
            label,
            paint,
            px: (px, py),
            want: want_alpha_px,
        } in r2_trigger_cases()
        {
            let gpu_px = render_shadow_gpu(&mut gpu, &paint, size, 1.0, Color::WHITE);
            let idx = (py as usize * size.width as usize + px as usize) * 4;
            let got = [
                gpu_px[idx],
                gpu_px[idx + 1],
                gpu_px[idx + 2],
                gpu_px[idx + 3],
            ];
            let expected = if want_alpha_px[3] == 255 {
                [0, 0, 0, 255]
            } else {
                [255, 255, 255, 255]
            };
            assert_eq!(
                got, expected,
                "{label}: GPU pixel ({px}, {py}) over white expected {expected:?}, got {got:?}"
            );
        }
    }

    #[cfg(feature = "tiny-skia")]
    fn non_white_bbox(shot: &[u8], width: u32, height: u32) -> Option<[u32; 4]> {
        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0_u32;
        let mut max_y = 0_u32;
        for y in 0..height {
            for x in 0..width {
                let idx = (y as usize * width as usize + x as usize) * 4;
                if shot[idx] < 240 || shot[idx + 1] < 240 || shot[idx + 2] < 240 {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x + 1);
                    max_y = max_y.max(y + 1);
                }
            }
        }
        (min_x < max_x && min_y < max_y).then_some([min_x, min_y, max_x, max_y])
    }

    /// Regression test for `TinySkiaRenderer::draw_box_shadow` across
    /// `[1.0, 1.25, 1.5, 1.75, 2.0, 3.0]` covering non-identity
    /// `Transformation`, non-zero `record_in_grid`, and isolated mode
    /// (`begin_isolation` with both identity and non-identity transform).
    #[cfg(feature = "tiny-skia")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn tiny_skia_draw_box_shadow_transform_grid_and_isolation_have_zero_drift() {
        use crate::{Composite, FilterQuality, TextureCache, TextureRenderer};
        use iced_core::{Renderer as _, Transformation};

        let mut renderer = iced_test::futures::futures::executor::block_on(
            <crate::TinySkiaRenderer as Headless>::new(
                Font::DEFAULT,
                Pixels(16.0),
                Some("tiny-skia"),
            ),
        )
        .expect("tiny-skia renderer");

        let phys = Size::new(128_u32, 128_u32);
        let ox = 13_u32;
        let oy = 5_u32;
        let dw = 25_u32;
        let dh = 19_u32;
        let spread = 4_u32;

        for sf in [1.0_f32, 1.25, 1.5, 1.75, 2.0, 3.0] {
            let target = FrameTarget::new(phys, sf).expect("valid target");
            let expected_outer = [ox - spread, oy - spread, ox + dw + spread, oy + dh + spread];
            let expected_inset = [ox, oy, ox + dw, oy + dh];

            // (a) Direct + non-identity `Transformation` (translate + scale).
            let transform =
                Transformation::translate(5.0 / sf, 3.0 / sf) * Transformation::scale(2.0);
            let local_rect = Rectangle::new(
                Point::new(
                    (ox as f32 - 5.0) / (2.0 * sf),
                    (oy as f32 - 3.0) / (2.0 * sf),
                ),
                Size::new(dw as f32 / (2.0 * sf), dh as f32 / (2.0 * sf)),
            );
            let local_spread = spread as f32 / (2.0 * sf);
            let outer_t = ShadowPaint::new(
                BoxShadowList::from(
                    BoxShadow::new(Vector::ZERO, Color::BLACK).with_spread(local_spread),
                ),
                local_rect,
                ShadowMode::Outer,
            );
            let inset_t = ShadowPaint::new(
                BoxShadowList::from(
                    BoxShadow::new(Vector::new(local_spread, local_spread), Color::BLACK).inset(),
                ),
                local_rect,
                ShadowMode::Inset,
            );

            for (label, paint, expected) in [
                ("outer", &outer_t, expected_outer),
                ("inset", &inset_t, expected_inset),
            ] {
                renderer.begin_frame(target).expect("begin_frame");
                renderer.with_transformation(transform, |r| {
                    let cache = ShadowCache::default();
                    r.draw_box_shadow(paint, &cache);
                });
                let shot = renderer
                    .screenshot_frame(target, Color::WHITE)
                    .expect("shot");
                let bbox = non_white_bbox(&shot, phys.width, phys.height)
                    .expect("transformed shadow must draw");
                assert_eq!(
                    bbox, expected,
                    "transformed {label} shadow drifted at sf={sf}"
                );
            }

            // (b) `record_in_grid` with positive and negative non-zero grids.
            let rec_ox = 20_u32;
            let rec_oy = 14_u32;
            let rec_rect = Rectangle::new(
                Point::new(rec_ox as f32 / sf, rec_oy as f32 / sf),
                Size::new(dw as f32 / sf, dh as f32 / sf),
            );
            let rec_spread = spread as f32 / sf;
            let outer_grid = ShadowPaint::new(
                BoxShadowList::from(
                    BoxShadow::new(Vector::ZERO, Color::BLACK).with_spread(rec_spread),
                ),
                rec_rect,
                ShadowMode::Outer,
            );
            let inset_grid = ShadowPaint::new(
                BoxShadowList::from(
                    BoxShadow::new(Vector::new(rec_spread, rec_spread), Color::BLACK).inset(),
                ),
                rec_rect,
                ShadowMode::Inset,
            );
            for grid in [(7_i32, 3_i32), (-5_i32, -3_i32)] {
                let rec_size = Size::new(96_u32, 96_u32);
                let rec_target = FrameTarget::new(rec_size, sf).expect("rec target");
                let drawn_bounds = Rectangle::new(
                    Point::ORIGIN,
                    Size::new(rec_size.width as f32 / sf, rec_size.height as f32 / sf),
                );
                for (label, paint, pad) in [
                    ("outer", &outer_grid, spread.cast_signed()),
                    ("inset", &inset_grid, 0_i32),
                ] {
                    let tex = TextureCache::new();
                    let _ = renderer.record_in_grid(&tex, rec_size, sf, grid, |nested| {
                        let cache = ShadowCache::default();
                        nested.draw_box_shadow(paint, &cache);
                    });
                    renderer.begin_frame(rec_target).expect("begin_frame");
                    renderer.draw_cached(
                        &tex,
                        drawn_bounds,
                        drawn_bounds,
                        drawn_bounds,
                        Composite::new(FilterQuality::Bilinear),
                    );
                    let shot = renderer
                        .screenshot_frame(rec_target, Color::WHITE)
                        .expect("shot");
                    let bbox = non_white_bbox(&shot, rec_size.width, rec_size.height)
                        .expect("record_in_grid shadow must draw");
                    let expected = [
                        (rec_ox.cast_signed() - pad - grid.0) as u32,
                        (rec_oy.cast_signed() - pad - grid.1) as u32,
                        (rec_ox.cast_signed() + dw.cast_signed() + pad - grid.0) as u32,
                        (rec_oy.cast_signed() + dh.cast_signed() + pad - grid.1) as u32,
                    ];
                    assert_eq!(
                        bbox, expected,
                        "record_in_grid {label} shadow drifted at sf={sf} grid={grid:?}"
                    );
                }
            }

            // (c) Isolated mode (`begin_isolation` .. `end_isolation`) under
            //     both identity and non-identity `Transformation`.
            let root_rect = Rectangle::new(
                Point::new(ox as f32 / sf, oy as f32 / sf),
                Size::new(dw as f32 / sf, dh as f32 / sf),
            );
            let outer_id = ShadowPaint::new(
                BoxShadowList::from(
                    BoxShadow::new(Vector::ZERO, Color::BLACK).with_spread(spread as f32 / sf),
                ),
                root_rect,
                ShadowMode::Outer,
            );
            for (label, t, paint) in [
                ("identity", Transformation::IDENTITY, &outer_id),
                ("transformed", transform, &outer_t),
            ] {
                renderer.begin_frame(target).expect("begin_frame");
                renderer.begin_isolation();
                renderer.with_transformation(t, |r| {
                    let cache = ShadowCache::default();
                    r.draw_box_shadow(paint, &cache);
                });
                renderer.end_isolation();
                let shot = renderer
                    .screenshot_frame(target, Color::WHITE)
                    .expect("shot");
                let bbox = non_white_bbox(&shot, phys.width, phys.height)
                    .expect("isolated shadow must draw");
                assert_eq!(
                    bbox, expected_outer,
                    "isolated ({label}) shadow drifted at sf={sf}"
                );
            }
        }
    }
}
