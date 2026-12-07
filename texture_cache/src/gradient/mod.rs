//! Gradient paint: a CSS gradient ([`iced_animate::gradient`]) filling a
//! rounded rectangle, on both backends.
//!
//! The arithmetic is backend-free (`iced_animate::gradient`): the
//! footprint-filtered colour of each destination pixel, the painted shape's
//! coverage, dithering and quantisation. The software backend runs it per
//! pixel into a retained image. The GPU bakes each resolved gradient on the
//! CPU into premultiplied piecewise-linear segments in the renderer's storage
//! encoding and draws it with one static shader (`shader/gradient.wgsl`) inside
//! iced's active render pass using hardware premultiplied alpha blending.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use iced_animate::dither;
use iced_animate::geometry::{self, DeviceShape};
use iced_animate::gradient::{Encoding, Gradient, GradientMix, MixTerm, Resolved};
use iced_animate::{Anim, Tier};
use iced_core::widget::{Tree, Widget, tree};
use iced_core::{
    Element, Event, Length, Rectangle, Shell, Size, Vector, border, layout, mouse, renderer,
};

#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
pub(crate) mod mix;
pub(crate) use mix::{PaintTerm, SnapshotRaster};
#[cfg(feature = "tiny-skia")]
pub(crate) mod software;

/// Each corner's radii `(rx, ry)` in logical pixels: CSS `border-radius`
/// with elliptical corners. Radii that overlap are scaled down together
/// (CSS Backgrounds 3, "Overlapping Curves"); an infinite radius is the
/// largest that fits (four make a capsule), and a NaN or negative one is 0.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Corners {
    /// Top left.
    pub top_left: Vector,
    /// Top right.
    pub top_right: Vector,
    /// Bottom right.
    pub bottom_right: Vector,
    /// Bottom left.
    pub bottom_left: Vector,
}

impl Corners {
    /// Every corner `rx` wide and `ry` tall.
    #[must_use]
    pub fn uniform(rx: f32, ry: f32) -> Self {
        let r = Vector::new(rx, ry);
        Self {
            top_left: r,
            top_right: r,
            bottom_right: r,
            bottom_left: r,
        }
    }

    fn to_array(self) -> [[f32; 2]; 4] {
        [
            self.top_left,
            self.top_right,
            self.bottom_right,
            self.bottom_left,
        ]
        .map(|v| [v.x, v.y])
    }
}

impl From<border::Radius> for Corners {
    /// Circular corners.
    fn from(radius: border::Radius) -> Self {
        let r = |v: f32| Vector::new(v, v);
        Self {
            top_left: r(radius.top_left),
            top_right: r(radius.top_right),
            bottom_right: r(radius.bottom_right),
            bottom_left: r(radius.bottom_left),
        }
    }
}

impl From<f32> for Corners {
    /// Every corner a circle of this radius.
    fn from(radius: f32) -> Self {
        Self::uniform(radius, radius)
    }
}

/// One gradient fill, ready for a [`GradientRenderer`]: a resolved gradient
/// or a resolved cross-fade painted over a rounded rectangle.
///
/// The **shape** is what is painted (CSS's background-clip area); the
/// **gradient box** is the image's own box (CSS's background positioning
/// area). The gradient is evaluated in gradient-box coordinates and drawn
/// once, over the box (CSS `no-repeat`): inside the shape and outside the
/// box nothing is painted. Both rectangles are in the renderer's logical
/// coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientPaint {
    /// The cross-fade's terms (one, for a plain gradient), weights summing
    /// to 1.
    terms: Arc<[(f32, PaintTerm)]>,
    shape: Rectangle,
    corners: Corners,
    gradient_box: Rectangle,
    opacity: f32,
    dither: bool,
    visible: Option<Rectangle>,
}

fn drawable_bounds(rect: Rectangle) -> bool {
    [rect.x, rect.y, rect.width, rect.height]
        .iter()
        .all(|value| value.is_finite())
        && rect.width > 0.0
        && rect.height > 0.0
}

impl GradientPaint {
    /// `resolved` filling `shape`, with the gradient box the shape itself,
    /// square corners, full opacity and dithering on.
    ///
    /// `resolved` must have been resolved for the drawing renderer's
    /// [`GradientRenderer::gradient_encoding`] ([`Gradient::resolve`]
    /// defaults to [`Encoding::Linear`], matching `wgpu`; use
    /// [`Gradient::resolve_for`] with `renderer.gradient_encoding()` when
    /// supporting multiple backends).
    #[must_use]
    pub fn new(resolved: Arc<Resolved>, shape: Rectangle) -> Self {
        Self::mixed(Arc::from([(1.0, PaintTerm::Gradient(resolved))]), shape)
    }

    /// Checks that every resolved gradient term matches the renderer's
    /// expected storage encoding so double-gamma or unencoded linear output
    /// never passes silently.
    #[cfg_attr(not(any(feature = "wgpu", feature = "tiny-skia")), allow(dead_code))]
    pub(crate) fn verify_encoding(&self, expected: Encoding) {
        for (_, term) in self.terms.iter() {
            if let PaintTerm::Gradient(resolved) = term
                && resolved.encoding() != expected
            {
                debug_assert_eq!(
                    resolved.encoding(),
                    expected,
                    "GradientPaint was resolved for {:?}, but this renderer expects {:?}; \
                     resolve with Gradient::resolve_for(size, renderer.gradient_encoding())",
                    resolved.encoding(),
                    expected,
                );
                log::warn!(
                    "GradientPaint was resolved for {:?}, but this renderer expects {:?}; \
                     resolve with Gradient::resolve_for(size, renderer.gradient_encoding())",
                    resolved.encoding(),
                    expected,
                );
            }
        }
    }

    /// A cross-fade of `terms` filling `shape`.
    pub(crate) fn mixed(terms: Arc<[(f32, PaintTerm)]>, shape: Rectangle) -> Self {
        Self {
            terms,
            shape,
            corners: Corners::default(),
            gradient_box: shape,
            opacity: 1.0,
            dither: true,
            visible: None,
        }
    }

    /// The same paint, drawn only where it meets `visible` (a hint, as a
    /// widget's viewport: pixels outside it are not computed). The painted
    /// shape and its edges are unchanged.
    #[must_use]
    pub fn with_visible(mut self, visible: Rectangle) -> Self {
        self.visible = Some(visible);
        self
    }

    /// The visible area, when one was given.
    #[must_use]
    pub fn visible(&self) -> Option<Rectangle> {
        self.visible
    }

    /// The same paint with these corners.
    #[must_use]
    pub fn with_corners(mut self, corners: impl Into<Corners>) -> Self {
        self.corners = corners.into();
        self
    }

    /// The same paint with this gradient box.
    #[must_use]
    pub fn with_gradient_box(mut self, gradient_box: Rectangle) -> Self {
        self.gradient_box = gradient_box;
        self
    }

    /// The same paint at `opacity` (clamped to `0..=1`).
    #[must_use]
    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    /// The same paint, dithered or not.
    #[must_use]
    pub fn with_dither(mut self, dither: bool) -> Self {
        self.dither = dither;
        self
    }

    /// The resolved gradient, when the paint is one gradient (not a
    /// cross-fade).
    #[must_use]
    pub fn resolved(&self) -> Option<&Arc<Resolved>> {
        match &*self.terms {
            [(_, PaintTerm::Gradient(resolved))] => Some(resolved),
            _ => None,
        }
    }

    /// Rasterizes the fill, including cross-fades and frozen snapshots. The
    /// logical-to-device map is `device = logical * scale + offset`. Supply
    /// the current device clip intersected with the target bounds, as
    /// `[left, top, right, bottom)`. The paint's visible hint also limits the
    /// output. Clipping preserves the positions of the gradient and dither.
    ///
    /// `write` receives each non-overlapping tile's device rectangle and its
    /// RGBA8 pixels in row-major order. Composite them source-over at 1:1.
    /// Coverage and opacity are already applied. RGB is premultiplied in
    /// the paint's blending space ([`GradientRenderer::gradient_encoding`]).
    /// Use [`dither::Storage::AsComputed`] to store those values directly, or
    /// [`dither::Storage::Srgb`] to sRGB-encode premultiplied linear RGB.
    /// Empty draws produce no tiles. Rasterization needs no backend cache.
    pub fn rasterize(
        &self,
        scale: f32,
        offset: [f32; 2],
        clip: [i32; 4],
        storage: dither::Storage,
        mut write: impl FnMut([i32; 4], &[[u8; 4]]),
    ) {
        let Some(mut device) = self.device(scale, offset) else {
            return;
        };
        let Some(mut pixels) = intersect(device.pixels, clip) else {
            return;
        };
        if let Some(visible) = self.visible {
            if !(visible.width > 0.0 && visible.height > 0.0) {
                return;
            }
            let Some(clipped) = intersect(pixels, device_rect(visible, scale, offset)) else {
                return;
            };
            pixels = clipped;
        }
        device.storage = storage;
        // Bound temporary memory even when the destination is very large.
        let mut top = pixels[1];
        while top < pixels[3] {
            let bottom = top.saturating_add(256).min(pixels[3]);
            let mut left = pixels[0];
            while left < pixels[2] {
                let right = left.saturating_add(256).min(pixels[2]);
                let rect = [left, top, right, bottom];
                write(rect, &device.shade_rect(&self.terms, rect));
                left = right;
            }
            top = bottom;
        }
    }

    /// The cross-fade's terms and weights.
    pub(crate) fn terms(&self) -> &Arc<[(f32, PaintTerm)]> {
        &self.terms
    }

    /// The painted rectangle.
    #[must_use]
    pub fn shape(&self) -> Rectangle {
        self.shape
    }

    /// Its corners.
    #[must_use]
    pub fn corners(&self) -> Corners {
        self.corners
    }

    /// The gradient box.
    #[must_use]
    pub fn gradient_box(&self) -> Rectangle {
        self.gradient_box
    }

    /// The opacity.
    #[must_use]
    pub fn opacity(&self) -> f32 {
        self.opacity
    }

    /// Whether it is dithered.
    #[must_use]
    pub fn dither(&self) -> bool {
        self.dither
    }

    /// Whether anything is painted at all.
    pub(crate) fn drawable(&self) -> bool {
        self.terms.iter().any(|(_, term)| match term {
            PaintTerm::Gradient(resolved) => !resolved.is_empty(),
            PaintTerm::Snapshot(_) => true,
        }) && self.opacity.is_finite()
            && self.opacity > 0.0
            && drawable_bounds(self.shape)
            && drawable_bounds(self.gradient_box)
    }

    /// The paint in device pixels, the logical rectangle `logical` mapping
    /// to `device` by `d = p·scale + offset`.
    pub(crate) fn device(&self, scale: f32, offset: [f32; 2]) -> Option<Device> {
        if !self.drawable() || !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let scale64 = f64::from(scale);
        let ox = f64::from(offset[0]);
        let oy = f64::from(offset[1]);
        let map64 = |r: Rectangle| {
            [
                f64::from(r.x) * scale64 + ox,
                f64::from(r.y) * scale64 + oy,
                (f64::from(r.x) + f64::from(r.width)) * scale64 + ox,
                (f64::from(r.y) + f64::from(r.height)) * scale64 + oy,
            ]
        };
        let shape64 = map64(self.shape);
        let boxed64 = map64(self.gradient_box);
        // Painted only inside the shape and inside the single tile (the box).
        let rect64 = [
            shape64[0].max(boxed64[0]),
            shape64[1].max(boxed64[1]),
            shape64[2].min(boxed64[2]),
            shape64[3].min(boxed64[3]),
        ];
        if !(rect64[2] > rect64[0] && rect64[3] > rect64[1]) {
            return None;
        }
        let clamp_i32 = |v: f64| v.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let shape = shape64.map(|v| v as f32);
        let boxed = boxed64.map(|v| v as f32);
        let rect = rect64.map(|v| v as f32);
        let radii =
            geometry::normalise_radii(self.shape.width, self.shape.height, self.corners.to_array())
                .map(|r| r.map(|v| v * scale));
        Some(Device {
            shape: DeviceShape { rect, radii },
            // The shape's own edges carry the corners; clipping to the box
            // only moves the straight edges.
            corners_rect: shape,
            origin: [boxed[0], boxed[1]],
            box_logical: [self.gradient_box.x, self.gradient_box.y],
            offset,
            box_size: self.gradient_box.size(),
            scale,
            pixels: [
                clamp_i32(rect64[0].floor()),
                clamp_i32(rect64[1].floor()),
                clamp_i32(rect64[2].ceil()),
                clamp_i32(rect64[3].ceil()),
            ],
            // From the box's corner placed in `f64` (as `box_origin`):
            // `boxed`, rounded to `f32`, can be off by whole pixels where
            // the corner is past 2²⁴ and the scale not a power of two.
            anchor: [0, 1].map(|i| dither_phase(boxed64[i])),
            squares: [0, 1].map(|i| square_phase(boxed64[i])),
            opacity: self.opacity.min(1.0),
            dither: self.dither,
            storage: dither::Storage::AsComputed,
        })
    }
}

/// A paint placed in device pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Device {
    /// The painted area's straight edges (shape ∩ box) and the shape's
    /// corner radii, in device pixels.
    pub(crate) shape: DeviceShape,
    /// The shape's own rectangle, which the corners are measured from.
    pub(crate) corners_rect: [f32; 4],
    /// The gradient box's top-left corner, in device pixels.
    pub(crate) origin: [f32; 2],
    /// The same corner in logical pixels, and the map's offset: where
    /// [`localise`](Self::localise) places a point of the box.
    pub(crate) box_logical: [f32; 2],
    pub(crate) offset: [f32; 2],
    /// The gradient box's size, in logical pixels (what a snapshot's
    /// raster is stretched over).
    pub(crate) box_size: Size,
    /// Device pixels per logical pixel.
    pub(crate) scale: f32,
    /// The whole device pixels touched: `[left, top, right, bottom)`.
    pub(crate) pixels: [i32; 4],
    /// The dither pattern's anchor: the phase of the box's rounded origin
    /// in the noise's period (`0..64`; see [`dither_phase`]).
    pub(crate) anchor: [i32; 2],
    /// The phase of the box's rounded origin in [`SQUARE`] (see
    /// [`square_phase`]): where the squares the software path measures
    /// each from its own point start ([`Device::square`]).
    pub(crate) squares: [i32; 2],
    pub(crate) opacity: f32,
    pub(crate) dither: bool,
    /// How the target stores the values (D68: dithered and quantised in
    /// that encoding): as computed, unless a `wgpu` draw into an sRGB
    /// target says otherwise.
    pub(crate) storage: dither::Storage,
}

impl Device {
    /// The paint's `terms` measured for drawing near the device point
    /// `near` (review round 8): each gradient term measured afresh
    /// ([`Resolved::measured_from`]) from the whole device pixel nearest
    /// `near` — the point is that pixel's `f32` position, and its place in
    /// the box is computed from that very value in `f64`, so a pixel's
    /// offset from it (`f32`, exact for the pixel centres near it) and the
    /// gradient's positions measured from it agree exactly. Positions are
    /// subtracted in `f64` before they are narrowed: the stops near what is
    /// drawn keep `f32`'s precision however far the line's other stops,
    /// its start or the box's corner are. Distant radial fields use the
    /// change in radius from this point. Nearby radial fields and conics
    /// use the centre, placed on the device in `f64`.
    /// The shader is handed the same points and gradients.
    pub(crate) fn localise(&self, terms: &[(f32, PaintTerm)], near: [f64; 2]) -> Local {
        // Saturating: a point past `f32` measures nothing anyway (the
        // shader's range check, `shader_safe`, refuses it).
        let point = near.map(|v| v.round() as f32);
        let in_box = [0, 1].map(|i| {
            (f64::from(point[i]) - f64::from(self.offset[i])) / f64::from(self.scale)
                - f64::from(self.box_logical[i])
        });
        let mut local = Local {
            terms: Vec::with_capacity(terms.len()),
            origins: Vec::with_capacity(terms.len()),
        };
        for (weight, term) in terms {
            let (term, origin) = match term {
                PaintTerm::Gradient(resolved) => {
                    match resolved.measured_for_pixels(in_box, 1.0 / f64::from(self.scale)) {
                        Some(measured) => (PaintTerm::Gradient(Arc::new(measured)), point),
                        None => (
                            PaintTerm::Gradient(Arc::clone(resolved)),
                            self.device_point(resolved.field_origin()).map(|v| v as f32),
                        ),
                    }
                }
                PaintTerm::Snapshot(raster) => (PaintTerm::Snapshot(Arc::clone(raster)), [0.0; 2]),
            };
            local.terms.push((*weight, term));
            local.origins.push(origin);
        }
        local
    }

    /// The square of [`SQUARE`] device pixels holding pixel `(x, y)`,
    /// `[left, top, right, bottom)` in `i64`: the squares are anchored to
    /// the gradient box's corner (`squares`), so a paint scrolled by whole
    /// pixels takes its squares, and the points they are measured from,
    /// with it.
    pub(crate) fn square(&self, x: i64, y: i64) -> [i64; 4] {
        let start = |v: i64, phase: i32| {
            let phase = i64::from(phase);
            phase + (v - phase).div_euclid(SQUARE) * SQUARE
        };
        let (left, top) = (start(x, self.squares[0]), start(y, self.squares[1]));
        [left, top, left + SQUARE, top + SQUARE]
    }

    /// [`localise`](Self::localise) for the pixels of `square`: measured
    /// from its centre.
    pub(crate) fn localise_square(&self, terms: &[(f32, PaintTerm)], square: [i64; 4]) -> Local {
        let centre = |a: i64, b: i64| f64::midpoint(a as f64, b as f64);
        self.localise(
            terms,
            [centre(square[0], square[2]), centre(square[1], square[3])],
        )
    }

    /// The box's top-left corner on the device, in `f64` (what a
    /// snapshot's texels are placed from: `origin` is it rounded to
    /// `f32`, which far from the screen is whole pixels off).
    pub(crate) fn box_origin(&self) -> [f64; 2] {
        self.device_point([0.0, 0.0])
    }

    /// The device position of the point `o` of the box (logical, from its
    /// corner), in `f64`.
    fn device_point(&self, o: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|i| {
            (f64::from(self.box_logical[i]) + o[i]) * f64::from(self.scale)
                + f64::from(self.offset[i])
        })
    }

    // The CPU's (the software path, and the GPU draw's share in `edges.rs`;
    // the shader draws only pixels this covers wholly).
    #[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
    /// The share of the square of side `size` centred at `centre` that
    /// the painted area covers (shape ∩ box, with the shape's corners).
    fn cover(&self, centre: [f32; 2], size: f32) -> f32 {
        let corners = DeviceShape {
            rect: self.corners_rect,
            radii: self.shape.radii,
        };
        let straight = DeviceShape {
            rect: self.shape.rect,
            radii: [[0.0; 2]; 4],
        };
        geometry::coverage(&straight, centre, size).min(geometry::coverage(&corners, centre, size))
    }

    /// The stored bytes (premultiplied) of device pixel `(x, y)` of the
    /// cross-fade `terms`: each term's footprint-filtered colour, weighted,
    /// summed in premultiplied colour (CSS Images 4 §7.1).
    ///
    /// A pixel the painted area covers in part is integrated in sub-pixels
    /// (4×4, finer for a fine repeating pattern; see
    /// [`edge_subdivisions`]), each its own colour times its own coverage:
    /// the colour of the covered part, not of the whole pixel, where the
    /// colour varies across an edge. On `wgpu` such a pixel is computed
    /// here too (the draw's share, `edges.rs`): the shader draws only
    /// wholly covered pixels' fast path.
    ///
    /// D89: a sub-pixel is first cut to the painted area's straight edges
    /// (its colour then the cut rectangle's, so a straight edge splits no
    /// colour from its coverage), and weighted by the exact area the shape
    /// covers of it. Where the shape's corner still covers a part only
    /// (`0 < k < 1`) and the colour jumps over it, its colour (the whole
    /// part's) times `k` is off from the covered part's by at most its
    /// area times `min(k, 1 − k)` times the jumps
    /// ([`Resolved::jump_bound`]): such sub-pixels are halved, level by
    /// level, until those bounds no longer straddle a rounding of the
    /// stored byte ([`REFINE_LEVELS`] at most; past that the computed
    /// value is rounded, the one tie rule, `paint::quantise`'s).
    #[allow(clippy::many_single_char_names)] // pixel coordinates, the CSS-style geometry
    #[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
    pub(crate) fn shade_local(&self, local: &Local, x: i32, y: i32) -> [u8; 4] {
        self.shade_sampled(local, x, y, &mut mix::SnapshotSampler::default())
    }

    #[allow(clippy::many_single_char_names)]
    fn shade_sampled(
        &self,
        local: &Local,
        x: i32,
        y: i32,
        sampler: &mut mix::SnapshotSampler,
    ) -> [u8; 4] {
        let terms = &local.terms;
        let centre = [x as f32 + 0.5, y as f32 + 0.5];
        let cover = self.cover(centre, 1.0);
        if cover <= 0.0 {
            return [0; 4];
        }
        let inverse = 1.0 / self.scale;
        // A point relative to a gradient's field origin, device pixel `c`.
        let field_point = |c: [f32; 2], origin: [f32; 2]| {
            [(c[0] - origin[0]) * inverse, (c[1] - origin[1]) * inverse]
        };
        let jacobian = [[inverse, 0.0], [0.0, inverse]];
        let flat = terms
            .iter()
            .zip(&local.origins)
            .all(|((_, term), origin)| match term {
                PaintTerm::Gradient(resolved) => {
                    resolved.is_flat_local(field_point(centre, *origin), jacobian)
                }
                PaintTerm::Snapshot(_) => false,
            });
        let noise = (self.dither && !flat).then(|| self.noise(x, y));
        if cover >= 1.0 {
            // Wholly covered: the pixel's own footprint, once.
            let mut color = [0.0_f32; 4];
            for ((weight, term), origin) in terms.iter().zip(&local.origins) {
                let value = match term {
                    PaintTerm::Snapshot(raster) => {
                        sampler.sample(raster, centre, self.box_origin(), self.scale, self.box_size)
                    }
                    PaintTerm::Gradient(resolved) => {
                        resolved.pixel_local(field_point(centre, *origin), jacobian)
                    }
                };
                for ch in 0..4 {
                    color[ch] += value[ch] * weight;
                }
            }
            return dither::quantise(color.map(|c| c * self.opacity), noise, self.storage);
        }
        let n = terms
            .iter()
            .zip(&local.origins)
            .map(|((_, term), origin)| match term {
                PaintTerm::Gradient(resolved) => {
                    edge_subdivisions(resolved, field_point(centre, *origin), inverse)
                }
                PaintTerm::Snapshot(_) => 4,
            })
            .max()
            .unwrap_or(4);
        let mut depth = 0;
        loop {
            let (color, bound) = self.cells(local, x, y, n, depth, sampler);
            let color = color.map(|c| c * self.opacity);
            let bound = bound * self.opacity;
            if bound > 0.0 && depth < REFINE_LEVELS {
                let low = dither::quantise(color.map(|c| c - bound), noise, self.storage);
                let high = dither::quantise(color.map(|c| c + bound), noise, self.storage);
                if low != high {
                    depth += 1;
                    count_refinement(|r| {
                        if depth == 1 {
                            r.pixels += 1;
                        }
                        r.levels += 1;
                        r.deepest = r.deepest.max(depth);
                    });
                    continue;
                }
            }
            if bound > 0.0 {
                count_refinement(|r| {
                    r.bounded += 1;
                    if depth == REFINE_LEVELS {
                        r.undecided += 1;
                    }
                });
            }
            return dither::quantise(color, noise, self.storage);
        }
    }

    /// The colour (premultiplied, the terms weighted, before opacity) and
    /// error bound of the pixel `(x, y)` the painted area covers in part:
    /// `n × n` sub-pixels, each cut to the straight edges and weighted by
    /// the area the shape covers of it ([`cell_once`](Self::cell_once)),
    /// those with a bound halved `depth` levels deep, depth first (top
    /// left, top right, bottom left, bottom right). (CPU only: the shader
    /// takes no cells, `edges.rs`.)
    #[allow(clippy::many_single_char_names)] // pixel coordinates, as `shade_local`
    fn cells(
        &self,
        local: &Local,
        x: i32,
        y: i32,
        n: i32,
        depth: u32,
        sampler: &mut mix::SnapshotSampler,
    ) -> ([f32; 4], f32) {
        let sub = 1.0 / n as f32;
        let mut color = [0.0_f32; 4];
        let mut bound = 0.0_f32;
        let mut stack: Vec<([f32; 4], u32)> = Vec::with_capacity(4 + 3 * depth as usize);
        for ((weight, term), origin) in local.terms.iter().zip(&local.origins) {
            let mut sum = [0.0_f32; 4];
            let mut b = 0.0_f32;
            for j in 0..n {
                for i in 0..n {
                    let cell = [
                        x as f32 + i as f32 * sub,
                        y as f32 + j as f32 * sub,
                        x as f32 + (i + 1) as f32 * sub,
                        y as f32 + (j + 1) as f32 * sub,
                    ];
                    stack.push((cell, 0));
                    while let Some((cell, level)) = stack.pop() {
                        let (value, w, e) = self.cell_once(term, sampler, *origin, cell);
                        if e > 0.0 && level < depth {
                            count_refinement(|r| r.cells += 4);
                            let mx = 0.5 * cell[0] + 0.5 * cell[2];
                            let my = 0.5 * cell[1] + 0.5 * cell[3];
                            stack.push(([mx, my, cell[2], cell[3]], level + 1));
                            stack.push(([cell[0], my, mx, cell[3]], level + 1));
                            stack.push(([mx, cell[1], cell[2], my], level + 1));
                            stack.push(([cell[0], cell[1], mx, my], level + 1));
                            continue;
                        }
                        if w > 0.0 {
                            for ch in 0..4 {
                                sum[ch] += value[ch] * w;
                            }
                        }
                        b += e;
                    }
                }
            }
            for ch in 0..4 {
                color[ch] += sum[ch] * weight;
            }
            b *= weight;
            bound += b;
        }
        (color, bound)
    }

    /// One sub-pixel `cell` (`[left, top, right, bottom]`, device pixels)
    /// of `term`: its colour over the cell cut to the painted area's
    /// straight edges, the area (in pixels) the shape covers of it, and the
    /// bound on how far that colour times that area is from the covered
    /// part's integral (see [`shade_local`](Self::shade_local); 0 unless
    /// the shape's corner covers the cut part in part and the colour jumps
    /// over it).
    fn cell_once(
        &self,
        term: &PaintTerm,
        sampler: &mut mix::SnapshotSampler,
        origin: [f32; 2],
        cell: [f32; 4],
    ) -> ([f32; 4], f32, f32) {
        let rect = self.shape.rect;
        let cut = [
            cell[0].max(rect[0]),
            cell[1].max(rect[1]),
            cell[2].min(rect[2]),
            cell[3].min(rect[3]),
        ];
        if !(cut[2] > cut[0] && cut[3] > cut[1]) {
            return ([0.0; 4], 0.0, 0.0);
        }
        let (w, h) = (cut[2] - cut[0], cut[3] - cut[1]);
        let c = [0.5 * cut[0] + 0.5 * cut[2], 0.5 * cut[1] + 0.5 * cut[3]];
        let corners = DeviceShape {
            rect: self.corners_rect,
            radii: self.shape.radii,
        };
        let k = geometry::coverage_box(&corners, c, [0.5 * w, 0.5 * h]);
        if k <= 0.0 {
            return ([0.0; 4], 0.0, 0.0);
        }
        let area = w * h;
        let inverse = 1.0 / self.scale;
        let (value, jumps) = match term {
            PaintTerm::Snapshot(raster) => (
                sampler.sample(raster, c, self.box_origin(), self.scale, self.box_size),
                0.0,
            ),
            PaintTerm::Gradient(resolved) => {
                let rel = [(c[0] - origin[0]) * inverse, (c[1] - origin[1]) * inverse];
                let jacobian = [[inverse * w, 0.0], [0.0, inverse * h]];
                let jumps = if k < 1.0 {
                    resolved.jump_bound(rel, jacobian)
                } else {
                    0.0
                };
                (resolved.pixel_local(rel, jacobian), jumps)
            }
        };
        (value, k * area, area * k.min(1.0 - k) * jumps)
    }

    /// [`shade_local`](Self::shade_local) of pixel `(x, y)`, measured from
    /// its square's centre, as [`shade_rect`](Self::shade_rect) draws it.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn shade(&self, terms: &[(f32, PaintTerm)], x: i32, y: i32) -> [u8; 4] {
        let square = self.square(i64::from(x), i64::from(y));
        self.shade_local(&self.localise_square(terms, square), x, y)
    }

    fn noise(&self, x: i32, y: i32) -> [f32; 4] {
        let u = pixel_phase(x, self.anchor[0]);
        let v = pixel_phase(y, self.anchor[1]);
        [0, 1, 2, 3].map(|c| dither::noise(u, v, c))
    }

    /// A horizontal or vertical linear field has one filtered colour per
    /// column or row of a local square. Rounded edges still integrate their
    /// own sub-pixels, and dithering still uses each pixel's own phase.
    fn axis_samples(&self, local: &Local, rect: [i64; 4]) -> Option<AxisSamples> {
        use iced_animate::gradient::Field;
        let [(weight, PaintTerm::Gradient(gradient))] = local.terms.as_slice() else {
            return None;
        };
        let Field::Linear { direction, .. } = gradient.field() else {
            return None;
        };
        let axis = if direction[1] == 0.0 {
            0
        } else if direction[0] == 0.0 {
            1
        } else {
            return None;
        };
        let other = 1 - axis;
        let inverse = 1.0 / self.scale;
        let origin = local.origins[0];
        let rel = |pixel: i64, i: usize| (pixel as f32 + 0.5 - origin[i]) * inverse;
        // Even a zero direction component would propagate an infinite
        // coordinate through the field's dot product.
        if rect[other + 2] - rect[other] < 8
            || !rel(rect[other], other).is_finite()
            || !rel(rect[other + 2] - 1, other).is_finite()
        {
            return None;
        }
        let jacobian = [[inverse, 0.0], [0.0, inverse]];
        let values = (rect[axis]..rect[axis + 2])
            .map(|i| {
                let mut point = [0.0; 2];
                point[axis] = rel(i, axis);
                let color = gradient
                    .pixel_local(point, jacobian)
                    .map(|c| (0.0 + c * weight) * self.opacity);
                let dither = self.dither && !gradient.is_flat_local(point, jacobian);
                (color, dither)
            })
            .collect();
        Some(AxisSamples {
            axis,
            start: rect[axis],
            values,
        })
    }

    /// The stored bytes of the device pixels `rect` (`[left, top, right,
    /// bottom)`, non-empty), rows top to bottom: each [`SQUARE`] it meets
    /// measured from its own centre (round 8: a visible area as wide as
    /// `i32` allows keeps `f32`'s precision near every pixel), the
    /// squares anchored to the box. Both backends' CPU rasters draw this.
    #[cfg_attr(not(any(feature = "tiny-skia", feature = "wgpu")), allow(dead_code))]
    #[allow(
        clippy::cast_possible_wrap,
        reason = "pixel offsets and square indices lie within the span of two i32 coordinates"
    )]
    pub(crate) fn shade_rect(&self, terms: &[(f32, PaintTerm)], rect: [i32; 4]) -> Vec<[u8; 4]> {
        use rayon::prelude::*;
        const CHUNK_PIXELS: usize = 32;

        let width = usize::try_from(i64::from(rect[2]) - i64::from(rect[0])).unwrap_or(0);
        let height = usize::try_from(i64::from(rect[3]) - i64::from(rect[1])).unwrap_or(0);
        let mut out = vec![[0_u8; 4]; width * height];
        if out.is_empty() {
            return out;
        }
        let [left, top, right, bottom] = rect.map(i64::from);
        // Each square keeps its own local field origin, including partial
        // squares at every boundary of the requested rectangle.
        let [x0, y0, ..] = self.square(left, top);
        let columns = ((right - 1 - x0) / SQUARE + 1) as usize;
        let rows = ((bottom - 1 - y0) / SQUARE + 1) as usize;
        let mut locals = Vec::with_capacity(columns * rows);
        for row in 0..rows {
            for column in 0..columns {
                let square = self.square(x0 + column as i64 * SQUARE, y0 + row as i64 * SQUARE);
                let local = self.localise_square(terms, square);
                let samples = self.axis_samples(
                    &local,
                    [
                        left.max(square[0]),
                        top.max(square[1]),
                        right.min(square[2]),
                        bottom.min(square[3]),
                    ],
                );
                locals.push((local, samples));
            }
        }
        let shade = |index: usize, pixels: &mut [[u8; 4]]| {
            let mut x = left + (index % width) as i64;
            let mut y = top + (index / width) as i64;
            let mut sampler = mix::SnapshotSampler::default();
            for pixel in pixels {
                let square = ((y - y0) / SQUARE) as usize * columns + ((x - x0) / SQUARE) as usize;
                let (local, samples) = &locals[square];
                *pixel = if let Some(samples) = samples
                    && self.cover([x as f32 + 0.5, y as f32 + 0.5], 1.0) >= 1.0
                {
                    let (color, dither) =
                        samples.values[([x, y][samples.axis] - samples.start) as usize];
                    let noise = dither.then(|| self.noise(x as i32, y as i32));
                    dither::quantise(color, noise, self.storage)
                } else {
                    self.shade_sampled(local, x as i32, y as i32, &mut sampler)
                };
                x += 1;
                if x == right {
                    x = left;
                    y += 1;
                }
            }
        };
        if out.len() < 4096 {
            shade(0, &mut out);
        } else {
            // Radial centres and corner edges cluster the expensive pixels.
            // Small disjoint chunks let all visible tiles share one pool.
            let counts = out
                .par_chunks_mut(CHUNK_PIXELS)
                .enumerate()
                .map(|(i, chunk)| {
                    let previous = REFINEMENT.with(|cell| cell.replace(Refinement::default()));
                    shade(i * CHUNK_PIXELS, chunk);
                    REFINEMENT.with(|cell| cell.replace(previous))
                })
                .reduce(Refinement::default, Refinement::merged);
            add_refinement(counts);
        }
        out
    }
}

struct AxisSamples {
    axis: usize,
    start: i64,
    values: Vec<([f32; 4], bool)>,
}

/// Adds a worker thread's refinement counts to this thread's.
fn add_refinement(counted: Refinement) {
    count_refinement(|r| *r = r.merged(counted));
}

/// A paint's terms measured for drawing near a point (see
/// [`Device::localise`]).
#[derive(Debug, Clone)]
pub(crate) struct Local {
    /// The terms, each gradient measured from its point.
    pub(crate) terms: Vec<(f32, PaintTerm)>,
    /// Per term: the device position of the point a gradient is measured
    /// from (a snapshot's is unused).
    pub(crate) origins: Vec<[f32; 2]>,
}

/// How many levels [`Device::shade_local`] halves a sub-pixel whose bound
/// straddles a rounding of the stored byte (D89): from a quarter pixel
/// to `2^-14` of one, where a bound of a jump across the shape's corner
/// (its area times at most ½) is under `10^-9`, below `f32`'s resolution
/// of the colour. (The shader no longer refines: such pixels are the
/// CPU's share, `edges.rs`.)
pub(crate) const REFINE_LEVELS: u32 = 12;

/// What [`Device::shade_local`]'s refinement did on this thread since
/// [`reset_refinement`]: the CPU rasters' and the `wgpu` draws' shares
/// (`edges.rs`), a worker thread's added to the calling thread's (the
/// shader does not refine).
#[doc(hidden)]
#[cfg_attr(
    not(any(test, feature = "internal-testing")),
    allow(dead_code, unreachable_pub)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Refinement {
    /// Pixels with a bound (a corner covering part of a sub-pixel the
    /// colour jumps over).
    pub bounded: u64,
    /// Of those, pixels refined at all: their bound straddled a rounding.
    pub pixels: u64,
    /// Levels refined, summed over the pixels.
    pub levels: u64,
    /// The deepest level any pixel was refined to.
    pub deepest: u32,
    /// Pixels still straddling at [`REFINE_LEVELS`]: rounded as computed.
    pub undecided: u64,
    /// Sub-pixels evaluated in refining (children, every pass).
    pub cells: u64,
}

impl Refinement {
    fn merged(self, other: Self) -> Self {
        Self {
            bounded: self.bounded + other.bounded,
            pixels: self.pixels + other.pixels,
            levels: self.levels + other.levels,
            deepest: self.deepest.max(other.deepest),
            undecided: self.undecided + other.undecided,
            cells: self.cells + other.cells,
        }
    }
}

thread_local! {
    static REFINEMENT: std::cell::Cell<Refinement> = const {
        std::cell::Cell::new(Refinement {
            bounded: 0,
            pixels: 0,
            levels: 0,
            deepest: 0,
            undecided: 0,
            cells: 0,
        })
    };
}

fn count_refinement(f: impl FnOnce(&mut Refinement)) {
    REFINEMENT.with(|cell| {
        let mut r = cell.get();
        f(&mut r);
        cell.set(r);
    });
}

/// The refinement counts on this thread (see [`Refinement`]).
#[doc(hidden)]
#[cfg(any(test, feature = "internal-testing"))]
#[must_use]
pub fn refinement() -> Refinement {
    REFINEMENT.with(std::cell::Cell::get)
}

/// Resets this thread's [`refinement`] counts.
#[doc(hidden)]
#[cfg(any(test, feature = "internal-testing"))]
pub fn reset_refinement() {
    REFINEMENT.with(|cell| cell.set(Refinement::default()));
}

/// The side, in device pixels, of the squares the CPU rasters measure
/// each from its own point ([`Device::shade_rect`]): `f32` holds a
/// pixel's offset from its square's centre to `2^-17` of a pixel.
pub(crate) const SQUARE: i64 = 256;

/// The phase, in `0..SQUARE`, of the device coordinate `origin` (`f64`)
/// rounded to a whole pixel: where the squares start along that axis. As
/// [`dither_phase`], exact for every finite `origin`; 0 otherwise.
pub(crate) fn square_phase(origin: f64) -> i32 {
    let phase = origin.round().rem_euclid(SQUARE as f64);
    if phase.is_finite() { phase as i32 } else { 0 }
}

/// The period, in device pixels along each axis, of the dither's blue
/// noise (`paint::BLUE_NOISE` is 64×64).
const NOISE_PERIOD: i32 = 64;

/// The dither's anchor along one axis: the phase, in `0..64`, of the
/// device coordinate `origin` (placed in `f64`) rounded to a whole pixel.
/// The noise repeats every 64 pixels, so the phase is all of the anchor
/// that matters, and it is exact for every finite `origin`, where an
/// `i32` would saturate. Not finite (no such paint draws): 0. The shader
/// receives this phase, so its integer arithmetic stays small too.
pub(crate) fn dither_phase(origin: f64) -> i32 {
    let phase = origin.round().rem_euclid(f64::from(NOISE_PERIOD));
    if phase.is_finite() { phase as i32 } else { 0 }
}

/// Device pixel `x`'s position in the noise's period, measured from the
/// anchor phase `anchor` (`0..64`): `(x − anchor) mod 64`, which no `x`
/// overflows. The shader computes the same from its pixel index (a
/// framebuffer coordinate, small and non-negative) minus this phase,
/// reduced by its Euclidean `% 64`.
pub(crate) fn pixel_phase(x: i32, anchor: i32) -> i32 {
    (x.rem_euclid(NOISE_PERIOD) - anchor).rem_euclid(NOISE_PERIOD)
}

/// The logical rectangle of the device rectangle `rect` under `d = p·scale +
/// offset`. Its size is measured in `i64`: a rectangle spanning more than
/// `i32` holds (any two `i32` edges) never overflows.
pub(crate) fn logical(rect: [i32; 4], scale: f32, offset: [f32; 2]) -> Rectangle {
    let x = (rect[0] as f32 - offset[0]) / scale;
    let y = (rect[1] as f32 - offset[1]) / scale;
    let span = |a: i32, b: i32| (i64::from(b) - i64::from(a)) as f32;
    Rectangle {
        x,
        y,
        width: span(rect[0], rect[2]) / scale,
        height: span(rect[1], rect[3]) / scale,
    }
}

/// `a ∩ b` of two `[left, top, right, bottom)` rectangles, if non-empty.
pub(crate) fn intersect(a: [i32; 4], b: [i32; 4]) -> Option<[i32; 4]> {
    let r = [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ];
    (r[2] > r[0] && r[3] > r[1]).then_some(r)
}

/// The device pixels a logical clip rectangle covers (computed in `f64`
/// before rounding so far-translated rectangles keep pixel accuracy).
pub(crate) fn device_rect(clip: Rectangle, scale: f32, offset: [f32; 2]) -> [i32; 4] {
    let s = f64::from(scale);
    let ox = f64::from(offset[0]);
    let oy = f64::from(offset[1]);
    let clamp_i32 = |v: f64| v.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    [
        clamp_i32((f64::from(clip.x) * s + ox).floor()),
        clamp_i32((f64::from(clip.y) * s + oy).floor()),
        clamp_i32(((f64::from(clip.x) + f64::from(clip.width)) * s + ox).ceil()),
        clamp_i32(((f64::from(clip.y) + f64::from(clip.height)) * s + oy).ceil()),
    ]
}

/// How finely a partly covered pixel is split: 4×4, and finer (up to 32×32)
/// while one sub-pixel would still span more than a quarter of the
/// period of a repeating gradient, so the colour of
/// the covered part is resolved where a fine pattern meets an edge. `rel`
/// is the pixel's centre relative to the field's origin. (CPU only: a
/// partly covered pixel is the share's, `edges.rs`.)
pub(crate) fn edge_subdivisions(resolved: &Resolved, rel: [f32; 2], inverse: f32) -> i32 {
    let mut n = 4;
    let Some(period) = resolved.period() else {
        return n;
    };
    let g = resolved.field().gradient_at(rel);
    // `t` per device pixel along each device axis.
    let span = (g[0].abs() + g[1].abs()) * inverse;
    while n < 32 && span / n as f32 > 0.25 * period {
        n *= 2;
    }
    n
}

/// Backend operations required by [`GradientLayer`]. Separate from
/// [`crate::TextureRenderer`], so third-party renderer wrappers delegate
/// only what they support.
pub trait GradientRenderer: renderer::Renderer {
    /// How the backend stores and blends colour (D62): `wgpu` in linear
    /// light (`Encoding::Linear`), stock `iced_tiny_skia` as sRGB-encoded
    /// bytes (`Encoding::Srgb`). A gradient is resolved for it, so each
    /// backend is exact within its own storage.
    fn gradient_encoding(&self) -> Encoding;

    /// Draws `paint`, under the renderer's current clip and transformation.
    /// `cache` belongs to the drawing widget (or the display list that
    /// captured it) and may retain a software raster. Backends can draw every
    /// paint with [`GradientPaint::rasterize`].
    fn draw_gradient(&mut self, paint: &GradientPaint, cache: &GradientCache);

    /// While drawing into a layer's texture, the map from the current space
    /// into that layer's layout space (scrolls and transformations between
    /// included): where a fill tells its layer it painted. `None` (the
    /// default) when unknown; the fill then invalidates what it is drawn
    /// into whole.
    fn to_layer(&self) -> Option<iced_core::Transformation> {
        None
    }
}

/// Per-widget raster storage for [`GradientRenderer`] implementations: a
/// software renderer retains its last image here. Cloning shares it.
#[derive(Debug, Clone, Default)]
pub struct GradientCache {
    #[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
    pub(crate) raster: Rc<RefCell<Option<RasterSlot>>>,
}

/// A retained software raster.
#[derive(Debug)]
#[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
pub(crate) struct RasterSlot {
    #[cfg(feature = "tiny-skia")]
    pub(crate) raster: software::Raster,
}

/// A decorative, non-interactive gradient fill: a CSS gradient over a
/// rounded rectangle. Compose it with `stack`: put size-defining content
/// first and this fill second to overlay it, or a sized fill first to make
/// a background.
///
/// Its gradient and opacity are read in `draw` and marked
/// [`Tier::Paint`]: an animated gradient requests frames only while it
/// moves, and a change invalidates only its own area of an enclosing
/// [`crate::Layer`]'s texture.
#[derive(Debug, Clone)]
pub struct GradientLayer {
    gradient: Anim<GradientMix>,
    opacity: Anim<f32>,
    corners: Corners,
    gradient_box: Option<Rectangle>,
    dither: bool,
    width: Length,
    height: Length,
}

/// A gradient fill layer. No events are captured and no messages emitted.
///
/// ```no_run
/// use iced::{Color, widget::{container, text}};
/// use iced_texture_cache::{gradient, stack};
/// use iced_texture_cache::iced_animate::gradient::{Gradient, Side};
/// let fill = Gradient::linear(Side::Right)
///     .stop(Color::from_rgb(0.1, 0.8, 0.3))
///     .stop(Color::TRANSPARENT);
/// let _: iced_texture_cache::Element<'_, ()> = stack![
///     gradient(fill).width(320).height(180).border_radius(20.0),
///     container(text("Ready to play")).padding(24),
/// ].into();
/// ```
///
/// It takes a [`Gradient`], a [`GradientMix`] (a cross-fade), or a handle
/// on either: [`Motion::to`](iced_animate::Motion::to) of a gradient
/// animates it (CSS Images 4 §7.4, cross-fading what does not
/// interpolate).
#[must_use]
pub fn gradient(gradient: impl Into<Anim<GradientMix>>) -> GradientLayer {
    let gradient = gradient.into();
    gradient.mark_tier(Tier::Paint);
    GradientLayer {
        gradient,
        opacity: 1.0.into(),
        corners: Corners::default(),
        gradient_box: None,
        dither: true,
        width: Length::Fill,
        height: Length::Fill,
    }
}

impl GradientLayer {
    /// Animated opacity. Non-finite or non-positive opacity paints nothing.
    #[must_use]
    pub fn opacity(mut self, opacity: impl Into<Anim<f32>>) -> Self {
        self.opacity = opacity.into();
        self.opacity.mark_tier(Tier::Paint);
        self
    }

    /// Circular corner radii in logical pixels. Does not clip siblings.
    #[must_use]
    pub fn border_radius(mut self, radius: impl Into<border::Radius>) -> Self {
        self.corners = radius.into().into();
        self
    }

    /// Elliptical corner radii in logical pixels.
    #[must_use]
    pub fn corners(mut self, corners: Corners) -> Self {
        self.corners = corners;
        self
    }

    /// The gradient box, relative to the layer's top-left corner; the
    /// layer's own bounds by default. The gradient is drawn once over it
    /// (CSS `no-repeat`), clipped to the layer's rounded rectangle.
    #[must_use]
    pub fn gradient_box(mut self, gradient_box: Rectangle) -> Self {
        self.gradient_box = Some(gradient_box);
        self
    }

    /// Whether to dither (on by default). Dithering is deterministic: a
    /// fixed blue-noise pattern anchored to the gradient box.
    #[must_use]
    pub fn dither(mut self, dither: bool) -> Self {
        self.dither = dither;
        self
    }

    /// Width; defaults to [`Length::Fill`].
    #[must_use]
    pub fn width(mut self, width: impl Into<Length>) -> Self {
        self.width = width.into();
        self
    }

    /// Height; defaults to [`Length::Fill`].
    #[must_use]
    pub fn height(mut self, height: impl Into<Length>) -> Self {
        self.height = height.into();
        self
    }

    fn paint(
        &self,
        bounds: Rectangle,
        viewport: &Rectangle,
        encoding: Encoding,
    ) -> Option<PaintInputs> {
        let opacity = self.opacity.get();
        if !opacity.is_finite() || opacity <= 0.0 || !drawable_bounds(bounds) {
            return None;
        }
        let visible = bounds.intersection(viewport)?;
        let local = self
            .gradient_box
            .unwrap_or(Rectangle::with_size(bounds.size()));
        let gradient_box = Rectangle {
            x: bounds.x + local.x,
            y: bounds.y + local.y,
            ..local
        };
        if !drawable_bounds(gradient_box) || visible.intersection(&gradient_box).is_none() {
            return None;
        }
        let gradient = self.gradient.get();
        (!gradient.terms().is_empty()).then_some(PaintInputs {
            gradient,
            bounds,
            gradient_box,
            corners: self.corners,
            opacity: opacity.min(1.0),
            dither: self.dither,
            encoding,
        })
    }
}

/// Update compares the inputs without resolving them. Only a draw may fix a
/// snapshot's logical size, since the box can change between update and draw.
#[derive(Debug, PartialEq)]
struct PaintInputs {
    gradient: GradientMix,
    bounds: Rectangle,
    gradient_box: Rectangle,
    corners: Corners,
    opacity: f32,
    dither: bool,
    encoding: Encoding,
}

impl PaintInputs {
    fn resolve(&self, state: &State) -> Option<GradientPaint> {
        let terms = state.resolve(&self.gradient, self.gradient_box.size(), self.encoding)?;
        let paint = GradientPaint::mixed(terms, self.bounds)
            .with_corners(self.corners)
            .with_gradient_box(self.gradient_box)
            .with_opacity(self.opacity)
            .with_dither(self.dither);
        paint.drawable().then_some(paint)
    }
}

/// The widget's state: the gradient last resolved (and for what), the paint
/// last drawn, and the software raster.
#[derive(Debug, Default)]
struct State {
    /// The layer this fill is baked into, while it paints anything: the
    /// layer a removed fill tells where it was last drawn (`drawn`, see
    /// `Drop`).
    painted: Option<crate::TextureCache>,
    /// At the last draw: the map into the enclosing layer's layout space,
    /// and the region painted there (both `None` when not drawn into a
    /// layer's texture). Everything that later tells the layer where this
    /// fill was — a change, a removal — reads it here, so it is always the
    /// latest draw's.
    drawn: std::cell::Cell<Option<(iced_core::Transformation, Rectangle)>>,
    /// The gradients last resolved, and for what box: a cross-fade's
    /// terms that do not move are resolved once.
    resolved: RefCell<Vec<(Gradient, Size, Arc<Resolved>)>>,
    /// The snapshots of the cross-fade last drawn, rasterised once each.
    snapshots: RefCell<Vec<Arc<SnapshotRaster>>>,
    /// The storage encoding `resolved` and `snapshots` were made for.
    encoding: std::cell::Cell<Option<Encoding>>,
    /// `None` before the first update; then the paint, or `None` when
    /// nothing is painted.
    #[allow(clippy::option_option)]
    paint: Option<Option<PaintInputs>>,
    cache: GradientCache,
}

/// A fill removed from its layer's content tells that layer the region it
/// painted at its last draw, as a changed one does: nothing else redraws a
/// baked texture, and no application invalidation is needed. The ancestors
/// further out learn of it from the layer's own invalidation when it next
/// updates.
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

impl State {
    /// `mix`'s terms, resolved for a gradient box of `size`; `None` when
    /// nothing in it resolves.
    fn resolve(
        &self,
        mix: &GradientMix,
        size: Size,
        encoding: Encoding,
    ) -> Option<Arc<[(f32, PaintTerm)]>> {
        let mut resolved = self.resolved.borrow_mut();
        let mut snapshots = self.snapshots.borrow_mut();
        // Resolved for another backend's storage: nothing kept applies.
        if self.encoding.replace(Some(encoding)) != Some(encoding) {
            resolved.clear();
            snapshots.clear();
        }
        let mut kept_resolved = Vec::with_capacity(mix.terms().len());
        let mut kept_snapshots = Vec::new();
        let mut terms = Vec::with_capacity(mix.terms().len());
        for (weight, term) in mix.terms() {
            match term {
                MixTerm::Gradient(gradient) => {
                    let known = resolved
                        .iter()
                        .find(|(g, s, _)| *s == size && g == gradient)
                        .map(|(_, _, r)| Arc::clone(r));
                    let made = known.or_else(|| match gradient.resolve_for(size, encoding) {
                        Ok(r) => Some(Arc::new(r)),
                        Err(error) => {
                            log::error!("an invalid gradient paints nothing: {error}");
                            None
                        }
                    });
                    if let Some(r) = made {
                        kept_resolved.push((gradient.clone(), size, Arc::clone(&r)));
                        terms.push((*weight, PaintTerm::Gradient(r)));
                    }
                }
                MixTerm::Snapshot(snapshot) => {
                    let known = snapshots
                        .iter()
                        .find(|raster| raster.id == snapshot.id())
                        .cloned();
                    let made = known
                        .or_else(|| SnapshotRaster::new(snapshot, size, encoding).map(Arc::new));
                    if let Some(raster) = made {
                        kept_snapshots.push(Arc::clone(&raster));
                        terms.push((*weight, PaintTerm::Snapshot(raster)));
                    }
                }
            }
        }
        *resolved = kept_resolved;
        *snapshots = kept_snapshots;
        if terms.is_empty() {
            return None;
        }
        iced_animate::gradient::motion::normalise(&mut terms);
        terms.retain(|(w, _)| *w > 0.0);
        (!terms.is_empty()).then(|| terms.into())
    }
}

impl<Message, Theme, Renderer: GradientRenderer> Widget<Message, Theme, Renderer>
    for GradientLayer
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::default())
    }

    fn size(&self) -> Size<Length> {
        Size::new(self.width, self.height)
    }

    fn layout(&mut self, _: &mut Tree, _: &Renderer, limits: &layout::Limits) -> layout::Node {
        layout::atomic(limits, self.width, self.height)
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        _: &Event,
        layout: layout::Layout<'_>,
        _: mouse::Cursor,
        renderer: &Renderer,
        _: &mut dyn iced_core::Clipboard,
        shell: &mut Shell<'_, Message>,
        _: &Rectangle,
    ) {
        let state = tree.state.downcast_mut::<State>();
        let bounds = layout.bounds();
        // A retained layer may have drawn more than the update viewport.
        // Track changes across the whole fill so those pixels are invalidated.
        let paint = self.paint(bounds, &bounds, renderer.gradient_encoding());
        if state.paint.as_ref() != Some(&paint) {
            // Only what this fill covers is stale, before and after, in
            // the enclosing layer's own space: where it was painted at the
            // last draw, and where it will be under the same map. With no
            // map known (never drawn into a layer), everything is.
            match state.drawn.get() {
                Some((map, old)) => {
                    crate::ancestors::invalidate_ancestors_region(old.union(&(bounds * map)));
                }
                None => crate::ancestors::invalidate_ancestors_whole(),
            }
            state.paint = Some(paint);
            shell.request_redraw();
        }
        // Into which layer it is painted: kept for a removal, which tells
        // it the region of the latest draw.
        state.painted = if matches!(state.paint, Some(Some(_))) {
            crate::ancestors::innermost_cache()
        } else {
            None
        };
        if self.gradient.is_animating() || self.opacity.is_animating() {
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
        if let Some(paint) = self
            .paint(bounds, viewport, renderer.gradient_encoding())
            .and_then(|inputs| inputs.resolve(state))
        {
            renderer.draw_gradient(&paint.with_visible(*viewport), &state.cache);
            state
                .drawn
                .set(renderer.to_layer().map(|map| (map, bounds * map)));
        }
    }
}

impl<'a, Message: 'a, Theme: 'a, Renderer: GradientRenderer + 'a> From<GradientLayer>
    for Element<'a, Message, Theme, Renderer>
{
    fn from(layer: GradientLayer) -> Self {
        Self::new(layer)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod anchor_tests {
    use super::*;

    /// Review round 6, class audit: the dither's anchor and the field's
    /// origin are placed from the box's logical corner in `f64`, not from
    /// its device corner rounded to `f32` (whole pixels off past 2²⁴ at a
    /// scale that is not a power of two). A box at x = 33 554 436 under
    /// 1.5×: its corner is at device 50 331 654 exactly, phase 6 in the
    /// noise's 64 (rounded to `f32`, 50 331 652 or 56: phase 4 or 8).
    #[test]
    fn far_corners_are_placed_exactly() {
        let g = iced_animate::gradient::Gradient::linear(iced_animate::gradient::Side::Right)
            .stop(iced_core::Color::BLACK)
            .stop(iced_core::Color::WHITE);
        let resolved = Arc::new(g.resolve(Size::new(100.0, 10.0)).unwrap());
        let shape = Rectangle::new(
            iced_core::Point::new(33_554_436.0, 0.0),
            Size::new(100.0, 10.0),
        );
        let device = GradientPaint::new(Arc::clone(&resolved), shape)
            .device(1.5, [0.0, 0.0])
            .expect("drawable");
        assert_eq!(device.anchor, [6, 0]);
        assert_eq!(device.squares, [6, 0]);
        assert_eq!(device.box_origin(), [50_331_654.0, 0.0]);
        // Measured from a whole device pixel near the point asked for,
        // which `f32` holds; its place in the box from the exact corner.
        let terms = [(1.0, PaintTerm::Gradient(Arc::clone(&resolved)))];
        let local = device.localise(&terms, [50_331_700.4, 3.0]);
        assert_eq!(local.origins, [[50_331_700.0, 3.0]]);
        let PaintTerm::Gradient(measured) = &local.terms[0].1 else {
            unreachable!("a gradient")
        };
        let along = (50_331_700.0 - 50_331_654.0) / 1.5;
        assert!(
            (measured.origin_t() - along).abs() < 1e-6,
            "{}",
            measured.origin_t()
        );
    }
}
