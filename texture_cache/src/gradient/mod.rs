//! Gradient paint: a CSS gradient ([`iced_animate::gradient`]) filling a
//! rounded rectangle, on both backends.
//!
//! A resolved gradient is baked into a piecewise-linear ramp in the
//! renderer's storage encoding; each draw packs its terms' ramps measured
//! from one reference pixel ([`ramp`]) and evaluates them per pixel: the
//! GPU with `shader/gradient.wgsl` inside iced's render pass, the software
//! backend with the same arithmetic in Rust into a retained image.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use iced_animate::__internal::dither;
use iced_animate::__internal::geometry::{self, RoundedRect};
use iced_animate::gradient::{Encoding, Gradient, GradientMix, MixTerm, Resolved};
use iced_animate::{Anim, Tier};
use iced_core::widget::{Tree, Widget, tree};
use iced_core::{Element, Event, Length, Rectangle, Shell, Size, border, layout, mouse, renderer};

#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
pub(crate) mod mix;
pub(crate) use mix::{PaintTerm, SnapshotRaster};
pub(crate) mod ramp;
#[cfg(feature = "tiny-skia")]
pub(crate) mod software;

/// Each corner's radii `(rx, ry)` in logical pixels (CSS `border-radius`).
pub use iced_animate::Corners;

/// What a [`GradientPaint`] paints: a [`Gradient`], a [`GradientMix`] (a
/// cross-fade), or a gradient already [`Resolved`]. The paint resolves it
/// for its gradient box (again, when the box's size changes).
#[derive(Debug, Clone)]
pub struct PaintSource(Source);

#[derive(Debug, Clone)]
enum Source {
    Mix(GradientMix),
    Resolved(Arc<Resolved>),
}

impl From<Gradient> for PaintSource {
    fn from(gradient: Gradient) -> Self {
        Self(Source::Mix(gradient.into()))
    }
}

impl From<GradientMix> for PaintSource {
    fn from(mix: GradientMix) -> Self {
        Self(Source::Mix(mix))
    }
}

impl From<Arc<Resolved>> for PaintSource {
    fn from(resolved: Arc<Resolved>) -> Self {
        Self(Source::Resolved(resolved))
    }
}

impl From<Resolved> for PaintSource {
    fn from(resolved: Resolved) -> Self {
        Self(Source::Resolved(Arc::new(resolved)))
    }
}

/// `mix`'s terms resolved for a gradient box of `size`: those that resolve,
/// their weights normalised. Empty when none does.
fn resolve_mix(mix: &GradientMix, size: Size) -> Vec<(f32, PaintTerm)> {
    let mut terms = Vec::with_capacity(mix.terms().len());
    for (weight, term) in mix.terms() {
        match term {
            MixTerm::Gradient(gradient) => match gradient.resolve(size) {
                Ok(resolved) => terms.push((*weight, PaintTerm::Gradient(Arc::new(resolved)))),
                Err(error) => log::error!("an invalid gradient paints nothing: {error}"),
            },
            MixTerm::Snapshot(snapshot) => {
                if let Some(raster) = SnapshotRaster::new(snapshot, size) {
                    terms.push((*weight, PaintTerm::Snapshot(Arc::new(raster))));
                }
            }
        }
    }
    normalised(terms)
}

fn normalised(mut terms: Vec<(f32, PaintTerm)>) -> Vec<(f32, PaintTerm)> {
    iced_animate::gradient::motion::normalise(&mut terms);
    terms.retain(|(w, _)| *w > 0.0);
    terms
}

/// One gradient fill, ready for a [`GradientRenderer`]: a gradient or a
/// cross-fade painted over a rounded rectangle.
///
/// The **shape** is what is painted (CSS's background-clip area); the
/// **gradient box** is the image's own box (CSS's background positioning
/// area). The gradient is evaluated in gradient-box coordinates and drawn
/// once, over the box (CSS `no-repeat`): inside the shape and outside the
/// box nothing is painted. Both rectangles are in the renderer's logical
/// coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientPaint {
    /// The cross-fade's terms (one, for a plain gradient), resolved for
    /// the gradient box, weights summing to 1.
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
    /// `source` filling `shape`, with the gradient box the shape itself,
    /// square corners, full opacity and dithering on. A gradient that does
    /// not resolve paints nothing (logged).
    #[must_use]
    pub fn new(source: impl Into<PaintSource>, shape: Rectangle) -> Self {
        let terms = match source.into().0 {
            Source::Mix(mix) => resolve_mix(&mix, shape.size()),
            Source::Resolved(resolved) => vec![(1.0, PaintTerm::Gradient(resolved))],
        };
        Self::mixed(terms.into(), shape).resized()
    }

    /// A cross-fade of `terms` (resolved for the box) filling `shape`.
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

    /// The gradient terms resolved again where they were resolved for
    /// another size than the gradient box's. (A snapshot keeps the raster
    /// of the box it was first drawn in, stretched over the box.)
    fn resized(mut self) -> Self {
        let size = self.gradient_box.size();
        let stale = |term: &PaintTerm| match term {
            PaintTerm::Gradient(resolved) => resolved.size() != size,
            PaintTerm::Snapshot(_) => false,
        };
        if self.terms.iter().any(|(_, term)| stale(term)) {
            let terms = self
                .terms
                .iter()
                .filter_map(|(weight, term)| {
                    let term = match term {
                        PaintTerm::Gradient(resolved) if resolved.size() != size => {
                            match resolved.gradient().resolve(size) {
                                Ok(resolved) => PaintTerm::Gradient(Arc::new(resolved)),
                                Err(error) => {
                                    log::error!("an invalid gradient paints nothing: {error}");
                                    return None;
                                }
                            }
                        }
                        term => term.clone(),
                    };
                    Some((*weight, term))
                })
                .collect();
            self.terms = normalised(terms).into();
        }
        self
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

    /// The same paint with this gradient box (its terms resolved again
    /// for its size, when that changes).
    #[must_use]
    pub fn with_gradient_box(mut self, gradient_box: Rectangle) -> Self {
        self.gradient_box = gradient_box;
        self.resized()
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

    /// Rasterizes the fill, including cross-fades and frozen snapshots, as
    /// the software backend draws it. The logical-to-device map is
    /// `device = logical * scale + offset`. Supply the current device clip
    /// intersected with the target bounds, as `[left, top, right, bottom)`.
    /// The paint's visible hint also limits the output. Clipping preserves
    /// the positions of the gradient and dither.
    ///
    /// `write` receives each non-overlapping tile's device rectangle and its
    /// RGBA8 pixels in row-major order. Composite them source-over at 1:1.
    /// Coverage and opacity are already applied. The colour is computed
    /// premultiplied in `encoding` and stored as `storage` says:
    /// [`dither::Storage::AsComputed`] stores those values directly,
    /// [`dither::Storage::Srgb`] sRGB-encodes premultiplied linear values
    /// (with [`Encoding::Linear`]). Empty draws produce no tiles.
    pub fn rasterize(
        &self,
        scale: f32,
        offset: [f32; 2],
        clip: [i32; 4],
        encoding: Encoding,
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
                write(rect, &device.shade_rect(&self.terms, rect, encoding));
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
        let offset = offset.map(f64::from);
        let map = |r: Rectangle| {
            [
                f64::from(r.x) * scale64 + offset[0],
                f64::from(r.y) * scale64 + offset[1],
                (f64::from(r.x) + f64::from(r.width)) * scale64 + offset[0],
                (f64::from(r.y) + f64::from(r.height)) * scale64 + offset[1],
            ]
        };
        let shape = map(self.shape);
        let boxed = map(self.gradient_box);
        // Painted only inside the shape and inside the single tile (the box).
        let rect = [
            shape[0].max(boxed[0]),
            shape[1].max(boxed[1]),
            shape[2].min(boxed[2]),
            shape[3].min(boxed[3]),
        ];
        if !(rect[2] > rect[0] && rect[3] > rect[1]) {
            return None;
        }
        let clamp_i32 = |v: f64| v.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let radii =
            geometry::normalise_radii(self.shape.width, self.shape.height, self.corners.radii())
                .map(|r| r.map(|v| v * scale));
        Some(Device {
            shape,
            rect,
            radii,
            box_origin: [boxed[0], boxed[1]],
            box_size: self.gradient_box.size(),
            scale: scale64,
            pixels: [
                clamp_i32(rect[0].floor()),
                clamp_i32(rect[1].floor()),
                clamp_i32(rect[2].ceil()),
                clamp_i32(rect[3].ceil()),
            ],
            anchor: [0, 1].map(|i| dither_phase(boxed[i])),
            opacity: self.opacity.min(1.0),
            dither: self.dither,
            storage: dither::Storage::AsComputed,
        })
    }
}

/// A paint placed in device pixels, everything in `f64` until a draw
/// measures it from its reference pixel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Device {
    /// The shape's own rectangle, which the corners are measured from.
    pub(crate) shape: [f64; 4],
    /// The painted area's straight edges: shape ∩ box.
    pub(crate) rect: [f64; 4],
    /// The shape's corner radii, device pixels.
    pub(crate) radii: [[f32; 2]; 4],
    /// The gradient box's top-left corner.
    pub(crate) box_origin: [f64; 2],
    /// The gradient box's size, in logical pixels (what a snapshot's
    /// raster is stretched over).
    pub(crate) box_size: Size,
    /// Device pixels per logical pixel.
    pub(crate) scale: f64,
    /// The whole device pixels touched: `[left, top, right, bottom)`.
    pub(crate) pixels: [i32; 4],
    /// The dither pattern's anchor: the phase of the box's rounded origin
    /// in the noise's period (`0..64`; see [`dither_phase`]).
    pub(crate) anchor: [i32; 2],
    pub(crate) opacity: f32,
    pub(crate) dither: bool,
    /// How the target stores the values: dithered and quantised in that
    /// encoding.
    pub(crate) storage: dither::Storage,
}

/// What one draw evaluates: its packed terms and its parameters, measured
/// from the reference pixel `reference`.
pub(crate) struct Draw {
    pub(crate) reference: [f64; 2],
    pub(crate) store: ramp::Store,
    pub(crate) params: ramp::Params,
}

impl Device {
    /// The window a draw measured from the device pixel `reference`
    /// measures the gradient from, in the box.
    pub(crate) fn window(&self, reference: [f64; 2]) -> ramp::Window {
        ramp::Window {
            reference: [0, 1].map(|i| (reference[i] - self.box_origin[i]) / self.scale),
        }
    }

    /// The draw's shared parameters, measured from `reference`.
    pub(crate) fn params(&self, reference: [f64; 2]) -> ramp::Params {
        let rel = |r: [f64; 4]| {
            [
                (r[0] - reference[0]) as f32,
                (r[1] - reference[1]) as f32,
                (r[2] - reference[0]) as f32,
                (r[3] - reference[1]) as f32,
            ]
        };
        ramp::Params {
            inv_scale: (1.0 / self.scale) as f32,
            rect: rel(self.rect),
            corners: RoundedRect {
                rect: rel(self.shape),
                radii: self.radii,
            },
            opacity: self.opacity,
        }
    }

    /// `terms` packed for a CPU draw measured from `reference` (snapshot
    /// texels addressed in their whole grid).
    pub(crate) fn draw(
        &self,
        terms: &[(f32, PaintTerm)],
        encoding: Encoding,
        reference: [f64; 2],
    ) -> Draw {
        let window = self.window(reference);
        let mut store = ramp::Store::with_terms(terms.len());
        for (weight, term) in terms {
            match term {
                PaintTerm::Gradient(resolved) => {
                    let ramp = resolved.baked_ramp(encoding);
                    store.push_ramp(ramp, *weight, &window, usize::MAX, 0);
                }
                PaintTerm::Snapshot(raster) => {
                    let (k, offset) = raster.grid(self.scale as f32, encoding).placement(
                        self.box_size,
                        self.scale,
                        self.box_origin,
                        reference,
                    );
                    store.push_snapshot(*weight, k, offset);
                }
            }
        }
        Draw {
            reference,
            store,
            params: self.params(reference),
        }
    }

    fn noise(&self, x: i32, y: i32) -> [f32; 4] {
        let u = pixel_phase(x, self.anchor[0]);
        let v = pixel_phase(y, self.anchor[1]);
        [0, 1, 2, 3].map(|c| dither::noise(u, v, c))
    }

    /// The stored bytes of the device pixels `rect` (`[left, top, right,
    /// bottom)`), rows top to bottom.
    ///
    /// Each pixel is measured from the centre of the [`CELL`]-pixel square
    /// of the device grid it lies in, so its bytes depend only on the pixel,
    /// never on the rectangle asked for: a raster split anywhere (strips,
    /// tiles) is the same bytes as whole.
    #[allow(
        clippy::cast_possible_wrap,
        reason = "pixel and cell indices are far below i64::MAX"
    )]
    pub(crate) fn shade_rect(
        &self,
        terms: &[(f32, PaintTerm)],
        rect: [i32; 4],
        encoding: Encoding,
    ) -> Vec<[u8; 4]> {
        use rayon::prelude::*;

        let width = usize::try_from(i64::from(rect[2]) - i64::from(rect[0])).unwrap_or(0);
        let height = usize::try_from(i64::from(rect[3]) - i64::from(rect[1])).unwrap_or(0);
        let mut out = vec![[0_u8; 4]; width * height];
        if out.is_empty() {
            return out;
        }
        let cell = |v: i64| v.div_euclid(CELL);
        let (cx0, cy0) = (cell(i64::from(rect[0])), cell(i64::from(rect[1])));
        let columns = (cell(i64::from(rect[2]) - 1) - cx0 + 1) as usize;
        let rows = (cell(i64::from(rect[3]) - 1) - cy0 + 1) as usize;
        let centre = |c: i64| (c * CELL + CELL / 2) as f64;
        let draws: Vec<Draw> = (0..columns * rows)
            .into_par_iter()
            .map(|k| {
                let reference = [
                    centre(cx0 + (k % columns) as i64),
                    centre(cy0 + (k / columns) as i64),
                ];
                self.draw(terms, encoding, reference)
            })
            .collect();
        let snapshot = terms.iter().find_map(|(_, term)| match term {
            PaintTerm::Snapshot(raster) => Some(raster.grid(self.scale as f32, encoding)),
            PaintTerm::Gradient(_) => None,
        });
        if let Some(grid) = &snapshot {
            grid.prepare_rect(rect, self.box_origin, self.scale as f32, self.box_size);
        }
        let shade_row = |row: usize, pixels: &mut [[u8; 4]]| {
            let mut cursor = mix::TileCursor::default();
            let y = i64::from(rect[1]) + row as i64;
            let cy = (cell(y) - cy0) as usize;
            for (i, pixel) in pixels.iter_mut().enumerate() {
                let x = i64::from(rect[0]) + i as i64;
                let draw = &draws[cy * columns + (cell(x) - cx0) as usize];
                let p_rel = [
                    (x as f64 + 0.5 - draw.reference[0]) as f32,
                    (y as f64 + 0.5 - draw.reference[1]) as f32,
                ];
                // A snapshot is sampled at the pixel's centre placed in `f64`,
                // as the GPU pre-samples a minified one: its packed `f32`
                // texel coordinates would be the grid's spacing out where a
                // pixel spans millions of texels.
                let mut sample = |_: [f32; 2]| {
                    snapshot.as_ref().map_or([0.0; 4], |grid| {
                        grid.sample_device(
                            &mut cursor,
                            [x as f64 + 0.5, y as f64 + 0.5],
                            self.box_origin,
                            self.scale as f32,
                            self.box_size,
                        )
                    })
                };
                *pixel = match draw.store.shade(&draw.params, p_rel, &mut sample) {
                    None => [0; 4],
                    Some((color, flat)) => {
                        let noise = (self.dither && !flat).then(|| self.noise(x as i32, y as i32));
                        dither::quantise(color, noise, self.storage)
                    }
                };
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

/// The side, in device pixels, of the squares the software raster
/// measures each pixel from the centre of (see [`Device::shade_rect`]).
pub(crate) const CELL: i64 = 256;

/// The period, in device pixels along each axis, of the dither's blue
/// noise (`dither::BLUE_NOISE` is 64×64).
const NOISE_PERIOD: i32 = 64;

/// The dither's anchor along one axis: the phase, in `0..64`, of the
/// device coordinate `origin` (placed in `f64`) rounded to a whole pixel.
/// Half-pixel values round towards `+∞` so shifting `origin` by any whole
/// pixel grid offset preserves the phase even when crossing zero. The noise
/// repeats every 64 pixels, so the phase is all of the anchor that matters,
/// and it is exact for every finite `origin`, where an `i32` would saturate.
/// Not finite (no such paint draws): 0. The shader receives this phase, so
/// its integer arithmetic stays small too.
pub(crate) fn dither_phase(origin: f64) -> i32 {
    if !origin.is_finite() {
        return 0;
    }
    let rounded = if origin.fract() == 0.0 {
        origin
    } else {
        origin.floor() + f64::from(origin.rem_euclid(1.0) >= 0.5)
    };
    rounded.rem_euclid(f64::from(NOISE_PERIOD)) as i32
}

/// The dither's anchor along one axis in a target shifted by whole device
/// pixels `grid` (`record_in_grid`): the unshifted phase of `origin`, moved
/// into target pixel coordinates in exact modular integer arithmetic so no
/// `enter_grid` translation or floating-point subtraction can flip a `.5` tie.
#[cfg(feature = "wgpu")]
pub(crate) fn dither_phase_in_grid(origin: f64, grid: i32) -> i32 {
    (dither_phase(origin) - grid.rem_euclid(NOISE_PERIOD)).rem_euclid(NOISE_PERIOD)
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

/// Backend operations required by [`GradientLayer`]. Separate from
/// [`crate::TextureRenderer`], so third-party renderer wrappers delegate
/// only what they support.
pub trait GradientRenderer: renderer::Renderer {
    /// How the backend stores and blends colour: `wgpu` in linear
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

    fn paint(&self, bounds: Rectangle, viewport: &Rectangle) -> Option<PaintInputs> {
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
}

impl PaintInputs {
    fn resolve(&self, state: &State) -> Option<GradientPaint> {
        let terms = state.resolve(&self.gradient, self.gradient_box.size())?;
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
    fn resolve(&self, mix: &GradientMix, size: Size) -> Option<Arc<[(f32, PaintTerm)]>> {
        let mut resolved = self.resolved.borrow_mut();
        let mut snapshots = self.snapshots.borrow_mut();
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
                    let made = known.or_else(|| match gradient.resolve(size) {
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
                    let made = known.or_else(|| {
                        snapshot
                            .parent()
                            .and_then(|(parent_id, parent_weight, added)| {
                                let parent = snapshots.iter().find(|raster| {
                                    raster.id == parent_id && raster.size() == size
                                })?;
                                SnapshotRaster::from_parent(
                                    snapshot,
                                    size,
                                    parent,
                                    parent_weight,
                                    added,
                                    &resolved,
                                )
                            })
                            .or_else(|| SnapshotRaster::new(snapshot, size))
                            .map(Arc::new)
                    });
                    if let Some(raster) = made {
                        kept_snapshots.push(Arc::clone(&raster));
                        terms.push((*weight, PaintTerm::Snapshot(raster)));
                    }
                }
            }
        }
        *resolved = kept_resolved;
        *snapshots = kept_snapshots;
        let terms = normalised(terms);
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
        _: &Renderer,
        _: &mut dyn iced_core::Clipboard,
        shell: &mut Shell<'_, Message>,
        _: &Rectangle,
    ) {
        let state = tree.state.downcast_mut::<State>();
        let bounds = layout.bounds();
        // A retained layer may have drawn more than the update viewport.
        // Track changes across the whole fill so those pixels are invalidated.
        let paint = self.paint(bounds, &bounds);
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
            .paint(bounds, viewport)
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

    /// The dither's anchor and the gradient's reference are placed from
    /// the box's logical corner in `f64`, not from its device corner
    /// rounded to `f32` (whole pixels off past 2²⁴ at a scale that is not
    /// a power of two). A box at x = 33 554 436 under 1.5×: its corner is
    /// at device 50 331 654 exactly, phase 6 in the noise's 64 (rounded to
    /// `f32`, 50 331 652 or 56: phase 4 or 8).
    #[test]
    fn far_corners_are_placed_exactly() {
        let g = iced_animate::gradient::Gradient::linear(iced_animate::gradient::Side::Right)
            .stop(iced_core::Color::BLACK)
            .stop(iced_core::Color::WHITE);
        let shape = Rectangle::new(
            iced_core::Point::new(33_554_436.0, 0.0),
            Size::new(100.0, 10.0),
        );
        let device = GradientPaint::new(g, shape)
            .device(1.5, [0.0, 0.0])
            .expect("drawable");
        assert_eq!(device.anchor, [6, 0]);
        assert_eq!(device.box_origin, [50_331_654.0, 0.0]);
        // A pixel's place in the box, from the exact corner.
        let window = device.window([50_331_700.0, 3.0]);
        let along = (50_331_700.0 - 50_331_654.0) / 1.5;
        assert_eq!(window.reference, [along, 2.0]);
    }
}
