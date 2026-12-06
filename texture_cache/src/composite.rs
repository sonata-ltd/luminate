//! Draws a cached texture as a textured quad through `iced_wgpu`'s custom
//! primitive API. The render pass viewport is already set to the primitive's
//! bounds, so one clip-space triangle that covers the viewport fills exactly
//! the composite rectangle.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use iced_core::{Rectangle, Size, border};
use iced_graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};

use iced_animate::transform::{Affine, Homography};

use crate::filter::FilterQuality;
use crate::geometry::{Cut, clamp_radii};
use crate::warp::Warp;

pub(crate) const SHADER: &str = concat!(
    include_str!("shader/composite.wgsl"),
    include_str!("shader/warp.wgsl"),
);

/// Instances a single texture can be composited per frame before its params
/// buffer grows.
const INITIAL_INSTANCES: u32 = 4;

/// Consecutive underutilised frames before oversized `Binding::params` buffers
/// or extra/oversized `ClipStorage::pages` are reclaimed.
const IDLE_SHRINK_FRAMES: u32 = 60;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    opacity: f32,
    /// The reconstruction kernel; see [`FilterQuality::shader_mode`].
    mode: f32,
    /// `1.0` when the mask cuts the shape's straight edges as well as its
    /// corners ([`Mask::edges`]), else `0.0`: WGSL uniforms carry no
    /// booleans.
    mask_edges: f32,
    /// How far the genie's stretch has run. `0.0`, with `warp_squash` at
    /// `0.0`, is no warp and the shader's fast path.
    warp_stretch: f32,
    /// Corners of the composited rectangle, in the same logical pixels as
    /// `size`: `[top_left, top_right, bottom_right, bottom_left]`, iced's
    /// own order, already clamped so that no two on one side overlap. All
    /// zero is a rectangle and takes the shader's fast path.
    radius: [f32; 4],
    /// The size of the **shape** being cut, in logical pixels — the space
    /// the radii are measured in.
    size: [f32; 2],
    /// How far the genie's squash has run: the travel along the axis.
    warp_squash: f32,
    /// The width of the band the rows converge on, as a fraction of the
    /// content's own width.
    warp_target_width: f32,
    /// The first row of [`Mask::to_shape`]: the shape's `x` from the
    /// primitive's `uv` (`[a, c, e]`), then nothing.
    mask_u: [f32; 4],
    /// The second row: the shape's `y` from `uv` (`[b, d, f]`), then
    /// nothing.
    mask_v: [f32; 4],
    /// The content's corner radii in device pixels, in anchor space (see
    /// [`Genie::anchor_corners`](crate::warp::Genie::anchor_corners)). The
    /// genie's mask needs real pixels: a radius in `uv` would squeeze along
    /// with the shape, which is the whole thing it exists to avoid.
    warp_radius: [f32; 4],
    /// How sharply a row's travel lags with its distance from the anchor.
    warp_stretch_power: f32,
    /// The side curve's control values, at the wide end and the neck end.
    warp_curve_in: f32,
    warp_curve_out: f32,
    /// Axis mirrors that put the genie's anchor corner at the origin, as
    /// `0.0` or `1.0`: WGSL uniforms carry no booleans.
    warp_flip_x: f32,
    warp_flip_y: f32,
    /// The content rectangle's size in device pixels, the units of
    /// `warp_radius`.
    warp_rect_width: f32,
    warp_rect_height: f32,
    /// How far from the anchor the last row is drawn, as a fraction of the
    /// content's height; see [`Genie::far_edge`](crate::Genie::far_edge).
    warp_far_edge: f32,
    /// Where the content rectangle sits inside the texture, in `uv`: its
    /// origin and its size. The texture carries padding around the content
    /// and the warp is defined on the content, so the shader maps into this
    /// frame before it warps and back out to sample.
    warp_inset_x: f32,
    warp_inset_y: f32,
    warp_span_x: f32,
    warp_span_y: f32,
    /// The first row of [`Projection`]: the texture's `u` from the
    /// primitive's `uv` (`[a, c, e]`), then the device pixels one unit of
    /// `u` spans across the quad's vertical edges.
    project_u: [f32; 4],
    /// The second row: `v` from `uv` (`[b, d, f]`), then the device pixels
    /// one unit of `v` spans across the horizontal edges.
    project_v: [f32; 4],
    /// The linear part of [`Mask::from_device`], `[a, b, c, d]`: the mask's
    /// distance is turned into device pixels along its own direction, so
    /// the ramp is one device pixel wide however the shape is stretched.
    /// Under perspective the shader measures it per pixel instead.
    mask_j: [f32; 4],
    /// The third row of [`Projection`]: the homogeneous `w` of the texture
    /// point from `uv` (`[g, h, i]`), then nothing. `(0, 0, 1)` for an
    /// affine composite, which then divides by exactly one.
    project_w: [f32; 4],
    /// The third row of [`Mask::to_shape`], as `project_w` for the mask.
    mask_w: [f32; 4],
    /// The primitive's size in device pixels, then `1.0` when the
    /// projection or the mask is projective, so the edge ramp and the
    /// mask's Jacobian are measured per pixel, else `0.0`; then nothing.
    drawn: [f32; 4],
    /// The clip luminate applies between a layer and its members: where its
    /// device half-planes start in the pipeline's clip storage, and how
    /// many there are (any number; see [`ClipStorage`]), then nothing.
    clip: [f32; 4],
    /// For a tile, the part of the layer it owns, in the layer's `uv`, as
    /// `[u0, v0, u1, v1]`, half-open; `u0 > u1` owns everything.
    owned: [f32; 4],
    /// Where the texture lies in the layer's texel grid: its first texel,
    /// then the layer's size in texels; `[0; 4]` for a texture that is the
    /// whole layer.
    window: [f32; 4],
    /// `[0, …]` (the first is unused: every read is texel by texel, D65);
    /// then how many `cut` rectangles; then the target's place in the
    /// device grid (`grid`, D28).
    sampling: [f32; 4],
    /// For a clip drawn from a coverage mask (`clip[2]` is `1`): the device
    /// pixels `[x0, y0, x1, y1)` the bound mask tile covers. See
    /// [`ClipStorage`]'s mask fallback.
    clip_mask: [f32; 4],
    /// The shape the composite is cut to in place of the quad's edges, its
    /// rectangles in the layer's `uv` as `[u0, v0, u1, v1]`; the first
    /// `sampling[1]` of them are used (none: the quad's edges). See
    /// [`CutUv`].
    cut: [[f32; 4]; Cut::INLINE_RECTS],
    /// The read object (`read::ReadMap::uniform`, D44 R2): `H′`'s rows
    /// with the pixel anchor `L` in the first two `w`s, then `[U.x, U.y,
    /// 0, 0]` (the third the guard's zero); `read_w[3]` is `0` for no read
    /// object (the projection's `uv` is read), `1` to read through it, `2`
    /// for a whole-texel copy (D52.3).
    read_u: [f32; 4],
    read_v: [f32; 4],
    read_w: [f32; 4],
    read_at: [f32; 4],
}

/// `owned` and `window` for a composite of a whole texture.
pub(crate) const EVERYTHING: [[f32; 4]; 2] = [[1.0, 0.0, 0.0, 1.0], [0.0; 4]];

const PARAMS_SIZE: u64 = std::mem::size_of::<Params>() as u64;
const _: () = assert!(PARAMS_SIZE == 512, "the WGSL `Params` struct is 512 bytes");

/// The byte stride between instances in a params buffer under a device's
/// `min_uniform_buffer_offset_alignment`.
fn params_stride(alignment: u32) -> u64 {
    PARAMS_SIZE.div_ceil(u64::from(alignment.max(1))) * u64::from(alignment.max(1))
}

/// An edge ramp so wide it never shows: the quad's edges are not
/// anti-aliased by an identity projection, whose quad is the primitive.
#[cfg(test)]
const NO_EDGE: f32 = 1.0e6;

/// Where each fragment of a composite's primitive reads its texture: the
/// map from the primitive's own `uv` (0..1 over the rectangle it is drawn
/// into) to the texture's (0..1 over the texture's bounds), and how wide the
/// quad's anti-aliased edge is.
///
/// A rotated or skewed composite is drawn as a primitive over the bounding
/// rectangle of its quad, and each fragment finds its texel through the
/// inverse map — the same arithmetic as the software backend's
/// `resample::Resample`, so the two agree. An axis-aligned one is drawn over
/// its quad grown by a pixel, where the map is a plain stretch. A pane of
/// frosted glass reads its blurred source the same way, through the inverse
/// of the map the source was drawn under.
///
/// Under perspective the map is projective: three rows, the fragment
/// divides by the third, and the edge ramp is measured per pixel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Projection {
    u: [f32; 4],
    v: [f32; 4],
    w: [f32; 4],
    /// The primitive's size in device pixels.
    drawn: (f32, f32),
    /// The largest `w` (of the uploaded, normalised map) a fragment may
    /// have to be drawn: the cut in front of the eye. `0` when there is
    /// none.
    limit: f32,
}

impl Projection {
    /// The primitive is the texture: `uv` reads it unchanged, and the edges
    /// are not ramped.
    #[cfg(test)]
    pub(crate) const IDENTITY: Self = Self {
        u: [1.0, 0.0, 0.0, NO_EDGE],
        v: [0.0, 1.0, 0.0, NO_EDGE],
        w: [0.0, 0.0, 1.0, 0.0],
        drawn: (1.0, 1.0),
        limit: 0.0,
    };

    /// The projection of a texture laid out at `bounds` (local units),
    /// drawn through `to_local` (device pixels to local units) into a
    /// primitive covering the device rectangle `drawn`. Under perspective,
    /// `w_limit` is the largest `w` of `to_local` a drawn pixel may have —
    /// `1 / near_cut` of the map, see `Homography::near_cut` — so the
    /// composite ends where its hit test does; `0` for none.
    pub(crate) fn new(
        to_local: Homography,
        bounds: Rectangle,
        drawn: Rectangle,
        w_limit: f32,
    ) -> Self {
        // Device pixel -> local -> texture uv, right-most first. The shader
        // feeds it the fragment's own pixel centre, which the rasteriser
        // places exactly, rather than a coordinate interpolated over the
        // primitive.
        let to_uv = Affine::with_scale(1.0 / bounds.width, 1.0 / bounds.height)
            * Affine::with_translation(iced_core::Vector::new(-bounds.x, -bounds.y));
        let size = (drawn.width, drawn.height);

        if let Some(to_local) = to_local.to_affine() {
            // `[a, b, c, d, e, f]`: `u` is the first row, `a·x + c·y + e`.
            let m = (to_uv * to_local).to_array();
            let (across_x, across_y) = crate::geometry::edge_scale(to_local);
            return Self {
                u: [m[0], m[2], m[4], across_x * bounds.width],
                v: [m[1], m[3], m[5], across_y * bounds.height],
                w: [0.0, 0.0, 1.0, 0.0],
                drawn: size,
                limit: 0.0,
            };
        }

        // Normalised: the per-pixel gradient squares `w`, which a map that
        // is merely a large or small multiple of an ordinary one would
        // overflow or underflow in `f32`. The cut is scaled with it: the
        // affine maps on either side of `to_local` leave its `w` unchanged.
        let (map, scale) = normalised_with_scale(Homography::from(to_uv) * to_local);
        let m = map.to_array();
        Self {
            u: [m[0], m[1], m[2], 0.0],
            v: [m[3], m[4], m[5], 0.0],
            w: [m[6], m[7], m[8], 0.0],
            drawn: size,
            limit: w_limit / scale,
        }
    }

    /// Whether the map divides: a composite under perspective.
    fn is_projective(self) -> bool {
        self.w[..3] != [0.0, 0.0, 1.0]
    }

    /// The map itself, device pixel to texture `uv`.
    pub(crate) fn homography(self) -> Homography {
        Homography::new([
            self.u[0], self.u[1], self.u[2], self.v[0], self.v[1], self.v[2], self.w[0], self.w[1],
            self.w[2],
        ])
    }

    /// The texture `uv` a device pixel reads, `None` behind the eye. The
    /// shader's `project`.
    #[cfg(test)]
    fn map(self, uv: iced_core::Point) -> Option<iced_core::Point> {
        self.homography().map_point(uv)
    }
}

/// `map` scaled so its `w` row is at most one in size, and the factor it was
/// divided by: one, exactly, for every affine map.
fn normalised_with_scale(map: Homography) -> (Homography, f32) {
    let h = map.to_array();
    let size = h[6].abs().max(h[7].abs()).max(h[8].abs());
    if size > 0.0 && size.is_finite() {
        (map.normalised(), size)
    } else {
        (map, 1.0)
    }
}

/// The rounded rectangle an instance cuts out of its quad, and where each of
/// the primitive's fragments lies in it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Mask {
    /// Corners of the shape, in logical pixels.
    pub(crate) corners: border::Radius,
    /// The shape's size, in logical pixels: the space `corners` are
    /// measured in.
    pub(crate) size: Size,
    /// The primitive's `uv` to a point of the shape, in logical pixels from
    /// its top-left; projective under perspective.
    ///
    /// A composite's shape is its content, laid out in the texture's own
    /// frame, so this is the [`Projection`] followed by the texture's
    /// stretch and the padding around the content. A pane of frosted glass
    /// is cut in its own frame instead, which turns with the pane rather
    /// than with its source.
    pub(crate) to_shape: Homography,
    /// Device pixels to points of the shape; only its linear part is read,
    /// to ramp the mask across one device pixel in every direction. Unused
    /// when `to_shape` is projective: the shader then measures the ramp per
    /// pixel.
    pub(crate) from_device: Affine,
    /// The largest `w` of `to_shape` a drawn fragment may have — the cut in
    /// front of the eye of a pane drawn under perspective — as for the
    /// projection; `0` for none.
    pub(crate) w_limit: f32,
    /// Whether the shape's straight edges are cut as well as its corners.
    /// A composite's quad is its texture's and is already cut by the
    /// projection's edge ramp; a pane's is not, since it is drawn over its
    /// source's texture.
    pub(crate) edges: bool,
}

impl Mask {
    /// The whole texture, drawn over a quad of `size` that is its own shape,
    /// under the identity projection.
    #[cfg(test)]
    pub(crate) fn whole(size: Size, corners: border::Radius) -> Self {
        Self {
            corners,
            size,
            to_shape: Affine::with_scale(size.width, size.height).into(),
            from_device: Affine::IDENTITY,
            edges: false,
            w_limit: 0.0,
        }
    }
}

/// The rectangle a warp is defined on, as the shader needs it: the
/// content's size and corners in device pixels and where it sits inside the
/// texture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Frame {
    /// The content's size in device pixels.
    width: f32,
    height: f32,
    /// Device pixels per logical pixel.
    scale: f32,
    /// The content's corners in device pixels, iced's order, clamped so no
    /// two on one side overlap.
    corners: [f32; 4],
    /// The content's origin and size inside the texture, in `uv`.
    inset: (f32, f32),
    span: (f32, f32),
}

impl Frame {
    pub(crate) fn reader_uniform(
        layer: Rectangle,
        outer: crate::warp::SampleWarp,
        scale: f32,
    ) -> crate::warp::ReaderUniform {
        let Some(reader) = outer.reader else {
            return bytemuck::Zeroable::zeroed();
        };
        let Warp::Genie(genie) = outer.warp else {
            return bytemuck::Zeroable::zeroed();
        };
        let frame = outer.content;
        if frame.width <= 0.0
            || frame.height <= 0.0
            || reader.bounds.width <= 0.0
            || reader.bounds.height <= 0.0
        {
            return crate::warp::ReaderUniform {
                rows: [0.0, 0.0, 1.0, 0.0],
                ..bytemuck::Zeroable::zeroed()
            };
        }
        let mut bounds = [
            (reader.bounds.x - frame.x) / frame.width,
            (reader.bounds.y - frame.y) / frame.height,
            (reader.bounds.x + reader.bounds.width - frame.x) / frame.width,
            (reader.bounds.y + reader.bounds.height - frame.y) / frame.height,
        ];
        let (flip_x, flip_y) = genie.flips();
        if flip_x {
            (bounds[0], bounds[2]) = (1.0 - bounds[2], 1.0 - bounds[0]);
        }
        if flip_y {
            (bounds[1], bounds[3]) = (1.0 - bounds[3], 1.0 - bounds[1]);
        }
        // The approved canonical forward row solve, with the existing
        // anchor/consumed-row and far-edge endpoint conventions.
        let row = |source: f32| {
            if source <= genie.phases().1 {
                return 0.0;
            }
            if source >= 1.0 {
                return genie.far_edge();
            }
            let v = if flip_y { 1.0 - source } else { source };
            genie
                .destination(0.0, v)
                .map_or(0.0, |(_, y)| if flip_y { 1.0 - y } else { y })
        };
        let corners = Self::new(layer, reader.bounds, reader.corners, scale).corners;
        crate::warp::ReaderUniform {
            bounds,
            rows: [row(bounds[1]), row(bounds[3]), 1.0, 0.0],
            radius: genie.anchor_corners(corners),
        }
    }

    /// The frame for `content`, rounded to `corners`, composited inside
    /// `bounds`: all in logical pixels of the same space, on a renderer at
    /// `scale`.
    pub(crate) fn new(
        bounds: Rectangle,
        content: Rectangle,
        corners: border::Radius,
        scale: f32,
    ) -> Self {
        // A degenerate texture has nothing to warp; the identity frame
        // keeps the shader's arithmetic finite.
        let (inset, span) = if bounds.width > 0.0 && bounds.height > 0.0 {
            (
                (
                    (content.x - bounds.x) / bounds.width,
                    (content.y - bounds.y) / bounds.height,
                ),
                (content.width / bounds.width, content.height / bounds.height),
            )
        } else {
            ((0.0, 0.0), (1.0, 1.0))
        };

        Self {
            width: content.width * scale,
            height: content.height * scale,
            scale,
            corners: clamp_radii(content.size(), corners.into()).map(|radius| radius * scale),
            inset,
            span,
        }
    }

    pub(crate) fn warp_uniform(self, warp: Warp) -> crate::warp::SampleUniform {
        let warp = WarpParams::new(warp, self);
        crate::warp::SampleUniform {
            phases: [
                warp.stretch,
                warp.squash,
                warp.target_width,
                warp.stretch_power,
            ],
            curve: [warp.curve_in, warp.curve_out, warp.flip_x, warp.flip_y],
            extent: [self.width, self.height, warp.far_edge, 0.0],
            inset_span: [self.inset.0, self.inset.1, self.span.0, self.span.1],
            radius: warp.radius,
        }
    }
}

/// The warp's half of [`Params`], flattened for the uniform.
///
/// A struct rather than a ten-tuple so the fields are named at the one place
/// a `Warp::None` has to agree with a fully open genie.
struct WarpParams {
    stretch: f32,
    squash: f32,
    target_width: f32,
    stretch_power: f32,
    curve_in: f32,
    curve_out: f32,
    flip_x: f32,
    flip_y: f32,
    radius: [f32; 4],
    far_edge: f32,
}

impl Default for WarpParams {
    fn default() -> Self {
        Self {
            stretch: 0.0,
            squash: 0.0,
            target_width: 0.0,
            stretch_power: 0.0,
            curve_in: 0.0,
            curve_out: 0.0,
            flip_x: 0.0,
            flip_y: 0.0,
            radius: [0.0; 4],
            // Fully open, every row is drawn: the far edge is the content's.
            far_edge: 1.0,
        }
    }
}

impl WarpParams {
    fn new(warp: Warp, frame: Frame) -> Self {
        match warp {
            Warp::None => WarpParams::default(),
            Warp::Genie(genie) => {
                let (stretch, squash) = genie.phases();
                let (flip_x, flip_y) = genie.flips();
                let shape = genie.shape();
                WarpParams {
                    stretch,
                    squash,
                    target_width: shape.target_width,
                    stretch_power: shape.stretch_power,
                    curve_in: shape.curve_in,
                    curve_out: shape.curve_out,
                    flip_x: f32::from(u8::from(flip_x)),
                    flip_y: f32::from(u8::from(flip_y)),
                    radius: genie.anchor_corners(frame.corners),
                    far_edge: genie.far_edge(),
                }
            }
        }
    }
}

impl Params {
    #[allow(clippy::too_many_arguments)] // one per uniform block it fills
    fn new(
        opacity: f32,
        filter: FilterQuality,
        mask: Mask,
        warp: Warp,
        frame: Frame,
        projection: Projection,
        clip: (u32, u32),
        owned: [[f32; 4]; 2],
    ) -> Self {
        let warp = WarpParams::new(warp, frame);

        // Normalised as the projection is: unchanged for an affine mask.
        let (shape, mask_scale) = normalised_with_scale(mask.to_shape);
        let shape = shape.to_array();
        let jacobian = mask.from_device.to_array();

        Self {
            opacity,
            mode: filter.shader_mode(),
            mask_edges: f32::from(u8::from(mask.edges)),
            warp_stretch: warp.stretch,
            // Clamped here as the software backend clamps them: unclamped,
            // a radius past half the shape turns the distance field inside
            // out and the whole composite vanishes on the GPU alone.
            radius: clamp_radii(mask.size, mask.corners.into()),
            size: [mask.size.width, mask.size.height],
            warp_squash: warp.squash,
            warp_target_width: warp.target_width,
            mask_u: [shape[0], shape[1], shape[2], mask.w_limit / mask_scale],
            mask_v: [shape[3], shape[4], shape[5], 0.0],
            warp_radius: warp.radius,
            warp_stretch_power: warp.stretch_power,
            warp_curve_in: warp.curve_in,
            warp_curve_out: warp.curve_out,
            warp_flip_x: warp.flip_x,
            warp_flip_y: warp.flip_y,
            warp_rect_width: frame.width,
            warp_rect_height: frame.height,
            warp_far_edge: warp.far_edge,
            warp_inset_x: frame.inset.0,
            warp_inset_y: frame.inset.1,
            warp_span_x: frame.span.0,
            warp_span_y: frame.span.1,
            project_u: projection.u,
            project_v: projection.v,
            mask_j: [jacobian[0], jacobian[1], jacobian[2], jacobian[3]],
            project_w: projection.w,
            mask_w: [shape[6], shape[7], shape[8], 0.0],
            drawn: [
                projection.drawn.0,
                projection.drawn.1,
                f32::from(u8::from(
                    projection.is_projective() || mask.to_shape.to_affine().is_none(),
                )),
                projection.limit,
            ],
            // Exact as `f32` below 2^24 planes, far past any clip storage.
            clip: [clip.0 as f32, clip.1 as f32, 0.0, 0.0],
            clip_mask: [0.0; 4],
            cut: [[0.0; 4]; Cut::INLINE_RECTS],
            owned: owned[0],
            window: owned[1],
            // Never through the hardware's filtering (D65).
            sampling: [0.0; 4],
            read_u: [0.0; 4],
            read_v: [0.0; 4],
            read_w: [0.0; 4],
            read_at: [0.0; 4],
        }
    }

    /// Reads through `read` (or the projection's `uv` for none).
    fn set_read(&mut self, read: Option<crate::read::ReadMap>) {
        let rows = read.map_or([[0.0; 4]; 4], |read| read.uniform());
        self.read_u = rows[0];
        self.read_v = rows[1];
        self.read_w = rows[2];
        self.read_at = rows[3];
    }
}

/// A [`Cut`] as the shader takes it: each rectangle in the `uv` of the
/// layer's rectangle the composite is drawn through, and how many there are
/// (none: the quad's own edges ramp, and the texture is clamped to the
/// layer's grid as before).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CutUv {
    rects: Vec<[f32; 4]>,
}

impl CutUv {
    /// No cut.
    pub(crate) const NONE: Self = Self { rects: Vec::new() };

    /// `cut` in the `uv` of `layer`: each edge measured from its origin in
    /// `f64`, then held within `±10⁶` layer lengths so it stays finite, as
    /// the part a tile owns is (an edge that far is past every point
    /// drawn).
    pub(crate) fn new(cut: Option<&Cut>, layer: Rectangle) -> Self {
        let Some(cut) = cut else {
            return Self::NONE;
        };
        let along = |edge: f64, origin: f32, length: f32| {
            ((edge - f64::from(origin)) / f64::from(length)).clamp(-1e6, 1e6) as f32
        };
        let rects = cut
            .rects()
            .iter()
            .map(|r| {
                [
                    along(r[0], layer.x, layer.width),
                    along(r[1], layer.y, layer.height),
                    along(r[2], layer.x, layer.width),
                    along(r[3], layer.y, layer.height),
                ]
            })
            .collect();
        Self { rects }
    }

    /// Writes it into an instance's `params`.
    fn apply(&self, params: &mut Params) {
        assert!(
            self.rects.len() <= Cut::INLINE_RECTS,
            "large cuts require streamed coverage"
        );
        params.cut[..self.rects.len()].copy_from_slice(&self.rects);
        #[allow(clippy::cast_precision_loss)] // at most `Cut::INLINE_RECTS`
        {
            params.sampling[1] = self.rects.len() as f32;
        }
    }
}

/// One composite of a cached texture into the frame.
#[derive(Debug)]
pub(crate) struct CompositePrimitive {
    view: Arc<wgpu::TextureView>,
    /// Group opacity, already normalised to `0.0..=1.0` by
    /// `TextureRenderer::draw_cached`.
    opacity: f32,
    /// The reconstruction kernel this composite uses. Per instance, not per
    /// pipeline: two widgets sharing a texture may ask for different tiers.
    filter: FilterQuality,
    /// The shape cut out of the quad. Per instance for the same reason
    /// `filter` is: two widgets sharing a texture may want different
    /// shapes.
    mask: Mask,
    /// The warp this composite applies. Per instance, like `opacity` and
    /// `filter`: two widgets may share a texture and warp differently.
    warp: Warp,
    /// The content rectangle the warp is defined on: its size and corners
    /// in device pixels, which the genie's mask needs to keep its radius in
    /// real pixels rather than in `uv`, and where it sits inside the padded
    /// texture.
    frame: Frame,
    /// Where each fragment reads the texture, and the quad's edge ramp.
    projection: Projection,
    /// The clip's device half-planes; see `clip.rs`.
    clip: Vec<[f32; 3]>,
    /// The part of the texture a tile owns, in its `uv`; see `Params`.
    owned: [[f32; 4]; 2],
    /// The shape it is cut to; see [`CutUv`].
    cut: CutUv,
    /// Where the target's first pixel lies in the device grid the
    /// projection, mask and clip are in (whole pixels; zero but inside
    /// `TextureRenderer::record_in_grid`, D28): the shader adds it to the
    /// fragment's own position before anything else.
    grid: [f32; 2],
    /// Where each device pixel reads its texture (D44 R2), `None` to read
    /// the projection's `uv` (a warp), texel by texel either way (D65).
    read: Option<crate::read::ReadMap>,
    /// The instance `prepare` assigned, read back by `draw`. Stored on the
    /// primitive so `draw` does not depend on being called in preparation
    /// order.
    instance: AtomicU32,
    /// The clip storage page `prepare` put its planes in.
    clip_page: AtomicU32,
    /// For a clip with more planes than a page holds: its coverage mask's
    /// tiles, each an instance and the bind group of its tile, drawn in
    /// this composite's own slot (see `ClipStorage::mask`).
    masked: std::sync::Mutex<Vec<(u32, wgpu::BindGroup)>>,
    /// The test settings it was drawn under, and the drawing thread's
    /// counters (see `diagnostics`): the pipeline follows the one and
    /// counts in the other.
    settings: crate::diagnostics::GpuSettings,
    counters: crate::diagnostics::GpuCounters,
}

impl CompositePrimitive {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        view: Arc<wgpu::TextureView>,
        opacity: f32,
        filter: FilterQuality,
        mask: Mask,
        warp: Warp,
        frame: Frame,
        projection: Projection,
        clip: Vec<[f32; 3]>,
        owned: [[f32; 4]; 2],
    ) -> Self {
        debug_assert!(
            (0.0..=1.0).contains(&opacity),
            "opacity is normalised before a primitive is built"
        );

        Self {
            view,
            opacity,
            filter,
            mask,
            warp,
            frame,
            projection,
            clip,
            owned,
            cut: CutUv::NONE,
            grid: [0.0; 2],
            read: None,
            instance: AtomicU32::new(0),
            clip_page: AtomicU32::new(0),
            masked: std::sync::Mutex::new(Vec::new()),
            settings: crate::diagnostics::settings().gpu,
            counters: crate::diagnostics::gpu(),
        }
    }
}

impl CompositePrimitive {
    /// Cuts the composite to `cut` in place of its quad's edges; see
    /// [`CutUv`].
    #[must_use]
    pub(crate) fn cut(mut self, cut: CutUv) -> Self {
        self.cut = cut;
        self
    }

    /// Draws into a target whose first pixel is `grid`'s pixel of the
    /// device grid the composite was computed in (its `grid`).
    #[must_use]
    pub(crate) fn in_grid(mut self, grid: iced_core::Vector) -> Self {
        self.grid = [grid.x, grid.y];
        self
    }

    /// Reads through `read` (D44 R2; a whole-texel copy when it
    /// `copies`, D52.3) wherever it reads texel by texel.
    #[must_use]
    pub(crate) fn read(mut self, read: Option<crate::read::ReadMap>) -> Self {
        self.read = read;
        self
    }

    /// Whether every number this instance would upload is finite.
    ///
    /// A non-finite uniform does not fail on the GPU; it draws garbage, or
    /// nothing, depending on the driver. The renderer checks this before
    /// handing an instance over and draws nothing otherwise — which only a
    /// degenerate composite reaches, such as one of zero size, whose
    /// projection divides by it.
    pub(crate) fn is_finite(&self) -> bool {
        let params = Params::new(
            self.opacity,
            self.filter,
            self.mask,
            self.warp,
            self.frame,
            self.projection,
            (0, 0),
            self.owned,
        );
        bytemuck::cast_slice::<Params, f32>(std::slice::from_ref(&params))
            .iter()
            .chain(self.clip.iter().flatten())
            .chain(self.cut.rects.iter().flatten())
            .all(|value| value.is_finite())
    }
}

/// Identity of a texture: the address of its shared view. A binding holds a
/// clone of the `Arc`, so the address cannot be reused while the binding
/// exists.
fn texture_key<T>(view: &Arc<T>) -> usize {
    Arc::as_ptr(view).addr()
}

/// Per-texture GPU state of the composite pipeline.
///
/// The same texture may be composited several times per frame (a clone of
/// the cache elsewhere in the tree, at another opacity), so `params` holds
/// one uniform block per instance, addressed by a dynamic offset. `prepare`
/// hands out instances and records them on the primitive; `shadow` mirrors
/// the buffer so it can be re-uploaded whole when the buffer grows.
struct Binding {
    view: Arc<wgpu::TextureView>,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    capacity: u32,
    shadow: Vec<Params>,
    idle_oversized: u32,
}

/// Appends one instance's parameters to `shadow` and returns its instance.
#[allow(clippy::too_many_arguments)]
fn assign_instance(
    shadow: &mut Vec<Params>,
    opacity: f32,
    filter: FilterQuality,
    mask: Mask,
    warp: Warp,
    frame: Frame,
    projection: Projection,
    clip: (u32, u32),
    owned: [[f32; 4]; 2],
) -> u32 {
    shadow.push(Params::new(
        opacity, filter, mask, warp, frame, projection, clip, owned,
    ));
    u32::try_from(shadow.len() - 1).expect("fewer than u32::MAX composites per frame")
}

/// Shared GPU pipeline for all [`CompositePrimitive`]s. Created once by
/// `iced_wgpu` via [`Pipeline::new`].
pub(crate) struct CompositePipeline {
    format: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Byte stride between instances in a binding's params buffer.
    stride: u64,
    /// Keyed by [`texture_key`].
    bindings: HashMap<usize, Binding>,
    /// What depends on where clips are kept, built by the first `prepare`
    /// (and again when its primitives' settings change it).
    clipped: Option<Clipped>,
}

/// The parts of the composite pipeline that depend on where its clips are
/// kept: the storage, and the shader that reads it.
struct Clipped {
    /// Hardware `PREMULTIPLIED_ALPHA_BLENDING` pipeline, drawn directly in
    /// iced's active render pass via [`Primitive::draw`].
    pipeline: wgpu::RenderPipeline,
    /// Every clip's half-planes (and any overflow cut rectangles) this frame.
    clips: ClipStorage,
}

/// The half-planes of every clip composited this frame, one after another,
/// in storage that grows as it needs to: a clip has any number of edges.
/// Each instance's params name its run (`Params::clip`).
///
/// In a read-only storage buffer, or — on a device without storage buffers
/// in the fragment stage, such as WebGL2 — in an `Rgba32Float` texture
/// read texel by texel (`textureLoad`, no filtering), `CLIP_TEXTURE_WIDTH`
/// planes a row. Both hold the same `f32`s and the shader multiplies the
/// same coverages in the same order from either, so the two draw the same
/// bytes (`tests/clips.rs` compares them). Not several passes: `iced_wgpu`
/// draws a primitive that needs its own passes after every other primitive
/// of its layer, which would reorder the composites.
///
/// One storage holds at most what the device allows (`max_storage_buffer_
/// binding_size`, or `max_texture_dimension_2d` rows); a frame with more
/// planes than that fills further storages, *pages*, and each composite
/// binds the page holding its run. A single clip with more planes than a
/// whole page could hold is not drawn (logged); no clip comes near that.
struct ClipStorage {
    texture: bool,
    /// A simulated limit on the planes one storage holds
    /// (`testing::simulate_clip_plane_limit`; `u32::MAX`: none).
    simulated: u32,
    /// The side of a coverage-mask tile, at most
    /// (`testing::simulate_clip_mask_tile`; 2 048 by default).
    mask_tile: u32,
    /// Where allocations are counted: the drawing thread's counters.
    counters: crate::diagnostics::GpuCounters,
    layout: wgpu::BindGroupLayout,
    /// The pages, kept across frames; this frame fills them from the first.
    pages: Vec<ClipPage>,
    /// The page this frame is filling.
    current: usize,
    /// Monotonic generation stamped onto each allocated/reallocated page
    /// backing so cached mask bind groups invalidate whenever a page grows or
    /// shrinks.
    next_page_generation: u64,
    /// Consecutive frames in which extra pages past `current + 1` were unused.
    idle_extra_pages: u32,
    /// A 1×1 mask bound where no mask is used (every bind group of the
    /// layout has one).
    empty_mask: wgpu::TextureView,
    /// Coverage masks, keyed by exact normalised plane bits and the device
    /// rectangle a tile covers, kept while a frame uses them.
    masks: HashMap<MaskKey, MaskTile>,
}

/// Normalises `-0.0` to `+0.0` and NaNs to a single canonical bit pattern so
/// identical half-planes share one exact [`MaskKey`].
fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0_f32.to_bits()
    } else if value.is_nan() {
        f32::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// Exact key for one cached coverage-mask tile (never hash-only).
#[derive(Clone, PartialEq, Eq, Hash)]
struct MaskKey {
    planes: Vec<[u32; 3]>,
    rect: [i32; 4],
}

impl MaskKey {
    fn new(planes: &[[f32; 3]], rect: [i32; 4]) -> Self {
        Self {
            planes: planes
                .iter()
                .map(|plane| plane.map(canonical_f32_bits))
                .collect(),
            rect,
        }
    }
}

/// One tile of a clip's coverage mask and its cached bind group.
struct MaskTile {
    view: wgpu::TextureView,
    /// Cached bind group for `(page_index, page_generation)` so steady-state
    /// frames reuse the bind group without calling `device.create_bind_group`.
    cached_group: Option<(usize, u64, wgpu::BindGroup)>,
    used: bool,
}

/// The side of a coverage-mask tile, at most (the device's limit too),
/// unless a test simulates a smaller one.
const CLIP_MASK_TILE: u32 = 2048;

/// An `R32Float` texture of `width × height` for a coverage mask.
fn mask_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("iced_texture_cache composite clip mask"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// The coverage of the pixel centred on `(x, y)` (device pixels) by the
/// half-planes `planes`, exactly as `composite.wgsl`'s `clip_coverage`
/// computes it: the product, in order, of each `clamp(0.5 + a·x + b·y + c)`,
/// in `f32`.
fn plane_coverage(planes: &[[f32; 3]], x: f32, y: f32) -> f32 {
    let mut covered = 1.0_f32;
    for [a, b, c] in planes {
        covered *= (0.5 + a * x + b * y + c).clamp(0.0, 1.0);
    }
    covered
}

/// One storage of [`ClipStorage`].
struct ClipPage {
    /// Planes the page holds.
    capacity: u32,
    /// Generation of the current `buffer` / `image` backing.
    generation: u64,
    buffer: Option<wgpu::Buffer>,
    image: Option<wgpu::Texture>,
    image_view: Option<wgpu::TextureView>,
    bind_group: wgpu::BindGroup,
    /// What this frame's instances wrote, so a larger page can be filled
    /// again.
    shadow: Vec<[f32; 4]>,
    /// Consecutive frames where `shadow.len() <= capacity / 4` on an oversized
    /// page.
    idle_oversized: u32,
    /// Set by `clear` after `IDLE_SHRINK_FRAMES` underutilised frames so the
    /// next `push` shrinks the backing buffer/texture cleanly.
    shrink_pending: bool,
}

/// Planes a row of the clip texture holds: `16 384` bytes, a whole number
/// of `COPY_BYTES_PER_ROW_ALIGNMENT`s, and within WebGL2's 2 048 texels.
const CLIP_TEXTURE_WIDTH: u32 = 1024;

/// Location of clip half-planes and overflow cuts appended to a [`ClipStorage`] page.
struct ClipPush {
    page: u32,
    planes: (u32, u32),
    cuts: (u32, u32),
}

impl ClipStorage {
    /// A storage for `device` as `settings` ask (in a texture where the
    /// device has no storage buffers, or a test forces it), counting in
    /// `counters`.
    fn new(
        device: &wgpu::Device,
        settings: &crate::diagnostics::GpuSettings,
        counters: crate::diagnostics::GpuCounters,
    ) -> Self {
        let texture = Self::wants_texture(device, settings);
        let ty = if texture {
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            }
        } else {
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(16),
            }
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache composite clips layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty,
                    count: None,
                },
                // A clip's coverage mask (the fallback for a clip with more
                // planes than a store holds), `R32Float`, read texel by texel.
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let empty_mask = mask_texture(device, 1, 1).1;
        let mut storage = Self {
            texture,
            simulated: settings.clip_plane_limit.unwrap_or(u32::MAX),
            mask_tile: settings.clip_mask_tile.unwrap_or(CLIP_MASK_TILE),
            counters,
            layout,
            pages: Vec::new(),
            current: 0,
            next_page_generation: 1,
            idle_extra_pages: 0,
            empty_mask,
            masks: HashMap::new(),
        };
        let first = storage.page(device, CLIP_TEXTURE_WIDTH.min(storage.limit(device)));
        storage.pages.push(first);
        storage
    }

    /// Whether clips are kept in a texture on `device` under `settings`.
    fn wants_texture(device: &wgpu::Device, settings: &crate::diagnostics::GpuSettings) -> bool {
        settings.clip_texture || device.limits().max_storage_buffers_per_shader_stage == 0
    }

    /// Whether this storage is the one `settings` ask for on `device`.
    fn matches(&self, device: &wgpu::Device, settings: &crate::diagnostics::GpuSettings) -> bool {
        self.texture == Self::wants_texture(device, settings)
            && self.simulated == settings.clip_plane_limit.unwrap_or(u32::MAX)
    }

    /// The most planes one page can hold on `device` (whole rows, for a
    /// texture).
    fn limit(&self, device: &wgpu::Device) -> u32 {
        let limits = device.limits();
        let own = if self.texture {
            CLIP_TEXTURE_WIDTH.saturating_mul(limits.max_texture_dimension_2d)
        } else {
            let bytes =
                u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
            u32::try_from(bytes / 16).unwrap_or(u32::MAX)
        };
        let limit = own.min(self.simulated);
        if self.texture {
            (limit / CLIP_TEXTURE_WIDTH).max(1) * CLIP_TEXTURE_WIDTH
        } else {
            limit.max(1)
        }
    }

    /// An empty page of `capacity` planes.
    fn page(&mut self, device: &wgpu::Device, capacity: u32) -> ClipPage {
        let (buffer, image, image_view, bind_group) = Self::allocate(
            device,
            &self.layout,
            (self.texture, self.simulated, &self.counters),
            capacity,
            &self.empty_mask,
        );
        let generation = self.next_page_generation;
        self.next_page_generation = generation.wrapping_add(1);
        ClipPage {
            capacity,
            generation,
            buffer,
            image,
            image_view,
            bind_group,
            shadow: Vec::new(),
            idle_oversized: 0,
            shrink_pending: false,
        }
    }

    /// A bind group of `page`'s storage with `mask` bound.
    fn mask_group_for(
        layout: &wgpu::BindGroupLayout,
        page: &ClipPage,
        device: &wgpu::Device,
        mask: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let resource = match (&page.buffer, &page.image_view) {
            (Some(buffer), _) => buffer.as_entire_binding(),
            (None, Some(view)) => wgpu::BindingResource::TextureView(view),
            (None, None) => unreachable!("a page holds a buffer or an image"),
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache composite clip mask"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(mask),
                },
            ],
        })
    }

    /// The tiles a coverage mask over the device pixels `region` (`[x0,
    /// y0, x1, y1)`, within the target) is cut into: none larger than the
    /// device's texture limit; they partition the region.
    fn mask_tiles(&self, device: &wgpu::Device, region: [i32; 4]) -> Vec<[i32; 4]> {
        let side = device
            .limits()
            .max_texture_dimension_2d
            .min(self.mask_tile)
            .max(1);
        let side = i32::try_from(side).unwrap_or(i32::MAX);
        let mut tiles = Vec::new();
        let mut top = region[1];
        while top < region[3] {
            let bottom = top.saturating_add(side).min(region[3]);
            let mut left = region[0];
            while left < region[2] {
                let right = left.saturating_add(side).min(region[2]);
                tiles.push([left, top, right, bottom]);
                left = right;
            }
            top = bottom;
        }
        tiles
    }

    /// The bind group for one tile `rect` of the coverage mask of `planes`
    /// (see [`mask_tiles`](Self::mask_tiles)), rasterised now unless kept:
    /// tiles are kept across frames by the planes' bits and their
    /// rectangle, so a clip that does not change is rasterised once, and a
    /// moved or changed one (any transform, scale or geometry: all are in
    /// its device planes) is a new key. Each texel is the coverage of its
    /// pixel centre by exactly the shader's rule, in `f32` (`R32Float`):
    /// no rounding is added.
    fn mask(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &[[f32; 3]],
        rect: [i32; 4],
        page: usize,
    ) -> wgpu::BindGroup {
        let key = MaskKey::new(planes, rect);
        let [left, top, right, bottom] = rect;
        let page_ref = &self.pages[page];
        let page_gen = page_ref.generation;
        let layout = &self.layout;
        let counters = &self.counters;
        let tile = self.masks.entry(key).or_insert_with(|| {
            crate::diagnostics::count(&counters.clip_masks_made);
            #[allow(clippy::cast_sign_loss)] // a non-empty tile: right > left, bottom > top
            let (width, height) = ((right - left) as u32, (bottom - top) as u32);
            let (texture, view) = mask_texture(device, width, height);
            let mut texels = Vec::with_capacity((width * height) as usize);
            for y in top..bottom {
                for x in left..right {
                    #[allow(clippy::cast_precision_loss)] // device pixels
                    texels.push(plane_coverage(planes, x as f32 + 0.5, y as f32 + 0.5));
                }
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&texels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            MaskTile {
                view,
                cached_group: None,
                used: false,
            }
        });
        tile.used = true;
        if let Some((cached_page, cached_gen, group)) = &tile.cached_group
            && *cached_page == page
            && *cached_gen == page_gen
        {
            return group.clone();
        }
        let group = Self::mask_group_for(layout, page_ref, device, &tile.view);
        tile.cached_group = Some((page, page_gen, group.clone()));
        group
    }

    /// The bind group of `page`.
    fn bind_group(&self, page: u32) -> Option<&wgpu::BindGroup> {
        self.pages.get(page as usize).map(|page| &page.bind_group)
    }

    /// A new frame: every page empty, filled from the first again; the
    /// mask tiles no frame used since the last are dropped; extra or
    /// oversized clip pages are reclaimed after sustained idle frames.
    fn clear(&mut self) {
        let used_pages = (self.current + 1).max(1);
        if self.pages.len() > used_pages {
            self.idle_extra_pages = self.idle_extra_pages.saturating_add(1);
            if self.idle_extra_pages >= IDLE_SHRINK_FRAMES {
                self.pages.truncate(used_pages);
                self.idle_extra_pages = 0;
                for tile in self.masks.values_mut() {
                    if tile
                        .cached_group
                        .as_ref()
                        .is_some_and(|(page, _, _)| *page >= used_pages)
                    {
                        tile.cached_group = None;
                    }
                }
            }
        } else {
            self.idle_extra_pages = 0;
        }
        for page in &mut self.pages {
            let used = page.shadow.len();
            page.shadow.clear();
            if page.capacity > CLIP_TEXTURE_WIDTH && used <= (page.capacity / 4) as usize {
                page.idle_oversized = page.idle_oversized.saturating_add(1);
                if page.idle_oversized >= IDLE_SHRINK_FRAMES {
                    page.shrink_pending = true;
                    page.idle_oversized = 0;
                    page.shadow.shrink_to(CLIP_TEXTURE_WIDTH as usize);
                }
            } else {
                page.idle_oversized = 0;
            }
        }
        self.current = 0;
        self.masks.retain(|_, tile| std::mem::take(&mut tile.used));
    }

    /// A page's storage: in a texture or a buffer, under a simulated
    /// limit, counted in the counters given.
    fn allocate(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        (texture, simulated, counters): (bool, u32, &crate::diagnostics::Gpu),
        capacity: u32,
        mask: &wgpu::TextureView,
    ) -> (
        Option<wgpu::Buffer>,
        Option<wgpu::Texture>,
        Option<wgpu::TextureView>,
        wgpu::BindGroup,
    ) {
        crate::diagnostics::count(&counters.clip_storage_allocations);
        // What `wgpu`'s validation does past the device's limit, for a
        // simulated one.
        let floor = if texture { CLIP_TEXTURE_WIDTH } else { 1 };
        assert!(
            capacity <= simulated.max(floor),
            "clip storage of {capacity} planes exceeds the (simulated) limit of {simulated}"
        );
        if texture {
            let image = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("iced_texture_cache composite clips"),
                size: wgpu::Extent3d {
                    width: CLIP_TEXTURE_WIDTH,
                    height: capacity / CLIP_TEXTURE_WIDTH,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = image.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iced_texture_cache composite clips"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(mask),
                    },
                ],
            });
            (None, Some(image), Some(view), bind_group)
        } else {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iced_texture_cache composite clips"),
                size: u64::from(capacity) * 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iced_texture_cache composite clips"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(mask),
                    },
                ],
            });
            (Some(buffer), None, None, bind_group)
        }
    }

    /// Appends `planes` and optional overflow `cuts` onto the same page.
    /// Returns `None` if no page can hold them together.
    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &[[f32; 3]],
        cuts: &[[f32; 4]],
    ) -> Option<ClipPush> {
        if planes.is_empty() && cuts.is_empty() {
            return Some(ClipPush {
                page: u32::try_from(self.current).unwrap_or(0),
                planes: (0, 0),
                cuts: (0, 0),
            });
        }
        let limit = self.limit(device);
        let count = u32::try_from(planes.len().saturating_add(cuts.len())).unwrap_or(u32::MAX);
        if count > limit {
            log::error!(
                "A clip/cut of {count} entries is more than the GPU's clip storage holds \
                 ({limit}); falling back to coverage mask"
            );
            return None;
        }
        let held = |page: &ClipPage| u32::try_from(page.shadow.len()).unwrap_or(u32::MAX);
        // The page being filled, if the run fits it once grown to the limit;
        // else the next (kept from an earlier frame, or new).
        if held(&self.pages[self.current]) + count > limit {
            self.current += 1;
            if self.current == self.pages.len() {
                let page = self.page(device, CLIP_TEXTURE_WIDTH.min(limit));
                self.pages.push(page);
                crate::diagnostics::count(&self.counters.clip_pages);
            }
        }
        let (texture, layout, empty_mask) = (self.texture, &self.layout, &self.empty_mask);
        let storage = (self.texture, self.simulated, &*self.counters);
        let page = &mut self.pages[self.current];
        let start = page.shadow.len();
        page.shadow
            .extend(planes.iter().map(|[a, b, c]| [*a, *b, *c, 0.0]));
        let cut_start = page.shadow.len();
        page.shadow.extend_from_slice(cuts);
        let end = page.shadow.len();
        let needed = held(page);
        let shrinking = page.shrink_pending && start == 0;
        if needed > page.capacity || shrinking {
            // Whole rows of the texture; written again from the shadow, as
            // instances already prepared this frame keep their runs.
            let mut capacity = needed
                .next_power_of_two()
                .max(CLIP_TEXTURE_WIDTH)
                .min(limit);
            if texture {
                capacity = capacity.div_ceil(CLIP_TEXTURE_WIDTH) * CLIP_TEXTURE_WIDTH;
            }
            page.shrink_pending = false;
            if capacity == page.capacity {
                page.write(queue, start, end);
            } else {
                let (buffer, image, image_view, bind_group) =
                    Self::allocate(device, layout, storage, capacity, empty_mask);
                page.capacity = capacity;
                page.generation = self.next_page_generation;
                self.next_page_generation = self.next_page_generation.wrapping_add(1);
                page.buffer = buffer;
                page.image = image;
                page.image_view = image_view;
                page.bind_group = bind_group;
                page.write(queue, 0, end);
            }
        } else {
            page.write(queue, start, end);
        }
        Some(ClipPush {
            page: u32::try_from(self.current).unwrap_or(u32::MAX),
            planes: (start as u32, planes.len() as u32),
            cuts: (cut_start as u32, cuts.len() as u32),
        })
    }

    /// The shader for this storage: `composite.wgsl` with its clip storage
    /// declared as a buffer or as a texture.
    fn shader(&self) -> String {
        if self.texture {
            clip_texture_shader()
        } else {
            SHADER.to_owned()
        }
    }
}

impl ClipPage {
    /// Uploads the shadow's planes `start..end`.
    fn write(&self, queue: &wgpu::Queue, start: usize, end: usize) {
        if let Some(buffer) = &self.buffer {
            queue.write_buffer(
                buffer,
                start as u64 * 16,
                bytemuck::cast_slice(&self.shadow[start..end]),
            );
        }
        if let Some(image) = &self.image {
            // The rows the run touches, whole; past the shadow, zeros.
            let width = CLIP_TEXTURE_WIDTH as usize;
            let (first, last) = (start / width, (end - 1) / width);
            let mut rows = vec![[0.0_f32; 4]; (last - first + 1) * width];
            let held = &self.shadow[first * width..end];
            rows[..held.len()].copy_from_slice(held);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: image,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: first as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&rows),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(CLIP_TEXTURE_WIDTH * 16),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: CLIP_TEXTURE_WIDTH,
                    height: (last - first + 1) as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}

/// `composite.wgsl` reading its clips from a texture: the declaration
/// between its `clip storage` markers replaced.
fn clip_texture_shader() -> String {
    const BEGIN: &str = "// clip storage: begin";
    const END: &str = "// clip storage: end";
    let (head, rest) = SHADER
        .split_once(BEGIN)
        .expect("the shader marks its clip storage");
    let (_, tail) = rest
        .split_once(END)
        .expect("the shader marks its clip storage");
    format!(
        "{head}{BEGIN}
@group(1) @binding(0) var clip_planes: texture_2d<f32>;
fn clip_plane(index: u32) -> vec4<f32> {{
    return textureLoad(clip_planes, vec2<u32>(index % {CLIP_TEXTURE_WIDTH}u, index / {CLIP_TEXTURE_WIDTH}u), 0);
}}
{END}{tail}"
    )
}

impl CompositePipeline {
    fn create_binding(
        &self,
        device: &wgpu::Device,
        view: Arc<wgpu::TextureView>,
        capacity: u32,
    ) -> Binding {
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache composite params"),
            size: self.stride * u64::from(capacity),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache composite bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &params,
                        offset: 0,
                        size: wgpu::BufferSize::new(PARAMS_SIZE),
                    }),
                },
            ],
        });

        Binding {
            view,
            params,
            bind_group,
            capacity,
            shadow: Vec::with_capacity(capacity as usize),
            idle_oversized: 0,
        }
    }

    /// Uploads every instance of `binding` in one write (used after the
    /// buffer was replaced).
    fn upload_all(&self, queue: &wgpu::Queue, binding: &Binding) {
        let stride = self.stride as usize;
        let mut bytes = vec![0u8; stride * binding.shadow.len()];

        for (chunk, params) in bytes.chunks_exact_mut(stride).zip(&binding.shadow) {
            chunk[..PARAMS_SIZE as usize].copy_from_slice(bytemuck::bytes_of(params));
        }

        queue.write_buffer(&binding.params, 0, &bytes);
    }
}

impl CompositePipeline {
    /// Builds what depends on where clips are kept, unless it is built
    /// already as `settings` ask: the first `prepare` builds it, and a
    /// change of the settings its primitives carry builds it again — at a
    /// frame's first `prepare`, as a frame's primitives are drawn under the
    /// same settings. Allocations are counted in `counters`.
    fn adopt(
        &mut self,
        device: &wgpu::Device,
        settings: &crate::diagnostics::GpuSettings,
        counters: &crate::diagnostics::GpuCounters,
    ) {
        if let Some(clipped) = &mut self.clipped
            && clipped.clips.matches(device, settings)
        {
            clipped.clips.mask_tile = settings.clip_mask_tile.unwrap_or(CLIP_MASK_TILE);
            crate::diagnostics::adopt_gpu(&mut clipped.clips.counters, counters);
            return;
        }
        let clips = ClipStorage::new(device, settings, counters.clone());
        let source = clips.shader();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache composite shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache composite pipeline"),
            bind_group_layouts: &[&self.layout, &clips.layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iced_texture_cache composite pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..wgpu::PrimitiveState::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        self.clipped = Some(Clipped { pipeline, clips });
    }
}

impl Pipeline for CompositePipeline {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache composite bind group layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(PARAMS_SIZE),
                    },
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iced_texture_cache composite linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..wgpu::SamplerDescriptor::default()
        });

        // Every instance's dynamic offset must be a multiple of the
        // alignment: the params rounded up to it (320 bytes take 512 at the
        // usual 256), not the larger of the two.
        let stride = params_stride(device.limits().min_uniform_buffer_offset_alignment);

        Self {
            format,
            layout,
            sampler,
            stride,
            bindings: HashMap::new(),
            clipped: None,
        }
    }

    fn trim(&mut self) {
        // A binding is kept while either the store's entry or a primitive
        // recorded this frame still references the view; once only our
        // reference remains the cache is gone. Oversized params buffers that
        // stay underutilised for `IDLE_SHRINK_FRAMES` frames are dropped so
        // the next `prepare` recreates them at `INITIAL_INSTANCES`.
        self.bindings.retain(|_, binding| {
            let used = binding.shadow.len();
            binding.shadow.clear();
            if Arc::strong_count(&binding.view) <= 1 {
                return false;
            }
            if binding.capacity > INITIAL_INSTANCES && used <= (binding.capacity / 4) as usize {
                binding.idle_oversized = binding.idle_oversized.saturating_add(1);
                if binding.idle_oversized >= IDLE_SHRINK_FRAMES {
                    return false;
                }
            } else {
                binding.idle_oversized = 0;
            }
            true
        });
        if let Some(clipped) = &mut self.clipped {
            clipped.clips.clear();
        }
    }
}

impl CompositePrimitive {
    /// Applies inline or overflow cut storage parameters to `params`.
    fn apply_cut(&self, params: &mut Params, overflow_cut: Option<(u32, u32)>) {
        if let Some((start, count)) = overflow_cut {
            params.sampling[1] = -1.0;
            params.cut[0] = [start as f32, count as f32, 0.0, 0.0];
        } else {
            self.cut.apply(params);
        }
    }

    /// `prepare` for a clip no page holds: see `ClipStorage::mask`. The
    /// region is the composite's bounds in device pixels (rounded outwards)
    /// within the target; every pixel the composite can draw lies in it, so
    /// the tiles, which partition it, draw each such pixel exactly once.
    #[allow(clippy::too_many_arguments)]
    fn prepare_masked(
        &self,
        pipeline: &mut CompositePipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: usize,
        bounds: &Rectangle,
        viewport: &Viewport,
        overflow_cuts: &[[f32; 4]],
    ) {
        let scale = viewport.scale_factor();
        let size = viewport.physical_size();
        #[allow(clippy::cast_possible_truncation)] // clamped to the target first
        let to_device = |v: f32, top: u32, up: bool| {
            let v = if up {
                (v * scale).ceil()
            } else {
                (v * scale).floor()
            };
            v.clamp(0.0, top as f32) as i32
        };
        // In the target's pixels, then in the grid the clip's planes and
        // the shader's fragment positions are in (`grid`, D28).
        #[allow(clippy::cast_possible_truncation)] // whole pixels of a texture
        let (gx, gy) = (self.grid[0] as i32, self.grid[1] as i32);
        let region = [
            to_device(bounds.x, size.width, false) + gx,
            to_device(bounds.y, size.height, false) + gy,
            to_device(bounds.x + bounds.width, size.width, true) + gx,
            to_device(bounds.y + bounds.height, size.height, true) + gy,
        ];
        let (cut_page, overflow_cut) = if overflow_cuts.is_empty() {
            (0usize, None)
        } else {
            let Some(clipped) = &mut pipeline.clipped else {
                return;
            };
            let Some(pushed) = clipped.clips.push(device, queue, &[], overflow_cuts) else {
                return;
            };
            (pushed.page as usize, Some(pushed.cuts))
        };
        let mut draws = Vec::new();
        let Some(clipped) = &pipeline.clipped else {
            return;
        };
        for rect in clipped.clips.mask_tiles(device, region) {
            // Room for one more instance (as `prepare`).
            let full = pipeline
                .bindings
                .get(&key)
                .is_some_and(|binding| binding.shadow.len() as u32 >= binding.capacity);
            if full {
                let Some(old) = pipeline.bindings.remove(&key) else {
                    return;
                };
                let mut binding =
                    pipeline.create_binding(device, self.view.clone(), old.capacity * 2);
                binding.shadow = old.shadow;
                pipeline.upload_all(queue, &binding);
                let _ = pipeline.bindings.insert(key, binding);
            }
            let Some(clipped) = &mut pipeline.clipped else {
                return;
            };
            let group = clipped
                .clips
                .mask(device, queue, &self.clip, rect, cut_page);
            let Some(binding) = pipeline.bindings.get_mut(&key) else {
                return;
            };
            let index = assign_instance(
                &mut binding.shadow,
                self.opacity,
                self.filter,
                self.mask,
                self.warp,
                self.frame,
                self.projection,
                (0, 0),
                self.owned,
            );
            let params = &mut binding.shadow[index as usize];
            self.apply_cut(params, overflow_cut);
            params.clip[2] = 1.0;
            params.set_read(self.read);
            params.sampling[2..4].copy_from_slice(&self.grid);
            #[allow(clippy::cast_precision_loss)] // device pixels
            {
                params.clip_mask = rect.map(|v| v as f32);
            }
            queue.write_buffer(
                &binding.params,
                pipeline.stride * u64::from(index),
                bytemuck::bytes_of(&binding.shadow[index as usize]),
            );
            draws.push((index, group));
        }
        *self
            .masked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = draws;
    }
}

impl Primitive for CompositePrimitive {
    type Pipeline = CompositePipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        pipeline.adopt(device, &self.settings, &self.counters);
        let key = texture_key(&self.view);
        let mut masked = self
            .masked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        masked.clear();

        if !pipeline.bindings.contains_key(&key) {
            let binding = pipeline.create_binding(device, self.view.clone(), INITIAL_INSTANCES);
            let _ = pipeline.bindings.insert(key, binding);
        }

        let needs_growth = pipeline
            .bindings
            .get(&key)
            .is_some_and(|binding| binding.shadow.len() as u32 >= binding.capacity);

        if needs_growth {
            // Instances already handed out this frame keep their slots: the
            // shadow copy is uploaded whole into the larger buffer.
            let Some(old) = pipeline.bindings.remove(&key) else {
                return;
            };
            let mut binding = pipeline.create_binding(device, self.view.clone(), old.capacity * 2);
            binding.shadow = old.shadow;
            pipeline.upload_all(queue, &binding);
            let _ = pipeline.bindings.insert(key, binding);
        }

        let overflow_cuts: &[[f32; 4]] = if self.cut.rects.len() > Cut::INLINE_RECTS {
            &self.cut.rects
        } else {
            &[]
        };

        let Some(clipped) = &mut pipeline.clipped else {
            return;
        };
        let Some(pushed) = clipped.clips.push(device, queue, &self.clip, overflow_cuts) else {
            // More planes than a page holds: the clip's coverage, computed
            // per pixel by the same rule on the CPU, from a mask over the
            // part of the target this composite can draw, in tiles; each
            // tile one instance drawn in this composite's slot.
            drop(masked);
            self.prepare_masked(
                pipeline,
                device,
                queue,
                key,
                bounds,
                viewport,
                overflow_cuts,
            );
            return;
        };
        self.clip_page.store(pushed.page, Ordering::Relaxed);
        let Some(binding) = pipeline.bindings.get_mut(&key) else {
            return;
        };

        let index = assign_instance(
            &mut binding.shadow,
            self.opacity,
            self.filter,
            self.mask,
            self.warp,
            self.frame,
            self.projection,
            pushed.planes,
            self.owned,
        );
        let overflow_cut = (!overflow_cuts.is_empty()).then_some(pushed.cuts);
        self.apply_cut(&mut binding.shadow[index as usize], overflow_cut);
        binding.shadow[index as usize].set_read(self.read);
        binding.shadow[index as usize].sampling[2..4].copy_from_slice(&self.grid);
        queue.write_buffer(
            &binding.params,
            pipeline.stride * u64::from(index),
            bytemuck::bytes_of(&binding.shadow[index as usize]),
        );
        self.instance.store(index, Ordering::Relaxed);
    }

    /// Draws the composite directly inside iced's active render pass using
    /// hardware `PREMULTIPLIED_ALPHA_BLENDING`, preserving full render-pass
    /// batching and working on every surface format (including HDR /
    /// `Rgba16Float` / `Rgb10a2Unorm` / linear targets) without copying the
    /// render target.
    fn draw(&self, pipeline: &Self::Pipeline, render_pass: &mut wgpu::RenderPass<'_>) -> bool {
        let Some(binding) = pipeline.bindings.get(&texture_key(&self.view)) else {
            return true;
        };
        let masked = self
            .masked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(clipped) = &pipeline.clipped else {
            return true;
        };
        render_pass.set_pipeline(&clipped.pipeline);
        if !masked.is_empty() {
            for (index, group) in masked.iter() {
                if *index as usize >= binding.shadow.len() {
                    continue;
                }
                let offset = u32::try_from(pipeline.stride * u64::from(*index)).unwrap_or(u32::MAX);
                render_pass.set_bind_group(0, &binding.bind_group, &[offset]);
                render_pass.set_bind_group(1, group, &[]);
                render_pass.draw(0..3, 0..1);
            }
            return true;
        }
        drop(masked);

        let index = self.instance.load(Ordering::Relaxed);
        if index as usize >= binding.shadow.len() {
            return true;
        }

        let offset = u32::try_from(pipeline.stride * u64::from(index)).unwrap_or(u32::MAX);

        render_pass.set_bind_group(0, &binding.bind_group, &[offset]);
        let Some(clips) = clipped
            .clips
            .bind_group(self.clip_page.load(Ordering::Relaxed))
        else {
            return true;
        };
        render_pass.set_bind_group(1, clips, &[]);
        render_pass.draw(0..3, 0..1);
        true
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn instances_lie_on_the_offset_alignment() {
        assert_eq!(params_stride(256), 512);
        assert_eq!(params_stride(64), 512);
        assert_eq!(params_stride(1024), 1024);
        assert_eq!(params_stride(256) % 256, 0);
    }

    use super::*;
    use crate::warp::{Corner, Genie, GenieShape};
    use iced_core::{Point, Size};

    /// A nominal content rectangle at 1:1, alone in its texture, with
    /// square corners.
    const RECT: Frame = Frame {
        width: 100.0,
        height: 200.0,
        scale: 1.0,
        corners: [0.0; 4],
        inset: (0.0, 0.0),
        span: (1.0, 1.0),
    };

    /// A square quad over the whole texture, with square corners: what the
    /// tests that are not about the mask use.
    fn square() -> Mask {
        Mask::whole(Size::new(10.0, 10.0), border::Radius::default())
    }

    fn params(warp: Warp, frame: Frame) -> Params {
        Params::new(
            1.0,
            FilterQuality::Bilinear,
            square(),
            warp,
            frame,
            Projection::IDENTITY,
            (0, 0),
            EVERYTHING,
        )
    }

    #[test]
    fn the_genies_corners_are_uploaded_in_device_pixels() {
        // Documented in logical pixels, like every other size in the API;
        // the mask rounds in device pixels, like the rectangle it is given.
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 200.0));
        let at_2x = params(
            Warp::Genie(Genie::new(0.5, GenieShape::default())),
            Frame::new(bounds, bounds, border::Radius::from(8.0), 2.0),
        );
        assert_eq!(at_2x.warp_radius, [16.0; 4]);
        assert!((at_2x.warp_rect_width - 200.0).abs() < f32::EPSILON);
        assert!((at_2x.warp_rect_height - 400.0).abs() < f32::EPSILON);
    }

    #[test]
    fn the_genies_corners_are_reordered_into_anchor_space() {
        // Only the content's top-right corner is round. Collapsing into the
        // bottom-right corner mirrors the rows, so in anchor space — where
        // the anchor corner is the top-left — it is the bottom-left one.
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 200.0));
        let corners = border::Radius {
            top_right: 6.0,
            ..border::Radius::default()
        };
        let shape = GenieShape {
            anchor: Corner::BottomRight,
            ..GenieShape::default()
        };
        let uploaded = params(
            Warp::Genie(Genie::new(0.5, shape)),
            Frame::new(bounds, bounds, corners, 1.0),
        );
        assert_eq!(uploaded.warp_radius, [0.0, 0.0, 0.0, 6.0]);
    }

    #[test]
    fn corners_too_large_for_the_shape_are_clamped_before_upload() {
        // Two radii on one side cannot exceed that side. The software mask
        // clamped them, the shader did not, and a pill-shaped radius made
        // the whole composite transparent on the GPU alone.
        let pill = Mask::whole(Size::new(40.0, 20.0), border::Radius::from(1000.0));
        let uploaded = Params::new(
            1.0,
            FilterQuality::Bilinear,
            pill,
            Warp::None,
            RECT,
            Projection::IDENTITY,
            (0, 0),
            EVERYTHING,
        );
        assert_eq!(uploaded.radius, [10.0; 4]);

        let bounds = Rectangle::new(Point::ORIGIN, Size::new(40.0, 20.0));
        let frame = Frame::new(bounds, bounds, border::Radius::from(1000.0), 1.0);
        assert_eq!(frame.corners, [10.0; 4]);
    }

    /// Review round 6, findings 5 and 6's class: a mask past `1e19` shape
    /// units squares nothing past `f32` — not a side's length (which made
    /// a pixel outside a long side measure to its far vertex and lose its
    /// edge), not an arc's or the genie's reach.
    #[test]
    fn huge_masks_keep_their_edges_and_corners() {
        use crate::geometry::rounded_coverage;
        use iced_core::Size;
        let identity = iced_animate::transform::Affine::IDENTITY;
        let long = Size::new(1e20, 10.0);
        let edge = rounded_coverage(Point::new(5.0, -0.25), long, [0.0; 4], identity);
        assert!((edge - 0.25).abs() < 1e-6, "{edge}");
        let huge = Size::new(1e20, 1e20);
        // Inside a 5e19 corner, 1e14 in from the left side by its tangent
        // point (one ulp, 4.4e12, above it): farther in than `reach −
        // radius` resolves at 5e19, so it measures inside.
        let below_centre = f32::from_bits((1e20_f32 / 2.0).to_bits() - 1);
        let at = Point::new(1e14, below_centre);
        let inside = rounded_coverage(at, huge, [f32::MAX; 4], identity);
        assert_eq!(inside, 1.0);
        let outside = rounded_coverage(Point::new(16.0, 16.0), huge, [f32::MAX; 4], identity);
        assert_eq!(outside, 0.0);
        // The genie's corner: inside a 1e20 arc, 9e19 from its centre.
        assert_eq!(
            crate::warp::corner_alpha(1e19, 1e30, 9.99e19, 1e30, 1e20),
            1.0
        );
    }

    /// Review round 6, finding 5's class: radii whose sum overflows `f32`
    /// still clamp to the capsule rather than to square corners.
    #[test]
    fn corners_summing_past_f32_still_clamp_to_the_capsule() {
        let pill = Mask::whole(Size::new(40.0, 20.0), border::Radius::from(f32::MAX));
        let uploaded = Params::new(
            1.0,
            FilterQuality::Bilinear,
            pill,
            Warp::None,
            RECT,
            Projection::IDENTITY,
            (0, 0),
            EVERYTHING,
        );
        assert_eq!(uploaded.radius, [10.0; 4]);

        let bounds = Rectangle::new(Point::ORIGIN, Size::new(40.0, 20.0));
        let frame = Frame::new(bounds, bounds, border::Radius::from(f32::MAX), 1.0);
        assert_eq!(frame.corners, [10.0; 4]);
        let huge = Size::new(f32::MAX, f32::MAX);
        assert_eq!(
            crate::geometry::clamp_radii(huge, [f32::MAX; 4]),
            [f32::MAX / 2.0; 4]
        );
    }

    #[test]
    fn the_map_from_device_pixels_is_uploaded_for_a_device_pixel_ramp() {
        // Stretched ten times across at 2x: a device pixel is a twentieth
        // of a unit across and half of one down.
        let stretched = Mask {
            w_limit: 0.0,
            from_device: Affine::with_scale(0.05, 0.5),
            ..square()
        };
        let uploaded = Params::new(
            1.0,
            FilterQuality::Bilinear,
            stretched,
            Warp::None,
            RECT,
            Projection::IDENTITY,
            (0, 0),
            EVERYTHING,
        );
        assert_eq!(uploaded.mask_j, [0.05, 0.0, 0.0, 0.5]);
    }

    #[test]
    fn the_frame_places_the_content_inside_its_padded_texture() {
        // Two logical pixels of bleed on every side of a 10x20 content, on
        // a texture one pixel wider than that on the right.
        let bounds = Rectangle::new(Point::new(8.0, 18.0), Size::new(15.0, 24.0));
        let content = Rectangle::new(Point::new(10.0, 20.0), Size::new(10.0, 20.0));
        let frame = Frame::new(bounds, content, border::Radius::default(), 1.0);
        assert!((frame.inset.0 - 2.0 / 15.0).abs() < 1e-6);
        assert!((frame.inset.1 - 2.0 / 24.0).abs() < 1e-6);
        assert!((frame.span.0 - 10.0 / 15.0).abs() < 1e-6);
        assert!((frame.span.1 - 20.0 / 24.0).abs() < 1e-6);
        assert!((frame.width - 10.0).abs() < f32::EPSILON);
        assert!((frame.height - 20.0).abs() < f32::EPSILON);
    }

    #[test]
    fn the_far_edge_is_uploaded_and_open_where_there_is_no_warp() {
        let none = params(Warp::None, RECT);
        assert!((none.warp_far_edge - 1.0).abs() < f32::EPSILON);
        let genie = Genie::new(0.25, GenieShape::default());
        let live = params(Warp::Genie(genie), RECT);
        assert!((live.warp_far_edge - genie.far_edge()).abs() < f32::EPSILON);
        assert!(live.warp_far_edge < 1.0);
    }

    #[test]
    fn an_absent_warp_takes_the_shaders_identity_path() {
        let params = params(Warp::None, RECT);
        assert_eq!(
            (params.warp_stretch, params.warp_squash),
            (0.0, 0.0),
            "the shader's identity path needs both phases at zero"
        );
    }

    #[test]
    fn a_fully_open_genie_is_indistinguishable_from_no_warp() {
        let none = params(Warp::None, RECT);
        let open = params(Warp::Genie(Genie::new(1.0, GenieShape::default())), RECT);
        assert_eq!(none.warp_stretch, open.warp_stretch);
        assert_eq!(none.warp_squash, open.warp_squash);
    }

    fn assign(shadow: &mut Vec<Params>, opacity: f32, filter: FilterQuality) -> u32 {
        assign_instance(
            shadow,
            opacity,
            filter,
            square(),
            Warp::None,
            RECT,
            Projection::IDENTITY,
            (0, 0),
            EVERYTHING,
        )
    }

    #[test]
    fn instances_keep_their_slot_and_opacity_across_growth() {
        let filter = FilterQuality::CatmullRom;
        let mut shadow = Vec::new();
        let a = assign(&mut shadow, 0.25, filter);
        let b = assign(&mut shadow, 0.5, filter);
        // "Growth": the shadow moves to a new binding unchanged.
        let moved = shadow;
        let mut grown = moved.clone();
        let c = assign(&mut grown, 1.0, filter);
        assert_eq!((a, b, c), (0, 1, 2));
        assert_eq!(moved[a as usize].opacity, 0.25);
        assert_eq!(moved[b as usize].opacity, 0.5);
    }

    #[test]
    fn instances_of_one_texture_carry_their_own_filter() {
        // The same cache composited twice in a frame at two tiers: each
        // instance's uniform block must keep the tier it was assigned.
        let mut shadow = Vec::new();
        let sharp = assign(&mut shadow, 1.0, FilterQuality::CatmullRom);
        let cheap = assign(&mut shadow, 1.0, FilterQuality::Bilinear);
        let snapped = assign(&mut shadow, 1.0, FilterQuality::Snap);

        assert_eq!(shadow[sharp as usize].mode, 0.0);
        assert_eq!(shadow[cheap as usize].mode, 1.0);
        // `Snap` reads the nearest texel, texel by texel (D54).
        assert_eq!(shadow[snapped as usize].mode, 2.0);
        // Every tier reads texel by texel, never through the hardware's
        // filtering, a whole texture included (D65).
        for instance in [sharp, cheap, snapped] {
            assert_eq!(shadow[instance as usize].sampling[0], 0.0);
        }
    }

    #[test]
    fn an_instance_carries_its_own_shape_map() {
        // A pane of glass is cut in its own frame, edges and all; a plain
        // composite in its texture's, corners only. Both may be instances
        // of the same texture in one frame.
        let mut shadow = Vec::new();
        let whole = assign(&mut shadow, 1.0, FilterQuality::Bilinear);
        let pane = Mask {
            w_limit: 0.0,
            to_shape: Affine::new(0.0, 20.0, -40.0, 0.0, 40.0, 0.0).into(),
            from_device: Affine::with_rotation(iced_core::Degrees(-90.0)),
            edges: true,
            ..square()
        };
        let turned = assign_instance(
            &mut shadow,
            1.0,
            FilterQuality::Bilinear,
            pane,
            Warp::None,
            RECT,
            Projection::IDENTITY,
            (0, 0),
            EVERYTHING,
        );

        assert_eq!(shadow[whole as usize].mask_u, [10.0, 0.0, 0.0, 0.0]);
        assert_eq!(shadow[whole as usize].mask_v, [0.0, 10.0, 0.0, 0.0]);
        assert_eq!(shadow[whole as usize].mask_edges, 0.0);
        assert_eq!(shadow[turned as usize].mask_u, [0.0, -40.0, 40.0, 0.0]);
        assert_eq!(shadow[turned as usize].mask_v, [20.0, 0.0, 0.0, 0.0]);
        assert_eq!(shadow[turned as usize].mask_edges, 1.0);
    }

    #[test]
    fn bindings_are_keyed_by_texture_identity_not_cache_id() {
        // Two textures recorded for the same cache in one frame (two `Cached`
        // widgets sharing a `TextureCache` at different sizes) must not share
        // a binding; two handles to one texture must.
        let first = Arc::new(0u8);
        let second = Arc::new(0u8);
        let first_again = Arc::clone(&first);
        assert_ne!(texture_key(&first), texture_key(&second));
        assert_eq!(texture_key(&first), texture_key(&first_again));
    }

    fn close(a: Point, b: Point) -> bool {
        (a.x - b.x).abs() < 1e-4 && (a.y - b.y).abs() < 1e-4
    }

    #[test]
    fn an_axis_aligned_projection_is_the_identity_with_a_device_pixel_ramp() {
        // A 40x20 texture at (10, 5), drawn at 2x over exactly its quad.
        let bounds = Rectangle::new(Point::new(10.0, 5.0), Size::new(40.0, 20.0));
        let device = Affine::with_scale(2.0, 2.0);
        let drawn = device.bounds_of(bounds);
        let projection = Projection::new(
            device.inverse().expect("invertible").into(),
            bounds,
            drawn,
            0.0,
        );
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 0.25)] {
            let device = Point::new(drawn.x + x * drawn.width, drawn.y + y * drawn.height);
            assert!(close(
                projection.map(device).expect("in front"),
                Point::new(x, y)
            ));
        }
        // One unit of u spans the texture's 80 device pixels.
        assert!((projection.u[3] - 80.0).abs() < 1e-3);
        assert!((projection.v[3] - 40.0).abs() < 1e-3);
    }

    #[test]
    fn a_rotated_projection_reads_the_texture_through_the_inverse() {
        // A 20x10 texture turned a quarter about its centre, at 1x: drawn
        // over its 10x20 bounding rectangle.
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(20.0, 10.0));
        let device = Affine::with_rotation(iced_core::Degrees(90.0)).around(bounds.center());
        let drawn = device.bounds_of(bounds);
        let projection = Projection::new(
            device.inverse().expect("invertible").into(),
            bounds,
            drawn,
            0.0,
        );

        let at = |x: f32, y: f32| Point::new(drawn.x + x * drawn.width, drawn.y + y * drawn.height);
        // The primitive's centre is the texture's.
        assert!(close(
            projection.map(at(0.5, 0.5)).expect("in front"),
            Point::new(0.5, 0.5)
        ));
        // A quarter turn clockwise brings the texture's top-left corner to
        // the primitive's top-right.
        assert!(close(
            projection.map(at(1.0, 0.0)).expect("in front"),
            Point::new(0.0, 0.0)
        ));
        assert!(close(
            projection.map(at(0.0, 1.0)).expect("in front"),
            Point::new(1.0, 1.0)
        ));
        assert!((projection.u[3] - 20.0).abs() < 1e-3);
        assert!((projection.v[3] - 10.0).abs() < 1e-3);
    }

    #[test]
    fn a_plain_instance_uploads_the_identity_projection() {
        let uploaded = params(Warp::None, RECT);
        assert_eq!(uploaded.project_u, [1.0, 0.0, 0.0, NO_EDGE]);
        assert_eq!(uploaded.project_v, [0.0, 1.0, 0.0, NO_EDGE]);
    }

    #[test]
    fn the_shader_parses_and_validates() {
        // With its clips in a storage buffer, and in a texture.
        for source in [SHADER.to_owned(), clip_texture_shader()] {
            let module = naga::front::wgsl::parse_str(&source).expect("WGSL parses");
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            );
            let _ = validator.validate(&module).expect("WGSL validates");
        }
    }

    /// The two halves of the uniform block agree field for field. A
    /// mismatch compiles on both sides and shows only as garbage on a GPU,
    /// so the offsets are read back from the parsed shader.
    #[test]
    fn the_shader_reads_every_field_where_the_rust_side_writes_it() {
        use std::mem::offset_of;

        let module = naga::front::wgsl::parse_str(SHADER).expect("WGSL parses");
        let (members, span) = module
            .types
            .iter()
            .find_map(|(_, ty)| match &ty.inner {
                naga::TypeInner::Struct { members, span }
                    if ty.name.as_deref() == Some("Params") =>
                {
                    Some((members.clone(), *span))
                }
                _ => None,
            })
            .expect("the shader declares `Params`");

        let rust = [
            ("opacity", offset_of!(Params, opacity)),
            ("mode", offset_of!(Params, mode)),
            ("mask_edges", offset_of!(Params, mask_edges)),
            ("warp_stretch", offset_of!(Params, warp_stretch)),
            ("radius", offset_of!(Params, radius)),
            ("size", offset_of!(Params, size)),
            ("warp_squash", offset_of!(Params, warp_squash)),
            ("warp_target_width", offset_of!(Params, warp_target_width)),
            ("mask_u", offset_of!(Params, mask_u)),
            ("mask_v", offset_of!(Params, mask_v)),
            ("warp_radius", offset_of!(Params, warp_radius)),
            ("warp_stretch_power", offset_of!(Params, warp_stretch_power)),
            ("warp_curve_in", offset_of!(Params, warp_curve_in)),
            ("warp_curve_out", offset_of!(Params, warp_curve_out)),
            ("warp_flip_x", offset_of!(Params, warp_flip_x)),
            ("warp_flip_y", offset_of!(Params, warp_flip_y)),
            ("warp_rect_width", offset_of!(Params, warp_rect_width)),
            ("warp_rect_height", offset_of!(Params, warp_rect_height)),
            ("warp_far_edge", offset_of!(Params, warp_far_edge)),
            ("warp_inset_x", offset_of!(Params, warp_inset_x)),
            ("warp_inset_y", offset_of!(Params, warp_inset_y)),
            ("warp_span_x", offset_of!(Params, warp_span_x)),
            ("warp_span_y", offset_of!(Params, warp_span_y)),
            ("project_u", offset_of!(Params, project_u)),
            ("project_v", offset_of!(Params, project_v)),
            ("mask_j", offset_of!(Params, mask_j)),
            ("project_w", offset_of!(Params, project_w)),
            ("mask_w", offset_of!(Params, mask_w)),
            ("drawn", offset_of!(Params, drawn)),
            ("clip", offset_of!(Params, clip)),
            ("owned", offset_of!(Params, owned)),
            ("window", offset_of!(Params, window)),
            ("sampling", offset_of!(Params, sampling)),
            ("clip_mask", offset_of!(Params, clip_mask)),
            ("cut", offset_of!(Params, cut)),
            ("read_u", offset_of!(Params, read_u)),
            ("read_v", offset_of!(Params, read_v)),
            ("read_w", offset_of!(Params, read_w)),
            ("read_at", offset_of!(Params, read_at)),
        ];

        assert_eq!(members.len(), rust.len(), "the same number of fields");
        for (member, (name, offset)) in members.iter().zip(rust) {
            assert_eq!(
                member.name.as_deref(),
                Some(name),
                "fields in the same order"
            );
            assert_eq!(
                member.offset as usize, offset,
                "`{name}` at the same offset"
            );
        }
        assert_eq!(u64::from(span), PARAMS_SIZE, "the same size");
    }

    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        struct Unpark(std::thread::Thread);
        impl std::task::Wake for Unpark {
            fn wake(self: std::sync::Arc<Self>) {
                self.0.unpark();
            }
        }
        let waker = std::sync::Arc::new(Unpark(std::thread::current())).into();
        let mut context = std::task::Context::from_waker(&waker);
        let mut future = std::pin::pin!(future);
        loop {
            if let std::task::Poll::Ready(out) = future.as_mut().poll(&mut context) {
                return out;
            }
            std::thread::park();
        }
    }

    fn test_gpu() -> Option<(wgpu::Device, wgpu::Queue, crate::gpu_permit::GpuPermit)> {
        let permit = crate::gpu_permit::acquire();
        let instance = crate::testing::probing_wgpu(|| {
            wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
                ..Default::default()
            })
        });
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .ok()?;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("composite unit test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue, permit))
    }

    fn red_source_view(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: u32,
    ) -> Arc<wgpu::TextureView> {
        let source = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("source"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let red_pixels: Vec<u8> = [255_u8, 0, 0, 255].repeat((size * size) as usize);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &red_pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size * 4),
                rows_per_image: Some(size),
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        Arc::new(source.create_view(&wgpu::TextureViewDescriptor::default()))
    }

    fn draw_and_readback(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &CompositePipeline,
        primitive: &CompositePrimitive,
        size: u32,
        format: wgpu::TextureFormat,
    ) -> (Vec<u8>, u32) {
        use iced_wgpu::primitive::Primitive as _;

        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("target"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("composite unit test pass"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite unit test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            assert!(
                primitive.draw(pipeline, &mut pass),
                "CompositePrimitive::draw must return true for {format:?}"
            );
        }

        let bpp = format.block_copy_size(None).unwrap_or(4);
        let padded_row = (size * bpp).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(padded_row) * u64::from(size),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(size),
                },
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let bytes = slice.get_mapped_range().to_vec();
        readback.unmap();
        (bytes, bpp)
    }

    /// `CompositePrimitive` draws directly inside a single render pass using
    /// hardware `PREMULTIPLIED_ALPHA_BLENDING` across HDR, wide-gamut, linear,
    /// and sRGB surface formats without dropping draws or copying source bytes.
    #[test]
    fn hardware_blend_draws_on_hdr_and_linear_formats() {
        use iced_wgpu::graphics::Viewport;
        use iced_wgpu::primitive::{Pipeline as _, Primitive as _};

        let Some((device, queue, _permit)) = test_gpu() else {
            return;
        };
        let source_view = red_source_view(&device, &queue, 4);
        let formats = [
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Rgb10a2Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ];
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(4.0, 4.0));
        let viewport = Viewport::with_physical_size(Size::new(4, 4), 1.0);

        for format in formats {
            let mut pipeline = CompositePipeline::new(&device, &queue, format);
            let primitive = CompositePrimitive::new(
                Arc::clone(&source_view),
                1.0,
                FilterQuality::Bilinear,
                Mask::whole(Size::new(4.0, 4.0), border::Radius::default()),
                Warp::None,
                Frame::new(bounds, bounds, border::Radius::default(), 1.0),
                Projection::new(Affine::IDENTITY.into(), bounds, bounds, 0.0),
                Vec::new(),
                [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
            );
            primitive.prepare(&mut pipeline, &device, &queue, &bounds, &viewport);
            let (bytes, bpp) = draw_and_readback(&device, &queue, &pipeline, &primitive, 4, format);
            assert!(
                bytes[..bpp as usize].iter().any(|&b| b != 0),
                "CompositePrimitive::draw must not silently drop draws on {format:?}"
            );
            pipeline.trim();
        }
        assert_eq!(crate::testing::source_byte_copies(), (0, 0));
    }

    /// Overflow cuts (`> 8` rects) are evaluated analytically in the fragment
    /// shader from `ClipStorage` without allocating `Rgba32Float` scratch
    /// render attachments.
    #[test]
    fn overflow_cuts_exceeding_inline_limit_clip_analytically() {
        use iced_wgpu::graphics::Viewport;
        use iced_wgpu::primitive::{Pipeline as _, Primitive as _};

        let Some((device, queue, _permit)) = test_gpu() else {
            return;
        };
        let size = 16_u32;
        let source_view = red_source_view(&device, &queue, size);
        // 12 disjoint 1x16 vertical strips (`> Cut::INLINE_RECTS == 8`), leaving
        // columns 12..16 outside the cut.
        let rects: Vec<[f32; 4]> = (0..12)
            .map(|col| {
                let x0 = col as f32 / size as f32;
                let x1 = (col + 1) as f32 / size as f32;
                [x0, 0.0, x1, 1.0]
            })
            .collect();
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(size as f32, size as f32));
        let viewport = Viewport::with_physical_size(Size::new(size, size), 1.0);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut pipeline = CompositePipeline::new(&device, &queue, format);
        let primitive = CompositePrimitive::new(
            Arc::clone(&source_view),
            1.0,
            FilterQuality::Snap,
            Mask::whole(
                Size::new(size as f32, size as f32),
                border::Radius::default(),
            ),
            Warp::None,
            Frame::new(bounds, bounds, border::Radius::default(), 1.0),
            Projection::new(Affine::IDENTITY.into(), bounds, bounds, 0.0),
            Vec::new(),
            [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
        )
        .cut(CutUv { rects });
        primitive.prepare(&mut pipeline, &device, &queue, &bounds, &viewport);
        let (bytes, _) = draw_and_readback(&device, &queue, &pipeline, &primitive, size, format);
        for col in 0..12_usize {
            let px = &bytes[col * 4..col * 4 + 4];
            assert_eq!(px, [255, 0, 0, 255], "column {col} inside cut must be red");
        }
        for col in 12..16_usize {
            let px = &bytes[col * 4..col * 4 + 4];
            assert_eq!(px, [0, 0, 0, 0], "column {col} outside cut must be clipped");
        }
    }
}
