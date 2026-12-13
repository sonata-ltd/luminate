//! Draws a cached texture as a textured quad through `iced_wgpu`'s custom
//! primitive API. The render pass viewport is already set to the primitive's
//! bounds, so one clip-space triangle that covers the viewport fills exactly
//! the composite rectangle.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use iced_core::{Rectangle, Size};
use iced_graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};

use iced_animate::transform::{Affine, Homography};

use crate::filter::FilterQuality;
use crate::geometry::{Cut, Radii, clamp_corners};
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
    /// `[0, …]` (the first is unused); then how many `cut` rectangles;
    /// then the target's place in the device grid (`grid`).
    sampling: [f32; 4],
    /// For a composite drawn through an alpha mask (`clip[2]` is `1`): the
    /// device pixels `[x0, y0, x1, y1)` the bound mask covers. Nothing sets
    /// it yet; the hook for masks (item 6).
    clip_mask: [f32; 4],
    /// The shape the composite is cut to in place of the quad's edges, its
    /// rectangles in the layer's `uv` as `[u0, v0, u1, v1]`; the first
    /// `sampling[1]` of them are used (none: the quad's edges). See
    /// [`CutUv`].
    cut: [[f32; 4]; Cut::INLINE_RECTS],
    /// The read object (`read::ReadMap::uniform`): `H′`'s rows
    /// with the pixel anchor `L` in the first two `w`s, then `[U.x, U.y,
    /// 0, 0]` (the third the guard's zero); `read_w[3]` is `0` for no read
    /// object (the projection's `uv` is read), `1` to read through it, `2`
    /// for a whole-texel copy.
    read_u: [f32; 4],
    read_v: [f32; 4],
    read_w: [f32; 4],
    read_at: [f32; 4],
    /// The vertical radii beside `radius` (equal for circular corners),
    /// clamped with them.
    radius_y: [f32; 4],
    /// The vertical radii beside `warp_radius`, in anchor space too.
    warp_radius_y: [f32; 4],
    /// For a tile drawn without a warp, the part it owns as device
    /// half-planes `[a, b, c, 0]` (`a·x + b·y + c` at the fragment's device
    /// position, the grid's): its start edges (`x0`, `y0`) own where the
    /// value is `>= 0`, its end edges (`x1`, `y1`) where it is `> 0`. See
    /// [`owned_in_device`].
    owned_planes: [[f32; 4]; 4],
}

/// `owned` and `window` for a composite of a whole texture.
pub(crate) const EVERYTHING: [[f32; 4]; 2] = [[1.0, 0.0, 0.0, 1.0], [0.0; 4]];

/// `owned_planes` owning every device pixel.
pub(crate) const OWNS_EVERYTHING: [[f32; 4]; 4] = [[0.0, 0.0, 1.0, 0.0]; 4];

/// The device half-planes of the part `[x0, y0, x1, y1]` (local units,
/// half-open; an edge that is not finite is open) a tile owns, through
/// `to_local`, device pixels to local units: `Params::owned_planes`.
///
/// Tiles of one layer may each be composited in a frame of their own (a
/// layer too far out for `f32` is rebased per tile), so the same edge, as a
/// fraction of each tile's own layer, is rounded differently by each, and
/// a pixel centre on it could be owned by both tiles or by neither. A
/// line in the device grid every tile shares is the same line from either
/// side: computed in `f64` and scaled so its larger coefficient is one, the
/// two tiles' planes are the same `f32`s (exactly so whenever the maps and
/// edges are exact, as for a layer at a whole or half-pixel place), so a
/// pixel centre is the one tile's or the other's.
pub(crate) fn owned_in_device(to_local: Homography, owned: [f32; 4]) -> [[f32; 4]; 4] {
    let h = to_local.to_array().map(f64::from);
    let w = [h[6], h[7], h[8]];
    // `local.axis − edge`, times the (positive, drawn) `w`: a plane.
    let plane = |row: [f64; 3], edge: f32, sign: f64| -> [f32; 4] {
        if !edge.is_finite() {
            return OWNS_EVERYTHING[0];
        }
        let edge = f64::from(edge);
        let p = [0, 1, 2].map(|i| sign * (row[i] - edge * w[i]));
        let size = p[0].abs().max(p[1].abs());
        if !(size > 0.0 && size.is_finite()) {
            // Constant across the device: owned everywhere or nowhere.
            let c = if p[2] > 0.0 || (sign > 0.0 && p[2] == 0.0) {
                1.0
            } else {
                -1.0
            };
            return [0.0, 0.0, c, 0.0];
        }
        [
            (p[0] / size) as f32,
            (p[1] / size) as f32,
            // Finite: a far edge stays far.
            (p[2] / size).clamp(-1.0e30, 1.0e30) as f32,
            0.0,
        ]
    };
    let x = [h[0], h[1], h[2]];
    let y = [h[3], h[4], h[5]];
    [
        plane(x, owned[0], 1.0),
        plane(y, owned[1], 1.0),
        plane(x, owned[2], -1.0),
        plane(y, owned[3], -1.0),
    ]
}

const PARAMS_SIZE: u64 = std::mem::size_of::<Params>() as u64;
const _: () = assert!(PARAMS_SIZE == 608, "the WGSL `Params` struct is 608 bytes");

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
    pub(crate) corners: iced_animate::Corners,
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
    pub(crate) fn whole(size: Size, corners: impl Into<iced_animate::Corners>) -> Self {
        Self {
            corners: corners.into(),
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
    /// The content's corners `[rx, ry]` in device pixels, iced's order,
    /// clamped so no two on one side overlap.
    corners: Radii,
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
            radius: genie.anchor_corners(corners.map(|[x, _]| x)),
            radius_y: genie.anchor_corners(corners.map(|[_, y]| y)),
        }
    }

    /// The frame for `content`, rounded to `corners`, composited inside
    /// `bounds`: all in logical pixels of the same space, on a renderer at
    /// `scale`.
    pub(crate) fn new(
        bounds: Rectangle,
        content: Rectangle,
        corners: iced_animate::Corners,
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
            corners: clamp_corners(content.size(), corners.radii())
                .map(|pair| pair.map(|radius| radius * scale)),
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
            radius_y: warp.radius_y,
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
    radius_y: [f32; 4],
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
            radius_y: [0.0; 4],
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
                    radius: genie.anchor_corners(frame.corners.map(|[x, _]| x)),
                    radius_y: genie.anchor_corners(frame.corners.map(|[_, y]| y)),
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
        // Clamped here as the software backend clamps them: unclamped,
        // a radius past half the shape turns the distance field inside
        // out and the whole composite vanishes on the GPU alone.
        let radii = clamp_corners(mask.size, mask.corners.radii());

        // Normalised as the projection is: unchanged for an affine mask.
        let (shape, mask_scale) = normalised_with_scale(mask.to_shape);
        let shape = shape.to_array();
        let jacobian = mask.from_device.to_array();

        Self {
            opacity,
            mode: filter.shader_mode(),
            mask_edges: f32::from(u8::from(mask.edges)),
            warp_stretch: warp.stretch,
            radius: radii.map(|[x, _]| x),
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
            sampling: [0.0; 4],
            read_u: [0.0; 4],
            read_v: [0.0; 4],
            read_w: [0.0; 4],
            read_at: [0.0; 4],
            radius_y: radii.map(|[_, y]| y),
            warp_radius_y: warp.radius_y,
            owned_planes: OWNS_EVERYTHING,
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
    /// The same part as device half-planes; see `Params::owned_planes`.
    owned_planes: [[f32; 4]; 4],
    /// The shape it is cut to; see [`CutUv`].
    cut: CutUv,
    /// Where the target's first pixel lies in the device grid the
    /// projection, mask and clip are in (whole pixels; zero but inside
    /// `TextureRenderer::record_in_grid`): the shader adds it to the
    /// fragment's own position before anything else.
    grid: [f32; 2],
    /// Where each device pixel reads its texture, `None` to read the
    /// projection's `uv` (a warp).
    read: Option<crate::read::ReadMap>,
    /// The instance `prepare` assigned, read back by `draw`, or
    /// [`NOT_DRAWN`]. Stored on the primitive so `draw` does not depend on
    /// being called in preparation order.
    instance: AtomicU32,
    /// The whole device pixels the composite covers, `[x, y, w, h]`, set
    /// as its viewport in place of iced's (see [`Self::on_device`]).
    device: Option<[f32; 4]>,
    /// The test settings it was drawn under, and the drawing thread's
    /// counters (see `diagnostics`): the pipeline follows the one and
    /// counts in the other.
    settings: crate::diagnostics::GpuSettings,
    counters: crate::diagnostics::GpuCounters,
    /// Whether the owning renderer's device is Mesa llvmpipe OpenGL.
    llvmpipe_gl: bool,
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
            owned_planes: OWNS_EVERYTHING,
            cut: CutUv::NONE,
            grid: [0.0; 2],
            read: None,
            instance: AtomicU32::new(NOT_DRAWN),
            device: None,
            settings: crate::diagnostics::settings().gpu,
            counters: crate::diagnostics::gpu(),
            llvmpipe_gl: false,
        }
    }

    pub(crate) fn llvmpipe_gl(mut self, llvmpipe_gl: bool) -> Self {
        self.llvmpipe_gl = llvmpipe_gl;
        self
    }
}

impl CompositePrimitive {
    /// Draws under the viewport `device` (whole device pixels within the
    /// target) rather than iced's, which is the primitive's bounds times the
    /// scale, unrounded and a quarter pixel inside at the texture limit
    /// (`placement::viewport_safe`): an adapter that truncates a fractional
    /// viewport edge (Intel) would drop the last column there. The shader
    /// works from framebuffer positions, so only clipping depends on it.
    #[must_use]
    pub(crate) fn on_device(mut self, device: Rectangle) -> Self {
        self.device = Some([device.x, device.y, device.width, device.height]);
        self
    }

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

    /// Owns the device pixels of `planes` ([`owned_in_device`]) when drawn
    /// without a warp.
    #[must_use]
    pub(crate) fn owned_planes(mut self, planes: [[f32; 4]; 4]) -> Self {
        self.owned_planes = planes;
        self
    }

    /// Reads through `read` (a whole-texel copy when it `copies`).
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
    /// The most instances a present of this frame used.
    peak: usize,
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
    /// [`FRAMES`] at the last `trim`.
    trimmed_frame: u64,
    /// Whether this pipeline's device is Mesa llvmpipe OpenGL.
    llvmpipe_gl: bool,
}

/// How a composite meets what is under it: the key of [`Clipped`]'s
/// pipelines. Separable blend modes become further variants (a blend state
/// each); ones that read the destination need its copy instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(crate) enum Blend {
    /// Source-over of premultiplied colour.
    #[default]
    SourceOver,
}

impl Blend {
    fn state(self) -> wgpu::BlendState {
        match self {
            Self::SourceOver => wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        }
    }
}

/// Frame boundaries passed on any store: `trim` ages its buffers per frame,
/// not per present.
pub(crate) static FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `CompositePrimitive::instance` of a composite that is not drawn.
const NOT_DRAWN: u32 = u32::MAX;

/// The parts of the composite pipeline that depend on where its clips are
/// kept: the storage, and the shader that reads it.
struct Clipped {
    /// The shader and layout every blend's pipeline is built from.
    shader: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    /// One pipeline per blend this target has drawn with, drawn directly
    /// in iced's active render pass via [`Primitive::draw`]. (The target
    /// format is the iced pipeline's own: iced keeps one per format.)
    pipelines: HashMap<Blend, wgpu::RenderPipeline>,
    /// Every clip's half-planes (and any overflow cut rectangles) this frame.
    clips: ClipStorage,
}

/// The half-planes of every clip composited this frame, one after another,
/// in one read-only storage buffer that grows as it needs to: a clip has
/// any number of edges. Each instance's params name its run
/// (`Params::clip`). Not several passes: `iced_wgpu` draws a primitive that
/// needs its own passes after every other primitive of its layer, which
/// would reorder the composites.
///
/// The buffer holds at most what the device allows
/// (`max_storage_buffer_binding_size` / 16 planes: millions). A composite
/// whose clip would not fit is not drawn, and the error is logged; no
/// real clip comes near that.
///
/// The bind group also holds a coverage-mask texture (binding 1), today
/// always an empty 1×1 one: the hook for per-composite alpha masks.
struct ClipStorage {
    /// The device, to reallocate on a shrink at `clear`.
    device: wgpu::Device,
    /// A simulated limit on the planes the storage holds
    /// (`testing::simulate_clip_plane_limit`; `u32::MAX`: none).
    simulated: u32,
    /// Where allocations are counted: the drawing thread's counters.
    counters: crate::diagnostics::GpuCounters,
    layout: wgpu::BindGroupLayout,
    /// A 1×1 mask bound where no mask is used.
    empty_mask: wgpu::TextureView,
    /// Planes the buffer holds.
    capacity: u32,
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// What this present's instances wrote, so a larger buffer can be
    /// filled again.
    shadow: Vec<[f32; 4]>,
    /// The most planes a present of this frame used.
    peak: usize,
    /// Consecutive frames in which at most a quarter of an oversized
    /// buffer was used.
    idle_oversized: u32,
}

/// The smallest clip storage, in planes.
const CLIP_MIN_PLANES: u32 = 1024;

/// Location of clip half-planes and overflow cuts appended to a [`ClipStorage`].
struct ClipPush {
    planes: (u32, u32),
    cuts: (u32, u32),
}

impl ClipStorage {
    /// A storage for `device` as `settings` ask, counting in `counters`.
    fn new(
        device: &wgpu::Device,
        settings: &crate::diagnostics::GpuSettings,
        counters: crate::diagnostics::GpuCounters,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache composite clips layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
                // A composite's coverage mask, `R32Float`, read texel by texel.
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
        let empty_mask = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("iced_texture_cache composite empty mask"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let simulated = settings.clip_plane_limit.unwrap_or(u32::MAX);
        let capacity = CLIP_MIN_PLANES.min(Self::limit_of(device, simulated));
        let (buffer, bind_group) =
            Self::allocate(device, &layout, &empty_mask, &counters, capacity);
        Self {
            device: device.clone(),
            simulated,
            counters,
            layout,
            empty_mask,
            capacity,
            buffer,
            bind_group,
            shadow: Vec::new(),
            peak: 0,
            idle_oversized: 0,
        }
    }

    /// Whether this storage is the one `settings` ask for.
    fn matches(&self, settings: &crate::diagnostics::GpuSettings) -> bool {
        self.simulated == settings.clip_plane_limit.unwrap_or(u32::MAX)
    }

    /// The most planes the storage can hold on `device`.
    fn limit_of(device: &wgpu::Device, simulated: u32) -> u32 {
        let limits = device.limits();
        let bytes = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        u32::try_from(bytes / 16)
            .unwrap_or(u32::MAX)
            .min(simulated)
            .max(1)
    }

    fn allocate(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        mask: &wgpu::TextureView,
        counters: &crate::diagnostics::Gpu,
        capacity: u32,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        crate::diagnostics::count(&counters.clip_storage_allocations);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache composite clips"),
            size: u64::from(capacity.max(1)) * 16,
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
        (buffer, bind_group)
    }

    /// A new present: the storage is filled from the start again. At a new
    /// frame (`new_frame`), an oversized buffer underused for
    /// `IDLE_SHRINK_FRAMES` frames is reallocated smaller.
    fn clear(&mut self, new_frame: bool) {
        self.peak = self.peak.max(self.shadow.len());
        self.shadow.clear();
        if !new_frame {
            return;
        }
        let used = std::mem::take(&mut self.peak);
        if self.capacity > CLIP_MIN_PLANES && used <= (self.capacity / 4) as usize {
            self.idle_oversized = self.idle_oversized.saturating_add(1);
            if self.idle_oversized >= IDLE_SHRINK_FRAMES {
                self.idle_oversized = 0;
                self.capacity = u32::try_from(used.next_power_of_two())
                    .unwrap_or(u32::MAX)
                    .clamp(CLIP_MIN_PLANES, self.capacity);
                (self.buffer, self.bind_group) = Self::allocate(
                    &self.device,
                    &self.layout,
                    &self.empty_mask,
                    &self.counters,
                    self.capacity,
                );
                self.shadow.shrink_to(self.capacity as usize);
            }
        } else {
            self.idle_oversized = 0;
        }
    }

    /// Appends `planes` and `cuts`; `None` (logged) when the storage
    /// cannot hold them.
    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &[[f32; 3]],
        cuts: &[[f32; 4]],
    ) -> Option<ClipPush> {
        let start = self.shadow.len();
        if planes.is_empty() && cuts.is_empty() {
            return Some(ClipPush {
                planes: (0, 0),
                cuts: (0, 0),
            });
        }
        let limit = Self::limit_of(device, self.simulated);
        let needed = start
            .saturating_add(planes.len())
            .saturating_add(cuts.len());
        if needed > limit as usize {
            log::error!(
                "the clips composited this frame take {needed} half-planes, more than the GPU's \
                 clip storage holds ({limit}); the composite is not drawn"
            );
            return None;
        }
        self.shadow
            .extend(planes.iter().map(|[a, b, c]| [*a, *b, *c, 0.0]));
        let cut_start = self.shadow.len();
        self.shadow.extend_from_slice(cuts);
        #[allow(clippy::cast_possible_truncation)] // at most `limit`, a u32
        let needed = needed as u32;
        let written = if needed > self.capacity {
            // Written again from the shadow, as instances already prepared
            // this present keep their runs.
            self.capacity = needed.next_power_of_two().clamp(CLIP_MIN_PLANES, limit);
            (self.buffer, self.bind_group) = Self::allocate(
                device,
                &self.layout,
                &self.empty_mask,
                &self.counters,
                self.capacity,
            );
            0
        } else {
            start
        };
        queue.write_buffer(
            &self.buffer,
            written as u64 * 16,
            bytemuck::cast_slice(&self.shadow[written..]),
        );
        #[allow(clippy::cast_possible_truncation)] // within the u32 limit
        Some(ClipPush {
            planes: (start as u32, planes.len() as u32),
            cuts: (cut_start as u32, cuts.len() as u32),
        })
    }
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
            peak: 0,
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
            && clipped.clips.matches(settings)
        {
            crate::diagnostics::adopt_gpu(&mut clipped.clips.counters, counters);
            return;
        }
        let clips = ClipStorage::new(device, settings, counters.clone());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache composite shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache composite pipeline"),
            bind_group_layouts: &[&self.layout, &clips.layout],
            push_constant_ranges: &[],
        });
        let mut clipped = Clipped {
            shader,
            layout: pipeline_layout,
            pipelines: HashMap::new(),
            clips,
        };
        clipped.pipeline(device, self.format, Blend::SourceOver);
        self.clipped = Some(clipped);
    }
}

impl Clipped {
    /// The pipeline drawing `blend` into `format`, built the first time.
    fn pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        blend: Blend,
    ) -> &wgpu::RenderPipeline {
        let (shader, layout) = (&self.shader, &self.layout);
        self.pipelines.entry(blend).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iced_texture_cache composite pipeline"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend.state()),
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
            })
        })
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
        // alignment: the params rounded up to it (608 bytes take 768 at the
        // usual 256), not the larger of the two.
        let stride = params_stride(device.limits().min_uniform_buffer_offset_alignment);

        Self {
            format,
            layout,
            sampler,
            stride,
            bindings: HashMap::new(),
            clipped: None,
            trimmed_frame: 0,
            llvmpipe_gl: false,
        }
    }

    fn trim(&mut self) {
        if self.llvmpipe_gl
            && let Some(clipped) = &self.clipped
            && (!clipped.clips.shadow.is_empty()
                || self.bindings.values().any(|b| !b.shadow.is_empty()))
        {
            let _ = clipped
                .clips
                .device
                .poll(wgpu::PollType::wait_indefinitely());
        }
        // A binding is kept while either the store's entry or a primitive
        // recorded this frame still references the view; once only our
        // reference remains the cache is gone. Oversized params buffers that
        // stay underutilised for `IDLE_SHRINK_FRAMES` frames are dropped so
        // the next `prepare` recreates them at `INITIAL_INSTANCES`.
        // `iced_wgpu` trims after every present, and a frame with glass
        // presents once per segment: instances restart at each, but the
        // idle counts advance once per frame.
        let frame = FRAMES.load(Ordering::Relaxed);
        let new_frame = frame != self.trimmed_frame;
        self.trimmed_frame = frame;
        self.bindings.retain(|_, binding| {
            binding.peak = binding.peak.max(binding.shadow.len());
            binding.shadow.clear();
            if Arc::strong_count(&binding.view) <= 1 {
                return false;
            }
            if !new_frame {
                return true;
            }
            let used = std::mem::take(&mut binding.peak);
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
            clipped.clips.clear(new_frame);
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
}

impl Primitive for CompositePrimitive {
    type Pipeline = CompositePipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _bounds: &Rectangle,
        _viewport: &Viewport,
    ) {
        pipeline.llvmpipe_gl = self.llvmpipe_gl;
        pipeline.adopt(device, &self.settings, &self.counters);
        let key = texture_key(&self.view);
        self.instance.store(NOT_DRAWN, Ordering::Relaxed);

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
            return;
        };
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
        binding.shadow[index as usize].owned_planes = self.owned_planes;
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
        let Some(clipped) = &pipeline.clipped else {
            return true;
        };
        let index = self.instance.load(Ordering::Relaxed);
        if index as usize >= binding.shadow.len() {
            return true;
        }

        let offset = u32::try_from(pipeline.stride * u64::from(index)).unwrap_or(u32::MAX);

        let Some(pipeline_for_blend) = clipped.pipelines.get(&Blend::SourceOver) else {
            return true;
        };
        if let Some([x, y, width, height]) = self.device {
            render_pass.set_viewport(x, y, width, height, 0.0, 1.0);
        }
        render_pass.set_pipeline(pipeline_for_blend);
        render_pass.set_bind_group(0, &binding.bind_group, &[offset]);
        render_pass.set_bind_group(1, &clipped.clips.bind_group, &[]);
        render_pass.draw(0..3, 0..1);
        true
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn instances_lie_on_the_offset_alignment() {
        assert_eq!(params_stride(256), 768);
        assert_eq!(params_stride(64), 640);
        assert_eq!(params_stride(1024), 1024);
        assert_eq!(params_stride(256) % 256, 0);
    }

    use super::*;
    use crate::warp::{Corner, Genie, GenieShape};
    use iced_core::{Point, Size, border};

    /// A nominal content rectangle at 1:1, alone in its texture, with
    /// square corners.
    const RECT: Frame = Frame {
        width: 100.0,
        height: 200.0,
        scale: 1.0,
        corners: [[0.0; 2]; 4],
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
            Frame::new(bounds, bounds, 8.0.into(), 2.0),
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
            Frame::new(bounds, bounds, corners.into(), 1.0),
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
        let frame = Frame::new(bounds, bounds, 1000.0.into(), 1.0);
        assert_eq!(frame.corners, [[10.0; 2]; 4]);
    }

    /// A mask past `1e19` shape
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

    /// Radii whose sum overflows `f32`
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
        let frame = Frame::new(bounds, bounds, f32::MAX.into(), 1.0);
        assert_eq!(frame.corners, [[10.0; 2]; 4]);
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
        let frame = Frame::new(bounds, content, iced_animate::Corners::default(), 1.0);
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
        // `Snap` reads the nearest texel.
        assert_eq!(shadow[snapped as usize].mode, 2.0);
        // The first sampling word is unused.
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
        let drawn = device.map_bounds(bounds).expect("finite");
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
        let drawn = device.map_bounds(bounds).expect("finite");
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
        let module = naga::front::wgsl::parse_str(SHADER).expect("WGSL parses");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        let _ = validator.validate(&module).expect("WGSL validates");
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
            ("radius_y", offset_of!(Params, radius_y)),
            ("warp_radius_y", offset_of!(Params, warp_radius_y)),
            ("owned_planes", offset_of!(Params, owned_planes)),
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

    fn test_gpu() -> Option<(
        wgpu::Device,
        wgpu::Queue,
        bool,
        crate::gpu_permit::GpuPermit,
    )> {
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
        let llvmpipe_gl = crate::compositor::is_llvmpipe_gl_adapter(&adapter);
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("composite unit test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .ok()?;
        Some((device, queue, llvmpipe_gl, permit))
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
        // Initialised on the GPU, row padding included: wgpu zero-fills a
        // read mapping's uninitialised bytes on the CPU without flushing,
        // which on non-coherent memory (Intel) can write a stale cache
        // line back over the copy's last texels.
        encoder.clear_buffer(&readback, 0, None);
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

        let Some((device, queue, llvmpipe_gl, _permit)) = test_gpu() else {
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
                Frame::new(bounds, bounds, iced_animate::Corners::default(), 1.0),
                Projection::new(Affine::IDENTITY.into(), bounds, bounds, 0.0),
                Vec::new(),
                [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
            )
            .llvmpipe_gl(llvmpipe_gl);
            primitive.prepare(&mut pipeline, &device, &queue, &bounds, &viewport);
            let (bytes, bpp) = draw_and_readback(&device, &queue, &pipeline, &primitive, 4, format);
            assert!(
                bytes[..bpp as usize].iter().any(|&b| b != 0),
                "CompositePrimitive::draw must not silently drop draws on {format:?}"
            );
            pipeline.trim();
        }
    }

    /// Overflow cuts (`> 8` rects) are evaluated analytically in the fragment
    /// shader from `ClipStorage` without allocating `Rgba32Float` scratch
    /// render attachments.
    #[test]
    fn overflow_cuts_exceeding_inline_limit_clip_analytically() {
        use iced_wgpu::graphics::Viewport;
        use iced_wgpu::primitive::{Pipeline as _, Primitive as _};

        let Some((device, queue, llvmpipe_gl, _permit)) = test_gpu() else {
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
            Frame::new(bounds, bounds, iced_animate::Corners::default(), 1.0),
            Projection::new(Affine::IDENTITY.into(), bounds, bounds, 0.0),
            Vec::new(),
            [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
        )
        .llvmpipe_gl(llvmpipe_gl)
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
