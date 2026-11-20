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
use crate::geometry::clamp_radii;
use crate::warp::Warp;

const SHADER: &str = include_str!("shader/composite.wgsl");

/// Instances a single texture can be composited per frame before its params
/// buffer grows.
const INITIAL_INSTANCES: u32 = 4;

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
}

const PARAMS_SIZE: u64 = std::mem::size_of::<Params>() as u64;
const _: () = assert!(PARAMS_SIZE == 240, "the WGSL `Params` struct is 240 bytes");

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
    /// The primitive's size in device pixels: how `uv` changes per device
    /// pixel, which a per-pixel ramp needs.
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
        // uv -> device pixel -> local -> texture uv, right-most first.
        let from_uv = Affine::with_translation(iced_core::Vector::new(drawn.x, drawn.y))
            * Affine::with_scale(drawn.width, drawn.height);
        let to_uv = Affine::with_scale(1.0 / bounds.width, 1.0 / bounds.height)
            * Affine::with_translation(iced_core::Vector::new(-bounds.x, -bounds.y));
        let size = (drawn.width, drawn.height);

        if let Some(to_local) = to_local.to_affine() {
            // `[a, b, c, d, e, f]`: `u` is the first row, `a·x + c·y + e`.
            let m = (to_uv * to_local * from_uv).to_array();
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
        let (map, scale) =
            normalised_with_scale(Homography::from(to_uv) * to_local * Homography::from(from_uv));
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

    /// The map itself, primitive `uv` to texture `uv`.
    pub(crate) fn homography(self) -> Homography {
        Homography::new([
            self.u[0], self.u[1], self.u[2], self.v[0], self.v[1], self.v[2], self.w[0], self.w[1],
            self.w[2],
        ])
    }

    /// The texture `uv` a primitive `uv` reads, `None` behind the eye. The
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

impl Params {
    fn new(
        opacity: f32,
        filter: FilterQuality,
        mask: Mask,
        warp: Warp,
        frame: Frame,
        projection: Projection,
    ) -> Self {
        let warp = match warp {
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
        };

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
    /// The instance `prepare` assigned, read back by `draw`. Stored on the
    /// primitive so `draw` does not depend on being called in preparation
    /// order.
    instance: AtomicU32,
}

impl CompositePrimitive {
    pub(crate) fn new(
        view: Arc<wgpu::TextureView>,
        opacity: f32,
        filter: FilterQuality,
        mask: Mask,
        warp: Warp,
        frame: Frame,
        projection: Projection,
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
            instance: AtomicU32::new(0),
        }
    }
}

impl CompositePrimitive {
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
        );
        bytemuck::cast_slice::<Params, f32>(std::slice::from_ref(&params))
            .iter()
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
}

/// Appends one instance's parameters to `shadow` and returns its instance.
fn assign_instance(
    shadow: &mut Vec<Params>,
    opacity: f32,
    filter: FilterQuality,
    mask: Mask,
    warp: Warp,
    frame: Frame,
    projection: Projection,
) -> u32 {
    shadow.push(Params::new(opacity, filter, mask, warp, frame, projection));
    u32::try_from(shadow.len() - 1).expect("fewer than u32::MAX composites per frame")
}

/// Shared GPU pipeline for all [`CompositePrimitive`]s. Created once by
/// `iced_wgpu` via [`Pipeline::new`].
pub(crate) struct CompositePipeline {
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    layout: wgpu::BindGroupLayout,
    /// Byte stride between instances in a binding's params buffer.
    stride: u64,
    /// Keyed by [`texture_key`].
    bindings: HashMap<usize, Binding>,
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

impl Pipeline for CompositePipeline {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache composite shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache composite pipeline layout"),
            bind_group_layouts: &[&layout],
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
                    format,
                    // iced_wgpu renders premultiplied output, so composite premultiplied.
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

        // No mip chain: minified composites (`Cached::scale` well below 1)
        // alias; documented in the README's limitations.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iced_texture_cache composite sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..wgpu::SamplerDescriptor::default()
        });

        let stride =
            u64::from(device.limits().min_uniform_buffer_offset_alignment).max(PARAMS_SIZE);

        Self {
            pipeline,
            sampler,
            layout,
            stride,
            bindings: HashMap::new(),
        }
    }

    fn trim(&mut self) {
        // A binding is kept while either the store's entry or a primitive
        // recorded this frame still references the view; once only our
        // reference remains the cache is gone. Instances restart for the
        // next `present`.
        self.bindings.retain(|_, binding| {
            binding.shadow.clear();
            Arc::strong_count(&binding.view) > 1
        });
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
        let key = texture_key(&self.view);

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
        );
        queue.write_buffer(
            &binding.params,
            pipeline.stride * u64::from(index),
            bytemuck::bytes_of(&binding.shadow[index as usize]),
        );
        self.instance.store(index, Ordering::Relaxed);
    }

    fn draw(&self, pipeline: &Self::Pipeline, render_pass: &mut wgpu::RenderPass<'_>) -> bool {
        let Some(binding) = pipeline.bindings.get(&texture_key(&self.view)) else {
            return false;
        };

        let index = self.instance.load(Ordering::Relaxed);
        if index as usize >= binding.shadow.len() {
            return false;
        }

        let offset = u32::try_from(pipeline.stride * u64::from(index)).unwrap_or(u32::MAX);

        render_pass.set_pipeline(&pipeline.pipeline);
        render_pass.set_bind_group(0, &binding.bind_group, &[offset]);
        render_pass.draw(0..3, 0..1);

        true
    }
}

#[cfg(test)]
mod tests {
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
        );
        assert_eq!(uploaded.radius, [10.0; 4]);

        let bounds = Rectangle::new(Point::ORIGIN, Size::new(40.0, 20.0));
        let frame = Frame::new(bounds, bounds, border::Radius::from(1000.0), 1.0);
        assert_eq!(frame.corners, [10.0; 4]);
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
        // `Snap` shares the single-tap path; the geometry is what differs.
        assert_eq!(shadow[snapped as usize].mode, 1.0);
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
            assert!(close(
                projection.map(Point::new(x, y)).expect("in front"),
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

        // The primitive's centre is the texture's.
        assert!(close(
            projection.map(Point::new(0.5, 0.5)).expect("in front"),
            Point::new(0.5, 0.5)
        ));
        // A quarter turn clockwise brings the texture's top-left corner to
        // the primitive's top-right.
        assert!(close(
            projection.map(Point::new(1.0, 0.0)).expect("in front"),
            Point::new(0.0, 0.0)
        ));
        assert!(close(
            projection.map(Point::new(0.0, 1.0)).expect("in front"),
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
}
