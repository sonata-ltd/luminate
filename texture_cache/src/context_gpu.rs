//! Static GPU 3D-context and retained glass renderer (`shader/context.wgsl`).
//!
//! One static WGSL shader module, compiled once per target format:
//!
//! - Ordinary 3D contexts (`ContextPrimitive`) draw back-to-front `f64` BSP
//!   fragments directly inside `iced_wgpu`'s render pass using hardware
//!   `PREMULTIPLIED_ALPHA_BLENDING` (zero destination copies, zero readbacks).
//! - Retained offscreen and glass-group renders (`render_retained_planes`)
//!   use the same static shader module in a single GPU command submission,
//!   handling `Over`, `Replace` and all four `GroupMode` formulas, with zero blocking GPU→CPU
//!   readbacks.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use iced_animate::compositing::BlendMode;
use iced_animate::transform::{Affine, Homography};
use iced_core::{Rectangle, Size};
use iced_wgpu::wgpu;
use wgpu::util::DeviceExt as _;

use crate::context::{ContextPlane, DeviceFragment};
use crate::glass_graph::{Group, GroupMode, GroupRole, RunOp};

mod glass;
pub(crate) use glass::{FrozenSources, RootPrefix};

/// Per-thread GPU segment counters, for diagnostics.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct SegmentStats {
    pub(crate) segments: u64,
    pub(crate) presents: u64,
    pub(crate) submissions: u64,
    pub(crate) readbacks: u64,
    pub(crate) wait_ns: u64,
}

thread_local! {
    static SEGMENT_STATS: RefCell<SegmentStats> = RefCell::new(SegmentStats::default());
}

pub(crate) fn segment_stats(f: impl FnOnce(&mut SegmentStats)) {
    SEGMENT_STATS.with(|s| f(&mut s.borrow_mut()));
}

pub(crate) fn segment_metrics() -> SegmentStats {
    SEGMENT_STATS.with(|s| *s.borrow())
}

/// Presents a single `iced_wgpu::Renderer` segment to `target`.
pub(crate) fn present_segment(
    renderer: &mut iced_wgpu::Renderer,
    clear: Option<iced_core::Color>,
    target: &wgpu::TextureView,
    viewport: &iced_graphics::Viewport,
) {
    segment_stats(|s| {
        s.segments += 1;
        s.presents += 1;
        s.submissions += 1;
    });
    renderer.present(clear, target.texture().format(), target, viewport);
}

// ---------------------------------------------------------------------------
// Per-Plane Sampling Parameters (shared with `glass_graph::gpu`)
// ---------------------------------------------------------------------------

/// Sampling parameters of one plane on the GPU.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct PlaneParams {
    pub(crate) u: [f32; 4],
    pub(crate) v: [f32; 4],
    pub(crate) w: [f32; 4],
    pub(crate) bounds: [f32; 4],
    /// `[opacity, _reserved, _reserved, filter_mode]`
    pub(crate) extra: [f32; 4],
    /// `[offset_x, offset_y, grid_w, grid_h]`
    pub(crate) window: [f32; 4],
    /// `[grid_w, grid_h, domain_x, domain_y]`
    pub(crate) per_unit: [f32; 4],
    /// `[family_lo, family_hi, has_explicit_owned, dual_mode]`
    pub(crate) family: [u32; 4],
    /// `[ox0, oy0, ox1, oy1]` half-open ownership in source texels
    pub(crate) owned: [f32; 4],
    pub(crate) warp: crate::warp::SampleUniform,
    pub(crate) reader: crate::warp::ReaderUniform,
}

impl PlaneParams {
    pub(crate) fn family(&self) -> u64 {
        u64::from(self.family[0]) | (u64::from(self.family[1]) << 32)
    }

    pub(crate) fn source_read(&self) -> crate::read::ReadMap {
        crate::read::ReadMap::from_uniform([self.u, self.v, self.w, self.bounds])
    }

    pub(crate) fn set_source_read(&mut self, read: crate::read::ReadMap) {
        let [u, v, w, bounds] = read.uniform();
        self.u = u;
        self.v = v;
        self.w = w;
        self.bounds = bounds;
    }
}

/// Per-plane GPU texture view and sampling parameters.
pub(crate) type Shaded = Vec<Option<(Arc<wgpu::TextureView>, PlaneParams)>>;

pub(crate) fn lattice_read_sample(
    read: &crate::stored_view::ReadView,
    region: crate::glass_graph::Tile,
) -> Option<(Arc<wgpu::TextureView>, PlaneParams)> {
    lattice_sample(read.render().clone(), region)
}

/// Multipart F lattice samples sharing one sample family and disjoint half-open
/// `owned` bounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn multipart_lattice_read_samples(
    parts: Vec<(
        crate::stored_view::ReadView,
        crate::glass_graph::Tile,
        crate::glass_graph::Tile,
    )>,
    full: crate::glass_graph::Tile,
    lattice_to_target: crate::read::Map64,
    role: &ContextPlane,
    to_device: Affine,
    canonical: Option<&PlaneParams>,
) -> Option<(u64, Shaded)> {
    use crate::read::{Map64, ReadMap};
    let width = i64::from(full.x1) - i64::from(full.x0);
    let height = i64::from(full.y1) - i64::from(full.y0);
    if width <= 0 || height <= 0 || parts.is_empty() {
        return None;
    }
    let exact = |v: i64| v as f32;
    let size = Size::new(exact(width), exact(height));
    let full_map =
        lattice_to_target.then_after(Map64::translate(f64::from(full.x0), f64::from(full.y0)));
    if role.warp.is_some() && canonical.is_none() {
        return None;
    }
    let common = if role.warp.is_some() {
        let mut params = *canonical?;
        let local_from_f = Map64::from_affine(to_device)
            .then_after(Map64::from_plane(role.transform))
            .inverse()?
            .then_after(full_map);
        let [u, v, w, bounds] = ReadMap::new(
            local_from_f,
            Rectangle::with_size(size),
            (size.width, size.height),
        )?
        .uniform();
        params.u = u;
        params.v = v;
        params.w = w;
        params.bounds = bounds;
        params.per_unit = [size.width, size.height, 0.0, 0.0];
        params.family[3] = 2;
        params.extra[1] = 0.0;
        params.extra[3] = crate::FilterQuality::Bilinear.shader_mode();
        params
    } else {
        let [u, v, w, bounds] = multipart_lattice_read_map(full, lattice_to_target)?.uniform();
        PlaneParams {
            u,
            v,
            w,
            bounds,
            extra: [1.0, 0.0, 0.0, crate::FilterQuality::Bilinear.shader_mode()],
            window: [0.0; 4],
            per_unit: [size.width, size.height, 0.0, 0.0],
            family: [0; 4],
            owned: [0.0; 4],
            warp: bytemuck::Zeroable::zeroed(),
            reader: bytemuck::Zeroable::zeroed(),
        }
    };
    let family = crate::sampling::fresh_family();
    let relative = |x: i32, origin: i32| exact(i64::from(x) - i64::from(origin));
    let mut samples = Vec::with_capacity(parts.len());
    for (read, storage, owned) in parts {
        let view = read.render().clone();
        let mut params = common;
        params.family[0] = family as u32;
        params.family[1] = (family >> 32) as u32;
        params.window = [
            relative(storage.x0, full.x0),
            relative(storage.y0, full.y0),
            common.per_unit[0],
            common.per_unit[1],
        ];
        params.owned = [
            relative(owned.x0, full.x0),
            relative(owned.y0, full.y0),
            relative(owned.x1, full.x0),
            relative(owned.y1, full.y0),
        ];
        samples.push(Some((view, params)));
    }
    Some((family, samples))
}

pub(crate) fn multipart_lattice_read_map(
    full: crate::glass_graph::Tile,
    lattice_to_target: crate::read::Map64,
) -> Option<crate::read::ReadMap> {
    let width = i64::from(full.x1) - i64::from(full.x0);
    let height = i64::from(full.y1) - i64::from(full.y0);
    if width <= 0 || height <= 0 {
        return None;
    }
    let width = width as f32;
    let height = height as f32;
    if !(width.is_finite() && height.is_finite()) {
        return None;
    }
    let full_map = lattice_to_target.then_after(crate::read::Map64::translate(
        f64::from(full.x0),
        f64::from(full.y0),
    ));
    crate::read::ReadMap::new(
        full_map,
        Rectangle::with_size(Size::new(width, height)),
        (width, height),
    )
}

pub(crate) fn lattice_sample(
    view: Arc<wgpu::TextureView>,
    region: crate::glass_graph::Tile,
) -> Option<(Arc<wgpu::TextureView>, PlaneParams)> {
    if region.x1 <= region.x0 || region.y1 <= region.y0 {
        return None;
    }
    let size = Size::new(
        u32::try_from(region.x1 - region.x0).ok()?,
        u32::try_from(region.y1 - region.y0).ok()?,
    );
    mapped_lattice_sample(
        view,
        crate::read::Map64::translate(f64::from(region.x0), f64::from(region.y0)),
        size,
    )
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn canonical_role_params(
    plane: &ContextPlane,
    to_device: Affine,
    texels: Size<u32>,
) -> Option<PlaneParams> {
    let read = crate::sampling::WindowRead::new(plane, to_device, texels)?;
    let [u, v, w, bounds] = read.read.uniform();
    // A warped plane whose map cannot be inverted draws nothing: no params.
    let warp = match plane.warp {
        Some(warp) => Some((warp, warp_edge_scale(plane, to_device)?)),
        None => None,
    };
    let params = PlaneParams {
        u,
        v,
        w,
        bounds,
        extra: [
            match plane.op {
                RunOp::Over | RunOp::Blend { .. } => plane.opacity.clamp(0.0, 1.0),
                RunOp::Replace { .. } => 1.0,
            },
            0.0,
            0.0,
            plane.filter.shader_mode(),
        ],
        window: [
            read.offset.0 as f32,
            read.offset.1 as f32,
            read.grid.0,
            read.grid.1,
        ],
        per_unit: [
            read.grid.0,
            read.grid.1,
            read.domain.0 as f32,
            read.domain.1 as f32,
        ],
        family: [
            plane.sample_family as u32,
            (plane.sample_family >> 32) as u32,
            u32::from(plane.sample_owned.is_some()),
            0,
        ],
        owned: read.owned,
        warp: warp.map_or_else(bytemuck::Zeroable::zeroed, |(warp, ramp)| {
            crate::composite::Frame::new(plane.layer(), warp.content, warp.corners, ramp)
                .warp_uniform(warp.warp)
        }),
        reader: warp.map_or_else(bytemuck::Zeroable::zeroed, |(warp, ramp)| {
            crate::composite::Frame::reader_uniform(plane.layer(), warp, ramp)
        }),
    };
    let finite = [
        params.u,
        params.v,
        params.w,
        params.bounds,
        params.extra,
        params.window,
        params.per_unit,
        params.warp.phases,
        params.warp.curve,
        params.warp.extent,
        params.warp.inset_span,
        params.warp.radius,
        params.reader.bounds,
        params.reader.rows,
        params.reader.radius,
        params.owned,
    ]
    .iter()
    .flatten()
    .all(|value| value.is_finite());
    finite.then_some(params)
}

pub(crate) fn semantic_role_read(
    role: &ContextPlane,
    to_device: Affine,
    texels: Size<u32>,
) -> Option<crate::read::ReadMap> {
    let mut semantic = role.clone();
    if semantic.shape.is_some() {
        semantic.window = None;
        semantic.mip_window = None;
        semantic.sample_grid = None;
        semantic.sample_owned = None;
        semantic.sample_only = false;
    }
    canonical_role_params(&semantic, to_device, texels).map(|params| params.source_read())
}

pub(crate) fn mapped_lattice_sample(
    view: Arc<wgpu::TextureView>,
    to_device: crate::read::Map64,
    size: Size<u32>,
) -> Option<(Arc<wgpu::TextureView>, PlaneParams)> {
    if size.width == 0 || size.height == 0 {
        return None;
    }
    let layer = Rectangle::with_size(Size::new(size.width as f32, size.height as f32));
    let read = crate::read::ReadMap::new(to_device, layer, (layer.width, layer.height))?;
    let [u, v, w, bounds] = read.uniform();
    Some((
        view,
        PlaneParams {
            u,
            v,
            w,
            bounds,
            extra: [1.0, 0.0, 0.0, 1.0],
            window: [0.0; 4],
            per_unit: [layer.width, layer.height, 0.0, 0.0],
            family: [0; 4],
            owned: [0.0, 0.0, layer.width, layer.height],
            warp: bytemuck::Zeroable::zeroed(),
            reader: bytemuck::Zeroable::zeroed(),
        },
    ))
}

// ---------------------------------------------------------------------------
// Static Shader Uniform & Pipeline Set (Zero dynamic splicing, Zero RW storage)
// ---------------------------------------------------------------------------

const MAX_FRAGMENT_EDGES: usize = 8;

/// Mirrors `FragmentUniform` in `shader/context.wgsl` (32 × `vec4<f32>` = 512 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FragmentUniform {
    rect: [f32; 4],
    viewport: [f32; 4],
    read_u: [f32; 4],
    read_v: [f32; 4],
    read_w: [f32; 4],
    read_base: [f32; 4],
    read_grid: [f32; 4],
    owned: [f32; 4],
    from_dev_0: [f32; 4],
    from_dev_1: [f32; 4],
    from_dev_2: [f32; 4],
    shape: [f32; 4],
    radii: [f32; 4],
    flags: [f32; 4],
    op_info: [f32; 4],
    warp_phases: [f32; 4],
    warp_curve: [f32; 4],
    warp_extent: [f32; 4],
    warp_inset_span: [f32; 4],
    warp_radius: [f32; 4],
    warp_layer: [f32; 4],
    reader_bounds: [f32; 4],
    reader_rows: [f32; 4],
    reader_radius: [f32; 4],
    /// See `context.wgsl`: the window clear under a root backdrop's
    /// replace, as stored in the target; zero elsewhere.
    clear: [f32; 4],
    edges: [[f32; 4]; MAX_FRAGMENT_EDGES],
    /// The vertical radii beside `radii`, `warp_radius` and
    /// `reader_radius` (equal for circular corners).
    radii_y: [f32; 4],
    warp_radius_y: [f32; 4],
    reader_radius_y: [f32; 4],
}

const UNIFORM_SIZE: usize = std::mem::size_of::<FragmentUniform>();

fn align_up(value: usize, align: usize) -> usize {
    let mask = align.max(1) - 1;
    (value + mask) & !mask
}

/// Packs a [`BlendMode`] and the target colour-space flag into
/// `FragmentUniform::flags[2]` (`mode.to_u32() | (if linear { 64 } else { 0 })`).
fn pack_blend_flags(mode: BlendMode) -> f32 {
    let bits = mode.to_u32()
        | if iced_graphics::color::GAMMA_CORRECTION {
            64
        } else {
            0
        };
    bits as f32
}

/// Static compiled pipelines for a single `wgpu::TextureFormat`.
struct FormatPipelines {
    over: wgpu::RenderPipeline,
    sample_unmasked: wgpu::RenderPipeline,
    replace: wgpu::RenderPipeline,
}

/// Static pipeline & layout cache for `shader/context.wgsl` (shared per device).
pub(crate) struct ContextResources {
    shader: wgpu::ShaderModule,
    bg0_layout: wgpu::BindGroupLayout,
    bg1_layout: wgpu::BindGroupLayout,
    over_layout: wgpu::PipelineLayout,
    replace_layout: wgpu::PipelineLayout,
    mask_pipeline: wgpu::RenderPipeline,
    keep_over_pipeline: wgpu::RenderPipeline,
    keep_mul_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    formats: HashMap<wgpu::TextureFormat, FormatPipelines>,
    dummy_view: wgpu::TextureView,
    stride: usize,
}

impl ContextResources {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let source = format!(
            "{}\n{}",
            include_str!("shader/warp.wgsl"),
            include_str!("shader/context.wgsl"),
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("luminate 3d context static shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let tex_entry = |binding: u32, filterable: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bg0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("context bg0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(UNIFORM_SIZE as u64),
                    },
                    count: None,
                },
                tex_entry(1, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bg1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("context bg1"),
            entries: &[
                tex_entry(0, false),
                tex_entry(1, false),
                tex_entry(2, false),
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("luminate 3d context linear sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..wgpu::SamplerDescriptor::default()
        });
        let over_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("context over layout"),
            bind_group_layouts: &[&bg0_layout],
            push_constant_ranges: &[],
        });
        let replace_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("context replace layout"),
            bind_group_layouts: &[&bg0_layout, &bg1_layout],
            push_constant_ranges: &[],
        });
        let mask_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("context group mask"),
            layout: Some(&over_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mask"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let keep_over_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("context isolation keep over"),
            layout: Some(&over_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_over"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let keep_mul_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("context isolation keep mul"),
            layout: Some(&replace_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_keep"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::Src,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::SrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("context 1x1 dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let align = device.limits().min_uniform_buffer_offset_alignment as usize;
        let stride = align_up(UNIFORM_SIZE, align);
        Self {
            shader,
            bg0_layout,
            bg1_layout,
            over_layout,
            replace_layout,
            mask_pipeline,
            keep_over_pipeline,
            keep_mul_pipeline,
            sampler,
            formats: HashMap::new(),
            dummy_view,
            stride,
        }
    }

    fn pipelines_for(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &FormatPipelines {
        self.formats.entry(format).or_insert_with(|| {
            let make = |label: &str,
                        layout: &wgpu::PipelineLayout,
                        entry: &str,
                        blend: wgpu::BlendState| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &self.shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &self.shader,
                        entry_point: Some(entry),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                })
            };
            FormatPipelines {
                over: make(
                    "context over",
                    &self.over_layout,
                    "fs_over",
                    wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
                ),
                sample_unmasked: make(
                    "context sample unmasked",
                    &self.over_layout,
                    "fs_sample_unmasked",
                    wgpu::BlendState::REPLACE,
                ),
                replace: make(
                    "context replace",
                    &self.replace_layout,
                    "fs_replace",
                    wgpu::BlendState::REPLACE,
                ),
            }
        })
    }

    fn create_bg0(
        &self,
        device: &wgpu::Device,
        uniform_buf: &wgpu::Buffer,
        src: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("context bg0"),
            layout: &self.bg0_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: uniform_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(UNIFORM_SIZE as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    fn create_bg1(
        &self,
        device: &wgpu::Device,
        dst: &wgpu::TextureView,
        aux: Option<&wgpu::TextureView>,
        mask: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("context bg1"),
            layout: &self.bg1_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(dst),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(aux.unwrap_or(&self.dummy_view)),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(mask.unwrap_or(&self.dummy_view)),
                },
            ],
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_fragment_uniform(
    frag: &DeviceFragment,
    plane: &ContextPlane,
    params: &PlaneParams,
    to_device: Affine,
    viewport: [f32; 4],
    has_owned: bool,
    op_mode: f32,
    group_opacity: f32,
) -> FragmentUniform {
    let from_dev = from_device_rows(Homography::from(to_device) * plane.transform.flatten());
    let shape = plane.shape();
    let radii = crate::geometry::clamp_corners(shape.size(), plane.corners.radii());
    let has_warp = plane.warp.is_some();
    let layer = plane.layer();

    let mut edges = [[0.0_f32; 4]; MAX_FRAGMENT_EDGES];
    let edge_count = frag.edges.len().min(MAX_FRAGMENT_EDGES);
    for (dst, edge) in edges.iter_mut().zip(frag.edges.iter().take(edge_count)) {
        *dst = [
            edge.a as f32,
            edge.b as f32,
            edge.c as f32,
            if edge.split {
                if edge.top_left { 1.0 } else { -1.0 }
            } else {
                0.0
            },
        ];
    }

    FragmentUniform {
        rect: [
            frag.bbox[0] as f32,
            frag.bbox[1] as f32,
            frag.bbox[2] as f32,
            frag.bbox[3] as f32,
        ],
        viewport,
        read_u: [params.u[0], params.u[1], params.u[2], params.bounds[0]],
        read_v: [params.v[0], params.v[1], params.v[2], params.bounds[1]],
        read_w: [params.w[0], params.w[1], params.w[2], params.bounds[3]],
        read_base: [params.u[3], params.v[3], params.window[0], params.window[1]],
        read_grid: [
            params.per_unit[0],
            params.per_unit[1],
            params.per_unit[2],
            params.per_unit[3],
        ],
        owned: params.owned,
        from_dev_0: [
            from_dev[0][0],
            from_dev[0][1],
            from_dev[0][2],
            if has_owned { 1.0 } else { 0.0 },
        ],
        from_dev_1: [from_dev[1][0], from_dev[1][1], from_dev[1][2], 0.0],
        from_dev_2: [from_dev[2][0], from_dev[2][1], from_dev[2][2], 0.0],
        shape: [shape.x, shape.y, shape.width, shape.height],
        radii: radii.map(|[x, _]| x),
        flags: [params.extra[3], params.extra[0], 0.0, edge_count as f32],
        op_info: [
            op_mode,
            group_opacity,
            if params.family[3] == 2 { 1.0 } else { 0.0 },
            if has_warp { 1.0 } else { 0.0 },
        ],
        warp_phases: params.warp.phases,
        warp_curve: params.warp.curve,
        warp_extent: params.warp.extent,
        warp_inset_span: params.warp.inset_span,
        warp_radius: params.warp.radius,
        warp_layer: [layer.x, layer.y, layer.width, layer.height],
        reader_bounds: params.reader.bounds,
        reader_rows: params.reader.rows,
        reader_radius: params.reader.radius,
        clear: [0.0; 4],
        edges,
        radii_y: radii.map(|[_, y]| y),
        warp_radius_y: params.warp.radius_y,
        reader_radius_y: params.reader.radius_y,
    }
}

/// How many local units a device pixel spans across a warped plane, the
/// smaller of its two directions: the width of the warp's edge ramp. Taken
/// at the centre of the plane's drawn layer when the map is projective.
/// `None` when the map has no inverse or draws nothing.
fn warp_edge_scale(plane: &ContextPlane, to_device: Affine) -> Option<f32> {
    let map = Homography::from(to_device) * plane.transform.flatten();
    let inverse = map.inverse()?;
    let local = match inverse.to_affine() {
        Some(local) => local,
        None => {
            crate::geometry::jacobian(inverse, map.map_bounds(plane.layer())?.expand(1.0).center())
        }
    };
    let (x, y) = crate::geometry::edge_scale(local);
    Some(x.min(y))
}

/// The device→local map as the three rows `context.wgsl`'s `dev_to_local`
/// reads (`from_dev_0` gives local x, `from_dev_1` local y, `from_dev_2` w),
/// for the plane whose local→device map is `to_device`. The identity when that
/// map has no inverse.
fn from_device_rows(to_device: Homography) -> [[f32; 3]; 3] {
    let h = to_device.inverse().map_or(
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Homography::to_array,
    );
    // `Homography::to_array` is by rows: x, y, then w.
    [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]]
}

/// For each plane of `shaded`, whether its texture is one part of several (a
/// tiled or split family), so its fragments draw only the texels it owns.
/// Counted once per frame, not per fragment.
fn multipart_flags(shaded: &Shaded) -> Vec<bool> {
    let mut members: HashMap<u64, usize> = HashMap::new();
    for (_, params) in shaded.iter().flatten() {
        *members.entry(params.family()).or_default() += 1;
    }
    shaded
        .iter()
        .map(|entry| {
            entry.as_ref().is_some_and(|(_, params)| {
                let family = params.family();
                params.family[2] != 0 || (family != 0 && members[&family] > 1)
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// `iced_wgpu::primitive::Primitive` for Direct 3D Contexts (`Over` only)
// ---------------------------------------------------------------------------

/// Direct 3D rendering context primitive: draws back-to-front BSP fragments
/// into `iced_wgpu`'s open render pass with hardware premultiplied alpha
/// blending (zero copies, zero readbacks, zero segment barriers).
#[derive(Debug)]
pub(crate) struct ContextPrimitive {
    id: u64,
    planes: Vec<ContextPlane>,
    fragments: Vec<DeviceFragment>,
    to_device: Affine,
    shaded: Shaded,
    grid: [f32; 2],
    clip: Rectangle,
}

static NEXT_PRIMITIVE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl ContextPrimitive {
    pub(crate) fn shading_reads(
        planes: &[ContextPlane],
        to_device: Affine,
        views: &[Option<(crate::stored_view::ReadView, Size<u32>)>],
    ) -> Shaded {
        planes
            .iter()
            .zip(views)
            .map(|(plane, entry)| {
                let (read, size) = entry.as_ref()?;
                let view = read.render().clone();
                let params = canonical_role_params(plane, to_device, *size)?;
                Some((view, params))
            })
            .collect()
    }

    pub(crate) fn new(
        planes: Vec<ContextPlane>,
        fragments: Vec<DeviceFragment>,
        to_device: Affine,
        shaded: Shaded,
        clip: Rectangle,
    ) -> Self {
        let split_frags = fragments
            .into_iter()
            .flat_map(|f| f.split_to_max_edges(MAX_FRAGMENT_EDGES))
            .collect();
        Self {
            id: NEXT_PRIMITIVE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            planes,
            fragments: split_frags,
            to_device,
            shaded,
            grid: [0.0, 0.0],
            clip,
        }
    }

    pub(crate) fn in_grid(mut self, grid: [f32; 2]) -> Self {
        self.grid = grid;
        self
    }
}

struct PreparedDraw {
    uniform_buf: wgpu::Buffer,
    bind_groups: Vec<wgpu::BindGroup>,
    /// Each draw's uniform offset and bind group.
    draws: Vec<(u32, usize)>,
    physical_size: (f32, f32),
}

/// Pipeline held by `iced_wgpu` for [`ContextPrimitive`].
pub(crate) struct ContextPipeline {
    resources: ContextResources,
    format: wgpu::TextureFormat,
    prepared: HashMap<u64, PreparedDraw>,
}

impl iced_wgpu::primitive::Pipeline for ContextPipeline {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let mut resources = ContextResources::new(device);
        let _ = resources.pipelines_for(device, format);
        Self {
            resources,
            format,
            prepared: HashMap::new(),
        }
    }

    fn trim(&mut self) {
        self.prepared.clear();
    }
}

impl iced_wgpu::primitive::Primitive for ContextPrimitive {
    type Pipeline = ContextPipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _bounds: &Rectangle,
        viewport: &iced_graphics::Viewport,
    ) {
        let physical = viewport.physical_size();
        let vp = [
            self.grid[0],
            self.grid[1],
            physical.width as f32,
            physical.height as f32,
        ];
        let stride = pipeline.resources.stride;

        let mut uniforms: Vec<u8> = Vec::with_capacity(self.fragments.len() * stride);
        let mut active: Vec<(usize, u32)> = Vec::with_capacity(self.fragments.len());
        let multipart = multipart_flags(&self.shaded);

        for frag in &self.fragments {
            let Some((_, params)) = self.shaded.get(frag.plane).and_then(Option::as_ref) else {
                continue;
            };
            let has_owned = multipart[frag.plane];
            let uniform = build_fragment_uniform(
                frag,
                &self.planes[frag.plane],
                params,
                self.to_device,
                vp,
                has_owned,
                0.0,
                1.0,
            );
            let offset = uniforms.len() as u32;
            uniforms.extend_from_slice(bytemuck::bytes_of(&uniform));
            uniforms.resize(offset as usize + stride, 0);
            active.push((frag.plane, offset));
        }

        if active.is_empty() {
            pipeline.prepared.remove(&self.id);
            return;
        }

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("context fragment uniforms"),
            contents: &uniforms,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // One bind group per plane: the uniform offset is dynamic.
        let mut bind_groups = Vec::new();
        let mut group_of: HashMap<usize, usize> = HashMap::new();
        let mut draws = Vec::with_capacity(active.len());
        for (plane_idx, offset) in active {
            let Some((src_view, _)) = self.shaded[plane_idx].as_ref() else {
                continue;
            };
            let group = *group_of.entry(plane_idx).or_insert_with(|| {
                bind_groups.push(
                    pipeline
                        .resources
                        .create_bg0(device, &uniform_buf, src_view),
                );
                bind_groups.len() - 1
            });
            draws.push((offset, group));
        }

        pipeline.prepared.insert(
            self.id,
            PreparedDraw {
                uniform_buf,
                bind_groups,
                draws,
                physical_size: (physical.width as f32, physical.height as f32),
            },
        );
    }

    fn draw(&self, pipeline: &Self::Pipeline, render_pass: &mut wgpu::RenderPass<'_>) -> bool {
        let Some(prepared) = pipeline.prepared.get(&self.id) else {
            return true;
        };
        let _ = &prepared.uniform_buf;
        let _ = &self.clip;
        let Some(fmts) = pipeline.resources.formats.get(&pipeline.format) else {
            return true;
        };
        render_pass.set_viewport(
            0.0,
            0.0,
            prepared.physical_size.0,
            prepared.physical_size.1,
            0.0,
            1.0,
        );
        render_pass.set_pipeline(&fmts.over);
        for &(offset, group) in &prepared.draws {
            render_pass.set_bind_group(0, &prepared.bind_groups[group], &[offset]);
            render_pass.draw(0..6, 0..1);
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Retained Offscreen & Glass-Group GPU Rendering (1 CommandEncoder, Zero Readbacks)
// ---------------------------------------------------------------------------

/// Options for [`render_retained_planes`].
pub(crate) struct RetainedOptions<'a> {
    pub(crate) planes: &'a [ContextPlane],
    pub(crate) to_device: Affine,
    pub(crate) painting_order: Option<&'a [usize]>,
    pub(crate) marker: Option<usize>,
    pub(crate) ops: &'a [RunOp],
    pub(crate) groups: &'a [Option<Group>],
    pub(crate) shaded: &'a Shaded,
    /// When `true`, `target` is freshly allocated and cleared to transparent
    /// on first use inside the same command encoder (avoiding a separate
    /// clear submission).
    pub(crate) clear_target: bool,
    /// The window clear as stored in `target` (`iced_graphics::color::pack`
    /// of the frame's background), which a root backdrop's replace leaves
    /// under its result (see `context.wgsl`); zero for a target that
    /// started transparent.
    pub(crate) clear: [f32; 4],
    pub(crate) region: crate::glass_graph::Tile,
    pub(crate) grid: [i32; 2],
}

struct IsolationLayer {
    id: u32,
    tex: crate::stored_view::StoredView,
    keep_tex: crate::stored_view::StoredView,
    needs_clear: bool,
    keep_needs_clear: bool,
}

/// Renders back-to-front BSP fragments (supporting `Over`, `Replace`, all 4
/// `GroupMode`s) into `target` in one GPU command submission with zero blocking readbacks.
#[allow(clippy::too_many_lines)]
pub(crate) fn render_retained_planes(
    gpu: &crate::record::GpuContext,
    opts: &RetainedOptions<'_>,
    target: &wgpu::TextureView,
    budget: &mut iced_animate::transform::scene::Budget,
) {
    let target_w = target.texture().width();
    let target_h = target.texture().height();
    if target_w == 0 || target_h == 0 {
        return;
    }
    let rx0 = (opts.region.x0 - opts.grid[0]).clamp(0, target_w.cast_signed()) as u32;
    let ry0 = (opts.region.y0 - opts.grid[1]).clamp(0, target_h.cast_signed()) as u32;
    let rx1 = (opts.region.x1 - opts.grid[0]).clamp(0, target_w.cast_signed()) as u32;
    let ry1 = (opts.region.y1 - opts.grid[1]).clamp(0, target_h.cast_signed()) as u32;
    if rx1 <= rx0 || ry1 <= ry0 {
        return;
    }

    let raw_fragments = crate::context::build_fragments(
        opts.planes,
        opts.to_device,
        opts.painting_order,
        opts.marker,
        budget,
    );
    let fragments: Vec<DeviceFragment> = raw_fragments
        .into_iter()
        .filter(|f| opts.shaded.get(f.plane).is_some_and(Option::is_some))
        .flat_map(|f| f.split_to_max_edges(MAX_FRAGMENT_EDGES))
        .collect();
    let multipart = multipart_flags(opts.shaded);
    if fragments.is_empty() {
        if opts.clear_target {
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("luminate retained context clear"),
                });
            let _ = begin_clear_pass(&mut encoder, target, "retained target clear");
            gpu.queue.submit(Some(encoder.finish()));
            segment_stats(|s| s.submissions += 1);
        }
        return;
    }

    let format = target.texture().format();
    let mut res = gpu
        .context_resources()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = res.pipelines_for(&gpu.device, format);
    let stride = res.stride;

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("luminate retained context"),
        });
    let mut needs_clear = opts.clear_target;

    let vp = [
        opts.grid[0] as f32,
        opts.grid[1] as f32,
        target_w as f32,
        target_h as f32,
    ];

    let mut dst_scratch: Option<crate::stored_view::StoredView> = None;

    let mut iso_stack: Vec<IsolationLayer> = Vec::new();
    let pop_isolation =
        |iso_stack: &mut Vec<IsolationLayer>,
         encoder: &mut wgpu::CommandEncoder,
         needs_clear: &mut bool,
         dst_scratch: &mut Option<crate::stored_view::StoredView>| {
            let Some(top) = iso_stack.pop() else {
                return;
            };
            if top.needs_clear && top.keep_needs_clear {
                return;
            }
            if top.needs_clear {
                let _ = begin_clear_pass(encoder, top.tex.render(), "isolation empty clear");
            }
            if top.keep_needs_clear {
                let _ =
                    begin_clear_white_pass(encoder, top.keep_tex.render(), "isolation keep clear");
            }
            let mut u: FragmentUniform = bytemuck::Zeroable::zeroed();
            u.rect = [
                (opts.grid[0] + rx0.cast_signed()) as f32,
                (opts.grid[1] + ry0.cast_signed()) as f32,
                (opts.grid[0] + rx1.cast_signed()) as f32,
                (opts.grid[1] + ry1.cast_signed()) as f32,
            ];
            u.viewport = vp;
            u.op_info = [9.0, 0.0, 0.0, 0.0];
            let ubuf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("isolation composite uniform"),
                    contents: bytemuck::bytes_of(&u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let fmts = res.formats.get(&format).unwrap();
            let (dst_view, dst_needs_clear, parent_keep): (
                &wgpu::TextureView,
                &mut bool,
                Option<(&wgpu::TextureView, &mut bool)>,
            ) = match iso_stack.last_mut() {
                Some(parent) => (
                    parent.tex.render(),
                    &mut parent.needs_clear,
                    Some((parent.keep_tex.render(), &mut parent.keep_needs_clear)),
                ),
                None => (target, needs_clear, None),
            };
            if *dst_needs_clear {
                *dst_needs_clear = false;
                let bg0 = res.create_bg0(&gpu.device, &ubuf, top.tex.render());
                let mut pass = begin_clear_pass(encoder, dst_view, "isolation over");
                pass.set_scissor_rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
                pass.set_pipeline(&fmts.over);
                pass.set_bind_group(0, &bg0, &[0]);
                pass.draw(0..6, 0..1);
            } else {
                let dst = dst_scratch.get_or_insert_with(|| {
                    scratch_texture(gpu, target_w, target_h, format, "dst copy")
                });
                let (dst_tex, dst_copy_view) = (dst.render().texture(), &**dst.render());
                copy_window(encoder, dst_view.texture(), dst_tex, [rx0, ry0, rx1, ry1]);
                let bg0 = res.create_bg0(&gpu.device, &ubuf, top.tex.render());
                let bg1 = res.create_bg1(
                    &gpu.device,
                    dst_copy_view,
                    None,
                    Some(top.keep_tex.render()),
                );
                let mut pass = begin_load_pass(encoder, dst_view, "isolation composite");
                pass.set_scissor_rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
                pass.set_pipeline(&fmts.replace);
                pass.set_bind_group(0, &bg0, &[0]);
                pass.set_bind_group(1, &bg1, &[]);
                pass.draw(0..6, 0..1);
            }
            if let Some((parent_keep_view, parent_keep_needs_clear)) = parent_keep {
                let bg0 = res.create_bg0(&gpu.device, &ubuf, top.keep_tex.render());
                let bg1 = res.create_bg1(&gpu.device, &res.dummy_view, None, None);
                let mut pass = if *parent_keep_needs_clear {
                    *parent_keep_needs_clear = false;
                    begin_clear_white_pass(encoder, parent_keep_view, "isolation keep pop")
                } else {
                    begin_load_pass(encoder, parent_keep_view, "isolation keep pop")
                };
                pass.set_scissor_rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
                pass.set_pipeline(&res.keep_mul_pipeline);
                pass.set_bind_group(0, &bg0, &[0]);
                pass.set_bind_group(1, &bg1, &[]);
                pass.draw(0..6, 0..1);
            }
        };

    let mut idx = 0;
    while idx < fragments.len() {
        let first_plane = fragments[idx].plane;
        let want_iso = opts.planes[first_plane].isolation.as_slice();
        let lcp = iso_stack
            .iter()
            .zip(want_iso)
            .take_while(|(layer, w)| layer.id == **w)
            .count();
        while iso_stack.len() > lcp {
            pop_isolation(
                &mut iso_stack,
                &mut encoder,
                &mut needs_clear,
                &mut dst_scratch,
            );
        }
        while iso_stack.len() < want_iso.len() {
            let id = want_iso[iso_stack.len()];
            iso_stack.push(IsolationLayer {
                id,
                tex: scratch_texture(gpu, target_w, target_h, format, "isolation layer"),
                keep_tex: scratch_texture(
                    gpu,
                    target_w,
                    target_h,
                    wgpu::TextureFormat::Rgba8Unorm,
                    "isolation keep",
                ),
                needs_clear: true,
                keep_needs_clear: true,
            });
        }
        let (cur_target, cur_needs_clear, cur_keep): (
            &wgpu::TextureView,
            &mut bool,
            Option<(&wgpu::TextureView, &mut bool)>,
        ) = match iso_stack.last_mut() {
            Some(layer) => (
                layer.tex.render(),
                &mut layer.needs_clear,
                Some((layer.keep_tex.render(), &mut layer.keep_needs_clear)),
            ),
            None => (target, &mut needs_clear, None),
        };
        if let Some(group) = opts.groups.get(first_plane).copied().flatten() {
            // Collect all contiguous fragments of this group identity.
            let start = idx;
            while idx < fragments.len()
                && opts
                    .groups
                    .get(fragments[idx].plane)
                    .copied()
                    .flatten()
                    .is_some_and(|g| g.identity == group.identity)
            {
                idx += 1;
            }
            let batch = &fragments[start..idx];
            // Compute tight group bbox in global device coords clamped to region.
            let mut gx0 = i32::MAX;
            let mut gy0 = i32::MAX;
            let mut gx1 = i32::MIN;
            let mut gy1 = i32::MIN;
            for f in batch {
                gx0 = gx0.min(f.bbox[0]);
                gy0 = gy0.min(f.bbox[1]);
                gx1 = gx1.max(f.bbox[2]);
                gy1 = gy1.max(f.bbox[3]);
            }
            gx0 = gx0.max(opts.grid[0] + rx0.cast_signed());
            gy0 = gy0.max(opts.grid[1] + ry0.cast_signed());
            gx1 = gx1.min(opts.grid[0] + rx1.cast_signed());
            gy1 = gy1.min(opts.grid[1] + ry1.cast_signed());
            if gx1 <= gx0 || gy1 <= gy0 {
                continue;
            }
            let gw = (gx1 - gx0) as u32;
            let gh = (gy1 - gy0) as u32;
            let f_tex = scratch_texture(gpu, gw, gh, format, "group F");
            let p_tex = scratch_texture(gpu, gw, gh, format, "group P");
            let m_tex = scratch_texture(gpu, gw, gh, wgpu::TextureFormat::Rgba8Unorm, "group mask");
            let f_view = f_tex.render();
            let p_view = p_tex.render();
            let m_view = m_tex.render();
            let group_vp = [gx0 as f32, gy0 as f32, gw as f32, gh as f32];

            // Build uniforms for Reader/Picture samples + masks.
            let mut buf_bytes = Vec::with_capacity(batch.len() * 2 * stride);
            let mut reader_draws = Vec::new();
            let mut picture_draws = Vec::new();
            let mut mask_draws = Vec::new();
            for frag in batch {
                let Some((_, params)) = opts.shaded[frag.plane].as_ref() else {
                    continue;
                };
                let role = opts.groups[frag.plane].unwrap().role;
                let has_owned = multipart[frag.plane];
                let sample_u = build_fragment_uniform(
                    frag,
                    &opts.planes[frag.plane],
                    params,
                    opts.to_device,
                    group_vp,
                    has_owned,
                    0.0,
                    1.0,
                );
                let s_off = buf_bytes.len() as u32;
                buf_bytes.extend_from_slice(bytemuck::bytes_of(&sample_u));
                buf_bytes.resize(s_off as usize + stride, 0);
                match role {
                    GroupRole::Reader => reader_draws.push((frag.plane, s_off)),
                    GroupRole::Picture => picture_draws.push((frag.plane, s_off)),
                }

                let mask_op = match role {
                    GroupRole::Reader => 7.0,
                    GroupRole::Picture => 8.0,
                };
                let mask_u = build_fragment_uniform(
                    frag,
                    &opts.planes[frag.plane],
                    params,
                    opts.to_device,
                    group_vp,
                    has_owned,
                    mask_op,
                    1.0,
                );
                let m_off = buf_bytes.len() as u32;
                buf_bytes.extend_from_slice(bytemuck::bytes_of(&mask_u));
                buf_bytes.resize(m_off as usize + stride, 0);
                mask_draws.push((frag.plane, m_off));
            }

            // Combine uniform for fs_replace over group bbox on target.
            let combine_op = match group.mode {
                GroupMode::BackdropPicture => 2.0,
                GroupMode::FilteredGroup => 3.0,
                GroupMode::NamedFilteredGroup => 4.0,
                GroupMode::NamedBackdropPicture => 5.0,
                GroupMode::MaskedFilteredGroup => 6.0,
            };
            let mut combine_u: FragmentUniform = bytemuck::Zeroable::zeroed();
            combine_u.rect = [gx0 as f32, gy0 as f32, gx1 as f32, gy1 as f32];
            combine_u.viewport = vp;
            combine_u.flags[2] = pack_blend_flags(group.blend);
            combine_u.op_info = [combine_op, group.opacity.clamp(0.0, 1.0), 0.0, 0.0];
            combine_u.clear = opts.clear;
            let combine_off = buf_bytes.len() as u32;
            buf_bytes.extend_from_slice(bytemuck::bytes_of(&combine_u));
            buf_bytes.resize(combine_off as usize + stride, 0);

            let ubuf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("group uniforms"),
                    contents: &buf_bytes,
                    usage: wgpu::BufferUsages::UNIFORM,
                });

            // One bind group per plane, shared by its three kinds of draw.
            let bgs = plane_bind_groups(&res, gpu, &ubuf, opts.shaded, batch);

            // Copy what the combine reads of the target to dst_scratch.

            if *cur_needs_clear {
                let _ = begin_clear_pass(&mut encoder, cur_target, "retained target clear");
                *cur_needs_clear = false;
            }
            let dst = dst_scratch.get_or_insert_with(|| {
                scratch_texture(gpu, target_w, target_h, format, "dst copy")
            });
            let (dst_tex, dst_view) = (dst.render().texture(), &**dst.render());
            copy_window(
                &mut encoder,
                cur_target.texture(),
                dst_tex,
                [
                    (gx0 - opts.grid[0]) as u32,
                    (gy0 - opts.grid[1]) as u32,
                    (gx1 - opts.grid[0]) as u32,
                    (gy1 - opts.grid[1]) as u32,
                ],
            );

            let combine_bg0 = res.create_bg0(&gpu.device, &ubuf, f_view);
            let combine_bg1 = res.create_bg1(&gpu.device, dst_view, Some(p_view), Some(m_view));
            let fmts = res.formats.get(&format).unwrap();

            // Pass 1: F scratch
            {
                let mut pass = begin_clear_pass(&mut encoder, f_view, "group F");
                pass.set_pipeline(&fmts.sample_unmasked);
                for &(p, off) in &reader_draws {
                    pass.set_bind_group(0, &bgs[&p], &[off]);
                    pass.draw(0..6, 0..1);
                }
            }
            // Pass 2: P scratch
            {
                let mut pass = begin_clear_pass(&mut encoder, p_view, "group P");
                pass.set_pipeline(&fmts.sample_unmasked);
                for &(p, off) in &picture_draws {
                    pass.set_bind_group(0, &bgs[&p], &[off]);
                    pass.draw(0..6, 0..1);
                }
            }
            // Pass 3: coverage mask scratch
            {
                let mut pass = begin_clear_pass(&mut encoder, m_view, "group mask");
                pass.set_pipeline(&res.mask_pipeline);
                for &(p, off) in &mask_draws {
                    pass.set_bind_group(0, &bgs[&p], &[off]);
                    pass.draw(0..6, 0..1);
                }
            }
            // Pass 4: combine onto target
            {
                let mut pass = begin_load_pass(&mut encoder, cur_target, "group combine");
                pass.set_scissor_rect(
                    (gx0 - opts.grid[0]) as u32,
                    (gy0 - opts.grid[1]) as u32,
                    gw,
                    gh,
                );
                pass.set_pipeline(&fmts.replace);
                pass.set_bind_group(0, &combine_bg0, &[combine_off]);
                pass.set_bind_group(1, &combine_bg1, &[]);
                pass.draw(0..6, 0..1);
            }
            if let Some((keep_view, keep_needs_clear)) = cur_keep {
                let mut pass = if *keep_needs_clear {
                    *keep_needs_clear = false;
                    begin_clear_white_pass(&mut encoder, keep_view, "group keep")
                } else {
                    begin_load_pass(&mut encoder, keep_view, "group keep")
                };
                pass.set_scissor_rect(
                    (gx0 - opts.grid[0]) as u32,
                    (gy0 - opts.grid[1]) as u32,
                    gw,
                    gh,
                );
                pass.set_pipeline(&res.keep_mul_pipeline);
                pass.set_bind_group(0, &combine_bg0, &[combine_off]);
                pass.set_bind_group(1, &combine_bg1, &[]);
                pass.draw(0..6, 0..1);
            }
            continue;
        }

        let op = opts
            .ops
            .get(first_plane)
            .copied()
            .unwrap_or(opts.planes[first_plane].op);
        match op {
            RunOp::Over => {
                // Batch all contiguous non-grouped Over fragments in the same
                // isolation scope into ONE hardware-blended pass.
                let start = idx;
                while idx < fragments.len() {
                    let p = fragments[idx].plane;
                    if opts.planes[p].isolation.as_slice() != want_iso
                        || opts.groups.get(p).copied().flatten().is_some()
                    {
                        break;
                    }
                    let cur_op = opts.ops.get(p).copied().unwrap_or(opts.planes[p].op);
                    if !matches!(cur_op, RunOp::Over) {
                        break;
                    }
                    idx += 1;
                }
                let batch = &fragments[start..idx];
                let mut buf_bytes = Vec::with_capacity(batch.len() * stride);
                let mut active = Vec::with_capacity(batch.len());
                for frag in batch {
                    let Some((_, params)) = opts.shaded[frag.plane].as_ref() else {
                        continue;
                    };
                    let has_owned = multipart[frag.plane];
                    let u = build_fragment_uniform(
                        frag,
                        &opts.planes[frag.plane],
                        params,
                        opts.to_device,
                        vp,
                        has_owned,
                        0.0,
                        1.0,
                    );
                    let off = buf_bytes.len() as u32;
                    buf_bytes.extend_from_slice(bytemuck::bytes_of(&u));
                    buf_bytes.resize(off as usize + stride, 0);
                    active.push((frag.plane, off));
                }
                if active.is_empty() {
                    continue;
                }
                let ubuf = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("retained over uniforms"),
                        contents: &buf_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let bgs = plane_bind_groups(&res, gpu, &ubuf, opts.shaded, batch);
                let fmts = res.formats.get(&format).unwrap();
                {
                    let mut pass = if *cur_needs_clear {
                        *cur_needs_clear = false;
                        begin_clear_pass(&mut encoder, cur_target, "retained over")
                    } else {
                        begin_load_pass(&mut encoder, cur_target, "retained over")
                    };
                    pass.set_scissor_rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
                    pass.set_pipeline(&fmts.over);
                    for &(p, off) in &active {
                        pass.set_bind_group(0, &bgs[&p], &[off]);
                        pass.draw(0..6, 0..1);
                    }
                }
                if let Some((keep_view, keep_needs_clear)) = cur_keep {
                    let mut pass = if *keep_needs_clear {
                        *keep_needs_clear = false;
                        begin_clear_white_pass(&mut encoder, keep_view, "retained over keep")
                    } else {
                        begin_load_pass(&mut encoder, keep_view, "retained over keep")
                    };
                    pass.set_scissor_rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
                    pass.set_pipeline(&res.keep_over_pipeline);
                    for &(p, off) in &active {
                        pass.set_bind_group(0, &bgs[&p], &[off]);
                        pass.draw(0..6, 0..1);
                    }
                }
            }
            RunOp::Replace { opacity, blend } => {
                // The contiguous pieces of one plane: they never overlap (they
                // meet along crisp cuts), so one copy of the target serves all.
                let start = idx;
                let plane = fragments[idx].plane;
                while idx < fragments.len()
                    && fragments[idx].plane == plane
                    && opts.groups.get(plane).copied().flatten().is_none()
                {
                    idx += 1;
                }
                let batch = &fragments[start..idx];
                let Some((_, params)) = opts.shaded[plane].as_ref() else {
                    continue;
                };
                let root_backdrop = opts.planes[plane].glass.as_ref().is_some_and(|glass| {
                    matches!(glass.backdrop, crate::glass_graph::GlassBackdrop::Root)
                });
                let window = [
                    batch.iter().map(|f| f.bbox[0]).min().unwrap_or(0) - opts.grid[0],
                    batch.iter().map(|f| f.bbox[1]).min().unwrap_or(0) - opts.grid[1],
                    batch.iter().map(|f| f.bbox[2]).max().unwrap_or(0) - opts.grid[0],
                    batch.iter().map(|f| f.bbox[3]).max().unwrap_or(0) - opts.grid[1],
                ];
                let window = [
                    window[0].clamp(rx0.cast_signed(), rx1.cast_signed()) as u32,
                    window[1].clamp(ry0.cast_signed(), ry1.cast_signed()) as u32,
                    window[2].clamp(rx0.cast_signed(), rx1.cast_signed()) as u32,
                    window[3].clamp(ry0.cast_signed(), ry1.cast_signed()) as u32,
                ];
                if window[2] <= window[0] || window[3] <= window[1] {
                    continue;
                }
                if *cur_needs_clear {
                    let _ = begin_clear_pass(&mut encoder, cur_target, "retained target clear");
                    *cur_needs_clear = false;
                }
                let dst = dst_scratch.get_or_insert_with(|| {
                    scratch_texture(gpu, target_w, target_h, format, "dst copy")
                });
                let (dst_tex, dst_view) = (dst.render().texture(), &**dst.render());
                copy_window(&mut encoder, cur_target.texture(), dst_tex, window);
                let mut buf_bytes = Vec::with_capacity(batch.len() * stride);
                let mut offsets = Vec::with_capacity(batch.len());
                let blend_flags = pack_blend_flags(blend);
                for frag in batch {
                    let mut u = build_fragment_uniform(
                        frag,
                        &opts.planes[plane],
                        params,
                        opts.to_device,
                        vp,
                        multipart[plane],
                        1.0,
                        opacity.clamp(0.0, 1.0),
                    );
                    u.flags[2] = blend_flags;
                    if root_backdrop {
                        u.clear = opts.clear;
                    }
                    let off = buf_bytes.len() as u32;
                    buf_bytes.extend_from_slice(bytemuck::bytes_of(&u));
                    buf_bytes.resize(off as usize + stride, 0);
                    offsets.push(off);
                }
                let ubuf = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("retained replace uniforms"),
                        contents: &buf_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let bgs = plane_bind_groups(&res, gpu, &ubuf, opts.shaded, batch);
                let bg1 = res.create_bg1(&gpu.device, dst_view, None, None);
                let fmts = res.formats.get(&format).unwrap();
                {
                    let mut pass = begin_load_pass(&mut encoder, cur_target, "retained replace");
                    pass.set_scissor_rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
                    pass.set_pipeline(&fmts.replace);
                    pass.set_bind_group(1, &bg1, &[]);
                    for &off in &offsets {
                        pass.set_bind_group(0, &bgs[&plane], &[off]);
                        pass.draw(0..6, 0..1);
                    }
                }
                if let Some((keep_view, keep_needs_clear)) = cur_keep {
                    let mut pass = if *keep_needs_clear {
                        *keep_needs_clear = false;
                        begin_clear_white_pass(&mut encoder, keep_view, "retained replace keep")
                    } else {
                        begin_load_pass(&mut encoder, keep_view, "retained replace keep")
                    };
                    pass.set_scissor_rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
                    pass.set_pipeline(&res.keep_mul_pipeline);
                    pass.set_bind_group(1, &bg1, &[]);
                    for &off in &offsets {
                        pass.set_bind_group(0, &bgs[&plane], &[off]);
                        pass.draw(0..6, 0..1);
                    }
                }
            }
            RunOp::Blend { mode } => {
                // Batch contiguous pieces of the same plane or tiled sample
                // family sharing this blend mode: pieces within a single plane
                // (BSP cuts) or sample family (disjoint half-open ownership)
                // never overlap, so one copy of the target serves all.
                let start = idx;
                let first_family = opts.planes[first_plane].sample_family;
                while idx < fragments.len() {
                    let p = fragments[idx].plane;
                    if opts.planes[p].isolation.as_slice() != want_iso
                        || opts.groups.get(p).copied().flatten().is_some()
                    {
                        break;
                    }
                    let cur_op = opts.ops.get(p).copied().unwrap_or(opts.planes[p].op);
                    if cur_op != (RunOp::Blend { mode }) {
                        break;
                    }
                    let same_unit = p == first_plane
                        || (first_family != 0 && opts.planes[p].sample_family == first_family);
                    if !same_unit {
                        break;
                    }
                    idx += 1;
                }
                let batch = &fragments[start..idx];
                let window = [
                    batch.iter().map(|f| f.bbox[0]).min().unwrap_or(0) - opts.grid[0],
                    batch.iter().map(|f| f.bbox[1]).min().unwrap_or(0) - opts.grid[1],
                    batch.iter().map(|f| f.bbox[2]).max().unwrap_or(0) - opts.grid[0],
                    batch.iter().map(|f| f.bbox[3]).max().unwrap_or(0) - opts.grid[1],
                ];
                let window = [
                    window[0].clamp(rx0.cast_signed(), rx1.cast_signed()) as u32,
                    window[1].clamp(ry0.cast_signed(), ry1.cast_signed()) as u32,
                    window[2].clamp(rx0.cast_signed(), rx1.cast_signed()) as u32,
                    window[3].clamp(ry0.cast_signed(), ry1.cast_signed()) as u32,
                ];
                if window[2] <= window[0] || window[3] <= window[1] {
                    continue;
                }
                let mut buf_bytes = Vec::with_capacity(batch.len() * stride);
                let mut active = Vec::with_capacity(batch.len());
                let blend_flags = pack_blend_flags(mode);
                for frag in batch {
                    let Some((_, params)) = opts.shaded[frag.plane].as_ref() else {
                        continue;
                    };
                    let mut u = build_fragment_uniform(
                        frag,
                        &opts.planes[frag.plane],
                        params,
                        opts.to_device,
                        vp,
                        multipart[frag.plane],
                        7.0,
                        1.0,
                    );
                    u.flags[2] = blend_flags;
                    let off = buf_bytes.len() as u32;
                    buf_bytes.extend_from_slice(bytemuck::bytes_of(&u));
                    buf_bytes.resize(off as usize + stride, 0);
                    active.push((frag.plane, off));
                }
                if active.is_empty() {
                    continue;
                }
                if *cur_needs_clear {
                    let _ = begin_clear_pass(&mut encoder, cur_target, "retained target clear");
                    *cur_needs_clear = false;
                }
                let dst = dst_scratch.get_or_insert_with(|| {
                    scratch_texture(gpu, target_w, target_h, format, "dst copy")
                });
                let (dst_tex, dst_view) = (dst.render().texture(), &**dst.render());
                copy_window(&mut encoder, cur_target.texture(), dst_tex, window);
                let ubuf = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("retained blend uniforms"),
                        contents: &buf_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let bgs = plane_bind_groups(&res, gpu, &ubuf, opts.shaded, batch);
                let bg1 = res.create_bg1(&gpu.device, dst_view, None, None);
                let fmts = res.formats.get(&format).unwrap();
                {
                    let mut pass = begin_load_pass(&mut encoder, cur_target, "retained blend");
                    pass.set_scissor_rect(
                        window[0],
                        window[1],
                        window[2] - window[0],
                        window[3] - window[1],
                    );
                    pass.set_pipeline(&fmts.replace);
                    pass.set_bind_group(1, &bg1, &[]);
                    for &(p, off) in &active {
                        pass.set_bind_group(0, &bgs[&p], &[off]);
                        pass.draw(0..6, 0..1);
                    }
                }
                if let Some((keep_view, keep_needs_clear)) = cur_keep {
                    let mut pass = if *keep_needs_clear {
                        *keep_needs_clear = false;
                        begin_clear_white_pass(&mut encoder, keep_view, "retained blend keep")
                    } else {
                        begin_load_pass(&mut encoder, keep_view, "retained blend keep")
                    };
                    pass.set_scissor_rect(
                        window[0],
                        window[1],
                        window[2] - window[0],
                        window[3] - window[1],
                    );
                    pass.set_pipeline(&res.keep_over_pipeline);
                    for &(p, off) in &active {
                        pass.set_bind_group(0, &bgs[&p], &[off]);
                        pass.draw(0..6, 0..1);
                    }
                }
            }
        }
    }

    while !iso_stack.is_empty() {
        pop_isolation(
            &mut iso_stack,
            &mut encoder,
            &mut needs_clear,
            &mut dst_scratch,
        );
    }

    if needs_clear {
        let _ = begin_clear_pass(&mut encoder, target, "retained target clear");
    }

    gpu.queue.submit(Some(encoder.finish()));
    segment_stats(|s| s.submissions += 1);
}

/// A scratch target from the device's pool (`ScratchPool`): reused across
/// frames once nothing holds it, instead of allocated per group.
fn scratch_texture(
    gpu: &crate::record::GpuContext,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    label: &str,
) -> crate::stored_view::StoredView {
    gpu.scratch.take(
        &gpu.device,
        &wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
    )
}

fn begin_clear_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    view: &'a wgpu::TextureView,
    label: &'static str,
) -> wgpu::RenderPass<'a> {
    begin_clear_colour_pass(encoder, view, label, wgpu::Color::TRANSPARENT)
}

fn begin_clear_white_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    view: &'a wgpu::TextureView,
    label: &'static str,
) -> wgpu::RenderPass<'a> {
    begin_clear_colour_pass(encoder, view, label, wgpu::Color::WHITE)
}

fn begin_clear_colour_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    view: &'a wgpu::TextureView,
    label: &'static str,
    clear_value: wgpu::Color,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear_value),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    })
}

fn begin_load_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    view: &'a wgpu::TextureView,
    label: &'static str,
) -> wgpu::RenderPass<'a> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    })
}

/// One bind group for each plane drawn in `fragments`: its texture, with
/// the dynamic-offset uniforms of `uniforms`.
fn plane_bind_groups(
    resources: &ContextResources,
    gpu: &crate::record::GpuContext,
    uniforms: &wgpu::Buffer,
    shaded: &Shaded,
    fragments: &[DeviceFragment],
) -> HashMap<usize, wgpu::BindGroup> {
    let mut groups = HashMap::new();
    for fragment in fragments {
        if let Some((view, _)) = shaded[fragment.plane].as_ref() {
            groups
                .entry(fragment.plane)
                .or_insert_with(|| resources.create_bg0(&gpu.device, uniforms, view));
        }
    }
    groups
}

/// Copies the window `[x0, y0, x1, y1]` of `source` to the same place in
/// `destination`: what a pass reading the destination there needs, rather
/// than the whole texture.
fn copy_window(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Texture,
    destination: &wgpu::Texture,
    [x0, y0, x1, y1]: [u32; 4],
) {
    let origin = wgpu::Origin3d { x: x0, y: y0, z: 0 };
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            origin,
            ..source.as_image_copy()
        },
        wgpu::TexelCopyTextureInfo {
            origin,
            ..destination.as_image_copy()
        },
        wgpu::Extent3d {
            width: x1 - x0,
            height: y1 - y0,
            depth_or_array_layers: 1,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_animate::transform::Matrix3d;
    use iced_core::{Degrees, Point};

    /// `context.wgsl`'s `dev_to_local`, in f64 on the packed rows.
    fn shader_dev_to_local(rows: [[f32; 3]; 3], device: Point) -> Option<Point> {
        let dot = |r: [f32; 3]| {
            f64::from(r[0]) * f64::from(device.x)
                + f64::from(r[1]) * f64::from(device.y)
                + f64::from(r[2])
        };
        let w = dot(rows[2]);
        (w > 0.0).then(|| Point::new((dot(rows[0]) / w) as f32, (dot(rows[1]) / w) as f32))
    }

    #[test]
    fn the_uploaded_device_map_inverts_the_plane_map() {
        // CPU arithmetic: the rows the shader reads must send each mapped
        // local point back to itself. Tolerance 1e-3 local px: the f32
        // inverse rounds.
        let planes = [
            Matrix3d::with_translation(37.5, -12.25, 0.0),
            Matrix3d::with_rotation_z(Degrees(30.0)) * Matrix3d::with_translation(8.0, 4.0, 0.0),
            Matrix3d::with_perspective(Some(400.0))
                * Matrix3d::with_rotation_y(Degrees(35.0))
                * Matrix3d::with_translation(20.0, 10.0, 0.0),
        ];
        for (i, matrix) in planes.into_iter().enumerate() {
            let to_device = Homography::from(Affine::with_scale(1.5, 1.5)) * matrix.flatten();
            let rows = from_device_rows(to_device);
            for local in [
                Point::new(0.0, 0.0),
                Point::new(13.0, 7.0),
                Point::new(-4.0, 21.0),
            ] {
                let device = to_device.map_point(local).expect("in front of the eye");
                let back = shader_dev_to_local(rows, device)
                    .unwrap_or_else(|| panic!("plane {i}: w <= 0 at {local:?}"));
                assert!(
                    (back.x - local.x).abs() < 1e-3 && (back.y - local.y).abs() < 1e-3,
                    "plane {i}: {local:?} -> {device:?} -> {back:?}"
                );
            }
        }
    }
}
