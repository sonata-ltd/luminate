//! A 3D rendering context on wgpu: its pieces drawn back to front into a 4×
//! multisampled offscreen target, resolved, and composited one texel per
//! device pixel. See `context.rs` for what is drawn and why; this is the
//! same algorithm on the GPU, whose rasteriser supplies the coverage
//! samples and the top-left rule.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use iced_core::Rectangle;
use iced_wgpu::graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};
use iced_wgpu::wgpu;

use crate::context::Prepared;

const SHADER: &str = include_str!("shader/context.wgsl");

/// What a piece's plane is shaded with: its inverse map from offscreen
/// pixels to its layout space, the rectangles the texture and the box occupy
/// there, the box's corners, the plane's opacity and the target's size.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PlaneParams {
    u: [f32; 4],
    v: [f32; 4],
    w: [f32; 4],
    bounds: [f32; 4],
    content: [f32; 4],
    radii: [f32; 4],
    /// Opacity, the offscreen target's width and height, and the
    /// reconstruction kernel (`FilterQuality::shader_mode`).
    extra: [f32; 4],
    /// Where the texture lies in its layer's texel grid; see
    /// `ContextPlane::window`.
    window: [f32; 4],
    /// Texels per unit of the layer.
    per_unit: [f32; 4],
}

const PARAMS_SIZE: u64 = std::mem::size_of::<PlaneParams>() as u64;

/// The offscreen target's origin in the frame's pixels, for the composite.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlitParams {
    origin: [f32; 4],
}

static NEXT: AtomicU64 = AtomicU64::new(0);

/// One 3D rendering context drawn into the frame.
#[derive(Debug)]
pub(crate) struct ContextPrimitive {
    id: u64,
    /// Per plane: its texture, and what it is shaded with.
    planes: Vec<Option<(Arc<wgpu::TextureView>, PlaneParams)>>,
    /// The pieces' triangles, in offscreen pixels.
    vertices: Vec<[f32; 2]>,
    /// Back to front: each piece's plane and its range in `vertices`.
    draws: Vec<(usize, std::ops::Range<u32>)>,
    /// The offscreen target, in the frame's pixels.
    device: Rectangle,
}

impl ContextPrimitive {
    /// The primitive for `prepared`, with the texture of each plane (`None`
    /// draws nothing of that plane) and each plane's opacity, texture
    /// rectangle, box and corners.
    pub(crate) fn new(
        prepared: &Prepared,
        planes: &[crate::ContextPlane],
        views: Vec<Option<(Arc<wgpu::TextureView>, iced_core::Size<u32>)>>,
    ) -> Self {
        let origin = prepared.device.position();
        let size = prepared.device.size();
        let planes = planes
            .iter()
            .zip(views)
            .zip(&prepared.to_local)
            .map(|((plane, view), to_local)| {
                let (view, texels) = view?;
                // From offscreen pixels: through the frame's pixels.
                let map = (*to_local
                    * iced_animate::transform::Homography::from(
                        iced_animate::transform::Affine::with_translation(iced_core::Vector::new(
                            origin.x, origin.y,
                        )),
                    ))
                .normalised()
                .to_array();
                let radii =
                    crate::geometry::clamp_radii(plane.shape().size(), plane.corners.into());
                let rect = |r: Rectangle| [r.x, r.y, r.width, r.height];
                let params = PlaneParams {
                    u: [map[0], map[1], map[2], 0.0],
                    v: [map[3], map[4], map[5], 0.0],
                    w: [map[6], map[7], map[8], 0.0],
                    bounds: rect(plane.layer()),
                    content: rect(plane.shape()),
                    radii,
                    extra: [
                        plane.opacity.clamp(0.0, 1.0),
                        size.width,
                        size.height,
                        plane.filter.shader_mode(),
                    ],
                    window: plane.window.map_or([0.0; 4], |(layer, scale)| {
                        crate::geometry::tile_window(plane.bounds, layer, scale)
                    }),
                    // Texels per unit, as `context.rs` divides them: the
                    // layer's size in texels over its own.
                    per_unit: {
                        let layer = plane.layer();
                        let (w, h) = plane.window.map_or(
                            (texels.width as f32, texels.height as f32),
                            |(layer, scale)| (layer.width * scale, layer.height * scale),
                        );
                        [w / layer.width, h / layer.height, 0.0, 0.0]
                    },
                };
                let finite =
                    bytemuck::cast_slice::<PlaneParams, f32>(std::slice::from_ref(&params))
                        .iter()
                        .all(|value| value.is_finite());
                finite.then_some((view, params))
            })
            .collect();

        let mut vertices = Vec::new();
        let mut draws = Vec::new();
        for (plane, outline) in &prepared.pieces {
            let start = vertices.len() as u32;
            let first = outline[0];
            for pair in outline[1..].windows(2) {
                for p in [first, pair[0], pair[1]] {
                    vertices.push([p.x - origin.x, p.y - origin.y]);
                }
            }
            draws.push((*plane, start..vertices.len() as u32));
        }

        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            planes,
            vertices,
            draws,
            device: prepared.device,
        }
    }
}

/// What one context drew this frame: its targets and buffers.
struct Prepared_ {
    msaa: wgpu::TextureView,
    resolved_bind_group: wgpu::BindGroup,
    resolved: wgpu::TextureView,
    vertices: wgpu::Buffer,
    _params: wgpu::Buffer,
    bind_groups: Vec<Option<wgpu::BindGroup>>,
    /// The offscreen target, in the frame's pixels, and the part of it
    /// inside the frame.
    device: Rectangle<u32>,
    offscreen_origin: (i64, i64),
}

pub(crate) struct ContextPipeline {
    msaa_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    plane_layout: wgpu::BindGroupLayout,
    blit_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    format: wgpu::TextureFormat,
    stride: u64,
    prepared: HashMap<u64, Prepared_>,
}

impl Pipeline for ContextPipeline {
    #[allow(clippy::too_many_lines)] // two pipelines, described once
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache context shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let plane_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache context plane layout"),
            entries: &[
                texture_entry(0),
                sampler_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(PARAMS_SIZE),
                    },
                    count: None,
                },
            ],
        });
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache context blit layout"),
            entries: &[
                texture_entry(0),
                sampler_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<BlitParams>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });
        let target = |format| {
            [Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })]
        };
        let pipeline = |label,
                        layout: &wgpu::BindGroupLayout,
                        vs,
                        fs,
                        buffers: &[wgpu::VertexBufferLayout<'_>],
                        samples| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &target(format),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: samples,
                    ..wgpu::MultisampleState::default()
                },
                multiview: None,
                cache: None,
            })
        };
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: 8,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            }],
        };
        let msaa_pipeline = pipeline(
            "iced_texture_cache context pieces",
            &plane_layout,
            "vs_piece",
            "fs_piece",
            &[vertex_layout],
            4,
        );
        let blit_pipeline = pipeline(
            "iced_texture_cache context composite",
            &blit_layout,
            "vs_blit",
            "fs_blit",
            &[],
            1,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("iced_texture_cache context sampler"),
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
            msaa_pipeline,
            blit_pipeline,
            plane_layout,
            blit_layout,
            sampler,
            format,
            stride,
            prepared: HashMap::new(),
        }
    }

    fn trim(&mut self) {
        self.prepared.clear();
    }
}

impl Primitive for ContextPrimitive {
    type Pipeline = ContextPipeline;

    #[allow(clippy::too_many_lines)] // every buffer and target of one context
    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        use wgpu::util::DeviceExt as _;

        let (width, height) = (self.device.width as u32, self.device.height as u32);
        let limit = device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > limit || height > limit || self.vertices.is_empty()
        {
            return;
        }
        // The part of the offscreen target inside the frame.
        let frame = viewport.physical_size();
        let (left, top) = (self.device.x as i64, self.device.y as i64);
        let (right, bottom) = (left + i64::from(width), top + i64::from(height));
        let clamp = |value: i64, max: u32| value.clamp(0, i64::from(max)) as u32;
        let (x0, y0) = (clamp(left, frame.width), clamp(top, frame.height));
        let (x1, y1) = (clamp(right, frame.width), clamp(bottom, frame.height));
        if x1 <= x0 || y1 <= y0 {
            return;
        }

        let texture = |label, samples, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format: pipeline.format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let msaa = texture(
            "iced_texture_cache context samples",
            4,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let resolved = texture(
            "iced_texture_cache context resolved",
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );

        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iced_texture_cache context vertices"),
            contents: bytemuck::cast_slice(&self.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let stride = pipeline.stride as usize;
        let mut bytes = vec![0_u8; stride * self.planes.len().max(1)];
        for (chunk, plane) in bytes.chunks_exact_mut(stride).zip(&self.planes) {
            if let Some((_, params)) = plane {
                chunk[..PARAMS_SIZE as usize].copy_from_slice(bytemuck::bytes_of(params));
            }
        }
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iced_texture_cache context params"),
            contents: &bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind_groups = self
            .planes
            .iter()
            .map(|plane| {
                let (view, _) = plane.as_ref()?;
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("iced_texture_cache context plane"),
                    layout: &pipeline.plane_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&pipeline.sampler),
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
                }))
            })
            .collect();

        let blit = BlitParams {
            origin: [self.device.x, self.device.y, 0.0, 0.0],
        };
        let blit = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iced_texture_cache context blit params"),
            contents: bytemuck::bytes_of(&blit),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let resolved_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache context resolved"),
            layout: &pipeline.blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&resolved),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&pipeline.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: blit.as_entire_binding(),
                },
            ],
        });
        let _ = queue;
        let _ = pipeline.prepared.insert(
            self.id,
            Prepared_ {
                msaa,
                resolved_bind_group,
                resolved,
                vertices,
                _params: params,
                bind_groups,
                device: Rectangle {
                    x: x0,
                    y: y0,
                    width: x1 - x0,
                    height: y1 - y0,
                },
                offscreen_origin: (left, top),
            },
        );
    }

    fn render(
        &self,
        pipeline: &Self::Pipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
    ) {
        let Some(prepared) = pipeline.prepared.get(&self.id) else {
            return;
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("iced_texture_cache context pieces"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &prepared.msaa,
                    depth_slice: None,
                    resolve_target: Some(&prepared.resolved),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&pipeline.msaa_pipeline);
            pass.set_vertex_buffer(0, prepared.vertices.slice(..));
            for (plane, range) in &self.draws {
                let Some(Some(bind_group)) = prepared.bind_groups.get(*plane) else {
                    continue;
                };
                let offset = u32::try_from(pipeline.stride * *plane as u64).unwrap_or(u32::MAX);
                pass.set_bind_group(0, bind_group, &[offset]);
                pass.draw(range.clone(), 0..1);
            }
        }

        // Composite the resolved context, one texel per pixel, within the
        // frame and the clip.
        let device = prepared.device;
        let x0 = device.x.max(clip_bounds.x);
        let y0 = device.y.max(clip_bounds.y);
        let x1 = (device.x + device.width).min(clip_bounds.x + clip_bounds.width);
        let y1 = (device.y + device.height).min(clip_bounds.y + clip_bounds.height);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iced_texture_cache context composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&pipeline.blit_pipeline);
        pass.set_bind_group(0, &prepared.resolved_bind_group, &[]);
        pass.set_scissor_rect(x0, y0, x1 - x0, y1 - y0);
        let _ = prepared.offscreen_origin;
        pass.draw(0..3, 0..1);
    }
}
