//! Native encoded-byte snapshot mip pass, separate from ordinary layer LOD.
use crate::stored_view::{ReadView, StoredView};
use iced_core::Size;
use iced_wgpu::wgpu::{self, util::DeviceExt};

const SHADER: &str = concat!(
    include_str!("shader/snapshot_mip.wgsl"),
    "\n",
    include_str!("shader/blend.wgsl")
);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    source: [u32; 2],
    halve: u32,
    padding: u32,
    destination_origin: [u32; 2],
    source_origin: [u32; 2],
}

#[derive(Debug)]
pub(crate) struct Pipeline {
    reduce: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    tables: wgpu::Buffer,
}

/// Exact signed intersection before narrowing the shader's unsigned window.
fn mip_placement(
    source_size: Size<u32>,
    halve: bool,
    origin: (i32, i32),
    size: Size<u32>,
    reduced: Size<u32>,
    clip: Option<[u32; 4]>,
) -> (Params, Option<[u32; 4]>) {
    // Compute intersection in i64 before narrowing. Even extreme
    // signed offsets never enter a wrapping shader subtraction.
    let x0 = i64::from(origin.0).max(0).min(i64::from(size.width));
    let y0 = i64::from(origin.1).max(0).min(i64::from(size.height));
    let x1 = (i64::from(origin.0) + i64::from(reduced.width))
        .max(0)
        .min(i64::from(size.width));
    let y1 = (i64::from(origin.1) + i64::from(reduced.height))
        .max(0)
        .min(i64::from(size.height));
    let mut draw_x0 = x0;
    let mut draw_y0 = y0;
    let mut draw_x1 = x1;
    let mut draw_y1 = y1;
    if let Some([clip_x, clip_y, clip_w, clip_h]) = clip {
        draw_x0 = draw_x0.max(i64::from(clip_x));
        draw_y0 = draw_y0.max(i64::from(clip_y));
        draw_x1 = draw_x1.min(i64::from(clip_x).saturating_add(i64::from(clip_w)));
        draw_y1 = draw_y1.min(i64::from(clip_y).saturating_add(i64::from(clip_h)));
    }
    let intersects = draw_x1 > draw_x0 && draw_y1 > draw_y0;
    let params = Params {
        source: [source_size.width, source_size.height],
        halve: u32::from(halve),
        padding: 0,
        destination_origin: [draw_x0 as u32, draw_y0 as u32],
        source_origin: if intersects {
            [
                u32::try_from(draw_x0 - i64::from(origin.0)).expect("native mip x origin"),
                u32::try_from(draw_y0 - i64::from(origin.1)).expect("native mip y origin"),
            ]
        } else {
            [0, 0]
        },
    };
    let scissor = intersects.then_some([
        draw_x0 as u32,
        draw_y0 as u32,
        (draw_x1 - draw_x0) as u32,
        (draw_y1 - draw_y0) as u32,
    ]);
    (params, scissor)
}

impl Pipeline {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native snapshot mip"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("native snapshot mip"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<Params>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(crate::blend::TABLES_SIZE),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("native snapshot mip"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("native snapshot mip"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: crate::CACHE_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        Self {
            reduce: pipeline,
            layout,
            tables: crate::blend::Tables::buffer(device),
        }
    }

    fn target(device: &wgpu::Device, size: Size<u32>) -> StoredView {
        assert!(
            size.width > 0
                && size.height > 0
                && size.width <= device.limits().max_texture_dimension_2d
                && size.height <= device.limits().max_texture_dimension_2d,
            "native snapshot mip allocation exceeds device capacity: {size:?}"
        );
        StoredView::create(
            device,
            &wgpu::TextureDescriptor {
                label: Some("native snapshot mip target"),
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::CACHE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_clipped(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: ReadView,
        mut source_size: Size<u32>,
        levels: u32,
        target: Option<StoredView>,
        target_size: Size<u32>,
        offset: (i32, i32),
        clip: Option<[u32; 4]>,
    ) -> StoredView {
        let (mut source, encoded) = source.into_parts();
        assert!(
            encoded,
            "native snapshot reduction requires an owned encoded read capability"
        );
        let mut final_target = target;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("native snapshot mip"),
        });
        let mut result = None;
        for step in 0..levels.max(1) {
            let last = step == levels.max(1) - 1;
            let reduced = if levels == 0 {
                source_size
            } else {
                Size::new(
                    source_size.width.div_ceil(2).max(1),
                    source_size.height.div_ceil(2).max(1),
                )
            };
            let size = if last { target_size } else { reduced };
            let origin = if last { offset } else { (0, 0) };
            let kept = if last { final_target.take() } else { None };
            let fresh = kept.is_none();
            let output = kept.unwrap_or_else(|| Self::target(device, size));
            let (params, scissor) = mip_placement(
                source_size,
                levels != 0,
                origin,
                size,
                reduced,
                if last { clip } else { None },
            );
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("native mip placement"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("native mip input"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.tables.as_entire_binding(),
                    },
                ],
            });
            let timer = crate::timing::begin_on(device, queue, "native snapshot mip");
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("native snapshot mip"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: output.render(),
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: if fresh {
                                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                            } else {
                                wgpu::LoadOp::Load
                            },
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: crate::timing::writes(timer.as_ref()),
                    occlusion_query_set: None,
                });
                if let Some([x, y, width, height]) = scissor {
                    pass.set_pipeline(&self.reduce);
                    pass.set_bind_group(0, &group, &[]);
                    pass.set_scissor_rect(x, y, width, height);
                    pass.draw(0..3, 0..1);
                }
            }
            crate::timing::finish(timer, &mut encoder);
            if last {
                result = Some(output);
            } else {
                let (view, encoded) = output.read().into_parts();
                assert!(encoded);
                source = view;
                source_size = reduced;
            }
        }
        queue.submit(Some(encoder.finish()));
        result.expect("at least one native snapshot mip/copy pass")
    }
}
