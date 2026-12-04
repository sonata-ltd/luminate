//! Bounded native replay of canonical AREA stencils. Geometry carries no
//! source colour to the CPU. Immutable native windows remain GPU textures.

use crate::{
    snapshot_area_gpu::Input,
    snapshot_stencil::{Class, Plan},
    stored_view::StoredView,
};
use iced_core::Size;
use iced_wgpu::wgpu::{self, util::DeviceExt};
use std::sync::Arc;

const SHADER: &str = concat!(
    include_str!("shader/area_float.wgsl"),
    "\n",
    include_str!("shader/snapshot_replay.wgsl")
);

#[derive(Debug)]
pub(crate) struct Pipeline {
    layout: wgpu::BindGroupLayout,
    accumulate: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    caps: wgpu::Buffer,
}
type ReplayPasses = std::collections::BTreeMap<
    (u32, i64, i64, usize),
    Vec<(usize, usize, crate::snapshot_stencil::MipTerm)>,
>;

/// Canonical pass and term order, independent of the physical source windows.
fn replay_passes(plans: &[Plan], inputs: &[Input]) -> ReplayPasses {
    let input_bounds = inputs
        .iter()
        .map(|input| {
            [
                input.origin.0,
                input.origin.1,
                input
                    .origin
                    .0
                    .checked_add(i64::from(input.size.width))
                    .expect("AREA native x bound overflow"),
                input
                    .origin
                    .1
                    .checked_add(i64::from(input.size.height))
                    .expect("AREA native y bound overflow"),
            ]
        })
        .collect::<Vec<_>>();
    let mut passes = ReplayPasses::new();
    for (pixel, plan) in plans.iter().enumerate() {
        for (pair, list) in [&plan.first, &plan.second].into_iter().enumerate() {
            for term in list {
                let (index, input) = inputs
                    .iter()
                    .enumerate()
                    .find(|(index, input)| {
                        let bounds = input_bounds[*index];
                        input.level == term.level
                            && term.x >= bounds[0]
                            && term.y >= bounds[1]
                            && term.x < bounds[2]
                            && term.y < bounds[3]
                    })
                    .expect("canonical demanded native byte");
                passes
                    .entry((term.level, term.y, input.origin.0, index))
                    .or_default()
                    .push((pixel, pair, term.clone()));
            }
        }
    }
    passes
}

type ReplayWords = Vec<[u32; 4]>;

fn replay_chunk(
    chunk: &[(usize, usize, crate::snapshot_stencil::MipTerm)],
    input: &Input,
    pixels: usize,
) -> (ReplayWords, ReplayWords) {
    let mut heads = vec![[0; 4]; pixels];
    let mut data = Vec::with_capacity(chunk.len());
    for (pixel, pair, term) in chunk {
        let head = &mut heads[*pixel];
        if head[*pair * 2 + 1] == 0 {
            head[*pair * 2] = data.len() as u32;
        }
        head[*pair * 2 + 1] += 1;
        data.push([
            u32::try_from(
                term.x
                    .checked_sub(input.origin.0)
                    .expect("AREA native x offset overflow"),
            )
            .expect("AREA native x offset outside window"),
            u32::try_from(
                term.y
                    .checked_sub(input.origin.1)
                    .expect("AREA native y offset overflow"),
            )
            .expect("AREA native y offset outside window"),
            term.weight.to_bits(),
            0,
        ]);
    }
    (heads, data)
}

struct ReplayResources {
    raw: wgpu::Texture,
    raw_view: wgpu::TextureView,
    classes: Arc<wgpu::TextureView>,
    uniform: wgpu::Buffer,
    decisions: wgpu::Buffer,
    sums: wgpu::Buffer,
    placeholder: StoredView,
}

fn upload(
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage,
    })
}

impl ReplayResources {
    fn new(device: &wgpu::Device, size: Size<u32>, plans: &[Plan], target: &StoredView) -> Self {
        let raw = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("AREA native write"),
            size: wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let raw_view = raw.create_view(&wgpu::TextureViewDescriptor::default());
        let classes = target.read().area_class().unwrap();
        let uniform = upload(
            device,
            "AREA raster",
            bytemuck::cast_slice(&[size.width, size.height, 4, 0]),
            wgpu::BufferUsages::UNIFORM,
        );
        let decisions = plans
            .iter()
            .map(|plan| {
                [
                    u32::from(plan.class != Class::Point),
                    plan.visible.to_bits(),
                    match plan.class {
                        Class::Area(choice) => choice.blend.to_bits(),
                        _ => 0,
                    },
                    0,
                ]
            })
            .collect::<Vec<_>>();
        let decisions = upload(
            device,
            "AREA retained decisions",
            bytemuck::cast_slice(&decisions),
            wgpu::BufferUsages::STORAGE,
        );
        let sums = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("AREA canonical accumulators"),
            size: plans.len() as u64 * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let placeholder = StoredView::create(
            device,
            &wgpu::TextureDescriptor {
                label: Some("AREA no source"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::CACHE_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        Self {
            raw,
            raw_view,
            classes,
            uniform,
            decisions,
            sums,
            placeholder,
        }
    }
}

struct ReplayDispatch<'a> {
    pipeline: &'a Pipeline,
    device: &'a wgpu::Device,
    size: Size<u32>,
    resources: &'a ReplayResources,
}

impl ReplayDispatch<'_> {
    fn run(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        heads: &[[u32; 4]],
        terms: &[[u32; 4]],
        pipeline: &wgpu::ComputePipeline,
    ) {
        let headers = upload(
            self.device,
            "AREA term ranges",
            bytemuck::cast_slice(heads),
            wgpu::BufferUsages::STORAGE,
        );
        let zero = [[0_u32; 4]];
        let terms = upload(
            self.device,
            "AREA canonical terms",
            bytemuck::cast_slice(if terms.is_empty() { &zero } else { terms }),
            wgpu::BufferUsages::STORAGE,
        );
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("AREA native replay"),
            layout: &self.pipeline.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.resources.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: headers.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: terms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.resources.sums.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.resources.decisions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.resources.raw_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.resources.classes),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.pipeline.caps.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("AREA canonical replay pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(self.size.width.div_ceil(8), self.size.height.div_ceil(8), 1);
    }
}

impl Pipeline {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let _span = crate::timing::cpu_span("AREA native replay cold pipelines");
        if crate::timing::cpu_enabled() {
            eprintln!("AREA replay pipeline creation begin");
        }
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let image = |binding, format| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("canonical AREA replay"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(2, true),
                storage(3, true),
                storage(4, false),
                storage(5, true),
                image(6, wgpu::TextureFormat::Rgba8Unorm),
                image(7, wgpu::TextureFormat::Rgba32Float),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("canonical AREA integer replay"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let create = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        Self {
            accumulate: create("accumulate"),
            finish: create("finish"),
            layout,
            caps: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("D85 native colour limits"),
                contents: bytemuck::cast_slice(
                    &iced_animate::premultiplied::srgb_cap().map(u32::from),
                ),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
        }
    }

    pub(crate) fn target(device: &wgpu::Device, size: Size<u32>) -> StoredView {
        let descriptor = wgpu::TextureDescriptor {
            label: Some("canonical AREA native result"),
            size: wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::CACHE_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        };
        let stored = StoredView::create(device, &descriptor);
        let class = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("retained AREA class and coverage"),
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            ..descriptor
        });
        stored.with_area_class(Arc::new(
            class.create_view(&wgpu::TextureViewDescriptor::default()),
        ))
    }

    pub(crate) fn copy(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        from: &StoredView,
        to: &StoredView,
        offset: (u32, u32),
        size: Size<u32>,
    ) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let copy = |encoder: &mut wgpu::CommandEncoder, a: &wgpu::Texture, b: &wgpu::Texture| {
            assert!(size.width <= a.width() && size.height <= a.height());
            assert!(
                offset
                    .0
                    .checked_add(size.width)
                    .is_some_and(|end| end <= b.width())
            );
            assert!(
                offset
                    .1
                    .checked_add(size.height)
                    .is_some_and(|end| end <= b.height())
            );
            encoder.copy_texture_to_texture(
                a.as_image_copy(),
                wgpu::TexelCopyTextureInfo {
                    texture: b,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: offset.0,
                        y: offset.1,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
            );
        };
        copy(&mut encoder, from.render().texture(), to.render().texture());
        copy(
            &mut encoder,
            from.read().area_class().unwrap().texture(),
            to.read().area_class().unwrap().texture(),
        );
        queue.submit([encoder.finish()]);
    }

    pub(crate) fn windows(device: &wgpu::Device, size: Size<u32>) -> Vec<(u32, u32, Size<u32>)> {
        crate::snapshot_footprint_gpu::work_windows(
            size,
            u64::from(device.limits().max_storage_buffer_binding_size).min(4 * 1024 * 1024),
            64,
            device.limits().max_compute_workgroups_per_dimension,
        )
    }

    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: Size<u32>,
        plans: &[Plan],
        inputs: &[Input],
    ) -> StoredView {
        let _span = crate::timing::cpu_span("AREA native replay encoding and submit");
        assert_eq!(
            plans.len(),
            (size.width as usize)
                .checked_mul(size.height as usize)
                .expect("AREA pixel count overflow")
        );
        let windows = Self::windows(device, size);
        if windows.len() > 1 {
            let target = Self::target(device, size);
            for (x, y, part_size) in windows {
                let mut part =
                    Vec::with_capacity(part_size.width as usize * part_size.height as usize);
                for row in y..y + part_size.height {
                    part.extend_from_slice(
                        &plans[(row * size.width + x) as usize
                            ..(row * size.width + x + part_size.width) as usize],
                    );
                }
                let stored = self.run(device, queue, part_size, &part, inputs);
                Self::copy(device, queue, &stored, &target, (x, y), part_size);
            }
            return target;
        }
        let target = Self::target(device, size);
        crate::diagnostics::add(|l| &l.snapshot_area_windows, inputs.len() as u64);
        crate::diagnostics::add(
            |l| &l.snapshot_area_terms,
            plans
                .iter()
                .map(|plan| (plan.first.len() + plan.second.len()) as u64)
                .sum(),
        );
        let resources = ReplayResources::new(device, size, plans, &target);
        let passes = replay_passes(plans, inputs);
        let maximum = (device.limits().max_storage_buffer_binding_size as usize / 16).max(1);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&resources.sums, 0, None);
        let dispatch = ReplayDispatch {
            pipeline: self,
            device,
            size,
            resources: &resources,
        };
        for ((_, _, _, index), mut terms) in passes {
            terms.sort_by_key(|(pixel, pair, term)| (*pixel, *pair, term.x));
            let input = &inputs[index];
            let (view, encoded) = input.read.clone().into_parts();
            assert!(encoded);
            for chunk in terms.chunks(maximum) {
                let (heads, data) = replay_chunk(chunk, input, plans.len());
                dispatch.run(&mut encoder, &view, &heads, &data, &self.accumulate);
            }
        }
        dispatch.run(
            &mut encoder,
            resources.placeholder.render(),
            &vec![[0; 4]; plans.len()],
            &[],
            &self.finish,
        );
        encoder.copy_texture_to_texture(
            resources.raw.as_image_copy(),
            target.render().texture().as_image_copy(),
            wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        target
    }
}
