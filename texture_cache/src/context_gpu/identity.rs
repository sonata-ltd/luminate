//! Exact Over for one native identity texel per fully covered pixel.
//! Both transfers and the dispatch share the surrounding command stream.
use crate::blend::counts;
use iced_core::Rectangle;
use iced_wgpu::wgpu::{self, util::DeviceExt as _};

pub(super) struct Pipeline {
    compute: wgpu::ComputePipeline,
    levels: wgpu::Buffer,
    scratch: Option<wgpu::Buffer>,
}

pub(super) struct Draw {
    pub(super) shown: Rectangle<u32>,
    pitch: u32,
    scratch: wgpu::Buffer,
    group: wgpu::BindGroup,
}

pub(super) fn transferable(target: &wgpu::Texture) -> bool {
    crate::blend::exact_format(target.format()).is_some()
        && target.sample_count() == 1
        && target
            .usage()
            .contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST)
}

pub(super) fn pitch(device: &wgpu::Device, shown: Rectangle<u32>, budget: u64) -> Option<u32> {
    let pitch = shown
        .width
        .next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / 4);
    let bytes = u64::from(pitch) * 4 * u64::from(shown.height);
    let limits = device.limits();
    (limits.max_storage_buffers_per_shader_stage >= 2
        && limits.max_compute_workgroup_size_x >= 8
        && limits.max_compute_invocations_per_workgroup >= 8
        && limits.max_storage_buffer_binding_size >= (4096 + 3 * 256) * 4
        && bytes <= u64::from(limits.max_storage_buffer_binding_size)
        && bytes <= limits.max_buffer_size
        && bytes <= budget.saturating_mul(16)
        && shown.width.div_ceil(8).max(shown.height) <= limits.max_compute_workgroups_per_dimension)
        .then_some(pitch)
}

impl Pipeline {
    pub(super) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("whole identity context"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shader/context_identity.wgsl").into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("whole identity context"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[(
                    "BGRA",
                    f64::from(u32::from(format == wgpu::TextureFormat::Bgra8UnormSrgb)),
                )],
                ..Default::default()
            },
            cache: None,
        });
        let levels = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whole identity colour levels"),
            contents: bytemuck::cast_slice(&crate::blend::Tables::new().identity_levels()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Self {
            compute: pipeline,
            levels,
            scratch: None,
        }
    }

    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        source: &wgpu::TextureView,
        origin: [i32; 2],
        shown: Rectangle<u32>,
        pitch: u32,
    ) -> Draw {
        let bytes = u64::from(pitch) * 4 * u64::from(shown.height);
        if self.scratch.as_ref().is_none_or(|b| b.size() < bytes) {
            self.scratch = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("whole identity destination bytes"),
                size: bytes,
                mapped_at_creation: false,
                usage: wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::STORAGE,
            }));
        }
        let scratch = self.scratch.as_ref().expect("sized scratch");
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whole identity region"),
            contents: bytemuck::cast_slice(&[
                origin[0] as u32,
                origin[1] as u32,
                shown.width,
                shown.height,
                pitch,
                0,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bindings = [
            wgpu::BindingResource::TextureView(source),
            uniform.as_entire_binding(),
            self.levels.as_entire_binding(),
            scratch.as_entire_binding(),
        ];
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("whole identity region"),
            layout: &self.compute.get_bind_group_layout(0),
            entries: &std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: bindings[i].clone(),
            }),
        });
        Draw {
            shown,
            pitch,
            scratch: scratch.clone(),
            group,
        }
    }

    pub(super) fn render(
        &self,
        draw: &Draw,
        target: &wgpu::TextureView,
        clip: Rectangle<u32>,
        encoder: &mut wgpu::CommandEncoder,
        timer: Option<&crate::timing::Timer>,
    ) {
        let tex = wgpu::TexelCopyTextureInfo {
            texture: target.texture(),
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: clip.x,
                y: clip.y,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        };
        let buf = wgpu::TexelCopyBufferInfo {
            buffer: &draw.scratch,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 4
                    * (u64::from(clip.y - draw.shown.y) * u64::from(draw.pitch)
                        + u64::from(clip.x - draw.shown.x)),
                bytes_per_row: Some(draw.pitch * 4),
                rows_per_image: None,
            },
        };
        let size = wgpu::Extent3d {
            width: clip.width,
            height: clip.height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(tex, buf, size);
        counts::add(&counts::EXACT_PASSES, 1);
        counts::add(&counts::COPIES, 1);
        counts::add(
            &counts::COPIED_BYTES,
            u64::from(clip.width) * u64::from(clip.height) * 4,
        );
        let stamp = crate::timing::begin(timer, "context identity");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("whole identity context"),
            timestamp_writes: stamp.as_ref().map(crate::timing::PassTimer::compute_writes),
        });
        pass.set_pipeline(&self.compute);
        pass.set_bind_group(0, &draw.group, &[]);
        pass.dispatch_workgroups(draw.shown.width.div_ceil(8), draw.shown.height, 1);
        drop(pass);
        crate::timing::finish(stamp, encoder);
        encoder.copy_buffer_to_texture(buf, tex, size);
    }
}
