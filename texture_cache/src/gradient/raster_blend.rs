//! Blend a retained gradient raster on a Vulkan software adapter. Texture
//! transfers supply the destination bytes before the dispatch and restore
//! them afterward, in the same command stream as the surrounding draws.
//! Both buffers belong to the tile and are reused across unchanged frames.

use crate::blend::counts;
use iced_wgpu::wgpu;
use wgpu::util::DeviceExt;

pub(super) struct Pipeline {
    pipeline: wgpu::ComputePipeline,
    tables: wgpu::Buffer,
}

pub(super) struct Tile {
    origin: [u32; 2],
    size: [u32; 2],
    pitch: u32,
    pub(super) source: wgpu::Buffer,
    destination: wgpu::Buffer,
    group: wgpu::BindGroup,
}

const SHADER: &str = include_str!("../shader/gradient_raster_blend.wgsl");

impl Pipeline {
    pub(super) fn supported(device: &wgpu::Device) -> bool {
        let limits = device.limits();
        limits.max_storage_buffers_per_shader_stage >= 3
            && limits.max_compute_invocations_per_workgroup >= 8
            && limits.max_compute_workgroup_size_x >= 8
            && limits.max_storage_buffer_binding_size >= (3 * 256 + 4096 + 65_536 * 2) * 4
    }

    pub(super) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gradient raster blend"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gradient raster blend"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[(
                    "BGRA",
                    f64::from(u32::from(format == wgpu::TextureFormat::Bgra8UnormSrgb)),
                )],
                ..wgpu::PipelineCompilationOptions::default()
            },
            cache: None,
        });
        let tables = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gradient blend tables"),
            contents: bytemuck::cast_slice(&crate::blend::Tables::new().raster_levels()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Self { pipeline, tables }
    }
    pub(super) fn tile(
        &self,
        device: &wgpu::Device,
        origin: [i32; 2],
        w: u32,
        h: u32,
    ) -> Option<Tile> {
        let pitch = w.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / 4);
        let buffer_size = u64::from(pitch) * u64::from(h) * 4;
        let limits = device.limits();
        if buffer_size > u64::from(limits.max_storage_buffer_binding_size)
            || buffer_size > limits.max_buffer_size
            || w.div_ceil(8).max(h) > limits.max_compute_workgroups_per_dimension
        {
            return None;
        }
        let create = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gradient blend pixels"),
                size: buffer_size,
                usage,
                mapped_at_creation: false,
            })
        };
        let source = create(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let destination = create(
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gradient blend size"),
            contents: bytemuck::cast_slice(&[w, h, pitch, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let entries =
            [&self.tables, &source, &destination, &uniform].map(|b| b.as_entire_binding());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gradient blend tile"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: entries[i].clone(),
            }),
        });
        Some(Tile {
            origin: origin.map(|v| v as u32),
            size: [w, h],
            pitch,
            source,
            destination,
            group,
        })
    }
}
impl Tile {
    pub(super) fn draw(
        &self,
        pipeline: &Pipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::Texture,
        clip: &iced_core::Rectangle<u32>,
        timing: Option<&crate::timing::Timer>,
    ) {
        let [x, y] = self.origin;
        let [w, h] = self.size;
        let (left, top) = (x.max(clip.x), y.max(clip.y));
        let (right, bottom) = (
            (x + w).min(clip.x + clip.width),
            (y + h).min(clip.y + clip.height),
        );
        if left >= right || top >= bottom {
            return;
        }
        let tex = wgpu::TexelCopyTextureInfo {
            texture: target,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: left,
                y: top,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        };
        let buf = wgpu::TexelCopyBufferInfo {
            buffer: &self.destination,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 4 * (u64::from(top - y) * u64::from(self.pitch) + u64::from(left - x)),
                bytes_per_row: Some(self.pitch * 4),
                rows_per_image: None,
            },
        };
        let extent = wgpu::Extent3d {
            width: right - left,
            height: bottom - top,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(tex, buf, extent);
        counts::add(&counts::EXACT_PASSES, 1);
        counts::add(&counts::COPIES, 1);
        counts::add(
            &counts::COPIED_BYTES,
            u64::from(extent.width) * u64::from(extent.height) * 4,
        );
        let timer = crate::timing::begin(timing, "gradient");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gradient blend"),
            timestamp_writes: timer.as_ref().map(crate::timing::PassTimer::compute_writes),
        });
        pass.set_pipeline(&pipeline.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h, 1);
        drop(pass);
        crate::timing::finish(timer, encoder);
        encoder.copy_buffer_to_texture(buf, tex, extent);
    }
}
