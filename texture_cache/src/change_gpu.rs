//! D12 on wgpu: an exact change reduction of two textures. A compute pass
//! compares them texel for texel and reduces to one flag ("any value
//! changed"), which is copied to a staging buffer and mapped
//! asynchronously: the answer reaches the CPU a frame or more later, tagged,
//! and nothing waits for it. No hash: no collision can call two different
//! pictures the same, and no image is transferred.

use std::sync::{Arc, Mutex, PoisonError};

use iced_core::Size;

const SHADER: &str = include_str!("shader/change.wgsl");

/// The pipeline and pooled flag/readback buffers, built once per store.
pub(crate) struct ChangePipeline {
    compare: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    flag: wgpu::Buffer,
    staging_pool: Arc<Mutex<Vec<Arc<wgpu::Buffer>>>>,
}

impl std::fmt::Debug for ChangePipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChangePipeline").finish_non_exhaustive()
    }
}

impl ChangePipeline {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache change shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache change bind group layout"),
            entries: &[
                texture(0),
                texture(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache change pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let compare = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("iced_texture_cache change pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("compare"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let flag = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache change flag"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            compare,
            layout,
            flag,
            staging_pool: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Compares `a` and `b` (both `size` texels, one format) on the GPU; the
    /// answer is pushed to `changes` under `tag` when the GPU has done it
    /// and a later poll delivers it. Nothing waits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        a: &wgpu::TextureView,
        b: &wgpu::TextureView,
        size: Size<u32>,
        tag: u64,
        changes: Arc<Mutex<Vec<(u64, bool)>>>,
    ) {
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache change bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(a),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(b),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.flag.as_entire_binding(),
                },
            ],
        });
        let staging = self
            .staging_pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_else(|| {
                Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iced_texture_cache change read-back"),
                    size: 4,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }))
            });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("iced_texture_cache change"),
        });
        encoder.clear_buffer(&self.flag, 0, Some(4));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("iced_texture_cache change pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_pipeline(&self.compare);
            pass.dispatch_workgroups(size.width.div_ceil(16), size.height.div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&self.flag, 0, &staging, 0, 4);
        let _ = queue.submit(Some(encoder.finish()));
        let mapped = Arc::clone(&staging);
        let pool = Arc::clone(&self.staging_pool);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if result.is_err() {
                    return;
                }
                let changed = {
                    let bytes = mapped.slice(..).get_mapped_range();
                    let words: &[u32] = bytemuck::cast_slice(&bytes);
                    words[0] != 0
                };
                mapped.unmap();
                {
                    let mut pooled = pool.lock().unwrap_or_else(PoisonError::into_inner);
                    if pooled.len() < 32 {
                        pooled.push(mapped);
                    }
                }
                changes
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push((tag, changed));
            });
    }
}

#[cfg(all(test, feature = "tiny-skia"))]
mod tests {
    use super::*;

    /// The reduction finds a single changed value anywhere — one bit of one
    /// channel, alpha included, at any texel — and none in equal textures.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn one_changed_value_anywhere_is_a_change() {
        use iced_core::renderer::Headless;
        let renderer =
            iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
                iced_core::Font::DEFAULT,
                iced_core::Pixels(16.0),
                Some("wgpu"),
            ))
            .expect("a GPU adapter");
        let gpu = crate::renderer::gpu_for_tests(&renderer).expect("a wgpu renderer");
        let (device, queue) = (&gpu.device, &gpu.queue);
        let pipeline = ChangePipeline::new(device);
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (width, height) in [(37_u32, 29_u32), (1, 1), (300, 17), (1024, 1024)] {
            let size = Size::new(width, height);
            let make = || {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: crate::CACHE_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                })
            };
            let (a, b) = (make(), make());
            let upload = |texture: &wgpu::Texture, bytes: &[u8]| {
                queue.write_texture(
                    texture.as_image_copy(),
                    bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 4),
                        rows_per_image: None,
                    },
                    texture.size(),
                );
            };
            let texels: Vec<u8> = (0..width * height * 4)
                .map(|_| (next() >> 24) as u8)
                .collect();
            let (va, vb) = (
                a.create_view(&wgpu::TextureViewDescriptor::default()),
                b.create_view(&wgpu::TextureViewDescriptor::default()),
            );
            let changes = Arc::new(Mutex::new(Vec::new()));
            let mut tag = 0;
            let mut compare = |bytes: &[u8]| {
                upload(&a, &texels);
                upload(&b, bytes);
                tag += 1;
                pipeline.run(device, queue, &va, &vb, size, tag, Arc::clone(&changes));
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                let (got, changed) = changes.lock().unwrap().pop().expect("an answer");
                assert_eq!(got, tag, "answered under its tag");
                changed
            };
            assert!(!compare(&texels), "{width}×{height}: equal textures");
            for channel in 0..4 {
                let mut other = texels.clone();
                let at = (next() as usize % (texels.len() / 4)) * 4 + channel;
                other[at] ^= 1;
                assert!(
                    compare(&other),
                    "{width}×{height}: one bit of channel {channel}"
                );
            }
            let mut last = texels.clone();
            let end = last.len() - 1;
            last[end] ^= 0x80;
            assert!(compare(&last), "{width}×{height}: the last texel's alpha");
        }
    }
}
