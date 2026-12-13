//! `hash.rs` on wgpu: a compute pass hashes a texture into a slot buffer
//! and compares the hash with the slot's previous one on the GPU, setting
//! the slot's changed flag, which `shader/reduce.wgsl` gates on. The slot is
//! then copied to a staging buffer and mapped asynchronously: the hash and
//! flag reach the CPU a frame or more later, for bookkeeping only, with no
//! wait.

use std::sync::{Arc, Mutex, PoisonError};

use iced_core::Size;

const SHADER: &str = include_str!("shader/hash.wgsl");

/// A slot's bytes: `previous[4]`, `current[4]`, `changed`, `known`, pad.
pub(crate) const SLOT_SIZE: u64 = 48;

/// What a slot said, once read back: its hash and whether it changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reading {
    pub(crate) slot: crate::texture_cache::TextureCacheId,
    pub(crate) hash: [u32; 4],
    pub(crate) changed: bool,
}

/// The pipelines and pooled readback/uniform buffers, built once per store.
pub(crate) struct HashPipeline {
    hash: wgpu::ComputePipeline,
    compare: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    staging_pool: Arc<Mutex<Vec<Arc<wgpu::Buffer>>>>,
    llvmpipe_gl: bool,
}

impl std::fmt::Debug for HashPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HashPipeline").finish_non_exhaustive()
    }
}

impl HashPipeline {
    pub(crate) fn new(device: &wgpu::Device, llvmpipe_gl: bool) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache hash shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache hash bind group layout"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache hash pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("iced_texture_cache hash pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache hash params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            hash: pipeline("hash"),
            compare: pipeline("compare"),
            layout,
            uniform,
            staging_pool: Arc::new(Mutex::new(Vec::new())),
            llvmpipe_gl,
        }
    }

    /// A new slot, all zero: nothing known, so the first hash is a change.
    pub(crate) fn slot(device: &wgpu::Device) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache hash slot"),
            size: SLOT_SIZE,
            // UNIFORM: the reduce pass reads the changed flag as a uniform,
            // so it needs no fragment storage buffer.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Returns a uniform buffer holding `[width, height, srgb, 0]`: a fresh
    /// buffer on Mesa llvmpipe OpenGL (where reusing `self.uniform` via
    /// `queue.write_buffer` across back-to-back submits can race with in-flight
    /// compute passes), otherwise `self.uniform` updated in place.
    fn write_params(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: Size<u32>,
        srgb: bool,
    ) -> Option<wgpu::Buffer> {
        let params = [size.width, size.height, u32::from(srgb), 0];
        if self.llvmpipe_gl {
            Some(wgpu::util::DeviceExt::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("iced_texture_cache hash params (llvmpipe)"),
                    contents: bytemuck::cast_slice(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            ))
        } else {
            queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&params));
            None
        }
    }

    /// Hashes `source` into `slot` and compares on the GPU; the reading is
    /// pushed to `readings` when the GPU has done it and a later poll
    /// delivers it. Nothing waits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        size: Size<u32>,
        srgb: bool,
        id: crate::texture_cache::TextureCacheId,
        slot: &wgpu::Buffer,
        readings: Arc<Mutex<Vec<Reading>>>,
    ) {
        // `gamma`: the texture is sRGB-typed, so its loads come decoded;
        // the shader encodes them again, to hash the stored bytes.
        let fresh_uniform = self.write_params(device, queue, size, srgb);
        let uniform = fresh_uniform.as_ref().unwrap_or(&self.uniform);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache hash bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: slot.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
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
                    label: Some("iced_texture_cache hash read-back"),
                    size: SLOT_SIZE,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }))
            });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("iced_texture_cache hash"),
        });
        encoder.clear_buffer(slot, 16, Some(16));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("iced_texture_cache hash pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_pipeline(&self.hash);
            pass.dispatch_workgroups(size.width.div_ceil(16), size.height.div_ceil(16), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("iced_texture_cache hash compare pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_pipeline(&self.compare);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(slot, 0, &staging, 0, SLOT_SIZE);
        let _ = queue.submit(Some(encoder.finish()));
        let mapped = Arc::clone(&staging);
        let pool = Arc::clone(&self.staging_pool);
        // The reading arrives in a later poll, on whichever thread polls:
        // a change is counted for the thread that asked for the hash.
        let counters = crate::diagnostics::gpu();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if result.is_err() {
                    return;
                }
                let reading = {
                    let bytes = mapped.slice(..).get_mapped_range();
                    let words: &[u32] = bytemuck::cast_slice(&bytes);
                    Reading {
                        slot: id,
                        hash: [words[0], words[1], words[2], words[3]],
                        changed: words[8] != 0,
                    }
                };
                mapped.unmap();
                {
                    let mut pooled = pool.lock().unwrap_or_else(PoisonError::into_inner);
                    if pooled.len() < 32 {
                        pooled.push(mapped);
                    }
                }
                if reading.changed {
                    crate::diagnostics::count(&counters.area_changes);
                }
                readings
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(reading);
            });
    }
}

#[cfg(all(test, feature = "tiny-skia"))]
mod tests {
    use super::*;

    /// The GPU hashes byte for byte as `hash::hash` does, and its changed
    /// flag says whether the hash differs from the slot's last one.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_gpu_hashes_byte_for_byte_as_the_cpu() {
        use iced_core::renderer::Headless;
        let renderer =
            iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
                iced_core::Font::DEFAULT,
                iced_core::Pixels(16.0),
                Some("wgpu"),
            ))
            .expect("a GPU adapter");
        let gpu = crate::renderer::gpu_for_tests(&renderer).expect("a wgpu renderer");
        // The shader's byte path, on a plain unorm texture (loads are the
        // stored bytes); caches, sRGB-typed, are `an_srgb_texture_hashes_its_stored_bytes`.
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let (device, queue) = (&gpu.device, &gpu.queue);
        let pipeline = HashPipeline::new(device, gpu.is_llvmpipe_gl);
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (width, height) in [(37_u32, 29_u32), (1024, 1024), (1, 1), (300, 17)] {
            let mut texels: Vec<u8> = (0..width * height * 4)
                .map(|_| (next() >> 24) as u8)
                .collect();
            let size = Size::new(width, height);
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let upload = |texels: &[u8]| {
                queue.write_texture(
                    texture.as_image_copy(),
                    texels,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 4),
                        rows_per_image: None,
                    },
                    texture.size(),
                );
            };
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let slot = HashPipeline::slot(device);
            let id = crate::TextureCache::new().id();
            let readings = Arc::new(Mutex::new(Vec::new()));
            let read = |texels: &[u8]| {
                upload(texels);
                pipeline.run(
                    device,
                    queue,
                    &view,
                    size,
                    false,
                    id,
                    &slot,
                    Arc::clone(&readings),
                );
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                readings.lock().unwrap().pop().expect("a reading")
            };
            let first = read(&texels);
            assert_eq!(first.hash, crate::hash::hash(&texels), "{width}×{height}");
            assert!(first.changed, "nothing was known: a change");
            assert!(!read(&texels).changed, "the same bytes again");
            let at = (next() as usize % (texels.len() / 4)) * 4 + 1;
            texels[at] ^= 0x10;
            let changed = read(&texels);
            assert_eq!(changed.hash, crate::hash::hash(&texels));
            assert!(changed.changed, "one byte changed");
        }
    }

    /// On an sRGB-typed texture — what a gamma-corrected build records
    /// into — the GPU hashes the stored (encoded) bytes, as the CPU does:
    /// opaque black and [6, 6, 6, 255], one level apart in storage, which a
    /// decode to linear light and a rounding back to eight bits make equal,
    /// hash apart and read as a change.
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)]
    fn an_srgb_texture_hashes_its_stored_bytes() {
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
        let pipeline = HashPipeline::new(device, gpu.is_llvmpipe_gl);
        let size = Size::new(4_u32, 4_u32);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let slot = HashPipeline::slot(device);
        let id = crate::TextureCache::new().id();
        let readings = Arc::new(Mutex::new(Vec::new()));
        let read = |texel: [u8; 4]| {
            let bytes: Vec<u8> = (0..size.width * size.height).flat_map(|_| texel).collect();
            queue.write_texture(
                texture.as_image_copy(),
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 4),
                    rows_per_image: None,
                },
                texture.size(),
            );
            pipeline.run(
                device,
                queue,
                &view,
                size,
                true,
                id,
                &slot,
                Arc::clone(&readings),
            );
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let reading = readings.lock().unwrap().pop().expect("a reading");
            (reading, crate::hash::hash(&bytes))
        };
        // Every level round-trips: a 16 × 16 texture of all 256, as stored.
        {
            let size = Size::new(16_u32, 16_u32);
            let all = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 16,
                    height: 16,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let bytes: Vec<u8> = (0..=255_u8)
                .flat_map(|v| [v, 255 - v, v / 2, 255])
                .collect();
            queue.write_texture(
                all.as_image_copy(),
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(16 * 4),
                    rows_per_image: None,
                },
                all.size(),
            );
            let view = all.create_view(&wgpu::TextureViewDescriptor::default());
            let slot = HashPipeline::slot(device);
            pipeline.run(
                device,
                queue,
                &view,
                size,
                true,
                id,
                &slot,
                Arc::clone(&readings),
            );
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            let reading = readings.lock().unwrap().pop().expect("a reading");
            assert_eq!(
                reading.hash,
                crate::hash::hash(&bytes),
                "all 256 levels, as stored"
            );
        }
        let (black, black_cpu) = read([0, 0, 0, 255]);
        let (dark, dark_cpu) = read([6, 6, 6, 255]);
        assert_eq!(black.hash, black_cpu, "black: the stored bytes");
        assert_eq!(dark.hash, dark_cpu, "[6, 6, 6]: the stored bytes");
        assert!(dark.changed, "one level darker in storage is a change");
    }
}
