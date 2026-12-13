//! `reduce.rs` on wgpu: halving passes of `shader/reduce.wgsl`, submitted
//! in their own command encoder, like the blur chain. A hardware box
//! filter: on an sRGB cache the loads decode and the store encodes, so the
//! pass needs no tables and no storage buffers (it runs on GL too).

use std::sync::{Mutex, PoisonError};

use iced_core::Size;

use crate::stored_view::{ScratchPool, StoredView};

const SHADER: &str = include_str!("shader/reduce.wgsl");

/// The WGSL `Params`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    origin: [i32; 2],
    source: [u32; 2],
    gated: u32,
    encoded: u32,
    pad: [u32; 2],
}

const PARAMS_SIZE: u64 = std::mem::size_of::<Params>() as u64;

/// Pooled dynamic uniform buffer so multi-level halving passes reuse one
/// allocation instead of creating a uniform buffer per level.
struct UniformPool {
    buffer: wgpu::Buffer,
    stride: u32,
    capacity: u32,
}

impl UniformPool {
    fn new(device: &wgpu::Device, capacity: u32) -> Self {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(1);
        let stride = (PARAMS_SIZE as u32).div_ceil(align) * align;
        let buffer = Self::allocate(device, stride, capacity);
        Self {
            buffer,
            stride,
            capacity,
        }
    }

    fn allocate(device: &wgpu::Device, stride: u32, capacity: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache reduce params pool"),
            size: u64::from(stride) * u64::from(capacity.max(1)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn ensure(&mut self, device: &wgpu::Device, steps: u32) {
        if steps > self.capacity {
            self.capacity = steps.next_power_of_two().max(16);
            self.buffer = Self::allocate(device, self.stride, self.capacity);
        }
    }
}

/// The pipeline and its layout, built once per device and format.
pub(crate) struct ReducePipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    /// Bound when a pass is not gated.
    ungated: wgpu::Buffer,
    /// Reusable dynamic uniform buffer for batched mip-level halving.
    uniforms: Mutex<UniformPool>,
    llvmpipe_gl: bool,
}

impl std::fmt::Debug for ReducePipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReducePipeline").finish_non_exhaustive()
    }
}

impl ReducePipeline {
    /// Builds the pipeline for textures of `format`.
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        llvmpipe_gl: bool,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache reduce shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform = |binding, dynamic, size| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache reduce bind group layout"),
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
                uniform(1, true, PARAMS_SIZE),
                uniform(2, false, crate::hash_gpu::SLOT_SIZE),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache reduce pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iced_texture_cache reduce pipeline"),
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
            pipeline,
            layout,
            format,
            ungated: crate::hash_gpu::HashPipeline::slot(device),
            uniforms: Mutex::new(UniformPool::new(device, 16)),
            llvmpipe_gl,
        }
    }

    fn descriptor(&self, size: Size<u32>) -> wgpu::TextureDescriptor<'static> {
        wgpu::TextureDescriptor {
            label: Some("iced_texture_cache reduce target"),
            size: wgpu::Extent3d {
                width: size.width.max(1),
                height: size.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }
    }

    /// Halves `source` `levels` times into `target` (a new texture when
    /// `None`) at `offset`. Intermediate levels come from `scratch`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_stored(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scratch: &ScratchPool,
        source: &StoredView,
        source_size: Size<u32>,
        levels: u32,
        target: Option<StoredView>,
        target_size: Size<u32>,
        offset: (i32, i32),
        gate: Option<&wgpu::Buffer>,
    ) -> StoredView {
        self.run_stored_clipped(
            device,
            queue,
            scratch,
            source,
            source_size,
            levels,
            target,
            target_size,
            offset,
            gate,
            None,
        )
    }

    /// [`run_stored`](Self::run_stored), writing only inside `clip_rect`
    /// (`[x, y, width, height]` of the target) when given.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "texture sizes are at most the device's limit"
    )]
    pub(crate) fn run_stored_clipped(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scratch: &ScratchPool,
        source: &StoredView,
        source_size: Size<u32>,
        levels: u32,
        target: Option<StoredView>,
        target_size: Size<u32>,
        offset: (i32, i32),
        gate: Option<&wgpu::Buffer>,
        clip_rect: Option<[u32; 4]>,
    ) -> StoredView {
        let fresh = target.is_none();
        let target =
            target.unwrap_or_else(|| StoredView::create(device, &self.descriptor(target_size)));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("iced_texture_cache reduce"),
        });
        // The part of `target` an output of `size` at `offset` covers,
        // intersected with `clip_rect`.
        let clip = |size: Size<u32>| {
            let mut x0 = offset.0.max(0);
            let mut y0 = offset.1.max(0);
            let mut x1 = (offset.0 + size.width as i32).min(target_size.width as i32);
            let mut y1 = (offset.1 + size.height as i32).min(target_size.height as i32);
            if let Some([cx, cy, cw, ch]) = clip_rect {
                x0 = x0.max(cx as i32);
                y0 = y0.max(cy as i32);
                x1 = x1.min(cx.saturating_add(cw) as i32);
                y1 = y1.min(cy.saturating_add(ch) as i32);
            }
            (x1 > x0 && y1 > y0).then(|| (x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32))
        };
        if levels == 0 {
            // A copy, texel for texel.
            if let Some((x, y, width, height)) = clip(source_size) {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: source.render().texture(),
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: (x as i32 - offset.0) as u32,
                            y: (y as i32 - offset.1) as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: target.render().texture(),
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
            }
            queue.submit(Some(encoder.finish()));
            return target;
        }
        let mut pool = self.uniforms.lock().unwrap_or_else(PoisonError::into_inner);
        pool.ensure(device, levels);
        let stride = pool.stride;
        let mut uniform_bytes = vec![0u8; stride as usize * levels as usize];
        let mut steps = Vec::with_capacity(levels as usize);
        // Intermediates stay alive until the submit below.
        let mut intermediates = Vec::new();
        let mut current = source.render().clone();
        let mut size = source_size;
        for step in 0..levels {
            let next = Size::new(
                size.width.div_ceil(2).max(1),
                size.height.div_ceil(2).max(1),
            );
            let last = step + 1 >= levels;
            let (view, origin, region, clear) = if last {
                // Clipped to the target; nothing to write if it misses it.
                let Some(region) = clip(next) else {
                    break;
                };
                (target.render().clone(), offset, region, fresh)
            } else {
                let intermediate = scratch.take(device, &self.descriptor(next));
                let view = intermediate.render().clone();
                intermediates.push(intermediate);
                (view, (0, 0), (0, 0, next.width, next.height), true)
            };
            let params = Params {
                origin: [origin.0, origin.1],
                source: [size.width, size.height],
                gated: u32::from(gate.is_some()),
                encoded: u32::from(!self.format.is_srgb()),
                pad: [0; 2],
            };
            let start = step as usize * stride as usize;
            uniform_bytes[start..start + PARAMS_SIZE as usize]
                .copy_from_slice(bytemuck::bytes_of(&params));
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iced_texture_cache reduce bind group"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&current),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &pool.buffer,
                            offset: 0,
                            size: wgpu::BufferSize::new(PARAMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: gate.unwrap_or(&self.ungated).as_entire_binding(),
                    },
                ],
            });
            steps.push((view.clone(), bind_group, region, clear, step * stride));
            current = view;
            size = next;
        }
        if !steps.is_empty() {
            let written = steps.len() * stride as usize;
            if self.llvmpipe_gl {
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
            }
            queue.write_buffer(&pool.buffer, 0, &uniform_bytes[..written]);
            for (view, bind_group, region, clear, dynamic_offset) in &steps {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("iced_texture_cache reduce pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: if *clear {
                                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                            } else {
                                wgpu::LoadOp::Load
                            },
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, bind_group, &[*dynamic_offset]);
                pass.set_viewport(
                    region.0 as f32,
                    region.1 as f32,
                    region.2 as f32,
                    region.3 as f32,
                    0.0,
                    1.0,
                );
                pass.set_scissor_rect(region.0, region.1, region.2, region.3);
                pass.draw(0..3, 0..1);
            }
        }
        queue.submit(Some(encoder.finish()));
        drop(pool);
        drop(intermediates);
        target
    }
}

#[cfg(all(test, feature = "tiny-skia"))]
mod tests {
    use super::*;

    fn xorshift(mut seed: u64) -> impl FnMut() -> u64 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        }
    }

    fn upload(
        gpu: &crate::record::GpuContext,
        format: wgpu::TextureFormat,
        texels: &[u8],
        size: Size<u32>,
    ) -> StoredView {
        let source = StoredView::create(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        );
        gpu.queue.write_texture(
            source.render().texture().as_image_copy(),
            texels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width * 4),
                rows_per_image: None,
            },
            source.render().texture().size(),
        );
        source
    }

    fn headless() -> crate::Renderer {
        use iced_core::renderer::Headless;
        iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
            iced_core::Font::DEFAULT,
            iced_core::Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("a GPU adapter")
    }

    /// All levels in one run, into a larger target at an offset, store
    /// exactly what the stages stored one by one (the same passes: exact),
    /// and nothing around them.
    fn check_one_run(
        gpu: &crate::record::GpuContext,
        pipeline: &ReducePipeline,
        source: &StoredView,
        size: Size<u32>,
        levels: u32,
        stages: &[u8],
        reduced: Size<u32>,
    ) {
        let target_size = Size::new(reduced.width + 3, reduced.height + 2);
        let target = pipeline.run_stored(
            &gpu.device,
            &gpu.queue,
            &gpu.scratch,
            source,
            size,
            levels,
            None,
            target_size,
            (2, 1),
            None,
        );
        let read = crate::renderer::read_back_for_tests(gpu, target.render(), target_size);
        for y in 0..target_size.height {
            for x in 0..target_size.width {
                let at = ((y * target_size.width + x) * 4) as usize;
                let inside = x >= 2 && y >= 1 && x - 2 < reduced.width && y - 1 < reduced.height;
                let want: &[u8] = if inside {
                    let i = (((y - 1) * reduced.width + (x - 2)) * 4) as usize;
                    &stages[i..i + 4]
                } else {
                    &[0, 0, 0, 0]
                };
                assert_eq!(&read[at..at + 4], want, "{size:?} x{levels} at ({x}, {y})");
            }
        }
    }

    /// A UNORM cache (iced's `web-colors`, encoded colour premultiplied
    /// after encoding, as on the software backend) halves as
    /// `reduce::halve` does. Tolerance: <= 2 levels per channel, per level
    /// (the GPU-against-reference tolerance; the shader's transfer is `f32`
    /// arithmetic where the CPU uses 16-bit tables and a nearest-byte
    /// search).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_unorm_cache_halves_as_the_cpu_does() {
        let renderer = headless();
        let gpu = crate::renderer::gpu_for_tests(&renderer).expect("a wgpu renderer");
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let pipeline = ReducePipeline::new(&gpu.device, format, gpu.is_llvmpipe_gl);
        let mut next = xorshift(0x2545_f491_4f6c_dd1d);
        let mut worst = 0;
        for (width, height, levels) in [(37, 29, 1), (64, 64, 3), (101, 7, 2), (1, 1, 1)] {
            let mut texels = vec![0_u8; width * height * 4];
            for texel in texels.chunks_mut(4) {
                let r = next();
                let alpha = match r % 5 {
                    0 => 0,
                    1 => 255,
                    _ => (r >> 8) as u8,
                };
                for channel in &mut texel[..3] {
                    let value = (next() >> 16) as u8;
                    *channel = ((u32::from(value) * u32::from(alpha) + 127) / 255) as u8;
                }
                texel[3] = alpha;
            }
            let size = Size::new(width as u32, height as u32);
            let source = upload(gpu, format, &texels, size);
            let (mut current, mut bytes, mut reduced) = (source.clone(), texels.clone(), size);
            for level in 0..levels {
                let next_size = Size::new(
                    reduced.width.div_ceil(2).max(1),
                    reduced.height.div_ceil(2).max(1),
                );
                let target = pipeline.run_stored(
                    &gpu.device,
                    &gpu.queue,
                    &gpu.scratch,
                    &current,
                    reduced,
                    1,
                    None,
                    next_size,
                    (0, 0),
                    None,
                );
                let read = crate::renderer::read_back_for_tests(gpu, target.render(), next_size);
                let (expected, _) = crate::reduce::halve(&bytes, reduced, 1);
                for (i, (got, want)) in read.iter().zip(&expected).enumerate() {
                    let difference = got.abs_diff(*want);
                    worst = worst.max(difference);
                    assert!(
                        difference <= 2,
                        "{width}x{height} level {level}, byte {i}: {got} against {want}"
                    );
                }
                current = target;
                bytes = read;
                reduced = next_size;
            }
            check_one_run(gpu, &pipeline, &source, size, levels, &bytes, reduced);
        }
        println!("largest difference from the CPU: {worst}");
    }

    /// An sRGB cache (`CACHE_FORMAT`, `encode(c·a)` with linear alpha)
    /// halves to the linear mean of the four texels. Tolerance: alpha <= 1
    /// level (a mean ending in one half may round either way), colour <= 2
    /// levels against the `f64` reference (the GPU-against-reference
    /// tolerance: the hardware's sRGB decode
    /// and encode are not required to be exact).
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn an_srgb_cache_halves_to_the_linear_mean() {
        let renderer = headless();
        let gpu = crate::renderer::gpu_for_tests(&renderer).expect("a wgpu renderer");
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let pipeline = ReducePipeline::new(&gpu.device, format, gpu.is_llvmpipe_gl);
        let decode = |e: f64| {
            if e <= 0.040_45 {
                e / 12.92
            } else {
                ((e + 0.055) / 1.055).powf(2.4)
            }
        };
        let encode = |l: f64| {
            if l <= 0.003_130_8 {
                l * 12.92
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            }
        };
        let mut next = xorshift(0x9e37_79b9_7f4a_7c15);
        let mut worst = [0_u8; 2];
        for (width, height, levels) in [(255, 255, 1), (64, 64, 3), (101, 7, 2), (1, 1, 1)] {
            let mut texels = vec![0_u8; width * height * 4];
            for texel in texels.chunks_mut(4) {
                let r = next();
                let alpha = match r % 6 {
                    0 => 0,
                    1 => 255,
                    _ => (r >> 8) as u8,
                };
                // A valid premultiplied texel: linear colour at most alpha.
                for channel in &mut texel[..3] {
                    let linear = (next() % 1001) as f64 / 1000.0 * f64::from(alpha) / 255.0;
                    *channel = (encode(linear) * 255.0).round() as u8;
                }
                texel[3] = alpha;
            }
            let size = Size::new(width as u32, height as u32);
            let source = upload(gpu, format, &texels, size);
            let (mut current, mut bytes, mut reduced) = (source.clone(), texels.clone(), size);
            for level in 0..levels {
                let next_size = Size::new(
                    reduced.width.div_ceil(2).max(1),
                    reduced.height.div_ceil(2).max(1),
                );
                let target = pipeline.run_stored(
                    &gpu.device,
                    &gpu.queue,
                    &gpu.scratch,
                    &current,
                    reduced,
                    1,
                    None,
                    next_size,
                    (0, 0),
                    None,
                );
                let read = crate::renderer::read_back_for_tests(gpu, target.render(), next_size);
                let at = |x: u32, y: u32, c: usize| -> f64 {
                    if x >= reduced.width || y >= reduced.height {
                        return 0.0;
                    }
                    let value =
                        f64::from(bytes[((y * reduced.width + x) * 4) as usize + c]) / 255.0;
                    if c == 3 { value } else { decode(value) }
                };
                for y in 0..next_size.height {
                    for x in 0..next_size.width {
                        for c in 0..4 {
                            let mean = (at(2 * x, 2 * y, c)
                                + at(2 * x + 1, 2 * y, c)
                                + at(2 * x, 2 * y + 1, c)
                                + at(2 * x + 1, 2 * y + 1, c))
                                / 4.0;
                            let want = if c == 3 { mean } else { encode(mean) } * 255.0;
                            let got = read[((y * next_size.width + x) * 4) as usize + c];
                            let difference = (f64::from(got) - want).abs().round() as u8;
                            let (slot, bound) = if c == 3 { (0, 1) } else { (1, 2) };
                            worst[slot] = worst[slot].max(difference);
                            assert!(
                                difference <= bound,
                                "{width}x{height} level {level} ({x}, {y}) channel {c}: {got} against {want:.3}"
                            );
                        }
                    }
                }
                current = target;
                bytes = read;
                reduced = next_size;
            }
            check_one_run(gpu, &pipeline, &source, size, levels, &bytes, reduced);
        }
        println!(
            "largest differences: alpha {}, colour {}",
            worst[0], worst[1]
        );
    }
}
