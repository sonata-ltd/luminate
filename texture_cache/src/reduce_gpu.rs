//! `reduce.rs` on wgpu: halving passes of `shader/reduce.wgsl`, submitted
//! in their own command encoder, like the blur chain.

use std::sync::{Arc, Mutex, PoisonError};

use iced_core::Size;
use wgpu::util::DeviceExt as _;

/// Per-level halving, resolving the four samples in their original storage format.
const SHADER: &str = include_str!("shader/reduce.wgsl");

/// The WGSL `Params`.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    origin: [i32; 2],
    source: [u32; 2],
    gated: u32,
    pad: [u32; 3],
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

/// The pipeline, its layout and the linear table, built once per store.
pub(crate) struct ReducePipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    table: wgpu::Buffer,
    format: wgpu::TextureFormat,
    /// Bound when a pass is not gated.
    ungated: wgpu::Buffer,
    /// Reusable dynamic uniform buffer for batched mip-level halving.
    uniforms: Mutex<UniformPool>,
}

impl std::fmt::Debug for ReducePipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReducePipeline").finish_non_exhaustive()
    }
}

impl ReducePipeline {
    /// Builds the pipeline for textures of `format`.
    #[allow(clippy::too_many_lines)] // one descriptor after another
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache reduce shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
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
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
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
                entry_point: Some(if format.is_srgb() {
                    "fs_native"
                } else {
                    "fs_main"
                }),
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
        let values = if format.is_srgb() {
            crate::blend::Tables::new().identity_levels()
        } else {
            crate::reduce::linear().to_vec()
        };
        let table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iced_texture_cache reduction colour levels"),
            contents: bytemuck::cast_slice(&values),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ungated = crate::hash_gpu::HashPipeline::slot(device);
        let uniforms = Mutex::new(UniformPool::new(device, 16));
        Self {
            pipeline,
            layout,
            table,
            format,
            ungated,
            uniforms,
        }
    }

    fn stored_texture(
        &self,
        device: &wgpu::Device,
        size: Size<u32>,
    ) -> crate::stored_view::StoredView {
        crate::stored_view::StoredView::create(
            device,
            &wgpu::TextureDescriptor {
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
            },
        )
    }

    #[cfg(all(test, feature = "tiny-skia"))]
    fn texture(&self, device: &wgpu::Device, size: Size<u32>) -> Arc<wgpu::TextureView> {
        self.stored_texture(device, size).render().clone()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_stored(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &crate::stored_view::StoredView,
        source_size: Size<u32>,
        levels: u32,
        target: Option<crate::stored_view::StoredView>,
        target_size: Size<u32>,
        offset: (i32, i32),
        gate: Option<&wgpu::Buffer>,
    ) -> crate::stored_view::StoredView {
        self.run_stored_clipped(
            device,
            queue,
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_stored_clipped(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &crate::stored_view::StoredView,
        source_size: Size<u32>,
        levels: u32,
        target: Option<crate::stored_view::StoredView>,
        target_size: Size<u32>,
        offset: (i32, i32),
        gate: Option<&wgpu::Buffer>,
        clip_rect: Option<[u32; 4]>,
    ) -> crate::stored_view::StoredView {
        let fresh = target.is_none();
        let target = target.unwrap_or_else(|| self.stored_texture(device, target_size));
        let (read, encoded) = source.read().into_parts();
        debug_assert_eq!(encoded, self.format.is_srgb());
        self.run_into(
            device,
            queue,
            &read,
            source_size,
            levels,
            target.render().clone(),
            fresh,
            target_size,
            offset,
            gate,
            clip_rect,
        );
        target
    }

    /// Test-only view wrapper for the legacy reduction contract. Production
    /// callers use `run_stored`, which retains the encoded `StoredView` owner.
    #[cfg(all(test, feature = "tiny-skia"))]
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_possible_wrap // texture sizes are at most the device's limit
    )]
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &Arc<wgpu::TextureView>,
        source_size: Size<u32>,
        levels: u32,
        target: Option<Arc<wgpu::TextureView>>,
        target_size: Size<u32>,
        offset: (i32, i32),
        gate: Option<&wgpu::Buffer>,
    ) -> Arc<wgpu::TextureView> {
        let fresh = target.is_none();
        let target = target.unwrap_or_else(|| self.texture(device, target_size));
        self.run_into(
            device,
            queue,
            source,
            source_size,
            levels,
            target,
            fresh,
            target_size,
            offset,
            gate,
            None,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_possible_wrap
    )]
    fn run_into(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &Arc<wgpu::TextureView>,
        source_size: Size<u32>,
        levels: u32,
        target: Arc<wgpu::TextureView>,
        fresh: bool,
        target_size: Size<u32>,
        offset: (i32, i32),
        gate: Option<&wgpu::Buffer>,
        clip_rect: Option<[u32; 4]>,
    ) -> Arc<wgpu::TextureView> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("iced_texture_cache reduce"),
        });
        // The part of `target` an output of `size` at `offset` covers,
        // intersected with optional `clip_rect` (`[x, y, width, height]`).
        let clip = |size: Size<u32>| {
            let mut x0 = offset.0.max(0);
            let mut y0 = offset.1.max(0);
            let mut x1 = (offset.0 + size.width as i32).min(target_size.width as i32);
            let mut y1 = (offset.1 + size.height as i32).min(target_size.height as i32);
            if let Some([cx, cy, cw, ch]) = clip_rect {
                x0 = x0.max(cx as i32);
                y0 = y0.max(cy as i32);
                x1 = x1.min((cx.saturating_add(cw)) as i32);
                y1 = y1.min((cy.saturating_add(ch)) as i32);
            }
            (x1 > x0 && y1 > y0).then(|| (x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32))
        };
        if levels == 0 {
            // A copy, texel for texel.
            if let Some((x, y, width, height)) = clip(source_size) {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: source.texture(),
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: (x as i32 - offset.0) as u32,
                            y: (y as i32 - offset.1) as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: target.texture(),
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
        let mut current = source.clone();
        let mut size = source_size;
        for step in 0..levels {
            let next = Size::new(
                size.width.div_ceil(2).max(1),
                size.height.div_ceil(2).max(1),
            );
            let last = step + 1 >= levels;
            let (view, read, origin, region, clear) = if last {
                // Clipped to the target; nothing to write if it misses it.
                let Some(region) = clip(next) else {
                    break;
                };
                (target.clone(), None, offset, region, fresh)
            } else {
                let intermediate = self.stored_texture(device, next);
                (
                    intermediate.render().clone(),
                    Some(intermediate.read().into_parts().0),
                    (0, 0),
                    (0, 0, next.width, next.height),
                    true,
                )
            };
            let params = Params {
                origin: [origin.0, origin.1],
                source: [size.width, size.height],
                gated: u32::from(gate.is_some()),
                pad: [0; 3],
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
                        resource: self.table.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &pool.buffer,
                            offset: 0,
                            size: wgpu::BufferSize::new(PARAMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: gate.unwrap_or(&self.ungated).as_entire_binding(),
                    },
                ],
            });
            steps.push((view, bind_group, region, clear, step * stride));
            if let Some(read) = read {
                current = read;
            }
            size = next;
        }
        if !steps.is_empty() {
            let written = steps.len() * stride as usize;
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
            queue.submit(Some(encoder.finish()));
        }
        drop(pool);
        target
    }
}

#[cfg(all(test, feature = "tiny-skia"))]
mod tests {
    use super::*;

    /// The GPU halving gives the bytes `reduce::halve` gives, on any input:
    /// random premultiplied texels (transparent and translucent ones
    /// included), odd sizes, several levels, written at an offset.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn the_gpu_halves_byte_for_byte_as_the_cpu() {
        use iced_core::renderer::Headless;
        let renderer =
            iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
                iced_core::Font::DEFAULT,
                iced_core::Pixels(16.0),
                Some("wgpu"),
            ))
            .expect("a GPU adapter");
        let gpu = crate::renderer::gpu_for_tests(&renderer).expect("a wgpu renderer");
        // The shader's byte path (loads are the stored bytes), on a plain
        // unorm texture: what `reduce::halve` computes. Caches are
        // sRGB-typed (`CACHE_FORMAT`), where the hardware decodes and
        // encodes, which the software backend cannot match (`reduce.rs`).
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let (device, queue) = (&gpu.device, &gpu.queue);
        let pipeline = ReducePipeline::new(device, format);
        // A deterministic generator: premultiplied texels, alpha first.
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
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
            let source = device.create_texture(&wgpu::TextureDescriptor {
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
            });
            queue.write_texture(
                source.as_image_copy(),
                &texels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 4),
                    rows_per_image: None,
                },
                source.size(),
            );
            let view = Arc::new(source.create_view(&wgpu::TextureViewDescriptor::default()));
            let (expected, reduced) = crate::reduce::halve(&texels, size, levels);
            // Into a larger target, at an offset.
            let target_size = Size::new(reduced.width + 3, reduced.height + 2);
            let target = pipeline.run(
                device,
                queue,
                &view,
                size,
                levels,
                None,
                target_size,
                (2, 1),
                None,
            );
            let read = crate::renderer::read_back_for_tests(gpu, &target, target_size);
            for y in 0..target_size.height {
                for x in 0..target_size.width {
                    let at = ((y * target_size.width + x) * 4) as usize;
                    let got = &read[at..at + 4];
                    let inside =
                        x >= 2 && y >= 1 && x - 2 < reduced.width && y - 1 < reduced.height;
                    let want: &[u8] = if inside {
                        let i = (((y - 1) * reduced.width + (x - 2)) * 4) as usize;
                        &expected[i..i + 4]
                    } else {
                        &[0, 0, 0, 0]
                    };
                    assert_eq!(
                        got, want,
                        "{width}x{height} at {levels} levels, texel ({x}, {y})"
                    );
                }
            }
        }
    }

    /// D101's reference for one halving of an sRGB cache (`encode(c·a)`,
    /// linear alpha): alpha the mean of the four alpha bytes, half up; each
    /// colour the NEAREST ENCODED byte of the `f64` mean of the four
    /// colours' decodes (the bytes whose encode bucket starts, at
    /// `decode((k − ½)/255)`, at or below it), then the nearest VALID at that
    /// alpha (the valid bytes are a prefix, D85: `min` with the largest valid
    /// one). Where a mean lies within `3e-7` of a bucket edge the
    /// specification's fixed point (2^24 units; its error is below 2^-23)
    /// decides and `f64` cannot: the byte on the other side is allowed too
    /// (`alternative`).
    fn reference(texels: [[u8; 4]; 4]) -> ([u8; 4], [Option<u8>; 3]) {
        let cap = iced_animate::premultiplied::srgb_cap();
        let alpha = (texels.iter().map(|t| u32::from(t[3])).sum::<u32>() + 2) / 4;
        let limit = cap[alpha as usize];
        let mut out = [0, 0, 0, alpha as u8];
        let mut alternative = [None; 3];
        for channel in 0..3 {
            let mean = texels
                .iter()
                .map(|t| decode_real(f64::from(t[channel]) / 255.0))
                .sum::<f64>()
                / 4.0;
            let mut nearest = 0_u8;
            for k in 1..=255_u8 {
                let edge = decode_real((f64::from(k) - 0.5) / 255.0);
                if (mean - edge).abs() < 3e-7 {
                    alternative[channel] = Some(if mean >= edge { k - 1 } else { k }.min(limit));
                }
                if mean >= edge {
                    nearest = k;
                }
            }
            out[channel] = nearest.min(limit);
        }
        (out, alternative)
    }

    /// The sRGB decode (IEC 61966-2-1), independent of every table here.
    fn decode_real(e: f64) -> f64 {
        if e <= 0.040_45 {
            e / 12.92
        } else {
            ((e + 0.055) / 1.055).powf(2.4)
        }
    }

    /// D101: a halving of an sRGB cache (`CACHE_FORMAT`) stores, for every
    /// texel, alpha the four alphas' mean, half up, and each colour the
    /// valid byte nearest the four colours' linear mean, against the
    /// independent `f64` reference above. Inputs: valid texels, a third at
    /// their alpha's cap (where an unchecked store can pass it), others
    /// transparent, opaque, or random; odd sizes; several levels, each held
    /// to the reference of the GPU's level before (stage by stage), and all
    /// of them in one run equal to the stages, written at an offset.
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)] // stage by stage, then the one-run chain
    fn an_srgb_cache_halves_to_the_nearest_valid_colour() {
        use iced_core::renderer::Headless;
        let renderer =
            iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
                iced_core::Font::DEFAULT,
                iced_core::Pixels(16.0),
                Some("wgpu"),
            ))
            .expect("a GPU adapter");
        let gpu = crate::renderer::gpu_for_tests(&renderer).expect("a wgpu renderer");
        let format = crate::CACHE_FORMAT;
        assert!(format.is_srgb(), "the cache format is sRGB-typed");
        let (device, queue) = (&gpu.device, &gpu.queue);
        let pipeline = ReducePipeline::new(device, format);
        let cap = iced_animate::premultiplied::srgb_cap();
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let tables = crate::blend::Tables::new();
        let (mut wrong, mut ambiguous, mut compared) = (Vec::new(), 0_usize, 0_usize);
        for (width, height, levels) in [(255, 255, 1), (64, 64, 3), (101, 7, 2), (1, 1, 1)] {
            let mut texels = vec![0_u8; width * height * 4];
            for texel in texels.chunks_mut(4) {
                let r = next();
                let alpha = match r % 6 {
                    0 => 0,
                    1 => 255,
                    _ => (r >> 8) as u8,
                };
                let at_cap = (r >> 16) % 3 == 0;
                for channel in &mut texel[..3] {
                    let limit = u64::from(cap[usize::from(alpha)]);
                    *channel = if at_cap {
                        limit as u8
                    } else {
                        (next() % (limit + 1)) as u8
                    };
                }
                texel[3] = alpha;
            }
            let size = Size::new(width as u32, height as u32);
            let source = crate::stored_view::StoredView::create(
                device,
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
            queue.write_texture(
                source.render().texture().as_image_copy(),
                &texels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 4),
                    rows_per_image: None,
                },
                source.render().texture().size(),
            );
            // Stage by stage: each halving on the GPU from the GPU's level
            // before, held to the reference of THAT level's bytes.
            let (mut current, mut bytes, mut reduced) = (source.clone(), texels.clone(), size);
            for level in 0..levels {
                let next_size = Size::new(
                    reduced.width.div_ceil(2).max(1),
                    reduced.height.div_ceil(2).max(1),
                );
                let target = pipeline.run_stored(
                    device,
                    queue,
                    &current,
                    reduced,
                    1,
                    None,
                    next_size,
                    (0, 0),
                    None,
                );
                let read = crate::renderer::read_back_for_tests(gpu, target.render(), next_size);
                let at = |x: u32, y: u32| -> [u8; 4] {
                    if x >= reduced.width || y >= reduced.height {
                        return [0; 4];
                    }
                    let i = ((y * reduced.width + x) * 4) as usize;
                    [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
                };
                for y in 0..next_size.height {
                    for x in 0..next_size.width {
                        let samples = [
                            at(2 * x, 2 * y),
                            at(2 * x + 1, 2 * y),
                            at(2 * x, 2 * y + 1),
                            at(2 * x + 1, 2 * y + 1),
                        ];
                        let (want, alternative) = reference(samples);
                        let i = ((y * next_size.width + x) * 4) as usize;
                        let got = [read[i], read[i + 1], read[i + 2], read[i + 3]];
                        assert_eq!(
                            got,
                            tables.resolve(samples),
                            "fixed-point resolve {x},{y} level {level}"
                        );
                        ambiguous += alternative.iter().flatten().count();
                        let allowed = got[3] == want[3]
                            && (0..3).all(|c| got[c] == want[c] || alternative[c] == Some(got[c]));
                        let valid = got[..3].iter().all(|&c| c <= cap[usize::from(got[3])]);
                        if !allowed || !valid {
                            wrong.push((width, height, level, x, y, got, want));
                        }
                        compared += 1;
                    }
                }
                current = target;
                bytes = read;
                reduced = next_size;
            }
            // All levels in one run, into a larger target at an offset: the
            // stages' bytes, and transparent around them.
            let target_size = Size::new(reduced.width + 3, reduced.height + 2);
            let target = pipeline.run_stored(
                device,
                queue,
                &source,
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
                    let got = &read[at..at + 4];
                    let inside =
                        x >= 2 && y >= 1 && x - 2 < reduced.width && y - 1 < reduced.height;
                    let want: &[u8] = if inside {
                        let i = (((y - 1) * reduced.width + (x - 2)) * 4) as usize;
                        &bytes[i..i + 4]
                    } else {
                        &[0, 0, 0, 0]
                    };
                    assert_eq!(
                        got, want,
                        "{width}x{height} at {levels} levels in one run, texel ({x}, {y})"
                    );
                }
            }
        }
        println!(
            "D101: {compared} texels compared, {ambiguous} channels within 3e-7 of a bucket \
             edge, {} wrong; first: {:?}",
            wrong.len(),
            wrong.iter().take(8).collect::<Vec<_>>()
        );
        assert!(
            wrong.is_empty(),
            "{} stores differ from D101's reference",
            wrong.len()
        );
    }
}
