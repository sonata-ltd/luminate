//! Direct GPU CSS `clip-path` and `mask` single-channel (`R8Unorm`) renderer.
//!
//! Renders `clip-path` (rounded rectangles and band-accelerated vector paths)
//! and `mask` layer stacks (gradients, `GradientMix`, raster images, `None`,
//! Rec. 709 luminance, and bottom-to-top Porter–Duff compositing) directly into
//! the cached `R8Unorm` mask texture on the GPU with zero CPU pixel
//! rasterisation and zero full-screen CPU→GPU mask uploads.

use std::collections::HashMap;
use std::sync::Arc;

use iced_animate::__internal::clip_path::{ClipPathGpuData, ClipPathGpuEdge, extract_gpu_data};
use iced_animate::compositing::clip_path::FillRule;
use iced_animate::compositing::mask::{
    MaskClip, MaskComposite, MaskMode, MaskSource, ResolvedMaskTile,
};
use iced_animate::gradient::{Encoding, Resolved as ResolvedGradient};
use iced_core::{Size, image};

use crate::gradient::ramp;
use crate::stored_view::{ScratchPool, StoredView};

use super::eval::flatten_gradient_mix;
use super::{AlphaMaskSpec, MaskImageCache};

/// The GPU mask shader.
const SHADER: &str = include_str!("../shader/mask.wgsl");

/// Vertical height of each path edge acceleration band, in device pixels.
const BAND_HEIGHT: u32 = 16;

/// Maximum total binned path edge entries across all bands before falling back
/// to CPU rasterisation (prevents pathological allocations on extreme paths).
const MAX_GPU_PATH_BINNED_EDGES: usize = 131_072;

/// Maximum segments baked per gradient term on the GPU mask path.
const MAX_GRADIENT_SEGMENTS: usize = 4096;

/// Initial storage buffer capacity in `vec4<f32>` vectors (4 KiB).
const INITIAL_STORE_CAPACITY: u32 = 256;

/// Storage capacity threshold above which idle frames shrink the buffer.
const SHRINK_STORE_THRESHOLD: u32 = 65_536;

/// Consecutive lightly-used frames before shrinking an oversized buffer.
const SHRINK_IDLE_FRAMES: u32 = 4;

/// Maximum resident GPU bytes kept in [`GpuMaskImageCache`] (64 MiB).
const MAX_GPU_MASK_IMAGE_BYTES: usize = 64 << 20;

/// Safe coordinate clamp in `f64` before narrowing to `f32` for WGSL.
const SAFE_F32_LIMIT: f64 = 1e35;

const CLIP_NONE: u32 = 0;
// `1` is reserved for `CLIP_EMPTY` in `mask.wgsl` (handled via fast GPU clear).
const CLIP_ROUNDED_RECT: u32 = 2;
const CLIP_PATH: u32 = 3;

const LAYER_NONE: f32 = 0.0;
const LAYER_GRADIENT: f32 = 1.0;
const LAYER_IMAGE: f32 = 2.0;

/// Per-pass uniform parameters (`112` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaskParams {
    /// `[clip_mode, fill_rule, band_count, band_table_offset]`.
    clip_info: [u32; 4],
    /// Rounded-rect bounds `[left, top, right, bottom]` in target-local device px.
    clip_rect: [f32; 4],
    /// Rounded-rect corner radii `[tl_x, tl_y, tr_x, tr_y]` in device px.
    clip_radii01: [f32; 4],
    /// Rounded-rect corner radii `[br_x, br_y, bl_x, bl_y]` in device px.
    clip_radii23: [f32; 4],
    /// Border-box bounds `[min_x, min_y, max_x, max_y]` in target-local device px.
    border_box_dev: [f32; 4],
    /// `[inv_scale, 0.0, 0.0, 0.0]`.
    scale_info: [f32; 4],
    /// `[layer_count, layer_table_offset, prev_mode, 0]`.
    mask_info: [u32; 4],
}

const PARAMS_SIZE: u64 = std::mem::size_of::<MaskParams>() as u64;
const _: () = assert!(PARAMS_SIZE == 112);

/// Outcome of attempting to render a combined alpha mask on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuMaskOutcome {
    /// The `R8Unorm` target texture was rendered directly on the GPU.
    Rendered,
    /// Pathological input exceeded GPU `f32` precision or binding limits; the
    /// caller should fall back to CPU rasterisation and upload.
    FallbackCpu,
}

enum ImageResolveOutcome {
    Ready {
        id: image::Id,
        view: Arc<wgpu::TextureView>,
        size: Size<u32>,
    },
    Invalid,
    TooLarge,
}

struct GpuMaskImageEntry {
    _texture: wgpu::Texture,
    view: Arc<wgpu::TextureView>,
    size: Size<u32>,
    bytes: usize,
    last_used: u64,
}

/// Bounded 64 MiB LRU cache of premultiplied encoded-sRGB `Rgba8Unorm` mask
/// source image textures on the GPU, keyed by [`image::Id`].
#[derive(Default)]
pub(crate) struct GpuMaskImageCache {
    entries: HashMap<image::Id, GpuMaskImageEntry>,
    bytes: usize,
    clock: u64,
}

impl GpuMaskImageCache {
    /// Resolves `handle` into a GPU-resident `Rgba8Unorm` premultiplied-sRGB
    /// texture view, decoding and uploading once at intrinsic dimensions.
    fn resolve(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        max_dim: u32,
        cpu_cache: &mut MaskImageCache,
        handle: &image::Handle,
    ) -> ImageResolveOutcome {
        let id = handle.id();
        if let Some(entry) = self.entries.get_mut(&id) {
            self.clock = self.clock.wrapping_add(1);
            entry.last_used = self.clock;
            return ImageResolveOutcome::Ready {
                id,
                view: Arc::clone(&entry.view),
                size: entry.size,
            };
        }

        let Some(decoded) = cpu_cache.resolve(handle) else {
            return ImageResolveOutcome::Invalid;
        };
        if decoded.width == 0 || decoded.height == 0 {
            return ImageResolveOutcome::Invalid;
        }
        if decoded.width > max_dim || decoded.height > max_dim {
            return ImageResolveOutcome::TooLarge;
        }

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iced_texture_cache mask image"),
            size: wgpu::Extent3d {
                width: decoded.width,
                height: decoded.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &decoded.premul_srgb,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(decoded.width * 4),
                rows_per_image: Some(decoded.height),
            },
            wgpu::Extent3d {
                width: decoded.width,
                height: decoded.height,
                depth_or_array_layers: 1,
            },
        );
        crate::diagnostics::add(|local| &local.alpha_mask_image_gpu_uploads, 1);
        let view = Arc::new(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        let size = Size::new(decoded.width, decoded.height);
        let entry_bytes = decoded.premul_srgb.len();
        if entry_bytes <= MAX_GPU_MASK_IMAGE_BYTES {
            self.evict_for(entry_bytes);
            self.clock = self.clock.wrapping_add(1);
            let _ = self.entries.insert(
                id,
                GpuMaskImageEntry {
                    _texture: texture,
                    view: Arc::clone(&view),
                    size,
                    bytes: entry_bytes,
                    last_used: self.clock,
                },
            );
            self.bytes = self.bytes.saturating_add(entry_bytes);
        }
        ImageResolveOutcome::Ready { id, view, size }
    }

    fn evict_for(&mut self, incoming: usize) {
        while !self.entries.is_empty()
            && self.bytes.saturating_add(incoming) > MAX_GPU_MASK_IMAGE_BYTES
        {
            let Some((&oldest_id, _)) = self.entries.iter().min_by_key(|(_, e)| e.last_used) else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest_id) {
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
        }
    }
}

/// Shared GPU `R8Unorm` mask rendering pipeline and reusable buffers stored
/// lazily inside `WgpuCacheStore`.
pub(crate) struct MaskPipeline {
    pipeline: wgpu::RenderPipeline,
    group0_layout: wgpu::BindGroupLayout,
    group1_layout: wgpu::BindGroupLayout,
    params_stride: u64,
    params_capacity: usize,
    params_buffer: wgpu::Buffer,
    params_peak: usize,
    params_idle_frames: u32,
    store_capacity: u32,
    store_buffer: wgpu::Buffer,
    store_peak: u32,
    store_idle_frames: u32,
    group0: wgpu::BindGroup,
    _dummy_image_tex: wgpu::Texture,
    dummy_image_view: wgpu::TextureView,
    _dummy_prev_tex: wgpu::Texture,
    dummy_prev_view: wgpu::TextureView,
    dummy_group1: wgpu::BindGroup,
    /// Scratch buffer reused across calls to assemble aligned uniform slots.
    params_scratch: Vec<u8>,
    llvmpipe_gl: bool,
}

impl MaskPipeline {
    /// Compiles the `R8Unorm` mask pipeline and allocates initial small buffers.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn new(device: &wgpu::Device, llvmpipe_gl: bool) -> Self {
        let group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache mask group0 layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(PARAMS_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });

        let group1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache mask group1 layout"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache mask shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache mask pipeline layout"),
            bind_group_layouts: &[&group0_layout, &group1_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iced_texture_cache mask pipeline"),
            layout: Some(&layout),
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
                    format: wgpu::TextureFormat::R8Unorm,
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

        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(16);
        let params_stride = PARAMS_SIZE.div_ceil(align) * align;
        let params_capacity = 16;
        let params_buffer = create_params_buffer(device, params_stride, params_capacity);
        let store_capacity = INITIAL_STORE_CAPACITY;
        let store_buffer = create_store_buffer(device, store_capacity);
        let group0 = create_group0(device, &group0_layout, &params_buffer, &store_buffer);

        let (dummy_image_tex, dummy_image_view) =
            create_dummy_texture(device, wgpu::TextureFormat::Rgba8Unorm, "mask dummy image");
        let (dummy_prev_tex, dummy_prev_view) =
            create_dummy_texture(device, wgpu::TextureFormat::R8Unorm, "mask dummy prev");
        let dummy_group1 =
            create_group1(device, &group1_layout, &dummy_image_view, &dummy_prev_view);

        Self {
            pipeline,
            group0_layout,
            group1_layout,
            params_stride,
            params_capacity,
            params_buffer,
            params_peak: 0,
            params_idle_frames: 0,
            store_capacity,
            store_buffer,
            store_peak: 0,
            store_idle_frames: 0,
            group0,
            _dummy_image_tex: dummy_image_tex,
            dummy_image_view,
            _dummy_prev_tex: dummy_prev_tex,
            dummy_prev_view,
            dummy_group1,
            params_scratch: Vec::new(),
            llvmpipe_gl,
        }
    }

    /// Shrinks oversized temporary uniform or storage buffers after idle frames.
    pub(crate) fn trim(&mut self, device: &wgpu::Device) {
        let mut rebuilt = false;
        if self.store_capacity > SHRINK_STORE_THRESHOLD
            && self.store_peak.saturating_mul(4) < self.store_capacity
        {
            self.store_idle_frames += 1;
            if self.store_idle_frames >= SHRINK_IDLE_FRAMES {
                let target = self
                    .store_peak
                    .max(INITIAL_STORE_CAPACITY)
                    .next_power_of_two();
                self.store_buffer = create_store_buffer(device, target);
                self.store_capacity = target;
                self.store_idle_frames = 0;
                rebuilt = true;
            }
        } else {
            self.store_idle_frames = 0;
        }
        self.store_peak = 0;

        if self.params_capacity > 64 && self.params_peak.saturating_mul(4) < self.params_capacity {
            self.params_idle_frames += 1;
            if self.params_idle_frames >= SHRINK_IDLE_FRAMES {
                let target = self.params_peak.next_power_of_two().max(16);
                self.params_buffer = create_params_buffer(device, self.params_stride, target);
                self.params_capacity = target;
                self.params_idle_frames = 0;
                self.params_scratch.clear();
                self.params_scratch
                    .shrink_to(target * self.params_stride as usize);
                rebuilt = true;
            }
        } else {
            self.params_idle_frames = 0;
        }
        self.params_peak = 0;

        if rebuilt {
            self.group0 = create_group0(
                device,
                &self.group0_layout,
                &self.params_buffer,
                &self.store_buffer,
            );
        }
    }

    /// Renders `spec` directly into `target` (`R8Unorm`, `spec.size`), returning
    /// [`GpuMaskOutcome::Rendered`] on success or [`GpuMaskOutcome::FallbackCpu`]
    /// if the input exceeds safe `f32` precision or device buffer limits.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub(crate) fn render_combined_mask(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scratch: &ScratchPool,
        gpu_mask_images: &mut GpuMaskImageCache,
        cpu_mask_images: &mut MaskImageCache,
        target: &wgpu::TextureView,
        spec: &AlphaMaskSpec<'_>,
    ) -> GpuMaskOutcome {
        let width = spec.size.width;
        let height = spec.size.height;
        if width == 0 || height == 0 {
            return GpuMaskOutcome::Rendered;
        }
        if !spec.scale.is_finite() || spec.scale <= 0.0 {
            clear_target(device, queue, target);
            return GpuMaskOutcome::Rendered;
        }

        let scale_f64 = f64::from(spec.scale);
        let dev_dx = (spec.grid_origin[0] - f64::from(spec.content_bounds.x)) * scale_f64
            + spec.target_rect.x0 as f64;
        let dev_dy = (spec.grid_origin[1] - f64::from(spec.content_bounds.y)) * scale_f64
            + spec.target_rect.y0 as f64;
        let rx = dev_dx.round();
        let ry = dev_dy.round();
        let whole_aligned = (dev_dx - rx).abs() <= 1e-3 && (dev_dy - ry).abs() <= 1e-3;
        let clip_offset = if whole_aligned {
            [rx, ry]
        } else {
            [dev_dx, dev_dy]
        };

        // 1. Resolve clip-path geometry in target-local device pixels.
        let clip_gpu = if spec.clip_path.is_none() {
            ClipPathGpuData::None
        } else {
            let resolved = spec.clip_path.resolve(spec.content_bounds.size());
            extract_gpu_data(&resolved, clip_offset, width, height, spec.scale)
        };
        if matches!(clip_gpu, ClipPathGpuData::Empty) {
            clear_target(device, queue, target);
            return GpuMaskOutcome::Rendered;
        }
        if matches!(clip_gpu, ClipPathGpuData::FallbackCpu) {
            return GpuMaskOutcome::FallbackCpu;
        }

        let mut gpu_data: Vec<[f32; 4]> = Vec::new();
        let (clip_info, clip_rect, clip_radii01, clip_radii23) = match clip_gpu {
            ClipPathGpuData::None => ([CLIP_NONE, 0, 0, 0], [0.0; 4], [0.0; 4], [0.0; 4]),
            ClipPathGpuData::Empty | ClipPathGpuData::FallbackCpu => unreachable!(),
            ClipPathGpuData::RoundedRect { rect, radii } => (
                [CLIP_ROUNDED_RECT, 0, 0, 0],
                rect,
                [radii[0][0], radii[0][1], radii[1][0], radii[1][1]],
                [radii[2][0], radii[2][1], radii[3][0], radii[3][1]],
            ),
            ClipPathGpuData::Path { fill_rule, edges } => {
                let Some((band_count, band_table_offset)) =
                    pack_path_bands(&edges, height, &mut gpu_data)
                else {
                    return GpuMaskOutcome::FallbackCpu;
                };
                let rule_u32 = match fill_rule {
                    FillRule::NonZero => 0,
                    FillRule::EvenOdd => 1,
                };
                (
                    [CLIP_PATH, rule_u32, band_count, band_table_offset],
                    [0.0; 4],
                    [0.0; 4],
                    [0.0; 4],
                )
            }
        };

        // 2. Prepare MaskList passes (bottom-to-top).
        let box_size = spec.content_bounds.size();
        let box_w = f64::from(box_size.width);
        let box_h = f64::from(box_size.height);
        let inv_scale = 1.0 / scale_f64;
        let logical_x0 = dev_dx * inv_scale;
        let logical_y0 = dev_dy * inv_scale;
        let border_box_dev = [
            narrow(-dev_dx),
            narrow(-dev_dy),
            narrow(box_w * scale_f64 - dev_dx),
            narrow(box_h * scale_f64 - dev_dy),
        ];

        let mut passes: Vec<MaskPass> = Vec::new();
        if !spec.mask_list.is_none() {
            let max_dim = device.limits().max_texture_dimension_2d;
            let mut current_image: Option<(image::Id, Arc<wgpu::TextureView>)> = None;
            let mut current_layers: Vec<PreparedGpuLayer> = Vec::new();

            for layer in spec.mask_list.layers().iter().rev() {
                let source = match layer.source() {
                    MaskSource::Image(handle) => match gpu_mask_images.resolve(
                        device,
                        queue,
                        max_dim,
                        cpu_mask_images,
                        handle,
                    ) {
                        ImageResolveOutcome::Ready { id, view, size } => {
                            let intrinsic = Size::new(size.width as f32, size.height as f32);
                            if let Some(tile) = layer.resolve_tile(box_size, Some(intrinsic)) {
                                // Split into a new pass only when a different image is needed.
                                if current_image.as_ref().is_some_and(|(cid, _)| *cid != id) {
                                    passes.push(finish_pass(
                                        current_image.take(),
                                        std::mem::take(&mut current_layers),
                                        [logical_x0, logical_y0],
                                        &mut gpu_data,
                                    ));
                                }
                                if current_image.is_none() {
                                    current_image = Some((id, view));
                                }
                                PreparedGpuSource::Image { tile }
                            } else {
                                PreparedGpuSource::None
                            }
                        }
                        ImageResolveOutcome::Invalid => PreparedGpuSource::None,
                        ImageResolveOutcome::TooLarge => return GpuMaskOutcome::FallbackCpu,
                    },
                    MaskSource::Gradient(grad) => layer
                        .resolve_tile(box_size, None)
                        .and_then(|tile| {
                            let [tw, th] = tile.tile_size();
                            let resolved = grad.resolve(Size::new(tw as f32, th as f32)).ok()?;
                            Some(PreparedGpuSource::Gradient {
                                terms: vec![(1.0, resolved)],
                                tile,
                            })
                        })
                        .unwrap_or(PreparedGpuSource::None),
                    MaskSource::GradientMix(mix) => layer
                        .resolve_tile(box_size, None)
                        .and_then(|tile| {
                            let [tw, th] = tile.tile_size();
                            let terms = flatten_gradient_mix(mix, Size::new(tw as f32, th as f32));
                            (!terms.is_empty())
                                .then_some(PreparedGpuSource::Gradient { terms, tile })
                        })
                        .unwrap_or(PreparedGpuSource::None),
                    _ => PreparedGpuSource::None,
                };
                current_layers.push(PreparedGpuLayer {
                    source,
                    mode: layer.mode(),
                    composite: layer.composite(),
                    clip: layer.clip(),
                });
            }

            if !current_layers.is_empty() {
                passes.push(finish_pass(
                    current_image.take(),
                    current_layers,
                    [logical_x0, logical_y0],
                    &mut gpu_data,
                ));
            }
        }

        // If there are no mask layers (clip-path only), emit a single pass.
        if passes.is_empty() {
            passes.push(MaskPass {
                image: None,
                layer_table_offset: 0,
                layer_count: 0,
            });
        }

        // 3. Verify device storage buffer binding limit and exact `f32` index
        //    range (table offsets stored in `vec4<f32>` stay exact up to 2²⁴).
        let store_bytes = (gpu_data.len() as u64).saturating_mul(16);
        if gpu_data.len() >= (1 << 24)
            || store_bytes > u64::from(device.limits().max_storage_buffer_binding_size)
        {
            return GpuMaskOutcome::FallbackCpu;
        }

        // 4. Ensure GPU buffers are large enough and upload data + uniforms once.
        let pass_count = passes.len();
        let needed_store = u32::try_from(gpu_data.len()).unwrap_or(u32::MAX).max(1);
        let mut rebuild_group0 = false;
        self.store_peak = self.store_peak.max(needed_store);
        if needed_store > self.store_capacity {
            let mut new_cap = self.store_capacity.max(INITIAL_STORE_CAPACITY);
            while new_cap < needed_store {
                new_cap = new_cap.saturating_mul(2);
            }
            self.store_buffer = create_store_buffer(device, new_cap);
            self.store_capacity = new_cap;
            rebuild_group0 = true;
        }
        self.params_peak = self.params_peak.max(pass_count);
        if pass_count > self.params_capacity {
            let mut new_cap = self.params_capacity.max(16);
            while new_cap < pass_count {
                new_cap = new_cap.saturating_mul(2);
            }
            self.params_buffer = create_params_buffer(device, self.params_stride, new_cap);
            self.params_capacity = new_cap;
            rebuild_group0 = true;
        }
        if rebuild_group0 {
            self.group0 = create_group0(
                device,
                &self.group0_layout,
                &self.params_buffer,
                &self.store_buffer,
            );
        }

        if !gpu_data.is_empty() {
            queue.write_buffer(&self.store_buffer, 0, bytemuck::cast_slice(&gpu_data));
        }

        let stride_usize = self.params_stride as usize;
        let total_params_bytes = pass_count * stride_usize;
        if self.params_scratch.len() < total_params_bytes {
            self.params_scratch.resize(total_params_bytes, 0);
        }
        for (idx, pass) in passes.iter().enumerate() {
            let is_final = idx + 1 == pass_count;
            let params = MaskParams {
                clip_info: if is_final {
                    clip_info
                } else {
                    [CLIP_NONE, 0, 0, 0]
                },
                clip_rect,
                clip_radii01,
                clip_radii23,
                border_box_dev,
                scale_info: [inv_scale as f32, 0.0, 0.0, 0.0],
                mask_info: [
                    pass.layer_count,
                    pass.layer_table_offset,
                    u32::from(idx > 0),
                    0,
                ],
            };
            let base = idx * stride_usize;
            let bytes = bytemuck::bytes_of(&params);
            self.params_scratch[base..base + bytes.len()].copy_from_slice(bytes);
        }
        queue.write_buffer(
            &self.params_buffer,
            0,
            &self.params_scratch[..total_params_bytes],
        );

        // 5. Acquire ping-pong R8Unorm scratch views only when folding >= 2 image passes.
        let mut ping_pong: [Option<StoredView>; 2] = [None, None];
        if pass_count > 1 {
            let desc = wgpu::TextureDescriptor {
                label: Some("iced_texture_cache mask ping-pong"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            };
            ping_pong[0] = Some(scratch.take(device, &desc));
            if pass_count > 2 {
                ping_pong[1] = Some(scratch.take(device, &desc));
            }
        }

        // 6. Encode all passes into one command buffer and submit once.
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("iced_texture_cache mask render"),
        });

        for (idx, pass) in passes.iter().enumerate() {
            let is_final = idx + 1 == pass_count;
            let pass_target: &wgpu::TextureView = if is_final {
                target
            } else {
                ping_pong[idx & 1]
                    .as_ref()
                    .expect("ping-pong scratch allocated")
                    .render()
            };
            let prev_view: Option<&wgpu::TextureView> = if idx == 0 {
                None
            } else {
                Some(
                    ping_pong[(idx - 1) & 1]
                        .as_ref()
                        .expect("previous ping-pong scratch allocated")
                        .render(),
                )
            };

            let transient_group1 = if pass.image.is_some() || prev_view.is_some() {
                let img_view = pass
                    .image
                    .as_ref()
                    .map_or(&self.dummy_image_view, |(_, v)| v.as_ref());
                let prev = prev_view.unwrap_or(&self.dummy_prev_view);
                Some(create_group1(device, &self.group1_layout, img_view, prev))
            } else {
                None
            };
            let group1 = transient_group1.as_ref().unwrap_or(&self.dummy_group1);
            let dynamic_offset = u32::try_from(idx * stride_usize).unwrap_or(0);

            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("iced_texture_cache mask pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: pass_target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.pipeline);
            rpass.set_bind_group(0, &self.group0, &[dynamic_offset]);
            rpass.set_bind_group(1, group1, &[]);
            rpass.draw(0..3, 0..1);
        }

        let _ = queue.submit([encoder.finish()]);
        if self.llvmpipe_gl {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        GpuMaskOutcome::Rendered
    }
}

enum PreparedGpuSource {
    None,
    Image {
        tile: ResolvedMaskTile,
    },
    Gradient {
        terms: Vec<(f32, ResolvedGradient)>,
        tile: ResolvedMaskTile,
    },
}

struct PreparedGpuLayer {
    source: PreparedGpuSource,
    mode: MaskMode,
    composite: MaskComposite,
    clip: MaskClip,
}

struct MaskPass {
    image: Option<(image::Id, Arc<wgpu::TextureView>)>,
    layer_table_offset: u32,
    layer_count: u32,
}

/// Packs one pass's layers (and any gradient ramp stores) into `gpu_data`.
#[allow(clippy::cast_precision_loss)]
fn finish_pass(
    image: Option<(image::Id, Arc<wgpu::TextureView>)>,
    layers: Vec<PreparedGpuLayer>,
    logical_origin: [f64; 2],
    gpu_data: &mut Vec<[f32; 4]>,
) -> MaskPass {
    let mut descriptors: Vec<[f32; 4]> = Vec::with_capacity(layers.len() * 3);
    let layer_count = u32::try_from(layers.len()).unwrap_or(u32::MAX);

    for layer in layers {
        let mode_f = match layer.mode {
            MaskMode::Luminance => 1.0_f32,
            _ => 0.0_f32,
        };
        let comp_f = match layer.composite {
            MaskComposite::Subtract => 1.0_f32,
            MaskComposite::Intersect => 2.0_f32,
            MaskComposite::Exclude => 3.0_f32,
            _ => 0.0_f32,
        };
        let clip_f = match layer.clip {
            MaskClip::NoClip => 1.0_f32,
            _ => 0.0_f32,
        };

        match layer.source {
            PreparedGpuSource::None => {
                descriptors.push([LAYER_NONE, mode_f, comp_f, clip_f]);
                descriptors.push([0.0; 4]);
                descriptors.push([0.0; 4]);
            }
            PreparedGpuSource::Image { tile } => {
                let (l1, step_x, step_y) = pack_tile(&tile, logical_origin);
                descriptors.push([LAYER_IMAGE, mode_f, comp_f, clip_f]);
                descriptors.push(l1);
                descriptors.push([step_x, step_y, 0.0, 0.0]);
            }
            PreparedGpuSource::Gradient { terms, tile } => {
                let (l1, step_x, step_y) = pack_tile(&tile, logical_origin);
                let term_offset = gpu_data.len();
                let mut store = ramp::Store::with_terms(terms.len());
                let window = ramp::Window {
                    reference: [0.0, 0.0],
                };
                for (weight, resolved) in &terms {
                    let baked = resolved.baked_ramp(Encoding::Srgb);
                    store.push_ramp(baked, *weight, &window, MAX_GRADIENT_SEGMENTS, term_offset);
                }
                gpu_data.extend_from_slice(&store.data);
                descriptors.push([LAYER_GRADIENT, mode_f, comp_f, clip_f]);
                descriptors.push(l1);
                descriptors.push([step_x, step_y, terms.len() as f32, term_offset as f32]);
            }
        }
    }

    let layer_table_offset = u32::try_from(gpu_data.len()).unwrap_or(u32::MAX);
    gpu_data.extend_from_slice(&descriptors);
    MaskPass {
        image,
        layer_table_offset,
        layer_count,
    }
}

/// Packs a [`ResolvedMaskTile`] relative to `logical_origin` in `f64`,
/// pre-reducing periodic offsets into `[0, step)` so `f32` keeps full precision
/// even at huge scroll offsets.
fn pack_tile(tile: &ResolvedMaskTile, logical_origin: [f64; 2]) -> ([f32; 4], f32, f32) {
    let [tw, th] = tile.tile_size();
    let [ox, oy] = tile.origin();
    let [sx, sy] = tile.step();
    let base_x = match sx {
        Some(step) if step > 0.0 && step.is_finite() => (logical_origin[0] - ox).rem_euclid(step),
        _ => logical_origin[0] - ox,
    };
    let base_y = match sy {
        Some(step) if step > 0.0 && step.is_finite() => (logical_origin[1] - oy).rem_euclid(step),
        _ => logical_origin[1] - oy,
    };
    let step_x = sx.map_or(0.0, narrow);
    let step_y = sy.map_or(0.0, narrow);
    (
        [narrow(base_x), narrow(base_y), narrow(tw), narrow(th)],
        step_x,
        step_y,
    )
}

/// Bins flattened monotone edges into horizontal [`BAND_HEIGHT`]-pixel Y-bands
/// and appends the band table followed by packed edge vectors into `gpu_data`.
///
/// Each edge is packed as a single `vec4<f32>`: `[x0, y0, x1, y1]` for
/// downward edges (`dir > 0`, `y0 < y1`) and `[x1, y1, x0, y0]` for upward
/// edges (`dir < 0`, `y0 > y1`). Unpacking swaps back by `e.y < e.w`,
/// guaranteeing bit-identical coordinates for abutting opposite-winding edges.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn pack_path_bands(
    edges: &[ClipPathGpuEdge],
    height: u32,
    gpu_data: &mut Vec<[f32; 4]>,
) -> Option<(u32, u32)> {
    let band_count = height.div_ceil(BAND_HEIGHT);
    if band_count == 0 {
        return Some((0, 0));
    }
    let band_count_usize = band_count as usize;
    let mut counts = vec![0_u32; band_count_usize];
    let mut total_binned: usize = 0;

    let edge_band_range = |e: &ClipPathGpuEdge| -> (usize, usize) {
        let first = ((e.y0.floor() as i64).max(0) as u32 / BAND_HEIGHT).min(band_count - 1);
        let last = (((e.y1.ceil() as i64) - 1).max(0) as u32 / BAND_HEIGHT).min(band_count - 1);
        (first as usize, last.max(first) as usize)
    };

    for e in edges {
        let (first, last) = edge_band_range(e);
        let span = last - first + 1;
        total_binned = total_binned.checked_add(span)?;
        if total_binned > MAX_GPU_PATH_BINNED_EDGES {
            return None;
        }
        for count in &mut counts[first..=last] {
            *count += 1;
        }
    }

    let band_table_offset = u32::try_from(gpu_data.len()).ok()?;
    let edges_base = gpu_data.len().checked_add(band_count_usize)?;
    gpu_data.reserve(band_count_usize + total_binned);

    let mut offsets = vec![0_usize; band_count_usize];
    let mut cursor = edges_base;
    for (b, &count) in counts.iter().enumerate() {
        offsets[b] = cursor;
        gpu_data.push([cursor as f32, count as f32, 0.0, 0.0]);
        cursor += count as usize;
    }

    let start_len = gpu_data.len();
    gpu_data.resize(start_len + total_binned, [0.0; 4]);
    let mut write_pos = offsets;
    for e in edges {
        let packed = if e.dir >= 0 {
            [e.x0, e.y0, e.x1, e.y1]
        } else {
            [e.x1, e.y1, e.x0, e.y0]
        };
        let (first, last) = edge_band_range(e);
        for slot in &mut write_pos[first..=last] {
            gpu_data[*slot] = packed;
            *slot += 1;
        }
    }

    Some((band_count, band_table_offset))
}

fn narrow(v: f64) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(-SAFE_F32_LIMIT, SAFE_F32_LIMIT) as f32
    }
}

/// Fast GPU clear of an `R8Unorm` mask texture to `0.0` (no draw call).
fn clear_target(device: &wgpu::Device, queue: &wgpu::Queue, target: &wgpu::TextureView) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("iced_texture_cache mask clear"),
    });
    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("iced_texture_cache mask clear pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    drop(pass);
    let _ = queue.submit([encoder.finish()]);
}

fn create_params_buffer(device: &wgpu::Device, stride: u64, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("iced_texture_cache mask params"),
        size: stride * capacity as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_store_buffer(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("iced_texture_cache mask store"),
        size: u64::from(capacity.max(1)) * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_group0(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params_buffer: &wgpu::Buffer,
    store_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("iced_texture_cache mask group0"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: params_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(PARAMS_SIZE),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: store_buffer.as_entire_binding(),
            },
        ],
    })
}

fn create_group1(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    mask_image: &wgpu::TextureView,
    prev_mask: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("iced_texture_cache mask group1"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(mask_image),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(prev_mask),
            },
        ],
    })
}

fn create_dummy_texture(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    label: &'static str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}
