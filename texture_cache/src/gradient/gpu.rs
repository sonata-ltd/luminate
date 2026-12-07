//! Static GPU gradient pipeline for CPU-baked premultiplied ramps.
//!
//! Draws every gradient (linear, radial, zero-width, solid, conic, repeating,
//! cross-fades, and frozen snapshots) with a single static WGSL shader compiled
//! synchronously in milliseconds, using tight quads, a single shared static
//! 64×64 `R8Unorm` blue-noise texture, a dynamic uniform buffer (128 bytes per
//! draw), and hardware `wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING` inside
//! iced's active render pass (`Primitive::draw` returns `true`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use iced_animate::geometry;
use iced_animate::gradient::{BakedGeometry, BakedRamp, BakedSegment};
use iced_core::Rectangle;
use iced_graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};

use super::{GradientPaint, PaintTerm, SnapshotRaster, dither_phase, intersect};

/// Maximum cross-fade terms one draw evaluates (`iced_animate`'s bound).
const MAX_TERMS: usize = iced_animate::gradient::motion::MAX_TERMS;

/// Vectors per row in the fallback `Rgba32Float` segment texture (WebGL2/GLES).
const TEXTURE_WIDTH: u32 = 1024;

/// Vectors per term header in the segment store.
const TERM_HEADER_LEN: usize = 6;

/// Vectors per baked segment in the segment store.
const SEG_LEN: usize = 4;

/// Initial segment store capacity in `vec4<f32>` vectors.
const INITIAL_STORE_CAPACITY: u32 = TEXTURE_WIDTH;

/// Threshold above which an under-utilised store shrinks in `trim()`.
const SHRINK_STORE_THRESHOLD: u32 = 65_536;

/// Consecutive lightly-used frames before shrinking an oversized store/uniform pool.
const SHRINK_IDLE_FRAMES: u32 = 4;

/// Safe coordinate clamp in `f64` before narrowing to `f32` for WGSL.
const SAFE_F32_LIMIT: f64 = 1e35;

/// Static WGSL gradient shader template.
const SHADER_TEMPLATE: &str = include_str!("../shader/gradient.wgsl");

/// Builds the concrete WGSL source for either a storage-buffer store or an
/// `Rgba32Float` 2D texture store (for WebGL2/GLES devices without fragment
/// storage buffers).
pub(crate) fn shader_source(texture: bool) -> String {
    let (binding, fetch) = if texture {
        (
            "@group(1) @binding(0) var store_tex: texture_2d<f32>;",
            "return textureLoad(store_tex, vec2<u32>(index % TEXTURE_WIDTH, index / TEXTURE_WIDTH), 0);",
        )
    } else {
        (
            "@group(1) @binding(0) var<storage, read> store: array<vec4<f32>>;",
            "return store[index];",
        )
    };
    SHADER_TEMPLATE
        .replace("//@STORE_BINDING", binding)
        .replace("//@STORE_FETCH", fetch)
}

/// Per-draw uniform parameters (`128` bytes, aligned to dynamic uniform stride).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// Tight quad in device pixels: `[left, top, right, bottom]`.
    quad: [f32; 4],
    /// `[ref_x, ref_y, inv_scale, opacity]`.
    ref_scale_opacity: [f32; 4],
    /// `[2.0 / target_w, 2.0 / target_h, dither_anchor_x, dither_anchor_y]`.
    target_anchor: [f32; 4],
    /// Painted area straight edges relative to `ref`: `[left, top, right, bottom]`.
    rect: [f32; 4],
    /// Shape's own edges (for corners) relative to `ref`: `[left, top, right, bottom]`.
    corners_rect: [f32; 4],
    /// Corner radii in device pixels: `[tl.x, tl.y, tr.x, tr.y]`.
    radii01: [f32; 4],
    /// Corner radii in device pixels: `[br.x, br.y, bl.x, bl.y]`.
    radii23: [f32; 4],
    /// `[term_count, term_headers_offset, flags, 0]`.
    info: [u32; 4],
}

const PARAMS_SIZE: u64 = std::mem::size_of::<Params>() as u64;
const _: () = assert!(PARAMS_SIZE == 128);

/// One GPU gradient draw primitive.
#[derive(Debug)]
pub(crate) struct GradientPrimitive {
    paint: GradientPaint,
    /// Logical bounds handed to iced before its transformation.
    logical: Rectangle,
    /// Slot index assigned during `prepare()`.
    slot: AtomicUsize,
    settings: crate::diagnostics::GpuSettings,
    counters: crate::diagnostics::GpuCounters,
}

impl GradientPrimitive {
    /// Creates a gradient primitive for `paint` at `logical`.
    pub(crate) fn new(paint: &GradientPaint, logical: Rectangle) -> Self {
        Self {
            paint: paint.clone(),
            logical,
            slot: AtomicUsize::new(usize::MAX),
            settings: crate::diagnostics::settings().gpu,
            counters: crate::diagnostics::gpu(),
        }
    }
}

/// Key for cached snapshot textures. Keying by the sampled region prevents
/// multi-rect snapshot draws in one frame from overwriting each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SnapshotKey {
    /// Direct upload of grid texels `[x0, y0, x1, y1)` when within device limits.
    Grid { id: u64, rect: [u32; 4] },
    /// Display-resolution pre-sampled region when a shrunk snapshot's grid rect
    /// exceeds the GPU's texture dimension limit.
    Sampled {
        id: u64,
        shown: [i32; 4],
        origin_bits: [u64; 2],
        box_bits: [u32; 2],
        scale_bits: u32,
        dims: [u32; 2],
    },
}

struct SnapshotEntry {
    grid: Arc<super::mix::Grid>,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

struct PreparedDraw {
    dynamic_offset: u32,
    target_size: (f32, f32),
    snapshot_group: Option<wgpu::BindGroup>,
}

/// Growable/shrinkable dynamic uniform buffer for per-draw [`Params`].
struct UniformPool {
    stride: u64,
    capacity: usize,
    buffer: wgpu::Buffer,
    default_group: wgpu::BindGroup,
    shadow: Vec<u8>,
    used: usize,
    peak: usize,
    idle_frames: u32,
}

impl UniformPool {
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        no_snapshot: &wgpu::TextureView,
    ) -> Self {
        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(16);
        let stride = PARAMS_SIZE.div_ceil(align) * align;
        let capacity = 16;
        let (buffer, default_group) = Self::allocate(device, layout, no_snapshot, stride, capacity);
        Self {
            stride,
            capacity,
            buffer,
            default_group,
            shadow: Vec::new(),
            used: 0,
            peak: 0,
            idle_frames: 0,
        }
    }

    fn allocate(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        no_snapshot: &wgpu::TextureView,
        stride: u64,
        capacity: usize,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache gradient params"),
            size: stride * capacity as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = params_bind_group(device, layout, &buffer, no_snapshot);
        (buffer, group)
    }

    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        no_snapshot: &wgpu::TextureView,
        params: &Params,
    ) -> u32 {
        let index = self.used;
        self.used += 1;
        self.peak = self.peak.max(self.used);
        let stride_usize = self.stride as usize;
        let byte_offset = index * stride_usize;
        if self.shadow.len() < byte_offset + stride_usize {
            self.shadow.resize(byte_offset + stride_usize, 0);
        }
        let bytes = bytemuck::bytes_of(params);
        self.shadow[byte_offset..byte_offset + bytes.len()].copy_from_slice(bytes);

        if self.used > self.capacity {
            let mut new_cap = self.capacity.max(16);
            while new_cap < self.used {
                new_cap = new_cap.saturating_mul(2);
            }
            let (buffer, group) = Self::allocate(device, layout, no_snapshot, self.stride, new_cap);
            self.buffer = buffer;
            self.default_group = group;
            self.capacity = new_cap;
            queue.write_buffer(&self.buffer, 0, &self.shadow[..self.used * stride_usize]);
        } else {
            queue.write_buffer(&self.buffer, byte_offset as u64, bytes);
        }
        u32::try_from(byte_offset).unwrap_or(u32::MAX)
    }

    fn trim(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        no_snapshot: &wgpu::TextureView,
    ) {
        if self.capacity > 256 && self.peak * 4 < self.capacity {
            self.idle_frames += 1;
            if self.idle_frames >= SHRINK_IDLE_FRAMES {
                let target = self.peak.next_power_of_two().max(64);
                let (buffer, group) =
                    Self::allocate(device, layout, no_snapshot, self.stride, target);
                self.buffer = buffer;
                self.default_group = group;
                self.capacity = target;
                self.shadow.clear();
                self.shadow.shrink_to(target * self.stride as usize);
                self.idle_frames = 0;
            }
        } else {
            self.idle_frames = 0;
        }
        self.used = 0;
        self.peak = 0;
    }
}

/// Per-frame growable/shrinkable store for term headers and baked linear-sRGB segments.
struct Store {
    texture: bool,
    simulated: u64,
    counters: crate::diagnostics::GpuCounters,
    layout: wgpu::BindGroupLayout,
    capacity: u32,
    buffer: Option<wgpu::Buffer>,
    image: Option<wgpu::Texture>,
    group: wgpu::BindGroup,
    shadow: Vec<[f32; 4]>,
    peak: u32,
    idle_frames: u32,
}

impl Store {
    fn new(
        device: &wgpu::Device,
        blue_noise: &wgpu::TextureView,
        texture: bool,
        simulated: u64,
        counters: crate::diagnostics::GpuCounters,
    ) -> Self {
        let store_ty = if texture {
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            }
        } else {
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(16),
            }
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache gradient store layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: store_ty,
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
        let (buffer, image, group) = Self::allocate(
            device,
            &layout,
            blue_noise,
            texture,
            INITIAL_STORE_CAPACITY,
            &counters,
        );
        Self {
            texture,
            simulated,
            counters,
            layout,
            capacity: INITIAL_STORE_CAPACITY,
            buffer,
            image,
            group,
            shadow: Vec::new(),
            peak: 0,
            idle_frames: 0,
        }
    }

    fn allocate(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        blue_noise: &wgpu::TextureView,
        texture: bool,
        capacity: u32,
        counters: &crate::diagnostics::Gpu,
    ) -> (Option<wgpu::Buffer>, Option<wgpu::Texture>, wgpu::BindGroup) {
        if texture {
            crate::diagnostics::count(&counters.gradient_texture_stores);
            let image = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("iced_texture_cache gradient store"),
                size: wgpu::Extent3d {
                    width: TEXTURE_WIDTH,
                    height: capacity.div_ceil(TEXTURE_WIDTH).max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = image.create_view(&wgpu::TextureViewDescriptor::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iced_texture_cache gradient store"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(blue_noise),
                    },
                ],
            });
            (None, Some(image), group)
        } else {
            crate::diagnostics::count(&counters.gradient_buffer_stores);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iced_texture_cache gradient store"),
                size: u64::from(capacity) * 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iced_texture_cache gradient store"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(blue_noise),
                    },
                ],
            });
            (Some(buffer), None, group)
        }
    }

    fn limit(&self, device: &wgpu::Device) -> u64 {
        let limits = device.limits();
        let own = if self.texture {
            u64::from(TEXTURE_WIDTH) * u64::from(limits.max_texture_dimension_2d)
        } else {
            u64::from(limits.max_storage_buffer_binding_size) / 16
        };
        own.min(self.simulated)
    }

    fn remaining(&self, device: &wgpu::Device) -> usize {
        let lim = self.limit(device);
        let used = self.shadow.len() as u64;
        usize::try_from(lim.saturating_sub(used)).unwrap_or(usize::MAX)
    }

    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        blue_noise: &wgpu::TextureView,
        vectors: &[[f32; 4]],
    ) -> Option<u32> {
        let start = self.shadow.len();
        let end = start + vectors.len();
        if end as u64 > self.limit(device) {
            return None;
        }
        self.shadow.extend_from_slice(vectors);
        let needed = u32::try_from(end).ok()?.max(1);
        self.peak = self.peak.max(needed);
        if needed > self.capacity {
            let mut capacity = self.capacity.max(INITIAL_STORE_CAPACITY);
            while capacity < needed {
                capacity = capacity.saturating_mul(2);
            }
            let capacity = capacity.div_ceil(TEXTURE_WIDTH) * TEXTURE_WIDTH;
            let (buffer, image, group) = Self::allocate(
                device,
                &self.layout,
                blue_noise,
                self.texture,
                capacity,
                &self.counters,
            );
            self.buffer = buffer;
            self.image = image;
            self.group = group;
            self.capacity = capacity;
            self.write(queue, 0, self.shadow.len());
        } else {
            self.write(queue, start, end);
        }
        u32::try_from(start).ok()
    }

    fn write(&self, queue: &wgpu::Queue, start: usize, end: usize) {
        if end <= start {
            return;
        }
        if let Some(buffer) = &self.buffer {
            queue.write_buffer(
                buffer,
                start as u64 * 16,
                bytemuck::cast_slice(&self.shadow[start..end]),
            );
        }
        if let Some(image) = &self.image {
            let first = start / TEXTURE_WIDTH as usize;
            let last = end.div_ceil(TEXTURE_WIDTH as usize);
            let mut rows = vec![[0.0_f32; 4]; (last - first) * TEXTURE_WIDTH as usize];
            let from = first * TEXTURE_WIDTH as usize;
            let available = self.shadow.len().min(last * TEXTURE_WIDTH as usize);
            rows[..available - from].copy_from_slice(&self.shadow[from..available]);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: image,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: first as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&rows),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(TEXTURE_WIDTH * 16),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: TEXTURE_WIDTH,
                    height: (last - first) as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    fn trim(&mut self, device: &wgpu::Device, blue_noise: &wgpu::TextureView) {
        if self.capacity > SHRINK_STORE_THRESHOLD && self.peak.saturating_mul(4) < self.capacity {
            self.idle_frames += 1;
            if self.idle_frames >= SHRINK_IDLE_FRAMES {
                let target = self
                    .peak
                    .max(INITIAL_STORE_CAPACITY)
                    .next_power_of_two()
                    .div_ceil(TEXTURE_WIDTH)
                    * TEXTURE_WIDTH;
                let (buffer, image, group) = Self::allocate(
                    device,
                    &self.layout,
                    blue_noise,
                    self.texture,
                    target,
                    &self.counters,
                );
                self.buffer = buffer;
                self.image = image;
                self.group = group;
                self.capacity = target;
                self.shadow.clear();
                self.shadow.shrink_to(target as usize);
                self.idle_frames = 0;
            }
        } else {
            self.idle_frames = 0;
        }
        self.shadow.clear();
        self.peak = 0;
    }
}

struct Shaded {
    pipeline: wgpu::RenderPipeline,
    store: Store,
}

/// Shared GPU gradient pipeline stored in `iced_wgpu`'s primitive storage.
pub(crate) struct GradientPipeline {
    device: wgpu::Device,
    format: wgpu::TextureFormat,
    params_layout: wgpu::BindGroupLayout,
    blue_noise: (wgpu::Texture, wgpu::TextureView),
    no_snapshot: (wgpu::Texture, wgpu::TextureView),
    uniforms: UniformPool,
    shaded: Option<Shaded>,
    prepared: Vec<Option<PreparedDraw>>,
    snapshots: HashMap<SnapshotKey, SnapshotEntry>,
    snapshots_drawn: HashSet<SnapshotKey>,
}

impl GradientPipeline {
    fn adopt(
        &mut self,
        device: &wgpu::Device,
        settings: &crate::diagnostics::GpuSettings,
        counters: &crate::diagnostics::GpuCounters,
    ) {
        let texture =
            settings.gradient_texture || device.limits().max_storage_buffers_per_shader_stage == 0;
        let simulated = settings.gradient_store_limit.unwrap_or(u64::MAX);
        if let Some(shaded) = &mut self.shaded
            && shaded.store.texture == texture
        {
            shaded.store.simulated = simulated;
            crate::diagnostics::adopt_gpu(&mut shaded.store.counters, counters);
            return;
        }
        let store = Store::new(
            device,
            &self.blue_noise.1,
            texture,
            simulated,
            counters.clone(),
        );
        let pipeline = build_pipeline(
            device,
            &self.params_layout,
            &store.layout,
            self.format,
            texture,
        );
        self.shaded = Some(Shaded { pipeline, store });
    }
}

fn build_pipeline(
    device: &wgpu::Device,
    params_layout: &wgpu::BindGroupLayout,
    store_layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    texture: bool,
) -> wgpu::RenderPipeline {
    let source = shader_source(texture);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("iced_texture_cache gradient"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("iced_texture_cache gradient"),
        bind_group_layouts: &[params_layout, store_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iced_texture_cache gradient"),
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
                format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn blue_noise_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("iced_texture_cache gradient blue noise"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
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
        &iced_animate::dither::BLUE_NOISE,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(64),
            rows_per_image: Some(64),
        },
        wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn snapshot_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("iced_texture_cache gradient snapshot"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn params_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
    snapshot: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("iced_texture_cache gradient params"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(PARAMS_SIZE),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(snapshot),
            },
        ],
    })
}

impl Pipeline for GradientPipeline {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache gradient params"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let blue_noise = blue_noise_texture(device, queue);
        let no_snapshot = snapshot_texture(device, 1, 1);
        let uniforms = UniformPool::new(device, &params_layout, &no_snapshot.1);
        Self {
            device: device.clone(),
            format,
            params_layout,
            blue_noise,
            no_snapshot,
            uniforms,
            shaded: None,
            prepared: Vec::new(),
            snapshots: HashMap::new(),
            snapshots_drawn: HashSet::new(),
        }
    }

    fn trim(&mut self) {
        self.prepared.clear();
        self.uniforms
            .trim(&self.device, &self.params_layout, &self.no_snapshot.1);
        if let Some(shaded) = &mut self.shaded {
            shaded.store.trim(&self.device, &self.blue_noise.1);
        }
        let drawn = std::mem::take(&mut self.snapshots_drawn);
        self.snapshots.retain(|key, _| drawn.contains(key));
    }
}

fn map_rect_f64(rect: Rectangle, scale: f64, offset: [f64; 2]) -> [f64; 4] {
    [
        f64::from(rect.x) * scale + offset[0],
        f64::from(rect.y) * scale + offset[1],
        (f64::from(rect.x) + f64::from(rect.width)) * scale + offset[0],
        (f64::from(rect.y) + f64::from(rect.height)) * scale + offset[1],
    ]
}

fn f64_rect_to_pixels(r: [f64; 4]) -> [i32; 4] {
    let clamp_i32 = |v: f64| v.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    [
        clamp_i32(r[0].floor()),
        clamp_i32(r[1].floor()),
        clamp_i32(r[2].ceil()),
        clamp_i32(r[3].ceil()),
    ]
}

fn clamp_f32(v: f64) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(-SAFE_F32_LIMIT, SAFE_F32_LIMIT) as f32
    }
}

fn lerp4_f64(a: [f32; 4], b: [f32; 4], t: f64) -> [f32; 4] {
    let f = t.clamp(0.0, 1.0);
    [
        (f64::from(a[0]) + (f64::from(b[0]) - f64::from(a[0])) * f) as f32,
        (f64::from(a[1]) + (f64::from(b[1]) - f64::from(a[1])) * f) as f32,
        (f64::from(a[2]) + (f64::from(b[2]) - f64::from(a[2])) * f) as f32,
        (f64::from(a[3]) + (f64::from(b[3]) - f64::from(a[3])) * f) as f32,
    ]
}

fn decimate_segments(src: &[BakedSegment], max_segs: usize) -> Vec<BakedSegment> {
    let step = src.len().div_ceil(max_segs);
    let mut out = Vec::with_capacity(max_segs);
    let mut running = [0.0_f64; 4];
    for chunk in src.chunks(step) {
        let first = chunk[0];
        let last = chunk[chunk.len() - 1];
        let len = last.end - first.start;
        let seg = BakedSegment {
            start: first.start,
            end: last.end,
            c0: first.c0,
            c1: last.c1,
            prefix: running,
        };
        for (ch, slot) in running.iter_mut().enumerate() {
            *slot += len * 0.5 * (f64::from(seg.c0[ch]) + f64::from(seg.c1[ch]));
        }
        out.push(seg);
    }
    out
}

/// Computes the conic gradient angle (in `[0, 360)`) at the reference offset
/// `(rx, ry)` relative to the conic centre and starting angle `from` (degrees),
/// matching `conic_angle` in `gradient.wgsl`. Falls back to `180.0` at the
/// centre itself.
fn conic_anchor(rx: f64, ry: f64, from: f64) -> f64 {
    if rx.hypot(ry) <= 1e-12 {
        return 180.0;
    }
    let deg = rx.atan2(-ry).to_degrees() - from;
    let wrapped = deg.rem_euclid(360.0);
    if wrapped.is_finite() && wrapped < 360.0 {
        wrapped
    } else {
        0.0
    }
}

/// Recomputes the stored cumulative prefix integrals for `count` emitted
/// segments starting at `out[start_out]`, accumulated outwards in `f64` from
/// `anchor_shifted` so segments near the viewport stay small and accurate.
fn rebase_prefixes(out: &mut [[f32; 4]], start_out: usize, count: usize, anchor_shifted: f64) {
    let mut lo = 0_usize;
    let mut hi = count - 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if f64::from(out[start_out + mid * SEG_LEN][1]) < anchor_shifted {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let anchor_idx = lo;

    let read_seg = |buf: &[[f32; 4]], k: usize| {
        let idx = start_out + k * SEG_LEN;
        (
            f64::from(buf[idx][0]),
            f64::from(buf[idx][1]),
            buf[idx + 1],
            buf[idx + 2],
        )
    };
    let (s_a, e_a, c0_a, c1_a) = read_seg(out, anchor_idx);
    let u = anchor_shifted.clamp(s_a, e_a);
    let frac = if e_a > s_a {
        (u - s_a) / (e_a - s_a)
    } else {
        0.0
    };
    let left_len = u - s_a;
    let right_len = e_a - u;
    let mut left_int = [0.0_f64; 4];
    let mut right_int = [0.0_f64; 4];
    for ch in 0..4 {
        let v0 = f64::from(c0_a[ch]);
        let v1 = f64::from(c1_a[ch]);
        let vu = v0 + (v1 - v0) * frac;
        left_int[ch] = left_len * 0.5 * (v0 + vu);
        right_int[ch] = right_len * 0.5 * (vu + v1);
    }

    let mut back = left_int.map(|v| -v);
    out[start_out + anchor_idx * SEG_LEN + 3] = back.map(clamp_f32);
    for k in (0..anchor_idx).rev() {
        let (s, e, c0, c1) = read_seg(out, k);
        let len = e - s;
        for (ch, slot) in back.iter_mut().enumerate() {
            *slot -= len * 0.5 * (f64::from(c0[ch]) + f64::from(c1[ch]));
        }
        out[start_out + k * SEG_LEN + 3] = back.map(clamp_f32);
    }

    let mut fwd = right_int;
    for k in (anchor_idx + 1)..count {
        out[start_out + k * SEG_LEN + 3] = fwd.map(clamp_f32);
        let (s, e, c0, c1) = read_seg(out, k);
        let len = e - s;
        for (ch, slot) in fwd.iter_mut().enumerate() {
            *slot += len * 0.5 * (f64::from(c0[ch]) + f64::from(c1[ch]));
        }
    }
}

/// Encodes a ramp's baked segments shifted into local coordinates around `t_ref`
/// (and wrapped by whole periods near `t_anchor` when repeating). Cumulative
/// prefix integrals are accumulated in `f64` outwards from the exact anchor
/// position `t_anchor` (wrapped into the period for repeating gradients) so
/// every segment near the viewport keeps small, well-conditioned `f32` prefixes
/// even when earlier stops lie at extreme offsets such as `-1e9`. If the
/// store's remaining vector budget is smaller than the full segment list,
/// decimates uniformly so the gradient still renders cleanly on the GPU.
/// Chooses which whole period index `k` (either `floor` containing `t_anchor`
/// or `round` whose start is nearest `t_anchor`) preserves the most `f32`
/// segments and keeps local stops closest to `t_anchor - t_ref`.
fn choose_repeating_period_k(
    segs: &[BakedSegment],
    p_first: f64,
    p_len: f64,
    t_ref: f64,
    t_anchor: f64,
) -> f64 {
    let k_floor = ((t_anchor - p_first) / p_len).floor();
    let k_round = ((t_anchor - p_first) / p_len).round();
    if !k_floor.is_finite() || !k_round.is_finite() {
        return 0.0;
    }
    if k_round == k_floor || segs.is_empty() {
        return k_round;
    }
    let local_anchor = t_anchor - t_ref;
    let score = |cand: f64| -> (usize, f64) {
        let shift = (-cand).mul_add(-p_len, p_first - t_ref);
        if !shift.is_finite() {
            return (0, f64::INFINITY);
        }
        let mut survived = 0usize;
        let mut dist_sum = 0.0_f64;
        for seg in segs {
            let s_raw = (seg.start - p_first) + shift;
            let e_raw = (seg.end - p_first) + shift;
            if !(e_raw > s_raw && s_raw.is_finite() && e_raw.is_finite()) {
                continue;
            }
            let s_f32 = s_raw.clamp(-SAFE_F32_LIMIT, SAFE_F32_LIMIT) as f32;
            let e_f32 = e_raw.clamp(-SAFE_F32_LIMIT, SAFE_F32_LIMIT) as f32;
            if e_f32 > s_f32 {
                survived += 1;
                let mid = f64::midpoint(s_raw, e_raw);
                dist_sum += (mid - local_anchor).abs();
            }
        }
        (survived, dist_sum)
    };
    let (s_floor, d_floor) = score(k_floor);
    let (s_round, d_round) = score(k_round);
    if s_round > s_floor || (s_round == s_floor && d_round <= d_floor) {
        k_round
    } else {
        k_floor
    }
}

fn pack_segments(
    ramp: &BakedRamp,
    t_ref: f64,
    t_anchor: f64,
    max_segs: usize,
    out: &mut Vec<[f32; 4]>,
) -> (u32, f32, f32, f32, f32) {
    let decimated = (max_segs > 0 && ramp.segments.len() > max_segs)
        .then(|| decimate_segments(&ramp.segments, max_segs));
    let segs: &[BakedSegment] = if max_segs == 0 {
        &[]
    } else {
        decimated.as_deref().unwrap_or(&ramp.segments)
    };

    let (base, first_shift, period_len, has_period) = match ramp.period {
        Some((p_first, p_len)) if p_len > 0.0 && p_len.is_finite() => {
            let k = choose_repeating_period_k(segs, p_first, p_len, t_ref, t_anchor);
            let shifted_first = (-k).mul_add(-p_len, p_first - t_ref);
            if shifted_first.is_finite() && (p_len as f32).is_finite() && (p_len as f32) > 0.0 {
                (p_first, shifted_first, p_len as f32, 1.0_f32)
            } else {
                (t_ref, 0.0, 0.0, 0.0)
            }
        }
        _ => (t_ref, 0.0, 0.0, 0.0),
    };

    if segs.is_empty() {
        let first = clamp_f32((ramp.first - base) + first_shift);
        let last = clamp_f32((ramp.last - base) + first_shift);
        return (0, first, last, period_len, has_period);
    }

    let mut count = 0_u32;
    let start_out = out.len();

    for seg in segs {
        let s_raw = (seg.start - base) + first_shift;
        let e_raw = (seg.end - base) + first_shift;
        if !(e_raw > s_raw && s_raw.is_finite() && e_raw.is_finite()) {
            continue;
        }
        let s_clamped = s_raw.clamp(-SAFE_F32_LIMIT, SAFE_F32_LIMIT);
        let e_clamped = e_raw.clamp(-SAFE_F32_LIMIT, SAFE_F32_LIMIT);
        if e_clamped <= s_clamped {
            continue;
        }
        let (c0, c1) = if s_clamped != s_raw || e_clamped != e_raw {
            let span = e_raw - s_raw;
            (
                lerp4_f64(seg.c0, seg.c1, (s_clamped - s_raw) / span),
                lerp4_f64(seg.c0, seg.c1, (e_clamped - s_raw) / span),
            )
        } else {
            (seg.c0, seg.c1)
        };
        let s_f32 = s_clamped as f32;
        let e_f32 = e_clamped as f32;
        if e_f32 <= s_f32 {
            continue;
        }
        let inv_len = 1.0 / (e_f32 - s_f32);
        out.push([s_f32, e_f32, inv_len, 0.0]);
        out.push(c0);
        out.push(c1);
        out.push([0.0; 4]);
        count += 1;
    }

    if count == 0 {
        let first = clamp_f32((ramp.first - base) + first_shift);
        let last = clamp_f32((ramp.last - base) + first_shift);
        return (0, first, last, period_len, has_period);
    }

    // Rebase cumulative integrals at the local anchor `t_anchor - t_ref`
    // (clamped into `[first, last]` by `rebase_prefixes`). Because `k` already
    // placed the emitted period bordering or spanning `t_anchor - t_ref`, local
    // stops right past `first` rebase near `0` instead of wrapping to `p_len`.
    let anchor_shifted_raw = t_anchor - t_ref;
    let anchor_shifted = if anchor_shifted_raw.is_finite() {
        anchor_shifted_raw
    } else {
        0.0
    };

    let n = count as usize;
    rebase_prefixes(out, start_out, n, anchor_shifted);

    let first = out[start_out][0];
    let last = out[start_out + (n - 1) * SEG_LEN][1];
    (count, first, last, period_len, has_period)
}

/// Uploads (or reuses) a snapshot's sampled region, pre-sampling at display
/// resolution if the sampled grid rect exceeds `max_side`. Returns
/// `(key, snap_k, snap_off)`.
#[allow(clippy::too_many_arguments)]
fn prepare_snapshot(
    snapshots: &mut HashMap<SnapshotKey, SnapshotEntry>,
    snapshots_drawn: &mut HashSet<SnapshotKey>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    raster: &Arc<SnapshotRaster>,
    box_origin_dev: [f64; 2],
    box_size: iced_core::Size,
    scale: f64,
    shown: [i32; 4],
    ref_px: [f64; 2],
    max_side: u32,
) -> (SnapshotKey, [f32; 2], [f32; 2]) {
    let grid = raster.grid(scale as f32);
    let rect = grid.texels_for(shown, box_origin_dev, scale as f32, box_size);
    let src_w = (rect[2] - rect[0]).max(1);
    let src_h = (rect[3] - rect[1]).max(1);
    let limit = max_side.max(1);
    let direct = src_w <= limit && src_h <= limit;

    let (key, tex_w, tex_h) = if direct {
        (
            SnapshotKey::Grid {
                id: raster.id,
                rect,
            },
            src_w,
            src_h,
        )
    } else {
        let shown_w = u32::try_from((shown[2] - shown[0]).max(1)).unwrap_or(1);
        let shown_h = u32::try_from((shown[3] - shown[1]).max(1)).unwrap_or(1);
        let tex_w = shown_w.min(limit).max(1);
        let tex_h = shown_h.min(limit).max(1);
        let key = SnapshotKey::Sampled {
            id: raster.id,
            shown,
            origin_bits: [box_origin_dev[0].to_bits(), box_origin_dev[1].to_bits()],
            box_bits: [box_size.width.to_bits(), box_size.height.to_bits()],
            scale_bits: (scale as f32).to_bits(),
            dims: [tex_w, tex_h],
        };
        (key, tex_w, tex_h)
    };

    let needs_upload = !snapshots
        .get(&key)
        .is_some_and(|entry| Arc::ptr_eq(&entry.grid, &grid));
    if needs_upload {
        let (texture, view) = snapshot_texture(device, tex_w, tex_h);
        let halves: Vec<u16> = if direct {
            grid.half_bits(rect)
        } else {
            grid.half_bits_sampled(shown, box_origin_dev, scale as f32, box_size, tex_w, tex_h)
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&halves),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(tex_w * 8),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: tex_w,
                height: tex_h,
                depth_or_array_layers: 1,
            },
        );
        let _ = snapshots.insert(
            key,
            SnapshotEntry {
                grid: Arc::clone(&grid),
                _texture: texture,
                view,
            },
        );
    }
    let _ = snapshots_drawn.insert(key);

    let (snap_k, snap_off) = if direct {
        let k_grid = [
            f64::from(grid.extent[0]) / f64::from(box_size.width) / scale,
            f64::from(grid.extent[1]) / f64::from(box_size.height) / scale,
        ];
        (
            [k_grid[0] as f32, k_grid[1] as f32],
            [
                ((ref_px[0] - box_origin_dev[0]) * k_grid[0] - 0.5 - f64::from(rect[0])) as f32,
                ((ref_px[1] - box_origin_dev[1]) * k_grid[1] - 0.5 - f64::from(rect[1])) as f32,
            ],
        )
    } else {
        let shown_w = f64::from((shown[2] - shown[0]).max(1));
        let shown_h = f64::from((shown[3] - shown[1]).max(1));
        let sx = shown_w / f64::from(tex_w);
        let sy = shown_h / f64::from(tex_h);
        (
            [(1.0 / sx) as f32, (1.0 / sy) as f32],
            [
                ((ref_px[0] - f64::from(shown[0])) / sx - 0.5) as f32,
                ((ref_px[1] - f64::from(shown[1])) / sy - 0.5) as f32,
            ],
        )
    };
    (key, snap_k, snap_off)
}

/// Encodes the shader's target-format flag bits (`2` = sRGB-encoded linear
/// conversion in shader, `4` = direct 8-bit unorm quantisation in shader).
fn target_format_flags(format: wgpu::TextureFormat) -> u32 {
    if iced_graphics::color::GAMMA_CORRECTION && format.is_srgb() {
        2
    } else if matches!(
        format,
        wgpu::TextureFormat::Rgba8Unorm
            | wgpu::TextureFormat::Bgra8Unorm
            | wgpu::TextureFormat::Rgba8UnormSrgb
            | wgpu::TextureFormat::Bgra8UnormSrgb
    ) {
        4
    } else {
        0
    }
}

impl Primitive for GradientPrimitive {
    type Pipeline = GradientPipeline;

    #[allow(clippy::too_many_lines)]
    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        let slot = pipeline.prepared.len();
        pipeline.prepared.push(None);
        self.slot.store(slot, Ordering::Relaxed);

        if !self.paint.drawable() {
            return;
        }
        let sf = f64::from(viewport.scale_factor());
        let k = if self.logical.width > 0.0 {
            f64::from(bounds.width) / f64::from(self.logical.width)
        } else {
            1.0
        };
        let scale = sf * k;
        if !(scale.is_finite() && scale > 0.0) {
            return;
        }
        let offset = [
            (f64::from(bounds.x) - f64::from(self.logical.x) * k) * sf,
            (f64::from(bounds.y) - f64::from(self.logical.y) * k) * sf,
        ];
        if !offset.iter().all(|v| v.is_finite()) {
            return;
        }

        let shape_f64 = map_rect_f64(self.paint.shape(), scale, offset);
        let box_f64 = map_rect_f64(self.paint.gradient_box(), scale, offset);
        let rect_f64 = [
            shape_f64[0].max(box_f64[0]),
            shape_f64[1].max(box_f64[1]),
            shape_f64[2].min(box_f64[2]),
            shape_f64[3].min(box_f64[3]),
        ];
        if !(rect_f64[2] > rect_f64[0] && rect_f64[3] > rect_f64[1]) {
            return;
        }

        let target = viewport.physical_size();
        if target.width == 0 || target.height == 0 {
            return;
        }
        let screen = [
            0,
            0,
            i32::try_from(target.width).unwrap_or(i32::MAX),
            i32::try_from(target.height).unwrap_or(i32::MAX),
        ];
        let mut pixels = f64_rect_to_pixels(rect_f64);
        if let Some(visible) = self.paint.visible() {
            if !(visible.width > 0.0 && visible.height > 0.0) {
                return;
            }
            let Some(clipped) = intersect(
                pixels,
                f64_rect_to_pixels(map_rect_f64(visible, scale, offset)),
            ) else {
                return;
            };
            pixels = clipped;
        }
        let Some(shown) = intersect(pixels, screen) else {
            return;
        };

        pipeline.adopt(device, &self.settings, &self.counters);
        let Some(shaded) = &mut pipeline.shaded else {
            return;
        };

        // Subtract the visible painted-rect centre in f64 so all GPU coordinates stay small.
        let ref_px = [
            f64::midpoint(f64::from(shown[0]), f64::from(shown[2])).floor(),
            f64::midpoint(f64::from(shown[1]), f64::from(shown[3])).floor(),
        ];
        let inv_scale = 1.0 / scale;
        let box_origin_dev = [box_f64[0], box_f64[1]];
        let ref_box = [
            (ref_px[0] - box_origin_dev[0]) * inv_scale,
            (ref_px[1] - box_origin_dev[1]) * inv_scale,
        ];
        let half_vp_px = 0.5 * f64::from((shown[2] - shown[0]).max(shown[3] - shown[1]));

        let terms = self.paint.terms();
        let term_count = terms.len().min(MAX_TERMS);
        if term_count == 0 {
            return;
        }

        // Check store capacity before building headers/segments.
        let remaining = shaded.store.remaining(device);
        let header_vecs = term_count * TERM_HEADER_LEN;
        if remaining < header_vecs {
            log::warn!(
                "Gradient store limit ({remaining} vectors) too small for {term_count} term headers; skipping draw"
            );
            return;
        }
        let seg_budget_per_term = (remaining - header_vecs) / (term_count * SEG_LEN);

        let mut headers = Vec::with_capacity(header_vecs);
        let mut seg_buf = Vec::new();
        let mut bound_snapshot_key: Option<SnapshotKey> = None;
        let max_snap_side = device
            .limits()
            .max_texture_dimension_2d
            .min(self.settings.gradient_snapshot_side.unwrap_or(u32::MAX));

        let header_base = shaded.store.shadow.len();
        let segs_start_in_store = header_base + header_vecs;

        for (weight, term) in terms.iter().take(term_count) {
            match term {
                PaintTerm::Gradient(resolved) => {
                    let ramp = resolved.baked_ramp();
                    if ramp.empty || ramp.solid.is_some() {
                        let fill = ramp.solid.unwrap_or([0.0; 4]);
                        headers.push([3.0, 0.0, 0.0, *weight]);
                        headers.push([0.0; 4]);
                        headers.push([0.0; 4]);
                        headers.push(fill);
                        headers.push(fill);
                        headers.push(fill);
                        continue;
                    }
                    let (kind, geom, t_ref, t_anchor, degrade_solid) = match ramp.geometry {
                        BakedGeometry::Solid => (3.0_f32, [0.0; 4], 0.0, 0.0, Some(ramp.before)),
                        BakedGeometry::Linear { start, direction } => {
                            let t_ref = (ref_box[0] - start[0]) * direction[0]
                                + (ref_box[1] - start[1]) * direction[1];
                            if t_ref.is_finite() {
                                (
                                    0.0,
                                    [direction[0] as f32, direction[1] as f32, 0.0, 0.0],
                                    t_ref,
                                    t_ref,
                                    None,
                                )
                            } else {
                                let fallback = if ramp.period.is_some() {
                                    ramp.period_avg
                                } else if t_ref.is_sign_negative() {
                                    ramp.before
                                } else {
                                    ramp.after
                                };
                                (3.0, [0.0; 4], 0.0, 0.0, Some(fallback))
                            }
                        }
                        BakedGeometry::Radial { centre, ratio } => {
                            let dx = ref_box[0] - centre[0];
                            let dy = (ref_box[1] - centre[1]) * ratio;
                            let r_ref = dx.hypot(dy);
                            let half_vp = half_vp_px * inv_scale * ratio.max(1.0);
                            if !r_ref.is_finite() || !ratio.is_finite() || ratio <= 0.0 {
                                let fallback = if ramp.period.is_some() {
                                    ramp.period_avg
                                } else {
                                    ramp.after
                                };
                                (3.0, [0.0; 4], 0.0, 0.0, Some(fallback))
                            } else if r_ref > 4096.0 * inv_scale * ratio.max(1.0)
                                && half_vp * half_vp / (2.0 * r_ref) < 0.02 * inv_scale
                            {
                                // Ultra-distant radial: locally tangent linear field in f64!
                                (
                                    0.0,
                                    [(dx / r_ref) as f32, (dy / r_ref * ratio) as f32, 0.0, 0.0],
                                    r_ref,
                                    r_ref,
                                    None,
                                )
                            } else {
                                (
                                    1.0,
                                    [
                                        clamp_f32(ref_box[0] - centre[0]),
                                        clamp_f32(ref_box[1] - centre[1]),
                                        clamp_f32(ratio),
                                        0.0,
                                    ],
                                    0.0,
                                    r_ref,
                                    None,
                                )
                            }
                        }
                        BakedGeometry::ZeroWidth { centre_x } => {
                            let dx = ref_box[0] - centre_x;
                            let half_vp = half_vp_px * inv_scale;
                            if !dx.is_finite() {
                                let fallback = if ramp.period.is_some() {
                                    ramp.period_avg
                                } else {
                                    ramp.after
                                };
                                (3.0, [0.0; 4], 0.0, 0.0, Some(fallback))
                            } else if dx.abs() > 4096.0 * inv_scale + half_vp {
                                (
                                    0.0,
                                    [dx.signum() as f32, 0.0, 0.0, 0.0],
                                    dx.abs(),
                                    dx.abs(),
                                    None,
                                )
                            } else {
                                (2.0, [clamp_f32(dx), 0.0, 0.0, 0.0], 0.0, dx.abs(), None)
                            }
                        }
                        BakedGeometry::Conic { centre, from } => {
                            let rx = ref_box[0] - centre[0];
                            let ry = ref_box[1] - centre[1];
                            let r_ref = rx.hypot(ry);
                            if r_ref.is_finite() {
                                let cscale = if r_ref > 1e6 { 1.0 / r_ref } else { 1.0 };
                                (
                                    4.0,
                                    [
                                        (rx * cscale) as f32,
                                        (ry * cscale) as f32,
                                        from as f32,
                                        cscale as f32,
                                    ],
                                    0.0,
                                    conic_anchor(rx, ry, from),
                                    None,
                                )
                            } else {
                                (3.0, [0.0; 4], 0.0, 0.0, Some(ramp.period_avg))
                            }
                        }
                    };

                    if let Some(fill) = degrade_solid {
                        headers.push([3.0, 0.0, 0.0, *weight]);
                        headers.push([0.0; 4]);
                        headers.push([0.0; 4]);
                        headers.push(fill);
                        headers.push(fill);
                        headers.push(fill);
                        continue;
                    }

                    let seg_offset = segs_start_in_store + seg_buf.len();
                    let (seg_count, first, last, period_len, has_period) =
                        pack_segments(ramp, t_ref, t_anchor, seg_budget_per_term, &mut seg_buf);
                    headers.push([kind, seg_count as f32, seg_offset as f32, *weight]);
                    headers.push(geom);
                    headers.push([first, last, period_len, has_period]);
                    headers.push(ramp.before);
                    headers.push(ramp.after);
                    headers.push(ramp.period_avg);
                }
                PaintTerm::Snapshot(raster) => {
                    let (snap_key, snap_k, snap_off) = prepare_snapshot(
                        &mut pipeline.snapshots,
                        &mut pipeline.snapshots_drawn,
                        device,
                        queue,
                        raster,
                        box_origin_dev,
                        self.paint.gradient_box().size(),
                        scale,
                        shown,
                        ref_px,
                        max_snap_side,
                    );
                    bound_snapshot_key = Some(snap_key);

                    headers.push([5.0, 0.0, 0.0, *weight]);
                    headers.push([snap_k[0], snap_k[1], snap_off[0], snap_off[1]]);
                    headers.push([0.0; 4]);
                    headers.push([0.0; 4]);
                    headers.push([0.0; 4]);
                    headers.push([0.0; 4]);
                }
            }
        }

        let mut payload = headers;
        payload.extend_from_slice(&seg_buf);
        let Some(term_headers_offset) =
            shaded
                .store
                .push(device, queue, &pipeline.blue_noise.1, &payload)
        else {
            return;
        };

        let radii = geometry::normalise_radii(
            self.paint.shape().width,
            self.paint.shape().height,
            [
                self.paint.corners().top_left,
                self.paint.corners().top_right,
                self.paint.corners().bottom_right,
                self.paint.corners().bottom_left,
            ]
            .map(|v| [v.x, v.y]),
        )
        .map(|r| r.map(|v| clamp_f32(f64::from(v) * scale)));
        let has_corners = radii.iter().any(|r| r[0] > 0.0 && r[1] > 0.0);

        let anchor = [
            dither_phase(box_origin_dev[0]) as f32,
            dither_phase(box_origin_dev[1]) as f32,
        ];
        let mut flags = target_format_flags(pipeline.format);
        if self.paint.dither() {
            flags |= 1;
        }
        if has_corners {
            flags |= 8;
        }

        let params = Params {
            quad: [
                shown[0] as f32,
                shown[1] as f32,
                shown[2] as f32,
                shown[3] as f32,
            ],
            ref_scale_opacity: [
                ref_px[0] as f32,
                ref_px[1] as f32,
                inv_scale as f32,
                self.paint.opacity().min(1.0),
            ],
            target_anchor: [
                2.0 / target.width as f32,
                2.0 / target.height as f32,
                anchor[0],
                anchor[1],
            ],
            rect: [
                clamp_f32(rect_f64[0] - ref_px[0]),
                clamp_f32(rect_f64[1] - ref_px[1]),
                clamp_f32(rect_f64[2] - ref_px[0]),
                clamp_f32(rect_f64[3] - ref_px[1]),
            ],
            corners_rect: [
                clamp_f32(shape_f64[0] - ref_px[0]),
                clamp_f32(shape_f64[1] - ref_px[1]),
                clamp_f32(shape_f64[2] - ref_px[0]),
                clamp_f32(shape_f64[3] - ref_px[1]),
            ],
            radii01: [radii[0][0], radii[0][1], radii[1][0], radii[1][1]],
            radii23: [radii[2][0], radii[2][1], radii[3][0], radii[3][1]],
            info: [term_count as u32, term_headers_offset, flags, 0],
        };

        let dynamic_offset = pipeline.uniforms.push(
            device,
            queue,
            &pipeline.params_layout,
            &pipeline.no_snapshot.1,
            &params,
        );
        let snapshot_group = bound_snapshot_key.and_then(|key| {
            pipeline.snapshots.get(&key).map(|entry| {
                params_bind_group(
                    device,
                    &pipeline.params_layout,
                    &pipeline.uniforms.buffer,
                    &entry.view,
                )
            })
        });

        pipeline.prepared[slot] = Some(PreparedDraw {
            dynamic_offset,
            target_size: (target.width as f32, target.height as f32),
            snapshot_group,
        });
    }

    /// Draws the gradient directly inside iced's active render pass using
    /// hardware `PREMULTIPLIED_ALPHA_BLENDING` and a tight quad covering only
    /// the visible painted shape bounds.
    fn draw(&self, pipeline: &Self::Pipeline, render_pass: &mut wgpu::RenderPass<'_>) -> bool {
        let slot = self.slot.load(Ordering::Relaxed);
        let Some(prepared) = pipeline.prepared.get(slot).and_then(Option::as_ref) else {
            return true;
        };
        let Some(shaded) = &pipeline.shaded else {
            return true;
        };
        render_pass.set_viewport(
            0.0,
            0.0,
            prepared.target_size.0,
            prepared.target_size.1,
            0.0,
            1.0,
        );
        render_pass.set_pipeline(&shaded.pipeline);
        let group0 = prepared
            .snapshot_group
            .as_ref()
            .unwrap_or(&pipeline.uniforms.default_group);
        render_pass.set_bind_group(0, group0, &[prepared.dynamic_offset]);
        render_pass.set_bind_group(1, &shaded.store.group, &[]);
        render_pass.draw(0..6, 0..1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(texture: bool) -> (naga::Module, naga::valid::ModuleInfo) {
        let src = shader_source(texture);
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(module) => module,
            Err(error) => panic!("{}", error.emit_to_string(&src)),
        };
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&src)));
        (module, info)
    }

    #[test]
    fn static_shader_validates_with_buffer_and_texture_stores_under_empty_capabilities() {
        for texture in [false, true] {
            let (module, _) = validate(texture);
            let mut layouter = naga::proc::Layouter::default();
            layouter.update(module.to_ctx()).unwrap();
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some("Params"))
                .expect("Params struct present");
            let naga::TypeInner::Struct { span, .. } = ty.inner else {
                panic!("Params is a struct");
            };
            assert_eq!(u64::from(span), PARAMS_SIZE);
        }
    }

    #[test]
    fn gradient_primitive_uses_hardware_blending_in_iceds_render_pass() {
        let source = include_str!("gpu.rs");
        let (code, _) = source.split_once("#[cfg(test)]").expect("test module");
        let (_, impl_block) = code
            .split_once("impl Primitive for GradientPrimitive")
            .expect("GradientPrimitive implements Primitive");
        assert!(
            impl_block.contains("fn draw("),
            "GradientPrimitive must implement Primitive::draw"
        );
        assert!(
            !impl_block.contains("fn render("),
            "GradientPrimitive must not break render passes with Primitive::render"
        );
    }

    #[test]
    fn static_shader_is_lean_and_compact() {
        let code_lines = SHADER_TEMPLATE
            .lines()
            .filter(|l| {
                let t = l.trim();
                !t.is_empty() && !t.starts_with("//")
            })
            .count();
        assert!(
            code_lines <= 475,
            "gradient.wgsl should stay ultra-lean: {code_lines} non-comment lines"
        );
        // Verify SPIR-V instruction count is tiny compared to the old 76,653-instruction shader.
        let (module, info) = validate(false);
        let words =
            naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
                .expect("SPIR-V emission");
        assert!(
            words.len() < 15_000,
            "SPIR-V module should be compact: {} words",
            words.len()
        );
    }

    #[test]
    fn snapshot_key_separates_multi_rect_draws() {
        let a = SnapshotKey::Grid {
            id: 7,
            rect: [0, 0, 64, 64],
        };
        let b = SnapshotKey::Grid {
            id: 7,
            rect: [64, 0, 128, 64],
        };
        assert_ne!(a, b);
    }

    #[test]
    fn target_flags_and_baked_ramp_follow_gamma_correction() {
        use iced_animate::gradient::{Encoding, Gradient, Side};
        use iced_core::{Color, Size};

        let expected_encoding = if iced_graphics::color::GAMMA_CORRECTION {
            assert_eq!(crate::CACHE_FORMAT, wgpu::TextureFormat::Rgba8UnormSrgb);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Rgba8UnormSrgb), 2);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Bgra8UnormSrgb), 2);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Rgba8Unorm), 4);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Bgra8Unorm), 4);
            Encoding::Linear
        } else {
            assert_eq!(crate::CACHE_FORMAT, wgpu::TextureFormat::Rgba8Unorm);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Rgba8Unorm), 4);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Bgra8Unorm), 4);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Rgba8UnormSrgb), 4);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Bgra8UnormSrgb), 4);
            Encoding::Srgb
        };
        assert_eq!(target_format_flags(wgpu::TextureFormat::Rgb10a2Unorm), 0);
        assert_eq!(target_format_flags(wgpu::TextureFormat::Rgba16Float), 0);

        let resolved = Gradient::linear(Side::Right)
            .stop(Color::from_rgb8(128, 128, 128))
            .resolve_for(Size::new(16.0, 16.0), expected_encoding)
            .unwrap();
        let ramp = resolved.baked_ramp();
        let fill = ramp.solid.unwrap_or(ramp.before);
        assert_eq!(ramp.before, fill);
        assert_eq!(ramp.after, fill);
        let want = if iced_graphics::color::GAMMA_CORRECTION {
            iced_animate::dither::srgb_decoded()[128]
        } else {
            128.0 / 255.0
        };
        for (ch, &val) in fill[..3].iter().enumerate() {
            assert!(
                (val - want).abs() < 1e-6,
                "channel {ch}: got {val}, want {want}",
            );
        }
        assert_eq!(fill[3], 1.0);
    }

    fn make_ramp(segments: Vec<BakedSegment>, period: Option<(f64, f64)>) -> BakedRamp {
        let first = segments.first().map_or(0.0, |s| s.start);
        let last = segments.last().map_or(0.0, |s| s.end);
        BakedRamp {
            geometry: BakedGeometry::Linear {
                start: [0.0, 0.0],
                direction: [1.0, 0.0],
            },
            first,
            last,
            before: segments.first().map_or([0.0; 4], |s| s.c0),
            after: segments.last().map_or([0.0; 4], |s| s.c1),
            period,
            period_avg: [0.0; 4],
            segments,
            solid: None,
            empty: false,
        }
    }

    fn build_baked_segments(specs: &[(f64, f64, [f32; 4], [f32; 4])]) -> Vec<BakedSegment> {
        let mut running = [0.0_f64; 4];
        let mut out = Vec::with_capacity(specs.len());
        for &(start, end, c0, c1) in specs {
            out.push(BakedSegment {
                start,
                end,
                c0,
                c1,
                prefix: running,
            });
            let len = end - start;
            for (ch, slot) in running.iter_mut().enumerate() {
                *slot += len * 0.5 * (f64::from(c0[ch]) + f64::from(c1[ch]));
            }
        }
        out
    }

    #[test]
    fn pack_segments_rebases_prefix_at_anchor_past_leading_extreme_stop() {
        // Leading segment spans `[-1e9, 48.0]`, followed by tightly spaced
        // opaque red/black segments across `[48.0, 96.0]`. Anchor is `48.0`.
        let mut specs = vec![(
            -1e9_f64,
            48.0_f64,
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
        )];
        for i in 0..240_u32 {
            let s = 48.0 + f64::from(i) * 0.2;
            let e = s + 0.2;
            let c0 = if i % 2 == 0 {
                [0.0, 0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0, 1.0]
            };
            let c1 = if i % 2 == 0 {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            };
            specs.push((s, e, c0, c1));
        }
        let ramp = make_ramp(build_baked_segments(&specs), None);
        let mut out = Vec::new();
        let (count, _, _, _, has_period) = pack_segments(&ramp, 48.0, 48.0, 1024, &mut out);
        assert_eq!(count, 241);
        assert_eq!(has_period, 0.0);

        // Segment 1 starts right at the anchor (`48.0` -> shifted `0.0`), so
        // its rebased prefix must be 0 instead of ~1e9.
        let p1 = out[SEG_LEN + 3];
        assert!(
            p1.iter().all(|v| v.abs() < 1e-4),
            "prefix at anchor should be ~0, got {p1:?}"
        );
        // Any range spanning > 8 tightly packed segments near x = 60 (`k = 60..75`)
        // must preserve alpha integral accurately without f32 cancellation.
        let p_lo = out[61 * SEG_LEN + 3];
        let p_hi = out[75 * SEG_LEN + 3];
        let alpha_sum = p_hi[3] - p_lo[3];
        let expected = 14.0 * 0.2;
        assert!(
            (alpha_sum - expected).abs() < 1e-4,
            "alpha integral over 14 segments: got {alpha_sum}, expected {expected}"
        );
    }

    #[test]
    fn pack_segments_rebases_repeating_decimated_and_clamped_ramps() {
        // 1. Repeating ramp with a huge leading segment and dense stops near
        //    the wrapped anchor (`t_anchor = 2e9 + 1e9 + 10.0`).
        let mut rep_specs = vec![(0.0, 1e9, [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0])];
        for i in 0..40_u32 {
            let s = 1e9 + f64::from(i) * 0.5;
            rep_specs.push((s, s + 0.5, [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]));
        }
        let p_len = 1e9 + 20.0;
        let rep_ramp = make_ramp(build_baked_segments(&rep_specs), Some((0.0, p_len)));
        let mut rep_out = Vec::new();
        let t_anchor = 2.0 * p_len + 1e9 + 10.0;
        let (rep_count, _, _, _, has_period) =
            pack_segments(&rep_ramp, t_anchor, t_anchor, 1024, &mut rep_out);
        assert_eq!(rep_count, 41);
        assert_eq!(has_period, 1.0);
        // Near the wrapped anchor (`k = 15..30`), prefixes must stay small and exact.
        let p_lo = rep_out[15 * SEG_LEN + 3];
        let p_hi = rep_out[30 * SEG_LEN + 3];
        assert!(
            p_lo[3].abs() < 20.0 && p_hi[3].abs() < 20.0,
            "repeating prefixes near anchor must stay small: lo={p_lo:?}, hi={p_hi:?}"
        );
        let diff = p_hi[3] - p_lo[3];
        assert!(
            (diff - 7.5).abs() < 1e-4,
            "repeating alpha integral: got {diff}, expected 7.5"
        );

        // 2. Decimated ramp (`max_segs = 10` on 41 segments).
        let mut dec_out = Vec::new();
        let (dec_count, _, _, _, _) =
            pack_segments(&rep_ramp, t_anchor, t_anchor, 10, &mut dec_out);
        assert!(dec_count > 1 && dec_count <= 10);
        let last_k = dec_count as usize - 1;
        let last_p = dec_out[last_k * SEG_LEN + 3];
        assert!(
            last_p[3].abs() < 100.0,
            "decimated prefix near anchor must stay small: {last_p:?}"
        );

        // 3. Clamped ramp: leading stop at `-1e30` gets clamped to `-SAFE_F32_LIMIT`
        //    (`-1e15`), where naive forward f64 accumulation would lose small
        //    segments near `0.0`. Outward accumulation from anchor must preserve
        //    full precision for segments around `t_anchor = 50.0`.
        let mut clamp_specs = vec![(-1e30_f64, 50.0, [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0])];
        for i in 0..30_u32 {
            let s = 50.0 + f64::from(i) * 0.1;
            clamp_specs.push((s, s + 0.1, [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]));
        }
        let clamp_ramp = make_ramp(build_baked_segments(&clamp_specs), None);
        let mut clamp_out = Vec::new();
        let (clamp_count, _, _, _, _) =
            pack_segments(&clamp_ramp, 50.0, 50.0, 1024, &mut clamp_out);
        assert_eq!(clamp_count, 31);
        let c_lo = clamp_out[5 * SEG_LEN + 3];
        let c_hi = clamp_out[25 * SEG_LEN + 3];
        let c_diff = c_hi[3] - c_lo[3];
        assert!(
            (c_diff - 2.0).abs() < 1e-4,
            "clamped alpha integral near anchor: got {c_diff}, expected 2.0 (lo={c_lo:?}, hi={c_hi:?})"
        );
    }

    #[test]
    fn conic_anchor_matches_wgsl_angle_convention() {
        assert!((conic_anchor(0.0, -10.0, 0.0) - 0.0).abs() < 1e-9);
        assert!((conic_anchor(10.0, 0.0, 0.0) - 90.0).abs() < 1e-9);
        assert!((conic_anchor(0.0, 10.0, 0.0) - 180.0).abs() < 1e-9);
        assert!((conic_anchor(-10.0, 0.0, 0.0) - 270.0).abs() < 1e-9);
        assert!((conic_anchor(10.0, 0.0, 30.0) - 60.0).abs() < 1e-9);
        assert!((conic_anchor(0.0, -10.0, 30.0) - 330.0).abs() < 1e-9);
        assert!((conic_anchor(0.0, 0.0, 45.0) - 180.0).abs() < 1e-9);
    }

    #[test]
    fn pack_segments_preserves_local_stops_and_small_prefixes_for_large_period_near_seam() {
        // Issue #4: red@52, green@56, blue@60, blue@52+1e8 (period = 1e8).
        let specs = [
            (52.0, 56.0, [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]),
            (56.0, 60.0, [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]),
            (60.0, 52.0 + 1e8, [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]),
        ];
        let ramp = make_ramp(build_baked_segments(&specs), Some((52.0, 1e8)));

        // 96×4 widget: t_ref = t_anchor = 48.0 (4px before p_first = 52.0).
        // Must pick k = 0 (not -1), preserving all 3 segments at [4, 8, 12]
        // and rebasing prefixes near 0 (NOT at 1e8!).
        let mut out_96 = Vec::new();
        let (count_96, first_96, _, period_96, has_period_96) =
            pack_segments(&ramp, 48.0, 48.0, 1024, &mut out_96);
        assert_eq!(count_96, 3);
        assert_eq!(has_period_96, 1.0);
        assert!((first_96 - 4.0).abs() < 1e-4, "first_96={first_96}");
        assert!((period_96 - 1e8_f32).abs() < 1.0);
        assert_eq!(out_96[0][0], 4.0);
        assert_eq!(out_96[0][1], 8.0);
        assert_eq!(out_96[SEG_LEN][0], 8.0);
        assert_eq!(out_96[SEG_LEN][1], 12.0);
        assert!(
            out_96[3][3].abs() < 1e-4 && out_96[SEG_LEN + 3][3].abs() < 10.0,
            "local prefixes on 96×4 must stay near 0: p0={:?} p1={:?}",
            out_96[3],
            out_96[SEG_LEN + 3]
        );

        // 128×4 widget: t_ref = t_anchor = 64.0 (12px past p_first = 52.0).
        let mut out_128 = Vec::new();
        let (count_128, first_128, _, _, has_period_128) =
            pack_segments(&ramp, 64.0, 64.0, 1024, &mut out_128);
        assert_eq!(count_128, 3);
        assert_eq!(has_period_128, 1.0);
        assert!((first_128 - (-12.0)).abs() < 1e-4, "first_128={first_128}");
        assert_eq!(out_128[0][0], -12.0);
        assert_eq!(out_128[0][1], -8.0);
        assert_eq!(out_128[SEG_LEN][0], -8.0);
        assert_eq!(out_128[SEG_LEN][1], -4.0);
        assert!(
            out_128[3][3].abs() < 20.0 && out_128[2 * SEG_LEN + 3][3].abs() < 20.0,
            "local prefixes on 128×4 must stay near 0"
        );
    }
}
