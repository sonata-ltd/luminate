//! The GPU gradient pipeline: each draw's terms packed by [`ramp`] and
//! evaluated by `shader/gradient.wgsl`, the same arithmetic the software
//! backend runs.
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

use iced_animate::__internal::geometry;
use iced_animate::gradient::Encoding;
use iced_core::{Rectangle, Transformation};
use iced_graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};

use super::ramp::{self, SEG_LEN, TERM_HEADER_LEN};
use super::{GradientPaint, PaintTerm, SnapshotRaster, dither_phase_in_grid, intersect};

/// Initial segment store capacity in `vec4<f32>` vectors.
const INITIAL_STORE_CAPACITY: u32 = 1024;

/// Threshold above which an under-utilised store shrinks in `trim()`.
const SHRINK_STORE_THRESHOLD: u32 = 65_536;

/// Consecutive lightly-used frames before shrinking an oversized store/uniform pool.
const SHRINK_IDLE_FRAMES: u32 = 4;

/// Safe coordinate clamp in `f64` before narrowing to `f32` for WGSL.
const SAFE_F32_LIMIT: f64 = 1e35;

/// The encoding the ramps are baked in: `iced_wgpu`'s (linear light with
/// `GAMMA_CORRECTION`, sRGB under `iced/web-colors`).
fn encoding() -> Encoding {
    if iced_graphics::color::GAMMA_CORRECTION {
        Encoding::Linear
    } else {
        Encoding::Srgb
    }
}

/// The gradient shader.
pub(crate) const SHADER: &str = include_str!("../shader/gradient.wgsl");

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
    /// Local transformation scale factor (`transformation.scale_factor()`).
    local_scale: f64,
    /// Local transformation translation (`transformation.translation()`).
    local_translation: [f64; 2],
    /// Recording grid offset in whole device pixels (`[0, 0]` outside
    /// `record_in_grid`).
    grid: [i32; 2],
    /// Slot index assigned during `prepare()`.
    slot: AtomicUsize,
    settings: crate::diagnostics::GpuSettings,
    counters: crate::diagnostics::GpuCounters,
    llvmpipe_gl: bool,
}

impl GradientPrimitive {
    /// Creates a gradient primitive for `paint` drawn under `transformation`
    /// in a recording grid whose origin is `grid` whole device pixels.
    pub(crate) fn new(
        paint: &GradientPaint,
        transformation: Transformation,
        grid: (i32, i32),
    ) -> Self {
        let t = transformation.translation();
        Self {
            paint: paint.clone(),
            local_scale: f64::from(transformation.scale_factor()),
            local_translation: [f64::from(t.x), f64::from(t.y)],
            grid: [grid.0, grid.1],
            slot: AtomicUsize::new(usize::MAX),
            settings: crate::diagnostics::settings().gpu,
            counters: crate::diagnostics::gpu(),
            llvmpipe_gl: false,
        }
    }

    pub(crate) fn llvmpipe_gl(mut self, llvmpipe_gl: bool) -> Self {
        self.llvmpipe_gl = llvmpipe_gl;
        self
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

/// The per-frame storage buffer of term headers and segments: grown as a
/// frame needs, shrunk after a few frames of light use.
struct Store {
    simulated: u64,
    counters: crate::diagnostics::GpuCounters,
    layout: wgpu::BindGroupLayout,
    capacity: u32,
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    shadow: Vec<[f32; 4]>,
    peak: u32,
    idle_frames: u32,
}

impl Store {
    fn new(
        device: &wgpu::Device,
        blue_noise: &wgpu::TextureView,
        simulated: u64,
        counters: crate::diagnostics::GpuCounters,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache gradient store layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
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
        let (buffer, group) = Self::allocate(
            device,
            &layout,
            blue_noise,
            INITIAL_STORE_CAPACITY,
            &counters,
        );
        Self {
            simulated,
            counters,
            layout,
            capacity: INITIAL_STORE_CAPACITY,
            buffer,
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
        capacity: u32,
        counters: &crate::diagnostics::Gpu,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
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
        (buffer, group)
    }

    fn limit(&self, device: &wgpu::Device) -> u64 {
        (u64::from(device.limits().max_storage_buffer_binding_size) / 16).min(self.simulated)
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
            let (buffer, group) =
                Self::allocate(device, &self.layout, blue_noise, capacity, &self.counters);
            self.buffer = buffer;
            self.group = group;
            self.capacity = capacity;
            self.write(queue, 0, self.shadow.len());
        } else {
            self.write(queue, start, end);
        }
        u32::try_from(start).ok()
    }

    fn write(&self, queue: &wgpu::Queue, start: usize, end: usize) {
        if end > start {
            queue.write_buffer(
                &self.buffer,
                start as u64 * 16,
                bytemuck::cast_slice(&self.shadow[start..end]),
            );
        }
    }

    fn trim(&mut self, device: &wgpu::Device, blue_noise: &wgpu::TextureView) {
        if self.capacity > SHRINK_STORE_THRESHOLD && self.peak.saturating_mul(4) < self.capacity {
            self.idle_frames += 1;
            if self.idle_frames >= SHRINK_IDLE_FRAMES {
                let target = self.peak.max(INITIAL_STORE_CAPACITY).next_power_of_two();
                let (buffer, group) =
                    Self::allocate(device, &self.layout, blue_noise, target, &self.counters);
                self.buffer = buffer;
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
    llvmpipe_gl: bool,
}

impl GradientPipeline {
    fn adopt(
        &mut self,
        device: &wgpu::Device,
        settings: &crate::diagnostics::GpuSettings,
        counters: &crate::diagnostics::GpuCounters,
    ) {
        let simulated = settings.gradient_store_limit.unwrap_or(u64::MAX);
        if let Some(shaded) = &mut self.shaded {
            shaded.store.simulated = simulated;
            crate::diagnostics::adopt_gpu(&mut shaded.store.counters, counters);
            return;
        }
        let store = Store::new(device, &self.blue_noise.1, simulated, counters.clone());
        let pipeline = build_pipeline(device, &self.params_layout, &store.layout, self.format);
        self.shaded = Some(Shaded { pipeline, store });
    }
}

fn build_pipeline(
    device: &wgpu::Device,
    params_layout: &wgpu::BindGroupLayout,
    store_layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("iced_texture_cache gradient"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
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
        &iced_animate::__internal::dither::BLUE_NOISE,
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
            llvmpipe_gl: false,
        }
    }

    fn trim(&mut self) {
        if !self.prepared.is_empty() && self.llvmpipe_gl {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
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
    encoding: Encoding,
    box_origin_dev: [f64; 2],
    box_size: iced_core::Size,
    scale: f64,
    shown: [i32; 4],
    ref_px: [f64; 2],
    max_side: u32,
) -> (SnapshotKey, [f32; 2], [f32; 2]) {
    let grid = raster.grid(scale as f32, encoding);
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
        _bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        pipeline.llvmpipe_gl = self.llvmpipe_gl;
        let slot = pipeline.prepared.len();
        pipeline.prepared.push(None);
        self.slot.store(slot, Ordering::Relaxed);

        if !self.paint.drawable() {
            return;
        }
        let sf = f64::from(viewport.scale_factor());
        let scale = sf * self.local_scale;
        if !(scale.is_finite() && scale > 0.0) {
            return;
        }
        let world_offset = [
            self.local_translation[0] * sf,
            self.local_translation[1] * sf,
        ];
        if !world_offset.iter().all(|v| v.is_finite()) {
            return;
        }

        let shift = |r: [f64; 4]| {
            let gx = f64::from(self.grid[0]);
            let gy = f64::from(self.grid[1]);
            [r[0] - gx, r[1] - gy, r[2] - gx, r[3] - gy]
        };
        let world_shape_f64 = map_rect_f64(self.paint.shape(), scale, world_offset);
        let world_box_f64 = map_rect_f64(self.paint.gradient_box(), scale, world_offset);
        let shape_f64 = shift(world_shape_f64);
        let box_f64 = shift(world_box_f64);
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
                f64_rect_to_pixels(shift(map_rect_f64(visible, scale, world_offset))),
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
        let terms = self.paint.terms();
        let term_count = terms.len();
        if term_count == 0 {
            return;
        }
        let Ok(term_count_u32) = u32::try_from(term_count) else {
            log::warn!(
                "Gradient term count ({term_count}) exceeds shader u32 limit; skipping draw"
            );
            return;
        };

        // Check store capacity before building headers/segments.
        let remaining = shaded.store.remaining(device);
        let Some(header_vecs) = term_count.checked_mul(TERM_HEADER_LEN) else {
            log::warn!(
                "Gradient term count ({term_count}) overflows header storage; skipping draw"
            );
            return;
        };
        if remaining < header_vecs {
            log::warn!(
                "Gradient store limit ({remaining} vectors) too small for {term_count} term headers; skipping draw"
            );
            return;
        }
        let seg_budget_per_term = term_count
            .checked_mul(SEG_LEN)
            .map_or(0, |stride| (remaining - header_vecs) / stride);

        let mut bound_snapshot_key: Option<SnapshotKey> = None;
        let max_snap_side = device
            .limits()
            .max_texture_dimension_2d
            .min(self.settings.gradient_snapshot_side.unwrap_or(u32::MAX));

        let encoding = encoding();
        let window = ramp::Window { reference: ref_box };
        let mut store = ramp::Store::with_terms(term_count);
        let base = shaded.store.shadow.len();
        for (weight, term) in terms.iter() {
            match term {
                PaintTerm::Gradient(resolved) => store.push_ramp(
                    resolved.baked_ramp(encoding),
                    *weight,
                    &window,
                    seg_budget_per_term,
                    base,
                ),
                PaintTerm::Snapshot(raster) => {
                    let (snap_key, snap_k, snap_off) = prepare_snapshot(
                        &mut pipeline.snapshots,
                        &mut pipeline.snapshots_drawn,
                        device,
                        queue,
                        raster,
                        encoding,
                        box_origin_dev,
                        self.paint.gradient_box().size(),
                        scale,
                        shown,
                        ref_px,
                        max_snap_side,
                    );
                    bound_snapshot_key = Some(snap_key);
                    store.push_snapshot(*weight, snap_k, snap_off);
                }
            }
        }

        let Some(term_headers_offset) =
            shaded
                .store
                .push(device, queue, &pipeline.blue_noise.1, &store.data)
        else {
            return;
        };
        debug_assert_eq!(term_headers_offset as usize, base);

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
            dither_phase_in_grid(world_box_f64[0], self.grid[0]) as f32,
            dither_phase_in_grid(world_box_f64[1], self.grid[1]) as f32,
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
            info: [term_count_u32, term_headers_offset, flags, 0],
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

    fn validate() -> (naga::Module, naga::valid::ModuleInfo) {
        let src = SHADER;
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(module) => module,
            Err(error) => panic!("{}", error.emit_to_string(src)),
        };
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(src)));
        (module, info)
    }

    #[test]
    fn the_shader_validates_under_empty_capabilities() {
        let (module, _) = validate();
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
        let code_lines = SHADER
            .lines()
            .filter(|l| {
                let t = l.trim();
                !t.is_empty() && !t.starts_with("//")
            })
            .count();
        // 490: the adaptive refinements (16 trapezoid strips where 4 bend,
        // 16×16 at arc pixels under a fine period) cost 15 lines.
        assert!(
            code_lines <= 490,
            "gradient.wgsl should stay ultra-lean: {code_lines} non-comment lines"
        );
        let (module, info) = validate();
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
        use iced_animate::gradient::{Gradient, Side};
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
        assert_eq!(encoding(), expected_encoding);
        assert_eq!(target_format_flags(wgpu::TextureFormat::Rgb10a2Unorm), 0);
        assert_eq!(target_format_flags(wgpu::TextureFormat::Rgba16Float), 0);

        let resolved = Gradient::linear(Side::Right)
            .stop(Color::from_rgb8(128, 128, 128))
            .resolve(Size::new(16.0, 16.0))
            .unwrap();
        let ramp = resolved.baked_ramp(expected_encoding);
        let fill = ramp.solid.unwrap_or(ramp.before);
        assert_eq!(ramp.before, fill);
        assert_eq!(ramp.after, fill);
        let want = if iced_graphics::color::GAMMA_CORRECTION {
            iced_animate::__internal::dither::srgb_decoded()[128]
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
}
