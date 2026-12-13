//! GPU box-shadow pipeline: packs each draw's spread-adjusted shadow terms into
//! a per-frame dynamic storage buffer and evaluates `shader/shadow.wgsl` inside
//! iced's active render pass with hardware `PREMULTIPLIED_ALPHA_BLENDING`.

use std::sync::atomic::{AtomicUsize, Ordering};

use iced_animate::shadow::BLUR_OUTSET_SIGMAS;
use iced_core::{Color, Rectangle};
use iced_graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};

use crate::gradient::{dither_phase, intersect};

use super::{
    ShadowMode, ShadowPaint, border_radii_f64, clamp_f32, f64_rect_to_pixels, map_rect_f64,
    paint_bounds_f64, relative_border_box, spread_term_shape,
};

/// Initial shadow-term storage capacity (number of [`ShadowTerm`] entries).
const INITIAL_TERM_CAPACITY: u32 = 64;

/// Threshold above which an under-utilised term buffer shrinks in `trim()`.
const SHRINK_TERM_THRESHOLD: u32 = 4096;

/// Consecutive lightly-used frames before shrinking oversized buffers.
const SHRINK_IDLE_FRAMES: u32 = 4;

const FLAG_DITHER: u32 = 1;
const FLAG_BORDER_CORNERS: u32 = 8;
const FLAG_INSET: u32 = 16;
const FLAG_HOLLOW: u32 = 32;

const TERM_COLLAPSED: u32 = 1;
const TERM_SHARP: u32 = 2;
const TERM_SQUARE: u32 = 4;

/// Minimum interior hole area (in device pixels) to emit a 4-quad hollow frame
/// instead of a single quad.
const MIN_HOLLOW_HOLE_PIXELS: i64 = 4096;

/// The box-shadow shader.
pub(crate) const SHADER: &str = include_str!("../shader/shadow.wgsl");

/// Per-draw uniform parameters (`128` bytes, aligned to dynamic uniform stride).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// Tight quad in device pixels: `[left, top, right, bottom]`.
    quad: [f32; 4],
    /// Conservative opaque/empty inner hole in device pixels when
    /// `FLAG_HOLLOW` is set: `[left, top, right, bottom]`.
    hole: [f32; 4],
    /// `[ref_x, ref_y, 2.0 / target_w, 2.0 / target_h]`.
    ref_target: [f32; 4],
    /// Border box relative to `ref`: `[left, top, right, bottom]`.
    border_rect: [f32; 4],
    /// Border box radii in device pixels: `[tl.x, tl.y, tr.x, tr.y]`.
    border_r01: [f32; 4],
    /// Border box radii in device pixels: `[br.x, br.y, bl.x, bl.y]`.
    border_r23: [f32; 4],
    /// `[dither_anchor_x, dither_anchor_y, 0.0, 0.0]`.
    anchor_pad: [f32; 4],
    /// `[term_count, term_base, flags, 0]`.
    info: [u32; 4],
}

const PARAMS_SIZE: u64 = std::mem::size_of::<Params>() as u64;
const _: () = assert!(PARAMS_SIZE == 128);

/// One shadow term in the per-frame storage buffer (`80` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowTerm {
    /// Spread-adjusted shape rect relative to `ref`: `[left, top, right, bottom]`.
    rect: [f32; 4],
    /// Spread-adjusted radii in device pixels: `[tl.x, tl.y, tr.x, tr.y]`.
    r01: [f32; 4],
    /// Spread-adjusted radii in device pixels: `[br.x, br.y, bl.x, bl.y]`.
    r23: [f32; 4],
    /// Unpremultiplied `[r, g, b, a]` in the target's blending space (linear
    /// when `GAMMA_CORRECTION` is enabled, encoded sRGB under `web-colors`).
    color: [f32; 4],
    /// Gaussian standard deviation in device pixels.
    sigma: f32,
    /// `TERM_*` bit flags.
    flags: u32,
    _pad0: u32,
    _pad1: u32,
}

const TERM_SIZE: u64 = std::mem::size_of::<ShadowTerm>() as u64;
const _: () = assert!(TERM_SIZE == 80);

/// Converts a CSS shadow colour into the target's blending space: linear light
/// when [`iced_graphics::color::GAMMA_CORRECTION`] is `true`, encoded sRGB
/// when `iced/web-colors` is enabled.
fn term_color(color: Color) -> [f32; 4] {
    if iced_graphics::color::GAMMA_CORRECTION {
        [
            crate::effect::srgb_to_linear(color.r),
            crate::effect::srgb_to_linear(color.g),
            crate::effect::srgb_to_linear(color.b),
            color.a,
        ]
    } else {
        [color.r, color.g, color.b, color.a]
    }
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

/// Maximum number of [`ShadowTerm`] entries that fit inside the device's
/// `max_storage_buffer_binding_size` limit.
fn max_term_capacity(max_storage_buffer_binding_size: u32) -> u32 {
    u32::try_from(u64::from(max_storage_buffer_binding_size) / TERM_SIZE).unwrap_or(u32::MAX)
}

/// Whether `limits` allow creating and binding the GPU shadow term storage
/// buffer (at least one storage buffer per shader stage and room for at least
/// one [`ShadowTerm`]).
fn shaded_supported(limits: &wgpu::Limits) -> bool {
    limits.max_storage_buffers_per_shader_stage > 0
        && max_term_capacity(limits.max_storage_buffer_binding_size) > 0
}

/// Initial term buffer capacity, capped so the allocation never exceeds `limit`.
fn initial_term_capacity(limit: u32) -> u32 {
    INITIAL_TERM_CAPACITY.min(limit)
}

/// Grown term buffer capacity for `needed` entries, doubling from `current`
/// while capping cleanly at `limit`. Returns `None` when `needed > limit`.
fn grown_term_capacity(current: u32, needed: u32, limit: u32) -> Option<u32> {
    if needed > limit {
        return None;
    }
    let mut capacity = current.max(initial_term_capacity(limit)).min(limit);
    while capacity < needed {
        let doubled = capacity.saturating_mul(2);
        if doubled >= limit {
            capacity = limit;
            break;
        }
        capacity = doubled;
    }
    Some(capacity)
}

/// Shrunk term buffer capacity in `trim()`, capped cleanly at `limit`.
fn trimmed_term_capacity(peak: u32, limit: u32) -> u32 {
    let base = peak.max(initial_term_capacity(limit)).min(limit);
    base.checked_next_power_of_two()
        .map_or(limit, |pow2| pow2.min(limit))
}

/// One GPU box-shadow draw primitive.
#[derive(Debug)]
pub(crate) struct ShadowPrimitive {
    paint: ShadowPaint,
    /// Logical bounds handed to iced before its transformation.
    logical: Rectangle,
    /// Slot index assigned during `prepare()`.
    slot: AtomicUsize,
    llvmpipe_gl: bool,
}

impl ShadowPrimitive {
    /// Creates a shadow primitive for `paint` at `logical`.
    pub(crate) fn new(paint: &ShadowPaint, logical: Rectangle) -> Self {
        Self {
            paint: paint.clone(),
            logical,
            slot: AtomicUsize::new(usize::MAX),
            llvmpipe_gl: false,
        }
    }

    pub(crate) fn llvmpipe_gl(mut self, llvmpipe_gl: bool) -> Self {
        self.llvmpipe_gl = llvmpipe_gl;
        self
    }
}

struct PreparedDraw {
    dynamic_offset: u32,
    target_size: (f32, f32),
    vertex_count: u32,
}

/// Converts a floating-point `[l, t, r, b]` interior rectangle into a
/// conservative integer pixel rectangle strictly inside `shown`.
fn clamp_hole_to_shown(bounds: [f64; 4], shown: [i32; 4]) -> Option<[i32; 4]> {
    if !bounds.iter().all(|v| v.is_finite()) {
        return None;
    }
    let to_i32 = |v: f64| v.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    let hl = to_i32(bounds[0].ceil()).max(shown[0]);
    let ht = to_i32(bounds[1].ceil()).max(shown[1]);
    let hr = to_i32(bounds[2].floor()).min(shown[2]);
    let hb = to_i32(bounds[3].floor()).min(shown[3]);
    (hl < hr && ht < hb).then_some([hl, ht, hr, hb])
}

/// Area of a pixel rectangle `[l, t, r, b]`.
fn hole_area(h: [i32; 4]) -> i64 {
    (i64::from(h[2]) - i64::from(h[0])).max(0) * (i64::from(h[3]) - i64::from(h[1])).max(0)
}

/// Largest conservative integer-pixel rectangle inside `shown` where every
/// pixel square `[x, x + 1] × [y, y + 1]` is guaranteed to lie wholly inside
/// the rounded rectangle `(rect, radii)` (`rounded_rect_coverage == 1.0`).
///
/// Tests horizontal-inset, vertical-inset, and 45°-diagonal-inset inscribed
/// rectangles and returns the candidate with greatest area.
fn inscribed_rounded_hole(
    rect: [f64; 4],
    radii: [[f64; 2]; 4],
    shown: [i32; 4],
) -> Option<[i32; 4]> {
    const EPS: f64 = 1e-4;
    // Strictly larger than `1 - 1/√2 ≈ 0.29289322` so every corner of the
    // inscribed rectangle lies strictly inside each quarter-ellipse.
    const DIAG_INSET: f64 = 0.293;

    let [l, t, r, b] = rect;
    let max_l_rx = radii[0][0].max(radii[3][0]).max(0.0);
    let max_r_rx = radii[1][0].max(radii[2][0]).max(0.0);
    let max_t_ry = radii[0][1].max(radii[1][1]).max(0.0);
    let max_b_ry = radii[2][1].max(radii[3][1]).max(0.0);

    let candidates = [
        // Horizontal inset clear of all four corners.
        [l + max_l_rx + EPS, t + EPS, r - max_r_rx - EPS, b - EPS],
        // Vertical inset clear of all four corners.
        [l + EPS, t + max_t_ry + EPS, r - EPS, b - max_b_ry - EPS],
        // 45°-diagonal inset clear of all four corner ellipses.
        [
            l + max_l_rx * DIAG_INSET + EPS,
            t + max_t_ry * DIAG_INSET + EPS,
            r - max_r_rx * DIAG_INSET - EPS,
            b - max_b_ry * DIAG_INSET - EPS,
        ],
    ];

    let mut best: Option<[i32; 4]> = None;
    let mut best_area = 0_i64;
    for cand in candidates {
        if let Some(h) = clamp_hole_to_shown(cand, shown) {
            let area = hole_area(h);
            if area > best_area {
                best_area = area;
                best = Some(h);
            }
        }
    }
    best
}

/// Computes a conservative integer-pixel interior hole inside `shown` where
/// every inset shadow term is guaranteed to evaluate `rounded_rect_shadow == 1.0`
/// (hence `a_shadow == 0.0` and `fs_main` discards).
fn compute_inset_hole(terms: &[ShadowTerm], ref_px: [f64; 2], shown: [i32; 4]) -> Option<[i32; 4]> {
    let mut acc = shown;
    for term in terms {
        if (term.flags & TERM_COLLAPSED) != 0 || !term.sigma.is_finite() || term.sigma > 1e35 {
            return None;
        }
        let rect_dev = [
            ref_px[0] + f64::from(term.rect[0]),
            ref_px[1] + f64::from(term.rect[1]),
            ref_px[0] + f64::from(term.rect[2]),
            ref_px[1] + f64::from(term.rect[3]),
        ];
        let term_hole = if (term.flags & TERM_SHARP) != 0 {
            let radii = [
                [f64::from(term.r01[0]), f64::from(term.r01[1])],
                [f64::from(term.r01[2]), f64::from(term.r01[3])],
                [f64::from(term.r23[0]), f64::from(term.r23[1])],
                [f64::from(term.r23[2]), f64::from(term.r23[3])],
            ];
            inscribed_rounded_hole(rect_dev, radii, acc)?
        } else {
            let reach = 0.5 + f64::from(BLUR_OUTSET_SIGMAS) * f64::from(term.sigma);
            let active_rx = |rx: f32, ry: f32| -> f64 {
                if rx > 1e-4 && ry > 1e-4 {
                    f64::from(rx)
                } else {
                    0.0
                }
            };
            let max_l_rx =
                active_rx(term.r01[0], term.r01[1]).max(active_rx(term.r23[2], term.r23[3]));
            let max_r_rx =
                active_rx(term.r01[2], term.r01[3]).max(active_rx(term.r23[0], term.r23[1]));
            // `+ 1.0` safety margin ensures every pixel centre `x + 0.5 - ref_x`
            // strictly satisfies `px >= l + max_l_rx + reach` in `f32`.
            let margin = 1.0;
            clamp_hole_to_shown(
                [
                    rect_dev[0] + max_l_rx + reach + margin,
                    rect_dev[1] + reach + margin,
                    rect_dev[2] - max_r_rx - reach - margin,
                    rect_dev[3] - reach - margin,
                ],
                acc,
            )?
        };
        acc = intersect(acc, term_hole)?;
    }
    (hole_area(acc) >= MIN_HOLLOW_HOLE_PIXELS).then_some(acc)
}

/// Growable/shrinkable dynamic uniform buffer for per-draw [`Params`].
struct UniformPool {
    stride: u64,
    capacity: usize,
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    shadow: Vec<u8>,
    used: usize,
    peak: usize,
    idle_frames: u32,
}

impl UniformPool {
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let align = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(16);
        let stride = PARAMS_SIZE.div_ceil(align) * align;
        let capacity = 16;
        let (buffer, group) = Self::allocate(device, layout, stride, capacity);
        Self {
            stride,
            capacity,
            buffer,
            group,
            shadow: Vec::new(),
            used: 0,
            peak: 0,
            idle_frames: 0,
        }
    }

    fn allocate(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        stride: u64,
        capacity: usize,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache shadow params"),
            size: stride * capacity as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache shadow params"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(PARAMS_SIZE),
                }),
            }],
        });
        (buffer, group)
    }

    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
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
            let (buffer, group) = Self::allocate(device, layout, self.stride, new_cap);
            self.buffer = buffer;
            self.group = group;
            self.capacity = new_cap;
            queue.write_buffer(&self.buffer, 0, &self.shadow[..self.used * stride_usize]);
        } else {
            queue.write_buffer(&self.buffer, byte_offset as u64, bytes);
        }
        u32::try_from(byte_offset).unwrap_or(u32::MAX)
    }

    fn trim(&mut self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout) {
        if self.capacity > 256 && self.peak * 4 < self.capacity {
            self.idle_frames += 1;
            if self.idle_frames >= SHRINK_IDLE_FRAMES {
                let target = self.peak.next_power_of_two().max(64);
                let (buffer, group) = Self::allocate(device, layout, self.stride, target);
                self.buffer = buffer;
                self.group = group;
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

/// Per-frame dynamic storage buffer of [`ShadowTerm`]s.
struct TermStore {
    layout: wgpu::BindGroupLayout,
    capacity: u32,
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    shadow: Vec<ShadowTerm>,
    peak: u32,
    idle_frames: u32,
}

impl TermStore {
    fn new(device: &wgpu::Device, blue_noise: &wgpu::TextureView) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache shadow store layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(TERM_SIZE),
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
        let limit = max_term_capacity(device.limits().max_storage_buffer_binding_size);
        let initial = initial_term_capacity(limit);
        let (buffer, group) = Self::allocate(device, &layout, blue_noise, initial);
        Self {
            layout,
            capacity: initial,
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
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache shadow store"),
            size: u64::from(capacity) * TERM_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache shadow store"),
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

    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        blue_noise: &wgpu::TextureView,
        terms: &[ShadowTerm],
    ) -> Option<u32> {
        let limit = max_term_capacity(device.limits().max_storage_buffer_binding_size);
        let start = self.shadow.len();
        let end = start.checked_add(terms.len())?;
        let end_u32 = u32::try_from(end).ok()?;
        if end_u32 > limit {
            return None;
        }
        let needed = end_u32.max(1);
        if needed > self.capacity {
            let capacity = grown_term_capacity(self.capacity, needed, limit)?;
            self.shadow.extend_from_slice(terms);
            self.peak = self.peak.max(needed);
            let (buffer, group) = Self::allocate(device, &self.layout, blue_noise, capacity);
            self.buffer = buffer;
            self.group = group;
            self.capacity = capacity;
            queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&self.shadow));
        } else {
            self.shadow.extend_from_slice(terms);
            self.peak = self.peak.max(needed);
            if end > start {
                queue.write_buffer(
                    &self.buffer,
                    start as u64 * TERM_SIZE,
                    bytemuck::cast_slice(&self.shadow[start..end]),
                );
            }
        }
        u32::try_from(start).ok()
    }

    fn trim(&mut self, device: &wgpu::Device, blue_noise: &wgpu::TextureView) {
        if self.capacity > SHRINK_TERM_THRESHOLD && self.peak.saturating_mul(4) < self.capacity {
            self.idle_frames += 1;
            if self.idle_frames >= SHRINK_IDLE_FRAMES {
                let limit = max_term_capacity(device.limits().max_storage_buffer_binding_size);
                let target = trimmed_term_capacity(self.peak, limit);
                if target > 0 {
                    let (buffer, group) = Self::allocate(device, &self.layout, blue_noise, target);
                    self.buffer = buffer;
                    self.group = group;
                    self.capacity = target;
                    self.shadow.clear();
                    self.shadow.shrink_to(target as usize);
                }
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
    store: TermStore,
}

/// Shared GPU box-shadow pipeline stored in `iced_wgpu`'s primitive storage.
pub(crate) struct ShadowPipeline {
    device: wgpu::Device,
    format: wgpu::TextureFormat,
    params_layout: wgpu::BindGroupLayout,
    blue_noise: (wgpu::Texture, wgpu::TextureView),
    uniforms: UniformPool,
    shaded: Option<Shaded>,
    prepared: Vec<Option<PreparedDraw>>,
    llvmpipe_gl: bool,
}

impl ShadowPipeline {
    fn ensure_shaded(&mut self, device: &wgpu::Device) -> Option<&mut Shaded> {
        if !shaded_supported(&device.limits()) {
            return None;
        }
        Some(self.shaded.get_or_insert_with(|| {
            let store = TermStore::new(device, &self.blue_noise.1);
            let pipeline = build_pipeline(device, &self.params_layout, &store.layout, self.format);
            Shaded { pipeline, store }
        }))
    }
}

fn build_pipeline(
    device: &wgpu::Device,
    params_layout: &wgpu::BindGroupLayout,
    store_layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("iced_texture_cache shadow"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("iced_texture_cache shadow"),
        bind_group_layouts: &[params_layout, store_layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iced_texture_cache shadow"),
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
        label: Some("iced_texture_cache shadow blue noise"),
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

impl Pipeline for ShadowPipeline {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache shadow params"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(PARAMS_SIZE),
                },
                count: None,
            }],
        });
        let blue_noise = blue_noise_texture(device, queue);
        let uniforms = UniformPool::new(device, &params_layout);
        Self {
            device: device.clone(),
            format,
            params_layout,
            blue_noise,
            uniforms,
            shaded: None,
            prepared: Vec::new(),
            llvmpipe_gl: false,
        }
    }

    fn trim(&mut self) {
        if !self.prepared.is_empty() && self.llvmpipe_gl {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        self.prepared.clear();
        self.uniforms.trim(&self.device, &self.params_layout);
        if let Some(shaded) = &mut self.shaded {
            shaded.store.trim(&self.device, &self.blue_noise.1);
        }
    }
}

impl Primitive for ShadowPrimitive {
    type Pipeline = ShadowPipeline;

    #[allow(clippy::too_many_lines)]
    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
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

        let border_f64 = map_rect_f64(self.paint.border_box(), scale, offset);
        if !(border_f64[2] > border_f64[0] && border_f64[3] > border_f64[1]) {
            return;
        }
        let Some(bounds_f64) =
            paint_bounds_f64(self.paint.shadows(), border_f64, scale, self.paint.mode())
        else {
            return;
        };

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
        let mut pixels = f64_rect_to_pixels(bounds_f64);
        if let Some(clip) = self.paint.clip() {
            if !(clip.width > 0.0 && clip.height > 0.0) {
                return;
            }
            let Some(clipped) = intersect(
                pixels,
                f64_rect_to_pixels(map_rect_f64(clip, scale, offset)),
            ) else {
                return;
            };
            pixels = clipped;
        }
        let Some(shown) = intersect(pixels, screen) else {
            return;
        };

        // Subtract the visible painted-rect centre in f64 so all GPU
        // coordinates stay small even for far-translated boxes.
        let ref_px = [
            f64::midpoint(f64::from(shown[0]), f64::from(shown[2])).floor(),
            f64::midpoint(f64::from(shown[1]), f64::from(shown[3])).floor(),
        ];

        let border_radii_f64 = border_radii_f64(border_f64, self.paint.corners(), scale);
        let (border_rel_f64, border_rel) =
            relative_border_box(border_f64, border_radii_f64, ref_px);
        let border_radii = border_rel.radii;
        let border_has_corners = border_radii.iter().any(|r| r[0] > 0.0 && r[1] > 0.0);

        let is_inset = self.paint.mode() == ShadowMode::Inset;
        let mut terms = Vec::new();
        // Reverse CSS front-to-back order so the shader accumulates back-to-front.
        for s in self.paint.shadows().shadows().iter().rev() {
            if s.is_inset() != is_inset || s.is_invisible() {
                continue;
            }
            let sigma_dev = clamp_f32(f64::from(s.sigma()) * scale);
            let color = term_color(s.color());
            match spread_term_shape(border_rel_f64, border_radii_f64, s, scale, is_inset) {
                None if !is_inset => {}
                None => terms.push(ShadowTerm {
                    rect: [0.0; 4],
                    r01: [0.0; 4],
                    r23: [0.0; 4],
                    color,
                    sigma: 0.0,
                    flags: TERM_COLLAPSED,
                    _pad0: 0,
                    _pad1: 0,
                }),
                Some(shape) => {
                    let mut tflags = 0u32;
                    if sigma_dev.is_nan() || sigma_dev <= 1e-4 {
                        tflags |= TERM_SHARP;
                    }
                    if shape.radii.iter().all(|r| r[0].min(r[1]) <= 1e-4) {
                        tflags |= TERM_SQUARE;
                    }
                    terms.push(ShadowTerm {
                        rect: shape.rect,
                        r01: [
                            shape.radii[0][0],
                            shape.radii[0][1],
                            shape.radii[1][0],
                            shape.radii[1][1],
                        ],
                        r23: [
                            shape.radii[2][0],
                            shape.radii[2][1],
                            shape.radii[3][0],
                            shape.radii[3][1],
                        ],
                        color,
                        sigma: sigma_dev,
                        flags: tflags,
                        _pad0: 0,
                        _pad1: 0,
                    });
                }
            }
        }
        if terms.is_empty() {
            return;
        }
        let Ok(term_count) = u32::try_from(terms.len()) else {
            return;
        };

        if pipeline.ensure_shaded(device).is_none() {
            log::warn!(
                "GPU limits do not support shadow term storage buffers; skipping box-shadow draw"
            );
            return;
        }
        let Some(shaded) = &mut pipeline.shaded else {
            return;
        };
        let Some(term_base) = shaded
            .store
            .push(device, queue, &pipeline.blue_noise.1, &terms)
        else {
            log::warn!(
                "Shadow store limit exceeded for {term_count} terms; skipping box-shadow draw"
            );
            return;
        };

        let hole = if is_inset {
            compute_inset_hole(&terms, ref_px, shown)
        } else {
            inscribed_rounded_hole(border_f64, border_radii_f64, shown)
                .filter(|&h| hole_area(h) >= MIN_HOLLOW_HOLE_PIXELS)
        };

        let anchor = [
            dither_phase(border_f64[0]) as f32,
            dither_phase(border_f64[1]) as f32,
        ];
        let mut flags = target_format_flags(pipeline.format);
        if self.paint.dither() {
            flags |= FLAG_DITHER;
        }
        if border_has_corners {
            flags |= FLAG_BORDER_CORNERS;
        }
        if is_inset {
            flags |= FLAG_INSET;
        }
        let (hole_f32, vertex_count) = match hole {
            Some(h) => {
                flags |= FLAG_HOLLOW;
                ([h[0] as f32, h[1] as f32, h[2] as f32, h[3] as f32], 24)
            }
            None => ([0.0; 4], 6),
        };

        let params = Params {
            quad: [
                shown[0] as f32,
                shown[1] as f32,
                shown[2] as f32,
                shown[3] as f32,
            ],
            hole: hole_f32,
            ref_target: [
                ref_px[0] as f32,
                ref_px[1] as f32,
                2.0 / target.width as f32,
                2.0 / target.height as f32,
            ],
            border_rect: border_rel.rect,
            border_r01: [
                border_radii[0][0],
                border_radii[0][1],
                border_radii[1][0],
                border_radii[1][1],
            ],
            border_r23: [
                border_radii[2][0],
                border_radii[2][1],
                border_radii[3][0],
                border_radii[3][1],
            ],
            anchor_pad: [anchor[0], anchor[1], 0.0, 0.0],
            info: [term_count, term_base, flags, 0],
        };

        let dynamic_offset =
            pipeline
                .uniforms
                .push(device, queue, &pipeline.params_layout, &params);

        pipeline.prepared[slot] = Some(PreparedDraw {
            dynamic_offset,
            target_size: (target.width as f32, target.height as f32),
            vertex_count,
        });
    }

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
        render_pass.set_bind_group(0, &pipeline.uniforms.group, &[prepared.dynamic_offset]);
        render_pass.set_bind_group(1, &shaded.store.group, &[]);
        render_pass.draw(0..prepared.vertex_count, 0..1);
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
        for (name, expected_size) in [("Params", PARAMS_SIZE), ("ShadowTerm", TERM_SIZE)] {
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("{name} struct present"));
            let naga::TypeInner::Struct { span, .. } = ty.inner else {
                panic!("{name} is a struct");
            };
            assert_eq!(u64::from(span), expected_size, "{name} layout mismatch");
        }
    }

    #[test]
    fn shadow_primitive_uses_hardware_blending_in_iceds_render_pass() {
        let source = include_str!("gpu.rs");
        let (code, _) = source.split_once("#[cfg(test)]").expect("test module");
        let (_, impl_block) = code
            .split_once("impl Primitive for ShadowPrimitive")
            .expect("ShadowPrimitive implements Primitive");
        assert!(
            impl_block.contains("fn draw("),
            "ShadowPrimitive must implement Primitive::draw"
        );
        assert!(
            !impl_block.contains("fn render("),
            "ShadowPrimitive must not break render passes with Primitive::render"
        );
    }

    #[test]
    fn target_flags_and_term_color_follow_gamma_correction() {
        let mid_gray = Color::from_rgba8(128, 128, 128, 0.5);
        let c = term_color(mid_gray);
        assert_eq!(c[3], 0.5);
        if iced_graphics::color::GAMMA_CORRECTION {
            assert_eq!(target_format_flags(wgpu::TextureFormat::Rgba8UnormSrgb), 2);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Bgra8UnormSrgb), 2);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Rgba8Unorm), 4);
            let want = crate::effect::srgb_to_linear(128.0 / 255.0);
            for &val in &c[..3] {
                assert!((val - want).abs() < 1e-6);
            }
        } else {
            assert_eq!(target_format_flags(wgpu::TextureFormat::Rgba8Unorm), 4);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Bgra8Unorm), 4);
            assert_eq!(target_format_flags(wgpu::TextureFormat::Rgba8UnormSrgb), 4);
            let want = 128.0 / 255.0;
            for &val in &c[..3] {
                assert!((val - want).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn s4_term_store_capacity_math_never_exceeds_binding_limit() {
        for binding_bytes in [1024_u32, 8000, 128 * 1024 * 1024] {
            let limit = max_term_capacity(binding_bytes);
            assert!(u64::from(limit) * TERM_SIZE <= u64::from(binding_bytes));
            let init = initial_term_capacity(limit);
            assert!(init <= limit);
            assert!(u64::from(init) * TERM_SIZE <= u64::from(binding_bytes));

            let half_plus_one = (limit / 2).saturating_add(1).min(limit);
            let grown = grown_term_capacity(init.min(half_plus_one), half_plus_one, limit)
                .expect("needed <= limit must succeed");
            assert!(grown >= half_plus_one && grown <= limit);
            assert!(u64::from(grown) * TERM_SIZE <= u64::from(binding_bytes));

            let at_limit = grown_term_capacity(init, limit, limit).expect("needed == limit");
            assert_eq!(at_limit, limit);
            assert!(grown_term_capacity(init, limit.saturating_add(1), limit).is_none());

            let trimmed = trimmed_term_capacity(half_plus_one, limit);
            assert!(trimmed <= limit);
            assert!(u64::from(trimmed) * TERM_SIZE <= u64::from(binding_bytes));
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn s4_term_store_respects_non_power_of_two_binding_limit() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = iced_test::futures::futures::executor::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        )
        .expect("GPU adapter");

        // Test both:
        // 1) limit = 1024 / 80 = 12 (< INITIAL_TERM_CAPACITY = 64):
        //    pushing 9..=12 terms must never create a buffer > 1024 bytes.
        // 2) limit = 8000 / 80 = 100 (> INITIAL_TERM_CAPACITY = 64, non-power-of-two):
        //    pushing 65..=100 terms must cap capacity at 100 instead of doubling to 128!
        for binding_limit in [1024_u32, 8000_u32] {
            let mut limits = wgpu::Limits::downlevel_defaults();
            limits.max_storage_buffer_binding_size = binding_limit;
            let (device, queue) = iced_test::futures::futures::executor::block_on(
                adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("s4 test device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::default(),
                    trace: wgpu::Trace::Off,
                }),
            )
            .expect("request device with reduced max_storage_buffer_binding_size");

            let (_tex, blue_noise) = blue_noise_texture(&device, &queue);
            let mut store = TermStore::new(&device, &blue_noise);
            assert!(
                u64::from(store.capacity) * TERM_SIZE <= u64::from(binding_limit),
                "initial TermStore capacity {} ({} bytes) exceeds limit {binding_limit}",
                store.capacity,
                u64::from(store.capacity) * TERM_SIZE
            );

            let max_terms = (u64::from(binding_limit) / TERM_SIZE) as usize;
            let term = ShadowTerm {
                rect: [0.0; 4],
                r01: [0.0; 4],
                r23: [0.0; 4],
                color: [0.0, 0.0, 0.0, 1.0],
                sigma: 1.0,
                flags: 0,
                _pad0: 0,
                _pad1: 0,
            };
            // Push one by one up to max_terms (crossing power-of-two boundaries).
            for i in 0..max_terms {
                let base = store
                    .push(&device, &queue, &blue_noise, std::slice::from_ref(&term))
                    .unwrap_or_else(|| {
                        panic!(
                            "pushing term {i}/{max_terms} under limit {binding_limit} must succeed"
                        )
                    });
                assert_eq!(base as usize, i);
                assert!(
                    u64::from(store.capacity) * TERM_SIZE <= u64::from(binding_limit),
                    "grown TermStore capacity {} exceeds limit {binding_limit}",
                    store.capacity
                );
            }
            // Pushing one more past limit cleanly returns None.
            assert!(
                store
                    .push(&device, &queue, &blue_noise, std::slice::from_ref(&term))
                    .is_none()
            );
        }
    }

    #[test]
    fn r3_zero_term_capacity_never_exceeds_binding_limit() {
        for binding_bytes in [0_u32, 64] {
            let limit = max_term_capacity(binding_bytes);
            assert_eq!(
                limit, 0,
                "binding_bytes={binding_bytes} cannot fit one term"
            );
            let init = initial_term_capacity(limit);
            assert_eq!(
                init, 0,
                "initial_term_capacity(0) must be 0 so allocation never exceeds {binding_bytes}"
            );
            assert!(
                u64::from(init) * TERM_SIZE <= u64::from(binding_bytes),
                "initial allocation {} exceeds {binding_bytes}",
                u64::from(init) * TERM_SIZE
            );
            assert!(grown_term_capacity(0, 1, limit).is_none());
            assert_eq!(grown_term_capacity(0, 0, limit), Some(0));
            assert_eq!(trimmed_term_capacity(0, limit), 0);

            let mut limits = wgpu::Limits::downlevel_defaults();
            limits.max_storage_buffer_binding_size = binding_bytes;
            assert!(
                !shaded_supported(&limits),
                "binding_bytes={binding_bytes} must report shaded_supported == false"
            );
        }
        let mut no_stage_slots = wgpu::Limits::downlevel_defaults();
        no_stage_slots.max_storage_buffers_per_shader_stage = 0;
        assert!(
            !shaded_supported(&no_stage_slots),
            "max_storage_buffers_per_shader_stage == 0 must report shaded_supported == false"
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn r3_downlevel_zero_storage_limits_skips_shaded_allocation() {
        use iced_animate::shadow::{BoxShadow, BoxShadowList};
        use iced_core::{Point, Size, Vector};

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = iced_test::futures::futures::executor::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        )
        .expect("GPU adapter");
        let limits = wgpu::Limits::downlevel_webgl2_defaults();
        assert_eq!(limits.max_storage_buffer_binding_size, 0);
        let (device, queue) = iced_test::futures::futures::executor::block_on(
            adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("r3 zero-storage test device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            }),
        )
        .expect("request downlevel_webgl2_defaults device");
        let llvmpipe_gl = crate::compositor::is_llvmpipe_gl_adapter(&adapter);

        let mut pipeline = ShadowPipeline::new(&device, &queue, wgpu::TextureFormat::Rgba8Unorm);
        let paint = ShadowPaint::new(
            BoxShadowList::from(BoxShadow::new(Vector::new(4.0, 4.0), Color::BLACK)),
            Rectangle::new(Point::new(10.0, 10.0), Size::new(20.0, 20.0)),
            ShadowMode::Outer,
        );
        let logical = Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0));
        let prim = ShadowPrimitive::new(&paint, logical).llvmpipe_gl(llvmpipe_gl);
        let viewport = Viewport::with_physical_size(Size::new(64, 64), 1.0);
        prim.prepare(&mut pipeline, &device, &queue, &logical, &viewport);
        assert!(
            pipeline.shaded.is_none(),
            "shaded storage pipeline must not be created when storage limits cannot hold a term"
        );
        assert!(
            pipeline.prepared[0].is_none(),
            "draw must be skipped cleanly when storage limits cannot hold a term"
        );
    }
}
