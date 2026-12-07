//! CSS filters on wgpu: the passes of a plan in `shader/effect.wgsl` on
//! `Rgba16Float` (4-channel) and `R16Float` (1-channel shadow) intermediates,
//! with analytic sRGB cache conversion, analytic rounded-rect coverage,
//! analytic WGSL cubic B-spline reconstruction, and a bucketed intermediate
//! texture pool.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use iced_animate::filter::Pass;
use iced_animate::filter::chain::TexelRect;
use iced_animate::filter::kernel::Axis;
use iced_core::Size;

use super::FilterJob;

#[cfg(test)]
#[path = "gpu_pipeline_tests.rs"]
mod pipeline_tests;

/// The single consolidated filter shader module.
const SHADER: &str = include_str!("../shader/effect.wgsl");

const INTERMEDIATE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SHADOW_INTERMEDIATE: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

const PASS_LOAD: usize = 0;
const PASS_MATRIX: usize = 1;
const PASS_TAPS: usize = 2;
const PASS_HALVE: usize = 3;
const PASS_RECONSTRUCT: usize = 4;
const PASS_LINE: usize = 5;
const PASS_BROADCAST: usize = 6;
const PASS_TAPS_R: usize = 7;
const PASS_HALVE_R: usize = 8;
const PASS_RECONSTRUCT_R: usize = 9;
const PASS_SHADOW: usize = 10;
const PASS_STORE: usize = 11;
const PIPELINE_COUNT: usize = 12;

const ENTRIES: [&str; PIPELINE_COUNT] = [
    "fs_load",
    "fs_matrix",
    "fs_taps",
    "fs_halve",
    "fs_reconstruct",
    "fs_line",
    "fs_broadcast",
    "fs_taps_r",
    "fs_halve_r",
    "fs_reconstruct_r",
    "fs_shadow",
    "fs_store",
];

const PASS_LABELS: [&str; PIPELINE_COUNT] = [
    "filter load",
    "filter matrix",
    "filter taps",
    "filter halve",
    "filter reconstruct",
    "filter line",
    "filter broadcast",
    "filter shadow taps",
    "filter shadow halve",
    "filter shadow reconstruct",
    "filter shadow",
    "filter store",
];

// Queue writes need separate parameter buffers for each unsubmitted draw.
const BATCH_DRAWS: usize = 64;
const BATCH_BUFFER_BYTES: u64 = 8 << 20;

const FLAG_CLAMP: u32 = 1;
const FLAG_GAMMA: u32 = 2;
const FLAG_MASKED: u32 = 4;
const FLAG_FROM_ALPHA: u32 = 8;

/// Reads index `i` of a box `period` long mirrored at its ends (period
/// `2·period`): `i mod 2p`, folded back past `p`.
const WRAP_MIRROR: u32 = 1;

/// Reads index `i` of one period of a periodic level: `i mod period`.
const WRAP_PERIODIC: u32 = 2;

/// Dummy single-element slice for passes that do not read the storage array.
const EMPTY_DATA: [f32; 1] = [0.0];

/// The WGSL `Params` uniform (112 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    rel: [i32; 2],
    rel2: [i32; 2],
    src_size: [i32; 2],
    src2_size: [i32; 2],
    axis: u32,
    count: u32,
    flags: u32,
    wrap: u32,
    period: u32,
    _pad: [u32; 3],
    color: [f32; 4],
    mask_rect: [f32; 4],
    mask_radii: [f32; 4],
}

/// A pass's texture and the logical lattice indices it holds. The physical
/// texture may be larger than `rect` due to pool bucketing; shaders bound
/// reads by `rect`'s logical dimensions (`Params::src_size`).
#[derive(Clone)]
struct Tex {
    texture: Rc<wgpu::Texture>,
    view: wgpu::TextureView,
    rect: TexelRect,
}

impl Tex {
    fn logical_size(&self) -> [i32; 2] {
        [
            i32::try_from(width(self.rect)).unwrap_or(i32::MAX),
            i32::try_from(height(self.rect)).unwrap_or(i32::MAX),
        ]
    }
}

/// Bytes per texel for pooled intermediate formats.
fn bytes_per_texel(format: wgpu::TextureFormat) -> u64 {
    match format {
        wgpu::TextureFormat::R16Float => 2,
        wgpu::TextureFormat::Rgba16Float => 8,
        _ => 4,
    }
}

/// Rounds a logical intermediate dimension up to a coarse pool bucket, capped
/// at `limit`. Dimensions up to 64 use powers of two (so 1-px line textures
/// stay 1 px); larger dimensions use quarter-octave steps (minimum 64 px,
/// at most 1.25× overhead) so smooth resizes and animated blurs reuse pooled
/// textures instead of churning allocations every frame.
pub(crate) fn bucket_side(dim: u32, limit: u32) -> u32 {
    let dim = dim.max(1);
    let limit = limit.max(1);
    if dim >= limit {
        return limit;
    }
    let bucket = if dim <= 64 {
        dim.next_power_of_two()
    } else {
        let base = dim.next_power_of_two() >> 1;
        let step = (base >> 2).max(64);
        dim.div_ceil(step).saturating_mul(step)
    };
    bucket.min(limit)
}

/// The pipelines, built lazily from one compiled shader module per store, and
/// the bucketed intermediates kept between runs ([`Pools`]).
pub(crate) struct FilterPipelines {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    passes: [OnceLock<wgpu::RenderPipeline>; PIPELINE_COUNT],
    format: wgpu::TextureFormat,
    /// Bucketed intermediates and buffers kept between runs.
    pools: std::sync::Mutex<Pools>,
    /// The longest side of any intermediate allocated. Diagnostics only.
    largest: std::sync::atomic::AtomicU32,
}

/// The most bytes the pools keep between runs, intermediates and buffers
/// together: eight 1080p `Rgba16Float` intermediates with room.
pub(crate) const POOL_BUDGET: u64 = 128 << 20;

/// Frame boundaries a pooled intermediate or buffer survives unused, as a
/// pane of glass's derivative does.
pub(crate) const POOL_IDLE_FRAMES: u32 = super::DERIVED_IDLE_FRAMES;

/// What the pools keep between runs: intermediates keyed by `(format, bucket_w,
/// bucket_h)` and buffers keyed by `(uniform, power-of-two size)`, each with
/// its byte footprint, recency clock, and idle frame count.
#[derive(Default)]
struct Pools {
    textures: Vec<Kept<(wgpu::TextureFormat, u32, u32), wgpu::Texture>>,
    buffers: Vec<Kept<(bool, u64), wgpu::Buffer>>,
    bytes: u64,
    clock: u64,
}

struct Kept<K, T> {
    key: K,
    item: T,
    bytes: u64,
    returned: u64,
    idle: u32,
}

/// Takes the most recently returned item of `key` out of `kept`.
fn take<K: PartialEq, T>(kept: &mut Vec<Kept<K, T>>, bytes: &mut u64, key: &K) -> Option<T> {
    let at = kept
        .iter()
        .enumerate()
        .filter(|(_, k)| k.key == *key)
        .max_by_key(|(_, k)| k.returned)?
        .0;
    let k = kept.swap_remove(at);
    *bytes -= k.bytes;
    Some(k.item)
}

impl Pools {
    fn put_texture(&mut self, texture: wgpu::Texture) {
        let format = texture.format();
        let bytes =
            u64::from(texture.width()) * u64::from(texture.height()) * bytes_per_texel(format);
        self.clock += 1;
        self.bytes += bytes;
        self.textures.push(Kept {
            key: (format, texture.width(), texture.height()),
            item: texture,
            bytes,
            returned: self.clock,
            idle: 0,
        });
    }

    fn put_buffer(&mut self, uniform: bool, class: u64, buffer: wgpu::Buffer) {
        self.clock += 1;
        self.bytes += class;
        self.buffers.push(Kept {
            key: (uniform, class),
            item: buffer,
            bytes: class,
            returned: self.clock,
            idle: 0,
        });
    }

    /// Releases the least recently returned items until within the budget.
    fn trim(&mut self) {
        while self.bytes > POOL_BUDGET {
            let oldest_texture = self.textures.iter().map(|k| k.returned).min();
            let oldest_buffer = self.buffers.iter().map(|k| k.returned).min();
            let released = match (oldest_texture, oldest_buffer) {
                (Some(t), Some(b)) if b < t => remove_oldest(&mut self.buffers),
                (Some(_), _) => remove_oldest(&mut self.textures),
                (None, Some(_)) => remove_oldest(&mut self.buffers),
                (None, None) => break,
            };
            self.bytes -= released;
        }
    }

    /// A frame boundary: everything ages, and what has gone unused for
    /// [`POOL_IDLE_FRAMES`] is released.
    fn age(&mut self) {
        let mut released = 0;
        for k in &mut self.textures {
            k.idle += 1;
        }
        for k in &mut self.buffers {
            k.idle += 1;
        }
        self.textures.retain(|k| {
            let keep = k.idle <= POOL_IDLE_FRAMES;
            if !keep {
                released += k.bytes;
            }
            keep
        });
        self.buffers.retain(|k| {
            let keep = k.idle <= POOL_IDLE_FRAMES;
            if !keep {
                released += k.bytes;
            }
            keep
        });
        self.bytes -= released;
    }
}

/// Removes the least recently returned item, returning its bytes.
fn remove_oldest<K, T>(kept: &mut Vec<Kept<K, T>>) -> u64 {
    let Some(at) = kept
        .iter()
        .enumerate()
        .min_by_key(|(_, k)| k.returned)
        .map(|(at, _)| at)
    else {
        return 0;
    };
    kept.swap_remove(at).bytes
}

impl std::fmt::Debug for FilterPipelines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FilterPipelines").finish_non_exhaustive()
    }
}

fn width(r: TexelRect) -> u32 {
    u32::try_from(r.x1.saturating_sub(r.x0)).unwrap_or(0)
}

fn height(r: TexelRect) -> u32 {
    u32::try_from(r.y1.saturating_sub(r.y0)).unwrap_or(0)
}

fn intersect(a: TexelRect, b: TexelRect) -> TexelRect {
    TexelRect::new(
        a.x0.max(b.x0),
        a.y0.max(b.y0),
        a.x1.min(b.x1),
        a.y1.min(b.y1),
    )
}

fn bounds(region: &[TexelRect]) -> TexelRect {
    region
        .iter()
        .copied()
        .filter(|r| !r.is_empty())
        .reduce(|a, b| {
            TexelRect::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        })
        .unwrap_or(TexelRect::new(0, 0, 0, 0))
}

/// An offset as the shader's `i32`; `None` past it (nothing read there
/// can be inside a texture, which the caller then skips).
fn offset(value: i64) -> Option<i32> {
    i32::try_from(value).ok()
}

fn relative_offset(value: i64, origin: i64) -> Option<i32> {
    value.checked_sub(origin).and_then(offset)
}

fn reduced_axis_extra(halvings: bool) -> i64 {
    i64::from(u32::from(halvings)) * 4
}

/// Converts an IEEE-754 `f32` to `f16` bits (round to nearest, ties to even).
#[allow(clippy::cast_possible_truncation)]
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff).cast_signed();
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac >> 13) as u16);
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u32) << 10;
        let h_frac = frac >> 13;
        let rem = frac & 0x1fff;
        let round = u32::from(rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0));
        return sign | ((h_exp + h_frac + round) as u16);
    }
    if unbiased < -25 {
        return sign;
    }
    let mant = frac | 0x0080_0000;
    let shift = (-14 - unbiased) as u32 + 13;
    let h_frac = mant >> shift;
    let half = 1_u32 << (shift - 1);
    let rem = mant & ((1_u32 << shift) - 1);
    let round = u32::from(rem > half || (rem == half && (h_frac & 1) != 0));
    sign | ((h_frac + round) as u16)
}

/// Converts IEEE-754 `f16` bits to `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e = 127_u32 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        let f_frac = if frac == 0 {
            0
        } else {
            (frac << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7f80_0000 | f_frac);
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

/// Computes `(d_u32, f0, inv_d)` for analytic WGSL cubic B-spline
/// reconstruction starting at lattice index `out_lo`.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn reconstruct_params(axis: &Axis, out_lo: i64) -> (u32, f32, f32) {
    let halvings = axis.halvings();
    let d_u32 = if halvings < 31 { 1_u32 << halvings } else { 0 };
    let inv_d = 2.0_f64.powi(-(halvings as i32)) as f32;
    let f0 = if halvings < 63 {
        let d = 1_i64 << halvings;
        let phase = out_lo.rem_euclid(d);
        let df = d as f64;
        let q = (phase as f64 - axis.shift() - (df - 1.0) / 2.0) / df;
        let f = (q - q.floor()) as f32;
        if f >= 1.0 {
            f32::from_bits(1.0_f32.to_bits() - 1)
        } else {
            f.max(0.0)
        }
    } else {
        0.0
    };
    (d_u32, f0, inv_d)
}

impl FilterPipelines {
    /// Construct only a pass that this store actually requests, from the
    /// single pre-compiled shader module.
    fn pipeline(&self, device: &wgpu::Device, entry: usize) -> &wgpu::RenderPipeline {
        self.passes[entry].get_or_init(|| {
            let started = std::env::var_os("LUMINATE_BENCH_PIPELINES")
                .is_some()
                .then(std::time::Instant::now);
            let target = match entry {
                PASS_STORE => self.format,
                PASS_TAPS_R | PASS_HALVE_R | PASS_RECONSTRUCT_R => SHADOW_INTERMEDIATE,
                _ => INTERMEDIATE,
            };
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iced_texture_cache filter pipeline"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some(ENTRIES[entry]),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target,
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
            if let Some(started) = started {
                eprintln!(
                    "overview filter pipeline variant: {} format={target:?} inclusive_us={}",
                    ENTRIES[entry],
                    started.elapsed().as_micros()
                );
            }
            pipeline
        })
    }

    #[cfg(test)]
    fn constructed(&self) -> usize {
        self.passes.iter().filter(|p| p.get().is_some()).count()
    }

    /// Builds the filter shader module and bind-group layout for a store of
    /// textures of `format`.
    pub(crate) fn new(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Self {
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache filter bind group layout"),
            entries: &[
                texture(0),
                texture(1),
                buffer(2, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer(3, wgpu::BufferBindingType::Uniform),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache filter pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache filter shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        Self {
            layout,
            pipeline_layout,
            shader,
            passes: std::array::from_fn(|_| OnceLock::new()),
            format,
            pools: std::sync::Mutex::new(Pools::default()),
            largest: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// The format of the textures the store writes (and its sources hold).
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    fn pools(&self) -> std::sync::MutexGuard<'_, Pools> {
        self.pools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Bytes the pools hold between runs: intermediates and buffers.
    /// Diagnostics only.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn pool_bytes(&self) -> u64 {
        self.pools().bytes
    }

    /// The longest side of any intermediate allocated so far. Diagnostics
    /// only.
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn largest_intermediate(&self) -> u32 {
        self.largest.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A frame boundary (the store's `begin_frame`): the pools age.
    pub(crate) fn frame_boundary(&self) {
        self.pools().age();
    }

    /// An intermediate over `rect` in `format` with bucketed physical size
    /// `(bw, bh)`: from the pool when a matching bucket is free.
    fn intermediate(
        &self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        (bw, bh): (u32, u32),
        rect: TexelRect,
    ) -> Tex {
        let pooled = {
            let mut pools = self.pools();
            let Pools {
                textures, bytes, ..
            } = &mut *pools;
            take(textures, bytes, &(format, bw, bh))
        };
        let texture = pooled.unwrap_or_else(|| {
            let _ = self
                .largest
                .fetch_max(bw.max(bh), std::sync::atomic::Ordering::Relaxed);
            Self::fresh(device, format, (bw, bh))
        });
        Tex {
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            texture: Rc::new(texture),
            rect,
        }
    }

    /// Back to the pools, once the run's commands are submitted (wgpu orders
    /// them before any later run's) or abandoned, then trimmed to the budget.
    fn release(&self, textures: Vec<Rc<wgpu::Texture>>, buffers: Vec<(bool, u64, wgpu::Buffer)>) {
        let mut pools = self.pools();
        for texture in textures {
            pools.put_texture(Rc::unwrap_or_clone(texture));
        }
        for (uniform, class, buffer) in buffers {
            pools.put_buffer(uniform, class, buffer);
        }
        pools.trim();
    }

    fn fresh(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        (w, h): (u32, u32),
    ) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iced_texture_cache filter intermediate"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    /// Whether `size` fits inside the real hardware texture dimension limit.
    fn fits_hardware_target(device: &wgpu::Device, size: Size<u32>) -> bool {
        let limit = device.limits().max_texture_dimension_2d;
        size.width <= limit && size.height <= limit
    }

    /// The store's target texture of `size`.
    fn stored_target(
        &self,
        device: &wgpu::Device,
        size: Size<u32>,
    ) -> crate::stored_view::StoredView {
        crate::stored_view::StoredView::create(
            device,
            &wgpu::TextureDescriptor {
                label: Some("iced_texture_cache filter target"),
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

    fn target(&self, device: &wgpu::Device, size: Size<u32>) -> Arc<wgpu::TextureView> {
        self.stored_target(device, size).render().clone()
    }

    /// Filters a `ReadView` through its hardware-decoded render view into
    /// `target` (or a newly allocated target of `job.size()`). Returns `None`
    /// cleanly if `target` is `None` and `job.size()` exceeds the device's
    /// texture dimension limit.
    pub(crate) fn run_stored_read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &crate::stored_view::ReadView,
        source_size: Size<u32>,
        job: &FilterJob,
        target: Option<crate::stored_view::StoredView>,
    ) -> Option<crate::stored_view::StoredView> {
        if target.is_none() && !Self::fits_hardware_target(device, job.size()) {
            log::warn!(
                "skipping GPU filter: target size {}x{} exceeds max texture dimension {}",
                job.size().width,
                job.size().height,
                device.limits().max_texture_dimension_2d
            );
            return None;
        }
        let target = target.unwrap_or_else(|| self.stored_target(device, job.size()));
        self.run(
            device,
            queue,
            source.render(),
            source_size,
            job,
            Some(target.render().clone()),
        )?;
        Some(target)
    }

    /// Same as [`run_stored_read`](Self::run_stored_read), but the source
    /// texture represents `source_rect` in the job's lattice rather than
    /// starting at the source's local `(0, 0)`.
    pub(crate) fn run_stored_read_rect(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &crate::stored_view::ReadView,
        source_rect: TexelRect,
        job: &FilterJob,
        target: Option<crate::stored_view::StoredView>,
    ) -> Option<crate::stored_view::StoredView> {
        if target.is_none() && !Self::fits_hardware_target(device, job.size()) {
            log::warn!(
                "skipping GPU filter: target size {}x{} exceeds max texture dimension {}",
                job.size().width,
                job.size().height,
                device.limits().max_texture_dimension_2d
            );
            return None;
        }
        let target = target.unwrap_or_else(|| self.stored_target(device, job.size()));
        self.run_input_rect(
            device,
            queue,
            source.render(),
            source_rect,
            job,
            Some(target.render().clone()),
        )?;
        Some(target)
    }

    /// The exact first-pass source domain required for `job`, in its global
    /// filter lattice.
    pub(crate) fn required_input(source: TexelRect, job: &FilterJob) -> TexelRect {
        domains(
            job.plan(),
            job.in_lattice(source),
            job.in_lattice(job.target_rect()),
            job.mirror().map(|bounds| job.in_lattice(bounds)),
        )[0]
    }

    /// Whether every source and intermediate domain for `job` fits one GPU
    /// texture.
    pub(crate) fn required_inputs_fit(
        source: TexelRect,
        job: &FilterJob,
        device: &wgpu::Device,
    ) -> bool {
        let source_lattice = job.in_lattice(source);
        let output = job.in_lattice(job.target_rect());
        let mirror = job.mirror().map(|bounds| job.in_lattice(bounds));
        let limit = side_limit(device);
        let (extra_x, extra_y) = job
            .plan()
            .passes()
            .iter()
            .fold((0_i64, 0_i64), |(x, y), pass| {
                let (axis_x, axis_y) = match pass {
                    Pass::Blur(blur) => (blur.x(), blur.y()),
                    Pass::Shadow(shadow) => (shadow.x(), shadow.y()),
                    Pass::Matrix(_) => return (x, y),
                };
                (
                    x.max(reduced_axis_extra(axis_x.halvings() > 0)),
                    y.max(reduced_axis_extra(axis_y.halvings() > 0)),
                )
            });
        domains(job.plan(), source_lattice, output, mirror)
            .into_iter()
            .all(|rect| {
                rect.is_empty()
                    || i64::from(width(rect)).saturating_add(extra_x) <= limit
                        && i64::from(height(rect)).saturating_add(extra_y) <= limit
            })
    }

    /// Runs `job` from one finite logical cache store supplied texel by texel.
    /// `sample` returns native cache RGBA storage bytes; analytic sRGB
    /// conversion and corner cuts happen before the streamed executor, and the
    /// result is uploaded into a bounded native output texture. Returns `None`
    /// cleanly if `job.size()` exceeds the device's texture limit.
    pub(crate) fn run_streamed_stored(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: TexelRect,
        job: &FilterJob,
        sample: impl Fn(i64, i64) -> [u8; 4],
    ) -> Option<crate::stored_view::StoredView> {
        if !Self::fits_hardware_target(device, job.size()) {
            log::warn!(
                "skipping streamed GPU filter: target size {}x{} exceeds max texture dimension {}",
                job.size().width,
                job.size().height,
                device.limits().max_texture_dimension_2d
            );
            return None;
        }
        let source_lattice = job.in_lattice(source);
        let (ax, ay) = job.anchor();
        let is_srgb = self.format.is_srgb();
        let input = |x: i64, y: i64| {
            let (sx, sy) = (x.saturating_sub(ax), y.saturating_sub(ay));
            let raw = sample(sx, sy);
            let mut texel = if is_srgb {
                super::cache_to_working(raw)
            } else {
                raw.map(|b| f32::from(b) / 255.0)
            };
            let cut = job.corners().map_or(1.0, |mask| mask.coverage(sx, sy));
            for channel in &mut texel {
                *channel *= cut;
            }
            texel
        };
        let output_rect = job.in_lattice(job.target_rect());
        let output = match job.mirror() {
            Some(bounds) => {
                job.plan()
                    .run_mirrored_streamed(job.in_lattice(bounds), output_rect, input)
            }
            None => job.plan().run_streamed(source_lattice, output_rect, input),
        };
        let target = self.stored_target(device, job.size());
        let mut bytes = Vec::with_capacity(output.texels().len().saturating_mul(4));
        for &texel in output.texels() {
            let stored = if is_srgb {
                super::working_to_cache(texel)
            } else {
                texel.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            };
            bytes.extend_from_slice(&stored);
        }
        if job.size().width > 0 && job.size().height > 0 {
            queue.write_texture(
                target.render().texture().as_image_copy(),
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(job.size().width.saturating_mul(4)),
                    rows_per_image: Some(job.size().height),
                },
                wgpu::Extent3d {
                    width: job.size().width,
                    height: job.size().height,
                    depth_or_array_layers: 1,
                },
            );
        }
        Some(target)
    }

    /// Runs `job` on `source` (of `source_size`) into `target` (or a new
    /// texture of the job's size), returning `None` cleanly if a new target
    /// would exceed the device's texture dimension limit.
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        source_size: Size<u32>,
        job: &FilterJob,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Option<Arc<wgpu::TextureView>> {
        let source_rect = job.in_lattice(TexelRect::new(
            0,
            0,
            i64::from(source_size.width),
            i64::from(source_size.height),
        ));
        self.run_input_rect(device, queue, source, source_rect, job, target)
    }

    fn run_input_rect(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        source_rect: TexelRect,
        job: &FilterJob,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Option<Arc<wgpu::TextureView>> {
        if target.is_none() && !Self::fits_hardware_target(device, job.size()) {
            log::warn!(
                "skipping GPU filter: target size {}x{} exceeds max texture dimension {}",
                job.size().width,
                job.size().height,
                device.limits().max_texture_dimension_2d
            );
            return None;
        }
        let plan = job.plan();
        let out_rect = job.in_lattice(job.target_rect());
        let mirror = job.mirror().map(|bounds| job.in_lattice(bounds));
        let needed = domains(plan, source_rect, out_rect, mirror);
        let mut run = Run::new(self, device, queue, "iced_texture_cache filter");
        let current = run.load(source, job, needed[0], source_rect);
        let current = run.passes(plan, &needed, job.mirror().is_some(), current);
        if run.oversize {
            crate::diagnostics::add(|local| &local.gpu_filter_executor_fallbacks, 1);
            run.abandon();
            return self.through_executor(device, queue, source, source_rect, job, target);
        }
        let target = target.unwrap_or_else(|| self.target(device, job.size()));
        run.store(&target, &current, out_rect);
        run.submit();
        Some(target)
    }

    /// Bounded streaming fallback for a job whose intermediate exceeds
    /// [`side_limit`]: validates the output target size before allocating,
    /// loads source tiles on demand into a bounded LRU tile cache (never
    /// materialising the full oversized domain in host RAM), runs
    /// [`Plan::run_streamed`] / [`Plan::run_mirrored_streamed`] over bounded
    /// output tiles, and stores each tile with a scissor rect.
    #[allow(clippy::too_many_lines)]
    fn through_executor(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        source_rect: TexelRect,
        job: &FilterJob,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Option<Arc<wgpu::TextureView>> {
        const MAX_CACHED_TILES: usize = 16;
        struct CachedTile {
            key: (i64, i64),
            rect: TexelRect,
            stride: usize,
            texels: Vec<[f32; 4]>,
            stamp: u64,
        }
        struct TileCache {
            tiles: Vec<CachedTile>,
            clock: u64,
        }
        if target.is_none() && !Self::fits_hardware_target(device, job.size()) {
            log::warn!(
                "skipping GPU filter fallback: target size {}x{} exceeds max texture dimension {}",
                job.size().width,
                job.size().height,
                device.limits().max_texture_dimension_2d
            );
            return None;
        }
        let plan = job.plan();
        let out_rect = job.in_lattice(job.target_rect());
        let mirror = job.mirror().map(|bounds| job.in_lattice(bounds));
        let first = domains(plan, source_rect, out_rect, mirror)[0];
        let limit = side_limit(device);

        // Bounded LRU cache of GPU-loaded source tiles (<= 16 tiles of <= 512x512
        // f32 RGBA, capping host memory at <= 64 MiB regardless of domain size).
        let load_tile_side = limit.clamp(1, 512);
        let cache = RefCell::new(TileCache {
            tiles: Vec::new(),
            clock: 0,
        });
        let sample = |x: i64, y: i64| -> [f32; 4] {
            if first.is_empty() || x < first.x0 || y < first.y0 || x >= first.x1 || y >= first.y1 {
                return [0.0; 4];
            }
            let key = (
                (x - first.x0).div_euclid(load_tile_side),
                (y - first.y0).div_euclid(load_tile_side),
            );
            let mut state = cache.borrow_mut();
            state.clock += 1;
            let stamp = state.clock;
            if let Some(entry) = state.tiles.iter_mut().find(|tile| tile.key == key) {
                entry.stamp = stamp;
                let at = usize::try_from(y - entry.rect.y0).unwrap_or(0) * entry.stride
                    + usize::try_from(x - entry.rect.x0).unwrap_or(0);
                return entry.texels[at];
            }
            let tx0 = first.x0 + key.0 * load_tile_side;
            let ty0 = first.y0 + key.1 * load_tile_side;
            let tile_rect = TexelRect::new(
                tx0,
                ty0,
                tx0.saturating_add(load_tile_side).min(first.x1),
                ty0.saturating_add(load_tile_side).min(first.y1),
            );
            let mut run = Run::new(self, device, queue, "iced_texture_cache filter load");
            let loaded = run.load(source, job, tile_rect, source_rect);
            let (texels, stride) = run.read_back(&loaded);
            let at = usize::try_from(y - tile_rect.y0).unwrap_or(0) * stride
                + usize::try_from(x - tile_rect.x0).unwrap_or(0);
            let value = texels[at];
            if state.tiles.len() >= MAX_CACHED_TILES
                && let Some((evict, _)) = state
                    .tiles
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, tile)| tile.stamp)
            {
                let _ = state.tiles.swap_remove(evict);
            }
            state.tiles.push(CachedTile {
                key,
                rect: tile_rect,
                stride,
                texels,
                stamp,
            });
            value
        };

        let target = target.unwrap_or_else(|| self.target(device, job.size()));
        let store_tile_side = limit.clamp(1, 1024);
        for (index, tile) in tiles(out_rect, store_tile_side).into_iter().enumerate() {
            let output = match mirror {
                Some(bounds) => plan.run_mirrored_streamed(bounds, tile, sample),
                None => plan.run_streamed(first, tile, sample),
            };
            let mut run = Run::new(self, device, queue, "iced_texture_cache filter store");
            let uploaded = run.tex(tile, INTERMEDIATE);
            let (w, h) = (width(tile), height(tile));
            if w > 0 && h > 0 {
                let mut halfs = Vec::with_capacity(w as usize * h as usize * 4);
                for y in tile.y0..tile.y1 {
                    for x in tile.x0..tile.x1 {
                        let t = output.at(x, y);
                        halfs.extend([
                            f32_to_f16(t[0]),
                            f32_to_f16(t[1]),
                            f32_to_f16(t[2]),
                            f32_to_f16(t[3]),
                        ]);
                    }
                }
                queue.write_texture(
                    uploaded.texture.as_image_copy(),
                    bytemuck::cast_slice(&halfs),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 8),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            }
            let scissor = [
                u32::try_from(tile.x0 - out_rect.x0).unwrap_or(0),
                u32::try_from(tile.y0 - out_rect.y0).unwrap_or(0),
                w,
                h,
            ];
            let params = Params {
                rel: rel(out_rect, tile).unwrap_or([i32::MAX / 2; 2]),
                src_size: uploaded.logical_size(),
                flags: if self.format.is_srgb() { FLAG_GAMMA } else { 0 },
                ..Params::default()
            };
            run.draw_scissored(
                self.pipeline(device, PASS_STORE),
                &target,
                &uploaded.view,
                params,
                index == 0,
                scissor,
            );
            run.submit();
        }
        Some(target)
    }

    /// Runs the passes of `plan` on `input` (premultiplied `f32` texels,
    /// transparent outside), mirrored at `mirror` when given, reading back
    /// the last `Rgba16Float` intermediate over `output`. For tests.
    #[cfg(any(test, feature = "internal-testing"))]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn run_f32(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        plan: &iced_animate::filter::Plan,
        input: &iced_animate::filter::Image,
        output: TexelRect,
        mirror: Option<TexelRect>,
    ) -> iced_animate::filter::Image {
        let needed = domains(plan, input.rect(), output, mirror);
        let executor = || {
            let drawn = match mirror {
                Some(bounds) => plan.run_mirrored(input, bounds),
                None => plan.run(input, output),
            };
            let mut out = iced_animate::filter::Image::new(output);
            for y in output.y0..output.y1 {
                for x in output.x0..output.x1 {
                    out.set(x, y, drawn.at(x, y));
                }
            }
            out
        };
        let mut run = Run::new(
            self,
            device,
            queue,
            "iced_texture_cache filter (f16 readback)",
        );
        let first = needed[0];
        let limit = run.limit;
        if first.x1.saturating_sub(first.x0) > limit || first.y1.saturating_sub(first.y0) > limit {
            run.abandon();
            return executor();
        }
        let (w, h) = (width(first).max(1), height(first).max(1));
        let upload = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iced_texture_cache filter f16 input"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: INTERMEDIATE,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut halfs = Vec::with_capacity(w as usize * h as usize * 4);
        for y in 0..i64::from(h) {
            for x in 0..i64::from(w) {
                let texel = if first.is_empty() {
                    [0.0; 4]
                } else {
                    input.at(first.x0 + x, first.y0 + y)
                };
                halfs.extend([
                    f32_to_f16(texel[0]),
                    f32_to_f16(texel[1]),
                    f32_to_f16(texel[2]),
                    f32_to_f16(texel[3]),
                ]);
            }
        }
        queue.write_texture(
            upload.as_image_copy(),
            bytemuck::cast_slice(&halfs),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let current = Tex {
            view: upload.create_view(&wgpu::TextureViewDescriptor::default()),
            texture: Rc::new(upload),
            rect: first,
        };
        let last = run.passes(plan, &needed, mirror.is_some(), current);
        if run.oversize {
            run.abandon();
            return executor();
        }
        let (texels, stride) = run.read_back(&last);
        let mut out = iced_animate::filter::Image::new(output);
        let r = last.rect;
        for y in output.y0..output.y1 {
            for x in output.x0..output.x1 {
                if x < r.x0 || y < r.y0 || x >= r.x1 || y >= r.y1 {
                    continue;
                }
                let at = usize::try_from(y - r.y0).unwrap_or(0) * stride
                    + usize::try_from(x - r.x0).unwrap_or(0);
                out.set(x, y, texels[at]);
            }
        }
        out
    }
}

/// `rect` in tiles no side of which is past `limit`, row by row; an empty
/// `rect` as one empty tile.
fn tiles(rect: TexelRect, limit: i64) -> Vec<TexelRect> {
    if rect.is_empty() {
        return vec![rect];
    }
    let side = limit.max(1);
    let mut out = Vec::new();
    let mut y = rect.y0;
    while y < rect.y1 {
        let y1 = y.saturating_add(side).min(rect.y1);
        let mut x = rect.x0;
        while x < rect.x1 {
            let x1 = x.saturating_add(side).min(rect.x1);
            out.push(TexelRect::new(x, y, x1, y1));
            x = x1;
        }
        y = y1;
    }
    out
}

/// Spatial passes in the native mirrored executor use the whole mirror box
/// for every output window.
pub(crate) fn has_spatial_pass(plan: &iced_animate::filter::Plan) -> bool {
    plan.passes()
        .iter()
        .any(|pass| !matches!(pass, Pass::Matrix(_)))
}

/// Pairwise non-empty intersections of two region lists.
fn intersect_regions(a: &[TexelRect], b: &[TexelRect]) -> Vec<TexelRect> {
    let mut out = Vec::new();
    for &ra in a {
        for &rb in b {
            let hit = intersect(ra, rb);
            if !hit.is_empty() {
                out.push(hit);
            }
        }
    }
    out
}

/// Each pass's domain for a plan drawing `target` from input within `source`:
/// index `i` is what pass `i` reads (the last, what the plan draws), cut to
/// where its input can be non-zero. Uses `Plan::stage_extents` without
/// collapsing disconnected regions prematurely so empty gaps between source
/// and distant shadows never inflate intermediate domains.
fn domains(
    plan: &iced_animate::filter::Plan,
    source: TexelRect,
    target: TexelRect,
    mirror: Option<TexelRect>,
) -> Vec<TexelRect> {
    let n = plan.passes().len();
    if let Some(mirror) = mirror {
        if intersect(target, mirror) == target && !has_spatial_pass(plan) {
            return vec![target; n + 1];
        }
        return vec![mirror; n + 1];
    }
    let supports = plan.stage_extents(&[source]);
    let mut needed_sets: Vec<Vec<TexelRect>> = vec![Vec::new(); n + 1];
    needed_sets[n] = intersect_regions(&[target], &supports[n]);
    for i in (0..n).rev() {
        if needed_sets[i + 1].is_empty() {
            continue;
        }
        let inputs = plan.pass_input_for(i, &needed_sets[i + 1]);
        needed_sets[i] = intersect_regions(&inputs, &supports[i]);
    }
    needed_sets
        .into_iter()
        .map(|stage| bounds(&stage))
        .collect()
}

impl Run<'_> {
    /// The plan's passes on `current` (over `needed[0]`), each into its
    /// domain.
    fn passes(
        &mut self,
        plan: &iced_animate::filter::Plan,
        needed: &[TexelRect],
        mirrored: bool,
        mut current: Tex,
    ) -> Tex {
        for (i, pass) in plan.passes().iter().enumerate() {
            let rect = needed[i + 1];
            current = match pass {
                Pass::Matrix(matrix) => {
                    let out = self.tex(rect, INTERMEDIATE);
                    let data = matrix.stages().as_flattened();
                    if let Some(rel) = rel(rect, current.rect) {
                        self.draw(
                            PASS_MATRIX,
                            &out,
                            &current.view,
                            None,
                            data,
                            Params {
                                rel,
                                src_size: current.logical_size(),
                                count: u32::try_from(matrix.stages().len()).unwrap_or(0),
                                ..Params::default()
                            },
                        );
                    } else {
                        self.clear(&out);
                    }
                    out
                }
                Pass::Blur(blur) if mirrored => self.mirrored(current, blur.x(), blur.y()),
                Pass::Blur(blur) => self.separable(current, blur.x(), blur.y(), rect),
                Pass::Shadow(shadow) => {
                    // Single-channel R16Float separable blur of content alpha
                    // (4x less VRAM/bandwidth than Rgba16Float, 8x less than Rgba32Float).
                    let blurred =
                        self.separable_r16(current.clone(), true, shadow.x(), shadow.y(), rect);
                    let out = self.tex(rect, INTERMEDIATE);
                    if let Some(r2) = rel(rect, blurred.rect) {
                        let r1 = if current.rect.is_empty() {
                            [i32::MAX / 2; 2]
                        } else {
                            rel(rect, current.rect).unwrap_or([i32::MAX / 2; 2])
                        };
                        self.draw(
                            PASS_SHADOW,
                            &out,
                            &current.view,
                            Some(&blurred.view),
                            &[],
                            Params {
                                rel: r1,
                                rel2: r2,
                                src_size: current.logical_size(),
                                src2_size: blurred.logical_size(),
                                color: shadow.color(),
                                ..Params::default()
                            },
                        );
                    } else {
                        self.clear(&out);
                    }
                    out
                }
            };
        }
        current
    }

    /// Submits the commands, then returns the intermediates and buffers to
    /// the pools.
    fn submit(self) {
        let Run {
            pipelines,
            queue,
            encoder,
            used,
            used_buffers,
            ..
        } = self;
        queue.submit(Some(encoder.finish()));
        pipelines.release(used, used_buffers);
    }

    /// Draw buffers are filled with queue writes, which precede the entire
    /// submit. Reuse them only across submissions. Textures with future
    /// readers stay private to this run across the batch boundary.
    fn finish_batch(&mut self, wait: bool) {
        let next = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("iced_texture_cache filter continuation"),
            });
        let encoder = std::mem::replace(&mut self.encoder, next);
        let submission = self.queue.submit(Some(encoder.finish()));
        if wait {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            });
        }
        self.pipelines
            .release(Vec::new(), std::mem::take(&mut self.used_buffers));
        self.buffer_bytes = 0;
    }

    /// Drops the remaining commands unsubmitted (an intermediate past the
    /// device's limit was requested).
    fn abandon(self) {
        let Run {
            pipelines,
            used,
            used_buffers,
            ..
        } = self;
        pipelines.release(used, used_buffers);
    }
}

/// Output texel -> input texel offset between two index rectangles.
fn rel(out: TexelRect, input: TexelRect) -> Option<[i32; 2]> {
    Some([
        offset(out.x0.checked_sub(input.x0)?)?,
        offset(out.y0.checked_sub(input.y0)?)?,
    ])
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RecordedDraw {
    entry: usize,
    logical_width: u32,
    logical_height: u32,
    format: wgpu::TextureFormat,
}

struct Run<'a> {
    pipelines: &'a FilterPipelines,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    encoder: wgpu::CommandEncoder,
    /// Intermediates taken during this run, returned to the pool on submit.
    used: Vec<Rc<wgpu::Texture>>,
    texture_bytes: u64,
    texture_budget: u64,
    #[cfg(test)]
    peak_texture_bytes: u64,
    #[cfg(test)]
    recorded_draws: Vec<RecordedDraw>,
    /// Buffers taken: `(uniform, size_class, buffer)`.
    used_buffers: Vec<(bool, u64, wgpu::Buffer)>,
    buffer_bytes: u64,
    /// Largest texture side an intermediate may have (real or simulated).
    limit: i64,
    /// Set when an intermediate past `limit` is requested.
    oversize: bool,
}

/// The largest texture side the filter's intermediates may have on `device`,
/// for what is drawn on this thread.
pub(crate) fn side_limit(device: &wgpu::Device) -> i64 {
    let device = device.limits().max_texture_dimension_2d;
    let simulated = crate::diagnostics::settings()
        .max_texture_size
        .unwrap_or(u32::MAX);
    i64::from(device.min(simulated))
}

/// A buffer bound at `size` bytes: pooled buffers are larger, and the shader
/// may read `arrayLength`.
fn binding(buffer: &wgpu::Buffer, size: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer,
        offset: 0,
        size: std::num::NonZeroU64::new(size),
    })
}

impl Run<'_> {
    fn new<'a>(
        pipelines: &'a FilterPipelines,
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        label: &'static str,
    ) -> Run<'a> {
        Run {
            pipelines,
            device,
            queue,
            encoder: device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) }),
            used: Vec::new(),
            texture_bytes: 0,
            texture_budget: POOL_BUDGET,
            #[cfg(test)]
            peak_texture_bytes: 0,
            #[cfg(test)]
            recorded_draws: Vec::new(),
            used_buffers: Vec::new(),
            buffer_bytes: 0,
            limit: side_limit(device),
            oversize: false,
        }
    }

    /// Loads `source` (covering `source_rect` in the lattice) over `tile`,
    /// converting sRGB cache texels analytically to working space and applying
    /// analytic rounded-rect coverage if configured.
    fn load(
        &mut self,
        source: &wgpu::TextureView,
        job: &FilterJob,
        tile: TexelRect,
        source_rect: TexelRect,
    ) -> Tex {
        let out = self.tex(tile, INTERMEDIATE);
        let mut flags = if self.pipelines.format.is_srgb() {
            FLAG_GAMMA
        } else {
            0
        };
        let tile_local = job.in_source(tile);
        let source_local = job.in_source(source_rect);
        let (mask_rect, mask_radii) = if let Some(mask) = job.corners() {
            flags |= FLAG_MASKED;
            mask.relative_to((tile_local.x0, tile_local.y0))
        } else {
            ([0.0; 4], [0.0; 4])
        };
        let src_size = [
            i32::try_from(width(source_rect)).unwrap_or(i32::MAX),
            i32::try_from(height(source_rect)).unwrap_or(i32::MAX),
        ];
        if let (Some(x), Some(y)) = (
            relative_offset(tile_local.x0, source_local.x0),
            relative_offset(tile_local.y0, source_local.y0),
        ) {
            let params = Params {
                rel: [x, y],
                src_size,
                flags,
                mask_rect,
                mask_radii,
                ..Params::default()
            };
            self.draw(PASS_LOAD, &out, source, None, &[], params);
        } else {
            self.clear(&out);
        }
        out
    }

    /// Reads back the logical region of an `Rgba16Float` intermediate `tex`
    /// (submitting this run), converting each texel to `[f32; 4]`.
    fn read_back(mut self, tex: &Tex) -> (Vec<[f32; 4]>, usize) {
        let (w, h) = (width(tex.rect).max(1), height(tex.rect).max(1));
        let row = (w * 8).div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache filter readback"),
            size: u64::from(row) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let device = self.device;
        self.encoder.copy_texture_to_buffer(
            tex.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.submit();
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let mapped = readback.slice(..).get_mapped_range();
        let stride = row as usize / 8;
        let mut texels = vec![[0.0_f32; 4]; stride * h as usize];
        for y in 0..h as usize {
            let row_bytes = &mapped[y * row as usize..y * row as usize + w as usize * 8];
            for x in 0..w as usize {
                let off = x * 8;
                texels[y * stride + x] = std::array::from_fn(|c| {
                    let h =
                        u16::from_le_bytes([row_bytes[off + 2 * c], row_bytes[off + 2 * c + 1]]);
                    f16_to_f32(h)
                });
            }
        }
        (texels, stride)
    }

    /// Reads back the logical region of a single-channel `R16Float`
    /// intermediate `tex` (submitting this run), converting each texel to `f32`.
    #[cfg(test)]
    fn read_back_r16(mut self, tex: &Tex) -> (Vec<f32>, usize) {
        let (w, h) = (width(tex.rect).max(1), height(tex.rect).max(1));
        let row = (w * 2).div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache filter r16 readback"),
            size: u64::from(row) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let device = self.device;
        self.encoder.copy_texture_to_buffer(
            tex.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.submit();
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let mapped = readback.slice(..).get_mapped_range();
        let stride = row as usize / 2;
        let mut texels = vec![0.0_f32; stride * h as usize];
        for y in 0..h as usize {
            let row_bytes = &mapped[y * row as usize..y * row as usize + w as usize * 2];
            for x in 0..w as usize {
                let off = x * 2;
                texels[y * stride + x] =
                    f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
            }
        }
        (texels, stride)
    }

    /// Stores `current` (over its logical rect) into `target`, whose first
    /// texel is `out_rect`'s.
    fn store(&mut self, target: &wgpu::TextureView, current: &Tex, out_rect: TexelRect) {
        let rel = if current.rect.is_empty() {
            None
        } else {
            rel(out_rect, current.rect)
        };
        let params = Params {
            rel: rel.unwrap_or([i32::MAX / 2; 2]),
            src_size: current.logical_size(),
            flags: if self.pipelines.format.is_srgb() {
                FLAG_GAMMA
            } else {
                0
            },
            ..Params::default()
        };
        let (tw, th) = (target.texture().width(), target.texture().height());
        self.draw_into(
            PASS_STORE,
            target,
            (tw, th),
            &current.view,
            None,
            &[],
            params,
            true,
            PASS_LABELS[PASS_STORE],
        );
    }

    /// The store's pass over the `scissor` (`[x, y, width, height]`) of
    /// `target`, clearing the rest of it first when `first`.
    fn draw_scissored(
        &mut self,
        pipeline: &wgpu::RenderPipeline,
        target: &wgpu::TextureView,
        input: &wgpu::TextureView,
        params: Params,
        first: bool,
        scissor: [u32; 4],
    ) {
        let storage = self.buffer(false, 4);
        self.queue
            .write_buffer(&storage, 0, bytemuck::cast_slice(&EMPTY_DATA));
        let params_size = std::mem::size_of::<Params>() as u64;
        let uniform = self.buffer(true, params_size);
        self.queue
            .write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache filter bind group"),
            layout: &self.pipelines.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(input),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(input),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: binding(&storage, 4),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: binding(&uniform, params_size),
                },
            ],
        });
        let timer = crate::timing::begin_on(self.device, self.queue, "filter store");
        let mut pass = self.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iced_texture_cache filter store (tile)"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if first {
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: crate::timing::writes(timer.as_ref()),
            occlusion_query_set: None,
        });
        let [x, y, w, h] = scissor;
        if w > 0 && h > 0 {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_scissor_rect(x, y, w, h);
            pass.draw(0..3, 0..1);
        }
        drop(pass);
        crate::timing::finish(timer, &mut self.encoder);
    }

    /// Allocates or reuses a bucketed intermediate over `rect` in `format`,
    /// checked against `self.limit` before allocating.
    fn tex(&mut self, rect: TexelRect, format: wgpu::TextureFormat) -> Tex {
        let fits = |a: i64, b: i64| b.saturating_sub(a) <= self.limit;
        let rect = if fits(rect.x0, rect.x1) && fits(rect.y0, rect.y1) {
            rect
        } else {
            self.oversize = true;
            TexelRect::new(0, 0, 0, 0)
        };
        let limit_u32 = u32::try_from(self.limit).unwrap_or(u32::MAX);
        let bw = bucket_side(width(rect).max(1), limit_u32);
        let bh = bucket_side(height(rect).max(1), limit_u32);
        if let Some(texture) = self.used.iter().find(|t| {
            Rc::strong_count(t) == 1 && t.format() == format && t.width() == bw && t.height() == bh
        }) {
            return Tex {
                view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
                texture: Rc::clone(texture),
                rect,
            };
        }
        let bytes = u64::from(bw) * u64::from(bh) * bytes_per_texel(format);
        if self.texture_bytes + bytes > self.texture_budget
            && self.used.iter().any(|t| Rc::strong_count(t) == 1)
        {
            self.finish_batch(true);
            self.used.retain(|texture| {
                if Rc::strong_count(texture) > 1 {
                    return true;
                }
                self.texture_bytes -= u64::from(texture.width())
                    * u64::from(texture.height())
                    * bytes_per_texel(texture.format());
                false
            });
        }
        let tex = self
            .pipelines
            .intermediate(self.device, format, (bw, bh), rect);
        self.texture_bytes += bytes;
        #[cfg(test)]
        {
            self.peak_texture_bytes = self.peak_texture_bytes.max(self.texture_bytes);
        }
        self.used.push(tex.texture.clone());
        tex
    }

    /// An intermediate over `rect` in `format`, cleared to transparent.
    fn blank(&mut self, rect: TexelRect, format: wgpu::TextureFormat) -> Tex {
        let tex = self.tex(rect, format);
        self.clear(&tex);
        tex
    }

    /// Clears `tex` to transparent.
    fn clear(&mut self, tex: &Tex) {
        let _ = self.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iced_texture_cache filter clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &tex.view,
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
    }

    /// A storage (or uniform) buffer of at least `size` bytes, from the pool
    /// (sizes kept by powers of two), returned after the submit.
    fn buffer(&mut self, uniform: bool, size: u64) -> wgpu::Buffer {
        let class = size.next_power_of_two().max(256);
        let pooled = {
            let mut pools = self.pipelines.pools();
            let Pools { buffers, bytes, .. } = &mut *pools;
            take(buffers, bytes, &(uniform, class))
        };
        let buffer = pooled.unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iced_texture_cache filter buffer"),
                size: class,
                usage: if uniform {
                    wgpu::BufferUsages::UNIFORM
                } else {
                    wgpu::BufferUsages::STORAGE
                } | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        self.buffer_bytes += class;
        self.used_buffers.push((uniform, class, buffer.clone()));
        buffer
    }

    fn draw(
        &mut self,
        entry: usize,
        out: &Tex,
        input: &wgpu::TextureView,
        second: Option<&wgpu::TextureView>,
        data: &[f32],
        params: Params,
    ) {
        let logical = (width(out.rect), height(out.rect));
        #[cfg(test)]
        if !out.rect.is_empty() {
            self.recorded_draws.push(RecordedDraw {
                entry,
                logical_width: logical.0,
                logical_height: logical.1,
                format: out.texture.format(),
            });
        }
        self.draw_into(
            entry,
            &out.view,
            logical,
            input,
            second,
            data,
            params,
            !out.rect.is_empty(),
            PASS_LABELS[entry],
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_into(
        &mut self,
        entry: usize,
        out: &wgpu::TextureView,
        logical: (u32, u32),
        input: &wgpu::TextureView,
        second: Option<&wgpu::TextureView>,
        data: &[f32],
        params: Params,
        draw: bool,
        label: &'static str,
    ) {
        if std::env::var_os("LUMINATE_BENCH_PIPELINES").is_some() {
            eprintln!(
                "overview filter pass: {label} input={}x{} output={}x{} logical={}x{} rel={:?} axis={} count={} wrap={} period={} flags={}",
                input.texture().width(),
                input.texture().height(),
                out.texture().width(),
                out.texture().height(),
                logical.0,
                logical.1,
                params.rel,
                params.axis,
                params.count,
                params.wrap,
                params.period,
                params.flags,
            );
        }
        let data = if data.is_empty() {
            &EMPTY_DATA[..]
        } else {
            data
        };
        let data_size = (data.len() * 4) as u64;
        if self.used_buffers.len() >= 2 * BATCH_DRAWS
            || (!self.used_buffers.is_empty()
                && self.buffer_bytes + data_size.next_power_of_two().max(256) + 256
                    > BATCH_BUFFER_BYTES)
        {
            self.finish_batch(false);
        }
        let storage = self.buffer(false, data_size);
        self.queue
            .write_buffer(&storage, 0, bytemuck::cast_slice(data));
        let params_size = std::mem::size_of::<Params>() as u64;
        let uniform = self.buffer(true, params_size);
        self.queue
            .write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iced_texture_cache filter bind group"),
            layout: &self.pipelines.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(input),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(second.unwrap_or(input)),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: binding(&storage, data_size),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: binding(&uniform, params_size),
                },
            ],
        });
        let pipeline = self.pipelines.pipeline(self.device, entry);
        let timer = crate::timing::begin_on(self.device, self.queue, label);
        let mut pass = self.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("iced_texture_cache filter pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: out,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: crate::timing::writes(timer.as_ref()),
            occlusion_query_set: None,
        });
        if draw && logical.0 > 0 && logical.1 > 0 {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_scissor_rect(0, 0, logical.0, logical.1);
            pass.draw(0..3, 0..1);
        }
        drop(pass);
        crate::timing::finish(timer, &mut self.encoder);
    }

    /// Mirrored backdrop blur: each axis over the box, mirrored at its ends
    /// (box mean where `Axis::mirrored_mean` holds, otherwise periodic
    /// reflection), then clamped.
    fn mirrored(&mut self, source: Tex, x: &Axis, y: &Axis) -> Tex {
        let bounds = source.rect;
        let horizontal = self.mirrored_axis(source, 0, x, false);
        let vertical = self.mirrored_axis(horizontal, 1, y, true);
        if vertical.rect == bounds {
            return vertical;
        }
        let out = self.tex(bounds, INTERMEDIATE);
        self.draw(
            PASS_BROADCAST,
            &out,
            &vertical.view,
            None,
            &[],
            Params {
                src_size: vertical.logical_size(),
                ..Params::default()
            },
        );
        out
    }

    fn mirrored_axis(&mut self, source: Tex, along: u32, axis: &Axis, clamp: bool) -> Tex {
        let b = source.rect;
        let (lo, hi) = if along == 0 {
            (b.x0, b.x1)
        } else {
            (b.y0, b.y1)
        };
        let n = hi - lo;
        if n <= 0 || b.is_empty() {
            return self.blank(b, INTERMEDIATE);
        }
        if axis.mirrored_mean(n.unsigned_abs()) {
            let line = if along == 0 {
                TexelRect::new(b.x0, b.y0, b.x0 + 1, b.y1)
            } else {
                TexelRect::new(b.x0, b.y0, b.x1, b.y0 + 1)
            };
            let out = self.tex(line, INTERMEDIATE);
            let weight = (1.0 / n as f64) as f32;
            self.draw(
                PASS_LINE,
                &out,
                &source.view,
                None,
                &[],
                Params {
                    src_size: source.logical_size(),
                    axis: along,
                    count: u32::try_from(n).unwrap_or(0),
                    flags: if clamp { FLAG_CLAMP } else { 0 },
                    color: [weight, 0.0, 0.0, 0.0],
                    ..Params::default()
                },
            );
            return out;
        }
        self.periodic_axis(source, along, axis, n, clamp)
    }

    /// Periodic reflection blur without extending the box past `n`.
    #[allow(clippy::too_many_lines)]
    fn periodic_axis(&mut self, source: Tex, along: u32, axis: &Axis, n: i64, clamp: bool) -> Tex {
        let b = source.rect;
        let lo = if along == 0 { b.x0 } else { b.y0 };
        let (axis_rect, place) = (
            |start, end| {
                if along == 0 {
                    TexelRect::new(start, b.y0, end, b.y1)
                } else {
                    TexelRect::new(b.x0, start, b.x1, end)
                }
            },
            |v: i64| {
                let v = i32::try_from(v).unwrap_or(0);
                if along == 0 { [v, 0] } else { [0, v] }
            },
        );
        let period_of = |p: i64| u32::try_from(p).unwrap_or(0);
        let taps = axis.taps();
        let count = u32::try_from(taps.weights().len()).unwrap_or(0);
        if axis.halvings() == 0 {
            let output = self.tex(b, INTERMEDIATE);
            self.draw(
                PASS_TAPS,
                &output,
                &source.view,
                None,
                taps.weights(),
                Params {
                    rel: place(taps.first().rem_euclid(2 * n)),
                    src_size: source.logical_size(),
                    axis: along,
                    count,
                    flags: if clamp { FLAG_CLAMP } else { 0 },
                    wrap: WRAP_MIRROR,
                    period: period_of(n),
                    ..Params::default()
                },
            );
            return output;
        }
        let mut period = n;
        let mut level = self.tex(axis_rect(0, period), INTERMEDIATE);
        self.draw(
            PASS_HALVE,
            &level,
            &source.view,
            None,
            &[],
            Params {
                rel: place((-1 - lo).rem_euclid(2 * n)),
                src_size: source.logical_size(),
                axis: along,
                wrap: WRAP_MIRROR,
                period: period_of(n),
                ..Params::default()
            },
        );
        drop(source);
        for _ in 1..axis.halvings() {
            let next_period = if period % 2 == 0 { period / 2 } else { period };
            let next = self.tex(axis_rect(0, next_period), INTERMEDIATE);
            self.draw(
                PASS_HALVE,
                &next,
                &level.view,
                None,
                &[],
                Params {
                    rel: place(period - 1),
                    src_size: level.logical_size(),
                    axis: along,
                    wrap: WRAP_PERIODIC,
                    period: period_of(period),
                    ..Params::default()
                },
            );
            level = next;
            period = next_period;
        }
        let hi = lo + n;
        let (m_lo, _) = axis.reconstruction(lo).expect("reduced");
        let (m_hi, _) = axis.reconstruction(hi - 1).expect("reduced");
        let blurred = self.tex(axis_rect(m_lo, m_hi.saturating_add(4)), INTERMEDIATE);
        self.draw(
            PASS_TAPS,
            &blurred,
            &level.view,
            None,
            taps.weights(),
            Params {
                rel: place(m_lo.saturating_add(taps.first()).rem_euclid(period)),
                src_size: level.logical_size(),
                axis: along,
                count,
                wrap: WRAP_PERIODIC,
                period: period_of(period),
                ..Params::default()
            },
        );
        drop(level);
        let output = self.tex(b, INTERMEDIATE);
        self.reconstruct(axis, &blurred, &output, along, lo, clamp, false);
        output
    }

    /// 4-channel separable blur (`Rgba16Float`).
    fn separable(&mut self, source: Tex, x: &Axis, y: &Axis, rect: TexelRect) -> Tex {
        let s = source.rect;
        if s.is_empty() || rect.is_empty() {
            return self.blank(rect, INTERMEDIATE);
        }
        let horizontal = self.axis(
            source,
            0,
            x,
            TexelRect::new(rect.x0, s.y0, rect.x1, s.y1),
            false,
        );
        self.axis(horizontal, 1, y, rect, true)
    }

    /// 1-channel separable blur (`R16Float`, 2 B/px), used by `Pass::Shadow`
    /// and directly reusable for box-shadow & text-shadow. When `from_alpha`
    /// is true, the first pass extracts `.a` from an RGBA source texture;
    /// otherwise it reads `.r` from an `R16Float` mask.
    fn separable_r16(
        &mut self,
        source: Tex,
        from_alpha: bool,
        x: &Axis,
        y: &Axis,
        rect: TexelRect,
    ) -> Tex {
        let s = source.rect;
        if s.is_empty() || rect.is_empty() {
            return self.blank(rect, SHADOW_INTERMEDIATE);
        }
        let horizontal = self.axis_r16(
            source,
            from_alpha,
            0,
            x,
            TexelRect::new(rect.x0, s.y0, rect.x1, s.y1),
            false,
        );
        self.axis_r16(horizontal, false, 1, y, rect, true)
    }

    /// One 4-channel axis (`Rgba16Float`).
    fn axis(&mut self, source: Tex, along: u32, axis: &Axis, out: TexelRect, clamp: bool) -> Tex {
        self.axis_impl(source, false, false, along, axis, out, clamp)
    }

    /// One 1-channel axis (`R16Float`).
    fn axis_r16(
        &mut self,
        source: Tex,
        from_alpha: bool,
        along: u32,
        axis: &Axis,
        out: TexelRect,
        clamp: bool,
    ) -> Tex {
        self.axis_impl(source, true, from_alpha, along, axis, out, clamp)
    }

    /// Shared separable axis implementation for 4-channel (`Rgba16Float`) and
    /// 1-channel (`R16Float`) blur passes.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn axis_impl(
        &mut self,
        source: Tex,
        scalar: bool,
        from_alpha: bool,
        along: u32,
        axis: &Axis,
        out: TexelRect,
        clamp: bool,
    ) -> Tex {
        let format = if scalar {
            SHADOW_INTERMEDIATE
        } else {
            INTERMEDIATE
        };
        let taps_pass = if scalar { PASS_TAPS_R } else { PASS_TAPS };
        let halve_pass = if scalar { PASS_HALVE_R } else { PASS_HALVE };
        let first_flag = if scalar && from_alpha {
            FLAG_FROM_ALPHA
        } else {
            0
        };
        let span = |r: TexelRect| {
            if along == 0 {
                (r.x0, r.x1)
            } else {
                (r.y0, r.y1)
            }
        };
        let with = |r: TexelRect, a: i64, b: i64| {
            if along == 0 {
                TexelRect::new(a, r.y0, b, r.y1)
            } else {
                TexelRect::new(r.x0, a, r.x1, b)
            }
        };
        let place = |v: i32| if along == 0 { [v, 0] } else { [0, v] };
        let taps = axis.taps();
        let (out_lo, out_hi) = span(out);
        if axis.halvings() == 0 {
            let output = self.tex(out, format);
            let (src_lo, _) = span(source.rect);
            if let Some(rel) = offset(out_lo + taps.first() - src_lo) {
                self.draw(
                    taps_pass,
                    &output,
                    &source.view,
                    None,
                    taps.weights(),
                    Params {
                        rel: place(rel),
                        src_size: source.logical_size(),
                        axis: along,
                        count: u32::try_from(taps.weights().len()).unwrap_or(0),
                        flags: first_flag | if clamp { FLAG_CLAMP } else { 0 },
                        ..Params::default()
                    },
                );
            } else {
                self.clear(&output);
            }
            return output;
        }
        let source_rect = source.rect;
        let mut level = source;
        let (mut start, mut end) = span(source_rect);
        for step in 0..axis.halvings() {
            let last = end - 1;
            let next_lo = (start - 2).div_euclid(2) + i64::from((start - 2).rem_euclid(2) != 0);
            let next_hi = (last + 1).div_euclid(2);
            let rect = with(source_rect, next_lo, next_hi + 1);
            let tex = self.tex(rect, format);
            let step_flag = if step == 0 { first_flag } else { 0 };
            if let Some(rel) = offset(2 * next_lo - 1 - start) {
                self.draw(
                    halve_pass,
                    &tex,
                    &level.view,
                    None,
                    &[],
                    Params {
                        rel: place(rel),
                        src_size: level.logical_size(),
                        axis: along,
                        flags: step_flag,
                        ..Params::default()
                    },
                );
            } else {
                self.clear(&tex);
            }
            level = tex;
            start = next_lo;
            end = next_hi + 1;
        }
        let (m_lo, _) = axis.reconstruction(out_lo).expect("reduced");
        let (m_hi, _) = axis.reconstruction(out_hi - 1).expect("reduced");
        let b_rect = with(source_rect, m_lo, m_hi.saturating_add(4));
        let blurred = self.tex(b_rect, format);
        if let Some(rel) = offset(m_lo + taps.first() - start) {
            self.draw(
                taps_pass,
                &blurred,
                &level.view,
                None,
                taps.weights(),
                Params {
                    rel: place(rel),
                    src_size: level.logical_size(),
                    axis: along,
                    count: u32::try_from(taps.weights().len()).unwrap_or(0),
                    ..Params::default()
                },
            );
        } else {
            self.clear(&blurred);
        }
        drop(level);
        let output = self.tex(out, format);
        self.reconstruct(axis, &blurred, &output, along, out_lo, clamp, scalar);
        output
    }

    /// Analytic cubic B-spline reconstruction computed directly in WGSL (zero
    /// CPU weight allocation or storage upload).
    #[allow(clippy::too_many_arguments)]
    fn reconstruct(
        &mut self,
        axis: &Axis,
        blurred: &Tex,
        output: &Tex,
        along: u32,
        out_lo: i64,
        clamp: bool,
        scalar: bool,
    ) {
        let (d, f0, inv_d) = reconstruct_params(axis, out_lo);
        let pass = if scalar {
            PASS_RECONSTRUCT_R
        } else {
            PASS_RECONSTRUCT
        };
        self.draw(
            pass,
            output,
            &blurred.view,
            None,
            &[],
            Params {
                src_size: blurred.logical_size(),
                axis: along,
                count: d,
                flags: if clamp { FLAG_CLAMP } else { 0 },
                color: [f0, inv_d, 0.0, 0.0],
                ..Params::default()
            },
        );
    }
}

#[cfg(test)]
mod helper_tests {
    use super::{
        SHADER, bucket_side, f16_to_f32, f32_to_f16, reconstruct_params, reduced_axis_extra,
        relative_offset,
    };

    #[test]
    fn effect_shader_validates_with_empty_capabilities() {
        let module = naga::front::wgsl::parse_str(SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(SHADER)));
        let _info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("effect.wgsl must validate under Capabilities::empty()");
        let entries: Vec<&str> = module
            .entry_points
            .iter()
            .filter(|ep| ep.stage == naga::ShaderStage::Fragment)
            .map(|ep| ep.name.as_str())
            .collect();
        assert_eq!(entries, super::ENTRIES);
        assert!(
            !SHADER.contains("guard(")
                && !SHADER.contains("pairwise")
                && !SHADER.contains("divide(")
                && !SHADER.contains("boundary["),
            "retired bit-exactness ceremony must not remain in effect.wgsl"
        );
    }

    #[test]
    fn bucket_side_coarsens_smooth_resizes_and_respects_limit() {
        assert_eq!(bucket_side(1, 8192), 1);
        assert_eq!(bucket_side(32, 8192), 32);
        assert_eq!(bucket_side(33, 8192), 64);
        assert_eq!(bucket_side(1920, 8192), 2048);
        assert_eq!(bucket_side(1080, 8192), 1280);
        assert_eq!(bucket_side(250, 256), 256);
        assert_eq!(bucket_side(256, 256), 256);

        // 96 frames of smooth resize 200..488 should collapse into a handful of
        // buckets rather than allocating 96 distinct texture dimensions.
        let mut buckets = std::collections::BTreeSet::new();
        for frame in 0..96_u32 {
            let side = 200 + 3 * frame;
            let b = bucket_side(side, 8192);
            assert!(b >= side && b <= 8192);
            assert!(b * 4 <= side * 5 + 256, "bucket {b} too large for {side}");
            let _ = buckets.insert(b);
        }
        assert!(
            buckets.len() <= 8,
            "expected coarse bucketing across smooth resize, got {} buckets: {buckets:?}",
            buckets.len()
        );
    }

    #[test]
    fn f16_round_trips_every_finite_half_pattern() {
        for bits in 0..=u16::MAX {
            let exp = (bits >> 10) & 0x1f;
            if exp == 31 {
                continue; // skip Inf/NaN
            }
            let f = f16_to_f32(bits);
            assert_eq!(f32_to_f16(f), bits, "bits={bits:#06x}, f={f}");
        }
        // Check typical unit-range values land within half an f16 ULP.
        for i in 0..=255_u32 {
            let v = i as f32 / 255.0;
            let rt = f16_to_f32(f32_to_f16(v));
            assert!((rt - v).abs() <= 5e-4, "i={i}: {rt} vs {v}");
        }
    }

    #[test]
    fn analytic_reconstruct_matches_axis_reconstruction() {
        use iced_animate::filter::kernel::{Accuracy, Axis};

        for (sigma, shift) in [(13.0, 0.0), (25.0, 3.3), (40.0, -2.1), (120.0, 0.5)] {
            let axis = Axis::new(sigma, shift, Accuracy::Standard);
            assert!(axis.halvings() > 0);
            for out_lo in [-37_i64, -1, 0, 5, 1024] {
                let (m_lo, _) = axis.reconstruction(out_lo).unwrap();
                let (d, f0, inv_d) = reconstruct_params(&axis, out_lo);
                for idx in 0..128_i64 {
                    let (want_m, want_w) = axis.reconstruction(out_lo + idx).unwrap();
                    let (block, phase) = if d > 0 {
                        let di = i64::from(d);
                        (idx / di, idx % di)
                    } else {
                        (0, idx)
                    };
                    let q = f0 + (phase as f32) * inv_d;
                    let whole = q.floor() as i64;
                    let first = block + whole;
                    let f = q - (whole as f32);
                    let omf = 1.0 - f;
                    let f2 = f * f;
                    let f3 = f2 * f;
                    let got_w = [
                        omf * omf * omf / 6.0,
                        (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0,
                        (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0,
                        f3 / 6.0,
                    ];
                    assert_eq!(
                        first,
                        want_m - m_lo,
                        "sigma={sigma} shift={shift} out_lo={out_lo} idx={idx}"
                    );
                    for c in 0..4 {
                        assert!(
                            (got_w[c] - want_w[c]).abs() < 1e-6,
                            "weight {c}: {} vs {} (sigma={sigma} shift={shift} out_lo={out_lo} idx={idx})",
                            got_w[c],
                            want_w[c]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn relative_offset_narrows_after_subtraction() {
        assert_eq!(
            relative_offset(i64::from(i32::MAX) + 17, i64::from(i32::MAX) + 9),
            Some(8)
        );
        assert_eq!(relative_offset(i64::MIN, 1), None);
    }

    #[test]
    fn reduced_shadow_axes_reserve_reconstruction_tail() {
        assert_eq!(reduced_axis_extra(false), 0);
        assert_eq!(reduced_axis_extra(true), 4);
    }
}
