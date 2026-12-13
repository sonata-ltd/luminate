//! CSS filters on wgpu: the passes of a plan in `shader/effect.wgsl` on
//! half-float intermediates (`Rgba16Float`, and `R16Float` for a shadow's
//! one-channel blur), or full floats where the plan asks for them
//! ([`Plan::precise`](super::Plan::precise)), with analytic sRGB cache
//! conversion, analytic rounded-rect coverage, analytic WGSL cubic B-spline
//! reconstruction, and a bucketed intermediate texture pool.
//!
//! Each draw's parameters and data (matrix coefficients, taps) go into one
//! slot of a uniform ring, uploaded once per batch of draws and bound at a
//! dynamic offset.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use iced_core::Size;

use super::{Axis, FilterJob, Pass, Plan, Taps, TexelRect};

#[path = "gpu_tiled.rs"]
mod tiled;

#[cfg(test)]
#[path = "gpu_pipeline_tests.rs"]
mod pipeline_tests;

/// The single consolidated filter shader module.
const SHADER: &str = include_str!("../shader/effect.wgsl");

/// The half-float intermediates: four channels, and a shadow's one.
const HALF: Formats = Formats {
    rgba: wgpu::TextureFormat::Rgba16Float,
    r: wgpu::TextureFormat::R16Float,
};

/// The full-float intermediates of a [`Plan::precise`] plan.
const FULL: Formats = Formats {
    rgba: wgpu::TextureFormat::Rgba32Float,
    r: wgpu::TextureFormat::R32Float,
};

/// The intermediate formats a run draws into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Formats {
    rgba: wgpu::TextureFormat,
    r: wgpu::TextureFormat,
}

impl Formats {
    /// Which pipeline set draws into these formats.
    fn index(self) -> usize {
        usize::from(self == FULL)
    }
}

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
const PASS_MASK_DIRECT: usize = 12;
const PIPELINE_COUNT: usize = 13;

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
    "fs_mask_direct",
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
    "filter mask direct",
];

/// Draws per batch: the uniform ring's slots. A batch's slots are uploaded
/// with one queue write before its commands are submitted.
const BATCH_DRAWS: usize = 64;

/// The most data (matrix coefficients or taps) one draw reads, in floats:
/// [`MAX_MATRIX_STAGES`](super::MAX_MATRIX_STAGES) matrices of 20, or the
/// most taps an axis has (77), with room. Mirrors `effect.wgsl`'s
/// `array<vec4<f32>, 256>`.
const DATA_FLOATS: usize = 1024;

/// The bytes a slot binds: the WGSL `Slot` struct (`Params`, then the data).
const SLOT_BYTES: u64 = std::mem::size_of::<Params>() as u64 + DATA_FLOATS as u64 * 4;

const FLAG_CLAMP: u32 = 1;
const FLAG_GAMMA: u32 = 2;
const FLAG_MASKED: u32 = 4;
const FLAG_FROM_ALPHA: u32 = 8;
const FLAG_ALPHA_MASK: u32 = 16;
const FLAG_ACCUM: u32 = 32;

/// One GPU-resident source texture part covering a region of the filter's
/// lattice.
///
/// `storage_rect` is the full lattice rectangle stored in `view` (texel
/// `(0, 0)` of `view` corresponds to `(storage_rect.x0, storage_rect.y0)`).
/// `owned_rect` (`⊆ storage_rect`) is the non-overlapping lattice region owned
/// by this part; regions outside all parts' `owned_rect`s read as transparent
/// zero.
#[derive(Clone, Copy)]
pub(crate) struct GpuSourcePart<'a> {
    /// Sampled GPU texture view (hardware-decoded render view in store format).
    pub(crate) view: &'a wgpu::TextureView,
    /// Full lattice rectangle stored in `view`.
    pub(crate) storage_rect: TexelRect,
    /// Non-overlapping lattice rectangle owned by this part (`⊆ storage_rect`).
    pub(crate) owned_rect: TexelRect,
}

/// On-demand GPU tile provider callback: given a bounded lattice rectangle
/// (`width <= limit && height <= limit`), returns `Some((view, storage_rect))`
/// containing the requested texels in store format, or `None` if the region is
/// completely transparent.
///
/// After each invocation, the filter submits its GPU load pass before calling
/// the provider again, so callers may safely reuse a single GPU scratch
/// texture across invocations.
pub(crate) type GpuTileProvider<'a> =
    &'a mut dyn FnMut(TexelRect) -> Option<(Arc<wgpu::TextureView>, TexelRect)>;

/// GPU-resident source input to [`FilterPipelines::run_source_masked`] and
/// [`FilterPipelines::run_source_stored_masked`].
///
/// All rectangles are expressed in the [`FilterJob`]'s global lattice
/// (`job.in_lattice(...)`).
pub(crate) enum GpuSource<'a> {
    /// A single GPU texture covering `rect`.
    Single {
        /// Hardware-decoded render view in store format.
        view: &'a wgpu::TextureView,
        /// Lattice rectangle stored in `view`.
        rect: TexelRect,
    },
    /// Multiple GPU textures covering disjoint `owned_rect`s within `bounds`.
    /// Regions outside all parts' `owned_rect`s read as transparent zero.
    Multipart {
        /// Bounding lattice rectangle of the logical source.
        bounds: TexelRect,
        /// Source parts in lattice coordinates.
        parts: &'a [GpuSourcePart<'a>],
    },
    /// On-demand GPU tile provider covering `bounds`, invoked only for bounded
    /// lattice tiles (`width <= limit && height <= limit`) needed by the
    /// filter.
    Tiled {
        /// Bounding lattice rectangle of the logical source.
        bounds: TexelRect,
        /// Tile provider returning a GPU texture view and its `storage_rect`.
        provider: GpuTileProvider<'a>,
    },
}

impl GpuSource<'_> {
    /// Bounding lattice rectangle of this logical source.
    fn bounds(&self) -> TexelRect {
        match self {
            Self::Single { rect, .. } => *rect,
            Self::Multipart { bounds, .. } | Self::Tiled { bounds, .. } => *bounds,
        }
    }
}

/// GPU single-channel `R8Unorm` alpha mask bound to `@binding(1) second`
/// during `fs_store` or `fs_mask_direct`.
#[derive(Clone, Copy)]
pub(crate) struct GpuAlphaMask<'a> {
    /// Sampled `R8Unorm` texture view.
    pub(crate) view: &'a wgpu::TextureView,
    /// Full physical size of `view` in texels.
    pub(crate) size: Size<u32>,
    /// Sub-window origin `[x, y]` added to target texel coordinates.
    pub(crate) origin: [i32; 2],
}

/// Reads index `i` of a box `period` long mirrored at its ends (period
/// `2·period`): `i mod 2p`, folded back past `p`.
const WRAP_MIRROR: u32 = 1;

/// Reads index `i` of one period of a periodic level: `i mod period`.
const WRAP_PERIODIC: u32 = 2;

/// The WGSL `Params` uniform (128 bytes, 16-byte aligned).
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
    /// Offset of `input`'s first texel along `axis` relative to the mirror box's
    /// origin (`src_lo - mirror_lo`), subtracted after reflection.
    mirror_offset: i32,
    /// Added to an output texel's index to place it in `mask_rect`'s frame
    /// (`CornerMask::relative_to`).
    mask_origin: [i32; 2],
    color: [f32; 4],
    mask_rect: [f32; 4],
    mask_radii: [f32; 4],
    /// The vertical radii beside `mask_radii` (equal for a circle).
    mask_radii_y: [f32; 4],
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
        wgpu::TextureFormat::Rgba32Float => 16,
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
    /// Group 0: the input textures, per draw.
    layout: wgpu::BindGroupLayout,
    /// Group 1: the uniform ring, per batch, at a dynamic offset.
    slot_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    /// Per [`Formats::index`]: half-float, then full-float intermediates.
    passes: [[OnceLock<wgpu::RenderPipeline>; PIPELINE_COUNT]; 2],
    /// Whether full-float intermediates can be drawn into here.
    full: bool,
    /// The ring slot stride: [`SLOT_BYTES`] at the device's offset
    /// alignment.
    slot_stride: u64,
    format: wgpu::TextureFormat,
    /// Whether this pipeline's device is Mesa llvmpipe OpenGL.
    llvmpipe_gl: bool,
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
/// bucket_h)` and uniform rings keyed by size, each with
/// its byte footprint, recency clock, and idle frame count.
#[derive(Default)]
struct Pools {
    textures: Vec<Kept<(wgpu::TextureFormat, u32, u32), wgpu::Texture>>,
    buffers: Vec<Kept<u64, wgpu::Buffer>>,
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

    fn put_buffer(&mut self, buffer: wgpu::Buffer) {
        let size = buffer.size();
        self.clock += 1;
        self.bytes += size;
        self.buffers.push(Kept {
            key: size,
            item: buffer,
            bytes: size,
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

/// RGBA texels as the bytes of an `Rgba16Float` or `Rgba32Float` texture.
fn encode_texels(format: wgpu::TextureFormat, texels: &[[f32; 4]]) -> Vec<u8> {
    if format == FULL.rgba {
        return bytemuck::cast_slice(texels).to_vec();
    }
    let halfs: Vec<u16> = texels.iter().flatten().map(|&c| f32_to_f16(c)).collect();
    bytemuck::cast_slice(&halfs).to_vec()
}

/// One channel of a float texture's bytes at `at`, as `f32`.
fn decode_channel(format: wgpu::TextureFormat, bytes: &[u8], at: usize) -> f32 {
    match format {
        wgpu::TextureFormat::Rgba32Float | wgpu::TextureFormat::R32Float => {
            f32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().expect("four bytes"))
        }
        _ => f16_to_f32(u16::from_le_bytes([bytes[at * 2], bytes[at * 2 + 1]])),
    }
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

/// Whether `device` can draw into `Rgba32Float` and `R32Float` textures.
/// WebGPU guarantees it; a GLES device needs `EXT_color_buffer_float`, so the
/// answer is what creating one such target reports.
fn renders_full_floats(device: &wgpu::Device) -> bool {
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    for format in [FULL.rgba, FULL.r] {
        drop(device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iced_texture_cache filter full-float probe"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }));
    }
    // Native error scopes resolve at once; anything else counts as "no".
    let mut scope = std::pin::pin!(device.pop_error_scope());
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    matches!(
        std::future::Future::poll(scope.as_mut(), &mut context),
        std::task::Poll::Ready(None)
    )
}

impl FilterPipelines {
    /// The pass `entry` drawing into `formats` (the store pass into the
    /// store's format), built on first use from the one shader module.
    fn pipeline(
        &self,
        device: &wgpu::Device,
        entry: usize,
        formats: Formats,
    ) -> &wgpu::RenderPipeline {
        self.passes[formats.index()][entry].get_or_init(|| {
            let started = std::time::Instant::now();
            let target = match entry {
                PASS_STORE | PASS_MASK_DIRECT => self.format,
                PASS_TAPS_R | PASS_HALVE_R | PASS_RECONSTRUCT_R => formats.r,
                _ => formats.rgba,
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
            log::debug!(
                "filter pipeline {} into {target:?} built in {} µs",
                ENTRIES[entry],
                started.elapsed().as_micros()
            );
            pipeline
        })
    }

    #[cfg(test)]
    fn constructed(&self) -> usize {
        self.passes
            .iter()
            .flatten()
            .filter(|p| p.get().is_some())
            .count()
    }

    /// Builds the filter shader module and bind-group layouts for a store of
    /// textures of `format`.
    pub(crate) fn new(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        llvmpipe_gl: bool,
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
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache filter textures"),
            entries: &[texture(0), texture(1)],
        });
        let slot_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache filter uniform ring"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(SLOT_BYTES),
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache filter pipeline layout"),
            bind_group_layouts: &[&layout, &slot_layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache filter shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(1);
        Self {
            layout,
            slot_layout,
            pipeline_layout,
            shader,
            passes: std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new())),
            full: renders_full_floats(device),
            slot_stride: SLOT_BYTES.div_ceil(alignment) * alignment,
            format,
            llvmpipe_gl,
            pools: std::sync::Mutex::new(Pools::default()),
            largest: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// The intermediates a run of `plan` draws into: full floats where it
    /// asks for them and the device can draw into them, half floats
    /// otherwise.
    fn formats(&self, plan: &Plan) -> Formats {
        if plan.precise() && self.full {
            FULL
        } else {
            HALF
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

    /// Whether this pipeline runs with the Mesa llvmpipe GL workarounds.
    #[cfg(test)]
    pub(crate) fn is_llvmpipe_gl(&self) -> bool {
        self.llvmpipe_gl
    }

    /// Number of uniform ring buffers currently cached in the reuse pool.
    #[cfg(test)]
    pub(crate) fn pooled_ring_count(&self) -> usize {
        self.pools().buffers.len()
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
    fn release(&self, textures: Vec<Rc<wgpu::Texture>>, ring: Option<wgpu::Buffer>) {
        let mut pools = self.pools();
        for texture in textures {
            pools.put_texture(Rc::unwrap_or_clone(texture));
        }
        if let Some(ring) = ring
            && !self.llvmpipe_gl
        {
            pools.put_buffer(ring);
        }
        pools.trim();
    }

    /// A uniform ring of `size` bytes, from the pool when one is free.
    fn ring(&self, device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        let pooled = {
            let mut pools = self.pools();
            let Pools { buffers, bytes, .. } = &mut *pools;
            take(buffers, bytes, &size)
        };
        pooled.unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iced_texture_cache filter uniform ring"),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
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
    /// `target` (or a newly allocated target of `job.size()`).
    #[cfg(test)]
    pub(crate) fn run_stored_read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &crate::stored_view::ReadView,
        source_size: Size<u32>,
        job: &FilterJob,
        target: Option<crate::stored_view::StoredView>,
    ) -> Option<crate::stored_view::StoredView> {
        self.run_stored_read_masked(device, queue, source, source_size, job, None, target)
    }

    /// Filters a `ReadView` through its hardware-decoded render view into
    /// `target` (or a newly allocated target of `job.size()`), optionally
    /// multiplying by a fused single-channel `R8Unorm` alpha mask. Returns
    /// `None` cleanly if `target` is `None` and `job.size()` exceeds the
    /// device's texture dimension limit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_stored_read_masked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &crate::stored_view::ReadView,
        source_size: Size<u32>,
        job: &FilterJob,
        alpha_mask: Option<GpuAlphaMask<'_>>,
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
        self.run_masked(
            device,
            queue,
            source.render(),
            source_size,
            job,
            alpha_mask,
            Some(target.render().clone()),
        )?;
        Some(target)
    }

    /// Filters a `ReadView` representing `source_rect` in the job's lattice
    /// rather than starting at the source's local `(0, 0)`, optionally
    /// multiplying by a fused single-channel `R8Unorm` alpha mask.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_stored_read_rect_masked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &crate::stored_view::ReadView,
        source_rect: TexelRect,
        job: &FilterJob,
        alpha_mask: Option<GpuAlphaMask<'_>>,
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
            alpha_mask,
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
        domains_fit(
            job.plan(),
            job.in_lattice(source),
            job.in_lattice(job.target_rect()),
            job.mirror().map(|bounds| job.in_lattice(bounds)),
            side_limit(device),
        )
    }

    /// Runs `job` from one finite logical cache store supplied texel by texel
    /// (`sample` returns native cache RGBA bytes) on the CPU, then uploads
    /// the result into a new target. Returns `None` cleanly if `job.size()`
    /// exceeds the device's texture limit.
    #[cfg(test)]
    pub(crate) fn run_streamed_stored(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: TexelRect,
        job: &FilterJob,
        sample: impl Fn(i64, i64) -> [u8; 4],
    ) -> Option<crate::stored_view::StoredView> {
        self.run_streamed_stored_masked(device, queue, source, job, None, sample)
    }

    /// [`run_streamed_stored`](Self::run_streamed_stored) with an optional
    /// GPU `R8Unorm` alpha mask multiplied in a single direct pass after upload.
    #[cfg(test)]
    pub(crate) fn run_streamed_stored_masked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: TexelRect,
        job: &FilterJob,
        alpha_mask: Option<GpuAlphaMask<'_>>,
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
        let bytes = if self.format.is_srgb() {
            super::run_streamed_bytes(
                source,
                job,
                sample,
                super::cache_to_working,
                super::working_to_cache,
            )
        } else {
            super::run_streamed_bytes(source, job, sample, super::decode_rgba, super::encode_rgba)
        };
        let uploaded = self.stored_target(device, job.size());
        if job.size().width > 0 && job.size().height > 0 {
            queue.write_texture(
                uploaded.render().texture().as_image_copy(),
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
        let Some(mask) = alpha_mask else {
            return Some(uploaded);
        };
        let target = self.stored_target(device, job.size());
        let rect = TexelRect::new(
            0,
            0,
            i64::from(job.size().width),
            i64::from(job.size().height),
        );
        let identity = FilterJob::new(
            Arc::new(Plan::default()),
            (0, 0),
            job.size(),
            job.scale(),
            None,
        );
        let mut run = Run::new(
            self,
            device,
            queue,
            "iced_texture_cache filter mask direct",
            HALF,
        );
        run.mask_direct(
            target.render(),
            uploaded.render(),
            rect,
            &identity,
            rect,
            None,
            mask,
        );
        run.submit();
        Some(target)
    }

    /// Runs `job` on `source` (of `source_size`) into `target` (or a new
    /// texture of the job's size), returning `None` cleanly if a new target
    /// would exceed the device's texture dimension limit.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        source_size: Size<u32>,
        job: &FilterJob,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Option<Arc<wgpu::TextureView>> {
        self.run_masked(device, queue, source, source_size, job, None, target)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_masked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        source_size: Size<u32>,
        job: &FilterJob,
        alpha_mask: Option<GpuAlphaMask<'_>>,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Option<Arc<wgpu::TextureView>> {
        let source_rect = job.in_lattice(TexelRect::new(
            0,
            0,
            i64::from(source_size.width),
            i64::from(source_size.height),
        ));
        self.run_input_rect(device, queue, source, source_rect, job, alpha_mask, target)
    }

    /// Runs `job` on a [`GpuSource`] (single texture, multipart textures, or
    /// on-demand GPU tile provider) into `target` (or a newly allocated
    /// [`StoredView`](crate::stored_view::StoredView) of `job.size()`),
    /// optionally multiplying by a fused single-channel `R8Unorm` alpha mask.
    ///
    /// Executes strictly on the GPU in bounded tiles whenever domains exceed
    /// [`side_limit`] or the source is multipart / tiled, with zero CPU
    /// readbacks. Returns `None` cleanly if `target` is `None` and
    /// `job.size()` exceeds the device's hardware texture dimension limit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_source_stored_masked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: GpuSource<'_>,
        job: &FilterJob,
        alpha_mask: Option<GpuAlphaMask<'_>>,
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
        self.run_source_masked(
            device,
            queue,
            source,
            job,
            alpha_mask,
            Some(target.render().clone()),
        )?;
        Some(target)
    }

    /// Runs `job` on a [`GpuSource`] into `target` (or a new texture view of
    /// `job.size()`), optionally multiplying by a fused single-channel
    /// `R8Unorm` alpha mask.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_source_masked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut source: GpuSource<'_>,
        job: &FilterJob,
        alpha_mask: Option<GpuAlphaMask<'_>>,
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
        let formats = self.formats(plan);
        let out_rect = job.in_lattice(job.target_rect());
        let mirror = job.mirror().map(|bounds| job.in_lattice(bounds));
        let mut target = target;
        if let GpuSource::Single {
            view,
            rect: source_rect,
        } = source
        {
            // Single-pass clip-path/mask direct path: no filter passes means
            // zero float intermediates — read cache format + R8Unorm mask
            // straight into the cache-format target.
            if plan.passes().is_empty()
                && let Some(mask) = alpha_mask
            {
                let target = target.unwrap_or_else(|| self.target(device, job.size()));
                let mut run = Run::new(
                    self,
                    device,
                    queue,
                    "iced_texture_cache filter mask direct",
                    HALF,
                );
                run.mask_direct(&target, view, source_rect, job, out_rect, mirror, mask);
                run.submit();
                return Some(target);
            }
            let limit = side_limit(device);
            if domains_fit(plan, source_rect, out_rect, mirror, limit) {
                let needed = domains(plan, source_rect, out_rect, mirror);
                let mut run = Run::new(self, device, queue, "iced_texture_cache filter", formats);
                let current = run.load(view, job, needed[0], source_rect);
                let current = run.passes(plan, &needed, mirror, current);
                if !run.oversize {
                    let target = target.unwrap_or_else(|| self.target(device, job.size()));
                    run.store_window(&target, &current, out_rect, out_rect, true, alpha_mask);
                    run.submit();
                    return Some(target);
                }
                run.abandon();
            } else if let Some(side) = tile_side(plan, source_rect, out_rect, mirror, limit) {
                let resolved = target
                    .take()
                    .unwrap_or_else(|| self.target(device, job.size()));
                let mut ok = true;
                for (index, tile) in tiles(out_rect, side).into_iter().enumerate() {
                    let needed = domains(plan, source_rect, tile, mirror);
                    let mut run =
                        Run::new(self, device, queue, "iced_texture_cache filter", formats);
                    let current = run.load(view, job, needed[0], source_rect);
                    let current = run.passes(plan, &needed, mirror, current);
                    if run.oversize {
                        run.abandon();
                        ok = false;
                        break;
                    }
                    run.store_window(&resolved, &current, out_rect, tile, index == 0, alpha_mask);
                    run.submit();
                }
                if ok {
                    return Some(resolved);
                }
                target = Some(resolved);
            }
        }

        let target = target.unwrap_or_else(|| self.target(device, job.size()));
        if tiled::run_tiled_gpu(self, device, queue, &mut source, job, alpha_mask, &target) {
            return Some(target);
        }

        // Defensive fallback only for pathological `limit < 4` or 32-bit
        // mirrored period overflow (`n > i32::MAX / 2`).
        if let GpuSource::Single {
            view,
            rect: source_rect,
        } = source
        {
            crate::diagnostics::add(|local| &local.gpu_filter_executor_fallbacks, 1);
            return self.through_executor_masked(
                device,
                queue,
                view,
                source_rect,
                job,
                alpha_mask,
                Some(target),
            );
        }
        log::warn!(
            "skipping tiled GPU filter: limit {} or mirror period exceeds shader addressing",
            side_limit(device)
        );
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn run_input_rect(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        source_rect: TexelRect,
        job: &FilterJob,
        alpha_mask: Option<GpuAlphaMask<'_>>,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Option<Arc<wgpu::TextureView>> {
        self.run_source_masked(
            device,
            queue,
            GpuSource::Single {
                view: source,
                rect: source_rect,
            },
            job,
            alpha_mask,
            target,
        )
    }

    #[cfg(test)]
    fn through_executor(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        source_rect: TexelRect,
        job: &FilterJob,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Option<Arc<wgpu::TextureView>> {
        self.through_executor_masked(device, queue, source, source_rect, job, None, target)
    }

    /// Bounded streaming fallback for a job whose intermediate exceeds
    /// [`side_limit`]: validates the output target size before allocating,
    /// loads source tiles on demand into a bounded LRU tile cache (never
    /// materialising the full oversized domain in host RAM), runs
    /// [`Plan::run_streamed`] / [`Plan::run_mirrored_streamed`] over bounded
    /// output tiles, and stores each tile with a scissor rect.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn through_executor_masked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        source_rect: TexelRect,
        job: &FilterJob,
        alpha_mask: Option<GpuAlphaMask<'_>>,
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
            let mut run = Run::new(self, device, queue, "iced_texture_cache filter load", HALF);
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
            let mut run = Run::new(self, device, queue, "iced_texture_cache filter store", HALF);
            let uploaded = run.tex(tile, HALF.rgba);
            let (w, h) = (width(tile), height(tile));
            if w > 0 && h > 0 {
                queue.write_texture(
                    uploaded.texture.as_image_copy(),
                    &encode_texels(HALF.rgba, output.texels()),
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
            run.store_window(&target, &uploaded, out_rect, tile, index == 0, alpha_mask);
            run.submit();
        }
        Some(target)
    }

    /// Runs the passes of `plan` on `input` (premultiplied `f32` texels,
    /// transparent outside), mirrored at `mirror` when given, reading back
    /// the last intermediate over `output`. For tests.
    #[cfg(any(test, feature = "internal-testing"))]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn run_f32(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        plan: &Plan,
        input: &super::Image,
        output: TexelRect,
        mirror: Option<TexelRect>,
    ) -> super::Image {
        let needed = domains(plan, input.rect(), output, mirror);
        let executor = || {
            let drawn = match mirror {
                Some(bounds) => plan.run_mirrored(input, bounds),
                None => plan.run(input, output),
            };
            let mut out = super::Image::new(output);
            for y in output.y0..output.y1 {
                for x in output.x0..output.x1 {
                    out.set(x, y, drawn.at(x, y));
                }
            }
            out
        };
        let formats = self.formats(plan);
        let mut run = Run::new(
            self,
            device,
            queue,
            "iced_texture_cache filter readback",
            formats,
        );
        let first = needed[0];
        let limit = run.limit;
        if first.x1.saturating_sub(first.x0) > limit || first.y1.saturating_sub(first.y0) > limit {
            run.abandon();
            return executor();
        }
        let (w, h) = (width(first).max(1), height(first).max(1));
        let upload = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iced_texture_cache filter test input"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: formats.rgba,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut texels = Vec::with_capacity(w as usize * h as usize);
        for y in 0..i64::from(h) {
            for x in 0..i64::from(w) {
                texels.push(if first.is_empty() {
                    [0.0; 4]
                } else {
                    input.at(first.x0 + x, first.y0 + y)
                });
            }
        }
        let bytes = encode_texels(formats.rgba, &texels);
        queue.write_texture(
            upload.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * bytes_per_texel(formats.rgba) as u32),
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
        let last = run.passes(plan, &needed, mirror, current);
        if run.oversize {
            run.abandon();
            return executor();
        }
        let (texels, stride) = run.read_back(&last);
        let mut out = super::Image::new(output);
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

/// Whether one mirrored axis pass over `out_lo..out_hi` inside `m_lo..m_hi`
/// (reading `src_lo..src_hi`) fits GPU intermediates of side `limit` and `i32`
/// shader addressing.
#[allow(clippy::too_many_arguments)]
fn mirrored_axis_fits(
    axis: &Axis,
    src_lo: i64,
    src_hi: i64,
    out_lo: i64,
    out_hi: i64,
    m_lo: i64,
    m_hi: i64,
    limit: i64,
) -> bool {
    if out_hi <= out_lo || m_hi <= m_lo {
        return true;
    }
    let n = m_hi - m_lo;
    if axis.mirrored_mean(n.unsigned_abs()) {
        return n <= limit && u32::try_from(n).is_ok();
    }
    let Some(two_n) = n.checked_mul(2) else {
        return false;
    };
    if i32::try_from(two_n).is_err()
        || u32::try_from(n).is_err()
        || i32::try_from(src_lo.saturating_sub(m_lo)).is_err()
    {
        return false;
    }
    let out_w = out_hi - out_lo;
    if out_w > limit {
        return false;
    }
    let taps = axis.taps();
    let count = i64::try_from(taps.weights().len()).unwrap_or(i64::MAX);
    if axis.halvings() == 0 {
        return two_n
            .checked_add(out_w)
            .and_then(|v| v.checked_add(count))
            .is_some_and(|max_i| i32::try_from(max_i).is_ok());
    }
    let (ranges, (b_lo, b_hi_excl)) = super::run::reduced_level_ranges(axis, out_lo, out_hi);
    let blurred_w = b_hi_excl.saturating_sub(b_lo);
    if blurred_w > limit {
        return false;
    }
    let full_box = src_lo == m_lo && src_hi == m_hi;
    let l1_w = ranges[0].1.saturating_sub(ranges[0].0);
    if full_box && n <= limit && l1_w >= n {
        // Periodic path allocates `period <= n` per halving level and `blurred_w`.
        return two_n
            .checked_add(n.saturating_mul(2))
            .and_then(|v| v.checked_add(3))
            .is_some_and(|max_i| i32::try_from(max_i).is_ok());
    }
    if ranges.iter().any(|&(lo, hi)| hi.saturating_sub(lo) > limit) {
        return false;
    }
    two_n
        .checked_add(l1_w.saturating_mul(2))
        .and_then(|v| v.checked_add(3))
        .is_some_and(|max_i| i32::try_from(max_i).is_ok())
}

/// Whether one unmirrored axis pass reading `src_lo..src_hi` and producing
/// `out_lo..out_hi` fits GPU intermediates of side `limit`.
///
/// Full-resolution domains (`src_lo..src_hi` and `out_lo..out_hi`) are checked
/// directly against `limit`; the reconstruction tail (`m_lo..m_hi + 4`) and
/// halving pyramid levels are checked on the reduced grid where they actually
/// allocate.
fn unmirrored_axis_fits(
    axis: &Axis,
    src_lo: i64,
    src_hi: i64,
    out_lo: i64,
    out_hi: i64,
    limit: i64,
) -> bool {
    if src_hi <= src_lo || out_hi <= out_lo {
        return true;
    }
    if src_hi.saturating_sub(src_lo) > limit || out_hi.saturating_sub(out_lo) > limit {
        return false;
    }
    if axis.halvings() == 0 {
        return true;
    }
    let mut start = src_lo;
    let mut end = src_hi;
    for _ in 0..axis.halvings() {
        let last = end - 1;
        let next_lo = (start - 2).div_euclid(2) + i64::from((start - 2).rem_euclid(2) != 0);
        let next_hi = (last + 1).div_euclid(2);
        let next_end = next_hi.saturating_add(1);
        if next_end.saturating_sub(next_lo) > limit {
            return false;
        }
        start = next_lo;
        end = next_end;
    }
    let Some((m_lo, _)) = axis.reconstruction(out_lo) else {
        return false;
    };
    let Some((m_hi, _)) = axis.reconstruction(out_hi - 1) else {
        return false;
    };
    m_hi.saturating_add(4).saturating_sub(m_lo) <= limit
}

/// Whether every domain and intermediate texture of `plan` drawing `output`
/// from `source` (mirrored at `mirror`) fits a texture of side `limit`.
fn domains_fit(
    plan: &Plan,
    source: TexelRect,
    output: TexelRect,
    mirror: Option<TexelRect>,
    limit: i64,
) -> bool {
    let needed = domains(plan, source, output, mirror);
    for rect in &needed {
        if !rect.is_empty() && (i64::from(width(*rect)) > limit || i64::from(height(*rect)) > limit)
        {
            return false;
        }
    }
    for (i, pass) in plan.passes().iter().enumerate() {
        let src = needed[i];
        let out = needed[i + 1];
        if src.is_empty() || out.is_empty() {
            continue;
        }
        match pass {
            Pass::Matrix(_) => {}
            Pass::Blur(blur) => {
                if let Some(mirror) = mirror {
                    if !mirrored_axis_fits(
                        blur.x(),
                        src.x0,
                        src.x1,
                        out.x0,
                        out.x1,
                        mirror.x0,
                        mirror.x1,
                        limit,
                    ) || !mirrored_axis_fits(
                        blur.y(),
                        src.y0,
                        src.y1,
                        out.y0,
                        out.y1,
                        mirror.y0,
                        mirror.y1,
                        limit,
                    ) {
                        return false;
                    }
                } else if !unmirrored_axis_fits(blur.x(), src.x0, src.x1, out.x0, out.x1, limit)
                    || !unmirrored_axis_fits(blur.y(), src.y0, src.y1, out.y0, out.y1, limit)
                {
                    return false;
                }
            }
            Pass::Shadow(shadow) => {
                if !unmirrored_axis_fits(shadow.x(), src.x0, src.x1, out.x0, out.x1, limit)
                    || !unmirrored_axis_fits(shadow.y(), src.y0, src.y1, out.y0, out.y1, limit)
                {
                    return false;
                }
            }
            Pass::TextShadows(shadows) => {
                for shadow in shadows {
                    if !unmirrored_axis_fits(shadow.x(), src.x0, src.x1, out.x0, out.x1, limit)
                        || !unmirrored_axis_fits(shadow.y(), src.y0, src.y1, out.y0, out.y1, limit)
                    {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// The side of the output tiles a `plan` over `output` (unmirrored or
/// mirrored at `mirror`) can run in on the GPU, every tile's domains fitting
/// a texture of side `limit`: the largest power-of-two fraction of `limit`
/// that works, `None` when not even 64 does (the reach itself is past a
/// texture).
fn tile_side(
    plan: &Plan,
    source: TexelRect,
    output: TexelRect,
    mirror: Option<TexelRect>,
    limit: i64,
) -> Option<i64> {
    let mut side = limit;
    while side >= 64 {
        let across = |lo: i64, hi: i64| (hi.saturating_sub(lo) / side).saturating_add(1);
        if across(output.x0, output.x1).saturating_mul(across(output.y0, output.y1)) > 16_384 {
            return None;
        }
        if tiles(output, side)
            .into_iter()
            .all(|tile| domains_fit(plan, source, tile, mirror, limit))
        {
            return Some(side);
        }
        side /= 2;
    }
    None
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
    plan: &Plan,
    source: TexelRect,
    target: TexelRect,
    mirror: Option<TexelRect>,
) -> Vec<TexelRect> {
    if let Some(mirror) = mirror {
        return super::run::mirrored_domains(plan, mirror, target);
    }
    let n = plan.passes().len();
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
        plan: &Plan,
        needed: &[TexelRect],
        mirror: Option<TexelRect>,
        mut current: Tex,
    ) -> Tex {
        for (i, pass) in plan.passes().iter().enumerate() {
            let rect = needed[i + 1];
            current = match pass {
                Pass::Matrix(matrix) => {
                    let out = self.tex(rect, self.formats.rgba);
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
                Pass::Blur(blur) => match mirror {
                    Some(bounds) => self.mirrored(current, blur.x(), blur.y(), rect, bounds),
                    None => self.separable(current, blur.x(), blur.y(), rect),
                },
                Pass::Shadow(shadow) => self.apply_shadow(&current, &current, shadow, rect),
                Pass::TextShadows(shadows) => {
                    let orig = current;
                    let mut acc = orig.clone();
                    for shadow in shadows {
                        acc = self.apply_shadow(&acc, &orig, shadow, rect);
                    }
                    acc
                }
            };
        }
        current
    }

    /// Blurs `alpha_source`'s alpha channel in one channel (`R16Float`/`R32Float`)
    /// and under-composites the coloured shadow beneath `content` over `rect`.
    fn apply_shadow(
        &mut self,
        content: &Tex,
        alpha_source: &Tex,
        shadow: &super::ShadowPass,
        rect: TexelRect,
    ) -> Tex {
        // The content's alpha blurred in one channel: a quarter of
        // the four-channel blur's memory and bandwidth.
        let blurred = self.separable_r16(alpha_source.clone(), true, shadow.x(), shadow.y(), rect);
        let out = self.tex(rect, self.formats.rgba);
        if let Some(r2) = rel(rect, blurred.rect) {
            let r1 = if content.rect.is_empty() {
                [i32::MAX / 2; 2]
            } else {
                rel(rect, content.rect).unwrap_or([i32::MAX / 2; 2])
            };
            self.draw(
                PASS_SHADOW,
                &out,
                &content.view,
                Some(&blurred.view),
                &[],
                Params {
                    rel: r1,
                    rel2: r2,
                    src_size: content.logical_size(),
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

    /// Submits the commands, then returns the intermediates and the ring to
    /// the pools.
    fn submit(mut self) {
        self.upload_slots();
        let Run {
            pipelines,
            queue,
            encoder,
            used,
            ring,
            ..
        } = self;
        queue.submit(Some(encoder.finish()));
        pipelines.release(used, ring.map(|(buffer, _)| buffer));
    }

    /// Writes the batch's slots into the ring, ahead of the commands that
    /// read them (a queue write lands before the next submit).
    fn upload_slots(&mut self) {
        if let Some((ring, _)) = &self.ring
            && !self.slots.is_empty()
        {
            self.queue.write_buffer(ring, 0, &self.slots);
        }
        self.slots.clear();
    }

    /// Submits the batch so far, freeing the ring's slots for the next one.
    /// The ring's next writes land after this submit, so the commands keep
    /// reading what they were recorded with.
    fn finish_batch(&mut self) {
        self.upload_slots();
        let next = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("iced_texture_cache filter continuation"),
            });
        let encoder = std::mem::replace(&mut self.encoder, next);
        let _ = self.queue.submit(Some(encoder.finish()));
        if self.pipelines.llvmpipe_gl {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
    }

    /// Drops the remaining commands unsubmitted (an intermediate past the
    /// device's limit was requested).
    fn abandon(self) {
        let Run {
            pipelines,
            used,
            ring,
            ..
        } = self;
        pipelines.release(used, ring.map(|(buffer, _)| buffer));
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
    /// The intermediates' formats.
    formats: Formats,
    /// Intermediates taken during this run, returned to the pool on submit.
    used: Vec<Rc<wgpu::Texture>>,
    #[cfg(test)]
    texture_bytes: u64,
    #[cfg(test)]
    peak_texture_bytes: u64,
    #[cfg(test)]
    recorded_draws: Vec<RecordedDraw>,
    /// The uniform ring and its bind group, taken on the first draw.
    ring: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    /// The batch's slots, uploaded into the ring before its submit.
    slots: Vec<u8>,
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

impl Run<'_> {
    fn new<'a>(
        pipelines: &'a FilterPipelines,
        device: &'a wgpu::Device,
        queue: &'a wgpu::Queue,
        label: &'static str,
        formats: Formats,
    ) -> Run<'a> {
        Run {
            pipelines,
            device,
            queue,
            encoder: device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) }),
            formats,
            used: Vec::new(),
            #[cfg(test)]
            texture_bytes: 0,
            #[cfg(test)]
            peak_texture_bytes: 0,
            #[cfg(test)]
            recorded_draws: Vec::new(),
            ring: None,
            slots: Vec::new(),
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
        let out = self.tex(tile, self.formats.rgba);
        let mut flags = if self.pipelines.format.is_srgb() {
            FLAG_GAMMA
        } else {
            0
        };
        let tile_local = job.in_source(tile);
        let source_local = job.in_source(source_rect);
        let (mask_rect, mask_radii, mask_radii_y, mask_origin) = if let Some(mask) = job.corners() {
            flags |= FLAG_MASKED;
            let (rect, radii, origin) = mask.relative_to((tile_local.x0, tile_local.y0));
            (rect, radii, mask.vertical_radii(), origin)
        } else {
            ([0.0; 4], [0.0; 4], [0.0; 4], [0; 2])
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
                mask_radii_y,
                mask_origin,
                ..Params::default()
            };
            self.draw(PASS_LOAD, &out, source, None, &[], params);
        } else {
            self.clear(&out);
        }
        out
    }

    /// Reads back the logical region of a 4-channel intermediate `tex`
    /// (submitting this run), converting each texel to `[f32; 4]`.
    fn read_back(self, tex: &Tex) -> (Vec<[f32; 4]>, usize) {
        let (values, stride) = self.read_channels(tex, 4);
        let texels = values.as_chunks::<4>().0.to_vec();
        (texels, stride)
    }

    /// Reads back the logical region of a 1-channel intermediate `tex`
    /// (submitting this run).
    #[cfg(test)]
    fn read_back_r16(self, tex: &Tex) -> (Vec<f32>, usize) {
        self.read_channels(tex, 1)
    }

    /// The `channels` floats of each texel of `tex`'s logical region, rows
    /// `stride` texels apart (submitting this run).
    fn read_channels(mut self, tex: &Tex, channels: usize) -> (Vec<f32>, usize) {
        let format = tex.texture.format();
        let texel = bytes_per_texel(format) as u32;
        let (w, h) = (width(tex.rect).max(1), height(tex.rect).max(1));
        let row = (w * texel).div_ceil(256) * 256;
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
        let stride = (row / texel) as usize;
        let mut values = vec![0.0_f32; stride * h as usize * channels];
        for y in 0..h as usize {
            let row_bytes = &mapped[y * row as usize..(y + 1) * row as usize];
            for i in 0..w as usize * channels {
                values[y * stride * channels + i] = decode_channel(format, row_bytes, i);
            }
        }
        (values, stride)
    }

    /// Stores `current` over the `window` of `target`, whose first texel is
    /// `out_rect`'s, clearing the rest of `target` first when `first`; a
    /// window of all of `out_rect` covers all of `target`.
    fn store_window(
        &mut self,
        target: &wgpu::TextureView,
        current: &Tex,
        out_rect: TexelRect,
        window: TexelRect,
        first: bool,
        alpha_mask: Option<GpuAlphaMask<'_>>,
    ) {
        let rel = if current.rect.is_empty() {
            None
        } else {
            rel(out_rect, current.rect)
        };
        let mut flags = if self.pipelines.format.is_srgb() {
            FLAG_GAMMA
        } else {
            0
        };
        let (second, rel2, src2_size) = if let Some(mask) = alpha_mask {
            flags |= FLAG_ALPHA_MASK;
            (
                Some(mask.view),
                mask.origin,
                [
                    i32::try_from(mask.size.width).unwrap_or(i32::MAX),
                    i32::try_from(mask.size.height).unwrap_or(i32::MAX),
                ],
            )
        } else {
            (None, [0, 0], [0, 0])
        };
        let params = Params {
            rel: rel.unwrap_or([i32::MAX / 2; 2]),
            rel2,
            src_size: current.logical_size(),
            src2_size,
            flags,
            ..Params::default()
        };
        let scissor = if window == out_rect {
            [0, 0, target.texture().width(), target.texture().height()]
        } else {
            [
                u32::try_from(window.x0 - out_rect.x0).unwrap_or(0),
                u32::try_from(window.y0 - out_rect.y0).unwrap_or(0),
                width(window),
                height(window),
            ]
        };
        self.draw_into(
            PASS_STORE,
            target,
            scissor,
            first,
            &current.view,
            second,
            &[],
            params,
        );
    }

    /// Single-pass `fs_mask_direct` directly from `source` (`CACHE_FORMAT`) +
    /// `mask` (`R8Unorm`) into `target` (`CACHE_FORMAT`), allocating zero
    /// float intermediates.
    #[allow(clippy::too_many_arguments)]
    fn mask_direct(
        &mut self,
        target: &wgpu::TextureView,
        source: &wgpu::TextureView,
        source_rect: TexelRect,
        job: &FilterJob,
        out_rect: TexelRect,
        mirror: Option<TexelRect>,
        mask: GpuAlphaMask<'_>,
    ) {
        let mut flags = FLAG_ALPHA_MASK
            | if self.pipelines.format.is_srgb() {
                FLAG_GAMMA
            } else {
                0
            };
        let out_local = job.in_source(out_rect);
        let source_local = job.in_source(source_rect);
        let (mask_rect, mask_radii, mask_radii_y, mask_origin) =
            if let Some(corners) = job.corners() {
                flags |= FLAG_MASKED;
                let (rect, radii, origin) = corners.relative_to((out_local.x0, out_local.y0));
                (rect, radii, corners.vertical_radii(), origin)
            } else {
                ([0.0; 4], [0.0; 4], [0.0; 4], [0; 2])
            };
        let rel = match (
            relative_offset(out_local.x0, source_local.x0),
            relative_offset(out_local.y0, source_local.y0),
        ) {
            (Some(x), Some(y)) => [x, y],
            _ => [i32::MAX / 2; 2],
        };
        let src_size = [
            i32::try_from(width(source_rect)).unwrap_or(i32::MAX),
            i32::try_from(height(source_rect)).unwrap_or(i32::MAX),
        ];
        let src2_size = [
            i32::try_from(mask.size.width).unwrap_or(i32::MAX),
            i32::try_from(mask.size.height).unwrap_or(i32::MAX),
        ];
        let params = Params {
            rel,
            rel2: mask.origin,
            src_size,
            src2_size,
            flags,
            mask_rect,
            mask_radii,
            mask_radii_y,
            mask_origin,
            ..Params::default()
        };
        let scissor = match mirror {
            None => [0, 0, target.texture().width(), target.texture().height()],
            Some(bounds) => {
                let clip = intersect(out_rect, bounds);
                if clip.is_empty() {
                    [0, 0, 0, 0]
                } else {
                    [
                        u32::try_from(clip.x0 - out_rect.x0).unwrap_or(0),
                        u32::try_from(clip.y0 - out_rect.y0).unwrap_or(0),
                        width(clip),
                        height(clip),
                    ]
                }
            }
        };
        self.draw_into(
            PASS_MASK_DIRECT,
            target,
            scissor,
            true,
            source,
            Some(mask.view),
            &[],
            params,
        );
    }

    /// Allocates or reuses a bucketed intermediate over `rect` in `format`,
    /// checked against `self.limit` before allocating. One whose last reader
    /// is recorded is reused within the run; the commands that use it run in
    /// order.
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
        let tex = self
            .pipelines
            .intermediate(self.device, format, (bw, bh), rect);
        #[cfg(test)]
        {
            self.texture_bytes += u64::from(bw) * u64::from(bh) * bytes_per_texel(format);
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

    /// The next slot of the ring for `params` and `data`, returning its
    /// offset; a full batch is submitted first.
    fn slot(&mut self, params: Params, data: &[f32]) -> u32 {
        assert!(
            data.len() <= DATA_FLOATS,
            "a filter draw reads at most {DATA_FLOATS} floats, not {}",
            data.len()
        );
        let stride = self.pipelines.slot_stride;
        if self.ring.is_none() {
            let size = stride * BATCH_DRAWS as u64;
            let buffer = self.pipelines.ring(self.device, size);
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iced_texture_cache filter uniform ring"),
                layout: &self.pipelines.slot_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset: 0,
                        size: std::num::NonZeroU64::new(SLOT_BYTES),
                    }),
                }],
            });
            self.ring = Some((buffer, group));
        }
        if self.slots.len() as u64 >= stride * BATCH_DRAWS as u64 {
            self.finish_batch();
        }
        let offset = self.slots.len();
        self.slots.extend_from_slice(bytemuck::bytes_of(&params));
        self.slots.extend_from_slice(bytemuck::cast_slice(data));
        self.slots.resize(offset + stride as usize, 0);
        u32::try_from(offset).expect("the ring is a few hundred KiB")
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
        let (w, h) = (width(out.rect), height(out.rect));
        #[cfg(test)]
        if !out.rect.is_empty() {
            self.recorded_draws.push(RecordedDraw {
                entry,
                logical_width: w,
                logical_height: h,
                format: out.texture.format(),
            });
        }
        let scissor = if out.rect.is_empty() {
            [0; 4]
        } else {
            [0, 0, w, h]
        };
        self.draw_into(entry, &out.view, scissor, true, input, second, data, params);
    }

    /// One draw of `entry` into the `scissor` (`[x, y, width, height]`) of
    /// `out`, clearing all of `out` first when `clear`.
    #[allow(clippy::too_many_arguments)]
    fn draw_into(
        &mut self,
        entry: usize,
        out: &wgpu::TextureView,
        scissor: [u32; 4],
        clear: bool,
        input: &wgpu::TextureView,
        second: Option<&wgpu::TextureView>,
        data: &[f32],
        params: Params,
    ) {
        let [x, y, w, h] = scissor;
        let drawn = w > 0 && h > 0;
        let offset = drawn.then(|| self.slot(params, data));
        let textures = drawn.then(|| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iced_texture_cache filter textures"),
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
                ],
            })
        });
        let pipeline = self.pipelines.pipeline(self.device, entry, self.formats);
        let label = PASS_LABELS[entry];
        let timer = crate::timing::begin_on(self.device, self.queue, label);
        let mut pass = self.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: out,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if clear {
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
        if let (Some(offset), Some(textures), Some((_, ring))) =
            (offset, textures, self.ring.as_ref())
        {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &textures, &[]);
            pass.set_bind_group(1, ring, &[offset]);
            pass.set_scissor_rect(x, y, w, h);
            pass.draw(0..3, 0..1);
        }
        drop(pass);
        crate::timing::finish(timer, &mut self.encoder);
    }

    /// Mirrored backdrop blur: each axis over `out_rect ⊆ mirror`, mirrored
    /// at `mirror`'s ends (box mean where `Axis::mirrored_mean` holds,
    /// otherwise periodic or windowed reflection), then clamped.
    fn mirrored(
        &mut self,
        source: Tex,
        x: &Axis,
        y: &Axis,
        out_rect: TexelRect,
        mirror: TexelRect,
    ) -> Tex {
        if out_rect.is_empty() || mirror.is_empty() || source.rect.is_empty() {
            return self.blank(out_rect, self.formats.rgba);
        }
        let horizontal = self.mirrored_axis(
            source,
            0,
            x,
            out_rect.x0,
            out_rect.x1,
            mirror.x0,
            mirror.x1,
            false,
        );
        let vertical = self.mirrored_axis(
            horizontal,
            1,
            y,
            out_rect.y0,
            out_rect.y1,
            mirror.y0,
            mirror.y1,
            true,
        );
        if vertical.rect == out_rect {
            return vertical;
        }
        let out = self.tex(out_rect, self.formats.rgba);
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

    #[allow(clippy::too_many_arguments)]
    fn mirrored_axis(
        &mut self,
        source: Tex,
        along: u32,
        axis: &Axis,
        out_lo: i64,
        out_hi: i64,
        m_lo: i64,
        m_hi: i64,
        clamp: bool,
    ) -> Tex {
        let b = source.rect;
        let axis_rect = |start, end| {
            if along == 0 {
                TexelRect::new(start, b.y0, end, b.y1)
            } else {
                TexelRect::new(b.x0, start, b.x1, end)
            }
        };
        let n = m_hi - m_lo;
        if n <= 0 || out_hi <= out_lo || b.is_empty() {
            return self.blank(axis_rect(out_lo, out_hi), self.formats.rgba);
        }
        if axis.mirrored_mean(n.unsigned_abs()) {
            let line = axis_rect(m_lo, m_lo + 1);
            let out = self.tex(line, self.formats.rgba);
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
        self.mirrored_blur_axis(source, along, axis, out_lo, out_hi, m_lo, m_hi, clamp)
    }

    /// Mirrored reflection blur over `out_lo..out_hi` inside `m_lo..m_hi`,
    /// reading `source` (any sub-rect of `m_lo..m_hi` covering the needed
    /// reflected taps). Uses the `O(n)` periodic reduction when `source` holds
    /// the whole box and the windowed level-1 span exceeds `n`; otherwise runs
    /// bounded windowed reductions so oversized boxes tile on GPU without
    /// readback.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn mirrored_blur_axis(
        &mut self,
        source: Tex,
        along: u32,
        axis: &Axis,
        out_lo: i64,
        out_hi: i64,
        m_lo: i64,
        m_hi: i64,
        clamp: bool,
    ) -> Tex {
        let b = source.rect;
        let (src_lo, src_hi) = if along == 0 {
            (b.x0, b.x1)
        } else {
            (b.y0, b.y1)
        };
        let n = m_hi - m_lo;
        let axis_rect = |start, end| {
            if along == 0 {
                TexelRect::new(start, b.y0, end, b.y1)
            } else {
                TexelRect::new(b.x0, start, b.x1, end)
            }
        };
        let place = |v: i64| -> Option<[i32; 2]> {
            let v = i32::try_from(v).ok()?;
            Some(if along == 0 { [v, 0] } else { [0, v] })
        };
        let (Some(two_n), Ok(period_n), Ok(mirror_offset)) = (
            n.checked_mul(2).filter(|&v| i32::try_from(v).is_ok()),
            u32::try_from(n),
            i32::try_from(src_lo.saturating_sub(m_lo)),
        ) else {
            self.oversize = true;
            return self.blank(axis_rect(out_lo, out_hi), self.formats.rgba);
        };
        let taps = axis.taps();
        let count = u32::try_from(taps.weights().len()).unwrap_or(0);
        if axis.halvings() == 0 {
            let raw_u0 = out_lo
                .saturating_sub(m_lo)
                .saturating_add(taps.first())
                .rem_euclid(two_n);
            let Some(rel) = place(raw_u0) else {
                self.oversize = true;
                return self.blank(axis_rect(out_lo, out_hi), self.formats.rgba);
            };
            let output = self.tex(axis_rect(out_lo, out_hi), self.formats.rgba);
            self.draw(
                PASS_TAPS,
                &output,
                &source.view,
                None,
                taps.weights(),
                Params {
                    rel,
                    src_size: source.logical_size(),
                    axis: along,
                    count,
                    flags: if clamp { FLAG_CLAMP } else { 0 },
                    wrap: WRAP_MIRROR,
                    period: period_n,
                    mirror_offset,
                    ..Params::default()
                },
            );
            return output;
        }
        let (ranges, (b_lo, b_hi_excl)) = super::run::reduced_level_ranges(axis, out_lo, out_hi);
        let full_box = src_lo == m_lo && src_hi == m_hi;
        let l1_w = ranges[0].1.saturating_sub(ranges[0].0);
        if full_box && n <= self.limit && l1_w >= n {
            // Periodic reduction in `O(n)` width, reconstructing only `out_lo..out_hi`.
            let period_of = |p: i64| u32::try_from(p).unwrap_or(0);
            let Some(rel0) = place((-1 - m_lo).rem_euclid(two_n)) else {
                self.oversize = true;
                return self.blank(axis_rect(out_lo, out_hi), self.formats.rgba);
            };
            let mut period = n;
            let mut level = self.tex(axis_rect(0, period), self.formats.rgba);
            self.draw(
                PASS_HALVE,
                &level,
                &source.view,
                None,
                &[],
                Params {
                    rel: rel0,
                    src_size: source.logical_size(),
                    axis: along,
                    wrap: WRAP_MIRROR,
                    period: period_n,
                    mirror_offset: 0,
                    ..Params::default()
                },
            );
            drop(source);
            for _ in 1..axis.halvings() {
                let next_period = if period % 2 == 0 { period / 2 } else { period };
                let next = self.tex(axis_rect(0, next_period), self.formats.rgba);
                self.draw(
                    PASS_HALVE,
                    &next,
                    &level.view,
                    None,
                    &[],
                    Params {
                        rel: place(period - 1).unwrap_or([0, 0]),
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
            let blurred = self.tex(axis_rect(b_lo, b_hi_excl), self.formats.rgba);
            self.draw(
                PASS_TAPS,
                &blurred,
                &level.view,
                None,
                taps.weights(),
                Params {
                    rel: place(b_lo.saturating_add(taps.first()).rem_euclid(period))
                        .unwrap_or([0, 0]),
                    src_size: level.logical_size(),
                    axis: along,
                    count,
                    wrap: WRAP_PERIODIC,
                    period: period_of(period),
                    ..Params::default()
                },
            );
            drop(level);
            let output = self.tex(axis_rect(out_lo, out_hi), self.formats.rgba);
            self.reconstruct(axis, &blurred, &output, along, out_lo, clamp, false);
            return output;
        }
        // Bounded windowed mirrored reduction: reflect only at Level 0 -> Level 1,
        // then run unwrapped halvings, taps, and B-spline reconstruction.
        let (l1_lo, l1_hi) = ranges[0];
        let raw_u0 = l1_lo
            .saturating_mul(2)
            .saturating_sub(1)
            .saturating_sub(m_lo)
            .rem_euclid(two_n);
        let Some(rel0) = place(raw_u0) else {
            self.oversize = true;
            return self.blank(axis_rect(out_lo, out_hi), self.formats.rgba);
        };
        let mut level = self.tex(axis_rect(l1_lo, l1_hi), self.formats.rgba);
        self.draw(
            PASS_HALVE,
            &level,
            &source.view,
            None,
            &[],
            Params {
                rel: rel0,
                src_size: source.logical_size(),
                axis: along,
                wrap: WRAP_MIRROR,
                period: period_n,
                mirror_offset,
                ..Params::default()
            },
        );
        drop(source);
        for s in 1..ranges.len() {
            let prev_lo = ranges[s - 1].0;
            let (cur_lo, cur_hi) = ranges[s];
            let next = self.tex(axis_rect(cur_lo, cur_hi), self.formats.rgba);
            let Some(rel) = place(cur_lo.saturating_mul(2).saturating_sub(1) - prev_lo) else {
                self.oversize = true;
                return self.blank(axis_rect(out_lo, out_hi), self.formats.rgba);
            };
            self.draw(
                PASS_HALVE,
                &next,
                &level.view,
                None,
                &[],
                Params {
                    rel,
                    src_size: level.logical_size(),
                    axis: along,
                    ..Params::default()
                },
            );
            level = next;
        }
        let lh_lo = ranges[ranges.len() - 1].0;
        let blurred = self.tex(axis_rect(b_lo, b_hi_excl), self.formats.rgba);
        let Some(rel_taps) = place(b_lo.saturating_add(taps.first()) - lh_lo) else {
            self.oversize = true;
            return self.blank(axis_rect(out_lo, out_hi), self.formats.rgba);
        };
        self.draw(
            PASS_TAPS,
            &blurred,
            &level.view,
            None,
            taps.weights(),
            Params {
                rel: rel_taps,
                src_size: level.logical_size(),
                axis: along,
                count,
                ..Params::default()
            },
        );
        drop(level);
        let output = self.tex(axis_rect(out_lo, out_hi), self.formats.rgba);
        self.reconstruct(axis, &blurred, &output, along, out_lo, clamp, false);
        output
    }

    /// 4-channel separable blur (`Rgba16Float`).
    fn separable(&mut self, source: Tex, x: &Axis, y: &Axis, rect: TexelRect) -> Tex {
        let s = source.rect;
        if s.is_empty() || rect.is_empty() {
            return self.blank(rect, self.formats.rgba);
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
            return self.blank(rect, self.formats.r);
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
            self.formats.r
        } else {
            self.formats.rgba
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
        SHADER, bucket_side, domains_fit, f16_to_f32, f32_to_f16, reconstruct_params,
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
        use crate::effect::kernel::{Accuracy, Axis};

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
    fn domains_fit_checks_reconstruction_tail_on_reduced_grid_not_full_res() {
        use crate::effect::{Plan, TexelRect};
        use iced_animate::filter::{Filter, FilterList};
        use iced_animate::values::Length;

        let plan = Plan::new(&FilterList::new([Filter::Blur(Length::px(2400.0))]), 1.0);
        let source = TexelRect::new(0, 0, 8192, 1024);
        let output = TexelRect::new(0, 0, 128, 128);
        assert!(
            domains_fit(&plan, source, output, None, 8192),
            "8192-wide source with reduced blur must fit single-pass at limit 8192"
        );
        assert!(
            !domains_fit(&plan, TexelRect::new(0, 0, 8193, 1024), output, None, 8192),
            "8193-wide source exceeds limit 8192 and routes to tiled GPU execution"
        );

        // At a tiny limit where `m_hi + 4 - m_lo > limit`, the reduced
        // reconstruction tail itself rejects single-pass even though `out <= limit`.
        let small_reduced = Plan::new(&FilterList::new([Filter::Blur(Length::px(7.0))]), 1.0);
        assert!(
            !domains_fit(
                &small_reduced,
                TexelRect::new(0, 0, 8, 8),
                TexelRect::new(0, 0, 8, 8),
                None,
                7,
            ),
            "reconstruction tail on reduced grid exceeding limit must reject single-pass"
        );
    }
}
