//! CSS filters on wgpu: the passes of a plan in `shader/effect.wgsl`, step
//! for step as `iced_animate::filter::run`'s executor — the same domains
//! (each pass over what the next needs, cut to where its input can be
//! non-zero), the same sums in the same order, on `Rgba32Float`
//! intermediates (amendment A1, C4). Index arithmetic is done here in
//! `i64` and handed to the shader as `i32` offsets relative to each
//! texture; a cubic B-spline's weights are computed here, per output
//! column or row, as the executor computes them.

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
#[path = "shader_source.rs"]
mod shader_source;

/// The shared pairwise tree (D1) and exact division, then the passes.
#[cfg(test)]
const SHADER: &str = concat!(
    include_str!("../shader/pairwise.wgsl"),
    include_str!("../shader/divide.wgsl"),
    include_str!("../shader/effect.wgsl")
);

/// Capacity of the general tap and line accumulator in `pairwise.wgsl`.
const PAIRWISE_TERMS: u32 = 1 << 17;
// An unwrapped filter of at most 32 taps needs only five partial sums.
const SHORT_TAPS: usize = 9;
const SHORT_TAP_LIMIT: u32 = 32;
const BROADCAST: usize = 10;
// Same four-term halving shader, with periodic addressing folded out.
const DIRECT_HALVE: usize = shader_source::ENTRIES.len();
const PIPELINE_COUNT: usize = DIRECT_HALVE + 1;
// Queue writes need separate parameter buffers for each unsubmitted draw.
const BATCH_DRAWS: usize = 64;
const BATCH_BUFFER_BYTES: u64 = 8 << 20;
const INTERMEDIATE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// The WGSL `Params`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    rel: [i32; 2],
    rel2: [i32; 2],
    axis: u32,
    count: u32,
    clamp_out: u32,
    gamma: u32,
    masked: u32,
    /// Always 0: what the shader's `guard` XORs in.
    key: u32,
    /// How `fs_taps` and `fs_halve` read along the axis: 0 directly,
    /// [`WRAP_MIRROR`] or [`WRAP_PERIODIC`].
    wrap: u32,
    /// The box's length or the level's period, for `wrap`.
    period: u32,
    color: [f32; 4],
}

/// Reads index `i` of a box `period` long mirrored at its ends (period
/// `2·period`): `i mod 2p`, folded back past `p`.
const WRAP_MIRROR: u32 = 1;

/// Reads index `i` of one period of a periodic level: `i mod period`.
const WRAP_PERIODIC: u32 = 2;

/// A pass's texture and the indices it holds.
#[derive(Clone)]
struct Tex {
    texture: Rc<wgpu::Texture>,
    view: wgpu::TextureView,
    rect: TexelRect,
}

/// The pipelines, built once per store, and the intermediates kept between
/// runs ([`Pools`]): a filter re-run every frame at one size (an animated
/// list) allocates its textures once, within a byte budget.
pub(crate) struct FilterPipelines {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    passes: [OnceLock<wgpu::RenderPipeline>; PIPELINE_COUNT],
    #[cfg(test)]
    general: bool,
    table: wgpu::Buffer,
    /// `effect::boundary::table` (D64).
    boundary: wgpu::Buffer,
    format: wgpu::TextureFormat,
    /// Intermediates and buffers kept between runs (review r1 #1).
    pools: std::sync::Mutex<Pools>,
    /// The longest side of any intermediate allocated. Diagnostics only.
    largest: std::sync::atomic::AtomicU32,
}

/// The most bytes the pools keep between runs, intermediates and buffers
/// together: eight 1080p `Rgba32Float` intermediates (a 1080p blur's
/// set, about five, with room).
pub(crate) const POOL_BUDGET: u64 = 256 << 20;

/// Frame boundaries a pooled intermediate or buffer survives unused, as a
/// pane of glass's derivative does.
pub(crate) const POOL_IDLE_FRAMES: u32 = super::DERIVED_IDLE_FRAMES;

/// What the pools keep between runs (review r1 #1): intermediates by size,
/// buffers by (uniform, power-of-two size), each with the bytes it holds,
/// when it was returned and the frame boundaries it has gone unused. A run
/// takes the most recently returned of the size it needs. Returning past
/// [`POOL_BUDGET`] releases the least recently returned first; a frame
/// boundary releases what has gone unused for [`POOL_IDLE_FRAMES`]. So
/// whatever sizes a resized picture or an animated blur asks for, the pools
/// hold at most the budget, and nothing once filters stop running.
#[derive(Default)]
struct Pools {
    textures: Vec<Kept<(u32, u32), wgpu::Texture>>,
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
        let bytes = u64::from(texture.width()) * u64::from(texture.height()) * 16;
        self.clock += 1;
        self.bytes += bytes;
        self.textures.push(Kept {
            key: (texture.width(), texture.height()),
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

impl FilterPipelines {
    /// Construct only a pass that this store actually requests.
    fn pipeline(&self, device: &wgpu::Device, entry: usize) -> &wgpu::RenderPipeline {
        self.passes[entry].get_or_init(|| {
            let started = std::env::var_os("LUMINATE_BENCH_PIPELINES")
                .is_some()
                .then(std::time::Instant::now);
            let (entry, constants): (_, &[(&str, f64)]) = match entry {
                DIRECT_HALVE => (3, &[("MAY_WRAP", 0.)]),
                _ => (entry, &[]),
            };
            let source = shader_source::source(entry);
            #[cfg(test)]
            let source = if self.general {
                SHADER.to_owned()
            } else {
                source
            };
            let entry_point = shader_source::ENTRIES[entry];
            #[cfg(test)]
            let entry_point = if self.general && entry == 0 {
                "fs_load"
            } else {
                entry_point
            };
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iced_texture_cache selected filter shader"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let target = if entry == 7 {
                self.format
            } else {
                INTERMEDIATE
            };
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("iced_texture_cache filter pipeline"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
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
                    shader_source::ENTRIES[entry],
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

    /// Builds the pipelines for a store of textures of `format`.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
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
                buffer(4, wgpu::BufferBindingType::Storage { read_only: true }),
                buffer(5, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache filter pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let table = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache filter linear table"),
            size: 512 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&table, 0, bytemuck::cast_slice(crate::reduce::linear()));
        let units = std::array::from_fn::<_, 256, _>(|byte| (byte as f32 / 255.0).to_bits());
        queue.write_buffer(&table, 256 * 4, bytemuck::cast_slice(&units));
        // D64: the cache/working conversions, for `to_working`/`to_cache`.
        let boundary = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache filter boundary table"),
            size: 65536 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&boundary, 0, bytemuck::cast_slice(super::boundary::table()));
        Self {
            layout,
            pipeline_layout,
            passes: std::array::from_fn(|_| OnceLock::new()),
            #[cfg(test)]
            general: false,
            table,
            boundary,
            format,
            pools: std::sync::Mutex::new(Pools::default()),
            largest: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// The format of the textures the store writes (and its sources hold).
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
    pub(crate) fn pool_bytes(&self) -> u64 {
        self.pools().bytes
    }

    /// The longest side of any intermediate allocated so far. Diagnostics
    /// only.
    pub(crate) fn largest_intermediate(&self) -> u32 {
        self.largest.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A frame boundary (the store's `begin_frame`): the pools age.
    pub(crate) fn frame_boundary(&self) {
        self.pools().age();
    }

    /// An intermediate over `rect` (within the device's limit: see
    /// `Run::tex`): from the pool when one of its size is free.
    fn intermediate(&self, device: &wgpu::Device, rect: TexelRect) -> Tex {
        let size = (width(rect).max(1), height(rect).max(1));
        let pooled = {
            let mut pools = self.pools();
            let Pools {
                textures, bytes, ..
            } = &mut *pools;
            take(textures, bytes, &size)
        };
        let texture = pooled.unwrap_or_else(|| {
            let _ = self
                .largest
                .fetch_max(size.0.max(size.1), std::sync::atomic::Ordering::Relaxed);
            Self::fresh(device, size)
        });
        Tex {
            view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
            texture: Rc::new(texture),
            rect,
        }
    }

    /// Back to the pools, once the run's commands are submitted (wgpu orders
    /// them before any later run's) or abandoned, then trimmed to the
    /// budget.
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

    fn fresh(device: &wgpu::Device, (w, h): (u32, u32)) -> wgpu::Texture {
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
            format: INTERMEDIATE,
            // COPY_SRC: `run_f32` and the executor's path read them back;
            // COPY_DST: the executor's path uploads its result.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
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

    /// Explicit source capability: native encoded views bypass hardware
    /// sRGB decoding; external/working views retain the decoded load path.
    pub(crate) fn run_stored_read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: crate::stored_view::ReadView,
        source_size: Size<u32>,
        job: &FilterJob,
        target: Option<crate::stored_view::StoredView>,
    ) -> crate::stored_view::StoredView {
        let (source, encoded) = source.into_parts();
        let target = target.unwrap_or_else(|| self.stored_target(device, job.size()));
        self.run_input(
            device,
            queue,
            (&source, encoded),
            source_size,
            job,
            Some(target.render().clone()),
        );
        target
    }

    /// Same as [`run_stored_read`](Self::run_stored_read), but the source
    /// texture represents `source_rect` in the job's lattice rather than
    /// starting at the source's local `(0, 0)`. Multipart graph filters use
    /// this to assemble one bounded native input window without changing the
    /// job's global anchor, mirror box, or corner coverage.
    pub(crate) fn run_stored_read_rect(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: crate::stored_view::ReadView,
        source_rect: TexelRect,
        job: &FilterJob,
        target: Option<crate::stored_view::StoredView>,
    ) -> crate::stored_view::StoredView {
        let (source, encoded) = source.into_parts();
        let target = target.unwrap_or_else(|| self.stored_target(device, job.size()));
        self.run_input_rect(
            device,
            queue,
            (&source, encoded),
            source_rect,
            job,
            Some(target.render().clone()),
        );
        target
    }

    /// The exact first-pass source domain required for `job`, in its global
    /// filter lattice. Keeping this beside the GPU domain planner prevents a
    /// multipart assembler from inventing a halo or silently dropping one.
    pub(crate) fn required_input(source: TexelRect, job: &FilterJob) -> TexelRect {
        domains(
            job.plan(),
            job.in_lattice(source),
            job.in_lattice(job.target_rect()),
            job.mirror().map(|bounds| job.in_lattice(bounds)),
        )[0]
    }

    /// Whether every source and intermediate domain for `job` fits one GPU
    /// texture. A first-pass input can fit while a later blur/scale domain
    /// does not; that case must stay on the exact bounded executor path.
    pub(crate) fn required_inputs_fit(
        source: TexelRect,
        job: &FilterJob,
        device: &wgpu::Device,
    ) -> bool {
        let source_lattice = job.in_lattice(source);
        let output = job.in_lattice(job.target_rect());
        let mirror = job.mirror().map(|bounds| job.in_lattice(bounds));
        let limit = side_limit(device);
        // A reduced Gaussian reconstructs through an internal axis texture
        // ending four texels past its reconstructed high endpoint. Bound
        // those private allocations too; otherwise `Run::tex` could switch
        // to the readback executor after native assembly had been selected.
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

    /// Runs `job` from one finite logical cache store supplied texel by
    /// texel. Unlike [`run_stored`](Self::run_stored), the input need not
    /// exist as one texture: callers may retain it as bounded GPU windows
    /// and render/read one window when `sample` first reaches it.
    ///
    /// `sample` returns the cache's native RGBA storage bytes. D64's one
    /// cache-to-working conversion and the authored corner cut happen here,
    /// before the exact streamed executor; its result crosses the inverse
    /// boundary once into a bounded native output texture. The executor
    /// retains memory proportional to the requested output and filter
    /// chain, never to `source`'s area.
    pub(crate) fn run_streamed_stored(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: TexelRect,
        job: &FilterJob,
        sample: impl Fn(i64, i64) -> [u8; 4],
    ) -> crate::stored_view::StoredView {
        let source_lattice = job.in_lattice(source);
        let (ax, ay) = job.anchor();
        let input = |x: i64, y: i64| {
            let (sx, sy) = (x.saturating_sub(ax), y.saturating_sub(ay));
            let mut texel = super::boundary::load(sample(sx, sy));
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
            bytes.extend_from_slice(&super::boundary::store(texel));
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
        target
    }

    /// Runs `job` on `source` (of `source_size`) into `target` (or a new
    /// texture of the job's size), returning it.
    #[allow(clippy::too_many_lines)] // the executor's passes, one by one
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        source: &wgpu::TextureView,
        source_size: Size<u32>,
        job: &FilterJob,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Arc<wgpu::TextureView> {
        self.run_input(device, queue, (source, false), source_size, job, target)
    }

    fn run_input(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: (&wgpu::TextureView, bool),
        source_size: Size<u32>,
        job: &FilterJob,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Arc<wgpu::TextureView> {
        let source_rect = job.in_lattice(TexelRect::new(
            0,
            0,
            i64::from(source_size.width),
            i64::from(source_size.height),
        ));
        self.run_input_rect(device, queue, input, source_rect, job, target)
    }

    fn run_input_rect(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: (&wgpu::TextureView, bool),
        source_rect: TexelRect,
        job: &FilterJob,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Arc<wgpu::TextureView> {
        let (source, encoded) = input;
        let plan = job.plan();
        let out_rect = job.in_lattice(job.target_rect());
        let mirror = job.mirror().map(|bounds| job.in_lattice(bounds));
        let needed = domains(plan, source_rect, out_rect, mirror);
        let mut run = Run::new(self, device, queue, "iced_texture_cache filter");
        // The source, cut by the corners.
        let current = run.load(source, encoded, job, needed[0], source_rect);
        let current = run.passes(plan, &needed, job.mirror().is_some(), current);
        if run.oversize {
            crate::diagnostics::add(|local| &local.gpu_filter_executor_fallbacks, 1);
            run.abandon();
            return self.through_executor(device, queue, input, source_rect, job, target);
        }
        // Into the store's texture.
        let target = target.unwrap_or_else(|| self.target(device, job.size()));
        run.store(&target, &current, out_rect);
        run.submit();
        target
    }

    /// [`run`](Self::run) for a job one of whose intermediates is past the
    /// device's largest texture side (review r1 #2): the source loaded
    /// (decoded and cut by the corners) by the same shader, in tiles within
    /// the limit, read back; the passes run by the executor
    /// (`Plan::run`, or `run_mirrored`), whose `f32` arithmetic the shader
    /// mirrors bit for bit (`tests/filter_parity.rs`); the result uploaded
    /// and stored by the same shader, in tiles. The same bytes as the
    /// passes on the GPU, at the cost of a read-back.
    #[allow(clippy::too_many_lines)] // load, read back, run, upload, store
    fn through_executor(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: (&wgpu::TextureView, bool),
        source_rect: TexelRect,
        job: &FilterJob,
        target: Option<Arc<wgpu::TextureView>>,
    ) -> Arc<wgpu::TextureView> {
        use iced_animate::filter::Image;
        let (source, encoded) = input;
        let plan = job.plan();
        // In the job's lattice, as `run` and the software path run it.
        let out_rect = job.in_lattice(job.target_rect());
        let mirror = job.mirror().map(|bounds| job.in_lattice(bounds));
        let first = domains(plan, source_rect, out_rect, mirror)[0];
        let limit = side_limit(device);
        let mut input = Image::new(first);
        for tile in tiles(first, limit) {
            let mut run = Run::new(self, device, queue, "iced_texture_cache filter load");
            let loaded = run.load(source, encoded, job, tile, source_rect);
            let (texels, row) = run.read_back(&loaded);
            for y in tile.y0..tile.y1 {
                for x in tile.x0..tile.x1 {
                    let at = usize::try_from(y - tile.y0).unwrap_or(0) * row
                        + usize::try_from(x - tile.x0).unwrap_or(0);
                    input.set(x, y, texels[at]);
                }
            }
        }
        let output = match mirror {
            Some(bounds) => plan.run_mirrored(&input, bounds),
            None => plan.run(&input, out_rect),
        };
        let target = target.unwrap_or_else(|| self.target(device, job.size()));
        for (index, tile) in tiles(out_rect, limit).into_iter().enumerate() {
            let mut run = Run::new(self, device, queue, "iced_texture_cache filter store");
            let uploaded = run.tex(tile);
            let (w, h) = (width(tile), height(tile));
            let mut texels = Vec::with_capacity(w as usize * h as usize * 4);
            for y in tile.y0..tile.y1 {
                for x in tile.x0..tile.x1 {
                    texels.extend(output.at(x, y));
                }
            }
            // An empty target: one empty tile, whose pass only clears.
            if w > 0 && h > 0 {
                queue.write_texture(
                    uploaded.texture.as_image_copy(),
                    bytemuck::cast_slice(&texels),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 16),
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
                gamma: u32::from(self.format.is_srgb()),
                ..Params::default()
            };
            run.draw_scissored(
                self.pipeline(device, 7),
                &target,
                &uploaded.view,
                params,
                index == 0,
                scissor,
            );
            run.submit();
        }
        target
    }

    /// The passes of `plan` on `input` (premultiplied `f32` texels,
    /// transparent outside), mirrored at `mirror` when given, read back
    /// over `output` as the last `Rgba32Float` intermediate holds them,
    /// before any store: what the software path's [`Plan::run`] (or
    /// [`Plan::run_mirrored`]) returns, bit for bit where the shader keeps
    /// the executor's arithmetic. For tests (`testing::gpu_filter_f32`).
    ///
    /// [`Plan::run`]: iced_animate::filter::Plan::run
    /// [`Plan::run_mirrored`]: iced_animate::filter::Plan::run_mirrored
    #[allow(clippy::too_many_lines)] // upload, the passes, readback, in order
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
        // The executor itself where an intermediate (the input's upload
        // among them) is past the device's limit, as `run` falls back.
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
            "iced_texture_cache filter (f32 readback)",
        );
        // The input over the first pass's domain, as `Image::at` reads it.
        let first = needed[0];
        let limit = run.limit;
        if first.x1.saturating_sub(first.x0) > limit || first.y1.saturating_sub(first.y0) > limit {
            run.abandon();
            return executor();
        }
        let (w, h) = (width(first).max(1), height(first).max(1));
        let upload = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iced_texture_cache filter f32 input"),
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
        let mut texels = Vec::with_capacity(w as usize * h as usize * 4);
        for y in 0..i64::from(h) {
            for x in 0..i64::from(w) {
                let texel = if first.is_empty() {
                    [0.0; 4]
                } else {
                    input.at(first.x0 + x, first.y0 + y)
                };
                texels.extend(texel);
            }
        }
        queue.write_texture(
            upload.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 16),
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
        let (lw, lh) = (last.texture.width(), last.texture.height());
        let row = (lw * 16).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache filter f32 readback"),
            size: u64::from(row) * u64::from(lh),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        run.flush_draws();
        run.encoder.copy_texture_to_buffer(
            last.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(lh),
                },
            },
            wgpu::Extent3d {
                width: lw,
                height: lh,
                depth_or_array_layers: 1,
            },
        );
        run.submit();
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let bytes = readback.slice(..).get_mapped_range().to_vec();
        let mut out = iced_animate::filter::Image::new(output);
        for y in output.y0..output.y1 {
            for x in output.x0..output.x1 {
                let r = last.rect;
                if x < r.x0 || y < r.y0 || x >= r.x1 || y >= r.y1 {
                    continue;
                }
                let at = (y - r.y0) as usize * row as usize + (x - r.x0) as usize * 16;
                let texel: [f32; 4] = std::array::from_fn(|c| {
                    f32::from_le_bytes(
                        bytes[at + 4 * c..at + 4 * c + 4]
                            .try_into()
                            .expect("four bytes"),
                    )
                });
                out.set(x, y, texel);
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

/// Each pass's domain for a plan drawing `target` from input within
/// `source`: index `i` is what pass `i` reads (the last, what the plan
/// draws), cut to where its input can be non-zero. Mirrored spatial
/// passes still use the complete box as in `run_mirrored`.
fn domains(
    plan: &iced_animate::filter::Plan,
    source: TexelRect,
    target: TexelRect,
    mirror: Option<TexelRect>,
) -> Vec<TexelRect> {
    let n = plan.passes().len();
    if let Some(mirror) = mirror {
        // A chain of pointwise matrices reads and writes only this texel.
        // Keep its whole load, mask and store lattice; when every output
        // is inside the mirror, no neighbouring texel can affect it.
        if intersect(target, mirror) == target && !has_spatial_pass(plan) {
            return vec![target; n + 1];
        }
        return vec![mirror; n + 1];
    }
    let supports: Vec<TexelRect> = (0..=n)
        .map(|k| bounds(&plan.extent_after(k, &[source])))
        .collect();
    let mut needed = vec![TexelRect::new(0, 0, 0, 0); n + 1];
    needed[n] = intersect(target, supports[n]);
    for i in (0..n).rev() {
        needed[i] = intersect(
            bounds(&plan.pass_input_for(i, &[needed[i + 1]])),
            supports[i],
        );
    }
    needed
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
        let run = self;
        for (i, pass) in plan.passes().iter().enumerate() {
            let rect = needed[i + 1];
            current = match pass {
                Pass::Matrix(matrix) => {
                    let out = run.tex(rect);
                    let data: Vec<f32> = matrix.stages().iter().flatten().copied().collect();
                    if let Some(rel) = rel(rect, current.rect) {
                        run.draw(
                            1,
                            &out,
                            &current.view,
                            None,
                            &data,
                            Params {
                                rel,
                                count: u32::try_from(matrix.stages().len()).unwrap_or(0),
                                ..Params::default()
                            },
                        );
                    } else {
                        // Its input is too far to read: nothing to draw.
                        run.clear(&out);
                    }
                    out
                }
                Pass::Blur(blur) if mirrored => run.mirrored(current, blur.x(), blur.y()),
                Pass::Blur(blur) => run.separable(current, blur.x(), blur.y(), rect),
                Pass::Shadow(shadow) => {
                    let blurred = run.separable(current.clone(), shadow.x(), shadow.y(), rect);
                    let out = run.tex(rect);
                    if let (Some(r1), Some(r2)) = (rel(rect, current.rect), rel(rect, blurred.rect))
                    {
                        run.draw(
                            5,
                            &out,
                            &current.view,
                            Some(&blurred.view),
                            &[],
                            Params {
                                rel: r1,
                                rel2: r2,
                                color: shadow.color(),
                                ..Params::default()
                            },
                        );
                    } else {
                        run.clear(&out);
                    }
                    out
                }
            };
        }
        current
    }

    /// Submits the commands, then returns the intermediates and buffers to
    /// the pools.
    fn submit(mut self) {
        self.flush_draws();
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
        self.flush_draws();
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

    /// Drops the remaining commands unsubmitted (an intermediate past the device's
    /// limit was requested). Earlier batches only touched private scratch.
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

/// Output texel → input texel offset between two index rectangles.
fn rel(out: TexelRect, input: TexelRect) -> Option<[i32; 2]> {
    Some([offset(out.x0 - input.x0)?, offset(out.y0 - input.y0)?])
}

/// A draw awaiting its pipeline or a preceding draw in the same run.
struct PendingDraw {
    entry: usize,
    target: wgpu::TextureView,
    bindings: wgpu::BindGroup,
    draw: bool,
    label: &'static str,
}

struct Run<'a> {
    pending: Vec<PendingDraw>,
    pipelines: &'a FilterPipelines,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    encoder: wgpu::CommandEncoder,
    /// The intermediates taken, returned to the pool after the submit.
    // Only logical Tex values share these Rc handles. Recorded bind groups
    // and attachments retain their own wgpu handles. A sole owner here
    // means all reads have been scheduled, even on the deferred draw path.
    used: Vec<Rc<wgpu::Texture>>,
    // On a size miss, retain at most the budget or the textures required by
    // the current draw (its two inputs and output), whichever is larger.
    texture_bytes: u64,
    texture_budget: u64,
    #[cfg(test)]
    peak_texture_bytes: u64,
    /// And the buffers: (uniform, size class, buffer).
    used_buffers: Vec<(bool, u64, wgpu::Buffer)>,
    buffer_bytes: u64,
    /// The largest texture side an intermediate may have: the device's,
    /// or a simulated smaller one (`testing::simulate_max_texture_size`).
    limit: i64,
    /// Whether an intermediate past `limit` was asked for: the run is then
    /// abandoned, never submitted, and done through the executor instead.
    oversize: bool,
}

/// The largest texture side the filter's intermediates may have on
/// `device`, for what is drawn on this thread.
pub(crate) fn side_limit(device: &wgpu::Device) -> i64 {
    let device = device.limits().max_texture_dimension_2d;
    let simulated = crate::diagnostics::settings()
        .max_texture_size
        .unwrap_or(u32::MAX);
    i64::from(device.min(simulated))
}

/// A buffer bound at `size` bytes: pooled buffers are larger, and the
/// shader reads `arrayLength`.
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
            pending: Vec::new(),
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
            used_buffers: Vec::new(),
            buffer_bytes: 0,
            limit: side_limit(device),
            oversize: false,
        }
    }

    /// The source over `rect` (source texels), decoded and cut by the job's
    /// corners.
    fn load(
        &mut self,
        source: &wgpu::TextureView,
        encoded: bool,
        job: &FilterJob,
        tile: TexelRect,
        source_rect: TexelRect,
    ) -> Tex {
        let out = self.tex(tile);
        let mut params = Params {
            gamma: u32::from(self.pipelines.format.is_srgb()),
            ..Params::default()
        };
        // Texel `at` of the output is source texel `at + origin`; with
        // corners, each one's coverage, as the software path has it. `tile`
        // is in the job's lattice; the source, in its own texels.
        let tile = job.in_source(tile);
        let source_origin = job.in_source(source_rect);
        let mut coverage = Vec::new();
        if let Some(mask) = job.corners() {
            params.masked = 1;
            params.count = width(tile);
            params.rel2 = [i32::try_from(height(tile)).unwrap_or(i32::MAX), 0];
            coverage = mask.gpu_data(tile);
        }
        if let (Some(x), Some(y)) = (
            relative_offset(tile.x0, source_origin.x0),
            relative_offset(tile.y0, source_origin.y0),
        ) {
            params.rel = [x, y];
            self.draw(
                if encoded { 8 } else { 0 },
                &out,
                source,
                None,
                &coverage,
                params,
            );
        } else {
            // No source texel is that far: nothing to load.
            self.clear(&out);
        }
        out
    }

    /// `tex`'s texels, read back (submitting this run): row by row, the
    /// rows `stride` texels apart.
    fn read_back(self, tex: &Tex) -> (Vec<[f32; 4]>, usize) {
        let (w, h) = (tex.texture.width(), tex.texture.height());
        let row = (w * 16).div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iced_texture_cache filter readback"),
            size: u64::from(row) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let device = self.device;
        let mut run = self;
        run.flush_draws();
        run.encoder.copy_texture_to_buffer(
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
        run.submit();
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let texels =
            bytemuck::pod_collect_to_vec::<u8, [f32; 4]>(&readback.slice(..).get_mapped_range());
        (texels, row as usize / 16)
    }

    /// `current` (the plan's output, over its rect) into the store's
    /// `target`, whose first texel is `out_rect`'s.
    fn store(&mut self, target: &wgpu::TextureView, current: &Tex, out_rect: TexelRect) {
        // An empty rect's texture holds no texel of it (review r1 #4):
        // nothing is read.
        let rel = if current.rect.is_empty() {
            None
        } else {
            rel(out_rect, current.rect)
        };
        let params = Params {
            rel: rel.unwrap_or([i32::MAX / 2; 2]),
            gamma: u32::from(self.pipelines.format.is_srgb()),
            ..Params::default()
        };
        self.draw_into(
            7,
            target,
            &current.view,
            None,
            &[],
            params,
            true,
            "filter store",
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
            .write_buffer(&storage, 0, bytemuck::cast_slice(&[0.0_f32]));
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
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.pipelines.table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.pipelines.boundary.as_entire_binding(),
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

    /// An intermediate over `rect`, from the pool, its size checked against
    /// the device's limit before anything is allocated (review r1 #2): past
    /// it, the run is marked `oversize` and gets an empty stand-in (the
    /// commands are never submitted; the caller redoes the job through
    /// the executor, `through_executor`).
    ///
    /// Its contents are whatever the pool's last user left (review r1 #4):
    /// every caller draws into it or [`clear`](Self::clear)s it.
    fn tex(&mut self, rect: TexelRect) -> Tex {
        let fits = |a: i64, b: i64| b.saturating_sub(a) <= self.limit;
        let rect = if fits(rect.x0, rect.x1) && fits(rect.y0, rect.y1) {
            rect
        } else {
            self.oversize = true;
            TexelRect::new(0, 0, 0, 0)
        };
        let (w, h) = (width(rect).max(1), height(rect).max(1));
        if let Some(texture) = self
            .used
            .iter()
            .find(|t| Rc::strong_count(t) == 1 && t.width() == w && t.height() == h)
        {
            return Tex {
                view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
                texture: Rc::clone(texture),
                rect,
            };
        }
        let bytes = u64::from(w) * u64::from(h) * 16;
        if self.texture_bytes + bytes > self.texture_budget
            && self.used.iter().any(|t| Rc::strong_count(t) == 1)
        {
            // Different-sized dead textures still belong to the encoder.
            // Finish their GPU work before replacing them under pressure.
            self.finish_batch(true);
            self.used.retain(|texture| {
                if Rc::strong_count(texture) > 1 {
                    return true;
                }
                self.texture_bytes -= u64::from(texture.width()) * u64::from(texture.height()) * 16;
                false
            });
        }
        let tex = self.pipelines.intermediate(self.device, rect);
        self.texture_bytes += bytes;
        #[cfg(test)]
        {
            self.peak_texture_bytes = self.peak_texture_bytes.max(self.texture_bytes);
        }
        self.used.push(tex.texture.clone());
        tex
    }

    /// An intermediate over `rect`, cleared: transparent everywhere, for a
    /// pass that has nothing to draw.
    fn blank(&mut self, rect: TexelRect) -> Tex {
        let tex = self.tex(rect);
        self.clear(&tex);
        tex
    }

    /// Clears `tex` to transparent.
    fn clear(&mut self, tex: &Tex) {
        self.flush_draws();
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
        // `fs_taps` and `fs_line` sum `count` terms through the tree.
        assert!(
            !matches!(entry, 2 | 6) || params.count < PAIRWISE_TERMS,
            "a sum of {} terms past the pairwise tree's levels",
            params.count
        );
        let pipeline = match (entry, params.wrap) {
            (2, 0) if params.count <= SHORT_TAP_LIMIT => SHORT_TAPS,
            (3, 0) => DIRECT_HALVE,
            _ => entry,
        };
        #[cfg(test)]
        let pipeline = if self.pipelines.general {
            entry
        } else {
            pipeline
        };
        self.draw_into(
            pipeline,
            &out.view,
            input,
            second,
            data,
            params,
            !out.rect.is_empty(),
            [
                "filter load",
                "filter matrix",
                "filter taps",
                "filter halve",
                "filter reconstruct",
                "filter shadow",
                "filter line",
                "filter store",
                "filter load",
                "filter short taps",
                "filter broadcast",
            ][entry],
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_into(
        &mut self,
        entry: usize,
        out: &wgpu::TextureView,
        input: &wgpu::TextureView,
        second: Option<&wgpu::TextureView>,
        data: &[f32],
        params: Params,
        draw: bool,
        label: &'static str,
    ) {
        if std::env::var_os("LUMINATE_BENCH_PIPELINES").is_some() {
            eprintln!(
                "overview filter pass: {label} input={}x{} output={}x{} rel={:?} axis={} count={} wrap={} period={} gamma={} masked={}",
                input.texture().width(),
                input.texture().height(),
                out.texture().width(),
                out.texture().height(),
                params.rel,
                params.axis,
                params.count,
                params.wrap,
                params.period,
                params.gamma,
                params.masked,
            );
        }
        let data: Vec<f32> = if data.is_empty() {
            vec![0.0]
        } else {
            data.to_vec()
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
            .write_buffer(&storage, 0, bytemuck::cast_slice(&data));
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
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.pipelines.table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.pipelines.boundary.as_entire_binding(),
                },
            ],
        });
        // Compile independent first-use pipelines together once the draws
        // are known. Already-built pipelines take the immediate encoding path.
        if self.pending.is_empty() && self.pipelines.passes[entry].get().is_some() {
            self.encode_draw(entry, out, &bind_group, draw, label);
        } else {
            self.pending.push(PendingDraw {
                entry,
                target: out.clone(),
                bindings: bind_group,
                draw,
                label,
            });
        }
    }

    fn flush_draws(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            let mut needed = [false; PIPELINE_COUNT];
            for pass in &self.pending {
                needed[pass.entry] = self.pipelines.passes[pass.entry].get().is_none();
            }
            if needed.iter().filter(|&&missing| missing).count() > 1 {
                let (pipelines, device) = (self.pipelines, self.device);
                needed
                    .into_par_iter()
                    .enumerate()
                    .for_each(|(entry, missing)| {
                        if missing {
                            pipelines.pipeline(device, entry);
                        }
                    });
            }
        }
        for pass in std::mem::take(&mut self.pending) {
            self.encode_draw(
                pass.entry,
                &pass.target,
                &pass.bindings,
                pass.draw,
                pass.label,
            );
        }
    }

    fn encode_draw(
        &mut self,
        entry: usize,
        out: &wgpu::TextureView,
        bind_group: &wgpu::BindGroup,
        draw: bool,
        label: &'static str,
    ) {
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
        if draw {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        drop(pass);
        crate::timing::finish(timer, &mut self.encoder);
    }

    /// The executor's `mirrored`: each axis over the box, mirrored at its
    /// ends — the box mean where `Axis::mirrored_mean` allows, otherwise the
    /// box read through its reflection and blurred (`periodic_axis`) — then
    /// clamped.
    fn mirrored(&mut self, source: Tex, x: &Axis, y: &Axis) -> Tex {
        let bounds = source.rect;
        let horizontal = self.mirrored_axis(source, 0, x, false);
        // After a horizontal mean every column is identical. Even a
        // periodic vertical pass only needs to filter the retained column.
        let vertical = self.mirrored_axis(horizontal, 1, y, true);
        if vertical.rect == bounds {
            return vertical;
        }
        let out = self.tex(bounds);
        self.draw(
            BROADCAST,
            &out,
            &vertical.view,
            None,
            &[],
            Params::default(),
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
            return self.blank(b);
        }
        if axis.mirrored_mean(n.unsigned_abs()) {
            // One fragment per distinct line. Preserve the perpendicular
            // lattice coordinates for the following axis's reconstruction.
            let line = if along == 0 {
                TexelRect::new(b.x0, b.y0, b.x0 + 1, b.y1)
            } else {
                TexelRect::new(b.x0, b.y0, b.x1, b.y0 + 1)
            };
            // The general shader control retains the original full-box draws.
            #[cfg(test)]
            let line = if self.pipelines.general { b } else { line };
            let out = self.tex(line);
            let weight = (1.0 / n as f64) as f32;
            let weights = vec![weight; usize::try_from(n).unwrap_or(0)];
            self.draw(
                6,
                &out,
                &source.view,
                None,
                &weights,
                Params {
                    axis: along,
                    count: u32::try_from(n).unwrap_or(0),
                    clamp_out: u32::from(clamp),
                    ..Params::default()
                },
            );
            return out;
        }
        self.periodic_axis(source, along, axis, n, clamp)
    }

    /// The executor's `mirrored_line` without its extension (review r1 #2):
    /// the box mirrored at its ends is periodic, period `2n`, so each
    /// halving of it is too — the first `n` samples, each later level half
    /// its predecessor's period when that is even and the same otherwise
    /// (`D_k[j + P_k]` reads `D_{k−1}` `2P_k` further on, a multiple of
    /// `P_{k−1}`). One period of each level is kept, texel `t` holding every
    /// sample `j ≡ t`, and read modulo its period (the shader's `wrap`); the
    /// box itself is read through the reflection. So no intermediate is
    /// longer than the box, however far the blur reaches past it, where the
    /// mirrored extension was the box plus the window on both sides. Every
    /// value is the same `f32` sum of the same values as the executor's
    /// (whose extension covers every sample its outputs read), so the
    /// results agree bit for bit. Offsets arrive reduced modulo the period,
    /// so the shader's `%` sees no negative operand (SPIR-V's signed
    /// remainder of a negative differs between drivers).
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
            let output = self.tex(b);
            // Output index u (texel lo + u) reads box index u + first + i,
            // mirrored.
            self.draw(
                2,
                &output,
                &source.view,
                None,
                taps.weights(),
                Params {
                    rel: place(taps.first().rem_euclid(2 * n)),
                    axis: along,
                    count,
                    clamp_out: u32::from(clamp),
                    wrap: WRAP_MIRROR,
                    period: period_of(n),
                    ..Params::default()
                },
            );
            return output;
        }
        // The first halving, from the mirrored box: texel t is sample j ≡ t
        // (mod n), which reads absolute indices 2j − 1 … 2j + 2.
        let mut period = n;
        let mut level = self.tex(axis_rect(0, period));
        self.draw(
            3,
            &level,
            &source.view,
            None,
            &[],
            Params {
                rel: place((-1 - lo).rem_euclid(2 * n)),
                axis: along,
                wrap: WRAP_MIRROR,
                period: period_of(n),
                ..Params::default()
            },
        );
        drop(source);
        for _ in 1..axis.halvings() {
            let next_period = if period % 2 == 0 { period / 2 } else { period };
            let next = self.tex(axis_rect(0, next_period));
            self.draw(
                3,
                &next,
                &level.view,
                None,
                &[],
                Params {
                    rel: place(period - 1),
                    axis: along,
                    wrap: WRAP_PERIODIC,
                    period: period_of(period),
                    ..Params::default()
                },
            );
            level = next;
            period = next_period;
        }
        // The reduced Gaussian over the samples the outputs reconstruct
        // from: texel u is sample m_lo + u.
        let hi = lo + n;
        let (m_lo, _) = axis.reconstruction(lo).expect("reduced");
        let (m_hi, _) = axis.reconstruction(hi - 1).expect("reduced");
        let blurred = self.tex(axis_rect(m_lo, m_hi.saturating_add(4)));
        self.draw(
            2,
            &blurred,
            &level.view,
            None,
            taps.weights(),
            Params {
                rel: place(m_lo.saturating_add(taps.first()).rem_euclid(period)),
                axis: along,
                count,
                wrap: WRAP_PERIODIC,
                period: period_of(period),
                ..Params::default()
            },
        );
        drop(level);
        let output = self.tex(b);
        self.reconstruct(axis, &blurred, &output, along, (lo, hi), m_lo, clamp);
        output
    }

    /// The executor's `separable`: the x axis over every source row into the
    /// output's columns, then the y axis into the output's rows, clamped.
    fn separable(&mut self, source: Tex, x: &Axis, y: &Axis, rect: TexelRect) -> Tex {
        let s = source.rect;
        if s.is_empty() || rect.is_empty() {
            // Nothing to read, or nothing to draw: transparent, not the
            // pool's leftovers (review r1 #4).
            return self.blank(rect);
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

    /// One axis (`along` 0: x, 1: y) of `source` into the indices of `out`
    /// along it (the other axis's indices are the source's).
    #[allow(clippy::too_many_lines)] // the executor's `axis`, step for step
    fn axis(&mut self, source: Tex, along: u32, axis: &Axis, out: TexelRect, clamp: bool) -> Tex {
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
            let output = self.tex(out);
            let (src_lo, _) = span(source.rect);
            if let Some(rel) = offset(out_lo + taps.first() - src_lo) {
                self.draw(
                    2,
                    &output,
                    &source.view,
                    None,
                    taps.weights(),
                    Params {
                        rel: place(rel),
                        axis: along,
                        count: u32::try_from(taps.weights().len()).unwrap_or(0),
                        clamp_out: u32::from(clamp),
                        ..Params::default()
                    },
                );
            } else {
                // Every read is past the source: transparent.
                self.clear(&output);
            }
            return output;
        }
        // Halvings: level j reads 2j − 1 … 2j + 2 of the level before.
        let source_rect = source.rect;
        let mut level = source;
        let (mut start, mut end) = span(source_rect);
        for _ in 0..axis.halvings() {
            let last = end - 1;
            let next_lo = (start - 2).div_euclid(2) + i64::from((start - 2).rem_euclid(2) != 0);
            let next_hi = (last + 1).div_euclid(2);
            let rect = with(source_rect, next_lo, next_hi + 1);
            let tex = self.tex(rect);
            if let Some(rel) = offset(2 * next_lo - 1 - start) {
                self.draw(
                    3,
                    &tex,
                    &level.view,
                    None,
                    &[],
                    Params {
                        rel: place(rel),
                        axis: along,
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
        // The reduced Gaussian over the samples the outputs reconstruct from.
        let (m_lo, _) = axis.reconstruction(out_lo).expect("reduced");
        let (m_hi, _) = axis.reconstruction(out_hi - 1).expect("reduced");
        let b_rect = with(source_rect, m_lo, m_hi.saturating_add(4));
        let blurred = self.tex(b_rect);
        if let Some(rel) = offset(m_lo + taps.first() - start) {
            self.draw(
                2,
                &blurred,
                &level.view,
                None,
                taps.weights(),
                Params {
                    rel: place(rel),
                    axis: along,
                    count: u32::try_from(taps.weights().len()).unwrap_or(0),
                    ..Params::default()
                },
            );
        } else {
            self.clear(&blurred);
        }
        drop(level);
        let output = self.tex(out);
        self.reconstruct(
            axis,
            &blurred,
            &output,
            along,
            (out_lo, out_hi),
            m_lo,
            clamp,
        );
        output
    }

    /// The cubic B-spline back to full resolution, from the reduced samples
    /// `m_lo…` in `blurred` into `output` over `out_lo..out_hi` along the
    /// axis.
    #[allow(clippy::too_many_arguments)]
    fn reconstruct(
        &mut self,
        axis: &Axis,
        blurred: &Tex,
        output: &Tex,
        along: u32,
        (out_lo, out_hi): (i64, i64),
        m_lo: i64,
        clamp: bool,
    ) {
        // The B-spline, per output index: the first sample's texel in
        // `blurred`, and its four weights.
        let mut entries = Vec::with_capacity(usize::try_from(out_hi - out_lo).unwrap_or(0) * 5);
        for x in out_lo..out_hi {
            let (m, w) = axis.reconstruction(x).expect("reduced");
            entries.push((m - m_lo) as f32);
            entries.extend(w);
        }
        self.draw(
            4,
            output,
            &blurred.view,
            None,
            &entries,
            Params {
                axis: along,
                clamp_out: u32::from(clamp),
                ..Params::default()
            },
        );
    }
}

#[cfg(test)]
mod helper_tests {
    use super::{reduced_axis_extra, relative_offset};

    #[test]
    fn relative_offset_narrows_after_subtraction() {
        // Both absolute lattice coordinates exceed i32, but their physical
        // texture offset is small and valid.
        assert_eq!(
            relative_offset(i64::from(i32::MAX) + 17, i64::from(i32::MAX) + 9),
            Some(8)
        );
        assert_eq!(relative_offset(i64::MIN, 1), None);
    }

    #[test]
    fn reduced_shadow_axes_reserve_reconstruction_tail() {
        // Shadow uses the same separable axis allocator as blur; each
        // reduced axis reserves the internal b_rect reconstruction tail.
        assert_eq!(reduced_axis_extra(false), 0);
        assert_eq!(reduced_axis_extra(true), 4);
    }
}
