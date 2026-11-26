//! The GPU path: one iced primitive pipeline running `gradient.wgsl`, the
//! shader mirror of `iced_animate::gradient`. Each draw has a uniform slot
//! (placement and the gradient's header); every draw's segments go into one
//! growable store per frame — a read-only storage buffer, or, where the
//! fragment stage has none (WebGL2), an `Rgba32Float` texture read with
//! `textureLoad`, as the composite pipeline's clips do.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use iced_animate::gradient::Packed;
use iced_core::Rectangle;
use iced_graphics::Viewport;
use iced_wgpu::primitive::{Pipeline, Primitive};

use super::{Device, GradientPaint, Local, PaintTerm, SnapshotRaster};

/// The most cross-fade terms one draw evaluates (`iced_animate`'s bound).
const MAX_TERMS: usize = iced_animate::gradient::motion::MAX_TERMS;

const SOURCE: &str = include_str!("../shader/gradient.wgsl");

/// Draws a CPU-rasterised gradient (premultiplied bytes) texel for device
/// pixel: the fallback for a gradient whose segments the GPU store cannot
/// hold. `textureLoad`, no filtering, so the bytes are the CPU's.
const BLIT: &str = r"
struct Blit { origin: vec4<f32> }
@group(0) @binding(0) var<uniform> blit: Blit;
@group(0) @binding(1) var image: texture_2d<f32>;
struct Vertex { @builtin(position) position: vec4<f32> }
@vertex fn vs_main(@builtin(vertex_index) index: u32) -> Vertex {
    let positions = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    var out: Vertex;
    out.position = vec4(positions[index], 0.0, 1.0);
    return out;
}
@fragment fn fs_main(in: Vertex) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(in.position.xy) - blit.origin.xy);
    let size = vec2<i32>(textureDimensions(image));
    if any(p < vec2(0)) || any(p >= size) { return vec4(0.0); }
    return textureLoad(image, p, 0);
}
";

// The test hooks' settings (a forced texture store, simulated limits) and
// the counters of stores allocated and range fallbacks travel with each
// primitive: see `diagnostics`.

/// Vectors a row of the segment texture holds.
const TEXTURE_WIDTH: u32 = 1024;

/// The shader's source for a store in a texture or a buffer.
pub(crate) fn source(texture: bool) -> String {
    static NOISE: OnceLock<String> = OnceLock::new();
    let noise = NOISE.get_or_init(|| {
        let bytes = &iced_animate::gradient::paint::BLUE_NOISE;
        let words: Vec<String> = bytes
            .chunks(4)
            .map(|b| {
                let word = u32::from(b[0])
                    | (u32::from(b[1]) << 8)
                    | (u32::from(b[2]) << 16)
                    | (u32::from(b[3]) << 24);
                format!("0x{word:08x}u")
            })
            .collect();
        words.join(", ")
    });
    let (binding, fetch) = if texture {
        (
            "@group(1) @binding(0) var segments_texture: texture_2d<f32>;",
            "return textureLoad(segments_texture, vec2<u32>(index % TEXTURE_WIDTH, index / TEXTURE_WIDTH), 0);",
        )
    } else {
        (
            "@group(1) @binding(0) var<storage, read> segments_buffer: array<vec4<f32>>;",
            "return segments_buffer[index];",
        )
    };
    SOURCE
        .replace("//@BINDING", binding)
        .replace("//@FETCH", fetch)
        .replace(
            "//@CONSTANTS",
            &iced_animate::gradient::color::wgsl_constants(),
        )
        .replace("//@NOISE", noise)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    origin_scale: [f32; 4],
    rect: [f32; 4],
    corners_rect: [f32; 4],
    radii01: [f32; 4],
    radii23: [f32; 4],
    anchor_dither: [f32; 4],
    /// The terms' count; `w` always 0: the key of the shader's `opaque`,
    /// which hides rounded sums from the GPU compiler's algebra.
    counts: [u32; 4],
    box_size: [f32; 4],
    /// The snapshot's uploaded texels' first column and row in its grid,
    /// and the grid's size.
    snapshot: [u32; 4],
    /// Per term: its header's offset in the store, its weight's bits, and
    /// 1 for the snapshot.
    terms: [[u32; 4]; MAX_TERMS],
    /// Per gradient term: the device position of the point it is measured
    /// from ([`Device::localise`]).
    fields: [[f32; 4]; MAX_TERMS],
}

const PARAMS_SIZE: u64 = std::mem::size_of::<Params>() as u64;
const _: () = assert!(PARAMS_SIZE == 400);

/// One gradient draw. Placed in device pixels in `prepare`, from iced's
/// own placement of the primitive and the viewport's scale factor: the
/// authoritative ones.
#[derive(Debug)]
pub(crate) struct GradientPrimitive {
    paint: GradientPaint,
    /// The bounds handed to iced, before its transformation.
    logical: Rectangle,
    slot: AtomicUsize,
    /// The test settings it was drawn under, and the drawing thread's
    /// counters (see `diagnostics`): the pipeline follows the one and
    /// counts in the other.
    settings: crate::diagnostics::GpuSettings,
    counters: Arc<crate::diagnostics::Gpu>,
}

/// A gradient's packed header, segments and moment tree, as the shader
/// reads them from the store.
fn packing(resolved: &iced_animate::gradient::Resolved) -> Vec<[f32; 4]> {
    let Packed {
        header,
        segments,
        moments,
    } = resolved.packed();
    let mut data = header.to_vec();
    data.extend_from_slice(&segments);
    data.extend_from_slice(&moments);
    data
}

impl GradientPrimitive {
    pub(crate) fn new(paint: &GradientPaint, logical: Rectangle) -> Self {
        Self {
            paint: paint.clone(),
            logical,
            slot: AtomicUsize::new(0),
            settings: crate::diagnostics::settings().gpu,
            counters: crate::diagnostics::gpu(),
        }
    }

    /// The device pixels of `placed` that can show: its visible part (the
    /// widget's viewport) on the target.
    fn shown(&self, placed: &Device, offset: [f32; 2], viewport: &Viewport) -> Option<[i32; 4]> {
        let target = viewport.physical_size();
        let screen = [
            0,
            0,
            i32::try_from(target.width).unwrap_or(i32::MAX),
            i32::try_from(target.height).unwrap_or(i32::MAX),
        ];
        let visible = self.paint.visible().map_or(placed.pixels, |visible| {
            super::device_rect(visible, placed.scale, offset)
        });
        super::intersect(placed.pixels, visible).and_then(|rect| super::intersect(rect, screen))
    }

    /// Whether the shader can draw `shown` of this paint with every
    /// intermediate in range: positions relative to each field's origin
    /// (in the box, for a snapshot), the scale, the stop positions and the
    /// integrals (see
    /// [`SHADER_RANGE`]). Overflow in WGSL gives an undefined value, not
    /// an infinity the limits could recognise, so what could overflow is
    /// not given to the shader at all.
    fn shader_safe(placed: &Device, shown: [i32; 4], local: &Local) -> bool {
        let within = |v: f64| v.abs() <= SHADER_RANGE;
        let inverse = 1.0 / f64::from(placed.scale);
        if !within(inverse) {
            return false;
        }
        // The farthest a shown pixel is from `origin` (device pixels), in
        // box units: the magnitude of the points the shader is handed.
        let reach = |origin: [f32; 2]| {
            [shown[0], shown[2]]
                .iter()
                .map(|x| (f64::from(*x) - f64::from(origin[0])) * inverse)
                .chain(
                    [shown[1], shown[3]]
                        .iter()
                        .map(|y| (f64::from(*y) - f64::from(origin[1])) * inverse),
                )
                .fold(0.0_f64, |most, v| most.max(v.abs()))
        };
        local
            .terms
            .iter()
            .zip(&local.origins)
            .all(|((_, term), origin)| {
                let PaintTerm::Gradient(resolved) = term else {
                    // A snapshot samples in box coordinates.
                    return within(reach(placed.origin));
                };
                // Points relative to the point the gradient is measured from
                // (see `Device::localise`): what `t` and its products are made
                // of.
                let reach = reach(*origin);
                let field = match resolved.field() {
                    iced_animate::gradient::Field::Linear { .. }
                    | iced_animate::gradient::Field::ZeroWidth { .. }
                    | iced_animate::gradient::Field::Solid => within(reach),
                    iced_animate::gradient::Field::Radial { ratio, .. } => {
                        let ratio = f64::from(ratio);
                        ratio >= 1.0 / SHADER_RANGE
                            && within(ratio)
                            && within(reach * ratio.max(1.0))
                    }
                    iced_animate::gradient::Field::Conic { from, .. } => {
                        within(reach) && within(f64::from(from))
                    }
                };
                field
                    && resolved.finite_integrals()
                    && resolved.period().is_none_or(|p| within(f64::from(p)))
                    && resolved
                        .segments()
                        .iter()
                        .all(|s| within(f64::from(s.start)) && within(f64::from(s.end)))
            })
    }

    /// `terms` measured for this draw (round 8): every gradient from one
    /// point near what shows, the centre of the square
    /// (`Device::square`, anchored to the box, as the CPU's) holding the
    /// centre of `shown`. Within a target `f32` holds a pixel's offset
    /// from it to `2^-10` of a pixel at worst (16 384 pixels across).
    fn localise(placed: &Device, shown: [i32; 4], terms: &[(f32, PaintTerm)]) -> Local {
        let centre = |a: i32, b: i32| (i64::from(a) + i64::from(b)).div_euclid(2);
        placed.localise_square(
            terms,
            placed.square(centre(shown[0], shown[2]), centre(shown[1], shown[3])),
        )
    }

    /// The draw's parameters; each gradient term's field the device
    /// position of the point it is measured from (`local`).
    fn params(device: &Device, local: &Local) -> Params {
        let r = device.shape.radii;
        let mut fields = [[0.0; 4]; MAX_TERMS];
        for (field, origin) in fields.iter_mut().zip(&local.origins) {
            *field = [origin[0], origin[1], 0.0, 0.0];
        }
        Params {
            origin_scale: [
                device.origin[0],
                device.origin[1],
                1.0 / device.scale,
                device.opacity,
            ],
            rect: device.shape.rect,
            corners_rect: device.corners_rect,
            radii01: [r[0][0], r[0][1], r[1][0], r[1][1]],
            radii23: [r[2][0], r[2][1], r[3][0], r[3][1]],
            anchor_dither: [
                device.anchor[0] as f32,
                device.anchor[1] as f32,
                if device.dither { 1.0 } else { 0.0 },
                0.0,
            ],
            counts: [0; 4],
            box_size: [device.box_size.width, device.box_size.height, 0.0, 0.0],
            snapshot: [0; 4],
            terms: [[0; 4]; MAX_TERMS],
            fields,
        }
    }
}

struct Slot {
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
}

/// Every draw's segments this frame, in one store that grows.
struct Store {
    texture: bool,
    /// A simulated limit on the vectors it holds
    /// (`testing::simulate_gradient_store_limit`; `u64::MAX`: none).
    simulated: u64,
    /// Where allocations are counted: the drawing thread's counters.
    counters: Arc<crate::diagnostics::Gpu>,
    layout: wgpu::BindGroupLayout,
    /// Vectors the store holds.
    capacity: u32,
    buffer: Option<wgpu::Buffer>,
    image: Option<wgpu::Texture>,
    group: wgpu::BindGroup,
    /// This frame's vectors, so a larger store can be filled again.
    shadow: Vec<[f32; 4]>,
}

impl Store {
    fn new(
        device: &wgpu::Device,
        texture: bool,
        simulated: u64,
        counters: Arc<crate::diagnostics::Gpu>,
    ) -> Self {
        let ty = if texture {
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
            label: Some("iced_texture_cache gradient segments layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty,
                count: None,
            }],
        });
        let (buffer, image, group) =
            Self::allocate(device, &layout, texture, TEXTURE_WIDTH, &counters);
        Self {
            texture,
            simulated,
            counters,
            layout,
            capacity: TEXTURE_WIDTH,
            buffer,
            image,
            group,
            shadow: Vec::new(),
        }
    }

    fn allocate(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        texture: bool,
        capacity: u32,
        counters: &crate::diagnostics::Gpu,
    ) -> (Option<wgpu::Buffer>, Option<wgpu::Texture>, wgpu::BindGroup) {
        if texture {
            crate::diagnostics::count(&counters.gradient_texture_stores);
        } else {
            crate::diagnostics::count(&counters.gradient_buffer_stores);
        }
        if texture {
            let image = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("iced_texture_cache gradient segments"),
                size: wgpu::Extent3d {
                    width: TEXTURE_WIDTH,
                    height: capacity / TEXTURE_WIDTH,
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
                label: Some("iced_texture_cache gradient segments"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                }],
            });
            (None, Some(image), group)
        } else {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iced_texture_cache gradient segments"),
                size: u64::from(capacity) * 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("iced_texture_cache gradient segments"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            (Some(buffer), None, group)
        }
    }

    /// The most vectors this device can hold in one store.
    fn limit(&self, device: &wgpu::Device) -> u64 {
        let limits = device.limits();
        let own = if self.texture {
            u64::from(TEXTURE_WIDTH) * u64::from(limits.max_texture_dimension_2d)
        } else {
            u64::from(limits.max_storage_buffer_binding_size) / 16
        };
        own.min(self.simulated)
    }

    /// Appends `vectors`; returns their offset, or `None` when the device
    /// cannot hold them.
    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vectors: &[[f32; 4]],
    ) -> Option<u32> {
        let start = self.shadow.len();
        let end = start + vectors.len();
        if end as u64 > self.limit(device) {
            return None;
        }
        self.shadow.extend_from_slice(vectors);
        let needed = u32::try_from(end).ok()?.max(1);
        if needed > self.capacity {
            let mut capacity = self.capacity;
            while capacity < needed {
                capacity = capacity.saturating_mul(2);
            }
            let capacity = capacity.div_ceil(TEXTURE_WIDTH) * TEXTURE_WIDTH;
            let (buffer, image, group) =
                Self::allocate(device, &self.layout, self.texture, capacity, &self.counters);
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
            // Whole rows from the first touched.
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
}

pub(crate) struct GradientPipeline {
    format: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    slots: Vec<Slot>,
    used: usize,
    /// What depends on where segments are kept, built by the first
    /// `prepare` (and again when its primitives' settings change it).
    shaded: Option<Shaded>,
    /// Slots drawn as nothing (an empty paint).
    skipped: Vec<bool>,
    /// The CPU fallback: a blit of the software raster, for a gradient
    /// whose segments the store cannot hold this frame.
    blit: wgpu::RenderPipeline,
    blit_layout: wgpu::BindGroupLayout,
    /// Per slot, the fallback's bind group (with its texture and uniform),
    /// when that slot fell back this frame.
    fallbacks: Vec<Option<Fallback>>,
    /// Snapshot rasters as textures, by snapshot: uploaded once, kept while
    /// drawn.
    /// By snapshot: its grid, the texels uploaded, their texture.
    snapshots: HashMap<
        u64,
        (
            Arc<super::mix::Grid>,
            [u32; 4],
            wgpu::Texture,
            wgpu::TextureView,
        ),
    >,
    snapshots_drawn: HashSet<u64>,
    /// No snapshot: a 1×1 texture for the binding.
    no_snapshot: (wgpu::Texture, wgpu::TextureView),
    /// Per slot, this frame's bind group when it samples a snapshot.
    slot_snapshot: Vec<Option<wgpu::BindGroup>>,
}

/// A slot drawn from the CPU's raster.
struct Fallback {
    tiles: Vec<FallbackTile>,
}

/// One texture of a fallback: at most the device's texture limit a side.
struct FallbackTile {
    group: wgpu::BindGroup,
    _texture: wgpu::Texture,
    _buffer: wgpu::Buffer,
}

/// The parts of the gradient pipeline that depend on where segments are
/// kept: the store, and the shader that reads it.
struct Shaded {
    pipeline: wgpu::RenderPipeline,
    store: Store,
}

/// The magnitude every quantity the shader squares or multiplies stays
/// within for its `f32` arithmetic never to overflow (1e18, squared, is
/// far below `f32::MAX`).
const SHADER_RANGE: f64 = 1e18;

impl GradientPipeline {
    /// Appends `vectors` to the segment store: see [`Store::push`].
    fn push(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        vectors: &[[f32; 4]],
    ) -> Option<u32> {
        self.shaded.as_mut()?.store.push(device, queue, vectors)
    }

    /// Builds what depends on where segments are kept, unless it is built
    /// already as `settings` ask (a texture where the device has no storage
    /// buffers, or a test forces it): the first `prepare` builds it, and a
    /// change of the settings its primitives carry builds it again — at a
    /// frame's first `prepare`, as a frame's primitives are drawn under the
    /// same settings. Allocations are counted in `counters`.
    fn adopt(
        &mut self,
        device: &wgpu::Device,
        settings: &crate::diagnostics::GpuSettings,
        counters: &Arc<crate::diagnostics::Gpu>,
    ) {
        let texture =
            settings.gradient_texture || device.limits().max_storage_buffers_per_shader_stage == 0;
        let simulated = settings.gradient_store_limit.unwrap_or(u64::MAX);
        if let Some(shaded) = &mut self.shaded
            && shaded.store.texture == texture
        {
            shaded.store.simulated = simulated;
            if !Arc::ptr_eq(&shaded.store.counters, counters) {
                shaded.store.counters = Arc::clone(counters);
            }
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("iced_texture_cache gradient"),
            source: wgpu::ShaderSource::Wgsl(source(texture).into()),
        });
        let store = Store::new(device, texture, simulated, Arc::clone(counters));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("iced_texture_cache gradient"),
            bind_group_layouts: &[&self.layout, &store.layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("iced_texture_cache gradient"),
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
                    format: self.format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        self.shaded = Some(Shaded { pipeline, store });
    }
}

impl Pipeline for GradientPipeline {
    fn new(device: &wgpu::Device, _: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iced_texture_cache gradient params"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(PARAMS_SIZE),
                    },
                    count: None,
                },
                // The snapshot a cross-fade samples (a 1×1 texture when none).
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
        let no_snapshot = snapshot_texture(device, 1, 1);
        let (blit, blit_layout) = blit_pipeline(device, format);
        Self {
            format,
            layout,
            slots: Vec::new(),
            used: 0,
            shaded: None,
            skipped: Vec::new(),
            blit,
            blit_layout,
            fallbacks: Vec::new(),
            snapshots: HashMap::new(),
            snapshots_drawn: HashSet::new(),
            no_snapshot,
            slot_snapshot: Vec::new(),
        }
    }

    fn trim(&mut self) {
        self.slots.truncate(self.used);
        self.used = 0;
        if let Some(shaded) = &mut self.shaded {
            shaded.store.shadow.clear();
        }
        self.skipped.clear();
        self.fallbacks.clear();
        self.slot_snapshot.clear();
        let drawn = std::mem::take(&mut self.snapshots_drawn);
        self.snapshots.retain(|id, _| drawn.contains(id));
    }
}

impl Primitive for GradientPrimitive {
    type Pipeline = GradientPipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        pipeline.adopt(device, &self.settings, &self.counters);
        let slot = pipeline.used;
        pipeline.used += 1;
        if slot == pipeline.slots.len() {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iced_texture_cache gradient params"),
                size: PARAMS_SIZE,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let group = params_group(device, &pipeline.layout, &buffer, &pipeline.no_snapshot.1);
            pipeline.slots.push(Slot { buffer, group });
        }
        // iced's transformation of the primitive: `bounds` is `logical`
        // under it. Device pixels are those times the viewport's scale.
        let k = if self.logical.width > 0.0 {
            bounds.width / self.logical.width
        } else {
            1.0
        };
        let scale = viewport.scale_factor() * k;
        let offset = [
            (bounds.x - self.logical.x * k) * viewport.scale_factor(),
            (bounds.y - self.logical.y * k) * viewport.scale_factor(),
        ];
        let Some(placed) = self.paint.device(scale, offset) else {
            pipeline.skipped.resize(slot + 1, false);
            pipeline.skipped[slot] = true;
            self.slot.store(slot, Ordering::Relaxed);
            return;
        };
        // What can show: the paint's visible part, on the target. Nothing:
        // the slot draws nothing (never the shader on stale parameters).
        let Some(shown) = self.shown(&placed, offset, viewport) else {
            pipeline.skipped.resize(slot + 1, false);
            pipeline.skipped[slot] = true;
            self.slot.store(slot, Ordering::Relaxed);
            return;
        };
        let local = Self::localise(&placed, shown, self.paint.terms());
        let mut params = Self::params(&placed, &local);
        let mut snapshot = None;
        // Geometry past what the shader's f32 holds without overflowing
        // (whose results WGSL leaves undefined) is drawn from the CPU's
        // raster, as a store that cannot hold it is.
        let safe = Self::shader_safe(&placed, shown, &local);
        let mut fits = safe && local.terms.len() <= MAX_TERMS;
        let mut count = 0;
        for (weight, term_of) in &local.terms {
            if !fits {
                break;
            }
            let term = &mut params.terms[count];
            term[1] = weight.to_bits();
            match term_of {
                PaintTerm::Gradient(r) => match pipeline.push(device, queue, &packing(r)) {
                    Some(offset) => term[0] = offset,
                    None => fits = false,
                },
                PaintTerm::Snapshot(raster) => {
                    // One snapshot per draw (a mix freezes into one), and
                    // only one whose sampled texels fit one texture: a box
                    // shrunk below the size it froze at samples the whole
                    // grid across a few pixels.
                    if snapshot.is_some() || !snapshot_fits(device, raster, &placed, shown, self) {
                        fits = false;
                    } else {
                        term[2] = 1;
                        snapshot = Some(Arc::clone(raster));
                    }
                }
            }
            count += 1;
        }
        if !fits {
            // Never drawn as nothing: the software raster's bytes, blitted.
            if safe {
                log::warn!(
                    "A gradient's segments exceed what the GPU's store holds this frame; it \
                     is drawn from the CPU's raster"
                );
            } else {
                log::debug!(
                    "A gradient's geometry is past the shader's f32 range; it is drawn from \
                     the CPU's raster"
                );
                crate::diagnostics::count(&self.counters.gradient_range_fallbacks);
            }
            let raster = fallback(pipeline, device, queue, self, &placed, shown);
            pipeline.fallbacks.resize_with(slot + 1, || None);
            pipeline.skipped.resize(slot + 1, false);
            // Nothing that can show (or nothing made): the slot draws
            // nothing rather than the shader on another draw's parameters.
            pipeline.skipped[slot] = raster.tiles.is_empty();
            pipeline.fallbacks[slot] = Some(raster);
            self.slot.store(slot, Ordering::Relaxed);
            return;
        }
        params.counts[0] = count as u32;
        pipeline.slot_snapshot.resize_with(slot + 1, || None);
        if let Some(raster) = snapshot {
            bind_snapshot(
                pipeline,
                device,
                queue,
                slot,
                &raster,
                &placed,
                shown,
                &mut params,
            );
        }
        queue.write_buffer(&pipeline.slots[slot].buffer, 0, bytemuck::bytes_of(&params));
        self.slot.store(slot, Ordering::Relaxed);
    }

    fn draw(&self, pipeline: &Self::Pipeline, pass: &mut wgpu::RenderPass<'_>) -> bool {
        let slot = self.slot.load(Ordering::Relaxed);
        if pipeline.skipped.get(slot).copied().unwrap_or(false) {
            return true;
        }
        if let Some(Some(raster)) = pipeline.fallbacks.get(slot) {
            pass.set_pipeline(&pipeline.blit);
            for tile in &raster.tiles {
                pass.set_bind_group(0, &tile.group, &[]);
                pass.draw(0..3, 0..1);
            }
            return true;
        }
        let Some(binding) = pipeline.slots.get(slot) else {
            return false;
        };
        let Some(shaded) = &pipeline.shaded else {
            return false;
        };
        pass.set_pipeline(&shaded.pipeline);
        let group = pipeline
            .slot_snapshot
            .get(slot)
            .and_then(Option::as_ref)
            .unwrap_or(&binding.group);
        pass.set_bind_group(0, group, &[]);
        pass.set_bind_group(1, &shaded.store.group, &[]);
        pass.draw(0..3, 0..1);
        true
    }
}

/// Whether the texels of `raster` a draw over `shown` samples fit one
/// texture on `device` (see [`bind_snapshot`]); when not, the draw is the
/// CPU's raster, as for a store that cannot hold a gradient.
fn snapshot_fits(
    device: &wgpu::Device,
    raster: &Arc<SnapshotRaster>,
    placed: &Device,
    shown: [i32; 4],
    primitive: &GradientPrimitive,
) -> bool {
    let grid = raster.grid(placed.scale);
    let rect = grid.texels_for(shown, placed.box_origin(), placed.scale, placed.box_size);
    let side = device.limits().max_texture_dimension_2d.min(
        primitive
            .settings
            .gradient_snapshot_side
            .unwrap_or(u32::MAX),
    );
    rect[2] - rect[0] <= side && rect[3] - rect[1] <= side
}

/// Uploads `raster` (once per raster) and binds it for `slot`, its
/// extent into `params`.
#[allow(clippy::too_many_arguments)] // one slot's binding: its pipeline, device and placement
fn bind_snapshot(
    pipeline: &mut GradientPipeline,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    slot: usize,
    raster: &Arc<SnapshotRaster>,
    placed: &Device,
    shown: [i32; 4],
    params: &mut Params,
) {
    let id = raster.id;
    let grid = raster.grid(placed.scale);
    // Only the texels this draw samples, wherever they lie in the grid.
    let rect = grid.texels_for(shown, placed.box_origin(), placed.scale, placed.box_size);
    params.box_size[2] = grid.extent[0];
    params.box_size[3] = grid.extent[1];
    params.snapshot = [rect[0], rect[1], grid.width, grid.height];
    // The device position of the first uploaded texel's centre, in `f64`:
    // the shader places texels relative to it, so an index far into a
    // large grid keeps its fraction.
    if let Some(term) = params.terms.iter().position(|term| term[2] == 1) {
        let origin = placed.box_origin();
        let step = |k: usize, first: u32| {
            origin[k]
                + (f64::from(first) + 0.5) * f64::from(placed.box_size_side(k))
                    / f64::from(grid.extent[k])
                    * f64::from(placed.scale)
        };
        params.fields[term] = [step(0, rect[0]) as f32, step(1, rect[1]) as f32, 0.0, 0.0];
    }
    let current = pipeline
        .snapshots
        .get(&id)
        .is_some_and(|(made, at, _, _)| Arc::ptr_eq(made, &grid) && *at == rect);
    if !current {
        let (width, height) = (rect[2] - rect[0], rect[3] - rect[1]);
        let (texture, view) = snapshot_texture(device, width, height);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&grid.half_bits(rect)),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 8),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let _ = pipeline
            .snapshots
            .insert(id, (Arc::clone(&grid), rect, texture, view));
    }
    let _ = pipeline.snapshots_drawn.insert(id);
    let view = &pipeline.snapshots[&id].3;
    pipeline.slot_snapshot[slot] = Some(params_group(
        device,
        &pipeline.layout,
        &pipeline.slots[slot].buffer,
        view,
    ));
}

/// An `Rgba16Float` texture of `width × height` for a snapshot, and its
/// view.
fn snapshot_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("iced_texture_cache gradient snapshot"),
        size: wgpu::Extent3d {
            width,
            height,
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

/// A slot's bind group: its parameters and the snapshot it samples.
fn params_group(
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
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(snapshot),
            },
        ],
    })
}

/// The fallback's pipeline: a blit of premultiplied bytes.
fn blit_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        source: wgpu::ShaderSource::Wgsl(BLIT.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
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
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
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
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    (pipeline, layout)
}

/// The software raster of `paint` over `rect` (device pixels: what can
/// show), uploaded in tiles no larger than the device allows: the CPU
/// fallback (the very bytes `software.rs` draws).
fn fallback(
    pipeline: &GradientPipeline,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    primitive: &GradientPrimitive,
    placed: &Device,
    rect: [i32; 4],
) -> Fallback {
    let paint = &primitive.paint;
    let area = |a: i32, b: i32| u64::try_from(i64::from(b) - i64::from(a)).unwrap_or(0);
    crate::diagnostics::count_by(
        &primitive.counters.gradient_raster_pixels,
        area(rect[0], rect[2]).saturating_mul(area(rect[1], rect[3])),
    );
    // Only `rect` (what shows) is rasterised: never the whole paint; in
    // tiles of at most 4 096 texels a side, or what a test simulates.
    let tile = primitive.settings.gradient_fallback_tile.unwrap_or(4096);
    let side = device.limits().max_texture_dimension_2d.min(tile).max(1);
    let side = i32::try_from(side).unwrap_or(4096);
    let mut tiles = Vec::new();
    let mut top = rect[1];
    while top < rect[3] {
        let bottom = top.saturating_add(side).min(rect[3]);
        let mut left = rect[0];
        while left < rect[2] {
            let right = left.saturating_add(side).min(rect[2]);
            tiles.push(fallback_tile(
                pipeline,
                device,
                queue,
                paint,
                placed,
                [left, top, right, bottom],
            ));
            left = right;
        }
        top = bottom;
    }
    Fallback { tiles }
}

/// One tile of [`fallback`].
#[allow(clippy::cast_sign_loss)] // a non-empty tile: right > left, bottom > top
fn fallback_tile(
    pipeline: &GradientPipeline,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    paint: &GradientPaint,
    placed: &Device,
    [left, top, right, bottom]: [i32; 4],
) -> FallbackTile {
    let (w, h) = ((right - left) as u32, (bottom - top) as u32);
    let bytes: Vec<u8> = placed
        .shade_rect(paint.terms(), [left, top, right, bottom])
        .into_iter()
        .flatten()
        .collect();
    let size = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        size,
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
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: None,
        },
        size,
    );
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(
        &buffer,
        0,
        bytemuck::cast_slice(&[left as f32, top as f32, 0.0_f32, 0.0_f32]),
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("iced_texture_cache gradient fallback"),
        layout: &pipeline.blit_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
        ],
    });
    FallbackTile {
        group,
        _texture: texture,
        _buffer: buffer,
    }
}

#[cfg(test)]
mod tests {
    fn validate(texture: bool) {
        let source = super::source(texture);
        let module = match naga::front::wgsl::parse_str(&source) {
            Ok(module) => module,
            Err(error) => panic!("{}", error.emit_to_string(&source)),
        };
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("valid gradient pipeline");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("Params"))
            .unwrap();
        let naga::TypeInner::Struct { span, .. } = ty.inner else {
            panic!("Params is a struct")
        };
        assert_eq!(u64::from(span), super::PARAMS_SIZE);
    }

    #[test]
    fn the_shader_validates_with_a_buffer_store() {
        validate(false);
    }

    #[test]
    fn the_shader_validates_with_a_texture_store() {
        validate(true);
    }
}
