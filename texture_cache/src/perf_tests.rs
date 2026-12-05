//! D76: controlled shader variants and microbenchmarks of the composite's
//! exact read, its decode and the exact blend, timed apart (TEST CODE ONLY:
//! nothing here ships). A pass's GPU timestamps (`timing.rs`, D46) time the
//! whole pass; they cannot separate what one shader does inside it, so each
//! variant here is a full-target pass that does ONE of those things, built
//! from the production WGSL itself (`composite.wgsl`, `blend.wgsl`), and
//! timed by timestamps around the pass.
//!
//! Compiler optimisation: every variant writes a value that depends on all
//! it computed (sums of every tap, every channel), so no read, decode or
//! blend can be dropped as dead; inputs vary per pixel and per tap (a hash
//! of the position, or the texture), so nothing folds to a constant.
//! Instrumentation: the empty variant (a hash written) is the floor every
//! pass pays (rasterisation, the store, the timestamps themselves).
//!
//! Run by hand, one adapter at a time:
//! `LUMINATE_GPU_PERMITS=on cargo test -p iced_texture_cache --lib perf_tests -- --ignored
//! --nocapture --test-threads=1`.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use iced_wgpu::wgpu;
use wgpu::util::DeviceExt as _;

/// The bench's bindings and entry points, appended after `blend.wgsl`.
const BENCH: &str = r"
@group(2) @binding(1) var<uniform> blend_tables: BlendTables;
@group(2) @binding(2) var destination: texture_2d<f32>;
struct Bench {
    offset: vec2<f32>,
    scale: vec2<f32>,
}
@group(1) @binding(2) var<uniform> bench: Bench;

fn bench_point(p: vec2<f32>) -> vec2<f32> {
    return p * bench.scale + bench.offset;
}

fn bench_under(p: vec2<f32>) -> vec4<u32> {
    return blend_bytes(textureLoad(destination, vec2<i32>(floor(p)), 0));
}

fn bench_held(s: vec4<f32>) -> vec4<f32> {
    let held = clamp(s.a, 0.0, 1.0);
    return vec4<f32>(clamp(s.rgb, vec3<f32>(0.0), vec3<f32>(held)), held);
}

// A cheap per-pixel, per-tap value in 0..=1 (integer hash; no transcendental).
fn bench_hash(p: vec2<f32>, k: u32) -> vec4<f32> {
    let u = vec2<u32>(p);
    var h = (u.x * 73856093u) ^ (u.y * 19349663u) ^ (k * 83492791u);
    h = h * 1664525u + 1013904223u;
    return vec4<f32>(
        f32(h & 255u),
        f32((h >> 8u) & 255u),
        f32((h >> 16u) & 255u),
        f32((h >> 24u) & 255u),
    ) / 255.0;
}

// The pass floor: a hash written.
@fragment
fn fs_empty(in: VertexOutput) -> @location(0) vec4<f32> {
    return bench_hash(in.position.xy, 0u);
}

// The production read and blend (no geometry: unwarped, unclipped, full
// coverage), over the destination copy, stored exactly.
@fragment
fn fs_full(in: VertexOutput) -> @location(0) vec4<f32> {
    let source = bench_held(reconstruct_at(bench_point(in.position.xy)));
    return blend_store_srgb(blend_over(source, bench_under(in.position.xy)));
}

// The read alone (taps, decode, weights), written as is.
@fragment
fn fs_read(in: VertexOutput) -> @location(0) vec4<f32> {
    return reconstruct_at(bench_point(in.position.xy));
}

// The 16 texel loads of a Catmull-Rom kernel alone, raw (no decode, no
// weights), summed.
@fragment
fn fs_loads(in: VertexOutput) -> @location(0) vec4<f32> {
    let base = vec2<i32>(floor(bench_point(in.position.xy) - vec2<f32>(0.5)));
    let last = vec2<i32>(textureDimensions(cache_texture)) - vec2<i32>(1);
    var sum = vec4<f32>(0.0);
    for (var j = -1; j <= 2; j = j + 1) {
        for (var i = -1; i <= 2; i = i + 1) {
            sum = sum + textureLoad(cache_texture, clamp(base + vec2<i32>(i, j), vec2<i32>(0), last), 0);
        }
    }
    return sum / 16.0;
}

// 16 decodes (`blend_exact_decode`, as each tap pays) of hashed values,
// no memory read; compare with `fs_hash`, the same without the decode.
@fragment
fn fs_decode(in: VertexOutput) -> @location(0) vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < 16u; k = k + 1u) {
        sum = sum + blend_exact_decode(bench_hash(in.position.xy, k));
    }
    return sum / 16.0;
}

@fragment
fn fs_hash(in: VertexOutput) -> @location(0) vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var k = 0u; k < 16u; k = k + 1u) {
        sum = sum + bench_hash(in.position.xy, k);
    }
    return sum / 16.0;
}

// The exact blend alone: a hashed source over the destination copy.
@fragment
fn fs_blend(in: VertexOutput) -> @location(0) vec4<f32> {
    let source = bench_held(bench_hash(in.position.xy, 1u));
    return blend_store_srgb(blend_over(source, bench_under(in.position.xy)));
}
";

/// The read boundary through raw bytes (an `Rgba8Unorm` view of the cache
/// texture): each colour byte's table decode; alpha `k / 255` as read.
const TEXEL_IN_UNORM: &str = r"
fn texel_in(local: vec2<i32>) -> vec4<f32> {
    let raw = textureLoad(cache_bytes, local, 0);
    let b = blend_bytes(raw);
    return vec4<f32>(
        f32(blend_linear(b.r)) / 16777216.0,
        f32(blend_linear(b.g)) / 16777216.0,
        f32(blend_linear(b.b)) / 16777216.0,
        raw.a,
    );
}
";

/// No decode at all: the hardware's sRGB read as is (NOT exact; timing only).
const TEXEL_IN_RAW: &str = r"
fn texel_in(local: vec2<i32>) -> vec4<f32> {
    return textureLoad(cache_texture, local, 0);
}
";

/// The candidate exact encode: an estimate by the transfer in `f32`, then
/// moved to the byte whose bucket holds `v` (`midpoint[b - 1] <= v <
/// midpoint[b]`). Exact for ANY estimate, since the midpoints increase.
pub(crate) const ENCODE_ESTIMATE: &str = r"
fn blend_encode(v: u32) -> u32 {
    let x = min(f32(v) * (1.0 / 16777216.0), 1.0);
    var e = x * 12.92;
    if (x > 0.0031308) {
        e = 1.055 * pow(x, 1.0 / 2.4) - 0.055;
    }
    var b = u32(clamp(e * 255.0 + 0.5, 0.0, 255.0));
    loop {
        if (b < 255u && v >= blend_midpoint(b)) {
            b = b + 1u;
        } else {
            break;
        }
    }
    loop {
        if (b > 0u && v < blend_midpoint(b - 1u)) {
            b = b - 1u;
        } else {
            break;
        }
    }
    return b;
}
";

/// The same correction from a cheaper estimate: the transfer approximated
/// by three square roots (no `pow`), linear below the knee.
pub(crate) const ENCODE_SQRT: &str = r"
fn blend_encode(v: u32) -> u32 {
    let x = min(f32(v) * (1.0 / 16777216.0), 1.0);
    let s1 = sqrt(x);
    let s2 = sqrt(s1);
    let s3 = sqrt(s2);
    var e = 0.662002687 * s1 + 0.684122060 * s2 - 0.323583601 * s3 - 0.0225411470 * x;
    if (x <= 0.0031308) {
        e = x * 12.92;
    }
    var b = u32(clamp(e * 255.0 + 0.5, 0.0, 255.0));
    loop {
        if (b < 255u && v >= blend_midpoint(b)) {
            b = b + 1u;
        } else {
            break;
        }
    }
    loop {
        if (b > 0u && v < blend_midpoint(b - 1u)) {
            b = b - 1u;
        } else {
            break;
        }
    }
    return b;
}
";

/// A shader variant: the production source with `replace` swapped in for
/// the named functions (the original renamed out of the way).
#[derive(Debug, Clone, Copy)]
struct Variant {
    name: &'static str,
    texel_in: Option<&'static str>,
    encode: Option<&'static str>,
    /// In place of `blend_store_colour` (D85's validity cap).
    store: Option<&'static str>,
}

const PRODUCTION: Variant = Variant {
    name: "production",
    texel_in: None,
    encode: None,
    store: None,
};

/// D85's cap removed (NOT exact: the nearest byte stored as is, valid at
/// the stored alpha or not; timing only): the per-store cost of the cap is
/// production minus this.
const STORE_NO_CAP: &str = r"
fn blend_store_colour(nearest: u32, alpha: u32) -> u32 {
    return nearest;
}
";

impl Variant {
    fn source(self) -> String {
        let mut composite = crate::composite::SHADER.to_owned();
        let mut blend = crate::blend::SHADER.to_owned();
        let mut extra = String::new();
        if let Some(texel_in) = self.texel_in {
            composite = composite.replacen("fn texel_in(", "fn texel_in_production(", 1);
            extra.push_str(texel_in);
        }
        if let Some(encode) = self.encode {
            blend = blend.replacen("fn blend_encode(", "fn blend_encode_search(", 1);
            extra.push_str(encode);
        }
        if let Some(store) = self.store {
            blend = blend.replacen("fn blend_store_colour(", "fn blend_store_colour_capped(", 1);
            extra.push_str(store);
        }
        format!("{composite}\n{blend}\n{BENCH}\n{extra}")
    }
}

/// A future polled to completion on this thread.
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    struct Unpark(std::thread::Thread);
    impl std::task::Wake for Unpark {
        fn wake(self: std::sync::Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = std::sync::Arc::new(Unpark(std::thread::current())).into();
    let mut context = std::task::Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        if let std::task::Poll::Ready(out) = future.as_mut().poll(&mut context) {
            return out;
        }
        std::thread::park();
    }
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    timestamps: bool,
    _permit: crate::gpu_permit::GpuPermit,
}

/// A device on the adapter `WGPU_BACKEND`/`VK_ICD_FILENAMES` select, with
/// timestamp queries when the adapter has them.
fn gpu() -> Option<Gpu> {
    let permit = crate::gpu_permit::acquire();
    let instance = crate::testing::probing_wgpu(|| {
        wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            ..Default::default()
        })
    });
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .ok()?;
    let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("perf_tests"),
        required_features: if timestamps {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        },
        required_limits: wgpu::Limits {
            max_bind_groups: 4,
            ..wgpu::Limits::default()
        },
        ..Default::default()
    }))
    .ok()?;
    Some(Gpu {
        device,
        queue,
        name: format!(
            "{} ({:?})",
            adapter.get_info().name,
            adapter.get_info().backend
        ),
        timestamps,
        _permit: permit,
    })
}

/// Deterministic pseudo-random bytes: premultiplied (colour at most alpha
/// byte-wise is not required for timing; every byte value occurs).
fn noise(len: usize, seed: u32) -> Vec<u8> {
    let mut h = seed;
    (0..len)
        .map(|_| {
            h ^= h << 13;
            h ^= h >> 17;
            h ^= h << 5;
            (h >> 24) as u8
        })
        .collect()
}

/// The bench's resources at `width × height`.
struct Scene {
    width: u32,
    height: u32,
    group0: wgpu::BindGroupLayout,
    group1: wgpu::BindGroupLayout,
    group2: wgpu::BindGroupLayout,
    group3: wgpu::BindGroupLayout,
    bind0: [wgpu::BindGroup; 4],
    bind1: wgpu::BindGroup,
    bind2: wgpu::BindGroup,
    bind3: wgpu::BindGroup,
    target: wgpu::TextureView,
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Scene {
    fn new(gpu: &Gpu, width: u32, height: u32) -> Self {
        let device = &gpu.device;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = |format, usage, view_formats: &[wgpu::TextureFormat]| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("perf_tests"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats,
            })
        };
        let bytes = (width * height * 4) as usize;
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        };
        let source = texture(
            crate::CACHE_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            &[wgpu::TextureFormat::Rgba8Unorm],
        );
        gpu.queue
            .write_texture(source.as_image_copy(), &noise(bytes, 7), layout, size);
        let under = texture(
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            &[],
        );
        gpu.queue
            .write_texture(under.as_image_copy(), &noise(bytes, 11), layout, size);
        let target = texture(
            crate::CACHE_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            &[],
        );
        let srgb = source.create_view(&wgpu::TextureViewDescriptor::default());
        let unorm = source.create_view(&wgpu::TextureViewDescriptor {
            format: Some(wgpu::TextureFormat::Rgba8Unorm),
            ..wgpu::TextureViewDescriptor::default()
        });
        let under = under.create_view(&wgpu::TextureViewDescriptor::default());
        let group0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("perf_tests 0"),
            entries: &[texture_entry(0), uniform_entry(2)],
        });
        let group1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("perf_tests 1"),
            entries: &[uniform_entry(2)],
        });
        let group2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("perf_tests 2"),
            entries: &[uniform_entry(1), texture_entry(2)],
        });
        let group3 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("perf_tests 3"),
            entries: &[texture_entry(0)],
        });
        // `Params` all zero but the kernel (0 Catmull-Rom, 1 bilinear) and
        // the bytes flag `read_at.w` (word 127): a texture that is its whole
        // layer, no read object, clamped to the grid. Index `mode + 2 ·
        // bytes`.
        let params = |mode: f32, bytes: f32| {
            let mut words = [0.0_f32; 128];
            words[1] = mode;
            words[127] = bytes;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("perf_tests params"),
                contents: bytemuck::cast_slice(&words),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let bind0 = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(mode, bytes)| {
            let params = params(mode, bytes);
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("perf_tests 0"),
                layout: &group0,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&srgb),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ],
            })
        });
        // A fractional unit-scale translation: both axes off integer phase,
        // so every kernel tap is read (a layer sliding under the pointer).
        let bench = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("perf_tests bench"),
            contents: bytemuck::cast_slice(&[0.37_f32, 0.61, 1.0, 1.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("perf_tests 1"),
            layout: &group1,
            entries: &[wgpu::BindGroupEntry {
                binding: 2,
                resource: bench.as_entire_binding(),
            }],
        });
        let tables = crate::blend::Tables::buffer(device);
        let bind2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("perf_tests 2"),
            layout: &group2,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tables.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&under),
                },
            ],
        });
        // The source's bytes (here a view without the transfer; production
        // reads a copy of the same bytes).
        let bind3 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("perf_tests 3"),
            layout: &group3,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&unorm),
            }],
        });
        Self {
            width,
            height,
            group0,
            group1,
            group2,
            group3,
            bind0,
            bind1,
            bind2,
            bind3,
            target: target.create_view(&wgpu::TextureViewDescriptor::default()),
        }
    }

    fn pipeline(&self, gpu: &Gpu, variant: Variant, entry: &str) -> wgpu::RenderPipeline {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(variant.name),
            source: wgpu::ShaderSource::Wgsl(variant.source().into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("perf_tests"),
            bind_group_layouts: &[&self.group0, &self.group1, &self.group2, &self.group3],
            push_constant_ranges: &[],
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(variant.name),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: crate::CACHE_FORMAT,
                    blend: None,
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

    /// `passes` full-target passes of `pipeline` (kernel `mode`), each timed:
    /// the GPU nanoseconds of each (empty without timestamps), and the wall
    /// clock of the whole submission, waited for.
    fn time(
        &self,
        gpu: &Gpu,
        pipeline: &wgpu::RenderPipeline,
        mode: usize,
        passes: usize,
        timestamps: bool,
    ) -> (Vec<f64>, std::time::Duration) {
        let device = &gpu.device;
        let timer = crate::timing::Timer::of(device, &gpu.queue).filter(|_| timestamps);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let before = crate::timing::take();
        assert_eq!(before.1, 0, "nothing pending before a measurement");
        for _ in 0..passes {
            let pass_timer = crate::timing::begin(timer.as_ref(), "bench");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("perf_tests"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: crate::timing::writes(pass_timer.as_ref()),
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bind0[mode], &[]);
            pass.set_bind_group(1, &self.bind1, &[]);
            pass.set_bind_group(2, &self.bind2, &[]);
            pass.set_bind_group(3, &self.bind3, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            crate::timing::finish(pass_timer, &mut encoder);
        }
        let start = std::time::Instant::now();
        let _ = gpu.queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let wall = start.elapsed();
        let mut ns = Vec::new();
        loop {
            let (taken, pending, failed) = crate::timing::take();
            assert_eq!(failed, 0, "a timestamp readback failed");
            ns.extend(taken.iter().map(|t| t.nanoseconds));
            if pending == 0 {
                break;
            }
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        (ns, wall)
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    if values.is_empty() {
        return f64::NAN;
    }
    values[values.len() / 2]
}

/// One line per (variant, kernel, entry): the median GPU time of a pass
/// over `rounds` rounds of `passes` timed passes, its spread (min..max of
/// the rounds' medians), and the wall clock per pass of the submission.
fn report(gpu: &Gpu, scene: &Scene, cases: &[(Variant, &str, usize)], rounds: usize) {
    const PASSES: usize = 12;
    let pixels = f64::from(scene.width) * f64::from(scene.height);
    println!(
        "perf_tests on {} at {}x{}, {rounds} rounds x {PASSES} passes; timestamps {}",
        gpu.name, scene.width, scene.height, gpu.timestamps
    );
    for &(variant, entry, mode) in cases {
        let pipeline = scene.pipeline(gpu, variant, entry);
        // Warm-up: pipeline creation, first-use costs.
        let _ = scene.time(gpu, &pipeline, mode, 2, gpu.timestamps);
        let mut medians = Vec::new();
        let mut walls = Vec::new();
        for _ in 0..rounds {
            let (mut ns, wall) = scene.time(gpu, &pipeline, mode, PASSES, gpu.timestamps);
            medians.push(median(&mut ns) / 1e6);
            walls.push(wall.as_secs_f64() * 1e3 / PASSES as f64);
        }
        let mut sorted = medians.clone();
        let m = median(&mut sorted);
        let lo = sorted.first().copied().unwrap_or(f64::NAN);
        let hi = sorted.last().copied().unwrap_or(f64::NAN);
        let wall = median(&mut walls);
        println!(
            "  {:<12} {:<10} {:<9} gpu {m:>9.3} ms  [{lo:.3}..{hi:.3}]  {:>7.2} ns/px  wall {wall:>9.3} ms/pass",
            variant.name,
            entry,
            ["catmull", "bilinear", "catmull+bytes", "bilinear+bytes"][mode],
            m * 1e6 / pixels,
        );
    }
}

const NO_DECODE: Variant = Variant {
    name: "no-decode",
    texel_in: Some(TEXEL_IN_RAW),
    encode: None,
    store: None,
};
const UNORM_VIEW: Variant = Variant {
    name: "unorm-view",
    texel_in: Some(TEXEL_IN_UNORM),
    encode: None,
    store: None,
};
const ESTIMATE: Variant = Variant {
    name: "estimate",
    texel_in: None,
    encode: Some(ENCODE_ESTIMATE),
    store: None,
};
const SQRT: Variant = Variant {
    name: "sqrt",
    texel_in: None,
    encode: Some(ENCODE_SQRT),
    store: None,
};
const NO_CAP: Variant = Variant {
    name: "no-cap",
    texel_in: None,
    encode: None,
    store: Some(STORE_NO_CAP),
};

/// The exhaustive comparison of two encodes over `v` in
/// `[first, first + 2^25)`: `blend_encode_search` (the production binary
/// search, renamed) against `blend_encode` (the candidate).
const ENCODE_CHECK: &str = r"
@group(0) @binding(0) var<storage, read_write> result: array<atomic<u32>, 4>;
@group(0) @binding(1) var<uniform> blend_tables: BlendTables;
@group(0) @binding(2) var<uniform> first: vec4<u32>;

@compute @workgroup_size(256)
fn cs_main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let v = first.x + id.x + id.y * 131072u;
    if (blend_encode_search(v) != blend_encode(v)) {
        atomicAdd(&result[0], 1u);
        atomicMin(&result[1], v);
    }
    if (local == 0u) {
        atomicAdd(&result[2], 256u);
    }
}
";

/// Runs `ENCODE_CHECK` with the candidate `encode` over every `u32` (or the
/// first `chunks` chunks of 2^25): (mismatches, first mismatching value,
/// values checked).
fn check_encode(gpu: &Gpu, encode: &str, chunks: u32) -> (u64, u32, u64) {
    let device = &gpu.device;
    let blend = crate::blend::SHADER.replacen("fn blend_encode(", "fn blend_encode_search(", 1);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("perf_tests encode check"),
        source: wgpu::ShaderSource::Wgsl(format!("{blend}\n{encode}\n{ENCODE_CHECK}").into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("perf_tests encode check"),
        layout: None,
        module: &shader,
        entry_point: Some("cs_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let tables = crate::blend::Tables::buffer(device);
    let mut mismatches = 0_u64;
    let mut first_bad = u32::MAX;
    let mut checked = 0_u64;
    for chunk in 0..chunks {
        let result = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("perf_tests encode result"),
            contents: bytemuck::cast_slice(&[0_u32, u32::MAX, 0, 0]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let start = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("perf_tests encode first"),
            contents: bytemuck::cast_slice(&[chunk << 25, 0, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("perf_tests encode readback"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("perf_tests encode check"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: result.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tables.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: start.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            // 512 × 256 workgroups of 256: 2^25 values, `id.y · 131072`.
            pass.dispatch_workgroups(512, 256, 1);
        }
        encoder.copy_buffer_to_buffer(&result, 0, &readback, 0, 16);
        let _ = gpu.queue.submit(Some(encoder.finish()));
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let words: [u32; 4] =
            bytemuck::pod_read_unaligned(&readback.slice(..).get_mapped_range()[..16]);
        mismatches += u64::from(words[0]);
        first_bad = first_bad.min(words[1]);
        checked += u64::from(words[2]);
    }
    (mismatches, first_bad, checked)
}

/// D76: the candidate encode (estimate, then corrected to the bucket)
/// returns `blend_encode`'s byte for EVERY `u32` on this adapter (2^32
/// values, `PERF_ENCODE_CHUNKS` chunks of 2^25 to check fewer).
#[test]
#[ignore = "needs a GPU adapter"]
fn the_estimated_encode_is_the_search_for_every_value() {
    let Some(gpu) = gpu() else {
        panic!("no adapter");
    };
    let chunks = std::env::var("PERF_ENCODE_CHUNKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    for (name, encode) in [("estimate", ENCODE_ESTIMATE), ("sqrt", ENCODE_SQRT)] {
        let start = std::time::Instant::now();
        let (mismatches, first, checked) = check_encode(&gpu, encode, chunks);
        println!(
            "{} {name}: {checked} values checked in {:?}, {mismatches} differ (first {first})",
            gpu.name,
            start.elapsed()
        );
        assert_eq!(checked, u64::from(chunks) << 25, "every value was checked");
        assert_eq!(mismatches, 0, "{name}: first differing value {first}");
    }
}

/// The correction's precondition: the midpoints strictly increase (and
/// the last entry lies past every value), so moving to the bucket that
/// holds `v` finds one byte whatever the estimate.
#[test]
fn the_midpoints_increase() {
    // As uploaded: `linear` then `midpoint` (then D85's `cap`), 256 words
    // each.
    let tables = crate::blend::Tables::new();
    let words: &[u32] = bytemuck::cast_slice(bytemuck::bytes_of(&tables));
    let midpoint = &words[256..512];
    assert!(midpoint.windows(2).all(|w| w[0] < w[1]), "{midpoint:?}");
    assert_eq!(midpoint[255], u32::MAX);
}

/// Every variant compiles and validates (naga), so a broken substitution
/// is caught without a GPU.
#[test]
fn every_variant_validates() {
    for variant in [PRODUCTION, NO_DECODE, UNORM_VIEW, ESTIMATE, SQRT, NO_CAP] {
        let source = variant.source();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{}: {}", variant.name, error.emit_to_string(&source)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        let _ = validator
            .validate(&module)
            .unwrap_or_else(|error| panic!("{}: {error:?}", variant.name));
    }
}

/// D76: the read, the decode and the blend timed apart, plus the
/// candidates, at 1024×768 (the workloads' size).
#[test]
#[ignore = "a measurement; needs a GPU adapter"]
fn measure_read_decode_blend() {
    let Some(gpu) = gpu() else {
        panic!("no adapter");
    };
    let rounds = std::env::var("PERF_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let scene = Scene::new(&gpu, 1024, 768);
    let cases = [
        (PRODUCTION, "fs_empty", 0),
        (PRODUCTION, "fs_hash", 0),
        (PRODUCTION, "fs_decode", 0),
        (ESTIMATE, "fs_decode", 0),
        (PRODUCTION, "fs_loads", 0),
        (PRODUCTION, "fs_blend", 0),
        (ESTIMATE, "fs_blend", 0),
        (NO_DECODE, "fs_read", 0),
        (PRODUCTION, "fs_read", 0),
        (UNORM_VIEW, "fs_read", 0),
        (ESTIMATE, "fs_read", 0),
        (PRODUCTION, "fs_full", 0),
        (UNORM_VIEW, "fs_full", 0),
        (ESTIMATE, "fs_full", 0),
        (NO_DECODE, "fs_read", 1),
        (PRODUCTION, "fs_read", 1),
        (ESTIMATE, "fs_read", 1),
        (PRODUCTION, "fs_full", 1),
        (ESTIMATE, "fs_full", 1),
        (PRODUCTION, "fs_read", 2),
        (PRODUCTION, "fs_full", 2),
        (PRODUCTION, "fs_read", 3),
        (PRODUCTION, "fs_full", 3),
        (SQRT, "fs_decode", 0),
        (SQRT, "fs_blend", 0),
        (SQRT, "fs_read", 0),
        (SQRT, "fs_full", 0),
        (SQRT, "fs_read", 1),
        (SQRT, "fs_full", 1),
    ];
    let only = std::env::var("PERF_VARIANT").ok();
    let cases: Vec<_> = cases
        .into_iter()
        .filter(|(variant, _, _)| {
            only.as_deref()
                .is_none_or(|only| only.split(',').any(|name| name == variant.name))
        })
        .collect();
    report(&gpu, &scene, &cases, rounds);
}

/// D85: the per-store cost of BLEND's validity cap (one table read and a
/// `min` per colour channel): the exact blend alone and the whole composite
/// (Catmull-Rom over stored bytes, the production read), with and without
/// the cap, at 1024×768. `PERF_ROUNDS` rounds (default 7).
#[test]
#[ignore = "a measurement; needs a GPU adapter"]
fn measure_d85_store_cap() {
    let Some(gpu) = gpu() else {
        panic!("no adapter");
    };
    let rounds = std::env::var("PERF_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let scene = Scene::new(&gpu, 1024, 768);
    // Interleaved, twice, so a drift in the machine's load shows as a
    // difference between the two copies of one case.
    let cases = [
        (PRODUCTION, "fs_empty", 0),
        (PRODUCTION, "fs_blend", 0),
        (NO_CAP, "fs_blend", 0),
        (PRODUCTION, "fs_full", 2),
        (NO_CAP, "fs_full", 2),
        (PRODUCTION, "fs_blend", 0),
        (NO_CAP, "fs_blend", 0),
        (PRODUCTION, "fs_full", 2),
        (NO_CAP, "fs_full", 2),
    ];
    report(&gpu, &scene, &cases, rounds);
}

/// D76's per-composite copy of a source's stored bytes (`source_bytes`):
/// `copy_texture_to_texture` of a `w × h` `CACHE_FORMAT` texture into an
/// `Rgba8Unorm` one, by the wall clock of a waited submission of 32 copies
/// minus that of an empty submission, at a few sizes. What an `Rgba8Unorm`
/// view of the cache texture itself (bound directly) would save.
#[test]
#[ignore = "a measurement; needs a GPU adapter"]
fn measure_source_byte_copy() {
    const COPIES: u32 = 32;
    let Some(gpu) = gpu() else {
        panic!("no adapter");
    };
    let device = &gpu.device;
    let wall = |encoder: wgpu::CommandEncoder| {
        let start = std::time::Instant::now();
        let _ = gpu.queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        start.elapsed().as_secs_f64() * 1e3
    };
    println!("measure_source_byte_copy on {}", gpu.name);
    for (width, height) in [(256, 128), (640, 200), (1024, 768), (1280, 900)] {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = |format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("perf_tests copy"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let source = texture(
            crate::CACHE_FORMAT,
            wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        );
        gpu.queue.write_texture(
            source.as_image_copy(),
            &noise((width * height * 4) as usize, 7),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            size,
        );
        let scratch = texture(
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let mut copies = Vec::new();
        let mut empties = Vec::new();
        for round in 0..9 {
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            for _ in 0..COPIES {
                encoder.copy_texture_to_texture(
                    source.as_image_copy(),
                    scratch.as_image_copy(),
                    size,
                );
            }
            let copy = wall(encoder);
            let empty =
                wall(device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default()));
            if round > 0 {
                copies.push(copy);
                empties.push(empty);
            }
        }
        let (copy, empty) = (median(&mut copies), median(&mut empties));
        println!(
            "  {width}x{height}: {:.4} ms per copy ({COPIES} copies {copy:.3} ms, empty submission {empty:.3} ms)",
            (copy - empty) / f64::from(COPIES)
        );
    }
}
