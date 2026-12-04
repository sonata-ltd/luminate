//! Test-only GPU certificate measurement. This is not a production renderer
//! fallback: production wiring requires mip/clip/class/stream ownership too.

use crate::coverage::q32;
use crate::snapshot_stencil::{Input, Stencil, Work, level_zero};
use iced_wgpu::wgpu::{self, util::DeviceExt};
use num_traits::Zero;
use std::time::{Duration, Instant};

const SHADER: &str = concat!(
    include_str!("shader/divide.wgsl"),
    "\n",
    include_str!("shader/area_float.wgsl"),
    "\n",
    include_str!("shader/snapshot_stencil_probe.wgsl")
);
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    rows: [[f32; 4]; 3],
    size: [u32; 2],
    logical: [u32; 2],
    origin: [i32; 2],
    source: [i32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ResultPixel {
    bytes: [u32; 4],
    lo: [f32; 4],
    hi: [f32; 4],
    work: [u32; 4],
    widths: [f32; 8],
}
struct Probe {
    layout: wgpu::BindGroupLayout,
    certificate: Option<wgpu::ComputePipeline>,
    replay: Option<wgpu::ComputePipeline>,
    arithmetic: Option<wgpu::ComputePipeline>,
}
impl Probe {
    fn new(device: &wgpu::Device) -> Self {
        Self::with_mode(device, false)
    }
    fn with_mode(device: &wgpu::Device, arithmetic_only: bool) -> Self {
        let entries = (0..6)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding != 2 && binding != 5,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("AREA certificate prototype"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("AREA certificate prototype"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        Self {
            layout,
            certificate: (!arithmetic_only).then(|| pipeline("probe")),
            replay: (!arithmetic_only).then(|| pipeline("replay")),
            arithmetic: arithmetic_only.then(|| pipeline("arithmetic_certificates")),
        }
    }
    fn group(&self, device: &wgpu::Device, buffers: [&wgpu::Buffer; 6]) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &buffers
                .into_iter()
                .enumerate()
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        })
    }
}
fn buffer(device: &wgpu::Device, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("AREA certificate probe payload"),
        contents: bytes,
        usage,
    })
}
fn empty(device: &wgpu::Device, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: false,
    })
}
fn read(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = buffer.slice(..).get_mapped_range().to_vec();
    buffer.unmap();
    bytes
}
fn prove_nonsingular(h: [f32; 9]) {
    let h = h.map(|v| q32(v).expect("finite canonical coefficient"));
    let determinant = &h[0] * (&h[4] * &h[8] - &h[5] * &h[7])
        - &h[1] * (&h[3] * &h[8] - &h[5] * &h[6])
        + &h[2] * (&h[3] * &h[7] - &h[4] * &h[6]);
    assert!(!determinant.is_zero());
}
fn canonical_bytes(stencil: &Stencil, native: &[[u32; 4]], width: u32) -> [u32; 4] {
    match stencil {
        Stencil::NoFront | Stencil::Unbounded => [0; 4],
        Stencil::Finite { terms, visible } => {
            let mut sum = [0_f32; 4];
            for term in terms {
                let bytes = native[term.y as usize * width as usize + term.x as usize];
                for c in 0..4 {
                    sum[c] += term.weight * bytes[c] as f32;
                }
            }
            sum.map(|v| ((v * visible).clamp(0., 255.) + 0.5).floor() as u32)
        }
    }
}
struct Measurement {
    pixels: usize,
    certified: usize,
    constant: usize,
    ambiguous: usize,
    work: Work,
    geometry_bytes: usize,
    /// First failed stage: bounds, constant, total, clip, cell area, weight,
    /// accumulation, or final byte (indices 1..=8). Zero means no ambiguity.
    ambiguity_stages: [usize; 9],
    final_byte_width_max: f32,
    stage_width_max: [f32; 8],
    first_submit_readback: Duration,
    cpu_refinement: Duration,
    complete_with_verification_readback: Duration,
}

impl std::fmt::Debug for Measurement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Measurement")
            .field("pixels", &self.pixels)
            .field("certified", &self.certified)
            .field("constant", &self.constant)
            .field("ambiguous", &self.ambiguous)
            .field("work", &self.work)
            .field("geometry_bytes", &self.geometry_bytes)
            .field("ambiguity_stages", &self.ambiguity_stages)
            .field("final_byte_width_max", &self.final_byte_width_max)
            .field("stage_width_max", &self.stage_width_max)
            .field("first_submit_readback", &self.first_submit_readback)
            .field("cpu_refinement", &self.cpu_refinement)
            .field(
                "complete_with_verification_readback",
                &self.complete_with_verification_readback,
            )
            .finish()
    }
}
#[allow(
    clippy::too_many_lines,
    reason = "the measurement times submission, refinement, replay and independent validation in order"
)]
fn run(
    probe: &Probe,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    input: Input,
    size: [u32; 2],
    native: &[[u32; 4]],
) -> Measurement {
    let start = Instant::now();
    prove_nonsingular(input.h);
    assert_eq!(
        native.len(),
        input.logical[0] as usize * input.logical[1] as usize
    );
    // The first prototype's exact input domain: native opaque bytes and fully
    // front level-zero maps. No premise is silently applied to general data.
    assert!(
        native
            .iter()
            .all(|p| p[3] == 255 && p.iter().all(|v| *v <= 255))
    );
    assert_eq!(input.near, 0.0);
    assert!(
        input
            .pixel
            .into_iter()
            .chain(input.source)
            .all(|v| v.unsigned_abs() < (1 << 22))
    );
    let mut params = Params {
        rows: std::array::from_fn(|row| {
            [
                input.h[row * 3],
                input.h[row * 3 + 1],
                input.h[row * 3 + 2],
                0.,
            ]
        }),
        size,
        logical: input.logical,
        origin: input.pixel.map(|v| v as i32),
        source: input.source.map(|v| v as i32),
    };
    params.rows[0][3] = 1.; // exact host determinant proof, once per map
    params.rows[2][3] = 4.; // runtime endpoint-loop bound, never a support cap
    assert_eq!(
        params.rows[2][3].to_bits(),
        4.0_f32.to_bits(),
        "all four endpoints/corners/channels are required"
    );
    let uniform = buffer(
        device,
        bytemuck::bytes_of(&params),
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    let source = buffer(
        device,
        bytemuck::cast_slice(native),
        wgpu::BufferUsages::STORAGE,
    );
    let pixels = size[0] as usize * size[1] as usize;
    let output = empty(
        device,
        (pixels * std::mem::size_of::<ResultPixel>()) as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let compact = empty(
        device,
        ((pixels + 1) * 4) as u64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let compact_read = empty(
        device,
        ((pixels + 1) * 4) as u64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let dummy = buffer(device, &[0; 16], wgpu::BufferUsages::STORAGE);
    let group = probe.group(
        device,
        [&uniform, &source, &output, &dummy, &dummy, &compact],
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(probe.certificate.as_ref().unwrap());
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
    encoder.copy_buffer_to_buffer(&compact, 0, &compact_read, 0, ((pixels + 1) * 4) as u64);
    queue.submit([encoder.finish()]);
    let compact_bytes = read(device, &compact_read);
    let indices: &[u32] = bytemuck::cast_slice(&compact_bytes);
    let first_submit_readback = start.elapsed();
    let count = indices[0] as usize;
    assert!(count <= pixels);
    let refine = Instant::now();
    let mut work = Work::default();
    let mut headers = Vec::<[u32; 4]>::new();
    let mut terms = Vec::<[u32; 4]>::new();
    for &index in &indices[1..=count] {
        let at = Input {
            pixel: [
                input.pixel[0] + i64::from(index % size[0]),
                input.pixel[1] + i64::from(index / size[0]),
            ],
            ..input
        };
        let stencil = level_zero(&at, &mut work).expect("exact refinement");
        let start = terms.len() as u32;
        if let Stencil::Finite {
            terms: weights,
            visible,
        } = stencil
        {
            assert_eq!(visible, 1.);
            for term in weights {
                assert!(term.weight.is_finite() && (0.0..=1.0).contains(&term.weight));
                terms.push([
                    (term.y as u32) * input.logical[0] + term.x as u32,
                    term.weight.to_bits(),
                    0,
                    0,
                ]);
            }
        }
        headers.push([index, start, terms.len() as u32 - start, 0]);
    }
    let cpu_refinement = refine.elapsed();
    let geometry_bytes = (headers.len() + terms.len()) * 16;
    let final_read = empty(
        device,
        (pixels * std::mem::size_of::<ResultPixel>()) as u64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    if count > 0 {
        params.rows[1][3] = count as f32;
        queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
        if terms.is_empty() {
            terms.push([0; 4]);
        }
        let headers = buffer(
            device,
            bytemuck::cast_slice(&headers),
            wgpu::BufferUsages::STORAGE,
        );
        let terms = buffer(
            device,
            bytemuck::cast_slice(&terms),
            wgpu::BufferUsages::STORAGE,
        );
        let group = probe.group(
            device,
            [&uniform, &source, &output, &headers, &terms, &compact],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(probe.replay.as_ref().unwrap());
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(
        &output,
        0,
        &final_read,
        0,
        (pixels * std::mem::size_of::<ResultPixel>()) as u64,
    );
    queue.submit([encoder.finish()]);
    let final_bytes = read(device, &final_read);
    let result: &[ResultPixel] = bytemuck::cast_slice(&final_bytes);
    let complete_with_verification_readback = start.elapsed();
    let constant = result.iter().filter(|p| p.work[3] == 1).count();
    let mut ambiguity_stages = [0; 9];
    let mut final_byte_width_max = 0.0_f32;
    let mut stage_width_max = [0.0_f32; 8];
    for pixel in result {
        for (maximum, width) in stage_width_max.iter_mut().zip(pixel.widths) {
            *maximum = maximum.max(width);
        }
        ambiguity_stages[pixel.work[2] as usize] += 1;
        if pixel.work[2] == 8 {
            for channel in 0..4 {
                final_byte_width_max =
                    final_byte_width_max.max(pixel.hi[channel] - pixel.lo[channel]);
            }
        }
    }
    // Independent native fixture verification is outside all measured timings.
    for (index, actual) in result.iter().enumerate() {
        let at = Input {
            pixel: [
                input.pixel[0] + i64::try_from(index % size[0] as usize).unwrap(),
                input.pixel[1] + i64::try_from(index / size[0] as usize).unwrap(),
            ],
            ..input
        };
        let stencil = level_zero(&at, &mut Work::default()).unwrap();
        let expected = canonical_bytes(&stencil, native, input.logical[0]);
        assert_eq!(
            actual.bytes, expected,
            "pixel{index}, certificate={actual:?}"
        );
        assert_eq!(actual.work[0], 1);
    }
    Measurement {
        pixels,
        certified: pixels - count,
        constant,
        ambiguous: count,
        work,
        geometry_bytes,
        ambiguity_stages,
        final_byte_width_max,
        stage_width_max,
        first_submit_readback,
        cpu_refinement,
        complete_with_verification_readback,
    }
}
#[test]
#[ignore = "needs a GPU adapter; independently checks exact arithmetic certificates"]
#[allow(
    clippy::too_many_lines,
    reason = "the same packed operands feed the GPU certificate and both independent numerical references"
)]
fn gpu_exact_operation_flags_are_true_in_rational_arithmetic() {
    use iced_core::{Font, Pixels, renderer::Headless};
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .unwrap();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let cold = Instant::now();
    let probe = Probe::with_mode(&gpu.device, true);
    eprintln!("AREA arithmetic-only pipeline cold {:?}", cold.elapsed());
    let mut operands = vec![
        [4_f32.to_bits(), 8_f32.to_bits(), 0, 0],
        [0.1_f32.to_bits(), 0.2_f32.to_bits(), 0, 0],
        [f32::MIN_POSITIVE.to_bits(), 1_f32.to_bits(), 0, 0],
        [1, 1_f32.to_bits(), 0, 0],
        [f32::MAX.to_bits(), 2_f32.to_bits(), 0, 0],
        [(-0_f32).to_bits(), 0, 0, 0],
        [1_f32.to_bits(), (2.0_f32.powi(-24)).to_bits(), 0, 0],
        [
            1_f32.next_up().to_bits(),
            (2.0_f32.powi(-24)).to_bits(),
            0,
            0,
        ],
        [1, 0.5_f32.to_bits(), 0, 0],
        [3, 0.5_f32.to_bits(), 0, 0],
        [0x007f_ffff, 1, 0, 0],
        [0x807f_ffff, 0x8000_0001, 0, 0],
        [f32::MAX.to_bits(), (2.0_f32.powi(103)).to_bits(), 0, 0],
    ];
    let mut rng = 0xa7b9_31d2_u32;
    for index in 0..4096 {
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng & 0x807f_ffff) | ((1 + (rng >> 23) % 254) << 23)
        };
        let a = next();
        let mut b = next();
        if index % 4 == 0 {
            b &= 0xff80_0000; // exact power-of-two products, across exponents
        } else if index % 4 == 1 {
            b = a ^ 0x8000_0000; // exact cancellation, including tiny operands
        }
        operands.push([a, b, 0, 0]);
    }
    let params = Params {
        rows: [[0.; 4]; 3],
        size: [operands.len() as u32, 1],
        logical: [0; 2],
        origin: [0; 2],
        source: [0; 2],
    };
    let uniform = buffer(
        &gpu.device,
        bytemuck::bytes_of(&params),
        wgpu::BufferUsages::UNIFORM,
    );
    let native = buffer(
        &gpu.device,
        bytemuck::cast_slice(&operands),
        wgpu::BufferUsages::STORAGE,
    );
    let bytes = (operands.len() * std::mem::size_of::<ResultPixel>()) as u64;
    let output = empty(
        &gpu.device,
        bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let result = empty(
        &gpu.device,
        bytes,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let dummy = buffer(&gpu.device, &[0; 16], wgpu::BufferUsages::STORAGE);
    let atomic_dummy = empty(&gpu.device, 16, wgpu::BufferUsages::STORAGE);
    let group = probe.group(
        &gpu.device,
        [&uniform, &native, &output, &dummy, &dummy, &atomic_dummy],
    );
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(probe.arithmetic.as_ref().unwrap());
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((operands.len() as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &result, 0, bytes);
    gpu.queue.submit([encoder.finish()]);
    let data = read(&gpu.device, &result);
    let results: &[ResultPixel] = bytemuck::cast_slice(&data);
    assert_eq!(&results[0].work[..3], &[1, 1, 1]);
    assert_eq!(
        results[8].bytes[1], 0,
        "half minimum subnormal ties to even zero"
    );
    assert_eq!(
        results[9].bytes[1], 2,
        "three half-subnormals tie to even second subnormal"
    );
    assert_eq!(
        results[10].bytes[0], 0x0080_0000,
        "subnormal/normal boundary"
    );
    let mut accepted = [0_usize; 3];
    for (index, (input, result)) in operands.iter().zip(results).enumerate() {
        let af = f32::from_bits(input[0]);
        let bf = f32::from_bits(input[1]);
        assert_eq!(
            result.bytes[0],
            (af + bf).to_bits(),
            "integer RNE sum {index}: {input:?}"
        );
        assert_eq!(
            result.bytes[1],
            (af * bf).to_bits(),
            "integer RNE product {index}: {input:?}"
        );
        assert_eq!(
            result.bytes[2],
            (af.clamp(0., 255.) + 0.5).floor() as u32,
            "integer native store {index}"
        );
        let a = q32(f32::from_bits(input[0])).unwrap();
        let b = q32(f32::from_bits(input[1])).unwrap();
        for (operation, count) in accepted.iter_mut().enumerate() {
            if result.work[operation] == 0 {
                continue;
            }
            *count += 1;
            let exact = match operation {
                0 => &a + &b,
                1 => &a * &b,
                _ => {
                    assert!(!b.is_zero());
                    &a / &b
                }
            };
            assert_eq!(
                q32(result.lo[operation]).as_ref(),
                Some(&exact),
                "GPU exact flag {index}/{operation}: {input:?} {result:?}"
            );
        }
    }
    eprintln!(
        "GPU exact-operation certificates accepted={accepted:?} tested={}",
        operands.len()
    );
}

#[test]
#[ignore = "needs a GPU adapter; report-first certificate calibration"]
fn changing_projective_certificate_rates_and_replay_match_canonical_weights() {
    use iced_core::{Font, Pixels, renderer::Headless};
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .unwrap();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let cold = Instant::now();
    let probe = Probe::new(&gpu.device);
    eprintln!("AREA certificate pipeline cold {:?}", cold.elapsed());
    let logical = [160, 160];
    let mut seed = 0x8391_a205_u32;
    let noise = (0..logical[0] * logical[1])
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let value = seed % 255;
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let constant = vec![[0, 0, 0, 255]; noise.len()];
    for (name, native) in [
        ("noise", noise.as_slice()),
        ("constant", constant.as_slice()),
    ] {
        for slope in [1. / 4096., 1. / 1024., 1. / 256., 1. / 64.] {
            let input = Input {
                h: [4., 1., 0.25, 0., 4., 0.5, slope, 0., 1.],
                pixel: [0, 0],
                source: [0, 0],
                near: 0.,
                logical,
            };
            let result = run(&probe, &gpu.device, &gpu.queue, input, [32, 24], native);
            eprintln!("AREA GPU certificate {name} slope{slope} {result:?}");
        }
    }
    let input = Input {
        h: [4., 0., -1.5, 4., 16384., -3.5, 2., 0., -1.75],
        pixel: [3907, 0],
        source: [0, 0],
        near: 0.,
        logical: [124, 44],
    };
    let native = vec![[0, 0, 0, 255]; 124 * 44];
    let result = run(&probe, &gpu.device, &gpu.queue, input, [8, 8], &native);
    eprintln!("AREA GPU certificate original-thin {result:?}");
}
