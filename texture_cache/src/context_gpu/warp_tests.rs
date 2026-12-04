//! The Reader uses the approved outer warp's exact destination-space mask.
use super::*;
use iced_core::{Point, Size};
use wgpu::util::DeviceExt as _;

#[test]
#[ignore = "needs a GPU adapter"]
fn full_reader_mask_is_bit_identical_to_the_outer_warp() {
    reader_mask_proof(false);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn reader_subdomains_keep_consumed_empty_and_outside_regions_empty() {
    reader_mask_proof(true);
}

#[allow(
    clippy::too_many_lines,
    reason = "the shader probe uploads paired masks for the full authored case matrix"
)]
fn reader_mask_proof(subdomains: bool) {
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Case {
        warp: crate::warp::SampleUniform,
        reader: crate::warp::ReaderUniform,
        uv: [f32; 4],
    }
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as iced_core::renderer::Headless>::new(
            iced_core::Font::DEFAULT,
            iced_core::Pixels(16.0),
            Some("wgpu"),
        ),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let (device, queue) = (&gpu.device, &gpu.queue);
    let mut cases = Vec::new();
    let bounds = Rectangle::new(Point::new(1.25, -2.5), Size::new(32.0, 24.0));
    for anchor in [
        crate::Corner::TopLeft,
        crate::Corner::TopRight,
        crate::Corner::BottomLeft,
        crate::Corner::BottomRight,
    ] {
        for progress in [0.999, 0.8, 0.63, 0.42, 0.2, 0.01] {
            for radii in [[0.; 4], [2.5; 4], [5., 11., 2., 7.], [100.; 4]] {
                if subdomains && radii != [0.; 4] {
                    continue;
                }
                let corners = iced_core::border::Radius {
                    top_left: radii[0],
                    top_right: radii[1],
                    bottom_right: radii[2],
                    bottom_left: radii[3],
                };
                let warp = crate::warp::SampleWarp {
                    warp: crate::Warp::from(crate::Genie::new(
                        progress,
                        crate::GenieShape {
                            anchor,
                            ..Default::default()
                        },
                    )),
                    content: bounds,
                    corners,
                    reader: Some(crate::warp::SampleReader { bounds, corners }),
                };
                let frame = crate::composite::Frame::new(bounds, bounds, corners, 1.0);
                let uniform = frame.warp_uniform(warp.warp);
                let domains = if subdomains {
                    vec![
                        (
                            Rectangle::new(
                                Point::new(bounds.x + 8., bounds.y + 6.),
                                Size::new(16., 12.),
                            ),
                            1.,
                        ),
                        (Rectangle::new(bounds.position(), Size::new(32., 0.25)), 1.),
                        (
                            Rectangle::new(
                                Point::new(bounds.x + 1. / 4096., bounds.y),
                                Size::new(32. - 1. / 4096., 24.),
                            ),
                            1.,
                        ),
                        (
                            Rectangle::new(
                                Point::new(bounds.x + 40., bounds.y),
                                Size::new(8., 24.),
                            ),
                            2.,
                        ),
                        (Rectangle::new(bounds.position(), Size::new(0., 24.)), 2.),
                        (Rectangle::new(bounds.position(), Size::new(32., 0.)), 2.),
                    ]
                } else {
                    vec![(bounds, 0.)]
                };
                for (domain, oracle) in domains {
                    let mut role = warp;
                    role.reader = Some(crate::warp::SampleReader {
                        bounds: domain,
                        corners,
                    });
                    let reader = crate::composite::Frame::reader_uniform(bounds, role, 1.0);
                    for y in 0..24 {
                        for x in 0..32 {
                            cases.push(Case {
                                warp: uniform,
                                reader,
                                uv: [(x as f32 + 0.5) / 32., (y as f32 + 0.5) / 24., oracle, 0.],
                            });
                        }
                    }
                }
            }
        }
    }
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("canonical Reader mask equivalence"),
        source: wgpu::ShaderSource::Wgsl(
            concat!(
                include_str!("../shader/warp.wgsl"),
                r"
struct Case { warp: WarpUniform, reader: ReaderUniform, uv: vec4<f32> }
@group(0) @binding(0) var<storage,read> cases: array<Case>;
@group(0) @binding(1) var<storage,read_write> results: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) at: vec3<u32>) {
    if (at.x >= arrayLength(&cases)) { return; }
    let c = cases[at.x];
    let source = sample_warp(c.warp, c.uv.xy);
    let reader = min(source.z, warp_reader_mask(c.warp,c.reader,c.uv.xy,source.xy));
    var expected = source.z;
    if (c.uv.z == 1.0) {
        // Independent zero-radius rectangle membership over the actual
        // canonical GPU inverse point; no corner or row-distance kernel.
        var point = source.xy;
        if (c.warp.curve.z > 0.5) { point.x = 1.0-point.x; }
        if (c.warp.curve.w > 0.5) { point.y = 1.0-point.y; }
        if (any(point < c.reader.bounds.xy) || any(point > c.reader.bounds.zw)) { expected = 0.0; }
    }
    if (c.uv.z == 2.0) { expected = 0.0; }
    results[at.x] = vec2<u32>(bitcast<u32>(expected),bitcast<u32>(reader));
}
"
            )
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&cases),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bytes = cases.len() as u64 * 8;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((cases.len() as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range();
    for (i, pair) in mapped.as_chunks::<8>().0.iter().enumerate() {
        assert_eq!(&pair[..4], &pair[4..], "canonical mask differs in case {i}");
    }
}
