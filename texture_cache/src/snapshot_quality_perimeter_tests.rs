//! Test-only actual-GPU perimeter measurement; no production sampling route.
use crate::snapshot_footprint_gpu::Mapping;
use iced_core::Size;
use iced_wgpu::wgpu::{self, util::DeviceExt};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    read: [[f32; 4]; 4],
    mapping: Mapping,
    origin: [i32; 2],
    size: [u32; 2],
    steps: [u32; 4],
}

pub(super) struct Probe(wgpu::ComputePipeline);

/// Testing-only device: request supported timestamp capability instead of
/// treating a headless production device's unrequested feature as unsupported.
pub(super) fn measurement_device() -> (wgpu::Device, wgpu::Queue) {
    use iced_test::futures::futures::executor::block_on;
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
    .expect("perimeter measurement adapter");
    let supported = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    eprintln!(
        "PERIMETER_DEVICE adapter={:?} timestamp_supported={supported} scope=vertex_mapping_only_excludes_cell_integration_native_fetch_blend_store",
        adapter.get_info()
    );
    block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("test-only perimeter measurement"),
        required_features: if supported {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        },
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("supported timestamp measurement device")
}

impl Probe {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let source = concat!(
            include_str!("shader/divide.wgsl"),
            "\n",
            include_str!("shader/warp.wgsl"),
            "\n",
            include_str!("shader/footprint.wgsl"),
            "\n",
            r#"
struct Params { read: array<vec4<f32>,4>, mapping: FootprintMap, origin: vec2<i32>, size: vec2<u32>, steps: vec4<u32> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage,read_write> vertices: array<vec4<f32>>;
@compute @workgroup_size(8,8)
fn perimeter(@builtin(global_invocation_id) id: vec3<u32>) {
    if(any(id.xy>=params.size)){return;}
    let pixel=params.origin+vec2<i32>(id.xy);
    let n=params.steps.x;
    let base=(id.y*params.size.x+id.x)*4u*n;
    for(var i=0u;i<4u*n;i=i+1u){
        let t=f32(i%n)/f32(n);
        var offset=vec2<f32>(t,0.0);
        if(i>=3u*n){offset=vec2<f32>(0.0,1.0-t);}
        else if(i>=2u*n){offset=vec2<f32>(1.0-t,1.0);}
        else if(i>=n){offset=vec2<f32>(1.0,t);}
        let h=fp_raw_corner(params.read,pixel,offset);
        let point=vec2<f32>(fp_guard(params.read[3].x+divide(h.x,h.z)),fp_guard(params.read[3].y+divide(h.y,h.z)));
        vertices[base+i]=fp_map(params.mapping,point);
    }
}
"#
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("test-only actual GPU n16 perimeter"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        Self(
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("test-only perimeter"),
                layout: None,
                module: &module,
                entry_point: Some("perimeter"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            }),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the test probe keeps independently varied uniform and repeat-count operands explicit"
    )]
    pub(super) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        read: crate::read::ReadMap,
        mapping: Mapping,
        origin: (i32, i32),
        size: Size<u32>,
        subdivisions: u32,
        repeats: u32,
    ) -> Vec<[f32; 4]> {
        assert!([1, 2, 4, 8, 16].contains(&subdivisions));
        let params = Params {
            read: read.uniform(),
            mapping,
            origin: [origin.0, origin.1],
            size: [size.width, size.height],
            steps: [subdivisions, 0, 0, 0],
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bytes =
            u64::from(size.width) * u64::from(size.height) * u64::from(4 * subdivisions) * 16;
        assert!(bytes <= u64::from(device.limits().max_storage_buffer_binding_size));
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.0.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let TimestampBuffers {
            queries,
            query_buffer,
            query_readback,
        } = timestamp_buffers(device, timestamps);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: queries.as_ref().map(|q| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            pass.set_pipeline(&self.0);
            pass.set_bind_group(0, &group, &[]);
            for _ in 0..repeats {
                pass.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
            }
        }
        if let (Some(q), Some(b), Some(r)) = (&queries, &query_buffer, &query_readback) {
            encoder.resolve_query_set(q, 0..2, b, 0);
            encoder.copy_buffer_to_buffer(b, 0, r, 0, 16);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
        let start = std::time::Instant::now();
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).unwrap();
        });
        if let Some(r) = &query_readback {
            r.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let elapsed = start.elapsed();
        let gpu_ns = query_readback.as_ref().map(|r| {
            let view = r.slice(..).get_mapped_range();
            let ticks: &[u64] = bytemuck::cast_slice(&view);
            (ticks[1] - ticks[0]) as f64 * f64::from(queue.get_timestamp_period())
        });
        let data = readback.slice(..).get_mapped_range();
        let values = bytemuck::cast_slice(&data).to_vec();
        if repeats > 1 {
            eprintln!(
                "PERIMETER_THROUGHPUT size={size:?} n={subdivisions} repeats={repeats} vertices_per_pixel={} evaluated_vertices={} storage_bytes={bytes} gpu_ns={gpu_ns:?} dispatch_copy_wait_us={} timestamp_feature={timestamps}",
                4 * subdivisions,
                u64::from(size.width)
                    * u64::from(size.height)
                    * u64::from(4 * subdivisions)
                    * u64::from(repeats),
                elapsed.as_micros()
            );
        }
        values
    }
}

struct TimestampBuffers {
    queries: Option<wgpu::QuerySet>,
    query_buffer: Option<wgpu::Buffer>,
    query_readback: Option<wgpu::Buffer>,
}

fn timestamp_buffers(device: &wgpu::Device, enabled: bool) -> TimestampBuffers {
    let queries = enabled.then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    let query_buffer = enabled.then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let query_readback = enabled.then(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    TimestampBuffers {
        queries,
        query_buffer,
        query_readback,
    }
}
