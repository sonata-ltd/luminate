//! Legacy polygon integration reference and native replay input capability.
//!
//! The test-only polygon pass consumes `snapshot_mip_gpu`'s
//! explicit encoded read capabilities. Physical source windows are streamed
//! through two per-pixel accumulators, then the two selected levels are
//! blended and stored once through D85's cache boundary. Production uses
//! canonical geometry plans and `snapshot_replay_gpu` instead.

use crate::stored_view::ReadView;
#[cfg(test)]
use crate::stored_view::StoredView;
#[cfg(test)]
use bytemuck::Zeroable as _;
use iced_core::Size;
#[cfg(test)]
use iced_wgpu::wgpu::{self, util::DeviceExt};

#[cfg(test)]
const SHADER: &str = concat!(
    include_str!("shader/divide.wgsl"),
    "\n",
    include_str!("shader/warp.wgsl"),
    "\n",
    include_str!("shader/footprint.wgsl"),
    "\n",
    include_str!("shader/snapshot_area.wgsl"),
    "\n",
    include_str!("shader/blend.wgsl")
);

#[repr(C)]
#[cfg(test)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    read: [[f32; 4]; 4],
    source_clip: [f32; 4],
    logical: [u32; 2],
    output: [u32; 2],
    output_origin: [i32; 2],
    window_origin: [i32; 2],
    window_size: [u32; 2],
    scan_origin: [i32; 2],
    scan_size: [u32; 2],
    dispatch_origin: [u32; 2],
    dispatch_size: [u32; 2],
    window_level: u32,
    clip_enabled: u32,
}

/// One non-overlapping native mip window, in its level's global lattice.
#[derive(Debug, Clone)]
pub(crate) struct Input {
    pub(crate) read: ReadView,
    pub(crate) level: u32,
    pub(crate) origin: (i64, i64),
    pub(crate) size: Size<u32>,
}

#[derive(Debug)]
#[cfg(test)]
pub(crate) struct Pipeline {
    accumulate: wgpu::ComputePipeline,
    finish: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    tables: wgpu::Buffer,
}

/// Destination pixels which may receive one canonical source row. This is
/// deliberately conservative around source clips; the shader performs the
/// exact cell test. Bounding each row's destination work avoids dispatching
/// the full output once per source row while preserving the required
/// `(level, y, x)` contribution order across physical windows.
#[cfg(test)]
fn row_regions(
    read: crate::read::ReadMap,
    logical: Size<u32>,
    source_clip: Option<[f32; 4]>,
    origin: (i32, i32),
    size: Size<u32>,
) -> Option<std::collections::BTreeMap<(u32, i64), [u32; 4]>> {
    row_regions_mapped(read, logical, source_clip, origin, size, None)
}

#[cfg(test)]
fn row_regions_mapped(
    read: crate::read::ReadMap,
    logical: Size<u32>,
    source_clip: Option<[f32; 4]>,
    origin: (i32, i32),
    size: Size<u32>,
    mapped: Option<&crate::snapshot_footprint_gpu::Footprints>,
) -> Option<std::collections::BTreeMap<(u32, i64), [u32; 4]>> {
    use crate::snapshot_mip::FootprintLevels;
    let clip = crate::snapshot_mip::effective_source_clip(logical, source_clip);

    let mut rows = std::collections::BTreeMap::<(u32, i64), [u32; 4]>::new();
    for output_y in 0..size.height {
        for output_x in 0..size.width {
            let pixel = (
                i64::from(origin.0).checked_add(i64::from(output_x))?,
                i64::from(origin.1).checked_add(i64::from(output_y))?,
            );
            let footprint = match mapped {
                Some(mapped) => mapped.at(output_x, output_y)?,
                None => read.area_footprint(pixel)?,
            };
            match footprint.domain {
                crate::read::AreaDomain::NoFront | crate::read::AreaDomain::Unbounded => continue,
                crate::read::AreaDomain::Finite => {}
            }
            let levels = crate::snapshot_mip::choose_metrics(footprint.sum, footprint.det2);
            let FootprintLevels::Minified(choice) = levels else {
                continue;
            };
            let minimum_y = footprint
                .points
                .iter()
                .map(|point| point[1])
                .fold(f32::INFINITY, f32::min);
            let maximum_y = footprint
                .points
                .iter()
                .map(|point| point[1])
                .fold(f32::NEG_INFINITY, f32::max);
            let mut levels = vec![choice.level];
            if choice.blend != 0.0 {
                levels.push(choice.level.checked_add(1)?);
            }
            // Boundary cells descend only until a child fits the clip, so
            // intermediate native levels also participate. Interior reads
            // require no descendant rows.
            let descendants = levels
                .iter()
                .copied()
                .filter(|level| *level > 0)
                .any(|level| {
                    let step = 2.0_f32.powi(i32::try_from(level).expect("mip exponent fits i32"));
                    footprint.points.iter().any(|point| {
                        (point[0] / step).floor() * step < clip[0]
                            || (point[1] / step).floor() * step < clip[1]
                            || (point[0] / step).ceil() * step > clip[2]
                            || (point[1] / step).ceil() * step > clip[3]
                    })
                });
            if descendants {
                levels.extend(0..choice.level + u32::from(choice.blend != 0.0));
            }
            levels.sort_unstable();
            levels.dedup();
            for level in levels {
                let step_u32 = 1_u32.checked_shl(level).unwrap_or(u32::MAX);
                let step = step_u32 as f32;
                let level_height = logical.height.div_ceil(step_u32);
                let y0 = (minimum_y / step).floor().max(0.0) as i64;
                let y1 = (maximum_y / step).ceil().min(level_height as f32) as i64;
                for source_y in y0..y1 {
                    rows.entry((level, source_y))
                        .and_modify(|bounds| {
                            bounds[0] = bounds[0].min(output_x);
                            bounds[1] = bounds[1].min(output_y);
                            bounds[2] = bounds[2].max(output_x + 1);
                            bounds[3] = bounds[3].max(output_y + 1);
                        })
                        .or_insert([output_x, output_y, output_x + 1, output_y + 1]);
                }
            }
        }
    }
    Some(rows)
}

#[cfg(test)]
impl Pipeline {
    #[allow(
        clippy::too_many_lines,
        reason = "the test pipelines use the same explicit GPU binding layout"
    )]
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native snapshot area"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("native snapshot area"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<Params>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(crate::blend::TABLES_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("native snapshot area"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let accumulate = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("native snapshot area accumulate"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("accumulate"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let finish = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("native snapshot area finish"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("finish"),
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
        });
        Self {
            accumulate,
            finish,
            layout,
            tables: crate::blend::Tables::buffer(device),
        }
    }

    fn target(device: &wgpu::Device, size: Size<u32>) -> StoredView {
        StoredView::create(
            device,
            &wgpu::TextureDescriptor {
                label: Some("native snapshot area target"),
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::CACHE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        )
    }

    fn placeholder(device: &wgpu::Device) -> StoredView {
        StoredView::create(
            device,
            &wgpu::TextureDescriptor {
                label: Some("native snapshot area empty input"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::CACHE_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        read: crate::read::ReadMap,
        logical: Size<u32>,
        source_clip: Option<[f32; 4]>,
        origin: (i32, i32),
        size: Size<u32>,
        inputs: Vec<Input>,
    ) -> StoredView {
        self.run_mapped(
            device,
            queue,
            read,
            logical,
            source_clip,
            origin,
            size,
            inputs,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(
        clippy::too_many_lines,
        reason = "area accumulation, ping-pong passes and final readback are issued in order"
    )]
    pub(crate) fn run_mapped(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        read: crate::read::ReadMap,
        logical: Size<u32>,
        source_clip: Option<[f32; 4]>,
        origin: (i32, i32),
        size: Size<u32>,
        mut inputs: Vec<Input>,
        mapped: Option<&crate::snapshot_footprint_gpu::Footprints>,
    ) -> StoredView {
        let _span = crate::timing::cpu_span("snapshot semantic area raster scheduling");
        let source_clip = crate::snapshot_mip::effective_source_clip(logical, source_clip);
        assert!(size.width > 0 && size.height > 0);
        let stride = if mapped.is_some() {
            std::mem::size_of::<crate::snapshot_footprint_gpu::Polygon>() as u64
        } else {
            16
        };
        let work = crate::snapshot_footprint_gpu::work_windows(
            size,
            u64::from(device.limits().max_storage_buffer_binding_size),
            stride,
            device.limits().max_compute_workgroups_per_dimension,
        );
        if work.len() > 1 {
            let target = Self::target(device, size);
            for (x, y, tile_size) in work {
                let tile_origin = (
                    origin.0.checked_add(i32::try_from(x).unwrap()).unwrap(),
                    origin.1.checked_add(i32::try_from(y).unwrap()).unwrap(),
                );
                let mapped_tile = mapped.map(|mapped| mapped.window(x, y, tile_size));
                let tile = self.run_mapped(
                    device,
                    queue,
                    read,
                    logical,
                    Some(source_clip),
                    tile_origin,
                    tile_size,
                    inputs.clone(),
                    mapped_tile.as_ref(),
                );
                let mut encoder =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                encoder.copy_texture_to_texture(
                    tile.render().texture().as_image_copy(),
                    wgpu::TexelCopyTextureInfo {
                        texture: target.render().texture(),
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: tile_size.width,
                        height: tile_size.height,
                        depth_or_array_layers: 1,
                    },
                );
                queue.submit([encoder.finish()]);
            }
            return target;
        }
        let empty = crate::snapshot_footprint_gpu::Polygon::zeroed();
        let footprints = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("retained mapped footprint geometry"),
            contents: mapped.map_or(bytemuck::bytes_of(&empty), |mapped| {
                bytemuck::cast_slice(&mapped.polygons)
            }),
            usage: wgpu::BufferUsages::STORAGE,
        });
        crate::diagnostics::add(
            |local| &local.snapshot_area_windows,
            u64::try_from(inputs.len()).unwrap_or(u64::MAX),
        );
        inputs.sort_by_key(|input| (input.level, input.origin.1, input.origin.0));
        let bytes = u64::from(size.width)
            .checked_mul(u64::from(size.height))
            .and_then(|pixels| pixels.checked_mul(16))
            .expect("snapshot area accumulator size overflow");
        let first = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snapshot area first level"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let second = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snapshot area second level"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let target = Self::target(device, size);
        let placeholder = Self::placeholder(device);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("native snapshot area"),
        });
        encoder.clear_buffer(&first, 0, None);
        encoder.clear_buffer(&second, 0, None);

        let mut uniform_read = read.uniform();
        uniform_read[3][2] = if mapped.is_some() { 1.0 } else { 0.0 };
        let common = Params {
            read: uniform_read,
            source_clip,
            logical: [logical.width, logical.height],
            output: [size.width, size.height],
            output_origin: [origin.0, origin.1],
            window_origin: [0; 2],
            window_size: [0; 2],
            scan_origin: [0; 2],
            scan_size: [0; 2],
            dispatch_origin: [0; 2],
            dispatch_size: [0; 2],
            window_level: 0,
            clip_enabled: 1,
        };

        let row_regions =
            row_regions_mapped(read, logical, Some(source_clip), origin, size, mapped)
                .expect("validated snapshot area row regions");
        let mut passes = Vec::new();
        for (input, window) in inputs.iter().enumerate() {
            for local_y in 0..window.size.height {
                let source_y = window
                    .origin
                    .1
                    .checked_add(i64::from(local_y))
                    .expect("snapshot mip row origin overflow");
                if let Some(&region) = row_regions.get(&(window.level, source_y)) {
                    passes.push((window.level, source_y, window.origin.0, input, region));
                }
            }
        }
        passes.sort_by_key(|&(level, y, x, _, _)| (level, y, x));

        let mut last_read = placeholder.read();
        for (level, source_y, _, input_index, region) in passes {
            let input = &inputs[input_index];
            let window_origin = [
                i32::try_from(input.origin.0).expect("snapshot mip x origin exceeds shader i32"),
                i32::try_from(input.origin.1).expect("snapshot mip y origin exceeds shader i32"),
            ];
            let scan_y = i32::try_from(source_y).expect("snapshot mip row exceeds shader i32");
            let dispatch_size = [region[2] - region[0], region[3] - region[1]];
            let params = Params {
                window_origin,
                window_size: [input.size.width, input.size.height],
                scan_origin: [window_origin[0], scan_y],
                scan_size: [input.size.width, 1],
                dispatch_origin: [region[0], region[1]],
                dispatch_size,
                window_level: level,
                ..common
            };
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("snapshot area window"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let (view, encoded) = input.read.clone().into_parts();
            assert!(encoded, "snapshot area requires encoded native reads");
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("snapshot area window"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: first.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: second.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.tables.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: footprints.as_entire_binding(),
                    },
                ],
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("snapshot area window"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.accumulate);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(
                    dispatch_size[0].div_ceil(8),
                    dispatch_size[1].div_ceil(8),
                    1,
                );
            }
            last_read = input.read.clone();
        }

        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("snapshot area finish"),
            contents: bytemuck::bytes_of(&common),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let (view, _) = last_read.into_parts();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("snapshot area finish"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: first.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: second.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.tables.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: footprints.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("snapshot area finish"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.render(),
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
            pass.set_pipeline(&self.finish);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
        if let Some((x, y)) = std::env::var("LUMINATE_TRACE_AREA_PIXEL")
            .ok()
            .and_then(|value| {
                let (x, y) = value.split_once(',')?;
                Some((x.parse::<i32>().ok()?, y.parse::<i32>().ok()?))
            })
            .filter(|&(x, y)| {
                x >= origin.0
                    && y >= origin.1
                    && i64::from(x) < i64::from(origin.0) + i64::from(size.width)
                    && i64::from(y) < i64::from(origin.1) + i64::from(size.height)
            })
        {
            let local = ((x - origin.0) as u32, (y - origin.1) as u32);
            let offset = (u64::from(local.1) * u64::from(size.width) + u64::from(local.0)) * 16;
            let trace = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("area operand diagnostic"),
                size: 32,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut copy =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            copy.copy_buffer_to_buffer(&first, offset, &trace, 0, 16);
            copy.copy_buffer_to_buffer(&second, offset, &trace, 16, 16);
            queue.submit([copy.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            trace
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = tx.send(result);
                });
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            let data = trace.slice(..).get_mapped_range();
            let values: &[f32] = bytemuck::cast_slice(&data);
            let polygon = mapped.map_or_else(
                || read.area_footprint((i64::from(x), i64::from(y))),
                |mapped| mapped.at(local.0, local.1),
            );
            eprintln!(
                "area operand: pixel=({x},{y}) logical={logical:?} windows={} read={:?} mapping={:?} polygon={polygon:?} sums={values:?} bits={:?}",
                inputs.len(),
                read.uniform(),
                mapped.map(|mapped| mapped.key.mapping),
                values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            drop(data);
            trace.unmap();
        }
        target
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::Rectangle;

    #[test]
    fn canonical_row_passes_bound_destination_work_to_affected_pixels() {
        let output = Size::new(64, 64);
        let logical = Size::new(256, 256);
        let read = crate::read::ReadMap::new(
            crate::read::Map64::IDENTITY,
            Rectangle::with_size(Size::new(64.0, 64.0)),
            (256.0, 256.0),
        )
        .unwrap();
        let rows = row_regions(read, logical, None, (0, 0), output).unwrap();
        assert_eq!(rows.len(), 256, "four source rows per destination row");
        let work: u64 = rows
            .values()
            .map(|region| u64::from(region[2] - region[0]) * u64::from(region[3] - region[1]))
            .sum();
        assert_eq!(work, 64 * 64 * 4);
        assert!(
            work * 32 < rows.len() as u64 * u64::from(output.width * output.height),
            "row streaming must not dispatch the whole destination per source row"
        );
    }
}
