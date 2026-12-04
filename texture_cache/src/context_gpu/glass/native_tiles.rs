//! Bounded exact native frame bytes: disjoint physical ownership, no filter taps.
use std::sync::{Arc, OnceLock};

use iced_wgpu::wgpu;
use wgpu::util::DeviceExt as _;

use super::segment_stats;
use crate::glass_graph::Tile;
use crate::record::GpuContext;
use crate::stored_view::StoredView;

#[derive(Clone)]
struct NativeFrameTile {
    origin: [u32; 2],
    view: StoredView,
}

/// Every pixel belongs to one half-open rectangle on the original frame grid.
#[derive(Clone)]
pub(crate) struct NativeFrameTiles {
    size: wgpu::Extent3d,
    format: wgpu::TextureFormat,
    tiles: Arc<[NativeFrameTile]>,
    // A native window can lack COPY_DST. Its exact same-format restoration,
    // and a cross-channel-order copy into B, are lazy and used only here.
    native_restore: Arc<OnceLock<RegionPipeline>>,
    canonical: Arc<OnceLock<RegionPipeline>>,
}

impl NativeFrameTiles {
    pub(crate) fn allocate(
        device: &wgpu::Device,
        target: &wgpu::Texture,
        side: u32,
    ) -> Option<Self> {
        let size = target.size();
        let format = target.format();
        if side == 0
            || side > device.limits().max_texture_dimension_2d
            || size.width == 0
            || size.height == 0
            || size.depth_or_array_layers != 1
            || target.sample_count() != 1
            || crate::blend::exact_format(format).is_none()
            || !target
                .usage()
                .contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT)
        {
            return None;
        }
        let mut tiles = Vec::new();
        for y in (0..size.height).step_by(side as usize) {
            for x in (0..size.width).step_by(side as usize) {
                let view = StoredView::create(
                    device,
                    &wgpu::TextureDescriptor {
                        label: Some("bounded raw authored scope part"),
                        size: extent([side.min(size.width - x), side.min(size.height - y)]),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::COPY_DST
                            | wgpu::TextureUsages::COPY_SRC
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                );
                tiles.push(NativeFrameTile {
                    origin: [x, y],
                    view,
                });
            }
        }
        Some(Self {
            size,
            format,
            tiles: tiles.into(),
            native_restore: Arc::default(),
            canonical: Arc::default(),
        })
    }

    /// Validate the exact restore pipeline before native pixels are borrowed.
    pub(crate) fn prepare_restore(&self, gpu: &GpuContext, target: &wgpu::Texture) {
        assert_eq!(target.size(), self.size);
        assert_eq!(target.format(), self.format);
        if !target.usage().contains(wgpu::TextureUsages::COPY_DST) {
            self.native_restore
                .get_or_init(|| RegionPipeline::new(&gpu.device, self.format));
        }
    }

    pub(crate) fn capture(&self, gpu: &GpuContext, target: &wgpu::Texture) {
        assert_eq!(target.size(), self.size);
        assert_eq!(target.format(), self.format);
        assert!(target.usage().contains(wgpu::TextureUsages::COPY_SRC));
        let mut encoder = copy_encoder(gpu);
        for tile in self.tiles.iter() {
            let storage = tile.view.render().texture();
            encoder.copy_texture_to_texture(
                info(target, tile.origin),
                storage.as_image_copy(),
                storage.size(),
            );
        }
        submit(gpu, encoder, self.tiles.len());
    }

    pub(crate) fn restore(&self, gpu: &GpuContext, target: &wgpu::TextureView) {
        assert_eq!(target.texture().size(), self.size);
        assert_eq!(target.texture().format(), self.format);
        let pieces = self.tiles.iter().map(|tile| {
            let texture = tile.view.render().texture();
            RegionCopy {
                view: &tile.view,
                source: [0, 0],
                destination: tile.origin,
                size: [texture.width(), texture.height()],
            }
        });
        self.blit(gpu, target, pieces, &self.native_restore);
    }

    /// Use the same logical texel on each side of a native B tile's origin.
    /// Intersections are exact integers and use no projection or sample halo.
    pub(crate) fn initialise_backdrop(
        &self,
        gpu: &GpuContext,
        grid: [i32; 2],
        region: Tile,
        target: &wgpu::TextureView,
    ) {
        debug_assert_eq!(target.texture().format(), crate::CACHE_FORMAT);
        debug_assert_eq!(
            i64::from(target.texture().width()),
            i64::from(region.x1) - i64::from(region.x0)
        );
        debug_assert_eq!(
            i64::from(target.texture().height()),
            i64::from(region.y1) - i64::from(region.y0)
        );
        let pieces = self.tiles.iter().filter_map(|tile| {
            let texture = tile.view.render().texture();
            let (x, y) = (
                i64::from(grid[0]) + i64::from(tile.origin[0]),
                i64::from(grid[1]) + i64::from(tile.origin[1]),
            );
            let left = x.max(i64::from(region.x0));
            let top = y.max(i64::from(region.y0));
            let right = (x + i64::from(texture.width())).min(i64::from(region.x1));
            let bottom = (y + i64::from(texture.height())).min(i64::from(region.y1));
            (right > left && bottom > top).then(|| RegionCopy {
                view: &tile.view,
                source: [
                    u32::try_from(left - x).unwrap(),
                    u32::try_from(top - y).unwrap(),
                ],
                destination: [
                    u32::try_from(left - i64::from(region.x0)).unwrap(),
                    u32::try_from(top - i64::from(region.y0)).unwrap(),
                ],
                size: [
                    u32::try_from(right - left).unwrap(),
                    u32::try_from(bottom - top).unwrap(),
                ],
            })
        });
        self.blit(gpu, target, pieces, &self.canonical);
    }

    fn blit<'a>(
        &self,
        gpu: &GpuContext,
        target: &wgpu::TextureView,
        mut pieces: impl Iterator<Item = RegionCopy<'a>>,
        pipeline: &OnceLock<RegionPipeline>,
    ) {
        let Some(first) = pieces.next() else {
            return;
        };
        let pieces = std::iter::once(first).chain(pieces);
        let mut encoder = copy_encoder(gpu);
        let destination = target.texture();
        let copied = if destination.usage().contains(wgpu::TextureUsages::COPY_DST)
            && destination.format().remove_srgb_suffix() == self.format.remove_srgb_suffix()
        {
            let mut count = 0;
            for part in pieces {
                encoder.copy_texture_to_texture(
                    info(part.view.render().texture(), part.source),
                    info(destination, part.destination),
                    extent(part.size),
                );
                count += 1;
            }
            count
        } else {
            pipeline
                .get_or_init(|| RegionPipeline::new(&gpu.device, destination.format()))
                .draw(&gpu.device, &mut encoder, target, pieces)
        };
        submit(gpu, encoder, copied);
    }
}

fn copy_encoder(gpu: &GpuContext) -> wgpu::CommandEncoder {
    gpu.device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("raw authored scope frame transfer"),
        })
}

fn submit(gpu: &GpuContext, encoder: wgpu::CommandEncoder, parts: usize) {
    gpu.queue.submit(Some(encoder.finish()));
    segment_stats(|stats| {
        stats.submissions += 1;
        stats.scope_native_tile_copies += parts as u64;
    });
}

fn info(texture: &wgpu::Texture, [x, y]: [u32; 2]) -> wgpu::TexelCopyTextureInfo<'_> {
    wgpu::TexelCopyTextureInfo {
        texture,
        origin: wgpu::Origin3d { x, y, z: 0 },
        mip_level: 0,
        aspect: wgpu::TextureAspect::All,
    }
}

fn extent([width, height]: [u32; 2]) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

struct RegionCopy<'a> {
    view: &'a StoredView,
    source: [u32; 2],
    destination: [u32; 2],
    size: [u32; 2],
}

// The identical byte encode bucket used by presentation. The raw input is
// an unorm view regardless of the destination's native channel order.
const REGION_COPY: &str = r"
@group(0) @binding(0) var native: texture_2d<f32>;
@group(0) @binding(1) var<uniform> blend_tables: BlendTables;
@group(0) @binding(2) var<uniform> delta: vec4<i32>;
@vertex fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = vec2<i32>(floor(position.xy)) + delta.xy;
    return blend_store_srgb(blend_bytes(textureLoad(native, texel, 0)));
}
";

struct RegionPipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    tables: wgpu::Buffer,
}

impl RegionPipeline {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        assert!(crate::blend::exact_format(format).is_some());
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("native authored scope transfer"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                crate::blend::tables_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("native authored scope transfer"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native authored scope transfer"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{REGION_COPY}\n{}", crate::blend::SHADER).into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("native authored scope transfer"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertex"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragment"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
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
            pipeline,
            layout,
            tables: crate::blend::Tables::buffer(device),
        }
    }

    fn draw<'a>(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        pieces: impl Iterator<Item = RegionCopy<'a>>,
    ) -> usize {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("exact native authored scope transfer"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..wgpu::RenderPassDescriptor::default()
        });
        pass.set_pipeline(&self.pipeline);
        let mut count = 0;
        for piece in pieces {
            let [x, y] = piece.destination;
            let [sx, sy] = piece.source;
            let delta = [
                i32::try_from(i64::from(sx) - i64::from(x)).unwrap(),
                i32::try_from(i64::from(sy) - i64::from(y)).unwrap(),
                0,
                0,
            ];
            // Per-piece independent offset; the pass retains it through submission.
            let offset = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("native authored scope transfer offset"),
                contents: bytemuck::bytes_of(&delta),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let (view, encoded) = piece.view.read().into_parts();
            assert!(encoded, "native region must expose encoded source bytes");
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("native authored scope transfer"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.tables.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: offset.as_entire_binding(),
                    },
                ],
            });
            pass.set_bind_group(0, &group, &[]);
            pass.set_scissor_rect(x, y, piece.size[0], piece.size[1]);
            pass.draw(0..3, 0..1);
            count += 1;
        }
        count
    }
}
