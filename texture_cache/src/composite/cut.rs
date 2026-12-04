//! Unbounded legacy cut unions. Each batch uses the original GPU coverage
//! function; max selects an existing f32 value, so a float32 auxiliary mask
//! adds neither colour stores nor rounding. Spatial tiles bound scratch size.

use std::sync::Arc;

use iced_core::Rectangle;
use iced_graphics::Viewport;
use iced_wgpu::wgpu;
use iced_wgpu::wgpu::util::DeviceExt as _;

use super::{CompositePipeline, CompositePrimitive, CutUv, Params};
use crate::geometry::Cut;

#[cfg(test)]
thread_local! { static BATCH: std::cell::Cell<usize> = const { std::cell::Cell::new(Cut::INLINE_RECTS) }; }

pub(super) fn batch_size() -> usize {
    #[cfg(test)]
    {
        BATCH.get()
    }
    #[cfg(not(test))]
    {
        Cut::INLINE_RECTS
    }
}

#[cfg(test)]
pub(crate) fn with_batch<T>(size: usize, f: impl FnOnce() -> T) -> T {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            BATCH.set(self.0);
        }
    }
    assert!((1..=Cut::INLINE_RECTS).contains(&size));
    let _restore = Restore(BATCH.replace(size));
    f()
}

#[derive(Debug)]
pub(super) struct Scratch {
    size: (u32, u32),
    views: [wgpu::TextureView; 2],
    groups: [wgpu::BindGroup; 2],
}

#[derive(Debug)]
struct Uniform {
    _buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
}

#[derive(Debug)]
struct Tile {
    /// Target-local integer rectangle, never a rewritten sampling map.
    rect: [u32; 4],
    batches: Vec<Uniform>,
    final_read: Uniform,
    clip: wgpu::BindGroup,
}

#[derive(Debug)]
pub(super) struct Prepared {
    scratch: Arc<Scratch>,
    tiles: Vec<Tile>,
}

impl CompositePipeline {
    fn cut_uniform(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        params: &Params,
    ) -> Uniform {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uncapped cut parameters"),
            contents: bytemuck::bytes_of(params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("uncapped cut source"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffer.as_entire_binding(),
                },
            ],
        });
        Uniform {
            _buffer: buffer,
            group,
        }
    }

    fn cut_scratch(&mut self, device: &wgpu::Device, size: (u32, u32)) -> Arc<Scratch> {
        if let Some(scratch) = &self.cut_scratch
            && scratch.size.0 >= size.0
            && scratch.size.1 >= size.1
        {
            return Arc::clone(scratch);
        }
        let views = std::array::from_fn(|_| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("uncapped cut float32 scratch"),
                    size: wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        });
        let groups = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("uncapped cut previous batch"),
                layout: &self.bytes_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&views[i]),
                }],
            })
        });
        let scratch = Arc::new(Scratch {
            size,
            views,
            groups,
        });
        self.cut_scratch = Some(Arc::clone(&scratch));
        scratch
    }
}

impl CompositePrimitive {
    pub(super) fn prepare_cut_masks(
        &self,
        pipeline: &mut CompositePipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        let physical = viewport.physical_size();
        let scale = viewport.scale_factor();
        let lo = |v: f32, max: u32| (v * scale).floor().clamp(0., max as f32) as u32;
        let hi = |v: f32, max: u32| (v * scale).ceil().clamp(0., max as f32) as u32;
        let region = [
            lo(bounds.x, physical.width),
            lo(bounds.y, physical.height),
            hi(bounds.x + bounds.width, physical.width),
            hi(bounds.y + bounds.height, physical.height),
        ];
        let side = self
            .settings
            .clip_mask_tile
            .unwrap_or(512)
            .max(1)
            .min(device.limits().max_texture_dimension_2d);
        let size = (
            (region[2] - region[0]).min(side).max(1),
            (region[3] - region[1]).min(side).max(1),
        );
        let scratch = pipeline.cut_scratch(device, size);
        let mut tiles = Vec::new();
        let mut y = region[1];
        while y < region[3] {
            let bottom = y.saturating_add(side).min(region[3]);
            let mut x = region[0];
            while x < region[2] {
                let right = x.saturating_add(side).min(region[2]);
                let rect = [x, y, right, bottom];
                let global = [
                    x as f32 + self.grid[0],
                    y as f32 + self.grid[1],
                    right as f32 + self.grid[0],
                    bottom as f32 + self.grid[1],
                ];
                let mut base = Params::new(
                    self.opacity,
                    self.filter,
                    self.mask,
                    self.warp,
                    self.frame,
                    self.projection,
                    (0, 0),
                    self.owned,
                );
                base.set_read(self.read);
                base.sampling[0] = 1.; // no raw-byte identity bypass for a cut
                base.sampling[2..4].copy_from_slice(&global[..2]);
                let mut batches = Vec::new();
                for (index, rectangles) in self.cut.rects.chunks(self.cut_batch).enumerate() {
                    let mut params = base;
                    CutUv {
                        rects: rectangles.to_vec(),
                    }
                    .apply(&mut params);
                    params.clip[3] = if index == 0 { 0. } else { 1. };
                    batches.push(pipeline.cut_uniform(device, &self.view, &params));
                }
                // Colour is drawn only once per target pixel after all
                // batches. The original clip keeps its existing mask path.
                base.sampling[1] = -1.;
                base.sampling[2..4].copy_from_slice(&self.grid);
                base.cut[0] = global;
                base.clip[2] = 1.;
                base.clip_mask = global;
                let final_read = pipeline.cut_uniform(device, &self.view, &base);
                let clip = pipeline
                    .clipped
                    .as_mut()
                    .expect("pipeline prepared")
                    .clips
                    .mask(device, queue, &self.clip, global.map(|v| v as i32));
                tiles.push(Tile {
                    rect,
                    batches,
                    final_read,
                    clip,
                });
                x = right;
            }
            y = bottom;
        }
        *self
            .cut_masks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Prepared { scratch, tiles });
    }

    pub(super) fn render_cut_masks(
        &self,
        pipeline: &CompositePipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
        exact: Option<&crate::blend::Destination>,
    ) -> bool {
        let prepared = self
            .cut_masks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(prepared) = &*prepared else {
            return false;
        };
        let clipped = pipeline.clipped.as_ref().expect("cut pipeline prepared");
        for tile in &prepared.tiles {
            let [x, y, right, bottom] = tile.rect;
            let left = x.max(clip_bounds.x);
            let top = y.max(clip_bounds.y);
            let end_x = right.min(clip_bounds.x.saturating_add(clip_bounds.width));
            let end_y = bottom.min(clip_bounds.y.saturating_add(clip_bounds.height));
            if left >= end_x || top >= end_y {
                continue;
            }
            for (index, batch) in tile.batches.iter().enumerate() {
                let target = &prepared.scratch.views[index % 2];
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("uncapped cut coverage batch"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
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
                pass.set_pipeline(&clipped.cut_mask);
                pass.set_scissor_rect(0, 0, right - x, bottom - y);
                pass.set_bind_group(0, &batch.group, &[0]);
                pass.set_bind_group(1, &tile.clip, &[]);
                pass.set_bind_group(2, &pipeline.tables_group, &[]);
                pass.set_bind_group(3, &prepared.scratch.groups[(index + 1) % 2], &[]);
                pass.draw(0..3, 0..1);
            }
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("uncapped cut final colour"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_scissor_rect(left, top, end_x - left, end_y - top);
            if let Some(destination) = exact {
                pass.set_pipeline(&clipped.exact);
                pass.set_bind_group(2, destination.bind_group(), &[]);
            } else {
                pass.set_pipeline(&clipped.pipeline);
                pass.set_bind_group(2, &pipeline.tables_group, &[]);
            }
            pass.set_bind_group(0, &tile.final_read.group, &[0]);
            pass.set_bind_group(1, &tile.clip, &[]);
            pass.set_bind_group(
                3,
                &prepared.scratch.groups[(tile.batches.len() - 1) % 2],
                &[],
            );
            pass.draw(0..3, 0..1);
        }
        true
    }
}
