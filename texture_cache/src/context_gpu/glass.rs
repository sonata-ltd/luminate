//! Inputs of a deferred glass run: the window prefix it reads and the
//! source textures it samples.
use std::collections::HashMap;

use iced_core::Size;
use iced_wgpu::wgpu;

use super::segment_stats;

/// A copy of (part of) the target just before a deferred glass run.
#[derive(Clone)]
pub(crate) struct RootPrefix {
    pub(crate) view: crate::stored_view::StoredView,
    /// Size of the copied window.
    pub(crate) size: Size<u32>,
    /// Global reader/device coordinates of copied texel (0,0).
    pub(crate) grid: [i32; 2],
    /// The colour the target was cleared to, as stored (see
    /// `RetainedOptions::clear`): what lies under a root backdrop's
    /// replace. Zero until the run sets it.
    pub(crate) clear: [f32; 4],
}

/// The source textures a deferred run samples, held as they were when the
/// run was drawn. Holding the view is enough: a texture read in a frame is
/// never recorded into again in that frame (the store writes a new texture
/// instead, `WgpuCacheStore::reusable`), so no copy is made.
#[derive(Clone, Default)]
pub(crate) struct FrozenSources {
    pub(crate) views: HashMap<crate::TextureCacheId, (crate::stored_view::StoredView, Size<u32>)>,
    pub(crate) scales: HashMap<crate::TextureCacheId, f32>,
    /// Single-channel `R8Unorm` alpha masks held immutable for deferred post-filter
    /// and `MaskedFilteredGroup` draws.
    pub(crate) masks: HashMap<crate::mask::MaskId, (crate::stored_view::StoredView, Size<u32>)>,
}

impl FrozenSources {
    /// Holds `id`'s current texture for the run.
    pub(crate) fn capture(
        &mut self,
        _gpu: &crate::record::GpuContext,
        id: crate::TextureCacheId,
        view: &crate::stored_view::StoredView,
        size: Size<u32>,
    ) {
        let _ = self.views.entry(id).or_insert_with(|| (view.clone(), size));
    }

    /// Holds `id`'s current `R8Unorm` alpha mask texture for the run.
    pub(crate) fn capture_mask(
        &mut self,
        id: crate::mask::MaskId,
        view: crate::stored_view::StoredView,
        size: Size<u32>,
    ) {
        let _ = self.masks.entry(id).or_insert((view, size));
    }
}

impl RootPrefix {
    /// Copies the whole target, texel (0,0) at `grid`.
    pub(crate) fn capture(
        gpu: &crate::record::GpuContext,
        target: &wgpu::TextureView,
        grid: [i32; 2],
    ) -> Self {
        let texture = target.texture();
        Self::capture_window(
            gpu,
            target,
            grid,
            [0, 0],
            Size::new(texture.width(), texture.height()),
        )
    }

    /// Copies the window `origin..origin + size` of the target (texels,
    /// relative to the target), texel (0,0) of the target at `grid`.
    pub(crate) fn capture_window(
        gpu: &crate::record::GpuContext,
        target: &wgpu::TextureView,
        grid: [i32; 2],
        origin: [u32; 2],
        size: Size<u32>,
    ) -> Self {
        let texture = target.texture();
        let extent = wgpu::Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        };
        let copy = gpu.scratch.take(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("glass root prefix"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: texture.format(),
                usage: wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("capture glass root prefix"),
            });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: origin[0],
                    y: origin[1],
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            copy.render().texture().as_image_copy(),
            extent,
        );
        gpu.queue.submit(Some(encoder.finish()));
        segment_stats(|s| s.submissions += 1);
        Self {
            view: copy,
            size,
            grid: [
                grid[0].saturating_add_unsigned(origin[0]),
                grid[1].saturating_add_unsigned(origin[1]),
            ],
            clear: [0.0; 4],
        }
    }
}
