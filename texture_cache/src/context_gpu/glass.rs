//! Immutable inputs at a deferred glass run's original semantic boundary.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use iced_core::Size;
use iced_wgpu::wgpu;

use super::segment_stats;

#[derive(Clone)]
pub(crate) struct RootPrefix {
    pub(crate) view: RootStorage,
    pub(crate) size: Size<u32>,
    /// Global reader/device coordinates of texture texel (0,0).
    pub(crate) grid: [i32; 2],
    /// Unique retained content version, including initial target background.
    pub(crate) version: u64,
    pub(crate) authored_scope: Option<crate::TextureCacheId>,
    pub(crate) history: Option<HistoryProvenance>,
}

#[derive(Clone)]
pub(crate) enum RootStorage {
    Whole(crate::stored_view::StoredView),
    Tiled(NativeFrameTiles),
}

impl RootStorage {
    pub(crate) fn whole(&self) -> &crate::stored_view::StoredView {
        let Self::Whole(view) = self else {
            unreachable!("the opening prefix always owns its original whole copy");
        };
        view
    }
}

mod native_tiles;
pub(crate) use native_tiles::NativeFrameTiles;

#[derive(Clone, Copy)]
pub(crate) struct HistoryProvenance {
    actual: u64,
    opening: u64,
}

fn next_prefix_version() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |serial| {
        serial.checked_add(1)
    })
    .expect("root prefix version space exhausted")
}

#[derive(Clone, Default)]
pub(crate) struct FrozenSources {
    pub(crate) views: HashMap<crate::TextureCacheId, (crate::stored_view::StoredView, Size<u32>)>,
    pub(crate) scales: HashMap<crate::TextureCacheId, f32>,
}

impl FrozenSources {
    /// A retained `TextureView` alone does not prevent same-cache rerecording
    /// from mutating its texture. Freeze bytes at the enqueue boundary; the
    /// owned view lives exactly as long as the deferred run. Queue ordering
    /// places this copy after prior uploads and before any later rerecord.
    pub(crate) fn capture(
        &mut self,
        gpu: &crate::record::GpuContext,
        id: crate::TextureCacheId,
        view: &crate::stored_view::StoredView,
        size: Size<u32>,
    ) {
        if self.views.contains_key(&id) {
            return;
        }
        let frozen = RootPrefix::capture(gpu, view.render(), [0, 0]);
        let mut stored = frozen.view.whole().clone();
        if let Some(class) = view.read().area_class() {
            // The AREA-class view is immutable after raster assembly. Keep
            // it with its frozen colours so replay makes the same point/AREA choice.
            stored = stored
                .with_area_class(class)
                .with_area_samples(view.has_area_samples());
        }
        self.views.insert(id, (stored, size));
    }
}

impl RootPrefix {
    /// Ordered GPU-only copy after the previous public present completed.
    /// The same format preserves every byte, including invalid stored texels.
    pub(crate) fn capture(
        gpu: &crate::record::GpuContext,
        target: &wgpu::TextureView,
        grid: [i32; 2],
    ) -> Self {
        let texture = target.texture();
        let copy = crate::stored_view::StoredView::create(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("immutable glass root prefix"),
                size: texture.size(),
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
                label: Some("capture exact glass root prefix"),
            });
        encoder.copy_texture_to_texture(
            texture.as_image_copy(),
            copy.render().texture().as_image_copy(),
            texture.size(),
        );
        gpu.queue.submit(Some(encoder.finish()));
        segment_stats(|s| s.submissions += 1);
        Self {
            view: RootStorage::Whole(copy),
            size: Size::new(texture.width(), texture.height()),
            grid,
            version: next_prefix_version(),
            authored_scope: None,
            history: None,
        }
    }
}

impl RootPrefix {
    pub(crate) fn from_scope_history(
        view: RootStorage,
        size: Size<u32>,
        grid: [i32; 2],
        scope: crate::TextureCacheId,
        opening: &Self,
    ) -> Self {
        Self {
            view,
            size,
            grid,
            version: next_prefix_version(),
            authored_scope: Some(scope),
            // Native N was written by the distinct stock target. Use a
            // fresh proof rather than treating that target as reusable.
            history: Some(HistoryProvenance {
                actual: next_prefix_version(),
                opening: opening.version,
            }),
        }
    }

    pub(crate) fn exact_version(&self) -> crate::glass_graph::RootVersion {
        use crate::glass_graph::RootVersion;
        let scoped = RootVersion::from(self.version);
        if let (Some(scope), Some(history)) = (self.authored_scope, self.history) {
            RootVersion::AuthoredHistory {
                scope,
                actual: Box::new(RootVersion::from(history.actual)),
                scoped: Box::new(scoped),
                opening: Box::new(RootVersion::from(history.opening)),
            }
        } else {
            scoped.in_scope(self.authored_scope)
        }
    }
}
