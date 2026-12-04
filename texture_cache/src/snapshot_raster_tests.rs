//! Lifecycle controls for the actual native final-raster preparation entry.
use std::sync::Arc;

use iced_animate::transform::Affine;
use iced_core::{Font, Pixels, Rectangle, Size};
use iced_wgpu::wgpu;

#[test]
#[ignore = "needs a GPU adapter"]
fn canonical_raster_cache_reuses_evicts_and_retires_with_immutable_owner() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let gpu = raster_fixture_gpu();
    let store = Arc::new(crate::record::WgpuCacheStore::new(
        gpu.clone(),
        Font::DEFAULT,
        Pixels(16.),
    ));
    let source = crate::TextureCache::new();
    let size = Size::new(4, 4);
    let native = raster_fixture_native(&gpu);
    assert!(store.store_glass_view(&source, native.clone(), size));
    let sampling =
        crate::snapshot_mip::Sampling::filtered(size, vec![(source.clone(), (0, 0), size)])
            .unwrap();
    let key = raster_fixture_key(&store);
    let a_weak = assert_raster_reuse_and_eviction(&gpu, &store, &sampling, &key);

    let successor =
        crate::snapshot_mip::Sampling::filtered(size, vec![(source.clone(), (0, 0), size)])
            .unwrap();
    let successor_view = store
        .prepare_snapshot_result(&successor, key.clone(), false)
        .unwrap();
    let old = store
        .prepare_snapshot_result(&sampling, key.clone(), false)
        .unwrap();
    assert!(
        !Arc::ptr_eq(old.render(), successor_view.render()),
        "equal bytes in a new publication own a distinct lazy result"
    );
    let successor_weak = successor_view.downgrade();
    drop(successor_view);
    drop(old);

    let recreated = Arc::new(crate::record::WgpuCacheStore::new(
        gpu.clone(),
        Font::DEFAULT,
        Pixels(16.),
    ));
    assert!(recreated.store_glass_view(&source, native, size));
    let mut recreated_key = key.clone();
    recreated_key.store = recreated.area_identity();
    assert_ne!(
        recreated_key.store, key.store,
        "store recreation changes the cache domain"
    );
    let new_store_view = recreated
        .prepare_snapshot_result(&sampling, recreated_key, false)
        .unwrap();
    let old = store
        .prepare_snapshot_result(&sampling, key, false)
        .unwrap();
    assert!(
        !Arc::ptr_eq(old.render(), new_store_view.render()),
        "a recreated renderer never reuses an old-store raster"
    );
    let new_store_weak = new_store_view.downgrade();
    drop(new_store_view);
    drop(old);
    drop(sampling);
    assert!(
        !a_weak.is_alive() && !new_store_weak.is_alive(),
        "owner retirement releases both store-domain results"
    );
    assert!(
        successor_weak.is_alive(),
        "successor lifetime is independent"
    );
    drop(successor);
    assert!(!successor_weak.is_alive());
}

#[test]
#[ignore = "needs a GPU adapter"]
fn streamed_snapshot_raster_matches_full_plan_across_a_window_boundary() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let gpu = raster_fixture_gpu();
    let store = Arc::new(crate::record::WgpuCacheStore::new(
        gpu.clone(),
        Font::DEFAULT,
        Pixels(16.0),
    ));
    let source = crate::TextureCache::new();
    let source_size = Size::new(4, 4);
    assert!(store.store_glass_view(&source, raster_fixture_native(&gpu), source_size));
    let sampling =
        crate::snapshot_mip::Sampling::filtered(source_size, vec![(source, (0, 0), source_size)])
            .unwrap();

    let mut key = raster_fixture_key(&store);
    let target_size = Size::new(320, 256);
    key.geometry.size = target_size;
    let windows = crate::snapshot_replay_gpu::Pipeline::windows(&gpu.device, target_size);
    let seam = windows.iter().find(|window| window.1 > 0).unwrap().1;
    key.geometry.origin.1 = 1 - i32::try_from(seam).unwrap();

    let streamed = store
        .prepare_snapshot_result(&sampling, key.clone(), false)
        .unwrap();
    let mut renderer =
        crate::renderer::WgpuRenderer::new(store.new_renderer(), Arc::clone(&store), 1.0);
    let full = sampling
        .pixels
        .prepare_gpu_area(
            &mut renderer,
            &sampling,
            key.geometry.read,
            key.geometry.origin,
            key.geometry.size,
        )
        .unwrap();
    let full = store.snapshot_area(full).unwrap();
    assert!(streamed.has_area_samples());
    assert_eq!(streamed.has_area_samples(), full.has_area_samples());
    let actual = crate::renderer::read_back(&gpu, streamed.render(), target_size);
    let expected = crate::renderer::read_back(&gpu, full.render(), target_size);
    let row_bytes = usize::try_from(target_size.width * 4).unwrap();
    for row in [seam - 1, seam] {
        let start = usize::try_from(row).unwrap() * row_bytes;
        assert_eq!(actual[start..start + 4], [16, 32, 64, 255]);
    }
    assert_eq!(actual, expected);

    let mut frozen = crate::context_gpu::FrozenSources::default();
    let raster = crate::TextureCache::new();
    frozen.capture(&gpu, raster.id(), &streamed, target_size);
    let saved = &frozen.views[&raster.id()].0;
    assert!(saved.has_area_samples());
    let saved_class = saved.read().area_class().expect("frozen AREA class");
    let full_class = full.read().area_class().expect("full-plan AREA class");
    assert_eq!(
        crate::renderer::read_back(&gpu, &saved_class, target_size),
        crate::renderer::read_back(&gpu, &full_class, target_size),
    );
}

fn raster_fixture_gpu() -> crate::record::GpuContext {
    iced_test::futures::futures::executor::block_on(async {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            flags: crate::compositor::instance_flags(),
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .expect("GPU adapter");
        crate::compositor::request_gpu(
            &adapter,
            crate::compositor::headless_format(),
            None,
            iced_graphics::Shell::headless(),
            "canonical raster lifetime",
        )
        .await
        .expect("GPU device")
    })
}

fn raster_fixture_native(gpu: &crate::record::GpuContext) -> crate::stored_view::StoredView {
    let native = crate::stored_view::StoredView::create(
        &gpu.device,
        &wgpu::TextureDescriptor {
            label: Some("immutable native lifetime fixture"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::CACHE_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
    );
    gpu.queue.write_texture(
        native.render().texture().as_image_copy(),
        &[16, 32, 64, 255].repeat(16),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: Some(4),
        },
        wgpu::Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
    );
    native
}

fn raster_fixture_key(store: &crate::record::WgpuCacheStore) -> crate::snapshot_mip::RasterKey {
    let read = crate::read::ReadMap::new(
        crate::read::Map64::from_affine(Affine::with_scale(0.5, 0.5)),
        Rectangle::with_size(Size::new(4., 4.)),
        (4., 4.),
    )
    .unwrap();
    crate::snapshot_mip::RasterKey {
        store: store.area_identity(),
        geometry: crate::snapshot_footprint_gpu::Key {
            read,
            mapping: bytemuck::Zeroable::zeroed(),
            origin: (0, 0),
            size: Size::new(1, 1),
        },
        source_clip: None,
        quality: crate::FilterQuality::Bilinear,
        family: 0,
    }
}

fn assert_raster_reuse_and_eviction(
    gpu: &crate::record::GpuContext,
    store: &Arc<crate::record::WgpuCacheStore>,
    sampling: &crate::snapshot_mip::Sampling,
    key: &crate::snapshot_mip::RasterKey,
) -> crate::stored_view::WeakStoredView {
    let a = store
        .prepare_snapshot_result(sampling, key.clone(), false)
        .unwrap();
    assert!(a.has_area_samples());
    assert_eq!(
        crate::renderer::read_back(gpu, a.render(), Size::new(1, 1)),
        [16, 32, 64, 255]
    );
    let a_weak = a.downgrade();
    let mut b_key = key.clone();
    b_key.geometry.origin.0 = 1;
    let b = store
        .prepare_snapshot_result(sampling, b_key.clone(), false)
        .unwrap();
    let b_weak = b.downgrade();
    drop(b);
    let before = crate::testing::snapshot_area_work();
    let again = store
        .prepare_snapshot_result(sampling, key.clone(), false)
        .unwrap();
    let after = crate::testing::snapshot_area_work();
    assert!(
        Arc::ptr_eq(a.render(), again.render()),
        "A/B/A reuses the actual native result"
    );
    assert_eq!(
        &after[..4],
        &before[..4],
        "cache hit does no geometry or native replay work"
    );
    assert_eq!(after[4], before[4] + 1);
    drop(again);
    drop(a);
    for family in [1, 2] {
        let mut next = key.clone();
        next.family = family;
        drop(
            store
                .prepare_snapshot_result(sampling, next, false)
                .unwrap(),
        );
    }
    // Refresh A before inserting a fifth key: B, not A, is the least recent.
    drop(
        store
            .prepare_snapshot_result(sampling, key.clone(), false)
            .unwrap(),
    );
    let mut fifth = key.clone();
    fifth.family = 3;
    drop(
        store
            .prepare_snapshot_result(sampling, fifth, false)
            .unwrap(),
    );
    assert!(
        !b_weak.is_alive(),
        "eviction releases an unreferenced native raster"
    );
    assert!(
        a_weak.is_alive(),
        "recent A remains owned by the immutable version"
    );
    assert!(sampling.pixels.retained_raster(&b_key).is_none());

    a_weak
}
