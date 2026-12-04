//! A stock renderer trims every shared Engine pipeline after each segment.
use super::*;
use iced_core::{Color, Degrees, Font, Pixels, Point, Size, renderer::Headless};

fn retained_bytes(pipeline: &GradientPipeline) -> u64 {
    pipeline
        .rasters
        .iter()
        .flat_map(|raster| &raster.raster.tiles)
        .map(|tile| u64::from(tile.texture.width()) * u64::from(tile.texture.height()) * 4)
        .sum()
}

#[test]
#[ignore = "needs a GPU adapter"]
fn recorded_fallback_leases_survive_skipped_frames_and_retire_with_versions() {
    let renderer = headless();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.));
    let mut pipeline = GradientPipeline::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    let shape = Rectangle::new(Point::new(0.25, 0.5), Size::new(12., 10.));
    let paint = linear_rounded_paint(shape);
    // Independent eventual shader image. Installing its pipeline here controls
    // readiness deterministically; this is a functional test, not a benchmark.
    let shader = fixture_primitive(&paint, shape, false, store.gradient_frame());
    let expected_shader = capture(&shader, &mut pipeline, gpu, shape);
    pipeline.trim();
    pipeline.shares.clear();

    let widget = Arc::new(std::sync::Mutex::new(RetainedRasters::default()));
    let alias = Arc::clone(&widget);
    let a = crate::TextureCache::new();
    let b = crate::TextureCache::new();
    let a_old = Arc::new(RecordingOwner::new(&a));
    let b_live = Arc::new(RecordingOwner::new(&b));
    let make =
        |owner: &Arc<RecordingOwner>, widget: &Arc<std::sync::Mutex<RetainedRasters>>, fallback| {
            let mut primitive = fixture_primitive(&paint, shape, true, store.gradient_frame())
                .in_recording(widget, owner);
            if fallback {
                primitive.settings.gradient_store_limit = Some(0);
            }
            primitive
        };
    let first = make(&a_old, &widget, true);
    let expected_raster = capture(&first, &mut pipeline, gpu, shape);
    pipeline.trim();
    let second = make(&b_live, &alias, true);
    assert_eq!(capture(&second, &mut pipeline, gpu, shape), expected_raster);
    let bytes = retained_bytes(&pipeline);
    assert!(bytes > 0, "actual fallback texture bytes must be allocated");
    let raster = Arc::downgrade(&pipeline.rasters[0].raster);
    let pixels = crate::testing::gradient_raster_pixels();
    // Neither recorded source prepares its primitive while the baked texture
    // is displayed. These are actual owner-clock boundaries, not trim counts.
    for _ in 0..12 {
        store.begin_frame();
        pipeline.trim();
    }
    eprintln!(
        "recorded fallback bytes: before={bytes} after_skip={}",
        retained_bytes(&pipeline)
    );
    assert_eq!(
        retained_bytes(&pipeline),
        bytes,
        "two live recording versions must retain their canonical fallback through skipped frames"
    );

    // A same-key replacement refreshes the lease to its NEW source owner
    // before publication drops the old version, even with the handle alive.
    let a_new = Arc::new(RecordingOwner::new(&a));
    let replacement = make(&a_new, &widget, true);
    pipeline.trim();
    assert_eq!(
        capture(&replacement, &mut pipeline, gpu, shape),
        expected_raster
    );
    drop(a_old);
    drop(b_live);
    for _ in 0..12 {
        store.begin_frame();
        pipeline.trim();
    }
    assert_eq!(retained_bytes(&pipeline), bytes);
    assert_eq!(crate::testing::gradient_raster_pixels(), pixels);

    // Pipeline readiness now uses the existing deferred-share path. The
    // intermediate fallback and eventual shader have separate exact oracles.
    let a_final = Arc::new(RecordingOwner::new(&a));
    let arriving = make(&a_final, &widget, false);
    assert_eq!(
        capture(&arriving, &mut pipeline, gpu, shape),
        expected_raster
    );
    assert!(
        arriving.waiting.lock().unwrap().is_some(),
        "share must execute in background"
    );
    drop(a_new);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !arriving.waiting.lock().unwrap().as_ref().unwrap().done() {
        assert!(std::time::Instant::now() < deadline, "share completes");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    arriving.waiting.lock().unwrap().take();
    pipeline.trim();
    assert_eq!(
        capture(&arriving, &mut pipeline, gpu, shape),
        expected_shader
    );
    for _ in 0..3 {
        store.begin_frame();
        pipeline.trim();
    }
    assert_eq!(
        retained_bytes(&pipeline),
        0,
        "shader arrival retires fallback bytes"
    );
    assert!(
        raster.upgrade().is_none(),
        "no stale primitive keeps the raster alive"
    );
    // Keep cache handles and stale primitives alive through the retirement
    // assertions: liveness is the recorded version, not just the handle.
    assert_ne!(a.id(), b.id());
}

#[test]
#[ignore = "needs a GPU adapter"]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential lifecycle keeps both store aliases and stale primitives alive through every mutation and retirement assertion"
)]
fn recorded_fallback_mutations_and_live_store_aliases_retire_actual_bytes() {
    let renderer = headless();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let first_store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.));
    let second_store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.));
    let mut pipeline = GradientPipeline::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    let shape = Rectangle::new(Point::new(0.25, 0.5), Size::new(12., 10.));
    let base = linear_paint(shape);
    let cache = crate::TextureCache::new();
    let widget = Arc::new(std::sync::Mutex::new(RetainedRasters::default()));
    let a = Arc::new(RecordingOwner::new(&cache));
    let b = Arc::new(RecordingOwner::new(&cache));
    let make = |paint: &GradientPaint, owner: &Arc<RecordingOwner>, frame: FrameClock| {
        let mut p = fixture_primitive(paint, shape, true, frame).in_recording(&widget, owner);
        p.settings.gradient_store_limit = Some(0);
        p
    };
    let old = make(&base, &a, first_store.gradient_frame());
    let reference = capture(&old, &mut pipeline, gpu, shape);
    pipeline.trim();
    let other = make(&base, &b, second_store.gradient_frame());
    assert_eq!(capture(&other, &mut pipeline, gpu, shape), reference);
    pipeline.trim();
    let one_store_bytes = retained_bytes(&pipeline) / 2;
    assert!(one_store_bytes > 0);
    assert_eq!(
        pipeline.rasters.len(),
        2,
        "independent stable store namespaces"
    );
    for _ in 0..12 {
        first_store.begin_frame();
        second_store.begin_frame();
        pipeline.trim();
    }
    assert_eq!(retained_bytes(&pipeline), one_store_bytes * 2);
    drop(first_store);
    pipeline.trim();
    assert_eq!(
        retained_bytes(&pipeline),
        one_store_bytes,
        "closed store retires bytes even while its widget, handle and owner survive"
    );

    // Replacements keep the handle, but change paint, canonical grid or clip.
    // Each output is independently compared with an uncached fallback.
    let mut previous_owner = b;
    for (index, paint) in [
        base.clone().with_opacity(0.5),
        base.clone(),
        base.clone()
            .with_visible(Rectangle::new(Point::new(2., 1.), Size::new(7., 6.))),
    ]
    .into_iter()
    .enumerate()
    {
        let owner = Arc::new(RecordingOwner::new(&cache));
        let changed = make(&paint, &owner, second_store.gradient_frame());
        let mut placed_shape = shape;
        if index == 1 {
            placed_shape.x += 0.25;
        }
        let before = crate::testing::gradient_raster_pixels();
        let bytes = capture(&changed, &mut pipeline, gpu, placed_shape);
        assert!(
            crate::testing::gradient_raster_pixels() > before,
            "paint/grid/clip mutation computes its own canonical fallback"
        );
        let mut independent = GradientPipeline::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
        let mut unleased = make(&paint, &owner, second_store.gradient_frame());
        unleased.recording = None;
        assert_eq!(
            bytes,
            capture(&unleased, &mut independent, gpu, placed_shape)
        );
        drop(independent);
        drop(previous_owner);
        for _ in 0..3 {
            second_store.begin_frame();
            pipeline.trim();
        }
        assert_eq!(
            pipeline.rasters.len(),
            1,
            "replaced source version retires old raster"
        );
        previous_owner = owner;
    }
    let bytes = retained_bytes(&pipeline);
    assert!(bytes > 0);
    drop(previous_owner);
    pipeline.trim();
    assert_eq!(
        retained_bytes(&pipeline),
        0,
        "stale handle cannot retain replaced bytes"
    );
    let live_owner = Arc::new(RecordingOwner::new(&cache));
    let stale_primitive = make(&base, &live_owner, second_store.gradient_frame());
    assert_eq!(
        capture(&stale_primitive, &mut pipeline, gpu, shape),
        reference
    );
    for _ in 0..3 {
        second_store.begin_frame();
        pipeline.trim();
    }
    assert!(retained_bytes(&pipeline) > 0);
    drop(widget);
    pipeline.trim();
    assert_eq!(
        retained_bytes(&pipeline),
        0,
        "widget drop retires raster bytes despite a live store, recording and stale primitive"
    );
    eprintln!(
        "recording retirement bytes: two_stores={} one_store={} final={}",
        one_store_bytes * 2,
        one_store_bytes,
        retained_bytes(&pipeline)
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn unchanged_gradient_share_survives_empty_segment_trims() {
    let renderer = headless();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let owner = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.));
    let mut pipeline = GradientPipeline::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    let shape = Rectangle::new(Point::new(0.25, 0.5), Size::new(12., 10.));
    let paint = linear_rounded_paint(shape);
    let primitive = fixture_primitive(&paint, shape, false, owner.gradient_frame());
    let viewport = Viewport::with_physical_size(Size::new(16, 16), 1.);
    let before = crate::testing::gradient_edge_work();
    primitive.prepare(&mut pipeline, &gpu.device, &gpu.queue, &shape, &viewport);
    let prepared = crate::testing::gradient_edge_work();
    assert!(
        prepared.1 > before.1,
        "fixture must compute the exact CPU share"
    );
    pipeline.trim(); // segment containing this gradient
    pipeline.trim(); // context-only/stock-only segment on the shared Engine
    primitive.prepare(&mut pipeline, &gpu.device, &gpu.queue, &shape, &viewport);
    assert_eq!(
        crate::testing::gradient_edge_work(),
        prepared,
        "one logical frame's unrelated segment trims must not recompute the same share"
    );
    let first = capture(&primitive, &mut pipeline, gpu, shape);
    pipeline.trim();
    owner.begin_frame();
    let second = capture(&primitive, &mut pipeline, gpu, shape);
    assert_eq!(
        second, first,
        "retained share must draw identical stored pixels"
    );
    assert_eq!(crate::testing::gradient_edge_work(), prepared);

    // Another top-level store can share this Engine/pipeline while its
    // independent clock advances at a different rate.
    let sibling = owner.fork_window();
    let other = fixture_primitive(&paint, shape, false, sibling.gradient_frame());
    pipeline.trim();
    assert_eq!(capture(&other, &mut pipeline, gpu, shape), first);
    assert_eq!(
        pipeline.shares.len(),
        2,
        "namespaces must remain independent"
    );
    owner.begin_frame();
    owner.begin_frame();
    pipeline.trim();
    assert_eq!(
        pipeline.shares.len(),
        1,
        "truly unused parent share is reclaimed"
    );
    let before_other = crate::testing::gradient_edge_work();
    assert_eq!(capture(&other, &mut pipeline, gpu, shape), first);
    assert_eq!(
        crate::testing::gradient_edge_work(),
        before_other,
        "another window's frame clock must not age this window's share"
    );
    drop(sibling);
    pipeline.trim();
    assert!(
        pipeline.shares.is_empty(),
        "weak clock releases closed-store entries even with retained primitives"
    );

    // The same lifecycle applies to exact CPU fallback rasters, not just
    // the shader's sparse exact-pixel shares.
    crate::testing::simulate_gradient_store_limit(Some(0));
    let raster = fixture_primitive(&paint, shape, false, owner.gradient_frame());
    crate::testing::simulate_gradient_store_limit(None);
    pipeline.trim();
    let a = capture(&raster, &mut pipeline, gpu, shape);
    let pixels = crate::testing::gradient_raster_pixels();
    assert!(!pipeline.rasters.is_empty());
    pipeline.trim();
    pipeline.trim();
    let b = capture(&raster, &mut pipeline, gpu, shape);
    assert_eq!(a, b);
    assert_eq!(pixels, crate::testing::gradient_raster_pixels());
    drop(owner);
    pipeline.trim();
    assert!(pipeline.rasters.is_empty());
}

fn capture(
    primitive: &GradientPrimitive,
    pipeline: &mut GradientPipeline,
    gpu: &crate::record::GpuContext,
    shape: Rectangle,
) -> Vec<u8> {
    capture_over(
        primitive,
        pipeline,
        gpu,
        shape,
        &[0; 1024],
        Rectangle {
            x: 0,
            y: 0,
            width: 16,
            height: 16,
        },
    )
}

fn capture_over(
    primitive: &GradientPrimitive,
    pipeline: &mut GradientPipeline,
    gpu: &crate::record::GpuContext,
    shape: Rectangle,
    background: &[u8],
    clip: Rectangle<u32>,
) -> Vec<u8> {
    let size = Size::new(16, 16);
    primitive.prepare(
        pipeline,
        &gpu.device,
        &gpu.queue,
        &shape,
        &Viewport::with_physical_size(size, 1.),
    );
    let target = crate::stored_view::StoredView::create(
        &gpu.device,
        &wgpu::TextureDescriptor {
            label: Some("gradient lifetime bytes"),
            size: wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: pipeline.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
    );
    gpu.queue.write_texture(
        target.render().texture().as_image_copy(),
        background,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(64),
            rows_per_image: None,
        },
        target.render().texture().size(),
    );
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    primitive.render(pipeline, &mut encoder, target.render(), &clip);
    gpu.queue.submit([encoder.finish()]);
    crate::renderer::read_back(gpu, target.render(), size)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn recording_renderer_uses_parent_gradient_clock() {
    use crate::GradientRenderer as _;
    use iced_core::Renderer as _;
    let renderer = headless();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = Arc::new(crate::record::WgpuCacheStore::new(
        gpu.clone(),
        Font::DEFAULT,
        Pixels(16.),
    ));
    let size = Size::new(16, 16);
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(16., 16.));
    let paint = linear_paint(bounds).with_corners(super::super::Corners::from(3.));
    let cache = crate::TextureCache::new();
    let gradient_cache = crate::GradientCache::default();
    // Deterministic CPU fallback while still using the real nested-renderer
    // recording path; no pipeline-build timing premise.
    crate::testing::simulate_gradient_store_limit(Some(0));
    let record = || {
        cache.invalidate();
        let outcome = store.record(&cache, size, 1., |inner, _| {
            let mut nested = crate::renderer::WgpuRenderer::new(inner, Arc::clone(&store), 1.);
            nested.reset(bounds);
            nested.draw_gradient(&paint, &gradient_cache);
            nested
        });
        assert_eq!(outcome, crate::record::Record::Fresh);
        store.texture_bytes(cache.id()).unwrap().1
    };
    let before = crate::testing::gradient_raster_pixels();
    let first = record();
    let computed = crate::testing::gradient_raster_pixels();
    assert!(computed > before);
    let frame = store.frame();
    let empty = crate::TextureCache::new();
    for _ in 0..3 {
        empty.invalidate();
        let outcome = store.record(&empty, size, 1., |mut stock, _| {
            stock.reset(bounds);
            stock
        });
        assert_eq!(outcome, crate::record::Record::Fresh);
    }
    assert_eq!(
        store.frame(),
        frame,
        "recording does not invent a window frame"
    );
    assert_eq!(record(), first);
    assert_eq!(
        crate::testing::gradient_raster_pixels(),
        computed,
        "temporary recording renderer drops and raw-stock trims must retain the parent's raster"
    );
    store.begin_frame();
    assert_eq!(record(), first);
    assert_eq!(crate::testing::gradient_raster_pixels(), computed);
    crate::testing::simulate_gradient_store_limit(None);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn actual_recording_refreshes_fallback_owner_before_replacing_source() {
    use crate::{GradientRenderer as _, TextureRenderer as _};
    use iced_core::Renderer as _;
    let renderer = headless();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = Arc::new(crate::record::WgpuCacheStore::new(
        gpu.clone(),
        Font::DEFAULT,
        Pixels(16.),
    ));
    let size = Size::new(16, 16);
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(16., 16.));
    let paint = linear_paint(bounds);
    let widget = crate::GradientCache::default();
    let alias = widget.clone();
    let a = crate::TextureCache::new();
    let b = crate::TextureCache::new();
    let container = crate::TextureCache::new();
    let _reset = Reset;
    crate::testing::simulate_gradient_store_limit(Some(0));
    let record = |cache: &crate::TextureCache, widget: &crate::GradientCache| {
        cache.invalidate();
        container.invalidate();
        let outer = store.record(&container, size, 1., |inner, _| {
            let mut renderer = crate::renderer::WgpuRenderer::new(inner, Arc::clone(&store), 1.);
            renderer.reset(bounds);
            assert_eq!(
                renderer.record(cache, size, 1., |nested| {
                    nested.draw_gradient(&paint, widget);
                }),
                crate::record::Record::Fresh
            );
            renderer
        });
        assert_eq!(outer, crate::record::Record::Fresh);
        store.texture_bytes(cache.id()).unwrap().1
    };
    let first = record(&a, &widget);
    let old_owner = {
        let kept = widget.retained_rasters.lock().unwrap();
        assert_eq!(
            kept.entries.len(),
            1,
            "first record captures its owner immediately"
        );
        assert!(
            kept.entries[0].lease.live(),
            "stored texture owns the recording version"
        );
        kept.entries[0].lease.recording.clone()
    };
    assert_eq!(record(&b, &alias), first);
    let computed = crate::testing::gradient_raster_pixels();
    assert_eq!(widget.retained_rasters.lock().unwrap().entries.len(), 2);
    for _ in 0..12 {
        store.begin_frame();
    }
    assert_eq!(record(&a, &widget), first);
    assert!(
        old_owner.upgrade().is_none(),
        "replacement drops prior source owner"
    );
    assert_eq!(
        crate::testing::gradient_raster_pixels(),
        computed,
        "actual recording constructor carries the fallback lease across skipped frames"
    );
    for _ in 0..12 {
        store.begin_frame();
    }
    assert_eq!(record(&b, &alias), first);
    assert_eq!(
        crate::testing::gradient_raster_pixels(),
        computed,
        "cloned widget's second live source keeps its independent lease"
    );
    assert!(
        widget
            .retained_rasters
            .lock()
            .unwrap()
            .entries
            .iter()
            .all(|e| e.lease.live())
    );
    drop(store);
    assert!(
        widget
            .retained_rasters
            .lock()
            .unwrap()
            .entries
            .iter()
            .all(|e| !e.lease.live()),
        "recorded version owner does not survive store closure"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn interactive_software_adapter_blends_the_retained_raster_exactly() {
    let renderer = headless();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));
    let shape = Rectangle::new(Point::new(0.25, 0.75), Size::new(15.0, 14.0));
    let original = iced_animate::gradient::Gradient::linear(Degrees(27.0))
        .stop(Color::from_rgba(0.9, 0.3, 0.8, 0.65))
        .stop(Color::from_rgba(0.2, 0.8, 0.6, 0.1))
        .resolve_for(shape.size(), iced_animate::gradient::Encoding::Linear)
        .unwrap();
    let paint = GradientPaint::new(Arc::new(original), shape)
        .with_corners(super::super::Corners::from(3.5));
    let background: Vec<u8> = (0..256u32)
        .flat_map(|i| [i as u8, (i * 29) as u8, (i * 11) as u8, (i * 37) as u8])
        .collect();
    let clip = Rectangle {
        x: 2,
        y: 1,
        width: 11,
        height: 12,
    };
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let mut reference = fixture_primitive(&paint, shape, false, store.gradient_frame());
        reference.settings.gradient_store_limit = Some(0);
        reference.settings.gradient_fallback_tile = Some(6);
        let mut original = GradientPipeline::new(&gpu.device, &gpu.queue, format);
        let expected = capture_over(&reference, &mut original, gpu, shape, &background, clip);
        let mut native = fixture_primitive(&paint, shape, true, store.gradient_frame());
        native.mode = GradientMode::Raster;
        native.settings.gradient_fallback_tile = Some(6);
        let mut pipeline = GradientPipeline::new(&gpu.device, &gpu.queue, format);
        for _ in 0..2 {
            assert_eq!(
                capture_over(&native, &mut pipeline, gpu, shape, &background, clip),
                expected
            );
            assert!(pipeline.compute.get().is_some());
            assert!(pipeline.blit.get().is_none());
            assert!(pipeline.shaded.is_none());
            assert!(native.waiting.lock().unwrap().is_none());
            pipeline.trim();
        }
    }
}

#[test]
#[ignore = "needs the llvmpipe adapter"]
fn raster_blend_matches_the_unorm_alpha_at_rounding_boundaries() {
    let renderer = headless();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    if !gpu.is_lavapipe {
        return;
    }
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));
    let shape = Rectangle::with_size(Size::new(16.0, 16.0));
    let clip = Rectangle {
        x: 0,
        y: 0,
        width: 16,
        height: 16,
    };
    let mut reference = GradientPipeline::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    let mut compute = GradientPipeline::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    // Each (alpha, source colour, destination colour) distinguishes the
    // fixed-point conversions of a float division by 255 and a normalised
    // texture read. The two differ by a stored colour level on these inputs.
    for (alpha, source, under) in [
        (52u8, 15u8, 189u8),
        (54, 44, 240),
        (193, 136, 174),
        (219, 44, 191),
        (249, 97, 144),
    ] {
        let opacity = f32::from(alpha) / 255.0;
        let value = iced_animate::gradient::paint::srgb_decoded()[usize::from(source)] / opacity;
        let color = Color::from_linear_rgba(value, value, value, opacity);
        let resolved = iced_animate::gradient::Gradient::linear(Degrees(0.0))
            .stop(color)
            .resolve_for(shape.size(), iced_animate::gradient::Encoding::Linear)
            .unwrap();
        let paint = GradientPaint::new(Arc::new(resolved), shape);
        let mut placed = paint.device(1.0, [0.0; 2]).unwrap();
        placed.storage = storage_of(crate::CACHE_FORMAT);
        assert_eq!(
            placed.shade(paint.terms(), 0, 0),
            [source, source, source, alpha]
        );
        let background = [under, under, under, 255].repeat(256);
        let mut blit = fixture_primitive(&paint, shape, false, store.gradient_frame());
        blit.settings.gradient_store_limit = Some(0);
        let mut raster = fixture_primitive(&paint, shape, true, store.gradient_frame());
        raster.mode = GradientMode::Raster;
        let expected = capture_over(&blit, &mut reference, gpu, shape, &background, clip);
        let result = capture_over(&raster, &mut compute, gpu, shape, &background, clip);
        assert_eq!(
            result[0], expected[0],
            "alpha {alpha}, colour {source} over {under}"
        );
        reference.trim();
        compute.trim();
    }
}

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        crate::testing::simulate_gradient_store_limit(None);
    }
}

fn headless() -> crate::Renderer {
    iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
        Font::DEFAULT,
        Pixels(16.),
        Some("wgpu"),
    ))
    .expect("GPU adapter")
}

fn fixture_primitive(
    paint: &GradientPaint,
    shape: Rectangle,
    cached: bool,
    frame: FrameClock,
) -> GradientPrimitive {
    GradientPrimitive::new(
        paint,
        shape,
        if cached {
            GradientMode::Background
        } else {
            GradientMode::Immediate
        },
        Arc::new(std::sync::Mutex::new(None)),
        frame,
    )
}

fn linear_rounded_paint(shape: Rectangle) -> GradientPaint {
    let resolved = iced_animate::gradient::Gradient::linear(Degrees(35.))
        .stop(Color::BLACK)
        .stop(Color::WHITE)
        .resolve_for(shape.size(), iced_animate::gradient::Encoding::Linear)
        .unwrap();
    GradientPaint::new(Arc::new(resolved), shape).with_corners(super::super::Corners::from(3.))
}

fn linear_paint(shape: Rectangle) -> GradientPaint {
    let gradient = iced_animate::gradient::Gradient::linear(Degrees(35.))
        .stop(Color::BLACK)
        .stop(Color::WHITE)
        .resolve(shape.size())
        .unwrap();
    GradientPaint::new(Arc::new(gradient), shape)
}
