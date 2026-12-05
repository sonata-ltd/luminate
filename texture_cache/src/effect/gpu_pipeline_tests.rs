//! Resource construction and exact selected/general filter controls.
use super::*;
use iced_core::{Font, Pixels, renderer::Headless};

#[test]
fn mirrored_matrix_plans_one_full_bounded_input_per_output_window() {
    use iced_animate::filter::{Filter, FilterList};

    let mirror = TexelRect::new(0, 0, 152, 24);
    let target = TexelRect::new(58, 0, 122, 24);
    let job = |filter| {
        let plan = Arc::new(FilterList::new([filter]).plan(1.));
        FilterJob::new(plan, (-2, 0), Size::new(156, 24), 1., None)
            .with_anchor((14, 13))
            .with_mirror(mirror)
    };
    let matrix = job(Filter::Brightness(0.5));
    assert!(
        matches!(matrix.plan().passes(), [Pass::Matrix(_)]),
        "the bounded control reaches an authored pointwise Matrix pass"
    );
    let bounded = matrix.output_window(target).expect("bounded output window");
    let needed = FilterPipelines::required_input(mirror, &bounded);
    assert_eq!(needed, matrix.in_lattice(target));
    assert_eq!(width(needed), 64, "the complete width-64 input fits");
    let outside = matrix
        .output_window(TexelRect::new(-2, 0, 62, 24))
        .expect("window crossing the mirror's left edge");
    assert_eq!(
        FilterPipelines::required_input(mirror, &outside),
        matrix.in_lattice(mirror),
    );
    let blur = job(Filter::Blur(iced_animate::values::Length::px(2.5)));
    let bounded_blur = blur.output_window(target).expect("bounded blur output");
    assert_eq!(
        FilterPipelines::required_input(mirror, &bounded_blur),
        blur.in_lattice(mirror),
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn unused_filter_passes_are_not_constructed() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    assert_eq!(
        pipelines.constructed(),
        0,
        "creating a store must not compile unused filter passes"
    );
    let first = pipelines.pipeline(&gpu.device, 0);
    assert_eq!(pipelines.constructed(), 1);
    assert!(std::ptr::eq(first, pipelines.pipeline(&gpu.device, 0)));
    pipelines.pipeline(&gpu.device, 7);
    assert_eq!(pipelines.constructed(), 2);
    assert!(
        pipelines.passes[1..7]
            .iter()
            .all(|pass| pass.get().is_none())
    );
    pipelines.pipeline(&gpu.device, 1);
    assert_eq!(pipelines.constructed(), 3);
    assert!(pipelines.passes[8].get().is_none());
    let native = pipelines.pipeline(&gpu.device, 8);
    assert_eq!(pipelines.constructed(), 4);
    assert!(std::ptr::eq(native, pipelines.pipeline(&gpu.device, 8)));
}

#[test]
#[ignore = "needs a GPU adapter"]
fn mirrored_mean_bounds_the_actual_1080p_draw_work() {
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::values::Length;
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    let plan = FilterList::new([Filter::Blur(Length::px(5000.))]).plan(1.);
    let [Pass::Blur(blur)] = plan.passes() else {
        panic!("expected a blur");
    };
    let mut run = Run::new(&pipelines, &gpu.device, &gpu.queue, "1080p mean");
    let bounds = TexelRect::new(-19, 23, 1901, 1103);
    let source = run.blank(bounds);
    let out = run.mirrored(source, blur.x(), blur.y());
    assert_eq!(out.rect, bounds);
    // Inspect the actual cold pipeline draws before submission, so a
    // regression cannot execute the original 6,220,800,000 texture reads.
    let targets: Vec<_> = run
        .pending
        .iter()
        .map(|draw| {
            assert!(draw.draw);
            let target = draw.target.texture();
            (draw.entry, target.width(), target.height())
        })
        .collect();
    assert_eq!(targets, [(6, 1, 1080), (6, 1, 1), (BROADCAST, 1920, 1080)]);
    // Each line fragment reads its axis length; each broadcast reads once.
    let samples: u64 = targets
        .iter()
        .zip([1920, 1080, 1])
        .map(|(&(_, w, h), count)| u64::from(w) * u64::from(h) * count)
        .sum();
    assert_eq!(samples, 4_148_280);
    // The broadcast reuses the full-size source once both means are drawn.
    assert_eq!(run.peak_texture_bytes, 16 * (1920 * 1080 + 1080 + 1));
    run.submit();
}

#[test]
#[ignore = "needs a GPU adapter"]
fn short_direct_taps_match_every_tail_and_the_general_boundary() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    let source = pipelines.intermediate(&gpu.device, TexelRect::new(0, 0, 33, 1));
    let mut random = 0x4a38_117d_u32;
    let mut next = || {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f32::from((random >> 16) as u16) / f32::from(u16::MAX)
    };
    let pixels: [[f32; 4]; 33] = std::array::from_fn(|_| std::array::from_fn(|_| next()));
    let weights: [f32; 33] = std::array::from_fn(|_| next());
    gpu.queue.write_texture(
        source.texture.as_image_copy(),
        bytemuck::cast_slice(&pixels),
        wgpu::TexelCopyBufferLayout::default(),
        source.texture.size(),
    );
    let mut expected = iced_animate::filter::Pairwise::new();
    for count in 0..=SHORT_TAP_LIMIT + 1 {
        let n = count as usize;
        if n > 0 {
            expected.push(pixels[n - 1].map(|v| weights[n - 1] * v));
        }
        let mut run = Run::new(&pipelines, &gpu.device, &gpu.queue, "direct tap tails");
        let out = run.tex(TexelRect::new(0, 0, 1, 1));
        run.draw(
            2,
            &out,
            &source.view,
            None,
            &weights[..n],
            Params {
                count,
                ..Params::default()
            },
        );
        let (actual, _) = run.read_back(&out);
        assert_eq!(
            actual[0].map(f32::to_bits),
            expected.total().map(f32::to_bits),
            "{count} terms"
        );
    }
    assert!(pipelines.passes[SHORT_TAPS].get().is_some());
    assert!(pipelines.passes[2].get().is_some());
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(
    clippy::too_many_lines,
    reason = "selected, general and independent CPU paths share a single filter fixture"
)]
fn selected_filter_passes_match_general_and_executor_exactly() {
    use iced_animate::filter::{DropShadow, Filter, FilterList, Image};
    use iced_animate::values::Length;
    use iced_core::{Color, Degrees, Vector};
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let blur = |sigma| Filter::Blur(Length::px(sigma));
    let cases = [
        (vec![], false),
        // Source alpha 1 lands immediately below, at, and above the first
        // half-byte threshold, including unmasked interior pixels.
        (vec![Filter::Opacity(0.5_f32.next_down())], false),
        (vec![Filter::Opacity(0.5)], false),
        (vec![Filter::Opacity(0.5_f32.next_up())], false),
        (
            vec![Filter::HueRotate(Degrees(90.)), Filter::Saturate(3.)],
            false,
        ),
        (vec![blur(2.5)], false),
        (vec![blur(13.), Filter::Brightness(30.)], false),
        (vec![blur(40.)], false),
        (vec![Filter::Brightness(0.5), Filter::Contrast(1.5)], true),
        (
            vec![Filter::DropShadow(
                DropShadow::new(Vector::new(3.3, -2.1), Color::from_rgba(0., 0., 1., 0.6))
                    .with_blur(Length::px(4.)),
            )],
            false,
        ),
        (vec![blur(4.)], true),
        (vec![blur(10.)], true),
        (vec![blur(25.)], true),
        (vec![blur(300.)], true),
    ];
    let source_size = Size::new(24, 20);
    let mut input = Image::new(TexelRect::new(0, 0, 24, 20));
    let mut bytes = Vec::new();
    for y in 0..20 {
        for x in 0..24 {
            let alpha = [0u8, 1, 3, 64, 128, 255][(x + y) % 6];
            let pixel = [
                ((x * 17 + y * 31) % 256) as u8,
                ((x * 11 + y * 7) % 256) as u8,
                ((x * 13 + y * 19) % 256) as u8,
                alpha,
            ];
            // These stored bytes are valid for both sRGB storage and UNORM.
            bytes.extend_from_slice(&[
                pixel[0].min(alpha),
                pixel[1].min(alpha),
                pixel[2].min(alpha),
                alpha,
            ]);
            let a = f32::from(alpha) / 255.;
            input.set(
                i64::try_from(x).unwrap(),
                i64::try_from(y).unwrap(),
                [
                    f32::from(pixel[0]) / 255. * a,
                    f32::from(pixel[1]) / 255. * a,
                    f32::from(pixel[2]) / 255. * a,
                    a,
                ],
            );
        }
    }
    for (format_index, format) in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
    ]
    .into_iter()
    .enumerate()
    {
        let selected = FilterPipelines::new(&gpu.device, &gpu.queue, format);
        let mut general = FilterPipelines::new(&gpu.device, &gpu.queue, format);
        general.general = true;
        let source = crate::stored_view::StoredView::create(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("filter selected/general source"),
                size: wgpu::Extent3d {
                    width: source_size.width,
                    height: source_size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        );
        gpu.queue.write_texture(
            source.render().texture().as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(source_size.width * 4),
                rows_per_image: None,
            },
            source.render().texture().size(),
        );
        let view = source.render();
        for (case, (filters, mirrored)) in cases.iter().enumerate() {
            let plan = FilterList::new(filters.clone()).plan(1.);
            let mirror = mirrored.then_some(TexelRect::new(2, 1, 21, 17));
            let output = if matches!(
                filters.as_slice(),
                [Filter::Brightness(_), Filter::Contrast(_)]
            ) {
                TexelRect::new(3, 2, 19, 16)
            } else {
                mirror.unwrap_or(TexelRect::new(-3, -2, 27, 22))
            };
            if format_index == 0 {
                let expected = if let Some(mirror) = mirror {
                    plan.run_mirrored(&input, mirror)
                } else {
                    plan.run(&input, output)
                };
                let a = selected.run_f32(&gpu.device, &gpu.queue, &plan, &input, output, mirror);
                let b = general.run_f32(&gpu.device, &gpu.queue, &plan, &input, output, mirror);
                for y in output.y0..output.y1 {
                    for x in output.x0..output.x1 {
                        assert_eq!(
                            a.at(x, y).map(f32::to_bits),
                            b.at(x, y).map(f32::to_bits),
                            "general f32 case={case} pixel={x},{y}"
                        );
                        assert_eq!(
                            a.at(x, y).map(f32::to_bits),
                            expected.at(x, y).map(f32::to_bits),
                            "executor f32 case={case} pixel={x},{y}"
                        );
                    }
                }
            }
            let size = Size::new(
                (output.x1 - output.x0) as u32,
                (output.y1 - output.y0) as u32,
            );
            let mut job = FilterJob::new(
                Arc::new(plan),
                (output.x0, output.y0),
                size,
                1.,
                Some(super::super::CornerMask::new(
                    [0.25, 0.75, 23.75, 19.5],
                    [2., 3., 1., 4.],
                )),
            );
            if let Some(mirror) = mirror {
                job = job.with_mirror(mirror);
            }
            let a = selected.run(&gpu.device, &gpu.queue, view, source_size, &job, None);
            let b = general.run(&gpu.device, &gpu.queue, view, source_size, &job, None);
            let native = selected.run_stored_read(
                &gpu.device,
                &gpu.queue,
                source.read(),
                source_size,
                &job,
                None,
            );
            let native = crate::renderer::read_back(gpu, native.render(), size);
            let a = crate::renderer::read_back(gpu, &a, size);
            let b = crate::renderer::read_back(gpu, &b, size);
            assert!(
                a == b,
                "stored bytes format={format:?} case={case}, first={:?}",
                a.iter().zip(&b).position(|(a, b)| a != b)
            );
            assert_eq!(native, b, "native/general format={format:?} case={case}");
            if format == crate::CACHE_FORMAT && !mirrored {
                assert_eq!(
                    super::super::run_native_image(&bytes, source_size, &job),
                    b,
                    "lavapipe cache filter case={case}",
                );
            }
        }
        assert_eq!(
            selected.constructed(),
            if format.is_srgb() { 12 } else { 11 },
            "all pass kinds must have been exercised"
        );
        assert_eq!(general.constructed(), 8);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(
    clippy::too_many_lines,
    reason = "format and alpha cases share the native, legacy and bounded fallback comparison"
)]
fn native_filter_load_matches_every_byte_alpha_and_bounded_fallback() {
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::values::Length;
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let selected = FilterPipelines::new(&gpu.device, &gpu.queue, format);
        let mut general = FilterPipelines::new(&gpu.device, &gpu.queue, format);
        general.general = true;
        let source = crate::stored_view::StoredView::create(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("exhaustive native filter load"),
                size: wgpu::Extent3d {
                    width: 256,
                    height: 256,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        );
        let bgra = format == wgpu::TextureFormat::Bgra8UnormSrgb;
        let pixel = |b: u8, a: u8| [b, 255 - b, b.wrapping_mul(37), a];
        let mut bytes = Vec::with_capacity(256 * 256 * 4);
        let mut expected = Vec::with_capacity(256 * 256 * 4);
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let mut p = pixel(b, a);
                let mut stored = super::super::boundary::store(super::super::boundary::load(p));
                if bgra {
                    p.swap(0, 2);
                    stored.swap(0, 2);
                }
                bytes.extend_from_slice(&p);
                expected.extend_from_slice(&stored);
            }
        }
        gpu.queue.write_texture(
            source.render().texture().as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1024),
                rows_per_image: None,
            },
            source.render().texture().size(),
        );
        let job = FilterJob::new(
            Arc::new(FilterList::new(vec![]).plan(1.)),
            (0, 0),
            Size::new(256, 256),
            1.,
            None,
        );
        if format == crate::CACHE_FORMAT {
            assert_eq!(
                super::super::run_native_image(&bytes, job.size(), &job),
                expected,
                "all native cache bytes at every alpha"
            );
        }
        let rect = TexelRect::new(0, 0, 256, 256);
        let mut reference = Run::new(
            &general,
            &gpu.device,
            &gpu.queue,
            "legacy exhaustive filter load",
        );
        let loaded = reference.load(source.render(), false, &job, rect, rect);
        let (reference, stride) = reference.read_back(&loaded);
        for encoded in [false, true] {
            let (view, _) = if encoded {
                source.read()
            } else {
                crate::stored_view::ReadView::decoded(source.render().clone())
            }
            .into_parts();
            let mut run = Run::new(
                &selected,
                &gpu.device,
                &gpu.queue,
                "selected exhaustive filter load",
            );
            let loaded = run.load(&view, encoded, &job, rect, rect);
            let (actual, row) = run.read_back(&loaded);
            for a in 0..=255u8 {
                for b in 0..=255u8 {
                    let actual = actual[usize::from(a) * row + usize::from(b)].map(f32::to_bits);
                    assert_eq!(
                        actual,
                        reference[usize::from(a) * stride + usize::from(b)].map(f32::to_bits),
                        "legacy {format:?} native={encoded} b={b} a={a}"
                    );
                    assert_eq!(
                        actual,
                        super::super::boundary::load(pixel(b, a)).map(f32::to_bits),
                        "CPU {format:?} native={encoded} b={b} a={a}"
                    );
                }
            }
        }
        let out = selected.run_stored_read(
            &gpu.device,
            &gpu.queue,
            source.read(),
            Size::new(256, 256),
            &job,
            None,
        );
        assert_eq!(
            crate::renderer::read_back(gpu, out.render(), job.size()),
            expected,
            "all stored codes {format:?}"
        );

        // The same read capability must survive a rejected GPU intermediate
        // and every bounded load used by the exact executor fallback.
        let job = FilterJob::new(
            Arc::new(FilterList::new(vec![Filter::Blur(Length::px(13.))]).plan(1.)),
            (0, 0),
            Size::new(8, 8),
            1.,
            Some(super::super::CornerMask::new(
                [0.25, 0.5, 7.75, 7.5],
                [2., 1., 3., 2.],
            )),
        );
        crate::testing::simulate_max_texture_size(Some(16));
        let native = selected.run_stored_read(
            &gpu.device,
            &gpu.queue,
            source.read(),
            Size::new(8, 8),
            &job,
            None,
        );
        let legacy = general.run(
            &gpu.device,
            &gpu.queue,
            source.render(),
            Size::new(8, 8),
            &job,
            None,
        );
        crate::testing::simulate_max_texture_size(None);
        assert_eq!(
            crate::renderer::read_back(gpu, native.render(), job.size()),
            crate::renderer::read_back(gpu, &legacy, job.size()),
            "bounded fallback {format:?}"
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn interactive_layer_preserves_stored_alpha_and_inflight_versions() {
    use iced_animate::filter::{Filter, FilterList};
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.));
    let size = Size::new(4, 1);
    let source = store
        .import_transfer_image(&crate::TransferImage {
            size,
            scale: 1.,
            encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
            bytes: Arc::from([0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 17, 0, 0, 0, 255]),
        })
        .unwrap();
    let target = crate::TextureCache::new();
    let opacity_job = |amount| {
        FilterJob::new(
            Arc::new(FilterList::new([Filter::Opacity(amount)]).plan(1.)),
            (0, 0),
            size,
            1.,
            None,
        )
    };
    let readbacks = crate::testing::synchronous_readbacks();
    assert!(store.filter(&source, &target, &opacity_job(0.5_f32.next_down())));
    assert_eq!(
        crate::testing::synchronous_readbacks() - readbacks,
        u64::from(gpu.is_lavapipe)
    );
    let first = store.view(target.id()).unwrap();
    assert!(store.filter(&source, &target, &opacity_job(0.5)));
    let second = store.view(target.id()).unwrap();
    let alphas = |view| {
        crate::renderer::read_back(gpu, view, size)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[3])
            .collect::<Vec<_>>()
    };
    assert_eq!(alphas(&first)[0], 0);
    assert_eq!(alphas(&second), [1, 2, 9, 128]);
    // A second stored layer reads the rounded alpha from the first layer.
    let final_target = crate::TextureCache::new();
    assert!(store.filter(&target, &final_target, &opacity_job(0.5)));
    assert_eq!(
        alphas(&store.view(final_target.id()).unwrap()),
        [1, 1, 5, 64]
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn filter_chain_reuses_resident_intermediates() {
    use iced_animate::filter::{DropShadow, Filter, FilterList, Image};
    use iced_animate::values::Length;
    use iced_core::{Color, Vector};

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let rect = TexelRect::new(0, 0, 32, 16);
    let mut input = Image::new(rect);
    for y in 0..16 {
        for x in 0..32 {
            let v = ((17 * x + 31 * y) % 127) as f32 / 128.;
            input.set(x, y, [v, 0.5 * v, 0., v]);
        }
    }
    for (count, shadow) in [(1, false), (10, false), (40, false), (10, true)] {
        let filters = (0..count).map(|i| {
            if shadow && i % 2 == 0 {
                Filter::DropShadow(
                    DropShadow::new(Vector::new(1., -1.), Color::BLACK).with_blur(Length::px(1.)),
                )
            } else {
                Filter::Blur(Length::px(1.))
            }
        });
        let plan = FilterList::new(filters).plan(1.);
        let expected = plan.run_mirrored(&input, rect);
        let needed = domains(&plan, rect, rect, Some(rect));
        let pipelines = FilterPipelines::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
        for _ in 0..2 {
            let mut run = Run::new(&pipelines, &gpu.device, &gpu.queue, "chain residency");
            let first = run.tex(rect);
            gpu.queue.write_texture(
                first.texture.as_image_copy(),
                bytemuck::cast_slice(input.texels()),
                wgpu::TexelCopyBufferLayout {
                    bytes_per_row: Some(32 * 16),
                    ..Default::default()
                },
                first.texture.size(),
            );
            let last = run.passes(&plan, &needed, true, first);
            let bytes = run.peak_texture_bytes;
            let slots = if shadow { 3 } else { 2 };
            assert_eq!(bytes, slots * 32 * 16 * 16, "{count} filters");
            assert!(run.used_buffers.len() <= 2 * BATCH_DRAWS);
            let (actual, stride) = run.read_back(&last);
            for y in 0..16 {
                assert_eq!(
                    &actual[y * stride..y * stride + 32],
                    &expected.texels()[y * 32..(y + 1) * 32]
                );
            }
            // The shared pool holds every physical texture after submit. A
            // second run of this shape must not accumulate a second set.
            assert_eq!(pipelines.pools().textures.len() as u64, slots);
        }
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn filter_pressure_batches_preserve_other_runs_and_retry() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    let new_run = || Run::new(&pipelines, &gpu.device, &gpu.queue, "pressure");
    let row = |w| TexelRect::new(0, 0, w, 1);
    let input = [0.25_f32, 0.125, 0., 0.5];
    let parked = {
        let mut run = new_run();
        let source = run.tex(row(32));
        gpu.queue.write_texture(
            source.texture.as_image_copy(),
            bytemuck::cast_slice(&[[0.75_f32; 4]; 32]),
            wgpu::TexelCopyBufferLayout::default(),
            source.texture.size(),
        );
        (run, source)
    };
    for abandon in [true, false] {
        let mut run = new_run();
        // All 17 distinct shapes together would occupy 6,528 bytes.
        run.texture_budget = 2 * 32 * 16;
        let mut current = run.tex(row(32));
        gpu.queue.write_texture(
            current.texture.as_image_copy(),
            bytemuck::cast_slice(&[input; 32]),
            wgpu::TexelCopyBufferLayout::default(),
            current.texture.size(),
        );
        for w in (16..32).rev() {
            let out = run.tex(row(w));
            run.draw(1, &out, &current.view, None, &[], Params::default());
            current = out;
        }
        assert!(run.peak_texture_bytes <= run.texture_budget);
        if abandon {
            run.limit = 1;
            drop(run.tex(row(2)));
            assert!(run.oversize);
            run.abandon();
        } else {
            let (actual, _) = run.read_back(&current);
            assert_eq!(&actual[..16], &[input; 16]);
        }
    }
    let (actual, _) = parked.0.read_back(&parked.1);
    assert_eq!(&actual[..32], &[[0.75; 4]; 32]);
}
