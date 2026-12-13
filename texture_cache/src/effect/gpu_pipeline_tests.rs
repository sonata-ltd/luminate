//! Filter pipeline resource, single-channel shadow, bucketed pool, fallback,
//! and perceptual parity tests.
use super::*;
use iced_animate::filter::FilterList;
use iced_core::{Font, Pixels, renderer::Headless};

/// `list`'s plan at `scale`, uncached.
trait Planned {
    fn plan(&self, scale: f32) -> Plan;
}

impl Planned for FilterList {
    fn plan(&self, scale: f32) -> Plan {
        Plan::new(self, scale)
    }
}

fn to_half_bytes(texels: &[[f32; 4]]) -> Vec<u8> {
    encode_texels(HALF.rgba, texels)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn precise_plans_draw_into_full_float_intermediates() {
    use crate::effect::Image;
    use iced_animate::filter::Filter;
    use iced_animate::values::Length;

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );

    // A blur, then a contrast gain of 8: the half-float blur's rounding
    // (about 1/2048 at 0.5) would come out eight times larger.
    let list = FilterList::new([Filter::Blur(Length::px(3.0)), Filter::Contrast(8.0)]);
    let plan = Plan::new(&list, 1.0);
    assert!(
        plan.precise(),
        "a gain of 8 after a blur asks for full floats"
    );
    // Vulkan adapters render Rgba32Float; GL/GLES (downlevel: wgpu refuses
    // RENDER_ATTACHMENT on 32-bit float formats there) fall back to half
    // floats, where the gain is not compensated.
    let tolerance = if pipelines.full {
        assert_eq!(pipelines.formats(&plan), FULL);
        // GPU against the CPU executor: at most 2 levels (GPU against a
        // reference).
        2.0
    } else {
        assert_eq!(pipelines.formats(&plan), HALF);
        // Half-float fallback: 2^-11 at 0.5 times the gain of 8 is about
        // 1 level on top of the 2: within the cross-backend 8 levels.
        8.0
    };
    let rect = TexelRect::new(0, 0, 40, 24);
    let mut input = Image::new(rect);
    for y in 0..24 {
        for x in 0..40 {
            let v = 0.45 + 0.1 * (((7 * x + 3 * y) % 11) as f32 / 10.0);
            input.set(x, y, [v, v, v, 1.0]);
        }
    }
    let output = TexelRect::new(4, 4, 36, 20);
    let expected = plan.run(&input, output);
    let actual = pipelines.run_f32(&gpu.device, &gpu.queue, &plan, &input, output, None);
    let mut worst = 0.0_f32;
    for y in output.y0..output.y1 {
        for x in output.x0..output.x1 {
            for c in 0..4 {
                worst = worst.max((actual.at(x, y)[c] - expected.at(x, y)[c]).abs());
            }
        }
    }
    assert!(
        worst * 255.0 <= tolerance,
        "precise chain worst error {:.3} levels (full floats: {}, at most {tolerance})",
        worst * 255.0,
        pipelines.full
    );
}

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
        matrix.in_lattice(TexelRect::new(0, 0, 62, 24)),
        "a mirrored matrix clips its input domain to output ∩ mirror"
    );
    let blur = job(Filter::Blur(iced_animate::values::Length::px(2.5)));
    let bounded_blur = blur.output_window(target).expect("bounded blur output");
    let blur_needed = FilterPipelines::required_input(mirror, &bounded_blur);
    assert!(
        width(blur_needed) < width(blur.in_lattice(mirror)),
        "a mirrored blur over a sub-window keeps its input bounded to (target grown by reach) ∩ mirror, got {blur_needed:?}"
    );
    assert_eq!(
        blur_needed,
        crate::effect::run::mirrored_domains(
            blur.plan(),
            blur.in_lattice(mirror),
            blur.in_lattice(target),
        )[0],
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
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );
    assert_eq!(
        pipelines.constructed(),
        0,
        "creating a store must not compile unused filter passes"
    );
    let first = pipelines.pipeline(&gpu.device, PASS_LOAD, HALF);
    assert_eq!(pipelines.constructed(), 1);
    assert!(std::ptr::eq(
        first,
        pipelines.pipeline(&gpu.device, PASS_LOAD, HALF)
    ));
    pipelines.pipeline(&gpu.device, PASS_STORE, HALF);
    assert_eq!(pipelines.constructed(), 2);
    assert!(
        pipelines.passes[0][PASS_MATRIX..PASS_STORE]
            .iter()
            .all(|pass| pass.get().is_none())
    );
    pipelines.pipeline(&gpu.device, PASS_MATRIX, HALF);
    assert_eq!(pipelines.constructed(), 3);
    assert!(pipelines.passes[0][PASS_TAPS_R].get().is_none());
    let shadow_taps = pipelines.pipeline(&gpu.device, PASS_TAPS_R, HALF);
    assert_eq!(pipelines.constructed(), 4);
    assert!(std::ptr::eq(
        shadow_taps,
        pipelines.pipeline(&gpu.device, PASS_TAPS_R, HALF)
    ));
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
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );
    let plan = FilterList::new([Filter::Blur(Length::px(5000.))]).plan(1.);
    let [Pass::Blur(blur)] = plan.passes() else {
        panic!("expected a blur");
    };
    let mut run = Run::new(&pipelines, &gpu.device, &gpu.queue, "1080p mean", HALF);
    let bounds = TexelRect::new(-19, 23, 1901, 1103);
    let source = run.blank(bounds, HALF.rgba);
    let out = run.mirrored(source, blur.x(), blur.y(), bounds, bounds);
    assert_eq!(out.rect, bounds);
    let targets: Vec<_> = run
        .recorded_draws
        .iter()
        .map(|draw| (draw.entry, draw.logical_width, draw.logical_height))
        .collect();
    assert_eq!(
        targets,
        [
            (PASS_LINE, 1, 1080),
            (PASS_LINE, 1, 1),
            (PASS_BROADCAST, 1920, 1080)
        ]
    );
    let samples: u64 = targets
        .iter()
        .zip([1920, 1080, 1])
        .map(|(&(_, w, h), count)| u64::from(w) * u64::from(h) * count)
        .sum();
    assert_eq!(samples, 4_148_280);
    // Bucketed Rgba16Float (8 B/px): 2048x1280 source (reused for broadcast) + 1x1280 + 1x1.
    let limit = u32::try_from(run.limit).unwrap();
    let bw = u64::from(bucket_side(1920, limit));
    let bh = u64::from(bucket_side(1080, limit));
    assert_eq!(run.peak_texture_bytes, 8 * (bw * bh + bh + 1));
    run.submit();
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn single_channel_r16_shadow_blur_matches_executor() {
    use crate::effect::Image;
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    use iced_animate::values::Length;
    use iced_core::{Color, Vector};

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );

    let rect = TexelRect::new(0, 0, 48, 40);
    let mut input = Image::new(rect);
    for y in 0..40 {
        for x in 0..48 {
            let inside = (10..38).contains(&x) && (8..32).contains(&y);
            let a = if inside {
                0.25 + 0.75 * ((x + y) % 5) as f32 / 4.0
            } else {
                0.0
            };
            input.set(x, y, [0.8 * a, 0.3 * a, 0.1 * a, a]);
        }
    }

    for (label, offset, sigma, color) in [
        (
            "sharp shadow",
            Vector::new(4.0, -3.0),
            0.0_f32,
            Color::from_rgba(0.1, 0.2, 0.8, 0.75),
        ),
        (
            "small blur shadow",
            Vector::new(3.3, -2.1),
            3.5,
            Color::from_rgba(0.0, 0.0, 1.0, 0.6),
        ),
        (
            "reduced blur shadow",
            Vector::new(-6.25, 5.75),
            14.0,
            Color::from_rgba(0.2, 0.0, 0.5, 0.85),
        ),
    ] {
        let plan = FilterList::new([Filter::DropShadow(
            DropShadow::new(offset, color).with_blur(Length::px(sigma)),
        )])
        .plan(1.0);
        let output = TexelRect::new(-16, -16, 64, 56);
        let expected = plan.run(&input, output);

        // Verify the shadow pass uses R16Float intermediates directly.
        let needed = domains(&plan, rect, output, None);
        let mut run = Run::new(
            &pipelines,
            &gpu.device,
            &gpu.queue,
            "r16 shadow check",
            HALF,
        );
        let first = run.tex(needed[0], HALF.rgba);
        let mut init = Vec::with_capacity(width(needed[0]) as usize * height(needed[0]) as usize);
        for y in needed[0].y0..needed[0].y1 {
            for x in needed[0].x0..needed[0].x1 {
                init.push(input.at(x, y));
            }
        }
        let init_bytes = to_half_bytes(&init);
        gpu.queue.write_texture(
            first.texture.as_image_copy(),
            &init_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width(needed[0]) * 8),
                rows_per_image: Some(height(needed[0])),
            },
            wgpu::Extent3d {
                width: width(needed[0]),
                height: height(needed[0]),
                depth_or_array_layers: 1,
            },
        );
        let last = run.passes(&plan, &needed, None, first);
        let r16_draws = run
            .recorded_draws
            .iter()
            .filter(|d| d.format == HALF.r)
            .count();
        assert!(
            r16_draws >= 2,
            "{label}: shadow blur must execute on R16Float intermediates, saw {r16_draws}"
        );
        let (actual, stride) = run.read_back(&last);
        let mut worst = 0.0_f32;
        for y in output.y0..output.y1 {
            for x in output.x0..output.x1 {
                let got = if x >= last.rect.x0
                    && y >= last.rect.y0
                    && x < last.rect.x1
                    && y < last.rect.y1
                {
                    let at = usize::try_from(y - last.rect.y0).unwrap() * stride
                        + usize::try_from(x - last.rect.x0).unwrap();
                    actual[at]
                } else {
                    [0.0; 4]
                };
                let want = expected.at(x, y);
                for c in 0..4 {
                    worst = worst.max((got[c] - want[c]).abs());
                }
            }
        }
        // GPU against the executor: 1 level, inside the 2-level policy (a
        // shadow's one-channel blur stores few half floats).
        assert!(
            worst * 255.0 <= 1.0,
            "{label}: R16Float shadow worst error {:.4} steps (> 1 LSB)",
            worst * 255.0
        );
    }

    // Also test direct 1-channel separable_r16 readback accuracy.
    let plan = FilterList::new([Filter::Blur(Length::px(6.0))]).plan(1.0);
    let [Pass::Blur(blur)] = plan.passes() else {
        panic!("expected blur");
    };
    let mut run = Run::new(&pipelines, &gpu.device, &gpu.queue, "direct r16 blur", HALF);
    let src = run.tex(rect, HALF.rgba);
    let src_bytes = to_half_bytes(input.texels());
    gpu.queue.write_texture(
        src.texture.as_image_copy(),
        &src_bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(48 * 8),
            rows_per_image: Some(40),
        },
        wgpu::Extent3d {
            width: 48,
            height: 40,
            depth_or_array_layers: 1,
        },
    );
    let blurred_alpha = run.separable_r16(src, true, blur.x(), blur.y(), rect);
    assert_eq!(blurred_alpha.texture.format(), HALF.r);
    let (alpha_out, stride) = run.read_back_r16(&blurred_alpha);
    let expected = plan.run(&input, rect);
    let mut worst = 0.0_f32;
    for y in 0..40_u32 {
        for x in 0..48_u32 {
            let got = alpha_out[y as usize * stride + x as usize];
            let want = expected.at(i64::from(x), i64::from(y))[3];
            worst = worst.max((got - want).abs());
        }
    }
    // GPU against the executor: 1 level, inside the 2-level policy.
    assert!(
        worst * 255.0 <= 1.0,
        "direct separable_r16 worst error {:.4} steps",
        worst * 255.0
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn bucketed_pool_reuses_textures_across_varying_blur_sizes() {
    use crate::effect::Image;
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::values::Length;

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );

    // Smoothly animate both dimensions and blur radius across 24 frames within
    // one bucket band (130..180 -> bucket 192). The pool must reuse the same
    // few bucketed textures instead of allocating a fresh set per frame.
    let mut max_pooled_textures = 0_usize;
    for frame in 0..24_i64 {
        let side = 130 + 2 * frame;
        let rect = TexelRect::new(0, 0, side, side);
        let mut input = Image::new(rect);
        for y in 0..side {
            for x in 0..side {
                input.set(x, y, [0.5, 0.25, 0.125, 1.0]);
            }
        }
        let plan = FilterList::new([Filter::Blur(Length::px(1.5 + 0.1 * frame as f32))]).plan(1.0);
        let _ = pipelines.run_f32(&gpu.device, &gpu.queue, &plan, &input, rect, None);
        max_pooled_textures = max_pooled_textures.max(pipelines.pools().textures.len());
    }
    assert!(
        max_pooled_textures <= 4,
        "bucketed pool should reuse textures across 24 smooth frames, held {max_pooled_textures}"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn through_executor_refuses_oversized_target_without_oom_or_panic() {
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::values::Length;

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );
    let source = crate::stored_view::StoredView::create(
        &gpu.device,
        &wgpu::TextureDescriptor {
            label: Some("oversized target test source"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::CACHE_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
    );
    let hw_limit = gpu.device.limits().max_texture_dimension_2d;
    let oversized = Size::new(hw_limit + 1, 4);
    let plan = Arc::new(FilterList::new([Filter::Blur(Length::px(2.0))]).plan(1.0));
    let job = FilterJob::new(plan, (0, 0), oversized, 1.0, None);

    assert!(
        pipelines
            .run(
                &gpu.device,
                &gpu.queue,
                source.render(),
                Size::new(4, 4),
                &job,
                None,
            )
            .is_none(),
        "run must refuse target larger than hardware max_texture_dimension_2d"
    );
    assert!(
        pipelines
            .through_executor(
                &gpu.device,
                &gpu.queue,
                source.render(),
                TexelRect::new(0, 0, 4, 4),
                &job,
                None,
            )
            .is_none(),
        "through_executor must refuse oversized target cleanly without OOM or panic"
    );
    assert!(
        pipelines
            .run_stored_read(
                &gpu.device,
                &gpu.queue,
                &source.read(),
                Size::new(4, 4),
                &job,
                None,
            )
            .is_none(),
        "run_stored_read must refuse oversized target cleanly"
    );
    assert!(
        pipelines
            .run_streamed_stored(
                &gpu.device,
                &gpu.queue,
                TexelRect::new(0, 0, 4, 4),
                &job,
                |_, _| [0; 4],
            )
            .is_none(),
        "run_streamed_stored must refuse oversized target cleanly"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn filter_passes_match_executor_perceptually_across_formats() {
    use crate::effect::Image;
    use iced_animate::filter::{DropShadow, Filter, FilterList};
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
        (vec![Filter::Opacity(0.5)], false),
        (
            vec![Filter::HueRotate(Degrees(90.)), Filter::Saturate(3.)],
            false,
        ),
        (vec![blur(2.5)], false),
        (vec![blur(13.), Filter::Brightness(3.0)], false),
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
    let mut bytes = Vec::new();
    for y in 0..20_u32 {
        for x in 0..24_u32 {
            let alpha = [0u8, 1, 3, 64, 128, 255][((x + y) % 6) as usize];
            let pixel = [
                ((x * 17 + y * 31) % 256) as u8,
                ((x * 11 + y * 7) % 256) as u8,
                ((x * 13 + y * 19) % 256) as u8,
                alpha,
            ];
            bytes.extend_from_slice(&[
                pixel[0].min(alpha),
                pixel[1].min(alpha),
                pixel[2].min(alpha),
                alpha,
            ]);
        }
    }
    let corners = super::super::CornerMask::new([0.25, 0.75, 23.75, 19.5], [2., 3., 1., 4.]);
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
    ] {
        let pipelines = FilterPipelines::new(&gpu.device, &gpu.queue, format, gpu.is_llvmpipe_gl);
        let bgra = matches!(
            format,
            wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Bgra8Unorm
        );
        let mut upload_bytes = bytes.clone();
        if bgra {
            for px in upload_bytes.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
        }
        let source = crate::stored_view::StoredView::create(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("filter parity source"),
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
            &upload_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(source_size.width * 4),
                rows_per_image: None,
            },
            source.render().texture().size(),
        );

        let mut cpu_input = Image::new(TexelRect::new(0, 0, 24, 20));
        for y in 0..20_i64 {
            for x in 0..24_i64 {
                let at = (y * 24 + x) as usize * 4;
                let px: [u8; 4] = bytes[at..at + 4].try_into().unwrap();
                let working = if format.is_srgb() {
                    super::super::cache_to_working(px)
                } else {
                    px.map(|b| f32::from(b) / 255.0)
                };
                let cut = corners.coverage(x, y);
                cpu_input.set(x, y, working.map(|v| v * cut));
            }
        }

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
            let size = Size::new(
                (output.x1 - output.x0) as u32,
                (output.y1 - output.y0) as u32,
            );
            let mut job = FilterJob::new(
                Arc::new(plan.clone()),
                (output.x0, output.y0),
                size,
                1.,
                Some(corners),
            );
            if let Some(mirror) = mirror {
                job = job.with_mirror(mirror);
            }
            let out = pipelines
                .run_stored_read(
                    &gpu.device,
                    &gpu.queue,
                    &source.read(),
                    source_size,
                    &job,
                    None,
                )
                .expect("target fits");
            let mut got = crate::renderer::read_back(gpu, out.render(), size);
            if bgra {
                for px in got.as_chunks_mut::<4>().0 {
                    px.swap(0, 2);
                }
            }
            let expected = if let Some(mirror) = mirror {
                plan.run_mirrored(&cpu_input, mirror)
            } else {
                plan.run(&cpu_input, output)
            };
            let mut max_diff = 0_i32;
            for y in 0..size.height {
                for x in 0..size.width {
                    let at = (y * size.width + x) as usize * 4;
                    let w = expected.at(output.x0 + i64::from(x), output.y0 + i64::from(y));
                    let want = if format.is_srgb() {
                        super::super::working_to_cache(w)
                    } else {
                        w.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                    };
                    for c in 0..4 {
                        max_diff =
                            max_diff.max((i32::from(got[at + c]) - i32::from(want[c])).abs());
                    }
                }
            }
            // Stored bytes, GPU against the executor: 2 levels (tolerance policy).
            assert!(
                max_diff <= 2,
                "format={format:?} case={case}: max_diff={max_diff} (> 2 LSB)"
            );
        }

        // Also test bounded through_executor fallback matches normal GPU run.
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
        let normal = pipelines
            .run_stored_read(
                &gpu.device,
                &gpu.queue,
                &source.read(),
                Size::new(8, 8),
                &job,
                None,
            )
            .expect("normal fits");
        crate::testing::simulate_max_texture_size(Some(16));
        let fallback = pipelines
            .run_stored_read(
                &gpu.device,
                &gpu.queue,
                &source.read(),
                Size::new(8, 8),
                &job,
                None,
            )
            .expect("fallback fits");
        crate::testing::simulate_max_texture_size(None);
        let a = crate::renderer::read_back(gpu, normal.render(), job.size());
        let b = crate::renderer::read_back(gpu, fallback.render(), job.size());
        let max_diff = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| (i32::from(x) - i32::from(y)).abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "bounded fallback {format:?}: max_diff={max_diff}"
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
    // Lavapipe CPU readback hack is retired: GPU filter executes without
    // synchronous readbacks on every adapter (windowed and headless alike).
    assert_eq!(crate::testing::synchronous_readbacks() - readbacks, 0);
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
    assert!(alphas(&first)[0] <= 1);
    for (got, want) in alphas(&second).into_iter().zip([1_u8, 2, 9, 128]) {
        assert!(
            (i32::from(got) - i32::from(want)).abs() <= 1,
            "got {got} vs want {want}"
        );
    }
    let final_target = crate::TextureCache::new();
    assert!(store.filter(&target, &final_target, &opacity_job(0.5)));
    for (got, want) in alphas(&store.view(final_target.id()).unwrap())
        .into_iter()
        .zip([1_u8, 1, 5, 64])
    {
        assert!(
            (i32::from(got) - i32::from(want)).abs() <= 1,
            "second layer got {got} vs want {want}"
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn filter_chain_reuses_resident_intermediates() {
    use crate::effect::Image;
    use iced_animate::filter::{DropShadow, Filter, FilterList};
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
        let plan = Plan::new(&FilterList::new(filters), 1.);
        let expected = plan.run_mirrored(&input, rect);
        let needed = domains(&plan, rect, rect, Some(rect));
        let pipelines = FilterPipelines::new(
            &gpu.device,
            &gpu.queue,
            crate::CACHE_FORMAT,
            gpu.is_llvmpipe_gl,
        );
        // Forty passes are past STORED_PASSES: full floats where the device
        // renders them.
        assert_eq!(
            plan.precise(),
            count > crate::effect::STORED_PASSES,
            "{count} filters"
        );
        let formats = pipelines.formats(&plan);
        let rgba_bytes = formats.rgba.block_copy_size(None).unwrap();
        let r_bytes = formats.r.block_copy_size(None).unwrap();
        let input_bytes: Vec<u8> = if formats == HALF {
            to_half_bytes(input.texels())
        } else {
            input
                .texels()
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };
        for _ in 0..2 {
            let mut run = Run::new(
                &pipelines,
                &gpu.device,
                &gpu.queue,
                "chain residency",
                formats,
            );
            let first = run.tex(rect, formats.rgba);
            gpu.queue.write_texture(
                first.texture.as_image_copy(),
                &input_bytes,
                wgpu::TexelCopyBufferLayout {
                    bytes_per_row: Some(32 * rgba_bytes),
                    ..Default::default()
                },
                first.texture.size(),
            );
            let last = run.passes(&plan, &needed, Some(rect), first);
            let bytes = run.peak_texture_bytes;
            // A blur chain keeps two RGBA slots resident; a shadow adds two
            // one-channel slots.
            let expected_bytes = if shadow {
                u64::from(32 * 16 * (2 * rgba_bytes + 2 * r_bytes))
            } else {
                u64::from(32 * 16 * (2 * rgba_bytes))
            };
            assert_eq!(bytes, expected_bytes, "{count} filters shadow={shadow}");
            assert!(run.slots.len() as u64 <= pipelines.slot_stride * BATCH_DRAWS as u64);
            let (actual, stride) = run.read_back(&last);
            let mut worst = 0.0_f32;
            for y in 0..16_u32 {
                for x in 0..32_u32 {
                    let g = actual[y as usize * stride + x as usize];
                    let w = expected.at(i64::from(x), i64::from(y));
                    for c in 0..4 {
                        worst = worst.max((g[c] - w[c]).abs());
                    }
                }
            }
            // GPU against the executor: 2 levels. On an adapter without
            // 32-bit float render targets (GL/GLES) a precise plan runs on half
            // floats: forty passes add up to 3.1 levels on Mesa GL, within
            // the cross-backend 8.
            let half = plan.precise() && formats == HALF;
            let max_steps = if half { 8.0 } else { 2.0 };
            assert!(
                worst * 255.0 <= max_steps,
                "{count} filters shadow={shadow}: worst error {:.4} steps (> {max_steps})",
                worst * 255.0
            );
            let expected_slots = if shadow { 4 } else { 2 };
            assert_eq!(pipelines.pools().textures.len(), expected_slots);
        }
    }
}

#[test]
fn domains_keep_disconnected_distant_shadow_stages_tight() {
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    use iced_animate::values::Length;
    use iced_core::{Color, Vector};

    let source = TexelRect::new(0, 0, 32, 32);

    // Multi-pass distant shadow chain: a pane tile at [0..32, 0..32] must NOT
    // inflate stage 1 across the 8,192-texel empty gap to [0..8224, 0..8224].
    let double_shadow = FilterList::new([
        Filter::DropShadow(
            DropShadow::new(Vector::new(16_384.0, 16_384.0), Color::BLACK)
                .with_blur(Length::px(0.0)),
        ),
        Filter::DropShadow(
            DropShadow::new(Vector::new(-8_192.0, -8_192.0), Color::BLACK)
                .with_blur(Length::px(0.0)),
        ),
    ])
    .plan(1.0);
    let pane_domains = domains(&double_shadow, source, source, None);
    assert_eq!(pane_domains, vec![source, source, source]);

    // Empty gap between source and distant shadow yields completely empty domains.
    let gap = TexelRect::new(1_000, 1_000, 1_032, 1_032);
    let gap_domains = domains(&double_shadow, source, gap, None);
    assert!(
        gap_domains.iter().all(TexelRect::is_empty),
        "expected empty domains in gap, got {gap_domains:?}"
    );

    // `drop-shadow(192px 192px) blur(4px)`: pane tile only needs [0..32, 0..32]
    // from stage 1 (not [0..44] bleeding into the empty gap), and shadow tile
    // only needs [192..224, 192..224] from stage 1 and [0..32, 0..32] from stage 0.
    let shadow_then_blur = FilterList::new([
        Filter::DropShadow(
            DropShadow::new(Vector::new(192.0, 192.0), Color::BLACK).with_blur(Length::px(0.0)),
        ),
        Filter::Blur(Length::px(4.0)),
    ])
    .plan(1.0);
    let pane_d = domains(&shadow_then_blur, source, source, None);
    assert_eq!(pane_d, vec![source, source, source]);

    let shadow_tile = TexelRect::new(192, 192, 224, 224);
    let shadow_d = domains(&shadow_then_blur, source, shadow_tile, None);
    assert_eq!(shadow_d, vec![source, shadow_tile, shadow_tile]);

    let mid_gap = TexelRect::new(80, 80, 112, 112);
    let mid_gap_d = domains(&shadow_then_blur, source, mid_gap, None);
    assert!(
        mid_gap_d.iter().all(TexelRect::is_empty),
        "expected empty domains in shadow+blur gap, got {mid_gap_d:?}"
    );

    // `blur(4px) drop-shadow(192px 192px)`: both pane and shadow tiles keep
    // tight input/intermediate domains without bridging the gap.
    let blur_then_shadow = FilterList::new([
        Filter::Blur(Length::px(4.0)),
        Filter::DropShadow(
            DropShadow::new(Vector::new(192.0, 192.0), Color::BLACK).with_blur(Length::px(0.0)),
        ),
    ])
    .plan(1.0);
    let bts_pane = domains(&blur_then_shadow, source, source, None);
    assert_eq!(bts_pane[0], source);
    assert_eq!(bts_pane[1], source);
    assert_eq!(bts_pane[2], source);

    let bts_shadow = domains(&blur_then_shadow, source, shadow_tile, None);
    assert_eq!(bts_shadow[0], source);
    assert_eq!(bts_shadow[1], source);
    assert_eq!(bts_shadow[2], shadow_tile);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn oversized_mirrored_blur_tiles_on_gpu_without_cpu_fallback() {
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::values::Length;

    struct ResetLimit;
    impl Drop for ResetLimit {
        fn drop(&mut self) {
            crate::diagnostics::configure(|s| s.max_texture_size = None);
        }
    }

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );

    let width = 384_u32;
    let height = 96_u32;
    let size = Size::new(width, height);
    let mirror = TexelRect::new(0, 0, i64::from(width), i64::from(height));
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let red = if x < width / 2 { 220_u8 } else { 30_u8 };
            let green = ((y * 255) / (height - 1)) as u8;
            let blue = if x >= width / 2 { 230_u8 } else { 40_u8 };
            pixels.extend_from_slice(&[red, green, blue, 255]);
        }
    }

    let src_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("oversized mirror test source"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: crate::CACHE_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        src_tex.as_image_copy(),
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let src_view = src_tex.create_view(&wgpu::TextureViewDescriptor::default());

    for (label, radius) in [
        ("unreduced sigma=4", 4.0_f32),
        ("reduced sigma=16", 16.0_f32),
    ] {
        let plan = Arc::new(FilterList::new([Filter::Blur(Length::px(radius))]).plan(1.0));
        let job = FilterJob::new(plan, (0, 0), size, 1.0, None)
            .with_anchor((13, -7))
            .with_mirror(mirror);

        // Untiled reference on GPU.
        crate::diagnostics::configure(|s| s.max_texture_size = None);
        let untiled_view = pipelines
            .run(&gpu.device, &gpu.queue, &src_view, size, &job, None)
            .expect("untiled GPU run");
        let untiled = crate::renderer::read_back(gpu, &untiled_view, size);

        // Tiled GPU run with simulated side_limit = 256 (< 384!).
        let _reset = ResetLimit;
        crate::diagnostics::configure(|s| s.max_texture_size = Some(256));
        let fallbacks_before =
            crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
        let tiled_view = pipelines
            .run(&gpu.device, &gpu.queue, &src_view, size, &job, None)
            .expect("tiled GPU run");
        let fallbacks_after = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
        assert_eq!(
            fallbacks_after - fallbacks_before,
            0,
            "{label}: tiled mirrored blur must stay on GPU without CPU fallback"
        );
        let tiled = crate::renderer::read_back(gpu, &tiled_view, size);
        let worst = tiled
            .iter()
            .zip(&untiled)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            worst <= 1,
            "{label}: tiled mirrored GPU blur differed from untiled GPU by {worst} levels"
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn gpu_text_shadows_are_independent_respect_order_and_match_cpu() {
    use crate::effect::Image;
    use iced_animate::filter::Filter;
    use iced_animate::shadow::{TextShadow, TextShadowList};
    use iced_core::{Color, Vector};

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );

    // 1. Single text shadow matches Filter::DropShadow(sigma = blur_radius / 2.0) bit-for-bit.
    let single_ts = TextShadow::new(Vector::new(5.0, 3.0), Color::from_rgba(0.9, 0.2, 0.1, 0.8))
        .with_blur_radius(6.0);
    let plan_ts =
        Plan::new_with_text_shadows(&TextShadowList::from(single_ts), &FilterList::none(), 1.0)
            .expect("single text shadow");
    let plan_ds = Plan::new(
        &FilterList::new([Filter::DropShadow(single_ts.to_drop_shadow())]),
        1.0,
    );

    let mut small = Image::new(TexelRect::new(0, 0, 4, 4));
    for y in 0..4 {
        for x in 0..4 {
            small.set(x, y, [1.0, 1.0, 1.0, 1.0]);
        }
    }
    let out_rect = TexelRect::new(-4, -4, 24, 24);
    let gpu_ts = pipelines.run_f32(&gpu.device, &gpu.queue, &plan_ts, &small, out_rect, None);
    let gpu_ds = pipelines.run_f32(&gpu.device, &gpu.queue, &plan_ds, &small, out_rect, None);
    assert_eq!(
        gpu_ts, gpu_ds,
        "single text shadow must match DropShadow on GPU"
    );

    // 2. Independence: A (+10, 0, red) and B (0, +10, blue) on a 4x4 glyph at [0..4, 0..4].
    //    B must NOT cast a shadow of A at (+10, +10)!
    let a = TextShadow::new(Vector::new(10.0, 0.0), Color::from_rgba(1.0, 0.0, 0.0, 1.0));
    let b = TextShadow::new(Vector::new(0.0, 10.0), Color::from_rgba(0.0, 0.0, 1.0, 1.0));
    let ind_plan =
        Plan::new_with_text_shadows(&TextShadowList::new([a, b]), &FilterList::none(), 1.0)
            .expect("independent text shadows");
    let gpu_ind = pipelines.run_f32(&gpu.device, &gpu.queue, &ind_plan, &small, out_rect, None);
    let cpu_ind = ind_plan.run(&small, out_rect);
    assert_eq!(gpu_ind.at(1, 1), [1.0, 1.0, 1.0, 1.0], "glyph intact");
    assert_eq!(
        gpu_ind.at(11, 1),
        [1.0, 0.0, 0.0, 1.0],
        "shadow A at (+10, 0)"
    );
    assert_eq!(
        gpu_ind.at(1, 11),
        [0.0, 0.0, 1.0, 1.0],
        "shadow B at (0, +10)"
    );
    assert_eq!(
        gpu_ind.at(11, 11),
        [0.0, 0.0, 0.0, 0.0],
        "GPU: shadow B must NOT cast a shadow of shadow A at (+10, +10)"
    );
    for y in out_rect.y0..out_rect.y1 {
        for x in out_rect.x0..out_rect.x1 {
            for c in 0..4 {
                assert!(
                    (gpu_ind.at(x, y)[c] - cpu_ind.at(x, y)[c]).abs() * 255.0 <= 1.0,
                    "ind mismatch at ({x},{y}) ch {c}"
                );
            }
        }
    }

    // 3. Overlap order: A (first, red, +6) over B (second, blue, +8) on [0..4, 0..4].
    //    At (9, 1) where A and B overlap, A MUST paint on top of B!
    let ov_a = TextShadow::new(Vector::new(6.0, 0.0), Color::from_rgba(1.0, 0.0, 0.0, 0.5))
        .with_blur_radius(4.0);
    let ov_b = TextShadow::new(Vector::new(8.0, 0.0), Color::from_rgba(0.0, 0.0, 1.0, 1.0))
        .with_blur_radius(4.0);
    let ov_plan =
        Plan::new_with_text_shadows(&TextShadowList::new([ov_a, ov_b]), &FilterList::none(), 1.0)
            .expect("overlapping blurred text shadows");
    let gpu_ov = pipelines.run_f32(&gpu.device, &gpu.queue, &ov_plan, &small, out_rect, None);
    let cpu_ov = ov_plan.run(&small, out_rect);
    let mut worst = 0.0_f32;
    for y in out_rect.y0..out_rect.y1 {
        for x in out_rect.x0..out_rect.x1 {
            for c in 0..4 {
                worst = worst.max((gpu_ov.at(x, y)[c] - cpu_ov.at(x, y)[c]).abs());
            }
        }
    }
    assert!(
        worst * 255.0 <= 2.0,
        "blurred multi text-shadow GPU vs CPU worst error {:.3} levels > 2",
        worst * 255.0
    );
    // Sharp overlap check: A (opaque red) over B (opaque blue) at (9, 1).
    let sharp_ov = Plan::new_with_text_shadows(
        &TextShadowList::new([
            TextShadow::new(Vector::new(6.0, 0.0), Color::from_rgba(1.0, 0.0, 0.0, 1.0)),
            TextShadow::new(Vector::new(8.0, 0.0), Color::from_rgba(0.0, 0.0, 1.0, 1.0)),
        ]),
        &FilterList::none(),
        1.0,
    )
    .expect("sharp overlap");
    let gpu_sharp = pipelines.run_f32(&gpu.device, &gpu.queue, &sharp_ov, &small, out_rect, None);
    assert_eq!(
        gpu_sharp.at(9, 1),
        [1.0, 0.0, 0.0, 1.0],
        "A paints on top of B on GPU"
    );
    assert_eq!(
        gpu_sharp.at(11, 1),
        [0.0, 0.0, 1.0, 1.0],
        "B shows beyond A on GPU"
    );
}

/// `FilterPipelines::through_executor` and `run_streamed_stored` must handle
/// mirrored jobs whose `mirror` box only partially overlaps or is completely
/// disjoint from the job's output rectangle without panicking in
/// `queue.write_texture`, leaving exterior pixels transparent and matching
/// the CPU reference inside `mirror`.
#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn through_executor_and_streamed_stored_handle_partial_and_disjoint_mirror() {
    use iced_animate::filter::Filter;
    use iced_animate::values::Length;

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );

    let (src_w, src_h) = (24_u32, 20_u32);
    let source_rect = TexelRect::new(0, 0, i64::from(src_w), i64::from(src_h));
    let mut src_bytes = vec![0_u8; (src_w * src_h * 4) as usize];
    for y in 0..src_h {
        for x in 0..src_w {
            let at = ((y * src_w + x) * 4) as usize;
            src_bytes[at] = if x < src_w / 2 { 230 } else { 40 };
            src_bytes[at + 1] = ((y * 11 + 20) % 240) as u8;
            src_bytes[at + 2] = if x < src_w / 2 { 30 } else { 220 };
            src_bytes[at + 3] = 255;
        }
    }
    let src_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mirror overlap test source"),
        size: wgpu::Extent3d {
            width: src_w,
            height: src_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: crate::CACHE_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        src_tex.as_image_copy(),
        &src_bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(src_w * 4),
            rows_per_image: Some(src_h),
        },
        wgpu::Extent3d {
            width: src_w,
            height: src_h,
            depth_or_array_layers: 1,
        },
    );
    let src_view = src_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let sample_source = |x: i64, y: i64| -> [u8; 4] {
        if x < 0 || y < 0 || x >= i64::from(src_w) || y >= i64::from(src_h) {
            return [0; 4];
        }
        let at = (usize::try_from(y).unwrap() * src_w as usize + usize::try_from(x).unwrap()) * 4;
        src_bytes[at..at + 4].try_into().unwrap()
    };

    let plan = Arc::new(FilterList::new([Filter::Blur(Length::px(3.0))]).plan(1.0));
    let mirror = TexelRect::new(0, 0, i64::from(src_w), i64::from(src_h));
    let cases = [
        ("partial_right", (0_i64, 0_i64), Size::new(64, 20)),
        ("partial_all_sides", (-8_i64, -4_i64), Size::new(48, 32)),
        ("disjoint_right", (40_i64, 0_i64), Size::new(32, 20)),
        ("disjoint_below", (0_i64, 30_i64), Size::new(24, 16)),
    ];

    for (label, offset, out_size) in cases {
        let job = FilterJob::new(Arc::clone(&plan), offset, out_size, 1.0, None)
            .with_anchor((5, -3))
            .with_mirror(mirror);

        let expected = if crate::CACHE_FORMAT.is_srgb() {
            crate::effect::run_streamed_bytes(
                source_rect,
                &job,
                sample_source,
                crate::effect::cache_to_working,
                crate::effect::working_to_cache,
            )
        } else {
            crate::effect::run_streamed_bytes(
                source_rect,
                &job,
                sample_source,
                crate::effect::decode_rgba,
                crate::effect::encode_rgba,
            )
        };

        // 1. `run_streamed_stored` (the path hit by `glass_graph/gpu.rs`).
        let streamed_view = pipelines
            .run_streamed_stored(&gpu.device, &gpu.queue, source_rect, &job, sample_source)
            .expect("run_streamed_stored must succeed");
        let streamed = crate::renderer::read_back(gpu, streamed_view.render(), out_size);
        assert_eq!(
            streamed, expected,
            "{label}: run_streamed_stored output must match CPU reference byte for byte"
        );

        // 2. `through_executor` (the GPU executor fallback path).
        let exec_view = pipelines
            .through_executor(
                &gpu.device,
                &gpu.queue,
                &src_view,
                job.in_lattice(source_rect),
                &job,
                None,
            )
            .expect("through_executor must succeed");
        let exec = crate::renderer::read_back(gpu, &exec_view, out_size);
        let worst = exec
            .iter()
            .zip(&expected)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            worst <= 2,
            "{label}: through_executor differed from CPU reference by {worst} levels"
        );

        // Verify exterior pixels outside `mirror` are transparent in both outputs.
        for ty in 0..out_size.height {
            for tx in 0..out_size.width {
                let sx = offset.0 + i64::from(tx);
                let sy = offset.1 + i64::from(ty);
                if sx < mirror.x0 || sx >= mirror.x1 || sy < mirror.y0 || sy >= mirror.y1 {
                    let at = ((ty * out_size.width + tx) * 4) as usize;
                    assert_eq!(
                        &streamed[at..at + 4],
                        &[0, 0, 0, 0],
                        "{label}: streamed exterior ({sx}, {sy}) must be transparent"
                    );
                    assert_eq!(
                        &exec[at..at + 4],
                        &[0, 0, 0, 0],
                        "{label}: through_executor exterior ({sx}, {sy}) must be transparent"
                    );
                }
            }
        }
    }
}

/// Guard that restores `max_texture_size` to `None` when dropped.
struct ResetTextureLimit;

impl Drop for ResetTextureLimit {
    fn drop(&mut self) {
        crate::diagnostics::configure(|s| s.max_texture_size = None);
    }
}

/// Uploads premultiplied `CACHE_FORMAT` bytes into a GPU texture and returns
/// the texture and its default view.
fn upload_cache_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    size: Size<u32>,
    bytes: &[u8],
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: crate::CACHE_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        tex.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width * 4),
            rows_per_image: Some(size.height),
        },
        wgpu::Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Runs the CPU reference byte filter matching `CACHE_FORMAT`.
fn cpu_reference_bytes(
    source_rect: TexelRect,
    job: &FilterJob,
    sample: impl Fn(i64, i64) -> [u8; 4],
) -> Vec<u8> {
    if crate::CACHE_FORMAT.is_srgb() {
        crate::effect::run_streamed_bytes(
            source_rect,
            job,
            sample,
            crate::effect::cache_to_working,
            crate::effect::working_to_cache,
        )
    } else {
        crate::effect::run_streamed_bytes(
            source_rect,
            job,
            sample,
            crate::effect::decode_rgba,
            crate::effect::encode_rgba,
        )
    }
}

fn max_channel_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

/// Probe A regression test: `8192x1024`, `sigma=2400`, `out=128x128` (and
/// `256x256`) in both `Transparent` and `Mirror` edge modes must run strictly
/// on the GPU with zero CPU executor fallbacks, both at native hardware limit
/// and when forced through the tiled GPU path (`simulate_max_texture_size`).
#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn probe_a_8192x1024_sigma_2400_runs_on_gpu_without_fallback() {
    use iced_animate::filter::Filter;
    use iced_animate::values::Length;

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );

    let (src_w, src_h) = (8192_u32, 1024_u32);
    let source_size = Size::new(src_w, src_h);
    let source_rect = TexelRect::new(0, 0, i64::from(src_w), i64::from(src_h));
    let mut pixels = vec![0_u8; (src_w * src_h * 4) as usize];
    for y in 0..src_h {
        let g = ((y * 220) / src_h) as u8;
        let row_base = (y * src_w * 4) as usize;
        for x in 0..src_w {
            let at = row_base + (x * 4) as usize;
            let left = x < src_w / 2;
            pixels[at] = if left { 220 } else { 30 };
            pixels[at + 1] = g;
            pixels[at + 2] = if left { 40 } else { 230 };
            pixels[at + 3] = 255;
        }
    }
    let (_src_tex, src_view) = upload_cache_texture(
        &gpu.device,
        &gpu.queue,
        "probe_a 8192x1024",
        source_size,
        &pixels,
    );
    let plan = Arc::new(FilterList::new([Filter::Blur(Length::px(2400.0))]).plan(1.0));

    // Warm pipeline compilation once so the timed probe measures execution.
    let warmup_job = FilterJob::new(Arc::clone(&plan), (0, 0), Size::new(128, 128), 1.0, None);
    let _ = pipelines.run(
        &gpu.device,
        &gpu.queue,
        &src_view,
        source_size,
        &warmup_job,
        None,
    );
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());

    for (out_size, offset, mirrored) in [
        (Size::new(128, 128), (4032_i64, 448_i64), false),
        (Size::new(256, 256), (0_i64, 0_i64), false),
        (Size::new(128, 128), (4032_i64, 448_i64), true),
        (Size::new(256, 256), (0_i64, 0_i64), true),
    ] {
        let mut job = FilterJob::new(Arc::clone(&plan), offset, out_size, 1.0, None);
        if mirrored {
            job = job.with_mirror(source_rect);
        }

        // 1. Native hardware limit (`8192` on Intel Vulkan).
        crate::diagnostics::configure(|s| s.max_texture_size = None);
        let fb_before = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
        let started = std::time::Instant::now();
        let native_view = pipelines
            .run(&gpu.device, &gpu.queue, &src_view, source_size, &job, None)
            .expect("native GPU run must succeed");
        let native = crate::renderer::read_back(gpu, &native_view, out_size);
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let fb_after = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
        assert_eq!(
            fb_after - fb_before,
            0,
            "Probe A (out={out_size:?}, mirror={mirrored}): must stay on GPU with 0 fallbacks"
        );
        assert!(
            elapsed_ms < 5_000.0,
            "Probe A (out={out_size:?}, mirror={mirrored}) took {elapsed_ms:.1} ms (expected fast GPU path)"
        );
        eprintln!(
            "[probe_a] 8192x1024 sigma=2400 out={}x{} mirror={mirrored} native: {elapsed_ms:.2} ms, fallbacks={}",
            out_size.width,
            out_size.height,
            fb_after - fb_before
        );

        // 2. Forced tiled GPU execution (`limit = 2048 < 8192`).
        let _reset = ResetTextureLimit;
        crate::diagnostics::configure(|s| s.max_texture_size = Some(2048));
        assert!(
            !domains_fit(
                &plan,
                job.in_lattice(source_rect),
                job.in_lattice(job.target_rect()),
                job.mirror().map(|m| job.in_lattice(m)),
                2048,
            ),
            "limit=2048 must exercise the tiled GPU engine"
        );
        let fb_before = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
        let started = std::time::Instant::now();
        let tiled_view = pipelines
            .run(&gpu.device, &gpu.queue, &src_view, source_size, &job, None)
            .expect("tiled GPU run must succeed");
        let tiled = crate::renderer::read_back(gpu, &tiled_view, out_size);
        let tiled_ms = started.elapsed().as_secs_f64() * 1000.0;
        let fb_after = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
        assert_eq!(
            fb_after - fb_before,
            0,
            "Probe A tiled (limit=2048, out={out_size:?}, mirror={mirrored}): must have 0 fallbacks"
        );
        eprintln!(
            "[probe_a] 8192x1024 sigma=2400 out={}x{} mirror={mirrored} tiled(2048): {tiled_ms:.2} ms, fallbacks={}",
            out_size.width,
            out_size.height,
            fb_after - fb_before
        );
        let diff = max_channel_diff(&native, &tiled);
        assert!(
            diff <= 1,
            "Probe A native vs tiled(2048) (out={out_size:?}, mirror={mirrored}): max diff {diff} > 1"
        );
        assert!(
            native.iter().any(|&b| b != 0),
            "Probe A output must be non-empty"
        );
    }
}

/// Multipart GPU sources exceeding the 8192-texel limit (`10000x128` stitched
/// from two `5000x128` GPU textures, including haloed `storage_rect > owned_rect`
/// and missing transparent gaps) must execute strictly on the GPU across blur,
/// mirrored blur, over-limit `mirrored_mean`, distant drop-shadow, and
/// multi-pass chains with exact CPU parity and zero seams across part boundaries.
#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn multipart_over_8192_gpu_source_matches_cpu_without_seams() {
    use iced_animate::filter::{DropShadow, Filter};
    use iced_animate::values::Length;
    use iced_core::{Color, Vector};

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );

    let (total_w, total_h) = (10_000_u32, 128_u32);
    let split_x = 5_000_i64;
    let source_rect = TexelRect::new(0, 0, i64::from(total_w), i64::from(total_h));

    // Deterministic RGBA pattern spanning 10_000 x 128.
    let pattern = |x: i64, y: i64| -> [u8; 4] {
        if x < 0 || y < 0 || x >= i64::from(total_w) || y >= i64::from(total_h) {
            return [0; 4];
        }
        let band = (x / 1000) % 3;
        let r = match band {
            0 => 220_u8,
            1 => 60_u8,
            _ => 180_u8,
        };
        let g = ((y * 200) / i64::from(total_h)) as u8;
        let b = ((x * 230) / i64::from(total_w)) as u8;
        [r, g, b, 255]
    };

    // Part 0 owns [0..5000, 0..128) with a 4px poisoned halo on the right
    // (`storage_rect` = [0..5004, 0..128)) to prove `owned_rect` clipping works.
    let p0_storage = TexelRect::new(0, 0, split_x + 4, i64::from(total_h));
    let p0_owned = TexelRect::new(0, 0, split_x, i64::from(total_h));
    let p0_w = width(p0_storage);
    let mut p0_bytes = Vec::with_capacity((p0_w * total_h * 4) as usize);
    for y in 0..i64::from(total_h) {
        for x in p0_storage.x0..p0_storage.x1 {
            let px = if x < split_x {
                pattern(x, y)
            } else {
                [255, 0, 255, 255] // poisoned halo outside owned_rect!
            };
            p0_bytes.extend_from_slice(&px);
        }
    }
    let (_p0_tex, p0_view) = upload_cache_texture(
        &gpu.device,
        &gpu.queue,
        "multipart part 0",
        Size::new(p0_w, total_h),
        &p0_bytes,
    );

    // Part 1 owns [5000..10000, 0..128) with a 4px poisoned halo on the left.
    let p1_storage = TexelRect::new(split_x - 4, 0, i64::from(total_w), i64::from(total_h));
    let p1_owned = TexelRect::new(split_x, 0, i64::from(total_w), i64::from(total_h));
    let p1_w = width(p1_storage);
    let mut p1_bytes = Vec::with_capacity((p1_w * total_h * 4) as usize);
    for y in 0..i64::from(total_h) {
        for x in p1_storage.x0..p1_storage.x1 {
            let px = if x >= split_x {
                pattern(x, y)
            } else {
                [0, 255, 255, 255] // poisoned halo outside owned_rect!
            };
            p1_bytes.extend_from_slice(&px);
        }
    }
    let (_p1_tex, p1_view) = upload_cache_texture(
        &gpu.device,
        &gpu.queue,
        "multipart part 1",
        Size::new(p1_w, total_h),
        &p1_bytes,
    );

    let anchor = (19_i64, -11_i64);
    let shift_rect = |r: TexelRect| {
        TexelRect::new(
            r.x0 + anchor.0,
            r.y0 + anchor.1,
            r.x1 + anchor.0,
            r.y1 + anchor.1,
        )
    };
    let parts = [
        GpuSourcePart {
            view: &p0_view,
            storage_rect: shift_rect(p0_storage),
            owned_rect: shift_rect(p0_owned),
        },
        GpuSourcePart {
            view: &p1_view,
            storage_rect: shift_rect(p1_storage),
            owned_rect: shift_rect(p1_owned),
        },
    ];

    let cases = [
        (
            "blur sigma=40 across seam",
            FilterList::new([Filter::Blur(Length::px(40.0))]),
            (4936, 0),
            Size::new(128, 128),
            false,
        ),
        (
            "blur sigma=1500 across seam",
            FilterList::new([Filter::Blur(Length::px(1500.0))]),
            (4936, 0),
            Size::new(128, 128),
            false,
        ),
        (
            "mirrored blur sigma=1500 across seam",
            FilterList::new([Filter::Blur(Length::px(1500.0))]),
            (4936, 0),
            Size::new(128, 128),
            true,
        ),
        (
            "mirrored mean n=10000 (> 8192) sigma=20000",
            FilterList::new([Filter::Blur(Length::px(20_000.0))]),
            (4936, 0),
            Size::new(128, 128),
            true,
        ),
        (
            "distant drop-shadow across part boundary",
            FilterList::new([Filter::DropShadow(
                DropShadow::new(
                    Vector::new(5200.0, 12.0),
                    Color::from_rgba(0.1, 0.2, 0.9, 0.8),
                )
                .with_blur(Length::px(18.0)),
            )]),
            (5150, 0),
            Size::new(128, 128),
            false,
        ),
        (
            "multi-pass blur -> contrast -> drop-shadow across seam",
            FilterList::new([
                Filter::Blur(Length::px(24.0)),
                Filter::Contrast(1.5),
                Filter::DropShadow(
                    DropShadow::new(
                        Vector::new(-40.0, 10.0),
                        Color::from_rgba(0.9, 0.1, 0.2, 0.7),
                    )
                    .with_blur(Length::px(12.0)),
                ),
            ]),
            (4936, 0),
            Size::new(128, 128),
            false,
        ),
    ];

    for (label, list, offset, out_size, mirrored) in cases {
        let plan = Arc::new(list.plan(1.0));
        let mut job = FilterJob::new(plan, offset, out_size, 1.0, None).with_anchor(anchor);
        if mirrored {
            job = job.with_mirror(source_rect);
        }

        let fb_before = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
        let stored = pipelines
            .run_source_stored_masked(
                &gpu.device,
                &gpu.queue,
                GpuSource::Multipart {
                    bounds: job.in_lattice(source_rect),
                    parts: &parts,
                },
                &job,
                None,
                None,
            )
            .expect("multipart GPU filter must succeed");
        let fb_after = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
        assert_eq!(
            fb_after - fb_before,
            0,
            "{label}: multipart GPU filter must have 0 CPU fallbacks"
        );

        let got = crate::renderer::read_back(gpu, stored.render(), out_size);
        let expected = cpu_reference_bytes(source_rect, &job, pattern);
        let diff = max_channel_diff(&got, &expected);
        assert!(
            diff <= 2,
            "{label}: multipart GPU differed from CPU reference by {diff} levels (> 2)"
        );
    }

    // Also verify missing regions outside all `owned_rect`s read as transparent.
    let gap_parts = [
        GpuSourcePart {
            view: &p0_view,
            storage_rect: p0_storage,
            owned_rect: TexelRect::new(0, 0, 4000, i64::from(total_h)),
        },
        GpuSourcePart {
            view: &p1_view,
            storage_rect: p1_storage,
            owned_rect: TexelRect::new(6000, 0, i64::from(total_w), i64::from(total_h)),
        },
    ];
    let gap_job = FilterJob::new(
        Arc::new(FilterList::new([Filter::Blur(Length::px(20.0))]).plan(1.0)),
        (4900, 0),
        Size::new(200, 128),
        1.0,
        None,
    );
    let gap_out = pipelines
        .run_source_stored_masked(
            &gpu.device,
            &gpu.queue,
            GpuSource::Multipart {
                bounds: source_rect,
                parts: &gap_parts,
            },
            &gap_job,
            None,
            None,
        )
        .expect("multipart gap filter must succeed");
    let gap_bytes = crate::renderer::read_back(gpu, gap_out.render(), Size::new(200, 128));
    assert!(
        gap_bytes.iter().all(|&b| b == 0),
        "region far outside all owned_rects must be completely transparent"
    );
}

/// On-demand GPU tile provider (`GpuSource::Tiled`) over a `10000x256` source
/// (> 8192 limit) reusing a single scratch GPU texture per invocation must
/// execute strictly on GPU with zero CPU fallbacks, respect `<= limit` on every
/// provider request, fuse `GpuAlphaMask`, and match CPU reference within 2 LSB.
#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn tiled_gpu_provider_over_8192_matches_cpu_with_scratch_reuse() {
    use iced_animate::filter::Filter;
    use iced_animate::values::Length;

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );

    let (total_w, total_h) = (10_000_u32, 256_u32);
    let source_rect = TexelRect::new(0, 0, i64::from(total_w), i64::from(total_h));
    let hw_limit = i64::from(gpu.device.limits().max_texture_dimension_2d);
    let pattern = |x: i64, y: i64| -> [u8; 4] {
        if x < 0 || y < 0 || x >= i64::from(total_w) || y >= i64::from(total_h) {
            return [0; 4];
        }
        let r = if (x / 500) % 2 == 0 { 210_u8 } else { 40_u8 };
        let g = ((y * 220) / i64::from(total_h)) as u8;
        let b = if (x / 1200) % 2 == 0 { 50_u8 } else { 225_u8 };
        [r, g, b, 255]
    };

    // Single reusable scratch texture (re-uploaded on every provider call) to
    // verify `GpuSource::Tiled` submits its load pass before the next call!
    let scratch_w = u32::try_from(hw_limit).unwrap().min(8192);
    let scratch_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("reusable tiled provider scratch"),
        size: wgpu::Extent3d {
            width: scratch_w,
            height: total_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: crate::CACHE_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let scratch_view = Arc::new(scratch_tex.create_view(&wgpu::TextureViewDescriptor::default()));

    // Also test a fused R8Unorm alpha mask on the final store pass.
    let out_size = Size::new(128, 128);
    let mask_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tiled provider alpha mask"),
        size: wgpu::Extent3d {
            width: out_size.width,
            height: out_size.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut mask_bytes = vec![0_u8; (out_size.width * out_size.height) as usize];
    for y in 0..out_size.height {
        for x in 0..out_size.width {
            mask_bytes[(y * out_size.width + x) as usize] =
                if (16..112).contains(&x) && (16..112).contains(&y) {
                    255
                } else {
                    0
                };
        }
    }
    gpu.queue.write_texture(
        mask_tex.as_image_copy(),
        &mask_bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(out_size.width),
            rows_per_image: Some(out_size.height),
        },
        wgpu::Extent3d {
            width: out_size.width,
            height: out_size.height,
            depth_or_array_layers: 1,
        },
    );
    let mask_view = mask_tex.create_view(&wgpu::TextureViewDescriptor::default());

    for (label, sigma, mirrored, use_mask) in [
        ("tiled sigma=40", 40.0_f32, false, false),
        ("tiled sigma=1500", 1500.0_f32, false, false),
        ("tiled sigma=1500 mirrored", 1500.0_f32, true, false),
        ("tiled sigma=40 with alpha mask", 40.0_f32, false, true),
    ] {
        let plan = Arc::new(FilterList::new([Filter::Blur(Length::px(sigma))]).plan(1.0));
        let mut job = FilterJob::new(plan, (4936, 64), out_size, 1.0, None);
        if mirrored {
            job = job.with_mirror(source_rect);
        }

        let mut provider_calls = 0_usize;
        let mut provider = |req: TexelRect| -> Option<(Arc<wgpu::TextureView>, TexelRect)> {
            provider_calls += 1;
            let w = width(req);
            let h = height(req);
            assert!(
                i64::from(w) <= hw_limit && i64::from(h) <= hw_limit,
                "{label}: provider requested oversized tile {w}x{h} > {hw_limit}"
            );
            let mut tile_bytes = Vec::with_capacity((w * h * 4) as usize);
            for y in req.y0..req.y1 {
                for x in req.x0..req.x1 {
                    tile_bytes.extend_from_slice(&pattern(x, y));
                }
            }
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &scratch_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &tile_bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            Some((Arc::clone(&scratch_view), req))
        };

        let gpu_mask = use_mask.then_some(GpuAlphaMask {
            view: &mask_view,
            size: out_size,
            origin: [0, 0],
        });
        let fb_before = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
        let stored = pipelines
            .run_source_stored_masked(
                &gpu.device,
                &gpu.queue,
                GpuSource::Tiled {
                    bounds: source_rect,
                    provider: &mut provider,
                },
                &job,
                gpu_mask,
                None,
            )
            .expect("tiled provider GPU filter must succeed");
        let fb_after = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
        assert_eq!(
            fb_after - fb_before,
            0,
            "{label}: tiled provider must have 0 CPU fallbacks"
        );
        assert!(provider_calls >= 1, "{label}: provider must be invoked");

        let got = crate::renderer::read_back(gpu, stored.render(), out_size);
        let mut expected = cpu_reference_bytes(source_rect, &job, pattern);
        if use_mask {
            for (i, px) in expected.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                if mask_bytes[i] == 0 {
                    *px = [0; 4];
                }
            }
        }
        let diff = max_channel_diff(&got, &expected);
        assert!(
            diff <= 2,
            "{label}: tiled provider GPU differed from CPU reference by {diff} levels (> 2)"
        );
    }
}

/// Tiny simulated texture limits (`16`, `32`, `128`) must exercise every tiled
/// GPU code path — tap-chunk `FLAG_ACCUM` (`count > limit`), multi-level
/// hierarchical `mirrored_mean` (`n > limit^2`), recursive halving, 1-channel
/// `R16Float` shadow/text-shadow blurs, `Rgba32Float` precise chains, `Matrix`,
/// and `CornerMask` — with zero CPU fallbacks and exact CPU parity.
#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn simulated_tiny_limits_run_all_filter_passes_on_gpu_with_zero_fallbacks() {
    use iced_animate::filter::{DropShadow, Filter};
    use iced_animate::shadow::{TextShadow, TextShadowList};
    use iced_animate::values::Length;
    use iced_core::{Color, Vector};

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let pipelines = FilterPipelines::new(
        &gpu.device,
        &gpu.queue,
        crate::CACHE_FORMAT,
        gpu.is_llvmpipe_gl,
    );

    // 1. Standard 64x48 source tested at simulated limits 16, 32, and 128.
    let (src_w, src_h) = (64_u32, 48_u32);
    let source_size = Size::new(src_w, src_h);
    let source_rect = TexelRect::new(0, 0, i64::from(src_w), i64::from(src_h));
    let mut src_bytes = Vec::with_capacity((src_w * src_h * 4) as usize);
    for y in 0..src_h {
        for x in 0..src_w {
            let inside = (6..58).contains(&x) && (6..42).contains(&y);
            let a = if inside {
                [64_u8, 128, 200, 255][((x + y) % 4) as usize]
            } else {
                0
            };
            let r = (((x * 13 + y * 7) % 256) as u8).min(a);
            let g = (((x * 5 + y * 19) % 256) as u8).min(a);
            let b = (((x * 23 + y * 11) % 256) as u8).min(a);
            src_bytes.extend_from_slice(&[r, g, b, a]);
        }
    }
    let (_src_tex, src_view) = upload_cache_texture(
        &gpu.device,
        &gpu.queue,
        "tiny limit src",
        source_size,
        &src_bytes,
    );
    let sample_src = |x: i64, y: i64| -> [u8; 4] {
        if x < 0 || y < 0 || x >= i64::from(src_w) || y >= i64::from(src_h) {
            return [0; 4];
        }
        let at = (usize::try_from(y).unwrap() * src_w as usize + usize::try_from(x).unwrap()) * 4;
        src_bytes[at..at + 4].try_into().unwrap()
    };

    let text_shadows_plan = Arc::new(
        Plan::new_with_text_shadows(
            &TextShadowList::new([
                TextShadow::new(Vector::new(6.0, 4.0), Color::from_rgba(0.9, 0.2, 0.1, 0.8))
                    .with_blur_radius(10.0),
                TextShadow::new(Vector::new(-8.0, 6.0), Color::from_rgba(0.1, 0.3, 0.9, 0.7))
                    .with_blur_radius(28.0),
            ]),
            &FilterList::none(),
            1.0,
        )
        .expect("text shadows plan"),
    );

    let corners = super::super::CornerMask::new([2.5, 1.5, 61.5, 46.5], [4.0, 6.0, 3.0, 5.0]);
    let cases: Vec<(&str, Arc<Plan>, bool, bool)> = vec![
        (
            "matrix brightness+contrast",
            Arc::new(FilterList::new([Filter::Brightness(0.8), Filter::Contrast(1.4)]).plan(1.0)),
            false,
            true,
        ),
        (
            "unreduced blur sigma=2.5 (count > 16)",
            Arc::new(FilterList::new([Filter::Blur(Length::px(2.5))]).plan(1.0)),
            false,
            true,
        ),
        (
            "precise unreduced blur sigma=5 + contrast 8 (count > 32, full floats)",
            Arc::new(
                FilterList::new([Filter::Blur(Length::px(5.0)), Filter::Contrast(8.0)]).plan(1.0),
            ),
            false,
            false,
        ),
        (
            "reduced blur sigma=16",
            Arc::new(FilterList::new([Filter::Blur(Length::px(16.0))]).plan(1.0)),
            false,
            true,
        ),
        (
            "reduced blur sigma=60",
            Arc::new(FilterList::new([Filter::Blur(Length::px(60.0))]).plan(1.0)),
            false,
            false,
        ),
        (
            "mirrored unreduced blur sigma=3",
            Arc::new(FilterList::new([Filter::Blur(Length::px(3.0))]).plan(1.0)),
            true,
            false,
        ),
        (
            "mirrored reduced blur sigma=16",
            Arc::new(FilterList::new([Filter::Blur(Length::px(16.0))]).plan(1.0)),
            true,
            false,
        ),
        (
            "mirrored mean sigma=400",
            Arc::new(FilterList::new([Filter::Blur(Length::px(400.0))]).plan(1.0)),
            true,
            false,
        ),
        (
            "unreduced drop-shadow sigma=3.5",
            Arc::new(
                FilterList::new([Filter::DropShadow(
                    DropShadow::new(
                        Vector::new(7.0, -5.0),
                        Color::from_rgba(0.2, 0.1, 0.8, 0.75),
                    )
                    .with_blur(Length::px(3.5)),
                )])
                .plan(1.0),
            ),
            false,
            true,
        ),
        (
            "reduced drop-shadow sigma=18",
            Arc::new(
                FilterList::new([Filter::DropShadow(
                    DropShadow::new(Vector::new(-9.0, 8.0), Color::from_rgba(0.1, 0.6, 0.2, 0.8))
                        .with_blur(Length::px(18.0)),
                )])
                .plan(1.0),
            ),
            false,
            false,
        ),
        ("text shadows", text_shadows_plan, false, false),
        (
            "multi-pass blur -> brightness -> shadow -> blur",
            Arc::new(
                FilterList::new([
                    Filter::Blur(Length::px(4.0)),
                    Filter::Brightness(1.2),
                    Filter::DropShadow(
                        DropShadow::new(
                            Vector::new(5.0, 3.0),
                            Color::from_rgba(0.8, 0.1, 0.3, 0.7),
                        )
                        .with_blur(Length::px(6.0)),
                    ),
                    Filter::Blur(Length::px(12.0)),
                ])
                .plan(1.0),
            ),
            false,
            true,
        ),
    ];

    let _reset = ResetTextureLimit;
    // Compute untiled GPU reference and CPU reference once per case.
    let mut references = Vec::with_capacity(cases.len());
    crate::diagnostics::configure(|s| s.max_texture_size = None);
    for (label, plan, mirrored, use_corners) in &cases {
        let mut job = FilterJob::new(
            Arc::clone(plan),
            (0, 0),
            source_size,
            1.0,
            use_corners.then_some(corners),
        )
        .with_anchor((11, -7));
        if *mirrored {
            job = job.with_mirror(source_rect);
        }
        let untiled_view = pipelines
            .run(&gpu.device, &gpu.queue, &src_view, source_size, &job, None)
            .expect("untiled GPU run must succeed");
        let untiled = crate::renderer::read_back(gpu, &untiled_view, source_size);
        let expected = cpu_reference_bytes(source_rect, &job, sample_src);
        references.push((*label, job, untiled, expected));
    }

    for limit in [16_u32, 32, 128] {
        crate::diagnostics::configure(|s| s.max_texture_size = Some(limit));
        for (label, job, untiled, expected) in &references {
            let fb_before = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
            let out = pipelines
                .run(&gpu.device, &gpu.queue, &src_view, source_size, job, None)
                .expect("tiny-limit GPU run must succeed");
            let fb_after = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
            assert_eq!(
                fb_after - fb_before,
                0,
                "limit={limit} {label}: must execute 100% on GPU with 0 CPU fallbacks"
            );
            let got = crate::renderer::read_back(gpu, &out, source_size);
            let diff_gpu = max_channel_diff(&got, untiled);
            let diff_cpu = max_channel_diff(&got, expected);
            let tol = if job.plan().precise() && !pipelines.full {
                8
            } else {
                2
            };
            // On the `a = 0.5/255` alpha cutoff, an f16 ULP flips `a = 0` vs
            // `a = 1`, where the 12.92x sRGB toe encodes `rgb <= 3` at `a = 1`.
            let worst_visible_diff = |a: &[u8], b: &[u8]| -> u8 {
                a.as_chunks::<4>()
                    .0
                    .iter()
                    .zip(b.as_chunks::<4>().0.iter())
                    .map(|(p, q)| {
                        if p[3].max(q[3]) <= 1 && p[3].abs_diff(q[3]) <= 1 {
                            p[3].abs_diff(q[3])
                        } else {
                            p.iter()
                                .zip(q.iter())
                                .map(|(x, y)| x.abs_diff(*y))
                                .max()
                                .unwrap_or(0)
                        }
                    })
                    .max()
                    .unwrap_or(0)
            };
            let gpu_tol = if job.plan().precise() && !pipelines.full {
                // Without Rgba32Float intermediates (e.g. GLES/llvmpipe GL),
                // high-gain precise chains magnify a 1-ULP f16 rounding
                // difference between tiled and untiled intermediate reductions.
                tol
            } else {
                1
            };
            assert!(
                worst_visible_diff(&got, untiled) <= gpu_tol,
                "limit={limit} {label}: tiled GPU differed from untiled GPU (raw={diff_gpu}, tol={gpu_tol})"
            );
            assert!(
                worst_visible_diff(&got, expected) <= tol,
                "limit={limit} {label}: GPU differed from CPU reference (raw={diff_cpu}, tol={tol})"
            );
        }
    }

    // 2. Hierarchical 3-level `mirrored_mean` where `n = 300 > 16^2 = 256` at `limit = 16`.
    let wide_size = Size::new(300, 16);
    let wide_rect = TexelRect::new(0, 0, 300, 16);
    let mut wide_bytes = Vec::with_capacity((300 * 16 * 4) as usize);
    for y in 0..16_u32 {
        for x in 0..300_u32 {
            wide_bytes.extend_from_slice(&[
                ((x * 255) / 299) as u8,
                ((y * 255) / 15) as u8,
                if x < 100 { 220 } else { 40 },
                255,
            ]);
        }
    }
    let (_wide_tex, wide_view) = upload_cache_texture(
        &gpu.device,
        &gpu.queue,
        "hierarchical mean src",
        wide_size,
        &wide_bytes,
    );
    let sample_wide = |x: i64, y: i64| -> [u8; 4] {
        if x < 0 || y < 0 || x >= 300 || y >= 16 {
            return [0; 4];
        }
        let at = (usize::try_from(y).unwrap() * 300 + usize::try_from(x).unwrap()) * 4;
        wide_bytes[at..at + 4].try_into().unwrap()
    };
    let mean_job = FilterJob::new(
        Arc::new(FilterList::new([Filter::Blur(Length::px(1000.0))]).plan(1.0)),
        (0, 0),
        Size::new(32, 16),
        1.0,
        None,
    )
    .with_mirror(wide_rect);
    crate::diagnostics::configure(|s| s.max_texture_size = Some(16));
    let fb_before = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
    let mean_out = pipelines
        .run(
            &gpu.device,
            &gpu.queue,
            &wide_view,
            wide_size,
            &mean_job,
            None,
        )
        .expect("hierarchical mirrored_mean must succeed");
    let fb_after = crate::diagnostics::get(|local| &local.gpu_filter_executor_fallbacks);
    assert_eq!(
        fb_after - fb_before,
        0,
        "hierarchical mirrored_mean (n=300, limit=16) must have 0 CPU fallbacks"
    );
    let got_mean = crate::renderer::read_back(gpu, &mean_out, Size::new(32, 16));
    let expected_mean = cpu_reference_bytes(wide_rect, &mean_job, sample_wide);
    let diff = max_channel_diff(&got_mean, &expected_mean);
    assert!(
        diff <= 2,
        "hierarchical mirrored_mean (n=300, limit=16): differed from CPU by {diff} levels (> 2)"
    );
}
