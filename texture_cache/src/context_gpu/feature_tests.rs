//! Feature-selected pipelines retain the exact general shader's bytes.
use super::*;
use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Font, Pixels, Point, Size, renderer::Headless};

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(
    clippy::too_many_lines,
    reason = "one pipeline preserves variant transitions across the complete fixture"
)]
fn specialized_pipelines_match_general_across_feature_transitions() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let size = Size::new(8, 6);
    let clip = Rectangle::with_size(Size::new(8., 6.));
    let content = Rectangle::with_size(Size::new(6., 4.));
    let stored = crate::stored_view::StoredView::create(
        &gpu.device,
        &wgpu::TextureDescriptor {
            label: Some("feature transition source"),
            size: wgpu::Extent3d {
                width: 6,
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
    let source = stored.render().texture();
    let bytes: Vec<u8> = (0..24)
        .flat_map(|i| [40 + i * 3, 80, 25 + i, 160])
        .collect();
    gpu.queue.write_texture(
        source.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(24),
            rows_per_image: None,
        },
        source.size(),
    );
    let source = stored.render().clone();
    let (native, encoded) = stored.read().into_parts();
    assert!(encoded);
    let classes = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mixed Point and AREA class raster"),
        size: source.texture().size(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let class_bytes: Vec<[f32; 4]> = (0..24)
        .map(|i| [if i % 2 == 0 { 1. } else { 0. }, 1., 0., 0.])
        .collect();
    gpu.queue.write_texture(
        classes.as_image_copy(),
        bytemuck::cast_slice(&class_bytes),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(96),
            rows_per_image: None,
        },
        classes.size(),
    );
    let secondary = stored
        .with_area_class(Arc::new(
            classes.create_view(&wgpu::TextureViewDescriptor::default()),
        ))
        .with_area_samples(true);
    let native_inputs = |primitive: &mut ContextPrimitive| {
        for (view, params) in primitive
            .planes
            .iter_mut()
            .chain(&mut primitive.backdrops)
            .flatten()
        {
            *view = native.clone();
            params.extra[2] = 1.;
        }
    };
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("feature transition target"),
            size: wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut selected = ContextPipeline::new(&gpu.device, &gpu.queue, format);
        let mut general = ContextPipeline::new(&gpu.device, &gpu.queue, format);
        assert!(selected.sample_pipeline.iter().all(Option::is_none));
        assert!(selected.compose_exact.iter().all(Option::is_none));
        for (case, (warped, grouped)) in [
            (false, false), // 0: no cuts or depth lines
            (false, false), // 1: partial edges
            (true, false),  // 2: warped ordinary
            (true, true),   // 3: warped Reader/G
            (false, true),  // 4: unwarped Reader/G
            (false, false), // 5: sampling-only witness
            (false, false), // 6: independent F-only warp
            (false, false), // 7: crossing depth lines
            (false, false), // 8: backdrop marker
            (false, false), // 9: back to the original no-cut variant
            (true, false),  // 10: warped projective main read
            (false, false), // 11: independent F-only projective read
            (true, false),  // 12: affine main read, projective dual colour map
            (false, false), // 13: actual identity copy over transparent destination
            (false, false), // 14: one identity plane with fractional rounded coverage
            (false, false), // 15: two storage windows in one sampling family
            (false, false), // 16: decoded primary without an auxiliary read
            (false, false), // 17: a native secondary with mixed Point and AREA classes
            (false, false), // 18: geometry-only AREA
            (false, false), // 19: geometry only on an independent F sample
        ]
        .into_iter()
        .enumerate()
        {
            let frame = if case == 0 || case == 9 {
                Rectangle::new(Point::new(-4., -4.), Size::new(16., 14.))
            } else {
                content
            };
            let mut planes: Vec<_> = (0..2)
                .map(|i| {
                    // A backdrop marker extends over the entire output
                    // support, as in the public retained-glass adapter.
                    let frame = if case == 8 && i == 0 {
                        Rectangle::new(Point::new(-4., -4.), Size::new(16., 14.))
                    } else {
                        frame
                    };
                    let mut plane = crate::ContextPlane::new(
                        crate::TextureCache::new(),
                        frame,
                        frame,
                        // Grouped Reader/G share their authored outer warp
                        // frame; only Reader's source-domain mask differs.
                        Matrix3d::with_translation(
                            0.25 + if grouped { 0. } else { i as f32 * 0.75 },
                            0.5,
                            0.,
                        ),
                    );
                    plane.opacity = 0.625;
                    plane.filter = crate::FilterQuality::CatmullRom;
                    if case == 7 || case == 10 {
                        plane.transform = Matrix3d::with_translation(3.25, 0.5, 0.)
                            * Matrix3d::with_rotation_y(iced_core::Degrees(if i == 0 {
                                35.
                            } else {
                                -35.
                            }))
                            * Matrix3d::with_translation(-3., 0., 0.);
                        if case == 10 {
                            plane.transform =
                                Matrix3d::with_perspective(Some(18.)) * plane.transform;
                        }
                    }
                    if warped {
                        plane.warp = Some(crate::warp::SampleWarp {
                            warp: crate::Genie::new(0.63, crate::GenieShape::default()).into(),
                            content,
                            corners: 0.75.into(),
                            reader: (i == 0).then_some(crate::warp::SampleReader {
                                bounds: Rectangle::new(Point::new(0., 0.), Size::new(3.75, 4.)),
                                corners: 0.5.into(),
                            }),
                        });
                    }
                    plane
                })
                .collect();
            if case == 13 || case == 14 {
                planes.truncate(1);
                planes[0].transform = Matrix3d::IDENTITY;
                planes[0].opacity = 1.;
                if case == 14 {
                    planes[0].content = Rectangle::new(Point::new(0.25, 0.25), Size::new(5.5, 3.5));
                    planes[0].corners = 0.75.into();
                }
            }
            if case == 15 {
                for (index, plane) in planes.iter_mut().enumerate() {
                    plane.transform = Matrix3d::IDENTITY;
                    plane.opacity = 1.;
                    plane.sample_family = 77;
                    plane.window = Some((content, 1.));
                    let x = index as f32 * 3.;
                    plane.sample_owned = Some([x, 0., x + 3., 4.]);
                    plane.piece = Some(vec![
                        Point::new(x, 0.),
                        Point::new(x + 3., 0.),
                        Point::new(x + 3., 4.),
                        Point::new(x, 4.),
                    ]);
                }
            }
            if case == 17 || case == 18 {
                planes.truncate(1);
                planes[0].transform = Matrix3d::with_scale(0.5, 0.5, 1.0);
            }
            // A clipped-out owner remains a sampling witness in the same
            // primitive; active feature detection must inspect all inputs.
            if case == 5 {
                planes[1].sample_only = true;
            }
            let mut prepared = crate::context::prepare_gpu(
                &crate::context::gpu_plan::Cache::default(),
                &planes,
                &vec![true; planes.len()],
                Affine::IDENTITY,
                clip,
            )
            .unwrap();
            if grouped || case == 8 {
                // A logical Reader/G pair has one painting rank. Public
                // group adapters make the same assignment before planning.
                let mut exact = crate::context::exact_elements(&planes, Affine::IDENTITY);
                for element in &mut exact {
                    element.painting = if grouped {
                        0
                    } else if element.plane == 0 {
                        2
                    } else {
                        1
                    };
                }
                prepared.plan = Arc::new(crate::context::gpu_plan::build(
                    &crate::context::certified::Context::new(exact),
                    prepared.plan.origin,
                    prepared.plan.size,
                ));
            }
            if case == 8 {
                prepared.marker = Some(0);
            }
            let samples = ContextPrimitive::shading(
                &planes,
                Affine::IDENTITY,
                vec![Some((Arc::clone(&source), Size::new(6, 4))); planes.len()],
            );
            let groups: Vec<Option<crate::coverage::run::Group>> = if grouped {
                use crate::coverage::run::{Group, GroupMode, GroupRole};
                [GroupRole::Reader, GroupRole::Picture]
                    .into_iter()
                    .map(|role| {
                        Some(Group {
                            identity: 1,
                            opacity: crate::coverage::q32(0.625).unwrap(),
                            role,
                            mode: GroupMode::FilteredGroup,
                        })
                    })
                    .collect()
            } else {
                vec![None; planes.len()]
            };
            // Validate the fixture's logical group independently of shader
            // selection. This catches invalid shared-rank/frame premises
            // before either reference or selected pipeline is prepared.
            let elements: Vec<_> = prepared
                .plan
                .context
                .elements
                .iter()
                .map(|e| crate::coverage::run::RunElement {
                    footprint: &e.footprint,
                    block: e.block,
                    op: crate::coverage::run::ElementOp::Over,
                })
                .collect();
            let paintings: Vec<_> = prepared
                .plan
                .context
                .elements
                .iter()
                .map(|e| e.painting)
                .collect();
            let roles: Vec<_> = prepared
                .plan
                .context
                .elements
                .iter()
                .map(|e| groups[e.plane].clone())
                .collect();
            crate::coverage::run::validate_groups(&elements, &paintings, &roles, 0, 0)
                .expect("valid logical role metadata");
            for forced in [false, true] {
                eprintln!(
                    "feature transition {format:?} case={case} warp={warped} groups={grouped} forced={forced}"
                );
                let mut primitive =
                    ContextPrimitive::new(&prepared, samples.clone()).with_groups(groups.clone());
                if case != 16 {
                    native_inputs(&mut primitive);
                }
                if case == 13 || case == 14 {
                    assert_eq!(
                        primitive.planes[0].as_ref().unwrap().1.extra[1],
                        1.,
                        "actual identity predicate"
                    );
                    assert_ne!(
                        primitive.pipeline_features().1 & 16,
                        0,
                        "one actual identity plane specialization"
                    );
                    // A nongeometric retained source is still an actual
                    // source slot. Equal family identity cannot prove one
                    // physical input, even with only one visible element.
                    let mut witnessed = primitive.clone();
                    witnessed.planes.push(witnessed.planes[0].clone());
                    witnessed.ops.push(crate::runs::RunOp::Over);
                    witnessed.groups.push(None);
                    witnessed.backdrops.push(None);
                    for (_, params) in witnessed.planes.iter_mut().flatten() {
                        params.family[0] = 77;
                    }
                    assert_eq!(
                        witnessed.pipeline_features().1 & 16,
                        0,
                        "sampling-only sibling forbids single-source proof"
                    );
                    // Pure eligibility rejection controls, never rendered
                    // or installed in a plan cache. Pixel oracles below use
                    // their full geometry/roles prepared before capture.
                    let mut general_only = primitive.clone();
                    general_only.ops[0] = crate::runs::RunOp::Replace { opacity: 1. };
                    assert_eq!(
                        general_only.pipeline_features().1 & 16,
                        0,
                        "Replace is not ordinary Over"
                    );
                    let mut general_only = primitive.clone();
                    general_only.backdrops[0] = general_only.planes[0].clone();
                    assert_eq!(
                        general_only.pipeline_features().1 & 16,
                        0,
                        "independent F is a second read stream"
                    );
                    let mut general_only = primitive.clone();
                    general_only.planes[0].as_mut().unwrap().1.family[3] = 1;
                    assert_eq!(
                        general_only.pipeline_features().1 & 16,
                        0,
                        "dual F map is not a plain identity source"
                    );
                    let mut general_only = primitive.clone();
                    general_only.marker = Some(0);
                    assert_eq!(
                        general_only.pipeline_features().1 & 16,
                        0,
                        "partition marker needs general semantics"
                    );
                    let mut general_only = primitive.clone();
                    general_only.groups[0] = Some(crate::coverage::run::Group {
                        identity: 1,
                        opacity: crate::coverage::q32(1.).unwrap(),
                        role: crate::coverage::run::GroupRole::Reader,
                        mode: crate::coverage::run::GroupMode::FilteredGroup,
                    });
                    assert_eq!(
                        general_only.pipeline_features().1 & 16,
                        0,
                        "a Reader-only group is not ordinary Over"
                    );
                    let mut without_identity_payload = primitive.clone();
                    without_identity_payload.planes[0].as_mut().unwrap().1.extra[1] = 0.;
                    assert_ne!(
                        without_identity_payload.pipeline_features().1 & 16,
                        0,
                        "the atlas identity payload is independent of single Over selection"
                    );
                }
                if case == 15 {
                    assert_eq!(
                        primitive.pipeline_features().1 & 16,
                        0,
                        "two windows are not one actual source"
                    );
                }
                if case == 6 || case == 11 {
                    // F can be warped while every P sample is ordinary.
                    // Its feature must be included in pipeline selection.
                    let mut filtered = planes[0].clone();
                    if case == 6 {
                        filtered.warp = Some(crate::warp::SampleWarp {
                            warp: crate::Genie::new(0.63, crate::GenieShape::default()).into(),
                            content,
                            corners: 0.75.into(),
                            reader: None,
                        });
                    } else {
                        filtered.transform = Matrix3d::with_perspective(Some(18.))
                            * Matrix3d::with_rotation_y(iced_core::Degrees(35.));
                    }
                    primitive = primitive.with_backdrops(ContextPrimitive::shading(
                        &[filtered],
                        Affine::IDENTITY,
                        vec![Some((Arc::clone(&source), Size::new(6, 4)))],
                    ));
                    native_inputs(&mut primitive);
                    assert_eq!(
                        primitive.pipeline_features().0,
                        if case == 6 { 1 } else { 2 }
                    );
                }
                if case == 12 {
                    let (_, params) = primitive.planes[0].as_mut().unwrap();
                    assert_eq!(&params.w[..3], &[0., 0., 1.]);
                    params.colour_read = crate::read::ReadMap::new(
                        crate::read::Map64([1., 0., 0., 0., 1., 0., 0.04, 0.02, 1.]),
                        content,
                        (6., 4.),
                    )
                    .unwrap()
                    .uniform();
                    params.colour_grid = [6., 4., 0., 0.];
                    params.family[3] = 1;
                    params.extra[1] = 0.;
                    params.extra[3] = crate::FilterQuality::Bilinear.shader_mode();
                    assert_eq!(
                        primitive.pipeline_features().0,
                        3 | shader_source::SAMPLE_AUXILIARY
                    );
                }
                if case == 16 {
                    assert_eq!(primitive.pipeline_features().0, 4);
                }
                if case == 17 {
                    primitive =
                        primitive.with_snapshot_areas(vec![Some((secondary.read(), (0, 0)))]);
                    assert_eq!(
                        primitive.pipeline_features().0,
                        shader_source::SAMPLE_AUXILIARY
                    );
                }
                if case == 18 || case == 19 {
                    let mut sample = primitive.planes[0].clone();
                    sample.as_mut().unwrap().1.enable_snapshot_geometry();
                    if case == 18 {
                        primitive.planes[0] = sample;
                    } else {
                        primitive = primitive.with_backdrops(vec![sample]);
                    }
                    assert_eq!(
                        primitive.pipeline_features().0,
                        shader_source::SAMPLE_AUXILIARY
                    );
                }
                let (_, features) = primitive.pipeline_features();
                if case == 0 || case == 9 {
                    assert_eq!(features, 0, "fully covering ordinary fixture");
                }
                if case == 1 {
                    assert_ne!(features & 8, 0, "partial-edge fixture has cuts");
                }
                if case == 7 {
                    assert_ne!(features & 2, 0, "crossing-depth fixture has depth lines");
                }
                if case == 8 {
                    assert_ne!(features & 4, 0, "marker fixture retains its marker");
                }
                if case == 10 {
                    assert_eq!(
                        primitive.pipeline_features().0,
                        3,
                        "warped perspective fixture"
                    );
                }
                primitive.force_cpu = forced;
                primitive.budget = 32;
                let mut reference = primitive.clone();
                if case < 16 {
                    for (view, params) in reference
                        .planes
                        .iter_mut()
                        .chain(&mut reference.backdrops)
                        .flatten()
                    {
                        *view = source.clone();
                        params.extra[2] = 0.;
                    }
                }
                let expected = render(
                    &mut general,
                    &reference,
                    true,
                    gpu,
                    &view,
                    size,
                    clip,
                    case == 13,
                );
                let actual = render(
                    &mut selected,
                    &primitive,
                    false,
                    gpu,
                    &view,
                    size,
                    clip,
                    case == 13,
                );
                assert_eq!(
                    actual, expected,
                    "{format:?} case={case} warp={warped} groups={grouped} forced={forced}"
                );
                if case == 1 && format == wgpu::TextureFormat::Rgba8UnormSrgb {
                    // Two patterned, translucent planes. With four texels even
                    // a single row needs several dispatches, and the packed
                    // plan spans several 4x4 layers. Check the translated grid,
                    // scissor, and the exact correction path on both axes.
                    let mut translated = primitive.clone().in_grid(Vector::new(-1., 1.));
                    let scissor = Rectangle {
                        x: 2,
                        y: 1,
                        width: 5,
                        height: 3,
                    };
                    let initial = [23, 41, 59, 255];
                    translated.budget = ATLAS_BUDGET;
                    let whole = render_scissored(
                        &mut selected,
                        &translated,
                        false,
                        gpu,
                        &view,
                        size,
                        clip,
                        initial,
                        scissor,
                    );
                    let pixels = whole.as_chunks::<4>().0;
                    let at = |x, y| pixels[(y * size.width + x) as usize];
                    assert_eq!(at(1, 1), initial);
                    assert_eq!(at(2, 4), initial);
                    assert_ne!(at(2, 1), initial);
                    assert_ne!(at(6, 3), initial);
                    assert_ne!(at(2, 1), at(6, 3));
                    let before = segment_metrics().submissions;
                    let normal_limit = selected.packing_limit;
                    selected.packing_limit = 4;
                    translated.budget = 4;
                    let split = render_scissored(
                        &mut selected,
                        &translated,
                        false,
                        gpu,
                        &view,
                        size,
                        clip,
                        initial,
                        scissor,
                    );
                    selected.packing_limit = normal_limit;
                    assert!(segment_metrics().submissions - before > u64::from(scissor.height));
                    assert_eq!(whole, split, "segmented atlas and plan, forced={forced}");
                }
                if case == 17 && !forced {
                    reference.planes[0].as_mut().unwrap().1.snapshot_area[2] = 0.0;
                    let primary_only = render(
                        &mut general,
                        &reference,
                        true,
                        gpu,
                        &view,
                        size,
                        clip,
                        false,
                    );
                    assert_ne!(
                        actual, primary_only,
                        "the class raster selects secondary bytes"
                    );
                }
                assert_eq!(selected.fixed_constructions, 0);
                if case == 0 {
                    assert_eq!(
                        selected.sample_features_built,
                        [0],
                        "affine source compiled an unused projective divider"
                    );
                    assert!(
                        selected
                            .compose_features_built
                            .iter()
                            .all(|features| *features == 0),
                        "ordinary full plan constructed unused shader paths: {:?}",
                        selected.compose_features_built
                    );
                    assert!(selected.sample_pipeline[0].is_some());
                    assert!(
                        selected.sample_pipeline[1..].iter().all(Option::is_none),
                        "unused sample variants"
                    );
                    assert!(selected.compose_exact[0].is_some());
                    assert!(
                        selected.compose_exact[1..].iter().all(Option::is_none),
                        "unused compose variants"
                    );
                }
            }
        }
        let built: Vec<_> = selected
            .sample_pipeline
            .iter()
            .enumerate()
            .filter_map(|(index, pipeline)| pipeline.is_some().then_some(index))
            .collect();
        assert_eq!(built, [0, 1, 2, 3, 4, 8, 11]);
        assert_eq!(
            general.sample_features_built,
            [shader_source::SAMPLE_GENERAL as u32]
        );
        assert_eq!(selected.sample_features_built.len(), built.len());
        for bit in [1, 2, 4, 8] {
            assert!(selected.compose_features_built.iter().any(|f| f & bit != 0));
        }
        assert_eq!(general.compose_features_built, [15]);
        assert_eq!(
            selected.compose_features_built.len(),
            selected
                .compose_exact
                .iter()
                .filter(|p| p.is_some())
                .count(),
            "a repeated feature combination must reuse its pipeline"
        );
        assert!(selected.compose_fixed.iter().all(Option::is_none));
    }
}

/// Motion exercises a single ordinary plane with subpixel placement. It
/// has the same one-entry Stage C fold as its preceding identity plane.
#[test]
#[ignore = "needs a GPU adapter"]
#[allow(
    clippy::too_many_lines,
    reason = "both attachment formats exercise the same retained pipeline and exact byte controls"
)]
fn single_nonidentity_over_reuses_the_exact_cut_pipeline() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let source_size = Size::new(6, 4);
    let source = half_alpha_group_storage(gpu, source_size);
    let bytes: Vec<_> = (0_u8..24)
        .flat_map(|i| [5 + 4 * i, 35 + i, 60 + 2 * i, i.wrapping_mul(37)])
        .collect();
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
    let target_size = Size::new(8, 6);
    let clip = Rectangle::with_size(Size::new(8., 6.));
    let bounds = Rectangle::with_size(Size::new(6., 4.));
    let primitive = |transform, opacity| {
        let mut plane =
            crate::ContextPlane::new(crate::TextureCache::new(), bounds, bounds, transform);
        plane.content = Rectangle::new(Point::new(0.25, 0.25), Size::new(5.5, 3.5));
        plane.corners = 0.75.into();
        plane.opacity = opacity;
        plane.filter = crate::FilterQuality::Bilinear;
        let planes = [plane];
        let prepared = crate::context::prepare_gpu(
            &crate::context::gpu_plan::Cache::default(),
            &planes,
            &[true],
            Affine::IDENTITY,
            clip,
        )
        .expect("visible single plane");
        let samples = ContextPrimitive::shading_reads(
            &planes,
            Affine::IDENTITY,
            vec![Some((source.read(), source_size))],
        );
        ContextPrimitive::new(&prepared, samples)
    };
    let identity = primitive(Matrix3d::IDENTITY, 1.);
    let motion = primitive(Matrix3d::with_translation(0.25, 0.5, 0.), 0.625);
    assert_eq!(identity.planes[0].as_ref().unwrap().1.extra[1], 1.);
    let motion_params = &motion.planes[0].as_ref().unwrap().1;
    assert_eq!(motion_params.extra[0], 0.625);
    assert_eq!(motion_params.extra[1], 0.);
    assert!(identity.plan.cut > 0 && motion.plan.cut > 0);
    assert_eq!(identity.pipeline_features().1, 24);

    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("single ordinary cut composition target"),
            size: wgpu::Extent3d {
                width: target_size.width,
                height: target_size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut selected = ContextPipeline::new(&gpu.device, &gpu.queue, format);
        let mut general = ContextPipeline::new(&gpu.device, &gpu.queue, format);
        let identity_bytes = render(
            &mut selected,
            &identity,
            false,
            gpu,
            &view,
            target_size,
            clip,
            true,
        );
        assert!(
            selected.sample_features_built.is_empty(),
            "certified identity built a resampling pipeline"
        );
        let scissor = Rectangle {
            x: 1,
            y: 1,
            width: 3,
            height: 2,
        };
        let prefix = [74, 38, 19, 127];
        let expected = render_with_initial(
            &mut general,
            &identity,
            true,
            gpu,
            &view,
            target_size,
            clip,
            prefix,
        );
        let actual = render_scissored(
            &mut selected,
            &identity,
            false,
            gpu,
            &view,
            target_size,
            clip,
            prefix,
            scissor,
        );
        for y in 0..target_size.height {
            for x in 0..target_size.width {
                let i = ((y * target_size.width + x) * 4) as usize;
                let expected = if x >= scissor.x
                    && y >= scissor.y
                    && x < scissor.x + scissor.width
                    && y < scissor.y + scissor.height
                {
                    &expected[i..i + 4]
                } else {
                    &prefix
                };
                assert_eq!(&actual[i..i + 4], expected, "{format:?} scissor at {x},{y}");
            }
        }
        for transparent in [false, true] {
            let actual = render(
                &mut selected,
                &motion,
                false,
                gpu,
                &view,
                target_size,
                clip,
                transparent,
            );
            let expected = render(
                &mut general,
                &motion,
                true,
                gpu,
                &view,
                target_size,
                clip,
                transparent,
            );
            assert_eq!(actual, expected, "{format:?}, transparent={transparent}");
            if transparent {
                assert_ne!(actual, identity_bytes, "nonidentity samples are visible");
            }
        }
        // A fractional cut mixes the original translucent destination with
        // the exact Over. Check both directions of the colour interpolation
        // against the same-frame CPU decision at the actual cut pixels.
        for input in [&identity, &motion] {
            let mut forced = input.clone();
            forced.force_cpu = true;
            for prefix in [[0, 0, 0, 0], [10, 1, 16, 3], [150, 10, 145, 128]] {
                let actual = render_with_initial(
                    &mut selected,
                    input,
                    false,
                    gpu,
                    &view,
                    target_size,
                    clip,
                    prefix,
                );
                let expected = render_with_initial(
                    &mut general,
                    &forced,
                    true,
                    gpu,
                    &view,
                    target_size,
                    clip,
                    prefix,
                );
                assert_eq!(actual, expected, "{format:?}, prefix={prefix:?}");
            }
        }
        assert_eq!(motion.pipeline_features().1, 24, "{format:?}");
        assert!(selected.compose_features_built.is_empty(), "{format:?}");
        for quality in [crate::FilterQuality::CatmullRom, crate::FilterQuality::Snap] {
            let mut moving = motion.clone();
            moving.planes[0].as_mut().unwrap().1.extra[3] = quality.shader_mode();
            for initial in [[0, 0, 0, 0], [143, 88, 60, 163]] {
                let got = render_with_initial(
                    &mut selected,
                    &moving,
                    false,
                    gpu,
                    &view,
                    target_size,
                    clip,
                    initial,
                );
                let expected = render_with_initial(
                    &mut general,
                    &moving,
                    true,
                    gpu,
                    &view,
                    target_size,
                    clip,
                    initial,
                );
                assert_eq!(got, expected, "{format:?}, {quality:?}, {initial:?}");
            }
        }
    }
}

fn half_alpha_group_storage(
    gpu: &crate::record::GpuContext,
    size: Size<u32>,
) -> crate::stored_view::StoredView {
    crate::stored_view::StoredView::create(
        &gpu.device,
        &wgpu::TextureDescriptor {
            label: Some("equal semi-transparent group operands"),
            size: wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        },
    )
}

fn half_alpha_group_primitive(
    source: &crate::stored_view::StoredView,
    size: Size<u32>,
    mode: crate::coverage::run::GroupMode,
    reversed: bool,
) -> ContextPrimitive {
    use crate::coverage::run::{Group, GroupRole};

    let bounds = Rectangle::with_size(Size::new(size.width as f32, size.height as f32));
    let planes: Vec<_> = (0..2)
        .map(|_| {
            crate::ContextPlane::new(
                crate::TextureCache::new(),
                bounds,
                bounds,
                Matrix3d::IDENTITY,
            )
        })
        .collect();
    let mut prepared = crate::context::prepare_gpu(
        &crate::context::gpu_plan::Cache::default(),
        &planes,
        &[true, true],
        Affine::IDENTITY,
        bounds,
    )
    .expect("two visible group roles");
    let mut exact = crate::context::exact_elements(&planes, Affine::IDENTITY);
    for element in &mut exact {
        element.painting = 0;
    }
    prepared.plan = Arc::new(crate::context::gpu_plan::build(
        &crate::context::certified::Context::new(exact),
        prepared.plan.origin,
        prepared.plan.size,
    ));
    let mut roles = [GroupRole::Reader, GroupRole::Picture];
    if reversed {
        roles.reverse();
    }
    let groups = roles
        .into_iter()
        .map(|role| {
            Some(Group {
                identity: 0,
                opacity: crate::coverage::q32(1.0).unwrap(),
                role,
                mode,
            })
        })
        .collect();
    let samples = ContextPrimitive::shading_reads(
        &planes,
        Affine::IDENTITY,
        vec![Some((source.read(), size)); 2],
    );
    ContextPrimitive::new(&prepared, samples).with_groups(groups)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn context_texture_descriptors_follow_work_and_reuse_warm_sizes() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let mut pipeline =
        ContextPipeline::new(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb);
    let mut first = None;
    for size in [Size::new(1, 1), Size::new(7, 3), Size::new(1, 1)] {
        let source = half_alpha_group_storage(gpu, size);
        let primitive = half_alpha_group_primitive(
            &source,
            size,
            crate::coverage::run::GroupMode::BackdropPicture,
            false,
        );
        primitive.prepare(
            &mut pipeline,
            &gpu.device,
            &gpu.queue,
            &Rectangle::with_size(Size::new(size.width as f32, size.height as f32)),
            &Viewport::with_physical_size(size, 1.),
        );
        let drawn = &pipeline.drawn[&primitive.id];
        let samples = &drawn.atlas_texture;
        let masks = &drawn.mask_texture;
        let data = drawn.data.as_ref().unwrap();
        assert_eq!(
            (samples.width(), samples.height()),
            (2 * size.width, size.height)
        );
        assert_eq!((masks.width(), masks.height()), (1, 1));
        let words = primitive.plan.texels.len() + 4;
        assert_eq!(
            (data.width(), data.height()),
            (words.next_power_of_two() as u32, 1)
        );
        if size.width == 1 {
            let handles = (samples.clone(), masks.clone(), data.clone());
            if let Some(previous) = first.replace(handles.clone()) {
                assert_eq!(handles, previous);
            }
        }
        pipeline.trim();
    }
    // At 16 bytes per sample texel the tiny atlas fits this budget, while
    // the 14x3 one must be evicted regardless of its position in the pool.
    trim_pool(&mut pipeline.atlas_pool, 32);
    assert_eq!(pipeline.atlas_pool, [first.unwrap().0]);
}

/// Equal operands must still retain their different Reader/Picture roles.
/// Black eliminates transfer-function ambiguity; two alpha-128 operands
/// compose to round(128 + 128*(255-128)/255) = 192 over transparency.
#[test]
#[ignore = "needs a GPU adapter"]
fn named_group_equal_half_alpha_operands_keep_both_roles() {
    use crate::coverage::run::GroupMode;

    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let size = Size::new(4, 4);
    let bounds = Rectangle::with_size(Size::new(4.0, 4.0));
    let source = half_alpha_group_storage(gpu, size);
    gpu.queue.write_texture(
        source.render().texture().as_image_copy(),
        &[0, 0, 0, 128].repeat(16),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: None,
        },
        source.render().texture().size(),
    );
    let target = half_alpha_group_storage(gpu, size);
    let mut pipeline =
        ContextPipeline::new(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb);
    let mut failures = Vec::new();
    for (mode, alpha) in [
        (GroupMode::BackdropPicture, 192),
        (GroupMode::NamedFilteredGroup, 128),
        (GroupMode::NamedBackdropPicture, 192),
    ] {
        for reversed in [false, true] {
            let mut primitive = half_alpha_group_primitive(&source, size, mode, reversed);
            let expected = [0, 0, 0, alpha].repeat(16);
            primitive.force_cpu = true;
            let exact = render(
                &mut pipeline,
                &primitive,
                true,
                gpu,
                target.render(),
                size,
                bounds,
                true,
            );
            assert_eq!(
                exact, expected,
                "exact CPU group oracle {mode:?}, reversed={reversed}"
            );
            primitive.force_cpu = false;
            for general in [false, true] {
                let actual = render(
                    &mut pipeline,
                    &primitive,
                    general,
                    gpu,
                    target.render(),
                    size,
                    bounds,
                    true,
                );
                if actual != expected {
                    failures.push(format!("{mode:?}, reversed={reversed}, general={general}: actual {:?}, expected {:?}", &actual[..4], &expected[..4]));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[allow(
    clippy::too_many_arguments,
    reason = "the comparison helper takes the target, viewport and pipeline mode explicitly"
)]
pub(super) fn render(
    pipeline: &mut ContextPipeline,
    primitive: &ContextPrimitive,
    general: bool,
    gpu: &crate::record::GpuContext,
    target: &wgpu::TextureView,
    size: Size<u32>,
    clip: Rectangle,
    transparent: bool,
) -> Vec<u8> {
    let initial = if transparent {
        [0; 4]
    } else {
        [23, 41, 59, 255]
    };
    render_with_initial(
        pipeline, primitive, general, gpu, target, size, clip, initial,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_with_initial(
    pipeline: &mut ContextPipeline,
    primitive: &ContextPrimitive,
    general: bool,
    gpu: &crate::record::GpuContext,
    target: &wgpu::TextureView,
    size: Size<u32>,
    clip: Rectangle,
    initial: [u8; 4],
) -> Vec<u8> {
    render_scissored(
        pipeline,
        primitive,
        general,
        gpu,
        target,
        size,
        clip,
        initial,
        Rectangle {
            x: 0,
            y: 0,
            width: size.width,
            height: size.height,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn render_scissored(
    pipeline: &mut ContextPipeline,
    primitive: &ContextPrimitive,
    general: bool,
    gpu: &crate::record::GpuContext,
    target: &wgpu::TextureView,
    size: Size<u32>,
    clip: Rectangle,
    initial: [u8; 4],
    scissor: Rectangle<u32>,
) -> Vec<u8> {
    let mut primitive = primitive.clone();
    primitive.general_pipelines = general;
    gpu.queue.write_texture(
        target.texture().as_image_copy(),
        &initial.repeat((size.width * size.height) as usize),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width * 4),
            rows_per_image: None,
        },
        target.texture().size(),
    );
    for_each_band(target, || {
        primitive.prepare(
            pipeline,
            &gpu.device,
            &gpu.queue,
            &clip,
            &Viewport::with_physical_size(size, 1.),
        );
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        primitive.render(pipeline, &mut encoder, target, &scissor);
        gpu.queue.submit(Some(encoder.finish()));
        pipeline.trim();
    });
    crate::renderer::read_back(gpu, target, size)
}
fn opaque_named_group_primitive(
    prefix: &crate::stored_view::StoredView,
    reader: &crate::stored_view::StoredView,
    picture: &crate::stored_view::StoredView,
    size: Size<u32>,
    reversed: bool,
) -> ContextPrimitive {
    use crate::coverage::run::{Group, GroupMode, GroupRole};

    let bounds = Rectangle::with_size(Size::new(size.width as f32, size.height as f32));
    let planes: Vec<_> = (0..3)
        .map(|_| {
            crate::ContextPlane::new(
                crate::TextureCache::new(),
                bounds,
                bounds,
                Matrix3d::IDENTITY,
            )
        })
        .collect();
    let mut prepared = crate::context::prepare_gpu(
        &crate::context::gpu_plan::Cache::default(),
        &planes,
        &[true; 3],
        Affine::IDENTITY,
        bounds,
    )
    .expect("prefix and both group roles are visible");
    let mut exact = crate::context::exact_elements(&planes, Affine::IDENTITY);
    for (index, element) in exact.iter_mut().enumerate() {
        element.painting = usize::from(index != 0);
    }
    prepared.plan = Arc::new(crate::context::gpu_plan::build(
        &crate::context::certified::Context::new(exact),
        prepared.plan.origin,
        prepared.plan.size,
    ));
    let mut roles = [GroupRole::Reader, GroupRole::Picture];
    let mut views = [reader, picture];
    if reversed {
        roles.reverse();
        views.reverse();
    }
    let groups = std::iter::once(None)
        .chain(roles.into_iter().map(|role| {
            Some(Group {
                identity: 0,
                opacity: crate::coverage::q32(1.0).unwrap(),
                role,
                mode: GroupMode::NamedBackdropPicture,
            })
        }))
        .collect();
    let samples = ContextPrimitive::shading_reads(
        &planes,
        Affine::IDENTITY,
        std::iter::once(prefix)
            .chain(views)
            .map(|view| Some((view.read(), size)))
            .collect(),
    );
    ContextPrimitive::new(&prepared, samples).with_groups(groups)
}

/// Opaque black F behind half-alpha black P covers the white target prefix
/// completely. Any nonzero RGB is leaked target retention, independently
/// of transfer functions, role order, and the GPU's selected compose path.
#[test]
#[ignore = "needs a GPU adapter"]
fn named_group_opaque_backdrop_retains_none_of_the_target_prefix() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let size = Size::new(4, 4);
    let bounds = Rectangle::with_size(Size::new(4.0, 4.0));
    let [prefix, reader, picture] = [[255; 4], [0, 0, 0, 255], [0, 0, 0, 128]].map(|color| {
        let source = half_alpha_group_storage(gpu, size);
        gpu.queue.write_texture(
            source.render().texture().as_image_copy(),
            &color.repeat(16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: None,
            },
            source.render().texture().size(),
        );
        source
    });
    let expected = [0, 0, 0, 255].repeat(16);
    let mut failures = Vec::new();
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("opaque NamedBackdrop target retention"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut pipeline = ContextPipeline::new(&gpu.device, &gpu.queue, format);
        for reversed in [false, true] {
            let mut primitive =
                opaque_named_group_primitive(&prefix, &reader, &picture, size, reversed);
            primitive.force_cpu = true;
            let exact = render(
                &mut pipeline,
                &primitive,
                true,
                gpu,
                &view,
                size,
                bounds,
                true,
            );
            assert_eq!(
                exact, expected,
                "exact CPU oracle {format:?}, reversed={reversed}"
            );
            primitive.force_cpu = false;
            for general in [false, true] {
                let actual = render(
                    &mut pipeline,
                    &primitive,
                    general,
                    gpu,
                    &view,
                    size,
                    bounds,
                    true,
                );
                if actual != expected {
                    failures.push(format!(
                        "{format:?}, reversed={reversed}, general={general}: actual {:?}, expected {:?}",
                        &actual[..4], &expected[..4],
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn half_pixel_root_scope(
    gpu: &crate::record::GpuContext,
    size: Size<u32>,
    bounds: Rectangle,
) -> ContextPrimitive {
    use crate::coverage::run::{Group, GroupMode, GroupRole};
    let half_pixel = Rectangle::with_size(Size::new(0.5, 1.));
    let source = half_alpha_group_storage(gpu, size);
    gpu.queue.write_texture(
        source.render().texture().as_image_copy(),
        &[0, 0, 0, 128],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: None,
        },
        source.render().texture().size(),
    );
    let plane = crate::ContextPlane::new(
        crate::TextureCache::new(),
        bounds,
        half_pixel,
        Matrix3d::IDENTITY,
    );
    let prepared = crate::context::prepare_gpu(
        &crate::context::gpu_plan::Cache::default(),
        std::slice::from_ref(&plane),
        &[true],
        Affine::IDENTITY,
        bounds,
    )
    .expect("positive half-pixel Reader");
    let samples = ContextPrimitive::shading_reads(
        &[plane],
        Affine::IDENTITY,
        vec![Some((source.read(), size))],
    );
    ContextPrimitive::new(&prepared, samples).with_groups(vec![Some(Group {
        identity: 0,
        role: GroupRole::Reader,
        mode: GroupMode::BackdropPicture,
        opacity: crate::coverage::q32(1.).unwrap(),
    })])
}

#[test]
#[ignore = "needs a GPU adapter"]
fn authored_scope_gpu_and_exact_fold_over_translucent_native_target() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let size = Size::new(1, 1);
    let bounds = Rectangle::with_size(Size::new(1., 1.));
    let mut primitive = half_pixel_root_scope(gpu, size, bounds);
    primitive.scope_over_target = true;
    primitive.fixed = false;
    let target = half_alpha_group_storage(gpu, size);
    let view = target.render();
    let mut pipeline =
        ContextPipeline::new(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb);
    // The exact half-pixel contains black F with alpha 128/255. Before
    // any rounding the scope thus carries alpha 64/255. Native O has
    // an encoded red of 188 and the same alpha 128/255. Scaling its
    // linear red by 191/255 and applying IEC sRGB gives 165. The
    // terminal alpha is round(64+128*191/255)=160.
    let under = [188, 0, 0, 128];
    let expected = [165, 0, 0, 160];
    for (forced, general) in [(false, false), (false, true), (true, true)] {
        primitive.force_cpu = forced;
        let actual = render_with_initial(
            &mut pipeline,
            &primitive,
            general,
            gpu,
            view,
            size,
            bounds,
            under,
        );
        assert_eq!(actual, expected, "correction={forced}, general={general}");
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn continued_scope_gpu_and_exact_fold_use_distinct_native_histories() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let size = Size::new(1, 1);
    let bounds = Rectangle::with_size(Size::new(1., 1.));
    let outside = half_alpha_group_storage(gpu, size);
    gpu.queue.write_texture(
        outside.render().texture().as_image_copy(),
        &[188, 0, 0, 128],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: None,
        },
        outside.render().texture().size(),
    );
    let (native, encoded) = outside.read().into_parts();
    assert!(encoded);
    let mut primitive = half_pixel_root_scope(gpu, size, bounds);
    primitive.scope_underlay = Some(native);
    primitive.fixed = false;
    let target = half_alpha_group_storage(gpu, size);
    let mut pipeline =
        ContextPipeline::new(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb);
    // The prior native boundary stored [165,0,0,160] from the independent
    // opening-fold case. Inside this Reader's half-pixel, black F retains
    // 127/255 of O and replaces N. Outside it, retain native N. Encoding
    // (decode(165) + decode(188) * 127/255) / 2 gives red 152; alpha is
    // round((160 + 128 + 128 * 127/255) / 2) = 176.
    for (forced, general) in [(false, false), (false, true), (true, true)] {
        primitive.force_cpu = forced;
        let actual = render_with_initial(
            &mut pipeline,
            &primitive,
            general,
            gpu,
            target.render(),
            size,
            bounds,
            [165, 0, 0, 160],
        );
        assert_eq!(
            actual,
            [152, 0, 0, 176],
            "correction={forced}, general={general}"
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(
    clippy::too_many_lines,
    reason = "one retained pipeline proves zero, first correction, reuse and owner retirement in sequence"
)]
fn correction_pipeline_is_built_only_for_actual_corrected_pixels() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let size = Size::new(4, 4);
    let bounds = Rectangle::with_size(Size::new(4., 4.));
    let source = half_alpha_group_storage(gpu, size);
    let expected: Vec<u8> = (0..16)
        .flat_map(|pixel| {
            let shade = if (pixel % 4 + pixel / 4) % 2 == 0 {
                0
            } else {
                255
            };
            [shade, shade, shade, 255]
        })
        .collect();
    gpu.queue.write_texture(
        source.render().texture().as_image_copy(),
        &expected,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: None,
        },
        source.render().texture().size(),
    );
    let plane = crate::ContextPlane::new(
        crate::TextureCache::new(),
        bounds,
        bounds,
        Matrix3d::IDENTITY,
    );
    let prepared = crate::context::prepare_gpu(
        &crate::context::gpu_plan::Cache::default(),
        std::slice::from_ref(&plane),
        &[true],
        Affine::IDENTITY,
        bounds,
    )
    .expect("positive full pixel plane");
    let samples = ContextPrimitive::shading_reads(
        &[plane],
        Affine::IDENTITY,
        vec![Some((source.read(), size))],
    );
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lazy corrector exact endpoint target"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let target = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut primitive = ContextPrimitive::new(&prepared, samples.clone());
        primitive.fixed = false;
        let mut pipeline = ContextPipeline::new(&gpu.device, &gpu.queue, format);
        let held = pipeline.correction.clone();
        let weak = held.pipeline_owner();
        for _ in 0..2 {
            let actual = render(
                &mut pipeline,
                &primitive,
                false,
                gpu,
                &target,
                size,
                bounds,
                false,
            );
            assert_eq!(
                actual, expected,
                "zero-flag independent endpoints {format:?}"
            );
            assert_eq!(
                held.flagged_count(),
                0,
                "the actual zero-flag route was exercised"
            );
            assert_eq!(
                held.build_count(),
                0,
                "zero flags must not construct a correction pipeline"
            );
            assert!(weak.upgrade().unwrap().get().is_none());
        }
        primitive.force_cpu = true;
        for corrected in [16, 32] {
            let actual = render(
                &mut pipeline,
                &primitive,
                false,
                gpu,
                &target,
                size,
                bounds,
                false,
            );
            assert_eq!(
                actual, expected,
                "forced first/repeated correction {format:?}"
            );
            assert_eq!(held.flagged_count(), corrected);
            assert_eq!(
                held.build_count(),
                1,
                "pending clones share one actual pipeline"
            );
            assert!(weak.upgrade().unwrap().get().is_some());
        }
        drop(pipeline);
        assert!(
            weak.upgrade().is_some(),
            "outstanding corrector retains its native owner"
        );
        let fresh = ContextPipeline::new(&gpu.device, &gpu.queue, format);
        assert_eq!(fresh.correction.build_count(), 0);
        assert!(!std::sync::Weak::ptr_eq(
            &weak,
            &fresh.correction.pipeline_owner()
        ));
        drop(held);
        assert!(
            weak.upgrade().is_none(),
            "last clone retires the pipeline slot"
        );
    }
}
