//! Full F lattice ownership is independent of storage windows and P's map.
use super::*;
use crate::{glass_graph::Tile, read::Map64};
use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Font, Pixels, Size, renderer::Headless};

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(
    clippy::too_many_lines,
    reason = "whole and multipart paths share the same multi-frame fixture and pipeline"
)]
fn multipart_f_reads_match_whole_through_motion_and_correction() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let full = Tile::new(-3, -2, 13, 8);
    let left = Tile::new(-3, -2, 5, 8);
    let right = Tile::new(5, -2, 13, 8);
    let allocations = [full, Tile::new(-3, -2, 6, 8), Tile::new(4, -2, 13, 8)];
    let sources: Vec<_> = allocations
        .into_iter()
        .map(|region| {
            let size = Size::new(
                (region.x1 - region.x0) as u32,
                (region.y1 - region.y0) as u32,
            );
            let view = crate::stored_view::StoredView::create(
                &gpu.device,
                &wgpu::TextureDescriptor {
                    label: Some("multipart F independent source"),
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
                },
            );
            let mut bytes = Vec::new();
            for y in region.y0..region.y1 {
                for x in region.x0..region.x1 {
                    // Valid premultiplied storage; strong seam contrast and low alpha.
                    let alpha = if (x + y).rem_euclid(3) == 0 { 64 } else { 192 };
                    bytes.extend_from_slice(&[
                        (x.rem_euclid(7) * 11) as u8,
                        (y.rem_euclid(5) * 13) as u8,
                        37,
                        alpha,
                    ]);
                }
            }
            gpu.queue.write_texture(
                view.render().texture().as_image_copy(),
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 4),
                    rows_per_image: None,
                },
                view.render().texture().size(),
            );
            view
        })
        .collect();
    let size = Size::new(16, 10);
    let clip = Rectangle::with_size(Size::new(16., 10.));
    let content = Rectangle::with_size(Size::new(8., 4.));
    let mut seen_nonconstant = false;
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let target = gpu
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("multipart F output"),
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
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut pipeline = ContextPipeline::new(&gpu.device, &gpu.queue, format);
        for progress in [-1., 0., 0.3, 0.63] {
            for nested in 0..3 {
                let mut role = crate::ContextPlane::new(
                    crate::TextureCache::new(),
                    content,
                    content,
                    Matrix3d::with_translation(2.375, 2.625, 0.),
                );
                role.opacity = 0.625;
                role.warp = Some(crate::warp::SampleWarp {
                    warp: crate::Genie::new(progress, crate::GenieShape::default()).into(),
                    content,
                    corners: 0.75.into(),
                    reader: None,
                });
                if progress < 0. {
                    role.warp = None;
                }
                let canonical = ContextPrimitive::shading_reads(
                    &[role.clone()],
                    Affine::IDENTITY,
                    vec![Some((sources[0].read(), Size::new(16, 10)))],
                );
                let canonical_geometry =
                    canonical_role_params(&role, Affine::IDENTITY, Size::new(16, 10)).unwrap();
                let map = match nested {
                    0 => Map64::IDENTITY,
                    1 => Map64::translate(0.375, -0.625).then_after(Map64::scale(1.25, 0.875)),
                    _ => Map64([1.25, 0., 0.375, 0., 0.875, -0.625, 0.0125, -0.01, 1.]),
                };
                let make = |split: bool, reversed: bool| {
                    let mut parts = if split {
                        vec![
                            (sources[1].read(), allocations[1], left),
                            (sources[2].read(), allocations[2], right),
                        ]
                    } else {
                        vec![(sources[0].read(), full, full)]
                    };
                    if reversed {
                        parts.reverse();
                    }
                    let (family, samples) = multipart_lattice_read_samples(
                        parts,
                        full,
                        map,
                        &role,
                        Affine::IDENTITY,
                        Some(&canonical_geometry),
                    )
                    .unwrap();
                    let planes: Vec<_> = (0..samples.len())
                        .map(|i| {
                            let mut plane = role.clone();
                            plane.sample_family = family;
                            plane.sample_only = i != 0;
                            plane
                        })
                        .collect();
                    let prepared = crate::context::prepare_gpu(
                        &crate::context::gpu_plan::Cache::default(),
                        &planes,
                        &vec![true; planes.len()],
                        Affine::IDENTITY,
                        clip,
                    )
                    .unwrap();
                    ContextPrimitive::new(&prepared, samples)
                };
                let whole = make(false, false);
                let expected = feature_tests::render(
                    &mut pipeline,
                    &whole,
                    true,
                    gpu,
                    &target,
                    size,
                    clip,
                    false,
                );
                seen_nonconstant |= expected
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|p| p != &expected[0..4]);
                // Independent legacy whole-F mapping is unchanged, including
                // canonical P-domain/warp membership and native-byte decoding.
                if nested == 0 {
                    let old = lattice_read_sample_for_role(
                        sources[0].read(),
                        full,
                        &role,
                        Affine::IDENTITY,
                        canonical[0].as_ref(),
                    );
                    let prepared = crate::context::prepare_gpu(
                        &crate::context::gpu_plan::Cache::default(),
                        &[role.clone()],
                        &[true],
                        Affine::IDENTITY,
                        clip,
                    )
                    .unwrap();
                    let legacy = ContextPrimitive::new(&prepared, vec![old]);
                    assert_eq!(
                        feature_tests::render(
                            &mut pipeline,
                            &legacy,
                            true,
                            gpu,
                            &target,
                            size,
                            clip,
                            false
                        ),
                        expected,
                        "legacy full F progress={progress}"
                    );
                }
                for reversed in [false, true] {
                    for forced in [false, true] {
                        let mut parts = make(true, reversed);
                        parts.force_cpu = forced;
                        parts.budget = 32;
                        assert_eq!(
                            feature_tests::render(
                                &mut pipeline,
                                &parts,
                                false,
                                gpu,
                                &target,
                                size,
                                clip,
                                false
                            ),
                            expected,
                            "F partition format={format:?} progress={progress} nested={nested} reversed={reversed} forced={forced}"
                        );
                    }
                }
            }
        }
    }
    assert!(
        seen_nonconstant,
        "fixture must exercise visible nonconstant source"
    );
}

/// Logical post-filter jobs have separate local source grids even when
/// their destination coverage shares one complete G shape.
#[test]
fn post_filter_job_reads_preserve_unit_lattice_and_minification() {
    let whole = Rectangle::new(iced_core::Point::new(-2.0, -2.0), Size::new(1136.0, 5.0));
    for (left, width, texels) in [
        (-2.0, 1136.0, 1136),
        (-2.0, 1026.0, 1026),
        (1020.0, 114.0, 114),
    ] {
        let bounds = Rectangle::new(iced_core::Point::new(left, -2.0), Size::new(width, 5.0));
        let mut role = crate::ContextPlane::new(
            crate::TextureCache::new(),
            bounds,
            whole,
            Matrix3d::IDENTITY,
        );
        role.shape = Some(whole);
        role.window = Some((whole, 1.0));
        role.sample_owned = Some([left, -2.0, left + width, 3.0]);
        for scale in [1.0, 0.5] {
            let to_device = Affine::with_scale(scale, scale);
            let logical = Size::new(texels, 5);
            let read = semantic_role_read(&role, to_device, logical).unwrap();
            for target_x in [1023, 1055, 1099] {
                let pixel = (if scale == 1.0 { target_x } else { target_x / 2 }, 0);
                let x0 = pixel.0 as f32 / scale - left;
                let y0 = 2.0;
                let step = 1.0 / scale;
                assert_eq!(read.eval(pixel), Some((x0 + step * 0.5, y0 + step * 0.5)));
                let footprint = read.area_footprint(pixel).unwrap();
                assert_eq!(
                    footprint.points,
                    vec![
                        [x0, y0],
                        [x0 + step, y0],
                        [x0 + step, y0 + step],
                        [x0, y0 + step],
                    ]
                );
                let input = read.area_input(pixel, logical).unwrap();
                let plan = crate::snapshot_stencil::mip_plan(
                    &input,
                    None,
                    &mut crate::snapshot_stencil::Work::default(),
                )
                .unwrap();
                let expected = if scale == 1.0 {
                    crate::snapshot_stencil::Class::Point
                } else {
                    crate::snapshot_stencil::Class::Area(crate::snapshot_mip::LevelChoice {
                        level: 0,
                        blend: 0.0,
                    })
                };
                assert_eq!(
                    plan.class, expected,
                    "left={left} width={width} pixel={pixel:?}"
                );
            }
        }
    }
}
