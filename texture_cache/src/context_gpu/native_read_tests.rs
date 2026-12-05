//! Native read capability versus the independent hardware-decoded path.
use super::*;
use iced_core::{Font, Pixels, Size, renderer::Headless};
use wgpu::util::DeviceExt;

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(
    clippy::too_many_lines,
    reason = "the generated storage bytes supply both sides of the decoded and native draw comparison"
)]
fn native_identity_copy_preserves_valid_storage_bytes() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let size = Size::new(256, 256);
    let bounds = Rectangle::with_size(Size::new(size.width as f32, size.height as f32));
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let stored = crate::stored_view::StoredView::create(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("native identity valid bytes"),
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let mut bytes = Vec::new();
        for alpha in 0u8..=255 {
            // Independent D85-valid input construction: decoded RGB <= alpha.
            let cap = (0u8..=255)
                .take_while(|b| {
                    let e = f64::from(*b) / 255.;
                    let l = if e <= 0.04045 {
                        e / 12.92
                    } else {
                        ((e + 0.055) / 1.055).powf(2.4)
                    };
                    l <= f64::from(alpha) / 255.
                })
                .last()
                .unwrap();
            for byte in 0u8..=255 {
                let mut p = [
                    byte.min(cap),
                    (255 - byte).min(cap),
                    (byte ^ 0x55).min(cap),
                    alpha,
                ];
                if format == wgpu::TextureFormat::Bgra8UnormSrgb {
                    p.swap(0, 2);
                }
                bytes.extend(p);
            }
        }
        gpu.queue.write_texture(
            stored.render().texture().as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.width * 4),
                rows_per_image: None,
            },
            stored.render().texture().size(),
        );
        let target = gpu
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("native identity destination"),
                size: stored.render().texture().size(),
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
        let plane = crate::ContextPlane::new(
            crate::TextureCache::new(),
            bounds,
            bounds,
            iced_animate::transform::Matrix3d::IDENTITY,
        );
        let prepared = crate::context::prepare_gpu(
            &crate::context::gpu_plan::Cache::default(),
            std::slice::from_ref(&plane),
            &[true],
            iced_animate::transform::Affine::IDENTITY,
            bounds,
        )
        .unwrap();
        for (encoded, read) in [
            (
                false,
                crate::stored_view::ReadView::decoded(stored.render().clone()),
            ),
            (true, stored.read()),
        ] {
            let samples = ContextPrimitive::shading_reads(
                std::slice::from_ref(&plane),
                iced_animate::transform::Affine::IDENTITY,
                vec![Some((read, size))],
            );
            assert_eq!(
                samples[0].as_ref().unwrap().1.extra[1],
                1.,
                "actual untransformed composite identity"
            );
            let mut pipeline = ContextPipeline::new(&gpu.device, &gpu.queue, format);
            if encoded {
                let mut general = ContextPipeline::new(&gpu.device, &gpu.queue, format);
                for (prefix, grid) in [
                    ([0, 0, 0, 0], Vector::ZERO),
                    ([21, 16, 0, 3], Vector::ZERO),
                    ([37, 13, 124, 128], Vector::new(19., 3.)),
                    ([121, 82, 235, 255], Vector::new(-7., -2.)),
                ] {
                    let primitive = ContextPrimitive::new(&prepared, samples.clone()).in_grid(grid);
                    let selected = super::feature_tests::render_with_initial(
                        &mut pipeline,
                        &primitive,
                        false,
                        gpu,
                        &target,
                        size,
                        bounds,
                        prefix,
                    );
                    assert!(pipeline.identity.is_some(), "whole native texel path");
                    let reference = super::feature_tests::render_with_initial(
                        &mut general,
                        &primitive,
                        true,
                        gpu,
                        &target,
                        size,
                        bounds,
                        prefix,
                    );
                    assert!(
                        selected == reference,
                        "{format:?}, prefix={prefix:?}, first mismatch={:?}",
                        selected.iter().zip(reference).position(|(s, r)| *s != r)
                    );
                }
            }
            for forced in [false, true] {
                let mut primitive = ContextPrimitive::new(&prepared, samples.clone());
                primitive.force_cpu = forced;
                let actual = super::feature_tests::render(
                    &mut pipeline,
                    &primitive,
                    !encoded,
                    gpu,
                    &target,
                    size,
                    bounds,
                    true,
                );
                assert!(
                    actual == bytes,
                    "identity bytes changed: {format:?} native={encoded} forced={forced}; first={:?}",
                    actual.iter().zip(&bytes).position(|(a, b)| a != b)
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn reader_native_owner_pins_its_version_across_frame_and_overwrite() {
    use iced_core::Renderer as _;
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));
    let cache = crate::TextureCache::new();
    let size = Size::new(2, 2);
    let paint = |colour, reader| {
        cache.invalidate();
        assert_eq!(
            store.record(&cache, size, 1.0, |mut renderer, _| {
                if reader {
                    store.mark_reader();
                }
                renderer.fill_quad(
                    iced_core::renderer::Quad {
                        bounds: Rectangle::with_size(Size::new(2.0, 2.0)),
                        ..Default::default()
                    },
                    colour,
                );
                renderer
            }),
            crate::record::Record::Fresh
        );
    };
    paint(iced_core::Color::from_rgb(1.0, 0.0, 0.0), true);
    let owner = store.reader_sampling(&cache).unwrap();
    assert_eq!(Some(owner.clone()), store.reader_sampling(&cache));
    let held = owner.pixels.level0[0].id();
    store.begin_frame();
    paint(iced_core::Color::from_rgb(0.0, 0.0, 1.0), false);
    assert!(
        !store.reader_derived(&cache),
        "an ordinary successor must not inherit reader lineage"
    );
    {
        let (old, _) = store.read_view_and_size(held).unwrap();
        let (old, _) = old.into_parts();
        assert_eq!(
            crate::renderer::read_back(gpu, &old, size),
            [255, 0, 0, 255].repeat(4),
            "immutable owner survives begin_frame before source overwrite"
        );
        let (current, _) = store.read_view_and_size(cache.id()).unwrap();
        let (current, _) = current.into_parts();
        assert_eq!(
            crate::renderer::read_back(gpu, &current, size),
            [0, 0, 255, 255].repeat(4)
        );
        assert_ne!(
            old.texture(),
            current.texture(),
            "version owner forbids mutable allocation reuse"
        );
    }
    let weak = Arc::downgrade(&owner.pixels);
    drop(owner);
    store.begin_frame();
    assert!(
        weak.upgrade().is_none(),
        "old owner is not self-retained after replacement"
    );
    assert!(
        store.read_view_and_size(held).is_none(),
        "native version retires with its owner"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn native_only_cache_reads_keep_frame_versions_and_import_encoding() {
    use iced_core::Renderer as _;
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.));
    let cache = crate::TextureCache::new();
    let size = Size::new(2, 2);
    let draw = |color| {
        cache.invalidate();
        let _ = store.record(&cache, size, 1., |mut renderer, _| {
            renderer.fill_quad(
                iced_core::renderer::Quad {
                    bounds: Rectangle::with_size(Size::new(2., 2.)),
                    ..Default::default()
                },
                color,
            );
            renderer
        });
    };
    draw(iced_core::Color::from_rgb(1., 0., 0.));
    let (old, _) = store.read_view_and_size(cache.id()).unwrap();
    let (old, encoded) = old.into_parts();
    assert!(encoded, "owned cache must publish native read capability");
    draw(iced_core::Color::from_rgb(0., 0., 1.));
    assert_eq!(
        store.retained_versions(),
        (1, 1),
        "native-only read marks read_in and pins old diagnostics"
    );
    assert_eq!(
        crate::renderer::read_back(gpu, &old, size),
        [255, 0, 0, 255].repeat(4)
    );
    let (current, _) = store.read_view_and_size(cache.id()).unwrap();
    let (current, encoded) = current.into_parts();
    assert!(encoded);
    assert_eq!(
        crate::renderer::read_back(gpu, &current, size),
        [0, 0, 255, 255].repeat(4)
    );
    drop(old);
    assert_eq!(store.retained_versions(), (1, 0));
    store.begin_frame();
    draw(iced_core::Color::from_rgb(0., 1., 0.));
    let (next, _) = store.read_view_and_size(cache.id()).unwrap();
    let (next, _) = next.into_parts();
    assert_eq!(
        current.texture(),
        next.texture(),
        "completed frame may reuse allocation despite held diagnostics"
    );
    assert_eq!(store.retained_versions(), (1, 0));
    let image = crate::TransferImage {
        size,
        scale: 1.,
        encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
        bytes: Arc::from([19, 37, 61, 255].repeat(4)),
    };
    let imported = store.import_transfer_image(&image).unwrap();
    let (read, _) = store.read_view_and_size(imported.id()).unwrap();
    let (read, encoded) = read.into_parts();
    assert!(
        encoded,
        "receiver allocation carries its explicit native capability"
    );
    assert_eq!(read.texture().format(), crate::CACHE_FORMAT);
    assert_eq!(
        crate::renderer::read_back(gpu, &read, size),
        image.bytes.as_ref()
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(
    clippy::too_many_lines,
    reason = "the compute and Stage-S shaders share the input, device, and bit-exact comparison"
)]
fn mapped_footprint_compute_and_stage_s_keep_identical_vertices_and_threshold() {
    use bytemuck::Zeroable as _;
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let layouts = ContextPipeline::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    let source = format!(
        "{}\n{}",
        shader_source::source(shader_source::SAMPLE_GENERAL, 15),
        r"
@fragment fn fs_footprint_probe(@builtin(position) p:vec4<f32>)->@location(0) vec4<u32> {
    let pixel=vec2<i32>(2,2);
    let polygon=fp_footprint(array<vec4<f32>,4>(plane.u,plane.v,plane.w,plane.bounds),snapshot_mapping(),pixel);
    let at=u32(p.x);
    if(at<4u) { return bitcast<vec4<u32>>(vec4<f32>(polygon.points[at*2u],polygon.points[at*2u+1u])); }
    return vec4<u32>(bitcast<u32>(polygon.sum),bitcast<u32>(polygon.det2),bitcast<u32>(polygon.visible_fraction),u32(snapshot_minified(pixel)+1));
}"
    );
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("actual Stage S footprint operands"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let layout = gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layouts.plane_layout, &layouts.tables_layout],
            push_constant_ranges: &[],
        });
    let pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("actual Stage S footprint operands"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_compose"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_footprint_probe"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: ATLAS,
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
    let output = gpu
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("footprint exact operand bits"),
            size: wgpu::Extent3d {
                width: 5,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: ATLAS,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default());
    let dummy = gpu
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::CACHE_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default());
    let compute = crate::snapshot_footprint_gpu::Pipeline::new(&gpu.device);
    for width in [1.0, 0.4] {
        for scale_bits in (1.0_f32.to_bits() - 3)..=(1.0_f32.to_bits() + 3) {
            let scale = f32::from_bits(scale_bits);
            let mut params = PlaneParams::zeroed();
            params.u = [scale, 0.0, 0.0, 0.0];
            params.v = [0.0, scale, 0.0, 0.0];
            params.w = [0.0, 0.0, 1.0, 0.0];
            params.bounds = [0.0, 0.0, 0.0, f32::MAX];
            params.per_unit = [64.0, 64.0, 0.0, 0.0];
            params.warp.phases = [0.63, 0.37, width, 2.0];
            params.warp.curve = [0.0, 1.0, 0.0, 0.0];
            params.warp.extent = [64.0, 64.0, 1.0, 0.0];
            params.warp.inset_span = [0.0, 0.0, 1.0, 1.0];
            let expected = compute.run(
                &gpu.device,
                &gpu.queue,
                crate::snapshot_footprint_gpu::Key {
                    read: params.source_read(),
                    mapping: params.footprint_mapping(),
                    origin: (2, 2),
                    size: Size::new(1, 1),
                },
            );
            let polygon = &expected.polygons[0];
            assert_eq!(polygon.domain, 0);
            let mut expected_bits = polygon
                .points
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>();
            let kind = match crate::snapshot_mip::choose_metrics(polygon.sum, polygon.det2) {
                crate::snapshot_mip::FootprintLevels::LevelZero => 1,
                crate::snapshot_mip::FootprintLevels::Minified(_) => 2,
                crate::snapshot_mip::FootprintLevels::Invalid => panic!("valid mapped threshold"),
            };
            expected_bits.extend([
                polygon.sum.to_bits(),
                polygon.det2.to_bits(),
                polygon.visible_fraction.to_bits(),
                kind,
            ]);
            let uniform = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layouts.plane_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&dummy),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&dummy),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&dummy),
                    },
                ],
            });
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &output,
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
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[0]);
                pass.set_bind_group(1, &layouts.tables_group, &[]);
                pass.draw(0..3, 0..1);
            }
            gpu.queue.submit([encoder.finish()]);
            let actual = crate::renderer::read_back(gpu, &output, Size::new(5, 1));
            let actual_bits = actual
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| u32::from_le_bytes(*bytes))
                .collect::<Vec<_>>();
            assert_eq!(
                actual_bits, expected_bits,
                "actual compute vs Stage S, target_width={width} scale_bits={scale_bits:x}"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(
    clippy::too_many_lines,
    reason = "the same per-format fixture supplies the independent oracle, legacy read, and native read"
)]
fn native_encoded_reads_preserve_every_byte_and_alpha() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let layouts = ContextPipeline::new(&gpu.device, &gpu.queue, crate::CACHE_FORMAT);
    let source = format!(
        "{}\n@fragment fn fs_native_probe(@builtin(position) p:vec4<f32>)->@location(0) vec4<u32>{{if(plane.snapshot_area.z>0.5){{return bitcast<vec4<u32>>(snapshot_area_sample(p.xy));}}return bitcast<vec4<u32>>(texel(floor(p.xy)));}}",
        shader_source::source(shader_source::SAMPLE_GENERAL, 15)
    );
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native stored-byte probe"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let layout = gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layouts.plane_layout, &layouts.tables_layout],
            push_constant_ranges: &[],
        });
    let pipeline = gpu
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("native stored-byte probe"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_compose"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_native_probe"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: ATLAS,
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
    let size = Size::new(256, 256);
    let output = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("native probe exact f32 bits"),
        size: wgpu::Extent3d {
            width: 256,
            height: 256,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: ATLAS,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output = output.create_view(&wgpu::TextureViewDescriptor::default());
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let stored = crate::stored_view::StoredView::create(
            &gpu.device,
            &wgpu::TextureDescriptor {
                label: Some("paired native storage probe"),
                size: wgpu::Extent3d {
                    width: 256,
                    height: 256,
                    depth_or_array_layers: 1,
                },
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
        assert_eq!(
            stored.render().texture().format(),
            format,
            "backing format unchanged"
        );
        let mut bytes = Vec::new();
        let mut expected = Vec::new();
        for alpha in 0u8..=255 {
            for byte in 0u8..=255 {
                let mut pixel = [byte, 255 - byte, byte ^ 0x55, alpha];
                for value in &pixel[..3] {
                    let encoded = f64::from(*value) / 255.;
                    let linear = if encoded <= 0.04045 {
                        encoded / 12.92
                    } else {
                        ((encoded + 0.055) / 1.055).powf(2.4)
                    };
                    expected.extend_from_slice(
                        &((linear * 16_777_216.).round() as f32 / 16_777_216.)
                            .to_bits()
                            .to_le_bytes(),
                    );
                }
                expected.extend_from_slice(&(f32::from(alpha) / 255.).to_bits().to_le_bytes());
                if format == wgpu::TextureFormat::Bgra8UnormSrgb {
                    pixel.swap(0, 2);
                }
                bytes.extend(pixel);
            }
        }
        gpu.queue.write_texture(
            stored.render().texture().as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1024),
                rows_per_image: None,
            },
            stored.render().texture().size(),
        );
        let mut legacy = None;
        for (read, area) in [
            (
                crate::stored_view::ReadView::decoded(stored.render().clone()),
                false,
            ),
            (stored.read(), false),
            (stored.read(), true),
        ] {
            let (view, encoded) = read.into_parts();
            let mut params = <PlaneParams as bytemuck::Zeroable>::zeroed();
            params.extra[2] = if encoded { 1. } else { 0. };
            params.snapshot_area[2] = if area { 1. } else { 0. };
            let uniform = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layouts.plane_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            });
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &output,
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
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[0]);
                pass.set_bind_group(1, &layouts.tables_group, &[]);
                pass.draw(0..3, 0..1);
            }
            gpu.queue.submit(Some(encoder.finish()));
            let actual = crate::renderer::read_back(gpu, &output, size);
            if encoded {
                assert!(
                    actual == *legacy.as_ref().unwrap(),
                    "native Stage-S read changed a legacy f32 operand on {format:?}, secondary={area}"
                );
            } else {
                // UNORM alpha conversion is hardware-defined; llvmpipe's
                // alpha3 differs by one f32 bit from CPU division. The old
                // canonical operand is read.a, which the native view must
                // preserve exactly. Independently recover the stored byte;
                // do not replace this with an epsilon or a new division.
                for (index, (actual, expected)) in actual
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(expected.as_chunks_mut::<16>().0.iter_mut())
                    .enumerate()
                {
                    let bits = u32::from_le_bytes(actual[12..16].try_into().unwrap());
                    let alpha = index / 256;
                    assert_eq!((f32::from_bits(bits) * 255.).round() as usize, alpha);
                    if alpha == 0 || alpha == 255 {
                        assert_eq!(bits, (alpha as f32 / 255.).to_bits());
                    }
                    expected[12..16].copy_from_slice(&actual[12..16]);
                }
                legacy = Some(actual.clone());
            }
            if let Some((index, (a, b))) = actual
                .as_chunks::<16>()
                .0
                .iter()
                .zip(expected.as_chunks::<16>().0.iter())
                .enumerate()
                .find(|(_, (a, b))| a != b)
            {
                panic!(
                    "{format:?} encoded={encoded} byte={} alpha={} actual={a:?} expected={b:?}",
                    index % 256,
                    index / 256
                );
            }
            assert_eq!(actual.len(), expected.len());
        }
        // The immutable frame copy retains an explicit native capability
        // even after its source allocation is overwritten. Both format
        // layouts are preserved byte-for-byte, with no conversion/store.
        let frozen = RootPrefix::capture(gpu, stored.render(), [-3, 7]);
        assert_eq!(frozen.grid, [-3, 7]);
        gpu.queue.write_texture(
            stored.render().texture().as_image_copy(),
            &vec![0; bytes.len()],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1024),
                rows_per_image: None,
            },
            stored.render().texture().size(),
        );
        let (frozen, encoded) = frozen.view.whole().read().into_parts();
        assert!(encoded);
        assert!(
            crate::renderer::read_back(gpu, &frozen, size) == bytes,
            "frozen native frame changed on {format:?}"
        );
    }
}
