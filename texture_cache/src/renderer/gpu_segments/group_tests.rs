use super::tests::{headless, primary, primary_mut, target};
use super::*;
use crate::context_gpu::*;
use crate::coverage::{
    Q, q32,
    run::{Group, GroupMode, GroupRole, Space, decode, quantise},
    table::LINEAR,
};
use crate::glass_graph::Tile;
use iced_animate::transform::{Affine, Matrix3d};
use iced_core::renderer::Headless;

/// D27: cloned device/engine handles do not imply a shared content slot.
/// Keep `first` alive throughout: its store owns the headless GPU permit.
#[test]
#[ignore = "needs a GPU adapter"]
fn compositor_gpu_windows_isolate_the_same_cache_in_both_draw_orders() {
    use iced_core::Renderer as _;
    use iced_core::renderer::Quad;

    let mut first = iced_test::futures::futures::executor::block_on(
        <WgpuRenderer as Headless>::new(Font::DEFAULT, Pixels(16.), Some("wgpu")),
    )
    .expect("GPU adapter");
    let mut second = first.sibling_window_for_tests();

    let record =
        |renderer: &mut WgpuRenderer, source: &crate::TextureCache, size: Size<u32>, colour| {
            assert_eq!(
                crate::TextureRenderer::record(renderer, source, size, 1., |nested| {
                    nested.fill_quad(
                        Quad {
                            bounds: Rectangle::with_size(Size::new(
                                size.width as f32,
                                size.height as f32,
                            )),
                            ..Quad::default()
                        },
                        colour,
                    );
                }),
                crate::Record::Fresh
            );
        };
    for reverse in [false, true] {
        let source = crate::TextureCache::new();
        let red_size = Size::new(2, 1);
        let blue_size = Size::new(1, 2);
        if reverse {
            record(
                &mut second,
                &source,
                blue_size,
                iced_core::Color::from_rgb8(0, 0, 255),
            );
            record(
                &mut first,
                &source,
                red_size,
                iced_core::Color::from_rgb8(255, 0, 0),
            );
        } else {
            record(
                &mut first,
                &source,
                red_size,
                iced_core::Color::from_rgb8(255, 0, 0),
            );
            record(
                &mut second,
                &source,
                blue_size,
                iced_core::Color::from_rgb8(0, 0, 255),
            );
        }
        assert_eq!(
            first.stored_texture_bytes(source.id()),
            Some((red_size, [255, 0, 0, 255].repeat(2)))
        );
        assert_eq!(
            second.stored_texture_bytes(source.id()),
            Some((blue_size, [0, 0, 255, 255].repeat(2)))
        );
        assert_ne!(first.snapshots().id(), second.snapshots().id());
    }

    let source = crate::TextureCache::new();
    record(
        &mut first,
        &source,
        Size::new(3, 2),
        iced_core::Color::from_rgba8(37, 149, 233, 0.37),
    );
    let original = first.stored_texture_bytes(source.id()).unwrap();
    let image = crate::SnapshotRenderer::export_transfer_image(&first, &source).unwrap();
    assert_eq!(
        image.encoding,
        crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8
    );
    assert_eq!(&*image.bytes, original.1.as_slice());
    let imported = crate::SnapshotRenderer::import_transfer_image(&second, &image).unwrap();
    assert_eq!(second.stored_texture_bytes(imported.id()), Some(original));
}

#[test]
#[ignore = "needs a GPU adapter"]
fn post_filter_group_replaces_reader_and_overs_filter_spill() {
    let mut renderer = headless();
    let reader_cache = crate::TextureCache::new();
    let picture_cache = crate::TextureCache::new();
    let reader_bytes = [0, 255, 0, 255];
    let picture_bytes = [85, 0, 0, 85];
    for (cache, bytes) in [
        (&reader_cache, reader_bytes),
        (&picture_cache, picture_bytes),
    ] {
        assert!(crate::testing::write_texture_bytes(
            &mut renderer,
            cache,
            Size::new(4, 1),
            &bytes.repeat(4),
        ));
    }
    let primary = primary(&renderer);
    let store = &primary.store;
    let gpu = store.gpu();
    let target = target(
        gpu,
        Size::new(4, 1),
        "post-filter group exact oracle",
        wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let draw = FourPixelGroupTarget {
        store,
        target: &target,
        view: &target_view,
    };
    let bounds = [
        Rectangle::new(iced_core::Point::ORIGIN, Size::new(2., 1.)),
        Rectangle::new(iced_core::Point::new(1., 0.), Size::new(2., 1.)),
    ];
    let planes = [
        crate::ContextPlane::new(reader_cache, bounds[0], bounds[0], Matrix3d::IDENTITY),
        crate::ContextPlane::new(picture_cache, bounds[1], bounds[1], Matrix3d::IDENTITY),
    ];
    let mut exact = crate::context::exact_elements(&planes, Affine::IDENTITY);
    for element in &mut exact {
        element.painting = 0;
    }
    let context = crate::context::certified::Context::new(exact);
    let samples: Shaded = planes
        .iter()
        .map(|plane| lattice_sample(store.view(plane.cache.id()).unwrap(), Tile::new(0, 0, 4, 1)))
        .collect();
    let half = Q::new(1.into(), 2.into());
    let groups = vec![
        Some(Group {
            identity: 11,
            role: GroupRole::Reader,
            mode: GroupMode::FilteredGroup,
            opacity: half.clone(),
        }),
        Some(Group {
            identity: 11,
            role: GroupRole::Picture,
            mode: GroupMode::FilteredGroup,
            opacity: half.clone(),
        }),
    ];
    let dst_bytes = [0, 0, 255, 255];
    let dst = decode(Space::Linear, dst_bytes);
    let g: [Q; 4] = std::array::from_fn(|c| {
        Q::new(
            (if c == 3 {
                (f32::from(picture_bytes[c]) / 255. * 16_777_216.).round() as u32
            } else {
                LINEAR[usize::from(picture_bytes[c])]
            })
            .into(),
            16_777_216.into(),
        )
    });
    let one = Q::from_integer(1.into());
    let expected: Vec<_> = (0..4)
        .flat_map(|x| {
            let value = match x {
                0 => std::array::from_fn(|c| (&one - &half) * &dst[c]),
                1 => std::array::from_fn(|c| &half * &g[c] + (&one - &half) * &dst[c]),
                2 => std::array::from_fn(|c| &half * &g[c] + (&one - &half * &g[3]) * &dst[c]),
                _ => dst.clone(),
            };
            quantise(Space::Linear, &value)
        })
        .collect();
    draw.check(&context, &samples, &groups, dst_bytes, |actual, forced| {
        assert_eq!(actual, expected, "post-filter group forced={forced}");
    });

    check_partial_post_filter(&draw, &planes, &groups, &g, &dst, dst_bytes);
}

/// Supplying an explicit per-plane `None` group table is only metadata: it
/// must not reinterpret the ordinary warp mask as a grouped Reader/Picture
/// operand. Keep the ordinary and grouped entry points byte-identical both
/// on the shader path and when exact CPU correction is forced.
#[test]
#[ignore = "needs a GPU adapter"]
fn all_none_groups_preserve_an_ordinary_nonunit_warp_mask() {
    let mut renderer = headless();
    let source = crate::TextureCache::new();
    let size = Size::new(8, 8);
    let source_pixel = [255, 0, 0, 255];
    assert!(crate::testing::write_texture_bytes(
        &mut renderer,
        &source,
        size,
        &source_pixel.repeat(size.width as usize * size.height as usize),
    ));
    let primary = primary(&renderer);
    let store = &primary.store;
    let gpu = store.gpu();
    let target = target(
        gpu,
        Size::new(size.width, size.height),
        "ordinary all-None group mask equivalence",
        wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let (context, samples) = ordinary_warp_fixture(store, &source, size);
    let region = Tile::new(
        0,
        0,
        i32::try_from(size.width).unwrap(),
        i32::try_from(size.height).unwrap(),
    );
    let destination = [0, 0, 255, 255];
    let destination_bytes = destination.repeat(size.width as usize * size.height as usize);
    let initialise = || initialize_target(gpu, &target, &destination_bytes, size.width);

    initialise();
    render_retained(
        &mut store.new_renderer(),
        context.clone(),
        vec![crate::runs::RunOp::Over],
        samples.clone(),
        None,
        region,
        [0, 0],
        &target_view,
    );
    let expected = crate::renderer::read_back(gpu, &target_view, size);
    assert!(
        expected
            .as_chunks::<4>()
            .0
            .iter()
            .map(<[u8; 4]>::as_slice)
            .any(|pixel| pixel != source_pixel && pixel != destination),
        "fixture must contain a genuinely fractional warp-mask pixel"
    );

    for forced in [false, true] {
        for grouped in [false, true] {
            initialise();
            with_forced_cpu_decisions(forced, || {
                let mut renderer = store.new_renderer();
                if grouped {
                    render_retained_grouped(
                        &mut renderer,
                        context.clone(),
                        vec![crate::runs::RunOp::Over],
                        samples.clone(),
                        vec![None],
                        None,
                        region,
                        [0, 0],
                        &target_view,
                    );
                } else {
                    render_retained(
                        &mut renderer,
                        context.clone(),
                        vec![crate::runs::RunOp::Over],
                        samples.clone(),
                        None,
                        region,
                        [0, 0],
                        &target_view,
                    );
                }
            });
            assert_eq!(
                crate::renderer::read_back(gpu, &target_view, size),
                expected,
                "grouped={grouped}, forced={forced}"
            );
        }
    }
}

/// The production deferred adapter stores C once, filters it to G on the
/// GPU, then keeps Reader coverage as Replace while G spill is ordinary
/// Over. The expected bytes are derived from the native encoded-premultiplied
/// G store boundary, not copied from the software renderer.
#[test]
#[ignore = "needs a GPU adapter"]
#[expect(
    clippy::too_many_lines,
    reason = "the exact oracle deliberately preserves one renderer through whole, partitioned, streamed, transparent, and nested cached graph stages"
)]
fn production_post_filter_graph_stores_c_then_folds_g_regionally() {
    use iced_animate::filter::{Filter, FilterList};
    use std::sync::Arc;

    let mut renderer = headless();
    let physical = Size::new(4, 1);
    let logical = Rectangle::with_size(Size::new(4., 1.));
    let background = iced_core::Color::from_rgb8(0, 0, 255);
    renderer.reset(logical);
    let prefix = Headless::screenshot(&mut renderer, physical, 1., background);
    assert_eq!(prefix, [0, 0, 255, 255].repeat(4));

    let own = crate::TextureCache::new();
    assert!(crate::testing::write_texture_bytes(
        &mut renderer,
        &own,
        Size::new(2, 1),
        &[255, 0, 0, 255].repeat(2),
    ));
    let reader_bounds = Rectangle::new(iced_core::Point::ORIGIN, Size::new(2., 1.));
    let picture_bounds = Rectangle::new(iced_core::Point::new(1., 0.), Size::new(2., 1.));
    let output_bounds = Rectangle::new(iced_core::Point::ORIGIN, Size::new(3., 1.));
    let mut reader = crate::ContextPlane::new(
        own.clone(),
        reader_bounds,
        reader_bounds,
        Matrix3d::IDENTITY,
    );
    reader.support = Some(crate::runs::FLAT_SUPPORT);
    let mut picture = crate::ContextPlane::new(
        own.clone(),
        picture_bounds,
        picture_bounds,
        Matrix3d::IDENTITY,
    );
    picture.support = Some(crate::runs::FLAT_SUPPORT);
    picture.op = crate::runs::RunOp::Replace { opacity: 0.5 };
    let mut output = crate::ContextPlane::new(
        own.clone(),
        output_bounds,
        output_bounds,
        Matrix3d::IDENTITY,
    );
    output.support = Some(crate::runs::FLAT_SUPPORT);
    let css = FilterList::new([Filter::Opacity(1.0 / 3.0)]);
    let job =
        crate::effect::FilterJob::new(Arc::new(css.plan(1.0)), (0, 0), Size::new(3, 1), 1.0, None);
    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let part = crate::runs::GroupFilterPart {
        job: job.clone(),
        source_bounds: output_bounds,
        streamed: false,
        output: output.clone(),
    };
    picture.glass = Some(crate::runs::GlassPlane {
        identity,
        root: root.id(),
        authored_scope: None,
        backdrop: crate::runs::GlassBackdrop::Root,
        reader: Box::new(reader.clone()),
        source: own.clone(),
        picture: Some(own.clone()),
        post_filter: Some(Arc::new(crate::runs::GroupFilter {
            filter: css,
            source_bounds: output_bounds,
            output_bounds,
            output_content: output_bounds,
            local_to_run: Matrix3d::IDENTITY,
            local_reader: reader,
            local_pictures: vec![{
                let mut p = picture.clone();
                p.glass = None;
                p.op = crate::runs::RunOp::Over;
                p.opacity = 1.0;
                p
            }],
            output_planes: vec![output],
            parts: vec![part],
        })),
        picture_version: 1,
        publication: None,
        frost: crate::Frost {
            radius: 0.,
            corners: iced_core::border::Radius::default(),
            filter: FilterList::new([Filter::Brightness(0.)]),
        },
        mirror: true,
        filtered: None,
    });
    let run = crate::runs::Run {
        root,
        elements: vec![crate::runs::RunElement {
            plane: picture,
            block: 0,
        }],
        clip: logical,
    };
    // The same logical G split into two backend storage windows. This is
    // deliberately a storage-only change: coverage, authored opacity and
    // the filter's canonical lattice stay whole and are folded once.
    let mut split_run = run.clone();
    let split_filter = Arc::make_mut(
        split_run.elements[0]
            .plane
            .glass
            .as_mut()
            .expect("post-filter glass")
            .post_filter
            .as_mut()
            .expect("post-filter plan"),
    );
    let split_css = split_filter.filter.clone();
    let family = crate::sampling::fresh_family();
    split_filter.output_planes.clear();
    split_filter.parts.clear();
    for (x, width) in [(0.0, 2.0), (2.0, 1.0)] {
        let bounds = Rectangle::new(iced_core::Point::new(x, 0.0), Size::new(width, 1.0));
        let mut output =
            crate::ContextPlane::new(own.clone(), bounds, output_bounds, Matrix3d::IDENTITY);
        output.shape = Some(output_bounds);
        output.support = Some(crate::runs::FLAT_SUPPORT);
        output.window = Some((output_bounds, 1.0));
        output.sample_family = family;
        output.sample_owned = Some([x, 0.0, x + width, 1.0]);
        let job = crate::effect::FilterJob::new(
            Arc::new(split_css.plan(1.0)),
            (0, 0),
            Size::new(width as u32, 1),
            1.0,
            None,
        )
        .with_anchor((x as i64, 0));
        split_filter.parts.push(crate::runs::GroupFilterPart {
            job,
            source_bounds: bounds,
            streamed: false,
            output: output.clone(),
        });
        split_filter.output_planes.push(output);
    }

    let half = Q::new(1.into(), 2.into());
    let one = Q::from_integer(1.into());
    // The authored opacity filter stores its linear-premultiplied boundary
    // operands before the exact group fold, then encodes the colour channel:
    // opaque red at one third is encoded red 156 with alpha 85 (not encoded
    // red 85). Derive those store bytes through the canonical quantiser so
    // this oracle does not borrow software's encoded-space filter result.
    let third = Q::new(1.into(), 3.into());
    let red_store = quantise(
        Space::Linear,
        &[third.clone(), Q::default(), Q::default(), third],
    );
    assert_eq!(red_store, [156, 0, 0, 85]);
    let black = decode(Space::Linear, [0, 0, 0, 85]);
    let red = decode(Space::Linear, red_store);
    let expected: Vec<u8> = prefix
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(x, bytes)| {
            let dst = decode(Space::Linear, *bytes);
            let value = match x {
                0 => std::array::from_fn(|c| &half * &black[c] + &half * &dst[c]),
                1 => std::array::from_fn(|c| &half * &red[c] + &half * &dst[c]),
                2 => std::array::from_fn(|c| &half * &red[c] + (&one - &half * &red[3]) * &dst[c]),
                _ => dst,
            };
            quantise(Space::Linear, &value)
        })
        .collect();

    for (partition, candidate) in [("whole", &run), ("parts", &split_run)] {
        for forced in [false, true] {
            renderer.reset(logical);
            let primary = primary_mut(&mut renderer);
            primary.wgpu_segments.cache = crate::glass_graph::RunCache::default();
            primary.enqueue_gpu_glass(candidate.clone(), Affine::IDENTITY);
            let actual = with_forced_cpu_decisions(forced, || {
                Headless::screenshot(&mut renderer, physical, 1., background)
            });
            assert_eq!(
                actual, expected,
                "partition={partition}, forced correction={forced}"
            );
        }
    }

    // D4: the same public graph adapter with a finite logical C wider than
    // the backend limit. The extra C support is transparent authored space,
    // so the expected G/final bytes stay identical; the dedicated adapter
    // counter proves this did not green through the singular texture path.
    let mut streamed_run = run.clone();
    let streamed_filter = Arc::make_mut(
        streamed_run.elements[0]
            .plane
            .glass
            .as_mut()
            .expect("post-filter glass")
            .post_filter
            .as_mut()
            .expect("post-filter plan"),
    );
    streamed_filter.parts[0].source_bounds.width = 40.0;
    streamed_filter.parts[0].streamed = true;
    let before_streamed = crate::testing::streamed_gpu_filter_parts();
    crate::testing::simulate_max_texture_size(Some(16));
    for forced in [false, true] {
        renderer.reset(logical);
        let primary = primary_mut(&mut renderer);
        // Each correction mode must construct its own bounded filter output.
        primary.wgpu_segments.cache = crate::glass_graph::RunCache::default();
        primary.enqueue_gpu_glass(streamed_run.clone(), Affine::IDENTITY);
        let actual = with_forced_cpu_decisions(forced, || {
            Headless::screenshot(&mut renderer, physical, 1., background)
        });
        assert_eq!(
            actual, expected,
            "streamed logical C; forced correction={forced}"
        );
    }
    crate::testing::simulate_max_texture_size(None);
    assert!(
        crate::testing::streamed_gpu_filter_parts() >= before_streamed + 2,
        "both normal and forced-correction runs used bounded WGPU C windows"
    );

    // The output side is independently bounded. Keep the authored visible G
    // role at three texels, but ask the exact filter job to retain a
    // forty-texel logical G store under a sixteen-texel limit. Only storage
    // changes: the three visible output texels and the final fold must remain
    // identical, while the dedicated counter proves no singular G texture
    // was hidden behind the public graph path.
    let mut oversized_g_run = run.clone();
    let oversized_filter = Arc::make_mut(
        oversized_g_run.elements[0]
            .plane
            .glass
            .as_mut()
            .expect("post-filter glass")
            .post_filter
            .as_mut()
            .expect("post-filter plan"),
    );
    let oversized_job = crate::effect::FilterJob::new(
        Arc::new(oversized_filter.filter.plan(1.0)),
        (-11, 0),
        Size::new(40, 1),
        1.0,
        None,
    );
    // Place the visible texels at store indices 11..14, across the 12-texel
    // ownership boundary. The padded store still uses one texel per unit.
    let mut padded_output = oversized_filter.output_planes[0].clone();
    padded_output.bounds.x = oversized_job.offset().0 as f32;
    padded_output.bounds.width = oversized_job.size().width as f32;
    oversized_filter.parts[0].output = padded_output.clone();
    oversized_filter.output_planes[0] = padded_output;
    oversized_filter.parts[0].job = oversized_job;
    for limit in [None, Some(16)] {
        crate::testing::simulate_max_texture_size(limit);
        for forced in [false, true] {
            let before_multipart = crate::testing::multipart_gpu_filter_outputs();
            renderer.reset(logical);
            let primary = primary_mut(&mut renderer);
            primary.wgpu_segments.cache = crate::glass_graph::RunCache::default();
            primary.enqueue_gpu_glass(oversized_g_run.clone(), Affine::IDENTITY);
            let actual = with_forced_cpu_decisions(forced, || {
                Headless::screenshot(&mut renderer, physical, 1., background)
            });
            assert_eq!(
                actual, expected,
                "oversized logical G; limit={limit:?}, forced correction={forced}",
            );
            assert_eq!(
                crate::testing::multipart_gpu_filter_outputs() - before_multipart,
                u64::from(limit.is_some()),
                "oversized G storage partition; limit={limit:?}, forced correction={forced}",
            );
        }
    }
    crate::testing::simulate_max_texture_size(None);

    // Exercise the production C→G filter stage's empty-output case too.
    // Opacity zero leaves a transparent G allocation, but Reader coverage
    // must still perform Replace. Outside Reader, transparent G is a no-op.
    let mut zero_run = run.clone();
    let glass = zero_run.elements[0]
        .plane
        .glass
        .as_mut()
        .expect("post-filter glass");
    let filter = Arc::make_mut(glass.post_filter.as_mut().expect("post-filter plan"));
    let zero_css = FilterList::new([Filter::Opacity(0.0)]);
    for part in &mut filter.parts {
        part.job = crate::effect::FilterJob::new(
            Arc::new(zero_css.plan(part.job.scale())),
            part.job.offset(),
            part.job.size(),
            part.job.scale(),
            None,
        )
        .with_anchor(part.job.anchor());
    }
    filter.filter = zero_css;
    let zero_expected: Vec<u8> = prefix
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(x, bytes)| {
            let dst = decode(Space::Linear, *bytes);
            let value = if x < 2 {
                std::array::from_fn(|c| &half * &dst[c])
            } else {
                dst
            };
            quantise(Space::Linear, &value)
        })
        .collect();
    for forced in [false, true] {
        renderer.reset(logical);
        let primary = primary_mut(&mut renderer);
        primary.enqueue_gpu_glass(zero_run.clone(), Affine::IDENTITY);
        let actual = with_forced_cpu_decisions(forced, || {
            Headless::screenshot(&mut renderer, physical, 1., background)
        });
        assert_eq!(
            actual, zero_expected,
            "transparent G keeps Reader Replace; forced correction={forced}",
        );
    }

    // A parent Root reader must consume the child's final G, not the
    // child's unfiltered P or F. Give the child a fixed black F publication,
    // making its post-filter output independently the black/red G above.
    // The parent has a different nonunit opacity and reads both Reader+G
    // overlap (x=1) and G-only spill (x=2). Its identity filter has F=S, so
    // the result remains `expected`; applying opacity twice or substituting
    // raw P changes it.
    let prepared_identity = crate::TextureCache::new();
    let prepared_parts: Vec<_> = (0..2)
        .map(|x| {
            let cache = crate::TextureCache::new();
            assert!(crate::testing::write_texture_bytes(
                &mut renderer,
                &cache,
                Size::new(2, 1),
                &[0, 0, 0, 255].repeat(2),
            ));
            crate::runs::GlassPicturePart {
                cache,
                to_device: crate::read::Map64::translate(0.0, 0.0),
                size: Size::new(2, 1),
                storage: [0, 0, 2, 1],
                owned: [x, 0, x + 1, 1],
            }
        })
        .collect();
    let mut nested_run = run.clone();
    {
        let child = nested_run.elements[0]
            .plane
            .glass
            .as_mut()
            .expect("child post-filter glass");
        child.source = prepared_identity.clone();
        child.backdrop = crate::runs::GlassBackdrop::Prepared(crate::runs::PublishedGlass {
            reader_to_device: crate::read::Map64::from_plane(child.reader.transform),
            picture: crate::runs::GlassPicture {
                parts: prepared_parts.clone(),
                region: [0, 0, 2, 1],
                post: Vec::new(),
            },
            source_epoch: 5,
            placement_epoch: 7,
            semantic_version: 11,
        });
    }
    let parent_bounds = Rectangle::new(iced_core::Point::new(1., 0.), Size::new(2., 1.));
    let mut parent = crate::ContextPlane::new(
        own.clone(),
        parent_bounds,
        parent_bounds,
        Matrix3d::IDENTITY,
    );
    parent.support = Some(crate::runs::FLAT_SUPPORT);
    parent.op = crate::runs::RunOp::Replace { opacity: 0.75 };
    let parent_identity = crate::TextureCache::new().id();
    parent.glass = Some(crate::runs::GlassPlane {
        identity: parent_identity,
        root: nested_run.root.id(),
        authored_scope: None,
        backdrop: crate::runs::GlassBackdrop::Root,
        reader: Box::new({
            let mut reader = parent.clone();
            reader.glass = None;
            reader.op = crate::runs::RunOp::Over;
            reader.opacity = 1.0;
            reader
        }),
        source: own.clone(),
        picture: None,
        post_filter: None,
        picture_version: 0,
        publication: None,
        frost: crate::Frost {
            radius: 0.,
            corners: iced_core::border::Radius::default(),
            filter: FilterList::new([Filter::Brightness(1.)]),
        },
        mirror: true,
        filtered: None,
    });
    nested_run.elements.push(crate::runs::RunElement {
        plane: parent,
        block: 1,
    });
    for forced in [false, true] {
        renderer.reset(logical);
        let primary = primary_mut(&mut renderer);
        primary.enqueue_gpu_glass(nested_run.clone(), Affine::IDENTITY);
        let actual = with_forced_cpu_decisions(forced, || {
            Headless::screenshot(&mut renderer, physical, 1., background)
        });
        assert_eq!(
            actual, expected,
            "nested parent must read child G once; forced correction={forced}",
        );
    }

    // The Prepared child is independent of the actual Root prefix. Capture
    // two distinct prefix versions around identical bytes: the parent Root
    // node is remade, while the child's F and G cache entry is reused.
    {
        let primary = primary(&renderer);
        let store = &primary.store;
        let gpu = store.gpu();
        let target = target(
            gpu,
            Size::new(4, 1),
            "nested post-filter cache oracle",
            wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        gpu.queue.write_texture(
            target.as_image_copy(),
            &[0, 0, 255, 255].repeat(4),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: None,
            },
            target.size(),
        );
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut frozen = FrozenSources::default();
        for source in std::iter::once(&own).chain(prepared_parts.iter().map(|part| &part.cache)) {
            let (view, size) = store
                .stored_view_and_size(source.id())
                .expect("fixture texture is registered");
            frozen.capture(gpu, source.id(), &view, size);
        }
        frozen.scales.insert(own.id(), 1.0);
        let mut graph_cache = crate::glass_graph::RunCache::default();
        let first_prefix = RootPrefix::capture(gpu, &target_view, [0, 0]);
        let first = crate::glass_graph::gpu::evaluate_run(
            store,
            &mut graph_cache,
            1,
            &nested_run,
            Affine::IDENTITY,
            &first_prefix,
            &frozen,
        )
        .expect("first nested graph evaluation");
        let second_prefix = RootPrefix::capture(gpu, &target_view, [0, 0]);
        let second = crate::glass_graph::gpu::evaluate_run(
            store,
            &mut graph_cache,
            2,
            &nested_run,
            Affine::IDENTITY,
            &second_prefix,
            &frozen,
        )
        .expect("second nested graph evaluation");
        let first_child = first
            .iter()
            .find(|(id, _, _)| *id == identity)
            .map(|(_, picture, _)| picture)
            .expect("first child picture");
        let second_child = second
            .iter()
            .find(|(id, _, _)| *id == identity)
            .map(|(_, picture, _)| picture)
            .expect("second child picture");
        assert_eq!(first_child.stored.parts.len(), 2);
        assert_eq!(second_child.stored.parts.len(), 2);
        assert!(
            first_child
                .stored
                .parts
                .iter()
                .zip(second_child.stored.parts.iter())
                .all(|(first, second)| {
                    first.storage == second.storage
                        && first.owned == second.owned
                        && Arc::ptr_eq(first.view.render(), second.view.render())
                })
        );
        assert!(Arc::ptr_eq(
            first_child
                .post
                .first()
                .expect("child G")
                .stored
                .singular()
                .expect("child G part")
                .view
                .render(),
            second_child
                .post
                .first()
                .expect("cached child G")
                .stored
                .singular()
                .expect("cached child G part")
                .view
                .render(),
        ));
        let first_parent = first
            .iter()
            .find(|(id, _, _)| *id == parent_identity)
            .map(|(_, picture, _)| picture)
            .expect("first parent picture");
        let second_parent = second
            .iter()
            .find(|(id, _, _)| *id == parent_identity)
            .map(|(_, picture, _)| picture)
            .expect("second parent picture");
        assert!(!Arc::ptr_eq(
            first_parent
                .stored
                .singular()
                .expect("parent F part")
                .view
                .render(),
            second_parent
                .stored
                .singular()
                .expect("second parent F part")
                .view
                .render()
        ));
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn production_root_graph_uses_real_prefix_independent_roles_and_later_iced() {
    use iced_core::Renderer as _;
    use iced_core::renderer::Quad;
    let mut renderer = headless();
    let size = Size::new(4., 1.);
    let bounds = Rectangle::with_size(size);
    let earlier = |renderer: &mut crate::Renderer| {
        renderer.fill_quad(
            Quad {
                bounds,
                ..Quad::default()
            },
            iced_core::Color::from_rgba8(255, 0, 0, 0.25),
        );
    };
    let later = |renderer: &mut crate::Renderer| {
        renderer.fill_quad(
            Quad {
                bounds,
                ..Quad::default()
            },
            iced_core::Color::from_rgba8(0, 0, 255, 0.5),
        );
    };
    let background = iced_core::Color::from_rgb8(0, 0, 255);
    renderer.reset(bounds);
    earlier(&mut renderer);
    // Stock iced's prefix is adapter-defined (D70); observe the identical
    // earlier draw, then independently compute every luminate store below.
    let prefix = Headless::screenshot(&mut renderer, Size::new(4, 1), 1., background);
    let own = crate::TextureCache::new();
    let p_bytes = [0, 128, 0, 128];
    assert!(crate::testing::write_texture_bytes(
        &mut renderer,
        &own,
        Size::new(2, 1),
        &p_bytes.repeat(2)
    ));
    let run = root_graph_run(&own, bounds);
    let mut render_run = |after: bool| {
        renderer.reset(bounds);
        earlier(&mut renderer);
        let primary = primary_mut(&mut renderer);
        assert!(
            primary
                .store
                .write_texture_bytes(own.id(), &p_bytes.repeat(2))
        );
        primary.enqueue_gpu_glass(run.clone(), Affine::IDENTITY);
        // Deliberately overwrite the SAME texture, then rerecord the same
        // cache before presentation. Merely retaining its live view must
        // fail this; the deferred run owns an immutable content snapshot.
        assert!(
            primary
                .store
                .write_texture_bytes(own.id(), &[255, 0, 0, 255].repeat(2))
        );
        let _ = crate::TextureRenderer::record(primary, &own, Size::new(2, 1), 1., |r| {
            r.fill_quad(
                Quad {
                    bounds: Rectangle::with_size(Size::new(2., 1.)),
                    ..Quad::default()
                },
                iced_core::Color::from_rgb8(255, 0, 0),
            );
        });
        if after {
            later(&mut renderer);
        }
        Headless::screenshot(&mut renderer, Size::new(4, 1), 1., background)
    };
    let actual_prefix = render_run(false);
    let actual_later = render_run(true);
    let expected = root_graph_expected(&prefix, p_bytes);
    assert_eq!(
        actual_prefix, expected,
        "actual root callback plus independent P/reader fold"
    );
    renderer.reset(bounds);
    for (x, bytes) in expected.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(bytes[3], 255);
        renderer.fill_quad(
            Quad {
                bounds: Rectangle {
                    x: x as f32,
                    y: 0.,
                    width: 1.,
                    height: 1.,
                },
                ..Quad::default()
            },
            iced_core::Color::from_rgb8(bytes[0], bytes[1], bytes[2]),
        );
    }
    later(&mut renderer);
    let control = Headless::screenshot(&mut renderer, Size::new(4, 1), 1., background);
    assert_eq!(
        actual_later, control,
        "same later iced draw over independently expected exact prefix"
    );
}
use iced_core::{Font, Pixels, Size};

#[test]
#[ignore = "needs a GPU adapter"]
fn grouped_roles_keep_four_regions_partial_coverage_and_semantic_order() {
    let mut renderer = headless();
    let reader_cache = crate::TextureCache::new();
    let picture_cache = crate::TextureCache::new();
    let f = [128, 0, 0, 128];
    let p = [0, 128, 0, 128];
    for (cache, bytes) in [(&reader_cache, f), (&picture_cache, p)] {
        assert!(crate::testing::write_texture_bytes(
            &mut renderer,
            cache,
            Size::new(4, 1),
            &bytes.repeat(4)
        ));
    }
    let primary = primary(&renderer);
    let store = &primary.store;
    let gpu = store.gpu();
    let target = target(
        gpu,
        Size::new(4, 1),
        "group roles exact oracle",
        wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let draw = FourPixelGroupTarget {
        store,
        target: &target,
        view: &target_view,
    };
    let sample = |bytes: [u8; 4]| -> [Q; 4] {
        std::array::from_fn(|c| {
            Q::new(
                (if c == 3 {
                    (f32::from(bytes[c]) / 255. * 16_777_216.).round() as u32
                } else {
                    LINEAR[usize::from(bytes[c])]
                })
                .into(),
                16_777_216.into(),
            )
        })
    };
    let (f, p) = (sample(f), sample(p));
    let one = Q::from_integer(1.into());
    let dst_bytes = [0, 0, 255, 255];
    let dst = decode(Space::Linear, dst_bytes);
    let opacity = q32(0.3).unwrap();
    let quarter = q32(0.25).unwrap();
    // Independently compose the lower reader group (rank 0), then a
    // coplanar ordinary plane (rank 1), then the paired group (rank 2).
    let lower: [Q; 4] = std::array::from_fn(|c| &quarter * &f[c] + (&one - &quarter) * &dst[c]);
    let beneath: [Q; 4] = std::array::from_fn(|c| &p[c] + (&one - &p[3]) * &lower[c]);
    for width in [2., 1.5] {
        let definitions = group_role_definitions(width, &opacity, &quarter);
        let expected = grouped_role_expected(width, &p, &f, &beneath, &opacity, &one);
        for order in [[0, 1, 2, 3, 4], [4, 3, 1, 2, 0]] {
            let planes: Vec<_> = order
                .iter()
                .map(|&i| {
                    let (bounds, reader, _, _) = &definitions[i];
                    crate::ContextPlane::new(
                        if *reader {
                            reader_cache.clone()
                        } else {
                            picture_cache.clone()
                        },
                        *bounds,
                        *bounds,
                        Matrix3d::IDENTITY,
                    )
                })
                .collect();
            let exact = crate::context::exact_elements(&planes, Affine::IDENTITY)
                .into_iter()
                .map(|mut e| {
                    e.painting = definitions[order[e.plane]].2;
                    e
                })
                .collect();
            let context = crate::context::certified::Context::new(exact);
            let samples: Shaded = planes
                .iter()
                .map(|plane| {
                    lattice_sample(store.view(plane.cache.id()).unwrap(), Tile::new(0, 0, 4, 1))
                })
                .collect();
            let groups = order.map(|i| definitions[i].3.clone()).to_vec();
            draw.check(&context, &samples, &groups, dst_bytes, |actual, forced| {
                assert_eq!(
                    actual, expected,
                    "width={width}, order={order:?}, forced={forced}"
                );
            });
        }
    }
}

struct FourPixelGroupTarget<'a> {
    store: &'a crate::record::WgpuCacheStore,
    target: &'a wgpu::Texture,
    view: &'a wgpu::TextureView,
}

impl FourPixelGroupTarget<'_> {
    fn check(
        &self,
        context: &crate::context::certified::Context,
        samples: &Shaded,
        groups: &[Option<Group>],
        destination: [u8; 4],
        assertion: impl Fn(Vec<u8>, bool),
    ) {
        let gpu = self.store.gpu();
        for forced in [false, true] {
            gpu.queue.write_texture(
                self.target.as_image_copy(),
                &destination.repeat(4),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(16),
                    rows_per_image: None,
                },
                self.target.size(),
            );
            with_forced_cpu_decisions(forced, || {
                render_retained_grouped(
                    &mut self.store.new_renderer(),
                    context.clone(),
                    vec![crate::runs::RunOp::Over; groups.len()],
                    samples.clone(),
                    groups.to_vec(),
                    None,
                    Tile::new(0, 0, 4, 1),
                    [0, 0],
                    self.view,
                );
            });
            assertion(
                crate::renderer::read_back(gpu, self.view, Size::new(4, 1)),
                forced,
            );
        }
    }
}

fn group_role_definitions(
    width: f32,
    opacity: &Q,
    quarter: &Q,
) -> [(Rectangle, bool, usize, Option<Group>); 5] {
    let rect = |x, width| Rectangle {
        x,
        y: 0.,
        width,
        height: 1.,
    };
    [
        (
            rect(0., width),
            true,
            2,
            Some(Group {
                identity: 3,
                role: GroupRole::Reader,
                mode: crate::coverage::run::GroupMode::BackdropPicture,
                opacity: opacity.clone(),
            }),
        ),
        (
            rect(1., 2.),
            false,
            2,
            Some(Group {
                identity: 3,
                role: GroupRole::Picture,
                mode: crate::coverage::run::GroupMode::BackdropPicture,
                opacity: opacity.clone(),
            }),
        ),
        (
            rect(0., 4.),
            true,
            0,
            Some(Group {
                identity: 8,
                role: GroupRole::Reader,
                mode: crate::coverage::run::GroupMode::BackdropPicture,
                opacity: quarter.clone(),
            }),
        ),
        (rect(0., 4.), false, 1, None),
        // Overlapping split role must be folded once, even when
        // another group's physical entries lie between its pieces.
        (
            rect(0., width),
            true,
            2,
            Some(Group {
                identity: 3,
                role: GroupRole::Reader,
                mode: crate::coverage::run::GroupMode::BackdropPicture,
                opacity: opacity.clone(),
            }),
        ),
    ]
}

fn check_partial_post_filter(
    draw: &FourPixelGroupTarget<'_>,
    planes: &[crate::ContextPlane; 2],
    groups: &[Option<Group>],
    g: &[Q; 4],
    dst: &[Q; 4],
    dst_bytes: [u8; 4],
) {
    let half = Q::new(1.into(), 2.into());
    let one = Q::from_integer(1.into());
    let store = draw.store;
    // The final G output clip can cover only part of a spill pixel. Keep
    // Reader whole, but end G at x=2.5: the G-only result in pixel 2 has
    // exactly half area and is averaged with the untouched destination.
    let partial_planes = [
        planes[0].clone(),
        crate::ContextPlane::new(
            planes[1].cache.clone(),
            Rectangle::new(iced_core::Point::new(1., 0.), Size::new(1.5, 1.)),
            Rectangle::new(iced_core::Point::new(1., 0.), Size::new(1.5, 1.)),
            Matrix3d::IDENTITY,
        ),
    ];
    let mut partial_exact = crate::context::exact_elements(&partial_planes, Affine::IDENTITY);
    for element in &mut partial_exact {
        element.painting = 0;
    }
    let partial_context = crate::context::certified::Context::new(partial_exact);
    let partial_samples: Shaded = partial_planes
        .iter()
        .map(|plane| lattice_sample(store.view(plane.cache.id()).unwrap(), Tile::new(0, 0, 4, 1)))
        .collect();
    let reader_only: [Q; 4] = std::array::from_fn(|c| (&one - &half) * &dst[c]);
    let overlap: [Q; 4] = std::array::from_fn(|c| &half * &g[c] + (&one - &half) * &dst[c]);
    let spill: [Q; 4] = std::array::from_fn(|c| &half * &g[c] + (&one - &half * &g[3]) * &dst[c]);
    let partial: [Q; 4] = std::array::from_fn(|c| &half * &spill[c] + &half * &dst[c]);
    let partial_expected: Vec<_> = [reader_only, overlap, partial, dst.clone()]
        .into_iter()
        .flat_map(|value| quantise(Space::Linear, &value))
        .collect();
    draw.check(
        &partial_context,
        &partial_samples,
        groups,
        dst_bytes,
        |actual, forced| {
            assert_eq!(
                actual, partial_expected,
                "post-filter partial G spill forced={forced}",
            );
        },
    );
}

fn ordinary_warp_fixture(
    store: &crate::record::WgpuCacheStore,
    source: &crate::TextureCache,
    size: Size<u32>,
) -> (crate::context::certified::Context, Shaded) {
    let bounds = Rectangle::with_size(Size::new(size.width as f32, size.height as f32));
    let mut plane = crate::ContextPlane::new(source.clone(), bounds, bounds, Matrix3d::IDENTITY);
    plane.warp = Some(crate::warp::SampleWarp {
        warp: crate::Genie::new(0.63, crate::GenieShape::default()).into(),
        content: bounds,
        corners: 2.75.into(),
        reader: None,
    });
    let planes = [plane];
    let context = crate::context::certified::Context::new(crate::context::exact_elements(
        &planes,
        Affine::IDENTITY,
    ));
    let samples = ContextPrimitive::shading(
        &planes,
        Affine::IDENTITY,
        vec![store.view_and_size(source.id())],
    );
    (context, samples)
}

fn grouped_role_expected(
    width: f32,
    p: &[Q; 4],
    f: &[Q; 4],
    beneath: &[Q; 4],
    opacity: &Q,
    one: &Q,
) -> Vec<u8> {
    (0..4)
        .flat_map(|x| {
            let has_p = x == 1 || x == 2;
            let picture: [Q; 4] = if has_p {
                (*p).clone()
            } else {
                std::array::from_fn(|_| Q::from_integer(0.into()))
            };
            let with_reader: [Q; 4] = std::array::from_fn(|c| {
                opacity * (&picture[c] + (one - &picture[3]) * &f[c])
                    + (one - opacity) * &beneath[c]
            });
            let without_reader: [Q; 4] = std::array::from_fn(|c| {
                opacity * &picture[c] + (one - opacity * &picture[3]) * &beneath[c]
            });
            let covered = q32((width - x as f32).clamp(0., 1.)).unwrap();
            let value = std::array::from_fn(|c| {
                &covered * &with_reader[c] + (one - &covered) * &without_reader[c]
            });
            quantise(Space::Linear, &value)
        })
        .collect()
}

fn root_graph_run(own: &crate::TextureCache, bounds: Rectangle) -> crate::runs::Run {
    use iced_animate::filter::{Filter, FilterList};
    let output_box = Rectangle {
        x: 1.,
        y: 0.,
        width: 2.,
        height: 1.,
    };
    let reader_box = Rectangle {
        x: 0.,
        y: 0.,
        width: 2.,
        height: 1.,
    };
    let mut picture =
        crate::ContextPlane::new(own.clone(), output_box, output_box, Matrix3d::IDENTITY);
    picture.support = Some(crate::runs::FLAT_SUPPORT);
    picture.op = crate::runs::RunOp::Replace { opacity: 0.5 };
    let mut reader =
        crate::ContextPlane::new(own.clone(), reader_box, reader_box, Matrix3d::IDENTITY);
    reader.support = Some(crate::runs::FLAT_SUPPORT);
    let root = crate::TextureCache::new();
    picture.glass = Some(crate::runs::GlassPlane {
        identity: crate::TextureCache::new().id(),
        root: root.id(),
        authored_scope: None,
        backdrop: crate::runs::GlassBackdrop::Root,
        reader: Box::new(reader),
        source: own.clone(),
        picture: Some(own.clone()),
        post_filter: None,
        picture_version: 1,
        publication: None,
        frost: crate::Frost {
            radius: 0.,
            corners: iced_core::border::Radius::default(),
            filter: FilterList::new([Filter::Brightness(0.)]),
        },
        mirror: true,
        filtered: None,
    });
    crate::runs::Run {
        root,
        elements: vec![crate::runs::RunElement {
            plane: picture,
            block: 0,
        }],
        clip: bounds,
    }
}

fn root_graph_expected(prefix: &[u8], p_bytes: [u8; 4]) -> Vec<u8> {
    let p: [Q; 4] = std::array::from_fn(|c| {
        Q::new(
            (if c == 3 {
                (f32::from(p_bytes[c]) / 255. * 16_777_216.).round() as u32
            } else {
                LINEAR[usize::from(p_bytes[c])]
            })
            .into(),
            16_777_216.into(),
        )
    });
    let one = Q::from_integer(1.into());
    let half = Q::new(1.into(), 2.into());
    prefix
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(x, bytes)| {
            let dst = decode(Space::Linear, *bytes);
            let value = match x {
                0 => std::array::from_fn(|c| {
                    &half
                        * (if c == 3 {
                            one.clone()
                        } else {
                            Q::from_integer(0.into())
                        })
                        + &half * &dst[c]
                }),
                1 => std::array::from_fn(|c| {
                    &half * (if c == 3 { one.clone() } else { p[c].clone() }) + &half * &dst[c]
                }),
                2 => std::array::from_fn(|c| &half * &p[c] + (&one - &half * &p[3]) * &dst[c]),
                _ => dst,
            };
            quantise(Space::Linear, &value)
        })
        .collect()
}

fn initialize_target(
    gpu: &crate::record::GpuContext,
    target: &wgpu::Texture,
    bytes: &[u8],
    width: u32,
) {
    gpu.queue.write_texture(
        target.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: None,
        },
        target.size(),
    );
}

/// A zero-area Reader does not erase its visible P. A later Root must read
/// that P as an ordinary behind-marker input, without an empty F graph edge.
#[test]
#[ignore = "needs a GPU adapter"]
fn zero_reader_preserves_visible_picture_and_later_root_input() {
    use iced_core::Renderer as _;

    let mut renderer = headless();
    let logical = Rectangle::with_size(Size::new(4.0, 1.0));
    for (texel, expected_picture) in [
        ([255, 0, 0, 255], [255, 0, 0, 255]),
        // Black at alpha128 over opaque blue leaves linear blue127/255.
        // IEC sRGB encodes that to187; no renderer's blend is the oracle.
        ([0, 0, 0, 128], [0, 0, 187, 255]),
    ] {
        let blue = (255.0 * (1.055 * (127.0_f64 / 255.0).powf(1.0 / 2.4) - 0.055)).round() as u8;
        assert_eq!(blue, 187);
        for later_reader in [false, true] {
            for forced in [false, true] {
                renderer.reset(logical);
                let picture = crate::TextureCache::new();
                assert!(crate::testing::write_texture_bytes(
                    &mut renderer,
                    &picture,
                    Size::new(2, 1),
                    &texel.repeat(2),
                ));
                let primary = primary_mut(&mut renderer);
                let run = zero_reader_run(primary.root.clone(), &picture, later_reader);
                let before = crate::testing::canonical_gpu_backdrop_filter_runs();
                primary.enqueue_gpu_glass(run, Affine::IDENTITY);
                let actual = with_forced_cpu_decisions(forced, || {
                    renderer.screenshot(
                        Size::new(4, 1),
                        1.0,
                        iced_core::Color::from_rgb8(0, 0, 255),
                    )
                });
                let expected = [
                    [0, 0, 255, 255],
                    expected_picture,
                    expected_picture,
                    [0, 0, 255, 255],
                ]
                .concat();
                assert_eq!(
                    actual, expected,
                    "later={later_reader} forced={forced} P={texel:?}"
                );
                assert_eq!(
                    crate::testing::canonical_gpu_backdrop_filter_runs() - before,
                    u64::from(later_reader),
                    "only the genuinely nonempty later Reader owns F"
                );
            }
        }
    }
}

fn zero_reader_run(
    root: crate::TextureCache,
    picture: &crate::TextureCache,
    later_reader: bool,
) -> crate::runs::Run {
    use crate::runs::{GlassBackdrop, GlassPlane, RunElement, RunOp};
    use iced_animate::filter::{Filter, FilterList};

    let empty = Rectangle::new(iced_core::Point::new(1.0, 1.0), Size::new(2.0, 0.0));
    let bounds = Rectangle::new(iced_core::Point::new(1.0, 0.0), Size::new(2.0, 1.0));
    let make_plane = |bounds| {
        let mut plane =
            crate::ContextPlane::new(picture.clone(), bounds, bounds, Matrix3d::IDENTITY);
        plane.support = Some(crate::runs::FLAT_SUPPORT);
        plane.op = RunOp::Replace { opacity: 1.0 };
        plane
    };
    let empty_reader = make_plane(empty);
    let payload = |identity, reader, own| GlassPlane {
        identity,
        root: root.id(),
        authored_scope: None,
        backdrop: GlassBackdrop::Root,
        reader: Box::new(reader),
        source: picture.clone(),
        picture: own,
        post_filter: None,
        picture_version: 1,
        publication: None,
        frost: crate::Frost {
            radius: 0.0,
            corners: iced_core::border::Radius::default(),
            filter: FilterList::new([Filter::Brightness(1.0)]),
        },
        mirror: true,
        filtered: None,
    };
    let mut reader = empty_reader.clone();
    reader.glass = Some(payload(picture.id(), empty_reader.clone(), None));
    let mut own = make_plane(bounds);
    own.glass = Some(payload(picture.id(), empty_reader, Some(picture.clone())));
    let mut elements = vec![
        RunElement {
            plane: reader,
            block: 0,
        },
        RunElement {
            plane: own,
            block: 0,
        },
    ];
    if later_reader {
        let mut reader = make_plane(bounds);
        reader.glass = Some(payload(
            crate::TextureCache::new().id(),
            reader.clone(),
            None,
        ));
        elements.push(RunElement {
            plane: reader,
            block: 1,
        });
    }
    crate::runs::Run {
        root,
        elements,
        clip: Rectangle::with_size(Size::new(4.0, 1.0)),
    }
}

/// A known-clear prefix is immutable evidence, not permission to reuse a
/// changed ordinary source, target clear, or intervening stock operation.
#[test]
#[ignore = "needs a GPU adapter"]
fn known_clear_root_reuse_preserves_changes_and_retires_after_gaps() {
    use iced_core::Renderer as _;
    let red = [255, 0, 0];
    let green = [0, 255, 0];
    let blue = [0, 0, 255];
    let bounds = Rectangle::with_size(Size::new(4.0, 1.0));
    for forced in [false, true] {
        let mut renderer = headless();
        let source = crate::TextureCache::new();
        let identity = crate::TextureCache::new();
        let root = primary(&renderer).root.clone();
        let mut source_rgb = red;
        for (frame, (clear, stock, changed, draw, work)) in [
            (blue, None, Some(red), true, 1),
            (blue, None, None, true, 0),
            (red, None, None, true, 1),
            (red, None, Some(green), true, 1),
            (red, None, None, true, 0),
            (red, Some(blue), None, true, 1),
            (red, Some(red), None, true, 1),
            (red, None, None, false, 0),
            (red, None, None, true, 1),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(rgb) = changed {
                source_rgb = rgb;
                source.invalidate();
                assert!(crate::testing::write_texture_bytes(
                    &mut renderer,
                    &source,
                    Size::new(2, 1),
                    &[rgb[0], rgb[1], rgb[2], 255].repeat(2),
                ));
            }
            renderer.reset(bounds);
            if let Some(rgb) = stock {
                renderer.fill_quad(
                    iced_core::renderer::Quad {
                        bounds,
                        ..Default::default()
                    },
                    Color::from_rgb8(rgb[0], rgb[1], rgb[2]),
                );
            }
            let before = crate::testing::canonical_gpu_backdrop_filter_runs();
            if draw {
                let run = clear_prefix_run(&root, &identity, &source, bounds);
                primary_mut(&mut renderer).enqueue_gpu_glass(run, Affine::IDENTITY);
            }
            let actual = with_forced_cpu_decisions(forced, || {
                renderer.screenshot(
                    Size::new(4, 1),
                    1.0,
                    Color::from_rgb8(clear[0], clear[1], clear[2]),
                )
            });
            let expected: Vec<_> = (0..4)
                .flat_map(|x| {
                    let input = if draw && x < 2 {
                        source_rgb
                    } else {
                        stock.unwrap_or(clear)
                    };
                    let rgb = if draw { input.map(|c| 255 - c) } else { input };
                    [rgb[0], rgb[1], rgb[2], 255]
                })
                .collect();
            assert_eq!(actual, expected, "frame={frame} forced={forced}");
            assert_eq!(
                crate::testing::canonical_gpu_backdrop_filter_runs() - before,
                work,
                "actual F executions frame={frame} forced={forced}"
            );
            if !draw || stock.is_some() {
                assert!(primary(&renderer).wgpu_segments.clear_prefix.is_none());
            }
        }
    }
}

fn clear_prefix_run(
    root: &crate::TextureCache,
    identity: &crate::TextureCache,
    source: &crate::TextureCache,
    bounds: Rectangle,
) -> crate::runs::Run {
    use crate::runs::{GlassBackdrop, GlassPlane, Run, RunElement, RunOp};
    use iced_animate::filter::{Filter, FilterList};
    let source_bounds = Rectangle::with_size(Size::new(2.0, 1.0));
    let mut ordinary = crate::ContextPlane::new(
        source.clone(),
        source_bounds,
        source_bounds,
        Matrix3d::IDENTITY,
    );
    ordinary.support = Some(crate::runs::FLAT_SUPPORT);
    let mut reader = crate::ContextPlane::new(source.clone(), bounds, bounds, Matrix3d::IDENTITY);
    reader.support = Some(crate::runs::FLAT_SUPPORT);
    let payload = reader.clone();
    reader.op = RunOp::Replace { opacity: 1.0 };
    reader.glass = Some(GlassPlane {
        identity: identity.id(),
        root: root.id(),
        authored_scope: None,
        backdrop: GlassBackdrop::Root,
        reader: Box::new(payload),
        source: source.clone(),
        picture: None,
        post_filter: None,
        picture_version: 1,
        publication: None,
        frost: crate::Frost {
            radius: 0.0,
            corners: iced_core::border::Radius::default(),
            filter: FilterList::new([Filter::Invert(1.0)]),
        },
        mirror: true,
        filtered: None,
    });
    Run {
        root: root.clone(),
        elements: vec![
            RunElement {
                plane: ordinary,
                block: 0,
            },
            RunElement {
                plane: reader,
                block: 1,
            },
        ],
        clip: bounds,
    }
}

/// A pure stock-quad segment can be presented into both native histories
/// without consuming its ordered commands or rerounding the actual target.
#[test]
#[ignore = "needs a GPU adapter"]
fn stock_quad_segment_can_replay_into_both_native_scope_histories() {
    use iced_core::Renderer as _;
    use iced_core::renderer::Quad;

    let alpha_one = Color::from_rgba8(0, 0, 0, 1. / 255.);
    let outside = Color::from_rgba8(0, 0, 0, 128. / 255.);
    check_native_stock_replay(Size::new(8, 4), outside, |renderer, bounds| {
        for _ in 0..2 {
            renderer.fill_quad(
                Quad {
                    bounds,
                    ..Quad::default()
                },
                alpha_one,
            );
        }
    });
}

const TYPED_STOCK_SIZE: Size<u32> = Size::new(64, 32);
const TYPED_STOCK_OUTSIDE: Color = Color::from_rgba8(60, 104, 148, 0.5);

fn check_native_stock_replay(
    size: Size<u32>,
    outside: Color,
    paint: impl Fn(&mut iced_wgpu::Renderer, Rectangle),
) {
    use iced_core::Renderer as _;

    let renderer = headless();
    let native = primary(&renderer);
    let gpu = native.store.gpu();
    let bounds = Rectangle::with_size(Size::new(size.width as f32, size.height as f32));
    let viewport = Viewport::with_physical_size(size, 1.);
    let backgrounds = [outside, Color::TRANSPARENT];
    let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
    let targets = ["actual stock history", "scoped stock history"].map(|label| {
        target(gpu, size, label, usage).create_view(&wgpu::TextureViewDescriptor::default())
    });
    let reference = target(gpu, size, "independent stock target", usage)
        .create_view(&wgpu::TextureViewDescriptor::default());
    let mut stock = native.store.new_renderer();
    let mut fresh = native.store.new_renderer();
    let expected = backgrounds.map(|background| {
        fresh.reset(bounds);
        let empty = (background == Color::TRANSPARENT).then(|| {
            crate::context_gpu::present_segment(
                &mut fresh,
                Some(background),
                &reference,
                &viewport,
            );
            let bytes = crate::renderer::read_back(gpu, &reference, size);
            fresh.reset(bounds);
            bytes
        });
        paint(&mut fresh, bounds);
        crate::context_gpu::present_segment(&mut fresh, Some(background), &reference, &viewport);
        let expected = crate::renderer::read_back(gpu, &reference, size);
        if let Some(empty) = empty {
            assert_ne!(
                expected, empty,
                "the stock commands contribute actual pixels"
            );
        }
        expected
    });
    for order in [[0, 1], [1, 0]] {
        stock.reset(bounds);
        paint(&mut stock, bounds);
        for lane in order {
            crate::context_gpu::present_segment(
                &mut stock,
                Some(backgrounds[lane]),
                &targets[lane],
                &viewport,
            );
        }
        for (lane, view) in targets.iter().enumerate() {
            assert_eq!(
                crate::renderer::read_back(gpu, view, size),
                expected[lane],
                "native lane {lane}, order={order:?}",
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn stock_text_can_replay_into_both_native_scope_histories() {
    use iced_core::text::Renderer as _;

    check_native_stock_replay(TYPED_STOCK_SIZE, TYPED_STOCK_OUTSIDE, |renderer, bounds| {
        renderer.fill_text(
            iced_core::text::Text {
                content: "Scope".into(),
                bounds: bounds.size(),
                size: Pixels(17.),
                line_height: iced_core::text::LineHeight::default(),
                font: Font::DEFAULT,
                align_x: iced_core::text::Alignment::Left,
                align_y: iced_core::alignment::Vertical::Top,
                shaping: iced_core::text::Shaping::Basic,
                wrapping: iced_core::text::Wrapping::None,
            },
            iced_core::Point::new(6., 4.),
            Color::from_rgba8(40, 180, 125, 0.5),
            bounds,
        );
    });
}

#[cfg(feature = "image")]
#[test]
#[ignore = "needs a GPU adapter"]
fn stock_image_can_replay_into_both_native_scope_histories() {
    use iced_core::image::Renderer as _;

    let pixels = [40, 180, 125, 128].repeat(4);
    let handle = iced_core::image::Handle::from_rgba(2, 2, pixels);
    check_native_stock_replay(TYPED_STOCK_SIZE, TYPED_STOCK_OUTSIDE, |renderer, bounds| {
        let shown = Rectangle::new(iced_core::Point::new(2., 4.), Size::new(17., 15.));
        renderer.draw_image(iced_core::image::Image::new(handle.clone()), shown, bounds);
    });
}

#[cfg(feature = "canvas")]
#[test]
#[ignore = "needs a GPU adapter"]
fn stock_live_geometry_can_replay_into_both_native_scope_histories() {
    use iced_graphics::geometry::Renderer as _;
    use iced_graphics::geometry::frame::Backend as _;

    check_native_stock_replay(TYPED_STOCK_SIZE, TYPED_STOCK_OUTSIDE, |renderer, bounds| {
        let mut frame = renderer.new_frame(bounds);
        frame.fill_rectangle(
            iced_core::Point::new(2.25, 4.5),
            Size::new(24., 18.),
            Color::from_rgba8(40, 180, 125, 0.5),
        );
        renderer.draw_geometry(frame.into_geometry());
    });
}

/// The companion draw loads each native history's previous pixel values.
/// Replaying stock must neither clear one nor copy the other into it.
#[test]
#[ignore = "needs a GPU adapter"]
fn stock_quad_replay_loads_independent_stored_scope_histories() {
    use iced_core::Renderer as _;
    use iced_core::renderer::Quad;

    let renderer = headless();
    let native = primary(&renderer);
    let gpu = native.store.gpu();
    let size = Size::new(8, 4);
    let bounds = Rectangle::with_size(Size::new(8., 4.));
    let viewport = Viewport::with_physical_size(size, 1.);
    let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
        | wgpu::TextureUsages::COPY_SRC
        | wgpu::TextureUsages::COPY_DST;
    let create = |label| {
        target(gpu, size, label, usage).create_view(&wgpu::TextureViewDescriptor::default())
    };
    let actual = create("previous actual history");
    let scoped = create("previous scoped history");
    let reference = create("independently presented native history");
    let actual_before = [50, 20, 100, 188].repeat(32);
    let scoped_before = [0, 0, 40, 64].repeat(32);
    let before = [&actual_before, &scoped_before];
    let paint = |stock: &mut iced_wgpu::Renderer| {
        stock.reset(bounds);
        for x in [0., 1.] {
            stock.fill_quad(
                Quad {
                    bounds: Rectangle::new(iced_core::Point::new(x, 0.), Size::new(3., 4.)),
                    ..Quad::default()
                },
                Color::from_rgba8(44, 84, 124, 0.5),
            );
        }
    };
    let mut fresh = native.store.new_renderer();
    let expected = before.map(|bytes| {
        initialize_target(gpu, reference.texture(), bytes, size.width);
        paint(&mut fresh);
        crate::context_gpu::present_segment(&mut fresh, None, &reference, &viewport);
        let drawn = crate::renderer::read_back(gpu, &reference, size);
        assert_ne!(
            &drawn[..4],
            &bytes[..4],
            "stock contributes inside the quad"
        );
        assert_eq!(
            &drawn[28..32],
            &bytes[28..32],
            "Load retains untouched texels"
        );
        drawn
    });
    let views = [&actual, &scoped];
    let mut stock = native.store.new_renderer();
    for order in [[0, 1], [1, 0]] {
        for (view, bytes) in views.iter().zip(before) {
            initialize_target(gpu, view.texture(), bytes, size.width);
        }
        paint(&mut stock);
        for lane in order {
            crate::context_gpu::present_segment(&mut stock, None, views[lane], &viewport);
        }
        for (lane, view) in views.iter().enumerate() {
            assert_eq!(
                crate::renderer::read_back(gpu, view, size),
                expected[lane],
                "native Load history lane={lane} order={order:?}",
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn bounded_authored_history_restores_every_native_byte_in_both_stores() {
    let renderer = headless();
    let gpu = primary(&renderer).store.gpu();
    let size = Size::new(257, 256);
    let native = wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT;
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let create = |size: Size<u32>, format, usage| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("exact bounded native history control"),
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let source = create(size, format, native | wgpu::TextureUsages::COPY_DST);
        let packed = |x: u32, y: u32| -> [u8; 4] {
            let x = (x % 256) as u8;
            [x, x.rotate_left(3), x.wrapping_mul(233), y as u8]
        };
        let expected: Vec<_> = (0..size.height)
            .flat_map(|y| (0..size.width).flat_map(move |x| packed(x, y)))
            .collect();
        initialize_target(gpu, &source, &expected, size.width);
        let bounded =
            NativeFrameTiles::allocate(&gpu.device, &source, 64).expect("positive native cap");
        bounded.capture(gpu, &source);
        for usage in [native, native | wgpu::TextureUsages::COPY_DST] {
            let output = create(size, format, usage);
            let view = output.create_view(&wgpu::TextureViewDescriptor::default());
            bounded.prepare_restore(gpu, &output);
            bounded.restore(gpu, &view);
            assert_eq!(
                crate::renderer::read_back(gpu, &view, size),
                expected,
                "{format:?}, {usage:?}"
            );
        }
        let output_size = Size::new(11, 9);
        let backdrop = create(
            output_size,
            crate::CACHE_FORMAT,
            native | wgpu::TextureUsages::COPY_DST,
        );
        let view = backdrop.create_view(&wgpu::TextureViewDescriptor::default());
        let grid = [-19, 23];
        let owned =
            crate::glass_graph::Tile::new(grid[0] + 59, grid[1] + 61, grid[0] + 70, grid[1] + 70);
        let subregion: Vec<_> = (61..70)
            .flat_map(|y| {
                (59..70).flat_map(move |x| {
                    let mut bytes = packed(x, y);
                    if format != crate::CACHE_FORMAT {
                        bytes.swap(0, 2);
                    }
                    bytes
                })
            })
            .collect();
        bounded.initialise_backdrop(gpu, grid, owned, &view);
        assert_eq!(
            crate::renderer::read_back(gpu, &view, output_size),
            subregion,
            "{format:?} exact crossing of a native tile seam"
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_reader_budget_keeps_ordinary_planes_and_other_readers() {
    use crate::runs::GlassBackdrop;
    use iced_core::Renderer as _;

    let mut renderer = headless();
    let source = TextureCache::new();
    let size = Size::new(2, 1);
    assert!(crate::testing::write_texture_bytes(
        &mut renderer,
        &source,
        size,
        &[255, 0, 0, 255].repeat(2)
    ));
    let root = primary(&renderer).root.clone();
    let bounds = Rectangle::with_size(Size::new(4., 1.));
    let wide = Rectangle::with_size(Size::new(256., 1.));
    let sampling =
        crate::snapshot_mip::Sampling::filtered(size, vec![(source.clone(), (0, 0), size)])
            .unwrap();
    let draw = |renderer: &mut crate::Renderer, run| {
        renderer.reset(bounds);
        primary_mut(renderer).enqueue_gpu_glass(run, Affine::IDENTITY);
        renderer.screenshot(Size::new(4, 1), 1., Color::from_rgb8(0, 0, 255))
    };
    let good = clear_prefix_run(&root, &TextureCache::new(), &source, bounds);
    let expected = draw(&mut renderer, good.clone());
    assert_eq!(
        expected,
        [
            [0, 255, 255, 255],
            [0, 255, 255, 255],
            [255, 255, 0, 255],
            [255, 255, 0, 255]
        ]
        .concat()
    );
    for (snapshot, point_only) in [(true, false), (true, true), (false, false)] {
        let mut run = good.clone();
        let mut extra = clear_prefix_run(&root, &TextureCache::new(), &source, wide)
            .elements
            .pop()
            .unwrap();
        let glass = extra.plane.glass.as_mut().unwrap();
        glass.backdrop = GlassBackdrop::Named(crate::node::NamedGlassSource {
            source: source.id(),
            cache: source.clone(),
            size,
            source_scale: 1.,
            space: crate::node::NamedSourceSpace::Target,
            to_target: if snapshot && !point_only {
                Matrix3d::with_scale(1., 0.5, 1.)
            } else {
                Matrix3d::with_scale(256., 1., 1.)
            },
            filter: crate::FilterQuality::Bilinear,
            filter_scale: 1.,
            lattice_shift: (0, 0),
            window: None,
            sample_family: 0,
            sample_owned: None,
            sample_read: None,
            snapshot: snapshot.then(|| sampling.clone()),
            snapshot_areas: Vec::new(),
            source_clip: None,
            destination_clip: None,
            epoch: 1,
            placement_epoch: 1,
        });
        // The later root must replan its behind operands when the wide reader
        // is rejected. A partial old graph would invert the wrong pixels.
        run.elements[1].block = 2;
        run.elements.insert(1, extra);
        let admitted = draw(&mut renderer, run.clone());
        assert_ne!(
            admitted, expected,
            "wide reader was visible, snapshot={snapshot}"
        );
        // Force a fresh evaluation even for the byte-identical point case.
        let GlassBackdrop::Named(named) =
            &mut run.elements[1].plane.glass.as_mut().unwrap().backdrop
        else {
            unreachable!()
        };
        named.epoch += 1;
        let limit = &crate::glass_graph::TEST_READER_BUDGET;
        renderer.reset(bounds);
        let previous = limit.get();
        if snapshot {
            limit.set(1024);
        }
        primary_mut(&mut renderer).enqueue_gpu_glass(run, Affine::IDENTITY);
        // Constrain just the stage under test. A skipped enqueue check must
        // not pass by triggering the independent deferred planning limit.
        limit.set(if snapshot { previous } else { 1024 });
        let actual = renderer.screenshot(Size::new(4, 1), 1., Color::from_rgb8(0, 0, 255));
        limit.set(previous);
        assert_eq!(
            actual,
            if point_only { &admitted } else { &expected }.as_slice(),
            "snapshot={snapshot} point_only={point_only}"
        );
    }
}
