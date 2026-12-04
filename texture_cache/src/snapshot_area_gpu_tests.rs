//! GPU operation contract for D44 R2-F native-storage area integration.

use iced_animate::transform::Affine;
use iced_core::{Font, Pixels, Rectangle, Size, renderer::Headless};

#[test]
#[ignore = "needs a GPU adapter"]
fn logical_edge_descends_to_rounded_children_in_canonical_level_order() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .unwrap();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));
    let mut owners = Vec::new();
    let mut inputs = Vec::new();
    for level in 0..=2 {
        let size = Size::new(3_u32.div_ceil(1 << level), 16 >> level);
        let mut bytes = Vec::new();
        for y in 0..size.height {
            for x in 0..size.width {
                let (red, alpha) = match (level, x) {
                    (0, 2) => (8, 255),
                    (0, 0) => (127, 255),
                    (0, 1) => (if y % 2 == 0 { 127 } else { 129 }, 255),
                    (1, 0) => (128, 255),
                    (1, 1) => (4, 128),
                    (2, 0) => (66, 192),
                    _ => unreachable!(),
                };
                bytes.extend_from_slice(&[red, 0, 0, alpha]);
            }
        }
        let owner = store
            .import_transfer_image(&crate::TransferImage {
                size,
                scale: 1.0,
                encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
                bytes: bytes.into(),
            })
            .unwrap();
        let (read, actual) = store.read_view_and_size(owner.id()).unwrap();
        assert_eq!(actual, size);
        owners.push(owner);
        inputs.push(crate::snapshot_area_gpu::Input {
            read,
            level,
            origin: (0, 0),
            size,
        });
    }
    // Both axes16 -> rho²256 -> selectedlevel2, blend0. The logical source
    // width3 is intentionally unrelated to this destination footprint width.
    let map = crate::read::ReadMap::new(
        crate::read::Map64::IDENTITY,
        Rectangle::with_size(Size::new(1., 1.)),
        (16., 16.),
    )
    .unwrap();
    let footprint = map.area_footprint((0, 0)).unwrap();
    assert_eq!(
        crate::snapshot_mip::choose_metrics(footprint.sum, footprint.det2),
        crate::snapshot_mip::FootprintLevels::Minified(crate::snapshot_mip::LevelChoice {
            level: 2,
            blend: 0.
        })
    );
    // Reverse physical input order: semantic accumulation must still sort by
    // level/y/x, including the level1 native means retained near the boundary.
    inputs.reverse();
    let pipeline = crate::snapshot_area_gpu::Pipeline::new(&gpu.device);
    for clip in [None, Some([0., 0., 3., 16.])] {
        let output = pipeline.run(
            &gpu.device,
            &gpu.queue,
            map,
            Size::new(3, 16),
            clip,
            (0, 0),
            Size::new(1, 1),
            inputs.clone(),
        );
        assert_eq!(
            crate::renderer::read_back(gpu, output.render(), Size::new(1, 1)),
            [17, 0, 0, 48],
            "clip={clip:?}"
        );
    }
    // The original coarse-cell behavior sampled a padded native mean over
    // source[3,4), leaking visible colour beyond the width3 logical extent.
    let exterior = crate::read::ReadMap::new(
        crate::read::Map64::translate(-3. / 16., 0.),
        Rectangle::with_size(Size::new(1., 1.)),
        (16., 16.),
    )
    .unwrap();
    let output = pipeline.run(
        &gpu.device,
        &gpu.queue,
        exterior,
        Size::new(3, 16),
        None,
        (0, 0),
        Size::new(1, 1),
        inputs,
    );
    assert_eq!(
        crate::renderer::read_back(gpu, output.render(), Size::new(1, 1)),
        [0; 4]
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn native_snapshot_area_matches_an_independent_four_to_one_box() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));
    let source = store
        .import_transfer_image(&crate::TransferImage {
            size: Size::new(4, 1),
            scale: 1.0,
            encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
            bytes: vec![
                255, 0, 0, 255, // one red texel
                0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255,
            ]
            .into(),
        })
        .unwrap();
    let (read, source_size) = store.read_view_and_size(source.id()).unwrap();
    assert_eq!(source_size, Size::new(4, 1));
    let map = crate::read::ReadMap::new(
        crate::read::Map64::from_affine(Affine::IDENTITY),
        Rectangle::with_size(Size::new(1.0, 1.0)),
        (4.0, 1.0),
    )
    .unwrap();
    let pipeline = crate::snapshot_area_gpu::Pipeline::new(&gpu.device);
    let output = pipeline.run(
        &gpu.device,
        &gpu.queue,
        map,
        Size::new(4, 1),
        None,
        (0, 0),
        Size::new(1, 1),
        vec![crate::snapshot_area_gpu::Input {
            read,
            level: 0,
            origin: (0, 0),
            size: Size::new(4, 1),
        }],
    );
    assert_eq!(
        crate::renderer::read_back(gpu, output.render(), Size::new(1, 1)),
        [64, 0, 0, 255],
        "one red and three black native texels average in encoded storage"
    );
}

/// Two physical windows must not change the authored global row-major f32
/// sum. These weights sit on a byte boundary: adding each two-texel row
/// segment as a subtotal rounds to 114, while continuing the literal
/// logical `(y,x)` accumulator through every term rounds to 113. The
/// expected value is derived below without calling the production footprint
/// integrator.
#[test]
#[ignore = "needs a GPU adapter"]
fn native_snapshot_area_streams_windows_in_canonical_row_order() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));

    let values = [232, 110, 63, 39, 212, 62, 128, 52];
    let window = |columns: [usize; 2]| {
        let mut bytes = Vec::new();
        for row in 0..2 {
            for column in columns {
                bytes.extend_from_slice(&[values[row * 4 + column], 0, 0, 255]);
            }
        }
        store
            .import_transfer_image(&crate::TransferImage {
                size: Size::new(2, 2),
                scale: 1.0,
                encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
                bytes: bytes.into(),
            })
            .unwrap()
    };
    let left = window([0, 1]);
    let right = window([2, 3]);

    let x0 = 0.107_997_55_f32;
    let x1 = 3.737_282_3_f32;
    let y0 = 0.125_381_29_f32;
    let y1 = 1.511_065_7_f32;
    let map = crate::read::ReadMap::new(
        crate::read::Map64::scale(4.0 / f64::from(x1 - x0), 2.0 / f64::from(y1 - y0)).then_after(
            crate::read::Map64::translate(-f64::from(x0) / 4.0, -f64::from(y0) / 2.0),
        ),
        Rectangle::with_size(Size::new(1.0, 1.0)),
        (4.0, 2.0),
    )
    .unwrap();

    // Independent literal rectangle/cell intersection, in canonical y/x
    // order and the same explicit f32 operation sequence as the contract.
    let mut sum = 0.0_f32;
    for row in 0..2 {
        for column in 0..4 {
            let width = ((column + 1) as f32).min(x1) - (column as f32).max(x0);
            let height = ((row + 1) as f32).min(y1) - (row as f32).max(y0);
            let weight = width.max(0.0) * height.max(0.0);
            sum += weight * f32::from(values[row * 4 + column]);
        }
    }
    let area = (x1 - x0) * (y1 - y0);
    assert_eq!((sum / area).round() as u8, 113);

    // Independent reproduction of the rejected grouping: each physical
    // two-column row segment starts from zero, then its subtotal is added to
    // the running value. It differs by one final byte.
    let mut segmented = 0.0_f32;
    for row in 0..2 {
        for first_column in [0, 2] {
            let mut subtotal = 0.0_f32;
            for column in first_column..first_column + 2 {
                let width = ((column + 1) as f32).min(x1) - (column as f32).max(x0);
                let height = ((row + 1) as f32).min(y1) - (row as f32).max(y0);
                subtotal += width.max(0.0) * height.max(0.0) * f32::from(values[row * 4 + column]);
            }
            segmented += subtotal;
        }
    }
    assert_eq!((segmented / area).round() as u8, 114);

    let inputs = [(left, 0_i64), (right, 2_i64)]
        .into_iter()
        .map(|(cache, x)| {
            let (read, size) = store.read_view_and_size(cache.id()).unwrap();
            assert_eq!(size, Size::new(2, 2));
            crate::snapshot_area_gpu::Input {
                read,
                level: 0,
                origin: (x, 0),
                size,
            }
        })
        .collect();
    let output = crate::snapshot_area_gpu::Pipeline::new(&gpu.device).run(
        &gpu.device,
        &gpu.queue,
        map,
        Size::new(4, 2),
        None,
        (0, 0),
        Size::new(1, 1),
        inputs,
    );
    assert_eq!(
        crate::renderer::read_back(gpu, output.render(), Size::new(1, 1)),
        [113, 0, 0, 255]
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn native_snapshot_area_rebases_polygon_area_at_far_source_indices() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));
    let source = store
        .import_transfer_image(&crate::TransferImage {
            size: Size::new(4, 2),
            scale: 1.0,
            encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
            bytes: vec![200; 4 * 2 * 4].into(),
        })
        .unwrap();
    let (read, size) = store.read_view_and_size(source.id()).unwrap();
    let map = crate::read::ReadMap::from_uniform([
        [4.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
        [4_000_000.0, 3_000_000.0, 0.0, 0.0],
    ]);
    let output = crate::snapshot_area_gpu::Pipeline::new(&gpu.device).run(
        &gpu.device,
        &gpu.queue,
        map,
        Size::new(4_000_004, 3_000_002),
        None,
        (0, 0),
        Size::new(1, 1),
        vec![crate::snapshot_area_gpu::Input {
            read,
            level: 0,
            origin: (4_000_000, 3_000_000),
            size,
        }],
    );
    assert_eq!(
        crate::renderer::read_back(gpu, output.render(), Size::new(1, 1)),
        [200; 4],
        "translating the same 4x2 footprint cannot cancel its shoelace area"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn native_snapshot_area_clip_descends_before_averaging() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));
    let source = store
        .import_transfer_image(&crate::TransferImage {
            size: Size::new(2, 1),
            scale: 1.0,
            encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
            bytes: vec![0, 0, 0, 255, 255, 255, 255, 255].into(),
        })
        .unwrap();
    let (read, size) = store.read_view_and_size(source.id()).unwrap();
    let map = crate::read::ReadMap::new(
        crate::read::Map64::IDENTITY,
        Rectangle::with_size(Size::new(1.0, 1.0)),
        (2.0, 1.0),
    )
    .unwrap();
    let output = crate::snapshot_area_gpu::Pipeline::new(&gpu.device).run(
        &gpu.device,
        &gpu.queue,
        map,
        size,
        Some([0.0, 0.0, 0.5, 1.0]),
        (0, 0),
        Size::new(1, 1),
        vec![crate::snapshot_area_gpu::Input {
            read,
            level: 0,
            origin: (0, 0),
            size,
        }],
    );
    assert_eq!(
        crate::renderer::read_back(gpu, output.render(), Size::new(1, 1)),
        [0, 0, 0, 64],
        "bright colour outside a fractional source clip cannot enter the footprint"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn native_snapshot_area_clips_a_partially_visible_near_eye_pixel() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));
    let source = store
        .import_transfer_image(&crate::TransferImage {
            size: Size::new(16, 16),
            scale: 1.0,
            encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
            bytes: vec![200; 16 * 16 * 4].into(),
        })
        .unwrap();
    let (read, size) = store.read_view_and_size(source.id()).unwrap();
    // w=.5+x+y, clipped only by the authored upper inverse-w cut at 1.5.
    // In the unit destination square this retains x+y<=1, area 1/2.
    let map = crate::read::ReadMap::from_uniform([
        [4.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0],
        [1.0, 1.0, 0.5, 1.0],
        [0.0, 0.0, 0.0, 1.5],
    ]);
    let output = crate::snapshot_area_gpu::Pipeline::new(&gpu.device).run(
        &gpu.device,
        &gpu.queue,
        map,
        size,
        None,
        (0, 0),
        Size::new(1, 1),
        vec![crate::snapshot_area_gpu::Input {
            read,
            level: 0,
            origin: (0, 0),
            size,
        }],
    );
    assert_eq!(
        crate::renderer::read_back(gpu, output.render(), Size::new(1, 1)),
        [100; 4],
        "the projected average is multiplied by the 1/2 visible lattice fraction once"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn native_snapshot_area_eye_crossing_is_exact_transparent_r2() {
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .expect("GPU adapter");
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));
    let source = store
        .import_transfer_image(&crate::TransferImage {
            size: Size::new(16, 16),
            scale: 1.0,
            encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
            bytes: vec![200; 16 * 16 * 4].into(),
        })
        .unwrap();
    let (read, size) = store.read_view_and_size(source.id()).unwrap();
    // A nonsingular inverse map crosses w=0 inside the pixel. Its projected
    // source area is unbounded, so a finite source plus transparent exterior
    // has exact mean zero; it must not fall back to D43.
    let map = crate::read::ReadMap::from_uniform([
        [4.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0],
        [1.0, 0.0, -0.5, 1.0],
        [0.0, 0.0, 0.0, 4.0],
    ]);
    let output = crate::snapshot_area_gpu::Pipeline::new(&gpu.device).run(
        &gpu.device,
        &gpu.queue,
        map,
        size,
        None,
        (0, 0),
        Size::new(1, 1),
        vec![crate::snapshot_area_gpu::Input {
            read,
            level: 0,
            origin: (0, 0),
            size,
        }],
    );
    assert_eq!(
        crate::renderer::read_back(gpu, output.render(), Size::new(1, 1)),
        [0; 4]
    );
}
