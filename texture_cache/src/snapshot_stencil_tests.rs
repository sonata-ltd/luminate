//! Independent public-to-crate regression cases for canonical AREA plans.
use crate::snapshot_mip::LevelChoice;
use crate::snapshot_stencil::{
    Class, Input, MipTemplate, Plan, Work, boundary_plan, classify, mip_plan,
};

fn input(scale: f32, source: [i64; 2], logical: [u32; 2]) -> Input {
    Input {
        h: [scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 1.0],
        pixel: [0, 0],
        source,
        near: 0.0,
        logical,
    }
}
fn terms(plan: &Plan) -> Vec<(u32, i64, i64, u32)> {
    plan.first
        .iter()
        .map(|t| (t.level, t.x, t.y, t.weight.to_bits()))
        .collect()
}

#[test]
#[should_panic(expected = "has no retained centre owner")]
fn intersecting_geometry_still_requires_its_native_owner() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Rectangle, Size};
    let bounds = Rectangle::with_size(Size::new(8., 2.));
    let plane = crate::ContextPlane::new(
        crate::TextureCache::new(),
        bounds,
        bounds,
        Matrix3d::IDENTITY,
    );
    let exact = crate::context::exact_elements(&[plane], Affine::IDENTITY);
    assert_ne!(
        exact[0].footprint.classify(6, 0),
        crate::coverage::geometry::Class::Outside
    );
    let only_left = crate::sampling::WindowRead {
        read: crate::read::ReadMap::new(crate::read::Map64::IDENTITY, bounds, (8., 2.)).unwrap(),
        grid: (8., 2.),
        offset: (0, 0),
        domain: (0, 0),
        owned: [0., 0., 4., 2.],
    };
    let _ = crate::sampling::owner(0, (6, 0), |_| 1, |_| Some(only_left), 1);
}

#[test]
fn boundary_descended_cells_cannot_become_an_interior_translation_template() {
    let edge = input(8.0, [9, 0], [17, 16]);
    let plan = mip_plan(&edge, None, &mut Work::default()).unwrap();
    assert_eq!(
        plan.class,
        Class::Area(LevelChoice {
            level: 1,
            blend: 0.0
        })
    );
    // The rightmost level1 cell [16,18) must descend because logical ends17.
    let mut expected = Vec::new();
    for y in 0..8 {
        expected.push((0, 16, y, (1.0_f32 / 64.0).to_bits()));
    }
    for y in 0..4 {
        for x in 4..8 {
            expected.push((
                1,
                x,
                y,
                (if x == 4 {
                    1.0_f32 / 32.0
                } else {
                    1.0_f32 / 16.0
                })
                .to_bits(),
            ));
        }
    }
    assert_eq!(
        terms(&plan),
        expected,
        "mixed hierarchy and canonical accumulation order"
    );
    assert!(MipTemplate::new(&edge, None, &plan).is_none());
    let mut interior = edge;
    interior.pixel[0] = -1; // same mip phase; source footprint moves9..17 to1..9
    let direct = mip_plan(&interior, None, &mut Work::default()).unwrap();
    assert_eq!(direct.first.len(), 20);
    assert!(direct.first.iter().all(|t| t.level == 1));
    assert_eq!(
        direct.first.last().map(|t| (t.x, t.y, t.weight)),
        Some((4, 3, 1.0 / 32.0))
    );
}

#[test]
fn template_does_not_reuse_a_plan_across_logical_extent_changes() {
    let original = input(8.0, [1, 0], [17, 16]);
    let plan = mip_plan(&original, None, &mut Work::default()).unwrap();
    let template = MipTemplate::new(&original, None, &plan).expect("interior integral template");
    let mut changed = original;
    changed.logical[0] = 18;
    assert!(template.at(&changed, None, &mut Work::default()).is_none());
    changed = original;
    changed.source[0] += 1; // changes the level1 phase
    assert!(template.at(&changed, None, &mut Work::default()).is_none());
    assert!(
        template
            .at(&original, Some([0.0, 0.0, 8.5, 16.0]), &mut Work::default())
            .is_none()
    );
}

#[test]
fn template_eligibility_uses_exact_large_integer_logical_edges() {
    // The old f32 eligibility limit rounded this exact integer UP by one.
    let edge = input(2.0, [16_777_218, 0], [16_777_219, 8]);
    assert_eq!(edge.logical[0] as f32, 16_777_220.0);
    let plan = mip_plan(&edge, None, &mut Work::default()).unwrap();
    assert_eq!(
        terms(&plan),
        vec![
            (0, 16_777_218, 0, 0.25_f32.to_bits()),
            (0, 16_777_218, 1, 0.25_f32.to_bits())
        ]
    );
    assert!(
        MipTemplate::new(&edge, None, &plan).is_none(),
        "a half-outside footprint is not a complete translation template"
    );
    let mut interior = edge;
    interior.pixel[0] = -1;
    let direct = mip_plan(&interior, None, &mut Work::default()).unwrap();
    assert_eq!(direct.first.len(), 4);
    assert_eq!(direct.first.iter().map(|t| t.weight).sum::<f32>(), 1.0);
}

#[test]
fn positive_thin_area_and_far_source_translation_keep_exact_weights() {
    let mut local = input(8.0, [0, 0], [1, 8]);
    local.h[0] = 2.0_f32.powi(-30);
    local.h[2] = 0.5;
    assert_eq!(
        local.h[2] + local.h[0],
        local.h[2],
        "ordinary f32 endpoints collapse"
    );
    let first = mip_plan(&local, None, &mut Work::default()).expect("positive canonical area");
    assert_eq!(
        first.class,
        Class::Area(LevelChoice {
            level: 0,
            blend: 0.0
        })
    );
    assert_eq!(
        terms(&first),
        (0..8)
            .map(|y| (0, 0, y, 0.125_f32.to_bits()))
            .collect::<Vec<_>>()
    );
    let mut far = local;
    far.source[0] = 1_i64 << 30;
    far.logical[0] = (1_u32 << 30) + 1;
    let translated = mip_plan(&far, None, &mut Work::default()).unwrap();
    assert_eq!(
        terms(&translated),
        (0..8)
            .map(|y| (0, 1_i64 << 30, y, 0.125_f32.to_bits()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn source_clip_changes_mass_without_renormalizing_or_reapplying_visibility() {
    let source = input(2.0, [0, 0], [2, 2]);
    let plan = mip_plan(&source, Some([0.25, 0.0, 1.25, 2.0]), &mut Work::default()).unwrap();
    assert_eq!(plan.visible, 1.0);
    assert_eq!(
        terms(&plan),
        vec![
            (0, 0, 0, 0.1875_f32.to_bits()),
            (0, 1, 0, 0.0625_f32.to_bits()),
            (0, 0, 1, 0.1875_f32.to_bits()),
            (0, 1, 1, 0.0625_f32.to_bits())
        ]
    );
    assert_eq!(plan.first.iter().map(|t| t.weight).sum::<f32>(), 0.5);
    let mut projective = input(8.0, [0, 0], [64, 64]);
    projective.h[7] = 1.0;
    projective.near = 1.5;
    let (_, visible) = classify(&projective).unwrap();
    assert_eq!(
        visible, 0.5,
        "near cut retains exactly half the destination square"
    );
    projective.near = 0.5;
    assert_eq!(classify(&projective), Some((Class::NoFront, 0.0)));
    projective.near = 0.0;
    projective.h[8] = -0.5;
    assert_eq!(classify(&projective), Some((Class::Unbounded, 0.0)));
    projective.h[7] = 0.0;
    projective.h[8] = -1.0;
    assert_eq!(classify(&projective), Some((Class::NoFront, 0.0)));
}

#[test]
fn concave_boundary_keeps_signed_mass_when_clip_disconnects_the_shape() {
    // A3x3 U-shaped polygon has area7; clipping y>=1.5 leaves two arms,
    // each of area1.5. Signed bridges between components must cancel.
    let points = [
        [0.0, 0.0],
        [3.0, 0.0],
        [3.0, 3.0],
        [2.0, 3.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, 3.0],
        [0.0, 3.0],
    ];
    let class = Class::Area(LevelChoice {
        level: 0,
        blend: 0.0,
    });
    let plan = boundary_plan(
        &points,
        class,
        0.5,
        [3, 3],
        Some([0.0, 1.5, 3.0, 3.0]),
        &mut Work::default(),
    )
    .unwrap();
    let half = (0.5_f64 / 7.0) as f32;
    let full = (1.0_f64 / 7.0) as f32;
    assert_eq!(
        terms(&plan),
        vec![
            (0, 0, 1, half.to_bits()),
            (0, 2, 1, half.to_bits()),
            (0, 0, 2, full.to_bits()),
            (0, 2, 2, full.to_bits())
        ]
    );
    assert_eq!(
        plan.visible, 0.5,
        "coverage stays separate from normalized source weights"
    );
    let reverse: Vec<_> = points.into_iter().rev().collect();
    let reversed = boundary_plan(
        &reverse,
        class,
        0.5,
        [3, 3],
        Some([0.0, 1.5, 3.0, 3.0]),
        &mut Work::default(),
    )
    .unwrap();
    assert_eq!(
        terms(&plan),
        terms(&reversed),
        "winding reversal changes no cell mass"
    );
}

#[test]
fn exact_axis_simplification_keeps_cell_mass_and_reversed_winding() {
    let corners = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
    let mut dense = Vec::new();
    for i in 0..4 {
        for j in 0..16 {
            let t = j as f32 / 16.0;
            dense.push(std::array::from_fn(|axis| {
                corners[i][axis] * (1.0 - t) + corners[(i + 1) % 4][axis] * t
            }));
        }
    }
    assert_eq!(dense.len(), 64);
    let simple = crate::snapshot_stencil::simplify_boundary(&dense);
    assert_eq!(simple.len(), 4);
    let class = Class::Area(LevelChoice {
        level: 0,
        blend: 0.0,
    });
    let expected = vec![
        (0, 0, 0, 0.25_f32.to_bits()),
        (0, 1, 0, 0.25_f32.to_bits()),
        (0, 0, 1, 0.25_f32.to_bits()),
        (0, 1, 1, 0.25_f32.to_bits()),
    ];
    for points in [dense.clone(), simple, dense.into_iter().rev().collect()] {
        let plan = boundary_plan(&points, class, 1.0, [2, 2], None, &mut Work::default()).unwrap();
        assert_eq!(terms(&plan), expected);
    }
    let backtracking = [[0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    assert!(
        crate::snapshot_stencil::simplify_boundary(&backtracking).contains(&[2.0, 0.0]),
        "collinearity alone must not delete a point beyond its neighbors"
    );
}

#[test]
#[cfg(feature = "wgpu")]
fn canonical_point_class_survives_collapsed_absolute_f32_corners() {
    let source = 1_i64 << 23;
    let point = input(0.5, [source, source], [(source + 2) as u32; 2]);
    assert_eq!(classify(&point), Some((Class::Point, 1.0)));
    let old = crate::read::ReadMap::from_uniform([
        [0.5, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [source as f32, source as f32, 0.0, 0.0],
    ])
    .area_footprint((0, 0))
    .unwrap();
    assert_eq!(old.sum, 0.0);
    assert_eq!(
        crate::snapshot_mip::choose_metrics(old.sum, old.det2),
        crate::snapshot_mip::FootprintLevels::Invalid
    );
    let plan = mip_plan(&point, None, &mut Work::default()).unwrap();
    assert_eq!(plan.class, Class::Point);
    assert!(plan.first.is_empty() && plan.second.is_empty());
}

#[test]
#[cfg(feature = "wgpu")]
#[ignore = "needs a GPU adapter"]
fn native_replay_preserves_low_alpha_partition_order_and_domain_classes() {
    use iced_core::{Font, Pixels, Size, renderer::Headless};
    let renderer = iced_test::futures::futures::executor::block_on(
        <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
    )
    .unwrap();
    let gpu = crate::renderer::gpu_for_tests(&renderer).unwrap();
    let store = crate::record::WgpuCacheStore::new(gpu.clone(), Font::DEFAULT, Pixels(16.0));
    let pipeline = crate::snapshot_replay_gpu::Pipeline::new(&gpu.device);
    let area = boundary_plan(
        &[[0., 0.], [2., 0.], [2., 1.], [0., 1.]],
        Class::Area(LevelChoice {
            level: 0,
            blend: 0.,
        }),
        1.,
        [2, 1],
        None,
        &mut Work::default(),
    )
    .unwrap();
    assert_eq!(
        terms(&area),
        vec![(0, 0, 0, 0.5_f32.to_bits()), (0, 1, 0, 0.5_f32.to_bits())]
    );
    let mut plans = vec![area];
    for (class, visible) in [
        (Class::Point, 1.),
        (Class::NoFront, 0.),
        (Class::Unbounded, 0.),
    ] {
        plans.push(Plan {
            class,
            visible,
            first: vec![],
            second: vec![],
        });
    }
    // Native operands intentionally include RGB greater than alpha: these
    // are storage bytes, not a license to decode or sanitize the sample.
    for split in [false, true] {
        let parts = if split {
            vec![(1, vec![38, 0, 0, 5]), (0, vec![12, 0, 0, 1])]
        } else {
            vec![(0, vec![12, 0, 0, 1, 38, 0, 0, 5])]
        };
        let mut owners = Vec::new();
        let mut inputs = Vec::new();
        for (x, bytes) in parts {
            let size = Size::new((bytes.len() / 4) as u32, 1);
            let owner = store
                .import_transfer_image(&crate::TransferImage {
                    size,
                    scale: 1.,
                    encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
                    bytes: bytes.into(),
                })
                .unwrap();
            let (read, actual) = store.read_view_and_size(owner.id()).unwrap();
            assert_eq!(actual, size);
            inputs.push(crate::snapshot_area_gpu::Input {
                read,
                level: 0,
                origin: (x, 0),
                size,
            });
            owners.push(owner);
        }
        let size = Size::new(4, 1);
        let output = pipeline.run(&gpu.device, &gpu.queue, size, &plans, &inputs);
        assert_eq!(
            crate::renderer::read_back(gpu, output.render(), size),
            [25, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "split={split}"
        );
        let class = output.read().area_class().expect("explicit class raster");
        let raw = crate::renderer::read_back(gpu, &class, size);
        let values: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        assert_eq!(
            values,
            [
                1., 1., 0., 0., 0., 1., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0.
            ]
        );
    }
}
