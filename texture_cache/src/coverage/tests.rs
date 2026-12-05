//! The core against the independent exact reference (`coverage_reference`).

#[cfg(workspace_reference_tests)]
use num_traits::ToPrimitive;
use num_traits::Zero;

use super::Q;
use super::geometry::{ClipInput, PlaneInput, footprint};
use super::interval::Iv;
use super::partition::Visible;
#[cfg(workspace_reference_tests)]
use super::partition::front_most;
use super::run::{ElementOp, RunElement, Space, evaluate_pixel};

const I: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

#[test]
fn a_face_touching_a_rounded_corner_from_inside_has_exact_unit_area() {
    let mut disk = PlaneInput::plain(I, [0., 0., 11.5, 10.]);
    disk.radii = [[5., 5.]; 4];
    let fp = footprint(&disk, 1.).unwrap().unwrap();
    let visible = [Visible {
        footprint: &fp,
        block: 0,
        painting: None,
    }];
    // (1,2) touches the upper-left quarter of the 3-4-5 circle. The
    // other top corner's *extended* ellipse crosses the pixel's sides
    // at irrational positions, but its corner square is outside the face.
    let part = super::partition::partition(&visible, 1, 2, 64).unwrap();
    assert!(part.exact);
    assert_eq!(part.regions.len(), 1);
    assert_eq!(part.regions[0].order, [0]);
    assert_eq!(part.regions[0].area, Iv::point(Q::from_integer(1.into())));
    let crossing = super::partition::partition(&visible, 0, 2, 64).unwrap();
    assert_eq!(crossing.regions.len(), 2);
    assert!(
        crossing
            .regions
            .iter()
            .all(|region| region.area.lo.is_positive())
    );
}

#[test]
fn one_curved_piece_can_be_an_exact_rational_alpha_tie() {
    // Independent reviewer fixture: project the unit disk with W=x+1.
    // Its upper-right quarter becomes x=(1-y^2)/2. The clipping chord
    // x=(1-y)/2 encloses area integral_0^1 (y-y^2)/2 dy = 1/12.
    let mut matrix = I;
    matrix[3] = 1.;
    let mut input = PlaneInput::plain(matrix, [-1., -1., 2., 2.]);
    input.radii = [[1., 1.]; 4];
    let mut clip = I;
    clip[4] = -0.5;
    clip[12] = 0.5;
    input.clips.push(ClipInput {
        matrix: clip,
        rect: [0., 0., 2., 1.],
    });
    let fp = footprint(&input, 1.).unwrap().unwrap();
    let elements = [RunElement {
        footprint: &fp,
        block: 0,
        op: ElementOp::Over,
    }];
    let zero = Q::from_integer(0.into());
    let sample = [
        zero.clone(),
        zero.clone(),
        zero.clone(),
        Q::new(6.into(), 255.into()),
    ];
    let dst = std::array::from_fn(|_| zero.clone());
    let result = evaluate_pixel(&elements, &[sample], &dst, Space::Encoded, 0, 0).unwrap();
    assert_eq!(
        result.byte,
        [0, 0, 0, 1],
        "1/12 * 6/255 = 1/510; exact threshold rounds up"
    );
    let part = super::partition::partition(
        &[Visible {
            footprint: &fp,
            block: 0,
            painting: None,
        }],
        0,
        0,
        64,
    )
    .unwrap();
    assert_eq!(
        part.arcs,
        1u8.into(),
        "a genuinely curved single piece, not a straight approximation"
    );
    let covered = part
        .regions
        .iter()
        .find(|region| !region.order.is_empty())
        .unwrap();
    assert_eq!(covered.area, Iv::point(Q::new(1.into(), 12.into())));
}

#[test]
fn a_nonzero_core_pixel_beyond_the_old_multi_arc_guard_decides() {
    use crate::coverage::backend::BigInt;
    use num_traits::{One, Zero};
    // Core-level exact rational samples, not a claim that this 4300-bit
    // authored operand is reachable through f32 texture sampling. Independent
    // Integer fixed-point atan brackets prove the side of the threshold. Every
    // integer here is a few kilobits; no astronomical R1 tie is executed.
    let scale = BigInt::one() << 4600usize;
    let atan = |inverse: u32| {
        let mut power = BigInt::from(inverse);
        let squared = BigInt::from(inverse) * inverse;
        let mut sum = BigInt::zero();
        let mut count = 0usize;
        loop {
            let term: BigInt = &scale / (&power * (BigInt::from(count) * 2u8 + 1u8));
            if term.is_zero() {
                break;
            }
            if count % 2 == 0 {
                sum += term;
            } else {
                sum -= term;
            }
            power *= &squared;
            count += 1;
        }
        let error = BigInt::from(count + 1); // every floor plus alternating tail
        (
            Q::new(&sum - &error, scale.clone()),
            Q::new(sum + error, scale.clone()),
        )
    };
    // Sector angle is 2*atan(1/4096); unit-radius area is atan(1/4096).
    let (area_lo, area_hi) = atan(4096);
    let threshold = Q::new(super::table::MIDPOINT[0].into(), 16777216.into());
    let outer = Q::new(1.into(), 4.into());
    let inner = &threshold / &area_lo + Q::new(1.into(), BigInt::one() << 4300usize);
    assert!(inner > Q::zero() && inner < Q::one());
    assert!(&area_lo * &inner > threshold);
    assert!(&area_hi * &inner < threshold + Q::new(1.into(), BigInt::one() << 4200usize));
    let disk = |radius: f32| {
        // The same unit disk via two distinct exact homographies. This
        // exercises three Mobius arc occurrences without irrelevant
        // irrational line/circle endpoints costing thousands of Sturm steps.
        let mut transform = I;
        transform[0] = 1. / radius;
        transform[5] = 1. / radius;
        let mut input = PlaneInput::plain(transform, [-radius, -radius, 2. * radius, 2. * radius]);
        input.radii = [[radius, radius]; 4];
        // Exact integer ray (4096²-1, 2*4096). The clip's v<=0 side
        // retains the wedge between y=0 and that ray inside this pixel.
        let mut clip = I;
        clip[0] = 16_777_215.;
        clip[1] = 8192.;
        clip[4] = -8192.;
        clip[5] = 16_777_215.;
        input.clips.push(ClipInput {
            matrix: clip,
            rect: [0., -1., 1., 1.],
        });
        footprint(&input, 1.).unwrap().unwrap()
    };
    let big = disk(1.);
    let small = disk(0.5);
    let elements = [
        RunElement {
            footprint: &big,
            block: 0,
            op: ElementOp::Over,
        },
        RunElement {
            footprint: &small,
            block: 0,
            op: ElementOp::Over,
        },
    ];
    let red = |colour: Q| [colour, Q::zero(), Q::zero(), Q::one()];
    let visible: Vec<_> = elements
        .iter()
        .map(|e| Visible {
            footprint: e.footprint,
            block: e.block,
            painting: None,
        })
        .collect();
    assert!(
        super::partition::partition(&visible, 0, 0, 64)
            .unwrap()
            .arcs
            >= 2u8.into(),
        "fixture must exercise the old multi-arc guard"
    );
    let result = evaluate_pixel(
        &elements,
        &[red(outer), red(inner)],
        &red(Q::zero()),
        Space::Linear,
        0,
        0,
    )
    .unwrap();
    assert_eq!(result.byte, [1, 0, 0, 255]);
    assert!(
        matches!(result.procedure,super::run::Procedure::Refined(bits) if bits>4096),
        "{result:?}"
    );
}

#[test]
fn grouped_invalid_metadata_and_conflicting_operands_fail_explicitly() {
    use super::run::{
        DecisionError, Group, GroupRole, evaluate_pixel_grouped, prepare_grouped_program,
    };
    let fp = footprint(&PlaneInput::plain(I, [0., 0., 1., 1.]), 1.)
        .unwrap()
        .unwrap();
    let elements: Vec<_> = [0, 1]
        .map(|_| RunElement {
            footprint: &fp,
            block: 0,
            op: ElementOp::Over,
        })
        .into();
    let group = Group {
        identity: 5,
        role: GroupRole::Reader,
        mode: super::run::GroupMode::BackdropPicture,
        opacity: Q::new(1.into(), 2.into()),
    };
    let groups = vec![Some(group.clone()); 2];
    let zero = std::array::from_fn(|_| Q::from_integer(0.into()));
    let red = [
        Q::from_integer(1.into()),
        Q::from_integer(0.into()),
        Q::from_integer(0.into()),
        Q::from_integer(1.into()),
    ];
    let error = DecisionError::InconsistentGlassGroup {
        px: 0,
        py: 0,
        identity: 5,
    };
    assert_eq!(
        prepare_grouped_program(&elements, &[0, 1], &groups, 0, 0).map(|_| ()),
        Err(error)
    );
    let expected = Err(error);
    // An identity is one semantic painting position, independent of piece
    // order. Invalid metadata must fail before a fast tier can decide.
    assert_eq!(
        evaluate_pixel_grouped(
            &elements,
            &[0, 1],
            &groups,
            None,
            &[red.clone(), red.clone()],
            &zero,
            Space::Encoded,
            0,
            0
        ),
        expected
    );
    // Even consistent geometry cannot select an arbitrary operand when
    // two covering split pieces disagree at this device pixel.
    assert_eq!(
        evaluate_pixel_grouped(
            &elements,
            &[0, 0],
            &groups,
            None,
            &[red.clone(), zero.clone()],
            &zero,
            Space::Encoded,
            0,
            0
        ),
        expected
    );
    let mut bad_opacity = groups.clone();
    bad_opacity[0].as_mut().unwrap().opacity = Q::from_integer(2.into());
    assert_eq!(
        evaluate_pixel_grouped(
            &elements,
            &[0, 0],
            &bad_opacity,
            None,
            &[red.clone(), red],
            &zero,
            Space::Encoded,
            0,
            0
        ),
        expected
    );
    let mut bad_mode = groups.clone();
    bad_mode[0].as_mut().unwrap().mode = super::run::GroupMode::FilteredGroup;
    assert_eq!(
        evaluate_pixel_grouped(
            &elements,
            &[0, 0],
            &bad_mode,
            None,
            &[zero.clone(), zero.clone()],
            &zero,
            Space::Encoded,
            0,
            0
        ),
        expected
    );
}

#[test]
fn ordinary_all_none_groups_ignore_masks_and_match_the_prepared_fast_path() {
    use super::run::{
        Space, evaluate_grouped_program, evaluate_grouped_program_fast, evaluate_pixel,
        evaluate_pixel_grouped_masked, prepare_grouped_program,
    };
    let fp = footprint(&PlaneInput::plain(I, [0., 0., 0.5, 1.]), 1.)
        .unwrap()
        .unwrap();
    let elements = [RunElement {
        footprint: &fp,
        block: 0,
        op: ElementOp::Over,
    }];
    let three_quarters = Q::new(3.into(), 4.into());
    let red = [[
        three_quarters.clone(),
        Q::from_integer(0.into()),
        Q::from_integer(0.into()),
        three_quarters,
    ]];
    let dst = std::array::from_fn(|_| Q::from_integer(0.into()));
    let ordinary = evaluate_pixel(&elements, &red, &dst, Space::Encoded, 0, 0).unwrap();
    let grouped = evaluate_pixel_grouped_masked(
        &elements,
        &[0],
        &[None],
        None,
        &red,
        &[Q::new(1.into(), 3.into())],
        &dst,
        Space::Encoded,
        0,
        0,
    )
    .unwrap();
    let program = prepare_grouped_program(&elements, &[0], &[None], 0, 0).unwrap();
    let prepared = evaluate_grouped_program(&program, &red, &dst, Space::Encoded, 0, 0).unwrap();
    let fast_red = red
        .clone()
        .map(|sample| sample.map(|value| super::fast::F::from_q(&value).unwrap()));
    let fast_dst = dst
        .clone()
        .map(|value| super::fast::F::from_q(&value).unwrap());
    assert_eq!(grouped.byte, ordinary.byte);
    assert_eq!(prepared.byte, ordinary.byte);
    assert_eq!(
        evaluate_grouped_program_fast(&program, &fast_red, &fast_dst, Space::Encoded, 0, 0,)
            .unwrap(),
        Some(ordinary.byte),
        "all-None metadata keeps the ordinary certified program",
    );
}

#[test]
fn post_filter_group_uses_reader_as_replace_mask_not_colour() {
    use super::run::{
        Group, GroupMode, GroupRole, evaluate_grouped_program_fast, evaluate_pixel_grouped,
        evaluate_pixel_grouped_masked, prepare_grouped_program,
    };
    let reader = footprint(&PlaneInput::plain(I, [0., 0., 2., 1.]), 1.)
        .unwrap()
        .unwrap();
    let picture = footprint(&PlaneInput::plain(I, [1., 0., 2., 1.]), 1.)
        .unwrap()
        .unwrap();
    let elements = [
        RunElement {
            footprint: &reader,
            block: 0,
            op: ElementOp::Over,
        },
        RunElement {
            footprint: &picture,
            block: 0,
            op: ElementOp::Over,
        },
    ];
    let half = Q::new(1.into(), 2.into());
    let groups = [
        Some(Group {
            identity: 9,
            role: GroupRole::Reader,
            mode: GroupMode::FilteredGroup,
            opacity: half.clone(),
        }),
        Some(Group {
            identity: 9,
            role: GroupRole::Picture,
            mode: GroupMode::FilteredGroup,
            opacity: half,
        }),
    ];
    let byte = |v: i32| Q::new(v.into(), 255.into());
    // Reader is deliberately opaque green: FilteredGroup must ignore its
    // colour. G is the required stored opacity-1/3 red result.
    let samples = [
        [byte(0), byte(255), byte(0), byte(255)],
        [byte(85), byte(0), byte(0), byte(85)],
    ];
    let dst = [byte(0), byte(0), byte(255), byte(255)];
    let program = prepare_grouped_program(&elements, &[0, 0], &groups, 0, 0).unwrap();
    let fast_samples = samples
        .clone()
        .map(|sample| sample.map(|value| super::fast::F::from_q(&value).unwrap()));
    let fast_dst = dst
        .clone()
        .map(|value| super::fast::F::from_q(&value).unwrap());
    // Reader-only transparent Replace; overlap Replace with G; G-only
    // ordinary Over; neither leaves S. Each byte follows the exact encoded
    // fold and ties-up store, with authored opacity applied once.
    for (x, expected) in [
        (0, [0, 0, 128, 128]),
        (1, [43, 0, 128, 170]),
        (2, [43, 0, 213, 255]),
        (3, [0, 0, 255, 255]),
    ] {
        let result = evaluate_pixel_grouped(
            &elements,
            &[0, 0],
            &groups,
            None,
            &samples,
            &dst,
            Space::Encoded,
            x,
            0,
        )
        .unwrap();
        assert_eq!(result.byte, expected, "post-filter region x={x}");
        if let Some(fast) =
            evaluate_grouped_program_fast(&program, &fast_samples, &fast_dst, Space::Encoded, x, 0)
                .unwrap()
        {
            assert_eq!(
                fast, expected,
                "certified prepared post-filter region x={x}"
            );
        }
    }
    let transparent_samples = [samples[0].clone(), std::array::from_fn(|_| Q::zero())];
    let transparent_fast = transparent_samples
        .clone()
        .map(|sample| sample.map(|value| super::fast::F::from_q(&value).unwrap()));
    let transparent_exact = evaluate_pixel_grouped(
        &elements,
        &[0, 0],
        &groups,
        None,
        &transparent_samples,
        &dst,
        Space::Encoded,
        1,
        0,
    )
    .unwrap()
    .byte;
    assert_eq!(transparent_exact, [0, 0, 128, 128]);
    if let Some(fast) =
        evaluate_grouped_program_fast(&program, &transparent_fast, &fast_dst, Space::Encoded, 1, 0)
            .unwrap()
    {
        assert_eq!(
            fast, transparent_exact,
            "transparent G still performs Reader Replace over the actual destination",
        );
    }
    let opaque_groups = [Some(Group {
        identity: 19,
        role: GroupRole::Reader,
        mode: GroupMode::BackdropPicture,
        opacity: Q::from_integer(1.into()),
    })];
    let full = footprint(&PlaneInput::plain(I, [0., 0., 4., 4.]), 1.)
        .unwrap()
        .unwrap();
    let full_elements = [RunElement {
        footprint: &full,
        block: 0,
        op: ElementOp::Over,
    }];
    let opaque_program =
        prepare_grouped_program(&full_elements, &[0], &opaque_groups, 1, 1).unwrap();
    let opaque_samples = [[
        Q::from_integer(1.into()),
        Q::zero(),
        Q::zero(),
        Q::from_integer(1.into()),
    ]];
    let opaque_fast = opaque_samples
        .clone()
        .map(|sample| sample.map(|value| super::fast::F::from_q(&value).unwrap()));
    let opaque_exact = evaluate_pixel_grouped(
        &full_elements,
        &[0],
        &opaque_groups,
        None,
        &opaque_samples,
        &dst,
        Space::Encoded,
        1,
        1,
    )
    .unwrap()
    .byte;
    assert_eq!(
        evaluate_grouped_program_fast(
            &opaque_program,
            &opaque_fast,
            &fast_dst,
            Space::Encoded,
            1,
            1,
        )
        .unwrap(),
        Some(opaque_exact),
        "an interior full-opacity group is certified before exact-Q construction",
    );

    // D93 live-warp: Stage S operands remain unmasked. Picture carries the
    // outer mask m=3/4 and Reader carries inverse-warp membership r=1/4.
    // Independently in encoded steps with o=1/2, G=(85,0,0,85), S=blue:
    // reader only: keep=1-o*r=7/8 -> [0,0,223,223];
    // overlap: source=o*m*G=(31.875,0,0,31.875),
    //   keep=1-o*(r+(m-r)*Ga)=19/24 -> [32,0,202,234];
    // G only: source as above, keep=1-o*m*Ga=7/8 -> [32,0,223,255];
    // neither remains S.
    let quarter = Q::new(1.into(), 4.into());
    let three_quarters = Q::new(3.into(), 4.into());
    let masks = [quarter, three_quarters];
    for (x, expected) in [
        (0, [0, 0, 223, 223]),
        (1, [32, 0, 202, 234]),
        (2, [32, 0, 223, 255]),
        (3, [0, 0, 255, 255]),
    ] {
        let result = evaluate_pixel_grouped_masked(
            &elements,
            &[0, 0],
            &groups,
            None,
            &samples,
            &masks,
            &dst,
            Space::Encoded,
            x,
            0,
        )
        .unwrap();
        assert_eq!(result.byte, expected, "masked post-filter region x={x}");
    }
}

#[test]
fn grouped_edge_keeps_exact_area_fallback_over_the_actual_destination() {
    use super::run::{
        Group, GroupMode, GroupRole, Space, evaluate_grouped_program_fast,
        evaluate_pixel_grouped_masked, prepare_grouped_program,
    };
    let reader = footprint(&PlaneInput::plain(I, [0., 0., 0.5, 1.]), 1.)
        .unwrap()
        .unwrap();
    let elements = [RunElement {
        footprint: &reader,
        block: 0,
        op: ElementOp::Over,
    }];
    let group = Group {
        identity: 7,
        role: GroupRole::Reader,
        mode: GroupMode::BackdropPicture,
        opacity: Q::from_integer(1.into()),
    };
    let red = [[
        Q::from_integer(1.into()),
        Q::from_integer(0.into()),
        Q::from_integer(0.into()),
        Q::from_integer(1.into()),
    ]];
    let blue = [
        Q::from_integer(0.into()),
        Q::from_integer(0.into()),
        Q::from_integer(1.into()),
        Q::from_integer(1.into()),
    ];
    let decided = evaluate_pixel_grouped_masked(
        &elements,
        &[0],
        &[Some(group.clone())],
        None,
        &red,
        &[Q::from_integer(1.into())],
        &blue,
        Space::Encoded,
        0,
        0,
    )
    .unwrap();
    assert_eq!(decided.byte, [128, 0, 128, 255]);
    let program = prepare_grouped_program(&elements, &[0], &[Some(group.clone())], 0, 0).unwrap();
    let fast_red = red
        .clone()
        .map(|sample| sample.map(|value| super::fast::F::from_q(&value).unwrap()));
    let fast_blue = blue
        .clone()
        .map(|value| super::fast::F::from_q(&value).unwrap());
    assert_eq!(
        evaluate_grouped_program_fast(&program, &fast_red, &fast_blue, Space::Encoded, 0, 0,)
            .unwrap(),
        None,
        "an exact half-byte tie remains on the exact area path",
    );

    let horizontal = footprint(&PlaneInput::plain(I, [0., 0., 1., 0.5]), 1.)
        .unwrap()
        .unwrap();
    let crossing = [
        RunElement {
            footprint: &reader,
            block: 0,
            op: ElementOp::Over,
        },
        RunElement {
            footprint: &horizontal,
            block: 0,
            op: ElementOp::Over,
        },
    ];
    let crossing_groups = [
        Some(group.clone()),
        Some(Group {
            identity: group.identity,
            role: GroupRole::Picture,
            mode: group.mode,
            opacity: group.opacity.clone(),
        }),
    ];
    let crossing_program =
        prepare_grouped_program(&crossing, &[0, 0], &crossing_groups, 0, 0).unwrap();
    assert_eq!(
        evaluate_grouped_program_fast(
            &crossing_program,
            &[fast_red[0], fast_red[0]],
            &fast_blue,
            Space::Encoded,
            0,
            0,
        )
        .unwrap(),
        None,
        "two crossing group roles retain the exact partition fallback",
    );

    // Reader and Picture pieces of one logical glass group commonly share
    // the pane edge exactly. They are one coverage variable, not two
    // independent crossings: include or exclude both roles together and
    // compare the certified fold with the ordinary exact partition.
    let quarter = Q::new(1.into(), 4.into());
    let same_local_edge = footprint(&PlaneInput::plain(I, [0., -10., 0.5, 20.]), 1.)
        .unwrap()
        .unwrap();
    let coincident = [
        RunElement {
            footprint: &reader,
            block: 0,
            op: ElementOp::Over,
        },
        RunElement {
            footprint: &same_local_edge,
            block: 0,
            op: ElementOp::Over,
        },
    ];
    let coincident_groups = [
        Some(Group {
            identity: group.identity,
            role: GroupRole::Reader,
            mode: group.mode,
            opacity: quarter.clone(),
        }),
        Some(Group {
            identity: group.identity,
            role: GroupRole::Picture,
            mode: group.mode,
            opacity: quarter,
        }),
    ];
    let coincident_program =
        prepare_grouped_program(&coincident, &[0, 0], &coincident_groups, 0, 0).unwrap();
    let coincident_samples = [red[0].clone(), red[0].clone()];
    let coincident_fast = [fast_red[0], fast_red[0]];
    let expected = evaluate_pixel_grouped_masked(
        &coincident,
        &[0, 0],
        &coincident_groups,
        None,
        &coincident_samples,
        &[Q::from_integer(1.into()), Q::from_integer(1.into())],
        &blue,
        Space::Encoded,
        0,
        0,
    )
    .unwrap()
    .byte;
    assert_eq!(
        evaluate_grouped_program_fast(
            &coincident_program,
            &coincident_fast,
            &fast_blue,
            Space::Encoded,
            0,
            0,
        )
        .unwrap(),
        Some(expected),
        "coincident crossing roles share one certified coverage variable",
    );

    let mut disk = PlaneInput::plain(I, [0., 0., 10., 10.]);
    disk.radii = [[5., 5.]; 4];
    let original = footprint(&disk, 1.).unwrap().unwrap();
    disk.clips.push(ClipInput {
        matrix: I,
        rect: [-1., -1., 5., 12.],
    });
    let tile = footprint(&disk, 1.).unwrap().unwrap();
    let roles = [
        RunElement {
            footprint: &original,
            block: 0,
            op: ElementOp::Over,
        },
        RunElement {
            footprint: &tile,
            block: 0,
            op: ElementOp::Over,
        },
    ];
    let program = prepare_grouped_program(&roles, &[0, 0], &coincident_groups, 0, 2).unwrap();
    let exact = evaluate_pixel_grouped_masked(
        &roles,
        &[0, 0],
        &coincident_groups,
        None,
        &coincident_samples,
        &[Q::from_integer(1.into()), Q::from_integer(1.into())],
        &blue,
        Space::Encoded,
        0,
        2,
    )
    .unwrap();
    assert_eq!(
        evaluate_grouped_program_fast(&program, &coincident_fast, &fast_blue, Space::Encoded, 0, 2)
            .unwrap(),
        Some(exact.byte),
        "a clipped copy and its pane share one curved boundary in this pixel"
    );
}

#[test]
fn group_masks_preserve_canonical_f32_thresholds_and_limits() {
    use super::run::{Group, GroupMode, GroupRole, evaluate_pixel_grouped_masked};
    let fp = footprint(&PlaneInput::plain(I, [0., 0., 1., 1.]), 1.)
        .unwrap()
        .unwrap();
    let element = RunElement {
        footprint: &fp,
        block: 0,
        op: ElementOp::Over,
    };
    let reader = Some(Group {
        identity: 17,
        role: GroupRole::Reader,
        mode: GroupMode::FilteredGroup,
        opacity: Q::from_integer(1.into()),
    });
    let zero = Q::from_integer(0.into());
    let transparent = std::array::from_fn(|_| zero.clone());
    let white = std::array::from_fn(|_| Q::from_integer(1.into()));
    let decide = |mask: f32| {
        evaluate_pixel_grouped_masked(
            std::slice::from_ref(&element),
            &[0],
            std::slice::from_ref(&reader),
            None,
            std::slice::from_ref(&transparent),
            &[super::q32(mask).unwrap()],
            &white,
            Space::Encoded,
            0,
            0,
        )
        .unwrap()
        .byte
    };
    // These adjacent canonical f32 masks straddle the encoded 127.5/255
    // store threshold. A fixed24 mask codec would be an unproved semantic
    // change; exact f32 conversion must retain the distinction.
    assert_eq!(decide(f32::from_bits(0.5_f32.to_bits() - 1)), [128; 4]);
    assert_eq!(decide(f32::from_bits(0.5_f32.to_bits() + 1)), [127; 4]);
    assert_eq!(decide(0.0), [255; 4], "m=0 is identity");
    assert_eq!(decide(1.0), [0; 4], "r=m is transparent Replace");

    let picture = Some(Group {
        identity: 17,
        role: GroupRole::Picture,
        mode: GroupMode::FilteredGroup,
        opacity: Q::from_integer(1.into()),
    });
    let elements = [element.clone(), element];
    let groups = [reader, picture];
    let samples = [transparent.clone(), transparent];
    let decide_pair = |r: Q, m: Q| {
        evaluate_pixel_grouped_masked(
            &elements,
            &[0, 0],
            &groups,
            None,
            &samples,
            &[r, m],
            &white,
            Space::Encoded,
            0,
            0,
        )
        .unwrap()
        .byte
    };
    let three_quarters = Q::new(3.into(), 4.into());
    assert_eq!(
        decide_pair(zero.clone(), three_quarters.clone()),
        [255; 4],
        "r=0 makes a transparent G ordinary Over"
    );
    assert_eq!(
        decide_pair(zero, Q::from_integer(0.into())),
        [255; 4],
        "m=0 is identity even when both roles cover"
    );
    assert_eq!(
        decide_pair(three_quarters.clone(), three_quarters),
        [64; 4],
        "r=m retains only one minus the Reader mask"
    );
}

#[test]
fn backdrop_picture_group_masks_keep_p_f_and_destination_independent() {
    use super::run::{Group, GroupMode, GroupRole, evaluate_pixel_grouped_masked};
    let reader = footprint(&PlaneInput::plain(I, [0., 0., 2., 1.]), 1.)
        .unwrap()
        .unwrap();
    let picture = footprint(&PlaneInput::plain(I, [1., 0., 2., 1.]), 1.)
        .unwrap()
        .unwrap();
    let elements = [
        RunElement {
            footprint: &reader,
            block: 0,
            op: ElementOp::Over,
        },
        RunElement {
            footprint: &picture,
            block: 0,
            op: ElementOp::Over,
        },
    ];
    let half = Q::new(1.into(), 2.into());
    let groups = [
        Some(Group {
            identity: 23,
            role: GroupRole::Reader,
            mode: GroupMode::BackdropPicture,
            opacity: half.clone(),
        }),
        Some(Group {
            identity: 23,
            role: GroupRole::Picture,
            mode: GroupMode::BackdropPicture,
            opacity: half,
        }),
    ];
    let byte = |v: i32| Q::new(v.into(), 255.into());
    let samples = [
        [byte(128), byte(0), byte(0), byte(128)],
        [byte(0), byte(128), byte(0), byte(128)],
    ];
    let masks = [Q::new(1.into(), 4.into()), Q::new(3.into(), 4.into())];
    let dst = [byte(0), byte(0), byte(255), byte(255)];
    // Independently expanding
    // o*(m*P+r*(1-Pa)*F) + (1-o*(r+(m-r)*Pa))*S gives:
    // Reader-only [16,0,223,239], overlap [8,48,191,247], P-only
    // [0,48,207,255], and neither the original destination.
    for (x, expected) in [
        (0, [16, 0, 223, 239]),
        (1, [8, 48, 191, 247]),
        (2, [0, 48, 207, 255]),
        (3, [0, 0, 255, 255]),
    ] {
        assert_eq!(
            evaluate_pixel_grouped_masked(
                &elements,
                &[0, 0],
                &groups,
                None,
                &samples,
                &masks,
                &dst,
                Space::Encoded,
                x,
                0,
            )
            .unwrap()
            .byte,
            expected,
            "masked BackdropPicture region x={x}"
        );
    }
}

#[test]
fn backdrop_dependencies_preserve_indices_depth_and_reader_reach() {
    let pane = footprint(&PlaneInput::plain(I, [0., 0., 1., 1.]), 1.)
        .unwrap()
        .unwrap();
    let marker = super::geometry::reader_marker([4, 0, 6, 1], &pane)
        .unwrap()
        .unwrap();
    let mut behind = PlaneInput::plain(I, [4., 0., 2., 1.]);
    behind.support[2] = 1.;
    behind.support[14] = -4.5;
    let source = footprint(&behind, 1.).unwrap().unwrap();
    let tied = footprint(&PlaneInput::plain(I, [4., 0., 2., 1.]), 1.)
        .unwrap()
        .unwrap();
    let elements: Vec<_> = [&source, &marker, &tied]
        .into_iter()
        .map(|footprint| RunElement {
            footprint,
            block: 0,
            op: ElementOp::Over,
        })
        .collect();
    assert_eq!(
        super::run::behind_elements(&elements, 1, [4, 0, 5, 1]).unwrap(),
        [0]
    );
    assert_eq!(
        super::run::behind_elements(&elements, 1, [5, 0, 6, 1]).unwrap(),
        []
    );
    assert_eq!(marker.support, pane.support);
}

#[test]
fn backdrop_marker_uses_exact_depth_over_its_full_reader_region() {
    use super::run::evaluate_pixel_behind;
    let q = |n: i64| Q::from_integer(n.into());
    let samples = [
        [q(1), q(0), q(0), q(1)],
        [q(1), q(1), q(1), q(1)],
        [q(0), q(1), q(0), q(1)],
    ];
    let dst = [q(0), q(0), q(1), q(1)];
    for px in [0, 4] {
        // The source is behind X on exactly the pixel's left half.
        // Its drawable map stays fixed; support supplies exact depth.
        let mut source = PlaneInput::plain(I, [0.0, 0.0, 6.0, 1.0]);
        source.support[2] = 1.0;
        source.support[14] = -(px as f32) - 0.5;
        let marker = PlaneInput::plain(I, [0.0, 0.0, 6.0, 1.0]);
        let mut front = marker.clone();
        front.support[14] = 1.0;
        let footprints: Vec<_> = [source, marker, front]
            .iter()
            .map(|p| footprint(p, 1.0).unwrap().unwrap())
            .collect();
        let elements: Vec<_> = footprints
            .iter()
            .map(|footprint| RunElement {
                footprint,
                block: 0,
                op: ElementOp::Over,
            })
            .collect();
        let got =
            evaluate_pixel_behind(&elements, 1, &samples, &dst, Space::Encoded, px, 0).unwrap();
        assert_eq!(got.byte, [128, 0, 128, 255], "reader pixel {px}");
    }
}

#[test]
fn backdrop_marker_preserves_painting_ties_replace_and_destination() {
    use super::run::evaluate_pixel_behind;
    let footprint = footprint(&PlaneInput::plain(I, [0.0, 0.0, 1.0, 1.0]), 1.0)
        .unwrap()
        .unwrap();
    let q = |n: i64, d: i64| Q::new(n.into(), d.into());
    let elements = [
        RunElement {
            footprint: &footprint,
            block: 0,
            op: ElementOp::Replace { opacity: q(1, 2) },
        },
        RunElement {
            footprint: &footprint,
            block: 0,
            op: ElementOp::Over,
        },
        RunElement {
            footprint: &footprint,
            block: 0,
            op: ElementOp::Over,
        },
    ];
    let samples = [
        [q(0, 1), q(1, 4), q(0, 1), q(1, 4)],
        [q(1, 1), q(1, 1), q(1, 1), q(1, 1)],
        [q(1, 1), q(0, 1), q(0, 1), q(1, 1)],
    ];
    let dst = [q(0, 1), q(0, 1), q(1, 1), q(1, 1)];
    let got = evaluate_pixel_behind(&elements, 1, &samples, &dst, Space::Encoded, 0, 0).unwrap();
    assert_eq!(got.byte, [0, 32, 128, 159]);
}

#[test]
fn backdrop_marker_missing_from_any_region_is_an_explicit_error() {
    use super::run::{DecisionError, evaluate_pixel_behind};
    let footprint = footprint(&PlaneInput::plain(I, [0.0, 0.0, 0.5, 1.0]), 1.0)
        .unwrap()
        .unwrap();
    let elements = [RunElement {
        footprint: &footprint,
        block: 0,
        op: ElementOp::Over,
    }];
    let zero = std::array::from_fn(|_| Q::from_integer(0.into()));
    let got = evaluate_pixel_behind(
        &elements,
        0,
        std::slice::from_ref(&zero),
        &zero,
        Space::Encoded,
        0,
        0,
    );
    assert_eq!(
        got,
        Err(DecisionError::MissingBackdropMarker {
            px: 0,
            py: 0,
            marker: 0
        })
    );
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u64 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

fn mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0_f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = s;
        }
    }
    out
}

fn translate(x: f32, y: f32, z: f32) -> [f32; 16] {
    let mut m = I;
    m[12] = x;
    m[13] = y;
    m[14] = z;
    m
}

fn rot(axis: usize, deg: f32) -> [f32; 16] {
    let (s, c) = deg.to_radians().sin_cos();
    let mut m = I;
    match axis {
        0 => {
            m[5] = c;
            m[6] = s;
            m[9] = -s;
            m[10] = c;
        }
        1 => {
            m[0] = c;
            m[2] = -s;
            m[8] = s;
            m[10] = c;
        }
        _ => {
            m[0] = c;
            m[1] = s;
            m[4] = -s;
            m[5] = c;
        }
    }
    m
}

fn persp(d: f32) -> [f32; 16] {
    let mut m = I;
    m[11] = -1.0 / d;
    m
}

#[cfg(workspace_reference_tests)]
fn reference_plane(p: &PlaneInput) -> coverage_reference::Plane {
    coverage_reference::Plane {
        matrix: p.matrix,
        support: p.support,
        bounds: p.bounds,
        radii: p.radii,
        clips: p
            .clips
            .iter()
            .map(|c| coverage_reference::Clip {
                matrix: c.matrix,
                rect: c.rect,
            })
            .collect(),
    }
}

/// A random plane around (cx, cy): turned, sometimes in perspective,
/// sometimes rounded, sometimes clipped.
fn random_plane(rng: &mut Rng, cx: f32, cy: f32, round: bool, perspective: bool) -> PlaneInput {
    let w = rng.range(3.0, 12.0);
    let h = rng.range(3.0, 12.0);
    let mut m = translate(cx, cy, 0.0);
    if perspective {
        m = mul(&m, &persp(rng.range(20.0, 80.0)));
        m = mul(&m, &rot(1, rng.range(-40.0, 40.0)));
        m = mul(&m, &rot(0, rng.range(-30.0, 30.0)));
    }
    m = mul(&m, &rot(2, rng.range(0.0, 360.0)));
    m = mul(&m, &translate(-w / 2.0, -h / 2.0, 0.0));
    let mut p = PlaneInput::plain(m, [0.0, 0.0, w, h]);
    if round {
        let r = rng.range(0.5, w.min(h) / 2.0);
        p.radii = [[r, r], [r * 0.5, r], [r, r * 0.75], [r * 0.25, r * 0.5]];
    }
    if rng.unit() < 0.3 {
        p.clips.push(ClipInput {
            matrix: mul(&translate(cx, cy, 0.0), &rot(2, rng.range(0.0, 90.0))),
            rect: [-4.0, -3.0, 7.0, 5.5],
        });
    }
    p
}

#[cfg(workspace_reference_tests)]
fn f(q: &Q) -> f64 {
    q.to_f64().unwrap_or(f64::NAN)
}

/// Straight-edged planes: the core's area is the reference's EXACT area.
#[test]
#[cfg(workspace_reference_tests)]
fn straight_coverage_is_the_reference_exactly() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut edge = 0;
    for case in 0..60 {
        let perspective = case % 2 == 1;
        let p = random_plane(&mut rng, 10.0, 10.0, false, perspective);
        let Some(fp) = footprint(&p, 1.0).unwrap() else {
            continue;
        };
        let rp = reference_plane(&p);
        for py in 2..18 {
            for px in 2..18 {
                let (lo, hi) = coverage_reference::coverage(&rp, 1.0, px, py, 0).unwrap();
                let (lo, hi) = (Q::from_reference(lo), Q::from_reference(hi));
                assert_eq!(lo, hi);
                let visible = [Visible {
                    footprint: &fp,
                    block: 0,
                    painting: None,
                }];
                let part = super::partition::partition(&visible, px, py, 64).unwrap();
                assert!(part.exact, "case {case} ({px}, {py})");
                let mine: Q = part
                    .regions
                    .iter()
                    .filter(|r| r.order == [0])
                    .fold(Q::from_integer(0.into()), |a, r| a + &r.area.lo);
                assert_eq!(mine, lo, "case {case} pixel ({px}, {py})");
                if lo > Q::from_integer(0.into()) && lo < Q::from_integer(1.into()) {
                    edge += 1;
                }
            }
        }
    }
    assert!(edge > 500, "edge pixels exercised: {edge}");
}

/// Rounded planes: the core's certified enclosure meets the reference's,
/// and is narrow.
#[test]
#[cfg(workspace_reference_tests)]
fn rounded_coverage_encloses_the_reference() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut arcs = 0;
    for case in 0..6 {
        let p = random_plane(&mut rng, 10.0, 10.0, true, case % 4 == 3);
        let Some(fp) = footprint(&p, 1.0).unwrap() else {
            continue;
        };
        let rp = reference_plane(&p);
        for py in 3..17 {
            for px in 3..17 {
                let visible = [Visible {
                    footprint: &fp,
                    block: 0,
                    painting: None,
                }];
                let part = super::partition::partition(&visible, px, py, 64).unwrap();
                let mine = part
                    .regions
                    .iter()
                    .filter(|r| r.order == [0])
                    .fold(Iv::zero(), |a, r| a.add(&r.area, 128));
                if part.arcs.is_zero() {
                    continue;
                }
                arcs += 1;
                let (lo, hi) = coverage_reference::coverage(&rp, 1.0, px, py, 10).unwrap();
                let (lo, hi) = (Q::from_reference(lo), Q::from_reference(hi));
                assert!(
                    mine.lo <= hi && lo <= mine.hi,
                    "case {case} ({px}, {py}): core [{}, {}] reference [{}, {}]",
                    f(&mine.lo),
                    f(&mine.hi),
                    f(&lo),
                    f(&hi)
                );
                assert!(f(&mine.width()) < 1e-12, "width {}", f(&mine.width()));
            }
        }
    }
    assert!(arcs > 30, "arc pixels exercised: {arcs}");
}

fn sample(rng: &mut Rng) -> [f64; 4] {
    // dyadic premultiplied samples
    let a = f64::from((rng.next() % 257) as u32) / 256.0;
    let c = |rng: &mut Rng| a * f64::from((rng.next() % 65) as u32) / 64.0;
    [c(rng), c(rng), c(rng), a]
}

/// Runs of 1–3 planes (one 3D block, so depth crossings cut pixels), both
/// spaces: the stored byte is the reference's wherever it decides.
#[test]
#[cfg(workspace_reference_tests)]
fn runs_store_the_reference_bytes() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut compared = 0;
    for case in 0..12 {
        let n = 1 + case % 3;
        let round = case % 4 == 1;
        let planes: Vec<PlaneInput> = (0..n)
            .map(|_| random_plane(&mut rng, 6.0, 6.0, round, true))
            .collect();
        let fps: Vec<_> = planes.iter().map(|p| footprint(p, 1.0).unwrap()).collect();
        if fps.iter().any(Option::is_none) {
            continue;
        }
        let fps: Vec<_> = fps.into_iter().map(Option::unwrap).collect();
        let samples: Vec<[f64; 4]> = (0..n).map(|_| sample(&mut rng)).collect();
        let dst = sample(&mut rng);
        let elements: Vec<RunElement<'_>> = fps
            .iter()
            .map(|fp| RunElement {
                footprint: fp,
                block: 0,
                op: ElementOp::Over,
            })
            .collect();
        let run = coverage_reference::Run {
            scale: 1.0,
            elements: planes
                .iter()
                .zip(&samples)
                .map(|(p, s)| coverage_reference::Element {
                    plane: reference_plane(p),
                    sample: *s,
                    op: coverage_reference::Op::Over,
                })
                .collect(),
            destination: dst,
        };
        let q4 = |s: &[f64; 4]| s.map(|v| Q::from_float(v).unwrap());
        let qs: Vec<[Q; 4]> = samples.iter().map(q4).collect();
        for (space, rspace) in [
            (Space::Encoded, coverage_reference::Space::Encoded),
            (Space::Linear, coverage_reference::Space::Linear),
        ] {
            for py in 3..9 {
                for px in 3..9 {
                    let want = coverage_reference::pixel(&run, rspace, px, py, 12).unwrap();
                    let coverage_reference::Decision::Byte(want) = want else {
                        continue;
                    };
                    let got = evaluate_pixel(&elements, &qs, &q4(&dst), space, px, py).unwrap();
                    assert_eq!(got.byte, want, "case {case} {space:?} ({px}, {py})");
                    compared += 1;
                }
            }
        }
    }
    assert!(compared > 300, "compared {compared}");
}

/// D78: the hit test is the reference's at random points.
#[test]
#[cfg(workspace_reference_tests)]
fn hits_agree_with_the_reference() {
    let mut rng = Rng(0x0dd_ba11_cafe_f00d);
    for case in 0..20 {
        let planes: Vec<PlaneInput> = (0..3)
            .map(|_| random_plane(&mut rng, 6.0, 6.0, case % 2 == 0, true))
            .collect();
        let fps: Vec<_> = planes.iter().map(|p| footprint(p, 1.0).unwrap()).collect();
        if fps.iter().any(Option::is_none) {
            continue;
        }
        let fps: Vec<_> = fps.into_iter().map(Option::unwrap).collect();
        let visible: Vec<Visible<'_>> = fps
            .iter()
            .map(|fp| Visible {
                footprint: fp,
                block: 0,
                painting: None,
            })
            .collect();
        let rplanes: Vec<_> = planes.iter().map(reference_plane).collect();
        for _ in 0..50 {
            let (x, y) = (
                f64::from(rng.range(0.0, 12.0)),
                f64::from(rng.range(0.0, 12.0)),
            );
            assert_eq!(
                front_most(&visible, x, y),
                coverage_reference::front_most(&rplanes, 1.0, x, y).unwrap(),
                "case {case} ({x}, {y})"
            );
        }
    }
}

/// D93: complementary siblings in one run leave no seam; a redundant split
/// changes nothing.
#[test]
fn complementary_siblings_and_redundant_splits() {
    let turn = mul(&translate(5.3, 4.1, 0.0), &rot(2, 23.0));
    let whole = PlaneInput::plain(turn, [0.0, 0.0, 6.0, 4.0]);
    let left = PlaneInput::plain(turn, [0.0, 0.0, 2.5, 4.0]);
    let right = PlaneInput::plain(mul(&turn, &translate(2.5, 0.0, 0.0)), [0.0, 0.0, 3.5, 4.0]);
    let (fw, fl, fr) = (
        footprint(&whole, 1.0).unwrap().unwrap(),
        footprint(&left, 1.0).unwrap().unwrap(),
        footprint(&right, 1.0).unwrap().unwrap(),
    );
    let red: [Q; 4] = [1.0, 0.0, 0.0, 1.0].map(|v| Q::from_float(v).unwrap());
    let dst: [Q; 4] = [0.0, 0.0, 1.0, 1.0].map(|v| Q::from_float(v).unwrap());
    let one = [RunElement {
        footprint: &fw,
        block: 0,
        op: ElementOp::Over,
    }];
    let two = [
        RunElement {
            footprint: &fl,
            block: 0,
            op: ElementOp::Over,
        },
        RunElement {
            footprint: &fr,
            block: 1,
            op: ElementOp::Over,
        },
    ];
    let mut differ = 0;
    for py in 0..14 {
        for px in 0..14 {
            for space in [Space::Encoded, Space::Linear] {
                let a = evaluate_pixel(&one, &[red.clone()], &dst, space, px, py).unwrap();
                let b =
                    evaluate_pixel(&two, &[red.clone(), red.clone()], &dst, space, px, py).unwrap();
                if a.byte != b.byte {
                    differ += 1;
                }
            }
        }
    }
    // The split line x = 2.5 in the turned plane is an f32-rounded
    // translation of the right half (`fl(M·T)`), so the halves may not
    // meet exactly; record, and require (near) agreement.
    assert!(differ <= 4, "{differ} pixels differ");
}

/// The certified `f64` tier (review round FLAT): wherever it answers, its
/// enclosure contains the exact area (straight: the exact rational; arcs:
/// it meets the exact core's 2^-64 enclosure and the reference's), and the
/// sandwich at the finest tolerance is narrow.
#[test]
#[cfg(workspace_reference_tests)]
fn the_fast_tier_encloses_the_exact_area() {
    let mut rng = Rng(0x5bd1_e995_7f4a_7c15);
    let (mut straight, mut arcs, mut refused) = (0, 0, 0);
    for case in 0..40 {
        let round = case % 2 == 0;
        let perspective = case % 3 == 1;
        let p = random_plane(&mut rng, 10.0, 10.0, round, perspective);
        let Some(fp) = footprint(&p, 1.0).unwrap() else {
            continue;
        };
        let rp = reference_plane(&p);
        for py in 2..18 {
            for px in 2..18 {
                let visible = [Visible {
                    footprint: &fp,
                    block: 0,
                    painting: None,
                }];
                let part = super::partition::partition(&visible, px, py, 64).unwrap();
                let exact = part
                    .regions
                    .iter()
                    .filter(|r| r.order == [0])
                    .fold(Iv::zero(), |a, r| a.add(&r.area, 128));
                let Some(fast) = fp.area_enclosure(px, py, 1e-12) else {
                    refused += 1;
                    continue;
                };
                let (lo, hi) = (
                    Q::from_float(fast.lo).unwrap(),
                    Q::from_float(fast.hi).unwrap(),
                );
                if part.exact {
                    assert!(
                        lo <= exact.lo && exact.lo <= hi,
                        "case {case} ({px}, {py}): fast [{}, {}] exact {}",
                        fast.lo,
                        fast.hi,
                        f(&exact.lo)
                    );
                    straight += 1;
                } else {
                    assert!(
                        lo <= exact.hi && exact.lo <= hi,
                        "case {case} ({px}, {py}): fast [{}, {}] exact [{}, {}]",
                        fast.lo,
                        fast.hi,
                        f(&exact.lo),
                        f(&exact.hi)
                    );
                    let (rlo, rhi) = coverage_reference::coverage(&rp, 1.0, px, py, 10).unwrap();
                    let (rlo, rhi) = (Q::from_reference(rlo), Q::from_reference(rhi));
                    assert!(lo <= rhi && rlo <= hi, "case {case} ({px}, {py}) reference");
                    // The sandwich's gap is the caps meeting the pixel (each
                    // ≤ 1e-12 px²): narrow, not a correctness margin.
                    assert!(fast.hi - fast.lo < 1e-7, "width {}", fast.hi - fast.lo);
                    arcs += 1;
                }
            }
        }
    }
    assert!(
        straight > 2000 && arcs > 100,
        "{straight} straight, {arcs} arc pixels"
    );
    // Refusals are near/clip lines crossing an arc pixel (handed to the
    // exact area), never silent.
    assert!(refused < arcs, "{refused} refused");
}

/// The certified `f64` tier stores the exact evaluator's bytes wherever it
/// decides, in both spaces, for flat runs of up to three elements (one
/// block each: painting order), and decides almost every pixel.
#[test]
fn the_fast_tier_stores_the_exact_bytes() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let (mut decided, mut total) = (0, 0);
    for case in 0..30 {
        let n = 1 + case % 3;
        let planes: Vec<PlaneInput> = (0..n)
            .map(|_| random_plane(&mut rng, 8.0, 8.0, case % 2 == 0, case % 5 == 2))
            .collect();
        let fps: Vec<_> = planes.iter().map(|p| footprint(p, 1.0).unwrap()).collect();
        if fps.iter().any(Option::is_none) {
            continue;
        }
        let fps: Vec<_> = fps.into_iter().map(Option::unwrap).collect();
        let elements: Vec<RunElement<'_>> = fps
            .iter()
            .enumerate()
            .map(|(b, fp)| RunElement {
                footprint: fp,
                block: u32::try_from(b).unwrap(),
                op: ElementOp::Over,
            })
            .collect();
        // Samples in byte units /255 (the CPU path's) and dyadic ones.
        let samples: Vec<[f64; 4]> = (0..n)
            .map(|k| {
                if k % 2 == 0 {
                    let a = f64::from((rng.next() % 256) as u32);
                    let c =
                        |rng: &mut Rng| (a * f64::from((rng.next() % 101) as u32) / 100.0).floor();
                    [c(&mut rng), c(&mut rng), c(&mut rng), a]
                } else {
                    sample(&mut rng).map(|v| v * 255.0)
                }
            })
            .collect();
        let dst = sample(&mut rng).map(|v| v * 255.0);
        let q = |v: f64| Q::from_float(v).unwrap() / Q::from_integer(255.into());
        let qs: Vec<[Q; 4]> = samples.iter().map(|s| s.map(q)).collect();
        let qd = dst.map(q);
        let fs: Vec<[super::fast::F; 4]> = samples
            .iter()
            .map(|s| s.map(|v| super::fast::F::ratio(v, 255.0)))
            .collect();
        let fd = dst.map(|v| super::fast::F::ratio(v, 255.0));
        for space in [Space::Encoded, Space::Linear] {
            for py in 1..16 {
                for px in 1..16 {
                    let exact = evaluate_pixel(&elements, &qs, &qd, space, px, py).unwrap();
                    total += 1;
                    if let Some(byte) =
                        super::run::evaluate_pixel_fast(&elements, &fs, &fd, space, px, py)
                    {
                        assert_eq!(byte, exact.byte, "case {case} {space:?} ({px}, {py})");
                        decided += 1;
                    }
                }
            }
        }
    }
    // Undecided: two or more edges in one pixel (the Möbius path) and the
    // rare straddles.
    assert!(decided * 10 > total * 8, "decided {decided} of {total}");
}

/// Review GATE F-R3: two planes whose corner arcs are DIFFERENT quarters of
/// one circle (A's top-left and B's top-right, both centred at (10, 10),
/// radius 10). In pixel (10, 0) A covers everything, so A ∩ B is B's own
/// rounded part there: its area is B's, enclosed by the reference. B's arc
/// was dropped as "coincident" and the intersection's boundary left open.
#[test]
#[cfg(workspace_reference_tests)]
fn different_quarters_of_one_circle_both_bound_their_regions() {
    let mut a = PlaneInput::plain(I, [0.0, 0.0, 40.0, 40.0]);
    a.radii = [[10.0, 10.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]];
    let mut b = PlaneInput::plain(I, [-10.0, 0.0, 30.0, 40.0]);
    b.radii = [[0.0, 0.0], [10.0, 10.0], [0.0, 0.0], [0.0, 0.0]];
    let (fa, fb) = (
        footprint(&a, 1.0).unwrap().unwrap(),
        footprint(&b, 1.0).unwrap().unwrap(),
    );
    // A in front (the partition lists planes front to back, so A's arc is
    // the "lower-index" one and B's is the one the old rule dropped).
    let visible = [
        Visible {
            footprint: &fa,
            block: 1,
            painting: None,
        },
        Visible {
            footprint: &fb,
            block: 0,
            painting: None,
        },
    ];
    for (px, py) in [(10, 0), (11, 0), (10, 1)] {
        let part = super::partition::partition(&visible, px, py, 64).unwrap();
        let both = part
            .regions
            .iter()
            .filter(|r| r.order.len() == 2)
            .fold(Iv::zero(), |acc, r| acc.add(&r.area, 128));
        let (lo, hi) = coverage_reference::coverage(&reference_plane(&b), 1.0, px, py, 12).unwrap();
        let (lo, hi) = (Q::from_reference(lo), Q::from_reference(hi));
        assert!(
            both.lo <= hi && lo <= both.hi,
            "({px}, {py}): A ∩ B [{}, {}], B alone [{}, {}]",
            f(&both.lo),
            f(&both.hi),
            f(&lo),
            f(&hi)
        );
    }
}

/// Review GATE F-R4: a pixel whose value does not depend on its areas (two
/// transparent elements, one rounded, over a destination exactly on a tie,
/// alpha ½: `⌊255·½ + ½⌋ = 128`) is decided exactly and at once; it was
/// refined to the 2^16-bit guard ("a single arc is never a tie" is false
/// when the area's coefficient is zero).
#[test]
fn an_area_independent_pixel_on_a_tie_is_decided_exactly() {
    let mut rounded = PlaneInput::plain(I, [0.0, 0.0, 10.0, 10.0]);
    rounded.radii = [[4.0, 4.0]; 4];
    let a = footprint(&rounded, 1.0).unwrap().unwrap();
    let b = footprint(&PlaneInput::plain(I, [1.5, 0.0, 10.0, 10.0]), 1.0)
        .unwrap()
        .unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let elements = [
            RunElement {
                footprint: &a,
                block: 0,
                op: ElementOp::Over,
            },
            RunElement {
                footprint: &b,
                block: 1,
                op: ElementOp::Over,
            },
        ];
        let zero: [Q; 4] = std::array::from_fn(|_| Q::from_integer(0.into()));
        let half: [Q; 4] = std::array::from_fn(|_| Q::new(1.into(), 2.into()));
        let got = evaluate_pixel(
            &elements,
            &[zero.clone(), zero],
            &half,
            Space::Encoded,
            1,
            1,
        );
        let _ = tx.send(got);
    });
    let got = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("decided without refinement");
    assert_eq!(got.unwrap().byte, [128, 128, 128, 128]);
}

/// Review GATE F-R8: the front-to-back comparison is a total order even
/// when a block mixes depth-bearing elements with one that has no
/// supporting plane (it was cyclic: near < flat < far < near, which
/// `sort_by` may reject with a panic). Such a block keeps painting order.
#[test]
fn the_front_to_back_order_is_a_total_order() {
    let near = footprint(
        &PlaneInput::plain(translate(0.0, 0.0, 2.0), [0.0, 0.0, 4.0, 4.0]),
        1.0,
    )
    .unwrap()
    .unwrap();
    let far = footprint(&PlaneInput::plain(I, [0.0, 0.0, 4.0, 4.0]), 1.0)
        .unwrap()
        .unwrap();
    let flat = super::geometry::footprint_mapped(
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 4.0, 4.0],
        [[0.0; 2]; 4],
        &[],
    )
    .unwrap()
    .unwrap();
    assert!(flat.support.is_none());
    let elements = [
        Visible {
            footprint: &near,
            block: 0,
            painting: None,
        },
        Visible {
            footprint: &flat,
            block: 0,
            painting: None,
        },
        Visible {
            footprint: &far,
            block: 0,
            painting: None,
        },
    ];
    let half = Q::new(1.into(), 2.into());
    let cmp = |i: usize, j: usize| super::partition::front_first(&elements, &half, &half, i, j);
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                if i != j && j != k && i != k {
                    let less = std::cmp::Ordering::Less;
                    assert!(
                        !(cmp(i, j) == less && cmp(j, k) == less && cmp(k, i) == less),
                        "cycle {i} {j} {k}"
                    );
                }
            }
        }
    }
}

/// D85 / D57.2 identity: one whole opaque texel over transparent gives the
/// byte back in both spaces.
#[test]
fn an_opaque_whole_pixel_gives_its_byte_back() {
    let fp = footprint(&PlaneInput::plain(I, [0.0, 0.0, 4.0, 4.0]), 1.0)
        .unwrap()
        .unwrap();
    let e = [RunElement {
        footprint: &fp,
        block: 0,
        op: ElementOp::Over,
    }];
    let zero: [Q; 4] = std::array::from_fn(|_| Q::from_integer(0.into()));
    for space in [Space::Encoded, Space::Linear] {
        for k in [0_u8, 1, 12, 13, 128, 200, 255] {
            let texel = [k, k / 2, 255 - k, 255];
            let s = super::run::decode(space, texel);
            let got = evaluate_pixel(&e, &[s], &zero, space, 1, 1).unwrap();
            assert_eq!(got.byte, texel, "{space:?} {k}");
        }
    }
}

/// Finish pass RUNSON (backend `a_stretched_corner_mask_ramps_across_one_
/// device_pixel` on the CPU ran for minutes): a corner arc that only TOUCHES
/// a pixel — the arc of a 4 × 40 box with radius 1 stretched ten times
/// across ends at (20.5, 21), on pixel (20, 21)'s top side — reaches no
/// area of it. The pixel is the straight edge's exact half (a quantiser
/// tie, 127.5), so no enclosure decides it: it must be decided exactly
/// without integrating an arc that meets the pixel in one point.
#[test]
fn an_arc_touching_a_pixel_at_a_point_misses_it() {
    let mut m = I;
    m[0] = 10.0;
    m[12] = -179.5;
    let mut plane = PlaneInput::plain(m, [20.0, 20.0, 4.0, 40.0]);
    plane.radii = [[1.0, 1.0]; 4];
    let fp = footprint(&plane, 1.0).unwrap().unwrap();
    assert!(fp.arcs[0].misses(20, 21), "the arc only touches (20, 21)");
    assert!(!fp.arcs[0].misses(20, 20), "the arc crosses (20, 20)");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let e = [RunElement {
            footprint: &fp,
            block: 0,
            op: ElementOp::Over,
        }];
        let one: [Q; 4] = [1, 0, 0, 1].map(|v| Q::from_integer(v.into()));
        let zero: [Q; 4] = std::array::from_fn(|_| Q::from_integer(0.into()));
        let _ = tx.send(evaluate_pixel(&e, &[one], &zero, Space::Encoded, 20, 21));
    });
    let got = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("decided at once");
    assert_eq!(got.unwrap().byte, [128, 0, 0, 128]);
}

/// D80, finish pass RUNSON: no scene-size ceiling. Fourteen opaque
/// coplanar boxes whose left edges cross pixel (0, 0) at x = (i + 1)/16
/// (more than the old `MAX_PARTIAL` of 12, which returned `TooManyPartial`)
/// are decided, and exactly: each strip [(i + 1)/16, (i + 2)/16) shows the
/// last box painted over it, box i (painting order ties coplanar boxes).
#[test]
fn many_partial_elements_in_one_pixel_are_decided_exactly() {
    let n = 14;
    let fps: Vec<_> = (0..n)
        .map(|i| {
            let left = (i + 1) as f32 / 16.0;
            footprint(&PlaneInput::plain(I, [left, -1.0, 10.0, 10.0]), 1.0)
                .unwrap()
                .unwrap()
        })
        .collect();
    let elements: Vec<RunElement<'_>> = fps
        .iter()
        .map(|f| RunElement {
            footprint: f,
            block: 0,
            op: ElementOp::Over,
        })
        .collect();
    let q = |a: i64, b: i64| Q::new(a.into(), b.into());
    let samples: Vec<[Q; 4]> = (0..n)
        .map(|i| [q(i * 17, 255), q(0, 1), q(i * 3, 255), q(1, 1)])
        .collect();
    let zero: [Q; 4] = std::array::from_fn(|_| q(0, 1));
    // Strip i: from (i + 1)/16 to (i + 2)/16, the last one to 1.
    let mut want: [Q; 4] = zero.clone();
    for i in 0..n {
        let width = if i + 1 == n {
            Q::from_integer(1.into()) - q(i + 1, 16)
        } else {
            q(1, 16)
        };
        for c in 0..4 {
            want[c] += &width * &samples[i as usize][c];
        }
    }
    let got = evaluate_pixel(&elements, &samples, &zero, Space::Encoded, 0, 0)
        .expect("decided without a ceiling");
    assert_eq!(got.byte, super::run::quantise(Space::Encoded, &want));
}

/// GATE F-R6 (finish pass RUNSON): radii that overshoot their box are fitted
/// by CSS's rule (every radius scaled by the least `side / sum`), in the core
/// and, independently, in the reference; both refused such a plane
/// (`Radii`), and the drawing dropped it. A 10 × 8 box with 6 px radii
/// (scaled by 8/12) agrees with the reference on every arc pixel.
#[test]
#[cfg(workspace_reference_tests)]
fn oversized_radii_are_fitted_as_css_fits_them() {
    let mut p = PlaneInput::plain(translate(2.0, 3.0, 0.0), [0.0, 0.0, 10.0, 8.0]);
    p.radii = [[6.0, 6.0]; 4];
    let fp = footprint(&p, 1.0)
        .expect("fitted, not refused")
        .expect("a footprint");
    let rp = reference_plane(&p);
    let mut arcs = 0;
    for py in 2..12 {
        for px in 1..13 {
            let visible = [Visible {
                footprint: &fp,
                block: 0,
                painting: None,
            }];
            let part = super::partition::partition(&visible, px, py, 64).unwrap();
            let mine = part
                .regions
                .iter()
                .filter(|r| r.order == [0])
                .fold(Iv::zero(), |a, r| a.add(&r.area, 128));
            arcs += usize::from(!part.arcs.is_zero());
            let (lo, hi) = coverage_reference::coverage(&rp, 1.0, px, py, 10).expect("fitted");
            let (lo, hi) = (Q::from_reference(lo), Q::from_reference(hi));
            assert!(
                mine.lo <= hi && lo <= mine.hi,
                "({px}, {py}): core [{}, {}] reference [{}, {}]",
                f(&mine.lo),
                f(&mine.hi),
                f(&lo),
                f(&hi)
            );
        }
    }
    assert!(arcs > 10, "arc pixels exercised: {arcs}");
}

#[test]
fn fractional_reader_in_authored_scope_over_translucent_target() {
    use super::run::{
        Group, GroupMode, GroupRole, decode, evaluate_pixel_grouped_masked_in_destination,
    };
    let footprint = footprint(&PlaneInput::plain(I, [0., 0., 1., 1.]), 1.)
        .unwrap()
        .unwrap();
    let elements = [RunElement {
        footprint: &footprint,
        block: 0,
        op: ElementOp::Over,
    }];
    let groups = [Some(Group {
        identity: 0,
        role: GroupRole::Reader,
        mode: GroupMode::BackdropPicture,
        opacity: Q::from_integer(1.into()),
    })];
    let source = [decode(Space::Encoded, [0, 0, 0, 128])];
    let under = decode(Space::Encoded, [128, 0, 0, 128]);
    let half = Q::new(1.into(), 2.into());
    for (scoped, expected) in [(false, [64, 0, 0, 128]), (true, [96, 0, 0, 160])] {
        // At r=1/2 a black F contributes alpha 64/255 with a
        // transparent scope. The actual underlying red retains 191/255.
        // Unscoped Replace at the same mask keeps exactly one half of O.
        let actual = evaluate_pixel_grouped_masked_in_destination(
            &elements,
            &[0],
            &groups,
            None,
            &source,
            std::slice::from_ref(&half),
            if scoped {
                super::run::GroupDestination::Opening(&under)
            } else {
                super::run::GroupDestination::Actual(&under)
            },
            Space::Encoded,
            0,
            0,
        )
        .unwrap();
        assert_eq!(actual.byte, expected, "scope={scoped}");
    }
}
