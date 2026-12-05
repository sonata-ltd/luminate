//! D71 phase 3 on the CPU: the visibility partition against independent
//! references written here from the definitions (exact rectangle areas, and
//! a dense supersampling with its own per-sample depth from the matrices).
//!
//! Interim: D71-CORE's `coverage_reference` crate (exact rationals) is the
//! independent reference the design asks for; these move to it when it
//! lands (assumptions.md, "Build round D71-3D").

#![allow(
    clippy::many_single_char_names,
    clippy::cast_possible_wrap,
    clippy::items_after_statements
)]

use super::*;
#[cfg(feature = "tiny-skia")]
use crate::resample::Texels;
use iced_animate::transform::Matrix3d;
use iced_core::Degrees;

fn front_most(
    planes: &[ContextPlane],
    scale: f32,
    point: Point,
    hits: impl Fn(usize, Point) -> bool,
) -> Option<(usize, Point)> {
    let elements = exact_elements(planes, Affine::with_scale(scale, scale));
    super::front_most(&elements, planes, scale, point, hits)
}

#[test]
fn retained_hit_geometry_tracks_the_last_placement() {
    let bounds = Rectangle::with_size(Size::new(4., 4.));
    let mut planes = [
        plane(bounds, Matrix3d::IDENTITY),
        plane(bounds, Matrix3d::with_translation(0., 0., 1.)),
    ];
    let mut ids = planes.each_ref().map(|p| p.cache.id());
    let at = Point::new(2., 2.);
    let mut context = LastContext::default();
    context.update(1., &planes, &ids);
    assert!(context.elements.get().is_none());
    assert_eq!(context.hit(at), Some((ids[1], at)));
    let prepared = context.elements.get().unwrap().as_ptr();

    // A new owner and narrower input box share the same painted geometry.
    ids[1] = TextureCache::new().id();
    planes[1].hit = Some(Rectangle::with_size(Size::new(1., 1.)));
    context.update(1., &planes, &ids);
    assert_eq!(context.elements.get().unwrap().as_ptr(), prepared);
    assert_eq!(context.hit(at), Some((ids[0], at)));
    assert_eq!(context.hit(Point::ORIGIN), Some((ids[1], Point::ORIGIN)));

    planes[1].hit = None;
    planes[1].clip = crate::clip::ClipPolygon::rect(Rectangle::with_size(Size::new(1., 1.)));
    context.update(1., &planes, &ids);
    assert!(context.elements.get().is_none());
    assert_eq!(context.hit(at), Some((ids[0], at)));

    context.update(2., &planes, &ids);
    assert!(context.elements.get().is_none());
    assert_eq!(context.hit(Point::ORIGIN), Some((ids[1], Point::ORIGIN)));

    planes.swap(0, 1);
    ids.swap(0, 1);
    context.update(2., &planes, &ids);
    assert_eq!(context.hit(Point::ORIGIN), Some((ids[0], Point::ORIGIN)));
    planes[1].block = 1;
    context.update(2., &planes, &ids);
    assert_eq!(context.hit(Point::ORIGIN), Some((ids[1], Point::ORIGIN)));
}

#[test]
fn hit_bounds_include_closed_edges_and_points_beyond_the_raster_lattice() {
    let bounds = Rectangle::with_size(Size::new(256., 256.));
    for x in [-1_073_741_824., 0., 1_073_741_824.] {
        let p = plane(bounds, Matrix3d::with_translation(x, 0., 0.));
        let id = p.cache.id();
        let mut context = LastContext::default();
        context.update(1., &[p], &[id]);
        for local in [
            Point::ORIGIN,
            Point::new(128., 128.),
            Point::new(256., 256.),
        ] {
            assert_eq!(
                context.hit(Point::new(x + local.x, local.y)),
                Some((id, local))
            );
        }
        assert_eq!(context.hit(Point::new(x + 512., 256.)), None);
    }
}

/// A solid premultiplied texture, `side` texels square.
#[cfg(feature = "tiny-skia")]
fn solid(colour: [u8; 4], side: u32) -> Vec<u8> {
    colour.repeat((side * side) as usize)
}

fn plane(content: Rectangle, transform: Matrix3d) -> ContextPlane {
    ContextPlane::new(TextureCache::new(), content, content, transform)
}

#[test]
fn gpu_plan_requires_cuts_only_when_rectangle_edges_cross_pixels() {
    let bounds = Rectangle::new(Point::new(2.0, 1.0), Size::new(4.0, 3.0));
    let rectangle = plane(bounds, Matrix3d::IDENTITY);
    let build = |map| {
        let elements = exact_elements(std::slice::from_ref(&rectangle), map);
        gpu_plan::build(&certified::Context::new(elements), [0, 0], [8, 6])
    };

    let aligned = build(Affine::IDENTITY);
    assert_eq!(aligned.cut, 0);
    for y in 0..6 {
        for x in 0..8 {
            let gpu_plan::PlanPixel::Whole(members) = aligned.at(x, y) else {
                panic!("integer edges cannot cut pixel ({x}, {y})");
            };
            let inside = (2..6).contains(&x) && (1..4).contains(&y);
            assert_eq!(members.len(), usize::from(inside), "pixel ({x}, {y})");
        }
    }

    let shifted = build(Affine::with_translation(iced_core::Vector::new(0.25, 0.0)));
    assert!(shifted.cut > 0);
}

#[test]
fn nested_flat_context_depth_is_local_and_matches_hit_testing() {
    let bounds = Rectangle::with_size(Size::new(8., 8.));
    let mut a = plane(bounds, Matrix3d::IDENTITY);
    a.nested_order = vec![(17, Matrix3d::with_translation(0., 0., 5.))];
    let mut b = plane(bounds, Matrix3d::IDENTITY);
    b.nested_order = vec![(17, Matrix3d::with_translation(0., 0., -5.))];
    let c = plane(bounds, Matrix3d::IDENTITY);
    // A beats B despite paint order; external C sees the whole nested
    // context at depth zero, so C wins only when it is painted afterwards.
    for (planes, colours, winner) in [
        (
            vec![c.clone(), a.clone(), b.clone()],
            vec![[0, 0, 255, 255], [255, 0, 0, 255], [0, 255, 0, 255]],
            1,
        ),
        (
            vec![a.clone(), b.clone(), c],
            vec![[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]],
            2,
        ),
    ] {
        assert_eq!(
            front_most(&planes, 1., Point::new(0.5, 0.5), |_, _| true)
                .unwrap()
                .0,
            winner
        );
        #[cfg(feature = "tiny-skia")]
        assert_eq!(
            draw(&planes, &colours, bounds),
            vec![Some(colours[winner]); 64]
        );
        #[cfg(not(feature = "tiny-skia"))]
        let _ = colours;
        let gpu = prepare_gpu(
            &crate::context::gpu_plan::Cache::default(),
            &planes,
            &[true; 3],
            Affine::IDENTITY,
            bounds,
        )
        .unwrap()
        .plan;
        let gpu_plan::PlanPixel::Whole(order) = gpu.at(4 - gpu.origin[0], 4 - gpu.origin[1]) else {
            panic!("unit pixel is wholly covered");
        };
        assert_eq!(gpu.elements[order[0] as usize].0, winner, "GPU plan order");
        let elements = exact_elements(&planes, Affine::IDENTITY);
        let visible: Vec<_> = elements
            .iter()
            .map(|e| crate::coverage::partition::Visible {
                footprint: &e.footprint,
                block: e.block,
                painting: None,
            })
            .collect();
        let q = crate::coverage::q32(0.5).unwrap();
        let front = |i, j| crate::coverage::partition::front_first(&visible, &q, &q, i, j);
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    if front(i, j).is_lt() && front(j, k).is_lt() {
                        assert!(front(i, k).is_lt(), "order must be transitive");
                    }
                }
            }
        }
    }
}

#[test]
fn nested_context_degenerate_and_edge_on_planes_have_no_visible_measure() {
    let bounds = Rectangle::with_size(Size::new(8., 8.));
    for transform in [
        Matrix3d::with_scale(0., 1., 1.),
        Matrix3d::new([
            0., 0., 1., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 1.,
        ]),
        Matrix3d::with_translation(0., 0., 3.) * Matrix3d::with_scale(1., 0., 1.),
    ] {
        let mut p = plane(bounds, transform);
        p.nested_order = vec![(1, transform)];
        assert!(exact_elements(&[p.clone()], Affine::IDENTITY).is_empty());
        assert!(front_most(&[p], 1., Point::new(0.5, 0.5), |_, _| true).is_none());
    }
}

#[test]
fn nested_context_crossing_depths_are_partitioned_before_flattening() {
    let bounds = Rectangle::with_size(Size::new(8., 2.));
    let mut a = plane(bounds, Matrix3d::IDENTITY);
    let mut b = a.clone();
    let mut near_a = Matrix3d::IDENTITY.to_array();
    near_a[2] = 1.;
    near_a[14] = -4.;
    let mut near_b = Matrix3d::IDENTITY.to_array();
    near_b[2] = -1.;
    near_b[14] = 4.;
    a.nested_order = vec![(7, Matrix3d::new(near_a))];
    b.nested_order = vec![(7, Matrix3d::new(near_b))];
    let c = plane(Rectangle::with_size(Size::new(2., 2.)), Matrix3d::IDENTITY);
    let planes = [a, b, c];
    #[cfg(feature = "tiny-skia")]
    let colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
    #[cfg(feature = "tiny-skia")]
    let image = draw(&planes, &colors, bounds);
    for x in 0..8 {
        let winner = match x {
            0..2 => 2,
            2..4 => 1,
            _ => 0,
        };
        for y in 0..2 {
            #[cfg(feature = "tiny-skia")]
            assert_eq!(image[y * 8 + x], Some(colors[winner]));
            assert_eq!(
                front_most(
                    &planes,
                    1.,
                    Point::new(x as f32 + 0.5, y as f32 + 0.5),
                    |_, _| true
                )
                .unwrap()
                .0,
                winner
            );
        }
    }
}

#[test]
fn diagonal_near_cut_keeps_an_interior_pixel_visible() {
    let transform = Matrix3d::new([
        1e-4, 1e-4, 0., -1., -1e-4, 1e-4, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ]);
    let p = plane(
        Rectangle::new(Point::new(-2., -2.), Size::new(6., 6.)),
        transform,
    );
    let at = Point::new(2.5, 4.5);
    assert!(front_most(std::slice::from_ref(&p), 1., at, |_, _| true).is_some());
    #[cfg(feature = "tiny-skia")]
    {
        let bounds = Rectangle::with_size(Size::new(10., 10.));
        let image = draw(&[p], &[[255, 0, 0, 255]], bounds);
        assert_eq!(image[42], Some([255, 0, 0, 255]));
    }
}

#[test]
fn pixel_over_uses_replace_sample_mapping_and_actual_destination() {
    use crate::coverage::{Q, run::Space};
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(1., 1.));
    let mut glass = plane(bounds, Matrix3d::IDENTITY);
    glass.op = crate::runs::RunOp::Replace { opacity: 0.5 };
    let planes = [glass];
    let prepared = prepare(&planes, Affine::IDENTITY, 1., bounds).unwrap();
    let q = |n: i64, d: i64| Q::new(n.into(), d.into());
    let actual = pixel_over(
        &prepared,
        &planes,
        0,
        0,
        &|index| {
            assert_eq!(index, 0);
            [q(0, 1), q(1, 4), q(0, 1), q(1, 4)]
        },
        &[q(0, 1), q(0, 1), q(1, 1), q(1, 1)],
        Space::Encoded,
    )
    .unwrap();
    assert_eq!(actual, [0, 32, 128, 159]);
}

/// Rasterises `planes` (each with its solid colour) over `clip` at scale 1:
/// premultiplied bytes per device pixel of `clip`, `None` outside the
/// context's pixels.
#[cfg(feature = "tiny-skia")]
fn draw(planes: &[ContextPlane], colours: &[[u8; 4]], clip: Rectangle) -> Vec<Option<[u8; 4]>> {
    let side = 8;
    let bytes: Vec<Vec<u8>> = colours.iter().map(|c| solid(*c, side)).collect();
    let textures: Vec<Option<Texels<'_>>> = bytes
        .iter()
        .map(|b| {
            Some(Texels {
                bytes: b,
                size: Size::new(side, side),
            })
        })
        .collect();
    let mut out = vec![None; (clip.width * clip.height) as usize];
    let Some(prepared) = prepare(planes, Affine::IDENTITY, 1.0, clip) else {
        return out;
    };
    let rgba = rasterise(
        &crate::context::gpu_plan::Cache::default(),
        &prepared,
        planes,
        &textures,
    );
    let device = prepared.device;
    for y in 0..device.height as usize {
        for x in 0..device.width as usize {
            let (cx, cy) = (
                device.x as i32 + x as i32 - clip.x as i32,
                device.y as i32 + y as i32 - clip.y as i32,
            );
            if cx < 0 || cy < 0 || cx >= clip.width as i32 || cy >= clip.height as i32 {
                continue;
            }
            let at = (y * device.width as usize + x) * 4;
            let [r, g, b, a] = [rgba[at], rgba[at + 1], rgba[at + 2], rgba[at + 3]];
            // Straight back to premultiplied, as tiny-skia does, in the
            // textures' channel order (`write_straight` swaps red and blue).
            let premultiply = |c: u8| ((u32::from(c) * u32::from(a) + 127) / 255) as u8;
            out[cy as usize * clip.width as usize + cx as usize] =
                Some([premultiply(b), premultiply(g), premultiply(r), a]);
        }
    }
    out
}

/// Area of the axis-aligned rectangle `r` inside pixel `(px, py)`, exact for
/// edges on dyadic positions.
#[cfg(feature = "tiny-skia")]
fn overlap(r: Rectangle, px: i32, py: i32) -> f64 {
    let (x0, x1) = (
        f64::from(r.x).max(f64::from(px)),
        f64::from(r.x + r.width).min(f64::from(px + 1)),
    );
    let (y0, y1) = (
        f64::from(r.y).max(f64::from(py)),
        f64::from(r.y + r.height).min(f64::from(py + 1)),
    );
    (x1 - x0).max(0.0) * (y1 - y0).max(0.0)
}

#[cfg(feature = "tiny-skia")]
fn quantise(value: [f64; 4]) -> [u8; 4] {
    let byte = |v: f64| (v * 255.0 + 0.5).floor().clamp(0.0, 255.0) as u8;
    let a = byte(value[3]);
    [
        byte(value[0]).min(a),
        byte(value[1]).min(a),
        byte(value[2]).min(a),
        a,
    ]
}

/// A flat stack of axis-aligned translucent rectangles on quarter pixels:
/// each pixel is 16 cells of constant cover, so the reference is exact:
/// the back-to-front fold per cell, averaged, rounded once.
#[test]
#[cfg(feature = "tiny-skia")]
fn a_translucent_stack_is_valued_by_area_and_rounded_once() {
    let rects = [
        Rectangle::new(Point::new(0.25, 0.5), Size::new(5.5, 3.25)),
        Rectangle::new(Point::new(1.75, 1.25), Size::new(4.0, 4.5)),
        Rectangle::new(Point::new(0.5, 2.75), Size::new(3.25, 2.5)),
    ];
    let colours = [[200, 40, 10, 210], [0, 90, 120, 150], [60, 60, 60, 99]];
    let planes: Vec<ContextPlane> = rects
        .iter()
        .map(|r| plane(*r, Matrix3d::IDENTITY))
        .collect();
    let clip = Rectangle::new(Point::ORIGIN, Size::new(8.0, 8.0));
    let drawn = draw(&planes, &colours, clip);
    use crate::coverage::Q;
    use num_traits::{One, ToPrimitive, Zero};
    let q = |n: i64, d: i64| Q::new(n.into(), d.into());
    for py in 0..8 {
        for px in 0..8 {
            // Exact rationals: ties (a value at k + ½ levels) are decided
            // exactly, up.
            let mut sum: [Q; 4] = std::array::from_fn(|_| Q::zero());
            for cy in 0..4 {
                for cx in 0..4 {
                    let (x, y) = (
                        f64::from(px) + (f64::from(cx) + 0.5) / 4.0,
                        f64::from(py) + (f64::from(cy) + 0.5) / 4.0,
                    );
                    let mut value: [Q; 4] = std::array::from_fn(|_| Q::zero());
                    for (r, c) in rects.iter().zip(&colours) {
                        let inside = x > f64::from(r.x)
                            && x < f64::from(r.x + r.width)
                            && y > f64::from(r.y)
                            && y < f64::from(r.y + r.height);
                        if inside {
                            let s = c.map(|v| q(i64::from(v), 255));
                            let keep = Q::one() - &s[3];
                            value = std::array::from_fn(|k| &s[k] + &value[k] * &keep);
                        }
                    }
                    for k in 0..4 {
                        sum[k] += &value[k] / q(16, 1);
                    }
                }
            }
            let byte = |v: &Q| {
                (v * q(255, 1) + q(1, 2))
                    .floor()
                    .to_integer()
                    .to_u8()
                    .unwrap_or(255)
            };
            let alpha = byte(&sum[3]);
            let want = [
                byte(&sum[0]).min(alpha),
                byte(&sum[1]).min(alpha),
                byte(&sum[2]).min(alpha),
                alpha,
            ];
            let got = drawn[(py * 8 + px) as usize].unwrap_or([0; 4]);
            // Straight round trip loses nothing at these values but may move
            // a colour by its premultiplication: compare premultiplied.
            for k in 0..4 {
                assert!(
                    (i32::from(got[k]) - i32::from(want[k])).abs() <= i32::from(k < 3),
                    "pixel ({px}, {py}): got {got:?}, want {want:?}"
                );
            }
            assert_eq!(got[3], want[3], "alpha at ({px}, {py})");
        }
    }
}

/// A lone opaque edge at a fractional position: alpha is the area.
#[test]
#[cfg(feature = "tiny-skia")]
fn a_lone_edge_covers_its_area() {
    let r = Rectangle::new(Point::new(1.3, 0.6), Size::new(2.45, 1.9));
    let drawn = draw(
        &[plane(r, Matrix3d::IDENTITY)],
        &[[255, 255, 255, 255]],
        Rectangle::new(Point::ORIGIN, Size::new(5.0, 4.0)),
    );
    for py in 0..4 {
        for px in 0..5 {
            let area = overlap(r, px, py);
            let want = (area * 255.0 + 0.5).floor() as u8;
            let got = drawn[(py * 5 + px) as usize].map_or(0, |p| p[3]);
            assert!(
                (i32::from(got) - i32::from(want)).abs() <= 1,
                "({px}, {py}): {got} vs {want} (area {area})"
            );
        }
    }
}

fn tilted(angle: f32) -> Matrix3d {
    Matrix3d::with_translation(32.0, 32.0, 0.0)
        * Matrix3d::with_perspective(Some(120.0))
        * Matrix3d::with_rotation_y(Degrees(angle))
        * Matrix3d::with_translation(-20.0, -20.0, 0.0)
}

/// Splitting a plane into two pieces sharing an edge changes no byte
/// (split invariance, D71): the pieces' areas add up to the whole's.
#[test]
#[cfg(feature = "tiny-skia")]
fn a_split_plane_draws_as_the_whole() {
    let whole = Rectangle::new(Point::ORIGIN, Size::new(40.0, 40.0));
    let transform = tilted(35.0);
    let colour = [30, 160, 90, 200];
    let unsplit = draw(
        &[plane(whole, transform)],
        &[colour],
        Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0)),
    );
    let left = Rectangle::new(Point::ORIGIN, Size::new(17.25, 40.0));
    let right = Rectangle::new(Point::new(17.25, 0.0), Size::new(22.75, 40.0));
    let mut pieces = vec![plane(left, transform), plane(right, transform)];
    for piece in &mut pieces {
        piece.shape = Some(whole);
    }
    let split = draw(
        &pieces,
        &[colour, colour],
        Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0)),
    );
    let differing = unsplit
        .iter()
        .zip(&split)
        .filter(|(a, b)| a.unwrap_or([0; 4]) != b.unwrap_or([0; 4]))
        .count();
    assert_eq!(differing, 0, "pixels differing between split and unsplit");
}

/// Planes of one supporting plane (D110) tie: painting order decides
/// everywhere they overlap, whatever their own matrices' rounding.
#[test]
#[cfg(feature = "tiny-skia")]
fn coplanar_planes_tie_by_painting_order() {
    let base = tilted(25.0);
    let a = plane(Rectangle::new(Point::ORIGIN, Size::new(30.0, 30.0)), base);
    let mut b = plane(
        Rectangle::new(Point::ORIGIN, Size::new(30.0, 30.0)),
        base * Matrix3d::with_translation(9.5, 7.25, 0.0),
    );
    // Built under the same plane-defining ancestor: ordered by its plane.
    b.support = Some(base);
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let clip = Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0));
    let ab = draw(&[a.clone(), b.clone()], &[red, blue], clip);
    let ba = draw(&[b, a], &[blue, red], clip);
    let mut overlap_pixels = 0;
    let pure = |p: &[u8; 4]| *p == red || *p == blue;
    for (x, y) in ab.iter().zip(&ba) {
        if let (Some(x), Some(y)) = (x, y)
            && pure(x)
            && pure(y)
            && x != y
        {
            overlap_pixels += 1;
            assert_eq!(*x, blue, "the later plane (blue) is on top");
            assert_eq!(*y, red, "the later plane (red) is on top");
        }
    }
    assert!(overlap_pixels > 50, "the planes overlap ({overlap_pixels})");
}

/// Exactly coplanar different transforms tie too: a power-of-two scale
/// keeps every point of `z = 0` exactly in place.
#[test]
fn exactly_coplanar_different_transforms_tie() {
    use crate::coverage::coplanar;
    let base = tilted(40.0);
    let p = coplanar::supporting_plane(&base.to_array()).expect("plane");
    let q = coplanar::supporting_plane(&(base * Matrix3d::with_scale(0.5, 0.5, 1.0)).to_array())
        .expect("plane");
    assert!(coplanar::same_plane(&p, &q));
    let elements = exact_elements(
        &[
            plane(Rectangle::new(Point::ORIGIN, Size::new(30.0, 30.0)), base),
            plane(
                Rectangle::new(Point::ORIGIN, Size::new(60.0, 60.0)),
                base * Matrix3d::with_scale(0.5, 0.5, 1.0),
            ),
        ],
        Affine::IDENTITY,
    );
    assert_eq!(elements.len(), 2);
    assert_eq!(elements[0].class, elements[1].class);
}

/// D110's provenance along a context walk: in-plane steps (2D placements,
/// a perspective, which maps `z = 0` onto itself) keep the ancestor's
/// plane; a rotation out of plane starts a new one.
#[test]
fn provenance_follows_in_plane_steps_only() {
    let start = tilted(20.0);
    assert_eq!(
        visibility::support_through(
            start,
            &[
                Matrix3d::with_translation(3.0, 4.0, 0.0),
                Matrix3d::with_perspective(Some(500.0)),
                Matrix3d::with_scale(2.0, 0.5, 1.0),
            ],
        ),
        Some(start)
    );
    assert_eq!(
        visibility::support_through(start, &[Matrix3d::with_rotation_x(Degrees(5.0))]),
        None
    );
    assert_eq!(
        visibility::support_through(start, &[Matrix3d::with_translation(0.0, 0.0, 1.0)]),
        None
    );
}

/// `rotateY(360deg)` in `f32` is not the identity: such a card is compared
/// exactly as geometry, tying with a flat sibling only if its rounded matrix
/// still maps `z = 0` onto the same plane.
#[test]
fn a_full_turn_is_compared_as_geometry() {
    use crate::coverage::coplanar;
    let turned = Matrix3d::with_rotation_y(Degrees(360.0)).to_array();
    let p = coplanar::supporting_plane(&turned).expect("plane");
    let q = coplanar::supporting_plane(&Matrix3d::IDENTITY.to_array()).expect("plane");
    let in_place = turned[2] == 0.0 && turned[6] == 0.0 && turned[14] == 0.0;
    assert_eq!(coplanar::same_plane(&p, &q), in_place);
}

/// The 3D side of D110's dilemma: a hair out of plane is ordered by depth,
/// not tied.
#[test]
fn near_coplanar_planes_are_ordered_exactly() {
    let base = tilted(40.0);
    let elements = exact_elements(
        &[
            plane(Rectangle::new(Point::ORIGIN, Size::new(30.0, 30.0)), base),
            plane(
                Rectangle::new(Point::ORIGIN, Size::new(30.0, 30.0)),
                base * Matrix3d::with_translation(0.0, 0.0, 0.01),
            ),
        ],
        Affine::IDENTITY,
    );
    assert_eq!(elements.len(), 2);
    assert_ne!(elements[0].class, elements[1].class);
}

/// Reference for intersecting planes: `n × n` samples per pixel, each
/// shading every plane whose box holds the sample's preimage, ordered by
/// that plane's own `z/w` at the sample (computed from its matrix, not from
/// `Π`), composited back to front.
#[cfg(feature = "tiny-skia")]
fn supersampled(
    planes: &[ContextPlane],
    colours: &[[u8; 4]],
    px: i32,
    py: i32,
    n: u32,
) -> [f64; 4] {
    let mut sum = [0.0; 4];
    for sy in 0..n {
        for sx in 0..n {
            let (x, y) = (
                f64::from(px) + (f64::from(sx) + 0.5) / f64::from(n),
                f64::from(py) + (f64::from(sy) + 0.5) / f64::from(n),
            );
            let mut hits: Vec<(f64, usize)> = Vec::new();
            for (i, p) in planes.iter().enumerate() {
                let m = p.transform.to_array().map(f64::from);
                // Solve m·(u, v, 0, 1) ~ (x, y, ·, 1) for (u, v).
                let (a, b, c) = (m[0] - x * m[3], m[4] - x * m[7], m[12] - x * m[15]);
                let (d, e, f) = (m[1] - y * m[3], m[5] - y * m[7], m[13] - y * m[15]);
                let det = a * e - b * d;
                if det == 0.0 {
                    continue;
                }
                let u = (-c * e + b * f) / det;
                let v = (-a * f + c * d) / det;
                let w = m[3] * u + m[7] * v + m[15];
                let r = p.content;
                if w <= 0.0
                    || u < f64::from(r.x)
                    || v < f64::from(r.y)
                    || u > f64::from(r.x + r.width)
                    || v > f64::from(r.y + r.height)
                {
                    continue;
                }
                let z = (m[2] * u + m[6] * v + m[14]) / w;
                hits.push((z, i));
            }
            hits.sort_by(|a, b| a.partial_cmp(b).expect("finite").then(a.1.cmp(&b.1)));
            let mut value = [0.0; 4];
            for (_, i) in hits {
                let s = colours[i].map(|v| f64::from(v) / 255.0);
                for k in 0..4 {
                    value[k] = s[k] + value[k] * (1.0 - s[3]);
                }
            }
            for k in 0..4 {
                sum[k] += value[k] / f64::from(n * n);
            }
        }
    }
    sum
}

#[cfg(feature = "tiny-skia")]
fn crossing() -> (Vec<ContextPlane>, Vec<[u8; 4]>) {
    let size = Size::new(40.0, 40.0);
    let a = plane(Rectangle::new(Point::ORIGIN, size), tilted(35.0));
    let b = plane(Rectangle::new(Point::ORIGIN, size), tilted(-35.0));
    (vec![a, b], vec![[180, 20, 20, 200], [10, 30, 160, 170]])
}

/// Two translucent planes cutting through each other: each pixel within
/// one level of a 64×64 supersampled reference (the reference's own
/// sampling error is below that for these edges), and the intersection line
/// splits pixels exactly (no MSAA quarter steps).
#[test]
#[cfg(feature = "tiny-skia")]
fn intersecting_translucent_planes_match_the_reference() {
    let (planes, colours) = crossing();
    let clip = Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0));
    let drawn = draw(&planes, &colours, clip);
    let mut worst = 0;
    for py in 0..64 {
        for px in 0..64 {
            let want = quantise(supersampled(&planes, &colours, px, py, 64));
            let got = drawn[(py * 64 + px) as usize].unwrap_or([0; 4]);
            for k in 0..4 {
                worst = worst.max((i32::from(got[k]) - i32::from(want[k])).abs());
            }
        }
    }
    assert!(worst <= 2, "worst difference {worst} levels");
}

/// D78: at the centre of every pixel fully covered and opaque, the plane
/// hit is the plane drawn there.
#[test]
#[cfg(feature = "tiny-skia")]
fn drawing_and_hit_testing_agree() {
    let (planes, _) = crossing();
    let colours = [[255, 0, 0, 255], [0, 0, 255, 255]];
    let clip = Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0));
    let drawn = draw(&planes, &colours, clip);
    let mut checked = 0;
    for py in 0..64 {
        for px in 0..64 {
            let Some(got) = drawn[(py * 64 + px) as usize] else {
                continue;
            };
            let shown = colours.iter().position(|c| *c == got);
            let Some(shown) = shown else {
                continue;
            };
            let hit = front_most(
                &planes,
                1.0,
                Point::new(px as f32 + 0.5, py as f32 + 0.5),
                |_, _| true,
            )
            .map(|(index, _)| index);
            assert_eq!(hit, Some(shown), "pixel ({px}, {py})");
            checked += 1;
        }
    }
    assert!(checked > 500, "{checked} pixels checked");
}

/// D93's flat == 3D: the same planes in one run, 3D order equal to
/// painting order (one supporting plane), give the same bytes whether the
/// context's matrices are identities or a perspective that keeps `z = 0` in
/// place.
#[test]
#[cfg(feature = "tiny-skia")]
fn flat_and_3d_draw_alike_under_d93s_conditions() {
    let rects = [
        Rectangle::new(Point::new(1.5, 2.25), Size::new(20.0, 13.5)),
        Rectangle::new(Point::new(8.75, 6.0), Size::new(17.0, 19.0)),
    ];
    let colours = [[120, 30, 30, 180], [20, 20, 140, 160]];
    let flat: Vec<ContextPlane> = rects
        .iter()
        .map(|r| plane(*r, Matrix3d::IDENTITY))
        .collect();
    let perspective = Matrix3d::with_perspective(Some(300.0));
    let three_d: Vec<ContextPlane> = rects.iter().map(|r| plane(*r, perspective)).collect();
    let clip = Rectangle::new(Point::ORIGIN, Size::new(32.0, 32.0));
    assert_eq!(draw(&flat, &colours, clip), draw(&three_d, &colours, clip));
}

/// A cyclic triple (each plane in front of the next somewhere): drawn
/// without a BSP, still within a level of the reference.
#[test]
#[cfg(feature = "tiny-skia")]
fn a_cyclic_triple_matches_the_reference() {
    let size = Size::new(40.0, 12.0);
    let around = |angle: f32, turn: f32| {
        Matrix3d::with_translation(32.0, 32.0, 0.0)
            * Matrix3d::with_perspective(Some(200.0))
            * Matrix3d::with_rotation_z(Degrees(turn))
            * Matrix3d::with_rotation_x(Degrees(angle))
            * Matrix3d::with_translation(-20.0, -6.0, 0.0)
    };
    let planes = vec![
        plane(Rectangle::new(Point::ORIGIN, size), around(25.0, 0.0)),
        plane(Rectangle::new(Point::ORIGIN, size), around(25.0, 120.0)),
        plane(Rectangle::new(Point::ORIGIN, size), around(25.0, 240.0)),
    ];
    let colours = vec![[200, 0, 0, 230], [0, 200, 0, 230], [0, 0, 200, 230]];
    let clip = Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0));
    let drawn = draw(&planes, &colours, clip);
    let mut worst = 0;
    for py in 0..64 {
        for px in 0..64 {
            let want = quantise(supersampled(&planes, &colours, px, py, 48));
            let got = drawn[(py * 64 + px) as usize].unwrap_or([0; 4]);
            for k in 0..4 {
                worst = worst.max((i32::from(got[k]) - i32::from(want[k])).abs());
            }
        }
    }
    assert!(worst <= 3, "worst difference {worst} levels");
}

/// D80: how many elements a scene has is never an error; a pixel's value
/// depends on its elements alone (here: 40 stacked translucent planes).
#[test]
#[cfg(feature = "tiny-skia")]
fn many_planes_draw_without_a_cap() {
    let rects: Vec<Rectangle> = (0..40)
        .map(|i| Rectangle::new(Point::new(0.5 + i as f32 * 0.25, 0.5), Size::new(6.0, 6.0)))
        .collect();
    let colours: Vec<[u8; 4]> = (0..40).map(|i| [i as u8 * 6, 10, 10, 40]).collect();
    let planes: Vec<ContextPlane> = rects
        .iter()
        .map(|r| plane(*r, Matrix3d::IDENTITY))
        .collect();
    let drawn = draw(
        &planes,
        &colours,
        Rectangle::new(Point::ORIGIN, Size::new(18.0, 8.0)),
    );
    assert!(drawn.iter().flatten().any(|p| p[3] > 200));
}

/// A7 (review round): the CPU's value is polynomial in the elements
/// crossing a pixel. (The subset expansion it replaced had no cap but was
/// exponential: this test took 9.9 s with it, release, and doubles per
/// plane added.) An opaque black backing, then an opaque white
/// plane and 23 black ones at alpha 230, all coplanar (painting order), with
/// their left edges at `10 + k/25` inside one pixel column. The reference
/// integrates the vertical strips exactly; the compared values are at least
/// 0.01 levels from a threshold.
#[test]
#[cfg(feature = "tiny-skia")]
fn twenty_four_partial_planes_in_one_pixel_are_valued() {
    let lefts: Vec<f32> = (0..24).map(|k| 10.0 + (k + 1) as f32 / 25.0).collect();
    let mut planes = vec![plane(
        Rectangle::new(Point::new(0.0, 0.0), Size::new(30.0, 4.0)),
        Matrix3d::IDENTITY,
    )];
    let mut colours = vec![[0, 0, 0, 255]];
    for (k, left) in lefts.iter().enumerate() {
        planes.push(plane(
            Rectangle::new(Point::new(*left, 0.0), Size::new(12.0, 4.0)),
            Matrix3d::IDENTITY,
        ));
        colours.push(if k == 0 {
            [255, 255, 255, 255]
        } else {
            [0, 0, 0, 230]
        });
    }
    let drawn = draw(
        &planes,
        &colours,
        Rectangle::new(Point::ORIGIN, Size::new(30.0, 4.0)),
    );
    // The white plane's share at `x`, in steps.
    let at = |x: f64| -> f64 {
        let mut value = 0.0;
        for (k, left) in lefts.iter().enumerate() {
            let left = f64::from(*left);
            if x >= left && x < left + 12.0 {
                let (c, a) = if k == 0 { (255.0, 255.0) } else { (0.0, 230.0) };
                value = c + value * (1.0 - a / 255.0);
            }
        }
        value
    };
    for py in 0..4 {
        let mut breaks = vec![10.0, 11.0];
        breaks.extend(
            lefts
                .iter()
                .map(|l| f64::from(*l))
                .filter(|l| *l > 10.0 && *l < 11.0),
        );
        breaks.sort_by(f64::total_cmp);
        let steps: f64 = breaks
            .windows(2)
            .map(|w| (w[1] - w[0]) * at(f64::midpoint(w[0], w[1])))
            .sum();
        assert!(
            ((steps - steps.floor()) - 0.5).abs() > 0.01,
            "margin at {steps}"
        );
        let want = (steps + 0.5).floor() as u8;
        let got = drawn[py * 30 + 10].expect("drawn");
        assert_eq!(
            got,
            [want, want, want, 255],
            "pixel (10, {py}): {steps} steps"
        );
    }
}

/// Review round (GATE C-R9): under Snap, a centre past the far edge of a
/// layer wider than 16 384 texels reads the last texel: the clamped
/// coordinate stays below the extent (`20000 − 2^-10` is `20000` in `f32`).
#[test]
fn snap_past_a_wide_layers_far_edge_reads_its_last_texel() {
    let wide = Rectangle::new(Point::ORIGIN, Size::new(20_000.0, 4.0));
    let mut plane = ContextPlane::new(TextureCache::new(), wide, wide, Matrix3d::IDENTITY);
    plane.filter = crate::FilterQuality::Snap;
    let read =
        crate::sampling::WindowRead::new(&plane, Affine::IDENTITY, Size::new(20_000, 4)).unwrap();
    let (x, _) = read.point((25_000, 2), true).expect("in front of the eye");
    assert!(x < read.grid.0, "x {x} reaches the extent {}", read.grid.0);
    assert_eq!(x.floor(), 19_999.0);
}

/// GATE C-R13, on the chords the GPU plan stands for an arc with (finish
/// pass GPUK, `gpu_plan.rs`): at any device radius every cap (the chord's
/// ends and their tangents' meeting point, which holds the arc between
/// them) is within the sagitta asked for, with as many chords as that takes
/// (a cap of 512 chords per quarter once broke this past a radius of about
/// 207 device pixels).
#[test]
fn chords_keep_the_sagitta_at_a_large_radius() {
    let r = 1000.0;
    let mut p = plane(
        Rectangle::new(Point::ORIGIN, Size::new(4000.0, 4000.0)),
        Matrix3d::IDENTITY,
    );
    p.corners = border::Radius {
        top_left: r,
        top_right: 0.0,
        bottom_right: 0.0,
        bottom_left: 0.0,
    };
    let elements = exact_elements(&[p], Affine::IDENTITY);
    let element = &elements[0];
    let arc = element.footprint.shape.corners[0]
        .arc
        .as_ref()
        .expect("a rounded corner");
    let sagitta = 0.5;
    let chords = element.chords(arc, sagitta);
    assert!(chords.len() > 32, "{} chords", chords.len());
    for chord in chords {
        // At identity the plane is the device: the cap's height over its chord.
        let [p, t, q] = chord.cap;
        let base = (q.0 - p.0).hypot(q.1 - p.1);
        let height = ((q.0 - p.0) * (t.1 - p.1) - (t.0 - p.0) * (q.1 - p.1)).abs() / base;
        assert!(height <= sagitta, "cap height {height}");
    }
}

/// Finish pass (A1, A2, D79, D82): every byte the CPU stores is the exact
/// evaluator's (`coverage::run::evaluate_pixel`, exact conics and exact
/// depth cells) for two intersecting, translucent, rounded planes under
/// perspective: rounded corners, intersection lines and their crossings.
/// The build round's chords (sagitta 1/4096 px) and uncertified `f64`
/// rounded some pixels the other way.
#[test]
#[cfg(feature = "tiny-skia")]
fn the_cpu_context_stores_the_exact_evaluators_bytes() {
    let mut a = plane(
        Rectangle::new(Point::ORIGIN, Size::new(40.0, 40.0)),
        tilted(35.0),
    );
    a.corners = border::Radius::from(11.0);
    a.opacity = 0.75;
    let mut b = plane(
        Rectangle::new(Point::new(3.0, 5.0), Size::new(36.0, 30.0)),
        tilted(-28.0),
    );
    b.corners = border::Radius::from(7.5);
    b.opacity = 0.6;
    let planes = vec![a, b];
    let colours = [[180, 30, 60, 200], [20, 120, 90, 160]];
    let side = 8;
    let bytes: Vec<Vec<u8>> = colours.iter().map(|c| solid(*c, side)).collect();
    let textures: Vec<Option<Texels<'_>>> = bytes
        .iter()
        .map(|b| {
            Some(Texels {
                bytes: b,
                size: Size::new(side, side),
            })
        })
        .collect();
    let clip = Rectangle::new(Point::ORIGIN, Size::new(64.0, 64.0));
    let prepared = prepare(&planes, Affine::IDENTITY, 1.0, clip).expect("drawn");
    let rgba = rasterise(
        &crate::context::gpu_plan::Cache::default(),
        &prepared,
        &planes,
        &textures,
    );
    let exact = certified::Context::new(exact_elements(&planes, Affine::IDENTITY));
    assert_eq!(exact.elements.len(), 2);
    let device = prepared.device;
    let (mut differ, mut edges, mut both) = (Vec::new(), 0, 0);
    for row in 0..device.height as i32 {
        for column in 0..device.width as i32 {
            let (px, py) = (device.x as i32 + column, device.y as i32 + row);
            let classes: Vec<_> = exact
                .elements
                .iter()
                .map(|e| e.footprint.classify(px, py))
                .collect();
            use crate::coverage::geometry::Class;
            if classes.iter().all(|c| *c == Class::Outside) {
                continue;
            }
            edges += usize::from(classes.contains(&Class::Edge));
            both += usize::from(classes.iter().all(|c| *c != Class::Outside));
            let sample = |i: usize| {
                sample_at(
                    &prepared,
                    &planes,
                    &textures,
                    exact.elements[i].plane,
                    px,
                    py,
                )
            };
            let want = exactly(&exact, px, py, &sample).expect("decided exactly");
            let mut straight = [0_u8; 4];
            crate::resample::write_straight(&mut straight, want.map(f32::from), 1.0);
            let at = (row as usize * device.width as usize + column as usize) * 4;
            if rgba[at..at + 4] != straight {
                differ.push((
                    (px, py),
                    straight,
                    [rgba[at], rgba[at + 1], rgba[at + 2], rgba[at + 3]],
                ));
            }
        }
    }
    assert!(edges > 100 && both > 300, "edges {edges}, overlap {both}");
    assert!(
        differ.is_empty(),
        "{} pixels differ (pixel, exact, drawn): {:?}",
        differ.len(),
        &differ[..differ.len().min(8)]
    );
}

/// Finish pass: the CPU cost of a 512² context of four rounded, translucent,
/// turned planes (two intersecting), printed. A measurement, not a check.
#[test]
#[ignore = "a measurement; run on its own in release"]
#[cfg(feature = "tiny-skia")]
fn time_the_cpu_context() {
    let card = |x: f32, angle: f32, z: f32| {
        let mut p = plane(
            Rectangle::new(Point::new(x, 40.0), Size::new(220.0, 400.0)),
            Matrix3d::with_translation(256.0, 256.0, 0.0)
                * Matrix3d::with_perspective(Some(800.0))
                * Matrix3d::with_rotation_y(Degrees(angle))
                * Matrix3d::with_translation(-256.0, -256.0, z),
        );
        p.corners = border::Radius::from(24.0);
        p.opacity = 0.8;
        p
    };
    let planes = vec![
        card(20.0, 25.0, 0.0),
        card(150.0, -30.0, 10.0),
        card(270.0, 0.0, -20.0),
        card(300.0, 15.0, 5.0),
    ];
    let colours = [
        [200, 40, 10, 210],
        [0, 90, 120, 150],
        [60, 60, 60, 99],
        [10, 10, 200, 255],
    ];
    let side = 64;
    let bytes: Vec<Vec<u8>> = colours.iter().map(|c| solid(*c, side)).collect();
    let textures: Vec<Option<Texels<'_>>> = bytes
        .iter()
        .map(|b| {
            Some(Texels {
                bytes: b,
                size: Size::new(side, side),
            })
        })
        .collect();
    let clip = Rectangle::new(Point::ORIGIN, Size::new(512.0, 512.0));
    let prepared = prepare(&planes, Affine::IDENTITY, 1.0, clip).expect("drawn");
    let start = std::time::Instant::now();
    let rgba = rasterise(
        &crate::context::gpu_plan::Cache::default(),
        &prepared,
        &planes,
        &textures,
    );
    let certified = start.elapsed();
    // (Finish pass RUNSON: the build round's chord/f64 path this was timed
    // against is gone from the CPU; certified 231 ms vs 116 ms, CONTEXT.)
    let device = prepared.device;
    println!(
        "CPU context {}x{}: certified {certified:?} ({} bytes)",
        device.width,
        device.height,
        rgba.len()
    );
}

/// Finish pass (A4, D93): a 3D context is ONE block of its run: against
/// the run's other blocks it goes by painting order, whatever the depth. A
/// context plane brought towards the eye (block 0) under a flat composite
/// drawn after it (block 1): the later block is in front everywhere, on
/// the CPU evaluator, in the GPU's plan order, and for hit testing.
#[test]
fn a_later_block_is_in_front_whatever_the_depth() {
    let near = Matrix3d::with_translation(16.0, 16.0, 0.0)
        * Matrix3d::with_perspective(Some(200.0))
        * Matrix3d::with_translation(-16.0, -16.0, 60.0);
    let mut context = plane(
        Rectangle::new(Point::new(4.0, 4.0), Size::new(24.0, 24.0)),
        near,
    );
    context.block = 0;
    let mut flat = plane(
        Rectangle::new(Point::new(8.0, 8.0), Size::new(16.0, 16.0)),
        Matrix3d::IDENTITY,
    );
    flat.support = Some(crate::runs::FLAT_SUPPORT);
    flat.block = 1;
    let planes = vec![context, flat];
    let clip = Rectangle::new(Point::ORIGIN, Size::new(32.0, 32.0));
    #[cfg(feature = "tiny-skia")]
    {
        let drawn = draw(&planes, &[[255, 0, 0, 255], [0, 0, 255, 255]], clip);
        // Inside the flat plane: its colour (blue, in the textures' order).
        for (x, y) in [(10, 10), (16, 16), (22, 20)] {
            assert_eq!(drawn[y * 32 + x], Some([0, 0, 255, 255]), "({x}, {y})");
        }
    }
    // The GPU's plan (finish pass GPUK) puts the later block in front.
    let plan = prepare_gpu(
        &crate::context::gpu_plan::Cache::default(),
        &planes,
        &[true, true],
        Affine::IDENTITY,
        clip,
    )
    .expect("a plan")
    .plan;
    let gpu_plan::PlanPixel::Whole(members) = plan.at(16 - plan.origin[0], 16 - plan.origin[1])
    else {
        panic!("(16, 16) is covered wholly");
    };
    assert_eq!(
        members.first().map(|&e| plan.elements[e as usize].0),
        Some(1),
        "the flat block is in front"
    );
    // And the hit is the plane drawn.
    let hit = front_most(&planes, 1.0, Point::new(16.0, 16.0), |_, _| true);
    assert_eq!(hit.map(|(index, _)| index), Some(1));
}

#[test]
#[cfg(feature = "tiny-skia")]
fn split_snapshot_samples_the_area_prepared_for_each_piece() {
    use crate::SnapshotRenderer as _;
    use iced_core::{Font, Pixels};

    let mut renderer = crate::renderer::TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.));
    let size = Size::new(4, 1);
    let bytes = [2, 6, 20, 100].map(|v| [v, v, v, 255]).concat();
    let cache = renderer
        .import_transfer_image(&crate::TransferImage {
            size,
            scale: 1.,
            encoding: crate::TransferEncoding::EncodedSrgbPremultipliedRgba8,
            bytes: bytes.clone().into(),
        })
        .unwrap();
    let snapshot =
        crate::snapshot_mip::Sampling::filtered(size, vec![(cache.clone(), (0, 0), size)]).unwrap();
    let bounds = Rectangle::with_size(Size::new(4., 1.));
    let transform = Matrix3d::with_scale(0.5, 1., 1.);
    let family = crate::sampling::fresh_family();
    let planes = [0, 1].map(|x| {
        let content = Rectangle {
            x: (2 * x) as f32,
            width: 2.,
            ..bounds
        };
        let mut plane = ContextPlane::new(cache.clone(), bounds, content, transform);
        plane.sample_family = family;
        plane.filter = crate::FilterQuality::Snap;
        plane.snapshot = Some(snapshot.clone());
        let read = crate::sampling::WindowRead::new(&plane, Affine::IDENTITY, size).unwrap();
        plane.snapshot_prepared = Some(std::sync::Arc::new(
            snapshot
                .pixels
                .prepare_cpu_read(&mut renderer, &snapshot, read.read, (x, 0), Size::new(1, 1))
                .unwrap(),
        ));
        plane
    });
    let textures = [Some(Texels {
        bytes: &bytes,
        size,
    }); 2];
    let prepared = prepare(&planes, Affine::IDENTITY, 1., bounds).unwrap();
    // Both pieces can supply either point sample from the same physical
    // texture. Each prepared area holds only its own pair of source texels.
    for (index, expected) in [(0, 4.), (1, 60.)] {
        assert_eq!(
            sample_at(&prepared, &planes, &textures, index, index as i32, 0),
            [expected, expected, expected, 255.]
        );
    }
}

/// D83/D96: a pixel has one source sample even when storage pieces split
/// its coverage. Each kernel sees the same original grid and phase.
#[test]
#[cfg(feature = "tiny-skia")]
fn sample_family_matches_whole_picture_through_each_kernel_and_map() {
    let whole = Rectangle::with_size(Size::new(8., 4.));
    let bytes: Vec<u8> = (0..4)
        .flat_map(|y| (0..8).flat_map(move |x| [x * 29, y * 51, (x + y) * 19, 255]))
        .collect();
    let window_bytes = |start: usize| -> Vec<u8> {
        (0..4)
            .flat_map(|y| {
                bytes[(y * 8 + start) * 4..(y * 8 + start + 6) * 4]
                    .iter()
                    .copied()
            })
            .collect()
    };
    let left_bytes = window_bytes(0);
    let right_bytes = window_bytes(2);
    for filter in [
        crate::FilterQuality::Bilinear,
        crate::FilterQuality::CatmullRom,
        crate::FilterQuality::Snap,
    ] {
        for map in [
            Matrix3d::with_translation(0.375, 0.625, 0.),
            Matrix3d::with_perspective(Some(30.)) * Matrix3d::with_rotation_y(Degrees(35.)),
        ] {
            let mut original = plane(whole, map);
            original.filter = filter;
            original.window = Some((whole, 1.));
            let mut left = original.clone();
            let mut right = original.clone();
            left.bounds.width = 6.;
            left.content.width = 4.;
            left.sample_owned = Some([0., 0., 4., 4.]);
            right.bounds = Rectangle::new(Point::new(2., 0.), Size::new(6., 4.));
            right.content = Rectangle::new(Point::new(4., 0.), Size::new(4., 4.));
            right.sample_owned = Some([4., 0., 8., 4.]);
            left.sample_family = 71;
            right.sample_family = 71;
            let scale = Affine::with_scale(1.25, 1.25);
            let viewport = Rectangle::new(Point::new(-5., -5.), Size::new(25., 20.));
            let reference = prepare(&[original.clone()], scale, 1.25, viewport).unwrap();
            let reference_texture = [Some(Texels {
                bytes: &bytes,
                size: Size::new(8, 4),
            })];
            for reversed in [false, true] {
                let mut planes = vec![left.clone(), right.clone()];
                let mut textures = vec![
                    Some(Texels {
                        bytes: &left_bytes,
                        size: Size::new(6, 4),
                    }),
                    Some(Texels {
                        bytes: &right_bytes,
                        size: Size::new(6, 4),
                    }),
                ];
                if reversed {
                    planes.reverse();
                    textures.reverse();
                }
                let prepared = prepare(&planes, scale, 1.25, viewport).unwrap();
                for y in -3..10 {
                    for x in -3..16 {
                        let expected =
                            sample_at(&reference, &[original.clone()], &reference_texture, 0, x, y);
                        for index in 0..2 {
                            assert_eq!(
                                sample_at(&prepared, &planes, &textures, index, x, y),
                                expected,
                                "{filter:?} {map:?} reversed={reversed} plane={index} at {x},{y}"
                            );
                        }
                    }
                }
                // The centre owner is retained as a source even when its
                // geometric footprint is clipped completely away.
                planes[usize::from(!reversed)].content.width = 0.;
                let clipped = prepare(&planes, scale, 1.25, viewport).unwrap();
                for x in 5..9 {
                    assert_eq!(
                        sample_at(&clipped, &planes, &textures, usize::from(reversed), x, 1),
                        sample_at(&reference, &[original.clone()], &reference_texture, 0, x, 1)
                    );
                }
            }
        }
    }
}

#[test]
fn cut_culled_window_is_retained_only_as_sampling_data() {
    use crate::Composite;
    let whole = Rectangle::with_size(Size::new(8., 4.));
    let mut composite = Composite::new(crate::FilterQuality::Bilinear)
        .owned(Some(([0., 0., 3.75, 4.], whole, 1.)))
        .cut(crate::geometry::Cut::new([[3.75, 0., 8., 4.]]));
    composite.sample_family = 141;
    let cache = TextureCache::new();
    let witness = crate::runs::planes_of(&cache, whole, whole, &composite, Matrix3d::IDENTITY, 1.);
    assert_eq!(witness.len(), 1);
    assert!(witness[0].sample_only);
    assert!(exact_elements(&witness, Affine::IDENTITY).is_empty());
    assert!(front_most(&witness, 1., Point::new(3.5, 0.5), |_, _| true).is_none());
    let read =
        crate::sampling::WindowRead::new(&witness[0], Affine::IDENTITY, Size::new(8, 4)).unwrap();
    assert!(read.owns((3, 0)));
    let mut open = crate::runs::PendingRun::default();
    open.push(
        crate::runs::RunElement {
            plane: witness[0].clone(),
            block: 0,
        },
        whole,
        Affine::IDENTITY,
    );
    assert!(
        open.take(Affine::IDENTITY, TextureCache::new()).is_none(),
        "source data alone draws/stores nothing"
    );
}

#[test]
#[cfg(feature = "tiny-skia")]
fn more_than_eight_cut_rectangles_do_not_paint_their_gaps() {
    let bounds = Rectangle::with_size(Size::new(36., 4.));
    let original: Vec<[f64; 4]> = (0..9)
        .map(|i| [f64::from(i * 4), 0., f64::from(i * 4 + 2), 4.])
        .collect();
    let cut = crate::geometry::Cut::new(original).unwrap();
    let composite = crate::Composite::new(crate::FilterQuality::Bilinear).cut(Some(cut));
    let planes = crate::runs::planes_of(
        &TextureCache::new(),
        bounds,
        bounds,
        &composite,
        Matrix3d::IDENTITY,
        1.,
    );
    let got = draw(&planes, &vec![[0, 0, 255, 255]; planes.len()], bounds);
    for y in 0..4 {
        for x in 0..36 {
            let expected = if x % 4 < 2 {
                Some([0, 0, 255, 255])
            } else {
                None
            };
            assert_eq!(
                got[y * 36 + x].filter(|p| p[3] != 0),
                expected,
                "gap at {x},{y}"
            );
        }
    }
}

#[test]
fn source_evidence_changes_at_authored_selection_but_not_backend_freezing() {
    let authored = TextureCache::new();
    let mut plane = ContextPlane::new(
        authored.clone(),
        Rectangle::with_size(Size::new(1.0, 1.0)),
        Rectangle::with_size(Size::new(1.0, 1.0)),
        Matrix3d::IDENTITY,
    );
    let accepted = plane.source_evidence;

    // A backend freeze aliases storage only. It must not make an unchanged
    // semantic run miss its exact cache key.
    plane.cache = TextureCache::new();
    assert_eq!(plane.source_evidence, accepted);

    // Selecting an actual tile/chunk is authored storage selection and must
    // change the exact evidence before any later freeze.
    let tile = TextureCache::new();
    plane.set_source(tile.clone());
    assert_eq!(plane.source_evidence.id, tile.id());
    assert_eq!(plane.source_evidence.generation, tile.generation());
    assert_ne!(plane.source_evidence, accepted);
}

#[cfg(feature = "tiny-skia")]
#[test]
fn planned_over_certifies_the_same_nonwhite_destination_as_the_exact_tier() {
    use crate::coverage::Q;
    use crate::coverage::run::{ElementOp, RunElement, Space, evaluate_pixel};

    let shown = Rectangle::new(Point::ORIGIN, Size::new(1., 1.));
    let dst = [0, 0, 255, 255];
    let held = [128., 0., 0., 128.];
    for bounds in [shown, Rectangle::new(Point::ORIGIN, Size::new(0.5, 1.))] {
        let planes = [plane(bounds, Matrix3d::IDENTITY)];
        let prepared = prepare(&planes, Affine::IDENTITY, 1., shown).unwrap();
        let plan = prepare_gpu(
            &crate::context::gpu_plan::Cache::default(),
            &planes,
            &[true],
            Affine::IDENTITY,
            shown,
        )
        .unwrap()
        .plan;
        let Planned::Decided(planned) = planned_over(&plan, 0, 0, &|_| held, dst) else {
            panic!("the certified plan must decide this rational rectangle")
        };
        let elements: Vec<_> = prepared
            .context
            .elements
            .iter()
            .map(|element| RunElement {
                footprint: &element.footprint,
                block: element.block,
                op: ElementOp::Over,
            })
            .collect();
        let unit = Q::from_integer(255.into());
        let sample = held.map(|channel| Q::from_integer((channel as u8).into()) / &unit);
        let destination = dst.map(|channel| Q::from_integer(channel.into()) / &unit);
        let exact =
            evaluate_pixel(&elements, &[sample], &destination, Space::Encoded, 0, 0).unwrap();
        assert_eq!(planned, exact.byte, "bounds {bounds:?}");
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the same callback failure is checked at each context entry and against its previous contract"
)]
fn fallible_context_boundaries_map_only_typed_backend_capacity() {
    use crate::coverage::Q;
    use crate::coverage::backend::{CapacityLimit, IntegerBackendCapacity};
    use crate::coverage::run::{DecisionError, Space};

    let bounds = Rectangle::new(Point::ORIGIN, Size::new(1., 1.));
    let planes = [plane(bounds, Matrix3d::IDENTITY)];
    let prepared = prepare(&planes, Affine::IDENTITY, 1., bounds).unwrap();
    let roles = [crate::glass_graph::GroupPlane {
        original: 0,
        painting: 0,
        group: None,
        post: None,
    }];
    let program = prepare_grouped_pixels(&prepared, &roles, 0, 0).unwrap();
    let dst = std::array::from_fn(|_| Q::from_integer(0.into()));
    let capacity = IntegerBackendCapacity {
        operation: "synthetic context sample",
        limit: CapacityLimit::BitCount,
        required: u128::from(u64::MAX) + 1,
    };
    let fail = |typed: bool| -> ! {
        if typed {
            std::panic::panic_any(capacity);
        }
        std::panic::panic_any(42u32);
    };
    for entry in 0..3 {
        // Runtime RED for the old functions: these are their unscoped sample
        // collection prefixes, through the first caller callback. Their Result
        // contract never receives an Err because the typed payload escapes.
        let old_contract = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let samples: Vec<[Q; 4]> = if entry == 2 {
                use num_traits::Zero;
                let legacy_sample = |_: usize| -> [f64; 4] { fail(true) };
                let steps = Q::from_integer(255.into());
                prepared
                    .context
                    .elements
                    .iter()
                    .enumerate()
                    .map(|(i, e)| {
                        if e.footprint.classify(0, 0) == crate::coverage::geometry::Class::Outside {
                            return std::array::from_fn(|_| Q::zero());
                        }
                        legacy_sample(i)
                            .map(|v| crate::coverage::q64(v).map_or_else(Q::zero, |q| q / &steps))
                    })
                    .collect()
            } else {
                let legacy_sample = |_: usize| -> [Q; 4] { fail(true) };
                prepared
                    .context
                    .elements
                    .iter()
                    .map(|element| legacy_sample(element.plane))
                    .collect()
            };
            Ok::<_, DecisionError>(samples)
        }));
        let old_panic =
            old_contract.expect_err("legacy prefix must fail the Result error contract");
        assert_eq!(
            *old_panic.downcast::<IntegerBackendCapacity>().unwrap(),
            capacity,
            "legacy entry {entry}"
        );
        let invoke = |typed| match entry {
            0 => pixel_over(
                &prepared,
                &planes,
                0,
                0,
                &|_| fail(typed),
                &dst,
                Space::Encoded,
            ),
            1 => pixel_over_grouped(
                &prepared,
                &planes,
                &roles,
                0,
                0,
                &|_| fail(typed),
                &dst,
                Space::Encoded,
            ),
            _ => exactly(&prepared.context, 0, 0, &|_| fail(typed)),
        };
        assert_eq!(
            invoke(true),
            Err(DecisionError::IntegerBackendCapacity {
                px: 0,
                py: 0,
                capacity
            }),
            "entry {entry}"
        );
        let unrelated =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| invoke(false))).unwrap_err();
        assert_eq!(*unrelated.downcast::<u32>().unwrap(), 42, "entry {entry}");
    }
    // The enclosing scopes do not change successful samples or store bytes.
    let sample = [
        Q::new(64.into(), 255.into()),
        Q::from_integer(0.into()),
        Q::from_integer(0.into()),
        Q::from_integer(1.into()),
    ];
    assert_eq!(
        pixel_over(
            &prepared,
            &planes,
            0,
            0,
            &|_| sample.clone(),
            &dst,
            Space::Encoded
        )
        .unwrap(),
        [64, 0, 0, 255]
    );
    assert_eq!(
        pixel_over_grouped(
            &prepared,
            &planes,
            &roles,
            0,
            0,
            &|_| sample.clone(),
            &dst,
            Space::Encoded
        )
        .unwrap(),
        [64, 0, 0, 255]
    );
    let mut samples = Vec::new();
    let sampled = std::cell::Cell::new(0);
    assert_eq!(
        pixel_over_prepared_grouped(
            &program,
            &prepared,
            0,
            0,
            &|_| {
                sampled.set(sampled.get() + 1);
                sample.clone()
            },
            &mut samples,
            &dst,
            Space::Encoded,
        )
        .unwrap(),
        [64, 0, 0, 255]
    );
    assert_eq!(sampled.get(), prepared.context.elements.len());
    assert_eq!(
        pixel_over_prepared_grouped(
            &program,
            &prepared,
            0,
            0,
            &|_| fail(true),
            &mut samples,
            &dst,
            Space::Encoded,
        ),
        Err(DecisionError::IntegerBackendCapacity {
            px: 0,
            py: 0,
            capacity,
        })
    );
    assert_eq!(
        exactly(&prepared.context, 0, 0, &|_| [64., 0., 0., 255.]).unwrap(),
        [64, 0, 0, 255]
    );
}

/// A dense stack of intersecting translucent disks in a single pixel. Check
/// the plan read by both backends and the evaluator used for pixel corrections
/// against an independent fine integration of circle and depth membership.
#[test]
#[cfg(feature = "tiny-skia")]
fn dense_rounded_overlaps_bound_work_and_preserve_depth_and_colour() {
    use crate::coverage::run::{ElementOp, Procedure, RunElement, Space, evaluate_pixel};
    use crate::coverage::{Q, sampled};
    const COUNT: usize = 16;
    let bounds = Rectangle::with_size(Size::new(8., 8.));
    let mut centres = Vec::new();
    let mut colours = Vec::new();
    let planes: Vec<_> = (0..COUNT)
        .map(|i| {
            // Cross the rounded boundaries as well as the depth planes.
            let tx = -0.7 + i as f32 * 0.015;
            let ty = -0.7 - i as f32 * 0.012;
            let slope = i as f32;
            let mut m = Matrix3d::with_translation(tx, ty, slope * (tx - 0.5)).to_array();
            m[2] = slope;
            let mut p = plane(bounds, Matrix3d::new(m));
            p.corners = 4.0.into();
            centres.push((4.0 + f64::from(tx), 4.0 + f64::from(ty)));
            colours.push(if i < COUNT / 2 {
                [128., 0., 0., 128.]
            } else {
                [0., 0., 128., 128.]
            });
            p
        })
        .collect();
    let context = certified::Context::new(exact_elements(&planes, Affine::IDENTITY));
    let plan = gpu_plan::build(&context, [0, 0], [1, 1]);
    let gpu_plan::PlanPixel::Cut(regions, slack) = plan.at(0, 0) else {
        panic!("expected a cut pixel")
    };
    assert_eq!(slack, 0);
    assert!(regions.len() <= sampled::SAMPLES as usize);
    assert!(regions.iter().all(|(area, _)| area[0] == area[1]));
    assert_eq!(
        regions.iter().map(|(area, _)| area[0]).sum::<u64>(),
        1 << 62
    );
    let Planned::Decided(planned) = planned(&plan, 0, 0, &|i| colours[i]) else {
        panic!("plan should decide")
    };
    let elements: Vec<_> = context
        .elements
        .iter()
        .map(|e| RunElement {
            footprint: &e.footprint,
            block: e.block,
            op: ElementOp::Over,
        })
        .collect();
    let samples: Vec<_> = colours
        .iter()
        .map(|c| c.map(|v| Q::new((v as u32).into(), 255.into())))
        .collect();
    let corrected = evaluate_pixel(
        &elements,
        &samples,
        &std::array::from_fn(|_| Q::from_integer(0.into())),
        Space::Encoded,
        0,
        0,
    )
    .unwrap();
    assert_eq!(corrected.procedure, Procedure::Sampled);
    assert_eq!(corrected.byte, planned);
    let mut expected = [0.; 4];
    let n = 256;
    for row in 0..n {
        for col in 0..n {
            let x = (f64::from(col) + 0.5) / f64::from(n);
            let y = (f64::from(row) + 0.5) / f64::from(n);
            let mut colour = [0.; 4];
            for k in 0..COUNT {
                let i = if x > 0.5 { k } else { COUNT - 1 - k };
                let (cx, cy) = centres[i];
                if (x - cx).powi(2) + (y - cy).powi(2) <= 16. {
                    for (c, s) in colour.iter_mut().zip(colours[i]) {
                        *c = s + *c * (1. - 128. / 255.);
                    }
                }
            }
            for (sum, c) in expected.iter_mut().zip(colour) {
                *sum += c / f64::from(n * n);
            }
        }
    }
    for (got, want) in planned.into_iter().zip(expected) {
        assert!(
            (f64::from(got) - want).abs() <= 2.,
            "{planned:?} vs {expected:?}"
        );
    }
}

/// Straight footprint and depth cuts share the same arrangement budget.
/// Check both the packed plan and its independent rational correction route.
#[test]
#[cfg(feature = "tiny-skia")]
fn dense_straight_and_depth_cuts_match_subpixel_visibility() {
    use crate::coverage::run::{ElementOp, Procedure, RunElement, Space, evaluate_pixel};
    use crate::coverage::{Q, sampled};

    // Pure depth, pure oblique footprint edges, and five crossing depths
    // plus ten footprint edges (each category alone fits the budget).
    for (count, edges, depth) in [(16, false, true), (20, true, false), (5, true, true)] {
        let planes: Vec<_> = (0..count)
            .map(|i| {
                let t = i as f32 * 2.13;
                let (s, c) = t.sin_cos();
                let mut m = Matrix3d::IDENTITY.to_array();
                if depth {
                    m[2] = c;
                    m[6] = s;
                    m[14] = -(c + s) * 0.5 + 0.03 * (t * 2.).cos();
                }
                let bounds = if edges {
                    let angle = t * 0.7;
                    let (y, x) = angle.sin_cos();
                    m[0] = x;
                    m[1] = y;
                    m[4] = -y;
                    m[5] = x;
                    m[12] = 0.5 + 0.17 * c;
                    m[13] = 0.5 + 0.17 * s;
                    Rectangle::with_size(Size::new(3., 4.))
                } else {
                    Rectangle::new(Point::new(-1., -1.), Size::new(3., 4.))
                };
                plane(bounds, Matrix3d::new(m))
            })
            .collect();
        let colours: Vec<_> = (0..count)
            .map(|i| {
                if i % 2 == 0 {
                    [128, 128, 0, 128]
                } else {
                    [0, 0, 128, 128]
                }
            })
            .collect();
        let context = certified::Context::new(exact_elements(&planes, Affine::IDENTITY));
        let plan = gpu_plan::build(&context, [0, 0], [1, 1]);
        let gpu_plan::PlanPixel::Cut(regions, slack) = plan.at(0, 0) else {
            panic!("expected cut pixel");
        };
        assert_eq!(slack, 0);
        assert!(regions.len() <= sampled::SAMPLES as usize);
        let Planned::Decided(byte) = planned(&plan, 0, 0, &|i| colours[i].map(f64::from)) else {
            panic!("sampled plan must decide");
        };
        let elements: Vec<_> = context
            .elements
            .iter()
            .map(|e| RunElement {
                footprint: &e.footprint,
                block: e.block,
                op: ElementOp::Over,
            })
            .collect();
        let samples: Vec<_> = colours
            .iter()
            .map(|c| c.map(|v| Q::new(v.into(), 255.into())))
            .collect();
        let corrected = evaluate_pixel(
            &elements,
            &samples,
            &Default::default(),
            Space::Encoded,
            0,
            0,
        )
        .unwrap();
        assert_eq!(corrected.procedure, Procedure::Sampled);
        assert_eq!(corrected.byte, byte);
        let reference = quantise(supersampled(&planes, &colours, 0, 0, 256));
        for (got, want) in byte.into_iter().zip(reference) {
            assert!(got.abs_diff(want) <= 2, "{byte:?} vs {reference:?}");
        }
    }
}
