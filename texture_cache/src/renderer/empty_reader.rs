//! Exact lowering of proved zero-coverage Readers, preserving any visible P.
use crate::runs::{GlassBackdrop, Run, RunElement, RunOp};

fn zero_area(plane: &crate::ContextPlane) -> bool {
    let empty = |rect: iced_core::Rectangle| {
        crate::geometry::is_finite(rect)
            && rect.width >= 0.0
            && rect.height >= 0.0
            && (rect.width == 0.0 || rect.height == 0.0)
    };
    !plane.sample_only
        && plane.warp.is_none()
        && plane.piece.is_none()
        && empty(plane.bounds)
        && empty(plane.content)
        && empty(plane.shape())
}

// This can only reject a candidate; it can never authorize removing one.
// Conservative roundoff intervals keep large cancellation on the exact path.
fn maybe_outside_clip(
    shape: iced_core::Rectangle,
    matrix: &[f32; 16],
    clip: &crate::clip::ClipPolygon,
) -> bool {
    let corners = [
        (shape.x, shape.y),
        (shape.x + shape.width, shape.y),
        (shape.x + shape.width, shape.y + shape.height),
        (shape.x, shape.y + shape.height),
    ];
    let separated_on_axis = (0..2).any(|axis| {
        let coordinate = |point: &iced_core::Point| if axis == 0 { point.x } else { point.y };
        let lo = clip
            .points()
            .iter()
            .map(coordinate)
            .fold(f32::INFINITY, f32::min);
        let hi = clip
            .points()
            .iter()
            .map(coordinate)
            .fold(f32::NEG_INFINITY, f32::max);
        let intervals = corners.map(|(x, y)| {
            let a = f64::from(matrix[axis]) * f64::from(x);
            let b = f64::from(matrix[axis + 4]) * f64::from(y);
            let c = f64::from(matrix[axis + 12]);
            let point = a + b + c;
            // Products of two finite f32 inputs fit exactly in f64, and
            // cannot underflow or overflow it. Bound both additions, with
            // slack also for rounding the magnitude sum and endpoints.
            let error = (a.abs() + b.abs() + c.abs()) * (8.0 * f64::EPSILON);
            (point - error, point + error)
        });
        intervals.iter().all(|&(lower, _)| lower <= f64::from(lo))
            || intervals.iter().all(|&(_, upper)| upper >= f64::from(hi))
    });
    if separated_on_axis {
        return true;
    }
    let polygon = clip.points();
    if matrix[1] == 0.0
        && matrix[4] == 0.0
        && polygon.iter().enumerate().all(|(index, point)| {
            let next = polygon[(index + 1) % polygon.len()];
            point.x == next.x || point.y == next.y
        })
    {
        return false;
    }
    let mapped = corners.map(|(x, y)| {
        let coordinate = |axis: usize| {
            (f64::from(matrix[axis]) * f64::from(x)
                + f64::from(matrix[axis + 4]) * f64::from(y)
                + f64::from(matrix[axis + 12])) as f32
        };
        iced_core::Point::new(coordinate(0), coordinate(1))
    });
    if mapped
        .iter()
        .any(|point| !point.x.is_finite() || !point.y.is_finite())
    {
        return true;
    }
    let intersection = clip.cut(&mapped);
    let Some(origin) = intersection.first() else {
        return true;
    };
    intersection.windows(2).all(|edge| {
        let a = edge[0] - *origin;
        let b = edge[1] - *origin;
        f64::from(a.x) * f64::from(b.y) == f64::from(a.y) * f64::from(b.x)
    })
}

/// A separating axis proves no coverage; no failed geometry preparation is
/// interpreted as absence. Products and cancellation use the exact f32 inputs.
fn outside_affine_clip(plane: &crate::ContextPlane) -> bool {
    use crate::coverage::q32;
    if plane.sample_only
        || plane.warp.is_some()
        || plane.piece.is_some()
        || plane.shape.is_some()
        || plane.window.is_some()
        || plane.sample_owned.is_some()
        || plane.bounds != plane.content
    {
        return false;
    }
    let shape = plane.shape();
    let matrix = plane.transform.to_array();
    if !crate::geometry::is_finite(shape)
        || shape.width < 0.0
        || shape.height < 0.0
        || !matrix.iter().all(|value| value.is_finite())
        || matrix[3] != 0.0
        || matrix[7] != 0.0
        || matrix[15] != 1.0
    {
        return false;
    }
    if shape.width == 0.0 || shape.height == 0.0 {
        return true;
    }
    let Some(clip) = &plane.clip else {
        return false;
    };
    if !maybe_outside_clip(shape, &matrix, clip) {
        return false;
    }
    let Some(clip) = clip
        .points()
        .iter()
        .map(|point| Some((q32(point.x)?, q32(point.y)?)))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    if clip.len() < 3 {
        return false;
    }
    let [Some(x0), Some(y0), Some(x1), Some(y1)] = [
        shape.x,
        shape.y,
        shape.x + shape.width,
        shape.y + shape.height,
    ]
    .map(q32) else {
        return false;
    };
    let axes = [0, 1].map(|axis| {
        (
            q32(matrix[axis]).unwrap(),
            q32(matrix[axis + 4]).unwrap(),
            q32(matrix[axis + 12]).unwrap(),
        )
    });
    let projected = [(&x0, &y0), (&x1, &y0), (&x1, &y1), (&x0, &y1)].map(|(x, y)| {
        let coordinate = |axis: usize| {
            let (a, b, c) = &axes[axis];
            a * x + b * y + c
        };
        (coordinate(0), coordinate(1))
    });
    crate::coverage::geometry::convex_overlap(&projected, &clip) == Some(false)
}

fn invisible_named(pieces: &[RunElement]) -> bool {
    pieces.iter().all(|element| {
        let plane = &element.plane;
        let Some(glass) = &plane.glass else {
            return false;
        };
        let GlassBackdrop::Named(named) = &glass.backdrop else {
            return false;
        };
        glass.picture.is_none()
            && glass.post_filter.is_none()
            && glass.filtered.is_none()
            && glass.publication.is_none()
            && !glass.mirror
            && outside_affine_clip(plane)
            && outside_affine_clip(&glass.reader)
            && crate::effect::FrostPlan::resolve(&glass.frost, named.filter_scale).is_some()
    })
}

fn sole_picture(pieces: &[RunElement], root: crate::TextureCacheId) -> Option<RunElement> {
    let block = pieces[0].block;
    let support = pieces[0].plane.support;
    let valid = pieces.iter().all(|element| {
        let plane = &element.plane;
        let Some(glass) = &plane.glass else {
            return false;
        };
        glass.root == root
            && matches!(glass.backdrop, GlassBackdrop::Root)
            && glass.post_filter.is_none()
            && glass.filtered.is_none()
            && matches!(plane.op, RunOp::Replace { opacity } if opacity == 1.0)
            && element.block == block
            && plane.support == support
            && glass.reader.support == support
            && !plane.sample_only
            && plane.warp.is_none()
            && zero_area(&glass.reader)
            && (glass.picture.is_some() || zero_area(plane))
    });
    if !valid {
        return None;
    }
    let mut pictures = pieces.iter().filter(|element| {
        element
            .plane
            .glass
            .as_ref()
            .is_some_and(|glass| glass.picture.is_some())
    });
    let mut plane = pictures.next()?.plane.clone();
    if pictures.next().is_some() {
        return None;
    }
    let glass = plane.glass.take().expect("the P has group metadata");
    // Match the ordinary P role's selected source, recording its authored
    // evidence now, before the backend freezes the input into another cache.
    plane.set_source(glass.picture.expect("the sole P cache"));
    plane.op = RunOp::Over;
    plane.opacity = 1.0;
    Some(RunElement { plane, block })
}

/// With r=0 and opacity=1 the group fold is exactly P Over destination.
/// Do not infer this from failed geometry preparation: explicit empty
/// geometry, one P, contiguous producer order and no post-G are required.
pub(super) fn lower(run: &mut Run) {
    let mut ranges = std::collections::HashMap::new();
    for (index, element) in run.elements.iter().enumerate() {
        let Some(glass) = &element.plane.glass else {
            continue;
        };
        let range = ranges.entry(glass.identity).or_insert((index, index, 0));
        range.1 = index;
        range.2 += 1;
    }
    let mut replacements = Vec::new();
    for (index, element) in run.elements.iter().enumerate() {
        let Some(glass) = &element.plane.glass else {
            continue;
        };
        let (first, last, count) = ranges[&glass.identity];
        // Inspect only whole contiguous identities, once each. Their slices
        // cannot overlap, so both proof and reconstruction are linear.
        if index == first && count == last - first + 1 {
            let pieces = &run.elements[first..=last];
            if invisible_named(pieces) {
                replacements.push((first, last, None));
            } else if let Some(picture) = sole_picture(pieces, run.root.id()) {
                replacements.push((first, last, Some(picture)));
            }
        }
    }
    if replacements.is_empty() {
        return;
    }
    let mut replacements = replacements.into_iter().peekable();
    let mut skip_until = 0;
    let mut elements = Vec::with_capacity(run.elements.len());
    for (index, element) in std::mem::take(&mut run.elements).into_iter().enumerate() {
        if index < skip_until {
            continue;
        }
        if replacements
            .peek()
            .is_some_and(|(first, _, _)| *first == index)
        {
            let (_, last, picture) = replacements.next().expect("the matching replacement");
            // Preserve the group's original painting position. P remains an
            // ordinary B candidate for later Readers, without a fictitious F.
            if let Some(picture) = picture {
                elements.push(picture);
            }
            skip_until = last + 1;
        } else {
            elements.push(element);
        }
    }
    run.elements = elements;
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Rectangle, Size};

    fn named_run_in(bounds: Rectangle, clip: Rectangle, map: Affine) -> Run {
        let cache = crate::TextureCache::new();
        let root = crate::TextureCache::new();
        let mut plane = crate::ContextPlane::new(cache.clone(), bounds, bounds, map.into());
        plane.clip = crate::clip::ClipPolygon::rect(clip);
        plane.op = RunOp::Replace { opacity: 1.0 };
        plane.glass = Some(crate::runs::GlassPlane {
            identity: cache.id(),
            root: root.id(),
            authored_scope: None,
            backdrop: GlassBackdrop::Named(crate::node::NamedGlassSource {
                source: cache.id(),
                cache: cache.clone(),
                size: Size::new(40, 40),
                source_scale: 1.0,
                space: crate::node::NamedSourceSpace::Target,
                to_target: Matrix3d::IDENTITY,
                filter: crate::FilterQuality::Bilinear,
                filter_scale: 1.0,
                lattice_shift: (0, 0),
                window: None,
                sample_family: 0,
                sample_owned: None,
                sample_read: None,
                snapshot: None,
                snapshot_areas: Vec::new(),
                source_clip: None,
                destination_clip: None,
                epoch: 1,
                placement_epoch: 1,
            }),
            reader: Box::new(plane.clone()),
            source: cache,
            picture: None,
            post_filter: None,
            picture_version: 0,
            publication: None,
            frost: crate::Frost {
                radius: 2.0,
                corners: 4.0.into(),
                filter: iced_animate::filter::FilterList::none(),
            },
            mirror: false,
            filtered: None,
        });
        Run {
            root,
            elements: vec![RunElement { plane, block: 0 }],
            clip,
        }
    }

    fn named_run() -> Run {
        let bounds = Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0));
        let clip = Rectangle::with_size(Size::new(80.0, 80.0));
        let map = Affine::new(1e20, 1.5e20, 1e20, 1e20, 0.0, 0.0).around(bounds.position());
        named_run_in(bounds, clip, map)
    }

    #[test]
    fn affine_reader_can_be_disjoint_even_when_its_boxes_overlap() {
        let bounds = Rectangle::with_size(Size::new(4.0, 1.0));
        let clip = Rectangle::new(Point::new(0.0, 3.0), Size::new(1.0, 1.0));
        let shear = Affine::new(1.0, 1.0, 0.0, 1.0, 0.0, 0.0);
        assert!(shear.bounds_of(bounds).intersection(&clip).is_some());
        let mut hidden = named_run_in(bounds, clip, shear);
        lower(&mut hidden);
        assert!(hidden.elements.is_empty());

        let mut visible = named_run_in(bounds, Rectangle::with_size(Size::new(1.0, 1.0)), shear);
        lower(&mut visible);
        assert_eq!(visible.elements.len(), 1);
    }

    #[test]
    fn exact_float_shear_outside_clip_removes_only_the_empty_named_group() {
        let mut empty = named_run();
        lower(&mut empty);
        assert!(empty.elements.is_empty());
        let mut run = named_run();
        let map = run.elements[0].plane.transform.to_array();
        let y = crate::coverage::q32(map[1]).unwrap() * crate::coverage::q32(20.0).unwrap()
            + crate::coverage::q32(map[5]).unwrap() * crate::coverage::q32(20.0).unwrap()
            + crate::coverage::q32(map[13]).unwrap();
        assert_eq!(
            y,
            crate::coverage::Q::from_integer(211_106_232_532_992_i64.into())
        );
        assert!(outside_affine_clip(&run.elements[0].plane));
        let visible = crate::ContextPlane::new(
            crate::TextureCache::new(),
            run.clip,
            run.clip,
            Matrix3d::IDENTITY,
        );
        let visible_id = visible.cache.id();
        run.elements.insert(
            0,
            RunElement {
                plane: visible.clone(),
                block: 1,
            },
        );
        run.elements.push(RunElement {
            plane: visible,
            block: 2,
        });
        lower(&mut run);
        assert_eq!(run.elements.len(), 2);
        assert_eq!(
            run.elements
                .iter()
                .map(|element| (element.plane.cache.id(), element.block))
                .collect::<Vec<_>>(),
            vec![(visible_id, 1), (visible_id, 2)]
        );
    }

    #[test]
    fn large_cancellation_still_requires_the_exact_separation_proof() {
        let mut run = named_run();
        let plane = &mut run.elements[0].plane;
        plane.bounds = Rectangle::new(Point::new(1.0, 20.0), Size::new(1.0, 40.0));
        plane.content = plane.bounds;
        plane.transform = Affine::new(1e30, 0.0, 0.0, 1.0, -1e30, 0.0).into();
        assert!(maybe_outside_clip(
            plane.shape(),
            &plane.transform.to_array(),
            plane.clip.as_ref().unwrap()
        ));
        assert!(!outside_affine_clip(plane));
        assert!(
            !crate::context::exact_elements(std::slice::from_ref(plane), Affine::IDENTITY)
                .is_empty()
        );
    }

    #[test]
    fn visible_picture_reader_or_unproved_geometry_is_not_dropped() {
        for case in 0..9 {
            let mut run = named_run();
            let plane = &mut run.elements[0].plane;
            match case {
                0 => plane.transform = Matrix3d::IDENTITY,
                1 => plane.glass.as_mut().unwrap().reader.transform = Matrix3d::IDENTITY,
                2 => plane.glass.as_mut().unwrap().picture = Some(plane.cache.clone()),
                3 => plane.glass.as_mut().unwrap().mirror = true,
                4 => plane.clip = None,
                5 => {
                    plane.piece = Some(vec![
                        Point::ORIGIN,
                        Point::new(1.0, 0.0),
                        Point::new(0.0, 1.0),
                    ]);
                }
                6 => plane.shape = Some(plane.content),
                7 => plane.window = Some((plane.content, 1.0)),
                8 => plane.sample_owned = Some([0.0, 0.0, 80.0, 80.0]),
                _ => unreachable!(),
            }
            lower(&mut run);
            assert_eq!(run.elements.len(), 1, "case {case}");
            assert!(run.elements[0].plane.glass.is_some(), "case {case}");
        }
        let mut mixed = named_run();
        let mut visible = mixed.elements[0].clone();
        visible.plane.transform = Matrix3d::IDENTITY;
        visible.plane.glass.as_mut().unwrap().reader.transform = Matrix3d::IDENTITY;
        mixed.elements.push(visible);
        lower(&mut mixed);
        assert_eq!(
            mixed.elements.len(),
            2,
            "a visible member prevents whole-identity removal"
        );
    }
}
