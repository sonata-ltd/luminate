//! Supply layout-based overlays with their owner's projected window position
//! and its native size. Member layers keep layout-space coordinates until
//! they compose their own placement with the parent's full matrix.

use super::{BackfaceVisibility, Matrix3d, Node, Picture, Rectangle, Vector, scene_node};
use crate::clip::ClipPolygon;
use crate::discovery::Announcement;
use iced_animate::transform::Homography;
use iced_animate::transform::scene::Plane;
use iced_core::{
    Layout, Point, layout,
    widget::{Id, Operation, operation::Scrollable},
};
use std::any::Any;
use std::cell::{Cell, RefCell};

#[derive(Clone)]
struct Parent {
    members: Matrix3d,
    clip_map: Matrix3d,
    clip: ClipPolygon,
    viewport: Rectangle,
    preserves: bool,
    member_overlay: bool,
}

thread_local! {
    static PARENT: RefCell<Option<Parent>> = const { RefCell::new(None) };
}

pub(super) fn standalone() -> bool {
    PARENT.with_borrow(Option::is_none)
}

fn inside<T>(parent: Parent, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Parent>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PARENT.set(self.0.take());
        }
    }
    let _restore = Restore(PARENT.replace(Some(parent)));
    f()
}

/// iced's widget and layout trees can have different shapes. An operation
/// with lossless 48-bit preorder indices encoded as exact 24-bit integer
/// `(x, y)` pairs identifies the nodes handed to scrollables and member
/// layers, even when siblings have identical bounds. Scroll offsets depend on
/// sizes, which this traversal keeps unchanged (and verified on lookup).
#[derive(Default)]
struct Branch {
    size: iced_core::Size,
    member: bool,
    scroll: Option<Vector>,
    clip: bool,
}

const INDEX_LO_MASK: usize = (1 << 24) - 1;
const INDEX_MAX_PART: f32 = INDEX_LO_MASK as f32;

fn encode_index(index: usize) -> (f32, f32) {
    (
        (index & INDEX_LO_MASK) as f32,
        ((index >> 24) & INDEX_LO_MASK) as f32,
    )
}

fn decode_index(bounds: Rectangle, branches: &[Branch]) -> Option<usize> {
    if !(bounds.x.is_finite()
        && bounds.y.is_finite()
        && bounds.x >= 0.0
        && bounds.y >= 0.0
        && bounds.x <= INDEX_MAX_PART
        && bounds.y <= INDEX_MAX_PART
        && bounds.x.fract() == 0.0
        && bounds.y.fract() == 0.0)
    {
        return None;
    }
    let lo = bounds.x as usize;
    let hi = bounds.y as usize;
    let index = (hi << 24) | lo;
    branches
        .get(index)
        .is_some_and(|branch| branch.size == bounds.size())
        .then_some(index)
}

fn indexed(layout: Layout<'_>, parent: (f32, f32), branches: &mut Vec<Branch>) -> layout::Node {
    let index = branches.len();
    let size = layout.bounds().size();
    branches.push(Branch {
        size,
        ..Branch::default()
    });
    let coords = encode_index(index);
    let children = layout
        .children()
        .map(|child| indexed(child, coords, branches))
        .collect();
    layout::Node::with_children(size, children).move_to((coords.0 - parent.0, coords.1 - parent.1))
}

struct Branches(Vec<Branch>);

thread_local! {
    static INDEXING: Cell<bool> = const { Cell::new(false) };
    #[cfg(test)]
    pub(crate) static OVERLAY_WALKS: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn indexing() -> bool {
    INDEXING.get()
}

impl Operation for Branches {
    fn traverse(&mut self, walk: &mut dyn FnMut(&mut dyn Operation)) {
        walk(self);
    }

    fn scrollable(
        &mut self,
        _: Option<&Id>,
        bounds: Rectangle,
        _: Rectangle,
        offset: Vector,
        _: &mut dyn Scrollable,
    ) {
        if let Some(index) = decode_index(bounds, &self.0) {
            self.0[index].scroll = Some(-offset);
        }
    }

    fn custom(&mut self, _: Option<&Id>, bounds: Rectangle, state: &mut dyn Any) {
        let Some(index) = decode_index(bounds, &self.0) else {
            return;
        };
        let branch = &mut self.0[index];
        match state.downcast_ref::<Announcement>() {
            Some(Announcement::Layer(_)) => branch.member = true,
            Some(Announcement::Clip) if branch.scroll.is_none() => branch.clip = true,
            _ => {}
        }
    }
}

/// Bit-exact cache key for a [`Projection`], allowing [`Layer`](crate::Layer)
/// to reuse its projected overlay layout tree across repeated `overlay()` calls
/// without re-running `operate` or cloning `layout::Node`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ProjectionKey {
    map: [u32; 9],
    shift: [u32; 2],
    outside: [u32; 2],
    clip: Option<Vec<[u32; 2]>>,
}

pub(super) struct Projection {
    map: Homography,
    clip: Option<ClipPolygon>,
    shift: Vector,
    outside: Point,
}

impl Projection {
    pub(super) fn cache_key(&self) -> ProjectionKey {
        ProjectionKey {
            map: self.map.to_array().map(f32::to_bits),
            shift: [self.shift.x.to_bits(), self.shift.y.to_bits()],
            outside: [self.outside.x.to_bits(), self.outside.y.to_bits()],
            clip: self.clip.as_ref().map(|clip| {
                clip.points()
                    .iter()
                    .map(|p| [p.x.to_bits(), p.y.to_bits()])
                    .collect()
            }),
        }
    }

    pub(super) fn layout(
        &self,
        layout: Layout<'_>,
        walk: impl FnOnce(Layout<'_>, &mut dyn Operation),
    ) -> layout::Node {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                INDEXING.set(self.0);
            }
        }
        #[cfg(test)]
        OVERLAY_WALKS.with(|walks| walks.set(walks.get() + 1));
        let mut branches = Branches(Vec::new());
        let indices = indexed(layout, (0.0, 0.0), &mut branches.0);
        {
            let _restore = Restore(INDEXING.replace(true));
            walk(Layout::new(&indices), &mut branches);
        }
        self.project(
            layout,
            Point::ORIGIN,
            &mut branches.0.iter(),
            Vector::ZERO,
            self.clip.clone(),
            false,
        )
    }

    fn project(
        &self,
        layout: Layout<'_>,
        parent: Point,
        branches: &mut std::slice::Iter<'_, Branch>,
        mut offset: Vector,
        mut clip: Option<ClipPolygon>,
        member: bool,
    ) -> layout::Node {
        let branch = branches.next().expect("one branch per layout node");
        let member = member || branch.member;
        let bounds = layout.bounds();
        let clipped = |clip: Option<ClipPolygon>, offset: Vector| {
            clip?.intersect(&ClipPolygon::mapped_rect(
                self.map,
                bounds + self.shift + offset,
            )?)
        };
        if branch.clip {
            clip = clipped(clip, offset);
        }
        // Members enter their own overlay traversal with their original
        // layout and the translation accumulated by the actual containers.
        let position = if member {
            layout.position()
        } else {
            let rect = bounds + self.shift + offset;
            let anchor = clip.as_ref().and_then(|clip| {
                let at = self.map.map_point(rect.position());
                // An origin exactly on a clip edge can belong to a control
                // entirely on the other side. Require visible area there.
                if let Some(at) = at
                    && clip
                        .half_planes()
                        .iter()
                        .all(|[a, b, c]| a * at.x + b * at.y + c > 1e-4)
                {
                    return Some(at);
                }
                let visible = clip.intersect(&ClipPolygon::mapped_rect(self.map, rect)?)?;
                Some(
                    at.filter(|at| clip.contains(*at))
                        .unwrap_or_else(|| match at {
                            Some(at) => nearest_point_on_polygon(visible.points(), at),
                            None => top_left_vertex(visible.points()),
                        }),
                )
            });
            anchor.unwrap_or(self.outside) - offset
        };
        if let Some(by) = branch.scroll {
            clip = clipped(clip, offset);
            offset += by;
        }
        let children = layout
            .children()
            .map(|child| self.project(child, position, branches, offset, clip.clone(), member))
            .collect();
        let relative = position - parent;
        layout::Node::with_children(bounds.size(), children).move_to((relative.x, relative.y))
    }
}

/// Nearest point on the boundary of convex polygon `points` to `target`.
///
/// Used to clamp a partially clipped overlay anchor continuously onto the
/// visible polygon edge instead of jumping to an arbitrary Sutherland–Hodgman
/// vertex.
fn nearest_point_on_polygon(points: &[Point], target: Point) -> Point {
    let tx = f64::from(target.x);
    let ty = f64::from(target.y);
    let mut best = points[0];
    let mut best_d2 = f64::INFINITY;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        let (ax, ay) = (f64::from(a.x), f64::from(a.y));
        let (dx, dy) = (f64::from(b.x) - ax, f64::from(b.y) - ay);
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 0.0 {
            (((tx - ax) * dx + (ty - ay) * dy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = ax + dx * t;
        let py = ay + dy * t;
        let d2 = (tx - px) * (tx - px) + (ty - py) * (ty - py);
        if d2 < best_d2 {
            best_d2 = d2;
            best = Point::new(px as f32, py as f32);
        }
    }
    best
}

/// Deterministic top-leftmost vertex fallback when the original logical anchor
/// lies behind the eye plane under perspective.
fn top_left_vertex(points: &[Point]) -> Point {
    points
        .iter()
        .copied()
        .min_by(|a, b| a.y.total_cmp(&b.y).then_with(|| a.x.total_cmp(&b.x)))
        .unwrap_or(Point::ORIGIN)
}

pub(super) fn place<T>(
    picture: &Picture,
    node: &Node,
    viewport: Rectangle,
    translation: Vector,
    scale: f32,
    content: impl FnOnce(&Projection, &Rectangle) -> Option<T>,
) -> Option<T> {
    if picture.hidden {
        return None;
    }
    let shift = |v: Vector| Matrix3d::with_translation(v.x, v.y, 0.0);
    let parent = PARENT.with_borrow(Clone::clone);
    let (to_window, mut clip, viewport) = if let Some(p) = &parent {
        let mut clip = p.clip.clone();
        if let Some(rect) = node.attachment.get().clip {
            clip = clip.intersect(&ClipPolygon::mapped_rect(p.clip_map.flatten(), rect)?)?;
        }
        (p.members * shift(translation), clip, p.viewport)
    } else {
        (shift(translation), ClipPolygon::rect(viewport)?, viewport)
    };

    // ContentStack already includes the carried slide in iced's translation.
    let to_window = to_window * shift(-node.lifecycle_state.carried.get());
    let transform = to_window * picture.composite.transform.to_matrix();
    let warp = picture.composite.warp.affine_transform(picture.content)?;
    let transform = transform * scene_node::matrix_of(warp);
    let plane = Plane {
        transform,
        bounds: picture.content,
        backface: if picture.preserves || parent.is_some_and(|p| p.preserves) {
            picture.backface
        } else {
            BackfaceVisibility::Visible
        },
    };
    let map = transform.flatten();
    let shown = plane
        .draws(scale)
        .then(|| clip.intersect(&ClipPolygon::mapped_rect(map, plane.bounds)?))
        .flatten();
    if picture.crop.is_some() {
        clip = shown.clone()?;
    }
    // A member may overflow an offscreen layer or turn back into view in
    // a preserving context. Traverse those members even if the parent's
    // own plane has no visible area.
    if shown.is_none() && node.members.borrow().is_empty() {
        return None;
    }
    let projection = Projection {
        map,
        clip: shown.as_ref().map(|_| clip.clone()),
        shift: picture.geometry.content_bounds.position() - picture.layout_origin,
        outside: viewport.position()
            - Vector::new(
                viewport.width + plane.bounds.width + 1.0,
                viewport.height + plane.bounds.height + 1.0,
            ),
    };
    let members = if picture.grouped {
        // A group draws its members into its own surface before placing it.
        scene_node::flattening(transform)
    } else {
        to_window * picture.children
    };
    let parent = Parent {
        members: members * picture.perspective.unwrap_or(Matrix3d::IDENTITY),
        clip_map: members,
        clip,
        viewport,
        preserves: picture.preserves,
        member_overlay: false,
    };
    let overlay = inside(parent, || {
        let overlay = content(&projection, &viewport)?;
        let visible_member = PARENT.with_borrow(|p| p.as_ref().is_some_and(|p| p.member_overlay));
        (shown.is_some() || visible_member).then_some(overlay)
    })?;
    PARENT.with_borrow_mut(|p| {
        if let Some(p) = p {
            p.member_overlay = true;
        }
    });
    Some(overlay)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::Size;

    #[test]
    fn index_encoding_is_lossless_past_24_bits_and_rejects_shifted_bounds() {
        let large = (1usize << 24) + 12_345;
        let (x, y) = encode_index(large);
        assert_eq!(x.fract(), 0.0);
        assert_eq!(y.fract(), 0.0);
        assert_eq!(((y as usize) << 24) | (x as usize), large);

        let branches = vec![
            Branch {
                size: Size::new(50.0, 20.0),
                ..Branch::default()
            },
            Branch {
                size: Size::new(80.0, 30.0),
                ..Branch::default()
            },
        ];
        // Exact match succeeds.
        assert_eq!(
            decode_index(
                Rectangle::new(Point::new(1.0, 0.0), Size::new(80.0, 30.0)),
                &branches
            ),
            Some(1)
        );
        // Fractional shift or mismatched size is rejected.
        assert_eq!(
            decode_index(
                Rectangle::new(Point::new(1.5, 0.0), Size::new(80.0, 30.0)),
                &branches
            ),
            None
        );
        assert_eq!(
            decode_index(
                Rectangle::new(Point::new(1.0, 0.0), Size::new(99.0, 30.0)),
                &branches
            ),
            None
        );
    }

    #[test]
    fn partially_clipped_anchor_clamps_to_nearest_polygon_point() {
        // Visible clipped rectangle [50..150, 0..20] in arbitrary vertex order
        // (starting at bottom-right so `points[0]` would have jumped!).
        let poly = [
            Point::new(150.0, 20.0),
            Point::new(50.0, 20.0),
            Point::new(50.0, 0.0),
            Point::new(150.0, 0.0),
        ];
        // Logical top-left scrolled 10px above the top clip edge.
        let clamped = nearest_point_on_polygon(&poly, Point::new(50.0, -10.0));
        assert_eq!(clamped, Point::new(50.0, 0.0));

        // Logical top-left clipped on the left edge.
        let clamped_left = nearest_point_on_polygon(&poly, Point::new(20.0, 12.0));
        assert_eq!(clamped_left, Point::new(50.0, 12.0));

        // Deterministic fallback when logical anchor is behind the eye.
        assert_eq!(top_left_vertex(&poly), Point::new(50.0, 0.0));
    }
}
