//! Supply layout-based overlays with their owner's projected window position
//! and its native size. Member layers keep layout-space coordinates until
//! they compose their own placement with the parent's full matrix.

use super::{BackfaceVisibility, Matrix3d, Node, Picture, Rectangle, Vector, scene_node};
use crate::clip::ClipPolygon;
use crate::report::{Announcement, Step};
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
/// with preorder indices for layout x coordinates identifies the nodes handed
/// to scrollables and member layers, even when siblings have identical bounds.
/// Scroll offsets depend on sizes, which this traversal keeps unchanged.
#[derive(Default)]
struct Branch {
    member: bool,
    scroll: Option<Vector>,
    steps: Vec<Step>,
}

fn indexed(layout: Layout<'_>, parent: usize, branches: &mut Vec<Branch>) -> layout::Node {
    let index = branches.len();
    branches.push(Branch::default());
    let children = layout
        .children()
        .map(|child| indexed(child, index, branches))
        .collect();
    layout::Node::with_children(layout.bounds().size(), children)
        .move_to(((index - parent) as f32, 0.0))
}

struct Branches(Vec<Branch>);

thread_local! {
    static INDEXING: Cell<bool> = const { Cell::new(false) };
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
        if let Some(branch) = self.0.get_mut(bounds.x as usize) {
            branch.scroll = Some(-offset);
        }
    }

    fn custom(&mut self, _: Option<&Id>, bounds: Rectangle, state: &mut dyn Any) {
        let Some(branch) = self.0.get_mut(bounds.x as usize) else {
            return;
        };
        match state.downcast_ref::<Announcement>() {
            Some(Announcement::Layer(_)) => branch.member = true,
            Some(Announcement::Report(report))
                if branch.scroll.is_none()
                    && let Some(first) = report.children.first() =>
            {
                // Apply the clip and translation shared by the children of
                // this container. A scrollable already reported both through
                // iced's scrollable operation.
                let effects = |steps: &[Step]| {
                    steps
                        .iter()
                        .copied()
                        .filter(|step| {
                            matches!(step, Step::Translated(_))
                                || matches!(step, Step::Clipped(rect) if *rect == bounds)
                        })
                        .collect::<Vec<_>>()
                };
                let common = effects(&first.steps);
                if !common.is_empty()
                    && report
                        .children
                        .iter()
                        .skip(1)
                        .all(|child| effects(&child.steps) == common)
                {
                    branch.steps.extend(common);
                }
            }
            _ => {}
        }
    }
}

pub(super) struct Projection {
    map: Homography,
    clip: Option<ClipPolygon>,
    shift: Vector,
    outside: Point,
}

impl Projection {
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
        let mut branches = Branches(Vec::new());
        let indices = indexed(layout, 0, &mut branches.0);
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
        for step in &branch.steps {
            match step {
                Step::Translated(by) => offset += *by,
                Step::Clipped(_) => clip = clipped(clip, offset),
                _ => {}
            }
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
                        .unwrap_or_else(|| visible.points()[0]),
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
    let to_window = to_window * shift(-node.carried.get());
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
