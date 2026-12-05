//! Place native overlays in window coordinates. A layer hands iced only a
//! translation, but keeps its full member matrix during the nested traversal.

use super::{BackfaceVisibility, Matrix3d, Node, Picture, Rectangle, Vector, scene_node};
use crate::clip::ClipPolygon;
use iced_animate::transform::scene::Plane;
use std::cell::RefCell;

#[derive(Clone)]
struct Parent {
    members: Matrix3d,
    clip_map: Matrix3d,
    clip: ClipPolygon,
    translation: Vector,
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

pub(super) fn place<T>(
    picture: &Picture,
    node: &Node,
    viewport: Rectangle,
    translation: Vector,
    scale: f32,
    content: impl FnOnce(Vector, &Rectangle) -> Option<T>,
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
        (
            p.members * shift(translation - p.translation),
            clip,
            p.viewport,
        )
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
    let anchor = shown.as_ref().map_or_else(
        || viewport.position() + Vector::new(viewport.width + 1.0, viewport.height + 1.0),
        |shown| {
            map.map_point(plane.bounds.position())
                .filter(|at| clip.contains(*at))
                .unwrap_or_else(|| shown.points()[0])
        },
    );
    let translation = anchor - picture.layout_origin;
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
        translation,
        viewport,
        preserves: picture.preserves,
        member_overlay: false,
    };
    let overlay = inside(parent, || {
        let overlay = content(translation, &viewport)?;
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
