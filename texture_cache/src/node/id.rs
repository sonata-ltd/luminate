//! Scene node identities, monotonic generation counters, and canonical hashing.

use std::hash::{Hash, Hasher};

use iced_animate::transform::{Affine, Homography, Matrix3d, Transform};
use iced_core::{Point, Rectangle, Size};

use crate::clip::ClipPolygon;
use crate::context::ContextPlane;
use crate::record::Composite;
use crate::texture_cache::{TextureCache, TextureCacheId};

use super::picture::{Attachment, Picture, VisualEffects};
use super::snapshot::Held;

/// A tile generation (`TileEntry::generation`) no tile has had before.
pub(crate) fn fresh_generation() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Monotonic, never-reused semantic identity of a retained scene [`Node`](super::Node).
/// Replaces raw pointer keys (`Rc::as_ptr`) to eliminate ABA collisions across
/// drops and allocator reuse, and unifies 3D context scope identities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct NodeId(u64);

impl NodeId {
    /// Generates a fresh, never-reused node identity.
    pub(crate) fn fresh() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self(next_node_id(&NEXT))
    }

    /// The raw monotonic integer identifier (for 3D context scope ordering).
    pub(crate) const fn raw(self) -> u64 {
        self.0
    }
}

fn next_node_id(next: &std::sync::atomic::AtomicU64) -> u64 {
    next.try_update(
        std::sync::atomic::Ordering::Relaxed,
        std::sync::atomic::Ordering::Relaxed,
        |next| next.checked_add(1),
    )
    .expect("node identity space exhausted")
}

// --- Zero-allocation canonical hashing ----------------------------------

pub(crate) fn hash_f32(value: f32, hasher: &mut impl Hasher) {
    let bits = if value == 0.0 {
        0.0_f32.to_bits()
    } else if value.is_nan() {
        f32::NAN.to_bits()
    } else {
        value.to_bits()
    };
    hasher.write_u32(bits);
}

pub(crate) fn hash_f64(value: f64, hasher: &mut impl Hasher) {
    let bits = if value == 0.0 {
        0.0_f64.to_bits()
    } else if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    };
    hasher.write_u64(bits);
}

pub(crate) fn hash_point(point: Point, hasher: &mut impl Hasher) {
    hash_f32(point.x, hasher);
    hash_f32(point.y, hasher);
}

pub(crate) fn hash_rect(rect: Rectangle, hasher: &mut impl Hasher) {
    hash_f32(rect.x, hasher);
    hash_f32(rect.y, hasher);
    hash_f32(rect.width, hasher);
    hash_f32(rect.height, hasher);
}

pub(crate) fn hash_opt_rect(rect: Option<Rectangle>, hasher: &mut impl Hasher) {
    match rect {
        Some(rect) => {
            hasher.write_u8(1);
            hash_rect(rect, hasher);
        }
        None => hasher.write_u8(0),
    }
}

/// Hashes corners by their radii: circular corners hash as their one radius
/// twice, so equal shapes hash equal whichever way they were written.
pub(crate) fn hash_corners(corners: iced_animate::Corners, hasher: &mut impl Hasher) {
    for [x, y] in corners.radii() {
        hash_f32(x, hasher);
        hash_f32(y, hasher);
    }
}

pub(crate) fn hash_homography(map: Homography, hasher: &mut impl Hasher) {
    for v in map.to_array() {
        hash_f32(v, hasher);
    }
}

pub(crate) fn hash_matrix3d(map: Matrix3d, hasher: &mut impl Hasher) {
    for v in map.to_array() {
        hash_f32(v, hasher);
    }
}

pub(super) fn hash_transform(transform: Transform, hasher: &mut impl Hasher) {
    hash_matrix3d(transform.to_matrix(), hasher);
}

pub(super) fn hash_clip_polygon(clip: &ClipPolygon, hasher: &mut impl Hasher) {
    let points = clip.points();
    hasher.write_usize(points.len());
    for point in points {
        hash_point(*point, hasher);
    }
}

/// Hashes every function of `list` with every argument (`FilterList::hash_exact`,
/// exhaustive in `iced_animate`: a new function cannot be left out).
pub(super) fn hash_filter_list(list: &iced_animate::filter::FilterList, hasher: &mut impl Hasher) {
    list.hash_exact(hasher);
}

pub(super) fn hash_source_grid(grid: &crate::sampling::SourceGrid, hasher: &mut impl Hasher) {
    hash_point(grid.origin, hasher);
    hash_f32(grid.scale, hasher);
    grid.offset.hash(hasher);
    match &grid.frame {
        Some(frame) => {
            hasher.write_u8(1);
            hash_point(frame.origin, hasher);
            hash_matrix3d(frame.transform, hasher);
        }
        None => hasher.write_u8(0),
    }
}

pub(super) fn hash_snapshot_sampling(
    sampling: &crate::snapshot::Sampling,
    hasher: &mut impl Hasher,
) {
    sampling.filtered.hash(hasher);
    // The pixels' identity, never their address: a freed `Pixels`' address
    // is reused by the next allocation of its size (ABA). A version names
    // what a source's textures hold; the textures name the source.
    sampling.pixels.content_version.hash(hasher);
    for texture in &sampling.pixels.level0 {
        texture.id().hash(hasher);
    }
    match sampling.source_clip {
        Some(clip) => {
            hasher.write_u8(1);
            for v in clip {
                hash_f32(v, hasher);
            }
        }
        None => hasher.write_u8(0),
    }
}

/// Hashes every field of `composite`. Destructured without `..`: a field
/// added to `Composite` is a compile error here until it is hashed (or
/// named as not part of what is drawn).
pub(super) fn hash_composite(composite: &Composite, hasher: &mut impl Hasher) {
    let Composite {
        transform,
        opacity,
        blend,
        quality,
        corners,
        warp,
        warp_frame,
        clip,
        owned,
        cut,
        to_content,
        viewport_clip,
        sample_family,
        sample_grid,
        snapshot,
    } = composite;
    hash_transform(*transform, hasher);
    hash_f32(*opacity, hasher);
    blend.hash(hasher);
    (*quality as u8).hash(hasher);
    hash_corners(*corners, hasher);
    warp.hash_canonical(hasher);
    hash_opt_rect(*warp_frame, hasher);
    match clip {
        Some(clip) => {
            hasher.write_u8(1);
            hash_clip_polygon(clip, hasher);
        }
        None => hasher.write_u8(0),
    }
    match owned {
        Some((owned, whole, scale)) => {
            hasher.write_u8(1);
            for v in owned {
                hash_f32(*v, hasher);
            }
            hash_rect(*whole, hasher);
            hash_f32(*scale, hasher);
        }
        None => hasher.write_u8(0),
    }
    match cut {
        Some(cut) => {
            hasher.write_u8(1);
            cut.hash_canonical(hasher);
        }
        None => hasher.write_u8(0),
    }
    to_content.hash(hasher);
    viewport_clip.hash(hasher);
    sample_family.hash(hasher);
    match sample_grid {
        Some(grid) => {
            hasher.write_u8(1);
            hash_source_grid(grid, hasher);
        }
        None => hasher.write_u8(0),
    }
    match snapshot {
        Some(snapshot) => {
            hasher.write_u8(1);
            hash_snapshot_sampling(snapshot, hasher);
        }
        None => hasher.write_u8(0),
    }
}

/// Hashes every field of `picture`. Destructured without `..`, its effects
/// too: a field added to `Picture` or `VisualEffects` is a compile error
/// here until it is hashed (or named as held elsewhere).
pub(super) fn hash_picture(picture: &Picture, hasher: &mut impl Hasher) {
    let Picture {
        layout_origin,
        geometry,
        content,
        crop,
        composite,
        children,
        perspective,
        preserves,
        grouped,
        backface,
        hidden,
        grown_from,
        effects,
    } = picture;
    hash_point(*layout_origin, hasher);
    geometry.hash_canonical(hasher);
    hash_rect(*content, hasher);
    hash_opt_rect(*crop, hasher);
    hash_composite(composite, hasher);
    hash_matrix3d(*children, hasher);
    match perspective {
        Some(p) => {
            hasher.write_u8(1);
            hash_matrix3d(*p, hasher);
        }
        None => hasher.write_u8(0),
    }
    preserves.hash(hasher);
    grouped.hash(hasher);
    (*backface as u8).hash(hasher);
    hidden.hash(hasher);
    hash_opt_rect(*grown_from, hasher);
    hash_effects(effects, hasher);
}

/// Hashes the effects a picture's composite does not already carry.
pub(crate) fn hash_effects(effects: &VisualEffects, hasher: &mut impl Hasher) {
    let VisualEffects {
        filter,
        backdrop,
        box_shadow,
        text_shadow,
        isolation,
        clip_path,
        mask,
        ink_overflow,
        // Carried by the picture's composite (hashed with it); the morph
        // by its crop.
        blend: _,
        corners: _,
        warp: _,
        morph: _,
        opacity: _,
    } = effects;
    hash_filter_list(filter, hasher);
    match backdrop {
        Some((list, backdrop)) => {
            hasher.write_u8(1);
            hash_filter_list(list, hasher);
            backdrop.hash_canonical(hasher);
        }
        None => hasher.write_u8(0),
    }
    box_shadow.hash_exact(hasher);
    text_shadow.hash_exact(hasher);
    isolation.hash(hasher);
    clip_path.hash_exact(hasher);
    mask.hash_exact(hasher);
    ink_overflow.hash_exact(hasher);
}

pub(super) fn hash_opt_picture(picture: Option<&Picture>, hasher: &mut impl Hasher) {
    match picture {
        Some(picture) => {
            hasher.write_u8(1);
            hash_picture(picture, hasher);
        }
        None => hasher.write_u8(0),
    }
}

pub(super) fn hash_attachment(attachment: Attachment, hasher: &mut impl Hasher) {
    for v in Affine::from(attachment.relative).to_array() {
        hash_f32(v, hasher);
    }
    hash_opt_rect(attachment.clip, hasher);
}

pub(super) fn hash_entry_placement(
    to_device: Homography,
    space: Option<(TextureCacheId, Size<u32>)>,
    hasher: &mut impl Hasher,
) {
    hash_homography(to_device, hasher);
    space
        .map(|(id, size)| (id, size.width, size.height))
        .hash(hasher);
}

pub(super) fn hash_held(held: &Held, hasher: &mut impl Hasher) {
    hash_rect(held.extent, hasher);
    hash_point(held.layout_origin, hasher);
    hash_f32(held.scale, hasher);
    hash_f32(held.window_scale, hasher);
    held.parts.len().hash(hasher);
    for part in &held.parts {
        hash_rect(part.rect, hasher);
        (part.size.width, part.size.height).hash(hasher);
        match part.own {
            Some(own) => {
                hasher.write_u8(1);
                for v in own {
                    hash_f32(v, hasher);
                }
            }
            None => hasher.write_u8(0),
        }
        part.grid.hash(hasher);
    }
    hash_homography(held.to_root, hasher);
    held.stamp.hash(hasher);
    held.placed.hash(hasher);
    held.source_frame.hash(hasher);
}

pub(super) fn hash_glass_plane(glass: &crate::glass_graph::GlassPlane, hasher: &mut impl Hasher) {
    glass.identity.hash(hasher);
    glass.root.hash(hasher);
    glass.source.id().hash(hasher);
    glass.picture.as_ref().map(TextureCache::id).hash(hasher);
    glass.picture_version.hash(hasher);
    hash_f32(glass.frost.radius, hasher);
    hash_filter_list(&glass.frost.filter, hasher);
    glass.mirror.hash(hasher);
}

pub(super) fn hash_context_plane_sampling(plane: &ContextPlane, hasher: &mut impl Hasher) {
    plane.sample_family.hash(hasher);
    match &plane.sample_grid {
        Some(grid) => {
            hasher.write_u8(1);
            hash_source_grid(grid, hasher);
        }
        None => hasher.write_u8(0),
    }
    match plane.sample_owned {
        Some(owned) => {
            hasher.write_u8(1);
            for v in owned {
                hash_f32(v, hasher);
            }
        }
        None => hasher.write_u8(0),
    }
    match &plane.snapshot {
        Some(snapshot) => {
            hasher.write_u8(1);
            hash_snapshot_sampling(snapshot, hasher);
        }
        None => hasher.write_u8(0),
    }
    match &plane.sample_read {
        Some(read) => {
            hasher.write_u8(1);
            read.hash_canonical(hasher);
        }
        None => hasher.write_u8(0),
    }
    plane.sample_only.hash(hasher);
}

pub(super) fn hash_context_plane(plane: &ContextPlane, hasher: &mut impl Hasher) {
    plane.cache.id().hash(hasher);
    hash_rect(plane.bounds, hasher);
    hash_rect(plane.content, hasher);
    hash_matrix3d(plane.transform, hasher);
    (plane.backface as u8).hash(hasher);
    hash_f32(plane.opacity, hasher);
    hash_corners(plane.corners, hasher);
    (plane.filter as u8).hash(hasher);
    match &plane.clip {
        Some(clip) => {
            hasher.write_u8(1);
            hash_clip_polygon(clip, hasher);
        }
        None => hasher.write_u8(0),
    }
    hash_opt_rect(plane.shape, hasher);
    match plane.window {
        Some((rect, scale)) => {
            hasher.write_u8(1);
            hash_rect(rect, hasher);
            hash_f32(scale, hasher);
        }
        None => hasher.write_u8(0),
    }
    hash_context_plane_sampling(plane, hasher);
    match &plane.warp {
        Some(warp) => {
            hasher.write_u8(1);
            warp.hash_canonical(hasher);
        }
        None => hasher.write_u8(0),
    }
    match &plane.piece {
        Some(points) => {
            hasher.write_u8(1);
            points.len().hash(hasher);
            for point in points {
                hash_point(*point, hasher);
            }
        }
        None => hasher.write_u8(0),
    }
    hash_opt_rect(plane.hit, hasher);
    for v in plane.hit_radii.as_flattened() {
        hash_f32(*v, hasher);
    }
    match plane.support {
        Some(support) => {
            hasher.write_u8(1);
            hash_matrix3d(support, hasher);
        }
        None => hasher.write_u8(0),
    }
    plane.nested_order.len().hash(hasher);
    for (scope, matrix) in &plane.nested_order {
        scope.hash(hasher);
        hash_matrix3d(*matrix, hasher);
    }
    plane.block.hash(hasher);
    match plane.op {
        crate::glass_graph::RunOp::Over => hasher.write_u8(0),
        crate::glass_graph::RunOp::Replace { opacity, blend } => {
            hasher.write_u8(1);
            hash_f32(opacity, hasher);
            blend.hash(hasher);
        }
        crate::glass_graph::RunOp::Blend { mode } => {
            hasher.write_u8(2);
            mode.hash(hasher);
        }
    }
    match &plane.glass {
        Some(glass) => {
            hasher.write_u8(1);
            hash_glass_plane(glass, hasher);
        }
        None => hasher.write_u8(0),
    }
}

pub(super) fn hash_texel_rect(rect: crate::effect::TexelRect, hasher: &mut impl Hasher) {
    (rect.x0, rect.y0, rect.x1, rect.y1).hash(hasher);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::Node;

    #[test]
    fn shared_cache_nodes_have_distinct_ids_and_exhaustion_never_wraps() {
        let cache = TextureCache::new();
        let first = Node::new(cache.clone());
        let id = first.id;
        drop(first);
        let second = Node::new(cache);
        assert_ne!(id, second.id);
        let next = std::sync::atomic::AtomicU64::new(u64::MAX - 1);
        assert_eq!(next_node_id(&next), u64::MAX - 1);
        assert!(std::panic::catch_unwind(|| next_node_id(&next)).is_err());
        assert_eq!(next.load(std::sync::atomic::Ordering::Relaxed), u64::MAX);
    }
}
