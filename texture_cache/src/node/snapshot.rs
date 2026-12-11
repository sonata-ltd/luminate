//! Source-owned snapshot capture (`take_layer`, `take_context`), multipart
//! snapshot partitioning, frame-boundary publication, and feedback fixed-point
//! comparison.

use std::rc::Rc;

use iced_animate::transform::{Homography, Matrix3d, Transform};
use iced_core::{Point, Rectangle, Size, Vector};

use crate::clip::ClipPolygon;
use crate::context::ContextPlane;
use crate::filter::FilterQuality;
use crate::record::{Composite, Record, SnapshotRenderer};
use crate::texture_cache::{TextureCache, TextureCacheId};

use super::frame::{capturing, frame, pushed, scoped};
use super::{
    Damage, Node, Picture, RUNTIMES, ReadInstance, Reader, Registry, Shared, SnapshotVersion,
    SourceHeld, SourceRead, Strategy, TileKey, TiledSource, as_last_drawn, backdrop_source_stamp,
    clipped, context_entry, context_pieces, draw_own_plane, drawn_elsewhere, ensure_runtime,
    find_layer, footprint, hash_attachment, hash_clip_polygon, hash_context_plane,
    hash_entry_placement, hash_opt_picture, hash_picture, is_backdrop_root, is_closing,
    layer_entry, lock, matrix_of, matrix_of_homography, member_frame, note_foreign, overflowing,
    prefix_stamp, prune_runtimes, reader_layer, registry_of, release_closing, render, resolve,
    shared_id, then, tile_generations, to_root, total_records,
};

/// Runs `f` as one more backdrop capture being drawn (`Behind::draw`): a
/// pane over a named source drawn inside keeps its backdrop as it was last
/// drawn.
pub(super) fn with_capturing<R>(f: impl FnOnce() -> R) -> R {
    scoped(|frame| &frame.capturing, capturing() + 1, f)
}

/// From `map`'s domain (a space whose map into the renderer's current one
/// is `map`) to the window's logical pixels, this frame: through the
/// current transformation, then, inside a recording, through its owner's
/// placement (`Frame::placements`); a recording no owner placed (or placed by
/// earlier code) through where its texture was last composited
/// ([`resolve`]). `None` when a map collapses or nothing placed it.
pub(crate) fn to_window<R: SnapshotRenderer>(renderer: &R, map: Homography) -> Option<Homography> {
    use iced_animate::transform::Affine;
    let here = Homography::from(Affine::from(renderer.transformation())) * map;
    let Some(space) = renderer.recording() else {
        return Some(here);
    };
    let placed = frame(|frame| {
        frame
            .placements
            .borrow()
            .iter()
            .rev()
            .find(|(id, _)| *id == space.0)
            .map(|(_, placed)| *placed)
    });
    if let Some(placed) = placed {
        return Some(placed * here);
    }
    let scale = renderer.scale_factor();
    let in_texels = in_own_pixels(
        renderer,
        Homography::from(Affine::with_scale(scale, scale)) * here,
    );
    resolve(renderer, in_texels, Some(space))
}

/// Runs `f` with `cache`'s recording placed at `placed` (see
/// `Frame::placements`); `None` places nothing.
pub(super) fn placing<T>(
    cache: &TextureCache,
    placed: Option<Homography>,
    f: impl FnOnce() -> T,
) -> T {
    match placed {
        Some(placed) => pushed(|frame| &frame.placements, (cache.id(), placed), f),
        None => f(),
    }
}

/// Where a recording an owner composites under `drawn` (from the owner's
/// layout space into its current one) lies this frame: the map from the
/// drawing's space inside it to the window's logical pixels, for
/// [`record_window`]'s `placed`. Its bits, hashed, are what a recording
/// holding a snapshot reader is kept by (`reads_placed`): moved, it is
/// recorded again.
pub(super) fn owner_placement<R: SnapshotRenderer>(
    renderer: &R,
    drawn: &Composite,
) -> Option<Homography> {
    to_window(renderer, drawn.transform.flatten())
}

/// Whether anything `node` draws reads a named source through its
/// placement (a `Backdrop::of` reader, itself or a member's, at any
/// depth): a recording holding it depends on where it is composited.
pub(super) fn reads_placed(node: &Node) -> bool {
    let has_named = |n: &Node| {
        n.picture.get().is_some_and(|picture| {
            picture
                .effects
                .backdrop
                .as_ref()
                .is_some_and(|(_, b)| b.source().is_some())
        })
    };
    if has_named(node) {
        return true;
    }
    let mut stack: Vec<Rc<Node>> = node.members.borrow().iter().rev().cloned().collect();
    while let Some(member) = stack.pop() {
        if has_named(&member) {
            return true;
        }
        let members = member.members.borrow();
        stack.extend(members.iter().rev().cloned());
    }
    false
}

/// The bits of `placed`, hashed, when `node`'s recording depends on them.
pub(super) fn placed_stamp(node: &Node, placed: Option<Homography>) -> u64 {
    use std::hash::{Hash, Hasher};
    if !reads_placed(node) {
        return 0;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    placed
        .map(|placed| placed.to_array().map(f32::to_bits))
        .hash(&mut hasher);
    hasher.finish()
}

/// `to_grid`, a map into the device grid the renderer's drawing computes
/// in, carried into the pixels of the texture it records into: less the
/// texture's whole-pixel place in that grid (`record_in_grid`), so that a
/// map noted inside a window of a logical target is in that window's own
/// pixels, as [`resolve`] reads it.
pub(super) fn in_own_pixels<R: SnapshotRenderer>(renderer: &R, to_grid: Homography) -> Homography {
    let (x, y) = renderer.recording_grid();
    if (x, y) == (0, 0) {
        return to_grid;
    }
    #[allow(clippy::cast_precision_loss)] // whole texels within `2^24`
    let shift = Homography::from(iced_animate::transform::Affine::with_translation(
        Vector::new(-(x as f32), -(y as f32)),
    ));
    shift * to_grid
}

/// Paints a named source's own plane for [`render_source`], applying any
/// `text_shadow` over the recorded own plane before compositing.
#[allow(clippy::too_many_lines)]
fn draw_source_own_plane<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: Composite,
    viewport: Rectangle,
) {
    if !picture.effects.has_text_shadow() {
        draw_own_plane(node, picture, renderer, Some(drawn), viewport);
        return;
    }
    let strategy = node.lifecycle_state.strategy.get();
    let tiled = strategy == Strategy::Tiled;
    let cache_bounds = picture.geometry.cache_bounds;
    let scale = picture.geometry.texture_scale;
    let warp_frame = drawn.warp_frame(picture.content);
    let mut unwarped = Composite::new(drawn.quality);
    unwarped.sample_family = drawn.sample_family;
    let mut final_composite = drawn.clone().corners(iced_animate::Corners::ZERO);
    if final_composite.warp.is_live() {
        final_composite.warp_frame = Some(warp_frame);
    }

    if !tiled {
        let ready =
            strategy != Strategy::Live || super::render::record_list(node, picture, renderer);
        if ready
            && let Some((shadowed, shadowed_bounds)) = super::render::prepare_surface_text_shadow(
                node,
                picture,
                renderer,
                &node.own.borrow().clone(),
                cache_bounds,
                picture.effects.has_corners(),
                node.filtered_version(),
            )
        {
            renderer.draw_cached_in_viewport(
                &shadowed,
                shadowed_bounds,
                shadowed_bounds,
                viewport,
                final_composite,
            );
            return;
        }
        draw_own_plane(node, picture, renderer, Some(drawn), viewport);
        return;
    }

    let shadow_bounds = picture
        .effects
        .text_shadow_outset()
        .expand_rect(cache_bounds);
    let origin = cache_bounds.position();
    let sx0 = ((shadow_bounds.x - origin.x) * scale).floor() as i64;
    let sy0 = ((shadow_bounds.y - origin.y) * scale).floor() as i64;
    let sx1 = ((shadow_bounds.x + shadow_bounds.width - origin.x) * scale).ceil() as i64;
    let sy1 = ((shadow_bounds.y + shadow_bounds.height - origin.y) * scale).ceil() as i64;
    let snapped_shadow_bounds = Rectangle {
        x: origin.x + sx0 as f32 / scale,
        y: origin.y + sy0 as f32 / scale,
        width: (sx1 - sx0).max(1) as f32 / scale,
        height: (sy1 - sy0).max(1) as f32 / scale,
    };
    let target = if drawn.warp.is_live() {
        let content_stamp = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            node.tile_state.version.get().hash(&mut hasher);
            tile_generations(node, None).hash(&mut hasher);
            hasher.finish()
        };
        if let Some((shadowed, shadowed_bounds)) =
            super::render::prepare_recorded_surface_text_shadow(
                node,
                picture,
                renderer,
                cache_bounds,
                picture.effects.has_corners(),
                content_stamp,
                None,
                |r| {
                    super::render::draw_own_plane_checked(
                        node,
                        picture,
                        r,
                        Some(unwarped.clone()),
                        cache_bounds,
                    )
                },
            )
        {
            renderer.draw_cached_in_viewport(
                &shadowed,
                shadowed_bounds,
                shadowed_bounds,
                viewport,
                final_composite,
            );
            return;
        }
        match drawn.warp.inverse_demand_bounds(warp_frame, viewport) {
            crate::warp::InverseDemand::Bounds([x0, y0, x1, y1]) => {
                let Some(rect) = Rectangle {
                    x: x0 as f32,
                    y: y0 as f32,
                    width: (x1 - x0) as f32,
                    height: (y1 - y0) as f32,
                }
                .intersection(&shadow_bounds) else {
                    return;
                };
                rect
            }
            crate::warp::InverseDemand::Empty => return,
            crate::warp::InverseDemand::Unbounded => shadow_bounds,
        }
    } else {
        let Some(rect) = viewport.intersection(&shadow_bounds) else {
            return;
        };
        rect
    };

    let tx0 = (((target.x - origin.x) * scale).floor() as i64).clamp(sx0, sx1);
    let ty0 = (((target.y - origin.y) * scale).floor() as i64).clamp(sy0, sy1);
    let tx1 = (((target.x + target.width - origin.x) * scale).ceil() as i64).clamp(tx0, sx1);
    let ty1 = (((target.y + target.height - origin.y) * scale).ceil() as i64).clamp(ty0, sy1);
    let snapped_target = Rectangle {
        x: origin.x + tx0 as f32 / scale,
        y: origin.y + ty0 as f32 / scale,
        width: (tx1 - tx0).max(1) as f32 / scale,
        height: (ty1 - ty0).max(1) as f32 / scale,
    };

    if let Some((shadowed, shadowed_bounds)) = super::render::prepare_windowed_text_shadow(
        node,
        picture,
        renderer,
        snapped_target,
        scale,
        origin,
        picture.effects.has_corners(),
        None,
        |r, input_rect| {
            draw_own_plane(node, picture, r, Some(unwarped.clone()), input_rect);
        },
    ) {
        let mut composite = final_composite;
        let content = if composite.warp.is_live() {
            let owned = [
                shadowed_bounds.x,
                shadowed_bounds.y,
                shadowed_bounds.x + shadowed_bounds.width,
                shadowed_bounds.y + shadowed_bounds.height,
            ];
            composite = composite.owned(Some((owned, snapped_shadow_bounds, scale)));
            snapped_shadow_bounds
        } else {
            shadowed_bounds
        };
        renderer.draw_cached_in_viewport(&shadowed, shadowed_bounds, content, viewport, composite);
        return;
    }

    // Target + text_shadow input exceeded one texture (e.g. a wide tiled source
    // under `force_tiles` or a live warp): subdivide `target` on the layer's
    // texel grid into bounded overlapping chunks with disjoint ownership.
    let gutter = 2_i64;

    let mut chunk_texels = 512_i64;
    while chunk_texels >= 16 {
        let mut prepared_chunks = Vec::new();
        let mut ok = true;
        let mut cy = ty0;
        while cy < ty1 && ok {
            let cy1 = (cy + chunk_texels).min(ty1);
            let mut cx = tx0;
            while cx < tx1 && ok {
                let cx1 = (cx + chunk_texels).min(tx1);
                let gx0 = (cx - gutter).max(sx0);
                let gy0 = (cy - gutter).max(sy0);
                let gx1 = (cx1 + gutter).min(sx1);
                let gy1 = (cy1 + gutter).min(sy1);
                let chunk_rect = Rectangle {
                    x: origin.x + gx0 as f32 / scale,
                    y: origin.y + gy0 as f32 / scale,
                    width: (gx1 - gx0).max(1) as f32 / scale,
                    height: (gy1 - gy0).max(1) as f32 / scale,
                };
                let owned = [
                    origin.x + cx as f32 / scale,
                    origin.y + cy as f32 / scale,
                    origin.x + cx1 as f32 / scale,
                    origin.y + cy1 as f32 / scale,
                ];
                let chunk_content = TextureCache::new();
                let chunk_target = TextureCache::new();
                if let Some((tex, bounds)) = super::render::prepare_windowed_text_shadow_into(
                    picture,
                    renderer,
                    chunk_rect,
                    scale,
                    origin,
                    picture.effects.has_corners(),
                    None,
                    &chunk_content,
                    &chunk_target,
                    |r, input_rect| {
                        draw_own_plane(node, picture, r, Some(unwarped.clone()), input_rect);
                    },
                ) {
                    prepared_chunks.push((tex, bounds, owned));
                } else {
                    ok = false;
                }
                cx = cx1;
            }
            cy = cy1;
        }
        if ok && !prepared_chunks.is_empty() {
            let chunk_family = crate::sampling::fresh_family();
            for (tex, bounds, owned) in prepared_chunks {
                let mut composite = final_composite.clone();
                composite.sample_family = chunk_family;
                composite = composite.owned(Some((owned, snapped_shadow_bounds, scale)));
                renderer.draw_cached_in_viewport(
                    &tex,
                    bounds,
                    snapped_shadow_bounds,
                    viewport,
                    composite,
                );
            }
            return;
        }
        chunk_texels /= 2;
    }

    draw_own_plane(node, picture, renderer, Some(drawn), viewport);
}

/// Draws a named source's layer as a backdrop root is drawn behind its
/// panes (`render_prefix`'s root): its own outer box shadows, its own plane
/// (with any text shadows applied), all its members, and its own inset box
/// shadows, in its parent's layout space carried by `map`.
pub(super) fn render_source<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    map: Matrix3d,
    viewport: Rectangle,
    elements: Option<&Elements>,
) {
    let Some(picture) = node.picture.get() else {
        return;
    };
    if picture.hidden {
        return;
    }
    if picture.effects.has_clip_or_mask() {
        let mut source_picture = picture.clone();
        source_picture.effects.backdrop = None;
        let mut own = source_picture
            .composite
            .clone()
            .opacity(1.0)
            .blend(iced_animate::compositing::BlendMode::Normal);
        own.sample_family = crate::sampling::fresh_family();
        let to_own = map * own.transform.to_matrix();
        let drawn = own.transform(Transform::from(to_own)).clip(None);
        let members = node.members.borrow().clone();
        if super::render::draw_filtered(node, &source_picture, renderer, &drawn, viewport, &members)
        {
            return;
        }
    }
    if picture.effects.has_outer_box_shadow() {
        let outer = crate::shadow_paint::ShadowPaint::new(
            picture.effects.box_shadow.clone(),
            picture.geometry.content_bounds,
            crate::shadow_paint::ShadowMode::Outer,
        )
        .with_corners(picture.effects.corners)
        .with_clip(viewport);
        renderer.with_layer(viewport, |r| {
            r.draw_box_shadow(&outer, &node.shadow_state.outer);
        });
    }
    let mut own = picture
        .composite
        .clone()
        .opacity(1.0)
        .blend(iced_animate::compositing::BlendMode::Normal);
    // A snapshot part reads the source's own tiles as one picture.
    own.sample_family = crate::sampling::fresh_family();
    let to_own = map * own.transform.to_matrix();
    let drawn = own.transform(Transform::from(to_own)).clip(None);
    draw_source_own_plane(node, &picture, renderer, drawn, viewport);
    let carried = map * picture.children;
    let members = node.members.borrow().clone();
    // A snapshot part used to visit every retained member, even when only
    // one small member damaged one part. That made each dirty COW tile cost
    // almost a whole-source replay. Cull only when the entire source
    // is independently drawn and affine, and this member's exact retained
    // footprint misses the part. Requiring the whole source prevents an
    // earlier ordinary sibling being removed when a later Root/backdrop
    // sibling reads it. Context sample witnesses, backdrop/root reads,
    // filters and projective subtrees deliberately keep the conservative
    // full traversal.
    let spatial = map.flatten().to_affine().is_some()
        && independently_spatial(node)
        && elements.is_some_and(|elements| {
            elements.members.len() == members.len()
                && elements
                    .members
                    .iter()
                    .zip(&members)
                    .all(|((identity, _, _), member)| *identity == member.id.raw())
        });
    for (index, member) in members.iter().enumerate() {
        if spatial
            && elements
                .is_some_and(|elements| !damage_reaches(&elements.members[index].1, viewport))
        {
            continue;
        }
        crate::diagnostics::add(|local| &local.snapshot_member_draws, 1);
        if let Some((to_member, member_clip)) =
            member_frame(member, carried, picture.perspective, None)
        {
            render(
                member,
                renderer,
                Some(to_member),
                None,
                member_clip.as_ref(),
                viewport,
            );
        }
    }
    if picture.effects.has_inset_box_shadow() {
        let inset = crate::shadow_paint::ShadowPaint::new(
            picture.effects.box_shadow.clone(),
            picture.geometry.content_bounds,
            crate::shadow_paint::ShadowMode::Inset,
        )
        .with_corners(picture.effects.corners)
        .with_clip(viewport);
        renderer.with_layer(viewport, |r| {
            r.draw_box_shadow(&inset, &node.shadow_state.inset);
        });
    }
}

/// Whether a retained subtree can affect only its conservative painted
/// footprint. This is intentionally narrower than what the geometry engine
/// can sometimes prove: spatial culling must not discard a backdrop
/// dependency, a sampling-only witness, filter support, or projective
/// content merely because it paints outside the part being recorded.
pub(super) fn independently_spatial(node: &Node) -> bool {
    let Some(picture) = node.picture.get() else {
        return false;
    };
    if picture.preserves
        || picture.perspective.is_some()
        || picture.effects.backdrop.is_some()
        || !picture.effects.filter.is_identity()
        || !picture.effects.blend.is_normal()
        || picture.effects.has_clip_or_mask()
        || picture.effects.has_text_shadow()
        || !matches!(picture.composite.warp, crate::warp::Warp::None)
        || picture
            .composite
            .transform
            .to_matrix()
            .flatten()
            .to_affine()
            .is_none()
        || picture.children.flatten().to_affine().is_none()
    {
        return false;
    }
    node.members
        .borrow()
        .iter()
        .all(|member| independently_spatial(member))
}

/// Whether a conservative retained footprint can contribute to `viewport`.
/// Half-open rectangles agree with snapshot part ownership; gutters are
/// already part of the viewport handed to `render_source`.
pub(super) fn damage_reaches(damage: &Damage, viewport: Rectangle) -> bool {
    match damage {
        Damage::Whole => true,
        Damage::None => false,
        Damage::Regions(regions) => regions.iter().any(|region| {
            region.x < viewport.x + viewport.width
                && viewport.x < region.x + region.width
                && region.y < viewport.y + viewport.height
                && viewport.y < region.y + region.height
        }),
    }
}

/// Whether `pane`'s read of the named source `source` is feedback: the
/// source's picture holds the pane — it is the pane's own texture or an
/// ancestor's — or holds a pane over a named source whose picture does, at
/// any remove (A reads B while B reads A). Decided from the scene, not
/// from the order it is drawn in, so every read of one frame decides alike.
pub(super) fn is_feedback(pane: &Node, source: TextureCacheId) -> bool {
    let mut holders = std::collections::HashSet::new();
    let _ = holders.insert(pane.own.borrow().id());
    let mut ancestor = pane.parent();
    let mut outermost = None;
    while let Some(layer) = ancestor {
        let _ = holders.insert(layer.own.borrow().id());
        ancestor = layer.parent();
        outermost = Some(layer);
    }
    // A layer of the pane's own scene is found in it, drawn yet or not;
    // one of another scene where it was drawn.
    let lookup = |id: TextureCacheId| {
        let in_scene = match &outermost {
            Some(top) => find_layer(top, id),
            None => pane
                .members
                .borrow()
                .iter()
                .find_map(|member| find_layer(member, id)),
        };
        in_scene.or_else(|| {
            reader_layer(pane.lifecycle_state.drawn_by.get(), id)
                .and_then(|entry| entry.node.upgrade())
        })
    };
    let mut seen = std::collections::HashSet::new();
    let mut sources = vec![source];
    while let Some(id) = sources.pop() {
        if holders.contains(&id) {
            return true;
        }
        if !seen.insert(id) {
            continue;
        }
        let Some(node) = lookup(id) else {
            continue;
        };
        let mut layers = vec![node];
        while let Some(layer) = layers.pop() {
            if let Some(picture) = layer.picture.get()
                && let Some((_, backdrop)) = &picture.effects.backdrop
                && let Some(named) = backdrop.source()
            {
                sources.push(named.id());
            }
            layers.extend(layer.members.borrow().iter().cloned());
        }
    }
    false
}

/// Logical margin added around a reader's filter input rectangle so
/// reconstruction kernels (Catmull-Rom's 2-texel radius, bilinear rounding,
/// and fractional pixel snap) never read past captured snapshot parts.
const DEMAND_MARGIN: f32 = 4.0;

/// Maximum side (in texels) for capturing a snapshot as a single whole texture
/// under [`crate::diagnostics::SnapshotTiling::Auto`]. Larger sources are
/// partitioned into [`SNAPSHOT_TILE`] tiles and culled to active readers'
/// required regions.
pub(super) const SNAPSHOT_WHOLE_MAX_SIDE: u32 = 2064;

/// Maximum RGBA8 bytes for capturing a snapshot as a single whole texture
/// under [`crate::diagnostics::SnapshotTiling::Auto`] (fits `2052 × 2052 × 4`
/// ≈ 16.06 MiB while partitioning larger/scrolling sources).
pub(super) const SNAPSHOT_WHOLE_MAX_BYTES: u64 = 18 * 1024 * 1024;

/// Default hard aggregate RGBA8 byte budget across all retained snapshot parts
/// in one [`crate::SnapshotStore`] (128 MiB).
pub(crate) const MAX_SNAPSHOT_BYTES: u64 = 128 * 1024 * 1024;

/// RGBA8 byte size of a texture of `size` texels.
pub(crate) fn rgba_bytes(size: Size<u32>) -> u64 {
    u64::from(size.width)
        .saturating_mul(u64::from(size.height))
        .saturating_mul(4)
}

/// RGBA8 byte size of a single snapshot [`Part`].
pub(super) fn part_bytes(part: &Part) -> u64 {
    rgba_bytes(part.size)
}

/// Total RGBA8 bytes across all parts of a published snapshot [`Held`].
pub(super) fn held_bytes(held: &Held) -> u64 {
    held.parts
        .iter()
        .fold(0_u64, |acc, part| acc.saturating_add(part_bytes(part)))
}

/// Active aggregate RGBA8 snapshot byte budget for this thread.
pub(crate) fn snapshot_budget_bytes() -> u64 {
    crate::diagnostics::settings()
        .max_snapshot_bytes
        .unwrap_or(MAX_SNAPSHOT_BYTES)
}

/// Normalises a positive finite `f32` scale/ratio for deterministic bit
/// equality in [`DemandRegion`], mapping non-positive or non-finite values to
/// `+0.0`.
fn normalize_positive(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

/// Local Jacobian scale `max(‖∇u‖, ‖∇v‖)` of `map` at `at`, matching
/// [`crate::snapshot::mip_level_for_read`].
fn homography_jacobian_scale(map: Homography, at: Point) -> f32 {
    let mat = map.to_array();
    let px = f64::from(at.x);
    let py = f64::from(at.y);
    let num_u = f64::from(mat[0]) * px + f64::from(mat[1]) * py + f64::from(mat[2]);
    let num_v = f64::from(mat[3]) * px + f64::from(mat[4]) * py + f64::from(mat[5]);
    let denom = f64::from(mat[6]) * px + f64::from(mat[7]) * py + f64::from(mat[8]);
    if !denom.is_finite() || denom.abs() <= 1e-12 {
        return 0.0;
    }
    let inv_w2 = 1.0 / (denom * denom);
    let ux = (f64::from(mat[0]) * denom - num_u * f64::from(mat[6])) * inv_w2;
    let uy = (f64::from(mat[1]) * denom - num_u * f64::from(mat[7])) * inv_w2;
    let vx = (f64::from(mat[3]) * denom - num_v * f64::from(mat[6])) * inv_w2;
    let vy = (f64::from(mat[4]) * denom - num_v * f64::from(mat[7])) * inv_w2;
    let scale = ux.hypot(uy).max(vx.hypot(vy));
    if scale.is_finite() {
        #[allow(clippy::cast_possible_truncation)]
        {
            scale as f32
        }
    } else {
        0.0
    }
}

/// The region of a named source that a single reader requires, expressed in a
/// coordinate space the publisher can map into source layout coordinates at
/// its frame boundary.
#[derive(Debug, Clone, Copy)]
pub(crate) enum DemandRegion {
    /// Whole source (unbounded): used when a reader has no bounded placement
    /// yet, uses a warp, has a projective transform crossing the eye plane, or
    /// explicitly requires the full source.
    Whole,
    /// A rectangle in the publishing window's logical coordinates
    /// (`SourceMapping::AsDrawn`), paired with the reader window's device scale
    /// (`0.0` falls back to the publisher's `window_scale`).
    WindowLogical {
        rect: Rectangle,
        reader_window_scale: f32,
    },
    /// A rectangle in the publishing window's physical coordinates
    /// (`SourceMapping::Desktop`).
    WindowPhysical(Rectangle),
    /// A rectangle in the source's authored layout-origin-relative space `S`
    /// (`SourceMapping::Explicit`), paired with the local reader-to-source
    /// Jacobian scale in source layout units per reader device pixel.
    SourceLocal {
        rect: Rectangle,
        units_per_pixel: f32,
    },
}

impl PartialEq for DemandRegion {
    fn eq(&self, other: &Self) -> bool {
        let bits = |rect: Rectangle| {
            [
                rect.x.to_bits(),
                rect.y.to_bits(),
                rect.width.to_bits(),
                rect.height.to_bits(),
            ]
        };
        match (*self, *other) {
            (Self::Whole, Self::Whole) => true,
            (
                Self::WindowLogical {
                    rect: a,
                    reader_window_scale: sa,
                },
                Self::WindowLogical {
                    rect: b,
                    reader_window_scale: sb,
                },
            )
            | (
                Self::SourceLocal {
                    rect: a,
                    units_per_pixel: sa,
                },
                Self::SourceLocal {
                    rect: b,
                    units_per_pixel: sb,
                },
            ) => bits(a) == bits(b) && sa.to_bits() == sb.to_bits(),
            (Self::WindowPhysical(a), Self::WindowPhysical(b)) => bits(a) == bits(b),
            _ => false,
        }
    }
}

impl Eq for DemandRegion {}

impl DemandRegion {
    #[cfg(test)]
    pub(crate) fn window_logical(rect: Rectangle) -> Self {
        Self::window_logical_scaled(rect, 0.0)
    }

    pub(crate) fn window_logical_scaled(rect: Rectangle, reader_window_scale: f32) -> Self {
        if crate::geometry::is_finite(rect) {
            Self::WindowLogical {
                rect,
                reader_window_scale: normalize_positive(reader_window_scale),
            }
        } else {
            Self::Whole
        }
    }

    pub(crate) fn window_physical(rect: Rectangle) -> Self {
        if crate::geometry::is_finite(rect) {
            Self::WindowPhysical(rect)
        } else {
            Self::Whole
        }
    }

    #[cfg(test)]
    pub(crate) fn source_local(rect: Rectangle) -> Self {
        Self::source_local_scaled(rect, 1.0)
    }

    pub(crate) fn source_local_scaled(rect: Rectangle, units_per_pixel: f32) -> Self {
        if crate::geometry::is_finite(rect) {
            Self::SourceLocal {
                rect,
                units_per_pixel: normalize_positive(units_per_pixel),
            }
        } else {
            Self::Whole
        }
    }

    /// Computes the source-layout units per reader device pixel for an
    /// explicit [`crate::effect::Mapping`].
    fn explicit_units_per_pixel(
        explicit: crate::effect::Mapping,
        pane_bounds: Rectangle,
        input_rect: Rectangle,
        anchor_rect: Rectangle,
        pane_to_window: Option<Homography>,
        reader_window_scale: f32,
    ) -> f32 {
        use crate::effect::Anchor;
        let reader_scale = normalize_positive(reader_window_scale);
        let inv_reader_scale = if reader_scale > 0.0 {
            1.0 / reader_scale
        } else {
            1.0
        };
        match explicit.anchor() {
            Anchor::Pane => {
                let anchor_to_source = explicit.reader_to_source();
                let pane_to_source = anchor_to_source
                    * Homography::from(iced_animate::transform::Affine::with_translation(
                        Vector::new(-pane_bounds.x, -pane_bounds.y),
                    ));
                if let Some(to_window) = pane_to_window
                    && let Some(from_window) = to_window.inverse()
                    && let Some(win_center) = to_window.map_point(input_rect.center())
                {
                    homography_jacobian_scale(pane_to_source * from_window, win_center)
                        * inv_reader_scale
                } else {
                    homography_jacobian_scale(anchor_to_source, anchor_rect.center())
                        * inv_reader_scale
                }
            }
            Anchor::Window => {
                homography_jacobian_scale(explicit.reader_to_source(), anchor_rect.center())
                    * inv_reader_scale
            }
        }
    }

    /// Computes the bounded source demand of a reader pane whose filter reads
    /// `input_rect` in the pane's layout space.
    pub(crate) fn for_reader(
        mapping: crate::effect::SourceMapping,
        pane_bounds: Rectangle,
        input_rect: Rectangle,
        pane_to_window: Option<Homography>,
        reader_window_scale: f32,
    ) -> Self {
        use crate::effect::{Anchor, SourceMapping};
        if !crate::geometry::is_finite(pane_bounds) || !crate::geometry::is_finite(input_rect) {
            return Self::Whole;
        }
        let padded = input_rect.expand(DEMAND_MARGIN);
        match mapping {
            SourceMapping::AsDrawn => {
                let Some(to_window) = pane_to_window else {
                    return Self::Whole;
                };
                let Some(mapped) = ClipPolygon::mapped_rect(to_window, padded) else {
                    return Self::Whole;
                };
                Self::window_logical_scaled(
                    mapped.bounds().expand(DEMAND_MARGIN),
                    reader_window_scale,
                )
            }
            SourceMapping::Desktop(origins) => {
                let Some(to_window) = pane_to_window else {
                    return Self::Whole;
                };
                if !reader_window_scale.is_finite()
                    || reader_window_scale <= 0.0
                    || ![
                        origins.source.x,
                        origins.source.y,
                        origins.reader.x,
                        origins.reader.y,
                    ]
                    .iter()
                    .all(|value| value.is_finite())
                {
                    return Self::Whole;
                }
                let Some(mapped) = ClipPolygon::mapped_rect(to_window, padded) else {
                    return Self::Whole;
                };
                let win = mapped.bounds().expand(DEMAND_MARGIN);
                let scale = f64::from(reader_window_scale);
                #[allow(clippy::cast_possible_truncation)]
                let phys = Rectangle {
                    x: (f64::from(win.x) * scale + f64::from(origins.reader.x)
                        - f64::from(origins.source.x)) as f32,
                    y: (f64::from(win.y) * scale + f64::from(origins.reader.y)
                        - f64::from(origins.source.y)) as f32,
                    width: (f64::from(win.width) * scale) as f32,
                    height: (f64::from(win.height) * scale) as f32,
                };
                Self::window_physical(phys)
            }
            SourceMapping::Explicit(explicit) => {
                if !explicit.is_valid() {
                    return Self::Whole;
                }
                let anchor_rect = match explicit.anchor() {
                    Anchor::Pane => Rectangle::new(
                        Point::new(padded.x - pane_bounds.x, padded.y - pane_bounds.y),
                        padded.size(),
                    ),
                    Anchor::Window => {
                        let Some(to_window) = pane_to_window else {
                            return Self::Whole;
                        };
                        let Some(mapped) = ClipPolygon::mapped_rect(to_window, padded) else {
                            return Self::Whole;
                        };
                        mapped.bounds().expand(DEMAND_MARGIN)
                    }
                };
                let Some(mapped) =
                    ClipPolygon::mapped_rect(explicit.reader_to_source(), anchor_rect)
                else {
                    return Self::Whole;
                };
                let mut source = mapped.bounds().expand(DEMAND_MARGIN);
                if let Some(clip) = explicit.source_clip() {
                    let padded_clip = clip.expand(DEMAND_MARGIN);
                    source = source
                        .intersection(&padded_clip)
                        .unwrap_or(Rectangle::new(padded_clip.position(), Size::ZERO));
                }
                let units_per_pixel = Self::explicit_units_per_pixel(
                    explicit,
                    pane_bounds,
                    input_rect,
                    anchor_rect,
                    pane_to_window,
                    reader_window_scale,
                );
                Self::source_local_scaled(source, units_per_pixel)
            }
        }
    }

    /// Computes the bounded source demand of a [`crate::Frosted`] pane.
    pub(crate) fn for_frosted(
        mapping: crate::effect::SourceMapping,
        bounds: Rectangle,
        clip: Rectangle,
        frost: &crate::Frost,
        scale: f32,
        pane_to_window: Option<Homography>,
        reader_window_scale: f32,
    ) -> Self {
        use iced_animate::filter::{Filter, FilterList};
        use iced_animate::values::Length;
        let mut functions = Vec::new();
        if frost.radius.is_finite() && frost.radius > 0.0 {
            functions.push(Filter::Blur(Length::px(frost.radius)));
        }
        functions.extend(frost.filter.filters().iter().copied());
        let list = FilterList::new(functions);
        let filter_scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        let input_rect = crate::effect::input_for(&list, clip, filter_scale);
        Self::for_reader(
            mapping,
            bounds,
            input_rect,
            pane_to_window,
            reader_window_scale,
        )
    }

    /// Computes the bounded source demand of a [`Node`] with a named backdrop.
    pub(super) fn for_node<R: SnapshotRenderer>(
        node: &Node,
        picture: &Picture,
        list: &iced_animate::filter::FilterList,
        backdrop: &crate::effect::Backdrop,
        drawn_to_window: Option<Homography>,
        viewport: Option<Rectangle>,
        renderer: &R,
    ) -> Self {
        if !matches!(picture.composite.warp, crate::warp::Warp::None) {
            return Self::Whole;
        }
        let (input_rect, _) = backdrop_rect(picture, list, backdrop);
        let pane_to_window = drawn_to_window.or_else(|| {
            node.glass_state
                .parent_to_window
                .get()
                .map(|parent| parent * picture.composite.transform.flatten())
                .or_else(|| {
                    let top_level =
                        node.parent().is_none() && crate::ancestors::enclosing_layer().is_none();
                    let at_origin = viewport.is_some_and(|v| v.x == 0.0 && v.y == 0.0);
                    (top_level && at_origin).then(|| picture.composite.transform.flatten())
                })
        });
        Self::for_reader(
            backdrop.mapping().unwrap_or_default(),
            picture.content,
            input_rect,
            pane_to_window,
            renderer.snapshots().window_scale(),
        )
    }
}

/// Outcome of projecting one [`DemandRegion`] into source layout coordinates.
enum ResolvedDemand {
    /// Reader requires the whole source.
    Whole,
    /// Reader's bounded demand does not intersect the source's extent.
    Empty,
    /// Reader's bounded demand intersects the source's extent at this rectangle.
    Rect(Rectangle),
}

/// Expands `in_source` (in source layout coordinates) to the `2^level`-aligned
/// mip-block boundaries plus [`crate::snapshot::MIP_WINDOW_HALO`] on every side
/// whenever `texel_ratio` selects a minified mip level (`level > 0`), matching
/// [`crate::snapshot::mip_level_for_read`] and
/// [`crate::snapshot::mip_window_for_read`].
fn expand_for_mip_level(
    in_source: Rectangle,
    extent: Rectangle,
    scale: f32,
    texel_ratio: f32,
) -> Rectangle {
    if !texel_ratio.is_finite()
        || texel_ratio <= 1.5
        || !scale.is_finite()
        || scale <= 0.0
        || !crate::geometry::is_finite(extent)
        || extent.width <= 0.0
        || extent.height <= 0.0
    {
        return in_source;
    }
    let s = f64::from(scale);
    let grid_w = (f64::from(extent.width) * s).ceil().max(1.0);
    let grid_h = (f64::from(extent.height) * s).ceil().max(1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let max_dim = (grid_w.max(grid_h).min(f64::from(u32::MAX)) as u32).max(1);
    let max_level = max_dim.ilog2();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let level = (texel_ratio.log2().floor().max(1.0) as u32).min(max_level);
    if level == 0 {
        return in_source;
    }
    let Some(step_u64) = 1_u64.checked_shl(level) else {
        return in_source;
    };
    #[allow(clippy::cast_precision_loss)]
    let step = step_u64 as f64;
    let halo = f64::from(crate::snapshot::MIP_WINDOW_HALO);
    let level_w = (grid_w / step).ceil().max(1.0);
    let level_h = (grid_h / step).ceil().max(1.0);
    let sx = level_w / grid_w;
    let sy = level_h / grid_h;

    let tx0 = (f64::from(in_source.x) - f64::from(extent.x)) * s;
    let ty0 = (f64::from(in_source.y) - f64::from(extent.y)) * s;
    let tx1 = (f64::from(in_source.x + in_source.width) - f64::from(extent.x)) * s;
    let ty1 = (f64::from(in_source.y + in_source.height) - f64::from(extent.y)) * s;

    let mx0 = ((tx0 / step).floor().min((tx0 * sx).floor()) - halo).max(0.0);
    let my0 = ((ty0 / step).floor().min((ty0 * sy).floor()) - halo).max(0.0);
    let mx1 = ((tx1 / step).ceil().max((tx1 * sx).ceil()) + halo).min(level_w);
    let my1 = ((ty1 / step).ceil().max((ty1 * sy).ceil()) + halo).min(level_h);
    if !(mx1 > mx0 && my1 > my0) {
        return in_source;
    }

    let sx0 = mx0 * step;
    let sy0 = my0 * step;
    let sx1 = (mx1 * step).min(grid_w);
    let sy1 = (my1 * step).min(grid_h);

    #[allow(clippy::cast_possible_truncation)]
    let x0 = ((f64::from(extent.x) + sx0 / s) as f32).min(in_source.x);
    #[allow(clippy::cast_possible_truncation)]
    let y0 = ((f64::from(extent.y) + sy0 / s) as f32).min(in_source.y);
    #[allow(clippy::cast_possible_truncation)]
    let x1 = ((f64::from(extent.x) + sx1 / s) as f32).max(in_source.x + in_source.width);
    #[allow(clippy::cast_possible_truncation)]
    let y1 = ((f64::from(extent.y) + sy1 / s) as f32).max(in_source.y + in_source.height);
    let expanded = Rectangle::new(
        Point::new(x0, y0),
        Size::new((x1 - x0).max(0.0), (y1 - y0).max(0.0)),
    );
    if crate::geometry::is_finite(expanded) {
        expanded
    } else {
        in_source
    }
}

/// Maps one [`DemandRegion`] into stored snapshot layout coordinates clipped
/// to `extent`.
fn resolve_demand_rect_in_source(
    demand: DemandRegion,
    extent: Rectangle,
    layout_origin: Point,
    to_root: Homography,
    window_scale: f32,
    scale: f32,
) -> ResolvedDemand {
    let margin = (SNAPSHOT_GUTTER as f32 + 2.0) / scale.max(f32::MIN_POSITIVE);
    let (in_source, texel_ratio) = match demand {
        DemandRegion::Whole => return ResolvedDemand::Whole,
        DemandRegion::SourceLocal {
            rect,
            units_per_pixel,
        } => {
            if !crate::geometry::is_finite(rect) {
                return ResolvedDemand::Whole;
            }
            if rect.width <= 0.0 || rect.height <= 0.0 {
                return ResolvedDemand::Empty;
            }
            (
                Rectangle::new(
                    Point::new(rect.x + layout_origin.x, rect.y + layout_origin.y),
                    rect.size(),
                )
                .expand(margin),
                units_per_pixel * scale,
            )
        }
        DemandRegion::WindowLogical {
            rect,
            reader_window_scale,
        } => {
            if !crate::geometry::is_finite(rect) {
                return ResolvedDemand::Whole;
            }
            if rect.width <= 0.0 || rect.height <= 0.0 {
                return ResolvedDemand::Empty;
            }
            let Some(from_root) = to_root.inverse() else {
                return ResolvedDemand::Whole;
            };
            let Some(mapped) = ClipPolygon::mapped_rect(from_root, rect) else {
                return ResolvedDemand::Whole;
            };
            let bounds = mapped.bounds();
            if !crate::geometry::is_finite(bounds) {
                return ResolvedDemand::Whole;
            }
            let denom = if reader_window_scale > 0.0 {
                reader_window_scale
            } else {
                window_scale.max(f32::MIN_POSITIVE)
            };
            let texel_ratio = homography_jacobian_scale(from_root, rect.center()) * (scale / denom);
            (bounds.expand(margin), texel_ratio)
        }
        DemandRegion::WindowPhysical(rect) => {
            if !crate::geometry::is_finite(rect) || !window_scale.is_finite() || window_scale <= 0.0
            {
                return ResolvedDemand::Whole;
            }
            if rect.width <= 0.0 || rect.height <= 0.0 {
                return ResolvedDemand::Empty;
            }
            let inv = 1.0 / f64::from(window_scale);
            #[allow(clippy::cast_possible_truncation)]
            let logical = Rectangle {
                x: (f64::from(rect.x) * inv) as f32,
                y: (f64::from(rect.y) * inv) as f32,
                width: (f64::from(rect.width) * inv) as f32,
                height: (f64::from(rect.height) * inv) as f32,
            };
            if !crate::geometry::is_finite(logical) {
                return ResolvedDemand::Whole;
            }
            let Some(from_root) = to_root.inverse() else {
                return ResolvedDemand::Whole;
            };
            let Some(mapped) = ClipPolygon::mapped_rect(from_root, logical) else {
                return ResolvedDemand::Whole;
            };
            let bounds = mapped.bounds();
            if !crate::geometry::is_finite(bounds) {
                return ResolvedDemand::Whole;
            }
            let texel_ratio =
                homography_jacobian_scale(from_root, logical.center()) * (scale / window_scale);
            (bounds.expand(margin), texel_ratio)
        }
    };
    let in_source = expand_for_mip_level(in_source, extent, scale, texel_ratio);
    in_source
        .intersection(&extent)
        .map_or(ResolvedDemand::Empty, ResolvedDemand::Rect)
}

/// Resolves all active reader demands into source-layout rectangles clipped to
/// `extent`. Returns `None` if any reader requires the whole source (or if no
/// bounded demand was recorded).
pub(super) fn resolve_demanded_rects(
    demands: &[DemandRegion],
    extent: Rectangle,
    layout_origin: Point,
    to_root: Homography,
    window_scale: f32,
    scale: f32,
) -> Option<Vec<Rectangle>> {
    if demands.is_empty() {
        return None;
    }
    let mut rects = Vec::with_capacity(demands.len());
    for &demand in demands {
        match resolve_demand_rect_in_source(
            demand,
            extent,
            layout_origin,
            to_root,
            window_scale,
            scale,
        ) {
            ResolvedDemand::Whole => return None,
            ResolvedDemand::Empty => {}
            ResolvedDemand::Rect(rect) => rects.push(rect),
        }
    }
    Some(rects)
}

/// Whether `node` or any descendant layer currently uses [`Strategy::Tiled`].
pub(super) fn has_tiled_layer(node: &Node) -> bool {
    node.lifecycle_state.strategy.get() == Strategy::Tiled
        || node
            .members
            .borrow()
            .iter()
            .any(|member| has_tiled_layer(member))
}

/// Whether `node` and every descendant match `held`'s completed state with no
/// pending invalidation or tile reset.
fn subtree_snapshot_is_clean(node: &Rc<Node>, held: &LayerSnapshotContent) -> bool {
    let own = node.own.borrow();
    if own.is_invalidated()
        || node.tile_state.released.get()
        || held.own.1 != own.generation()
        || held.own.3
        || held.content_version != node.damage_state.content_version.get()
    {
        return false;
    }
    drop(own);
    let members = node.members.borrow();
    if members.len() != held.members.len() {
        return false;
    }
    members
        .iter()
        .zip(&held.members)
        .all(|(member, (_, held_member))| subtree_snapshot_is_clean(member, held_member))
}

/// Whether `held` is completely clean relative to `node`'s current state so
/// that held parts covering a bounded demand can suppress offscreen tile
/// preparation without risking a stale or transparent re-capture.
fn held_snapshot_is_clean(
    node: &Rc<Node>,
    picture: &Picture,
    held: &Held,
    extent: Rectangle,
    scale: f32,
) -> bool {
    !held.incomplete_tiles
        && !unstable_snapshot_subtree(node)
        && held.extent == extent
        && held.scale.to_bits() == scale.to_bits()
        && match &held.content {
            SnapshotContent::Layer(held_layer) => {
                subtree_snapshot_is_clean(node, held_layer)
                    && picture
                        .composite
                        .transform
                        .flatten()
                        .inverse()
                        .is_some_and(|inv| {
                            same_completed_layer(
                                held_layer,
                                &layer_snapshot_content(node, matrix_of_homography(inv)),
                            )
                        })
            }
            _ => false,
        }
}

/// Bounded snapshot-part rectangles currently demanded by active snapshot
/// readers of `node` that require tile preparation (on `node` or any nested
/// tiled descendant) before the next snapshot boundary.
///
/// Each returned rectangle is an individual bounded snapshot [`Part::rect`]
/// (never coalesced into a single oversized rectangle that would trip the
/// 64-tile quadtree cap in [`super::visible_tiles`]). When `node`'s published
/// snapshot is completely clean relative to `node`'s current completed subtree
/// state and already covers every active demand, returns an empty list so idle
/// offscreen tiles are not kept pinned.
#[allow(clippy::too_many_lines)]
pub(super) fn snapshot_demanded_source_rects<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
    to_root: Option<Homography>,
) -> Vec<Rectangle> {
    if !has_tiled_layer(node) {
        return Vec::new();
    }
    let extent = overflowing(node, picture);
    let scale = picture.geometry.texture_scale;
    let texels = |v: f32| {
        u32::try_from((v * scale).round() as i64)
            .unwrap_or(u32::MAX)
            .max(1)
    };
    let size = Size::new(texels(extent.width), texels(extent.height));
    let budget = snapshot_budget_bytes();
    let setting = crate::diagnostics::settings().snapshot_tiling;
    let fits = renderer.fits(size);
    let large = is_large_snapshot(size, budget);
    let (source_id, is_glass_source) = {
        let own = node.own.borrow();
        (own.id(), own.is_glass_source())
    };
    let frame = renderer.frame();
    let mut demands = Vec::new();
    let mut has_whole_demand = false;
    let held = {
        let registry = registry_of(renderer);
        let registry = lock(&registry);
        if let Some(snapshot) = registry.snapshots.get(&source_id) {
            for &(last_frame, region) in snapshot.local_demands.values() {
                if last_frame.saturating_add(1) >= frame {
                    if matches!(region, DemandRegion::Whole) {
                        has_whole_demand = true;
                    } else if !demands.contains(&region) {
                        demands.push(region);
                    }
                }
            }
            snapshot.holds.clone()
        } else {
            None
        }
    };
    if is_glass_source {
        for demand in renderer.demanded_source_publications() {
            if demand.source.id() == source_id {
                for region in demand.regions {
                    if matches!(region, DemandRegion::Whole) {
                        has_whole_demand = true;
                    } else if !demands.contains(&region) {
                        demands.push(region);
                    }
                }
            }
        }
    }
    if demands.is_empty() && !has_whole_demand {
        return Vec::new();
    }
    let window_scale = renderer.snapshots().window_scale();
    let mut rects = Vec::new();
    if !has_whole_demand {
        for region in demands {
            let map = match region {
                DemandRegion::SourceLocal { .. } => Homography::IDENTITY,
                DemandRegion::WindowLogical { .. } | DemandRegion::WindowPhysical(_) => {
                    let Some(map) = to_root else {
                        continue;
                    };
                    map
                }
                DemandRegion::Whole => {
                    has_whole_demand = true;
                    break;
                }
            };
            match resolve_demand_rect_in_source(
                region,
                extent,
                picture.layout_origin,
                map,
                window_scale,
                scale,
            ) {
                ResolvedDemand::Rect(rect) => rects.push(rect),
                ResolvedDemand::Whole => {
                    has_whole_demand = true;
                    break;
                }
                ResolvedDemand::Empty => {}
            }
        }
    }
    let (tiles, reuse) = snapshot_layout(fits, large);
    let use_region =
        (setting == crate::diagnostics::SnapshotTiling::Auto && large) || rgba_bytes(size) > budget;
    let demanded_rects = if use_region && !has_whole_demand {
        if rects.is_empty() {
            return Vec::new();
        }
        Some(rects.as_slice())
    } else {
        None
    };
    let (parts, _) =
        snapshot_parts_bounded(renderer, extent, scale, size, tiles, demanded_rects, budget);
    if parts.is_empty() {
        return Vec::new();
    }
    let clean = held
        .as_ref()
        .is_some_and(|held| held_snapshot_is_clean(node, picture, held, extent, scale));
    if clean && let Some(held) = held.as_ref() {
        let all_covered = held.parts == parts
            || parts.iter().all(|part| {
                let own = part.own.map_or(part.rect, |[x0, y0, x1, y1]| {
                    Rectangle::new(Point::new(x0, y0), Size::new(x1 - x0, y1 - y0))
                });
                parts_cover_rect(&held.parts, held.extent, own)
            });
        if all_covered {
            return Vec::new();
        }
        if reuse {
            return parts
                .into_iter()
                .filter(|part| !held.parts.contains(part))
                .map(|part| part.rect)
                .collect();
        }
    }
    parts.into_iter().map(|part| part.rect).collect()
}

/// Whether `parts` completely cover `target` (clipped to `extent`).
fn parts_cover_rect(parts: &[Part], extent: Rectangle, target: Rectangle) -> bool {
    if let [only] = parts
        && only.own.is_none()
    {
        return true;
    }
    let Some(clipped) = target.intersection(&extent) else {
        return true;
    };
    let eps = 1e-2_f32;
    if clipped.width <= 2.0 * eps || clipped.height <= 2.0 * eps {
        return true;
    }
    let query = [
        clipped.x + eps,
        clipped.y + eps,
        clipped.x + clipped.width - eps,
        clipped.y + clipped.height - eps,
    ];
    let mut uncovered = vec![query];
    for part in parts {
        let [px0, py0, px1, py1] = part.own.unwrap_or([
            part.rect.x,
            part.rect.y,
            part.rect.x + part.rect.width,
            part.rect.y + part.rect.height,
        ]);
        let mut next = Vec::with_capacity(uncovered.len());
        for [x0, y0, x1, y1] in uncovered {
            let ix0 = x0.max(px0);
            let iy0 = y0.max(py0);
            let ix1 = x1.min(px1);
            let iy1 = y1.min(py1);
            if ix0 >= ix1 || iy0 >= iy1 {
                next.push([x0, y0, x1, y1]);
                continue;
            }
            if y0 < iy0 {
                next.push([x0, y0, x1, iy0]);
            }
            if iy1 < y1 {
                next.push([x0, iy1, x1, y1]);
            }
            if x0 < ix0 {
                next.push([x0, iy0, ix0, iy1]);
            }
            if ix1 < x1 {
                next.push([ix1, iy0, x1, iy1]);
            }
        }
        uncovered = next;
        if uncovered.is_empty() {
            return true;
        }
    }
    false
}

/// Whether a published snapshot's `parts` cover `demand`.
pub(crate) fn parts_cover_demand(
    parts: &[Part],
    extent: Rectangle,
    layout_origin: Point,
    to_root: Homography,
    window_scale: f32,
    scale: f32,
    demand: DemandRegion,
) -> bool {
    if let [only] = parts
        && only.own.is_none()
    {
        return true;
    }
    match resolve_demand_rect_in_source(demand, extent, layout_origin, to_root, window_scale, scale)
    {
        ResolvedDemand::Whole => parts_cover_rect(parts, extent, extent),
        ResolvedDemand::Empty => true,
        ResolvedDemand::Rect(rect) => parts_cover_rect(parts, extent, rect),
    }
}

/// A source-owned frame-boundary snapshot: the source as a completed
/// frame left it, immutable until the next boundary, shared by every reader
/// of the source on one renderer — snapshot reads of `Backdrop::of` (feedback
/// and cross-scene reads alike) and panes of glass over it.
///
/// It covers the source's drawable extent in the source's own coordinates:
/// a layer's own plane without its own effects and its members, over its
/// extent grown by their overflow (`overflowing`), at the layer's texture
/// scale; a texture no layer draws, its texels as last recorded. It is
/// placed in device pixels where that frame drew the source, and each
/// reader samples it through its own current transform (`pane_back`): a
/// reader that moves samples elsewhere in the same snapshot, never what an
/// earlier position of its own happened to cover.
///
/// **First read.** A snapshot is taken at a boundary for a source some
/// reader asked for (`demand_snapshot`) in the frame before or in this
/// frame's update, from the source as the frame before completed it. So a
/// reader added to an interface whose source was drawn in an earlier frame
/// reads it from its first frame; a source drawn for the first time in a
/// frame (the first frame of a window, a source just added) has no
/// snapshot in that frame: its readers read a transparent backdrop (their
/// own content still draws) and the frame after asks for the next.
///
/// **Frame consistency.** Every read on one renderer between two boundaries
/// sees the same snapshot: the source as the latest frame completed before
/// the boundary left it — its pictures as they stood when that frame drew
/// them (`as_last_drawn`), its textures, its placement — whatever order the
/// frame then draws scenes, readers and the source in. Snapshots are kept
/// in the renderer's texture store (`Registry`), freed with it, and
/// taken only from what that renderer drew: a source drawn by another
/// window's renderer is not read (that is the cross-window transport's
/// job, and its placement the mapping's).
pub(super) struct Snapshot {
    /// The source, by its texture: what its readers name.
    pub(super) source: TextureCache,
    /// The published version's textures (one per part or tile), immutable:
    /// read until a boundary publishes another, and shared, tile by tile,
    /// with the versions after it that a change did not damage there.
    pub(super) published: Vec<TextureCache>,
    /// Level zero and native-storage mip levels of the immutable published
    /// content version. Placement-only changes retain this exact object.
    pub(super) pixels: Option<std::sync::Arc<crate::snapshot::Pixels>>,
    /// Textures no published version holds, which the next boundary records
    /// into before it allocates any; what it leaves is let go of.
    pub(super) spares: Vec<TextureCache>,
    /// What the published version was taken from, element by element: what
    /// the next one's damage is found against (`Elements`).
    pub(super) elements: Option<Elements>,
    /// Whether a source too large to take was logged.
    pub(super) refused: bool,
    /// Whether the most recent capture had to omit parts because of the
    /// aggregate snapshot storage budget.
    pub(super) budget_capped: bool,
    /// Whether a budget cap/refusal warning has been logged for this source.
    pub(super) budget_warned: bool,
    /// What the published texture holds; `None` before anything was taken
    /// and once the source is closed (a transparent backdrop).
    pub(super) holds: Option<Held>,
    /// The latest frame a reader asked for it in (`demand_snapshot`): taken
    /// at a boundary only while read.
    pub(super) wanted: u64,
    /// Active local direct readers (`note_reader`), keyed by reader identity,
    /// holding `(last_frame, region)`. Pruned at each frame boundary.
    pub(super) local_demands: std::collections::HashMap<u64, (u64, DemandRegion)>,
    /// Coalesced reader demands from `PublicationDemand` at the active frame
    /// boundary (covers `Frosted`, `Backdrop::of` leases, and foreign readers).
    pub(super) publication_demands: Vec<DemandRegion>,
    /// The boundary that last attempted this source, including unavailable sources.
    pub(super) attempted_frame: Option<u64>,
    /// Whether a layer drew the source when it was last taken: gone, it is a
    /// closed source, which reads nothing, not the texture it left.
    pub(super) was_layer: bool,
    /// The comparisons decided, by the boundary frame whose snapshot
    /// was compared with the one published before it: whether anything of
    /// it changed (`TextureRenderer::compare_textures`, exact). A result is
    /// a fact about that boundary's snapshot only.
    pub(super) results: Vec<(u64, bool)>,
    /// The source's inputs (`snapshot_inputs`) at the last boundary, and the
    /// earliest boundary since which they have stayed the same.
    pub(super) inputs: Option<u64>,
    pub(super) steady_since: u64,
    /// The immutable projected pixel publication. Incremented only when its
    /// exact pixels or source-space content metadata change.
    pub(super) content_version: u64,
    /// The placement record accompanying `content_version`. A placement-only
    /// move increments this without recording or comparing pixels.
    pub(super) placement_version: u64,
}

impl Snapshot {
    /// Nothing taken yet, asked for in `frame`.
    pub(super) fn new(source: &TextureCache, frame: u64) -> Self {
        Self {
            source: source.clone(),
            published: Vec::new(),
            pixels: None,
            spares: Vec::new(),
            elements: None,
            refused: false,
            budget_capped: false,
            budget_warned: false,
            holds: None,
            wanted: frame,
            local_demands: std::collections::HashMap::new(),
            publication_demands: Vec::new(),
            attempted_frame: None,
            was_layer: false,
            results: Vec::new(),
            inputs: None,
            steady_since: frame,
            content_version: 0,
            placement_version: 0,
        }
    }
}

/// What a published snapshot holds (`Snapshot`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Held {
    /// The extent it covers in the source's layout space (a texture no layer
    /// draws: its logical pixels), its texels per pixel, and its parts (one
    /// when it fits a texture).
    pub(crate) extent: Rectangle,
    /// S(0, 0), the source widget's authored layout origin, expressed in
    /// the stored snapshot coordinates used by `extent` and `parts`.
    pub(crate) layout_origin: Point,
    pub(crate) scale: f32,
    /// Physical pixels per logical pixel of the completed source window.
    /// Independent of the snapshot's texel density (`scale`).
    pub(crate) window_scale: f32,
    pub(crate) parts: Vec<Part>,
    /// From its space (the source's layout space) to the window's logical
    /// pixels, where the frame it was taken from drew the source: logical,
    /// so that a scale change since leaves it where it lay.
    pub(crate) to_root: Homography,
    /// The source as it was taken (`Taken::stamp`).
    pub(crate) stamp: u64,
    /// Exact structured content evidence. Hashes may index caches, but never
    /// prove an unchanged publication.
    pub(super) content: SnapshotContent,
    /// Whether the store knows where it lies, for glass to read it
    /// (`place_for_glass`).
    pub(crate) placed: bool,
    /// The boundary that produced this placement record. Idle boundaries do
    /// not change it.
    pub(crate) source_frame: u64,
    /// Whether any newly captured part of a `Strategy::Tiled` source missed
    /// one or more own-plane tiles because the reader demand arrived before
    /// the source planned and recorded those offscreen tiles.
    pub(super) incomplete_tiles: bool,
}

/// Exact source state whose equality permits reusing published pixels.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum SnapshotContent {
    Layer(Box<LayerSnapshotContent>),
    Texture {
        id: TextureCacheId,
        generation: u64,
        records: u64,
        size: Size<u32>,
    },
    /// The exact projected plane structure rendered into a context snapshot,
    /// expressed relative to the snapshot extent so a pure placement move
    /// changes Vp without invalidating unchanged pixels.
    Context(Box<ContextSnapshotContent>),
}

#[derive(Debug, Clone)]
pub(super) struct ContextSnapshotContent {
    pub(super) pieces: Vec<(Vec<ContextPlane>, ClipPolygon)>,
    /// Cache handles share mutable counters. Capture those counters now,
    /// rather than reading the prior evidence's handles after a rerecord.
    pub(super) caches: Vec<ContextCacheVersion>,
    /// Complex deferred sampling must use the existing native comparison
    /// until all of its non-cache inputs have structural equality here.
    pub(super) reusable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ContextCacheVersion {
    pub(super) id: TextureCacheId,
    pub(super) generation: u64,
    pub(super) records: u64,
    pub(super) invalidated: bool,
}

impl ContextCacheVersion {
    pub(super) fn capture(cache: &TextureCache) -> Self {
        Self {
            id: cache.id(),
            generation: cache.generation(),
            records: cache.record_count(),
            invalidated: cache.is_invalidated(),
        }
    }
}

pub(super) fn context_picture_cache_versions(
    picture: &crate::glass_graph::GlassPicture,
    caches: &mut Vec<ContextCacheVersion>,
) {
    caches.extend(
        picture
            .parts
            .iter()
            .map(|part| ContextCacheVersion::capture(&part.cache)),
    );
    caches.extend(picture.post.iter().map(ContextCacheVersion::capture));
}

pub(super) fn context_plane_cache_versions(
    plane: &ContextPlane,
    caches: &mut Vec<ContextCacheVersion>,
) -> bool {
    caches.push(ContextCacheVersion::capture(&plane.cache));
    let mut reusable = plane.snapshot.is_none() && plane.sample_read.is_none();
    if let Some(glass) = &plane.glass {
        match &glass.backdrop {
            crate::glass_graph::GlassBackdrop::Named(named) => {
                caches.push(ContextCacheVersion::capture(&named.cache));
            }
            crate::glass_graph::GlassBackdrop::Prepared(published)
            | crate::glass_graph::GlassBackdrop::NamedPrepared(published) => {
                context_picture_cache_versions(&published.picture, caches);
            }
            crate::glass_graph::GlassBackdrop::Root
            | crate::glass_graph::GlassBackdrop::NamedTransparent => {}
        }
        reusable &= context_plane_cache_versions(&glass.reader, caches);
        caches.push(ContextCacheVersion::capture(&glass.source));
        if let Some(picture) = &glass.picture {
            caches.push(ContextCacheVersion::capture(picture));
        }
        if let Some(filtered) = &glass.filtered {
            context_picture_cache_versions(filtered, caches);
        }
        reusable &= glass.post_filter.is_none();
    }
    reusable
}

impl PartialEq for ContextSnapshotContent {
    fn eq(&self, other: &Self) -> bool {
        if self.pieces.len() != other.pieces.len()
            || self.caches != other.caches
            || self.reusable != other.reusable
        {
            return false;
        }
        let mut families = (
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
        );
        let mut blocks = (
            std::collections::HashMap::new(),
            std::collections::HashMap::new(),
        );
        self.pieces
            .iter()
            .zip(&other.pieces)
            .all(|((a, ac), (b, bc))| {
                ac == bc
                    && a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(a, b)| context_plane_content_eq(a, b, &mut families, &mut blocks))
            })
    }
}

pub(super) fn equivalent_label(
    a: u64,
    b: u64,
    labels: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
) -> bool {
    if a == 0 || b == 0 {
        return a == b;
    }
    match (labels.0.get(&a), labels.1.get(&b)) {
        (Some(mapped), Some(back)) => *mapped == b && *back == a,
        (None, None) => {
            let _ = labels.0.insert(a, b);
            let _ = labels.1.insert(b, a);
            true
        }
        _ => false,
    }
}

pub(super) fn cache_content_eq(a: &TextureCache, b: &TextureCache) -> bool {
    a.id() == b.id()
        && a.generation() == b.generation()
        && a.record_count() == b.record_count()
        && a.is_invalidated() == b.is_invalidated()
}

pub(super) fn glass_picture_content_eq(
    a: &crate::glass_graph::GlassPicture,
    b: &crate::glass_graph::GlassPicture,
) -> bool {
    a.region == b.region
        && a.parts.len() == b.parts.len()
        && a.parts.iter().zip(&b.parts).all(|(a, b)| {
            cache_content_eq(&a.cache, &b.cache)
                && a.to_device == b.to_device
                && a.size == b.size
                && a.storage == b.storage
                && a.owned == b.owned
        })
}

pub(super) fn glass_backdrop_content_eq(
    a: &crate::glass_graph::GlassBackdrop,
    b: &crate::glass_graph::GlassBackdrop,
) -> bool {
    match (a, b) {
        (crate::glass_graph::GlassBackdrop::Root, crate::glass_graph::GlassBackdrop::Root)
        | (
            crate::glass_graph::GlassBackdrop::NamedTransparent,
            crate::glass_graph::GlassBackdrop::NamedTransparent,
        ) => true,
        (
            crate::glass_graph::GlassBackdrop::Named(a),
            crate::glass_graph::GlassBackdrop::Named(b),
        ) => a == b && cache_content_eq(&a.cache, &b.cache),
        (
            crate::glass_graph::GlassBackdrop::Prepared(a),
            crate::glass_graph::GlassBackdrop::Prepared(b),
        )
        | (
            crate::glass_graph::GlassBackdrop::NamedPrepared(a),
            crate::glass_graph::GlassBackdrop::NamedPrepared(b),
        ) => a == b && glass_picture_content_eq(&a.picture, &b.picture),
        _ => false,
    }
}

pub(super) fn context_glass_content_eq(
    a: &crate::glass_graph::GlassPlane,
    b: &crate::glass_graph::GlassPlane,
    families: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
    blocks: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
) -> bool {
    a.identity == b.identity
        && a.root == b.root
        && glass_backdrop_content_eq(&a.backdrop, &b.backdrop)
        && context_plane_content_eq(&a.reader, &b.reader, families, blocks)
        && cache_content_eq(&a.source, &b.source)
        && match (&a.picture, &b.picture) {
            (Some(a), Some(b)) => cache_content_eq(a, b),
            (None, None) => true,
            _ => false,
        }
        && a.picture_version == b.picture_version
        // `publication` is an output side channel, not a pixel input.
        && a.frost == b.frost
        && a.mirror == b.mirror
        && match (&a.filtered, &b.filtered) {
            (Some(a), Some(b)) => glass_picture_content_eq(a, b),
            (None, None) => true,
            _ => false,
        }
}

pub(super) fn context_plane_content_eq(
    a: &ContextPlane,
    b: &ContextPlane,
    families: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
    blocks: &mut (
        std::collections::HashMap<u64, u64>,
        std::collections::HashMap<u64, u64>,
    ),
) -> bool {
    cache_content_eq(&a.cache, &b.cache)
        && a.bounds == b.bounds
        && a.content == b.content
        && a.transform == b.transform
        && a.backface == b.backface
        && a.opacity.to_bits() == b.opacity.to_bits()
        && a.corners == b.corners
        && a.filter == b.filter
        && a.clip == b.clip
        && a.shape == b.shape
        && a.window == b.window
        && a.mip_window == b.mip_window
        && equivalent_label(a.sample_family, b.sample_family, families)
        && a.sample_owned == b.sample_owned
        && a.sample_grid == b.sample_grid
        && a.sample_only == b.sample_only
        && a.warp == b.warp
        && a.piece == b.piece
        && a.hit == b.hit
        && a.support == b.support
        && a.nested_order == b.nested_order
        && equivalent_label(u64::from(a.block), u64::from(b.block), blocks)
        && a.op == b.op
        && match (&a.glass, &b.glass) {
            (Some(a), Some(b)) => context_glass_content_eq(a, b, families, blocks),
            (None, None) => true,
            _ => false,
        }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct LayerSnapshotContent {
    pub(super) identity: u64,
    pub(super) picture: Option<Picture>,
    pub(super) own: (TextureCacheId, u64, u64, bool),
    pub(super) tiles: Vec<(TileKey, u64, bool)>,
    pub(super) strategy: Strategy,
    pub(super) content_version: u64,
    pub(super) list_version: u64,
    pub(super) members: Vec<(Option<Rectangle>, LayerSnapshotContent)>,
}

pub(super) type SurfaceBackdropEvidence = (u64, Option<(TextureCacheId, u64, u64, Rectangle)>);

/// Exact inputs of an intentional pre-composite P store. The version
/// hash remains a quick invalidation hint, never the equality witness.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct SurfaceEvidence {
    pub(super) content: LayerSnapshotContent,
    pub(super) placement: Option<Homography>,
    pub(super) backdrops: Vec<SurfaceBackdropEvidence>,
}

#[allow(clippy::too_many_lines)] // one walk, its two steps local to it
pub(super) fn surface_evidence(
    node: &Rc<Node>,
    keeps: bool,
    include_backdrop: bool,
    placement: Option<Homography>,
) -> SurfaceEvidence {
    /// A node being collected: its content so far and the members still to
    /// visit. Walked with an explicit stack, as every scene walk is, so a
    /// deep tree cannot overflow the call stack.
    struct Frame {
        content: LayerSnapshotContent,
        clip: Option<Rectangle>,
        relative: Option<iced_core::Transformation>,
        pending: Vec<Rc<Node>>,
        next: usize,
    }
    fn open(
        node: &Rc<Node>,
        root: bool,
        keeps: bool,
        include_backdrop: bool,
        backdrops: &mut Vec<SurfaceBackdropEvidence>,
    ) -> (LayerSnapshotContent, Vec<Rc<Node>>) {
        let mut picture = node.picture.get();
        if root && let Some(picture) = &mut picture {
            // These operations happen after P. Child operations remain
            // untouched because they are actually recorded into P.
            picture.composite = Composite::new(FilterQuality::Bilinear);
            picture.children = Matrix3d::IDENTITY;
            let backdrop = include_backdrop
                .then(|| picture.effects.backdrop.clone())
                .flatten();
            // Every field named: one added to `VisualEffects` is a compile
            // error here until it is decided whether it applies before P
            // (kept) or after it (reset).
            let keep_corners =
                picture.effects.has_box_shadow() || picture.effects.has_text_shadow();
            picture.effects = crate::node::picture::VisualEffects {
                filter: iced_animate::filter::FilterList::none(),
                backdrop,
                box_shadow: picture.effects.box_shadow.clone(),
                text_shadow: picture.effects.text_shadow.clone(),
                ink_overflow: picture.effects.ink_overflow,
                corners: if keep_corners {
                    picture.effects.corners
                } else {
                    iced_animate::Corners::ZERO
                },
                warp: crate::warp::Warp::None,
                morph: false,
                opacity: 1.0,
                blend: iced_animate::compositing::BlendMode::Normal,
                isolation: iced_animate::compositing::Isolation::Auto,
                clip_path: iced_animate::compositing::ClipPath::none(),
                mask: iced_animate::compositing::MaskList::none(),
            };
        }
        if !root || include_backdrop {
            backdrops.push((node.id.raw(), None));
        }
        let pending = if root && keeps {
            Vec::new()
        } else {
            node.members.borrow().clone()
        };
        let own = node.own.borrow();
        let content = LayerSnapshotContent {
            identity: node.id.raw(),
            picture,
            own: (
                own.id(),
                own.generation(),
                own.record_count(),
                own.is_invalidated(),
            ),
            tiles: tile_generations(node, None),
            strategy: node.lifecycle_state.strategy.get(),
            content_version: node.damage_state.content_version.get(),
            list_version: node.lifecycle_state.list_version.get(),
            members: Vec::new(),
        };
        (content, pending)
    }
    /// A member's content as its parent holds it: carried by its attachment.
    fn attach(
        mut held: LayerSnapshotContent,
        relative: Option<iced_core::Transformation>,
    ) -> LayerSnapshotContent {
        if let (Some(relative), Some(picture)) = (relative, &mut held.picture) {
            let at = matrix_of(relative);
            picture.composite.transform =
                Transform::from(at * picture.composite.transform.to_matrix());
            picture.children = at * picture.children;
        }
        held
    }

    let mut backdrops = Vec::new();
    let (content, pending) = open(node, true, keeps, include_backdrop, &mut backdrops);
    let mut stack = vec![Frame {
        content,
        clip: None,
        relative: None,
        pending,
        next: 0,
    }];
    let content = loop {
        let top = stack.last_mut().expect("the root frame is popped last");
        if let Some(member) = top.pending.get(top.next).cloned() {
            top.next += 1;
            let attachment = member.attachment.get();
            let (content, pending) = open(&member, false, false, true, &mut backdrops);
            stack.push(Frame {
                content,
                clip: attachment.clip,
                relative: Some(attachment.relative),
                pending,
                next: 0,
            });
            continue;
        }
        let done = stack.pop().expect("a frame is on the stack");
        match stack.last_mut() {
            Some(parent) => parent
                .content
                .members
                .push((done.clip, attach(done.content, done.relative))),
            None => break done.content,
        }
    };
    SurfaceEvidence {
        content,
        placement: reads_placed(node).then_some(placement).flatten(),
        backdrops,
    }
}

/// Asks for `source`'s snapshot on `renderer`: the next boundaries
/// take it while it is asked for, by every reader alike. When `reader_demand`
/// is supplied (`(reader_id, region)`), that reader's required region is
/// recorded or updated in place. The published snapshot, if there is one:
/// its textures, and what they hold.
pub(super) fn demand_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
    reader_demand: Option<(u64, DemandRegion)>,
) -> Option<(
    Vec<TextureCache>,
    SourceHeld,
    SnapshotVersion,
    std::sync::Arc<crate::snapshot::Pixels>,
)> {
    let frame = renderer.frame();
    let registry = registry_of(renderer);
    let mut registry = lock(&registry);
    let generation = u64::try_from(registry.id)
        .expect("snapshot store identity does not fit a publication generation");
    let snapshot = registry
        .snapshots
        .entry(source.id())
        .or_insert_with(|| Snapshot::new(source, frame));
    snapshot.wanted = snapshot.wanted.max(frame);
    if let Some((reader_id, region)) = reader_demand {
        let _ = snapshot.local_demands.insert(reader_id, (frame, region));
    }
    let held = SourceHeld::from(snapshot.holds.as_ref()?);
    let textures = snapshot.published.clone();
    let pixels = snapshot.pixels.clone()?;
    let version = SnapshotVersion {
        generation,
        content: snapshot.content_version,
        placement: snapshot.placement_version,
    };
    drop(registry);
    // A texture freed meanwhile holds nothing: the next boundary takes the
    // source again.
    textures
        .iter()
        .all(|texture| renderer.holds(texture))
        .then_some((textures, held, version, pixels))
}

/// Removes `reader_id`'s local demand entry from the snapshot previously
/// recorded on `node` (if any).
fn release_local_demand(node: &Node) {
    let previous = node.glass_state.backdrop_history.borrow_mut().take();
    if let Some(reader) = previous
        && let Some(registry) = reader.store.upgrade()
    {
        let mut registry = lock(&registry);
        if let Some(snapshot) = registry.snapshots.get_mut(&reader.source) {
            let _ = snapshot.local_demands.remove(&node.id.raw());
        }
    }
}

/// The published snapshot `node`'s read names, without asking for it.
pub(super) fn published_snapshot(node: &Node) -> Option<(Vec<TextureCache>, Held)> {
    let (store, source) = node
        .glass_state
        .backdrop_history
        .borrow()
        .as_ref()
        .map(|reader| (reader.store.clone(), reader.source))?;
    let registry = store.upgrade()?;
    let registry = lock(&registry);
    let snapshot = registry.snapshots.get(&source)?;
    Some((snapshot.published.clone(), snapshot.holds.clone()?))
}

/// Notes `node` as a snapshot reader of `source` with its required `region`
/// and asks for the snapshot: on its draw, and on its update
/// (`demand_backdrop`), so that a boundary before its first draw takes it.
pub(super) fn note_reader<R: SnapshotRenderer>(
    node: &Node,
    source: &TextureCache,
    renderer: &R,
    region: DemandRegion,
) {
    let store = std::sync::Arc::downgrade(&renderer.snapshots().registry);
    node.lifecycle_state.drawn_by.set(renderer.frames_of());
    let feedback = is_feedback(node, source.id());
    let mut reader = node.glass_state.backdrop_history.borrow_mut();
    let replaced = match reader.as_mut() {
        Some(reader)
            if reader.source == source.id() && std::sync::Weak::ptr_eq(&reader.store, &store) =>
        {
            reader.feedback = feedback;
            reader.last_demand = region;
            None
        }
        _ => reader.replace(Reader {
            store,
            source: source.id(),
            feedback,
            last_demand: region,
        }),
    };
    drop(reader);
    if let Some(old) = replaced
        && let Some(registry) = old.store.upgrade()
    {
        let mut registry = lock(&registry);
        if let Some(snapshot) = registry.snapshots.get_mut(&old.source) {
            let _ = snapshot.local_demands.remove(&node.id.raw());
        }
    }
    let _ = demand_snapshot(renderer, source, Some((node.id.raw(), region)));
}

/// On a layer's update (before the frame's boundary): a layer reading a
/// named source as a snapshot asks for it now, so the boundary takes it for
/// the reader's first frame when the source was drawn before (the
/// first-read contract).
pub(crate) fn demand_backdrop<R: SnapshotRenderer>(node: &Node, renderer: &R, viewport: Rectangle) {
    node.lifecycle_state.drawn_by.set(renderer.frames_of());
    let picture = node.picture.get();
    let named_backdrop = picture
        .as_ref()
        .and_then(|picture| picture.effects.backdrop.as_ref())
        .and_then(|(list, backdrop)| Some((list, backdrop, backdrop.source()?)));
    let Some((list, backdrop, named)) = named_backdrop else {
        // A cached widget can outlive its named backdrop. Release the tree's
        // lease, local demand, and imported textures as soon as the new
        // picture drops it.
        *node.glass_state.source_read.borrow_mut() = ReadInstance::default();
        release_local_demand(node);
        return;
    };
    let picture_ref = picture
        .as_ref()
        .expect("named backdrop came from this picture");
    let region = DemandRegion::for_node(
        node,
        picture_ref,
        list,
        backdrop,
        None,
        Some(viewport),
        renderer,
    );
    note_reader(node, named, renderer, region);
    let read = SourceRead::configured(
        named.clone(),
        backdrop.publisher(),
        backdrop.mapping().unwrap_or_default(),
    )
    .with_demand(region);
    let _ = read.register_interest(renderer, &mut node.glass_state.source_read.borrow_mut());
}

/// Whether `node`, on this frame's update, is a source some reader of this
/// renderer reads as a snapshot and changed: its first picture, a
/// picture or version other than the frame before's, or its texture to be
/// recorded again. Its readers adopt the change at the next frame's
/// boundary, so that frame is asked for: an idle reader, or one updated
/// before the source, cannot see the change itself.
pub(crate) fn read_late_changed<R: SnapshotRenderer>(node: &Node, renderer: &R) -> bool {
    let id = node.own.borrow().id();
    let frame = renderer.frame();
    let registry = registry_of(renderer);
    let (read, incomplete) = {
        let registry = lock(&registry);
        registry
            .snapshots
            .get(&id)
            .map_or((false, false), |snapshot| {
                (
                    snapshot.wanted.saturating_add(1) >= frame,
                    snapshot
                        .holds
                        .as_ref()
                        .is_some_and(|held| held.incomplete_tiles),
                )
            })
    };
    if !read {
        return false;
    }
    let changed = node.changed_in(frame);
    changed || incomplete || node.own.borrow().is_invalidated()
}

/// The rectangle a pane's backdrop is captured over in its layout space,
/// and its size in texels: its border box with `Mirror`; with
/// `Surrounding`, everything the filter reads to draw the box — its
/// *input* region (`effect::input_for`), not where it draws: a shadow
/// cast to the right reads what lies to the box's left. Every capture of
/// a backdrop (the glass run's, its stamp, feedback, the 3D planes') goes
/// through this.
pub(super) fn backdrop_rect(
    picture: &Picture,
    list: &iced_animate::filter::FilterList,
    backdrop: &crate::effect::Backdrop,
) -> (Rectangle, Size<u32>) {
    let scale = picture.geometry.texture_scale;
    let content = picture.content;
    let rect = if backdrop.edge() == crate::effect::BackdropEdge::Mirror {
        content
    } else {
        // Out to whole blocks of the coarsest reduction in the pane's
        // lattice, where the filter's reductions are anchored
        // (`FilterJob::with_anchor`): every reduced sample the box reads is
        // then formed from recorded texels.
        let input = crate::effect::input_for(list, content, scale);
        #[allow(clippy::cast_precision_loss)] // a power of two
        let block = reduction_block(list, scale) as f64;
        let (s, x0, y0) = (f64::from(scale), f64::from(input.x), f64::from(input.y));
        let (x1, y1) = (x0 + f64::from(input.width), y0 + f64::from(input.height));
        let low = |v: f64| (v * s / block).floor() * block / s;
        let high = |v: f64| (v * s / block).ceil() * block / s;
        #[allow(clippy::cast_possible_truncation)] // layout coordinates
        Rectangle {
            x: low(x0) as f32,
            y: low(y0) as f32,
            width: (high(x1) - low(x0)) as f32,
            height: (high(y1) - low(y0)) as f32,
        }
    };
    // Whole texels over all of it, a part of a texel included: the pane's
    // box is cut exactly from them where it ends inside one.
    let texels = |v: f32| (v * scale).ceil() as i64;
    let size = Size::new(
        u32::try_from(texels(rect.width).max(1)).unwrap_or(u32::MAX),
        u32::try_from(texels(rect.height).max(1)).unwrap_or(u32::MAX),
    );
    (rect, size)
}

/// The coarsest reduction of `list` at `scale`, in texels: `2^halvings` of
/// its most reduced blur (`FrostPlan::block`'s rule); 1 when nothing halves.
pub(super) fn reduction_block(list: &iced_animate::filter::FilterList, scale: f32) -> u64 {
    crate::effect::reduction_block(list, scale)
}

/// The texels of gutter around each part of a snapshot taken in parts:
/// room for a reader's bilinear footprint across a part's edge, so the
/// parts meet without a seam (`Composite::owned`).
pub(crate) const SNAPSHOT_GUTTER: u32 = 2;

/// The smallest owned side, in texels, of a part of a snapshot taken in parts.
/// The complete allocation may add [`SNAPSHOT_GUTTER`] on both edges, so the
/// backend must fit that halo even when a test supplies a small simulated cap.
pub(super) const SNAPSHOT_MIN_OWNED: u32 = 1;

/// One texture of a snapshot: recorded over `rect` (in the snapshot's
/// space) at `size` texels; when the snapshot is in parts, owning `own`
/// (`[x0, y0, x1, y1]`, half-open) of it, the rest its gutter. `grid` is
/// its first texel in the snapshot's texel grid (`(0, 0)` at the extent's
/// corner; negative into the gutter): every part is recorded in that one
/// grid (`TextureRenderer::record_in_grid`), so each holds exactly the
/// texels the snapshot in one texture would.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Part {
    pub(crate) rect: Rectangle,
    pub(crate) size: Size<u32>,
    pub(crate) own: Option<[f32; 4]>,
    pub(crate) grid: (i32, i32),
}

/// The parts a snapshot of `extent` at `scale` texels per pixel, `size`
/// texels, is taken in: the whole when it fits one texture and `budget_bytes`;
/// else tiles of the bounded side, restricted to those intersecting
/// `demanded_rects` when supplied, and hard-capped so total RGBA8 bytes never
/// Builds one tiled snapshot [`Part`] at grid cell `(col, row)`.
fn snapshot_grid_part(
    extent: Rectangle,
    scale: f32,
    size: Size<u32>,
    side: u32,
    gutter: u32,
    col: u32,
    row: u32,
) -> Part {
    let texel = |texels: i64| (texels as f64 / f64::from(scale)) as f32;
    let at = |origin: f32, texels: u32| {
        (f64::from(origin) + f64::from(texels) / f64::from(scale)) as f32
    };
    let x = col.saturating_mul(side);
    let y = row.saturating_mul(side);
    let width = side.min(size.width.saturating_sub(x));
    let height = side.min(size.height.saturating_sub(y));
    let own = [
        at(extent.x, x),
        at(extent.y, y),
        at(extent.x, x + width),
        at(extent.y, y + height),
    ];
    let g = i64::from(gutter);
    Part {
        rect: Rectangle {
            x: own[0] - texel(g),
            y: own[1] - texel(g),
            width: texel(i64::from(width) + 2 * g),
            height: texel(i64::from(height) + 2 * g),
        },
        size: Size::new(width + 2 * gutter, height + 2 * gutter),
        own: Some(own),
        // At most 2^24 texels a side (`fits`), less the gutter.
        #[allow(clippy::cast_possible_wrap)]
        grid: (x as i32 - gutter as i32, y as i32 - gutter as i32),
    }
}

/// Sweeps grid cells intersecting `rects` in ascending `(row, col)` order
/// without enumerating empty row gaps or cells past `budget_bytes`, building
/// each admitted [`Part`] directly and stopping on the first candidate that
/// exceeds `budget_bytes`. Returns `(parts, budget_capped)`.
#[allow(clippy::too_many_arguments)]
fn sweep_demanded_parts_bounded(
    extent: Rectangle,
    scale: f32,
    size: Size<u32>,
    side: u32,
    gutter: u32,
    rects: &[Rectangle],
    budget_bytes: u64,
) -> (Vec<Part>, bool) {
    let cols = size.width.div_ceil(side);
    let rows = size.height.div_ceil(side);
    let mut boxes: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(rects.len());
    let mut row_breaks: Vec<u32> = Vec::with_capacity(rects.len().saturating_mul(2));
    for &rect in rects {
        let tx0 = ((f64::from(rect.x) - f64::from(extent.x)) * f64::from(scale))
            .floor()
            .max(0.0);
        let ty0 = ((f64::from(rect.y) - f64::from(extent.y)) * f64::from(scale))
            .floor()
            .max(0.0);
        let tx1 = ((f64::from(rect.x + rect.width) - f64::from(extent.x)) * f64::from(scale))
            .ceil()
            .min(f64::from(size.width));
        let ty1 = ((f64::from(rect.y + rect.height) - f64::from(extent.y)) * f64::from(scale))
            .ceil()
            .min(f64::from(size.height));
        if !(tx1 > tx0 && ty1 > ty0) {
            continue;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let col_start = ((tx0 as u32) / side).min(cols);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let col_end = (((tx1 as u32).saturating_sub(1) / side) + 1).min(cols);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let row_start = ((ty0 as u32) / side).min(rows);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let row_end = (((ty1 as u32).saturating_sub(1) / side) + 1).min(rows);
        if row_start < row_end && col_start < col_end {
            boxes.push((row_start, row_end, col_start, col_end));
            row_breaks.push(row_start);
            row_breaks.push(row_end);
        }
    }
    if boxes.is_empty() {
        return (Vec::new(), false);
    }
    row_breaks.sort_unstable();
    row_breaks.dedup();

    let mut parts = Vec::new();
    let mut used_bytes = 0_u64;
    let mut budget_capped = false;
    let mut col_spans: Vec<(u32, u32)> = Vec::new();
    let mut merged_cols: Vec<(u32, u32)> = Vec::new();

    'bands: for band in row_breaks.windows(2) {
        let (r0, r1) = (band[0], band[1]);
        col_spans.clear();
        for &(row_start, row_end, col_start, col_end) in &boxes {
            if row_start <= r0 && row_end >= r1 {
                col_spans.push((col_start, col_end));
            }
        }
        if col_spans.is_empty() {
            continue;
        }
        col_spans.sort_unstable();
        merged_cols.clear();
        for &(c0, c1) in &col_spans {
            if let Some((_, last_end)) = merged_cols.last_mut()
                && c0 <= *last_end
            {
                *last_end = (*last_end).max(c1);
            } else {
                merged_cols.push((c0, c1));
            }
        }
        for row in r0..r1 {
            for &(c0, c1) in &merged_cols {
                for col in c0..c1 {
                    let part = snapshot_grid_part(extent, scale, size, side, gutter, col, row);
                    let bytes = part_bytes(&part);
                    if used_bytes.saturating_add(bytes) > budget_bytes {
                        budget_capped = true;
                        break 'bands;
                    }
                    used_bytes = used_bytes.saturating_add(bytes);
                    parts.push(part);
                }
            }
        }
    }
    (parts, budget_capped)
}

/// The parts a snapshot of `extent` (`size` texels at `scale`) is recorded in,
/// restricted to cells intersecting `demanded_rects` (when `Some`) and bounded
/// so the aggregate RGBA8 byte cost of returned parts does not exceed
/// `budget_bytes`. Returns `(parts, budget_capped)`.
pub(super) fn snapshot_parts_bounded<R: SnapshotRenderer>(
    renderer: &R,
    extent: Rectangle,
    scale: f32,
    size: Size<u32>,
    tiles: Option<u32>,
    demanded_rects: Option<&[Rectangle]>,
    budget_bytes: u64,
) -> (Vec<Part>, bool) {
    if tiles.is_none() && renderer.fits(size) {
        let whole = Part {
            rect: extent,
            size,
            own: None,
            grid: (0, 0),
        };
        if part_bytes(&whole) <= budget_bytes {
            return (vec![whole], false);
        }
    }
    let gutter = SNAPSHOT_GUTTER;
    let requested_side = tiles.unwrap_or(if renderer.fits(size) {
        SNAPSHOT_TILE
    } else {
        4096
    });
    let side = bounded_snapshot_side(requested_side, |size| renderer.fits(size));
    if let Some(rects) = demanded_rects {
        return sweep_demanded_parts_bounded(
            extent,
            scale,
            size,
            side,
            gutter,
            rects,
            budget_bytes,
        );
    }

    let mut parts = Vec::new();
    let mut used_bytes = 0_u64;
    let mut budget_capped = false;
    let cols = size.width.div_ceil(side);
    let rows = size.height.div_ceil(side);
    'rows: for row in 0..rows {
        for col in 0..cols {
            let part = snapshot_grid_part(extent, scale, size, side, gutter, col, row);
            let bytes = part_bytes(&part);
            if used_bytes.saturating_add(bytes) > budget_bytes {
                budget_capped = true;
                break 'rows;
            }
            used_bytes = used_bytes.saturating_add(bytes);
            parts.push(part);
        }
    }
    (parts, budget_capped)
}

/// Select an owned side whose complete allocation, including both gutters,
/// fits the backend. A device which cannot fit one owned texel plus its halo
/// is invalid for snapshot storage and must fail explicitly; it must not turn
/// into an uncacheable/transparent source. The closure is kept generic so the
/// arithmetic can be checked without constructing a renderer.
pub(super) fn bounded_snapshot_side(requested: u32, fits: impl Fn(Size<u32>) -> bool) -> u32 {
    let halo = 2 * SNAPSHOT_GUTTER;
    let minimum = SNAPSHOT_MIN_OWNED
        .checked_add(halo)
        .expect("snapshot gutter arithmetic overflow");
    assert!(
        fits(Size::new(minimum, minimum)),
        "invalid snapshot texture limit: one owned texel plus its {halo}-texel halo does not fit"
    );

    let mut side = requested.clamp(SNAPSHOT_MIN_OWNED, 4096);
    while !fits(Size::new(
        side.checked_add(halo)
            .expect("snapshot allocation side overflow"),
        side.checked_add(halo)
            .expect("snapshot allocation side overflow"),
    )) {
        // `minimum` above guarantees that the side reaches one without an
        // uncacheable fallback; this guard keeps the loop total if the
        // backend's predicate ever changes while this function runs.
        assert!(side > SNAPSHOT_MIN_OWNED, "snapshot side cannot be reduced");
        side = (side / 2).max(SNAPSHOT_MIN_OWNED);
    }
    side
}

/// The side, in texels, of the tiles a layer's snapshot past one texture is
/// taken in, gutter excluded. Measured (`tests/snapshot_tiles.rs`
/// `measure_snapshot_tiles`, 2 048² source, 64 members, tiny-skia): with
/// one member changing, copy-on-write tiles of 256 / 512 / 1 024 took 67 /
/// 91 / 192 ms a boundary; with 16 changing 200 / 194 / 328 ms; with all
/// of them about 600 ms each, as a full copy in any tiles. 512 is the
/// steadiest.
pub(super) const SNAPSHOT_TILE: u32 = 512;

/// Whether a snapshot of `size` texels is large enough under
/// [`crate::diagnostics::SnapshotTiling::Auto`] to require tiled,
/// region-bounded capture instead of a single whole texture.
pub(super) fn is_large_snapshot(size: Size<u32>, budget_bytes: u64) -> bool {
    let bytes = rgba_bytes(size);
    size.width > SNAPSHOT_WHOLE_MAX_SIDE
        || size.height > SNAPSHOT_WHOLE_MAX_SIDE
        || bytes > SNAPSHOT_WHOLE_MAX_BYTES
        || bytes > budget_bytes
}

/// How a layer's snapshot is laid out: whole when it fits one texture and
/// stays within the small-source whole threshold, else partitioned into
/// 512-texel COW tiles unless an explicit diagnostic tiling mode overrides it.
pub(super) fn snapshot_layout(fits: bool, large: bool) -> (Option<u32>, bool) {
    use crate::diagnostics::SnapshotTiling;
    match crate::diagnostics::settings().snapshot_tiling {
        SnapshotTiling::Auto if fits && !large => (None, false),
        SnapshotTiling::Auto => (Some(SNAPSHOT_TILE), true),
        SnapshotTiling::Whole => (None, false),
        SnapshotTiling::Tiles { side, reuse } => (Some(side), reuse),
    }
}

/// What a layer's snapshot was taken from, element by element, in the
/// snapshot's space: what tells which of its tiles a change since
/// damaged. Each element is the footprint it may cover (`footprint`: its
/// extent grown by its reach and by every filter's extent, carried as
/// `render_source` draws it, cut by its clip) and what it draws from.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Elements {
    /// The source's own picture and the space its members are carried in:
    /// changed, every tile is damaged.
    pub(super) picture: Evidence<(Option<Picture>, Strategy)>,
    /// Its own plane: what it draws from, and where.
    pub(super) plane: Evidence<PlaneContent>,
    pub(super) plane_rect: Rectangle,
    /// Each member by identity, in paint order: its footprint and what its
    /// subtree draws from.
    pub(super) members: Vec<(u64, Damage, Evidence<LayerSnapshotContent>)>,
    /// Each member's own texture, in the same order: what the snapshot's
    /// membership is checked by (`testing::snapshot_members`).
    pub(super) member_textures: Vec<TextureCacheId>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Evidence<T> {
    Exact(T),
    AlwaysChanged(u64),
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct PlaneContent {
    pub(super) id: TextureCacheId,
    pub(super) generation: u64,
    pub(super) records: u64,
    pub(super) invalidated: bool,
    pub(super) tiles: Vec<(TileKey, u64, bool)>,
}

/// A stamp that never repeats: an element whose drawing cannot be told from
/// what it draws from (`element_stamp`) counts as changed at every boundary.
/// Process-global, as every identity is (see `frame`).
pub(super) fn never_same() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

pub(super) fn unstable_snapshot_subtree(node: &Rc<Node>) -> bool {
    node.lifecycle_state.strategy.get() == Strategy::Live
        || node
            .picture
            .get()
            .is_some_and(|picture| picture.effects.backdrop.is_some())
        || node.members.borrow().iter().any(unstable_snapshot_subtree)
}

pub(super) fn element_evidence(node: &Rc<Node>, map: Matrix3d) -> Evidence<LayerSnapshotContent> {
    if unstable_snapshot_subtree(node) {
        Evidence::AlwaysChanged(never_same())
    } else {
        Evidence::Exact(layer_snapshot_content(node, map))
    }
}

/// `node`'s elements as `render_source` draws them under `map` (its own
/// layout space: the snapshot's).
pub(super) fn elements_of(node: &Rc<Node>, picture: &Picture, map: Matrix3d) -> Elements {
    let normalised = layer_snapshot_content(node, map);
    let picture_evidence = if picture.effects.backdrop.is_some() {
        Evidence::AlwaysChanged(never_same())
    } else {
        Evidence::Exact((
            normalised.picture.clone(),
            node.lifecycle_state.strategy.get(),
        ))
    };
    // The own plane draws what its texture holds: its records and tiles. A
    // version or generation moved by a member (an invalidation passed up)
    // changes neither; a texture waiting to be recorded again counts as
    // changed, as does a plane drawn live.
    let own = node.own.borrow().clone();
    let plane = if node.lifecycle_state.strategy.get() == Strategy::Live || own.is_invalidated() {
        Evidence::AlwaysChanged(never_same())
    } else {
        Evidence::Exact(PlaneContent {
            id: own.id(),
            generation: own.generation(),
            records: own.record_count(),
            invalidated: false,
            tiles: tile_generations(node, None),
        })
    };
    let to_own = map * picture.composite.transform.to_matrix();
    let own_painted = picture.effects.painted_bounds(
        picture.geometry.content_bounds,
        picture.geometry.cache_bounds,
    );
    let plane_rect = ClipPolygon::mapped_rect(to_own.flatten(), own_painted.expand(node.reach()))
        .map_or(own_painted, |shown| shown.bounds());
    let carried = map * picture.children;
    let members = node
        .members
        .borrow()
        .iter()
        .map(|member| {
            let attachment = member.attachment.get();
            let to_member = carried * then(picture.perspective, matrix_of(attachment.relative));
            (
                member.id.raw(),
                clipped(footprint(member, to_member), attachment.clip, carried),
                element_evidence(member, to_member),
            )
        })
        .collect();
    let member_textures = node
        .members
        .borrow()
        .iter()
        .map(|member| member.own.borrow().id())
        .collect();
    Elements {
        picture: picture_evidence,
        plane,
        plane_rect,
        members,
        member_textures,
    }
}

/// What changed between the elements a version was taken from and those
/// of now, in the snapshot's space: a member that joins, its footprint; one
/// that leaves, its old one; one that moved, grew, shrank or changed what it
/// draws from, both; the own plane likewise. Everything when the source's
/// own picture changed or its members were drawn in another order.
pub(super) fn damage_between(before: &Elements, now: &Elements) -> Damage {
    if before.picture != now.picture {
        return Damage::Whole;
    }
    let mut damage = Damage::None;
    if before.plane != now.plane || before.plane_rect != now.plane_rect {
        damage.add(&Damage::Regions(vec![before.plane_rect, now.plane_rect]));
    }
    let find = |members: &[(u64, Damage, Evidence<LayerSnapshotContent>)], key: u64| {
        members.iter().position(|(other, _, _)| *other == key)
    };
    let kept_before: Vec<u64> = before
        .members
        .iter()
        .map(|(key, _, _)| *key)
        .filter(|key| find(&now.members, *key).is_some())
        .collect();
    let kept_now: Vec<u64> = now
        .members
        .iter()
        .map(|(key, _, _)| *key)
        .filter(|key| find(&before.members, *key).is_some())
        .collect();
    if kept_before != kept_now {
        return Damage::Whole;
    }
    for (key, footprint, stamp) in &now.members {
        match find(&before.members, *key).map(|at| &before.members[at]) {
            None => damage.add(footprint),
            Some((_, old, old_stamp)) => {
                if old != footprint || old_stamp != stamp {
                    damage.add(old);
                    damage.add(footprint);
                }
            }
        }
    }
    for (key, old, _) in &before.members {
        if find(&now.members, *key).is_none() {
            damage.add(old);
        }
    }
    damage
}

/// Whether `damage` reaches `part` (its gutter included), with two texels
/// of margin for what drawing at a fractional place spreads.
pub(super) fn damages(damage: &Damage, part: &Part, scale: f32) -> bool {
    match damage {
        Damage::None => false,
        Damage::Whole => true,
        Damage::Regions(regions) => {
            let margin = 2.0 / scale.max(f32::MIN_POSITIVE);
            let rect = part.rect.expand(margin);
            regions.iter().any(|region| {
                region.x < rect.x + rect.width
                    && rect.x < region.x + region.width
                    && region.y < rect.y + rect.height
                    && rect.y < region.y + region.height
            })
        }
    }
}

/// The version a boundary takes a snapshot against: what it holds, its
/// textures, and what it was taken from.
#[derive(Debug)]
pub(super) struct Previous {
    pub(super) holds: Option<Held>,
    pub(super) published: Vec<TextureCache>,
    pub(super) elements: Option<Elements>,
}

/// What a boundary did with a snapshot's source (`take_snapshot`).
pub(super) enum Taken {
    /// Closed (a layer that was drawn and is gone) or drawn by no frame:
    /// nothing to read.
    Nothing,
    /// Too large for even the smallest part: nothing to read, logged.
    Refused,
    /// Exceeded the aggregate snapshot storage budget so no part fits:
    /// nothing to read, logged.
    BudgetRefused,
    /// The source as published, taken alike: the published parts stand.
    Unchanged { held: Held, budget_capped: bool },
    /// Taken anew: each part either kept from the published version (no
    /// change damaged it) or recorded into a texture no published version
    /// holds; whether every part was recorded, what it was taken from (a
    /// layer's), and how many parts were kept.
    Anew {
        held: Held,
        textures: Vec<TextureCache>,
        cacheable: bool,
        elements: Option<Box<Elements>>,
        reused: u64,
        budget_capped: bool,
    },
}

/// Takes `source` as the frame before `frame` completed it, unless
/// it is the same as `holds`, into `targets` (grown to its parts), never
/// into the textures being read. A layer is drawn as a backdrop root is
/// behind its panes (`render_source`: its own plane without its own
/// effects, then its members) in its own layout space, over its extent
/// grown by its members' overflow (`overflowing`), at its texture scale,
/// with the pictures its textures were recorded for (`as_last_drawn`); a
/// pane inside it, drawn inside the capture, keeps the backdrop it was last
/// drawn with. A texture no layer draws is copied
/// texel for texel. Also whether a layer drew it.
#[allow(clippy::too_many_arguments)]
pub(super) fn take_snapshot<R: SnapshotRenderer>(
    renderer: &mut R,
    frame: u64,
    source: &TextureCache,
    was_layer: bool,
    previous: &Previous,
    spares: &mut Vec<TextureCache>,
    restored: bool,
    demands: &[DemandRegion],
    budget_bytes: u64,
) -> (Taken, bool) {
    let holds = previous.holds.as_ref();
    let store = renderer.frames_of();
    let dormant = lock(&registry_of(renderer))
        .dormant_sources
        .remove(&source.id());
    // A 3D context's root (noted in `RUNTIMES`, not as a layer): its planes,
    // when this renderer drew it.
    let context = context_entry(store, source.id()).and_then(|context| context.node.upgrade());
    if let Some(node) = context
        && let Some(taken) = take_context(renderer, &node, holds, spares, demands, budget_bytes)
    {
        return (taken, true);
    }
    let entry = layer_entry(store, source.id());
    // A source only another renderer (another window's) drew lies in that
    // window's pixels: never taken as this one's. Until
    // The cross-window transport carries it, it reads nothing, reported once.
    if entry.is_none() && drawn_elsewhere(store, source.id()) {
        note_foreign(renderer.snapshots(), source.id());
        return (Taken::Nothing, true);
    }
    match entry {
        // A layer's texture whose layer is gone is a closed source:
        // nothing, not the texture it left. Its noting is kept while read.
        // Its widget state having left the tree since the last boundary,
        // it is still here (`CLOSING`): taken as last drawn, it is
        // gone from the next boundary on.
        Some(entry) => match entry.node.upgrade() {
            Some(node) => {
                let dormant = dormant.filter(|_| previous.holds.is_none());
                let previous = dormant.as_ref().unwrap_or(previous);
                let outcome = if restored {
                    take_layer(
                        renderer,
                        &node,
                        &entry,
                        previous,
                        spares,
                        demands,
                        budget_bytes,
                    )
                } else {
                    as_last_drawn(&node, frame, || {
                        take_layer(
                            renderer,
                            &node,
                            &entry,
                            previous,
                            spares,
                            demands,
                            budget_bytes,
                        )
                    })
                };
                // A new reader lifetime gets a new version, even when it can use
                // exactly the native source parts the previous lifetime completed.
                let outcome = match (outcome, dormant) {
                    (
                        Taken::Unchanged {
                            held,
                            budget_capped,
                        },
                        Some(prior),
                    ) => Taken::Anew {
                        held,
                        reused: prior.published.len() as u64,
                        textures: prior.published,
                        cacheable: true,
                        elements: prior.elements.map(Box::new),
                        budget_capped,
                    },
                    (outcome, _) => outcome,
                };
                (outcome, true)
            }
            None => (Taken::Nothing, true),
        },
        None if was_layer => (Taken::Nothing, true),
        None => (
            take_texture(renderer, source, holds, spares, budget_bytes),
            false,
        ),
    }
}

/// Reuse only completed source evidence. Physical viewport tile eviction
/// does not alter an immutable source already published in full. Pending
/// invalidation likewise describes future raster work, not completed pixels.
/// Every replaced tile generation calls [`Node::changed`]; `content_version` and
/// the own texture's record count therefore remain mandatory exact witnesses.
/// This directional predicate does not change equality used by other caches.
pub(super) fn same_completed_snapshot(before: &SnapshotContent, now: &SnapshotContent) -> bool {
    if before == now {
        return true;
    }
    match (before, now) {
        (SnapshotContent::Layer(before), SnapshotContent::Layer(now)) => {
            same_completed_layer(before, now)
        }
        _ => false,
    }
}

pub(super) fn same_completed_layer(
    before: &LayerSnapshotContent,
    now: &LayerSnapshotContent,
) -> bool {
    let own = if before.strategy == Strategy::Tiled && now.strategy == Strategy::Tiled {
        before.own.0 == now.own.0
            && before.own.2 == now.own.2
            && now.tiles.iter().all(|(key, generation, _)| {
                before
                    .tiles
                    .binary_search_by_key(key, |(key, _, _)| *key)
                    .is_ok_and(|index| before.tiles[index].1 == *generation)
            })
    } else {
        before.own == now.own && before.tiles == now.tiles
    };
    own && before.identity == now.identity
        && before.picture == now.picture
        && before.strategy == now.strategy
        && before.content_version == now.content_version
        && before.list_version == now.list_version
        && before.members.len() == now.members.len()
        && before
            .members
            .iter()
            .zip(&now.members)
            .all(|((old_clip, old), (clip, member))| {
                old_clip == clip && same_completed_layer(old, member)
            })
}

/// An idle source may lose viewport tiles or move without replacing its
/// completed pixels. Use the same source-local evidence as a returning reader.
pub(super) fn dormant_source_matches(node: &Rc<Node>, previous: &Previous) -> bool {
    let Some(held) = &previous.holds else {
        return false;
    };
    let SnapshotContent::Layer(before) = &held.content else {
        return false;
    };
    if node.lifecycle_state.strategy.get() != Strategy::Tiled {
        return false;
    }
    let Some(picture) = node.picture.get() else {
        return false;
    };
    let Some(own) = picture.composite.transform.flatten().inverse() else {
        return false;
    };
    held.extent == overflowing(node, &picture)
        && held.scale.to_bits() == picture.geometry.texture_scale.to_bits()
        && same_completed_layer(
            before,
            &layer_snapshot_content(node, matrix_of_homography(own)),
        )
}

/// Whether two snapshots hold the same projected content. Placement is a
/// separate record: moving unchanged pixels must not record, compare or
/// copy them again.
pub(super) fn content_alike(a: &Held, b: &Held) -> bool {
    a.extent == b.extent
        && a.scale.to_bits() == b.scale.to_bits()
        && a.parts == b.parts
        && same_completed_snapshot(&a.content, &b.content)
}

pub(super) fn placement_alike(a: &Held, b: &Held) -> bool {
    a.to_root == b.to_root
        && a.layout_origin == b.layout_origin
        && a.window_scale.to_bits() == b.window_scale.to_bits()
}

/// The source subtree exactly as `render_source` places it in the snapshot's
/// source space. Absolute placement of the source root is cancelled by
/// `map`; placement of members inside it remains part of the pixels.
pub(super) fn layer_snapshot_content(node: &Rc<Node>, map: Matrix3d) -> LayerSnapshotContent {
    let mut picture = node.picture.get();
    let members = if let Some(picture) = picture.as_mut() {
        let own = picture.composite.transform.to_matrix();
        picture.composite.opacity = 1.0;
        picture.composite.transform = Transform::from(map * own);
        let carried = map * picture.children;
        picture.children = carried;
        node.members
            .borrow()
            .iter()
            .map(|member| {
                let attachment = member.attachment.get();
                let to_member = carried * then(picture.perspective, matrix_of(attachment.relative));
                (attachment.clip, layer_snapshot_content(member, to_member))
            })
            .collect()
    } else {
        Vec::new()
    };
    let own = node.own.borrow().clone();
    LayerSnapshotContent {
        identity: node.id.raw(),
        picture,
        own: (
            own.id(),
            own.generation(),
            own.record_count(),
            own.is_invalidated(),
        ),
        tiles: tile_generations(node, None),
        strategy: node.lifecycle_state.strategy.get(),
        content_version: node.damage_state.content_version.get(),
        list_version: node.lifecycle_state.list_version.get(),
        members,
    }
}

pub(super) fn snapshot_damage(
    previous: &Previous,
    elements: &Elements,
    extent: Rectangle,
    scale: f32,
) -> Damage {
    match (previous.holds.as_ref(), &previous.elements) {
        (Some(holds), Some(before))
            if holds.scale.to_bits() == scale.to_bits()
                && holds.extent.x.to_bits() == extent.x.to_bits()
                && holds.extent.y.to_bits() == extent.y.to_bits() =>
        {
            damage_between(before, elements)
        }
        _ => Damage::Whole,
    }
}

pub(super) fn layer_snapshot_stamp(node: &Rc<Node>, picture: &Picture) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    node.total_version().hash(&mut hasher);
    total_records(node).hash(&mut hasher);
    hash_picture(picture, &mut hasher);
    hasher.finish()
}

/// Whether `node` or any visible descendant tiled layer intersecting `viewport`
/// (in snapshot space under `to_current`) is missing a current tile required to
/// capture `viewport` at `device_scale`.
fn subtree_has_incomplete_tiles<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &R,
    to_current: Matrix3d,
    clip: Option<&ClipPolygon>,
    viewport: Rectangle,
    device_scale: f32,
    is_root: bool,
) -> bool {
    let Some(picture) = node.picture.get() else {
        return false;
    };
    if picture.hidden {
        return false;
    }
    let own_map = to_current * picture.composite.transform.to_matrix();
    let own_clip = if is_root {
        None
    } else {
        match picture.crop {
            None => clip.cloned(),
            Some(crop) => {
                let Some(frame) = ClipPolygon::mapped_rect(own_map.flatten(), crop) else {
                    return false;
                };
                match clip {
                    Some(c) => Some(match c.intersect(&frame) {
                        Some(both) => both,
                        None => return false,
                    }),
                    None => Some(frame),
                }
            }
        }
    };
    if node.lifecycle_state.strategy.get() == Strategy::Tiled {
        let grid = super::addressed(node, &picture);
        let composite = picture
            .composite
            .clone()
            .transform(Transform::from(own_map))
            .clip(own_clip);
        let check_viewport = if picture.effects.has_text_shadow() {
            super::render::text_shadow_input_rect(&picture, viewport)
        } else {
            viewport
        };
        let needed = if super::directly_reads(node, renderer) {
            super::native_visible_tiles(&grid, &composite, check_viewport)
        } else {
            super::visible_tiles(&grid, &composite, check_viewport, device_scale)
        };
        let version = node.tile_state.version.get();
        let recorded = node.tile_state.tiles.borrow();
        let missing = needed.iter().any(|tile| {
            recorded
                .get(&tile.key)
                .is_none_or(|entry| entry.version != version || !renderer.holds(&entry.cache))
        });
        if missing {
            return true;
        }
    }
    let carried = to_current * picture.children;
    let members = node.members.borrow().clone();
    for member in &members {
        let Some((to_member, member_clip)) =
            member_frame(member, carried, picture.perspective, clip)
        else {
            continue;
        };
        if subtree_has_incomplete_tiles(
            member,
            renderer,
            to_member,
            member_clip.as_ref(),
            viewport,
            device_scale,
            false,
        ) {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn take_layer<R: SnapshotRenderer>(
    renderer: &mut R,
    node: &Rc<Node>,
    entry: &TiledSource,
    previous: &Previous,
    spares: &mut Vec<TextureCache>,
    demands: &[DemandRegion],
    budget_bytes: u64,
) -> Taken {
    let holds = previous.holds.as_ref();
    if let Some(taken) = take_context(renderer, node, holds, spares, demands, budget_bytes) {
        return taken;
    }
    let Some(picture) = node.picture.get() else {
        return Taken::Nothing;
    };
    let extent = overflowing(node, &picture);
    let scale = picture.geometry.texture_scale;
    let texels = |v: f32| {
        u32::try_from((v * scale).round() as i64)
            .unwrap_or(u32::MAX)
            .max(1)
    };
    let size = Size::new(texels(extent.width), texels(extent.height));
    // Where the frame drew it: its layout space to the window's logical
    // pixels.
    let Some(to_root) = to_root(renderer, entry) else {
        return Taken::Nothing;
    };
    let Some(own) = picture.composite.transform.flatten().inverse() else {
        return Taken::Nothing;
    };
    let stamp = layer_snapshot_stamp(node, &picture);
    let map = matrix_of_homography(own);
    let content = SnapshotContent::Layer(Box::new(layer_snapshot_content(node, map)));
    // P records alone do not identify a backdrop subtree's completed pixels:
    // its immutable selected B can change while every P allocation is kept.
    // Such subtrees already use AlwaysChanged element evidence below. Do not
    // bypass that capture with a weaker content-only shortcut; the resulting
    // native comparison still establishes the feedback fixed point.
    let content_is_complete = !unstable_snapshot_subtree(node);
    let window_scale = renderer.snapshots().completed_window_scale();
    let setting = crate::diagnostics::settings().snapshot_tiling;
    let fits = renderer.fits(size);
    let large = is_large_snapshot(size, budget_bytes);
    let (tiles, reuse) = snapshot_layout(fits, large);
    let use_region = (setting == crate::diagnostics::SnapshotTiling::Auto && large)
        || rgba_bytes(size) > budget_bytes;
    let demanded_rects = use_region
        .then(|| {
            resolve_demanded_rects(
                demands,
                extent,
                picture.layout_origin,
                to_root,
                window_scale,
                scale,
            )
        })
        .flatten();
    let (parts, budget_capped) = snapshot_parts_bounded(
        renderer,
        extent,
        scale,
        size,
        tiles,
        demanded_rects.as_deref(),
        budget_bytes,
    );
    if budget_capped && parts.is_empty() {
        return Taken::BudgetRefused;
    }

    let same_content = content_is_complete
        && holds.is_some_and(|holds| {
            !holds.incomplete_tiles
                && holds.extent == extent
                && holds.scale.to_bits() == scale.to_bits()
                && holds.parts == parts
                && same_completed_snapshot(&holds.content, &content)
        });
    if same_content {
        return Taken::Unchanged {
            held: Held {
                extent,
                layout_origin: picture.layout_origin,
                window_scale,
                scale,
                parts,
                to_root,
                stamp,
                content,
                placed: false,
                source_frame: 0,
                incomplete_tiles: false,
            },
            budget_capped,
        };
    }

    let elements = elements_of(node, &picture, map);
    let damage = snapshot_damage(previous, &elements, extent, scale);
    let mut held = Held {
        extent,
        layout_origin: picture.layout_origin,
        window_scale,
        scale,
        parts,
        to_root,
        stamp,
        content,
        placed: false,
        source_frame: 0,
        incomplete_tiles: false,
    };
    if content_is_complete
        && holds.is_some_and(|holds| !holds.incomplete_tiles && content_alike(holds, &held))
    {
        return Taken::Unchanged {
            held,
            budget_capped,
        };
    }
    // Copy-on-write: a part of the published version on the same
    // texel grid that no change since damaged is kept, shared with it.
    let prior_incomplete = holds.is_some_and(|holds| holds.incomplete_tiles);
    let kept = |part: &Part| {
        if !reuse || prior_incomplete || damages(&damage, part, scale) {
            return None;
        }
        let at = holds?.parts.iter().position(|old| old == part)?;
        previous.published.get(at).cloned()
    };
    if has_tiled_layer(node) {
        held.incomplete_tiles = held.parts.iter().any(|part| {
            if kept(part).is_some_and(|texture| renderer.holds(&texture)) {
                return false;
            }
            subtree_has_incomplete_tiles(
                node,
                renderer,
                map,
                None,
                part.rect,
                picture.geometry.texture_scale,
                true,
            )
        });
    }
    let (textures, cacheable, reused) = take_parts(renderer, &held, spares, kept, |r, viewport| {
        render_source(node, r, map, viewport, Some(&elements));
    });
    Taken::Anew {
        held,
        textures,
        cacheable,
        elements: Some(Box::new(elements)),
        reused,
        budget_capped,
    }
}

/// The exact context inputs in the same source-local coordinates in which
/// `take_context` records them. Absolute translation is placement state;
/// removing the snapshot extent's origin lets a pure move reuse identical
/// projected pixels, while every transform, clip, sample owner and cache
/// generation that can change a byte remains structural evidence.
pub(super) fn context_snapshot_content(
    pieces: &[(Vec<ContextPlane>, ClipPolygon)],
    extent: Rectangle,
) -> Option<ContextSnapshotContent> {
    let affine =
        iced_animate::transform::Affine::with_translation(Vector::new(-extent.x, -extent.y));
    let matrix = Matrix3d::with_translation(-extent.x, -extent.y, 0.0);
    let pieces = pieces
        .iter()
        .map(|(planes, shown)| {
            let shown = shown.map_affine(affine)?;
            let planes = planes
                .iter()
                .map(|plane| {
                    let mut plane = plane.clone();
                    plane.carry(matrix);
                    plane.clip = match &plane.clip {
                        Some(clip) => Some(clip.map_affine(affine)?),
                        None => None,
                    };
                    Some(plane)
                })
                .collect::<Option<Vec<_>>>()?;
            Some((planes, shown))
        })
        .collect::<Option<Vec<_>>>()?;
    let mut caches = Vec::new();
    let mut reusable = true;
    for (planes, _) in &pieces {
        for plane in planes {
            reusable &= context_plane_cache_versions(plane, &mut caches);
        }
    }
    Some(ContextSnapshotContent {
        pieces,
        caches,
        reusable,
    })
}

/// A 3D context's root, taken as glass reads one (`flatten_context_for_glass`):
/// its planes as last drawn, projected, over the device pixels they cover,
/// one texel per device pixel. A context has no flat layout space of its
/// own: its snapshot lies in the space its planes were projected into (the
/// root's logical pixels), placed from there to device pixels. `None` when
/// `node` established no context.
#[allow(clippy::too_many_lines)] // one context taken, top to bottom
pub(super) fn take_context<R: SnapshotRenderer>(
    renderer: &mut R,
    node: &Rc<Node>,
    holds: Option<&Held>,
    spares: &mut Vec<TextureCache>,
    demands: &[DemandRegion],
    budget_bytes: u64,
) -> Option<Taken> {
    use iced_animate::transform::Affine;
    use std::hash::{Hash, Hasher};
    let own = node.own.borrow().id();
    let root = context_entry(renderer.frames_of(), own)
        .is_some_and(|context| context.node.strong_count() > 0);
    if !root || node.context_state.context.borrow().is_none() {
        return None;
    }
    let Some(layout_origin) = node.picture.get().map(|picture| picture.layout_origin) else {
        return Some(Taken::Nothing);
    };
    // The source is the last completed context, not a rerender at a scale
    // the reader happened to adopt before this boundary. Prefer its direct
    // window part; a context drawn only into recordings uses its last part's
    // target scale. Every part's map still resolves independently below.
    let device = {
        let parts = node.context_state.parts.borrow();
        parts
            .iter()
            .rev()
            .find(|part| part.space.is_none())
            .or_else(|| parts.last())
            .map_or(renderer.scale_factor(), |part| part.scale)
    };
    if !device.is_finite() || device <= 0.0 {
        return Some(Taken::Nothing);
    }
    let current = Affine::with_scale(device, device) * Affine::from(renderer.transformation());
    let Some(back) = current.inverse() else {
        return Some(Taken::Nothing);
    };
    let pieces = context_pieces(node, renderer, back);
    let Some(shown) = pieces
        .iter()
        .map(|(_, shown)| shown.bounds())
        .reduce(|a, b| a.union(&b))
    else {
        return Some(Taken::Nothing);
    };
    // On the device's pixel grid.
    let (x0, y0) = ((shown.x * device).floor(), (shown.y * device).floor());
    let (x1, y1) = (
        ((shown.x + shown.width) * device).ceil(),
        ((shown.y + shown.height) * device).ceil(),
    );
    let projected = Rectangle {
        x: x0 / device,
        y: y0 / device,
        width: (x1 - x0).max(1.0) / device,
        height: (y1 - y0).max(1.0) / device,
    };
    // Context snapshots retain pixels normalized to the projected extent's
    // corner. Public S_ctx is instead the parent's flattened plane relative
    // to the context root's authored layout box. Express that box
    // origin in this normalized storage: b - projected.min. A pure move
    // shifts both by the same amount, keeps this offset and Vc stable, and
    // changes only the `to_root` placement below. Negative overflow before
    // the box therefore never becomes S_ctx(0, 0).
    let extent = Rectangle::new(Point::ORIGIN, projected.size());
    let size = Size::new((x1 - x0).max(1.0) as u32, (y1 - y0).max(1.0) as u32);
    let window_scale = renderer.snapshots().completed_window_scale();
    let stored_layout_origin =
        Point::new(layout_origin.x - projected.x, layout_origin.y - projected.y);
    let to_root = Homography::from(
        Affine::from(renderer.transformation())
            * Affine::with_translation(Vector::new(projected.x, projected.y)),
    );
    let setting = crate::diagnostics::settings().snapshot_tiling;
    let large = is_large_snapshot(size, budget_bytes);
    let tiles =
        (setting == crate::diagnostics::SnapshotTiling::Auto && large).then_some(SNAPSHOT_TILE);
    let use_region = (setting == crate::diagnostics::SnapshotTiling::Auto && large)
        || rgba_bytes(size) > budget_bytes;
    let demanded_rects = use_region
        .then(|| {
            resolve_demanded_rects(
                demands,
                extent,
                stored_layout_origin,
                to_root,
                window_scale,
                device,
            )
        })
        .flatten();
    let (parts, budget_capped) = snapshot_parts_bounded(
        renderer,
        extent,
        device,
        size,
        tiles,
        demanded_rects.as_deref(),
        budget_bytes,
    );
    if budget_capped && parts.is_empty() {
        return Some(Taken::BudgetRefused);
    }
    let Some(content) = context_snapshot_content(&pieces, projected) else {
        return Some(Taken::Refused);
    };
    let structurally_reusable = content.reusable;
    let stamp = {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for (planes, shown) in &pieces {
            hash_clip_polygon(shown, &mut hasher);
            for plane in planes {
                hash_context_plane(plane, &mut hasher);
                (
                    plane.cache.id(),
                    plane.cache.record_count(),
                    plane.cache.generation(),
                )
                    .hash(&mut hasher);
            }
        }
        hasher.finish()
    };
    let held = Held {
        extent,
        layout_origin: stored_layout_origin,
        window_scale,
        scale: device,
        parts,
        // Source-local projected pixels to the window's logical pixels.
        to_root,
        stamp,
        content: SnapshotContent::Context(Box::new(content)),
        placed: false,
        source_frame: 0,
        incomplete_tiles: false,
    };
    if structurally_reusable && holds.is_some_and(|holds| content_alike(holds, &held)) {
        return Some(Taken::Unchanged {
            held,
            budget_capped,
        });
    }
    let targets: Vec<TextureCache> = held.parts.iter().map(|_| spare(spares)).collect();
    let mut cacheable = true;
    for (target, part) in targets.iter().zip(&held.parts) {
        // Each plane carried into the snapshot's texel grid and cut to the
        // region its piece shows, as glass draws them: every part in the
        // one grid, from the extent's corner, placed in it by whole texels
        // (`record_in_grid`).
        let shift = Matrix3d::with_translation(-projected.x, -projected.y, 0.0);
        let to_texture = Affine::with_translation(Vector::new(-projected.x, -projected.y));
        let region = part.rect;
        let drawn: Vec<Vec<ContextPlane>> = pieces
            .iter()
            .map(|(planes, shown)| {
                planes
                    .iter()
                    .filter_map(|plane| {
                        let clip = match &plane.clip {
                            Some(clip) => clip.intersect(shown)?,
                            None => shown.clone(),
                        };
                        let mut plane = plane.clone();
                        plane.carry(shift);
                        plane.clip = Some(clip.map_affine(to_texture)?);
                        Some(plane)
                    })
                    .collect()
            })
            .collect();
        target.invalidate();
        let record = renderer.record_in_grid(target, part.size, device, part.grid, |r| {
            with_capturing(|| {
                crate::record::without_placing(|| {
                    for planes in &drawn {
                        r.draw_context(planes, region);
                    }
                });
            });
        });
        lock(&registry_of(renderer)).records += 1;
        cacheable &= !matches!(record, Record::Uncacheable);
    }
    Some(Taken::Anew {
        held,
        textures: targets,
        cacheable,
        elements: None,
        reused: 0,
        budget_capped,
    })
}

pub(super) fn take_texture<R: SnapshotRenderer>(
    renderer: &mut R,
    source: &TextureCache,
    holds: Option<&Held>,
    spares: &mut Vec<TextureCache>,
    budget_bytes: u64,
) -> Taken {
    use iced_animate::transform::Affine;
    use std::hash::{Hash, Hasher};
    let Some((size, scale)) = renderer.recorded_of(source) else {
        return Taken::Nothing;
    };
    let Some(placement) = renderer.placement_of(source.id()) else {
        return Taken::Nothing;
    };
    if rgba_bytes(size) > budget_bytes {
        return Taken::BudgetRefused;
    }
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    let extent = Rectangle::new(
        Point::ORIGIN,
        Size::new(
            size.width.max(1) as f32 / scale,
            size.height.max(1) as f32 / scale,
        ),
    );
    // The store places a texture in the window's logical pixels, from its
    // normalised coordinates; the snapshot lies in its logical pixels.
    let to_root =
        placement * Homography::from(Affine::with_scale(1.0 / extent.width, 1.0 / extent.height));
    let stamp = {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (source.id(), source.record_count()).hash(&mut hasher);
        hasher.finish()
    };
    let held = Held {
        extent,
        layout_origin: Point::ORIGIN,
        window_scale: renderer.snapshots().completed_window_scale(),
        scale,
        parts: vec![Part {
            rect: extent,
            size,
            own: None,
            grid: (0, 0),
        }],
        to_root,
        stamp,
        content: SnapshotContent::Texture {
            id: source.id(),
            generation: source.generation(),
            records: source.record_count(),
            size,
        },
        placed: false,
        source_frame: 0,
        incomplete_tiles: false,
    };
    if holds.is_some_and(|holds| content_alike(holds, &held)) {
        return Taken::Unchanged {
            held,
            budget_capped: false,
        };
    }
    // The renderer's own tier, resolved: an automatic `Snap` reads
    // bilinearly.
    let quality = renderer.read_quality();
    let (textures, cacheable, _) = take_parts(
        renderer,
        &held,
        spares,
        |_| None,
        |r, viewport| {
            r.draw_cached_in_viewport(source, extent, extent, viewport, Composite::new(quality));
        },
    );
    Taken::Anew {
        held,
        textures,
        cacheable,
        elements: None,
        reused: 0,
        budget_capped: false,
    }
}

/// A texture to record a snapshot part into: a spare that nothing else
/// holds — a reader or a transfer still holding a texture of a replaced
/// version keeps it as it was until it lets go — else a new one.
pub(super) fn spare(spares: &mut Vec<TextureCache>) -> TextureCache {
    while let Some(texture) = spares.pop() {
        if texture.is_sole_handle() {
            return texture;
        }
    }
    TextureCache::new()
}

/// See `testing::hold_snapshot`.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn hold_snapshot<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Vec<TextureCache> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    registry
        .snapshots
        .get(&source.id())
        .filter(|snapshot| snapshot.holds.is_some())
        .map(|snapshot| snapshot.published.clone())
        .unwrap_or_default()
}

/// Retains the exact published native snapshot pixels, including lazily
/// built mip levels. Diagnostics use this to prove that a publication held
/// across later boundaries cannot be backed by a recycled source texture.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn hold_snapshot_state<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Option<(std::sync::Arc<crate::snapshot::Pixels>, SourceHeld)> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    let snapshot = registry.snapshots.get(&source.id())?;
    Some((
        snapshot.pixels.clone()?,
        SourceHeld::from(snapshot.holds.as_ref()?),
    ))
}

/// The own textures of the members `source`'s published snapshot on
/// `renderer` was taken with, in paint order (`testing::snapshot_members`);
/// `None` when none is published or it was not taken from a layer's
/// members (a texture, a 3D context).
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn snapshot_members<R: SnapshotRenderer>(
    renderer: &R,
    source: &TextureCache,
) -> Option<Vec<TextureCacheId>> {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    registry
        .snapshots
        .get(&source.id())
        .filter(|snapshot| snapshot.holds.is_some())
        .and_then(|snapshot| snapshot.elements.as_ref())
        .map(|elements| elements.member_textures.clone())
}

/// Records each of `held`'s parts with `draw` (in the snapshot's space, cut
/// to the part) — inside a capture, placing nothing it composites
/// (`record::without_placing`) — unless `kept` names a texture of the
/// published version that already holds it, which is then shared, as
/// long as the store still holds it. A part recorded goes into a spare (a
/// texture no published version holds), else a new texture: never into one
/// being read. Also whether every part was recorded, and how many were
/// kept.
pub(super) fn take_parts<R: SnapshotRenderer>(
    renderer: &mut R,
    held: &Held,
    spares: &mut Vec<TextureCache>,
    kept: impl Fn(&Part) -> Option<TextureCache>,
    mut draw: impl FnMut(&mut R, Rectangle),
) -> (Vec<TextureCache>, bool, u64) {
    let mut textures = Vec::with_capacity(held.parts.len());
    let mut cacheable = true;
    let mut reused = 0;
    for part in &held.parts {
        if let Some(texture) = kept(part).filter(|texture| renderer.holds(texture)) {
            textures.push(texture);
            reused += 1;
            continue;
        }
        let target = spare(spares);
        target.invalidate();
        // Every part in the snapshot's one texel grid, from the extent's
        // corner, as the snapshot in one texture is recorded: the
        // same translation for all, and the part's place in the grid by
        // whole texels, so no part computes a position another would not.
        let origin = Vector::new(-held.extent.x, -held.extent.y);
        let record = renderer.record_in_grid(&target, part.size, held.scale, part.grid, |r| {
            r.with_translation(origin, |r| {
                with_capturing(|| {
                    crate::record::without_placing(|| draw(r, part.rect));
                });
            });
        });
        lock(&registry_of(renderer)).records += 1;
        cacheable &= !matches!(record, Record::Uncacheable);
        textures.push(target);
    }
    (textures, cacheable, reused)
}

/// Notes where a snapshot in one texture lies, as a composite of it would,
/// so a pane of glass reads it (`draw_frosted`) — placed as `flatten_for_glass`
/// places a flattened picture. Only outside any recording (a boundary
/// before anything is drawn): whether it was noted.
pub(super) fn place_for_glass<R: SnapshotRenderer>(
    renderer: &mut R,
    texture: &TextureCache,
    held: &Held,
) -> bool {
    use iced_animate::transform::Affine;
    let [part] = held.parts.as_slice() else {
        return false;
    };
    if part.own.is_some() || renderer.recording().is_some() {
        return false;
    }
    // The store's placements are in the window's logical pixels, as the
    // snapshot's is: carried back through the current transformation.
    let Some(back) = Affine::from(renderer.transformation()).inverse() else {
        return false;
    };
    let placed = Transform::from(matrix_of_homography(Homography::from(back) * held.to_root));
    renderer.note_placed(texture, part.rect, placed);
    renderer.placement_of(texture.id()).is_some()
}

/// The frame boundary: before anything of a frame is drawn,
/// once per frame of a renderer, every snapshot some reader asked for in the
/// frame before or in this frame's update is taken from its source as the
/// frame before completed it, into the textures not being read — every
/// capture sees the snapshots published at the last boundary, readers inside
/// a captured source included — and all are published together, so a cycle
/// (A reads B, B reads A) reads one boundary's snapshots throughout. Each new
/// snapshot is compared with the one it replaces, exactly; one known
/// to be the same keeps the published texture. Snapshots no reader asked for
/// are let go of.
#[allow(clippy::too_many_lines)] // one boundary, read top to bottom
pub(crate) fn publish_feedback<R: SnapshotRenderer>(renderer: &mut R) {
    let frame = renderer.frame();
    let store = renderer.frames_of();
    // Prune UI-thread runtime entries of any store dropped on another thread.
    prune_runtimes();
    let shared = registry_of(renderer);
    if lock(&shared).published.replace(frame) == Some(frame) {
        return;
    }
    ensure_runtime(renderer.snapshots());
    take_decided(renderer, &shared);
    // A foreign reader can be the first reader of an otherwise idle source.
    // Turn every coalesced domain demand into this store's ordinary snapshot
    // request before choosing the boundary's keys; no live texture is
    // exported and no partial publication becomes eligible.
    {
        let mut registry = lock(&shared);
        for snapshot in registry.snapshots.values_mut() {
            snapshot.publication_demands.clear();
        }
    }
    let demands = renderer.demanded_source_publications();
    for demand in &demands {
        let _ = demand_snapshot(renderer, &demand.source, None);
        let mut registry = lock(&shared);
        if let Some(snapshot) = registry.snapshots.get_mut(&demand.source.id()) {
            snapshot.publication_demands.clone_from(&demand.regions);
        }
    }
    let demanded: std::collections::HashMap<_, _> = demands
        .into_iter()
        .map(|demand| {
            (
                demand.source.id(),
                (demand.uses_placement, demand.requires_transfer),
            )
        })
        .collect();
    let mut keys: Vec<TextureCacheId> = {
        let mut registry = lock(&shared);
        let Registry {
            snapshots,
            dormant_sources,
            retired_version,
            ..
        } = &mut *registry;
        snapshots.retain(|_, snapshot| {
            let wanted = snapshot.wanted.saturating_add(1) >= frame;
            if wanted {
                snapshot
                    .local_demands
                    .retain(|_, (last_frame, _)| last_frame.saturating_add(1) >= frame);
            } else {
                if snapshot.holds.as_ref().is_some_and(|held| {
                    matches!(&held.content, SnapshotContent::Layer(layer) if layer.strategy == Strategy::Tiled)
                }) {
                    dormant_sources.insert(snapshot.source.id(), Previous {
                        holds: snapshot.holds.take(),
                        published: std::mem::take(&mut snapshot.published),
                        elements: snapshot.elements.take(),
                    });
                }
                *retired_version = (*retired_version)
                    .max(snapshot.content_version)
                    .max(snapshot.placement_version);
            }
            wanted
        });
        dormant_sources.retain(|id, previous| {
            layer_entry(store, *id)
                .and_then(|entry| entry.node.upgrade())
                .is_some_and(|node| {
                    as_last_drawn(&node, frame, || dormant_source_matches(&node, previous))
                })
        });
        registry.snapshots.keys().copied().collect()
    };
    keys.sort_unstable_by_key(|id| id.sort_key());
    // Gone layers' notings stand for their closure while some live
    // renderer of the thread reads them.
    let read: std::collections::HashSet<TextureCacheId> = RUNTIMES.with(|runtimes| {
        runtimes
            .borrow()
            .values()
            .filter_map(|runtime| runtime.registry.upgrade())
            .flat_map(|registry| {
                lock(&registry)
                    .snapshots
                    .keys()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .collect()
    });
    RUNTIMES.with(|runtimes| {
        for runtime in runtimes.borrow_mut().values_mut() {
            runtime
                .layers
                .retain(|id, entry| entry.node.strong_count() > 0 || read.contains(id));
        }
    });
    let taken = capture_feedback(renderer, &shared, &keys, frame, false);
    adopt_feedback(renderer, &shared, taken, frame);
    trim_dormant_to_budget(&shared, snapshot_budget_bytes());
    // Publish only complete payloads after the boundary adopted all parts.
    // A never-published source (version zero) is not an unavailable payload;
    // a source that closed after publication has a newer version with no
    // held picture and is published explicitly as closed.
    let completed: Vec<_> = {
        let registry = lock(&shared);
        let generation = u64::try_from(registry.id)
            .expect("snapshot store identity does not fit a publication generation");
        registry
            .snapshots
            .iter()
            .filter_map(|(&source, snapshot)| {
                if snapshot.content_version == 0 {
                    return None;
                }
                let (uses_placement, requires_transfer) = *demanded.get(&source)?;
                Some((
                    source,
                    SnapshotVersion {
                        generation,
                        content: snapshot.content_version,
                        placement: if uses_placement {
                            snapshot.placement_version
                        } else {
                            0
                        },
                    },
                    snapshot.holds.as_ref().map(SourceHeld::from),
                    snapshot.published.clone(),
                    requires_transfer,
                ))
            })
            .collect()
    };
    for (source, version, held, textures, requires_transfer) in completed {
        if held
            .as_ref()
            .is_some_and(|held| held.parts.len() != textures.len())
        {
            continue;
        }
        let transfer = crate::TransferSnapshot {
            source,
            version,
            held,
            images: std::sync::Arc::from([]),
            #[cfg(feature = "wgpu")]
            gpu_images: None,
        };
        // Same-store readers select the immutable textures from this store
        // and need only coherent Held/Vc/Vp metadata. Publish that local
        // payload first; staging host bytes is exclusively cross-device or
        // software foreign-reader work and must not be charged to local or
        // same-device sibling GPU readers.
        let _ = renderer.publish_source_transfer(transfer.clone());
        if !requires_transfer {
            continue;
        }
        let need = renderer.source_transfer_needed(source, version);
        if !need.any() {
            continue;
        }
        // Same-device sibling GPU readers adopt the published immutable
        // GPU texture views directly with zero CPU readback or staging.
        if need.gpu_share {
            let _ = renderer.complete_gpu_source_transfer(transfer.clone(), &textures);
        }
        // A missing backend image makes the entire transfer incomplete. The
        // prior complete version remains selected. GPU implementations stage
        // the complete set asynchronously and publish only from completion.
        if need.host_bytes {
            crate::diagnostics::add(|local| &local.transport_exports, 1);
            let _ = renderer.complete_source_transfer(transfer, &textures);
        }
    }
    // Adoption/export above is the boundary state readers in this frame
    // select. Freezing earlier (when the previous frame was presented)
    // would add a frame of latency and make first-use timing observable.
    renderer.freeze_source_publication_boundary();
    // Every source that left the tree before this boundary has been taken
    // as the frame before completed it: the next boundary finds it closed.
    release_closing(store);
}

/// Evicts dormant snapshots when active + dormant retained bytes exceed
/// `budget_bytes`.
fn trim_dormant_to_budget(shared: &Shared, budget_bytes: u64) {
    let mut registry = lock(shared);
    let active_bytes: u64 = registry
        .snapshots
        .values()
        .filter_map(|snapshot| snapshot.holds.as_ref())
        .fold(0_u64, |acc, held| acc.saturating_add(held_bytes(held)));
    let mut dormant_bytes: u64 = registry
        .dormant_sources
        .values()
        .filter_map(|previous| previous.holds.as_ref())
        .fold(0_u64, |acc, held| acc.saturating_add(held_bytes(held)));
    if active_bytes.saturating_add(dormant_bytes) <= budget_bytes {
        return;
    }
    let mut keys: Vec<TextureCacheId> = registry.dormant_sources.keys().copied().collect();
    keys.sort_unstable_by_key(|id| id.sort_key());
    for id in keys {
        if active_bytes.saturating_add(dormant_bytes) <= budget_bytes {
            break;
        }
        if let Some(removed) = registry.dormant_sources.remove(&id)
            && let Some(held) = removed.holds.as_ref()
        {
            dormant_bytes = dormant_bytes.saturating_sub(held_bytes(held));
        }
    }
}

/// Coalesces a snapshot's local and publication demands into a deduplicated
/// list (short-circuiting to `[DemandRegion::Whole]` if any reader requires
/// the whole source).
fn coalesced_demands(snapshot: &Snapshot) -> Vec<DemandRegion> {
    let mut out = Vec::new();
    for demand in snapshot
        .local_demands
        .values()
        .map(|(_, region)| *region)
        .chain(snapshot.publication_demands.iter().copied())
    {
        if matches!(demand, DemandRegion::Whole) {
            return vec![DemandRegion::Whole];
        }
        if !out.contains(&demand) {
            out.push(demand);
        }
    }
    out
}

/// Total RGBA8 bytes retained across all active and dormant snapshot parts in
/// `renderer`'s store (`testing::snapshot_retained_bytes`).
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn snapshot_retained_bytes<R: SnapshotRenderer>(renderer: &R) -> u64 {
    let registry = registry_of(renderer);
    let registry = lock(&registry);
    let active: u64 = registry
        .snapshots
        .values()
        .filter_map(|snapshot| snapshot.holds.as_ref())
        .fold(0_u64, |acc, held| acc.saturating_add(held_bytes(held)));
    let dormant: u64 = registry
        .dormant_sources
        .values()
        .filter_map(|previous| previous.holds.as_ref())
        .fold(0_u64, |acc, held| acc.saturating_add(held_bytes(held)));
    active.saturating_add(dormant)
}

pub(super) type TakenSnapshot = (TextureCacheId, Taken, bool, Option<u64>);

pub(super) fn capture_feedback<R: SnapshotRenderer>(
    renderer: &mut R,
    shared: &Shared,
    keys: &[TextureCacheId],
    frame: u64,
    restore_prior: bool,
) -> Vec<TakenSnapshot> {
    let total_budget = snapshot_budget_bytes();
    let baseline_other: u64 = {
        let registry = lock(shared);
        registry
            .snapshots
            .iter()
            .filter(|(id, _)| !keys.contains(id))
            .filter_map(|(_, snapshot)| snapshot.holds.as_ref())
            .fold(0_u64, |acc, held| acc.saturating_add(held_bytes(held)))
    };
    let mut used_in_boundary = 0_u64;
    let mut taken = Vec::new();
    let started = std::time::Instant::now();
    let mut anew = false;
    for &key in keys {
        let Some((source, was_layer, previous, mut spares, demands)) =
            lock(shared).snapshots.get_mut(&key).map(|snapshot| {
                snapshot.attempted_frame = Some(frame);
                (
                    snapshot.source.clone(),
                    snapshot.was_layer,
                    Previous {
                        holds: snapshot.holds.clone(),
                        published: snapshot.published.clone(),
                        elements: snapshot.elements.clone(),
                    },
                    // What this boundary does not record into is let go of.
                    std::mem::take(&mut snapshot.spares),
                    coalesced_demands(snapshot),
                )
            })
        else {
            continue;
        };
        let remaining_budget =
            total_budget.saturating_sub(baseline_other.saturating_add(used_in_boundary));
        let (outcome, layer, inputs) = if restore_prior {
            let Some(node) = prior_completed_layer(renderer.frames_of(), source.id(), frame) else {
                continue;
            };
            as_last_drawn(&node, frame, || {
                let (outcome, layer) = take_snapshot(
                    renderer,
                    frame,
                    &source,
                    was_layer,
                    &previous,
                    &mut spares,
                    true,
                    &demands,
                    remaining_budget,
                );
                let inputs = snapshot_inputs(&source, renderer.frames_of());
                (outcome, layer, inputs)
            })
        } else {
            let (outcome, layer) = take_snapshot(
                renderer,
                frame,
                &source,
                was_layer,
                &previous,
                &mut spares,
                false,
                &demands,
                remaining_budget,
            );
            let inputs = snapshot_inputs(&source, renderer.frames_of());
            (outcome, layer, inputs)
        };
        if let Taken::Unchanged { held, .. } | Taken::Anew { held, .. } = &outcome {
            used_in_boundary = used_in_boundary.saturating_add(held_bytes(held));
        }
        anew |= matches!(outcome, Taken::Anew { .. });
        drop(spares);
        taken.push((key, outcome, layer, inputs));
    }
    if anew {
        let mut registry = lock(shared);
        if registry.captured_frame != Some(frame) {
            registry.boundaries += 1;
            registry.captured_frame = Some(frame);
        }
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        registry.nanos = registry.nanos.saturating_add(nanos);
    }
    taken
}

pub(super) fn adopt_feedback<R: SnapshotRenderer>(
    renderer: &mut R,
    shared: &Shared,
    taken: Vec<TakenSnapshot>,
    frame: u64,
) {
    for (key, outcome, layer, inputs) in taken {
        // The comparison with the published snapshot, made before anything
        // is published.
        let same = match &outcome {
            Taken::Anew {
                held,
                textures,
                cacheable: true,
                ..
            } => {
                let published = {
                    let registry = lock(shared);
                    registry.snapshots.get(&key).and_then(|snapshot| {
                        let alike = snapshot.holds.as_ref().is_some_and(|holds| {
                            holds.extent == held.extent
                                && holds.scale.to_bits() == held.scale.to_bits()
                                && holds.parts == held.parts
                        });
                        alike.then(|| snapshot.published.clone())
                    })
                };
                match published {
                    Some(published) if !crate::diagnostics::settings().feedback_never_same => {
                        compare_parts(renderer, shared, key, frame, textures, &published)
                    }
                    _ => Some(false),
                }
            }
            _ => None,
        };
        if let Taken::Anew { reused, .. } = &outcome {
            lock(shared).reused += reused;
        }
        let published = {
            let mut registry = lock(shared);
            let retired_version = registry.retired_version;
            registry.snapshots.get_mut(&key).is_some_and(|snapshot| {
                adopt(
                    snapshot,
                    outcome,
                    same,
                    layer,
                    inputs,
                    frame,
                    retired_version,
                )
            })
        };
        if !published {
            continue;
        }
        // Content published or its placement changed: where the immutable
        // pixels lie for same-renderer glass.
        let (texture, held) = {
            let registry = lock(shared);
            let snapshot = &registry.snapshots[&key];
            (snapshot.published.first().cloned(), snapshot.holds.clone())
        };
        if let (Some(texture), Some(held)) = (texture, held) {
            let placed = place_for_glass(renderer, &texture, &held);
            if let Some(holds) = lock(shared)
                .snapshots
                .get_mut(&key)
                .and_then(|snapshot| snapshot.holds.as_mut())
            {
                holds.placed = placed;
            }
        }
    }
}

/// Only an explicit begin permits the later pre-draw local admission phase.
pub(crate) fn begin_local_read_phase<R: SnapshotRenderer>(renderer: &R) {
    lock(&registry_of(renderer)).late_record_epoch = Some(crate::record::next_epoch());
}

/// A late first demand is admitted only at the first reset after begin, and
/// only for a layer whose completed records still predate this frame.
pub(super) fn prior_completed_layer(
    store: usize,
    source: TextureCacheId,
    frame: u64,
) -> Option<Rc<Node>> {
    fn prior(node: &Rc<Node>, store: usize, frame: u64) -> bool {
        if layer_entry(store, node.own.borrow().id()).is_some_and(|entry| entry.frame >= frame)
            || node
                .context_state
                .parts
                .borrow()
                .iter()
                .any(|part| part.frame >= frame)
        {
            return false;
        }
        let members = node.members_as_drawn();
        members.iter().all(|member| prior(member, store, frame))
    }
    let entry = layer_entry(store, source)?;
    if entry.frame >= frame {
        return None;
    }
    let node = entry.node.upgrade()?;
    // A dual layer/context registration must name the same retained owner;
    // the outer restoration then also covers take_snapshot's context branch.
    let same_context_owner = context_entry(store, source).is_none_or(|context| {
        context
            .node
            .upgrade()
            .is_some_and(|context| Rc::ptr_eq(&context, &node))
    });
    if !same_context_owner {
        return None;
    }
    prior(&node, store, frame).then_some(node)
}

pub(crate) fn publish_late_local_reads<R: SnapshotRenderer>(renderer: &mut R) {
    let frame = renderer.frame();
    let store = renderer.frames_of();
    let shared = registry_of(renderer);
    if lock(&shared).published != Some(frame) {
        return;
    }
    let demands = renderer.demanded_source_publications();
    let mut keys = Vec::new();
    let mut captured = Vec::new();
    let mut prior_records = false;
    for demand in demands {
        let source = demand.source;
        let key = source.id();
        let Some(frozen) = renderer.late_local_source_version(key) else {
            continue;
        };
        if lock(&shared)
            .snapshots
            .get(&key)
            .is_some_and(|snapshot| snapshot.attempted_frame == Some(frame))
        {
            // Replacing the entire UI can release its last lease before
            // begin_frame. The store still captured the preceding frame,
            // even though no reader requested its metadata at the boundary.
            if frozen.content == 0 {
                captured.push(key);
            }
            continue;
        }
        let Some(_) = prior_completed_layer(store, key, frame) else {
            continue;
        };
        if !prior_records {
            let Some(epoch) = lock(&shared).late_record_epoch else {
                continue;
            };
            if !renderer.records_precede(epoch) {
                continue;
            }
            prior_records = true;
        }
        let _ = demand_snapshot(renderer, &source, None);
        {
            let mut registry = lock(&shared);
            let Some(snapshot) = registry.snapshots.get_mut(&key) else {
                continue;
            };
            snapshot.publication_demands = demand.regions;
            if snapshot.content_version != 0 || snapshot.holds.is_some() {
                continue;
            }
        }
        keys.push(key);
    }
    keys.sort_unstable_by_key(|id| id.sort_key());
    let taken = capture_feedback(renderer, &shared, &keys, frame, true);
    adopt_feedback(renderer, &shared, taken, frame);
    trim_dormant_to_budget(&shared, snapshot_budget_bytes());
    let transfers: Vec<_> = {
        let registry = lock(&shared);
        let generation = u64::try_from(registry.id).expect("snapshot store identity fits u64");
        keys.into_iter()
            .chain(captured)
            .filter_map(|source| {
                let snapshot = registry.snapshots.get(&source)?;
                Some(crate::TransferSnapshot {
                    source,
                    version: SnapshotVersion {
                        generation,
                        content: snapshot.content_version,
                        placement: snapshot.placement_version,
                    },
                    held: Some(SourceHeld::from(snapshot.holds.as_ref()?)),
                    images: std::sync::Arc::from([]),
                    #[cfg(feature = "wgpu")]
                    gpu_images: None,
                })
            })
            .collect()
    };
    for transfer in transfers {
        let _ = renderer.publish_late_local_source(transfer);
    }
}

/// Adopts what a boundary took of a snapshot's source (`take_snapshot`) and
/// whether it is known the same as the published one (`same`): whether a
/// new version was published (to place for glass). A version once
/// published is never written: a new one replaces it, sharing the textures
/// it kept of it, and the replaced version's other textures become spares
/// for the next boundary to record into.
pub(super) fn replace_snapshot_pixels(
    snapshot: &mut Snapshot,
    prior: Option<&std::sync::Arc<crate::snapshot::Pixels>>,
) {
    let held = SourceHeld::from(
        snapshot
            .holds
            .as_ref()
            .expect("published snapshot pixels need held grid metadata"),
    );
    snapshot.pixels = Some(std::sync::Arc::new(crate::snapshot::Pixels::successor(
        snapshot.content_version,
        snapshot.published.clone(),
        &held,
        prior,
    )));
}

pub(super) fn bump_snapshot_version(version: &mut u64, kind: &str) {
    *version = version
        .checked_add(1)
        .unwrap_or_else(|| panic!("snapshot {kind} version space exhausted"));
}

pub(super) fn adopt_snapshot_placement(
    held: &mut Held,
    before: Option<&Held>,
    version: &mut u64,
    frame: u64,
) -> bool {
    let changed = before.is_some_and(|before| !placement_alike(before, held));
    if changed {
        held.placed = false;
        held.source_frame = frame;
        bump_snapshot_version(version, "placement");
    } else if let Some(before) = before {
        held.placed = before.placed;
        held.source_frame = before.source_frame;
    }
    changed
}

pub(super) fn unpublished_textures(
    textures: &[TextureCache],
    of: Vec<TextureCache>,
) -> Vec<TextureCache> {
    of.into_iter()
        .filter(|texture| textures.iter().all(|other| other.id() != texture.id()))
        .collect()
}

pub(super) fn note_snapshot_refusal(snapshot: &mut Snapshot, refused: bool) {
    if refused && !snapshot.refused {
        log::error!(
            "{}: the snapshot of this source does not fit even the smallest \
             part a texture holds; its readers read nothing",
            snapshot.source.id()
        );
    }
    snapshot.refused = refused;
}

pub(super) fn note_snapshot_budget(snapshot: &mut Snapshot, capped: bool) {
    if capped && !snapshot.budget_warned {
        log::warn!(
            "{}: snapshot capture reached the aggregate snapshot storage budget ({} bytes); \
             excess snapshot parts were omitted",
            snapshot.source.id(),
            snapshot_budget_bytes()
        );
    }
    snapshot.budget_capped = capped;
    snapshot.budget_warned = capped;
}

/// Spares retained after adopting a snapshot update; empty when the snapshot is
/// budget-capped or an older reader still retains the prior pixel owner.
fn retained_spares(
    keep: bool,
    published: &[TextureCache],
    candidates: Vec<TextureCache>,
) -> Vec<TextureCache> {
    if !keep {
        return Vec::new();
    }
    let mut spares = unpublished_textures(published, candidates);
    spares.truncate(published.len());
    spares
}

#[allow(clippy::too_many_lines)]
pub(super) fn adopt(
    snapshot: &mut Snapshot,
    outcome: Taken,
    same: Option<bool>,
    layer: bool,
    inputs: Option<u64>,
    frame: u64,
    retired_version: u64,
) -> bool {
    let before = snapshot.holds.clone();
    snapshot.was_layer = layer;
    if snapshot.inputs != inputs {
        snapshot.steady_since = frame;
    }
    snapshot.inputs = inputs;
    let refused = matches!(outcome, Taken::Refused);
    note_snapshot_refusal(snapshot, refused);
    match outcome {
        Taken::Nothing | Taken::Refused | Taken::BudgetRefused => {
            note_snapshot_budget(snapshot, matches!(outcome, Taken::BudgetRefused));
            let changed = before.is_some() || !snapshot.published.is_empty();
            snapshot.holds = None;
            snapshot.published.clear();
            snapshot.spares.clear();
            snapshot.pixels = None;
            snapshot.elements = None;
            snapshot.results.clear();
            snapshot.inputs = None;
            if changed {
                bump_snapshot_version(&mut snapshot.content_version, "content");
                bump_snapshot_version(&mut snapshot.placement_version, "placement");
            }
            false
        }
        Taken::Unchanged {
            mut held,
            budget_capped,
        } => {
            note_snapshot_budget(snapshot, budget_capped);
            let placement_changed = adopt_snapshot_placement(
                &mut held,
                before.as_ref(),
                &mut snapshot.placement_version,
                frame,
            );
            snapshot.holds = Some(held);
            note_result(snapshot, frame, false);
            placement_changed
        }
        Taken::Anew {
            mut held,
            textures,
            cacheable,
            elements,
            budget_capped,
            ..
        } => {
            note_snapshot_budget(snapshot, budget_capped);
            let elements = elements.map(|elements| *elements);
            if !cacheable {
                let changed = before.is_some() || !snapshot.published.is_empty();
                snapshot.spares = retained_spares(!budget_capped, &snapshot.published, textures);
                snapshot.holds = None;
                snapshot.pixels = None;
                snapshot.elements = None;
                if changed {
                    bump_snapshot_version(&mut snapshot.content_version, "content");
                    bump_snapshot_version(&mut snapshot.placement_version, "placement");
                }
                return false;
            }
            if let Some(same) = same {
                note_result(snapshot, frame, !same);
            }
            // Known the same, taken alike: the published textures stand, so
            // nothing drawn from them changes, and the new ones are spares.
            // Not known (the GPU answers later): the new version is
            // published, equal or not.
            if same == Some(true) {
                let placement_changed = adopt_snapshot_placement(
                    &mut held,
                    before.as_ref(),
                    &mut snapshot.placement_version,
                    frame,
                );
                snapshot.holds = Some(held);
                snapshot.spares = retained_spares(!budget_capped, &snapshot.published, textures);
                snapshot.elements = elements;
                return placement_changed;
            }
            held.placed = false;
            held.source_frame = frame;
            // A reader may retain the prior content-version owner beyond
            // this boundary. Its level-zero handles are then immutable:
            // do not turn replaced targets into recording spares while the
            // old Arc exists. Clean tiles shared into the successor remain
            // in `published` and are excluded by `not_in` below.
            let old_pixels = snapshot.pixels.take();
            let old_is_retained = old_pixels
                .as_ref()
                .is_some_and(|pixels| std::sync::Arc::strong_count(pixels) > 1);
            let replaced = std::mem::replace(&mut snapshot.published, textures);
            snapshot.spares = retained_spares(
                !old_is_retained && !budget_capped,
                &snapshot.published,
                replaced,
            );
            snapshot.holds = Some(held);
            snapshot.elements = elements;
            if snapshot.content_version == 0 {
                snapshot.content_version = retired_version;
                snapshot.placement_version = retired_version;
            }
            bump_snapshot_version(&mut snapshot.content_version, "content");
            bump_snapshot_version(&mut snapshot.placement_version, "placement");
            replace_snapshot_pixels(snapshot, old_pixels.as_ref());
            true
        }
    }
}

/// A snapshot's new parts (`targets`, taken at boundary `frame`) against the
/// published ones, which are the complete state the next frame reads: every
/// texel's values, alpha included, their sizes, scales and formats,
/// exact, no hash. `Some(true)`: the same; `Some(false)`: not; `None`: left
/// on the GPU, the answer to come under tags (`take_decided`).
pub(super) fn compare_parts<R: SnapshotRenderer>(
    renderer: &mut R,
    shared: &Shared,
    key: TextureCacheId,
    frame: u64,
    targets: &[TextureCache],
    published: &[TextureCache],
) -> Option<bool> {
    if targets.len() != published.len() {
        return Some(false);
    }
    let mut left = 0;
    let mut changed = false;
    for (target, published) in targets.iter().zip(published) {
        // A tile kept from the published version is that version's.
        if target.id() == published.id() {
            continue;
        }
        // Unique, so a store's results (`TextureRenderer::take_changes`)
        // name its own comparisons.
        let tag = {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        };
        if let Some(differs) = renderer.compare_textures(target, published, tag) {
            changed |= differs;
        } else {
            left += 1;
            let _ = lock(shared).comparisons.insert(tag, (key, frame));
        }
    }
    if left == 0 {
        return Some(!changed);
    }
    let _ = lock(shared).deciding.insert((key, frame), (left, changed));
    None
}

/// Hands the comparisons the GPU has decided since the last boundary
/// to the snapshots that asked for them, by tag: a boundary's result once
/// all its parts are back.
pub(super) fn take_decided<R: SnapshotRenderer>(renderer: &mut R, shared: &Shared) {
    let decided = renderer.take_changes();
    if decided.is_empty() {
        return;
    }
    let mut guard = lock(shared);
    let registry = &mut *guard;
    for (tag, changed) in decided {
        let Some((key, boundary)) = registry.comparisons.remove(&tag) else {
            continue;
        };
        let Some(entry) = registry.deciding.get_mut(&(key, boundary)) else {
            continue;
        };
        entry.0 = entry.0.saturating_sub(1);
        entry.1 |= changed;
        let (left, changed) = *entry;
        if left > 0 {
            continue;
        }
        let _ = registry.deciding.remove(&(key, boundary));
        if let Some(snapshot) = registry.snapshots.get_mut(&key) {
            note_result(snapshot, boundary, changed);
        }
    }
    let snapshots = &registry.snapshots;
    registry
        .comparisons
        .retain(|_, (key, _)| snapshots.contains_key(key));
    registry
        .deciding
        .retain(|(key, _), _| snapshots.contains_key(key));
}

/// Keeps a decided comparison: the newest few, by boundary frame.
pub(super) fn note_result(snapshot: &mut Snapshot, boundary: u64, changed: bool) {
    snapshot.results.retain(|(frame, _)| *frame != boundary);
    snapshot.results.push((boundary, changed));
    snapshot.results.sort_unstable_by_key(|(frame, _)| *frame);
    let excess = snapshot.results.len().saturating_sub(8);
    let _ = snapshot.results.drain(..excess);
}

/// What a snapshot's source draws from: every layer of the source by
/// version, own texture records, tiles and picture, its backdrops that are
/// not snapshot reads by their stamps, and where it was drawn; a texture no
/// layer draws, by its record and placement. `None` once the source is gone.
/// A change here is an input change: a snapshot is no fixed point until one
/// taken wholly after it compares unchanged.
pub(super) fn snapshot_inputs(source: &TextureCache, store: usize) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    fn walk(root: &Rc<Node>, hasher: &mut std::collections::hash_map::DefaultHasher) {
        let mut root_prefix: Option<u64> = None;
        let mut stack = vec![(Rc::clone(root), true)];
        while let Some((node, escapes_root)) = stack.pop() {
            node.damage_state.version.get().hash(hasher);
            let own = node.own.borrow().clone();
            (own.id(), own.record_count()).hash(hasher);
            if node.tile_state.tiles.borrow().is_empty() {
                0_u8.hash(hasher);
            } else {
                1_u8.hash(hasher);
                tile_generations(&node, None).hash(hasher);
            }
            let picture = node.picture.get();
            hash_opt_picture(picture.as_ref(), hasher);
            hash_attachment(node.attachment.get(), hasher);
            if let Some(picture) = &picture
                && let Some((_, backdrop)) = &picture.effects.backdrop
            {
                let fed = backdrop.source().is_some();
                if !fed {
                    if escapes_root {
                        root_prefix
                            .get_or_insert_with(|| prefix_stamp(root))
                            .hash(hasher);
                    }
                    backdrop_source_stamp(&node).hash(hasher);
                }
            }
            let child_escapes = escapes_root && !picture.as_ref().is_some_and(is_backdrop_root);
            let members = node.members.borrow();
            stack.extend(members.iter().rev().map(|m| (Rc::clone(m), child_escapes)));
        }
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    match layer_entry(store, source.id()) {
        Some(entry) => {
            hash_entry_placement(entry.to_device, entry.space, &mut hasher);
            walk(&entry.node.upgrade()?, &mut hasher);
        }
        None => (source.id(), source.record_count()).hash(&mut hasher),
    }
    Some(hasher.finish())
}

/// Whether anything of a snapshot's source is to be recorded again before
/// the next draw: a texture invalidated, which the inputs at the last
/// boundary cannot show yet.
pub(super) fn inputs_pending(source: &TextureCache, store: usize) -> bool {
    fn walk(node: &Rc<Node>) -> bool {
        node.own.borrow().is_invalidated() || node.members.borrow().iter().any(walk)
    }
    match layer_entry(store, source.id()).and_then(|entry| entry.node.upgrade()) {
        Some(node) => walk(&node),
        None => source.is_invalidated(),
    }
}

impl Node {
    /// Whether a snapshot read needs another frame, asked
    /// once per frame (on `RedrawRequested`). Nothing taken yet: one more
    /// while a layer draws the source (the next boundary takes it). Else it
    /// stops only at an established fixed point of the source's snapshot: the newest decided comparison found a snapshot equal to the
    /// one before it, every input of the source stayed the same from the
    /// frame before that snapshot's predecessor until now, and nothing of
    /// the source is waiting to be recorded. A result about an older
    /// snapshot says nothing of inputs that came after it, and a result not
    /// yet back from the GPU keeps the read running. For feedback, a frame
    /// not asked for by the feedback may have changed the source: one more
    /// is asked. Feedback that never reaches a fixed point (oscillating, or
    /// always changing) runs on.
    pub(crate) fn feedback_redraw(&self, frame: u64) -> bool {
        let Some((store, key, feedback, last_demand)) = self
            .glass_state
            .backdrop_history
            .borrow()
            .as_ref()
            .map(|reader| {
                (
                    reader.store.clone(),
                    reader.source,
                    reader.feedback,
                    reader.last_demand,
                )
            })
        else {
            return false;
        };
        // The renderer is gone: nothing left to read.
        let Some(shared) = store.upgrade() else {
            return false;
        };
        let store_id = shared_id(&shared);
        let (requested, state) = {
            let registry = lock(&shared);
            // Whether this frame was asked for by a snapshot read of this
            // renderer — any, not only this one: two feedback reads each
            // taking the frame the other asked for as unasked would ask in
            // turn for ever (the cross-scene cycle that never settled).
            let requested = registry.asked.is_some_and(|(latest, previous)| {
                frame
                    .checked_sub(1)
                    .is_some_and(|before| latest == before || previous == before)
            });
            let state = registry.snapshots.get(&key).map(|snapshot| {
                let uncovered = !snapshot.budget_capped
                    && snapshot.holds.as_ref().is_some_and(|held| {
                        held.incomplete_tiles
                            || !parts_cover_demand(
                                &held.parts,
                                held.extent,
                                held.layout_origin,
                                held.to_root,
                                held.window_scale,
                                held.scale,
                                last_demand,
                            )
                    });
                (
                    snapshot.holds.is_some(),
                    snapshot.results.last().copied(),
                    snapshot.inputs,
                    snapshot.steady_since,
                    snapshot.source.clone(),
                    snapshot.budget_capped,
                    uncovered,
                )
            });
            (requested, state)
        };
        let ask = match state {
            None | Some((false, _, _, _, _, true, _)) => false,
            Some((false, _, _, _, source, false, _)) => layer_entry(store_id, source.id())
                .is_some_and(|entry| entry.node.strong_count() > 0),
            Some((true, last, inputs, steady_since, source, _, uncovered)) => {
                let now = snapshot_inputs(&source, store_id);
                let pending = inputs_pending(&source, store_id);
                let fixed = last.is_some_and(|(boundary, changed)| {
                    !changed && steady_since.saturating_add(1) <= boundary
                }) && inputs == now
                    && !pending
                    && !uncovered;
                // Its widget state left the tree: the next boundary
                // takes it as last drawn, and the one after publishes its
                // absence, which this asks for.
                let closing = is_closing(store_id, source.id());
                // The source is gone: nothing left to run.
                now.is_some() && (closing || (feedback && !requested) || !fixed)
            }
        };
        if ask {
            let mut registry = lock(&shared);
            let entry = registry.asked.get_or_insert((frame, frame));
            if entry.0 != frame {
                *entry = (frame, entry.0);
            }
        }
        ask
    }
}

#[cfg(test)]
mod snapshot_part_tests {
    use super::*;

    #[test]
    fn complete_snapshot_allocation_bounds_requested_side() {
        let under_64 = |size: Size<u32>| size.width <= 64 && size.height <= 64;
        assert_eq!(bounded_snapshot_side(32, under_64), 32);
        assert_eq!(bounded_snapshot_side(128, under_64), 32);
        assert_eq!(bounded_snapshot_side(0, under_64), 1);

        let under_1_120 = |size: Size<u32>| size.width <= 1_120 && size.height <= 1_120;
        assert_eq!(bounded_snapshot_side(1_024, under_1_120), 1_024);
    }

    #[test]
    fn one_owned_texel_is_the_explicit_smallest_valid_snapshot() {
        let under_five = |size: Size<u32>| size.width <= 5 && size.height <= 5;
        assert_eq!(bounded_snapshot_side(1, under_five), 1);

        let below_one_plus_halo = |size: Size<u32>| size.width <= 4 && size.height <= 4;
        assert!(
            std::panic::catch_unwind(|| {
                bounded_snapshot_side(32, below_one_plus_halo);
            })
            .is_err()
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn bounded_parts_restrict_giant_sources_to_intersecting_tiles_only() {
        let renderer = crate::renderer::headless_tiny_skia();

        // 64 × 20,000 source with a single small reader near y = 0..8.
        let tall_extent = Rectangle::new(Point::ORIGIN, Size::new(64.0, 20_000.0));
        let tall_size = Size::new(64, 20_000);
        let top_demand = [Rectangle::new(Point::new(10.0, 10.0), Size::new(8.0, 8.0))];
        let (parts, capped) = snapshot_parts_bounded(
            &renderer,
            tall_extent,
            1.0,
            tall_size,
            Some(SNAPSHOT_TILE),
            Some(&top_demand),
            MAX_SNAPSHOT_BYTES,
        );
        assert!(!capped);
        assert_eq!(parts.len(), 1);
        assert!(parts[0].rect.y + parts[0].rect.height < 600.0);
        assert!(part_bytes(&parts[0]) < 1024 * 1024);

        // 800 × 1,000,000 source with two disjoint readers (near top and y = 500,000).
        let huge_extent = Rectangle::new(Point::ORIGIN, Size::new(800.0, 1_000_000.0));
        let huge_size = Size::new(800, 1_000_000);
        let disjoint = [
            Rectangle::new(Point::new(10.0, 10.0), Size::new(8.0, 8.0)),
            Rectangle::new(Point::new(10.0, 500_010.0), Size::new(8.0, 8.0)),
        ];
        let (parts, capped) = snapshot_parts_bounded(
            &renderer,
            huge_extent,
            1.0,
            huge_size,
            Some(SNAPSHOT_TILE),
            Some(&disjoint),
            MAX_SNAPSHOT_BYTES,
        );
        assert!(!capped);
        assert!(parts.len() <= 4, "got {} parts", parts.len());
        let total: u64 = parts.iter().map(part_bytes).sum();
        assert!(total < 5 * 1024 * 1024, "total bytes {total}");
        assert!(
            parts
                .iter()
                .all(|part| part.rect.y + part.rect.height < 900_000.0),
            "no unreferenced tail tile should be partitioned"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn bounded_parts_enforce_byte_budget_on_unbounded_giant_source() {
        let renderer = crate::renderer::headless_tiny_skia();
        let huge_extent = Rectangle::new(Point::ORIGIN, Size::new(800.0, 1_000_000.0));
        let huge_size = Size::new(800, 1_000_000);
        let budget = 4 * 1024 * 1024;
        let (parts, capped) = snapshot_parts_bounded(
            &renderer,
            huge_extent,
            1.0,
            huge_size,
            Some(SNAPSHOT_TILE),
            None,
            budget,
        );
        assert!(capped);
        let total: u64 = parts.iter().map(part_bytes).sum();
        assert!(
            total > 0 && total <= budget,
            "total {total} exceeded budget {budget}"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn parts_cover_demand_detects_movement_past_captured_tiles() {
        let renderer = crate::renderer::headless_tiny_skia();
        let extent = Rectangle::new(Point::ORIGIN, Size::new(64.0, 20_000.0));
        let size = Size::new(64, 20_000);
        let top = DemandRegion::window_logical(Rectangle::new(
            Point::new(8.0, 8.0),
            Size::new(12.0, 12.0),
        ));
        let resolved = resolve_demanded_rects(
            &[top],
            extent,
            Point::ORIGIN,
            Homography::IDENTITY,
            1.0,
            1.0,
        )
        .expect("bounded demand");
        let (parts, capped) = snapshot_parts_bounded(
            &renderer,
            extent,
            1.0,
            size,
            Some(SNAPSHOT_TILE),
            Some(&resolved),
            MAX_SNAPSHOT_BYTES,
        );
        assert!(!capped);
        assert!(parts_cover_demand(
            &parts,
            extent,
            Point::ORIGIN,
            Homography::IDENTITY,
            1.0,
            1.0,
            top,
        ));
        let moved = DemandRegion::window_logical(Rectangle::new(
            Point::new(8.0, 4_000.0),
            Size::new(12.0, 12.0),
        ));
        assert!(!parts_cover_demand(
            &parts,
            extent,
            Point::ORIGIN,
            Homography::IDENTITY,
            1.0,
            1.0,
            moved,
        ));
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn broad_finite_demand_on_million_square_source_stops_at_budget_quickly() {
        let renderer = crate::renderer::headless_tiny_skia();
        let extent = Rectangle::new(Point::ORIGIN, Size::new(1_000_000.0, 1_000_000.0));
        let size = Size::new(1_000_000, 1_000_000);
        let broad = [extent];

        let started = std::time::Instant::now();
        let (parts, capped) = snapshot_parts_bounded(
            &renderer,
            extent,
            1.0,
            size,
            Some(SNAPSHOT_TILE),
            Some(&broad),
            MAX_SNAPSHOT_BYTES,
        );
        let elapsed = started.elapsed();

        assert!(capped, "broad demand on 1M×1M source must hit byte budget");
        assert!(
            parts.len() <= 126 && !parts.is_empty(),
            "expected at most 126 full 516×516 tiles under 128 MiB, got {}",
            parts.len()
        );
        let total: u64 = parts.iter().map(part_bytes).sum();
        assert!(
            total <= MAX_SNAPSHOT_BYTES,
            "retained {total} bytes exceeded {MAX_SNAPSHOT_BYTES}"
        );
        // Verify strict ascending `(row, col)` order and uniqueness.
        let mut prev: Option<(i32, i32)> = None;
        for part in &parts {
            let key = (part.grid.1, part.grid.0);
            if let Some(prev) = prev {
                assert!(
                    key > prev,
                    "parts must be strictly ordered: {prev:?} -> {key:?}"
                );
            }
            prev = Some(key);
        }
        assert!(
            elapsed < std::time::Duration::from_millis(50),
            "exact-budget row sweep should complete in sub-millisecond time, took {elapsed:?}"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn sparse_overlapping_and_disjoint_demands_preserve_row_col_order_and_deduplicate() {
        let renderer = crate::renderer::headless_tiny_skia();
        let extent = Rectangle::new(Point::ORIGIN, Size::new(1_000_000.0, 1_000_000.0));
        let size = Size::new(1_000_000, 1_000_000);
        // Intentionally out-of-order, overlapping, and separated by ~900,000px
        // of empty vertical space.
        let rects = [
            Rectangle::new(Point::new(10.0, 950_000.0), Size::new(100.0, 100.0)),
            Rectangle::new(Point::new(500.0, 10.0), Size::new(600.0, 100.0)),
            Rectangle::new(Point::new(10.0, 10.0), Size::new(600.0, 100.0)),
            Rectangle::new(Point::new(10.0, 950_000.0), Size::new(100.0, 100.0)),
        ];
        let (parts, capped) = snapshot_parts_bounded(
            &renderer,
            extent,
            1.0,
            size,
            Some(SNAPSHOT_TILE),
            Some(&rects),
            MAX_SNAPSHOT_BYTES,
        );
        assert!(!capped);
        let grids: Vec<(i32, i32)> = parts.iter().map(|p| (p.grid.1, p.grid.0)).collect();
        // Row 0 covers cols 0, 1, 2 (from [10..610] union [500..1100]); far row
        // covers col 0 at row 1855 (`950_000 / 512 = 1855`).
        assert_eq!(
            grids.len(),
            4,
            "expected 4 deduplicated tiles, got {grids:?}"
        );
        assert_eq!(grids[0], (-2, -2));
        assert_eq!(grids[1], (-2, 510));
        assert_eq!(grids[2], (-2, 1022));
        assert_eq!(grids[3], (1855 * 512 - 2, -2));
    }

    /// F7: In `draw_source_own_plane`, a `Strategy::Tiled` named source with
    /// `text_shadow` and live `Warp::Genie` fitting one texture whose offscreen
    /// tile (`y >= 1024`) was missing on Frame 1 must NOT permanently cache
    /// Frame 1's blank capture under `node.tile_state.version` — once the
    /// missing tile is recorded on Frame 2 (bumping `tile.generation` without
    /// changing `node.tile_state.version`), re-capture must invalidate and
    /// render the recorded content + text shadow.
    #[cfg(feature = "tiny-skia")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f7_tiled_source_text_shadow_genie_re_renders_after_missing_tile_recorded() {
        use iced_animate::shadow::{TextShadow, TextShadowList};
        use iced_animate::transform::scene::BackfaceVisibility;
        use iced_core::{Color, Renderer as _};

        use crate::geometry::CompositeGeometry;
        use crate::node::picture::VisualEffects;
        use crate::node::tiles::{TileEntry, tile_of};
        use crate::record::TextureRenderer as _;
        use crate::warp::{Genie, GenieShape, Warp};

        let mut renderer = crate::renderer::headless_tiny_skia();
        let node = Node::new(TextureCache::new());
        node.lifecycle_state.strategy.set(Strategy::Tiled);
        node.tile_state.version.set(1);

        let bounds = Rectangle::new(Point::ORIGIN, Size::new(200.0, 1200.0));
        let warp = Warp::Genie(Genie::new(0.5, GenieShape::default()));
        let effects = VisualEffects {
            text_shadow: TextShadowList::from(TextShadow::new(
                Vector::new(10.0, 0.0),
                Color::from_rgb8(20, 40, 230),
            )),
            warp,
            ..VisualEffects::default()
        };

        let picture = Picture {
            layout_origin: Point::ORIGIN,
            geometry: CompositeGeometry {
                physical: Size::new(200, 1200),
                texture_scale: 1.0,
                cache_bounds: bounds,
                content_bounds: bounds,
                inset_x: 0.0,
                inset_y: 0.0,
            },
            content: bounds,
            crop: None,
            composite: Composite::new(FilterQuality::Bilinear).warp(warp),
            children: Matrix3d::IDENTITY,
            perspective: None,
            grouped: true,
            preserves: false,
            backface: BackfaceVisibility::Visible,
            hidden: false,
            grown_from: None,
            effects,
        };
        node.picture.set(Some(picture.clone()));

        // Helper: record a solid-filled tile into `node.tile_state.tiles` at
        // `version = 1` with the given `generation`.
        let record_tile = |renderer: &mut crate::Renderer,
                           key: TileKey,
                           fill: Option<Color>,
                           generation: u64| {
            let tile = tile_of(&picture, key).expect("tile key within 200x1200 grid");
            let tex = TextureCache::new();
            let size = Size::new(
                tile.texture.width.round().max(1.0) as u32,
                tile.texture.height.round().max(1.0) as u32,
            );
            let _ = renderer.record(&tex, size, 1.0, |r| {
                if let Some(colour) = fill {
                    r.fill_quad(
                        iced_core::renderer::Quad {
                            bounds: Rectangle::new(Point::new(40.0, 40.0), Size::new(80.0, 80.0)),
                            ..Default::default()
                        },
                        colour,
                    );
                }
            });
            let mut entry = TileEntry::new();
            entry.cache = tex;
            entry.version = 1;
            entry.generation = generation;
            node.tile_state.tiles.borrow_mut().insert(key, entry);
        };

        // Frame 1: record ONLY tile `(0, 0, 0)` (blank); tile `(0, 0, 1)` at
        // `y = 1024..1200` is STILL MISSING!
        record_tile(&mut renderer, (0, 0, 0), None, 1);

        let drawn = Composite::new(FilterQuality::Bilinear).warp(warp);
        let target_f1 = TextureCache::new();
        let _ = renderer.record(&target_f1, Size::new(200, 1200), 1.0, |r| {
            draw_source_own_plane(&node, &picture, r, drawn.clone(), bounds);
        });
        assert!(
            node.shadow_state.text_shadow_stamp.get().is_none(),
            "F7: Frame 1 with missing tile (0, 0, 1) must NOT cache incomplete text_shadowed surface"
        );

        // Frame 2: record missing tile `(0, 0, 1)` with a solid RED patch,
        // bumping `tile.generation` WITHOUT changing `node.tile_state.version`!
        let runs_before_f2 = crate::testing::surface_text_shadow_runs();
        record_tile(
            &mut renderer,
            (0, 0, 1),
            Some(Color::from_rgb8(230, 20, 20)),
            2,
        );
        let target_f2 = TextureCache::new();
        let _ = renderer.record(&target_f2, Size::new(200, 1200), 1.0, |r| {
            draw_source_own_plane(&node, &picture, r, drawn.clone(), bounds);
        });
        let runs_after_f2 = crate::testing::surface_text_shadow_runs();
        let stamp_f2 = node.shadow_state.text_shadow_stamp.get();
        assert!(
            runs_after_f2 > runs_before_f2 && stamp_f2.is_some(),
            "F7: Frame 2 must re-render and cache complete text_shadowed surface once \
             missing tile (0, 0, 1) is recorded (runs {runs_before_f2} -> {runs_after_f2}, stamp={stamp_f2:?})"
        );

        // Frame 3: bump tile `(0, 0, 1)`'s `generation` again (still keeping
        // `node.tile_state.version == 1`) -> `content_stamp` must change and
        // re-render rather than hitting Frame 2's stale cache!
        record_tile(
            &mut renderer,
            (0, 0, 1),
            Some(Color::from_rgb8(20, 220, 20)),
            3,
        );
        let target_f3 = TextureCache::new();
        let _ = renderer.record(&target_f3, Size::new(200, 1200), 1.0, |r| {
            draw_source_own_plane(&node, &picture, r, drawn, bounds);
        });
        let runs_after_f3 = crate::testing::surface_text_shadow_runs();
        let stamp_f3 = node.shadow_state.text_shadow_stamp.get();
        assert!(
            runs_after_f3 > runs_after_f2 && stamp_f3 != stamp_f2,
            "F7: bumping tile.generation without changing tile_state.version must invalidate \
             content_stamp and re-render (runs {runs_after_f2} -> {runs_after_f3}, \
             stamp {stamp_f2:?} -> {stamp_f3:?})"
        );
    }
}
