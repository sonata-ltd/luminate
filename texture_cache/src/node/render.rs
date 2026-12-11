//! Direct scene compositing, backdrop-root isolation, group surfaces,
//! surface tiling, CSS filter chunking, and overflow bounds.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use iced_animate::transform::{Homography, Matrix3d, Transform};
use iced_core::{Point, Rectangle, Size, Transformation, Vector};

use crate::clip::ClipPolygon;
use crate::context::ContextPlane;
use crate::filter::FilterQuality;
use crate::geometry::Cut;
use crate::record::{Composite, Record, SnapshotRenderer};
use crate::shadow_paint::{ShadowMode, ShadowPaint};
use crate::texture_cache::{TextureCache, TextureCacheId};

use super::frame::{capturing, planning};
use super::{
    Damage, DemandRegion, EXACT_LEVELS, GroupOp, MAX_LEVEL, Node, OutputDemand, Picture,
    SourceRead, Strategy, TILE_TEXELS, Tile, TileKey, backdrop_rect, clipped, context_group_filter,
    covered, device_scale, directly_reads, draw_tile, everything, everything_rect, forget_context,
    forget_for_glass, has_tiled_layer, hash_attachment, hash_entry_placement, hash_f32,
    hash_filter_list, hash_held, hash_opt_picture, hash_rect, hash_texel_rect,
    matrix_of_homography, member_damage, mip, native_visible_tiles, note_for_glass,
    note_past_exact, note_reader, note_visible, output_demand, owner_placement, placed_stamp,
    placing, published_snapshot, reader_layer, reader_tile_sampling, recorded, render_context,
    snapshot_demanded_source_rects, spacing, stretch_at, surface_evidence, surface_tiles_forced,
    tile_composite, tile_of, tiles, to_window, touch_active_subtree, visible_local, visible_part,
    visible_tiles, want, with_capturing, with_plan_scale,
};

/// The 4×4 form of an iced transformation (a translation and a scale).
pub(crate) fn matrix_of(transformation: Transformation) -> Matrix3d {
    let scale = transformation.scale_factor();
    let t = transformation.translation();
    Matrix3d::with_translation(t.x, t.y, 0.0) * Matrix3d::with_scale(scale, scale, 1.0)
}

/// `map`, from a flat layer's layout space (`transform-style: flat`), as
/// what is drawn in that layer is carried by it: CSS flattens it into the
/// layer's plane first (CSS Transforms 2, `transform-style`), so a member's
/// depth there moves nothing. That is `map · Z`, `Z` being
/// [`Matrix3d::flattened`] of the identity: composed with a member's map
/// `B`, `map · B.flattened()`. Exact: the column of input depth is set to
/// zero, nothing is computed. A map whose rows x, y and w already ignore
/// depth — every 2D map — is returned as it is: composed with anything,
/// it draws what `map · Z` draws, and a 3D context drawn in it keeps the
/// depth it orders by (see [`own_depth`]).
pub(crate) fn flattening(map: Matrix3d) -> Matrix3d {
    let mut m = map.to_array_f64();
    if m[8] == 0.0 && m[9] == 0.0 && m[11] == 0.0 {
        return map;
    }
    m[8..12].fill(0.0);
    Matrix3d::new_f64(m)
}

/// `to_current`, the map a 3D context's root is drawn under (from its
/// parent's layout space, its parent's perspective applied), with row z
/// set to `(0, 0, 1, 0)`: the planes keep the depth they have in the
/// context's own space, which is what CSS orders a context by before
/// flattening it into its parent's plane (a root's parent is flat). A
/// parent turned in 3D ([`flattening`]) leaves row z without the planes'
/// depth, which would order them all as coplanar. Rows x, y and w — what is
/// drawn — are untouched; they read depth only through the parent's
/// perspective, which row z here is taken after, so points of one view ray
/// order as their depths in the context do. Exact: entries are set, not
/// computed; a 2D map, the parent's perspective after it included, is
/// returned as it is.
pub(super) fn own_depth(to_current: Option<Matrix3d>) -> Option<Matrix3d> {
    to_current.map(|map| {
        let mut m = map.to_array_f64();
        m[2] = 0.0;
        m[6] = 0.0;
        m[10] = 1.0;
        m[14] = 0.0;
        Matrix3d::new_f64(m)
    })
}

/// `a · b`, either side being the identity when `None`.
pub(super) fn then(a: Option<Matrix3d>, b: Matrix3d) -> Matrix3d {
    a.map_or(b, |a| a * b)
}

/// Draws `node` and its members into `renderer`.
///
/// `map` is from the node's parent's layout space to the renderer's current
/// space (`None` for the identity), `perspective` the parent's, `clip` the
/// clips of every ancestor in the current space, and `viewport` the
/// renderer's own clip rectangle there.
#[allow(clippy::too_many_lines)] // one node, read top to bottom
pub(crate) fn render<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    map: Option<Matrix3d>,
    perspective: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    viewport: Rectangle,
) {
    node.lifecycle_state.drawn_by.set(renderer.frames_of());
    node.forget_evicted(renderer, true);
    node.release_unused(renderer);
    let Some(picture) = node.picture.get() else {
        forget_context(node, renderer.frames_of());
        return;
    };
    if picture.hidden {
        forget_context(node, renderer.frames_of());
        return;
    }
    if planning() {
        node.refresh_reader_selections(renderer);
    }
    // From the node's layout space's parent to the current space.
    let to_current = match (map, perspective) {
        (None, None) => None,
        (map, Some(perspective)) => Some(then(map, perspective)),
        (Some(map), None) => Some(map),
    };
    if picture.preserves {
        // A context's root: it orders its planes in its own space, flattened
        // into a flat parent's plane. A root drawn inside a context
        // around it (a path through a preserving parent) keeps that one's
        // depth.
        let in_flat = node
            .parent()
            .and_then(|parent| parent.picture.get())
            .is_none_or(|parent| !parent.preserves);
        let to_current = if in_flat {
            own_depth(to_current)
        } else {
            to_current
        };
        // A layer with a backdrop filter other than `none` does
        // not preserve; switching to `none` clears any prior backdrop history.
        *node.glass_state.backdrop_history.borrow_mut() = None;
        render_context(node, renderer, to_current, clip, viewport);
        return;
    }
    let members = node.members.borrow().clone();
    let own = node.own.borrow().clone();
    forget_context(node, renderer.frames_of());
    if !planning() {
        let _ = renderer.note_flattened(&own, None);
        if node.lifecycle_state.strategy.get() == Strategy::Texture {
            renderer.touch_texture(&own);
        }
    }
    let sample_family = crate::sampling::fresh_family();
    let composite = |mut composite: Composite| {
        composite.sample_family = sample_family;
        let map = then(to_current, composite.transform.to_matrix());
        // A morph shows only its frame: the crop, carried as drawn.
        // `None` is "no clip"; nothing to show must discard the composite:
        // a frame wholly behind the eye, or one its clip does not meet.
        let clip = match picture.crop {
            None => clip.cloned(),
            Some(crop) => {
                let frame = ClipPolygon::mapped_rect(map.flatten(), crop)?;
                let fresh = Some(match clip {
                    Some(clip) => clip.intersect(&frame)?,
                    None => frame,
                });
                ClipPolygon::reuse(fresh, &node.lifecycle_state.clips[1])
            }
        };
        Some(composite.transform(Transform::from(map)).clip(clip))
    };

    // Its composite in the current space, worked out once: every path
    // below draws or places it from this.
    let drawn_here = composite(picture.composite.clone());

    // What of it is in view, for its culled passes (`crate::discovery`).
    let shown = match &drawn_here {
        Some(drawn) => visible_part(&picture, drawn, viewport),
        None => Rectangle::new(picture.geometry.cache_bounds.position(), Size::ZERO),
    };
    note_visible(node, renderer.frame(), shown, true);

    if let Some(drawn) = &drawn_here {
        note_for_glass(node, renderer, drawn.transform.to_matrix(), &own);
    } else {
        forget_for_glass(&own, renderer.frames_of());
    }

    // Every backdrop in a composition run supplies P (the layer and its
    // members) alone. Its independent reader and picture footprints are
    // folded once at the operation's paint position by the deferred
    // evaluator.
    let run_group = picture.effects.backdrop.is_some();
    if run_group && !planning() && capturing() == 0 {
        node.glass_state.parent_to_window.set(to_window(
            renderer,
            to_current.unwrap_or(Matrix3d::IDENTITY).flatten(),
        ));
    }
    let mut grouped_read = run_group
        .then(|| prepare_grouped_glass_read(node, &picture, renderer, drawn_here.as_ref()));
    if !run_group {
        *node.glass_state.backdrop_history.borrow_mut() = None;
    }
    if planning() && capturing() == 0 {
        plan_snapshot_demands(node, &picture, renderer, drawn_here.as_ref());
    }

    // The layer and its members pass through their group stages in CSS
    // order (`GroupOps`): the first stage that can draw them as one picture
    // does, and the composite applies to that picture. With none, the own
    // plane and the members are drawn each on its own.
    //
    // `isolation: isolate` isolates descendant `mix-blend-mode` without
    // establishing a CSS Backdrop Root (Filter Effects 2 §3). When an
    // `isolation: isolate` layer has both a blended descendant and a
    // `Backdrop::root()` descendant, it cannot flatten into an offscreen
    // surface (which would hide the backdrop behind it); instead it opens an
    // in-run isolation scope so blended descendants isolate against a
    // transparent scratch layer while `Backdrop::root()` descendants still
    // read through to the outer backdrop.
    let blend_isolated = !run_group
        && !picture.grouped
        && !isolates_backdrop_reads(node, &picture)
        && isolates_blend_reads(node, &picture);
    let run_isolated = blend_isolated && has_root_backdrop_descendant(node);
    let grouped = picture.grouped
        || (!run_group && isolates_backdrop_reads(node, &picture))
        || (blend_isolated && !run_isolated);
    if run_isolated {
        if !planning() {
            renderer.begin_isolation();
        }
        if picture.effects.has_box_shadow() {
            // Paint `node`'s own plane + own outer/inset `box_shadow` (and own
            // `text_shadow` when present) without flattening `members` into
            // `node.surface()`, keeping `Backdrop::root()` descendants intact.
            if let Some(drawn) = drawn_here.clone() {
                draw_own_shadowed_surface(node, &picture, renderer, drawn, viewport, &own);
            }
        } else if picture.effects.has_text_shadow() {
            // Apply `text_shadow` to `node`'s own plane only (never flattening
            // `members` into the filtered surface).
            if let Some(drawn) = &drawn_here
                && !draw_filtered(node, &picture, renderer, drawn, viewport, &[])
            {
                draw_own_plane(node, &picture, renderer, drawn_here, viewport);
            }
        } else {
            draw_own_plane(node, &picture, renderer, drawn_here, viewport);
        }
        render_members(
            node,
            renderer,
            Some(then(to_current, picture.children)),
            picture.perspective,
            clip,
            viewport,
        );
        if !planning() {
            renderer.end_isolation();
        }
        return;
    }
    let direct_shadow = picture.effects.has_box_shadow()
        && !run_group
        && !renderer.in_isolation()
        && (!grouped || members.is_empty())
        && picture.effects.opacity >= 1.0
        && picture.effects.blend.is_normal()
        && picture.effects.filter.is_identity()
        && !picture.effects.has_clip_or_mask()
        && !picture.effects.has_text_shadow()
        && !picture.effects.warp.is_live()
        && picture.crop.is_none()
        && node.lifecycle_state.strategy.get() != Strategy::Tiled
        && drawn_here.is_some();
    if direct_shadow
        && let Some(drawn) = &drawn_here
        && let Some((transformation, shadow_clip)) =
            direct_shadow_transform(renderer, &picture, drawn, viewport)
    {
        if !planning()
            && picture.effects.has_outer_box_shadow()
            && let Some(clip_rect) = shadow_clip
        {
            let outer = ShadowPaint::new(
                picture.effects.box_shadow.clone(),
                picture.geometry.content_bounds,
                ShadowMode::Outer,
            )
            .with_corners(picture.effects.corners);
            renderer.with_layer(clip_rect, |r| {
                r.with_transformation(transformation, |r| {
                    r.draw_box_shadow(&outer, &node.shadow_state.outer);
                });
            });
        }
        draw_own_plane(node, &picture, renderer, drawn_here, viewport);
        render_members(
            node,
            renderer,
            Some(then(to_current, picture.children)),
            picture.perspective,
            clip,
            viewport,
        );
        if !planning()
            && picture.effects.has_inset_box_shadow()
            && let Some(clip_rect) = shadow_clip
        {
            let inset = ShadowPaint::new(
                picture.effects.box_shadow.clone(),
                picture.geometry.content_bounds,
                ShadowMode::Inset,
            )
            .with_corners(picture.effects.corners);
            renderer.with_layer(clip_rect, |r| {
                r.with_transformation(transformation, |r| {
                    r.draw_box_shadow(&inset, &node.shadow_state.inset);
                });
            });
        }
        return;
    }
    let surface_grouped = grouped || picture.effects.has_box_shadow();
    for op in picture.effects.group_ops(grouped, !members.is_empty()) {
        match op {
            // Through its CSS filter and/or clip-path/mask: one picture of it
            // and its members, filtered/masked, then composited (`draw_filtered`);
            // past what one run can hold, windowed in chunks or as a group.
            GroupOp::Filter | GroupOp::ClipMask => {
                let Some(drawn) = &drawn_here else {
                    return;
                };
                if draw_filtered(node, &picture, renderer, drawn, viewport, &members) {
                    return;
                }
            }
            GroupOp::Backdrop | GroupOp::Group => {
                // A path the group cannot take (a tiled layer that is no
                // group, say) draws plane by plane below, as before.
                if draw_group(
                    node,
                    &picture,
                    renderer,
                    drawn_here.clone(),
                    viewport,
                    &members,
                    &own,
                    surface_grouped,
                    grouped_read.take(),
                ) {
                    return;
                }
            }
        }
    }

    draw_own_plane(node, &picture, renderer, drawn_here, viewport);
    render_members(
        node,
        renderer,
        Some(then(to_current, picture.children)),
        picture.perspective,
        clip,
        viewport,
    );
}

/// Paints `node`'s own plane together with its own outer/inset `box_shadow`
/// (and own `text_shadow` when present) using `keeps = true`, never flattening
/// `members` into `node.surface()`. Used for `run_isolated` layers so
/// `Backdrop::root()` descendants still read the outer backdrop while shadows
/// render identically across single-surface and tiled strategies.
fn draw_own_shadowed_surface<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: Composite,
    viewport: Rectangle,
    own: &TextureCache,
) {
    let tiled = node.lifecycle_state.strategy.get() == Strategy::Tiled;
    if tiled
        || surface_tiles_forced()
        || surface_minified(node, picture, renderer, &drawn, viewport, true)
    {
        draw_surface_tiles_with_keeps(node, picture, renderer, &drawn, viewport, true);
        return;
    }
    if let Some(region) = build_surface_with_keeps(node, picture, renderer, &drawn, false, true) {
        let surface = node.surface();
        let _ = renderer.note_flattened(own, Some(&surface));
        let shown = if picture.crop.is_none()
            && (shadow_expands_surface(picture)
                || (!picture.effects.has_corners()
                    && !contains(picture.geometry.cache_bounds, region)))
        {
            picture.content.union(&region)
        } else {
            picture.content
        };
        let shape = own_painted_shape(picture);
        let mut composite = drawn.cut(cut_for(shape.as_ref(), region));
        if corners_in_surface(picture) {
            composite = composite.corners(iced_animate::Corners::ZERO);
        }
        composite.sample_grid = Some(recorded_grid(
            picture.geometry.cache_bounds.position(),
            region.position(),
            picture.geometry.texture_scale,
        ));
        renderer.draw_cached_in_viewport(&surface, region, shown, viewport, composite);
        return;
    }
    draw_surface_tiles_with_keeps(node, picture, renderer, &drawn, viewport, true);
}

/// Draws `node` and its members as one picture (a group's surface, a
/// composition run's P), composited by `drawn`: in surface tiles when it is
/// tiled or minified, else in one surface, else, past one texture with its
/// overflow, in surface tiles still. Returns whether it drew them: `false`
/// leaves them to the caller, plane by plane.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // one group, read top to bottom
fn draw_group<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: Option<Composite>,
    viewport: Rectangle,
    members: &[Rc<Node>],
    own: &TextureCache,
    grouped: bool,
    mut grouped_read: Option<GroupedGlassRead>,
) -> bool {
    let run_group = picture.effects.backdrop.is_some();

    if node.lifecycle_state.strategy.get() == Strategy::Tiled {
        let Some(drawn) = drawn else {
            return true;
        };
        if run_group {
            draw_grouped_surface_tiles(
                node,
                grouped_read
                    .take()
                    .expect("a grouped run prepared its backdrop read"),
                picture,
                renderer,
                &drawn,
                viewport,
            );
            return true;
        }
        if grouped {
            draw_surface_tiles(node, picture, renderer, &drawn, viewport);
            return true;
        }
    } else {
        // Minified anywhere it shows: in surface tiles, each prefiltered
        // to the level its part needs, as a group too large for one
        // texture is drawn — never one texture read at full resolution,
        // which aliases. Whether one texture holds the group depends on
        // how far its members overflow it, which must not change how it
        // is minified (`tests/overflow_cut.rs`).
        if let Some(drawn) = &drawn
            && (surface_tiles_forced()
                || surface_minified(node, picture, renderer, drawn, viewport, false))
        {
            if run_group {
                draw_grouped_surface_tiles(
                    node,
                    grouped_read
                        .take()
                        .expect("a grouped run prepared its backdrop read"),
                    picture,
                    renderer,
                    drawn,
                    viewport,
                );
                return true;
            }
            draw_surface_tiles(node, picture, renderer, drawn, viewport);
            return true;
        }
        let prepared = drawn.as_ref().and_then(|drawn| {
            // A backdrop-only leaf already has its complete P on the
            // layer's own grid. Copying it would only duplicate the
            // texture that the graph is about to read.
            if run_group
                && !picture.grouped
                && !picture.effects.has_box_shadow()
                && !picture.effects.has_text_shadow()
                && members.is_empty()
            {
                let ready = planning()
                    || node.lifecycle_state.strategy.get() != Strategy::Live
                    || record_list(node, picture, renderer);
                return ready.then(|| (own.clone(), picture.geometry.cache_bounds));
            }
            let region = build_surface(node, picture, renderer, drawn, !run_group)?;
            let surface = node.surface();
            let _ = renderer.note_flattened(own, Some(&surface));
            Some((surface, region))
        });
        if let Some((surface, region)) = prepared {
            // What the surface shows: the content, and what of the
            // members or outer/text shadows overflows it; a morph's crop
            // or outer rounded corners clip to the layer's own box.
            let shadow_expands = shadow_expands_surface(picture);
            let (shown, reader_is_outer_content) = if picture.crop.is_none()
                && (shadow_expands
                    || (!picture.effects.has_corners()
                        && !contains(picture.geometry.cache_bounds, region)))
            {
                (picture.content.union(&region), false)
            } else {
                (picture.content, true)
            };
            if let Some(composite) = drawn {
                let shape = painted_shape(node, picture);
                let mut composite = composite.cut(cut_for(shape.as_ref(), region));
                if corners_in_surface(picture) {
                    composite = composite.corners(iced_animate::Corners::ZERO);
                }
                composite.sample_grid = Some(recorded_grid(
                    picture.geometry.cache_bounds.position(),
                    region.position(),
                    picture.geometry.texture_scale,
                ));
                if run_group {
                    let needs_post_filter =
                        !picture.effects.filter.is_identity() || picture.effects.has_clip_or_mask();
                    let post_filter = if !needs_post_filter || planning() {
                        None
                    } else {
                        let demand = output_demand(
                            &composite,
                            viewport,
                            region,
                            picture.geometry.texture_scale,
                        );
                        match bounded_group_filter_for(
                            Some(node),
                            picture,
                            renderer,
                            region,
                            shown,
                            demand,
                        ) {
                            Ok(planned) => Some(crate::record::GroupedGlassFilter {
                                filter: picture.effects.filter.clone(),
                                source_bounds: planned.source_bounds,
                                output_bounds: planned.output_bounds,
                                output_content: planned.output_content,
                                parts: planned
                                    .parts
                                    .into_iter()
                                    .map(|part| crate::record::GroupedGlassFilterPart {
                                        job: part.job,
                                        source_bounds: part.source_bounds,
                                        streamed: part.streamed,
                                        output_bounds: Rectangle {
                                            x: region.x
                                                + part.output.x0 as f32
                                                    / picture.geometry.texture_scale,
                                            y: region.y
                                                + part.output.y0 as f32
                                                    / picture.geometry.texture_scale,
                                            width: (part.output.x1 - part.output.x0) as f32
                                                / picture.geometry.texture_scale,
                                            height: (part.output.y1 - part.output.y0) as f32
                                                / picture.geometry.texture_scale,
                                        },
                                        owned: Rectangle {
                                            x: region.x
                                                + part.owned.x0 as f32
                                                    / picture.geometry.texture_scale,
                                            y: region.y
                                                + part.owned.y0 as f32
                                                    / picture.geometry.texture_scale,
                                            width: (part.owned.x1 - part.owned.x0) as f32
                                                / picture.geometry.texture_scale,
                                            height: (part.owned.y1 - part.owned.y0) as f32
                                                / picture.geometry.texture_scale,
                                        },
                                        region_bounds: part.region_bounds,
                                        region_index: part.region_index,
                                    })
                                    .collect(),
                            }),
                            // A valid alpha-zero/no-ink filter produces an
                            // empty post-filter `G` which composites as a
                            // no-op under W3C Filter Effects 2 §2.1 Step 7
                            // source-over.
                            Err(Filtered::Nothing) => Some(crate::record::GroupedGlassFilter {
                                filter: picture.effects.filter.clone(),
                                source_bounds: region,
                                output_bounds: Rectangle::new(region.position(), Size::ZERO),
                                output_content: shown,
                                parts: Vec::new(),
                            }),
                            Err(Filtered::PastOneTexture) => {
                                panic!(
                                    "the device limit cannot hold one post-group output texel \
                                     plus its exact reconstruction gutter"
                                )
                            }
                            Err(Filtered::Unprepared) => {
                                panic!("a post-group CSS filter needs a prepared P surface")
                            }
                            Err(Filtered::Failed | Filtered::Done { .. }) => {
                                unreachable!("filter_job does not run the filter")
                            }
                        }
                    };
                    draw_grouped_backdrop(
                        node,
                        grouped_read
                            .take()
                            .expect("a grouped run prepared its backdrop read"),
                        picture,
                        renderer,
                        &surface,
                        region,
                        shown,
                        viewport,
                        &composite,
                        post_filter.as_ref(),
                        reader_is_outer_content,
                    );
                } else {
                    renderer.draw_cached_in_viewport(&surface, region, shown, viewport, composite);
                }
            }
            return true;
        }
        // Past one texture with its overflow: in surface tiles, a group
        // still.
        if let Some(drawn) = drawn {
            if grouped || run_group {
                if run_group {
                    draw_grouped_surface_tiles(
                        node,
                        grouped_read
                            .take()
                            .expect("a grouped run prepared its backdrop read"),
                        picture,
                        renderer,
                        &drawn,
                        viewport,
                    );
                    return true;
                }
                draw_surface_tiles(node, picture, renderer, &drawn, viewport);
                return true;
            }
        } else {
            return true;
        }
    }
    false
}

/// Whether a layer is a backdrop root (Filter Effects 2 §3): an opacity
/// below one, a filter, a backdrop filter; and, with no CSS counterpart, a
/// warp or a morph, which cannot be read through member by member.
/// Corners are not one, as in CSS.
pub(super) fn is_backdrop_root(picture: &Picture) -> bool {
    picture.effects.requires_isolation()
}

/// Whether any non-hidden descendant reads the backdrop root through `node`
/// (without an intervening [`is_backdrop_root`] stopping the read).
pub(crate) fn has_root_backdrop_descendant(node: &Node) -> bool {
    node.members.borrow().iter().any(|child| {
        child.picture.get().is_some_and(|picture| {
            !picture.hidden
                && (picture
                    .effects
                    .backdrop
                    .as_ref()
                    .is_some_and(|(_, b)| b.source().is_none())
                    || (!is_backdrop_root(&picture) && has_root_backdrop_descendant(child)))
        })
    })
}

/// A deferred root reader samples the destination prefix. If its root is
/// nested and has no group surface of its own, start the prefix on a
/// transparent surface only when a descendant actually reads that root.
pub(crate) fn isolates_backdrop_reads(node: &Node, picture: &Picture) -> bool {
    (!picture.effects.filter.is_none() || picture.effects.backdrop.is_some())
        && node.parent().is_some()
        && has_root_backdrop_descendant(node)
}

/// Whether this layer must composite into a transparent group surface to
/// isolate a descendant's non-normal `mix-blend-mode` from what lies behind
/// this layer (CSS Compositing and Blending 1 §5).
///
/// Unlike [`isolates_backdrop_reads`], this does not require a parent layer:
/// a root-level `Layer::isolation(Isolation::Isolate)` sitting over stock iced
/// widgets must still create a transparent surface so blended descendants do
/// not blend against the widgets beneath.
pub(crate) fn isolates_blend_reads(node: &Node, picture: &Picture) -> bool {
    fn blends_against_parent(node: &Node) -> bool {
        node.members.borrow().iter().any(|child| {
            child.picture.get().is_some_and(|picture| {
                !picture.hidden
                    && (!picture.effects.blend.is_normal()
                        || (!picture.effects.isolates_blending() && blends_against_parent(child)))
            })
        })
    }
    picture.effects.isolates_blending() && blends_against_parent(node)
}

/// The layers from `node`'s nearest backdrop root (or, without one, its
/// outermost ancestor) down to `node`; `None` when it has no ancestor
/// layer.
pub(super) fn backdrop_path(node: &Rc<Node>) -> Option<Vec<Rc<Node>>> {
    let mut path = vec![Rc::clone(node)];
    let mut current = node.parent();
    while let Some(parent) = current {
        path.push(Rc::clone(&parent));
        if parent
            .picture
            .get()
            .is_some_and(|picture| is_backdrop_root(&picture))
        {
            break;
        }
        current = parent.parent();
    }
    (path.len() >= 2).then(|| {
        path.reverse();
        path
    })
}

/// The map from the root's parent's layout space to the pane's own layout
/// space, along `path` (root first): the inverse of how `render` and
/// `render_members` place the pane under the root — of the pane's plane
/// as drawn, its projection: each point of what lies behind goes to the
/// point of the pane drawn over it. (The 4×4 inverse, depth dropped, is a
/// different map once the pane is turned in 3D.)
pub(super) fn pane_from_root(path: &[Rc<Node>]) -> Option<Matrix3d> {
    let pane = path.last()?.picture.get()?;
    let mut map = pane.composite.transform.to_matrix();
    for pair in path.windows(2).rev() {
        let (parent, child) = (&pair[0], &pair[1]);
        let picture = parent.picture.get()?;
        map = picture.children
            * then(
                picture.perspective,
                matrix_of(child.attachment.get().relative),
            )
            * map;
    }
    map.flatten().inverse().map(matrix_of_homography)
}

/// A member's frame in its parent's drawing, as `render_members` gives it:
/// its map and clip in the current space; `None` when its clip shows
/// nothing.
pub(super) fn member_frame(
    member: &Rc<Node>,
    carried: Matrix3d,
    perspective: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
) -> Option<(Matrix3d, Option<ClipPolygon>)> {
    let attachment = member.attachment.get();
    let member_clip = attachment
        .clip
        .and_then(|rect| ClipPolygon::mapped_rect(carried.flatten(), rect));
    let member_clip = match (clip.cloned(), member_clip, attachment.clip) {
        (_, None, Some(_)) => return None,
        (Some(a), Some(b), _) => {
            ClipPolygon::reuse(Some(a.intersect(&b)?), &member.lifecycle_state.clips[0])
        }
        (a, b, _) => ClipPolygon::reuse(a.or(b), &member.lifecycle_state.clips[0]),
    };
    let to_member = match perspective {
        Some(perspective) => carried * perspective * matrix_of(attachment.relative),
        None => carried * matrix_of(attachment.relative),
    };
    Some((to_member, member_clip))
}

/// Draws what lies behind `path`'s last layer (the pane), in paint order:
/// `path[depth]`'s own plane — the root's without its own effects, which
/// apply to what it shows, not to what lies behind its members — then its
/// members up to the pane's branch, recursively, stopping at the pane.
pub(super) fn render_prefix<R: SnapshotRenderer>(
    path: &[Rc<Node>],
    depth: usize,
    renderer: &mut R,
    to_current: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    viewport: Rectangle,
) {
    let node = &path[depth];
    let Some(picture) = node.picture.get() else {
        return;
    };
    if picture.hidden {
        return;
    }
    let mut own = picture.composite.clone();
    if depth == 0 {
        own = own
            .opacity(1.0)
            .blend(iced_animate::compositing::BlendMode::Normal);
    }
    let map = then(to_current, own.transform.to_matrix());
    let drawn = own.transform(Transform::from(map)).clip(clip.cloned());
    draw_own_plane(node, &picture, renderer, Some(drawn), viewport);
    let next = &path[depth + 1];
    let carried = then(to_current, picture.children);
    let members = node.members.borrow().clone();
    for member in &members {
        let frame = member_frame(member, carried, picture.perspective, clip);
        if Rc::ptr_eq(member, next) {
            if depth + 2 < path.len()
                && let Some((map, member_clip)) = frame
            {
                render_prefix(
                    path,
                    depth + 1,
                    renderer,
                    Some(map),
                    member_clip.as_ref(),
                    viewport,
                );
            }
            return;
        }
        if let Some((map, member_clip)) = frame {
            render(
                member,
                renderer,
                Some(map),
                None,
                member_clip.as_ref(),
                viewport,
            );
        }
    }
}

/// Hashes one node's own paint-order prefix contribution without walking its
/// siblings or calling `total_version` / `prefix_stamp`.
fn hash_prefix_node(
    u: &Node,
    picture: Option<&Picture>,
    backdrop_source: Option<u64>,
    hasher: &mut std::collections::hash_map::DefaultHasher,
) {
    use std::hash::Hash;
    u.id.hash(hasher);
    let structural = match (picture, backdrop_source) {
        (Some(pic), Some(source)) if pic.effects.backdrop.is_some() => {
            u.damage_state.version.get().wrapping_add(source)
        }
        _ => u.own_structural_version(),
    };
    structural.hash(hasher);
    let own = u.own.borrow().clone();
    (own.id(), own.record_count()).hash(hasher);
    if u.tile_state.tiles.borrow().is_empty() {
        0_u8.hash(hasher);
    } else {
        1_u8.hash(hasher);
        tile_generations(u, None).hash(hasher);
    }
    hash_opt_picture(picture, hasher);
    hash_attachment(u.attachment.get(), hasher);
    (u.lifecycle_state.strategy.get() as u8).hash(hasher);
}

/// Iteratively hashes every node in `member`'s subtree in paint order into
/// `hasher` without calling `total_version`, `total_records`, or `placement`.
fn prefix_member_stamp(member: &Rc<Node>, hasher: &mut std::collections::hash_map::DefaultHasher) {
    let mut stack = vec![Rc::clone(member)];
    while let Some(u) = stack.pop() {
        let picture = u.picture.get();
        hash_prefix_node(&u, picture.as_ref(), None, hasher);
        let members = u.members.borrow();
        stack.extend(members.iter().rev().cloned());
    }
}

/// What a pane's backdrop depends on: along its path from the root, each
/// layer's own drawing and place, and every member painted before the
/// pane's branch, whole. What is painted after it does not count.
pub(super) fn prefix_stamp(node: &Node) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let mut child_id = node.id;
    let mut current = node.parent();
    hash_attachment(node.attachment.get(), &mut hasher);
    while let Some(parent) = current {
        parent.damage_state.version.get().hash(&mut hasher);
        // Its own plane as recorded: a region invalidation re-records it
        // without a new version. By its texture's identity too: a layer
        // given another cache restarts the count.
        let own = parent.own.borrow().clone();
        (own.id(), own.record_count()).hash(&mut hasher);
        let parent_picture = parent.picture.get();
        hash_opt_picture(parent_picture.as_ref(), &mut hasher);
        hash_attachment(parent.attachment.get(), &mut hasher);
        let members = parent.members.borrow().clone();
        for member in &members {
            if member.id == child_id {
                break;
            }
            prefix_member_stamp(member, &mut hasher);
        }
        if parent_picture.as_ref().is_some_and(is_backdrop_root) {
            break;
        }
        child_id = parent.id;
        current = parent.parent();
    }
    hasher.finish()
}

/// The placement of `node` along its ancestor chain: its own attachment and
/// each ancestor's picture and attachment, strictly O(depth) without walking
/// siblings.
pub(super) fn ancestor_placement_stamp(node: &Node) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hash_attachment(node.attachment.get(), &mut hasher);
    let mut current = node.parent();
    while let Some(parent) = current {
        let parent_picture = parent.picture.get();
        hash_opt_picture(parent_picture.as_ref(), &mut hasher);
        hash_attachment(parent.attachment.get(), &mut hasher);
        current = parent.parent();
    }
    hasher.finish()
}

/// What the textures of `node` and every layer under it hold, as recorded:
/// what a backdrop drawn from them depends on beyond their versions (a
/// region invalidation re-records without a new version, and a tile not
/// recorded yet is not drawn). Its own texture by identity and record
/// count, its tiles by key, generation and whether each is current.
pub(super) fn total_records(node: &Node) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let own = node.own.borrow().clone();
    (own.id(), own.record_count()).hash(&mut hasher);
    tile_generations(node, None).hash(&mut hasher);
    let mut stack: Vec<Rc<Node>> = node.members.borrow().iter().rev().cloned().collect();
    while let Some(current) = stack.pop() {
        let own = current.own.borrow().clone();
        (own.id(), own.record_count()).hash(&mut hasher);
        tile_generations(&current, None).hash(&mut hasher);
        let members = current.members.borrow();
        stack.extend(members.iter().rev().cloned());
    }
    hasher.finish()
}

/// A tiled layer's tiles that meet `reach` (in its layout space; every
/// tile without one), at every level: each by key, generation, and whether
/// it is recorded from the current content (`recorded` draws only those).
pub(super) fn tile_generations(
    node: &Node,
    reach: Option<(&Picture, Rectangle)>,
) -> Vec<(TileKey, u64, bool)> {
    let version = node.tile_state.version.get();
    let mut tiles: Vec<(TileKey, u64, bool)> = node
        .tile_state
        .tiles
        .borrow()
        .iter()
        .filter(|(key, _)| {
            reach.is_none_or(|(grid, reach)| {
                tile_of(grid, **key).is_some_and(|tile| tile.texture.intersection(&reach).is_some())
            })
        })
        .map(|(key, entry)| (*key, entry.generation, entry.version == version))
        .collect();
    tiles.sort_unstable();
    tiles
}

/// The backdrop stamps of the panes in `member`'s subtree, `member` included,
/// computed in one linear pass relative to `parent`'s running sibling prefix
/// rather than re-walking preceding siblings. Also advances
/// `sibling_prefix_hasher` across every node in `member`'s subtree in paint
/// order.
fn backdrops_within_relative(
    member: &Rc<Node>,
    parent: &Node,
    parent_picture: &Picture,
    root_child_escapes: bool,
    parent_prefix: &mut Option<u64>,
    sibling_prefix_hasher: &mut std::collections::hash_map::DefaultHasher,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let mut stack = vec![(Rc::clone(member), root_child_escapes)];
    while let Some((u, escapes)) = stack.pop() {
        let picture = u.picture.get();
        let mut computed_source = None;
        if let Some(pic) = picture.as_ref()
            && let Some((_, backdrop)) = &pic.effects.backdrop
        {
            let source = backdrop_source_stamp(&u);
            computed_source = Some(source);
            let mut pane_hasher = std::collections::hash_map::DefaultHasher::new();
            if backdrop.source().is_some() {
                ancestor_placement_stamp(&u).hash(&mut pane_hasher);
            } else {
                sibling_prefix_hasher.finish().hash(&mut pane_hasher);
                hash_attachment(u.attachment.get(), &mut pane_hasher);
                if escapes {
                    let prefix = *parent_prefix.get_or_insert_with(|| {
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        prefix_stamp(parent).hash(&mut h);
                        parent.damage_state.version.get().hash(&mut h);
                        hash_opt_picture(Some(parent_picture), &mut h);
                        h.finish()
                    });
                    prefix.hash(&mut pane_hasher);
                }
            }
            source.hash(&mut pane_hasher);
            pane_hasher.finish().hash(&mut hasher);
        }
        hash_prefix_node(&u, picture.as_ref(), computed_source, sibling_prefix_hasher);
        let child_escapes = escapes && !picture.as_ref().is_some_and(is_backdrop_root);
        let members = u.members.borrow();
        stack.extend(members.iter().rev().map(|m| (Rc::clone(m), child_escapes)));
    }
    hasher.finish()
}

/// The direct source dependency of a pane's backdrop, strictly O(depth)
/// without calling `prefix_stamp` or `total_version`:
/// - `0` when the node has no backdrop;
/// - for a named source, its desktop binding version, outermost noted layer
///   placement, and published snapshot;
/// - for a root backdrop, the tiles it reads of tiled ancestors along its
///   path up to the nearest backdrop root.
pub(super) fn backdrop_source_stamp(node: &Node) -> u64 {
    use std::hash::{Hash, Hasher};
    let Some(pane) = node.picture.get() else {
        return 0;
    };
    let Some((list, backdrop)) = &pane.effects.backdrop else {
        return 0;
    };
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    if backdrop.source().is_some() {
        // A retained group bakes the selected desktop placement into its
        // surface. The local snapshot registry below covers only local sources.
        if matches!(
            backdrop.mapping(),
            Some(crate::effect::SourceMapping::Desktop(_))
        ) && let Some(binding) = node.glass_state.source_read.borrow().binding.as_ref()
        {
            binding.key.version.hash(&mut hasher);
        }
        // Drawn in the pane's grid (`capture_named`): the source as
        // recorded and where it was drawn; where the pane's scene was drawn
        // (its outermost layer, noted before any surface in it is built);
        // and, read through feedback, the picture published.
        let hash_noted =
            |id: TextureCacheId, hasher: &mut std::collections::hash_map::DefaultHasher| {
                match reader_layer(node.lifecycle_state.drawn_by.get(), id) {
                    Some(entry) => {
                        1_u8.hash(hasher);
                        hash_entry_placement(entry.to_device, entry.space, hasher);
                    }
                    None => 0_u8.hash(hasher),
                }
            };
        let mut top = node.parent();
        let mut outermost = None;
        while let Some(layer) = top {
            top = layer.parent();
            outermost = Some(layer);
        }
        let outermost =
            outermost.map_or_else(|| node.own.borrow().id(), |layer| layer.own.borrow().id());
        hash_noted(outermost, &mut hasher);
        // The published snapshot by its textures' records: one found
        // the same as the one before keeps them.
        match published_snapshot(node) {
            Some((textures, held)) => {
                1_u8.hash(&mut hasher);
                for texture in &textures {
                    (texture.id(), texture.record_count()).hash(&mut hasher);
                }
                hash_held(&held, &mut hasher);
            }
            None => 0_u8.hash(&mut hasher),
        }
        return hasher.finish();
    }
    let (rect, _) = backdrop_rect(&pane, list, backdrop);
    // From the pane's layout space to each layer's on its path, as
    // `pane_from_root` composes it.
    let mut map = pane.composite.transform.to_matrix();
    let mut relative = node.attachment.get().relative;
    let mut current = node.parent();
    while let Some(parent) = current {
        let Some(picture) = parent.picture.get() else {
            break;
        };
        map = picture.children * then(picture.perspective, matrix_of(relative)) * map;
        if parent.lifecycle_state.strategy.get() == Strategy::Tiled {
            let grid = addressed(&parent, &picture);
            let side = TILE_TEXELS / grid.geometry.texture_scale.max(f32::MIN_POSITIVE);
            // Past the eye's plane: every tile.
            let reach = ClipPolygon::mapped_rect(map.flatten(), rect)
                .map(|drawn| drawn.bounds().expand(side));
            tile_generations(&parent, reach.map(|reach| (&grid, reach))).hash(&mut hasher);
        }
        if is_backdrop_root(&picture) {
            break;
        }
        relative = parent.attachment.get().relative;
        current = parent.parent();
    }
    hasher.finish()
}

/// What a pane's backdrop is made from: for a root backdrop, what
/// `prefix_stamp` covers and the tiles it reads of the tiled layers on its
/// path (`backdrop_source_stamp`); for a named source, its ancestor placement
/// (`ancestor_placement_stamp`) and its named source stamp
/// (`backdrop_source_stamp`), without walking unrelated siblings.
pub(super) fn backdrop_stamp(node: &Node) -> u64 {
    use std::hash::{Hash, Hasher};
    let Some(pane) = node.picture.get() else {
        return 0;
    };
    let Some((_, backdrop)) = &pane.effects.backdrop else {
        return 0;
    };
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    if backdrop.source().is_some() {
        ancestor_placement_stamp(node).hash(&mut hasher);
    } else {
        prefix_stamp(node).hash(&mut hasher);
    }
    backdrop_source_stamp(node).hash(&mut hasher);
    hasher.finish()
}

/// are captured synchronously into one immutable, unfiltered canonical B;
/// filtering remains the graph's one operation. During a nested backdrop
/// capture, the prior published F is used with its captured map epochs.
#[derive(Clone)]
pub(super) enum GroupedGlassRead {
    Root,
    Named(Vec<crate::node::NamedGlassSource>),
    NamedTransparent,
    Prepared(crate::glass_graph::PublishedGlass),
    NamedPrepared(crate::glass_graph::PublishedGlass),
    Unavailable,
}

pub(super) fn grouped_frost(
    picture: &Picture,
    list: &iced_animate::filter::FilterList,
) -> crate::record::Frost {
    crate::record::Frost {
        radius: 0.0,
        corners: picture.composite.corners,
        filter: list.clone(),
    }
}

pub(super) fn grouped_backdrops(
    read: GroupedGlassRead,
    root_source: impl FnOnce() -> TextureCache,
    other_source: impl FnOnce() -> TextureCache,
) -> Option<(Vec<crate::glass_graph::GlassBackdrop>, TextureCache)> {
    Some(match read {
        GroupedGlassRead::Root => (vec![crate::glass_graph::GlassBackdrop::Root], root_source()),
        GroupedGlassRead::Named(named) => {
            let source = named[0].cache.clone();
            (
                named
                    .into_iter()
                    .map(crate::glass_graph::GlassBackdrop::Named)
                    .collect(),
                source,
            )
        }
        GroupedGlassRead::NamedTransparent => (
            vec![crate::glass_graph::GlassBackdrop::NamedTransparent],
            other_source(),
        ),
        GroupedGlassRead::Prepared(published) => (
            vec![crate::glass_graph::GlassBackdrop::Prepared(published)],
            other_source(),
        ),
        GroupedGlassRead::NamedPrepared(published) => (
            vec![crate::glass_graph::GlassBackdrop::NamedPrepared(published)],
            other_source(),
        ),
        GroupedGlassRead::Unavailable => return None,
    })
}

pub(super) fn grouped_surface_content(picture: &Picture, surface: &Picture) -> Rectangle {
    if picture.crop.is_none()
        && (shadow_expands_surface(picture)
            || (!picture.effects.has_corners()
                && !contains(picture.geometry.cache_bounds, surface.geometry.cache_bounds)))
    {
        picture.content.union(&surface.geometry.cache_bounds)
    } else {
        picture.content
    }
}

pub(super) fn grouped_surface_picture_planes(
    node: &Rc<Node>,
    picture: &Picture,
    drawn: &Composite,
    shown: Vec<(TextureCache, Tile)>,
    surface: &Picture,
    content: Rectangle,
    opacity: f32,
) -> (Vec<ContextPlane>, Vec<usize>) {
    let shape = painted_shape(node, picture);
    let mut planes = Vec::new();
    let mut pictures = Vec::new();
    let picture_family = crate::sampling::fresh_family();
    let mut tile_drawn = if corners_in_surface(picture) {
        drawn.clone().corners(iced_animate::Corners::ZERO)
    } else {
        drawn.clone()
    };
    if tile_drawn.warp.is_live() {
        tile_drawn.warp_frame = Some(tile_drawn.warp_frame(picture.content));
    }
    for (texture, tile) in shown {
        let composite = tile_composite(&tile_drawn, surface, &tile).cut(shape.clone());
        for mut plane in crate::glass_graph::planes_of(
            &texture,
            tile.texture,
            content,
            &composite,
            composite.transform.to_matrix(),
            1.0,
        ) {
            plane.support = Some(crate::glass_graph::FLAT_SUPPORT);
            // These are storage windows of one semantic P. Centre ownership
            // must select among all of them while C is assembled; a family
            // per tile would leave every other tile's pixels ownerless.
            plane.sample_family = picture_family;
            if plane.sample_only {
                planes.push(plane);
                continue;
            }
            plane.opacity = 1.0;
            plane.op = crate::glass_graph::RunOp::Glass {
                opacity,
                blend: picture.effects.blend,
            };
            pictures.push(planes.len());
            planes.push(plane);
        }
    }
    (planes, pictures)
}

pub(super) fn named_transparent_grouped_read() -> GroupedGlassRead {
    crate::diagnostics::add(|local| &local.transparent_grouped_reads, 1);
    GroupedGlassRead::NamedTransparent
}

pub(super) fn surface_group_reader(
    plane: &ContextPlane,
    picture: &Picture,
    drawn: &Composite,
) -> ContextPlane {
    let mut reader = ContextPlane::new(
        plane.cache.clone(),
        picture.geometry.cache_bounds,
        picture.content,
        drawn.transform.to_matrix(),
    );
    reader.shape = Some(picture.content);
    reader.corners = picture.composite.corners;
    reader.clip.clone_from(&drawn.clip);
    reader.support = Some(crate::glass_graph::FLAT_SUPPORT);
    reader.sample_family = crate::sampling::fresh_family();
    reader
}

pub(super) fn empty_group_reader(reader: &mut ContextPlane) {
    let empty = Rectangle::new(Point::ORIGIN, Size::ZERO);
    reader.bounds = empty;
    reader.content = empty;
    reader.shape = Some(empty);
    reader.sample_family = 0;
}

/// Applies a live warp and its source-space reader mask onto an outer grouped
/// backdrop reader plane (`GroupRole::Reader` on shader backends).
pub(super) fn apply_outer_reader_warp(
    outer: &mut ContextPlane,
    mut warp: crate::warp::SampleWarp,
    reader_bounds: Rectangle,
    frost_corners: iced_animate::Corners,
) {
    // `warp.reader` applies `frost_corners` once in destination space; keeping
    // `warp.corners` zero avoids multiplying the corner mask twice (`cov * cov`).
    warp.corners = iced_animate::Corners::ZERO;
    warp.reader = Some(crate::warp::SampleReader {
        bounds: reader_bounds,
        corners: frost_corners,
    });
    outer.warp = Some(warp);
    outer.corners = iced_animate::Corners::ZERO;
    outer.shape = None;
}

/// Resolves the backend-appropriate composite for a tiled grouped backdrop
/// surface: `TinySkia` folds a live genie warp into its approved affine
/// stand-in while `Wgpu` retains the live warp anchored to `warp_content`.
fn effective_grouped_surface_drawn(
    drawn: &Composite,
    warp_content: Rectangle,
    backend: crate::Backend,
) -> Option<Composite> {
    if !drawn.warp.is_live() {
        return Some(drawn.clone());
    }
    if backend == crate::Backend::TinySkia {
        let fallback = drawn.warp.affine_transform(warp_content)?;
        let mut software = drawn.clone();
        software.transform = Transform::from(
            drawn.transform.to_matrix()
                * Matrix3d::from(iced_animate::transform::Affine::from(fallback)),
        );
        software.warp = crate::warp::Warp::None;
        Some(software)
    } else {
        let mut warped = drawn.clone();
        warped.warp_frame = Some(warp_content);
        Some(warped)
    }
}

#[allow(clippy::too_many_arguments)]
fn push_grouped_surface_readers(
    planes: &mut Vec<ContextPlane>,
    reader: &ContextPlane,
    backdrops: Vec<crate::glass_graph::GlassBackdrop>,
    fallback_source: &TextureCache,
    warp: crate::warp::Warp,
    warp_content: Rectangle,
    reader_bounds: Rectangle,
    frost_corners: iced_animate::Corners,
    opacity: f32,
    blend: iced_animate::compositing::BlendMode,
    mut glass_plane: impl FnMut(
        crate::glass_graph::GlassBackdrop,
        ContextPlane,
        TextureCache,
    ) -> crate::glass_graph::GlassPlane,
) {
    let outer_warp = warp.is_live().then_some(crate::warp::SampleWarp {
        warp,
        content: warp_content,
        corners: frost_corners,
        reader: None,
    });
    for (index, backdrop) in backdrops.into_iter().enumerate() {
        let source = match &backdrop {
            crate::glass_graph::GlassBackdrop::Named(named) => named.cache.clone(),
            crate::glass_graph::GlassBackdrop::NamedTransparent
            | crate::glass_graph::GlassBackdrop::Prepared(_)
            | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
            | crate::glass_graph::GlassBackdrop::Root => fallback_source.clone(),
        };
        let mut outer = reader.clone();
        if let Some(warp) = outer_warp {
            apply_outer_reader_warp(&mut outer, warp, reader_bounds, frost_corners);
        }
        // Every source window is retained for one logical backdrop sample.
        // Only the first carries the pane's final Reader role; the rest are
        // data witnesses, never duplicate full-pane draws.
        outer.sample_only = index != 0;
        outer.op = crate::glass_graph::RunOp::Glass { opacity, blend };
        outer.opacity = 1.0;
        outer.glass = Some(glass_plane(backdrop, reader.clone(), source));
        planes.push(outer);
    }
}

/// Emits a tiled picture-only surface as one logical glass operation. Tile
/// boundaries select storage windows only; group opacity and the Reader are
/// folded once at the shared painting position.
pub(super) fn draw_grouped_surface_tiles<R: SnapshotRenderer>(
    node: &Rc<Node>,
    read: GroupedGlassRead,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
) {
    let warp_content = drawn.warp_frame(picture.content);
    let Some(effective_drawn) =
        effective_grouped_surface_drawn(drawn, warp_content, renderer.backend())
    else {
        return;
    };
    let (shown, surface) = surface_tiles(
        node,
        picture,
        renderer,
        &effective_drawn,
        viewport,
        false,
        crate::warp::Warp::None,
    );
    let content = grouped_surface_content(picture, &surface);
    let Some((backdrops, source)) = grouped_backdrops(
        read,
        || {
            shown
                .first()
                .map_or_else(|| node.surface(), |(cache, _)| cache.clone())
        },
        || node.surface(),
    ) else {
        draw_surface_tiles(node, picture, renderer, drawn, viewport);
        return;
    };
    let Some((list, effect)) = &picture.effects.backdrop else {
        draw_surface_tiles(node, picture, renderer, drawn, viewport);
        return;
    };
    let identity = node.surface();
    let opacity = picture.composite.opacity.clamp(0.0, 1.0);
    let frost = grouped_frost(picture, list);
    let (mut planes, pictures) = grouped_surface_picture_planes(
        node,
        picture,
        &effective_drawn,
        shown,
        &surface,
        content,
        opacity,
    );
    // `pictures` are the visible semantic P roles that receive a glass
    // payload. C additionally needs every storage-only witness retained by
    // `planes_of`: they own source texels even though they paint no role.
    let source_pictures: Vec<_> = (0..planes.len()).collect();
    let post_filter = context_group_filter(
        Some(node),
        picture,
        renderer,
        &planes,
        &pictures,
        &source_pictures,
        viewport,
    );
    let backdrop = backdrops[0].clone();
    let mut reader_template = None;
    let glass_plane = |backdrop, reader, source, picture_cache| crate::glass_graph::GlassPlane {
        identity: identity.id(),
        root: identity.id(),
        backdrop,
        reader: Box::new(reader),
        source,
        picture: picture_cache,
        post_filter: post_filter.clone(),
        picture_version: node.picture_version(),
        publication: node.glass_state.publication.borrow().clone(),
        frost: frost.clone(),
        mirror: effect.edge() == crate::effect::BackdropEdge::Mirror,
        filtered: None,
    };
    for &index in &pictures {
        let plane = &mut planes[index];
        let mut reader = surface_group_reader(plane, picture, &effective_drawn);
        if reader_template.is_none() {
            reader_template = Some(reader.clone());
        }
        // P storage windows may be culled independently by a later target
        // recording. The semantic Reader is emitted separately below, so
        // no physical P tile owns the only surviving backdrop geometry.
        empty_group_reader(&mut reader);
        plane.glass = Some(glass_plane(
            backdrop.clone(),
            reader,
            source.clone(),
            Some(plane.cache.clone()),
        ));
    }
    if let Some(reader) = reader_template {
        push_grouped_surface_readers(
            &mut planes,
            &reader,
            backdrops,
            &source,
            effective_drawn.warp,
            warp_content,
            picture.content,
            frost.corners,
            opacity,
            picture.effects.blend,
            |backdrop, reader, source| glass_plane(backdrop, reader, source, None),
        );
    }
    renderer.draw_context(&planes, viewport);
}

#[allow(clippy::too_many_lines)]
pub(super) fn prepare_grouped_glass_read<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: Option<&Composite>,
) -> GroupedGlassRead {
    let Some((list, backdrop)) = &picture.effects.backdrop else {
        return GroupedGlassRead::Unavailable;
    };
    let Some(named) = backdrop.source() else {
        // A capture of the completed frame must sample the Root pane as it
        // was drawn. Re-filtering the current destination would turn each
        // snapshot part's storage boundary into an edge of its backdrop.
        if capturing() > 0
            && let Some(published) = node
                .glass_state
                .publication
                .borrow()
                .as_ref()
                .and_then(crate::glass_graph::GlassPublication::snapshot)
        {
            return GroupedGlassRead::Prepared(published);
        }
        return GroupedGlassRead::Root;
    };
    if capturing() > 0 {
        return node
            .glass_state
            .publication
            .borrow()
            .as_ref()
            .and_then(crate::glass_graph::GlassPublication::snapshot)
            .map_or_else(
                named_transparent_grouped_read,
                GroupedGlassRead::NamedPrepared,
            );
    }
    let Some(drawn) = drawn else {
        return named_transparent_grouped_read();
    };

    let drawn_to_window = to_window(renderer, drawn.transform.flatten());
    let region = DemandRegion::for_node(
        node,
        picture,
        list,
        backdrop,
        drawn_to_window,
        None,
        renderer,
    );
    note_reader(node, named, renderer, region);
    let read = SourceRead::configured(
        named.clone(),
        backdrop.publisher(),
        backdrop.mapping().unwrap_or_default(),
    )
    .with_demand(region);
    let Some(snapshot) = read.resolve(renderer, &mut node.glass_state.source_read.borrow_mut())
    else {
        // The first/closed-source read has transparent B, but remains a
        // logical glass operation so Reader Replace and post-C semantics are
        // preserved. It never falls through to an ordinary P draw.
        return named_transparent_grouped_read();
    };
    if planning() {
        return named_transparent_grouped_read();
    }
    let input = snapshot.frosted_input(named.id(), node.own.borrow().id(), drawn.quality);
    renderer
        .resolve_frosted_snapshot_sources(&input, picture.content, drawn.transform)
        .filter(|sources| !sources.is_empty())
        .map_or_else(named_transparent_grouped_read, GroupedGlassRead::Named)
}

/// Draws a grouped layer's picture-only surface through the composition-run
/// glass protocol. The retained scene performs named-source temporal
/// selection here, exactly where the old standalone path does it; the
/// renderer only resolves the selected cache's canonical placement.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_grouped_backdrop<R: SnapshotRenderer>(
    node: &Rc<Node>,
    read: GroupedGlassRead,
    picture: &Picture,
    renderer: &mut R,
    surface: &TextureCache,
    surface_bounds: Rectangle,
    surface_content: Rectangle,
    viewport: Rectangle,
    composite: &Composite,
    post_filter: Option<&crate::record::GroupedGlassFilter>,
    reader_is_outer_content: bool,
) {
    let ordinary = |renderer: &mut R| {
        renderer.draw_cached_in_viewport(
            surface,
            surface_bounds,
            surface_content,
            viewport,
            composite.clone(),
        );
    };
    let Some((list, effect)) = &picture.effects.backdrop else {
        ordinary(renderer);
        return;
    };
    let frost = crate::record::Frost {
        radius: 0.0,
        corners: picture.composite.corners,
        filter: list.clone(),
    };
    let call = |renderer: &mut R, mut backdrops: Vec<crate::glass_graph::GlassBackdrop>| {
        let backdrop = backdrops.remove(0);
        let mut input = crate::record::GroupedGlassInput::new(
            node.glass_state
                .publication
                .borrow()
                .clone()
                .expect("a backdrop pane has a publication slot"),
            node.picture_version(),
            backdrop,
        )
        .with_backdrops(backdrops)
        .with_reader_frame(reader_is_outer_content);
        if let Some(filter) = post_filter.cloned() {
            input = input.with_post_filter(filter);
        }
        // A leaf can supply its own texture as P. Keep its authored glass
        // identity stable if it later acquires members or switches to tiles.
        renderer.draw_grouped_glass(
            node.surface_peek().id(),
            input,
            surface,
            surface_bounds,
            surface_content,
            picture.content,
            viewport,
            composite.clone(),
            frost.clone(),
            effect.edge() == crate::effect::BackdropEdge::Mirror,
        )
    };
    if planning() {
        ordinary(renderer);
        return;
    }
    match read {
        GroupedGlassRead::Root => {
            *node.glass_state.backdrop_history.borrow_mut() = None;
            if !call(renderer, vec![crate::glass_graph::GlassBackdrop::Root]) {
                ordinary(renderer);
            }
        }
        GroupedGlassRead::Named(named) => {
            let backdrops = named
                .into_iter()
                .map(crate::glass_graph::GlassBackdrop::Named)
                .collect();
            if !call(renderer, backdrops) {
                ordinary(renderer);
            }
        }
        GroupedGlassRead::NamedTransparent => {
            if !call(
                renderer,
                vec![crate::glass_graph::GlassBackdrop::NamedTransparent],
            ) {
                ordinary(renderer);
            }
        }
        GroupedGlassRead::Prepared(published) => {
            if !call(
                renderer,
                vec![crate::glass_graph::GlassBackdrop::Prepared(published)],
            ) {
                ordinary(renderer);
            }
        }
        GroupedGlassRead::NamedPrepared(published) => {
            if !call(
                renderer,
                vec![crate::glass_graph::GlassBackdrop::NamedPrepared(published)],
            ) {
                ordinary(renderer);
            }
        }
        GroupedGlassRead::Unavailable => ordinary(renderer),
    }
}

/// While planning, plans tiles for any active snapshot demands targeting
/// `node` — both `node`'s own tiles (when `Strategy::Tiled`) and any nested
/// tiled descendants reachable through `node`'s members — in snapshot space
/// matching `render_source` and `take_parts`.
fn plan_snapshot_demands<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: Option<&Composite>,
) {
    let node_to_window = drawn.and_then(|d| to_window(renderer, d.transform.flatten()));
    let demanded = snapshot_demanded_source_rects(node, picture, renderer, node_to_window);
    if demanded.is_empty() {
        return;
    }
    let Some(own_inv) = picture.composite.transform.flatten().inverse() else {
        return;
    };
    let map = matrix_of_homography(own_inv);
    let carried = map * picture.children;
    let scale = picture.geometry.texture_scale;
    if node.lifecycle_state.strategy.get() == Strategy::Tiled {
        let grid = addressed(node, picture);
        let identity = picture
            .composite
            .clone()
            .transform(Transform::IDENTITY)
            .clip(None);
        let direct = directly_reads(node, renderer);
        for &rect in &demanded {
            let extra = if direct {
                native_visible_tiles(&grid, &identity, rect)
            } else {
                visible_tiles(&grid, &identity, rect, scale)
            };
            want(node, &extra, renderer);
        }
    }
    let has_tiled_member = node
        .members
        .borrow()
        .iter()
        .any(|member| has_tiled_layer(member));
    if has_tiled_member {
        crate::record::without_placing(|| {
            with_capturing(|| {
                with_plan_scale(scale, || {
                    for &rect in &demanded {
                        render_members(
                            node,
                            renderer,
                            Some(carried),
                            picture.perspective,
                            None,
                            rect,
                        );
                    }
                });
            });
        });
    }
}

/// Draws `node`'s own plane under `drawn` (its composite in the current
/// space; `None`: nothing of it shows), by its strategy, returning whether
/// every visible tile of a tiled plane was already recorded at its requested
/// key and current version.
pub(super) fn draw_own_plane_checked<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: Option<Composite>,
    viewport: Rectangle,
) -> bool {
    let own = node.own.borrow().clone();
    if let Some(composite) = &drawn {
        note_past_exact(node, picture, &*renderer, composite, viewport);
    }
    match node.lifecycle_state.strategy.get() {
        Strategy::Texture => {
            if planning() {
                if !renderer.holds(&own) {
                    node.mark_pending();
                }
                return true;
            }
            if let Some(composite) = drawn {
                // Minified — on screen, or into a coarse tile of a group
                // surface — prefiltered, from the level its own footprint
                // there calls for, as its tiles would be were it too large
                // for one texture: never one texture read at full
                // resolution, which aliases.
                let mip = mip(node, picture, renderer, &composite, viewport);
                match mip {
                    Some((texture, scale)) => renderer.draw_cached_in_viewport(
                        &texture,
                        picture.geometry.cache_bounds,
                        picture.content,
                        viewport,
                        composite.owned(Some((
                            everything(picture.geometry.cache_bounds),
                            picture.geometry.cache_bounds,
                            scale,
                        ))),
                    ),
                    None => renderer.draw_cached_in_viewport(
                        &own,
                        picture.geometry.cache_bounds,
                        picture.content,
                        viewport,
                        composite,
                    ),
                }
            }
            true
        }
        Strategy::Live => {
            // Live, members or not: its list keeps its place among the
            // composites (no empty layer reaches the backend: see
            // `renderer::Opening`). Inside an in-run isolation scope, record
            // into its own texture so it stays inside the isolated run.
            if renderer.in_isolation()
                || !draw_live(node, picture, renderer, drawn.as_ref(), viewport)
            {
                // Not expressible by iced here (turned, clipped by a polygon,
                // or inside an in-run isolation scope): the list recorded into
                // the texture instead.
                if record_list(node, picture, renderer)
                    && let Some(composite) = drawn
                {
                    renderer.draw_cached_in_viewport(
                        &own,
                        picture.geometry.cache_bounds,
                        picture.content,
                        viewport,
                        composite,
                    );
                }
            }
            true
        }
        Strategy::Tiled => {
            if !planning() {
                for entry in node.tile_state.tiles.borrow().values() {
                    renderer.touch_texture(&entry.cache);
                }
            }
            let Some(mut composite) = drawn else {
                super::tiles::want(node, &[], renderer);
                return true;
            };
            let (shown, complete) =
                super::tiles::tiles_checked(node, picture, renderer, &composite, viewport);
            let grid = addressed(node, picture);
            composite.snapshot = reader_tile_sampling(&grid, renderer, &shown);
            if composite.snapshot.is_some() {
                composite.sample_family = crate::sampling::fresh_family();
            }
            for (texture, tile) in shown {
                draw_tile(
                    renderer,
                    &texture,
                    &grid,
                    &tile,
                    picture.content,
                    viewport,
                    &composite,
                );
            }
            complete
        }
    }
}

/// Draws `node`'s own plane under `drawn` (its composite in the current
/// space; `None`: nothing of it shows), by its strategy.
pub(super) fn draw_own_plane<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: Option<Composite>,
    viewport: Rectangle,
) {
    let _ = draw_own_plane_checked(node, picture, renderer, drawn, viewport);
}

/// Draws `node`'s members: `carried` is from the node's own layout space to
/// the current space (`None` for the identity), `perspective` the node's,
/// `clip` the clips around the node in the current space.
pub(crate) fn render_members<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    carried: Option<Matrix3d>,
    perspective: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    viewport: Rectangle,
) {
    let members = node.members.borrow().clone();
    let carried = carried.unwrap_or(Matrix3d::IDENTITY);
    for member in &members {
        let attachment = member.attachment.get();
        let member_clip = attachment
            .clip
            .and_then(|rect| ClipPolygon::mapped_rect(carried.flatten(), rect));
        let member_clip = match (clip.cloned(), member_clip, attachment.clip) {
            (_, None, Some(_)) => continue,
            (Some(a), Some(b), _) => match a.intersect(&b) {
                Some(both) => ClipPolygon::reuse(Some(both), &member.lifecycle_state.clips[0]),
                None => continue,
            },
            (a, b, _) => ClipPolygon::reuse(a.or(b), &member.lifecycle_state.clips[0]),
        };
        // The perspective applies in this layer's layout space, to the
        // member as the content places it.
        let to_member = match perspective {
            Some(perspective) => carried * perspective * matrix_of(attachment.relative),
            None => carried * matrix_of(attachment.relative),
        };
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

/// Draws a live node's list at its place, when iced can express the map it
/// is drawn under and its clip is a rectangle there. Returns whether it did.
pub(super) fn draw_live<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    composite: Option<&Composite>,
    viewport: Rectangle,
) -> bool {
    let Some(composite) = composite else {
        return true;
    };
    let Some(list) = node.lifecycle_state.list.borrow().clone() else {
        return false;
    };
    let Some(map) = composite.transform.to_affine() else {
        return false;
    };
    let scale = renderer.scale_factor();
    let Some(transformation) =
        crate::geometry::expressible(map, picture.geometry.content_bounds, scale)
    else {
        return false;
    };
    // The clip, axis-aligned in the current space, or no live drawing.
    let mut clip = viewport;
    if let Some(polygon) = &composite.clip {
        let bounds = polygon.bounds();
        let Some(rect) = ClipPolygon::rect(bounds) else {
            return true;
        };
        let axis_aligned = polygon.points().iter().all(|p| {
            rect.points()
                .iter()
                .any(|q| (p.x - q.x).abs() < 1e-3 && (p.y - q.y).abs() < 1e-3)
        });
        if !axis_aligned {
            return false;
        }
        clip = match clip.intersection(&bounds) {
            Some(clip) => clip,
            None => return true,
        };
    }
    renderer.with_layer(clip, |r| {
        r.with_transformation(transformation, |r| {
            let _ = r.replay(&list);
        });
    });
    true
}

/// The whole-texel offset of `window` from `origin` on the texel grid of
/// `scale` texels per unit from `origin`, when `window` lies on that grid. Both were placed on it in `f64` and narrowed to `f32`, so each
/// is within a few of its `f32` ulps of the grid: 4 of them (scaled to
/// texels) is the slack. `None` off the grid (`Mirror`'s pane box, say) or
/// where `f32` no longer tells texels apart (past `2^22` texels).
pub(super) fn grid_offset(origin: Point, window: Point, scale: f32) -> Option<(i32, i32)> {
    let axis = |origin: f32, window: f32| -> Option<i32> {
        let texels = (f64::from(window) - f64::from(origin)) * f64::from(scale);
        let whole = texels.round();
        let ulps = 4.0 * (f64::from(window.abs()) + f64::from(origin.abs())) * f64::from(scale)
            / f64::from(1_u32 << 24);
        let slack = ulps.max(1.0 / f64::from(1_u32 << 20));
        ((texels - whole).abs() <= slack && whole.abs() < f64::from(1_u32 << 22) && ulps < 0.125)
            .then_some(whole as i32)
    };
    Some((axis(origin.x, window.x)?, axis(origin.y, window.y)?))
}

/// Records `cache` (`size` texels at `scale` per unit) as the window from
/// texel `grid` of a logical render target whose texel grid starts at
/// `origin` in the drawing's space: through `record_in_grid`, with the
/// target's own translation `-origin`, the same for every window of it. So
/// no window computes a position another would not, and the windows of one
/// target, however it is partitioned, hold its texels (the
/// revision's P1). Inside `f` coordinates are the drawing's own.
///
/// `placed`: where the owner composites the target this frame, from the
/// drawing's space to the window's logical pixels ([`owner_placement`]):
/// what a reader inside is placed by (P2). `None`: through where the
/// texture was last composited.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_window<R: SnapshotRenderer>(
    renderer: &mut R,
    cache: &TextureCache,
    size: Size<u32>,
    scale: f32,
    origin: Point,
    grid: (i32, i32),
    placed: Option<Homography>,
    f: impl FnOnce(&mut R),
) -> Record {
    let to_target = Vector::new(-origin.x, -origin.y);
    // From the target's grid (the drawing's space less `origin`) on.
    let placed = placed.map(|placed| {
        placed
            * Homography::from(iced_animate::transform::Affine::with_translation(
                Vector::new(origin.x, origin.y),
            ))
    });
    placing(cache, placed, || {
        renderer.record_in_grid(cache, size, scale, grid, |r| {
            r.with_translation(to_target, f);
        })
    })
}

/// [`record_window`] for the window whose first texel's corner is `window`
/// (in the drawing's space), found on the target's grid by
/// [`grid_offset`]. Off that grid it is no window of the target: recorded
/// from its own corner, a texture of its own (and placed alike).
#[allow(clippy::too_many_arguments)]
pub(super) fn record_at<R: SnapshotRenderer>(
    renderer: &mut R,
    cache: &TextureCache,
    size: Size<u32>,
    scale: f32,
    origin: Point,
    window: Point,
    placed: Option<Homography>,
    f: impl FnOnce(&mut R),
) -> Record {
    if let Some(grid) = grid_offset(origin, window, scale) {
        return record_window(renderer, cache, size, scale, origin, grid, placed, f);
    }
    let placed = placed.map(|placed| {
        placed
            * Homography::from(iced_animate::transform::Affine::with_translation(
                Vector::new(window.x, window.y),
            ))
    });
    placing(cache, placed, || {
        renderer.record(cache, size, scale, |r| {
            r.with_translation(Vector::new(-window.x, -window.y), f);
        })
    })
}

/// The very same grid choice `record_at` made. Allocation is an integer
/// window of this grid; an off-grid recording owns its own origin.
pub(super) fn recorded_grid(
    origin: Point,
    window: Point,
    scale: f32,
) -> crate::sampling::SourceGrid {
    match grid_offset(origin, window, scale) {
        Some(offset) => crate::sampling::SourceGrid {
            origin,
            scale,
            offset,
            frame: None,
        },
        None => crate::sampling::SourceGrid {
            origin: window,
            scale,
            offset: (0, 0),
            frame: None,
        },
    }
}

/// Records a node's list into its own texture, if it is stale. Returns
/// whether there is a texture to show.
pub(super) fn record_list<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
) -> bool {
    let Some(list) = node.lifecycle_state.list.borrow().clone() else {
        return false;
    };
    let own = node.own.borrow().clone();
    let geometry = picture.geometry;
    // The list is newer than what the texture holds (its invalidation was
    // consumed when the list was kept): recorded again.
    let version = node.lifecycle_state.list_version.get();
    if node.lifecycle_state.list_recorded.get() != Some(version) {
        own.invalidate();
    }
    let origin = Vector::new(-geometry.cache_bounds.x, -geometry.cache_bounds.y);
    let record = node.record_own(
        renderer,
        &own,
        geometry.physical,
        geometry.texture_scale,
        Vector::ZERO,
        |r| {
            r.with_translation(origin, |r| {
                let _ = r.replay(&list);
            });
        },
    );
    if !matches!(record, Record::Uncacheable) {
        node.lifecycle_state.list_recorded.set(Some(version));
    }
    !matches!(record, Record::Uncacheable)
}

/// What a group surface tile over `region` (in the node's layout space)
/// shows, as a number: its own tiles over `owned` (the part it draws) with
/// their generations, the perspective its members are seen through, and of
/// each member that lands in the region, its identity and — drawn from one
/// texture — its subtree's versions, or — tiled — its picture, content
/// version and which of its recorded tiles land in the region (and their
/// members'). A tile is recorded again when this changes: when a member tile
/// over it is recorded, not when one elsewhere is.
///
/// What a surface tile (or a glass input) over `region` shows: its own
/// tiles over `owned`, its perspective, and each member landing in it —
/// where and how it is placed, recursively, and `content(member)` for what
/// it holds.
pub(super) fn surface_stamp(
    node: &Node,
    picture: &Picture,
    region: Rectangle,
    owned: Rectangle,
    content: &dyn Fn(&Rc<Node>) -> u64,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    // Its own tiles over the part it owns, as last recorded: its gutter
    // holds the same texels from its own tile's gutter, whatever its
    // neighbours' state.
    let grid = addressed(node, picture);
    let mut own: Vec<(TileKey, u64)> = node
        .tile_state
        .tiles
        .borrow()
        .iter()
        .filter(|(key, _)| {
            tile_of(&grid, **key).is_some_and(|tile| tile.owned.intersection(&owned).is_some())
        })
        .map(|(key, entry)| (*key, entry.generation))
        .collect();
    own.sort_unstable();
    own.hash(&mut hasher);
    if let Some(perspective) = picture.perspective {
        for value in perspective.to_array() {
            value.to_bits().hash(&mut hasher);
        }
    }
    let lands = |map: Matrix3d, rect: Rectangle| {
        ClipPolygon::mapped_rect(map.flatten(), rect)
            .is_some_and(|drawn| drawn.bounds().intersection(&region).is_some())
    };
    let root_child_escapes = !is_backdrop_root(picture);
    let mut parent_prefix: Option<u64> = None;
    let mut sibling_prefix_hasher = std::collections::hash_map::DefaultHasher::new();
    node.damage_state
        .content_version
        .get()
        .hash(&mut sibling_prefix_hasher);
    {
        let own = node.own.borrow().clone();
        (own.id(), own.record_count()).hash(&mut sibling_prefix_hasher);
    }
    for member in node.members.borrow().iter() {
        let Some(shown) = member.picture.get() else {
            prefix_member_stamp(member, &mut sibling_prefix_hasher);
            continue;
        };
        let to_node = then(
            Some(
                picture.perspective.unwrap_or(Matrix3d::IDENTITY)
                    * matrix_of(member.attachment.get().relative),
            ),
            shown.composite.transform.to_matrix(),
        );
        let extent = shown
            .effects
            .bounds_outset(shown.geometry.texture_scale)
            .expand_rect(shown.geometry.cache_bounds);
        if !lands(to_node, extent) {
            prefix_member_stamp(member, &mut sibling_prefix_hasher);
            continue;
        }
        member.id.hash(&mut hasher);
        content(member).hash(&mut hasher);
        // The backdrops its panes draw here: made from what lies behind
        // them, which no change of theirs tells.
        backdrops_within_relative(
            member,
            node,
            picture,
            root_child_escapes,
            &mut parent_prefix,
            &mut sibling_prefix_hasher,
        )
        .hash(&mut hasher);
        if member.lifecycle_state.strategy.get() == Strategy::Tiled {
            member.tile_state.version.get().hash(&mut hasher);
            let shown = addressed(member, &shown);
            let mut landing: Vec<(TileKey, u64)> = member
                .tile_state
                .tiles
                .borrow()
                .iter()
                .filter(|(key, _)| {
                    tile_of(&shown, **key).is_some_and(|tile| lands(to_node, tile.texture))
                })
                .map(|(key, entry)| (*key, entry.generation))
                .collect();
            landing.sort_unstable();
            landing.hash(&mut hasher);
        }
    }
    hasher.finish()
}

/// The group surface of a tiled node, in tiles of the same quadtree as its
/// own: each its own tile copied texel for texel (or, warped, every own tile
/// that lands in it) with its members composited over, in its own space.
/// Only tiles newly shown or made stale by a change are recorded; tiles out
/// of sight are dropped. `keeps`: its members are planes of a 3D context
/// of their own, not part of it. Planning, it plans what the tiles will
/// show instead.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)] // one surface, read top to bottom
pub(super) fn surface_tiles<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
    keeps: bool,
    warp: crate::warp::Warp,
) -> (Vec<(TextureCache, Tile)>, Picture) {
    // The surface's own grid: the layer's extent grown to hold what its
    // members overflow it by (overflow is visible), on the layer's texel
    // grid. Its own tiles keep the layer's grid; they are drawn into every
    // surface tile they meet.
    let tiled = node.lifecycle_state.strategy.get() == Strategy::Tiled;
    if tiled {
        aim(node, picture, visible_local(picture, drawn, viewport));
    }
    // Its own tiles' grid: the window of the layer's around what is in view.
    let grid = addressed(node, picture);
    let surface = if keeps {
        if picture.effects.has_shadow_outset() {
            surface_picture_keeps(picture, visible_part(picture, drawn, viewport))
        } else {
            grid.clone()
        }
    } else {
        surface_picture(node, picture, visible_part(picture, drawn, viewport))
    };
    let scale = device_scale(renderer);
    let visible = visible_tiles(&surface, drawn, viewport, scale);
    let runs_text_shadow = surface_runs_text_shadow(picture);
    let own_visible = if tiled {
        let mut tiles_needed = visible_tiles(&grid, drawn, viewport, scale);
        if runs_text_shadow
            && let Some(shadow_input) = visible
                .iter()
                .map(|tile| text_shadow_input_rect(picture, tile.texture))
                .reduce(|whole, rect| whole.union(&rect))
            && let Some(clipped) = shadow_input.intersection(&grid.geometry.cache_bounds)
        {
            let own_scale = tiles_needed
                .first()
                .map_or(picture.geometry.texture_scale, |tile| tile.scale);
            let extra = visible_tiles(
                &grid,
                &Composite::new(FilterQuality::Bilinear),
                clipped,
                own_scale,
            );
            for tile in extra {
                if !tiles_needed.iter().any(|kept| kept.key == tile.key) {
                    tiles_needed.push(tile);
                }
            }
        }
        tiles_needed
    } else {
        Vec::new()
    };
    want(node, &own_visible, renderer);
    let own_texture = node.own.borrow().clone();
    let has_members = !keeps && !node.members.borrow().is_empty();
    let round_inside = corners_in_surface(picture);
    let target_origin = surface.grown_from.map_or_else(
        || surface.geometry.cache_bounds.position(),
        |extent| extent.position(),
    );
    let whole_text_shadow_content = if round_inside || keeps {
        picture.geometry.cache_bounds
    } else {
        overflowing_without_ink(node, picture)
    };
    let placed = owner_placement(renderer, drawn);
    let placed_bits = placed_stamp(node, placed);
    let draw = |r: &mut R,
                tile: &Tile,
                own: &[(TextureCache, Tile)],
                whole_text_shadow_stamp: u64| {
        let draw_own = |r: &mut R, clip_rect: Rectangle, flat: Composite| {
            if tiled {
                // All own tiles contributing to this surface region share its centre read.
                let mut flat = flat;
                flat.sample_family = crate::sampling::fresh_family();
                for (texture, part) in own {
                    if !warp.is_live() && part.texture.intersection(&clip_rect).is_none() {
                        continue;
                    }
                    draw_tile(
                        r,
                        texture,
                        &grid,
                        part,
                        picture.geometry.content_bounds,
                        clip_rect,
                        &flat,
                    );
                }
            } else {
                // A group too large for one surface, in one texture itself.
                // A coarse group tile reads the same prefiltered own level as
                // the tiled-source route. Reading the full texture bilinearly
                // here aliases, even though the surface itself is one group.
                let reduced = (!planning())
                    .then(|| mip(node, picture, r, &flat, clip_rect))
                    .flatten();
                let (source, flat) = match reduced {
                    Some((texture, scale)) => (
                        texture,
                        flat.owned(Some((
                            everything(picture.geometry.cache_bounds),
                            picture.geometry.cache_bounds,
                            scale,
                        ))),
                    ),
                    None => (own_texture.clone(), flat),
                };
                r.draw_cached_in_viewport(
                    &source,
                    picture.geometry.cache_bounds,
                    picture.geometry.content_bounds,
                    clip_rect,
                    flat,
                );
            }
        };
        if planning() {
            let flat = Composite::new(FilterQuality::Bilinear).warp(warp);
            let plan_rect = if runs_text_shadow {
                text_shadow_input_rect(picture, tile.texture)
            } else {
                tile.texture
            };
            draw_own(r, plan_rect, flat);
            if !keeps {
                render_members(node, r, None, picture.perspective, None, plan_rect);
            }
            return;
        }
        if picture.effects.has_outer_box_shadow() {
            let outer = ShadowPaint::new(
                picture.effects.box_shadow.clone(),
                picture.geometry.content_bounds,
                ShadowMode::Outer,
            )
            .with_corners(picture.effects.corners)
            .with_clip(tile.texture);
            r.with_layer(tile.texture, |r| {
                r.draw_box_shadow(&outer, &node.shadow_state.outer);
            });
        }
        if runs_text_shadow {
            let whole = if !tiled && !has_members && !warp.is_live() {
                // Tile-independent stamp (`0`): `own_texture`'s id, record count,
                // and generation are hashed inside `prepare_surface_text_shadow`,
                // so every tile in the surface shares one cached pass.
                prepare_surface_text_shadow(
                    node,
                    picture,
                    r,
                    &own_texture,
                    picture.geometry.cache_bounds,
                    round_inside,
                    0,
                )
            } else {
                prepare_recorded_surface_text_shadow(
                    node,
                    picture,
                    r,
                    whole_text_shadow_content,
                    round_inside,
                    whole_text_shadow_stamp,
                    placed,
                    |inner| {
                        draw_own(
                            inner,
                            whole_text_shadow_content,
                            Composite::new(FilterQuality::Bilinear).warp(warp),
                        );
                        if has_members {
                            render_members(
                                node,
                                inner,
                                None,
                                picture.perspective,
                                None,
                                whole_text_shadow_content,
                            );
                        }
                        true
                    },
                )
            };
            if let Some((shadowed, shadowed_bounds)) = whole {
                r.draw_cached_in_viewport(
                    &shadowed,
                    shadowed_bounds,
                    shadowed_bounds,
                    tile.texture,
                    Composite::new(FilterQuality::Bilinear),
                );
            } else if !draw_windowed_text_shadow(
                node,
                picture,
                r,
                tile.texture,
                tile.scale,
                target_origin,
                round_inside,
                placed,
                |inner, input_rect| {
                    draw_own(
                        inner,
                        input_rect,
                        Composite::new(FilterQuality::Bilinear).warp(warp),
                    );
                    if has_members {
                        render_members(node, inner, None, picture.perspective, None, input_rect);
                    }
                },
            ) {
                let mut flat = Composite::new(FilterQuality::Bilinear).warp(warp);
                if round_inside {
                    flat = flat.corners(picture.effects.corners);
                }
                draw_own(r, tile.texture, flat);
                if !keeps {
                    render_members(node, r, None, picture.perspective, None, tile.texture);
                }
            }
        } else if round_inside && has_members {
            let content_cache = node.shadow_state.content_surface.borrow().clone();
            content_cache.invalidate();
            let physical = Size::new(
                (tile.texture.width * tile.scale).round().max(1.0) as u32,
                (tile.texture.height * tile.scale).round().max(1.0) as u32,
            );
            let record = record_at(
                r,
                &content_cache,
                physical,
                tile.scale,
                target_origin,
                tile.texture.position(),
                None,
                |inner| {
                    draw_own(
                        inner,
                        tile.texture,
                        Composite::new(FilterQuality::Bilinear).warp(warp),
                    );
                    render_members(node, inner, None, picture.perspective, None, tile.texture);
                },
            );
            if !matches!(record, Record::Uncacheable) {
                r.draw_cached_in_viewport(
                    &content_cache,
                    tile.texture,
                    picture.geometry.content_bounds,
                    tile.texture,
                    Composite::new(FilterQuality::Bilinear).corners(picture.effects.corners),
                );
            }
        } else {
            let mut flat = Composite::new(FilterQuality::Bilinear).warp(warp);
            if round_inside {
                flat = flat.corners(picture.effects.corners);
            }
            draw_own(r, tile.texture, flat);
            if !keeps {
                render_members(node, r, None, picture.perspective, None, tile.texture);
            }
        }
        if picture.effects.has_inset_box_shadow() {
            let inset = ShadowPaint::new(
                picture.effects.box_shadow.clone(),
                picture.geometry.content_bounds,
                ShadowMode::Inset,
            )
            .with_corners(picture.effects.corners)
            .with_clip(tile.texture);
            r.with_layer(tile.texture, |r| {
                r.draw_box_shadow(&inset, &node.shadow_state.inset);
            });
        }
    };
    if planning() {
        for tile in &visible {
            with_plan_scale(tile.scale, || draw(renderer, tile, &[], 0));
        }
        return (Vec::new(), surface);
    }
    if !tiled
        && node.lifecycle_state.strategy.get() == Strategy::Live
        && !record_list(node, picture, renderer)
    {
        return (Vec::new(), surface);
    }
    node.surface_state.in_tiles.set(!keeps);
    let own = recorded(node, &grid, own_visible);
    // Each physical surface tile records through its own nested renderer.
    // Recording an unrelated target must leave the parent's semantic run
    // open: flushing here quantizes its prefix merely because P is tiled.
    // record_in_grid still closes the parent when it reads the target being
    // replaced or one of its captured sources has become stale.
    node.surface_state
        .tiles
        .borrow_mut()
        .retain(|key, _| visible.iter().any(|tile| tile.key == *key));
    // What its members' changes damaged, in its layout space, each member
    // accounted for on its own: the surface tiles there record again.
    let damage = member_damage(node, picture);
    // Tile-independent content stamp shared by every surface tile for whole-
    // content text_shadow caching (zero stamp thrashing across tiles).
    let whole_text_shadow_stamp = if runs_text_shadow && (tiled || has_members || warp.is_live()) {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        surface_stamp(
            node,
            picture,
            whole_text_shadow_content,
            everything_rect(picture.geometry.cache_bounds),
            &|member| total_records(member),
        )
        .hash(&mut hasher);
        keeps.hash(&mut hasher);
        placed_bits.hash(&mut hasher);
        if tiled {
            for (texture, part) in &own {
                if warp.is_live()
                    || part
                        .texture
                        .intersection(&whole_text_shadow_content)
                        .is_some()
                {
                    (
                        part.key,
                        texture.id(),
                        texture.record_count(),
                        texture.generation(),
                    )
                        .hash(&mut hasher);
                }
            }
        } else {
            (
                own_texture.id(),
                own_texture.record_count(),
                own_texture.generation(),
            )
                .hash(&mut hasher);
        }
        warp.hash_canonical(&mut hasher);
        round_inside.hash(&mut hasher);
        hasher.finish()
    } else {
        0
    };
    let mut out = Vec::new();
    for tile in visible {
        // Under a warp or text_shadow, own tiles outside `tile.owned` can
        // contribute to this tile.
        let owned = if warp.is_live() || runs_text_shadow {
            everything_rect(picture.geometry.cache_bounds)
        } else {
            tile.owned
        };
        let damage_rect = if runs_text_shadow {
            text_shadow_input_rect(picture, tile.texture)
        } else {
            tile.texture
        };
        let stamp = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            surface_stamp(node, picture, damage_rect, owned, &|_| 0).hash(&mut hasher);
            keeps.hash(&mut hasher);
            placed_bits.hash(&mut hasher);
            // Where it lies: a surface's grid moves with a window over a far
            // overflow (`surface_picture`), and a key then names another
            // rectangle.
            for value in [
                tile.texture.x,
                tile.texture.y,
                tile.texture.width,
                tile.texture.height,
                tile.scale,
            ] {
                value.to_bits().hash(&mut hasher);
            }
            // In one texture: what it holds.
            if !tiled {
                (
                    own_texture.id(),
                    own_texture.record_count(),
                    own_texture.generation(),
                )
                    .hash(&mut hasher);
            }
            picture.effects.box_shadow.hash_exact(&mut hasher);
            picture.effects.text_shadow.hash_exact(&mut hasher);
            if round_inside {
                super::hash_corners(picture.effects.corners, &mut hasher);
            }
            hasher.finish()
        };
        let damaged = damage.meets(damage_rect);
        let cache = {
            let mut tiles = node.surface_state.tiles.borrow_mut();
            let entry = tiles
                .entry(tile.key)
                .or_insert_with(|| (TextureCache::new(), u64::MAX));
            if entry.1 != stamp || damaged {
                entry.0.invalidate();
            }
            entry.0.clone()
        };
        let physical = Size::new(
            (tile.texture.width * tile.scale).round().max(1.0) as u32,
            (tile.texture.height * tile.scale).round().max(1.0) as u32,
        );
        // A window of the surface's texel grid of its level, from the
        // layer's corner (`anchored`): every tile, and the surface in one
        // texture, in that one grid.
        let record = record_at(
            renderer,
            &cache,
            physical,
            tile.scale,
            target_origin,
            tile.texture.position(),
            placed,
            |r| {
                crate::diagnostics::add(|local| &local.surface_tile_records, 1);
                draw(r, &tile, &own, whole_text_shadow_stamp);
            },
        );
        if matches!(record, Record::Uncacheable) {
            continue;
        }
        if let Some(entry) = node.surface_state.tiles.borrow_mut().get_mut(&tile.key) {
            entry.1 = stamp;
        }
        out.push((cache, tile));
    }
    if !keeps {
        touch_active_subtree(node, renderer);
    }
    (out, surface)
}

/// A group drawn from its surface in tiles (`surface_tiles`), each recorded
/// once and composited with the group's opacity, which the tiles' partition
/// applies once to every pixel; showing its content and its members'
/// overflow.
pub(super) fn draw_surface_tiles<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
) {
    draw_surface_tiles_with_keeps(node, picture, renderer, drawn, viewport, false);
}

fn draw_surface_tiles_with_keeps<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
    keeps: bool,
) {
    let (shown, surface) = surface_tiles(
        node,
        picture,
        renderer,
        drawn,
        viewport,
        keeps,
        crate::warp::Warp::None,
    );
    let content = if picture.crop.is_none()
        && (shadow_expands_surface(picture)
            || (!picture.effects.has_corners()
                && !contains(picture.geometry.cache_bounds, surface.geometry.cache_bounds)))
    {
        picture.content.union(&surface.geometry.cache_bounds)
    } else {
        picture.content
    };
    // What the group paints, the same for every tile and whatever the
    // tiles are: each tile's composite is cut to it (`draw_tile`).
    let shape = if keeps {
        own_painted_shape(picture)
    } else {
        painted_shape(node, picture)
    };
    let mut tile_drawn = if corners_in_surface(picture) {
        drawn.clone().corners(iced_animate::Corners::ZERO)
    } else {
        drawn.clone()
    };
    if tile_drawn.warp.is_live() {
        tile_drawn.warp_frame = Some(tile_drawn.warp_frame(picture.content));
    }
    for (texture, tile) in shown {
        draw_tile(
            renderer,
            &texture,
            &surface,
            &tile,
            content,
            viewport,
            &tile_drawn.clone().cut(shape.clone()),
        );
    }
}

/// Whether the group surface of `node`, drawn as `drawn` within `viewport`,
/// would be drawn in tiles coarser than full resolution anywhere: the
/// tiles [`surface_tiles`] would show, chosen as it chooses them. Then the
/// group is drawn in those tiles whether or not one texture would hold it,
/// so that a group in one texture is only ever one drawn at full
/// resolution, where it and its tiles show the same pixels. `keeps`: its
/// members are planes of a 3D context of their own, and its surface is its
/// own extent (as [`surface_tiles`] takes it).
pub(super) fn surface_minified<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &R,
    drawn: &Composite,
    viewport: Rectangle,
    keeps: bool,
) -> bool {
    let surface = if keeps {
        if picture.effects.has_shadow_outset() {
            surface_picture_keeps(picture, visible_part(picture, drawn, viewport))
        } else {
            addressed(node, picture)
        }
    } else {
        surface_picture(node, picture, visible_part(picture, drawn, viewport))
    };
    visible_tiles(&surface, drawn, viewport, device_scale(renderer))
        .iter()
        .any(|tile| tile.key.0 > 0)
}

/// [`surface_picture`] for a 3D `preserve-3d` layer whose members stay as
/// separate 3D planes (`keeps == true`), growing only by its own ink outset.
pub(super) fn surface_picture_keeps(picture: &Picture, shown: Rectangle) -> Picture {
    let extent = picture.geometry.cache_bounds;
    let scale = picture.geometry.texture_scale;
    let grown = aligned(overflow_edges_of(None, picture, true), extent, scale);
    let mut surface = if grown.fits(scale) {
        let grown = grown.rect();
        if grown == extent {
            picture.clone()
        } else {
            regrid(picture, grown, scale)
        }
    } else {
        let (region, fitted) = window_around(grown, Some(shown), extent, scale);
        regrid(picture, region, fitted)
    };
    surface.grown_from = Some(extent);
    surface
}

/// `picture` with its extent grown to hold its members' overflow (see
/// [`overflowing`]): the grid its group surface is tiled on.
///
/// A grid has at most [`MAX_GRID_TEXELS`] texels a side. Past that — a
/// member placed far away, or the layer itself that long — the grid is the
/// part of the grown extent around `shown` (what is in view, in the node's
/// layout space): see [`window_around`]. Nothing in view is left out, and
/// the layer keeps its resolution wherever `f32` can address it.
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
pub(super) fn surface_picture(node: &Node, picture: &Picture, shown: Rectangle) -> Picture {
    let extent = picture.geometry.cache_bounds;
    let scale = picture.geometry.texture_scale;
    let grown = aligned(overflow_edges(node, picture), extent, scale);
    let mut surface = if grown.fits(scale) {
        let grown = grown.rect();
        if grown == extent {
            picture.clone()
        } else {
            regrid(picture, grown, scale)
        }
    } else {
        let (region, fitted) = window_around(grown, Some(shown), extent, scale);
        regrid(picture, region, fitted)
    };
    // Every level's texels on its grid from the layer's corner, wherever
    // the surface starts (`anchored`); every level a view may need, however
    // far it reaches (`visible_tiles`).
    surface.grown_from = Some(extent);
    surface
}

/// `grown` (an extent grown to hold its members' overflow, on the layer's
/// texel grid from `extent`'s corner) with its near edges moved out to the
/// texel grid of level [`EXACT_LEVELS`] (16 texels): so the levels
/// assembled at full resolution of the surface's tiles have their texels
/// where the layer's own tiles of those levels have theirs. Where a member
/// overflows on the left or the top — however far, and off screen — the
/// surface's coarse texels then still pair the same units of what is in
/// view, and a minified view shows the same pixels with or without it.
/// Not the grid of the coarsest level (`2^14` texels): that moved the
/// surface's tile boundaries by up to a whole tile, and an ordinary group
/// overflowing a little recorded 15 surface tiles for the 9 it needs
/// (`tests/propagation.rs`); 16 texels move them by less than a sixtieth
/// of a tile. Every level, past [`EXACT_LEVELS`] too, has its texels
/// anchored to the layer's corner by the tiles themselves
/// ([`Picture::grown_from`], [`anchored`], [`grid_rect`]).
pub(super) fn aligned(grown: Edges, extent: Rectangle, scale: f32) -> Edges {
    let block = f64::from(1_u32 << EXACT_LEVELS) / f64::from(scale);
    let down = |value: f64, origin: f32| {
        if value >= f64::from(origin) {
            return value;
        }
        let blocks = ((value - f64::from(origin)) / block).floor();
        (f64::from(origin) + blocks * block).max(-f64::from(f32::MAX))
    };
    Edges {
        x0: down(grown.x0, extent.x),
        y0: down(grown.y0, extent.y),
        ..grown
    }
}

/// A rectangle by its edges, in `f64`: each edge exact however far the
/// opposite one lies (a `Rectangle` reaching `1e23` units to the left
/// keeps its right edge only to `f32`'s spacing there, billions of units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Edges {
    pub(super) x0: f64,
    pub(super) y0: f64,
    pub(super) x1: f64,
    pub(super) y1: f64,
}

impl Edges {
    pub(super) fn of(rect: Rectangle) -> Self {
        Self {
            x0: f64::from(rect.x),
            y0: f64::from(rect.y),
            x1: f64::from(rect.x) + f64::from(rect.width),
            y1: f64::from(rect.y) + f64::from(rect.height),
        }
    }

    pub(super) fn union(self, other: Self) -> Self {
        Self {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }

    pub(super) fn width(self) -> f64 {
        self.x1 - self.x0
    }

    pub(super) fn height(self) -> f64 {
        self.y1 - self.y0
    }

    /// As a `Rectangle`: finite, its far edges to `f32`'s spacing.
    pub(super) fn rect(self) -> Rectangle {
        let narrow = |value: f64| value.clamp(-f64::from(f32::MAX), f64::from(f32::MAX));
        let (x0, y0) = (narrow(self.x0), narrow(self.y0));
        let length = |from: f64, to: f64| narrow(to - from).max(0.0) as f32;
        Rectangle::new(
            Point::new(x0 as f32, y0 as f32),
            Size::new(length(x0, self.x1), length(y0, self.y1)),
        )
    }

    /// Whether a grid over it at `scale` texels per unit is at most
    /// [`MAX_GRID_TEXELS`](crate::geometry::MAX_GRID_TEXELS) a side.
    pub(super) fn fits(self, scale: f32) -> bool {
        self.width().max(self.height()) * f64::from(scale)
            <= f64::from(crate::geometry::MAX_GRID_TEXELS)
    }
}

/// Whether a grid over `extent` at `scale` texels per unit is at most
/// [`MAX_GRID_TEXELS`] a side.
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
pub(super) fn fits_grid(extent: Rectangle, scale: f32) -> bool {
    f64::from(extent.width.max(extent.height)) * f64::from(scale)
        <= f64::from(crate::geometry::MAX_GRID_TEXELS)
}

/// `picture` with its grid over `region` (on the layer's texel grid) at
/// `scale` texels per unit: the layer's, or one coarser
/// ([`window_around`]).
pub(super) fn regrid(picture: &Picture, region: Rectangle, scale: f32) -> Picture {
    let mut regridded = picture.clone();
    let cover = scale != picture.geometry.texture_scale;
    let physical = crate::geometry::grid_size(region.size(), scale, cover);
    let length =
        |texels: u32| (f64::from(texels) / f64::from(scale)).min(f64::from(f32::MAX)) as f32;
    regridded.geometry.texture_scale = scale;
    regridded.geometry.physical = physical;
    regridded.geometry.cache_bounds = Rectangle::new(
        region.position(),
        Size::new(length(physical.width), length(physical.height)),
    );
    regridded
}

/// The part of `grown` a grid past [`MAX_GRID_TEXELS`] addresses around
/// `shown` (what is in view; `None`: the corner of `extent`; not finite:
/// all of `grown`), and its
/// texels per unit: whole blocks of [`SURFACE_WINDOW_TEXELS`] on the
/// layer's texel grid (so it moves only when the view crosses a block), at
/// the layer's own resolution `scale`.
///
/// What lies far from `shown`, however far, has no say. Coarser only where
/// what is shown has no finer detail to give: halved, level by level, while
/// `f32` cannot place the window's texels there (its spacing at the
/// window's farthest coordinate wider than a texel: layout itself is no
/// finer) — or all of `grown` fitted to one grid, when that is at most one
/// level coarser still; and fitted to one
/// grid ([`addressable_scale`]) when what is shown is itself longer than a
/// grid (seen from so far that its texels are far finer than the device's
/// pixels).
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
/// [`addressable_scale`]: crate::geometry::addressable_scale
pub(super) fn window_around(
    grown: Edges,
    shown: Option<Rectangle>,
    extent: Rectangle,
    scale: f32,
) -> (Rectangle, f32) {
    let corner = Rectangle::new(extent.position(), Size::ZERO);
    let mut level = scale;
    loop {
        // What is shown cannot be said (not finite): all of it.
        let region =
            surface_window(grown, shown.unwrap_or(corner), extent, level).unwrap_or(grown.rect());
        let fitted = crate::geometry::addressable_scale(region.size(), level);
        let far = [
            region.x,
            region.y,
            region.x + region.width,
            region.y + region.height,
        ]
        .into_iter()
        .fold(0.0_f32, |far, value| far.max(value.abs()));
        let placed = f64::from(spacing(far)) * f64::from(fitted) <= 1.0;
        // Placed, or all of it addressed already (or nothing left to
        // halve): no coarser level addresses more.
        let whole = |of: f32, by: f64| f64::from(of) >= by * (1.0 - 1e-6);
        let all = whole(region.width, grown.width()) && whole(region.height, grown.height());
        if placed || all || level <= f32::MIN_POSITIVE * 2.0 {
            // Halved for `f32`'s sake: all of `grown` fitted to one grid
            // instead when that is at most one level coarser — the same
            // detail, on one grid for every view of that part.
            if level < scale && !all {
                let whole = crate::geometry::addressable_scale(grown.rect().size(), scale);
                if f64::from(whole) * 2.0 >= f64::from(fitted) {
                    return (grown.rect(), whole);
                }
            }
            return (region, fitted);
        }
        level /= 2.0;
    }
}

/// The grid a tiled layer's own tiles are addressed on: its picture's, or —
/// longer than [`MAX_GRID_TEXELS`] a side at its resolution — the window of
/// it around what was last in view ([`aim`], [`window_around`]), at its own
/// resolution. So content far from what is in view, however far, never
/// lowers the resolution of what is: the cap applies to what is addressed,
/// not to what is shown. Before anything was in view, the window is at the
/// layer's corner.
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
pub(crate) fn addressed(node: &Node, picture: &Picture) -> Picture {
    let extent = picture.geometry.cache_bounds;
    let scale = picture.geometry.texture_scale;
    if fits_grid(extent, scale) {
        return picture.clone();
    }
    let (region, fitted) = window_around(
        Edges::of(extent),
        node.tile_state.grid_aim.get(),
        extent,
        scale,
    );
    regrid(picture, region, fitted)
}

/// Aims the window a tiled layer longer than one grid addresses
/// ([`addressed`]) at `needed` — what of its layout space is in view —
/// when the window it has does not hold it, or holds it coarser than one
/// aimed at it would. A new window starts the tiling over: its keys name
/// other cells. Nothing in view (`None`) leaves the window where it is.
pub(super) fn aim(node: &Node, picture: &Picture, needed: Option<Rectangle>) {
    let extent = picture.geometry.cache_bounds;
    let scale = picture.geometry.texture_scale;
    let Some(needed) = needed.filter(|needed| crate::geometry::is_finite(*needed)) else {
        return;
    };
    if fits_grid(extent, scale) {
        return;
    }
    let current = window_around(
        Edges::of(extent),
        node.tile_state.grid_aim.get(),
        extent,
        scale,
    );
    let aimed = window_around(Edges::of(extent), Some(needed), extent, scale);
    let held = needed
        .intersection(&extent)
        .is_none_or(|needed| contains(current.0, needed));
    if held && current.1 >= aimed.1 {
        return;
    }
    node.tile_state.grid_aim.set(Some(needed));
    if aimed != current {
        node.tile_state.tiles.borrow_mut().clear();
        node.tile_state.areas.borrow_mut().clear();
        node.surface_state.tiles.borrow_mut().clear();
        node.tile_state.released.set(true);
    }
}

/// The blocks a group surface's grid past [`MAX_GRID_TEXELS`] is windowed
/// in, in texels: `2^20`, so the window moves only when the view crosses
/// one, and what is in view and a block around it fit.
///
/// [`MAX_GRID_TEXELS`]: crate::geometry::MAX_GRID_TEXELS
pub(super) const SURFACE_WINDOW_TEXELS: f64 = 1_048_576.0;

/// The part of `grown` within a block of `shown`, in whole blocks of
/// [`SURFACE_WINDOW_TEXELS`] from `extent`'s corner (so on the layer's
/// texel grid), or `None` when what is shown cannot be said (not finite).
pub(super) fn surface_window(
    grown: Edges,
    shown: Rectangle,
    extent: Rectangle,
    scale: f32,
) -> Option<Rectangle> {
    if !crate::geometry::is_finite(shown) {
        return None;
    }
    let block = SURFACE_WINDOW_TEXELS / f64::from(scale);
    let snap = |value: f32, origin: f32, up: bool| {
        let blocks = (f64::from(value) - f64::from(origin)) / block;
        let blocks = if up {
            blocks.ceil() + 1.0
        } else {
            blocks.floor() - 1.0
        };
        (f64::from(origin) + blocks * block).clamp(-f64::from(f32::MAX), f64::from(f32::MAX))
    };
    let x0 = snap(shown.x, extent.x, false).max(grown.x0);
    let y0 = snap(shown.y, extent.y, false).max(grown.y0);
    let x1 = snap(shown.x + shown.width, extent.x, true).min(grown.x1);
    let y1 = snap(shown.y + shown.height, extent.y, true).min(grown.y1);
    // Nothing of it shown: a block of it at the layer, which draws nothing
    // there either.
    if x0.is_nan() || y0.is_nan() || x0 >= x1 || y0 >= y1 {
        return Some(Rectangle::new(
            extent.position(),
            Size::new(
                extent.width.min(block as f32),
                extent.height.min(block as f32),
            ),
        ));
    }
    Some(Rectangle::new(
        Point::new(x0 as f32, y0 as f32),
        Size::new((x1 - x0) as f32, (y1 - y0) as f32),
    ))
}

/// Records the node's surface, if what it shows changed: its own plane
/// copied texel for texel and its members composited over it, in the
/// texture's own space. Returns whether there is a surface to show.
/// The region [`build_surface`] records `node`'s group surface over: the
/// whole layer and whatever of its members overflows it, on its texel
/// grid; `None` past one texture.
pub(super) fn surface_region<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &R,
) -> Option<Rectangle> {
    let scale = picture.geometry.texture_scale;
    let region = overflowing(node, picture);
    let physical = Size::new(
        (region.width * scale).round().max(1.0) as u32,
        (region.height * scale).round().max(1.0) as u32,
    );
    renderer.fits(physical).then_some(region)
}

/// Whether `node`'s group surface still holds what its evidence says it
/// does. While the scene epoch has not moved since the evidence was taken
/// nothing it holds can have changed, and the subtree is not walked (tests
/// walk it anyway and check that); otherwise it is walked and compared.
fn unchanged_since_evidence(
    node: &Rc<Node>,
    keeps: bool,
    include_backdrop: bool,
    placed: Option<Homography>,
) -> bool {
    let epoch = crate::node::tree::scene_epoch();
    if node.surface_state.evidence.taken_at(epoch) {
        debug_assert!(
            node.surface_state.evidence.borrow().as_ref()
                == Some(&surface_evidence(node, keeps, include_backdrop, placed)),
            "the scene epoch held still across a change of a group surface's evidence"
        );
        return true;
    }
    crate::diagnostics::add(|local| &local.surface_evidence_walks, 1);
    let same = node.surface_state.evidence.borrow().as_ref()
        == Some(&surface_evidence(node, keeps, include_backdrop, placed));
    if same {
        node.surface_state.evidence.confirm_at(epoch);
    }
    same
}

pub(super) fn build_surface<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    include_backdrop: bool,
) -> Option<Rectangle> {
    build_surface_with_keeps(node, picture, renderer, drawn, include_backdrop, false)
}

#[allow(clippy::too_many_lines)]
fn build_surface_with_keeps<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    include_backdrop: bool,
    keeps: bool,
) -> Option<Rectangle> {
    let geometry = picture.geometry;
    let extent = geometry.cache_bounds;
    let scale = geometry.texture_scale;
    // The whole layer and (when `!keeps`) whatever of its members overflows it
    // (overflow is visible), on its texel grid; past one texture, `None`: the
    // caller draws the surface in tiles instead.
    let region = if keeps {
        let own_region = own_with_ink(picture);
        let own_physical = Size::new(
            (own_region.width * scale).round().max(1.0) as u32,
            (own_region.height * scale).round().max(1.0) as u32,
        );
        renderer.fits(own_physical).then_some(own_region)?
    } else {
        surface_region(node, picture, renderer)?
    };
    let physical = Size::new(
        (region.width * scale).round().max(1.0) as u32,
        (region.height * scale).round().max(1.0) as u32,
    );
    let tiled = node.lifecycle_state.strategy.get() == Strategy::Tiled;
    let draw_own = |r: &mut R, flat: Composite| {
        if tiled {
            let shown = tiles(node, picture, r, &flat, region);
            let grid = addressed(node, picture);
            let tile_content = if crate::cached::has_corners(flat.corners) {
                picture.geometry.content_bounds
            } else {
                region
            };
            for (texture, tile) in shown {
                let content = if crate::cached::has_corners(flat.corners) {
                    tile_content
                } else {
                    tile.texture
                };
                draw_tile(r, &texture, &grid, &tile, content, region, &flat);
            }
        } else {
            let own = node.own.borrow().clone();
            if planning()
                && node.lifecycle_state.strategy.get() == Strategy::Texture
                && !r.holds(&own)
            {
                node.mark_pending();
            }
            let content = if crate::cached::has_corners(flat.corners) {
                picture.geometry.content_bounds
            } else {
                extent
            };
            r.draw_cached_in_viewport(&own, extent, content, region, flat);
        }
    };
    if planning() {
        // What the surface will show, as it will draw it.
        draw_own(renderer, Composite::new(FilterQuality::Bilinear));
        if !keeps {
            render_members(node, renderer, None, picture.perspective, None, region);
        }
        return Some(region);
    }
    let version = if include_backdrop {
        node.filtered_version()
    } else {
        node.picture_version()
    };
    // Composited under `drawn` (the caller's `draw_cached`): a snapshot
    // reader inside is placed by that, and moved it is made again.
    let placed = owner_placement(renderer, drawn);
    let placed_bits = placed_stamp(node, placed);
    // The exact evidence last: walked only when every cheap check holds
    // and the scene changed since it was taken.
    let cheap = node.surface_state.built.get() == version
        && node.surface_state.region.get() == region
        && node.surface_state.keeps.get() == Some(keeps)
        && node.surface_state.has_backdrop.get() == include_backdrop
        && node.surface_state.placed.get() == placed_bits;
    let still = cheap && unchanged_since_evidence(node, keeps, include_backdrop, placed);
    if !still {
        node.surface().invalidate();
    }
    node.surface_state.keeps.set(Some(keeps));
    node.surface_state.has_backdrop.set(include_backdrop);
    node.surface_state.placed.set(placed_bits);
    // A live layer may hold its content only as a display list: into its
    // texture first, which the surface copies — only when the surface is
    // recorded, so that an unchanged surface leaves that texture unused
    // (and freed) rather than recording it again (`kept`).
    let mut kept = true;
    // A window of the layer's texel grid from its corner, as its surface
    // tiles are.
    let record = record_at(
        renderer,
        &node.surface(),
        physical,
        scale,
        extent.position(),
        region.position(),
        placed,
        |r| {
            if node.lifecycle_state.strategy.get() == Strategy::Live
                && !record_list(node, picture, r)
            {
                kept = false;
                return;
            }
            draw_surface_layers(node, picture, r, region, keeps, placed, version, &draw_own);
        },
    );
    if !kept {
        node.surface().invalidate();
        return None;
    }
    if matches!(record, Record::Fresh) {
        crate::diagnostics::add(|local| &local.group_surface_records, 1);
    } else if matches!(record, Record::Reused) && !keeps {
        touch_active_subtree(node, renderer);
    }
    node.surface_state.built.set(version);
    // Taken again unless it was current and nothing changed since.
    let epoch = crate::node::tree::scene_epoch();
    if !(still && node.surface_state.evidence.taken_at(epoch)) {
        crate::diagnostics::add(|local| &local.surface_evidence_walks, 1);
        node.surface_state.evidence.set_at(
            surface_evidence(node, keeps, include_backdrop, placed),
            epoch,
        );
    }
    node.surface_state.in_tiles.set(false);
    node.surface_state.region.set(region);
    (!matches!(record, Record::Uncacheable)).then_some(region)
}

/// What [`plan_filtered`] and [`run_planned`] made of a picture.
pub(super) enum Filtered {
    /// `filtered` holds the picture through its filter, over `bounds` (the
    /// picture's layout space).
    Done {
        filtered: TextureCache,
        bounds: Rectangle,
    },
    /// The filter's output is empty: nothing to draw.
    Nothing,
    /// The backend could not filter (the source not recorded, say).
    Failed,
    /// The source could not be made (a group surface past one texture, or
    /// a live layer's list not recorded): drawn in chunks instead.
    Unprepared,
    /// The picture fits one texture, its filter's extent does not.
    PastOneTexture,
}

/// Whether a planned single-texture filter should be skipped, run as one
/// full-extent texture, or diverted to bounded viewport-windowed chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FilterDemand {
    /// None of the filter's output reaches the demanded viewport area.
    Empty,
    /// Run (or reuse) the full single-texture filter plan.
    Full,
    /// Divert to bounded viewport-windowed chunks (`filtered_chunks`).
    Windowed,
}

/// Decides whether a planned single-texture filter should be skipped
/// ([`FilterDemand::Empty`]), run whole ([`FilterDemand::Full`]), or diverted
/// to bounded viewport-windowed chunks ([`FilterDemand::Windowed`]).
pub(super) fn filter_demand_decision<R: SnapshotRenderer>(
    node: &Node,
    renderer: &R,
    planned: &Planned,
    demand: OutputDemand,
    glass: bool,
) -> FilterDemand {
    if demand == OutputDemand::Empty {
        return FilterDemand::Empty;
    }
    if !glass
        && !renderer.reader_derived(&planned.filtered)
        && !planned.is_current(node, renderer)
        && let OutputDemand::Rect(demand_rect) = demand
    {
        let extent_area = u128::from(planned.size.width) * u128::from(planned.size.height);
        if extent_area > 65_536 {
            let visible_area = meet(planned.extent, demand_rect).map_or(0_u128, |vis| {
                u128::from(vis.x1.abs_diff(vis.x0))
                    .saturating_mul(u128::from(vis.y1.abs_diff(vis.y0)))
            });
            if visible_area == 0 {
                return FilterDemand::Empty;
            }
            if extent_area > visible_area.saturating_mul(4) {
                return FilterDemand::Windowed;
            }
        }
    }
    FilterDemand::Full
}

/// Semantic cache stamp for a rasterised single-channel alpha mask
/// (`clip-path` and/or `mask`) over `target_rect` on `region`'s texel grid.
///
/// Deliberately excludes content generation, transform, opacity, filter, and
/// box-shadow so repaints and unrelated animations reuse the uploaded mask.
fn alpha_mask_stamp(
    picture: &Picture,
    region: Rectangle,
    target_rect: crate::effect::TexelRect,
    scale: f32,
) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    picture.effects.clip_path.hash_exact(&mut hasher);
    picture.effects.mask.hash_exact(&mut hasher);
    hash_rect(picture.geometry.content_bounds, &mut hasher);
    hash_rect(region, &mut hasher);
    hash_texel_rect(target_rect, &mut hasher);
    hash_f32(scale, &mut hasher);
    hasher.finish()
}

/// Prepares (renders on GPU or rasterises and uploads on software) or reuses
/// `node`'s whole-layer alpha mask over `target_rect` on `region`'s texel grid.
fn prepare_whole_alpha_mask<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &R,
    region: Rectangle,
    target_rect: crate::effect::TexelRect,
    size: Size<u32>,
) -> Option<crate::mask::AlphaMaskJob> {
    let scale = picture.geometry.texture_scale;
    let stamp = alpha_mask_stamp(picture, region, target_rect, scale);
    let handle = node.mask_state.whole.borrow().clone();
    if node.mask_state.whole_stamp.get() == Some(stamp) && renderer.holds_alpha_mask(&handle) {
        return Some(crate::mask::AlphaMaskJob::new(handle, size, stamp));
    }
    let spec = crate::mask::AlphaMaskSpec {
        clip_path: &picture.effects.clip_path,
        mask_list: &picture.effects.mask,
        content_bounds: picture.geometry.content_bounds,
        grid_origin: [f64::from(region.x), f64::from(region.y)],
        target_rect,
        size,
        scale,
    };
    if !renderer.prepare_alpha_mask(&handle, &spec) {
        node.mask_state.whole_stamp.set(None);
        return None;
    }
    node.mask_state.whole_stamp.set(Some(stamp));
    Some(crate::mask::AlphaMaskJob::new(handle, size, stamp))
}

/// Prepares (renders on GPU or rasterises and uploads on software) or reuses a
/// per-chunk alpha mask keyed by `key`.
fn prepare_chunk_alpha_mask<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &R,
    key: [i64; 4],
    region: Rectangle,
    target_rect: crate::effect::TexelRect,
    size: Size<u32>,
) -> Option<crate::mask::AlphaMaskJob> {
    let scale = picture.geometry.texture_scale;
    let stamp = alpha_mask_stamp(picture, region, target_rect, scale);
    let existing = node.mask_state.chunks.borrow().get(&key).cloned();
    if let Some((handle, cached_stamp)) = existing.as_ref()
        && *cached_stamp == stamp
        && renderer.holds_alpha_mask(handle)
    {
        return Some(crate::mask::AlphaMaskJob::new(handle.clone(), size, stamp));
    }
    let handle = existing.map_or_else(crate::mask::MaskHandle::new, |(handle, _)| handle);
    let spec = crate::mask::AlphaMaskSpec {
        clip_path: &picture.effects.clip_path,
        mask_list: &picture.effects.mask,
        content_bounds: picture.geometry.content_bounds,
        grid_origin: [f64::from(region.x), f64::from(region.y)],
        target_rect,
        size,
        scale,
    };
    if !renderer.prepare_alpha_mask(&handle, &spec) {
        return None;
    }
    let _ = node
        .mask_state
        .chunks
        .borrow_mut()
        .insert(key, (handle.clone(), stamp));
    Some(crate::mask::AlphaMaskJob::new(handle, size, stamp))
}

/// What [`plan_filtered`] plans and [`run_planned`] makes: the filtered
/// texture, where it lies and its texels, the stamp of what it is made
/// from, and the job making it.
#[derive(Debug, Clone)]
pub(super) struct Planned {
    pub(super) filtered: TextureCache,
    pub(super) bounds: Rectangle,
    pub(super) region: Rectangle,
    pub(super) extent: crate::effect::TexelRect,
    pub(super) size: Size<u32>,
    pub(super) stamp: u64,
    pub(super) job: crate::effect::FilterJob,
}

impl Planned {
    /// Whether the filtered texture holds what it is planned to.
    pub(super) fn is_current<R: SnapshotRenderer>(&self, node: &Node, renderer: &R) -> bool {
        node.filter_state.stamp.get() == Some(self.stamp) && renderer.holds(&self.filtered)
    }

    pub(super) fn done(self) -> Filtered {
        Filtered::Done {
            filtered: self.filtered,
            bounds: self.bounds,
        }
    }
}

/// Plans a single-texture filter pass without running it: `Err` with what to
/// report when there is nothing to run.
pub(super) fn plan_filtered<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &R,
    source: &TextureCache,
    region: Rectangle,
    shown: Rectangle,
) -> Result<Planned, Filtered> {
    let (job, extent, size, mask) = filter_job(picture, renderer, region, shown)?;
    let scale = picture.geometry.texture_scale;
    let (w, h) = (size.width, size.height);
    let stamp = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        // What the source's content depends on, not where it is composited: a transform-only change does not run the filter again.
        node.filtered_version().hash(&mut hasher);
        source.id().hash(&mut hasher);
        hash_filter_list(&picture.effects.filter, &mut hasher);
        if picture.effects.has_text_shadow() && !surface_runs_text_shadow(picture) {
            picture.effects.text_shadow.hash_exact(&mut hasher);
        }
        if picture.effects.has_clip_or_mask() {
            1_u8.hash(&mut hasher);
            alpha_mask_stamp(picture, region, extent, scale).hash(&mut hasher);
        } else {
            0_u8.hash(&mut hasher);
        }
        hash_rect(region, &mut hasher);
        hash_rect(shown, &mut hasher);
        match &mask {
            Some(mask) => {
                1_u8.hash(&mut hasher);
                mask.hash_canonical(&mut hasher);
            }
            None => 0_u8.hash(&mut hasher),
        }
        hash_f32(scale, &mut hasher);
        hasher.finish()
    };
    Ok(Planned {
        filtered: node.filter_state.filtered.borrow().clone(),
        bounds: Rectangle {
            x: region.x + extent.x0 as f32 / scale,
            y: region.y + extent.y0 as f32 / scale,
            width: w as f32 / scale,
            height: h as f32 / scale,
        },
        region,
        extent,
        size,
        stamp,
        job,
    })
}

/// Runs `planned` unless the filtered texture holds it already.
pub(super) fn run_planned<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    source: &TextureCache,
    mut planned: Planned,
    prepare: &mut dyn FnMut(&mut R) -> bool,
) -> Filtered {
    if !planned.is_current(node, renderer) {
        if picture.effects.has_clip_or_mask() {
            let Some(alpha_mask) = prepare_whole_alpha_mask(
                node,
                picture,
                renderer,
                planned.region,
                planned.extent,
                planned.size,
            ) else {
                node.filter_state.stamp.set(None);
                return Filtered::Failed;
            };
            planned.job = planned.job.with_alpha_mask(alpha_mask);
        }
        // The source, recorded now if it is not current (a group surface
        // is recorded only when the filter reads it).
        if !prepare(renderer) {
            node.filter_state.stamp.set(None);
            return Filtered::Unprepared;
        }
        crate::diagnostics::add(|local| &local.filter_runs, 1);
        if !renderer.filter_texture(source, &planned.filtered, &planned.job) {
            node.filter_state.stamp.set(None);
            return Filtered::Failed;
        }
        node.filter_state.stamp.set(Some(planned.stamp));
    }
    planned.done()
}

/// The job filtering a picture over `region` (its layout space), of which
/// it shows `shown`, through the layer's filter — its corners cut first —
/// with the texels of `region`'s grid its output covers, their size and
/// the corner mask: what `filter_picture` runs, and what a 3D plane's
/// group with its backdrop is filtered by (`compose_plane`). `Err` with
/// what to report when there is nothing to run.
pub(super) fn filter_job<R: SnapshotRenderer>(
    picture: &Picture,
    renderer: &R,
    region: Rectangle,
    shown: Rectangle,
) -> Result<
    (
        crate::effect::FilterJob,
        crate::effect::TexelRect,
        Size<u32>,
        Option<crate::effect::CornerMask>,
    ),
    Filtered,
> {
    use crate::effect::TexelRect;

    let scale = picture.geometry.texture_scale;
    let width = (region.width * scale).round().max(1.0) as i64;
    let height = (region.height * scale).round().max(1.0) as i64;
    let plan = effective_filter_plan(picture);
    let extent = plan
        .extent(&[TexelRect::new(0, 0, width, height)])
        .into_iter()
        .reduce(|a, b| {
            TexelRect::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        });
    let Some(extent) = extent else {
        return Err(Filtered::Nothing);
    };
    let (Some(w), Some(h)) = (
        extent
            .x1
            .checked_sub(extent.x0)
            .and_then(|s| u32::try_from(s).ok()),
        extent
            .y1
            .checked_sub(extent.y0)
            .and_then(|s| u32::try_from(s).ok()),
    ) else {
        // The picture fits, its filter's extent overflows a single texture's
        // dimensions: route to the windowed chunked filter path.
        return Err(Filtered::PastOneTexture);
    };
    let size = Size::new(w, h);
    if !renderer.fits(size) {
        // The picture fits, its filter's extent does not: in chunks.
        return Err(Filtered::PastOneTexture);
    }
    let corners = picture.composite.corners;
    let radii = corners.radii();
    let mask = (!corners_in_surface(picture) && crate::cached::has_corners(corners)).then(|| {
        crate::effect::CornerMask::elliptical(
            [
                (shown.x - region.x) * scale,
                (shown.y - region.y) * scale,
                (shown.x + shown.width - region.x) * scale,
                (shown.y + shown.height - region.y) * scale,
            ],
            radii.map(|pair| pair.map(|r| r * scale)),
        )
    });
    let job = crate::effect::FilterJob::new(plan, (extent.x0, extent.y0), size, scale, mask);
    Ok((job, extent, size, mask))
}

/// Whether the filter's output consists of multiple disconnected regions whose
/// combined bounding box is large and mostly transparent (such as a distant
/// drop shadow), so filtering each region in chunks avoids allocating an
/// oversized transparent texture.
pub(super) fn is_sparse_disconnected(picture: &Picture, region: Rectangle) -> bool {
    use crate::effect::TexelRect;

    let scale = picture.geometry.texture_scale;
    let width = (region.width * scale).round().max(1.0) as i64;
    let height = (region.height * scale).round().max(1.0) as i64;
    let plan = effective_filter_plan(picture);
    let regions = plan.extent(&[TexelRect::new(0, 0, width, height)]);
    regions.len() > 1
        && bounding_texels(regions.iter().copied()).is_some_and(|bbox| {
            let area = |r: TexelRect| {
                let w = if r.x1 > r.x0 {
                    u128::from(r.x1.abs_diff(r.x0))
                } else {
                    0
                };
                let h = if r.y1 > r.y0 {
                    u128::from(r.y1.abs_diff(r.y0))
                } else {
                    0
                };
                w.saturating_mul(h)
            };
            let bbox_area = area(bbox);
            let occupied: u128 = regions.iter().copied().map(area).sum();
            bbox_area > 65_536 && bbox_area > occupied.saturating_mul(4)
        })
}

/// Draws `node` through its CSS filter: its picture — the group surface of
/// it and its members, or its own texture alone — cut by its corners,
/// filtered into a texture of its own (`TextureRenderer::filter_texture`)
/// over the filter's extent, and that composited as the layer would be,
/// its corners already cut. The filter re-runs only when what it reads or
/// the filter changes. `false` when it cannot draw so (the caller then
/// draws the layer unfiltered, which is logged).
#[allow(clippy::too_many_lines)] // one filtered composite, read top to bottom
pub(super) fn draw_filtered<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
    members: &[Rc<Node>],
) -> bool {
    let scale = picture.geometry.texture_scale;
    let own = node.own.borrow().clone();
    let alone = members.is_empty() && !picture.effects.has_box_shadow();
    let (source, region) = if alone {
        if node.lifecycle_state.strategy.get() == Strategy::Tiled {
            return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
        }
        if planning() {
            return true;
        }
        if node.lifecycle_state.strategy.get() == Strategy::Live
            && !record_list(node, picture, renderer)
        {
            return false;
        }
        (own.clone(), picture.geometry.cache_bounds)
    } else {
        if node.lifecycle_state.strategy.get() == Strategy::Tiled {
            return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
        }
        if planning() {
            if build_surface(node, picture, renderer, drawn, true).is_none() {
                return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
            }
            return true;
        }
        // The surface is recorded only when the filter runs again (in
        // `filter_picture`, below): while its filtered texture is current
        // nothing reads the surface, which is then freed, and recording it
        // again would be work for nothing (it was, every other frame at
        // rest). Its key and the filter's are the same version and region.
        let Some(region) = surface_region(node, picture, renderer) else {
            return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
        };
        (node.surface(), region)
    };
    let mut prepare =
        |r: &mut R| alone || build_surface(node, picture, r, drawn, true) == Some(region);
    // What the layer shows of the picture, as the unfiltered composite
    // would cut it: its content, and its members' overflow unless rounded
    // corners or a morph's crop clip it to the layer's own box.
    let shown = if alone {
        picture.content
    } else if picture.crop.is_none()
        && (picture.effects.has_outer_box_shadow()
            || (!picture.effects.has_corners() && !contains(picture.geometry.cache_bounds, region)))
    {
        picture.content.union(&region)
    } else {
        picture.content
    };
    let demand = output_demand(drawn, viewport, region, scale);
    if demand == OutputDemand::Empty {
        return true;
    }
    if is_sparse_disconnected(picture, region) {
        return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
    }
    let planned = match plan_filtered(node, picture, renderer, &source, region, shown) {
        Ok(planned) => planned,
        Err(Filtered::Nothing) => return true,
        Err(Filtered::PastOneTexture | Filtered::Unprepared) => {
            return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
        }
        Err(Filtered::Failed | Filtered::Done { .. }) => return false,
    };
    let (filtered, bounds, size, stamp) = (
        planned.filtered.clone(),
        planned.bounds,
        planned.size,
        planned.stamp,
    );
    // Glass over it reads what it shows: the filtered picture. Noted before
    // it is made: whether glass read it lately decides whether it is kept.
    let glass = renderer.note_flattened(&own, Some(&filtered));
    match filter_demand_decision(node, renderer, &planned, demand, glass) {
        FilterDemand::Empty => return true,
        FilterDemand::Windowed => {
            return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
        }
        FilterDemand::Full => {}
    }
    let composite = drawn.clone().corners(iced_core::border::Radius::default());
    // The filtered picture at full resolution is needed to draw it
    // unminified, to reduce it to a level not kept, and while glass reads
    // it. Drawn minified from a level kept for this very stamp, with no
    // glass reading it, it is not: the filter does not run again because
    // the full-resolution texture was let go, which the store does
    // once a frame passes without a use of it.
    let reduced_kept = (!renderer.reader_derived(&filtered))
        .then(|| mip_level(renderer, &composite, bounds, scale, size))
        .flatten()
        .and_then(|(level, _, _)| kept_mip(&node.filter_state.mip, renderer, level, stamp));
    if reduced_kept.is_none() || glass {
        match run_planned(node, picture, renderer, &source, planned, &mut prepare) {
            Filtered::Done { .. } => {}
            Filtered::Unprepared | Filtered::PastOneTexture => {
                return draw_filtered_windowed(node, picture, renderer, drawn, viewport, members);
            }
            Filtered::Nothing | Filtered::Failed => return false,
        }
    }
    if !members.is_empty() {
        touch_active_subtree(node, renderer);
    }
    // Kept while glass reads it: freed once glass stops (its reads lapse,
    // `FLATTENED_FRAMES`) and a frame passes without a use.
    if glass {
        renderer.set_evictable(&filtered, false);
    }
    // Minified: reduced from the filtered picture, never read at full
    // resolution, which aliases.
    if let Some((texture, level_scale, reduced)) = filtered_mip(
        &node.filter_state.mip,
        renderer,
        &composite,
        &filtered,
        bounds,
        scale,
        size,
        stamp,
    ) {
        // Glass reads the picture itself, which is not composited: it is
        // placed where compositing would place it (else a pane over a
        // minified filtered layer showed none of it).
        if glass {
            renderer.note_placed(&filtered, bounds, composite.transform);
        }
        // Exactly where its texels lie: a reduced odd size reaches half a
        // texel further, transparent (the halving pads with nothing).
        let covered = Rectangle {
            width: reduced.width as f32 / level_scale,
            height: reduced.height as f32 / level_scale,
            ..bounds
        };
        renderer.draw_cached_in_viewport(
            &texture,
            covered,
            shown,
            viewport,
            composite.owned(Some((everything(covered), covered, level_scale))),
        );
    } else {
        renderer.draw_cached_in_viewport(&filtered, bounds, shown, viewport, composite);
    }
    true
}

/// The longest side of a windowed filter's chunk, in texels: halved until
/// the chunk, with the filter's reach around it, fits one texture.
pub(super) const CHUNK_TEXELS: i64 = 2048;
/// Texels a chunk's filtered texture holds past the part it draws, for the
/// compositor's reads across its edge (a tile's gutter).
pub(super) const CHUNK_GUTTER: i64 = 2;
/// The backend capability required to partition an arbitrarily large exact
/// filter output: one owned texel and its reconstruction gutter on both
/// sides. Built-in backends exceed this by orders of magnitude; a smaller
/// diagnostic/custom limit is unsupported rather than an oversized-picture
/// case.
pub(super) const MIN_FILTER_TEXTURE_SIDE: u32 = (CHUNK_GUTTER * 2 + 1) as u32;

/// The smallest rectangle holding `rects`.
pub(super) fn bounding_texels(
    rects: impl IntoIterator<Item = crate::effect::TexelRect>,
) -> Option<crate::effect::TexelRect> {
    use crate::effect::TexelRect;
    rects.into_iter().reduce(|a, b| {
        TexelRect::new(
            a.x0.min(b.x0),
            a.y0.min(b.y0),
            a.x1.max(b.x1),
            a.y1.max(b.y1),
        )
    })
}

/// `a ∩ b`, `None` when empty.
pub(super) fn meet(
    a: crate::effect::TexelRect,
    b: crate::effect::TexelRect,
) -> Option<crate::effect::TexelRect> {
    let r = crate::effect::TexelRect::new(
        a.x0.max(b.x0),
        a.y0.max(b.y0),
        a.x1.min(b.x1),
        a.y1.min(b.y1),
    );
    (r.x0 < r.x1 && r.y0 < r.y1).then_some(r)
}

#[derive(Debug, Clone)]
pub(super) struct BoundedGroupFilterPart {
    pub(super) region_index: usize,
    pub(super) region_bounds: Rectangle,
    pub(super) owned: crate::effect::TexelRect,
    pub(super) output: crate::effect::TexelRect,
    pub(super) source_bounds: Rectangle,
    pub(super) streamed: bool,
    pub(super) job: crate::effect::FilterJob,
}

#[derive(Debug, Clone)]
pub(super) struct BoundedGroupFilter {
    pub(super) source_bounds: Rectangle,
    pub(super) output_bounds: Rectangle,
    pub(super) output_content: Rectangle,
    pub(super) parts: Vec<BoundedGroupFilterPart>,
}

/// Expands `owned` by [`CHUNK_GUTTER`] on every side and clamps to `region`.
fn with_gutter(
    owned: crate::effect::TexelRect,
    region: crate::effect::TexelRect,
) -> crate::effect::TexelRect {
    use crate::effect::TexelRect;
    meet(
        TexelRect::new(
            owned.x0.saturating_sub(CHUNK_GUTTER),
            owned.y0.saturating_sub(CHUNK_GUTTER),
            owned.x1.saturating_add(CHUNK_GUTTER),
            owned.y1.saturating_add(CHUNK_GUTTER),
        ),
        region,
    )
    .unwrap_or(owned)
}

/// Safety ceiling on planned windowed filter chunks so an astronomical
/// unbounded filter extent (e.g. non-finite projective back-projection with an
/// extreme blur radius) never hangs or exhausts memory.
const MAX_FILTER_CHUNKS: u128 = 65_536;

/// One grid cell `[cx * side, (cx + 1) * side] × [cy * side, (cy + 1) * side]`,
/// saturating at `i64` bounds so extreme coordinates never overflow.
fn chunk_cell(cx: i64, cy: i64, side: i64) -> crate::effect::TexelRect {
    let x0 = cx.saturating_mul(side);
    let y0 = cy.saturating_mul(side);
    crate::effect::TexelRect::new(x0, y0, x0.saturating_add(side), y0.saturating_add(side))
}

/// Number of grid cells spanning `[v0, v1)` at stride `side`, computed in
/// `u128` without overflow.
fn chunk_axis_count(v0: i64, v1: i64, side: i64) -> u128 {
    if v1 <= v0 {
        return 0;
    }
    let c_lo = v0.div_euclid(side);
    let c_hi = (v1 - 1).div_euclid(side);
    u128::from(c_hi.abs_diff(c_lo)) + 1
}

/// Exact guttered 1D span of grid cell `c` intersected with `[b0, b1]` and
/// expanded by [`CHUNK_GUTTER`] within `[r0, r1]`.
fn guttered_span_1d(r0: i64, r1: i64, b0: i64, b1: i64, c: i64, side: i64) -> i128 {
    let cell_lo = i128::from(c) * i128::from(side);
    let cell_hi = cell_lo + i128::from(side);
    let part_lo = cell_lo.max(i128::from(b0));
    let part_hi = cell_hi.min(i128::from(b1));
    if part_hi <= part_lo {
        return 0;
    }
    let g = i128::from(CHUNK_GUTTER);
    let out_lo = (part_lo - g).max(i128::from(r0));
    let out_hi = (part_hi + g).min(i128::from(r1));
    (out_hi - out_lo).max(0)
}

/// Exact worst-case guttered 1D span across all cells `c` overlapping
/// `[v0, v1)` (where `r0 <= b0 <= v0 < v1 <= b1 <= r1`), evaluated in O(1).
fn max_guttered_span_1d(r0: i64, r1: i64, b0: i64, b1: i64, v0: i64, v1: i64, side: i64) -> i128 {
    if v1 <= v0 {
        return 0;
    }
    let c_lo = v0.div_euclid(side);
    let c_hi = (v1 - 1).div_euclid(side);
    let mut best = guttered_span_1d(r0, r1, b0, b1, c_lo, side);
    if c_hi > c_lo {
        best = best.max(guttered_span_1d(r0, r1, b0, b1, c_hi, side));
    }
    if c_hi >= c_lo + 2 {
        let i_lo = c_lo + 1;
        let i_hi = c_hi - 1;
        best = best.max(guttered_span_1d(r0, r1, b0, b1, i_lo, side));
        best = best.max(guttered_span_1d(r0, r1, b0, b1, i_hi, side));
        // For interior cells, `guttered_span_1d` is concave in `c`, peaking
        // where left and right distances to `[r0, r1]` balance.
        let peak =
            (i128::from(r0) + i128::from(r1) - i128::from(side)).div_euclid(2 * i128::from(side));
        let peak_clamped = peak.clamp(i128::from(i_lo), i128::from(i_hi)) as i64;
        best = best.max(guttered_span_1d(r0, r1, b0, b1, peak_clamped, side));
        if peak_clamped < i_hi {
            best = best.max(guttered_span_1d(r0, r1, b0, b1, peak_clamped + 1, side));
        }
    }
    best
}

/// Whether the worst-case guttered chunk across all cells overlapping `visible`
/// (intersected with `bound`, guttered within `region`) fits `fits`, in O(1).
fn worst_chunk_fits(
    region: crate::effect::TexelRect,
    bound: crate::effect::TexelRect,
    visible: crate::effect::TexelRect,
    side: i64,
    fits: &impl Fn(crate::effect::TexelRect) -> bool,
) -> bool {
    let max_w = max_guttered_span_1d(
        region.x0, region.x1, bound.x0, bound.x1, visible.x0, visible.x1, side,
    );
    let max_h = max_guttered_span_1d(
        region.y0, region.y1, bound.y0, bound.y1, visible.y0, visible.y1, side,
    );
    if max_w == 0 || max_h == 0 {
        return true;
    }
    let (Ok(w), Ok(h)) = (i64::try_from(max_w), i64::try_from(max_h)) else {
        return false;
    };
    fits(crate::effect::TexelRect::new(0, 0, w, h))
}

/// Partitions `visible` (a subset of one disconnected output `region`) into
/// non-overlapping owned windows whose guttered storage fits the backend.
pub(super) fn bounded_group_windows(
    region: crate::effect::TexelRect,
    visible: crate::effect::TexelRect,
    fits: impl Fn(crate::effect::TexelRect) -> bool,
) -> Result<Vec<crate::effect::TexelRect>, Filtered> {
    if fits(with_gutter(visible, region)) {
        return Ok(vec![visible]);
    }
    let mut side = CHUNK_TEXELS;
    loop {
        if worst_chunk_fits(region, visible, visible, side, &fits) {
            let count = chunk_axis_count(visible.x0, visible.x1, side)
                .saturating_mul(chunk_axis_count(visible.y0, visible.y1, side));
            if count > MAX_FILTER_CHUNKS {
                return Err(Filtered::Nothing);
            }
            let cells = (visible.y0.div_euclid(side)..=(visible.y1 - 1).div_euclid(side))
                .flat_map(|cy| {
                    (visible.x0.div_euclid(side)..=(visible.x1 - 1).div_euclid(side))
                        .filter_map(move |cx| meet(chunk_cell(cx, cy, side), visible))
                })
                .collect();
            return Ok(cells);
        }
        if side == 1 {
            return Err(Filtered::PastOneTexture);
        }
        side = (side / 2).max(1);
    }
}

/// Plans one logical post-C filter as bounded storage windows. Planning is
/// performed in the source's global texel lattice: disconnected regions from
/// `Plan::extent` stay separate and are intersected with `demand` before
/// tiling, output gutters may overlap within a region, `owned` partitions the
/// visible non-empty support without overlap, and tiles whose mathematical
/// reach misses finite C support are skipped.
#[cfg(test)]
pub(super) fn bounded_group_filter<R: SnapshotRenderer>(
    picture: &Picture,
    renderer: &R,
    source_bounds: Rectangle,
    output_content: Rectangle,
    demand: OutputDemand,
) -> Result<BoundedGroupFilter, Filtered> {
    bounded_group_filter_for(
        None,
        picture,
        renderer,
        source_bounds,
        output_content,
        demand,
    )
}

#[allow(clippy::too_many_lines)]
pub(super) fn bounded_group_filter_for<R: SnapshotRenderer>(
    node: Option<&Node>,
    picture: &Picture,
    renderer: &R,
    source_bounds: Rectangle,
    output_content: Rectangle,
    demand: OutputDemand,
) -> Result<BoundedGroupFilter, Filtered> {
    use crate::effect::TexelRect;

    let demand_rect = match demand {
        OutputDemand::Empty => return Err(Filtered::Nothing),
        OutputDemand::Unbounded => None,
        OutputDemand::Rect(rect) => Some(rect),
    };
    let scale = picture.geometry.texture_scale;
    let texels = |value: f32| (f64::from(value) * f64::from(scale)).round() as i64;
    let source_texels = TexelRect::new(
        0,
        0,
        texels(source_bounds.width).max(1),
        texels(source_bounds.height).max(1),
    );
    let plan = effective_filter_plan(picture);
    let mut regions: Vec<(TexelRect, TexelRect)> = plan
        .extent(&[source_texels])
        .into_iter()
        .filter_map(|region| {
            let visible = match demand_rect {
                Some(demand) => meet(region, demand)?,
                None => region,
            };
            Some((region, visible))
        })
        .collect();
    if regions.is_empty() {
        return Err(Filtered::Nothing);
    }
    regions.sort_by_key(|&(_, visible)| (visible.y0, visible.x0, visible.y1, visible.x1));
    debug_assert!(
        regions
            .iter()
            .enumerate()
            .all(|(i, &(_, a))| regions[i + 1..].iter().all(|&(_, b)| meet(a, b).is_none())),
        "Plan::extent returns strictly disjoint regions"
    );
    let local = |rect: TexelRect| Rectangle {
        x: (f64::from(source_bounds.x) + rect.x0 as f64 / f64::from(scale)) as f32,
        y: (f64::from(source_bounds.y) + rect.y0 as f64 / f64::from(scale)) as f32,
        width: ((rect.x1 as f64 - rect.x0 as f64) / f64::from(scale)) as f32,
        height: ((rect.y1 as f64 - rect.y0 as f64) / f64::from(scale)) as f32,
    };
    let fits = |rect: TexelRect| {
        rect.x1
            .checked_sub(rect.x0)
            .and_then(|width| u32::try_from(width).ok())
            .zip(
                rect.y1
                    .checked_sub(rect.y0)
                    .and_then(|height| u32::try_from(height).ok()),
            )
            .is_some_and(|(width, height)| renderer.fits(Size::new(width, height)))
    };
    let input_for = |output: TexelRect| -> Option<TexelRect> {
        bounding_texels(
            plan.input_for(&[output])
                .into_iter()
                .filter_map(|input| meet(input, source_texels)),
        )
    };

    let corners = picture.composite.corners;
    let radii = corners.radii();
    let mut parts = Vec::new();
    let mut next_region_index = 0usize;
    for (region, visible) in regions {
        if input_for(with_gutter(visible, region)).is_none() {
            continue;
        }
        let owned_windows = bounded_group_windows(region, visible, fits)?;
        let start = parts.len();
        for owned in owned_windows {
            let output = with_gutter(owned, region);
            let Some(input) = input_for(output) else {
                continue;
            };
            let part_source = local(input);
            let streamed = !fits(input);
            let mask =
                (!corners_in_surface(picture) && crate::cached::has_corners(corners)).then(|| {
                    crate::effect::CornerMask::elliptical(
                        [
                            (output_content.x - part_source.x) * scale,
                            (output_content.y - part_source.y) * scale,
                            (output_content.x + output_content.width - part_source.x) * scale,
                            (output_content.y + output_content.height - part_source.y) * scale,
                        ],
                        radii.map(|pair| pair.map(|radius| radius * scale)),
                    )
                });
            let job = crate::effect::FilterJob::new(
                std::sync::Arc::clone(&plan),
                (output.x0 - input.x0, output.y0 - input.y0),
                Size::new(
                    u32::try_from(output.x1 - output.x0).expect("fitting post-C output width"),
                    u32::try_from(output.y1 - output.y0).expect("fitting post-C output height"),
                ),
                scale,
                mask,
            )
            .with_anchor((input.x0, input.y0));
            parts.push(BoundedGroupFilterPart {
                region_index: next_region_index,
                region_bounds: Rectangle::new(source_bounds.position(), Size::ZERO),
                owned,
                output,
                source_bounds: part_source,
                streamed,
                job,
            });
        }
        if parts.len() > start {
            let region_bounds = local(
                bounding_texels(parts[start..].iter().map(|part| part.output))
                    .expect("non-empty region parts"),
            );
            for part in &mut parts[start..] {
                part.region_bounds = region_bounds;
            }
            next_region_index += 1;
        }
    }
    let Some(whole_output) = bounding_texels(parts.iter().map(|part| part.output)) else {
        return Err(Filtered::Nothing);
    };
    let mut active_mask_keys = Vec::new();
    if picture.effects.has_clip_or_mask() {
        let single_part = parts.len() == 1;
        for part in &mut parts {
            let part_size = part.job.size();
            let part_out = part.output;
            let mask_job = if let Some(node) = node {
                if single_part {
                    prepare_whole_alpha_mask(
                        node,
                        picture,
                        renderer,
                        source_bounds,
                        part_out,
                        part_size,
                    )
                } else {
                    let key = [part_out.x0, part_out.y0, part_out.x1, part_out.y1];
                    active_mask_keys.push(key);
                    prepare_chunk_alpha_mask(
                        node,
                        picture,
                        renderer,
                        key,
                        source_bounds,
                        part_out,
                        part_size,
                    )
                }
            } else {
                let stamp = alpha_mask_stamp(picture, source_bounds, part_out, scale);
                let handle = crate::mask::MaskHandle::new();
                let spec = crate::mask::AlphaMaskSpec {
                    clip_path: &picture.effects.clip_path,
                    mask_list: &picture.effects.mask,
                    content_bounds: picture.geometry.content_bounds,
                    grid_origin: [f64::from(source_bounds.x), f64::from(source_bounds.y)],
                    target_rect: part_out,
                    size: part_size,
                    scale,
                };
                renderer
                    .prepare_alpha_mask(&handle, &spec)
                    .then(|| crate::mask::AlphaMaskJob::new(handle, part_size, stamp))
            };
            let Some(mask_job) = mask_job else {
                return Err(Filtered::Failed);
            };
            part.job = part.job.clone().with_alpha_mask(mask_job);
        }
    }
    if let Some(node) = node {
        node.mask_state
            .chunks
            .borrow_mut()
            .retain(|key, _| active_mask_keys.contains(key));
    }
    let output_bounds = local(whole_output);
    crate::diagnostics::add(
        |local| &local.planned_group_filter_parts,
        parts.len() as u64,
    );
    crate::diagnostics::add(
        |local| &local.streamed_group_filter_parts,
        parts.iter().filter(|part| part.streamed).count() as u64,
    );
    Ok(BoundedGroupFilter {
        source_bounds,
        output_bounds,
        output_content,
        parts,
    })
}

pub(super) struct Loaded {
    pub(super) window: crate::effect::TexelRect,
    pub(super) width: usize,
    pub(super) bytes: std::sync::Arc<[u8]>,
}
pub(super) struct LoadedSet {
    pub(super) windows: std::collections::VecDeque<Loaded>,
    pub(super) bytes: usize,
}
impl LoadedSet {
    pub(super) fn contains(&self, window: crate::effect::TexelRect) -> bool {
        self.windows.iter().any(|loaded| loaded.window == window)
    }

    pub(super) fn push(&mut self, loaded: Loaded) {
        const BUDGET: usize = 4 << 20;
        let bytes = loaded.bytes.len();
        while !self.windows.is_empty() && self.bytes.saturating_add(bytes) > BUDGET {
            if let Some(evicted) = self.windows.pop_front() {
                self.bytes = self.bytes.saturating_sub(evicted.bytes.len());
            }
        }
        self.bytes = self.bytes.saturating_add(bytes);
        self.windows.push_back(loaded);
    }

    pub(super) fn sample(
        &mut self,
        window: crate::effect::TexelRect,
        input: crate::effect::TexelRect,
        x: i64,
        y: i64,
    ) -> Option<[u8; 4]> {
        let index = self
            .windows
            .iter()
            .position(|loaded| loaded.window == window)?;
        let loaded = self.windows.remove(index)?;
        let at = usize::try_from(y - (loaded.window.y0 - input.y0))
            .ok()
            .and_then(|row| row.checked_mul(loaded.width))
            .and_then(|at| {
                usize::try_from(x - (loaded.window.x0 - input.x0))
                    .ok()
                    .and_then(|column| at.checked_add(column))
            })
            .and_then(|at| at.checked_mul(4));
        let texel = at
            .and_then(|at| loaded.bytes.get(at..at.saturating_add(4)))
            .and_then(|bytes| bytes.try_into().ok());
        // Least-recently-used eviction changes transfer cost
        // only. Every requested texel is still sampled from
        // its exact immutable window.
        self.windows.push_back(loaded);
        texel
    }
}

/// `draw_filtered` for a picture past one texture — a layer in tiles, or a
/// group past one surface. What of its filtered picture is in view is
/// filtered in chunks on the picture's texel grid, each from a window of
/// the picture holding everything the filter reads for it (the plan's
/// `input_for`: its reach, an apron around the chunk), recorded over that
/// window alone — its own tiles or texture, its backdrop, its members —
/// as one surface would hold it there. A texel's filtered value depends only
/// on the picture within its reach, which the window holds whole, so each
/// chunk shows exactly what one filtered texture of the whole picture
/// would; the chunks are composited as tiles are, each over the part it
/// owns, reading its gutter across the seams. A chunk re-filters only when
/// what it reads or the filter changes; one whose own tiles are not all
/// recorded yet is drawn and filtered again next frame.
pub(super) fn draw_filtered_windowed<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
    members: &[Rc<Node>],
) -> bool {
    let chunks = match filtered_chunks(node, picture, renderer, drawn, viewport, members) {
        Ok(chunks) => chunks,
        Err(done) => return done,
    };
    let mut composite = drawn.clone().corners(iced_core::border::Radius::default());
    composite.snapshot = chunks.reader_sampling(renderer);
    if composite.snapshot.is_some() {
        composite.sample_family = crate::sampling::fresh_family();
    }
    for chunk in chunks.parts {
        renderer.draw_cached_in_viewport(
            &chunk.texture,
            chunk.bounds,
            chunks.shown,
            viewport,
            composite
                .clone()
                .owned(Some((chunk.edges, chunks.whole, chunks.scale))),
        );
    }
    true
}

/// A filtered picture past one texture, as [`filtered_chunks`] filters what
/// of it is in view: the chunks, what the layer shows of the picture
/// (`shown`), the filtered picture's whole extent and its texels per unit.
pub(super) struct Chunks {
    pub(super) parts: Vec<Chunk>,
    pub(super) shown: Rectangle,
    pub(super) whole: Rectangle,
    /// `whole` in the filtered picture's texel grid.
    pub(super) whole_texels: crate::effect::TexelRect,
    pub(super) scale: f32,
}

impl Chunks {
    /// One immutable native owner for the logical filtered output, when a
    /// chunk read glass: flat composites and context planes then use the
    /// same producer grid. Offsets and the grid are taken in texels, as the
    /// chunks were cut. `None` (each chunk then reads alone, as chunks
    /// without a reader do) when no chunk is reader-derived, when a chunk
    /// has no stored view, or when the windows do not lie in the grid.
    pub(super) fn reader_sampling<R: SnapshotRenderer>(
        &self,
        renderer: &R,
    ) -> Option<crate::ReaderSampling> {
        if !self
            .parts
            .iter()
            .any(|part| renderer.reader_derived(&part.texture))
        {
            return None;
        }
        let whole = self.whole_texels;
        let parts = self
            .parts
            .iter()
            .map(|part| {
                Some((
                    renderer.reader_sampling(&part.texture)?,
                    (
                        i32::try_from(part.texels.x0 - whole.x0).ok()?,
                        i32::try_from(part.texels.y0 - whole.y0).ok()?,
                    ),
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        crate::snapshot::Sampling::combine(
            Size::new(
                u32::try_from(whole.x1 - whole.x0).ok()?,
                u32::try_from(whole.y1 - whole.y0).ok()?,
            ),
            parts,
        )
    }
}

/// One filtered chunk: its texture, where it lies (layout space, its
/// gutter included), and the edges of the part it owns (open where it
/// meets the filtered picture's own edge).
pub(super) struct Chunk {
    pub(super) texture: TextureCache,
    pub(super) bounds: Rectangle,
    /// `bounds` in the filtered picture's texel grid.
    pub(super) texels: crate::effect::TexelRect,
    pub(super) edges: [f32; 4],
}

/// The chunks of `draw_filtered_windowed`, for a picture composited under
/// `drawn` (a layer drawn flat, or a plane of a 3D context): `Err` with what
/// the caller returns when there is nothing to composite (`true`: done, a
/// planning pass or nothing in view; `false`: draw it unfiltered, logged).
#[allow(clippy::too_many_lines)] // one windowed filter, read top to bottom
pub(super) fn filtered_chunks<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    drawn: &Composite,
    viewport: Rectangle,
    members: &[Rc<Node>],
) -> Result<Chunks, bool> {
    use crate::effect::TexelRect;

    let scale = picture.geometry.texture_scale;
    let grouped = !members.is_empty() || picture.effects.has_box_shadow();
    let region = if grouped {
        overflowing(node, picture)
    } else {
        picture.geometry.cache_bounds
    };
    let texels = |v: f32| (f64::from(v) * f64::from(scale)).round() as i64;
    let picture_texels = TexelRect::new(
        0,
        0,
        texels(region.width).max(1),
        texels(region.height).max(1),
    );
    let plan = effective_filter_plan(picture);
    let demand_rect = match output_demand(drawn, viewport, region, scale) {
        OutputDemand::Empty => return Err(true),
        OutputDemand::Unbounded => None,
        OutputDemand::Rect(rect) => Some(rect),
    };
    let mut visible_regions: Vec<(TexelRect, TexelRect)> = plan
        .extent(&[picture_texels])
        .into_iter()
        .filter_map(|ext_region| {
            let vis = match demand_rect {
                Some(demand) => meet(ext_region, demand)?,
                None => ext_region,
            };
            Some((ext_region, vis))
        })
        .collect();
    if visible_regions.is_empty() {
        return Err(true);
    }
    visible_regions.sort_by_key(|&(_, vis)| (vis.y0, vis.x0, vis.y1, vis.x1));
    let local = |r: TexelRect| Rectangle {
        x: (f64::from(region.x) + r.x0 as f64 / f64::from(scale)) as f32,
        y: (f64::from(region.y) + r.y0 as f64 / f64::from(scale)) as f32,
        width: ((r.x1 as f64 - r.x0 as f64) / f64::from(scale)) as f32,
        height: ((r.y1 as f64 - r.y0 as f64) / f64::from(scale)) as f32,
    };
    let fits = |rect: TexelRect| {
        rect.x1
            .checked_sub(rect.x0)
            .and_then(|width| u32::try_from(width).ok())
            .zip(
                rect.y1
                    .checked_sub(rect.y0)
                    .and_then(|height| u32::try_from(height).ok()),
            )
            .is_some_and(|(width, height)| renderer.fits(Size::new(width, height)))
    };
    let input_for = |output: TexelRect| -> Option<TexelRect> {
        bounding_texels(
            plan.input_for(&[output])
                .into_iter()
                .filter_map(|input| meet(input, picture_texels)),
        )
    };
    // The chunk side: the largest whose filtered storage (with gutter) fits
    // one texture across all surviving disconnected regions. Evaluated in O(1)
    // per region per halving so wide filter extents never iterate every cell
    // just to check texture fit.
    let mut side = CHUNK_TEXELS;
    loop {
        let valid = visible_regions
            .iter()
            .all(|&(ext_region, vis)| worst_chunk_fits(ext_region, ext_region, vis, side, &fits));
        if valid {
            break;
        }
        assert!(
            side != 1,
            "the texture backend cannot hold the smallest exact filter window; \
                 at least {MIN_FILTER_TEXTURE_SIDE} texels per side are required"
        );
        side = (side / 2).max(1);
    }
    let total_cells = visible_regions.iter().fold(0_u128, |acc, &(_, vis)| {
        acc.saturating_add(
            chunk_axis_count(vis.x0, vis.x1, side)
                .saturating_mul(chunk_axis_count(vis.y0, vis.y1, side)),
        )
    });
    if total_cells > MAX_FILTER_CHUNKS {
        return Err(refuse(
            node,
            "filtered output exceeds the bounded chunk ceiling",
        ));
    }
    // On a grid of whole chunks from the picture's corner, per surviving
    // disconnected region so empty transparent gaps are never tiled and a
    // chunk keeps its texels (and its cache) as the view moves.
    let mut jobs: Vec<(TexelRect, TexelRect, TexelRect, bool)> = Vec::new();
    for &(ext_region, vis) in &visible_regions {
        for cy in vis.y0.div_euclid(side)..=(vis.y1 - 1).div_euclid(side) {
            for cx in vis.x0.div_euclid(side)..=(vis.x1 - 1).div_euclid(side) {
                let Some(part) = meet(chunk_cell(cx, cy, side), ext_region) else {
                    continue;
                };
                let out = with_gutter(part, ext_region);
                let Some(input) = input_for(out) else {
                    continue;
                };
                jobs.push((part, out, input, !fits(input)));
            }
        }
    }
    if jobs.is_empty() {
        return Err(true);
    }
    let fits_whole_grid = |r: TexelRect| {
        const LIMIT: i64 = 1 << 23;
        r.x0 >= -LIMIT
            && r.y0 >= -LIMIT
            && r.x1 <= LIMIT
            && r.y1 <= LIMIT
            && r.x1.checked_sub(r.x0).is_some_and(|w| w <= LIMIT)
            && r.y1.checked_sub(r.y0).is_some_and(|h| h <= LIMIT)
    };
    let whole_ext = bounding_texels(visible_regions.iter().map(|&(ext_region, _)| ext_region));
    let Some(whole) = whole_ext
        .filter(|&r| fits_whole_grid(r))
        .or_else(|| bounding_texels(jobs.iter().map(|job| job.1)))
    else {
        return Err(true);
    };
    let whole_local = local(whole);
    // The own tiles' grid aimed once, at every window read.
    if node.lifecycle_state.strategy.get() == Strategy::Tiled {
        let reads = bounding_texels(jobs.iter().map(|job| job.2));
        aim(
            node,
            picture,
            reads.and_then(|reads| {
                let rect = local(reads);
                let rect = if surface_runs_text_shadow(picture) {
                    text_shadow_input_rect(picture, rect)
                } else {
                    rect
                };
                rect.intersection(&picture.geometry.cache_bounds)
            }),
        );
    }
    if planning() {
        with_plan_scale(scale, || {
            for &(_, _, input, _) in &jobs {
                let _ = draw_window(node, picture, renderer, local(input), grouped);
            }
        });
        return Err(true);
    }
    crate::diagnostics::add(|local| &local.planned_filter_chunks, jobs.len() as u64);
    if node.lifecycle_state.strategy.get() == Strategy::Live
        && !record_list(node, picture, renderer)
    {
        return Err(false);
    }
    let shown = if !grouped {
        picture.content
    } else if picture.crop.is_none()
        && (picture.effects.has_outer_box_shadow()
            || (!picture.effects.has_corners() && !contains(picture.geometry.cache_bounds, region)))
    {
        picture.content.union(&region)
    } else {
        picture.content
    };
    let corners = picture.composite.corners;
    let radii = corners.radii();
    let skip_mask = corners_in_surface(picture);
    let mut parts = Vec::with_capacity(jobs.len());
    let keys: Vec<[i64; 4]> = jobs
        .iter()
        .map(|(part, ..)| [part.x0, part.y0, part.x1, part.y1])
        .collect();
    node.filter_state
        .chunks
        .borrow_mut()
        .retain(|key, _| keys.contains(key));
    if picture.effects.has_clip_or_mask() {
        node.mask_state
            .chunks
            .borrow_mut()
            .retain(|key, _| keys.contains(key));
    }
    let own = node.own.borrow().clone();
    for (&(part, out, input, streamed), key) in jobs.iter().zip(keys) {
        let input_local = local(input);
        let mask = (!skip_mask && crate::cached::has_corners(corners)).then(|| {
            crate::effect::CornerMask::elliptical(
                [
                    (shown.x - input_local.x) * scale,
                    (shown.y - input_local.y) * scale,
                    (shown.x + shown.width - input_local.x) * scale,
                    (shown.y + shown.height - input_local.y) * scale,
                ],
                radii.map(|pair| pair.map(|r| r * scale)),
            )
        });
        let stamp = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            node.total_version().hash(&mut hasher);
            node.tile_state.version.get().hash(&mut hasher);
            (own.id(), own.record_count(), own.generation()).hash(&mut hasher);
            // Its tiles under the window (grown by a tile side, as
            // `visible_tiles` grows what it shows) and its members' as
            // recorded, by generation: a window drawn from them is stale
            // once one is recorded again.
            let grid = addressed(node, picture);
            let side = TILE_TEXELS / grid.geometry.texture_scale.max(f32::MIN_POSITIVE);
            tile_generations(node, Some((&grid, input_local.expand(side)))).hash(&mut hasher);
            for member in node.members.borrow().iter() {
                total_records(member).hash(&mut hasher);
            }
            hash_filter_list(&picture.effects.filter, &mut hasher);
            picture.effects.box_shadow.hash_exact(&mut hasher);
            picture.effects.text_shadow.hash_exact(&mut hasher);
            if picture.effects.has_clip_or_mask() {
                1_u8.hash(&mut hasher);
                alpha_mask_stamp(picture, region, out, scale).hash(&mut hasher);
            } else {
                0_u8.hash(&mut hasher);
            }
            skip_mask.hash(&mut hasher);
            if skip_mask {
                super::hash_corners(picture.effects.corners, &mut hasher);
            }
            hash_rect(region, &mut hasher);
            hash_texel_rect(out, &mut hasher);
            hash_texel_rect(input, &mut hasher);
            hash_rect(shown, &mut hasher);
            match &mask {
                Some(mask) => {
                    1_u8.hash(&mut hasher);
                    mask.hash_canonical(&mut hasher);
                }
                None => 0_u8.hash(&mut hasher),
            }
            hash_f32(scale, &mut hasher);
            hasher.finish()
        };
        let (source, mut filtered, kept) = {
            let mut entries = node.filter_state.chunks.borrow_mut();
            let entry = entries
                .entry(key)
                .or_insert_with(|| (TextureCache::new(), TextureCache::new(), None));
            (entry.0.clone(), entry.1.clone(), entry.2)
        };
        if kept != Some(stamp) || !renderer.holds(&filtered) {
            let mut complete = true;
            let target = Size::new(
                u32::try_from(out.x1 - out.x0).unwrap_or(1),
                u32::try_from(out.y1 - out.y0).unwrap_or(1),
            );
            let mut job = crate::effect::FilterJob::new(
                std::sync::Arc::clone(&plan),
                (out.x0 - input.x0, out.y0 - input.y0),
                target,
                scale,
                mask,
            )
            // Every window is part of the picture's one canonical filter
            // lattice. Reduction grids are anchored at the picture origin,
            // not restarted at this input window's corner; otherwise a
            // wide blur can differ by one stored byte between partitions.
            .with_anchor((input.x0, input.y0));
            if streamed {
                let mut gpu_tiled = false;
                if renderer.backend() == crate::renderer::Backend::Wgpu {
                    if picture.effects.has_clip_or_mask() {
                        let Some(alpha_mask) = prepare_chunk_alpha_mask(
                            node, picture, renderer, key, region, out, target,
                        ) else {
                            return Err(false);
                        };
                        job = job.with_alpha_mask(alpha_mask);
                    }
                    if let Some(ok) =
                        renderer.filter_tiled_source(&source, &filtered, input, &job, |r, tile| {
                            source.invalidate();
                            let tile_local = local(tile);
                            let tile_size = Size::new(
                                u32::try_from(tile.x1 - tile.x0).unwrap_or(1),
                                u32::try_from(tile.y1 - tile.y0).unwrap_or(1),
                            );
                            let mut tile_complete = true;
                            let record = match (i32::try_from(tile.x0), i32::try_from(tile.y0)) {
                                (Ok(wx), Ok(wy)) => record_window(
                                    r,
                                    &source,
                                    tile_size,
                                    scale,
                                    region.position(),
                                    (wx, wy),
                                    None,
                                    |r| {
                                        tile_complete =
                                            draw_window(node, picture, r, tile_local, grouped);
                                    },
                                ),
                                _ => record_at(
                                    r,
                                    &source,
                                    tile_size,
                                    scale,
                                    region.position(),
                                    tile_local.position(),
                                    None,
                                    |r| {
                                        tile_complete =
                                            draw_window(node, picture, r, tile_local, grouped);
                                    },
                                ),
                            };
                            complete &= tile_complete;
                            !matches!(record, Record::Uncacheable)
                        })
                    {
                        if !ok {
                            return Err(refuse(
                                node,
                                "a tiled filtered chunk could not be evaluated on the GPU",
                            ));
                        }
                        gpu_tiled = true;
                    }
                }
                if !gpu_tiled {
                    let streamed_mask_bytes = picture.effects.has_clip_or_mask().then(|| {
                        crate::mask::rasterise_combined_mask(
                            &picture.effects.clip_path,
                            &picture.effects.mask,
                            picture.geometry.content_bounds,
                            [f64::from(region.x), f64::from(region.y)],
                            out,
                            scale,
                            &|img| renderer.resolve_mask_image(img),
                        )
                    });
                    let streamed_mask_slice =
                        streamed_mask_bytes
                            .as_deref()
                            .map(|bytes| crate::effect::AlphaMaskSlice {
                                bytes,
                                size: target,
                                origin: [0, 0],
                            });
                    let input_width = input.x1 - input.x0;
                    let input_height = input.y1 - input.y0;
                    let mut side = CHUNK_TEXELS;
                    while !renderer.fits(Size::new(
                        u32::try_from(input_width.min(side)).unwrap_or(1),
                        u32::try_from(input_height.min(side)).unwrap_or(1),
                    )) {
                        if side == 1 {
                            return Err(refuse(
                                node,
                                "a streamed filtered chunk's smallest input window does not fit",
                            ));
                        }
                        side = (side / 2).max(1);
                    }
                    // `Plan::run_streamed` may revisit the same source windows
                    // for neighbouring output texels. Keep a byte-budgeted LRU
                    // working set on the software backend so resident memory
                    // stays bounded independently of logical C.
                    let loaded = RefCell::new(LoadedSet {
                        windows: std::collections::VecDeque::new(),
                        bytes: 0,
                    });
                    let failed = Cell::new(false);
                    let streamed_complete = Cell::new(true);
                    let encoding = match renderer.backend() {
                        crate::renderer::Backend::Wgpu => {
                            crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8
                        }
                        crate::renderer::Backend::TinySkia => {
                            crate::TransferEncoding::EncodedSrgbPremultipliedRgba8
                        }
                    };
                    let renderer_cell = RefCell::new(&mut *renderer);
                    let output = crate::effect::run_transfer_streamed_in_masked(
                        TexelRect::new(0, 0, input_width, input_height),
                        &job,
                        encoding,
                        streamed_mask_slice,
                        |x, y| {
                            if x < 0 || y < 0 || x >= input_width || y >= input_height {
                                return [0; 4];
                            }
                            let tx0 = x.div_euclid(side) * side;
                            let ty0 = y.div_euclid(side) * side;
                            let window = TexelRect::new(
                                input.x0 + tx0,
                                input.y0 + ty0,
                                input.x0 + (tx0 + side).min(input_width),
                                input.y0 + (ty0 + side).min(input_height),
                            );
                            if !loaded.borrow().contains(window) {
                                source.invalidate();
                                let mut renderer = renderer_cell.borrow_mut();
                                let window_local = local(window);
                                let window_size = Size::new(
                                    u32::try_from(window.x1 - window.x0).unwrap_or(1),
                                    u32::try_from(window.y1 - window.y0).unwrap_or(1),
                                );
                                let mut window_complete = true;
                                // Every streamed window is on the same global
                                // picture lattice as the ordinary input texture.
                                let record =
                                    match (i32::try_from(window.x0), i32::try_from(window.y0)) {
                                        (Ok(wx), Ok(wy)) => record_window(
                                            &mut **renderer,
                                            &source,
                                            window_size,
                                            scale,
                                            region.position(),
                                            (wx, wy),
                                            None,
                                            |r| {
                                                window_complete = draw_window(
                                                    node,
                                                    picture,
                                                    r,
                                                    window_local,
                                                    grouped,
                                                );
                                            },
                                        ),
                                        _ => record_at(
                                            &mut **renderer,
                                            &source,
                                            window_size,
                                            scale,
                                            region.position(),
                                            window_local.position(),
                                            None,
                                            |r| {
                                                window_complete = draw_window(
                                                    node,
                                                    picture,
                                                    r,
                                                    window_local,
                                                    grouped,
                                                );
                                            },
                                        ),
                                    };
                                streamed_complete.set(streamed_complete.get() && window_complete);
                                let image = (!matches!(record, Record::Uncacheable))
                                    .then(|| renderer.export_transfer_image(&source))
                                    .flatten();
                                let Some(image) = image else {
                                    failed.set(true);
                                    return [0; 4];
                                };
                                let bytes = image.bytes_for(encoding);
                                crate::diagnostics::add(|local| &local.streamed_filter_windows, 1);
                                loaded.borrow_mut().push(Loaded {
                                    window,
                                    width: image.size.width as usize,
                                    bytes,
                                });
                            }
                            loaded
                                .borrow_mut()
                                .sample(window, input, x, y)
                                .unwrap_or_else(|| {
                                    failed.set(true);
                                    [0; 4]
                                })
                        },
                    );
                    complete &= streamed_complete.get();
                    if failed.get() {
                        return Err(refuse(
                            node,
                            "a streamed filtered chunk's input window could not be exported",
                        ));
                    }
                    let image = crate::TransferImage {
                        size: job.size(),
                        scale,
                        encoding,
                        bytes: std::sync::Arc::from(output),
                    };
                    let Some(imported) = renderer.import_transfer_image(&image) else {
                        return Err(refuse(
                            node,
                            "a streamed filtered chunk's output could not be imported",
                        ));
                    };
                    renderer.inherit_reader_provenance(&source, &imported);
                    filtered = imported;
                    if let Some(entry) = node.filter_state.chunks.borrow_mut().get_mut(&key) {
                        entry.1.clone_from(&filtered);
                    }
                    crate::diagnostics::add(|local| &local.streamed_filter_chunks, 1);
                }
            } else {
                source.invalidate();
                let size = Size::new(
                    u32::try_from(input.x1 - input.x0).unwrap_or(1),
                    u32::try_from(input.y1 - input.y0).unwrap_or(1),
                );
                // Every chunk is a window of the filtered picture's global
                // texel grid, at its exact offset.
                let draw =
                    |r: &mut R| complete = draw_window(node, picture, r, input_local, grouped);
                let record = match (i32::try_from(input.x0), i32::try_from(input.y0)) {
                    (Ok(x), Ok(y)) => record_window(
                        renderer,
                        &source,
                        size,
                        scale,
                        region.position(),
                        (x, y),
                        None,
                        draw,
                    ),
                    _ => record_at(
                        renderer,
                        &source,
                        size,
                        scale,
                        region.position(),
                        input_local.position(),
                        None,
                        draw,
                    ),
                };
                if matches!(record, Record::Uncacheable) {
                    return Err(refuse(
                        node,
                        "a filtered chunk's window could not be recorded",
                    ));
                }
                if picture.effects.has_clip_or_mask() {
                    let Some(alpha_mask) =
                        prepare_chunk_alpha_mask(node, picture, renderer, key, region, out, target)
                    else {
                        return Err(false);
                    };
                    job = job.with_alpha_mask(alpha_mask);
                }
                if !renderer.filter_texture(&source, &filtered, &job) {
                    return Err(false);
                }
            }
            if let Some(entry) = node.filter_state.chunks.borrow_mut().get_mut(&key) {
                entry.2 = complete.then_some(stamp);
            }
        }
        // The part it owns, by edges its neighbours compute alike; open
        // where it meets the filtered picture's own edge.
        let open = everything(whole_local);
        let at =
            |texel: i64, origin: f32| (f64::from(origin) + texel as f64 / f64::from(scale)) as f32;
        let edges = [
            if part.x0 == whole.x0 {
                open[0]
            } else {
                at(part.x0, region.x)
            },
            if part.y0 == whole.y0 {
                open[1]
            } else {
                at(part.y0, region.y)
            },
            if part.x1 == whole.x1 {
                open[2]
            } else {
                at(part.x1, region.x)
            },
            if part.y1 == whole.y1 {
                open[3]
            } else {
                at(part.y1, region.y)
            },
        ];
        parts.push(Chunk {
            texture: filtered,
            bounds: local(out),
            texels: out,
            edges,
        });
    }
    Ok(Chunks {
        parts,
        shown,
        whole: whole_local,
        whole_texels: whole,
        scale,
    })
}

/// Draws a layer's own tiles or single texture over `rect` in its own space.
fn draw_window_own<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    rect: Rectangle,
    flat: Composite,
    complete: &mut bool,
) {
    if node.lifecycle_state.strategy.get() == Strategy::Tiled {
        let grid = addressed(node, picture);
        let visible = visible_tiles(&grid, &flat, rect, device_scale(renderer));
        want(node, &visible, renderer);
        if !planning() {
            let wanted_keys: Vec<TileKey> = visible.iter().map(|tile| tile.key).collect();
            let shown = recorded(node, &grid, visible);
            *complete = shown.len() == wanted_keys.len()
                && shown
                    .iter()
                    .zip(&wanted_keys)
                    .all(|((_, tile), key)| tile.key == *key);
            let rounded = crate::cached::has_corners(flat.corners);
            for (texture, tile) in shown {
                if renderer.reader_derived(&texture) {
                    renderer.mark_reader_recording();
                }
                let content = if rounded {
                    picture.geometry.content_bounds
                } else {
                    tile.texture
                };
                draw_tile(renderer, &texture, &grid, &tile, content, rect, &flat);
            }
        }
    } else {
        let own = node.own.borrow().clone();
        let extent = picture.geometry.cache_bounds;
        if renderer.reader_derived(&own) {
            renderer.mark_reader_recording();
        }
        let content = if crate::cached::has_corners(flat.corners) {
            picture.geometry.content_bounds
        } else {
            extent
        };
        renderer.draw_cached_in_viewport(&own, extent, content, rect, flat);
    }
}

fn window_text_shadow_stamp(
    node: &Rc<Node>,
    picture: &Picture,
    whole_content: Rectangle,
    tiled: bool,
    round_inside: bool,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    surface_stamp(
        node,
        picture,
        whole_content,
        everything_rect(picture.geometry.cache_bounds),
        &|member| total_records(member),
    )
    .hash(&mut hasher);
    if tiled {
        node.tile_state.version.get().hash(&mut hasher);
    } else {
        let own = node.own.borrow();
        (own.id(), own.record_count(), own.generation()).hash(&mut hasher);
    }
    round_inside.hash(&mut hasher);
    hasher.finish()
}

#[allow(clippy::too_many_arguments)]
fn draw_window_text_shadow<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    rect: Rectangle,
    tiled: bool,
    has_members: bool,
    round_inside: bool,
    complete: &mut bool,
) {
    let whole = if !tiled && !has_members {
        let own = node.own.borrow().clone();
        prepare_surface_text_shadow(
            node,
            picture,
            renderer,
            &own,
            picture.geometry.cache_bounds,
            round_inside,
            0,
        )
    } else {
        let whole_content = if round_inside {
            picture.geometry.cache_bounds
        } else {
            overflowing_without_ink(node, picture)
        };
        let whole_stamp =
            window_text_shadow_stamp(node, picture, whole_content, tiled, round_inside);
        prepare_recorded_surface_text_shadow(
            node,
            picture,
            renderer,
            whole_content,
            round_inside,
            whole_stamp,
            None,
            |inner| {
                draw_window_own(
                    node,
                    picture,
                    inner,
                    whole_content,
                    Composite::new(FilterQuality::Bilinear),
                    complete,
                );
                if has_members {
                    render_members(node, inner, None, picture.perspective, None, whole_content);
                }
                *complete
            },
        )
    };
    if let Some((shadowed, shadowed_bounds)) = whole {
        renderer.draw_cached_in_viewport(
            &shadowed,
            shadowed_bounds,
            shadowed_bounds,
            rect,
            Composite::new(FilterQuality::Bilinear),
        );
    } else if !draw_windowed_text_shadow(
        node,
        picture,
        renderer,
        rect,
        picture.geometry.texture_scale,
        picture.geometry.cache_bounds.position(),
        round_inside,
        None,
        |inner, input_rect| {
            draw_window_own(
                node,
                picture,
                inner,
                input_rect,
                Composite::new(FilterQuality::Bilinear),
                complete,
            );
            if has_members {
                render_members(node, inner, None, picture.perspective, None, input_rect);
            }
        },
    ) {
        let mut flat = Composite::new(FilterQuality::Bilinear);
        if round_inside {
            flat = flat.corners(picture.effects.corners);
        }
        draw_window_own(node, picture, renderer, rect, flat, complete);
        if has_members {
            render_members(node, renderer, None, picture.perspective, None, rect);
        }
    }
}

/// Draw `node` into the current recording target across `rect` (in its own
/// space): its outer box shadows (if any), its own plane (its tiles there, or
/// its texture), and, `grouped`, its members, followed by inset box shadows.
/// `false` when some own tile there is not recorded yet.
pub(super) fn draw_window<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    rect: Rectangle,
    grouped: bool,
) -> bool {
    let mut complete = true;
    let tiled = node.lifecycle_state.strategy.get() == Strategy::Tiled;
    let has_members = grouped && !node.members.borrow().is_empty();
    let runs_text_shadow = surface_runs_text_shadow(picture);
    if planning() || (!picture.effects.has_box_shadow() && !runs_text_shadow) {
        let own_rect = if planning() && runs_text_shadow {
            text_shadow_input_rect(picture, rect)
        } else {
            rect
        };
        draw_window_own(
            node,
            picture,
            renderer,
            own_rect,
            Composite::new(FilterQuality::Bilinear),
            &mut complete,
        );
        if has_members {
            render_members(node, renderer, None, picture.perspective, None, own_rect);
        }
        return complete;
    }
    if picture.effects.has_outer_box_shadow() {
        draw_box_shadow_pass(
            renderer,
            picture,
            &node.shadow_state.outer,
            ShadowMode::Outer,
            rect,
        );
    }
    let round_inside = corners_in_surface(picture);
    if runs_text_shadow {
        draw_window_text_shadow(
            node,
            picture,
            renderer,
            rect,
            tiled,
            has_members,
            round_inside,
            &mut complete,
        );
    } else if round_inside && has_members {
        if let Some(content_cache) =
            record_content_surface(node, picture, renderer, rect, None, true, |inner| {
                draw_window_own(
                    node,
                    picture,
                    inner,
                    rect,
                    Composite::new(FilterQuality::Bilinear),
                    &mut complete,
                );
            })
        {
            renderer.draw_cached_in_viewport(
                &content_cache,
                rect,
                picture.geometry.content_bounds,
                rect,
                Composite::new(FilterQuality::Bilinear).corners(picture.effects.corners),
            );
        }
    } else {
        let mut flat = Composite::new(FilterQuality::Bilinear);
        if round_inside {
            flat = flat.corners(picture.effects.corners);
        }
        draw_window_own(node, picture, renderer, rect, flat, &mut complete);
        if has_members {
            render_members(node, renderer, None, picture.perspective, None, rect);
        }
    }
    if picture.effects.has_inset_box_shadow() {
        draw_box_shadow_pass(
            renderer,
            picture,
            &node.shadow_state.inset,
            ShadowMode::Inset,
            rect,
        );
    }
    complete
}

/// The level a filtered picture of `size` texels over `bounds` at `scale`
/// texels per unit is drawn at under `composite`: the finest any point of
/// `bounds` needs, its texels per unit and its size; `None` when it is not
/// minified.
pub(super) fn mip_level<R: SnapshotRenderer>(
    renderer: &R,
    composite: &Composite,
    bounds: Rectangle,
    scale: f32,
    size: Size<u32>,
) -> Option<(u32, f32, Size<u32>)> {
    let map = composite.transform.flatten();
    let points = [
        Point::new(bounds.x, bounds.y),
        Point::new(bounds.x + bounds.width, bounds.y),
        Point::new(bounds.x, bounds.y + bounds.height),
        Point::new(bounds.x + bounds.width, bounds.y + bounds.height),
        bounds.center(),
    ];
    let mut stretch = 0.0_f32;
    for point in points {
        stretch = stretch.max(stretch_at(map, point)?);
    }
    let stretch = stretch * device_scale(renderer);
    if stretch.is_nan() || stretch <= 0.0 {
        return None;
    }
    let level = (scale / stretch).log2().floor();
    if level.is_nan() || level < 1.0 {
        return None;
    }
    let level = (level as u32).min(MAX_LEVEL);
    let level_scale = scale / (1_u32 << level) as f32;
    let reduced = Size::new(
        size.width.div_ceil(1 << level),
        size.height.div_ceil(1 << level),
    );
    Some((level, level_scale, reduced))
}

/// The reduced level `slot` keeps, if it is `level` reduced from the
/// filtered picture of `stamp` and still held: valid whether or not the
/// full-resolution picture it was reduced from is.
pub(super) fn kept_mip<R: SnapshotRenderer>(
    slot: &RefCell<Option<(u32, u64, TextureCache)>>,
    renderer: &R,
    level: u32,
    stamp: u64,
) -> Option<TextureCache> {
    slot.borrow()
        .as_ref()
        .filter(|(at, from, texture)| *at == level && *from == stamp && renderer.holds(texture))
        .map(|(_, _, texture)| texture.clone())
}

/// The filtered picture's prefiltered level for `composite`, as [`mip`]
/// picks one for a layer's own texture: the finest any point of `bounds`
/// needs; `None` when it is not minified.
#[allow(clippy::too_many_arguments)]
pub(super) fn filtered_mip<R: SnapshotRenderer>(
    slot: &RefCell<Option<(u32, u64, TextureCache)>>,
    renderer: &mut R,
    composite: &Composite,
    filtered: &TextureCache,
    bounds: Rectangle,
    scale: f32,
    size: Size<u32>,
    stamp: u64,
) -> Option<(TextureCache, f32, Size<u32>)> {
    // A reader-derived picture is the first projection of a directly
    // recorded reader lattice: its native-storage mip policy is applied per
    // destination pixel by the compositor. Ordinary CSS pictures are
    // reduced here.
    if renderer.reader_derived(filtered) {
        return None;
    }
    let (level, level_scale, reduced) = mip_level(renderer, composite, bounds, scale, size)?;
    let note = |texture: &TextureCache| {
        #[cfg(not(any(test, feature = "internal-testing")))]
        let _ = texture;
        #[cfg(any(test, feature = "internal-testing"))]
        crate::diagnostics::local(|local| {
            local
                .filtered_reduction
                .set(Some(crate::testing::FilteredReduction {
                    bounds,
                    scale,
                    filtered: filtered.id(),
                    reduced: texture.id(),
                    level,
                }));
        });
    };
    if let Some(texture) = kept_mip(slot, renderer, level, stamp) {
        note(&texture);
        return Some((texture, level_scale, reduced));
    }
    let texture = TextureCache::new();
    if !renderer.reduce(
        filtered,
        &texture,
        level,
        (0, 0),
        reduced,
        level_scale,
        None,
    ) {
        return None;
    }
    note(&texture);
    *slot.borrow_mut() = Some((level, stamp, texture.clone()));
    Some((texture, level_scale, reduced))
}

/// A filtered layer drawn unfiltered: logged once per layer.
pub(super) fn refuse(node: &Node, why: &str) -> bool {
    if node.filter_state.stamp.replace(Some(u64::MAX)) != Some(u64::MAX) {
        log::warn!("{why}: drawn unfiltered");
    }
    false
}

/// Whether `outer` holds all of `inner`.
pub(super) fn contains(outer: Rectangle, inner: Rectangle) -> bool {
    outer.x <= inner.x
        && outer.y <= inner.y
        && outer.x + outer.width >= inner.x + inner.width
        && outer.y + outer.height >= inner.y + inner.height
}

/// `node`'s extent grown to hold what its members may cover in its layout
/// space (their footprints: overflow is visible), on its texel grid from
/// the extent's corner. The extent alone where a member's footprint is
/// unbounded (a warp, a 3D context).
pub(super) fn overflowing(node: &Node, picture: &Picture) -> Rectangle {
    overflow_edges(node, picture).rect()
}

/// `picture`'s own extent grown by its `ink_outset` (without members), snapped
/// to its texel grid: used for `preserve-3d` layers whose own plane carries a
/// box shadow while their members remain separate 3D planes.
pub(super) fn own_with_ink(picture: &Picture) -> Rectangle {
    overflow_edges_of(None, picture, true).rect()
}

/// `node`'s extent grown only by its members' overflow (excluding own-plane
/// shadow ink outset): used for 3D hit-plane geometry so shadows never capture
/// pointer hits.
pub(super) fn overflowing_without_ink(node: &Node, picture: &Picture) -> Rectangle {
    overflow_edges_of(Some(node), picture, false).rect()
}

/// The shape a group paints, in its layout space: its own extent and each
/// member's footprint cut by the member's explicit clip, gathered as
/// [`overflow_edges`] gathers them. It depends on what is painted alone —
/// never on how far a texture reaches or where its tiles meet — so a
/// surface composited through it shows the same pixels however it is
/// allocated (`tests/overflow_cut.rs`, `far_edges`). See [`cut_for`] for
/// when a composite takes it.
fn own_painted_shape(picture: &Picture) -> Option<Cut> {
    let own = picture.effects.painted_bounds(
        picture.geometry.content_bounds,
        picture.geometry.cache_bounds,
    );
    Cut::new(vec![Cut::edges_of(own)])
}

pub(super) fn painted_shape(node: &Node, picture: &Picture) -> Option<Cut> {
    let own = picture.effects.painted_bounds(
        picture.geometry.content_bounds,
        picture.geometry.cache_bounds,
    );
    let mut rects = vec![Cut::edges_of(own)];
    if !picture.effects.has_corners() {
        let member_text_outset = if surface_runs_text_shadow(picture) {
            picture.effects.text_shadow_outset()
        } else {
            super::InkOutset::ZERO
        };
        for member in node.members.borrow().iter() {
            let attachment = member.attachment.get();
            let to_member = then(picture.perspective, matrix_of(attachment.relative));
            if let Damage::Regions(regions) = clipped(
                covered(member, to_member, false, true),
                attachment.clip,
                Matrix3d::IDENTITY,
            ) {
                rects.extend(
                    regions
                        .into_iter()
                        .map(|region| Cut::edges_of(member_text_outset.expand_rect(region))),
                );
            }
        }
    }
    Cut::new(rects)
}

/// The cut a composite through `layer` (the rectangle its quad ramps on)
/// takes: `shape`, unless it is just `layer`, whose quad already ramps
/// there and whose texture then stays clamped to the grid, as before.
pub(super) fn cut_for(shape: Option<&Cut>, layer: Rectangle) -> Option<Cut> {
    shape.filter(|cut| !cut.is_just(layer)).cloned()
}

/// [`overflowing`] by its edges, each exact however far the opposite one
/// lies: a member far to the left does not round away the right edge.
pub(super) fn overflow_edges(node: &Node, picture: &Picture) -> Edges {
    overflow_edges_of(Some(node), picture, true)
}

pub(super) fn overflow_edges_of(
    node: Option<&Node>,
    picture: &Picture,
    include_ink: bool,
) -> Edges {
    let geometry = picture.geometry;
    let extent = Edges::of(geometry.cache_bounds);
    let mut content_edges = extent;
    if let Some(node) = node
        && !picture.effects.has_corners()
    {
        for member in node.members.borrow().iter() {
            let attachment = member.attachment.get();
            let to_member = then(picture.perspective, matrix_of(attachment.relative));
            match clipped(
                // Bounds, never "everything": what a member may change is
                // not what it draws.
                covered(member, to_member, false, true),
                attachment.clip,
                Matrix3d::IDENTITY,
            ) {
                Damage::Regions(regions) => {
                    for region in regions {
                        content_edges = content_edges.union(Edges::of(region));
                    }
                }
                // Bounds are "everything" only under a map that is not finite,
                // which draws nothing.
                Damage::Whole | Damage::None => {}
            }
        }
    }
    let grown = if include_ink {
        let mut ink = if surface_runs_text_shadow(picture) {
            let outset = picture.effects.text_shadow_outset();
            Edges {
                x0: (content_edges.x0 - f64::from(outset.left)).max(-f64::from(f32::MAX)),
                y0: (content_edges.y0 - f64::from(outset.top)).max(-f64::from(f32::MAX)),
                x1: (content_edges.x1 + f64::from(outset.right)).min(f64::from(f32::MAX)),
                y1: (content_edges.y1 + f64::from(outset.bottom)).min(f64::from(f32::MAX)),
            }
        } else {
            content_edges.union(Edges::of(
                picture
                    .effects
                    .text_shadow_outset()
                    .expand_rect(geometry.cache_bounds),
            ))
        };
        let box_outset = picture.effects.box_shadow_outset();
        if !box_outset.is_zero() {
            ink = ink.union(Edges::of(box_outset.expand_rect(geometry.content_bounds)));
        }
        ink
    } else {
        content_edges
    };
    if grown == extent {
        return extent;
    }
    let scale = f64::from(geometry.texture_scale.max(f32::MIN_POSITIVE));
    // Finite: an extent past `f32` (members at both ends of its range) is
    // held to the largest it has.
    let snap = |value: f64, origin: f64, up: bool| {
        let texels = (value - origin) * scale;
        let texels = if up { texels.ceil() } else { texels.floor() };
        (origin + texels / scale).clamp(-f64::from(f32::MAX), f64::from(f32::MAX))
    };
    Edges {
        x0: snap(grown.x0, extent.x0, false),
        y0: snap(grown.y0, extent.y0, false),
        x1: snap(grown.x1, extent.x0, true),
        y1: snap(grown.y1, extent.y0, true),
    }
}

/// Whether `text_shadow` must be applied inside the layer's pre-composite
/// surface rather than fused into [`effective_filter_plan`].
pub(super) fn surface_runs_text_shadow(picture: &Picture) -> bool {
    picture.effects.has_text_shadow()
        && (picture.effects.has_box_shadow() || picture.effects.backdrop.is_some())
}

/// Whether corners are applied inside the layer's pre-composite surface (and
/// must therefore be cleared on the outer composite and omitted from the outer
/// `FilterJob`'s `CornerMask`).
pub(super) fn corners_in_surface(picture: &Picture) -> bool {
    if picture.crop.is_some() || !picture.effects.has_corners() {
        return false;
    }
    picture.effects.has_outer_box_shadow() || surface_runs_text_shadow(picture)
}

/// Whether outer box shadows or text shadows allow the surface's drawn content
/// rectangle to expand beyond `picture.content`.
pub(super) fn shadow_expands_surface(picture: &Picture) -> bool {
    picture.effects.has_outer_box_shadow() || picture.effects.has_text_shadow()
}

/// The filter plan executed by `GroupOp::Filter` / `bounded_group_filter`:
/// fuses `text_shadow` ahead of `filter` in one pass when neither `box_shadow`
/// nor `backdrop_filter` is present; otherwise runs `filter` alone (since
/// `text_shadow` already ran over the content inside the pre-composite
/// surface).
pub(super) fn effective_filter_plan(picture: &Picture) -> std::sync::Arc<crate::effect::Plan> {
    let scale = picture.geometry.texture_scale;
    if picture.effects.has_text_shadow() && !surface_runs_text_shadow(picture) {
        crate::effect::plan_with_text_shadows(
            &picture.effects.text_shadow,
            &picture.effects.filter,
            scale,
        )
    } else {
        crate::effect::plan(&picture.effects.filter, scale)
    }
}

/// Local logical-pixel source rectangle whose content can contribute to
/// `target` (either directly or through any visible `text_shadow`).
pub(super) fn text_shadow_input_rect(picture: &Picture, target: Rectangle) -> Rectangle {
    let max_sigma = crate::effect::kernel::MAX_SIGMA;
    let mut out = target;
    for s in picture.effects.text_shadow.shadows() {
        if s.is_invisible() {
            continue;
        }
        let sigma = f64::from(s.sigma()).min(max_sigma);
        let pad = (f64::from(iced_animate::shadow::BLUR_OUTSET_SIGMAS) * sigma + 1.0) as f32;
        let shifted = Rectangle {
            x: target.x - s.offset().x - pad,
            y: target.y - s.offset().y - pad,
            width: target.width + 2.0 * pad,
            height: target.height + 2.0 * pad,
        };
        out = out.union(&shifted);
    }
    out
}

/// Checks whether a box shadow can take the direct (zero extra texture) fast
/// path under `composite`: requires an expressible translation/uniform-scale
/// transform over the full shadow extent and an axis-aligned clip rectangle.
///
/// Returns `Some((transformation, Some(clip_rect)))` when direct drawing is
/// possible and visible, `Some((transformation, None))` when clipped away, and
/// `None` when the surface path is required.
fn direct_shadow_transform<R: SnapshotRenderer>(
    renderer: &R,
    picture: &Picture,
    composite: &Composite,
    viewport: Rectangle,
) -> Option<(Transformation, Option<Rectangle>)> {
    let map = composite.transform.to_affine()?;
    let extent = picture.effects.painted_bounds(
        picture.geometry.content_bounds,
        picture.geometry.cache_bounds,
    );
    let transformation = crate::geometry::expressible(map, extent, renderer.scale_factor())?;
    let mut clip = viewport;
    if let Some(polygon) = &composite.clip {
        let bounds = polygon.bounds();
        let Some(rect) = ClipPolygon::rect(bounds) else {
            return Some((transformation, None));
        };
        let axis_aligned = polygon.points().iter().all(|p| {
            rect.points()
                .iter()
                .any(|q| (p.x - q.x).abs() < 1e-3 && (p.y - q.y).abs() < 1e-3)
        });
        if !axis_aligned {
            return None;
        }
        let Some(cut) = clip.intersection(&bounds) else {
            return Some((transformation, None));
        };
        clip = cut;
    }
    Some((transformation, Some(clip)))
}

fn text_shadow_corner_mask(
    picture: &Picture,
    source_bounds: Rectangle,
    scale: f32,
    apply_corners: bool,
) -> Option<crate::effect::CornerMask> {
    (apply_corners && picture.effects.has_corners()).then(|| {
        let shown = picture.geometry.content_bounds;
        let radii = picture.effects.corners.radii();
        crate::effect::CornerMask::elliptical(
            [
                (shown.x - source_bounds.x) * scale,
                (shown.y - source_bounds.y) * scale,
                (shown.x + shown.width - source_bounds.x) * scale,
                (shown.y + shown.height - source_bounds.y) * scale,
            ],
            radii.map(|pair| pair.map(|r| r * scale)),
        )
    })
}

struct PlannedTextShadow {
    plan: std::sync::Arc<crate::effect::Plan>,
    extent: crate::effect::TexelRect,
    size: Size<u32>,
    mask: Option<crate::effect::CornerMask>,
    output_bounds: Rectangle,
}

fn plan_surface_text_shadow<R: SnapshotRenderer>(
    picture: &Picture,
    renderer: &R,
    source_bounds: Rectangle,
    scale: f32,
    apply_corners: bool,
) -> Option<PlannedTextShadow> {
    use crate::effect::TexelRect;

    let plan = crate::effect::plan_with_text_shadows(
        &picture.effects.text_shadow,
        &iced_animate::filter::FilterList::none(),
        scale,
    );
    if plan.is_identity() {
        return None;
    }
    let width = (source_bounds.width * scale).round().max(1.0) as i64;
    let height = (source_bounds.height * scale).round().max(1.0) as i64;
    let extent = plan
        .extent(&[TexelRect::new(0, 0, width, height)])
        .into_iter()
        .reduce(|a, b| {
            TexelRect::new(
                a.x0.min(b.x0),
                a.y0.min(b.y0),
                a.x1.max(b.x1),
                a.y1.max(b.y1),
            )
        })?;
    let w = extent
        .x1
        .checked_sub(extent.x0)
        .and_then(|s| u32::try_from(s).ok())?;
    let h = extent
        .y1
        .checked_sub(extent.y0)
        .and_then(|s| u32::try_from(s).ok())?;
    let size = Size::new(w, h);
    if !renderer.fits(size) {
        return None;
    }
    let mask = text_shadow_corner_mask(picture, source_bounds, scale, apply_corners);
    let output_bounds = Rectangle {
        x: source_bounds.x + extent.x0 as f32 / scale,
        y: source_bounds.y + extent.y0 as f32 / scale,
        width: w as f32 / scale,
        height: h as f32 / scale,
    };
    Some(PlannedTextShadow {
        plan,
        extent,
        size,
        mask,
        output_bounds,
    })
}

/// Runs `text_shadow` alone over `source` into `node.shadow_state.text_shadowed`,
/// reusing the cached texture while its stamp holds. Used when `text_shadow` is
/// combined with `box_shadow` or `backdrop_filter`.
pub(super) fn prepare_surface_text_shadow<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    source: &TextureCache,
    source_bounds: Rectangle,
    apply_corners: bool,
    content_stamp: u64,
) -> Option<(TextureCache, Rectangle)> {
    use std::hash::{Hash, Hasher};

    let scale = picture.geometry.texture_scale;
    if !picture.effects.has_text_shadow() {
        return Some((source.clone(), source_bounds));
    }
    let planned = plan_surface_text_shadow(picture, renderer, source_bounds, scale, apply_corners)?;
    let stamp = {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        0_u8.hash(&mut hasher);
        content_stamp.hash(&mut hasher);
        source.id().hash(&mut hasher);
        source.record_count().hash(&mut hasher);
        source.generation().hash(&mut hasher);
        picture.effects.text_shadow.hash_exact(&mut hasher);
        hash_rect(source_bounds, &mut hasher);
        match &planned.mask {
            Some(mask) => {
                1_u8.hash(&mut hasher);
                mask.hash_canonical(&mut hasher);
            }
            None => 0_u8.hash(&mut hasher),
        }
        hash_f32(scale, &mut hasher);
        hasher.finish()
    };
    let target = node.shadow_state.text_shadowed.borrow().clone();
    if node.shadow_state.text_shadow_stamp.get() != Some(stamp) || !renderer.holds(&target) {
        let job = crate::effect::FilterJob::new(
            planned.plan,
            (planned.extent.x0, planned.extent.y0),
            planned.size,
            scale,
            planned.mask,
        );
        crate::diagnostics::add(|local| &local.surface_text_shadow_runs, 1);
        if !renderer.filter_texture(source, &target, &job) {
            node.shadow_state.text_shadow_stamp.set(None);
            return None;
        }
        node.shadow_state.text_shadow_stamp.set(Some(stamp));
    }
    Some((target, planned.output_bounds))
}

/// Records the layer's whole content surface lazily and runs `text_shadow` into
/// `node.shadow_state.text_shadowed`, caching by a tile/window-independent
/// `content_stamp` so multi-tile surfaces never thrash `text_shadow_stamp`.
///
/// `record_content` returns whether the recorded content is complete and safe
/// to cache (pass `false` when an own tile is still missing).
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_recorded_surface_text_shadow<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    content_region: Rectangle,
    apply_corners: bool,
    content_stamp: u64,
    placed: Option<Homography>,
    record_content: impl FnOnce(&mut R) -> bool,
) -> Option<(TextureCache, Rectangle)> {
    use std::hash::{Hash, Hasher};

    let scale = picture.geometry.texture_scale;
    let content_physical = Size::new(
        (content_region.width * scale).round().max(1.0) as u32,
        (content_region.height * scale).round().max(1.0) as u32,
    );
    if !renderer.fits(content_physical) {
        return None;
    }
    let planned =
        plan_surface_text_shadow(picture, renderer, content_region, scale, apply_corners)?;
    let stamp = {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        1_u8.hash(&mut hasher);
        content_stamp.hash(&mut hasher);
        picture.effects.text_shadow.hash_exact(&mut hasher);
        hash_rect(content_region, &mut hasher);
        match &planned.mask {
            Some(mask) => {
                1_u8.hash(&mut hasher);
                mask.hash_canonical(&mut hasher);
            }
            None => 0_u8.hash(&mut hasher),
        }
        hash_f32(scale, &mut hasher);
        hasher.finish()
    };
    let target = node.shadow_state.text_shadowed.borrow().clone();
    if node.shadow_state.text_shadow_stamp.get() != Some(stamp) || !renderer.holds(&target) {
        let content_cache = node.shadow_state.content_surface.borrow().clone();
        content_cache.invalidate();
        let mut cacheable = true;
        let record = record_at(
            renderer,
            &content_cache,
            content_physical,
            scale,
            picture.geometry.cache_bounds.position(),
            content_region.position(),
            placed,
            |r| {
                cacheable = record_content(r);
            },
        );
        if matches!(record, Record::Uncacheable) {
            node.shadow_state.text_shadow_stamp.set(None);
            return None;
        }
        let job = crate::effect::FilterJob::new(
            planned.plan,
            (planned.extent.x0, planned.extent.y0),
            planned.size,
            scale,
            planned.mask,
        );
        crate::diagnostics::add(|local| &local.surface_text_shadow_runs, 1);
        if !renderer.filter_texture(&content_cache, &target, &job) {
            node.shadow_state.text_shadow_stamp.set(None);
            return None;
        }
        node.shadow_state
            .text_shadow_stamp
            .set(cacheable.then_some(stamp));
    }
    Some((target, planned.output_bounds))
}

#[allow(clippy::too_many_arguments)]
fn record_text_shadow_tile<R: SnapshotRenderer>(
    renderer: &mut R,
    content_cache: &TextureCache,
    tile: crate::effect::TexelRect,
    scale: f32,
    grid_origin: Point,
    placed: Option<Homography>,
    record_input: &mut impl FnMut(&mut R, Rectangle),
) -> bool {
    let (Some(tw), Some(th)) = (
        tile.x1
            .checked_sub(tile.x0)
            .and_then(|s| u32::try_from(s).ok()),
        tile.y1
            .checked_sub(tile.y0)
            .and_then(|s| u32::try_from(s).ok()),
    ) else {
        return false;
    };
    let tile_size = Size::new(tw, th);
    let tile_rect = Rectangle {
        x: grid_origin.x + tile.x0 as f32 / scale,
        y: grid_origin.y + tile.y0 as f32 / scale,
        width: tw as f32 / scale,
        height: th as f32 / scale,
    };
    content_cache.invalidate();
    let record = match (i32::try_from(tile.x0), i32::try_from(tile.y0)) {
        (Ok(wx), Ok(wy)) => record_window(
            renderer,
            content_cache,
            tile_size,
            scale,
            grid_origin,
            (wx, wy),
            placed,
            |inner| record_input(inner, tile_rect),
        ),
        _ => record_at(
            renderer,
            content_cache,
            tile_size,
            scale,
            grid_origin,
            tile_rect.position(),
            placed,
            |inner| record_input(inner, tile_rect),
        ),
    };
    !matches!(record, Record::Uncacheable)
}

/// Per-tile / per-window `text_shadow` preparation into caller-chosen
/// intermediate and output texture caches.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_windowed_text_shadow_into<R: SnapshotRenderer>(
    picture: &Picture,
    renderer: &mut R,
    target_rect: Rectangle,
    scale: f32,
    grid_origin: Point,
    apply_corners: bool,
    placed: Option<Homography>,
    content_cache: &TextureCache,
    target: &TextureCache,
    mut record_input: impl FnMut(&mut R, Rectangle),
) -> Option<(TextureCache, Rectangle)> {
    use crate::effect::TexelRect;

    let plan = crate::effect::plan_with_text_shadows(
        &picture.effects.text_shadow,
        &iced_animate::filter::FilterList::none(),
        scale,
    );
    if plan.is_identity() {
        return None;
    }
    let out_x0 = ((target_rect.x - grid_origin.x) * scale).round() as i64;
    let out_y0 = ((target_rect.y - grid_origin.y) * scale).round() as i64;
    let out_w = (target_rect.width * scale).round().max(1.0) as i64;
    let out_h = (target_rect.height * scale).round().max(1.0) as i64;
    let out_texels = TexelRect::new(out_x0, out_y0, out_x0 + out_w, out_y0 + out_h);
    let input_texels = bounding_texels(plan.input_for(&[out_texels]))?;
    let (Some(out_wu), Some(out_hu)) = (u32::try_from(out_w).ok(), u32::try_from(out_h).ok())
    else {
        return None;
    };
    let out_size = Size::new(out_wu, out_hu);
    if !renderer.fits(out_size) {
        return None;
    }
    let in_w = input_texels.x1.checked_sub(input_texels.x0)?;
    let in_h = input_texels.y1.checked_sub(input_texels.y0)?;
    let in_size = u32::try_from(in_w)
        .ok()
        .zip(u32::try_from(in_h).ok())
        .map(|(w, h)| Size::new(w, h));
    let input_rect = Rectangle {
        x: grid_origin.x + input_texels.x0 as f32 / scale,
        y: grid_origin.y + input_texels.y0 as f32 / scale,
        width: in_w as f32 / scale,
        height: in_h as f32 / scale,
    };
    let mask = text_shadow_corner_mask(picture, input_rect, scale, apply_corners);
    let job = crate::effect::FilterJob::new(
        plan,
        (
            out_texels.x0 - input_texels.x0,
            out_texels.y0 - input_texels.y0,
        ),
        out_size,
        scale,
        mask,
    )
    .with_anchor((input_texels.x0, input_texels.y0));
    if let Some(in_size) = in_size.filter(|&size| renderer.fits(size)) {
        content_cache.invalidate();
        let record = record_at(
            renderer,
            content_cache,
            in_size,
            scale,
            grid_origin,
            input_rect.position(),
            placed,
            |r| record_input(r, input_rect),
        );
        if matches!(record, Record::Uncacheable) {
            return None;
        }
        crate::diagnostics::add(|local| &local.surface_text_shadow_runs, 1);
        if !renderer.filter_texture(content_cache, target, &job) {
            return None;
        }
    } else {
        let ok = renderer.filter_tiled_source(
            content_cache,
            target,
            input_texels,
            &job,
            |r, tile| {
                record_text_shadow_tile(
                    r,
                    content_cache,
                    tile,
                    scale,
                    grid_origin,
                    placed,
                    &mut record_input,
                )
            },
        )?;
        crate::diagnostics::add(|local| &local.surface_text_shadow_runs, 1);
        if !ok {
            return None;
        }
    }
    let out_rect = Rectangle {
        x: grid_origin.x + out_texels.x0 as f32 / scale,
        y: grid_origin.y + out_texels.y0 as f32 / scale,
        width: out_wu as f32 / scale,
        height: out_hu as f32 / scale,
    };
    Some((target.clone(), out_rect))
}

/// Per-tile / per-window `text_shadow` preparation used when the layer's whole
/// content plus `text_shadow` outset exceeds one texture or when rendering a
/// bounded snapshot window.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_windowed_text_shadow<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    target_rect: Rectangle,
    scale: f32,
    grid_origin: Point,
    apply_corners: bool,
    placed: Option<Homography>,
    record_input: impl FnMut(&mut R, Rectangle),
) -> Option<(TextureCache, Rectangle)> {
    let content_cache = node.shadow_state.content_surface.borrow().clone();
    let target = node.shadow_state.text_shadowed.borrow().clone();
    node.shadow_state.text_shadow_stamp.set(None);
    prepare_windowed_text_shadow_into(
        picture,
        renderer,
        target_rect,
        scale,
        grid_origin,
        apply_corners,
        placed,
        &content_cache,
        &target,
        record_input,
    )
}

/// Per-tile / per-window `text_shadow` fallback used only when the layer's
/// whole content plus `text_shadow` outset exceeds one texture.
#[allow(clippy::too_many_arguments)]
fn draw_windowed_text_shadow<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &mut R,
    target_rect: Rectangle,
    scale: f32,
    grid_origin: Point,
    apply_corners: bool,
    placed: Option<Homography>,
    record_input: impl FnMut(&mut R, Rectangle),
) -> bool {
    let Some((target, out_rect)) = prepare_windowed_text_shadow(
        node,
        picture,
        renderer,
        target_rect,
        scale,
        grid_origin,
        apply_corners,
        placed,
        record_input,
    ) else {
        return false;
    };
    renderer.draw_cached_in_viewport(
        &target,
        out_rect,
        out_rect,
        target_rect,
        Composite::new(FilterQuality::Bilinear),
    );
    true
}

fn draw_box_shadow_pass<R: SnapshotRenderer>(
    renderer: &mut R,
    picture: &Picture,
    cache: &crate::shadow_paint::ShadowCache,
    mode: ShadowMode,
    clip: Rectangle,
) {
    let paint = ShadowPaint::new(
        picture.effects.box_shadow.clone(),
        picture.geometry.content_bounds,
        mode,
    )
    .with_corners(picture.effects.corners)
    .with_clip(clip);
    renderer.with_layer(clip, |r| {
        r.draw_box_shadow(&paint, cache);
    });
}

pub(super) fn record_content_surface<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    content_region: Rectangle,
    placed: Option<Homography>,
    include_members: bool,
    draw_own: impl FnOnce(&mut R),
) -> Option<TextureCache> {
    let scale = picture.geometry.texture_scale;
    let physical = Size::new(
        (content_region.width * scale).round().max(1.0) as u32,
        (content_region.height * scale).round().max(1.0) as u32,
    );
    let content_cache = node.shadow_state.content_surface.borrow().clone();
    content_cache.invalidate();
    let record = record_at(
        renderer,
        &content_cache,
        physical,
        scale,
        picture.geometry.cache_bounds.position(),
        content_region.position(),
        placed,
        |r| {
            draw_own(r);
            if include_members {
                render_members(node, r, None, picture.perspective, None, content_region);
            }
        },
    );
    (!matches!(record, Record::Uncacheable)).then_some(content_cache)
}

/// Paints a layer's surface contents in local untransformed space:
/// 1. Outer box shadows (if any),
/// 2. Content (`own` + optional `members`), optionally text-shadowed and/or
///    corner-rounded so outer box shadows outside the corners stay unclipped,
/// 3. Inset box shadows (if any).
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_surface_layers<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    region: Rectangle,
    keeps: bool,
    placed: Option<Homography>,
    content_stamp: u64,
    draw_own: &dyn Fn(&mut R, Composite),
) {
    if picture.effects.has_outer_box_shadow() {
        draw_box_shadow_pass(
            renderer,
            picture,
            &node.shadow_state.outer,
            ShadowMode::Outer,
            region,
        );
    }

    let has_members = !keeps && !node.members.borrow().is_empty();
    let round_inside = corners_in_surface(picture);
    let tiled = node.lifecycle_state.strategy.get() == Strategy::Tiled;
    let extent = picture.geometry.cache_bounds;

    if surface_runs_text_shadow(picture) {
        let source = if !has_members && !tiled {
            Some((node.own.borrow().clone(), extent, 0))
        } else {
            let content_region = if round_inside || keeps {
                extent
            } else {
                overflowing_without_ink(node, picture)
            };
            record_content_surface(
                node,
                picture,
                renderer,
                content_region,
                placed,
                has_members,
                |r| draw_own(r, Composite::new(FilterQuality::Bilinear)),
            )
            .map(|cache| (cache, content_region, content_stamp))
        };
        if let Some((src_tex, src_bounds, stamp)) = source {
            if let Some((shadowed, shadowed_bounds)) = prepare_surface_text_shadow(
                node,
                picture,
                renderer,
                &src_tex,
                src_bounds,
                round_inside,
                stamp,
            ) {
                renderer.draw_cached_in_viewport(
                    &shadowed,
                    shadowed_bounds,
                    shadowed_bounds,
                    region,
                    Composite::new(FilterQuality::Bilinear),
                );
            } else {
                let mut flat = Composite::new(FilterQuality::Bilinear);
                if round_inside {
                    flat = flat.corners(picture.effects.corners);
                }
                let content = if round_inside {
                    picture.geometry.content_bounds
                } else {
                    src_bounds
                };
                renderer.draw_cached_in_viewport(&src_tex, src_bounds, content, region, flat);
            }
        }
    } else if round_inside && has_members {
        if let Some(content_cache) =
            record_content_surface(node, picture, renderer, extent, placed, true, |r| {
                draw_own(r, Composite::new(FilterQuality::Bilinear));
            })
        {
            renderer.draw_cached_in_viewport(
                &content_cache,
                extent,
                picture.geometry.content_bounds,
                region,
                Composite::new(FilterQuality::Bilinear).corners(picture.effects.corners),
            );
        }
    } else if round_inside {
        draw_own(
            renderer,
            Composite::new(FilterQuality::Bilinear).corners(picture.effects.corners),
        );
    } else {
        draw_own(renderer, Composite::new(FilterQuality::Bilinear));
        if !keeps {
            render_members(node, renderer, None, picture.perspective, None, region);
        }
    }

    if picture.effects.has_inset_box_shadow() {
        draw_box_shadow_pass(
            renderer,
            picture,
            &node.shadow_state.inset,
            ShadowMode::Inset,
            region,
        );
    }
}

#[cfg(test)]
mod filter_capacity_tests {
    use super::*;

    #[test]
    fn built_in_backends_exceed_the_smallest_exact_filter_window() {
        assert_eq!(MIN_FILTER_TEXTURE_SIDE, 5);
        const { assert!(crate::record::CPU_MAX_DIMENSION >= MIN_FILTER_TEXTURE_SIDE) };
        #[cfg(feature = "wgpu")]
        assert!(wgpu::Limits::defaults().max_texture_dimension_2d >= MIN_FILTER_TEXTURE_SIDE);
    }
}

#[cfg(all(test, feature = "tiny-skia"))]
mod reader_chunk_tests {
    use super::*;
    use crate::record::{InternalRenderer as _, TextureRenderer as _};

    fn chunk(texture: TextureCache, x: f32) -> Chunk {
        let bounds = Rectangle::new(Point::new(x, 0.0), Size::new(4.0, 4.0));
        Chunk {
            texture,
            bounds,
            texels: crate::effect::TexelRect::new(x as i64, 0, x as i64 + 4, 4),
            edges: [bounds.x, bounds.y, bounds.x + 4.0, 4.0],
        }
    }

    /// A reader-derived filtered picture whose chunk has no stored view
    /// (never stored, or gone from the store) reads its chunks alone, as
    /// chunks without a reader do: it never panics.
    #[test]
    fn a_reader_chunk_without_a_stored_view_reads_alone() {
        let mut renderer = crate::testing::headless_tiny_skia();
        let read = TextureCache::new();
        let _ = renderer.record(&read, Size::new(4, 4), 1.0, |r| r.mark_reader_recording());
        assert!(renderer.reader_derived(&read), "the fixture reads glass");
        let chunks = Chunks {
            parts: vec![chunk(read, 0.0), chunk(TextureCache::new(), 4.0)],
            shown: Rectangle::new(Point::ORIGIN, Size::new(8.0, 4.0)),
            whole: Rectangle::new(Point::ORIGIN, Size::new(8.0, 4.0)),
            whole_texels: crate::effect::TexelRect::new(0, 0, 8, 4),
            scale: 1.0,
        };
        assert!(chunks.reader_sampling(&renderer).is_none());
    }

    #[test]
    fn c6_bounded_group_filter_prunes_stale_chunk_alpha_masks() {
        use iced_animate::compositing::{ClipPath, Position, ShapeRadius};
        use iced_animate::filter::{DropShadow, Filter, FilterList};
        use iced_animate::transform::scene::BackfaceVisibility;
        use iced_animate::values::Length;
        use iced_core::{Color, Vector};

        let renderer = crate::testing::headless_tiny_skia();
        let node = Node::new(TextureCache::new());
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(80.0, 80.0));
        let circle = ClipPath::circle(ShapeRadius::px(25.0), Position::center());

        let mut picture = Picture {
            layout_origin: bounds.position(),
            geometry: crate::geometry::CompositeGeometry {
                physical: Size::new(80, 80),
                texture_scale: 1.0,
                cache_bounds: bounds,
                content_bounds: bounds,
                inset_x: 0.0,
                inset_y: 0.0,
            },
            content: bounds,
            crop: None,
            composite: Composite::new(FilterQuality::Bilinear),
            children: Matrix3d::IDENTITY,
            perspective: None,
            preserves: false,
            grouped: true,
            backface: BackfaceVisibility::default(),
            hidden: false,
            grown_from: None,
            effects: crate::node::VisualEffects::default(),
        };
        picture.effects.clip_path = circle;
        picture.effects.backdrop = Some((
            FilterList::from(Filter::Blur(Length::px(4.0))),
            crate::effect::Backdrop::root().into(),
        ));

        for frame in 0..5_u32 {
            let offset_x = 120.0 + (frame as f32) * 10.0;
            picture.effects.filter = FilterList::from(Filter::DropShadow(DropShadow::new(
                Vector::new(offset_x, 0.0),
                Color::BLACK,
            )));
            let Ok(planned) = bounded_group_filter_for(
                Some(&node),
                &picture,
                &renderer,
                bounds,
                bounds,
                OutputDemand::Unbounded,
            ) else {
                panic!("multi-part drop_shadow group filter must plan");
            };
            assert!(
                planned.parts.len() >= 2,
                "fixture must exercise multi-part chunk alpha masks"
            );
            let cached = node.mask_state.chunks.borrow().len();
            assert_eq!(
                cached,
                planned.parts.len(),
                "C6: frame {frame} must prune stale chunk alpha masks (expected {}, got {cached})",
                planned.parts.len()
            );
        }
    }

    #[test]
    fn c2_filtered_nothing_root_backdrop_with_clip_path_produces_empty_post_filter() {
        use iced_animate::compositing::{ClipPath, Position, ShapeRadius};
        use iced_animate::filter::{Filter, FilterList};
        use iced_animate::transform::scene::BackfaceVisibility;
        use iced_animate::values::Length;

        let renderer = crate::testing::headless_tiny_skia();
        let cache = TextureCache::new();
        let node = Node::new(cache.clone());
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let mut picture = Picture {
            layout_origin: bounds.position(),
            geometry: crate::geometry::CompositeGeometry {
                physical: Size::new(100, 100),
                texture_scale: 1.0,
                cache_bounds: bounds,
                content_bounds: bounds,
                inset_x: 0.0,
                inset_y: 0.0,
            },
            content: bounds,
            crop: None,
            composite: Composite::new(FilterQuality::Bilinear),
            children: Matrix3d::IDENTITY,
            perspective: None,
            preserves: false,
            grouped: true,
            backface: BackfaceVisibility::default(),
            hidden: false,
            grown_from: None,
            effects: crate::node::VisualEffects::default(),
        };
        picture.effects.clip_path = ClipPath::circle(ShapeRadius::px(20.0), Position::center());
        picture.effects.filter = FilterList::from(Filter::Opacity(0.0));
        picture.effects.backdrop = Some((
            FilterList::from(Filter::Blur(Length::px(4.0))),
            crate::effect::Backdrop::root().into(),
        ));
        let plane = ContextPlane::new(cache, bounds, bounds, Matrix3d::IDENTITY);
        // Empty viewport forces `output_demand == OutputDemand::Empty` -> `Err(Filtered::Nothing)`.
        let empty_viewport = Rectangle::new(Point::ORIGIN, Size::ZERO);
        let group_filter = super::super::context3d::context_group_filter(
            Some(&node),
            &picture,
            &renderer,
            &[plane],
            &[0],
            &[0],
            empty_viewport,
        )
        .expect("Err(Filtered::Nothing) still builds a GroupFilter");
        assert!(
            group_filter.parts.is_empty(),
            "fixture must hit the Err(Filtered::Nothing) branch"
        );
        assert!(
            group_filter.output_planes.is_empty(),
            "C2: Err(Filtered::Nothing) produces empty output_planes, leaving the destination untouched under source-over"
        );
    }
}

#[cfg(test)]
mod outer_reader_tests {
    use super::*;
    use crate::glass_graph::{GlassBackdrop, GlassPlane};
    use crate::warp::{Genie, GenieShape, SampleWarp, Warp};

    #[test]
    fn f3_push_grouped_surface_readers_marks_trailing_backdrops_sample_only() {
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let cache = TextureCache::new();
        let reader = ContextPlane::new(cache.clone(), bounds, bounds, Matrix3d::IDENTITY);
        let backdrops = vec![
            GlassBackdrop::NamedTransparent,
            GlassBackdrop::NamedTransparent,
            GlassBackdrop::NamedTransparent,
        ];
        let mut planes = Vec::new();
        push_grouped_surface_readers(
            &mut planes,
            &reader,
            backdrops,
            &cache,
            Warp::None,
            bounds,
            bounds,
            iced_animate::Corners::ZERO,
            1.0,
            iced_animate::compositing::BlendMode::Normal,
            |backdrop, inner_reader, source| GlassPlane {
                identity: cache.id(),
                root: cache.id(),
                backdrop,
                reader: Box::new(inner_reader),
                source,
                picture: None,
                post_filter: None,
                picture_version: 0,
                publication: None,
                frost: crate::Frost::new(0.0),
                mirror: false,
                filtered: None,
            },
        );
        assert_eq!(planes.len(), 3);
        let non_sample_only = planes.iter().filter(|plane| !plane.sample_only).count();
        assert_eq!(
            non_sample_only, 1,
            "F3: multi-part named backdrops must emit exactly 1 non-sample_only outer reader plane, got {non_sample_only}"
        );
        assert!(!planes[0].sample_only);
        assert!(planes[1].sample_only);
        assert!(planes[2].sample_only);
    }

    #[test]
    fn f4_apply_outer_reader_warp_does_not_square_frost_corners() {
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let frost_corners = iced_animate::Corners::uniform(20.0, 20.0);
        let mut outer = ContextPlane::new(TextureCache::new(), bounds, bounds, Matrix3d::IDENTITY);
        let warp = SampleWarp {
            warp: Warp::Genie(Genie::new(0.5, GenieShape::default())),
            content: bounds,
            corners: frost_corners,
            reader: None,
        };
        apply_outer_reader_warp(&mut outer, warp, bounds, frost_corners);
        let applied = outer.warp.expect("outer reader must carry live warp");
        assert_eq!(
            applied.corners,
            iced_animate::Corners::ZERO,
            "F4: warp.corners must be ZERO when warp.reader carries frost_corners (avoiding cov*cov squaring)"
        );
        assert_eq!(
            applied
                .reader
                .expect("outer reader warp must carry SampleReader")
                .corners,
            frost_corners,
        );
    }
}
