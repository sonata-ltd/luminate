//! 3D `preserve-3d` rendering context plane collection, BSP rendering,
//! grouped 3D backdrop planning, and `LastContext` hit-plane construction.

use std::rc::Rc;

use iced_animate::transform::{Affine, Homography, Matrix3d, Transform};
use iced_core::{Point, Rectangle, Size, Transformation, Vector};

use crate::clip::ClipPolygon;
use crate::context::ContextPlane;
use crate::filter::FilterQuality;
use crate::record::{Composite, Record, SnapshotRenderer};
use crate::texture_cache::TextureCacheId;

use super::frame::planning;
use super::{
    BoundedGroupFilter, Chunks, ContextPart, ContextSource, DemandRegion, FilterDemand, Filtered,
    Node, OutputDemand, Picture, Strategy, addressed, backdrop_path, backdrop_rect,
    bounded_group_filter_for, contains, corners_in_surface, draw_surface_layers,
    empty_group_reader, filter_demand_decision, filtered_chunks, forget_context, forget_for_glass,
    grouped_backdrops, grouped_frost, has_root_backdrop_descendant, in_own_pixels,
    is_sparse_disconnected, isolates_backdrop_reads, isolates_blend_reads, matrix_of,
    note_for_glass, note_reader, output_demand, overflowing, overflowing_without_ink, own_depth,
    own_with_ink, owned_rect, pane_from_root, plan_filtered, prepare_grouped_glass_read,
    reader_tile_sampling, record_at, record_list, recorded_grid, refuse, render_members,
    render_prefix, run_planned, shadow_expands_surface, surface_evidence, surface_minified,
    surface_runs_text_shadow, surface_tiles, then, tiles, to_window, touch_active_subtree,
    with_plan_scale, with_store_runtime_mut,
};

/// Collects the planes of the 3D rendering context `node` establishes, in
/// the current space, and draws them.
pub(super) fn render_context<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    to_current: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    viewport: Rectangle,
) {
    let mut planes = Vec::new();
    let mut ids = Vec::new();
    collect(
        node,
        renderer,
        to_current,
        to_current.unwrap_or(Matrix3d::IDENTITY),
        None,
        &[],
        clip,
        true,
        viewport,
        &mut planes,
        &mut ids,
    );
    // A planning pass collects planes without their tiles' pieces: what is
    // noted for hit testing and glass is the drawing pass's.
    if planning() {
        plan_backdrops_3d(node, renderer, &planes, &ids);
        renderer.draw_context(&planes, viewport);
        return;
    }
    // A context stays one depth-ordered run block. Backdrop panes
    // inside it are logical Reader/P groups in that block, not legacy
    // prefix textures baked piece by piece (which both introduced stores and
    // lost the reverse dependency of crossing planes). Named inputs are
    // resolved here through the same immutable SourceRead boundary as flat
    // grouped glass.
    context_grouped_backdrops(node, renderer, &mut planes, &mut ids, viewport);
    let placing = crate::record::placing();
    if placing {
        let frame = renderer.frame();
        let space = renderer.recording();
        let device_scale = renderer.scale_factor();
        let to_device = in_own_pixels(
            renderer,
            Homography::from(
                iced_animate::transform::Affine::with_scale(device_scale, device_scale)
                    * iced_animate::transform::Affine::from(renderer.transformation()),
            ),
        );
        // Drawn into several textures in one frame (the surface tiles of a
        // group around it), each a window on part of the picture: each part is
        // noted, and glass reads the one under the pane. Hit testing reads the
        // planes drawn straight to the device, else the first part's.
        {
            let mut parts = node.context_state.parts.borrow_mut();
            parts.retain(|part| {
                part.frame == frame && part.space.map(|(id, _)| id) != space.map(|(id, _)| id)
            });
            let first = parts.is_empty();
            parts.push(ContextPart {
                frame,
                planes: planes.clone(),
                viewport,
                scale: device_scale,
                to_device,
                space,
            });
            if first || space.is_none() {
                let scale = renderer.scale_factor() * renderer.transformation().scale_factor();
                let budget_slot = crate::context::BudgetSlot::default();
                for plane in &mut planes {
                    plane.budget_slot = Some(budget_slot.clone());
                }
                update_last_context(node, renderer.backend(), scale, Some(budget_slot));
            }
        }
        let own = node.own.borrow().clone();
        let _ = renderer.note_flattened(&own, None);
        with_store_runtime_mut(renderer.snapshots(), |runtime| {
            runtime
                .contexts
                .retain(|_, context| context.node.strong_count() > 0);
            let _ = runtime.contexts.insert(
                own.id(),
                ContextSource {
                    node: Rc::downgrade(node),
                    node_id: node.id,
                },
            );
        });
    }
    renderer.draw_context(&planes, viewport);
}

pub(super) fn context_group_reader(output: &ContextPlane, picture: &Picture) -> ContextPlane {
    let mut reader = output.clone();
    reader.bounds = picture.geometry.cache_bounds;
    reader.content = picture.content;
    reader.shape = Some(picture.content);
    reader.window = None;
    reader.sample_grid = None;
    reader.sample_owned = None;
    reader.sample_only = false;
    reader.sample_family = crate::sampling::fresh_family();
    reader.warp = None;
    reader.corners = picture.composite.corners;
    reader.opacity = 1.0;
    reader.op = crate::glass_graph::RunOp::Over;
    reader.glass = None;
    reader
}

/// Carries backdrop panes collected inside a 3D context into the exact
/// composition-run graph. The enclosing context remains one painting block;
/// every role keeps the plane's support and nested-context provenance, so
/// depth still selects the prefix independently at every partition region.
#[allow(clippy::too_many_lines)]
pub(super) fn context_grouped_backdrops<R: SnapshotRenderer>(
    context: &Rc<Node>,
    renderer: &mut R,
    planes: &mut Vec<ContextPlane>,
    ids: &mut Vec<TextureCacheId>,
    viewport: Rectangle,
) {
    let mut handled = std::collections::HashSet::new();
    for (first, pane) in backdrop_planes(context, ids) {
        let identity = pane.surface();
        if !handled.insert(identity.id()) {
            continue;
        }
        let Some(picture) = pane.picture.get() else {
            continue;
        };
        // The collected plane is already this layer's canonical P role.
        // A grouped layer may hold a flattened P surface; an ungrouped one
        // uses its own recorded picture. Neither needs another semantic
        // context store merely to participate in the glass graph.
        if picture.effects.backdrop.is_none() {
            continue;
        }
        let Some(plane) = planes.get(first) else {
            continue;
        };
        let drawn = plane_composite(plane);
        let read = prepare_grouped_glass_read(&pane, &picture, renderer, Some(&drawn));
        let Some((backdrops, source)) =
            grouped_backdrops(read, || plane.cache.clone(), || plane.cache.clone())
        else {
            continue;
        };
        let Some((list, effect)) = &picture.effects.backdrop else {
            continue;
        };
        let indices: Vec<_> = ids
            .iter()
            .enumerate()
            .filter_map(|(index, id)| (*id == pane.own.borrow().id()).then_some(index))
            .collect();
        let post_filter = context_group_filter(
            Some(&pane),
            &picture,
            renderer,
            planes,
            &indices,
            &indices,
            viewport,
        );
        let opacity = picture.composite.opacity.clamp(0.0, 1.0);
        let blend = picture.effects.blend;
        let frost = grouped_frost(&picture, list);
        let mut reader_template = None;
        let mut outer_warp = None;
        let glass_plane =
            |backdrop, reader, source, picture_cache| crate::glass_graph::GlassPlane {
                identity: identity.id(),
                // The renderer replaces this placeholder with the actual
                // target root immediately before enqueueing the context.
                root: identity.id(),
                backdrop,
                reader: Box::new(reader),
                source,
                picture: picture_cache,
                post_filter: post_filter.clone(),
                picture_version: pane.picture_version(),
                publication: pane.glass_state.publication.borrow().clone(),
                frost: frost.clone(),
                mirror: effect.edge() == crate::effect::BackdropEdge::Mirror,
                filtered: None,
            };
        for &index in &indices {
            let Some(output) = planes.get_mut(index) else {
                continue;
            };
            let mut reader = context_group_reader(output, &picture);
            if reader_template.is_none() {
                reader_template = Some(reader.clone());
                outer_warp = output.warp;
            }
            // Keep the logical Reader independent of physical P windows:
            // selecting a later tile must not cull the group's only reader.
            empty_group_reader(&mut reader);
            reader.sample_only = false;

            output.opacity = 1.0;
            output.op = crate::glass_graph::RunOp::Glass { opacity, blend };
            output.glass = Some(glass_plane(
                backdrops[0].clone(),
                reader,
                source.clone(),
                Some(output.cache.clone()),
            ));
        }
        if let Some(reader) = reader_template {
            for (index, backdrop) in backdrops.into_iter().enumerate() {
                let source = match &backdrop {
                    crate::glass_graph::GlassBackdrop::Named(named) => named.cache.clone(),
                    crate::glass_graph::GlassBackdrop::Prepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedTransparent
                    | crate::glass_graph::GlassBackdrop::Root => source.clone(),
                };
                let mut outer = reader.clone();
                if let Some(warp) = outer_warp {
                    super::render::apply_outer_reader_warp(
                        &mut outer,
                        warp,
                        picture.content,
                        frost.corners,
                    );
                }
                // Every source window is retained for one logical backdrop sample.
                // Only the first carries the pane's final Reader role; the rest are
                // data witnesses, never duplicate full-pane draws.
                outer.sample_only = index != 0;
                outer.opacity = 1.0;
                outer.op = crate::glass_graph::RunOp::Glass { opacity, blend };
                outer.glass = Some(glass_plane(backdrop, reader.clone(), source, None));
                planes.push(outer);
                ids.push(pane.own.borrow().id());
            }
        }
    }
}

pub(super) fn context_filter_outputs(
    plane: &ContextPlane,
    planned: &BoundedGroupFilter,
    source_bounds: Rectangle,
    scale: f32,
) -> Vec<ContextPlane> {
    let local = |rect: crate::effect::TexelRect| Rectangle {
        x: (f64::from(source_bounds.x) + rect.x0 as f64 / f64::from(scale)) as f32,
        y: (f64::from(source_bounds.y) + rect.y0 as f64 / f64::from(scale)) as f32,
        width: ((rect.x1 as f64 - rect.x0 as f64) / f64::from(scale)) as f32,
        height: ((rect.y1 as f64 - rect.y0 as f64) / f64::from(scale)) as f32,
    };
    let output_bounds = planned.output_bounds;
    let warped = plane.warp.is_some();
    let shared_family = crate::sampling::fresh_family();
    let shared_multipart = planned.parts.len() > 1;
    let region_count = planned
        .parts
        .iter()
        .map(|part| part.region_index)
        .max()
        .map_or(0, |max| max + 1);
    let mut region_counts = vec![0usize; region_count];
    for part in &planned.parts {
        region_counts[part.region_index] += 1;
    }
    let region_families: Vec<u64> = (0..region_count)
        .map(|_| crate::sampling::fresh_family())
        .collect();
    planned
        .parts
        .iter()
        .map(|part| {
            let mut output = plane.clone();
            output.bounds = local(part.output);
            output.corners = iced_animate::Corners::ZERO;
            if let Some(warp) = &mut output.warp {
                warp.corners = iced_animate::Corners::ZERO;
            }
            output.opacity = 1.0;
            output.op = crate::glass_graph::RunOp::Over;
            output.glass = None;
            output.sample_grid = None;
            output.sample_only = false;
            let owned = local(part.owned);
            if warped {
                output.content = output_bounds;
                output.shape = Some(output_bounds);
                output.window = shared_multipart.then_some((output_bounds, scale));
                output.sample_owned = shared_multipart.then_some([
                    owned.x,
                    owned.y,
                    owned.x + owned.width,
                    owned.y + owned.height,
                ]);
                output.sample_family = shared_family;
            } else {
                // Keep disconnected filter output regions independent so empty
                // transparent gaps between source and distant shadows never
                // overdraw or share a giant bounding box.
                let region_multipart = region_counts[part.region_index] > 1;
                output.content = owned;
                output.shape = Some(part.region_bounds);
                output.window = region_multipart.then_some((part.region_bounds, scale));
                output.sample_owned = region_multipart.then_some([
                    owned.x,
                    owned.y,
                    owned.x + owned.width,
                    owned.y + owned.height,
                ]);
                output.sample_family = region_families[part.region_index];
            }
            output
        })
        .collect()
}

/// The one intentional post-C CSS stage of a context glass group. Its C
/// roles live in the pane's local lattice; its G coverage is carried by the
/// original context support/nested-order geometry, so no context surface is
/// introduced merely to apply the filter.
#[allow(clippy::too_many_lines)]
pub(super) fn context_group_filter<R: SnapshotRenderer>(
    node: Option<&Node>,
    picture: &Picture,
    renderer: &R,
    planes: &[ContextPlane],
    role_indices: &[usize],
    source_indices: &[usize],
    viewport: Rectangle,
) -> Option<std::sync::Arc<crate::glass_graph::GroupFilter>> {
    if picture.effects.filter.is_identity() && !picture.effects.has_clip_or_mask() {
        return None;
    }
    let first = *role_indices.first()?;
    let plane = planes.get(first)?;
    // A tiled P is still one semantic source lattice. Each plane's `layer()`
    // is its bounded storage window; their union is the one logical C input.
    // Include sample-only witnesses: they own source texels even though they
    // have no visible role footprint.
    let source_bounds = source_indices
        .iter()
        .filter_map(|&index| planes.get(index).map(ContextPlane::layer))
        .reduce(|whole, window| whole.union(&window))?;
    let output_content = picture.content;
    let scale = picture.geometry.texture_scale;
    let mut drawn =
        plane_composite(plane).warp(plane.warp.map_or(crate::warp::Warp::None, |w| w.warp));
    drawn.warp_frame = plane.warp.map(|w| w.content);
    let demand = output_demand(&drawn, viewport, source_bounds, scale);
    let planned = match bounded_group_filter_for(
        node,
        picture,
        renderer,
        source_bounds,
        output_content,
        demand,
    ) {
        Ok(planned) => planned,
        Err(Filtered::Nothing) => {
            return Some(std::sync::Arc::new(crate::glass_graph::GroupFilter {
                filter: picture.effects.filter.clone(),
                source_bounds,
                output_bounds: Rectangle::new(source_bounds.position(), Size::ZERO),
                output_content,
                local_to_run: plane.transform,
                local_reader: plane.clone(),
                local_pictures: Vec::new(),
                output_planes: Vec::new(),
                parts: Vec::new(),
            }));
        }
        Err(Filtered::PastOneTexture) => {
            panic!(
                "the device limit cannot hold one post-C output texel plus its exact \
                 reconstruction gutter"
            )
        }
        Err(Filtered::Done { .. } | Filtered::Failed | Filtered::Unprepared) => {
            panic!("unexpected post-C planning result")
        }
    };
    let output_bounds = planned.output_bounds;
    let localise = |mut plane: ContextPlane| {
        plane.transform = Matrix3d::IDENTITY;
        plane.support = Some(crate::glass_graph::FLAT_SUPPORT);
        plane.nested_order.clear();
        plane.clip = None;
        plane.warp = None;
        plane.corners = iced_animate::Corners::ZERO;
        plane.block = 0;
        plane.op = crate::glass_graph::RunOp::Over;
        plane.opacity = 1.0;
        plane.glass = None;
        plane
    };
    let mut local_reader = localise(plane.clone());
    local_reader.bounds = picture.geometry.cache_bounds;
    local_reader.content = picture.content;
    local_reader.shape = Some(picture.content);
    if corners_in_surface(picture) {
        local_reader.corners = picture.composite.corners;
    }
    local_reader.window = None;
    local_reader.sample_grid = None;
    local_reader.sample_owned = None;
    local_reader.sample_only = false;
    local_reader.sample_family = crate::sampling::fresh_family();

    let local_pictures = source_indices
        .iter()
        .filter_map(|&index| planes.get(index).cloned())
        .map(localise)
        .collect();
    let output_planes = context_filter_outputs(plane, &planned, source_bounds, scale);
    let parts = planned
        .parts
        .iter()
        .zip(&output_planes)
        .map(|(part, output)| crate::glass_graph::GroupFilterPart {
            job: part.job.clone(),
            source_bounds: part.source_bounds,
            streamed: part.streamed,
            output: output.clone(),
        })
        .collect();
    Some(std::sync::Arc::new(crate::glass_graph::GroupFilter {
        filter: picture.effects.filter.clone(),
        source_bounds,
        output_bounds,
        output_content,
        local_to_run: plane.transform,
        local_reader,
        local_pictures,
        output_planes,
        parts,
    }))
}

/// The layer of `root`'s subtree whose own texture is `id`.
pub(super) fn find_layer(root: &Rc<Node>, id: TextureCacheId) -> Option<Rc<Node>> {
    if root.own.borrow().id() == id {
        return Some(Rc::clone(root));
    }
    let members = root.members.borrow().clone();
    members.iter().find_map(|member| find_layer(member, id))
}

/// The planes of a 3D context (`ids` per plane) with a backdrop filter:
/// their layers, by plane index — whether they read their backdrop root or
/// a named source, and the context's own root, whose
/// backdrop `render` prepares.
pub(super) fn backdrop_planes(
    context: &Rc<Node>,
    ids: &[TextureCacheId],
) -> Vec<(usize, Rc<Node>)> {
    let mut found = Vec::new();
    for (index, id) in ids.iter().enumerate() {
        let Some(layer) = find_layer(context, *id) else {
            continue;
        };
        let filters = layer.picture.get().is_some_and(|picture| {
            picture
                .effects
                .backdrop
                .as_ref()
                .is_some_and(|(list, _)| !list.is_none())
        });
        if filters {
            found.push((index, layer));
        }
    }
    found
}

/// How a 3D plane's composite is drawn: the map from its layout space to
/// the space the context is drawn into, and its clip: where a named
/// backdrop source is placed for the plane.
pub(super) fn plane_composite(plane: &ContextPlane) -> Composite {
    Composite::new(plane.filter)
        .transform(Transform::from(plane.transform))
        .clip(plane.clip.clone())
}

/// Planning: what a 3D plane's backdrop needs from outside the context —
/// the tiles of the layers painted before the context, or of a named
/// source, so that they are drawn at the level of detail the backdrop reads
/// them at. (The context's root plans its own in `render`.)
pub(super) fn plan_backdrops_3d<R: SnapshotRenderer>(
    context: &Rc<Node>,
    renderer: &mut R,
    planes: &[ContextPlane],
    ids: &[TextureCacheId],
) {
    for (index, pane) in backdrop_planes(context, ids) {
        if Rc::ptr_eq(&pane, context) {
            continue;
        }
        let Some(picture) = pane.picture.get() else {
            continue;
        };
        let Some((list, backdrop)) = &picture.effects.backdrop else {
            continue;
        };
        if let Some(named) = backdrop.source() {
            let drawn_to_window = planes
                .get(index)
                .and_then(|plane| to_window(renderer, plane.transform.flatten()));
            let region = DemandRegion::for_node(
                &pane,
                &picture,
                list,
                backdrop,
                drawn_to_window,
                None,
                renderer,
            );
            note_reader(&pane, named, renderer, region);
            continue;
        }
        let Some(path) = backdrop_path(&pane) else {
            continue;
        };
        let Some(at) = path.iter().position(|layer| Rc::ptr_eq(layer, context)) else {
            continue;
        };
        if at == 0 {
            continue;
        }
        let Some(to_pane) = pane_from_root(&path) else {
            continue;
        };
        let scale = picture.geometry.texture_scale;
        let (rect, _) = backdrop_rect(&picture, list, backdrop);
        with_plan_scale(scale, || {
            render_prefix(&path[..=at], 0, renderer, Some(to_pane), None, rect);
        });
    }
}

/// The rectangle of the current space a context's planes cover, within
/// `viewport`, on whole logical pixels.
pub(super) fn context_extent(planes: &[ContextPlane], viewport: Rectangle) -> Option<Rectangle> {
    let mut covered: Option<Rectangle> = None;
    for plane in planes {
        let Some(bounds) = plane.transform.flatten().map_bounds(plane.draw_rect()) else {
            continue;
        };
        covered = Some(covered.map_or(bounds, |c| c.union(&bounds)));
    }
    let extent = covered?.intersection(&viewport)?;
    let (left, top) = (extent.x.floor(), extent.y.floor());
    let (right, bottom) = (
        (extent.x + extent.width).ceil(),
        (extent.y + extent.height).ceil(),
    );
    Some(Rectangle::new(
        Point::new(left, top),
        Size::new(right - left, bottom - top),
    ))
}

#[derive(Clone, Copy)]
pub(super) struct ContextOrder {
    scope: u64,
    map: Matrix3d,
    frame: Matrix3d,
    flat: Option<Matrix3d>,
}

/// Adds `node`'s plane, and its members' when it keeps them in 3D, to a
/// context; `to_current` is from the node's parent's layout space to the
/// current space, its perspective included. `frame` is a matrix
/// whose image of `z = 0` is the image of `to_current`'s: the complete
/// effective matrix of the nearest ancestor from which every step down to
/// here was in-plane. `facing`, for a node flattened into an ancestor's
/// plane, is from its parent's layout space to that plane: CSS judges its
/// back there, not through the flattening (which keeps no depth to judge
/// by); `None` for a node kept in the context's depth.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn collect<R: SnapshotRenderer>(
    node: &Rc<Node>,
    renderer: &mut R,
    to_current: Option<Matrix3d>,
    frame: Matrix3d,
    facing: Option<Matrix3d>,
    order: &[ContextOrder],
    clip: Option<&ClipPolygon>,
    root: bool,
    viewport: Rectangle,
    planes: &mut Vec<ContextPlane>,
    ids: &mut Vec<TextureCacheId>,
) {
    // The root was let go of in `render` already, this frame; anything else
    // is a plane, establishing no context of its own.
    if !root {
        node.forget_evicted(renderer, true);
        node.release_unused(renderer);
        forget_context(node, renderer.frames_of());
    }
    let Some(picture) = node.picture.get() else {
        return;
    };
    if picture.hidden {
        return;
    }
    if !root && planning() {
        node.refresh_reader_selections(renderer);
    }
    let own = node.own.borrow().clone();
    let members = node.members.borrow().clone();
    if node.lifecycle_state.strategy.get() == Strategy::Texture {
        if planning() {
            if !renderer.holds(&own) {
                node.mark_pending();
            }
        } else {
            renderer.touch_texture(&own);
        }
    }
    // A flat boundary projects geometry into its supporting plane. A group
    // or an isolated backdrop read also needs a surface in that plane.
    let keeps = root || picture.preserves;
    let warped = picture.composite.warp.is_live();
    let to_plane = then(to_current, picture.composite.transform.to_matrix());
    let culled = is_culled(&picture, to_plane, facing);
    let start_planes = planes.len();
    let blend_isolated = !picture.grouped
        && !isolates_backdrop_reads(node, &picture)
        && isolates_blend_reads(node, &picture);
    let run_isolated = !members.is_empty() && blend_isolated && has_root_backdrop_descendant(node);
    let flattens = !members.is_empty()
        && (picture.grouped
            || isolates_backdrop_reads(node, &picture)
            || (blend_isolated && !run_isolated));
    let surface_keeps = keeps || run_isolated;
    let needs_surface =
        flattens || picture.effects.has_box_shadow() || surface_runs_text_shadow(&picture);
    let mut order = order.to_vec();
    if root || (keeps && order.last().is_some_and(|o| o.flat.is_some())) {
        let map = own_depth(to_current).unwrap_or(Matrix3d::IDENTITY);
        order.push(ContextOrder {
            scope: node.id.raw(),
            map,
            frame: if root { frame } else { map },
            flat: None,
        });
    }
    let supports: Vec<_> = order
        .iter()
        .map(|o| {
            let own_step = picture.composite.transform.to_matrix();
            (
                o.scope,
                o.flat.unwrap_or_else(|| {
                    crate::context::support_through(o.frame, &[own_step])
                        .unwrap_or(o.map * own_step)
                }),
            )
        })
        .collect();
    let tiled = node.lifecycle_state.strategy.get() == Strategy::Tiled;
    // Glass over a plane of a context reads it as over any layer: noted with
    // the map to device pixels it is drawn under (see `render`).
    // (A context's root is read whole: see `render_context`.)
    if root {
        // Read as a context: its tiles or flattened picture of a frame it
        // was drawn flat are no longer what glass over it reads.
        forget_for_glass(&own, renderer.frames_of());
    } else {
        note_for_glass(node, renderer, to_plane, &own);
    }
    let placed = Composite::new(picture.composite.quality)
        .transform(Transform::from(to_plane))
        .clip(clip.cloned());
    // Flattened past one texture (its overflow with it): in surface tiles,
    // as a tiled layer's is, rather than cut to its own extent. Minified
    // anywhere it shows, too, as a group drawn flat is (see `render`): one
    // texture is read at full resolution only, so whether its overflow
    // fits one never changes how it is minified.
    let oversized = needs_surface
        && !tiled
        && (!flat_surface_fits(node, &picture, renderer, surface_keeps)
            || surface_minified(
                node,
                &picture,
                renderer,
                &placed.clone().warp(picture.composite.warp),
                viewport,
                surface_keeps,
            ));
    let in_tiles = tiled || oversized;
    // Composition-run context glass retains canonical P here; its authored
    // CSS filter is the graph's one intentional C→G stage, never an eager
    // filter of P followed by another grouped filter.
    let context_run_group = picture.effects.backdrop.is_some() && !root;
    let filtered = (!picture.effects.filter.is_identity()
        || picture.effects.has_clip_or_mask()
        || (picture.effects.has_text_shadow() && !surface_runs_text_shadow(&picture)))
        && !context_run_group;
    let deferred_flat = needs_surface && !in_tiles && filtered && !planning();
    let flat = if needs_surface && !in_tiles {
        if deferred_flat {
            if !surface_keeps {
                touch_active_subtree(node, renderer);
            }
            // As in the flat renderer, a current G does not need P to be
            // allocated or recorded merely to discover its source extent.
            Some(if surface_keeps {
                own_with_ink(&picture)
            } else {
                overflowing(node, &picture)
            })
        } else {
            build_flat_surface(node, &picture, renderer, surface_keeps, false)
        }
    } else {
        None
    };
    let hit_box = if flattens && picture.crop.is_none() && !picture.effects.has_corners() {
        let member_region = if surface_keeps {
            picture.geometry.cache_bounds
        } else {
            overflowing_without_ink(node, &picture)
        };
        if contains(picture.geometry.cache_bounds, member_region) {
            picture.content
        } else {
            picture.content.union(&member_region)
        }
    } else {
        picture.content
    };
    let (shown, bounds, content) = match flat {
        Some(region) => {
            // What of the members or outer/text shadows overflows it shows too,
            // unless a morph's crop or outer rounded corners clip to the
            // layer's own box.
            let content = if picture.crop.is_none()
                && (shadow_expands_surface(&picture)
                    || (!picture.effects.has_corners()
                        && !contains(picture.geometry.cache_bounds, region)))
            {
                picture.content.union(&region)
            } else {
                picture.content
            };
            (node.surface(), region, content)
        }
        None => (own.clone(), picture.geometry.cache_bounds, picture.content),
    };
    // Through its CSS filter, before projection (a filtered layer is a
    // plane of its parent's context still, its own members flattened into
    // it): the plane shows its filtered picture, over the filter's extent,
    // its corners already cut; hit as its original rounded box. A planning pass
    // filters nothing.
    let warp_content = picture.composite.warp_frame(picture.content);
    let mut corners_cut = corners_in_surface(&picture);
    let mut hit = corners_cut.then_some(hit_box);
    let mut empty = false;
    // In tiles: filtered in chunks as a layer drawn flat is
    // (`filtered_chunks`), each chunk a piece of the plane.
    let mut chunked = None;
    let filter_members: &[Rc<Node>] = if surface_keeps { &[] } else { &members };
    let run_chunks = |renderer: &mut R,
                      hit: &mut Option<Rectangle>,
                      corners_cut: &mut bool,
                      empty: &mut bool,
                      chunked: &mut Option<Chunks>| {
        match filtered_chunks(
            node,
            &picture,
            renderer,
            &placed.clone().warp(picture.composite.warp),
            viewport,
            filter_members,
        ) {
            Ok(chunks) => {
                *hit = Some(hit_box);
                *corners_cut = true;
                *chunked = Some(chunks);
                note_for_glass(node, renderer, to_plane, &own);
            }
            // Planned, or nothing of it in view.
            Err(true) => *empty = true,
            // Not representable (logged): unfiltered fallback.
            Err(false) => {}
        }
    };
    let (shown, bounds, content) = if filtered && in_tiles {
        run_chunks(
            renderer,
            &mut hit,
            &mut corners_cut,
            &mut empty,
            &mut chunked,
        );
        (shown, bounds, content)
    } else if !filtered || planning() {
        (shown, bounds, content)
    } else if node.lifecycle_state.strategy.get() == Strategy::Live {
        // (A filter forces a texture: not reached.)
        let _ = refuse(node, "a filtered plane of a 3D context drawn live");
        (shown, bounds, content)
    } else {
        let demand = output_demand(
            &placed.clone().warp(picture.composite.warp),
            viewport,
            bounds,
            picture.geometry.texture_scale,
        );
        if demand == OutputDemand::Empty {
            empty = true;
            (shown, bounds, content)
        } else if is_sparse_disconnected(&picture, bounds) {
            run_chunks(
                renderer,
                &mut hit,
                &mut corners_cut,
                &mut empty,
                &mut chunked,
            );
            (shown, bounds, content)
        } else {
            match plan_filtered(node, &picture, renderer, &shown, bounds, content) {
                Ok(planned) => {
                    let glass = renderer.note_flattened(&own, Some(&planned.filtered));
                    match filter_demand_decision(node, renderer, &planned, demand, glass) {
                        FilterDemand::Empty => {
                            empty = true;
                            (shown, bounds, content)
                        }
                        FilterDemand::Windowed => {
                            run_chunks(
                                renderer,
                                &mut hit,
                                &mut corners_cut,
                                &mut empty,
                                &mut chunked,
                            );
                            (shown, bounds, content)
                        }
                        FilterDemand::Full => {
                            match run_planned(node, &picture, renderer, &shown, planned, &mut |r| {
                                !deferred_flat
                                    || build_flat_surface(node, &picture, r, surface_keeps, false)
                                        .is_some()
                            }) {
                                Filtered::Done { filtered, bounds } => {
                                    hit = Some(hit_box);
                                    corners_cut = true;
                                    (filtered, bounds, bounds)
                                }
                                Filtered::Nothing => {
                                    // The filter's output is empty: no plane to show.
                                    empty = true;
                                    (shown, bounds, content)
                                }
                                Filtered::PastOneTexture | Filtered::Unprepared => {
                                    run_chunks(
                                        renderer,
                                        &mut hit,
                                        &mut corners_cut,
                                        &mut empty,
                                        &mut chunked,
                                    );
                                    (shown, bounds, content)
                                }
                                Filtered::Failed => (shown, bounds, content),
                            }
                        }
                    }
                }
                Err(Filtered::Nothing) => {
                    empty = true;
                    (shown, bounds, content)
                }
                Err(Filtered::PastOneTexture | Filtered::Unprepared) => {
                    run_chunks(
                        renderer,
                        &mut hit,
                        &mut corners_cut,
                        &mut empty,
                        &mut chunked,
                    );
                    (shown, bounds, content)
                }
                Err(Filtered::Failed | Filtered::Done { .. }) => (shown, bounds, content),
            }
        }
    };
    let shows_own = shown.id() == own.id();
    // A context's planes are composited by `draw_context`, which notes no
    // placement: what glass over this layer reads, and where it lies, are
    // noted here (else a placement from an earlier, 2D frame would stand).
    if !tiled && chunked.is_none() && !planning() {
        let _ = renderer.note_flattened(&own, (!shows_own).then_some(&shown));
        renderer.note_placed(&shown, bounds, Transform::from(to_plane));
    }
    // The picture is the recorded texture, including its reconstruction
    // gutter. Cutting it again at the layout box multiplies partial-edge
    // coverage already recorded there and differs from the flat composite.
    let mut plane = ContextPlane::new(shown, bounds, bounds, to_plane);
    if renderer.reader_derived(&plane.cache) {
        plane.snapshot = renderer.reader_sampling(&plane.cache);
    }
    plane.sample_family = crate::sampling::fresh_family();
    if flat.is_some() && !filtered {
        plane.sample_grid = Some(recorded_grid(
            picture.geometry.cache_bounds.position(),
            bounds.position(),
            picture.geometry.texture_scale,
        ));
    }
    // Judged here when its back is judged in a flat ancestor's plane: the
    // matrix it is drawn under has lost the depth that judgement needs.
    plane.backface = if facing.is_some() {
        iced_animate::transform::scene::BackfaceVisibility::Visible
    } else {
        picture.backface
    };
    plane.opacity = picture.composite.opacity.clamp(0.0, 1.0);
    if !picture.effects.blend.is_normal() {
        plane.op = crate::glass_graph::RunOp::Blend {
            mode: picture.effects.blend,
        };
    }
    plane.corners = if corners_cut {
        iced_animate::Corners::ZERO
    } else {
        picture.composite.corners
    };
    if crate::geometry::rounds(plane.corners.radii()) {
        plane.shape = Some(content);
    }
    if let Some(source) = hit {
        plane.hit_radii =
            crate::geometry::clamp_corners(source.size(), picture.composite.corners.radii());
    }
    plane.hit = hit.or(Some(hit_box));
    plane.filter = picture.composite.quality;
    if warped {
        if renderer.backend() == crate::Backend::TinySkia {
            let Some(fallback) = picture.composite.warp.affine_transform(warp_content) else {
                return;
            };
            plane.transform = plane.transform * Matrix3d::from(Affine::from(fallback));
        } else {
            plane.warp = Some(crate::warp::SampleWarp {
                warp: picture.composite.warp,
                content: warp_content,
                corners: plane.corners,
                reader: None,
            });
            plane.corners = iced_animate::Corners::ZERO;
            plane.shape = None;
        }
    }
    // Ordered by its plane-defining ancestor's plane when its own
    // step is in-plane; else it defines its own.
    plane.support = supports.first().map(|(_, support)| *support);
    plane.nested_order = supports.iter().skip(1).copied().collect();
    // A morph shows only its frame. `None` is "no clip": a frame wholly
    // behind the eye, or one its clip does not meet, shows nothing of the
    // plane (its members, kept in 3D, are still collected below).
    let shows = match picture.crop {
        None => {
            plane.clip = clip.cloned();
            true
        }
        Some(crop) => {
            let frame = ClipPolygon::mapped_rect(plane.transform.flatten(), crop);
            let cut = match (clip.cloned(), frame) {
                (_, None) => None,
                (Some(a), Some(b)) => a.intersect(&b),
                (None, Some(b)) => Some(b),
            };
            let cut = ClipPolygon::reuse(cut, &node.lifecycle_state.clips[1]);
            plane.clip.clone_from(&cut);
            cut.is_some()
        }
    };
    // A plane per tile, coplanar, in the plane's own order: the tiles of its
    // flattened surface, or of its own plane.
    let pieces = match (in_tiles && chunked.is_none() && !empty, needs_surface) {
        (true, true) => Some(surface_tiles(
            node,
            &picture,
            renderer,
            &placed.warp(picture.composite.warp),
            viewport,
            surface_keeps,
            crate::warp::Warp::None,
        )),
        (true, false) => {
            let composite = Composite::new(plane.filter)
                .transform(Transform::from(plane.transform))
                .warp(picture.composite.warp)
                .clip(plane.clip.clone());
            let shown = tiles(node, &picture, renderer, &composite, viewport);
            Some((shown, addressed(node, &picture)))
        }
        (false, _) => None,
    };
    if shows && !empty && !culled {
        match node.lifecycle_state.strategy.get() {
            _ if chunked.is_some() => {
                let chunks = chunked.take().expect("checked");
                plane.snapshot = chunks.reader_sampling(renderer);
                for chunk in chunks.parts {
                    let mut piece = plane.clone();
                    piece.set_source(chunk.texture);
                    piece.bounds = chunk.bounds;
                    piece.shape = Some(chunks.whole);
                    piece.window = Some((chunks.whole, chunks.scale));
                    piece.sample_owned = Some(chunk.edges);
                    piece.content = owned_rect(chunk.edges, chunks.whole);
                    planes.push(piece);
                    ids.push(own.id());
                }
            }
            _ if in_tiles => {
                let (pieces, grid) = pieces.unwrap_or_else(|| (Vec::new(), picture.clone()));
                if !needs_surface {
                    plane.snapshot = reader_tile_sampling(&grid, renderer, &pieces);
                }
                // A flattened group's overflow or outer/text shadows show too,
                // unless a morph's crop or outer rounded corners clip to the
                // layer's own box.
                let shown = if picture.crop.is_none()
                    && (shadow_expands_surface(&picture)
                        || (!picture.effects.has_corners()
                            && !contains(
                                picture.geometry.cache_bounds,
                                grid.geometry.cache_bounds,
                            ))) {
                    plane.content.union(&grid.geometry.cache_bounds)
                } else {
                    plane.content
                };
                for (texture, tile) in pieces {
                    // The part the tile owns is its plane: the pieces of a layer
                    // tile it exactly, and its gutter is only sampled.
                    let Some(content) = tile.owned.intersection(&shown) else {
                        continue;
                    };
                    let mut piece = plane.clone();
                    piece.set_source(texture);
                    piece.bounds = tile.texture;
                    piece.shape = Some(shown);
                    piece.window = Some((grid.geometry.cache_bounds, tile.scale));
                    piece.sample_owned = Some(tile.edges);
                    if needs_surface && !filtered {
                        let origin = grid
                            .grown_from
                            .map_or(grid.geometry.cache_bounds.position(), |extent| {
                                extent.position()
                            });
                        piece.sample_grid =
                            Some(recorded_grid(origin, tile.texture.position(), tile.scale));
                    }
                    piece.content = content;
                    planes.push(piece);
                    ids.push(own.id());
                }
            }
            Strategy::Live if shows_own => {
                if record_list(node, &picture, renderer) {
                    planes.push(plane);
                    ids.push(own.id());
                }
            }
            _ => {
                planes.push(plane);
                ids.push(own.id());
            }
        }
    }
    if !flattens && (keeps || !culled) {
        for member in &members {
            let Some(place) = place_member(
                &picture,
                keeps,
                to_current,
                frame,
                &order,
                &supports,
                facing,
                clip,
                member.attachment.get(),
                member,
            ) else {
                continue;
            };
            let member_clip = ClipPolygon::reuse(place.clip, &member.lifecycle_state.clips[0]);
            collect(
                member,
                renderer,
                Some(place.to_member),
                place.frame,
                place.facing,
                &place.order,
                member_clip.as_ref(),
                false,
                viewport,
                planes,
                ids,
            );
        }
    }
    if run_isolated && planes.len() > start_planes {
        let iso_id = crate::glass_graph::fresh_isolation_id();
        for plane in &mut planes[start_planes..] {
            plane.isolation.insert(0, iso_id);
        }
    }
}

/// Where a member of a layer goes in its context.
struct MemberPlace {
    /// From the member's parent's layout space to the current space.
    to_member: Matrix3d,
    frame: Matrix3d,
    order: Vec<ContextOrder>,
    /// The clips of every ancestor, its attachment's included, in the
    /// current space.
    clip: Option<ClipPolygon>,
    /// See [`collect`]'s `facing`.
    facing: Option<Matrix3d>,
}

/// Places a member of the layer `picture` shows: `None` when its
/// attachment's clips leave nothing of it.
///
/// A clipping box between a `preserve-3d` layer and its member is a
/// grouping property in CSS: the member is flattened into the layer's plane,
/// as a member of a flat layer is, rather than kept in depth and cut by a
/// clip that lies at another depth. Only a clip that cuts the member, as drawn flat
/// in the parent's layout space, counts: iced opens layers that cut nothing
/// (`Stack` draws each child after the first in one the size of its
/// viewport), and those must not flatten what they hold.
#[allow(clippy::too_many_arguments)]
fn place_member(
    picture: &Picture,
    keeps: bool,
    to_current: Option<Matrix3d>,
    frame: Matrix3d,
    order: &[ContextOrder],
    supports: &[(u64, Matrix3d)],
    facing: Option<Matrix3d>,
    clip: Option<&ClipPolygon>,
    attachment: super::Attachment,
    member: &Node,
) -> Option<MemberPlace> {
    let keeps = keeps
        && attachment
            .clip
            .is_none_or(|clip| holds(clip, picture.perspective, attachment.relative, member));
    let carried = then(to_current, picture.children)
        * if keeps {
            Matrix3d::IDENTITY
        } else {
            Matrix3d::IDENTITY.flattened()
        };
    let clip = match (clip.cloned(), attachment.clip) {
        (outer, None) => outer,
        (outer, Some(rect)) => {
            let own = ClipPolygon::mapped_rect(carried.flatten(), rect)?;
            match outer {
                Some(outer) => Some(outer.intersect(&own)?),
                None => Some(own),
            }
        }
    };
    let steps = [
        picture.children,
        picture.perspective.unwrap_or(Matrix3d::IDENTITY),
        matrix_of(attachment.relative),
    ];
    let to_member = carried * steps[1] * steps[2];
    // The member's frame stays this one's while every step to it is
    // in-plane (a perspective maps `z = 0` onto itself).
    let member_frame = crate::context::support_through(frame, &steps).unwrap_or(to_member);
    let member_order = order
        .iter()
        .zip(supports)
        .map(|(o, (_, support))| {
            if o.flat.is_some() || !keeps {
                ContextOrder {
                    flat: Some(*support),
                    ..*o
                }
            } else {
                let map = o.map * steps[0] * steps[1] * steps[2];
                ContextOrder {
                    map,
                    frame: crate::context::support_through(o.frame, &steps).unwrap_or(map),
                    ..*o
                }
            }
        })
        .collect();
    // A member flattened into this layer's plane faces as it does in that
    // plane; one kept in depth, as the chain it is kept through.
    let facing = if keeps {
        facing.map(|f| f * steps[0] * steps[1] * steps[2])
    } else {
        Some(steps[1] * steps[2])
    };
    Some(MemberPlace {
        to_member,
        frame: member_frame,
        order: member_order,
        clip,
        facing,
    })
}

/// Whether `clip`, in the parent's layout space, holds all of `member` as
/// drawn flat there (its content through its own map, its relative offset
/// and the parent's perspective, `z` dropped), to within a thousandth of a
/// unit: then it cuts nothing of it. A member with nothing to draw, or no
/// finite extent, is held.
fn holds(
    clip: Rectangle,
    perspective: Option<Matrix3d>,
    relative: Transformation,
    member: &Node,
) -> bool {
    const SLACK: f32 = 1e-3;
    let Some(picture) = member.picture.get() else {
        return true;
    };
    let map = then(perspective, matrix_of(relative)) * picture.composite.transform.to_matrix();
    let rect = picture.effects.ink_outset().expand_rect(picture.content);
    let Some(drawn) = map.flatten().map_bounds(rect) else {
        return true;
    };
    clip.x <= drawn.x + SLACK
        && clip.y <= drawn.y + SLACK
        && clip.x + clip.width >= drawn.x + drawn.width - SLACK
        && clip.y + clip.height >= drawn.y + drawn.height - SLACK
}

/// Whether a layer with `backface-visibility: hidden` shows its back, and so
/// is culled with whatever is flattened into it. `facing` is the map its
/// back is judged under up to its own transform (see [`collect`]); `None`
/// judges its whole placement `to_plane`.
fn is_culled(picture: &Picture, to_plane: Matrix3d, facing: Option<Matrix3d>) -> bool {
    picture.backface == iced_animate::transform::scene::BackfaceVisibility::Hidden
        && !facing
            .map_or(to_plane, |f| f * picture.composite.transform.to_matrix())
            .is_front_facing()
}

/// Whether `build_flat_surface` fits its surface — the layer's extent and,
/// unless it keeps its members in 3D, what of them overflows it — in one
/// texture.
pub(super) fn flat_surface_fits<R: SnapshotRenderer>(
    node: &Node,
    picture: &Picture,
    renderer: &R,
    keeps: bool,
) -> bool {
    let grown = if keeps {
        own_with_ink(picture)
    } else {
        overflowing(node, picture)
    };
    let scale = picture.geometry.texture_scale;
    renderer.fits(Size::new(
        (grown.width * scale).round().max(1.0) as u32,
        (grown.height * scale).round().max(1.0) as u32,
    ))
}

/// The surface of a flat plane inside a context: its own texture, warped as
/// composited, with its members composited flat over it, in its layout
/// space. Returns whether there is one. (A tiled layer's is in tiles: see
/// [`surface_tiles`].)
pub(super) fn build_flat_surface<R: SnapshotRenderer>(
    node: &Rc<Node>,
    picture: &Picture,
    renderer: &mut R,
    keeps: bool,
    for_glass: bool,
) -> Option<Rectangle> {
    let geometry = picture.geometry;
    let extent = geometry.cache_bounds;
    let scale = geometry.texture_scale;
    // Its extent (plus own ink outset) and what of its members overflows it
    // (overflow is visible); members kept in 3D are planes of their own, not
    // part of it.
    let grown = if keeps {
        own_with_ink(picture)
    } else {
        overflowing(node, picture)
    };
    let grown_physical = Size::new(
        (grown.width * scale).round().max(1.0) as u32,
        (grown.height * scale).round().max(1.0) as u32,
    );
    // Past one texture: for a plane, none (it is drawn in surface tiles);
    // for glass, which reads one texture, its own extent.
    let (region, physical) = if renderer.fits(grown_physical) {
        (grown, grown_physical)
    } else if for_glass {
        (extent, geometry.physical)
    } else {
        return None;
    };
    let draw_own = |r: &mut R, flat: Composite| {
        let own = node.own.borrow().clone();
        // This is the genuine unwarped P store. The final plane applies
        // the outer warp after members and the authored CSS filter.
        r.draw_cached_in_viewport(&own, extent, geometry.content_bounds, region, flat);
    };
    if planning() {
        draw_own(renderer, Composite::new(FilterQuality::Bilinear));
        if !keeps {
            render_members(node, renderer, None, picture.perspective, None, region);
        }
        return renderer.fits(physical).then_some(region);
    }
    let version = node.filtered_version();
    let evidence = surface_evidence(node, keeps, false, None);
    if node.surface_state.built.get() != version
        || node.surface_state.evidence.borrow().as_ref() != Some(&evidence)
        || node.surface_state.region.get() != region
        || node.surface_state.keeps.get() != Some(keeps)
        || node.surface_state.has_backdrop.get()
    {
        node.surface().invalidate();
    }
    // A live layer may hold its content only as a display list: into its
    // texture first, which the surface copies — only when the surface is
    // recorded, so that an unchanged surface leaves that texture unused
    // (and freed) rather than recording it again (`kept`).
    let mut kept = true;
    // A window of the layer's texel grid from its corner. Its
    // owner (a 3D context's plane, glass) knows no one composite: placed
    // where it was last composited.
    let record = record_at(
        renderer,
        &node.surface(),
        physical,
        scale,
        extent.position(),
        region.position(),
        None,
        |r| {
            if node.lifecycle_state.strategy.get() == Strategy::Live
                && !record_list(node, picture, r)
            {
                kept = false;
                return;
            }
            draw_surface_layers(node, picture, r, region, keeps, None, version, &draw_own);
        },
    );
    if !kept {
        node.surface().invalidate();
        return None;
    }
    node.surface_state.built.set(version);
    *node.surface_state.evidence.borrow_mut() = Some(surface_evidence(node, keeps, false, None));
    node.surface_state.in_tiles.set(false);
    node.surface_state.region.set(region);
    node.surface_state.keeps.set(Some(keeps));
    node.surface_state.has_backdrop.set(false);
    if matches!(record, Record::Fresh) {
        crate::diagnostics::add(|local| &local.group_surface_records, 1);
    } else if matches!(record, Record::Reused) && !keeps {
        touch_active_subtree(node, renderer);
    }
    (!matches!(record, Record::Uncacheable)).then_some(region)
}

/// Populates `node.context` with logical hit-testing planes and per-layer
/// capture metadata in `node`'s own local/parent space (un-offset by outer
/// flat transforms and un-sliced by per-tile surface bounds).
pub(super) fn update_last_context(
    node: &Rc<Node>,
    backend: crate::Backend,
    scale: f32,
    budget_slot: Option<crate::context::BudgetSlot>,
) {
    let parent_perspective = node
        .parent()
        .and_then(|parent| parent.picture.get())
        .and_then(|parent_pic| {
            (!parent_pic.preserves)
                .then_some(parent_pic.perspective)
                .flatten()
        });
    let mut initial = parent_perspective.map(|persp| {
        let rel = node.attachment.get().relative;
        if rel == Transformation::IDENTITY {
            persp
        } else {
            matrix_of(rel.inverse()) * persp * matrix_of(rel)
        }
    });
    let carried = node.lifecycle_state.carried.get();
    if carried != Vector::ZERO {
        let uncarry = Matrix3d::with_translation(-carried.x, -carried.y, 0.0);
        initial = Some(initial.map_or(uncarry, |m| m * uncarry));
    }
    let mut planes = Vec::new();
    let mut captures = std::collections::HashMap::new();
    collect_hit_planes(
        node,
        backend,
        initial,
        initial.unwrap_or(Matrix3d::IDENTITY),
        None,
        &[],
        None,
        true,
        &mut planes,
        &mut captures,
    );
    node.context_state
        .context
        .borrow_mut()
        .get_or_insert_with(Default::default)
        .update_hit_planes(scale, planes, captures, budget_slot);
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn collect_hit_planes(
    node: &Rc<Node>,
    backend: crate::Backend,
    to_current: Option<Matrix3d>,
    frame: Matrix3d,
    facing: Option<Matrix3d>,
    order: &[ContextOrder],
    clip: Option<&ClipPolygon>,
    root: bool,
    planes: &mut Vec<crate::context::HitPlane>,
    captures: &mut std::collections::HashMap<TextureCacheId, crate::context::CapturePlane>,
) {
    let Some(picture) = node.picture.get() else {
        return;
    };
    if picture.hidden {
        return;
    }
    let own_id = node.own.borrow().id();
    let members = node.members.borrow().clone();
    let keeps = root || picture.preserves;
    let warped = picture.composite.warp.is_live();
    let to_plane = then(to_current, picture.composite.transform.to_matrix());
    let culled = is_culled(&picture, to_plane, facing);
    let blend_isolated = !picture.grouped
        && !isolates_backdrop_reads(node, &picture)
        && isolates_blend_reads(node, &picture);
    let run_isolated = !members.is_empty() && blend_isolated && has_root_backdrop_descendant(node);
    let flattens = !members.is_empty()
        && (picture.grouped
            || isolates_backdrop_reads(node, &picture)
            || (blend_isolated && !run_isolated));
    let mut order = order.to_vec();
    if root || (keeps && order.last().is_some_and(|o| o.flat.is_some())) {
        let map = own_depth(to_current).unwrap_or(Matrix3d::IDENTITY);
        order.push(ContextOrder {
            scope: node.id.raw(),
            map,
            frame: if root { frame } else { map },
            flat: None,
        });
    }
    let supports: Vec<_> = order
        .iter()
        .map(|o| {
            let own_step = picture.composite.transform.to_matrix();
            (
                o.scope,
                o.flat.unwrap_or_else(|| {
                    crate::context::support_through(o.frame, &[own_step])
                        .unwrap_or(o.map * own_step)
                }),
            )
        })
        .collect();

    let (bounds, content) = if flattens {
        let region = if keeps {
            picture.geometry.cache_bounds
        } else {
            overflowing_without_ink(node, &picture)
        };
        let content = if picture.crop.is_none()
            && !picture.effects.has_corners()
            && !contains(picture.geometry.cache_bounds, region)
        {
            picture.content.union(&region)
        } else {
            picture.content
        };
        (region, content)
    } else {
        (picture.geometry.cache_bounds, picture.content)
    };

    let corners_in_source = if picture.crop.is_none() {
        picture.effects.rounds_corners_before_warp()
    } else {
        !picture.effects.filter.is_identity()
            || (picture.effects.has_text_shadow() && !surface_runs_text_shadow(&picture))
    };
    let warp_content = picture.composite.warp_frame(picture.content);
    let mut transform = to_plane;
    let mut corners = if corners_in_source {
        iced_animate::Corners::ZERO
    } else {
        picture.composite.corners
    };
    let mut shape = crate::geometry::rounds(corners.radii()).then_some(content);
    let hit_radii = if corners_in_source {
        crate::geometry::clamp_corners(content.size(), picture.composite.corners.radii())
    } else {
        [[0.0; 2]; 4]
    };
    let mut warp = None;
    let mut valid_warp = true;
    if warped {
        if backend == crate::Backend::TinySkia {
            if let Some(fallback) = picture.composite.warp.affine_transform(warp_content) {
                transform = transform * Matrix3d::from(Affine::from(fallback));
            } else {
                valid_warp = false;
            }
        } else {
            warp = Some(crate::warp::SampleWarp {
                warp: picture.composite.warp,
                content: warp_content,
                corners,
                reader: None,
            });
            corners = iced_animate::Corners::ZERO;
            shape = None;
        }
    }

    if valid_warp {
        captures.insert(own_id, crate::context::CapturePlane { transform, warp });
    }

    let (plane_clip, shows) = match picture.crop {
        None => (clip.cloned(), true),
        Some(crop) => {
            let frame_poly = ClipPolygon::mapped_rect(transform.flatten(), crop);
            let cut = match (clip.cloned(), frame_poly) {
                (_, None) => None,
                (Some(a), Some(b)) => a.intersect(&b),
                (None, Some(b)) => Some(b),
            };
            let visible = cut.is_some();
            (cut, visible)
        }
    };

    if shows && valid_warp && !culled {
        planes.push(crate::context::HitPlane {
            owner: own_id,
            bounds,
            content: bounds,
            transform,
            backface: if facing.is_some() {
                iced_animate::transform::scene::BackfaceVisibility::Visible
            } else {
                picture.backface
            },
            corners,
            clip: plane_clip,
            shape,
            warp,
            hit: Some(content),
            hit_radii,
            clip_path: picture.effects.has_clip_path().then(|| {
                (
                    picture.effects.clip_path.clone(),
                    picture.geometry.content_bounds,
                )
            }),
            support: supports.first().map(|(_, support)| *support),
            nested_order: supports.iter().skip(1).copied().collect(),
            block: 0,
        });
    }

    if flattens || (culled && !keeps) {
        return;
    }
    for member in &members {
        let Some(place) = place_member(
            &picture,
            keeps,
            to_current,
            frame,
            &order,
            &supports,
            facing,
            clip,
            member.attachment.get(),
            member,
        ) else {
            continue;
        };
        collect_hit_planes(
            member,
            backend,
            Some(place.to_member),
            place.frame,
            place.facing,
            &place.order,
            place.clip.as_ref(),
            false,
            planes,
            captures,
        );
    }
}

/// The plane of a context drawn under `point` (in the context's own
/// local/parent space), and the point of that plane's box there: the
/// plane whose footprint holds the point and which is front-most there, by the
/// drawing's own geometry and per-point depth (`context::LastContext::hit`).
pub(crate) fn context_hit(node: &Node, point: Point) -> Option<(TextureCacheId, Point)> {
    node.context_state.context.borrow().as_ref()?.hit(point)
}

/// Continue a captured gesture in its plane's current coordinate system,
/// including the extension of that plane beyond its painted footprint.
pub(crate) fn captured_point(node: &Node, owner: TextureCacheId, point: Point) -> Option<Point> {
    node.context_state
        .context
        .borrow()
        .as_ref()?
        .captured_point(owner, point)
}

/// Logical capture transform metadata for `owner` inside the 3D context rooted
/// at `node`.
pub(crate) fn context_capture_plane(
    node: &Node,
    owner: TextureCacheId,
) -> Option<crate::context::CapturePlane> {
    node.context_state
        .context
        .borrow()
        .as_ref()?
        .capture_plane(owner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TextureCache;
    use crate::warp::{Genie, GenieShape, SampleWarp, Warp};

    /// A warped plane is measured by the area it draws (`bounds`, where a
    /// genie may bulge), not by its unwarped content.
    #[test]
    fn a_warped_plane_extends_the_context_by_what_it_draws() {
        let bounds = Rectangle::new(Point::new(0.0, 0.0), Size::new(200.0, 100.0));
        let content = Rectangle::new(Point::new(50.0, 25.0), Size::new(100.0, 50.0));
        let mut plane = ContextPlane::new(TextureCache::new(), bounds, content, Matrix3d::IDENTITY);
        let viewport = Rectangle::new(Point::new(0.0, 0.0), Size::new(400.0, 400.0));
        // Exact: CPU arithmetic on whole pixels.
        assert_eq!(context_extent(&[plane.clone()], viewport), Some(content));
        plane.warp = Some(SampleWarp {
            warp: Warp::Genie(Genie::new(0.5, GenieShape::default())),
            content,
            corners: iced_animate::Corners::ZERO,
            reader: None,
        });
        assert_eq!(context_extent(&[plane], viewport), Some(bounds));
    }

    #[test]
    fn r4_context_filter_outputs_clears_warp_corners() {
        let bounds = Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 100.0));
        let mut plane = ContextPlane::new(TextureCache::new(), bounds, bounds, Matrix3d::IDENTITY);
        plane.warp = Some(SampleWarp {
            warp: Warp::Genie(Genie::new(0.5, GenieShape::default())),
            content: bounds,
            corners: iced_animate::Corners::from(16.0),
            reader: None,
        });
        let part_rect = crate::effect::TexelRect::new(-10, -10, 120, 120);
        let output_bounds = Rectangle::new(Point::new(-10.0, -10.0), Size::new(130.0, 130.0));
        let planned = BoundedGroupFilter {
            source_bounds: bounds,
            output_bounds,
            output_content: bounds,
            parts: vec![crate::node::render::BoundedGroupFilterPart {
                job: crate::effect::FilterJob::new(
                    crate::effect::plan(&iced_animate::filter::FilterList::none(), 1.0),
                    (-10, -10),
                    Size::new(130, 130),
                    1.0,
                    None,
                ),
                source_bounds: bounds,
                output: part_rect,
                owned: part_rect,
                region_index: 0,
                region_bounds: output_bounds,
                streamed: false,
            }],
        };
        let outputs = context_filter_outputs(&plane, &planned, bounds, 1.0);
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].corners, iced_animate::Corners::ZERO);
        let warp = outputs[0].warp.expect("output retains live warp");
        assert_eq!(
            warp.corners,
            iced_animate::Corners::ZERO,
            "context_filter_outputs must clear warp.corners so G is not double-clipped after CornerMask"
        );
    }
}
