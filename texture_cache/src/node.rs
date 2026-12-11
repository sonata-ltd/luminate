//! The retained compositing scene: one [`Node`] per [`Layer`], kept in its
//! tree state, holding what the layer is drawn as and which layers are its
//! members.
//!
//! Membership, the clip and translation between a layer and each member,
//! and every member's picture are stored and updated only when something
//! changes: a layer writes its [`Picture`] when it is updated or drawn, and
//! its members and their [`Attachment`]s when its own content is drawn —
//! which happens when that content changes, or when a member inside needs
//! recording. Drawing the scene reads the nodes: no widget is visited to
//! rediscover what to draw.
//!
//! [`Layer`]: crate::Layer

mod context3d;
mod frame;
mod glass;
mod id;
mod picture;
mod render;
mod runtime;
mod snapshot;
mod tiles;
mod tree;

#[cfg(test)]
mod extent_tests;
#[cfg(test)]
mod snapshot_damage_tests;

// Internal cross-submodule items bridged through the parent `node` module.
use context3d::{context_extent, context_group_filter, find_layer, render_context};
use id::{
    hash_attachment, hash_clip_polygon, hash_context_plane, hash_entry_placement, hash_filter_list,
    hash_held, hash_opt_picture, hash_picture, hash_texel_rect,
};
use picture::{PictureCell, same_content, same_picture};
#[cfg(test)]
use render::bounded_group_filter;
use render::{
    BoundedGroupFilter, Chunks, FilterDemand, Filtered, aim, ancestor_placement_stamp,
    backdrop_path, backdrop_source_stamp, backdrop_stamp, bounded_group_filter_for, contains,
    corners_in_surface, cut_for, draw_own_plane, draw_surface_layers, empty_group_reader,
    filter_demand_decision, filtered_chunks, grid_offset, grouped_backdrops, grouped_frost,
    is_backdrop_root, is_sparse_disconnected, member_frame, overflowing, overflowing_without_ink,
    own_depth, own_with_ink, pane_from_root, plan_filtered, prefix_stamp,
    prepare_grouped_glass_read, record_at, record_list, recorded_grid, refuse, render_prefix,
    run_planned, shadow_expands_surface, surface_minified, surface_runs_text_shadow, surface_tiles,
    then, tile_generations, total_records,
};
use runtime::{
    ContextSource, RUNTIMES, Reader, ReaderSelection, Shared, context_entry, context_pieces,
    drawn_elsewhere, ensure_runtime, forget_context, forget_for_glass, is_closing, layer_entry,
    lock, matrix_of_homography, note_for_glass, note_foreign, prune_runtimes, reader_layer,
    registry_of, release_closing, resolve, shared_id, to_root, with_store_runtime_mut,
};
use snapshot::{
    Previous, Snapshot, SurfaceEvidence, backdrop_rect, demand_snapshot, has_tiled_layer,
    in_own_pixels, note_reader, owner_placement, parts_cover_demand, placed_stamp, placing,
    published_snapshot, reads_placed, snapshot_demanded_source_rects, surface_evidence,
    with_capturing,
};
use tiles::{
    device_scale, directly_reads, draw_tile, everything, everything_rect, mip,
    native_visible_tiles, note_past_exact, owned_rect, reader_tile_sampling, recorded, stretch_at,
    surface_tiles_forced, tile_composite, tiles, want, with_plan_scale,
};
use tree::{
    OutputDemand, as_last_drawn, clipped, covered, footprint, member_damage, output_demand,
    spacing, touch_active_subtree, visible_local,
};

// Test-only imports expected via `use super::*;` in `extent_tests` and `snapshot_damage_tests`.
#[cfg(test)]
#[allow(unused_imports)]
use crate::filter::FilterQuality;
#[cfg(test)]
#[allow(unused_imports)]
use crate::geometry::CompositeGeometry;
#[cfg(test)]
#[allow(unused_imports)]
use crate::record::Composite;
#[cfg(test)]
#[allow(unused_imports)]
use crate::texture_cache::TextureCache;
#[cfg(test)]
#[allow(unused_imports)]
use iced_animate::transform::scene::BackfaceVisibility;
#[cfg(test)]
#[allow(unused_imports)]
use iced_animate::transform::{Affine, Homography, Matrix3d, Transform};
#[cfg(test)]
#[allow(unused_imports)]
use iced_core::{Point, Rectangle, Size, Vector};
#[cfg(test)]
#[allow(unused_imports)]
use render::{surface_picture, window_around};
#[cfg(test)]
#[allow(unused_imports)]
use snapshot::{
    ContextSnapshotContent, Elements, Evidence, LayerSnapshotContent, PlaneContent,
    context_snapshot_content, damage_between, damage_reaches, independently_spatial,
    layer_snapshot_content, same_completed_layer,
};
#[cfg(test)]
#[allow(unused_imports)]
use tiles::{
    GUTTER_TEXELS, MAX_TILE_LEVEL, MAX_TILES, SUPERSAMPLED_LEVELS, grid, grid_rect, tile_budget,
};

// Crate-internal surface re-exported from cohesive submodules.
pub(crate) use glass::NamedSource as NamedGlassSource;
pub(crate) use runtime::{SnapshotStore, SnapshotVersion};

pub(crate) use context3d::{captured_point, context_capture_plane, context_hit};
pub(crate) use glass::{
    NamedSourceSpace, Places as GlassPlaces, collecting as glass_collecting,
    frame_boundary as canonical_glass_frame_boundary, live_source as live_glass_source,
    note_drawn as note_glass_drawn, recording as glass_recording,
    snapshot_sources as snapshot_glass_sources,
};
pub(crate) use id::{
    NodeId, fresh_generation, hash_corners, hash_effects, hash_f32, hash_f64, hash_homography,
    hash_matrix3d, hash_opt_rect, hash_point, hash_rect,
};
pub(crate) use picture::{
    Attachment, GroupOp, InkOutset, MAX_INK_OVERFLOW, Picture, Strategy, VisualEffects,
};
pub(crate) use render::{
    addressed, flattening, has_root_backdrop_descendant, isolates_backdrop_reads,
    isolates_blend_reads, matrix_of, render, render_members,
};
pub(crate) use runtime::{
    ContextPart, ReadInstance, ReaderDeclaration, Registry, ResolvedPlacement, SourceHeld,
    SourceRead, TiledSource, left_tree, release_late_closing,
};
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) use runtime::{
    Probe, closing_sources, glass_registrations, held_tiles, snapshot_counts, snapshot_probe,
    snapshot_stats, snapshot_version,
};
pub(crate) use snapshot::{
    DemandRegion, Held, Part, SNAPSHOT_GUTTER, begin_local_read_phase, demand_backdrop,
    publish_feedback, publish_late_local_reads, read_late_changed, rgba_bytes,
    snapshot_budget_bytes, to_window,
};
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) use snapshot::{
    hold_snapshot, hold_snapshot_state, snapshot_members, snapshot_retained_bytes,
};
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) use tiles::PYRAMID_BUDGET;
pub(crate) use tiles::{
    Area, AreaKey, EXACT_LEVELS, MAX_LEVEL, TILE_TEXELS, Tile, TileEntry, TileKey, area_level,
    current_plan, evict_areas, needs_plan, next_frame, plan, tile_of, tiled_past_exact,
    visible_tiles,
};
#[cfg(any(feature = "tiny-skia", feature = "wgpu"))]
pub(crate) use tree::quietly;
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) use tree::scene_epoch;
pub(crate) use tree::{Damage, Node, note_visible, release_dropped, scene_changed, visible_part};
