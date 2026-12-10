//! Real-GPU (`wgpu`) compositing test suite (`compositing::gpu::*`), run under
//! both default gamma-correct linear blending (`--all-features`) and
//! `--features iced_wgpu/web-colors`.
//!
//! Every test is `#[ignore = "needs a GPU adapter"]` and acquires a device
//! permit through `luminate_testkit::gpu`.

use super::blend::{
    assert_all_16_blend_modes, assert_animated_blend_mode_discrete_switch,
    assert_blend_interactions, assert_blended_overflow_cut_no_seam,
    assert_i1_iso_stack_backdrop_root_knockout_and_clear,
    assert_i2_mid_scope_frosted_preserves_isolation,
    assert_i3_run_isolated_with_shadows_tiled_and_3d,
    assert_i5_tiled_isolate_keeps_toggle_invalidates_tiles, assert_isolation_semantics,
    assert_isolation_with_blend_and_root_backdrop,
    assert_w3c_backdrop_filter_source_over_semantics,
};
use super::clip_path::{
    assert_abutting_and_overlapping_clip_path_pixels, assert_animated_clip_path,
    assert_chunked_clipped_layer, assert_clip_path_shapes,
    assert_clip_path_with_genie_and_named_backdrop, assert_degenerate_empty_clip_paths,
};
use super::interactions::{
    assert_c2_opacity_zero_filter_root_backdrop_clip_and_mask,
    assert_c3_oversized_root_backdrop_clip_and_mask,
    assert_c5_named_source_with_backdrop_filter_and_clip_or_mask,
    assert_c7_genie_multipart_post_filter_root_backdrop_clip_no_edge_overreplace,
    assert_clip_mask_interactions, assert_full_cross_feature_matrix,
};
use super::mask::{
    assert_chunked_masked_layer, assert_mask_clip_border_box_vs_no_clip,
    assert_mask_composite_and_none_source, assert_mask_sizing_repeat_and_position,
    assert_mask_sources_and_modes, assert_mask_with_genie_and_named_backdrop,
};

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_all_16_blend_modes_match_w3c_reference() {
    assert_all_16_blend_modes(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_isolation_auto_vs_isolate_and_backdrop_root() {
    assert_isolation_semantics(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_animated_blend_mode_discrete_switch() {
    assert_animated_blend_mode_discrete_switch(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_blend_interactions_including_tiling_genie_text_shadow_and_3d() {
    assert_blend_interactions(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_clip_path_shapes_degenerate_and_animated() {
    assert_clip_path_shapes(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_degenerate_empty_clip_paths(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_animated_clip_path(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_clip_path_chunked_genie_and_named_backdrop() {
    assert_chunked_clipped_layer(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_clip_path_with_genie_and_named_backdrop(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_clip_path_abutting_and_overlapping_no_seams_or_phantom_bars() {
    assert_abutting_and_overlapping_clip_path_pixels(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_mask_sources_modes_sizing_repeat_clip_and_composite() {
    assert_mask_sources_and_modes(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_mask_sizing_repeat_and_position(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_mask_clip_border_box_vs_no_clip(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_mask_composite_and_none_source(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_mask_chunked_genie_and_named_backdrop() {
    assert_chunked_masked_layer(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_mask_with_genie_and_named_backdrop(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_cross_feature_interaction_matrix() {
    assert_clip_mask_interactions(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_full_cross_feature_matrix(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_isolation_with_blend_and_root_backdrop() {
    assert_isolation_with_blend_and_root_backdrop(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_blended_overflow_cut_no_seam() {
    assert_blended_overflow_cut_no_seam(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_c2_opacity_zero_filter_root_backdrop_clip_and_mask() {
    assert_c2_opacity_zero_filter_root_backdrop_clip_and_mask(
        luminate_testkit::gpu::wgpu_default,
        "wgpu",
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_c3_oversized_root_backdrop_clip_and_mask() {
    assert_c3_oversized_root_backdrop_clip_and_mask(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_c5_named_source_with_backdrop_filter_and_clip_or_mask() {
    assert_c5_named_source_with_backdrop_filter_and_clip_or_mask(
        luminate_testkit::gpu::wgpu_default,
        "wgpu",
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_c7_genie_multipart_post_filter_root_backdrop_clip_no_edge_overreplace() {
    assert_c7_genie_multipart_post_filter_root_backdrop_clip_no_edge_overreplace(
        luminate_testkit::gpu::wgpu_default,
        "wgpu",
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_i1_iso_stack_backdrop_root_knockout_and_clear() {
    assert_i1_iso_stack_backdrop_root_knockout_and_clear(
        luminate_testkit::gpu::wgpu_default,
        "wgpu",
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_i2_mid_scope_frosted_preserves_isolation() {
    assert_i2_mid_scope_frosted_preserves_isolation(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_i3_run_isolated_with_shadows_tiled_and_3d() {
    assert_i3_run_isolated_with_shadows_tiled_and_3d(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_i5_tiled_isolate_keeps_toggle_invalidates_tiles() {
    assert_i5_tiled_isolate_keeps_toggle_invalidates_tiles(
        luminate_testkit::gpu::wgpu_default,
        "wgpu",
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_w3c_backdrop_filter_source_over_semantics() {
    assert_w3c_backdrop_filter_source_over_semantics(luminate_testkit::gpu::wgpu_default, "wgpu");
}
