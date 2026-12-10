//! Real-GPU (`wgpu`) decorative stroke test suite (`decorations::gpu::*`), run
//! under both default gamma-correct linear blending (`--all-features`) and
//! `--features iced_wgpu/web-colors`.
//!
//! Every test is `#[ignore = "needs a GPU adapter"]` and acquires a device
//! permit through `luminate_testkit::gpu`.

use super::accuracy::{
    assert_adversarial_sdf_parity, assert_clip_ends_behaviour, assert_degenerate_inputs_no_panic,
    assert_empty_fractional_visible_clips, assert_ext_dash_over_16_segments,
    assert_far_coordinate_precision, assert_hairline_energy_conservation,
    assert_infinite_visible_clip, assert_steep_wavy, assert_style_cap_orientation_scale_matrix,
};
use super::scene::{
    assert_custom_widget_decoration_renderer_integration,
    assert_decoration_in_isolation_with_blend_and_root_backdrop,
    assert_decoration_in_layer_display_list_cached_and_tiled,
    assert_decoration_with_layer_effects_and_3d, assert_tier_paint_selective_invalidation_and_drop,
};

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_style_cap_orientation_scale_matrix() {
    assert_style_cap_orientation_scale_matrix(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_hairline_energy_conservation() {
    assert_hairline_energy_conservation(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_clip_ends_and_scrolling_phases() {
    assert_clip_ends_behaviour(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_ext_dash_over_16_segments() {
    assert_ext_dash_over_16_segments(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_far_coordinate_precision() {
    assert_far_coordinate_precision(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_steep_wavy_and_degenerate_inputs() {
    assert_steep_wavy(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_degenerate_inputs_no_panic(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_layer_display_list_cached_and_tiled() {
    assert_decoration_in_layer_display_list_cached_and_tiled(
        luminate_testkit::gpu::wgpu_default,
        "wgpu",
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_layer_invalidation_and_drop() {
    assert_tier_paint_selective_invalidation_and_drop(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_isolation_blend_and_root_backdrop() {
    assert_decoration_in_isolation_with_blend_and_root_backdrop(
        luminate_testkit::gpu::wgpu_default,
        "wgpu",
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_layer_effects_preserve3d_and_named_backdrop() {
    assert_decoration_with_layer_effects_and_3d(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_custom_widget_decoration_renderer_integration() {
    assert_custom_widget_decoration_renderer_integration(
        luminate_testkit::gpu::wgpu_default,
        "wgpu",
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_adversarial_sdf_parity() {
    assert_adversarial_sdf_parity(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_infinite_visible_clip() {
    assert_infinite_visible_clip(luminate_testkit::gpu::wgpu_default, "wgpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_empty_fractional_visible_clips() {
    assert_empty_fractional_visible_clips(luminate_testkit::gpu::wgpu_default, "wgpu");
}
