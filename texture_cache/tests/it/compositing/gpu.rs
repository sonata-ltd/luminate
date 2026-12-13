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
    assert_w3c_backdrop_filter_source_over_semantics, assert_w3c_blend_golden_edge_cases,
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
fn wgpu_w3c_blend_golden_edge_cases() {
    assert_w3c_blend_golden_edge_cases(luminate_testkit::gpu::wgpu_default, "wgpu");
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

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn wgpu_clip_path_and_mask_render_on_gpu_with_zero_cpu_uploads() {
    use iced::advanced::image;
    use iced::{Color, Size};
    use iced_animate::values::LengthPercentage;
    use iced_texture_cache::testing::{alpha_mask_cpu_uploads, alpha_mask_gpu_renders};
    use iced_texture_cache::{
        ClipPath, MaskComposite, MaskLayer, MaskList, MaskMode, MaskSize, Position, ShapeRadius,
        layer, stack,
    };
    use luminate_testkit::tolerance::pixel;

    use super::{Window, assert_pixel_near, solid};

    let cpu_before = alpha_mask_cpu_uploads();
    let gpu_before = alpha_mask_gpu_renders();

    assert_clip_path_shapes(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_abutting_and_overlapping_clip_path_pixels(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_mask_sources_and_modes(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_mask_sizing_repeat_and_position(luminate_testkit::gpu::wgpu_default, "wgpu");
    assert_mask_composite_and_none_source(luminate_testkit::gpu::wgpu_default, "wgpu");

    // Multi-image MaskList (2 distinct RGBA images composited bottom-to-top
    // through ping-pong R8Unorm passes) combined with a circular clip-path.
    let size = Size::new(80.0, 80.0);
    let bg = Color::from_rgb(1.0, 0.0, 0.0);
    let fg = Color::from_rgb(0.0, 0.0, 1.0);
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let full_size = MaskSize::explicit(
        LengthPercentage::fraction(1.0),
        LengthPercentage::fraction(1.0),
    );
    // Horizontal half (left opaque, right transparent) & vertical half (top opaque, bottom transparent).
    let left_half = image::Handle::from_rgba(2, 1, vec![255, 255, 255, 255, 0, 0, 0, 0]);
    let top_half = image::Handle::from_rgba(1, 2, vec![255, 255, 255, 255, 0, 0, 0, 0]);

    let make_scene = |op: MaskComposite| {
        let mask = MaskList::new([
            MaskLayer::image(top_half.clone())
                .with_mode(MaskMode::Alpha)
                .with_size(full_size.clone())
                .with_composite(op),
            MaskLayer::image(left_half.clone())
                .with_mode(MaskMode::Alpha)
                .with_size(full_size.clone()),
        ]);
        let clip = ClipPath::circle(ShapeRadius::px(35.0), Position::center());
        stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).clip_path(clip).mask(mask),
        ]
    };

    // Intersect: only top-left quadrant inside the circle is opaque
    // ((18, 18) has u=v=0.23125 < 0.25 and dist=31.1 < 35).
    let mut win = Window::new(luminate_testkit::gpu::wgpu_default(), size, Color::BLACK);
    let shot_intersect = win.frame(make_scene(MaskComposite::Intersect));
    assert_pixel_near(
        pixel(&shot_intersect, 80, 18, 18),
        blue,
        2,
        "wgpu multi-image Intersect + clip-path top-left inside",
    );
    assert_pixel_near(
        pixel(&shot_intersect, 80, 62, 18),
        red,
        2,
        "wgpu multi-image Intersect + clip-path top-right outside",
    );
    assert_pixel_near(
        pixel(&shot_intersect, 80, 18, 62),
        red,
        2,
        "wgpu multi-image Intersect + clip-path bottom-left outside",
    );
    assert_pixel_near(
        pixel(&shot_intersect, 80, 4, 4),
        red,
        2,
        "wgpu multi-image Intersect + clip-path clipped corner",
    );

    // Exclude (XOR): top-right and bottom-left inside the circle are opaque;
    // top-left (both) and bottom-right (neither) are transparent.
    let mut win = Window::new(luminate_testkit::gpu::wgpu_default(), size, Color::BLACK);
    let shot_exclude = win.frame(make_scene(MaskComposite::Exclude));
    assert_pixel_near(
        pixel(&shot_exclude, 80, 18, 18),
        red,
        2,
        "wgpu multi-image Exclude top-left cancels",
    );
    assert_pixel_near(
        pixel(&shot_exclude, 80, 62, 18),
        blue,
        2,
        "wgpu multi-image Exclude top-right visible",
    );
    assert_pixel_near(
        pixel(&shot_exclude, 80, 18, 62),
        blue,
        2,
        "wgpu multi-image Exclude bottom-left visible",
    );
    assert_pixel_near(
        pixel(&shot_exclude, 80, 62, 62),
        red,
        2,
        "wgpu multi-image Exclude bottom-right empty",
    );

    let cpu_after = alpha_mask_cpu_uploads();
    let gpu_after = alpha_mask_gpu_renders();
    assert_eq!(
        cpu_after - cpu_before,
        0,
        "wgpu clip-path and mask pipeline must perform zero CPU mask uploads"
    );
    assert!(
        gpu_after > gpu_before,
        "wgpu clip-path and mask pipeline must render masks directly on the GPU"
    );
}

/// Compares every pixel's alpha coverage between real-GPU `wgpu` and
/// `tiny-skia` software reference (rendered as `Color::WHITE` over
/// `Color::TRANSPARENT` so alpha is linear in both default linear `wgpu` and
/// `iced_wgpu/web-colors`), verifying zero CPU mask uploads and >= 1 GPU mask
/// render.
fn assert_mask_alpha_parity<'a>(
    size: iced::Size,
    scale: f32,
    max_diff: u8,
    max_outliers: usize,
    outlier_cap: u8,
    label: &str,
    mut build_scene: impl FnMut() -> super::El<'a>,
) {
    use iced::Color;
    use iced_texture_cache::testing::{
        alpha_mask_cpu_uploads, alpha_mask_gpu_renders, headless_tiny_skia,
    };

    use super::Window;

    let mut cpu_win = Window::new(headless_tiny_skia(), size, Color::TRANSPARENT);
    let cpu_shot = cpu_win.frame_scaled(scale, build_scene());

    let cpu_before = alpha_mask_cpu_uploads();
    let gpu_before = alpha_mask_gpu_renders();
    let mut gpu_win = Window::new(
        luminate_testkit::gpu::wgpu_default(),
        size,
        Color::TRANSPARENT,
    );
    let gpu_shot = gpu_win.frame_scaled(scale, build_scene());
    let cpu_uploads = alpha_mask_cpu_uploads() - cpu_before;
    let gpu_renders = alpha_mask_gpu_renders() - gpu_before;

    assert_eq!(
        cpu_uploads, 0,
        "{label}: expected zero CPU mask uploads on wgpu, got {cpu_uploads}"
    );
    assert!(
        gpu_renders > 0,
        "{label}: expected at least one GPU mask render on wgpu"
    );
    assert_eq!(
        gpu_shot.len(),
        cpu_shot.len(),
        "{label}: buffer size mismatch"
    );

    let phys_w = (size.width * scale).round() as usize;
    let mut worst_diff = 0_u8;
    let mut worst_xy = (0_usize, 0_usize);
    let mut worst_pair = (0_u8, 0_u8);
    let mut outliers = 0_usize;

    for (idx, (g, c)) in gpu_shot
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_shot.as_chunks::<4>().0)
        .enumerate()
    {
        let diff = g[3].abs_diff(c[3]);
        if diff > worst_diff {
            worst_diff = diff;
            worst_xy = (idx % phys_w, idx / phys_w);
            worst_pair = (g[3], c[3]);
        }
        if diff > max_diff {
            outliers += 1;
        }
    }

    assert!(
        worst_diff <= outlier_cap && outliers <= max_outliers,
        "{label}: GPU vs CPU alpha mismatch: worst diff {worst_diff} at {:?} (gpu={}, cpu={}), \
         {outliers} pixels > {max_diff} (allowed {max_outliers}, cap {outlier_cap})",
        worst_xy,
        worst_pair.0,
        worst_pair.1,
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn wgpu_clip_path_gpu_vs_cpu_parity_all_shapes_and_hidpi_seams() {
    use iced::{Color, Point, Size};
    use iced_animate::Corners;
    use iced_animate::path::PathData;
    use iced_animate::values::{Length, LengthPercentage};
    use iced_texture_cache::{ClipPath, FillRule, Inset, Position, ShapeRadius, layer};

    use super::solid;

    let size = Size::new(96.0, 96.0);

    // 1. Sharp, uniformly rounded, elliptical, and negative `inset()` shapes.
    let inset_cases: [(&str, ClipPath); 4] = [
        (
            "inset sharp fractional",
            ClipPath::inset(Inset::new(
                Length::px(11.3),
                Length::px(13.7),
                Length::px(15.2),
                Length::px(9.8),
            )),
        ),
        (
            "inset uniform radius",
            ClipPath::inset(Inset::uniform(Length::px(12.0)).with_radius(Length::px(18.0))),
        ),
        (
            "inset elliptical corners",
            ClipPath::inset(
                Inset::uniform(Length::px(10.0)).with_corners(Corners::uniform(28.0, 14.0)),
            ),
        ),
        (
            "inset asymmetric radii",
            ClipPath::inset(Inset::uniform(Length::px(8.0)).with_radii([
                [LengthPercentage::px(6.0), LengthPercentage::px(18.0)],
                [LengthPercentage::px(24.0), LengthPercentage::px(10.0)],
                [LengthPercentage::px(16.0), LengthPercentage::px(22.0)],
                [LengthPercentage::px(12.0), LengthPercentage::px(8.0)],
            ])),
        ),
    ];
    for (name, clip) in inset_cases {
        assert_mask_alpha_parity(size, 1.0, 1, 0, 1, name, || {
            layer(solid(Color::WHITE, 96.0, 96.0))
                .clip_path(clip.clone())
                .into()
        });
    }

    // 2. `circle()` and `ellipse()` (centred and off-centre, 1× and HiDPI 1.5×).
    let round_cases: [(&str, f32, ClipPath); 4] = [
        (
            "circle explicit px 1x",
            1.0,
            ClipPath::circle(ShapeRadius::px(34.5), Position::center()),
        ),
        (
            "circle off-centre 1.5x",
            1.5,
            ClipPath::circle(
                ShapeRadius::ClosestSide,
                Position::new(
                    LengthPercentage::fraction(0.35),
                    LengthPercentage::fraction(0.6),
                ),
            ),
        ),
        (
            "ellipse asymmetric 1x",
            1.0,
            ClipPath::ellipse(
                ShapeRadius::px(40.0),
                ShapeRadius::px(22.5),
                Position::center(),
            ),
        ),
        (
            "ellipse off-centre 1.5x",
            1.5,
            ClipPath::ellipse(
                ShapeRadius::FarthestSide,
                ShapeRadius::px(30.0),
                Position::new(LengthPercentage::px(32.0), LengthPercentage::px(44.0)),
            ),
        ),
    ];
    for (name, scale, clip) in round_cases {
        assert_mask_alpha_parity(size, scale, 1, 0, 1, name, || {
            layer(solid(Color::WHITE, 96.0, 96.0))
                .clip_path(clip.clone())
                .into()
        });
    }

    // 3. `polygon()` self-intersecting 5-point star under NonZero & EvenOdd.
    let star_pts: Vec<(LengthPercentage, LengthPercentage)> = (0..5_usize)
        .map(|step| {
            let vertex = (step * 2) % 5;
            let angle =
                -std::f32::consts::FRAC_PI_2 + (vertex as f32) * std::f32::consts::TAU / 5.0;
            (
                LengthPercentage::fraction(0.5 + 0.44 * angle.cos()),
                LengthPercentage::fraction(0.5 + 0.44 * angle.sin()),
            )
        })
        .collect();
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        let clip = ClipPath::polygon(rule, star_pts.clone());
        assert_mask_alpha_parity(
            size,
            1.0,
            4,
            0,
            4,
            &format!("polygon 5-star {rule:?}"),
            || {
                layer(solid(Color::WHITE, 96.0, 96.0))
                    .clip_path(clip.clone())
                    .into()
            },
        );
    }

    // 4. `path()` cubic Bézier oval with fractional inner square hole (NonZero & EvenOdd).
    let k = 0.552_284_8 * 38.0;
    let oval_with_hole = PathData::builder()
        .move_to(Point::new(48.0, 10.0))
        .cubic_to(
            Point::new(48.0 + k, 10.0),
            Point::new(86.0, 48.0 - k),
            Point::new(86.0, 48.0),
        )
        .cubic_to(
            Point::new(86.0, 48.0 + k),
            Point::new(48.0 + k, 86.0),
            Point::new(48.0, 86.0),
        )
        .cubic_to(
            Point::new(48.0 - k, 86.0),
            Point::new(10.0, 48.0 + k),
            Point::new(10.0, 48.0),
        )
        .cubic_to(
            Point::new(10.0, 48.0 - k),
            Point::new(48.0 - k, 10.0),
            Point::new(48.0, 10.0),
        )
        .close()
        // Counter-clockwise fractional hole so both NonZero and EvenOdd carve it out.
        .move_to(Point::new(32.3, 32.4))
        .line_to(Point::new(32.3, 63.6))
        .line_to(Point::new(63.7, 63.6))
        .line_to(Point::new(63.7, 32.4))
        .close()
        .build()
        .expect("valid cubic oval path");
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        let clip = ClipPath::path(rule, oval_with_hole.clone());
        assert_mask_alpha_parity(
            size,
            1.0,
            2,
            24,
            10,
            &format!("path cubic oval+hole {rule:?}"),
            || {
                layer(solid(Color::WHITE, 96.0, 96.0))
                    .clip_path(clip.clone())
                    .into()
            },
        );
    }

    // 5. Issue 3 abutting opposite-winding diagonal, fractional vertical/horizontal,
    //    HiDPI 1.5× seams, and coincident EvenOdd fractional rectangles.
    let diag = PathData::builder()
        .move_to(Point::new(12.0, 12.0))
        .line_to(Point::new(84.0, 12.0))
        .line_to(Point::new(84.0, 84.0))
        .close()
        .move_to(Point::new(12.0, 12.0))
        .line_to(Point::new(84.0, 84.0))
        .line_to(Point::new(12.0, 84.0))
        .close()
        .build()
        .expect("valid abutting diagonal path");
    for scale in [1.0_f32, 1.5] {
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let clip = ClipPath::path(rule, diag.clone());
            assert_mask_alpha_parity(
                size,
                scale,
                2,
                8,
                8,
                &format!("Issue 3 abutting diagonal {rule:?} @{scale}x"),
                || {
                    layer(solid(Color::WHITE, 96.0, 96.0))
                        .clip_path(clip.clone())
                        .into()
                },
            );
        }
    }

    let make_rects = |rects: &[([f32; 4], bool)]| {
        let mut b = PathData::builder();
        for &([x0, y0, x1, y1], cw) in rects {
            b = b.move_to(Point::new(x0, y0));
            if cw {
                b = b
                    .line_to(Point::new(x1, y0))
                    .line_to(Point::new(x1, y1))
                    .line_to(Point::new(x0, y1));
            } else {
                b = b
                    .line_to(Point::new(x0, y1))
                    .line_to(Point::new(x1, y1))
                    .line_to(Point::new(x1, y0));
            }
            b = b.close();
        }
        b.build().expect("valid multi-rect path")
    };

    let abutting_v = make_rects(&[
        ([10.3, 10.4, 48.5, 85.6], true),
        ([48.5, 10.4, 85.7, 85.6], false),
    ]);
    let abutting_h = make_rects(&[
        ([10.3, 10.4, 85.7, 48.5], true),
        ([10.3, 48.5, 85.7, 85.6], false),
    ]);
    let coincident_eo = make_rects(&[
        ([14.3, 14.4, 81.7, 81.6], true),
        ([14.3, 14.4, 81.7, 81.6], true),
    ]);

    for (name, path, rule, scale) in [
        (
            "Issue 3 abutting vertical fractional 1x",
            abutting_v.clone(),
            FillRule::NonZero,
            1.0,
        ),
        (
            "Issue 3 abutting vertical fractional 1.5x",
            abutting_v,
            FillRule::NonZero,
            1.5,
        ),
        (
            "Issue 3 abutting horizontal fractional 1x",
            abutting_h.clone(),
            FillRule::NonZero,
            1.0,
        ),
        (
            "Issue 3 abutting horizontal fractional 1.5x",
            abutting_h,
            FillRule::NonZero,
            1.5,
        ),
        (
            "Issue 3 coincident EvenOdd fractional 1x",
            coincident_eo.clone(),
            FillRule::EvenOdd,
            1.0,
        ),
        (
            "Issue 3 coincident EvenOdd fractional 1.5x",
            coincident_eo,
            FillRule::EvenOdd,
            1.5,
        ),
    ] {
        let clip = ClipPath::path(rule, path);
        assert_mask_alpha_parity(size, scale, 2, 16, 10, name, || {
            layer(solid(Color::WHITE, 96.0, 96.0))
                .clip_path(clip.clone())
                .into()
        });
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn wgpu_mask_gpu_vs_cpu_parity_all_modes_ops_repeats_and_image_cache() {
    use std::time::Duration;

    use iced::advanced::image;
    use iced::{Color, Degrees, Size, Vector};
    use iced_animate::gradient::{
        CircleSize, EllipseSize, Gradient, LineOffset, RadialShape, Side,
    };
    use iced_animate::shadow::BoxShadow;
    use iced_animate::values::LengthPercentage;
    use iced_animate::{Curve, Motion, TimingFunction, key};
    use iced_texture_cache::testing::{
        alpha_mask_cpu_uploads, alpha_mask_gpu_renders, alpha_mask_image_gpu_uploads,
        headless_tiny_skia,
    };
    use iced_texture_cache::{
        ClipPath, MaskClip, MaskComposite, MaskLayer, MaskList, MaskMode, MaskRepeat,
        MaskRepeatAxis, MaskSize, MaskSource, Position, ShapeRadius, layer,
    };

    use super::{Window, at, solid};

    let size = Size::new(96.0, 96.0);
    let full = MaskSize::explicit(
        LengthPercentage::fraction(1.0),
        LengthPercentage::fraction(1.0),
    );

    // 1. Gradients: linear, radial, conic, repeating linear, zero-width radial,
    //    across both Alpha and Luminance modes.
    let linear = Gradient::linear(Side::Right)
        .stop(Color::from_rgba(1.0, 0.25, 0.5, 1.0))
        .stop(Color::from_rgba(0.1, 0.9, 0.2, 0.15));
    let radial = Gradient::radial(RadialShape::circle(CircleSize::Radius(
        LengthPercentage::px(36.0),
    )))
    .stop(Color::WHITE)
    .stop(Color::from_rgba(0.2, 0.6, 1.0, 0.0));
    let conic = Gradient::conic(Degrees(30.0), Position::center())
        .stop_at(Color::WHITE, LineOffset::deg(0.0))
        .stop_at(Color::from_rgba(0.5, 0.8, 0.1, 0.2), LineOffset::deg(180.0))
        .stop_at(Color::WHITE, LineOffset::deg(360.0));
    let repeating = Gradient::linear(Side::Right)
        .with_repeating(true)
        .stop_at(Color::WHITE, LineOffset::px(0.0))
        .stop_at(Color::WHITE, LineOffset::px(11.0))
        .stop_at(Color::TRANSPARENT, LineOffset::px(12.0))
        .stop_at(Color::TRANSPARENT, LineOffset::px(24.0));
    let zero_width = Gradient::radial(RadialShape::ellipse(EllipseSize::Radii(
        LengthPercentage::px(0.0),
        LengthPercentage::px(30.0),
    )))
    .stop(Color::WHITE)
    .stop(Color::TRANSPARENT);

    for (name, grad) in [
        ("linear", linear.clone()),
        ("radial", radial.clone()),
        ("conic", conic.clone()),
        ("repeating linear", repeating.clone()),
        ("zero-width radial", zero_width),
    ] {
        for mode in [MaskMode::Alpha, MaskMode::Luminance] {
            let mask = MaskList::from(MaskLayer::gradient(grad.clone()).with_mode(mode));
            assert_mask_alpha_parity(
                size,
                1.0,
                2,
                8,
                8,
                &format!("mask gradient {name} {mode:?}"),
                || {
                    layer(solid(Color::WHITE, 96.0, 96.0))
                        .mask(mask.clone())
                        .into()
                },
            );
        }
    }

    // 2. All 4 MaskRepeat modes + MaskSize + MaskPosition.
    let tile_size = MaskSize::explicit(LengthPercentage::px(26.0), LengthPercentage::px(22.0));
    let tile_pos = Position::new(LengthPercentage::px(7.0), LengthPercentage::px(5.0));
    for (rep_name, repeat) in [
        ("Repeat", MaskRepeat::REPEAT),
        ("NoRepeat", MaskRepeat::NO_REPEAT),
        (
            "Space",
            MaskRepeat::new(MaskRepeatAxis::Space, MaskRepeatAxis::Space),
        ),
        (
            "Round",
            MaskRepeat::new(MaskRepeatAxis::Round, MaskRepeatAxis::Round),
        ),
    ] {
        let mask = MaskList::from(
            MaskLayer::gradient(radial.clone())
                .with_size(tile_size.clone())
                .with_position(tile_pos.clone())
                .with_repeat(repeat)
                .with_mode(MaskMode::Alpha),
        );
        assert_mask_alpha_parity(
            size,
            1.0,
            2,
            16,
            8,
            &format!("mask repeat {rep_name}"),
            || {
                layer(solid(Color::WHITE, 96.0, 96.0))
                    .mask(mask.clone())
                    .into()
            },
        );
    }

    // 3. All 4 MaskComposite ops + MaskSource::None in multi-layer stack.
    for op in [
        MaskComposite::Add,
        MaskComposite::Subtract,
        MaskComposite::Intersect,
        MaskComposite::Exclude,
    ] {
        let mask = MaskList::new([
            MaskLayer::none().with_composite(MaskComposite::Add),
            MaskLayer::gradient(radial.clone())
                .with_mode(MaskMode::Luminance)
                .with_composite(op),
            MaskLayer::gradient(linear.clone()).with_mode(MaskMode::Alpha),
        ]);
        assert_mask_alpha_parity(
            size,
            1.0,
            2,
            4,
            4,
            &format!("mask composite {op:?} with None layer"),
            || {
                layer(solid(Color::WHITE, 96.0, 96.0))
                    .mask(mask.clone())
                    .into()
            },
        );
    }

    // 4. MaskClip::BorderBox vs MaskClip::NoClip on a layer with outer shadow overflow.
    for clip_mode in [MaskClip::BorderBox, MaskClip::NoClip] {
        let mask = MaskList::from(
            MaskLayer::gradient(repeating.clone())
                .with_clip(clip_mode)
                .with_mode(MaskMode::Alpha),
        );
        assert_mask_alpha_parity(
            size,
            1.0,
            2,
            16,
            8,
            &format!("mask clip {clip_mode:?}"),
            || {
                at(
                    layer(solid(Color::WHITE, 40.0, 40.0))
                        .box_shadow(BoxShadow::new(Vector::new(24.0, 12.0), Color::WHITE))
                        .mask(mask.clone()),
                    16.0,
                    16.0,
                )
            },
        );
    }

    // 5. GradientMix (animated cross-fade between incompatible Linear and Radial).
    {
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));
        let start = MaskList::from(MaskLayer::gradient(linear.clone()).with_mode(MaskMode::Alpha));
        let end = MaskList::from(MaskLayer::gradient(radial.clone()).with_mode(MaskMode::Alpha));
        let render_mix = |mut win: Window| {
            let motion = Motion::new();
            let track = key!("gpu-parity-grad-mix");
            let t0 = win.now;
            iced_animate::testing::declare_at(&motion, Some(t0));
            let _ = win.frame_at(
                t0,
                motion.host(layer(solid(Color::WHITE, 96.0, 96.0)).mask(motion.to(
                    track,
                    curve.clone(),
                    start.clone(),
                ))),
            );
            iced_animate::testing::declare_at(&motion, Some(t0));
            let anim_mask = motion.to(track, curve.clone(), end.clone());
            let shot = win.frame_at(
                t0 + Duration::from_millis(50),
                motion.host(layer(solid(Color::WHITE, 96.0, 96.0)).mask(anim_mask.clone())),
            );
            iced_animate::testing::declare_at(&motion, None);
            assert!(
                matches!(
                    anim_mask.get().layers().first().map(MaskLayer::source),
                    Some(MaskSource::GradientMix(_))
                ),
                "expected GradientMix source at t=0.5"
            );
            shot
        };
        let cpu_shot = render_mix(Window::new(headless_tiny_skia(), size, Color::TRANSPARENT));
        let cpu_before = alpha_mask_cpu_uploads();
        let gpu_before = alpha_mask_gpu_renders();
        let gpu_shot = render_mix(Window::new(
            luminate_testkit::gpu::wgpu_default(),
            size,
            Color::TRANSPARENT,
        ));
        assert_eq!(alpha_mask_cpu_uploads() - cpu_before, 0);
        assert!(alpha_mask_gpu_renders() > gpu_before);
        let max_diff = gpu_shot
            .as_chunks::<4>()
            .0
            .iter()
            .zip(cpu_shot.as_chunks::<4>().0)
            .map(|(g, c)| g[3].abs_diff(c[3]))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "GradientMix GPU vs CPU max alpha diff {max_diff} > 2"
        );
    }

    // 6. Single-image & 3-image multi-pass ping-pong parity (Alpha & Luminance).
    let img_a = image::Handle::from_rgba(
        2,
        2,
        vec![
            255, 255, 255, 255, 180, 90, 30, 200, 40, 200, 120, 160, 0, 0, 0, 0,
        ],
    );
    let img_b = image::Handle::from_rgba(2, 1, vec![255, 255, 255, 255, 60, 180, 240, 80]);
    let img_c = image::Handle::from_rgba(1, 2, vec![220, 140, 255, 230, 0, 0, 0, 40]);

    for mode in [MaskMode::Alpha, MaskMode::Luminance] {
        let single = MaskList::from(
            MaskLayer::image(img_a.clone())
                .with_size(full.clone())
                .with_mode(mode),
        );
        assert_mask_alpha_parity(
            size,
            1.0,
            2,
            0,
            2,
            &format!("mask single-image {mode:?}"),
            || {
                layer(solid(Color::WHITE, 96.0, 96.0))
                    .mask(single.clone())
                    .into()
            },
        );
    }

    let three_img_mask = MaskList::new([
        MaskLayer::image(img_c.clone())
            .with_size(full.clone())
            .with_mode(MaskMode::Alpha)
            .with_composite(MaskComposite::Exclude),
        MaskLayer::image(img_b.clone())
            .with_size(full.clone())
            .with_mode(MaskMode::Luminance)
            .with_composite(MaskComposite::Intersect),
        MaskLayer::image(img_a.clone())
            .with_size(full.clone())
            .with_mode(MaskMode::Alpha),
    ]);
    assert_mask_alpha_parity(
        size,
        1.0,
        3,
        0,
        3,
        "mask 3-image ping-pong + clip-path",
        || {
            layer(solid(Color::WHITE, 96.0, 96.0))
                .clip_path(ClipPath::circle(ShapeRadius::px(42.0), Position::center()))
                .mask(three_img_mask.clone())
                .into()
        },
    );

    // 7. Verify `GpuMaskImageCache` uploads a mask image ONCE across 5 animated
    //    frames (while GPU renders the combined mask on every frame, 0 CPU mask uploads).
    {
        let anim_img = image::Handle::from_rgba(
            4,
            4,
            (0..16_u8)
                .flat_map(|i| [255 - i * 10, i * 15, 128, 255 - i * 8])
                .collect::<Vec<u8>>(),
        );
        let mut win = Window::new(
            luminate_testkit::gpu::wgpu_default(),
            size,
            Color::TRANSPARENT,
        );
        let cpu_before = alpha_mask_cpu_uploads();
        let gpu_before = alpha_mask_gpu_renders();
        let img_before = alpha_mask_image_gpu_uploads();

        for step in 0..5_u32 {
            let mask = MaskList::from(
                MaskLayer::image(anim_img.clone())
                    .with_size(MaskSize::explicit(
                        LengthPercentage::px(48.0),
                        LengthPercentage::px(48.0),
                    ))
                    .with_position(Position::new(
                        LengthPercentage::px(step as f32 * 4.0),
                        LengthPercentage::px(0.0),
                    ))
                    .with_repeat(MaskRepeat::REPEAT),
            );
            let _ = win.frame(layer(solid(Color::WHITE, 96.0, 96.0)).mask(mask));
        }

        assert_eq!(
            alpha_mask_cpu_uploads() - cpu_before,
            0,
            "animated image mask must perform zero CPU mask uploads"
        );
        assert_eq!(
            alpha_mask_gpu_renders() - gpu_before,
            5,
            "animated image mask must render on GPU every frame"
        );
        assert_eq!(
            alpha_mask_image_gpu_uploads() - img_before,
            1,
            "GpuMaskImageCache must upload a reused mask image exactly once across frames"
        );
    }

    // 8. Verify `GpuMaskImageCache` respects the 64 MiB LRU eviction budget:
    //    three distinct 2048×4096 RGBA8 images (32 MiB each) -> A + B fit (64 MiB),
    //    touching A makes B oldest, C evicts B while keeping A resident.
    {
        let make_32mib =
            |alpha: u8| image::Handle::from_rgba(2048, 4096, vec![alpha; 2048 * 4096 * 4]);
        let img_a = make_32mib(200);
        let img_b = make_32mib(150);
        let img_c = make_32mib(100);

        let mut win = Window::new(
            luminate_testkit::gpu::wgpu_default(),
            Size::new(32.0, 32.0),
            Color::TRANSPARENT,
        );
        let base = alpha_mask_image_gpu_uploads();
        let draw_img = |w: &mut Window, h: &image::Handle| {
            let mask = MaskList::from(MaskLayer::image(h.clone()).with_size(full.clone()));
            let _ = w.frame(layer(solid(Color::WHITE, 32.0, 32.0)).mask(mask));
        };

        draw_img(&mut win, &img_a);
        assert_eq!(alpha_mask_image_gpu_uploads() - base, 1, "upload A");
        draw_img(&mut win, &img_b);
        assert_eq!(
            alpha_mask_image_gpu_uploads() - base,
            2,
            "upload B (64 MiB)"
        );
        // Touch A: cache hit, updates A's LRU clock so B is oldest.
        draw_img(&mut win, &img_a);
        assert_eq!(alpha_mask_image_gpu_uploads() - base, 2, "hit A");
        // Insert C: must evict B (oldest), keeping A + C (64 MiB).
        draw_img(&mut win, &img_c);
        assert_eq!(
            alpha_mask_image_gpu_uploads() - base,
            3,
            "upload C (evicts B)"
        );
        // A must still be cached (hit).
        draw_img(&mut win, &img_a);
        assert_eq!(alpha_mask_image_gpu_uploads() - base, 3, "A stays resident");
        // B was evicted so drawing B re-uploads it.
        draw_img(&mut win, &img_b);
        assert_eq!(
            alpha_mask_image_gpu_uploads() - base,
            4,
            "B was evicted by 64 MiB LRU cap and re-uploaded"
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_chunked_and_nonzero_origin_clip_and_mask_gpu_vs_cpu_parity() {
    use iced::{Color, Point, Size};
    use iced_animate::gradient::{Gradient, Side};
    use iced_animate::path::PathData;
    use iced_animate::values::LengthPercentage;
    use iced_texture_cache::{
        ClipPath, FillRule, MaskComposite, MaskLayer, MaskList, MaskMode, MaskRepeat,
        MaskRepeatAxis, MaskSize, Position, ShapeRadius, layer,
    };

    use super::{RestoreMaxTextureSize, at, solid};

    // Force 64px max texture size so a 160×120 layer at non-zero origin (17, 23)
    // splits into multiple chunks with non-zero `target_rect` origins.
    let _cap = RestoreMaxTextureSize::set(Some(64));
    let canvas = Size::new(200.0, 160.0);

    let k = 0.552_284_8 * 50.0;
    let cubic_path = PathData::builder()
        .move_to(Point::new(80.0, 10.0))
        .cubic_to(
            Point::new(80.0 + k, 10.0),
            Point::new(140.0, 60.0 - k),
            Point::new(140.0, 60.0),
        )
        .cubic_to(
            Point::new(140.0, 60.0 + k),
            Point::new(80.0 + k, 110.0),
            Point::new(80.0, 110.0),
        )
        .cubic_to(
            Point::new(80.0 - k, 110.0),
            Point::new(20.0, 60.0 + k),
            Point::new(20.0, 60.0),
        )
        .cubic_to(
            Point::new(20.0, 60.0 - k),
            Point::new(80.0 - k, 10.0),
            Point::new(80.0, 10.0),
        )
        .close()
        .build()
        .expect("valid cubic path");

    let mask = MaskList::new([
        MaskLayer::gradient(
            Gradient::linear(Side::Bottom)
                .stop(Color::WHITE)
                .stop(Color::from_rgba(1.0, 1.0, 1.0, 0.25)),
        )
        .with_size(MaskSize::explicit(
            LengthPercentage::px(45.0),
            LengthPercentage::px(35.0),
        ))
        .with_repeat(MaskRepeat::new(
            MaskRepeatAxis::Round,
            MaskRepeatAxis::Round,
        ))
        .with_mode(MaskMode::Alpha)
        .with_composite(MaskComposite::Intersect),
        MaskLayer::gradient(
            Gradient::linear(Side::Right)
                .stop(Color::from_rgba(0.9, 0.4, 0.2, 1.0))
                .stop(Color::WHITE),
        )
        .with_mode(MaskMode::Luminance),
    ]);

    for scale in [1.0_f32, 1.5] {
        // Chunked rounded-rect clip + gradient mask at non-zero origin.
        assert_mask_alpha_parity(
            canvas,
            scale,
            2,
            16,
            6,
            &format!("chunked non-zero origin circle+mask @{scale}x"),
            || {
                at(
                    layer(solid(Color::WHITE, 160.0, 120.0))
                        .clip_path(ClipPath::circle(ShapeRadius::px(58.0), Position::center()))
                        .mask(mask.clone()),
                    17.0,
                    23.0,
                )
            },
        );

        // Chunked cubic path clip + gradient mask at non-zero origin.
        assert_mask_alpha_parity(
            canvas,
            scale,
            2,
            64,
            10,
            &format!("chunked non-zero origin path+mask @{scale}x"),
            || {
                at(
                    layer(solid(Color::WHITE, 160.0, 120.0))
                        .clip_path(ClipPath::path(FillRule::NonZero, cubic_path.clone()))
                        .mask(mask.clone()),
                    17.0,
                    23.0,
                )
            },
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn wgpu_1080p_animated_clip_path_and_mask_zero_cpu_uploads() {
    use std::time::Instant;

    use iced::advanced::Renderer as _;
    use iced::advanced::clipboard;
    use iced::advanced::renderer;
    use iced::{Color, Degrees, Event, Rectangle, Size, mouse, window};
    use iced_animate::gradient::{CircleSize, Gradient, LineOffset, RadialShape, Side};
    use iced_animate::values::LengthPercentage;
    use iced_test::runtime::user_interface::{self, UserInterface};
    use iced_texture_cache::testing::{
        alpha_mask_cpu_uploads, alpha_mask_gpu_renders, is_software_gpu,
    };
    use iced_texture_cache::{
        ClipPath, FrameTarget, MaskComposite, MaskLayer, MaskList, MaskMode, MaskRepeat,
        MaskRepeatAxis, MaskSize, Position, Renderer, ShapeRadius, TextureRenderer as _, layer,
        stack,
    };
    use luminate_testkit::tolerance::pixel;

    use super::{FRAME, solid};

    let size = Size::new(1920.0, 1080.0);
    let physical = Size::new(1920_u32, 1080_u32);
    let target = FrameTarget::new(physical, 1.0).expect("valid 1080p target");

    let run_timed = |frames: u32,
                     make_root: &dyn Fn(u32) -> super::El<'static>|
     -> (Vec<f64>, Vec<u8>, Vec<u8>, bool) {
        let mut renderer: Renderer = luminate_testkit::gpu::wgpu_default();
        let software_adapter = is_software_gpu(&renderer);
        let mut cache = Some(user_interface::Cache::default());
        let mut now = iced::time::Instant::now();
        let mut messages = Vec::new();
        let mut draw_ms = Vec::with_capacity(frames as usize);
        let mut first_shot = Vec::new();
        let mut last_shot = Vec::new();

        for frame_idx in 0..frames {
            now += FRAME;
            let ui_cache = cache.take().expect("cache returned");
            let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
                UserInterface::build(make_root(frame_idx), size, ui_cache, &mut renderer);
            let events = [Event::Window(window::Event::RedrawRequested(now))];
            let _ = ui.update(
                &events,
                mouse::Cursor::Unavailable,
                &mut renderer,
                &mut clipboard::Null,
                &mut messages,
            );
            renderer.begin_frame(target).expect("begin 1080p frame");
            renderer.reset(Rectangle::with_size(size));
            let t_draw = Instant::now();
            ui.draw(
                &mut renderer,
                &iced::Theme::Light,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                mouse::Cursor::Unavailable,
            );
            draw_ms.push(t_draw.elapsed().as_secs_f64() * 1000.0);
            cache = Some(ui.into_cache());
            let shot = renderer
                .screenshot_frame(target, Color::BLACK)
                .expect("capture 1080p frame");
            if frame_idx == 0 {
                first_shot = shot;
            } else if frame_idx + 1 == frames {
                last_shot = shot;
            }
        }
        (draw_ms, first_shot, last_shot, software_adapter)
    };

    let bg = Color::from_rgb(0.1, 0.1, 0.15);
    let fg = Color::from_rgb(0.2, 0.65, 0.95);

    // 1. Animated 1920×1080 `clip-path: circle` (radius grows each frame -> 5 GPU renders).
    let cpu_before = alpha_mask_cpu_uploads();
    let gpu_before = alpha_mask_gpu_renders();
    let (clip_draws, clip_first, clip_last, clip_software) = run_timed(5, &|i| {
        let radius = 320.0 + i as f32 * 80.0;
        stack![
            solid(bg, 1920.0, 1080.0),
            layer(solid(fg, 1920.0, 1080.0)).clip_path(ClipPath::circle(
                ShapeRadius::px(radius),
                Position::center()
            )),
        ]
        .into()
    });
    assert_eq!(
        alpha_mask_cpu_uploads() - cpu_before,
        0,
        "1080p animated clip-path must perform zero CPU mask uploads"
    );
    assert_eq!(
        alpha_mask_gpu_renders() - gpu_before,
        5,
        "1080p animated clip-path must render on GPU once per animated frame"
    );
    // Centre is inside on frame 0; point at radius 520px flips from outside -> inside by frame 4.
    assert_ne!(
        pixel(&clip_first, 1920, 960, 540),
        pixel(&clip_first, 1920, 10, 10),
        "1080p clip-path output must be non-empty"
    );
    assert_ne!(
        pixel(&clip_first, 1920, 960 + 520, 540),
        pixel(&clip_last, 1920, 960 + 520, 540),
        "1080p animated clip-path must visually progress across frames"
    );

    // 2. Animated 1920×1080 4-layer gradient mask (Add/Subtract/Intersect/Exclude +
    //    Repeat/Space/Round/NoRepeat + Alpha/Luminance).
    let cpu_before = alpha_mask_cpu_uploads();
    let gpu_before = alpha_mask_gpu_renders();
    let (mask_draws, mask_first, mask_last, mask_software) = run_timed(5, &|i| {
        let phase = i as f32 * 28.0;
        let g1 = Gradient::linear(Side::Right)
            .stop(Color::WHITE)
            .stop(Color::from_rgba(0.4, 0.8, 1.0, 0.2));
        let g2 = Gradient::radial(RadialShape::circle(CircleSize::Radius(
            LengthPercentage::px(180.0 + phase),
        )))
        .stop(Color::WHITE)
        .stop(Color::TRANSPARENT);
        let g3 = Gradient::conic(Degrees(phase * 3.0), Position::center())
            .stop_at(Color::WHITE, LineOffset::deg(0.0))
            .stop_at(Color::from_rgba(0.8, 0.8, 0.8, 0.3), LineOffset::deg(180.0))
            .stop_at(Color::WHITE, LineOffset::deg(360.0));
        let g4 = Gradient::linear(Side::Bottom)
            .with_repeating(true)
            .stop_at(Color::WHITE, LineOffset::px(0.0))
            .stop_at(Color::WHITE, LineOffset::px(60.0))
            .stop_at(Color::TRANSPARENT, LineOffset::px(62.0))
            .stop_at(Color::TRANSPARENT, LineOffset::px(120.0));
        let mask = MaskList::new([
            MaskLayer::gradient(g4)
                .with_mode(MaskMode::Alpha)
                .with_repeat(MaskRepeat::REPEAT)
                .with_size(MaskSize::explicit(
                    LengthPercentage::px(320.0),
                    LengthPercentage::px(240.0),
                ))
                .with_position(Position::new(
                    LengthPercentage::px(phase),
                    LengthPercentage::px(0.0),
                ))
                .with_composite(MaskComposite::Exclude),
            MaskLayer::gradient(g3)
                .with_mode(MaskMode::Luminance)
                .with_repeat(MaskRepeat::new(
                    MaskRepeatAxis::Round,
                    MaskRepeatAxis::Round,
                ))
                .with_size(MaskSize::explicit(
                    LengthPercentage::px(480.0),
                    LengthPercentage::px(360.0),
                ))
                .with_composite(MaskComposite::Intersect),
            MaskLayer::gradient(g2)
                .with_mode(MaskMode::Alpha)
                .with_repeat(MaskRepeat::new(
                    MaskRepeatAxis::Space,
                    MaskRepeatAxis::Space,
                ))
                .with_size(MaskSize::explicit(
                    LengthPercentage::px(420.0),
                    LengthPercentage::px(420.0),
                ))
                .with_composite(MaskComposite::Subtract),
            MaskLayer::gradient(g1)
                .with_mode(MaskMode::Luminance)
                .with_repeat(MaskRepeat::NO_REPEAT)
                .with_composite(MaskComposite::Add),
        ]);
        stack![
            solid(bg, 1920.0, 1080.0),
            layer(solid(fg, 1920.0, 1080.0)).mask(mask),
        ]
        .into()
    });
    assert_eq!(
        alpha_mask_cpu_uploads() - cpu_before,
        0,
        "1080p animated 4-layer mask must perform zero CPU mask uploads"
    );
    assert_eq!(
        alpha_mask_gpu_renders() - gpu_before,
        5,
        "1080p animated 4-layer mask must render on GPU once per animated frame"
    );
    assert_ne!(
        mask_first, mask_last,
        "1080p animated 4-layer mask must visually change across frames"
    );

    // Steady-state (frames 1..5, after initial pipeline/texture warmup) ui.draw budget.
    let mut steady_clip = clip_draws[1..].to_vec();
    steady_clip.sort_by(f64::total_cmp);
    let mut steady_mask = mask_draws[1..].to_vec();
    steady_mask.sort_by(f64::total_cmp);
    let clip_med = steady_clip[steady_clip.len() / 2];
    let mask_med = steady_mask[steady_mask.len() / 2];
    let software_gpu = clip_software
        || mask_software
        || std::env::var("LIBGL_ALWAYS_SOFTWARE").as_deref() == Ok("1")
        || std::env::var("VK_DRIVER_FILES").is_ok_and(|v| v.contains("lvp"))
        || std::env::var("VK_ICD_FILENAMES").is_ok_and(|v| v.contains("lvp"));
    let budget_ms = if software_gpu { 500.0 } else { 25.0 };
    assert!(
        clip_med < budget_ms,
        "1080p animated clip-path median ui.draw {clip_med:.2} ms exceeded {budget_ms:.0} ms budget"
    );
    assert!(
        mask_med < budget_ms,
        "1080p animated 4-layer mask median ui.draw {mask_med:.2} ms exceeded {budget_ms:.0} ms budget"
    );
}
