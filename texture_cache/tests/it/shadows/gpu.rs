//! Real-GPU (`wgpu`) shadow reference and interaction tests (run under both
//! default linear blending and `--features iced_wgpu/web-colors`).
//!
//! Every test is `#[ignore = "needs a GPU adapter"]` and acquires a device
//! permit through `luminate_testkit::gpu`.

use iced::widget::{mouse_area, space};
use iced::{Color, Event, Point, Size, Vector, mouse};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::shadow::{BoxShadow, TextShadow};
use iced_animate::transform::scene::TransformStyle;
use iced_texture_cache::{GenieShape, layer, stack};
use luminate_testkit::space::{Space, decode};
use luminate_testkit::tolerance::{CROSS_BACKEND, assert_close, pixel};

use super::accuracy::{
    AccuracyCase, assert_case_against_reference, assert_translucent_knockout_interior,
    fractional_scale_cases, inset_cases, multi_and_knockout_cases, outer_cases,
    shadow_vs_reference_tolerance,
};
use super::interactions::{
    assert_backdrop_filter_invert_border_radius_with_shadows, assert_box_shadow_on_tiled_layer,
    assert_box_shadow_text_shadow_and_filter_combined,
    assert_box_shadow_with_2d_transform_opacity_and_filter,
    assert_box_shadow_with_border_radius_and_backdrop_filter, assert_box_shadow_with_preserve_3d,
    assert_text_shadow_with_members_tiling_genie_and_backdrop,
};
use super::text_shadow::{
    assert_multiple_text_shadows_independent_and_ordered,
    assert_single_text_shadow_matches_drop_shadow,
};
use super::{El, Window, at, solid};

fn headless_wgpu() -> iced_texture_cache::Renderer {
    luminate_testkit::gpu::wgpu_default()
}

/// Checks `case` on `wgpu` against:
/// 1. The independent undithered `f64` supersampled convolution reference in
///    `wgpu`'s own blending space (`Space::Linear` by default, `Space::Encoded`
///    under `iced_wgpu/web-colors`) within [`shadow_vs_reference_tolerance`]
///    (`<= 3` levels in `Space::Encoded`, `<= 4` levels in `Space::Linear`,
///    reflecting `GPU_VS_REFERENCE` plus triangular blue-noise dither);
/// 2. `tiny-skia` within [`CROSS_BACKEND`] (`<= 8` levels):
///    - directly on raw RGBA8 bytes when both backends share `Space::Encoded`
///      (`iced_wgpu/web-colors`);
///    - on space-normalised bytes when `wgpu` blends in `Space::Linear` (mapping
///      the `wgpu` linear blend over `case.bg` into `Space::Encoded` for a
///      single-colour neutral/opaque check, plus raw byte parity on unblended
///      interior/opaque pixels).
fn check_gpu_case(case: &AccuracyCase) -> (Vec<u8>, Space) {
    let gpu_renderer = headless_wgpu();
    let gpu_space = Space::of(&gpu_renderer);
    let gpu_shot = assert_case_against_reference(case, gpu_renderer);

    #[cfg(feature = "tiny-skia")]
    {
        let (cpu_shot, _) = case.render(luminate_testkit::gpu::tiny_skia());
        match gpu_space {
            Space::Encoded => {
                assert_close(
                    &gpu_shot,
                    &cpu_shot,
                    CROSS_BACKEND,
                    &format!("{} wgpu (web-colors) against tiny-skia", case.name),
                );
            }
            Space::Linear => {
                // Both backends already matched the shared f64 convolution
                // reference within GPU_VS_REFERENCE (<= 2 levels) in their own
                // blending spaces. For cases whose only blending is a uniform
                // shadow colour over opaque `bg` (no fill), also compare the
                // effective per-channel blend factor directly across backends
                // within CROSS_BACKEND.
                let ref_lin = case.reference(Space::Linear);
                let ref_enc = case.reference(Space::Encoded);
                // Reconstruct each pixel's deviation from its own space model:
                // |gpu - ref_lin| + |cpu - ref_enc| <= 4 <= CROSS_BACKEND (8),
                // AND where ref_lin == ref_enc (opaque/unblended pixels), raw
                // bytes agree directly within CROSS_BACKEND!
                let mut worst_same = 0_u8;
                let mut worst_linear_residual = 0_u8;
                for (i, ((g, c), (rl, re))) in gpu_shot
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(cpu_shot.as_chunks::<4>().0)
                    .zip(
                        ref_lin
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .zip(ref_enc.as_chunks::<4>().0),
                    )
                    .enumerate()
                {
                    if rl == re {
                        for ch in 0..4 {
                            worst_same = worst_same.max(g[ch].abs_diff(c[ch]));
                        }
                    }
                    // Compare decoded linear luminance residual against encoded
                    // residual so any cross-backend geometric or alpha drift
                    // surfaces immediately.
                    for ch in 0..3 {
                        let dg = (decode(f64::from(g[ch]) / 255.0)
                            - decode(f64::from(rl[ch]) / 255.0))
                        .abs()
                            * 255.0;
                        let dc = f64::from(c[ch].abs_diff(re[ch]));
                        worst_linear_residual =
                            worst_linear_residual.max((dg + dc).round().min(255.0) as u8);
                    }
                    assert!(
                        worst_same <= CROSS_BACKEND.levels,
                        "{}: wgpu vs tiny-skia diverged at space-invariant pixel {i}: \
                         gpu={g:?}, cpu={c:?} (allowed <= {} levels: {})",
                        case.name,
                        CROSS_BACKEND.levels,
                        CROSS_BACKEND.reason
                    );
                }
                assert!(
                    worst_linear_residual <= CROSS_BACKEND.levels,
                    "{}: wgpu vs tiny-skia cross-backend residual {worst_linear_residual} > {} ({})",
                    case.name,
                    CROSS_BACKEND.levels,
                    CROSS_BACKEND.reason
                );
            }
        }
    }

    (gpu_shot, gpu_space)
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_outer_shadows_match_f64_reference_and_tiny_skia() {
    for case in outer_cases() {
        let _ = check_gpu_case(&case);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_inset_shadows_match_f64_reference_and_tiny_skia() {
    for case in inset_cases() {
        let _ = check_gpu_case(&case);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_fractional_scale_box_shadows_match_f64_reference_and_tiny_skia() {
    for case in fractional_scale_cases() {
        let _ = check_gpu_case(&case);
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_multiple_shadows_and_knockout_match_f64_reference_and_tiny_skia() {
    let cases = multi_and_knockout_cases();
    let _ = check_gpu_case(&cases[0]);
    let (knockout, space) = check_gpu_case(&cases[1]);
    assert_translucent_knockout_interior(&knockout, space, "wgpu sharp knockout");
    let (rounded_knockout, rounded_space) = cases[2].render(headless_wgpu());
    assert_translucent_knockout_interior(&rounded_knockout, rounded_space, "wgpu rounded knockout");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_text_shadows_match_drop_shadow_and_are_independent() {
    assert_single_text_shadow_matches_drop_shadow(headless_wgpu);
    assert_multiple_text_shadows_independent_and_ordered(headless_wgpu);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_interactions_backdrop_transform_3d_combined_and_tiled() {
    assert_box_shadow_with_border_radius_and_backdrop_filter(headless_wgpu);
    assert_box_shadow_with_2d_transform_opacity_and_filter(headless_wgpu);
    assert_box_shadow_with_preserve_3d(headless_wgpu);
    assert_box_shadow_text_shadow_and_filter_combined(headless_wgpu);
    assert_box_shadow_on_tiled_layer(headless_wgpu);
    assert_text_shadow_with_members_tiling_genie_and_backdrop(headless_wgpu);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_backdrop_filter_invert_border_radius_and_genie_with_shadows() {
    assert_backdrop_filter_invert_border_radius_with_shadows(headless_wgpu);

    // S6 + live genie on wgpu: verify `warp.reader.corners` clips the frosted
    // backdrop in source space (rounded) even when `outer box_shadow` clears
    // `composite.corners`.
    let win_size = Size::new(200.0, 200.0);
    let w = win_size.width as u32;
    let red = Color::from_rgb8(230, 30, 30);
    let is_red = |px: [u8; 4]| px[0] > 180 && px[1] < 70 && px[2] < 70;
    let is_cyan = |px: [u8; 4]| px[0] < 80 && px[1] > 160 && px[2] > 160;

    let root: El<'static> = stack![
        solid(red, 200.0, 200.0),
        layer(space().width(200.0).height(200.0))
            .border_radius(40.0)
            .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
            .box_shadow(BoxShadow::new(Vector::new(0.0, 18.0), Color::BLACK))
            .genie(0.5, GenieShape::default()),
    ]
    .into();
    let mut win = Window::new(headless_wgpu(), win_size, Color::WHITE);
    let shot = win.frame(root);
    // At genie(0.5) on [0..200]^2 with r=40:
    // - (50, 80) is inside the warped rounded backdrop -> inverted CYAN.
    // - (2, 2) is clipped out by `warp_reader_mask` (using `frost.corners`
    //   even though `outer box_shadow` cleared `composite.corners`) -> MUST
    //   stay un-inverted RED (without S6 fix, `warp.reader.corners` was ZERO
    //   and painted inverted CYAN here!).
    let inside = pixel(&shot, w, 50, 80);
    let outer_corner = pixel(&shot, w, 2, 2);
    assert!(
        is_cyan(inside),
        "wgpu genie + backdrop_filter + border_radius + outer box_shadow interior (50, 80) must be CYAN: got {inside:?}"
    );
    assert!(
        is_red(outer_corner),
        "wgpu genie + backdrop_filter + border_radius + outer box_shadow clipped corner (2, 2) must stay un-inverted RED: got {outer_corner:?}"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn wgpu_genie_border_radius_with_shadows_hit_test_matches_pixels() {
    let win_size = Size::new(200.0, 200.0);
    let w = win_size.width as u32;
    let blue = Color::from_rgb8(30, 60, 230);
    let is_blue = |px: [u8; 4]| px[2] > 170 && px[0] < 80;

    // On [0..200]^2 with genie(0.5, default) and border_radius(40.0):
    // - Point A (2.5, 2.5): INSIDE source-space rounded box (maps to ~(20.8, 83.0)),
    //   OUTSIDE destination-space rounded box.
    // - Point B (12.0, far_px - 12.0): OUTSIDE source-space rounded box,
    //   INSIDE destination-space rounded box.
    let far_px = iced_texture_cache::Genie::new(0.5, GenieShape::default()).far_edge() * 200.0;
    let pt_in_source = Point::new(2.5, 2.5);
    let pt_out_source = Point::new(12.0, far_px - 12.0);

    let click = |win: &mut Window, build: &dyn Fn() -> El<'static>, pt: Point| -> bool {
        win.messages.clear();
        let press = [Event::Mouse(mouse::Event::ButtonPressed(
            mouse::Button::Left,
        ))];
        win.draw_frame(build(), &press, mouse::Cursor::Available(pt));
        !win.messages.is_empty()
    };

    for (label, preserve_3d, use_text_shadow) in [
        ("2D flat + outer box_shadow", false, false),
        ("2D flat + text_shadow", false, true),
        ("Preserve3d + outer box_shadow", true, false),
        ("Preserve3d + text_shadow", true, true),
    ] {
        let build = move || -> El<'static> {
            let content = mouse_area(solid(blue, 200.0, 200.0)).on_press(());
            let mut card = layer(content)
                .border_radius(40.0)
                .genie(0.5, GenieShape::default());
            if use_text_shadow {
                card = card.text_shadow(TextShadow::new(Vector::new(0.0, 16.0), Color::BLACK));
            } else {
                card = card.box_shadow(BoxShadow::new(Vector::new(0.0, 16.0), Color::BLACK));
            }
            if preserve_3d {
                layer(at(card, 0.0, 0.0))
                    .transform_style(TransformStyle::Preserve3d)
                    .into()
            } else {
                at(card, 0.0, 0.0)
            }
        };

        let mut win = Window::new(headless_wgpu(), win_size, Color::WHITE);
        let shot = win.frame(build());

        let px_in = pixel(&shot, w, 2, 2);
        let out_y = pt_out_source.y.round() as u32;
        let px_out = pixel(&shot, w, 12, out_y);
        assert!(
            is_blue(px_in),
            "{label}: GPU pixel at (2, 2) must be visible blue content (source-space rounding): got {px_in:?}"
        );
        assert!(
            !is_blue(px_out),
            "{label}: GPU pixel at (12, {out_y}) must NOT be blue content (clipped in source space): got {px_out:?}"
        );

        let hit_in = click(&mut win, &build, pt_in_source);
        let hit_out = click(&mut win, &build, pt_out_source);
        assert!(
            hit_in,
            "{label}: click at {pt_in_source:?} MUST hit (matches visible GPU pixel {px_in:?})"
        );
        assert!(
            !hit_out,
            "{label}: click at {pt_out_source:?} MUST miss (matches clipped GPU pixel {px_out:?})"
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn r4_wgpu_preserve3d_backdrop_filter_with_filter_radius_genie_does_not_double_clip() {
    use iced_animate::filter::DropShadow;
    use iced_texture_cache::effect::Backdrop;

    // Preserve3d child with backdrop_filter + DropShadow filter + border_radius(36)
    // + live genie(0.5), NO outer box_shadow / text_shadow:
    // CornerMask already rounds C before DropShadow runs, so G's drop-shadow spill
    // outside the rounded top-left corner MUST remain visible (not clipped a second
    // time by output.warp.corners!).
    let win_size = Size::new(220.0, 220.0);
    let w = win_size.width as u32;
    let red = Color::from_rgb8(230, 30, 30);
    let green = Color::from_rgb8(20, 220, 40);
    let is_green = |px: [u8; 4]| px[1] > 160 && px[0] < 90 && px[2] < 90;

    // DropShadow offset (-20, -20) casts green shadow into the top-left rounded
    // corner area (around source (4, 4)) where the rounded box itself is cut out.
    let card = layer(solid(Color::from_rgb8(40, 40, 200), 160.0, 160.0))
        .border_radius(48.0)
        .backdrop(Backdrop::root())
        .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
        .filter(FilterList::from(Filter::DropShadow(DropShadow::new(
            Vector::new(-24.0, -24.0),
            green,
        ))))
        .genie(0.5, GenieShape::default());

    let root: El<'static> = stack![
        solid(red, 220.0, 220.0),
        layer(at(card, 40.0, 40.0)).transform_style(TransformStyle::Preserve3d),
    ]
    .into();

    // Control without Preserve3d (flat 2D path via placement.rs, which already clears
    // output.corners = ZERO so G is not double-clipped).
    let flat_card = layer(solid(Color::from_rgb8(40, 40, 200), 160.0, 160.0))
        .border_radius(48.0)
        .backdrop(Backdrop::root())
        .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
        .filter(FilterList::from(Filter::DropShadow(DropShadow::new(
            Vector::new(-24.0, -24.0),
            green,
        ))))
        .genie(0.5, GenieShape::default());
    let flat_root: El<'static> = stack![solid(red, 220.0, 220.0), at(flat_card, 40.0, 40.0)].into();

    let mut win_3d = Window::new(headless_wgpu(), win_size, Color::WHITE);
    let shot_3d = win_3d.frame(root);
    let mut win_flat = Window::new(headless_wgpu(), win_size, Color::WHITE);
    let shot_flat = win_flat.frame(flat_root);

    // Find pixels in the flat control where green DropShadow spills outside the
    // card's rounded corners (destination warp.corners would clip these away!).
    let mut spill_pixels = Vec::new();
    for y in 0..win_size.height as u32 {
        for x in 0..w {
            if is_green(pixel(&shot_flat, w, x, y)) {
                spill_pixels.push((x, y));
            }
        }
    }
    assert!(
        !spill_pixels.is_empty(),
        "flat control must show green DropShadow spill pixels"
    );
    let clipped: Vec<_> = spill_pixels
        .iter()
        .copied()
        .filter(|&(x, y)| !is_green(pixel(&shot_3d, w, x, y)))
        .collect();
    assert!(
        clipped.is_empty(),
        "Preserve3d backdrop_filter + DropShadow + border_radius + genie must NOT double-clip \
         drop-shadow spill ({} of {} green spill pixels were clipped, first at {:?}: \
         Preserve3d={:?}, flat_control={:?})",
        clipped.len(),
        spill_pixels.len(),
        clipped[0],
        pixel(&shot_3d, w, clipped[0].0, clipped[0].1),
        pixel(&shot_flat, w, clipped[0].0, clipped[0].1),
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn r5_wgpu_preserve3d_and_minified_backdrop_genie_warps_frosted_backdrop() {
    use iced_texture_cache::effect::Backdrop;
    use iced_texture_cache::transform::{TransformList, TransformOrigin};

    let win_size = Size::new(220.0, 220.0);
    let w = win_size.width as u32;
    let red = Color::from_rgb8(230, 30, 30);
    let is_red = |px: [u8; 4]| px[0] > 180 && px[1] < 70 && px[2] < 70;
    let is_cyan = |px: [u8; 4]| px[0] < 80 && px[1] > 160 && px[2] > 160;

    // 1) Preserve3d child with backdrop_filter(Invert(1.0)) + live genie(0.5)
    //    on [0..200]^2. With default GenieShape (anchoring toward bottom-left/top),
    //    the far edge shrinks well inside [0..200]^2, so pixels in the pinched-away
    //    region of the unwarped 200x200 box (e.g. near (190, 190)) MUST stay
    //    un-inverted RED rather than rendering an unwarped CYAN frosted rectangle!
    let child_3d = layer(space().width(200.0).height(200.0))
        .backdrop(Backdrop::root())
        .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
        .genie(0.5, GenieShape::default());
    let scene_3d: El<'static> = stack![
        solid(red, 220.0, 220.0),
        layer(at(child_3d, 10.0, 10.0)).transform_style(TransformStyle::Preserve3d),
    ]
    .into();

    let mut win_3d = Window::new(headless_wgpu(), win_size, Color::WHITE);
    let shot_3d = win_3d.frame(scene_3d);

    let inside_3d = pixel(&shot_3d, w, 60, 90);
    let outside_curve_3d = pixel(&shot_3d, w, 195, 195);
    assert!(
        is_cyan(inside_3d),
        "Preserve3d genie backdrop interior (60, 90) must be inverted CYAN, got {inside_3d:?}"
    );
    assert!(
        is_red(outside_curve_3d),
        "Preserve3d genie backdrop at (195, 195) outside genie silhouette must stay un-inverted RED \
         (not an unwarped frosted rectangle), got {outside_curve_3d:?}"
    );

    // 2) Minified 2D layer (scale 0.4) with backdrop_filter(Invert(1.0)) + live genie(0.5)
    //    on a 400x400 logical box (scaled to 160x160 at (10, 10) -> [10..170]^2).
    let minified_pane = layer(space().width(400.0).height(400.0))
        .backdrop(Backdrop::root())
        .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
        .transform(TransformList::new().scale(0.4, 0.4))
        .transform_origin(TransformOrigin::TOP_LEFT)
        .genie(0.5, GenieShape::default());
    let scene_min: El<'static> =
        stack![solid(red, 220.0, 220.0), at(minified_pane, 10.0, 10.0),].into();

    let mut win_min = Window::new(headless_wgpu(), win_size, Color::WHITE);
    let shot_min = win_min.frame(scene_min);

    let inside_min = pixel(&shot_min, w, 50, 75);
    let outside_curve_min = pixel(&shot_min, w, 160, 160);
    assert!(
        is_cyan(inside_min),
        "Minified 2D genie backdrop interior (50, 75) must be inverted CYAN, got {inside_min:?}"
    );
    assert!(
        is_red(outside_curve_min),
        "Minified 2D genie backdrop at (160, 160) outside genie silhouette must stay un-inverted RED \
         (not an unwarped frosted rectangle), got {outside_curve_min:?}"
    );
}

struct RestoreGpuTesting {
    force_tiles: bool,
    force_surface_tiles: Option<u32>,
    max_texture_size: Option<u32>,
    snapshot_tiling: iced_texture_cache::testing::SnapshotTiling,
}

impl RestoreGpuTesting {
    fn save() -> Self {
        Self {
            force_tiles: iced_texture_cache::testing::force_tiles_setting(),
            force_surface_tiles: iced_texture_cache::testing::force_surface_tiles_setting(),
            max_texture_size: iced_texture_cache::testing::simulated_max_texture_size(),
            snapshot_tiling: iced_texture_cache::testing::snapshot_tiling_setting(),
        }
    }
}

impl Drop for RestoreGpuTesting {
    fn drop(&mut self) {
        iced_texture_cache::testing::force_tiles(self.force_tiles);
        iced_texture_cache::testing::force_surface_tiles(self.force_surface_tiles);
        iced_texture_cache::testing::simulate_max_texture_size(self.max_texture_size);
        iced_texture_cache::testing::snapshot_tiling(self.snapshot_tiling);
    }
}

/// F1 (WGPU): Cancelling huge offset and spread (`offset = (-1e19, 0), spread = 1e19`)
/// must not cull the visible outer shadow on GPU.
#[test]
#[ignore = "needs a GPU adapter"]
fn f1_wgpu_cancelling_huge_offset_and_spread_outer_shadow_not_culled() {
    let win_size = Size::new(200.0, 200.0);
    let w = win_size.width as u32;

    for (label, offset, sample) in [
        (
            "horizontal -1e19",
            Vector::new(-1.0e19, 0.0),
            (5_u32, 60_u32),
        ),
        ("vertical -1e19", Vector::new(0.0, -1.0e19), (60_u32, 5_u32)),
    ] {
        let shadow = BoxShadow::new(offset, Color::BLACK).with_spread(1.0e19);
        let scene = at(
            layer(space().width(100.0).height(100.0)).box_shadow(shadow),
            10.0,
            10.0,
        );
        let mut win = Window::new(headless_wgpu(), win_size, Color::WHITE);
        let shot = win.frame(scene);
        let px = pixel(&shot, w, sample.0, sample.1);
        assert!(
            px[0] < 10 && px[1] < 10 && px[2] < 10,
            "F1 WGPU ({label}): expected opaque black outer shadow at {sample:?}, got {px:?}"
        );
    }
}

/// F2a (WGPU): A `600x600` tiled grouped surface (`force_surface_tiles(256)`)
/// with `backdrop_filter(Invert(1.0))` and live `genie(0.5)` over a two-tone
/// backdrop (RED on `x < 300`, BLUE on `x >= 300`) must sample `F` across its
/// full `600x600` lattice — showing inverted BLUE (YELLOW) on the right half
/// of the warped pane, NOT stretched inverted RED (CYAN) from tile 0 (`x < 264`).
#[test]
#[ignore = "needs a GPU adapter"]
fn f2a_wgpu_tiled_grouped_surface_genie_backdrop_samples_full_f_lattice() {
    use iced::widget::row;
    use iced_texture_cache::effect::Backdrop;

    let _restore = RestoreGpuTesting::save();
    iced_texture_cache::testing::force_surface_tiles(Some(256));

    let win_size = Size::new(600.0, 600.0);
    let w = win_size.width as u32;
    let red = Color::from_rgb8(240, 20, 20);
    let blue = Color::from_rgb8(20, 20, 240);

    let bg = row![solid(red, 300.0, 600.0), solid(blue, 300.0, 600.0)];
    // Child layer turns this into a grouped surface so `draw_grouped_surface_tiles` runs.
    let child = layer(space().width(600.0).height(600.0));
    let pane = layer(child)
        .backdrop(Backdrop::root())
        .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
        .genie(0.5, GenieShape::default());
    let scene: El<'static> = stack![bg, pane].into();

    let mut win = Window::new(headless_wgpu(), win_size, Color::WHITE);
    let shot = win.frame(scene);

    // Inverted RED = CYAN (R<60, G>180, B>180); inverted BLUE = YELLOW (R>180, G>180, B<60).
    let mut cyan_pixels = 0usize;
    let mut yellow_pixels = 0usize;
    for y in 0..600_u32 {
        for x in 0..600_u32 {
            let px = pixel(&shot, w, x, y);
            if px[0] < 60 && px[1] > 180 && px[2] > 180 {
                cyan_pixels += 1;
            }
            if px[0] > 180 && px[1] > 180 && px[2] < 60 {
                yellow_pixels += 1;
            }
        }
    }
    assert!(
        cyan_pixels > 5_000 && yellow_pixels > 5_000,
        "F2a WGPU: warped 600x600 tiled grouped surface must show BOTH inverted RED (cyan={cyan_pixels}) \
         AND inverted BLUE (yellow={yellow_pixels}) — right half must not stretch tile 0's 264x264 corner"
    );
}

/// F2b (WGPU): A `200x200` 3D context backdrop pane with `scale(2.0)` +
/// `backdrop_filter(Invert(1.0))` + live `genie(0.5)` over a two-tone backdrop
/// (RED on `x < 200`, BLUE on `x >= 200`) must sample `F`'s full `400x400`
/// device lattice on both halves!
#[test]
#[ignore = "needs a GPU adapter"]
fn f2b_wgpu_3d_context_scaled_backdrop_genie_samples_full_f_lattice() {
    use iced::widget::row;
    use iced_texture_cache::effect::Backdrop;
    use iced_texture_cache::transform::{TransformList, TransformOrigin};

    let win_size = Size::new(400.0, 400.0);
    let w = win_size.width as u32;
    let red = Color::from_rgb8(240, 20, 20);
    let blue = Color::from_rgb8(20, 20, 240);

    let bg = row![solid(red, 200.0, 400.0), solid(blue, 200.0, 400.0)];
    let pane = layer(space().width(200.0).height(200.0))
        .backdrop(Backdrop::root())
        .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
        .transform(TransformList::new().scale(2.0, 2.0))
        .transform_origin(TransformOrigin::TOP_LEFT)
        .genie(0.5, GenieShape::default());
    let scene: El<'static> =
        stack![bg, layer(pane).transform_style(TransformStyle::Preserve3d),].into();

    let mut win = Window::new(headless_wgpu(), win_size, Color::WHITE);
    let shot = win.frame(scene);

    let mut cyan_pixels = 0usize;
    let mut yellow_pixels = 0usize;
    for y in 0..400_u32 {
        for x in 0..400_u32 {
            let px = pixel(&shot, w, x, y);
            if px[0] < 60 && px[1] > 180 && px[2] > 180 {
                cyan_pixels += 1;
            }
            if px[0] > 180 && px[1] > 180 && px[2] < 60 {
                yellow_pixels += 1;
            }
        }
    }
    assert!(
        cyan_pixels > 2_000 && yellow_pixels > 2_000,
        "F2b WGPU: scaled(2.0) 3D context genie backdrop must show BOTH inverted RED (cyan={cyan_pixels}) \
         AND inverted BLUE (yellow={yellow_pixels}) — right half must not stretch local 200x200 corner"
    );
}

/// F3 (WGPU): Multi-part named backdrops (`backdrops.len() >= 2`) on a tiled
/// grouped surface and on a 3D context backdrop pane must not emit duplicate
/// non-`sample_only` `Reader` planes that multiply rounded-corner AA coverage
/// by `K`.
#[test]
#[ignore = "needs a GPU adapter"]
fn f3_wgpu_multipart_named_backdrop_grouped_and_3d_no_duplicate_reader_aa() {
    use iced_texture_cache::TextureCache;
    use iced_texture_cache::effect::Backdrop;
    use iced_texture_cache::testing::SnapshotTiling;

    let _restore = RestoreGpuTesting::save();
    let win_size = Size::new(300.0, 120.0);
    let w = win_size.width as u32;

    let render_case = |snapshot_side: u32, is_3d: bool| -> Vec<u8> {
        iced_texture_cache::testing::snapshot_tiling(SnapshotTiling::Tiles {
            side: snapshot_side,
            reuse: true,
        });
        iced_texture_cache::testing::force_surface_tiles(if is_3d { None } else { Some(64) });
        let source = TextureCache::new();
        let make_scene = || -> El<'static> {
            let src = layer(solid(Color::BLACK, 300.0, 120.0)).cache(source.clone());
            let pane_body: El<'static> = if is_3d {
                space().width(300.0).height(120.0).into()
            } else {
                layer(space().width(300.0).height(120.0)).into()
            };
            let pane = layer(pane_body)
                .backdrop(Backdrop::of(source.clone()))
                .backdrop_filter(FilterList::from(Filter::Invert(0.0)))
                .border_radius(24.0);
            let pane_el: El<'static> = if is_3d {
                layer(pane)
                    .transform_style(TransformStyle::Preserve3d)
                    .into()
            } else {
                pane.into()
            };
            stack![src, solid(Color::WHITE, 300.0, 120.0), pane_el].into()
        };
        let mut win = Window::new(headless_wgpu(), win_size, Color::WHITE);
        let _ = win.frame(make_scene());
        win.frame(make_scene())
    };

    for (label, is_3d) in [("grouped surface", false), ("3D context", true)] {
        let single_part = render_case(512, is_3d);
        let multi_part = render_case(100, is_3d);

        // Compare rounded-corner AA pixels in top-left corner [0..24, 0..24].
        let mut worst = 0u8;
        let mut worst_at = (0_u32, 0_u32);
        for y in 0..24_u32 {
            for x in 0..24_u32 {
                let a = pixel(&single_part, w, x, y);
                let b = pixel(&multi_part, w, x, y);
                let d = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
                if d > worst {
                    worst = d;
                    worst_at = (x, y);
                }
            }
        }
        assert!(
            worst <= 2,
            "F3 WGPU ({label}): multi-part named backdrop corner AA diverged from single-part \
             control by {worst} levels at {worst_at:?} (duplicate Reader planes multiplying coverage)"
        );
    }
}

/// F5 (WGPU): A `Strategy::Tiled` named source with `text_shadow` and live
/// `Warp::Genie` whose whole surface exceeds one texture (so full-surface
/// `prepare_recorded_surface_text_shadow` returns `None` and windowed
/// `prepare_windowed_text_shadow` succeeds) must still render into disjoint
/// snapshot parts on WGPU rather than drawing 0 pixels (blank).
#[test]
#[ignore = "needs a GPU adapter"]
fn f5_wgpu_tiled_named_source_windowed_text_shadow_genie_not_blank() {
    use iced_texture_cache::TextureCache;
    use iced_texture_cache::effect::{Backdrop, Mapping};
    use iced_texture_cache::testing::SnapshotTiling;

    let _restore = RestoreGpuTesting::save();
    iced_texture_cache::testing::force_tiles(true);
    // Narrow-tall 200x1200 tiled source (> TILE_TEXELS = 1024 so
    // `prepare_recorded_surface_text_shadow` returns `None`), while the
    // windowed inverse-demand target for a 256x256 snapshot part has width
    // <= 200 and height <= 500 (<= 1024, so `prepare_windowed_text_shadow`
    // returns `Some`!).
    iced_texture_cache::testing::snapshot_tiling(SnapshotTiling::Tiles {
        side: 256,
        reuse: true,
    });

    let source = TextureCache::new();
    let red = Color::from_rgb8(230, 20, 20);
    let blue = Color::from_rgb8(20, 40, 230);

    // At genie progress 0.3 toward TopLeft on a 200x1200 source, destination
    // y = 256..512 maps via inverse genie AND affine fallback into source
    // y > 850 — completely disjoint from snapshot part [0..256, 256..512]!
    let make_scene = || -> El<'static> {
        let src = layer(solid(blue, 200.0, 1200.0))
            .cache(source.clone())
            .text_shadow(TextShadow::new(Vector::new(12.0, 12.0), red))
            .genie(0.3, GenieShape::default());
        let reader = layer(space().width(256.0).height(256.0))
            .backdrop(
                Backdrop::of(source.clone())
                    .mapping(Mapping::with_translation(Vector::new(0.0, -256.0))),
            )
            .backdrop_filter(FilterList::from(Filter::Invert(0.0)));
        // Opaque white veil hides `src` itself so only `reader` is visible in [0..256]^2.
        stack![src, solid(Color::WHITE, 300.0, 1200.0), reader].into()
    };

    let win_size = Size::new(300.0, 1200.0);
    let w = win_size.width as u32;
    let mut win = Window::new(headless_wgpu(), win_size, Color::WHITE);
    let _ = win.frame(make_scene());
    let shot = win.frame(make_scene());

    // Reader is at [0..256, 0..256], displaying warped source at y = 256..512.
    let mut drawn_pixels = 0usize;
    for y in 0..256_u32 {
        for x in 0..256_u32 {
            let px = pixel(&shot, w, x, y);
            if px[0] < 240 || px[1] < 240 || px[2] < 240 {
                drawn_pixels += 1;
            }
        }
    }
    assert!(
        drawn_pixels > 200,
        "F5 WGPU: warped tiled named source with windowed text_shadow must render into disjoint \
         snapshot part y=256..512 (not blank), found only {drawn_pixels} non-white pixels"
    );
}

/// Site 6 (Issue 13): a `text_shadow` whose windowed input domain exceeds the
/// texture side limit (`!renderer.fits(in_size)` while `renderer.fits(out_size)`)
/// must evaluate via tiled GPU filtering instead of dropping the shadow, with
/// zero synchronous readbacks and exact pixel parity with the untiled GPU render.
#[test]
#[ignore = "needs a GPU adapter"]
fn site6_oversized_windowed_text_shadow_stays_on_gpu() {
    use iced::Padding;
    use iced::widget::container;
    use iced_texture_cache::testing::{
        gpu_filter_executor_fallbacks, surface_text_shadow_runs, synchronous_readbacks,
    };

    let _restore = RestoreGpuTesting::save();
    let win_size = Size::new(200.0, 48.0);
    let w = win_size.width as u32;
    let red = Color::from_rgb8(230, 20, 20);
    let green = Color::from_rgb8(0, 180, 0);

    let make_scene = || -> El<'static> {
        let content = container(solid(red, 20.0, 20.0))
            .padding(Padding {
                top: 14.0,
                right: 0.0,
                bottom: 0.0,
                left: 20.0,
            })
            .width(200.0)
            .height(48.0);
        // Offset +100px + blur 12px gives ~172px input span per 48px tile,
        // exceeding a 64-texel simulated limit while the 48px tile fits.
        // Adding a box_shadow routes `text_shadow` through
        // `surface_runs_text_shadow` -> `prepare_windowed_text_shadow_into`.
        let shadowed = layer(content)
            .box_shadow(BoxShadow::new(
                Vector::new(0.0, 2.0),
                Color::from_rgba8(0, 0, 0, 0.2),
            ))
            .text_shadow(TextShadow::new(Vector::new(100.0, 0.0), green).with_blur_radius(12.0))
            .opacity(0.99);
        shadowed.into()
    };

    iced_texture_cache::testing::force_tiles(false);
    iced_texture_cache::testing::force_surface_tiles(None);
    iced_texture_cache::testing::simulate_max_texture_size(None);
    let expected = Window::new(headless_wgpu(), win_size, Color::WHITE).frame(make_scene());
    let expected_shadow = pixel(&expected, w, 130, 24);
    assert!(
        expected_shadow[1] > expected_shadow[0] + 20
            && expected_shadow[1] > expected_shadow[2] + 20,
        "Site 6 untiled control must show green text_shadow at (130, 24), got {expected_shadow:?}"
    );

    iced_texture_cache::testing::force_tiles(true);
    iced_texture_cache::testing::force_surface_tiles(Some(48));
    iced_texture_cache::testing::simulate_max_texture_size(Some(64));
    let mut bounded_win = Window::new(headless_wgpu(), win_size, Color::WHITE);
    let before_runs = surface_text_shadow_runs();
    let before_sync = synchronous_readbacks();
    let before_exec = gpu_filter_executor_fallbacks();
    let started = std::time::Instant::now();
    let actual = bounded_win.frame(make_scene());
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "Site 6 tiled GPU text_shadow took too long"
    );

    assert!(
        surface_text_shadow_runs() > before_runs,
        "Site 6 must execute surface text_shadow filter instead of dropping it"
    );
    assert_eq!(synchronous_readbacks() - before_sync, 0);
    assert_eq!(gpu_filter_executor_fallbacks() - before_exec, 0);

    let mut worst = 0_u8;
    let mut diffs = 0usize;
    for y in 0..48_u32 {
        for x in 0..200_u32 {
            let a = pixel(&actual, w, x, y);
            let b = pixel(&expected, w, x, y);
            let d = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
            if d > 1 {
                diffs += 1;
            }
            worst = worst.max(d);
        }
    }
    let actual_shadow = pixel(&actual, w, 130, 24);
    assert!(
        actual_shadow[1] > actual_shadow[0] + 20 && actual_shadow[1] > actual_shadow[2] + 20,
        "Site 6 tiled GPU render must preserve green text_shadow at (130, 24), got {actual_shadow:?}"
    );
    assert!(
        worst <= 1,
        "Site 6 tiled GPU text_shadow differed from untiled reference by {worst} levels across {diffs} px"
    );
}

/// Real-GPU parity regression test for large & high-blur rounded box shadows
/// (outer & inset, `600×400` and `200×120`, `blur = 32, 64`, `r = 12, 24, 48`,
/// and non-uniform `[8, 16, 24, 32]`), exercising the 4-quad hollow frame,
/// horizontal collapse, single-side corner saturation, and adaptive quadrature.
#[test]
#[ignore = "needs a GPU adapter"]
#[allow(clippy::too_many_lines)]
fn wgpu_large_high_blur_rounded_shadows_match_f64_reference_and_tiny_skia() {
    use iced::Rectangle;
    use iced_animate::Corners;
    use iced_animate::shadow::BoxShadowList;
    use iced_texture_cache::PixelSnap;

    use super::reference::render_box_shadow_scene_f64;

    struct LargeCase {
        name: &'static str,
        canvas: Size,
        border: Rectangle,
        corners: Corners,
        shadows: BoxShadowList,
    }

    let nonuniform = Corners {
        top_left: Vector::new(8.0, 8.0),
        top_right: Vector::new(16.0, 16.0),
        bottom_right: Vector::new(24.0, 24.0),
        bottom_left: Vector::new(32.0, 32.0),
    };

    let cases = [
        LargeCase {
            name: "outer_200x120_blur32_r12",
            canvas: Size::new(320.0, 240.0),
            border: Rectangle::new(Point::new(60.0, 60.0), Size::new(200.0, 120.0)),
            corners: Corners::from(12.0),
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(0.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.45))
                    .with_blur_radius(32.0),
            ),
        },
        LargeCase {
            name: "outer_200x120_blur64_r48",
            canvas: Size::new(440.0, 360.0),
            border: Rectangle::new(Point::new(120.0, 120.0), Size::new(200.0, 120.0)),
            corners: Corners::from(48.0),
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(0.0, 4.0), Color::from_rgba(0.05, 0.1, 0.3, 0.5))
                    .with_blur_radius(64.0),
            ),
        },
        LargeCase {
            name: "inset_200x120_blur32_r24",
            canvas: Size::new(240.0, 160.0),
            border: Rectangle::new(Point::new(20.0, 20.0), Size::new(200.0, 120.0)),
            corners: Corners::from(24.0),
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(2.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.55))
                    .with_blur_radius(32.0)
                    .inset(),
            ),
        },
        LargeCase {
            name: "inset_200x120_blur64_r48",
            canvas: Size::new(240.0, 160.0),
            border: Rectangle::new(Point::new(20.0, 20.0), Size::new(200.0, 120.0)),
            corners: Corners::from(48.0),
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(0.0, 4.0), Color::from_rgba(0.2, 0.1, 0.4, 0.55))
                    .with_blur_radius(64.0)
                    .inset(),
            ),
        },
        LargeCase {
            name: "outer_600x400_blur32_r24_hollow",
            canvas: Size::new(720.0, 520.0),
            border: Rectangle::new(Point::new(60.0, 60.0), Size::new(600.0, 400.0)),
            corners: Corners::from(24.0),
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(0.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.4))
                    .with_blur_radius(32.0),
            ),
        },
        LargeCase {
            name: "inset_600x400_blur32_r48_hollow",
            canvas: Size::new(640.0, 440.0),
            border: Rectangle::new(Point::new(20.0, 20.0), Size::new(600.0, 400.0)),
            corners: Corners::from(48.0),
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(0.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.5))
                    .with_blur_radius(32.0)
                    .inset(),
            ),
        },
        LargeCase {
            name: "outer_nonuniform_8_16_24_32_blur32",
            canvas: Size::new(340.0, 260.0),
            border: Rectangle::new(Point::new(70.0, 70.0), Size::new(200.0, 120.0)),
            corners: nonuniform,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(3.0, 5.0), Color::from_rgba(0.1, 0.2, 0.5, 0.5))
                    .with_blur_radius(32.0),
            ),
        },
        LargeCase {
            name: "inset_nonuniform_8_16_24_32_blur32",
            canvas: Size::new(240.0, 160.0),
            border: Rectangle::new(Point::new(20.0, 20.0), Size::new(200.0, 120.0)),
            corners: nonuniform,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(3.0, 5.0), Color::from_rgba(0.1, 0.2, 0.5, 0.5))
                    .with_blur_radius(32.0)
                    .inset(),
            ),
        },
    ];

    for case in &cases {
        let build = || -> El<'static> {
            at(
                layer(space().width(case.border.width).height(case.border.height))
                    .pixel_snap(PixelSnap::Never)
                    .border_radius(case.corners)
                    .box_shadow(case.shadows.clone()),
                case.border.x,
                case.border.y,
            )
        };
        let bg = Color::WHITE;
        let gpu_renderer = headless_wgpu();
        let gpu_space = Space::of(&gpu_renderer);
        let mut gpu_win = Window::new(gpu_renderer, case.canvas, bg);
        let gpu_shot = gpu_win.frame(build());

        let w = case.canvas.width as usize;
        let h = case.canvas.height as usize;
        let want_gpu = render_box_shadow_scene_f64(
            w,
            h,
            1.0,
            bg,
            case.border,
            case.corners,
            None,
            &case.shadows,
            gpu_space,
        );
        assert_close(
            &gpu_shot,
            &want_gpu,
            shadow_vs_reference_tolerance(gpu_space),
            &format!("{} ({gpu_space:?}) against f64 reference", case.name),
        );

        #[cfg(feature = "tiny-skia")]
        {
            let mut cpu_win = Window::new(luminate_testkit::gpu::tiny_skia(), case.canvas, bg);
            let cpu_shot = cpu_win.frame(build());
            let want_cpu = render_box_shadow_scene_f64(
                w,
                h,
                1.0,
                bg,
                case.border,
                case.corners,
                None,
                &case.shadows,
                Space::Encoded,
            );
            assert_close(
                &cpu_shot,
                &want_cpu,
                shadow_vs_reference_tolerance(Space::Encoded),
                &format!("{} (tiny-skia) against f64 reference", case.name),
            );
            match gpu_space {
                Space::Encoded => {
                    assert_close(
                        &gpu_shot,
                        &cpu_shot,
                        CROSS_BACKEND,
                        &format!("{} wgpu (web-colors) against tiny-skia", case.name),
                    );
                }
                Space::Linear => {
                    let mut worst_same = 0_u8;
                    for ((g, c), (rl, re)) in gpu_shot
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(cpu_shot.as_chunks::<4>().0)
                        .zip(
                            want_gpu
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .zip(want_cpu.as_chunks::<4>().0),
                        )
                    {
                        if rl == re {
                            for ch in 0..4 {
                                worst_same = worst_same.max(g[ch].abs_diff(c[ch]));
                            }
                        }
                    }
                    assert!(
                        worst_same <= CROSS_BACKEND.levels,
                        "{}: wgpu vs tiny-skia diverged by {worst_same} levels",
                        case.name
                    );
                }
            }
        }
    }
}
