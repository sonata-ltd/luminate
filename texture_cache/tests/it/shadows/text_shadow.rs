//! `Layer::text_shadow` integration tests (run on both `tiny-skia` and `wgpu`):
//! - Single `Layer::text_shadow` over recorded text and alpha geometry matches
//!   `Layer::filter(Filter::DropShadow(sigma = blur_radius / 2.0))` pixel for
//!   pixel (`EXACT`);
//! - Multiple `Layer::text_shadow`s cast independently from the original alpha
//!   (zero shadow-of-shadow at `(+10, +10)` for `(+10, 0)` + `(0, +10)`) and
//!   paint in CSS front-to-back order (first shadow in list on top).

use iced::widget::{container, text};
use iced::{Color, Padding, Size, Vector};
use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::shadow::{TextShadow, TextShadowList};
use iced_animate::values::Length;
use iced_texture_cache::{Renderer, layer};
use luminate_testkit::tolerance::{assert_category, assert_exact, pixel, rgb};

use super::{El, Window, at, solid};

const RED: Color = Color::from_rgb8(220, 30, 30);
const BLUE: Color = Color::from_rgb8(30, 60, 220);

pub(super) fn assert_single_text_shadow_matches_drop_shadow(make_renderer: fn() -> Renderer) {
    let win_size = Size::new(140.0, 96.0);
    let offset = Vector::new(6.0, 5.0);
    let blur_radius = 8.0_f32;
    let colour = Color::from_rgba(0.1, 0.25, 0.85, 0.75);

    let ts = TextShadow::new(offset, colour).with_blur_radius(blur_radius);
    let ds = DropShadow::new(offset, colour).with_blur(Length::px(blur_radius / 2.0));

    // 1. Real recorded text widget.
    let make_text = || -> El<'static> { text("Shadow").size(28).color(Color::BLACK).into() };
    let mut win_ts = Window::new(make_renderer(), win_size, Color::WHITE);
    let ts_text_shot = win_ts.frame(at(
        layer(make_text()).text_shadow(TextShadowList::from(ts)),
        20.0,
        24.0,
    ));
    let mut win_ds = Window::new(make_renderer(), win_size, Color::WHITE);
    let ds_text_shot = win_ds.frame(at(
        layer(make_text()).filter(FilterList::from(Filter::DropShadow(ds))),
        20.0,
        24.0,
    ));
    assert_exact(
        &ts_text_shot,
        &ds_text_shot,
        "single text_shadow on recorded text must match Filter::DropShadow pixel-for-pixel",
    );
    assert!(
        ts_text_shot
            .as_chunks::<4>()
            .0
            .iter()
            .any(|px| px[2] > px[0].saturating_add(25)),
        "text_shadow must actually paint visible blue shadow pixels"
    );

    // 2. Crisp alpha shape inside transparent layer bounds.
    let make_glyph = || -> El<'static> {
        container(solid(Color::from_rgb8(30, 30, 30), 24.0, 18.0))
            .padding(Padding::new(6.0))
            .into()
    };
    let mut win_ts = Window::new(make_renderer(), win_size, Color::WHITE);
    let ts_shape_shot = win_ts.frame(at(
        layer(make_glyph()).text_shadow(TextShadowList::from(ts)),
        32.0,
        24.0,
    ));
    let mut win_ds = Window::new(make_renderer(), win_size, Color::WHITE);
    let ds_shape_shot = win_ds.frame(at(
        layer(make_glyph()).filter(FilterList::from(Filter::DropShadow(ds))),
        32.0,
        24.0,
    ));
    assert_exact(
        &ts_shape_shot,
        &ds_shape_shot,
        "single text_shadow on alpha shape must match Filter::DropShadow pixel-for-pixel",
    );
}

pub(super) fn assert_multiple_text_shadows_independent_and_ordered(
    make_renderer: fn() -> Renderer,
) {
    let win_size = Size::new(110.0, 110.0);
    let w = win_size.width as u32;

    // Case 1: Independence — square [30..42, 30..42], shadow A at (+10, 0) red,
    // shadow B at (0, +10) blue.
    // A covers [40..52, 30..42]; B covers [30..42, 40..52].
    // A chained (non-independent) shadow of A by B would land at (+10, +10) =
    // [40..52, 40..52], e.g. (46, 46). Because shadows are independent, (46, 46)
    // MUST stay pure white!
    let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
    let shot = win.frame(at(
        layer(solid(Color::BLACK, 12.0, 12.0)).text_shadow(TextShadowList::new([
            TextShadow::new(Vector::new(10.0, 0.0), RED),
            TextShadow::new(Vector::new(0.0, 10.0), BLUE),
        ])),
        30.0,
        30.0,
    ));
    assert_category(
        rgb(pixel(&shot, w, 35, 35)),
        [0, 0, 0],
        "original content stays on top",
    );
    assert_category(
        rgb(pixel(&shot, w, 46, 35)),
        [220, 30, 30],
        "shadow A at (+10, 0) is red",
    );
    assert_category(
        rgb(pixel(&shot, w, 35, 46)),
        [30, 60, 220],
        "shadow B at (0, +10) is blue",
    );
    assert_eq!(
        pixel(&shot, w, 46, 46),
        [255, 255, 255, 255],
        "no shadow of A may be cast at (+10, +10): shadows must read original alpha independently"
    );

    // Case 2: CSS front-to-back order where A and B overlap outside the glyph.
    // Square [30..42, 30..42]:
    //   A at (+14, 0) red  -> [44..56, 30..42] (first in list: ON TOP)
    //   B at (+18, 0) blue -> [48..60, 30..42] (second in list: UNDERNEATH A)
    // Overlap at (50, 35) MUST be red; B-only at (58, 35) MUST be blue.
    let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
    let order_shot = win.frame(at(
        layer(solid(Color::BLACK, 12.0, 12.0)).text_shadow(TextShadowList::new([
            TextShadow::new(Vector::new(14.0, 0.0), RED),
            TextShadow::new(Vector::new(18.0, 0.0), BLUE),
        ])),
        30.0,
        30.0,
    ));
    assert_category(
        rgb(pixel(&order_shot, w, 50, 35)),
        [220, 30, 30],
        "first text_shadow (A, red) must paint on top of second (B, blue) in overlap",
    );
    assert_category(
        rgb(pixel(&order_shot, w, 58, 35)),
        [30, 60, 220],
        "second text_shadow (B, blue) must show beyond first",
    );

    // Case 3: Independence with non-zero blur (blur_radius = 4.0, sigma = 2.0,
    // reach = 7 px): A at (+20, 0) red, B at (0, +20) blue -> at (56, 56) both
    // A and B are 14 px away (> 7 px reach), so (56, 56) MUST stay exact white.
    let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
    let blurred_shot = win.frame(at(
        layer(solid(Color::BLACK, 12.0, 12.0)).text_shadow(TextShadowList::new([
            TextShadow::new(Vector::new(20.0, 0.0), RED).with_blur_radius(4.0),
            TextShadow::new(Vector::new(0.0, 20.0), BLUE).with_blur_radius(4.0),
        ])),
        30.0,
        30.0,
    ));
    assert_category(
        rgb(pixel(&blurred_shot, w, 56, 36)),
        [220, 30, 30],
        "blurred shadow A is red",
    );
    assert_category(
        rgb(pixel(&blurred_shot, w, 36, 56)),
        [30, 60, 220],
        "blurred shadow B is blue",
    );
    assert_eq!(
        pixel(&blurred_shot, w, 56, 56),
        [255, 255, 255, 255],
        "blurred multiple text_shadows must not cast shadow of A at (+20, +20)"
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_single_text_shadow_matches_drop_shadow_filter_exactly() {
    assert_single_text_shadow_matches_drop_shadow(luminate_testkit::gpu::tiny_skia);
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_multiple_text_shadows_are_independent_and_ordered() {
    assert_multiple_text_shadows_independent_and_ordered(luminate_testkit::gpu::tiny_skia);
}

#[cfg(feature = "tiny-skia")]
struct RestoreTesting {
    max_texture_size: Option<u32>,
    force_tiles: bool,
    snapshot_tiling: iced_texture_cache::testing::SnapshotTiling,
}

#[cfg(feature = "tiny-skia")]
impl RestoreTesting {
    fn save() -> Self {
        Self {
            max_texture_size: iced_texture_cache::testing::simulated_max_texture_size(),
            force_tiles: iced_texture_cache::testing::force_tiles_setting(),
            snapshot_tiling: iced_texture_cache::testing::snapshot_tiling_setting(),
        }
    }
}

#[cfg(feature = "tiny-skia")]
impl Drop for RestoreTesting {
    fn drop(&mut self) {
        iced_texture_cache::testing::simulate_max_texture_size(self.max_texture_size);
        iced_texture_cache::testing::force_tiles(self.force_tiles);
        iced_texture_cache::testing::snapshot_tiling(self.snapshot_tiling);
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
fn r5_tiny_skia_minified_backdrop_border_radius_genie_warps_and_rounds_both_p_and_f() {
    use iced_texture_cache::effect::Backdrop;
    use iced_texture_cache::transform::{TransformList, TransformOrigin};
    use iced_texture_cache::{GenieShape, stack};

    let win_size = Size::new(200.0, 200.0);
    let w = win_size.width as u32;
    let red = Color::from_rgb8(230, 30, 30);
    let green_tint = Color::from_rgba8(20, 220, 40, 0.5);
    let is_red = |px: [u8; 4]| px[0] > 180 && px[1] < 70 && px[2] < 70;

    // Flat 2D minified layer (scale 0.4 on 400x400 -> unwarped [10..170]^2)
    // with backdrop_filter(Invert(1.0)) + border_radius(80) + live genie(0.5)
    // + translucent green fill P.
    // On TinySkia, genie(0.5) uses its affine stand-in which shrinks the box
    // well away from (160, 160), AND P+F must keep the 80px logical (32px
    // scaled) rounded corners!
    let build = |scale: f32, side: f32, radius: f32| -> El<'static> {
        let pane = layer(solid(green_tint, side, side))
            .border_radius(radius)
            .backdrop(Backdrop::root())
            .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
            .transform(TransformList::new().scale(scale, scale))
            .transform_origin(TransformOrigin::TOP_LEFT)
            .genie(0.5, GenieShape::default());
        stack![solid(red, 200.0, 200.0), at(pane, 10.0, 10.0)].into()
    };

    // Unminified 1.0x control (160x160, radius 32) takes placement.rs which
    // already applies the TinySkia affine stand-in and rounded corners to both P and F.
    let mut win_ctrl = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let shot_ctrl = win_ctrl.frame(build(1.0, 160.0, 32.0));

    let mut win_min = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let shot_min = win_min.frame(build(0.4, 400.0, 80.0));

    // (160, 160) is inside the unwarped [10..170]^2 box, but OUTSIDE the genie
    // affine stand-in: MUST stay pure RED (neither P nor F may stay unwarped!).
    let ctrl_out = pixel(&shot_ctrl, w, 160, 160);
    let min_out = pixel(&shot_min, w, 160, 160);
    assert!(
        is_red(ctrl_out),
        "control (160, 160) outside genie affine must be RED, got {ctrl_out:?}"
    );
    assert!(
        is_red(min_out),
        "TinySkia minified genie+backdrop+border_radius at (160, 160) must be warped away \
         (stay RED), got {min_out:?}"
    );

    // Top-left corner (11, 11) of the warped box is cut out by the rounded corner
    // (radius 32px in destination space): MUST stay pure RED (P's corners must not
    // be dropped when !corners_in_surface)!
    let ctrl_corner = pixel(&shot_ctrl, w, 11, 11);
    let min_corner = pixel(&shot_min, w, 11, 11);
    assert!(
        is_red(ctrl_corner),
        "control top-left rounded corner (11, 11) must stay RED, got {ctrl_corner:?}"
    );
    assert!(
        is_red(min_corner),
        "TinySkia minified genie+backdrop+border_radius top-left corner (11, 11) must stay \
         rounded (RED, not green P), got {min_corner:?}"
    );

    // Also verify the minified layer actually renders warped P+F inside the genie box
    // (a pixel where the control is visibly non-red must also be non-red in minified).
    let mut inside_pt = None;
    for y in 10..150_u32 {
        for x in 10..150_u32 {
            let p = pixel(&shot_ctrl, w, x, y);
            if !is_red(p) && p[1] > 180 {
                inside_pt = Some((x, y));
                break;
            }
        }
        if inside_pt.is_some() {
            break;
        }
    }
    let (ix, iy) = inside_pt.expect("control must render warped P+F interior");
    let min_in = pixel(&shot_min, w, ix, iy);
    assert!(
        !is_red(min_in) && min_in[1] > 180,
        "TinySkia minified genie+backdrop+border_radius interior ({ix}, {iy}) must match warped \
         P+F, got {min_in:?} vs ctrl {:?}",
        pixel(&shot_ctrl, w, ix, iy)
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn r6_draw_surface_layers_does_not_double_expand_text_shadow_region() {
    use iced_animate::shadow::BoxShadow;

    let _restore = RestoreTesting::save();
    // Layer is 200x100 with text_shadow offset=(100, 0) (total needed width ~300)
    // and box_shadow (forces surface_runs_text_shadow) plus a child Layer member
    // (forces has_members == true so draw_surface_layers takes the record_content_surface
    // branch). With max_texture_size = 350, the single-expanded region (300x104) fits,
    // whereas double-expanding region by text_shadow_outset again (~400) overflows 350
    // and silently drops text_shadow!
    iced_texture_cache::testing::simulate_max_texture_size(Some(350));

    let win_size = Size::new(340.0, 140.0);
    let w = win_size.width as u32;
    let child = layer(solid(Color::BLACK, 40.0, 40.0));
    let parent = layer(
        container(child)
            .width(200.0)
            .height(100.0)
            .padding(Padding::new(10.0)),
    )
    .box_shadow(BoxShadow::new(
        Vector::new(0.0, 2.0),
        Color::from_rgb8(0, 0, 200),
    ))
    .text_shadow(TextShadow::new(Vector::new(100.0, 0.0), RED));

    let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let shot = win.frame(at(parent, 10.0, 10.0));

    // Parent at [10..210, 10..110]; child at [20..60, 20..60];
    // child's text_shadow offset (+100, 0) lands at [120..160, 20..60] (red!).
    let px = pixel(&shot, w, 140, 40);
    assert!(
        px[0] > 180 && px[1] < 60 && px[2] < 60,
        "text_shadow must NOT be dropped by double-expansion under max_texture_size=350 at (140, 40), got {px:?}"
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn r7_overflowing_member_text_shadow_is_not_clipped_in_surface() {
    use iced_animate::shadow::BoxShadow;
    use iced_texture_cache::transform::TransformList;

    // 100x100 parent P (no border_radius) at (10, 10) -> [10..110, 10..110],
    // with text_shadow(offset: (+50, 0), blur: 0, RED) + box_shadow (so
    // surface_runs_text_shadow is true).
    // Child Layer member M is 80x40 translated by (+120, +20) -> local x = 120..200
    // (window x = 130..210, y = 30..70), overflowing P's 100x100 box!
    // M's text_shadow at (+50, 0) lands at local x = 170..250 -> window x = 180..260,
    // and specifically x = 210..260 (local 200..250) lies strictly BEYOND M's own bounds!
    let win_size = Size::new(280.0, 140.0);
    let w = win_size.width as u32;
    let member = layer(solid(Color::BLACK, 80.0, 40.0))
        .transform(TransformList::new().translate(120.0, 20.0));
    let parent = layer(container(member).width(100.0).height(100.0))
        .box_shadow(BoxShadow::new(
            Vector::new(0.0, 4.0),
            Color::from_rgb8(0, 0, 200),
        ))
        .text_shadow(TextShadow::new(Vector::new(50.0, 0.0), RED));

    let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let shot = win.frame(at(parent, 10.0, 10.0));

    // Verify M itself rendered at window (160, 50) (local 150, 40).
    assert_category(
        rgb(pixel(&shot, w, 160, 50)),
        [0, 0, 0],
        "overflowing member M must render at window (160, 50)",
    );
    // Verify M's red text_shadow rendered unclipped at window (230, 50) (local 220, 40).
    let shadow_px = pixel(&shot, w, 230, 50);
    assert!(
        shadow_px[0] > 180 && shadow_px[1] < 60 && shadow_px[2] < 60,
        "overflowing member M's red text_shadow must render unclipped at window (230, 50), got {shadow_px:?}"
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn r8_tiled_named_backdrop_source_text_shadow_no_seam_clipping() {
    use iced::widget::{column, space};
    use iced_texture_cache::TextureCache;
    use iced_texture_cache::effect::{Backdrop, Mapping};
    use iced_texture_cache::testing::SnapshotTiling;

    let _restore = RestoreTesting::save();
    iced_texture_cache::testing::force_tiles(true);
    iced_texture_cache::testing::snapshot_tiling(SnapshotTiling::Tiles {
        side: 512,
        reuse: true,
    });

    let source = TextureCache::new();
    // Wide 1100x80 source (> TILE_TEXELS = 1024 so Strategy::Tiled activates!)
    // crossing the 512px snapshot tile seam.
    // With text_shadow(offset: (+20, 0), blur_radius: 4, RED), blur pad is ~7px,
    // so extent.x is around -7..1127 and snapshot part[0] ends around x = 505.
    // Place the black glyph block at source-local x = 480..498, y = 20..60
    // (100% left of the part[0]/part[1] seam!) so its (+20, 0) red text_shadow
    // lands at x = 500..518, crossing squarely into part[1] (e.g. x = 514)!
    let make_scene = || -> El<'static> {
        let src_content = container(solid(Color::BLACK, 18.0, 40.0))
            .padding(Padding {
                top: 20.0,
                right: 0.0,
                bottom: 0.0,
                left: 480.0,
            })
            .width(1100.0)
            .height(80.0);
        let src_layer = layer(src_content)
            .cache(source.clone())
            .text_shadow(TextShadow::new(Vector::new(20.0, 0.0), RED).with_blur_radius(4.0));
        // Reader pane of size 100x80 placed below source at window y = 80..160,
        // mapping source-local x = 470..570 -> reader x = 0..100, so:
        // - glyph at source x = 488 -> window (18, 120)
        // - shadow across seam at source x = 514 -> window (44, 120)!
        let reader = layer(space().width(100.0).height(80.0))
            .backdrop(
                Backdrop::of(source.clone())
                    .mapping(Mapping::with_translation(Vector::new(-470.0, 0.0))),
            )
            .backdrop_filter(FilterList::new([Filter::Invert(0.0)]));
        column![src_layer, reader].into()
    };

    let win_size = Size::new(1120.0, 180.0);
    let w = win_size.width as u32;
    let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let _ = win.frame(make_scene());
    let shot = win.frame(make_scene());

    // Source glyph at local (488, 40) -> window (18, 120): black.
    assert_category(
        rgb(pixel(&shot, w, 18, 120)),
        [0, 0, 0],
        "named tiled source glyph must appear in reader at window (18, 120)",
    );
    // Red text_shadow across the 512px seam at local (514, 40) -> window (44, 120): RED!
    let seam_px = pixel(&shot, w, 44, 120);
    assert!(
        seam_px[0] > 180 && seam_px[1] < 60 && seam_px[2] < 60,
        "tiled named backdrop source text_shadow must NOT clip across the snapshot seam \
         at source-local (514, 40) / window (44, 120), got {seam_px:?}"
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn r8_tiled_named_backdrop_source_text_shadow_with_genie_not_double_warped() {
    use iced::widget::{column, space};
    use iced_texture_cache::effect::{Backdrop, Mapping};
    use iced_texture_cache::{GenieShape, TextureCache};

    let _restore = RestoreTesting::save();
    // Source width 1100 (> TILE_TEXELS = 1024 so force_tiles(true) activates Strategy::Tiled!).
    let win_size = Size::new(1140.0, 260.0);
    let w = win_size.width as u32;

    let run = |tiled: bool| -> Vec<u8> {
        iced_texture_cache::testing::force_tiles(tiled);
        let source = TextureCache::new();
        let make_scene = || -> El<'static> {
            let src_layer = layer(solid(BLUE, 1100.0, 100.0))
                .cache(source.clone())
                .text_shadow(TextShadow::new(Vector::new(6.0, 6.0), RED))
                .genie(0.5, GenieShape::default());
            let reader = layer(space().width(1140.0).height(120.0))
                .backdrop(
                    Backdrop::of(source.clone())
                        .mapping(Mapping::with_translation(Vector::new(10.0, 10.0))),
                )
                .backdrop_filter(FilterList::new([Filter::Invert(0.0)]));
            column![
                container(src_layer).padding(10).width(1140.0).height(120.0),
                reader,
            ]
            .into()
        };
        let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
        let _ = win.frame(make_scene());
        win.frame(make_scene())
    };

    // Non-tiled source applies genie(0.5) ONCE; tiled source MUST produce the
    // exact same single-warped image inside the reader pane (not double-warped!).
    let single_shot = run(false);
    let tiled_shot = run(true);

    // Compare the reader region x = 0..1140, y = 120..240.
    let mut diffs = 0usize;
    let mut max_diff = 0u8;
    for y in 120..240_u32 {
        for x in 0..1140_u32 {
            let a = pixel(&single_shot, w, x, y);
            let b = pixel(&tiled_shot, w, x, y);
            let d = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
            if d > 2 {
                diffs += 1;
                max_diff = max_diff.max(d);
            }
        }
    }
    assert_eq!(
        diffs, 0,
        "tiled named backdrop source with text_shadow + genie(0.5) must match single-warped \
         non-tiled control (found {diffs} differing pixels, max channel diff {max_diff})"
    );
}

/// F6: Chunked tiled named source with fractional text-shadow outset
/// (`offset = (-10.5, 0.0)`) must snap `whole` to the same texel grid as the
/// chunks so a crisp 1px vertical stroke stays crisp (not shifted 0.5px and
/// smeared 50/50 across two adjacent columns).
#[cfg(feature = "tiny-skia")]
#[test]
fn f6_chunked_tiled_named_source_fractional_text_shadow_no_half_pixel_shift() {
    use iced::widget::{column, space};
    use iced_texture_cache::TextureCache;
    use iced_texture_cache::effect::{Backdrop, Mapping};
    use iced_texture_cache::testing::SnapshotTiling;

    let _restore = RestoreTesting::save();
    iced_texture_cache::testing::force_tiles(true);
    // Force `prepare_windowed_text_shadow` to exceed one texture on a full
    // 256px-wide snapshot part (256 + 61px outset = 317 > 256), entering the
    // chunked loop in `draw_source_own_plane`.
    iced_texture_cache::testing::simulate_max_texture_size(Some(256));
    iced_texture_cache::testing::snapshot_tiling(SnapshotTiling::Tiles {
        side: 256,
        reuse: true,
    });

    let source = TextureCache::new();
    let make_scene = || -> El<'static> {
        let stroke = container(solid(Color::BLACK, 1.0, 40.0))
            .padding(Padding {
                top: 20.0,
                right: 0.0,
                bottom: 0.0,
                left: 200.0,
            })
            .width(1100.0)
            .height(80.0);
        let src_layer = layer(stroke)
            .cache(source.clone())
            .text_shadow(TextShadow::new(Vector::new(-130.5, 0.0), RED));
        // Reader spans 320px (mapping source x = 0..320 -> reader x = 0..320),
        // so the 1px black stroke at source x = 200 lands at window (200, 120)
        // and its red text shadow lands at x = 69..70.
        let reader = layer(space().width(320.0).height(80.0))
            .backdrop(
                Backdrop::of(source.clone())
                    .mapping(Mapping::with_translation(Vector::new(0.0, 0.0))),
            )
            .backdrop_filter(FilterList::new([Filter::Invert(0.0)]));
        column![src_layer, reader].into()
    };

    let win_size = Size::new(1120.0, 180.0);
    let w = win_size.width as u32;
    let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let _ = win.frame(make_scene());
    let shot = win.frame(make_scene());

    let shadow_px = pixel(&shot, w, 70, 120);
    let left = pixel(&shot, w, 199, 120);
    let on = pixel(&shot, w, 200, 120);
    let right = pixel(&shot, w, 201, 120);
    assert!(
        shadow_px[0] > 100 && shadow_px[2] < 180,
        "F6: red text shadow must actually render at x=70, got {shadow_px:?}"
    );
    assert!(
        on[0] < 15 && on[1] < 15 && on[2] < 15,
        "F6: crisp 1px stroke at x=200 must stay solid black (no 0.5px shift), got left={left:?}, on={on:?}, right={right:?}"
    );
    assert!(
        left[0] > 240
            && left[1] > 240
            && left[2] > 240
            && right[0] > 240
            && right[1] > 240
            && right[2] > 240,
        "F6: neighbours of 1px stroke at x=199,201 must stay pure white (no 0.5px smear), got left={left:?}, on={on:?}, right={right:?}"
    );
}
