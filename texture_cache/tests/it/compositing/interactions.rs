//! Cross-feature compositing interaction matrix (CPU `tiny-skia` + shared
//! assertions reused by `compositing::gpu`):
//! - `backdrop_filter(Invert(1.0))` + `clip_path(circle)` / `mask`
//!   (W3C `source-over` compositing, zero clear-colour holes);
//! - `backdrop_filter(Invert(1.0))` + `clip_path(circle)` + `mix_blend_mode(Screen)`;
//! - `filter(Invert(1.0))` + `clip_path(circle)`;
//! - outer `box_shadow` + `clip_path(inset(0))`;
//! - Full kitchen-sink cross-feature matrix combining
//!   `backdrop_filter(Invert(1.0))` + `border_radius` + `clip_path` + `mask` +
//!   `box_shadow` + `text_shadow` + `filter` + `mix_blend_mode` + `genie` +
//!   `Preserve3d`.

use iced::advanced::image;
use iced::widget::space;
use iced::{Color, Degrees, Size, Vector};
use iced_animate::compositing::blend::composite_srgb_premul_f64;
use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::shadow::{BoxShadow, TextShadow};
use iced_animate::transform::TransformList;
use iced_animate::transform::scene::TransformStyle;
use iced_animate::values::{Length, LengthPercentage};
use iced_texture_cache::effect::Backdrop;
use iced_texture_cache::{
    BlendMode, ClipPath, GenieShape, Inset, Layer, MaskLayer, MaskList, MaskMode, MaskSize,
    Position, Renderer, ShapeRadius, TextureCache, layer, stack,
};
use luminate_testkit::tolerance::pixel;

use super::{RestoreMaxTextureSize, Window, assert_pixel_near, at, expected_rgba8, solid};

#[allow(clippy::too_many_lines)]
pub(super) fn assert_clip_mask_interactions(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(80.0, 80.0);
    let bg = Color::from_rgb(0.8, 0.2, 0.1);
    let bg_px = expected_rgba8(BlendMode::Normal, bg, Color::TRANSPARENT, 1.0);
    let inv_bg = Color::from_rgb(0.2, 0.8, 0.9);
    let inv_px = expected_rgba8(BlendMode::Normal, inv_bg, Color::TRANSPARENT, 1.0);

    // 1. `backdrop_filter(Invert(1.0))` + `clip_path(circle(20px at 50% 50%))`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(space().width(60.0).height(60.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .clip_path(ClipPath::circle(ShapeRadius::px(20.0), Position::center())),
                10.0,
                10.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            inv_px,
            3,
            &format!("{backend} backdrop_filter + clip_path inside circle"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 14, 14),
            bg_px,
            3,
            &format!("{backend} backdrop_filter + clip_path outside circle (no hole)"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 4, 4),
            bg_px,
            2,
            &format!("{backend} backdrop_filter + clip_path outside layer"),
        );
    }

    // 2. `backdrop_filter(Invert(1.0))` + `mask` (left opaque, right transparent)
    {
        let handle = image::Handle::from_rgba(2, 1, vec![255, 255, 255, 255, 0, 0, 0, 0]);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(space().width(60.0).height(60.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .mask(MaskList::from(
                        MaskLayer::image(handle)
                            .with_mode(MaskMode::Alpha)
                            .with_size(MaskSize::explicit(
                                LengthPercentage::fraction(1.0),
                                LengthPercentage::fraction(1.0),
                            )),
                    )),
                10.0,
                10.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 18, 40),
            inv_px,
            3,
            &format!("{backend} backdrop_filter + mask opaque side"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 62, 40),
            bg_px,
            3,
            &format!("{backend} backdrop_filter + mask transparent side (no hole)"),
        );
    }

    // 3. `backdrop_filter(Invert(1.0))` + `clip_path(circle)` + `mix_blend_mode(Screen)`
    {
        let want_inside = {
            let out = composite_srgb_premul_f64(
                BlendMode::Screen,
                [f64::from(bg.r), f64::from(bg.g), f64::from(bg.b), 1.0],
                [
                    f64::from(inv_bg.r),
                    f64::from(inv_bg.g),
                    f64::from(inv_bg.b),
                    1.0,
                ],
            );
            out.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        };
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(space().width(60.0).height(60.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .clip_path(ClipPath::circle(ShapeRadius::px(20.0), Position::center()))
                    .mix_blend_mode(BlendMode::Screen),
                10.0,
                10.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            want_inside,
            3,
            &format!("{backend} backdrop_filter + clip_path + mix_blend_mode inside"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 14, 14),
            bg_px,
            3,
            &format!("{backend} backdrop_filter + clip_path + mix_blend_mode outside"),
        );
    }

    // 4. `filter(Invert(1.0))` + `clip_path(circle)`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(Color::from_rgb(0.0, 0.0, 1.0), 80.0, 80.0))
                .filter(Filter::Invert(1.0))
                .clip_path(ClipPath::circle(ShapeRadius::px(20.0), Position::center())),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            [255, 255, 0, 255],
            3,
            &format!("{backend} filter + clip_path inside"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 14, 14),
            bg_px,
            3,
            &format!("{backend} filter + clip_path outside"),
        );
    }

    // 5. Outer `box_shadow` + `clip_path(inset(0))`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(solid(Color::from_rgb(0.0, 1.0, 0.0), 30.0, 30.0))
                    .box_shadow(BoxShadow::new(
                        Vector::new(25.0, 0.0),
                        Color::from_rgb(0.0, 0.0, 1.0),
                    ))
                    .clip_path(ClipPath::inset(Inset::uniform(Length::px(0.0)))),
                15.0,
                25.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 30, 40),
            [0, 255, 0, 255],
            2,
            &format!("{backend} box_shadow + clip_path content inside"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 55, 40),
            bg_px,
            2,
            &format!("{backend} box_shadow + clip_path clips outer shadow"),
        );
    }
}

/// Full kitchen-sink cross-feature interaction matrix combining ALL 10 features:
/// `backdrop_filter(Invert(1.0))` + `border_radius` + `clip_path` + `mask` +
/// `box_shadow` + `text_shadow` + `filter` + `mix_blend_mode` + `genie` +
/// `Preserve3d`.
#[allow(clippy::too_many_lines)]
pub(super) fn assert_full_cross_feature_matrix(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(120.0, 120.0);
    let bg = Color::from_rgb(0.8, 0.2, 0.2);
    let bg_px = expected_rgba8(BlendMode::Normal, bg, Color::TRANSPARENT, 1.0);
    // Left half opaque, right half transparent mask:
    let half_mask = image::Handle::from_rgba(2, 1, vec![255, 255, 255, 255, 0, 0, 0, 0]);
    let full_size = MaskSize::explicit(
        LengthPercentage::fraction(1.0),
        LengthPercentage::fraction(1.0),
    );

    // Part A: Full combination inside a `Preserve3d` parent (resting genie = 1.0
    // so coordinates are exact and analytically verifiable):
    // - Layer sits at [20..100, 20..100] (80×80), rotated slightly in Y inside
    //   `Preserve3d` with `perspective(600)`:
    // - `backdrop_filter(Invert(1.0))` inverts bg (0.8, 0.2, 0.2) -> (0.2, 0.8, 0.8)
    // - Content is transparent (`space`), so backdrop shows through!
    // - `border_radius(12.0)`
    // - `clip_path(circle(34px at 50% 50%))` clips corners of the 80×80 layer
    // - `mask` keeps left half opaque and right half transparent
    // - `box_shadow` (inset + outer) and `text_shadow` active
    // - `filter(Brightness(1.0))` (identity-gain filter exercising full filter + mask fusion)
    // - `mix_blend_mode(Screen)` blends the masked/clipped/filtered result against `bg`
    //   => Screen((0.8, 0.2, 0.2), (0.2, 0.8, 0.8)) = (0.84, 0.84, 0.84) ≈ [214, 214, 214, 255]!
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 120.0, 120.0),
            layer(at(
                layer(space().width(80.0).height(80.0))
                    .border_radius(12.0)
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .box_shadow(BoxShadow::new(
                        Vector::new(10.0, 10.0),
                        Color::from_rgba(0.0, 0.0, 0.0, 0.5),
                    ))
                    .text_shadow(TextShadow::new(
                        Vector::new(2.0, 2.0),
                        Color::from_rgba(0.0, 0.0, 0.0, 0.5),
                    ))
                    .filter(Filter::Brightness(1.0))
                    .clip_path(ClipPath::circle(ShapeRadius::px(34.0), Position::center()))
                    .mask(MaskList::from(
                        MaskLayer::image(half_mask.clone())
                            .with_mode(MaskMode::Alpha)
                            .with_size(full_size.clone()),
                    ))
                    .mix_blend_mode(BlendMode::Screen)
                    .transform(TransformList::new().rotate_y(Degrees(5.0))),
                20.0,
                20.0,
            ))
            .perspective(600.0)
            .transform_style(TransformStyle::Preserve3d),
        ]);

        // Inside circle AND inside clamped opaque texel-0 region of `half_mask`
        // (`u <= 0.25` => local x <= 20 => screen x <= 40): (34, 60).
        let inv_bg = Color::from_rgb(0.2, 0.8, 0.8);
        let want_active = expected_rgba8(BlendMode::Screen, bg, inv_bg, 1.0);
        assert_pixel_near(
            pixel(&shot, 120, 34, 60),
            want_active,
            3,
            &format!(
                "{backend} kitchen-sink active interior (backdrop_filter + clip + mask + filter + blend + 3D)"
            ),
        );
        // Inside circle AND inside clamped transparent texel-1 region of `half_mask`
        // (`u >= 0.75` => local x >= 60 => screen x >= 80): (86, 60) -> untouched bg (zero hole!).
        assert_pixel_near(
            pixel(&shot, 120, 86, 60),
            bg_px,
            3,
            &format!("{backend} kitchen-sink masked-out right half stays untouched bg"),
        );
        // Inside layer box [20..100] but outside circle clip_path: (24, 24) -> untouched bg!
        assert_pixel_near(
            pixel(&shot, 120, 24, 24),
            bg_px,
            3,
            &format!("{backend} kitchen-sink clip_path corner stays untouched bg"),
        );
        // Outside layer entirely (4, 4) -> untouched bg!
        assert_pixel_near(
            pixel(&shot, 120, 4, 4),
            bg_px,
            2,
            &format!("{backend} kitchen-sink outside layer stays untouched bg"),
        );
    }

    // Part B: Live `genie(0.5)` combined with ALL of the above (`backdrop_filter`,
    // `border_radius`, `clip_path`, `mask`, `box_shadow`, `text_shadow`, `filter`,
    // `mix_blend_mode`, `Preserve3d`):
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 120.0, 120.0),
            layer(at(
                layer(space().width(80.0).height(80.0))
                    .border_radius(12.0)
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .box_shadow(BoxShadow::new(
                        Vector::new(8.0, 8.0),
                        Color::from_rgba(0.0, 0.0, 0.0, 0.5),
                    ))
                    .text_shadow(TextShadow::new(
                        Vector::new(2.0, 2.0),
                        Color::from_rgba(0.0, 0.0, 0.0, 0.5),
                    ))
                    .filter(Filter::Brightness(1.0))
                    .clip_path(ClipPath::circle(ShapeRadius::px(36.0), Position::center()))
                    .mask(MaskList::from(
                        MaskLayer::image(half_mask)
                            .with_mode(MaskMode::Alpha)
                            .with_size(full_size),
                    ))
                    .mix_blend_mode(BlendMode::Screen)
                    .genie(0.5, GenieShape::default()),
                20.0,
                20.0,
            ))
            .perspective(600.0)
            .transform_style(TransformStyle::Preserve3d),
        ]);
        // Far bottom-right (105, 105) is outside the collapsed genie -> untouched bg.
        assert_pixel_near(
            pixel(&shot, 120, 105, 105),
            bg_px,
            2,
            &format!("{backend} kitchen-sink live genie outside warp stays untouched bg"),
        );
        // Outside layer top-left (4, 4) -> untouched bg.
        assert_pixel_near(
            pixel(&shot, 120, 4, 4),
            bg_px,
            2,
            &format!("{backend} kitchen-sink live genie outside layer stays untouched bg"),
        );
        // Clipped/masked regions must have ZERO black/clear-colour holes anywhere in the frame.
        for y in (0..120_u32).step_by(4) {
            for x in (0..120_u32).step_by(4) {
                let px = pixel(&shot, 120, x, y);
                assert!(
                    px[0] >= 180 && px[3] == 255,
                    "{backend} kitchen-sink live genie unexpected dark/transparent hole at ({x}, {y}): {px:?}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Step 6 Adversarial Regressions: C2, C3, C5, C7
// ---------------------------------------------------------------------------

/// C2: `Filter::Opacity(0.0)` (`Filtered::Nothing`) on a `Backdrop::root()` +
/// `clip_path`/`mask` layer must composite source-over per W3C Filter Effects 2
/// §2.1 Step 7 so pixels both outside and inside the clip/mask leave the
/// background completely untouched.
pub(super) fn assert_c2_opacity_zero_filter_root_backdrop_clip_and_mask(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(100.0, 100.0);
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let red_px = [255, 0, 0, 255];

    // 1. `clip_path(circle(20px at center))` + `backdrop_filter(blur(4))` + `filter(Opacity(0.0))`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 100.0, 100.0),
            layer(space().width(100.0).height(100.0))
                .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0))))
                .filter(FilterList::from(Filter::Opacity(0.0)))
                .clip_path(ClipPath::circle(ShapeRadius::px(20.0), Position::center())),
        ]);
        assert_pixel_near(
            pixel(&shot, 100, 5, 5),
            red_px,
            2,
            &format!("{backend} C2: outside circle under Opacity(0.0) filter must stay red"),
        );
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            red_px,
            2,
            &format!("{backend} C2: inside circle under Opacity(0.0) filter must stay red"),
        );
    }

    // 2. All-zero `.mask(...)` + `backdrop_filter(blur(4))` + `filter(Opacity(0.0))`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let zero_mask = MaskList::from(
            MaskLayer::image(image::Handle::from_rgba(1, 1, vec![0, 0, 0, 0]))
                .with_mode(MaskMode::Alpha)
                .with_size(MaskSize::Cover),
        );
        let shot = win.frame(stack![
            solid(red, 100.0, 100.0),
            layer(space().width(100.0).height(100.0))
                .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0))))
                .filter(FilterList::from(Filter::Opacity(0.0)))
                .mask(zero_mask),
        ]);
        assert_pixel_near(
            pixel(&shot, 100, 5, 5),
            red_px,
            2,
            &format!("{backend} C2: all-zero mask under Opacity(0.0) filter corner must stay red"),
        );
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            red_px,
            2,
            &format!("{backend} C2: all-zero mask under Opacity(0.0) filter centre must stay red"),
        );
    }
}

/// C3: Oversized `300×300` `Backdrop::root()` + `clip_path`/`mask` layer under
/// `simulate_max_texture_size(Some(256))` must tile the reader alpha mask
/// cleanly so outside pixels stay untouched red and inside pixels render
/// cleanly with zero tile seams.
#[allow(clippy::too_many_lines)]
pub(super) fn assert_c3_oversized_root_backdrop_clip_and_mask(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let _guard = RestoreMaxTextureSize::set(Some(256));
    let size = Size::new(300.0, 300.0);
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let red_px = [255, 0, 0, 255];
    let blue_px = [0, 0, 255, 255];

    // 1. Oversized `clip_path(circle(50px at center))` + `backdrop_filter(blur(4))`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 300.0, 300.0),
            at(solid(blue, 80.0, 80.0), 110.0, 110.0),
            layer(space().width(300.0).height(300.0))
                .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0))))
                .clip_path(ClipPath::circle(ShapeRadius::px(50.0), Position::center())),
        ]);
        for (x, y) in [
            (10, 10),
            (290, 10),
            (10, 290),
            (290, 290),
            (128, 10),
            (10, 128),
        ] {
            assert_pixel_near(
                pixel(&shot, 300, x, y),
                red_px,
                2,
                &format!(
                    "{backend} C3 clip_path: outside circle at ({x}, {y}) must remain solid red"
                ),
            );
        }
        // Deep inside the blue centre of the circle stays solid blue.
        assert_pixel_near(
            pixel(&shot, 300, 150, 150),
            blue_px,
            2,
            &format!("{backend} C3 clip_path: centre of circle must stay blue"),
        );
        // Check along the vertical tile boundary x = 128 inside the circle
        // (y = 135..165 lies inside both the circle and the 80×80 blue square):
        // must have zero dark/transparent seam!
        for y in 135..=165_u32 {
            for x in 126..=130_u32 {
                assert_pixel_near(
                    pixel(&shot, 300, x, y),
                    blue_px,
                    3,
                    &format!("{backend} C3 clip_path: tile seam check at ({x}, {y})"),
                );
            }
        }
    }

    // 2. Oversized `.mask(...)` (centred opaque circle on transparent alpha mask)
    //    + `backdrop_filter(blur(4))`
    {
        let mut mask_rgba = vec![0_u8; 64 * 64 * 4];
        for y in 0..64_u32 {
            for x in 0..64_u32 {
                let dx = x as f32 + 0.5 - 32.0;
                let dy = y as f32 + 0.5 - 32.0;
                if dx * dx + dy * dy <= 10.5 * 10.5 {
                    let at = ((y * 64 + x) * 4) as usize;
                    mask_rgba[at..at + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        let mask = MaskList::from(
            MaskLayer::image(image::Handle::from_rgba(64, 64, mask_rgba))
                .with_mode(MaskMode::Alpha)
                .with_size(MaskSize::Cover),
        );
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(red, 300.0, 300.0),
            at(solid(blue, 80.0, 80.0), 110.0, 110.0),
            layer(space().width(300.0).height(300.0))
                .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0))))
                .mask(mask),
        ]);
        for (x, y) in [(10, 10), (290, 10), (10, 290), (290, 290)] {
            assert_pixel_near(
                pixel(&shot, 300, x, y),
                red_px,
                2,
                &format!("{backend} C3 mask: outside mask at ({x}, {y}) must remain solid red"),
            );
        }
        assert_pixel_near(
            pixel(&shot, 300, 150, 150),
            blue_px,
            2,
            &format!("{backend} C3 mask: centre of mask must stay blue"),
        );
    }
}

/// C5: Named source `S` with `.backdrop_filter(...)` AND `.clip_path(...)` /
/// `.mask(...)` read via `Backdrop::of(src)` must present `S` clipped/masked
/// to the reader (never the full unclipped rectangle).
pub(super) fn assert_c5_named_source_with_backdrop_filter_and_clip_or_mask(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(100.0, 100.0);
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let green_px = [0, 255, 0, 255];
    let yellow_px = [255, 255, 0, 255];

    // 1. Named source `S` (solid blue) with `backdrop_filter(blur(4))` + `clip_path(circle(20, center))`.
    //    Reader reads `Backdrop::of(src)` with `Invert(1.0)` over solid green:
    //    - Inside circle (50, 50): inverted blue = yellow [255, 255, 0, 255].
    //    - Outside circle (5, 5): S is clipped out (transparent) -> untouched green [0, 255, 0, 255].
    {
        let src = TextureCache::new();
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let view = || {
            stack![
                solid(red, 100.0, 100.0),
                Layer::with_cache(src.clone(), solid(blue, 100.0, 100.0))
                    .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0))))
                    .clip_path(ClipPath::circle(ShapeRadius::px(20.0), Position::center())),
                solid(green, 100.0, 100.0),
                layer(space().width(100.0).height(100.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .backdrop(Backdrop::of(src.clone())),
            ]
        };
        let _ = win.frame(view());
        let shot = win.frame(view());
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            yellow_px,
            3,
            &format!(
                "{backend} C5 clip_path: Backdrop::of(S) centre inside circle must see inverted blue"
            ),
        );
        assert_pixel_near(
            pixel(&shot, 100, 5, 5),
            green_px,
            2,
            &format!(
                "{backend} C5 clip_path: Backdrop::of(S) corner outside circle must stay green (clipped)"
            ),
        );
    }

    // 2. Named source `S` with `backdrop_filter(blur(4))` + `.mask(...)` (centred opaque circle)
    {
        let mut mask_rgba = vec![0_u8; 32 * 32 * 4];
        for y in 0..32_u32 {
            for x in 0..32_u32 {
                let dx = x as f32 + 0.5 - 16.0;
                let dy = y as f32 + 0.5 - 16.0;
                if dx * dx + dy * dy <= 7.0 * 7.0 {
                    let at = ((y * 32 + x) * 4) as usize;
                    mask_rgba[at..at + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        let mask = MaskList::from(
            MaskLayer::image(image::Handle::from_rgba(32, 32, mask_rgba))
                .with_mode(MaskMode::Alpha)
                .with_size(MaskSize::Cover),
        );
        let src = TextureCache::new();
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let view = || {
            stack![
                solid(red, 100.0, 100.0),
                Layer::with_cache(src.clone(), solid(blue, 100.0, 100.0))
                    .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0))))
                    .mask(mask.clone()),
                solid(green, 100.0, 100.0),
                layer(space().width(100.0).height(100.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .backdrop(Backdrop::of(src.clone())),
            ]
        };
        let _ = win.frame(view());
        let shot = win.frame(view());
        assert_pixel_near(
            pixel(&shot, 100, 50, 50),
            yellow_px,
            3,
            &format!(
                "{backend} C5 mask: Backdrop::of(S) centre inside mask must see inverted blue"
            ),
        );
        assert_pixel_near(
            pixel(&shot, 100, 5, 5),
            green_px,
            2,
            &format!(
                "{backend} C5 mask: Backdrop::of(S) corner outside mask must stay green (masked)"
            ),
        );
    }
}

/// C7 (real GPU `wgpu`): a multi-part `post_filter` (`drop_shadow((220, 0), BLACK)`)
/// combined with live GPU `genie(0.5)`, `backdrop_filter(blur(4))` (`Backdrop::root()`),
/// and `clip_path(inset)` must emit the `Reader` alpha mask once (never `N` times
/// into additive `masks.r`), matching the single-part control along AA genie
/// edges within `<= 2/255`.
#[cfg(feature = "wgpu")]
pub(super) fn assert_c7_genie_multipart_post_filter_root_backdrop_clip_no_edge_overreplace(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(360.0, 140.0);
    let bg = Color::from_rgb(0.9, 0.1, 0.1);
    let fg = Color::from_rgba(0.1, 0.3, 0.9, 0.5);
    // Clip only the left 10px so the top, right, and bottom anti-aliased genie
    // edges lie inside the clip (`M == 1`), exposing `N×` additive `masks.r`
    // over-replacement when trailing outer planes duplicate the Reader role.
    // Place the disconnected drop shadow at +220px so even at the narrowest
    // genie neck (`w >= 0.575`) the warped shadow stays past `x >= 146`, leaving
    // the entire `[20..120, 20..120]` warped box + AA genie edge region clear.
    let clip = ClipPath::inset(Inset::new(
        LengthPercentage::px(0.0),
        LengthPercentage::px(0.0),
        LengthPercentage::px(0.0),
        LengthPercentage::px(10.0),
    ));

    let mut win_ctrl = Window::new(make_renderer(), size, Color::BLACK);
    let control = win_ctrl.frame(stack![
        solid(bg, 360.0, 140.0),
        at(
            layer(solid(fg, 100.0, 100.0))
                .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0))))
                .clip_path(clip.clone())
                .genie(0.5, GenieShape::default()),
            20.0,
            20.0,
        ),
    ]);

    let mut win_multi = Window::new(make_renderer(), size, Color::BLACK);
    let multipart = win_multi.frame(stack![
        solid(bg, 360.0, 140.0),
        at(
            layer(solid(fg, 100.0, 100.0))
                .backdrop_filter(FilterList::from(Filter::Blur(Length::px(4.0))))
                .filter(FilterList::from(Filter::DropShadow(DropShadow::new(
                    Vector::new(220.0, 0.0),
                    Color::BLACK,
                ))))
                .clip_path(clip)
                .genie(0.5, GenieShape::default()),
            20.0,
            20.0,
        ),
    ]);

    let mut max_diff = 0_u8;
    let mut worst = (0_u32, 0_u32, [0_u8; 4], [0_u8; 4]);
    let mut aa_pixels_checked = 0_usize;
    let bg_px = pixel(&control, 360, 2, 2);
    for y in 20..120_u32 {
        for x in 20..120_u32 {
            let a = pixel(&control, 360, x, y);
            let b = pixel(&multipart, 360, x, y);
            if a != bg_px {
                aa_pixels_checked += 1;
            }
            for c in 0..4 {
                let d = a[c].abs_diff(b[c]);
                if d > max_diff {
                    max_diff = d;
                    worst = (x, y, a, b);
                }
            }
        }
    }
    assert!(
        aa_pixels_checked > 100,
        "{backend} C7 fixture must render visible warped genie pixels"
    );
    assert!(
        max_diff <= 2,
        "{backend} C7: multi-part post_filter + live genie + root backdrop + clip_path must match \
         single-part control within <= 2/255; max diff was {max_diff} at ({}, {}): ctrl={:?}, multi={:?}",
        worst.0,
        worst.1,
        worst.2,
        worst.3
    );
}

// ---------------------------------------------------------------------------
// Fast tier (tiny-skia)
// ---------------------------------------------------------------------------

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_clip_mask_interactions() {
    assert_clip_mask_interactions(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_full_cross_feature_matrix() {
    assert_full_cross_feature_matrix(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_c2_opacity_zero_filter_root_backdrop_clip_and_mask() {
    assert_c2_opacity_zero_filter_root_backdrop_clip_and_mask(
        luminate_testkit::gpu::tiny_skia,
        "tiny-skia",
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_c3_oversized_root_backdrop_clip_and_mask() {
    assert_c3_oversized_root_backdrop_clip_and_mask(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_c5_named_source_with_backdrop_filter_and_clip_or_mask() {
    assert_c5_named_source_with_backdrop_filter_and_clip_or_mask(
        luminate_testkit::gpu::tiny_skia,
        "tiny-skia",
    );
}
