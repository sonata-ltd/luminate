//! CSS `clip-path` tests: all 5 basic shapes (including elliptical corners,
//! negative inset overflow, 5-point star `NonZero`/`EvenOdd`, cubic Bézier
//! paths with holes), degenerate empty shapes, animated `ClipPath` (`Motion::to`),
//! oversized/chunked clipped layers, `clip_path` + `genie` / `Backdrop::of`,
//! `Transform::hits_clipped`, 2D/morph/3D hit-testing pass-through, and
//! native-overlay suppression.

use std::time::Duration;

use iced::advanced::image;
use iced::widget::{button, container, pick_list, space};
use iced::{Color, Degrees, Event, Point, Rectangle, Size, Vector, mouse};
use iced_animate::filter::{DropShadow, Filter, FilterList};
use iced_animate::path::PathData;
use iced_animate::shadow::BoxShadow;
use iced_animate::transform::scene::TransformStyle;
use iced_animate::transform::{Affine, Transform, TransformList};
use iced_animate::values::{Length, LengthPercentage};
use iced_animate::{Corners, Curve, Motion, TimingFunction, key};
use iced_texture_cache::effect::Backdrop;
use iced_texture_cache::{
    Backend, ClipPath, FillRule, Genie, GenieShape, Inset, Layer, MaskLayer, MaskList, MaskMode,
    Morph, Position, Renderer, ShapeRadius, TextureCache, TextureRenderer as _, layer, stack,
};
use luminate_testkit::tolerance::pixel;

use super::{
    InteractiveWindow, RestoreForceTiles, RestoreMaxTextureSize, Window, assert_pixel_near, at,
    click_events, solid,
};

/// Builds a self-intersecting 5-point star polygon centred in `[0..100%]^2`
/// (outer radius 48% from centre, visiting every 2nd vertex).
fn five_point_star(fill_rule: FillRule) -> ClipPath {
    let mut pts = Vec::with_capacity(5);
    for step in 0..5_usize {
        let vertex = (step * 2) % 5;
        let angle = -std::f32::consts::FRAC_PI_2 + (vertex as f32) * std::f32::consts::TAU / 5.0;
        let x = 0.5 + 0.48 * angle.cos();
        let y = 0.5 + 0.48 * angle.sin();
        pts.push((LengthPercentage::fraction(x), LengthPercentage::fraction(y)));
    }
    ClipPath::polygon(fill_rule, pts)
}

// ---------------------------------------------------------------------------
// 1. All 5 shapes: inset (elliptical + negative overflow), circle, ellipse,
//    polygon (NonZero & EvenOdd 5-point star), path (cubic Bézier + hole)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
pub(super) fn assert_clip_path_shapes(mut make_renderer: impl FnMut() -> Renderer, backend: &str) {
    let size = Size::new(80.0, 80.0);
    let bg = Color::from_rgb(1.0, 0.0, 0.0);
    let fg = Color::from_rgb(0.0, 0.0, 1.0);
    let green = Color::from_rgb(0.0, 1.0, 0.0);
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let green_px = [0, 255, 0, 255];

    // 1a. `inset` with elliptical corners: inset(10px) with Corners::uniform(26, 12)
    //     on an 80×80 box -> inner rect [10..70, 10..70] (60×60).
    //     Top-left corner centre is (10+26, 10+12) = (36, 22), semi-axes (26, 12).
    //     - At (16, 12): dx=-20, dy=-10 -> (20/26)^2 + (10/12)^2 = 1.29 > 1 -> clipped (red).
    //     - At (36, 12): dx=0, dy=-10 -> (10/12)^2 = 0.69 < 1 -> inside (blue).
    //     - At (14, 22): dx=-22, dy=0 -> (22/26)^2 = 0.72 < 1 -> inside (blue).
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let clip = ClipPath::inset(
            Inset::uniform(Length::px(10.0)).with_corners(Corners::uniform(26.0, 12.0)),
        );
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).clip_path(clip),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            blue,
            2,
            &format!("{backend} clip_path elliptical inset centre"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 16, 12),
            red,
            2,
            &format!("{backend} clip_path elliptical inset corner outside"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 36, 12),
            blue,
            2,
            &format!("{backend} clip_path elliptical inset top inside"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 14, 22),
            blue,
            2,
            &format!("{backend} clip_path elliptical inset left inside"),
        );
    }

    // 1b. Negative `inset(-15px)` revealing outer `box_shadow` overflow while
    //     clipping shadow beyond 15px, AND revealing `filter(DropShadow)` overflow!
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        // Layer at [25..55, 25..55] (30×30) with outer shadow shifted +20px right
        // (shadow covers [45..75, 25..55]).
        // Negative inset(-12px) opens clip to [13..67, 13..67]:
        //   - (62, 40) is inside negative inset (<= 67) -> shadow visible (blue)!
        //   - (72, 40) is beyond negative inset (> 67) -> clipped to bg (red)!
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(solid(green, 30.0, 30.0))
                    .box_shadow(BoxShadow::new(Vector::new(20.0, 0.0), fg))
                    .clip_path(ClipPath::inset(Inset::uniform(Length::px(-12.0)))),
                25.0,
                25.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            green_px,
            2,
            &format!("{backend} negative inset box_shadow layer body"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 62, 40),
            blue,
            2,
            &format!("{backend} negative inset reveals outer box_shadow within -12px"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 72, 40),
            red,
            2,
            &format!("{backend} negative inset clips outer box_shadow past -12px"),
        );

        // Same with `Filter::DropShadow` overflow:
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            at(
                layer(solid(green, 30.0, 30.0))
                    .filter(Filter::DropShadow(DropShadow::new(
                        Vector::new(20.0, 0.0),
                        fg,
                    )))
                    .clip_path(ClipPath::inset(Inset::uniform(Length::px(-12.0)))),
                25.0,
                25.0,
            ),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 62, 40),
            blue,
            2,
            &format!("{backend} negative inset reveals filter DropShadow overflow"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 72, 40),
            red,
            2,
            &format!("{backend} negative inset clips filter DropShadow past -12px"),
        );
    }

    // 1c. `circle(20px at 50% 50%)`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0))
                .clip_path(ClipPath::circle(ShapeRadius::px(20.0), Position::center())),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            blue,
            2,
            &format!("{backend} clip_path circle inside"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 15, 15),
            red,
            2,
            &format!("{backend} clip_path circle outside"),
        );
    }

    // 1d. `ellipse(30px 15px at 50% 50%)`
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).clip_path(ClipPath::ellipse(
                ShapeRadius::px(30.0),
                ShapeRadius::px(15.0),
                Position::center(),
            )),
        ]);
        assert_pixel_near(
            pixel(&shot, 80, 62, 40),
            blue,
            2,
            &format!("{backend} clip_path ellipse wide inside"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 40, 15),
            red,
            2,
            &format!("{backend} clip_path ellipse short outside"),
        );
    }

    // 1e. `polygon` 5-point self-intersecting star: `NonZero` fills centre pentagon,
    //     `EvenOdd` leaves centre pentagon hollow!
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let nz_shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).clip_path(five_point_star(FillRule::NonZero)),
        ]);
        // Centre (40, 40) has winding number 2 -> filled under NonZero.
        assert_pixel_near(
            pixel(&nz_shot, 80, 40, 40),
            blue,
            2,
            &format!("{backend} 5-point star NonZero fills centre"),
        );
        // Top point arm (40, 12) -> filled.
        assert_pixel_near(
            pixel(&nz_shot, 80, 40, 12),
            blue,
            2,
            &format!("{backend} 5-point star NonZero fills top arm"),
        );
        // Corner (6, 6) -> outside.
        assert_pixel_near(
            pixel(&nz_shot, 80, 6, 6),
            red,
            2,
            &format!("{backend} 5-point star NonZero corner outside"),
        );

        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let eo_shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).clip_path(five_point_star(FillRule::EvenOdd)),
        ]);
        // Centre (40, 40) has even winding (2) -> hollow (red) under EvenOdd!
        assert_pixel_near(
            pixel(&eo_shot, 80, 40, 40),
            red,
            2,
            &format!("{backend} 5-point star EvenOdd carves out centre hole"),
        );
        // Top point arm (40, 12) has odd winding (1) -> filled (blue)!
        assert_pixel_near(
            pixel(&eo_shot, 80, 40, 12),
            blue,
            2,
            &format!("{backend} 5-point star EvenOdd fills top arm"),
        );
    }

    // 1f. `path` with cubic Bézier curves AND multi-subpath hole:
    //     Smooth cubic Bézier oval outer contour [8..72, 8..72] with inner square
    //     hole [30..50, 30..50] under EvenOdd.
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let k = 0.552_284_8 * 32.0;
        let path_data = PathData::builder()
            // Outer cubic Bézier circle centred at (40, 40), radius 32:
            .move_to(Point::new(40.0, 8.0))
            .cubic_to(
                Point::new(40.0 + k, 8.0),
                Point::new(72.0, 40.0 - k),
                Point::new(72.0, 40.0),
            )
            .cubic_to(
                Point::new(72.0, 40.0 + k),
                Point::new(40.0 + k, 72.0),
                Point::new(40.0, 72.0),
            )
            .cubic_to(
                Point::new(40.0 - k, 72.0),
                Point::new(8.0, 40.0 + k),
                Point::new(8.0, 40.0),
            )
            .cubic_to(
                Point::new(8.0, 40.0 - k),
                Point::new(40.0 - k, 8.0),
                Point::new(40.0, 8.0),
            )
            .close()
            // Inner subpath hole [30..50, 30..50]:
            .move_to(Point::new(30.0, 30.0))
            .line_to(Point::new(50.0, 30.0))
            .line_to(Point::new(50.0, 50.0))
            .line_to(Point::new(30.0, 50.0))
            .close()
            .build()
            .expect("valid cubic Bézier ring path");
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).clip_path(ClipPath::path(FillRule::EvenOdd, path_data)),
        ]);
        // Inside cubic ring body (18, 40) -> blue.
        assert_pixel_near(
            pixel(&shot, 80, 18, 40),
            blue,
            2,
            &format!("{backend} clip_path cubic Bézier ring body inside"),
        );
        // Inside multi-subpath hole (40, 40) -> red.
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            red,
            2,
            &format!("{backend} clip_path cubic Bézier hole outside"),
        );
        // Corner (10, 10) is outside radius 32 (dist ~42.4) -> red.
        assert_pixel_near(
            pixel(&shot, 80, 10, 10),
            red,
            2,
            &format!("{backend} clip_path cubic Bézier outside curve"),
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Degenerate / empty clip shapes -> completely clipped
// ---------------------------------------------------------------------------

pub(super) fn assert_degenerate_empty_clip_paths(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(60.0, 60.0);
    let bg = Color::from_rgb(1.0, 0.0, 0.0);
    let fg = Color::from_rgb(0.0, 0.0, 1.0);
    let red = [255, 0, 0, 255];

    let empty_shapes: [(&str, ClipPath); 3] = [
        (
            "circle(0%)",
            ClipPath::circle(
                ShapeRadius::Length(LengthPercentage::fraction(0.0)),
                Position::center(),
            ),
        ),
        (
            "inset(50%)",
            ClipPath::inset(Inset::uniform(LengthPercentage::fraction(0.5))),
        ),
        (
            "2-point polygon",
            ClipPath::polygon(
                FillRule::NonZero,
                [
                    (LengthPercentage::px(0.0), LengthPercentage::px(0.0)),
                    (
                        LengthPercentage::fraction(1.0),
                        LengthPercentage::fraction(1.0),
                    ),
                ],
            ),
        ),
    ];

    for (label, clip) in empty_shapes {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 60.0, 60.0),
            layer(solid(fg, 60.0, 60.0)).clip_path(clip),
        ]);
        for y in (0..60_u32).step_by(5) {
            for x in (0..60_u32).step_by(5) {
                assert_pixel_near(
                    pixel(&shot, 60, x, y),
                    red,
                    1,
                    &format!("{backend} degenerate {label} completely clipped at ({x}, {y})"),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Animated ClipPath (Motion::to): smooth interpolation for all 5 shapes
//    + discrete switch at t = 0.5 on shape mismatch
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
pub(super) fn assert_animated_clip_path(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(80.0, 80.0);
    let bg = Color::from_rgb(1.0, 0.0, 0.0);
    let fg = Color::from_rgb(0.0, 0.0, 1.0);
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(100));

    // Helper: drives `Motion::to` from `start` to `end` and captures at `ms`.
    let mut sample_at = |id: u32, start: ClipPath, end: ClipPath, ms: u64| -> Vec<u8> {
        let motion = Motion::new();
        let track = key!(id);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let t0 = win.now;
        iced_animate::testing::declare_at(&motion, Some(t0));
        let _ = win.frame_at(
            t0,
            motion.host(stack![
                solid(bg, 80.0, 80.0),
                layer(solid(fg, 80.0, 80.0)).clip_path(motion.to(track, curve.clone(), start)),
            ]),
        );
        iced_animate::testing::declare_at(&motion, Some(t0));
        let clip = motion.to(track, curve.clone(), end);
        let shot = win.frame_at(
            t0 + Duration::from_millis(ms),
            motion.host(stack![
                solid(bg, 80.0, 80.0),
                layer(solid(fg, 80.0, 80.0)).clip_path(clip),
            ]),
        );
        iced_animate::testing::declare_at(&motion, None);
        shot
    };

    // 3a. Inset: 0px -> 30px; at t=0.5 -> inset(15px) => [15..65].
    let inset_mid = sample_at(
        1,
        ClipPath::inset(Inset::uniform(Length::px(0.0))),
        ClipPath::inset(Inset::uniform(Length::px(30.0))),
        50,
    );
    assert_pixel_near(
        pixel(&inset_mid, 80, 20, 40),
        blue,
        2,
        &format!("{backend} animated inset t=0.5 inside [15..65]"),
    );
    assert_pixel_near(
        pixel(&inset_mid, 80, 10, 40),
        red,
        2,
        &format!("{backend} animated inset t=0.5 outside [15..65]"),
    );

    // 3b. Circle: r=10px -> r=30px; at t=0.5 -> r=20px around (40, 40).
    let circle_mid = sample_at(
        2,
        ClipPath::circle(ShapeRadius::px(10.0), Position::center()),
        ClipPath::circle(ShapeRadius::px(30.0), Position::center()),
        50,
    );
    assert_pixel_near(
        pixel(&circle_mid, 80, 56, 40),
        blue,
        2,
        &format!("{backend} animated circle t=0.5 inside r=20 (dx=16)"),
    );
    assert_pixel_near(
        pixel(&circle_mid, 80, 64, 40),
        red,
        2,
        &format!("{backend} animated circle t=0.5 outside r=20 (dx=24)"),
    );

    // 3c. Ellipse: (10, 10) -> (30, 10); at t=0.5 -> (20, 10) around (40, 40).
    let ellipse_mid = sample_at(
        3,
        ClipPath::ellipse(
            ShapeRadius::px(10.0),
            ShapeRadius::px(10.0),
            Position::center(),
        ),
        ClipPath::ellipse(
            ShapeRadius::px(30.0),
            ShapeRadius::px(10.0),
            Position::center(),
        ),
        50,
    );
    assert_pixel_near(
        pixel(&ellipse_mid, 80, 56, 40),
        blue,
        2,
        &format!("{backend} animated ellipse t=0.5 inside rx=20"),
    );
    assert_pixel_near(
        pixel(&ellipse_mid, 80, 40, 55),
        red,
        2,
        &format!("{backend} animated ellipse t=0.5 outside ry=10"),
    );

    // 3d. Polygon: square [0..80] -> square [20..60]; at t=0.5 -> [10..70].
    let poly_box = |lo: f32, hi: f32| {
        ClipPath::polygon(
            FillRule::NonZero,
            [
                (LengthPercentage::px(lo), LengthPercentage::px(lo)),
                (LengthPercentage::px(hi), LengthPercentage::px(lo)),
                (LengthPercentage::px(hi), LengthPercentage::px(hi)),
                (LengthPercentage::px(lo), LengthPercentage::px(hi)),
            ],
        )
    };
    let poly_mid = sample_at(4, poly_box(0.0, 80.0), poly_box(20.0, 60.0), 50);
    assert_pixel_near(
        pixel(&poly_mid, 80, 15, 40),
        blue,
        2,
        &format!("{backend} animated polygon t=0.5 inside [10..70]"),
    );
    assert_pixel_near(
        pixel(&poly_mid, 80, 5, 40),
        red,
        2,
        &format!("{backend} animated polygon t=0.5 outside [10..70]"),
    );

    // 3e. Path: compatible square path [0..80] -> [20..60]; at t=0.5 -> [10..70].
    let path_box = |lo: f32, hi: f32| {
        ClipPath::path(
            FillRule::NonZero,
            PathData::builder()
                .move_to(Point::new(lo, lo))
                .line_to(Point::new(hi, lo))
                .line_to(Point::new(hi, hi))
                .line_to(Point::new(lo, hi))
                .close()
                .build()
                .expect("valid box path"),
        )
    };
    let path_mid = sample_at(5, path_box(0.0, 80.0), path_box(20.0, 60.0), 50);
    assert_pixel_near(
        pixel(&path_mid, 80, 15, 40),
        blue,
        2,
        &format!("{backend} animated path t=0.5 inside [10..70]"),
    );
    assert_pixel_near(
        pixel(&path_mid, 80, 5, 40),
        red,
        2,
        &format!("{backend} animated path t=0.5 outside [10..70]"),
    );

    // 3f. Mismatched shapes (circle at top-left -> inset at bottom-right):
    //     discrete switch at t = 0.5!
    let start_mismatch = ClipPath::circle(
        ShapeRadius::px(18.0),
        Position::new(LengthPercentage::px(20.0), LengthPercentage::px(20.0)),
    );
    let end_mismatch = ClipPath::inset(Inset::new(
        Length::px(45.0),
        Length::px(5.0),
        Length::px(5.0),
        Length::px(45.0),
    ));
    let before = sample_at(6, start_mismatch.clone(), end_mismatch.clone(), 25);
    assert_pixel_near(
        pixel(&before, 80, 20, 20),
        blue,
        2,
        &format!("{backend} mismatched ClipPath t=0.25 holds start circle"),
    );
    assert_pixel_near(
        pixel(&before, 80, 60, 60),
        red,
        2,
        &format!("{backend} mismatched ClipPath t=0.25 has not switched yet"),
    );

    let after = sample_at(7, start_mismatch, end_mismatch, 55);
    assert_pixel_near(
        pixel(&after, 80, 20, 20),
        red,
        2,
        &format!("{backend} mismatched ClipPath t=0.55 switched away from circle"),
    );
    assert_pixel_near(
        pixel(&after, 80, 60, 60),
        blue,
        2,
        &format!("{backend} mismatched ClipPath t=0.55 holds target inset"),
    );
}

// ---------------------------------------------------------------------------
// 4. Oversized / chunked clipped layer (force_tiles + small max_texture_size)
// ---------------------------------------------------------------------------

pub(super) fn assert_chunked_clipped_layer(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(160.0, 160.0);
    let bg = Color::from_rgb(0.9, 0.2, 0.2);
    let fg = Color::from_rgb(0.1, 0.3, 0.9);
    // Diagonal diamond polygon crossing the 64px chunk boundaries at x=64, 128 and y=64, 128.
    let diamond = ClipPath::polygon(
        FillRule::NonZero,
        [
            (LengthPercentage::fraction(0.5), LengthPercentage::px(4.0)),
            (LengthPercentage::px(156.0), LengthPercentage::fraction(0.5)),
            (LengthPercentage::fraction(0.5), LengthPercentage::px(156.0)),
            (LengthPercentage::px(4.0), LengthPercentage::fraction(0.5)),
        ],
    );

    let scene = || {
        stack![
            solid(bg, 160.0, 160.0),
            layer(solid(fg, 160.0, 160.0)).clip_path(diamond.clone()),
        ]
    };

    let unchunked = {
        let _t = RestoreForceTiles::set(false);
        let _m = RestoreMaxTextureSize::set(None);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        win.frame(scene())
    };
    let chunked = {
        let _t = RestoreForceTiles::set(true);
        let _m = RestoreMaxTextureSize::set(Some(64));
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        win.frame(scene())
    };

    let max_diff = unchunked
        .iter()
        .zip(&chunked)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "{backend} chunked clipped layer diverged from unchunked by {max_diff} levels"
    );
}

// ---------------------------------------------------------------------------
// 5. `clip_path` + `genie` and `clip_path` + `Backdrop::of` named source
// ---------------------------------------------------------------------------

pub(super) fn assert_clip_path_with_genie_and_named_backdrop(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(80.0, 80.0);
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let red_px = [255, 0, 0, 255];
    let blue_px = [0, 0, 255, 255];

    // 5a. `clip_path` + `genie`: circle(24px at 50% 50%) on an 80×80 layer warped
    //     at genie(0.5). Using `Genie::destination` (wgpu) or uniform scale (tiny-skia)
    //     we check a point inside the circle (u=0.5, v=0.6), a point outside the circle
    //     but inside the warp (u=0.1, v=0.9), and a point outside the warp entirely.
    {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let is_wgpu = win.renderer.backend() == Backend::Wgpu;
        let genie = Genie::new(0.5, GenieShape::default());
        let map_uv = |u: f32, v: f32| -> (u32, u32) {
            let (dx, dy) = if is_wgpu {
                genie.destination(u, v).expect("point inside visible genie")
            } else {
                (u * 0.5, v * 0.5)
            };
            ((dx * 80.0).floor() as u32, (dy * 80.0).floor() as u32)
        };
        let shot = win.frame(stack![
            solid(red, 80.0, 80.0),
            layer(solid(blue, 80.0, 80.0))
                .clip_path(ClipPath::circle(ShapeRadius::px(24.0), Position::center()))
                .genie(0.5, GenieShape::default()),
        ]);
        let (in_x, in_y) = map_uv(0.5, 0.6);
        assert_pixel_near(
            pixel(&shot, 80, in_x, in_y),
            blue_px,
            3,
            &format!("{backend} clip_path + genie interior visible at ({in_x}, {in_y})"),
        );
        let (clip_x, clip_y) = map_uv(0.1, 0.9);
        assert_pixel_near(
            pixel(&shot, 80, clip_x, clip_y),
            red_px,
            2,
            &format!(
                "{backend} clip_path + genie clips corner outside circle at ({clip_x}, {clip_y})"
            ),
        );
        assert_pixel_near(
            pixel(&shot, 80, 76, 76),
            red_px,
            2,
            &format!("{backend} clip_path + genie outside warp"),
        );
    }

    // 5b. `clip_path` + `Backdrop::of(source)` named source:
    //     Named source is green [0, 255, 0]; underlying window background is red [255, 0, 0].
    //     Glass pane reads `Backdrop::of(source)` with `Invert(1.0)` -> magenta [255, 0, 255]
    //     inside circle(20px at 50% 50%), and untouched red outside!
    {
        let source = TextureCache::new();
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let green = Color::from_rgb(0.0, 1.0, 0.0);
        let view = || {
            stack![
                Layer::with_cache(source.clone(), solid(green, 80.0, 80.0)),
                solid(red, 80.0, 80.0),
                layer(space().width(80.0).height(80.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .backdrop(Backdrop::of(source.clone()))
                    .clip_path(ClipPath::circle(ShapeRadius::px(20.0), Position::center())),
            ]
        };
        // Frame 1 publishes the named source snapshot; frame 2 reads it.
        let _ = win.frame(view());
        let shot = win.frame(view());
        assert_pixel_near(
            pixel(&shot, 80, 40, 40),
            [255, 0, 255, 255],
            3,
            &format!("{backend} clip_path + Backdrop::of inside circle sees inverted named source"),
        );
        assert_pixel_near(
            pixel(&shot, 80, 10, 10),
            red_px,
            2,
            &format!("{backend} clip_path + Backdrop::of outside circle stays untouched bg"),
        );
    }
}

// ---------------------------------------------------------------------------
// 6. Direct Transform::hits_clipped (2D + 3D perspective)
// ---------------------------------------------------------------------------

#[test]
fn transform_hits_clipped_2d_and_3d_perspective() {
    let rect = Rectangle::new(Point::new(10.0, 20.0), Size::new(100.0, 100.0));
    let clip = ClipPath::circle(ShapeRadius::px(30.0), Position::center());

    // 2D translation + 45° rotation around box centre (60, 70):
    let list_2d = TransformList::new()
        .translate(Length::px(25.0), Length::px(-10.0))
        .rotate(Degrees(45.0));
    let affine: Affine = list_2d
        .to_affine(rect.size())
        .expect("2D list")
        .around(rect.center());
    let t2d = Transform::from(affine);

    // Centre translates to (85, 60) -> hits!
    assert!(t2d.hits_clipped(rect, Point::new(85.0, 60.0), &clip));
    // A point 20px from transformed centre -> inside circle r=30 -> hits!
    assert!(t2d.hits_clipped(rect, Point::new(105.0, 60.0), &clip));
    // Corner of box (inside rotated square, outside circle r=30): local (15, 25)
    let corner_world = affine.map_point(Point::new(15.0, 25.0));
    assert!(t2d.hits(rect, corner_world));
    assert!(!t2d.hits_clipped(rect, corner_world, &clip));

    // 3D perspective + rotateY(30°):
    let list_3d = TransformList::new()
        .perspective(500.0)
        .rotate_y(Degrees(30.0));
    let c = rect.center();
    let m3d = list_3d.to_matrix(rect.size()).around([c.x, c.y, 0.0]);
    let t3d = Transform::from(m3d);
    assert!(t3d.hits_clipped(rect, c, &clip));
    let projected = m3d.map_point([15.0, 25.0, 0.0]);
    assert!(projected[3] > 0.0);
    let corner_3d = Point::new(projected[0] / projected[3], projected[1] / projected[3]);
    assert!(t3d.hits(rect, corner_3d));
    assert!(!t3d.hits_clipped(rect, corner_3d, &clip));
}

// ---------------------------------------------------------------------------
// 7. Hit-testing (2D, Morph, 3D pass-through, degenerate empty shapes)
//    & Native Overlay suppression (clip_path suppresses, mask does NOT)
// ---------------------------------------------------------------------------

#[cfg(feature = "tiny-skia")]
#[test]
#[allow(clippy::too_many_lines)]
fn clip_path_clips_2d_morph_3d_and_degenerate_hit_testing() {
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Msg {
        Back,
        Front,
    }

    let size = Size::new(80.0, 80.0);
    let circle = ClipPath::circle(ShapeRadius::px(20.0), Position::center());

    // 7a. 2D hit-testing pass-through
    {
        let mut win: InteractiveWindow<Msg> =
            InteractiveWindow::new(luminate_testkit::gpu::tiny_skia(), size, Color::WHITE);
        let back_cache = TextureCache::new();
        let front_cache = TextureCache::new();
        let view = || {
            stack![
                Layer::with_cache(
                    back_cache.clone(),
                    button(space().width(80.0).height(80.0)).on_press(Msg::Back),
                ),
                Layer::with_cache(
                    front_cache.clone(),
                    button(space().width(80.0).height(80.0)).on_press(Msg::Front),
                )
                .clip_path(circle.clone()),
            ]
        };
        let _ = win.frame(view());
        let inside = Point::new(40.0, 40.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(inside),
            &click_events(inside),
        );
        assert_eq!(msgs, vec![Msg::Front]);

        let outside = Point::new(10.0, 10.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(outside),
            &click_events(outside),
        );
        assert_eq!(msgs, vec![Msg::Back]);
    }

    // 7b. Morph + clip_path hit-testing pass-through
    {
        let mut win: InteractiveWindow<Msg> =
            InteractiveWindow::new(luminate_testkit::gpu::tiny_skia(), size, Color::WHITE);
        let back_cache = TextureCache::new();
        let front_cache = TextureCache::new();
        let morph = Morph {
            target: Rectangle::new(Point::new(10.0, 10.0), Size::new(60.0, 60.0)),
            radius: 0.0,
            target_radius: 0.0,
        };
        let view = || {
            stack![
                Layer::with_cache(
                    back_cache.clone(),
                    button(space().width(80.0).height(80.0)).on_press(Msg::Back),
                ),
                Layer::with_cache(
                    front_cache.clone(),
                    button(space().width(80.0).height(80.0)).on_press(Msg::Front),
                )
                .morph(0.5_f32, morph)
                .clip_path(circle.clone()),
            ]
        };
        let _ = win.frame(view());
        let inside = Point::new(40.0, 40.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(inside),
            &click_events(inside),
        );
        assert_eq!(msgs, vec![Msg::Front]);

        let outside = Point::new(10.0, 10.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(outside),
            &click_events(outside),
        );
        assert_eq!(msgs, vec![Msg::Back]);
    }

    // 7c. Preserve3d pass-through
    {
        let mut win: InteractiveWindow<Msg> =
            InteractiveWindow::new(luminate_testkit::gpu::tiny_skia(), size, Color::WHITE);
        let back_cache = TextureCache::new();
        let front_cache = TextureCache::new();
        let view = || {
            layer(stack![
                Layer::with_cache(
                    back_cache.clone(),
                    button(space().width(80.0).height(80.0)).on_press(Msg::Back),
                ),
                Layer::with_cache(
                    front_cache.clone(),
                    button(space().width(80.0).height(80.0)).on_press(Msg::Front),
                )
                .transform(TransformList::new().translate_z(Length::px(40.0)))
                .clip_path(circle.clone()),
            ])
            .perspective(400.0)
            .transform_style(TransformStyle::Preserve3d)
        };
        let _ = win.frame(view());
        let inside = Point::new(40.0, 40.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(inside),
            &click_events(inside),
        );
        assert_eq!(msgs, vec![Msg::Front]);

        let outside = Point::new(8.0, 8.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(outside),
            &click_events(outside),
        );
        assert_eq!(msgs, vec![Msg::Back]);
    }

    // 7d. Degenerate / empty clip shapes -> 0 hits on Front, every click passes through to Back!
    let empty_shapes = [
        ClipPath::circle(
            ShapeRadius::Length(LengthPercentage::fraction(0.0)),
            Position::center(),
        ),
        ClipPath::inset(Inset::uniform(LengthPercentage::fraction(0.5))),
        ClipPath::polygon(
            FillRule::NonZero,
            [
                (LengthPercentage::px(0.0), LengthPercentage::px(0.0)),
                (LengthPercentage::px(80.0), LengthPercentage::px(80.0)),
            ],
        ),
    ];
    for empty in empty_shapes {
        let mut win: InteractiveWindow<Msg> =
            InteractiveWindow::new(luminate_testkit::gpu::tiny_skia(), size, Color::WHITE);
        let back_cache = TextureCache::new();
        let front_cache = TextureCache::new();
        let view = || {
            stack![
                Layer::with_cache(
                    back_cache.clone(),
                    button(space().width(80.0).height(80.0)).on_press(Msg::Back),
                ),
                Layer::with_cache(
                    front_cache.clone(),
                    button(space().width(80.0).height(80.0)).on_press(Msg::Front),
                )
                .clip_path(empty.clone()),
            ]
        };
        let _ = win.frame(view());
        let centre = Point::new(40.0, 40.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(centre),
            &click_events(centre),
        );
        assert_eq!(
            msgs,
            vec![Msg::Back],
            "degenerate empty clip_path must yield 0 hits on Front and pass through to Back"
        );
    }

    // 7e (C4): Preserve3d clip_path hit-testing when:
    //   (1) a 100×100 clipped layer has an overflowing child member translated
    //       to x = 150 (so `content = picture.content.union(&region)` expands to
    //       250×100, while `content_bounds` stays 100×100), and
    //   (2) a clipped layer inside Preserve3d has an active Morph whose
    //       `morph.crop != content_bounds`.
    {
        let c4_size = Size::new(260.0, 120.0);
        let mut win: InteractiveWindow<Msg> =
            InteractiveWindow::new(luminate_testkit::gpu::tiny_skia(), c4_size, Color::WHITE);
        let back_cache = TextureCache::new();
        let front_cache = TextureCache::new();
        let child_cache = TextureCache::new();
        let circle = ClipPath::circle(ShapeRadius::ClosestSide, Position::center());
        let view = || {
            layer(stack![
                Layer::with_cache(
                    back_cache.clone(),
                    button(space().width(260.0).height(120.0))
                        .padding(0)
                        .on_press(Msg::Back),
                ),
                Layer::with_cache(
                    front_cache.clone(),
                    stack![
                        button(space().width(100.0).height(100.0))
                            .padding(0)
                            .on_press(Msg::Front),
                        Layer::with_cache(child_cache.clone(), space().width(100.0).height(100.0))
                            .transform(TransformList::new().translate_x(Length::px(150.0))),
                    ],
                )
                .transform(TransformList::new().translate_z(Length::px(10.0)))
                .clip_path(circle.clone()),
            ])
            .perspective(600.0)
            .transform_style(TransformStyle::Preserve3d)
        };
        let _ = win.frame(view());
        // `content_bounds` is 100×100 -> circle(closest-side at center) has
        // centre (50, 50), radius 50. (30, 50) is distance 20 <= 50 -> Front!
        // (125, 50) is outside 100×100 -> Back!
        let inside = Point::new(30.0, 50.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(inside),
            &click_events(inside),
        );
        assert_eq!(
            msgs,
            vec![Msg::Front],
            "C4 trigger 1: (30, 50) is inside circle(closest-side) of 100×100 content_bounds"
        );
        let outside = Point::new(125.0, 50.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(outside),
            &click_events(outside),
        );
        assert_eq!(
            msgs,
            vec![Msg::Back],
            "C4 trigger 1: (125, 50) is outside 100×100 content_bounds despite overflowing child"
        );
    }

    {
        // Trigger 2: Clipped layer inside Preserve3d with an active Morph
        // where `morph.crop` (width 50, height 100 -> [25..75, 0..100])
        // diverges from `content_bounds` (100×100 -> [0..100, 0..100]).
        let morph_size = Size::new(120.0, 120.0);
        let mut win: InteractiveWindow<Msg> =
            InteractiveWindow::new(luminate_testkit::gpu::tiny_skia(), morph_size, Color::WHITE);
        let back_cache = TextureCache::new();
        let front_cache = TextureCache::new();
        // `inset(0% 0% 0% 30%)`: in 100×100 content_bounds, left edge is x = 30.
        // In morph.crop [25..75, 0..100] (width 50), 30% from x = 25 would
        // wrongly be x = 25 + 15 = 40!
        // So source x = 35 is INSIDE `content_bounds`'s inset (35 >= 30),
        // while buggy `morph.crop` rejects it (35 < 40)!
        let clip = ClipPath::inset(Inset::new(
            LengthPercentage::px(0.0),
            LengthPercentage::px(0.0),
            LengthPercentage::px(0.0),
            LengthPercentage::fraction(0.30),
        ));
        let morph = Morph {
            target: Rectangle::new(Point::new(25.0, 0.0), Size::new(50.0, 100.0)),
            radius: 0.0,
            target_radius: 0.0,
        };
        let view = || {
            layer(stack![
                Layer::with_cache(
                    back_cache.clone(),
                    button(space().width(120.0).height(120.0))
                        .padding(0)
                        .on_press(Msg::Back),
                ),
                Layer::with_cache(
                    front_cache.clone(),
                    button(space().width(100.0).height(100.0))
                        .padding(0)
                        .on_press(Msg::Front),
                )
                .morph(0.5_f32, morph)
                .clip_path(clip.clone()),
            ])
            .perspective(600.0)
            .transform_style(TransformStyle::Preserve3d)
        };
        let _ = win.frame(view());
        // At t = 0.5 between 100×100 at (0,0) and 50×100 at (25,0):
        // frame is 75×100 at (12.5, 0), cover scale = max(75/100, 100/100) = 1.0,
        // so morph.crop is [12.5..87.5, 0..100] (width 75, centre x = 50).
        // `inset(left 30%)`:
        // - In `content_bounds` [0..100]: left edge = 30.0.
        // - In buggy `morph.crop` [12.5..87.5]: left edge = 12.5 + 0.30 * 75 = 35.0!
        // So screen/source x = 32.0 is INSIDE `content_bounds` (32 >= 30) -> Front!
        // And x = 25.0 is OUTSIDE `content_bounds` (25 < 30) -> Back!
        let inside_source_clip = Point::new(32.0, 50.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(inside_source_clip),
            &click_events(inside_source_clip),
        );
        assert_eq!(
            msgs,
            vec![Msg::Front],
            "C4 trigger 2: (32, 50) lies inside content_bounds's inset(left 30% = 30px) under active Morph"
        );
        let outside_source_clip = Point::new(25.0, 50.0);
        let (_, msgs) = win.run(
            view(),
            mouse::Cursor::Available(outside_source_clip),
            &click_events(outside_source_clip),
        );
        assert_eq!(
            msgs,
            vec![Msg::Back],
            "C4 trigger 2: (25, 50) lies outside content_bounds's inset(left 30% = 30px) under active Morph"
        );
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
fn clip_path_suppresses_native_overlay_while_transparent_mask_does_not() {
    let size = Size::new(80.0, 80.0);
    let owner = TextureCache::new();
    let mut win: InteractiveWindow<u8> =
        InteractiveWindow::new(luminate_testkit::gpu::tiny_skia(), size, Color::WHITE);

    let view = |clip_path: ClipPath, mask: MaskList| {
        let pick = pick_list([1_u8, 2_u8], None::<u8>, |v| v)
            .padding(0)
            .text_size(6)
            .width(8);
        let content = container(pick).width(80).height(80);
        Layer::with_cache(owner.clone(), content)
            .clip_path(clip_path)
            .mask(mask)
    };

    let is_white = |p: [u8; 4]| p[0] >= 250 && p[1] >= 250 && p[2] >= 250;
    let menu_pixels = |frame: &[u8]| {
        (12..80_u32)
            .flat_map(|y| (0..24_u32).map(move |x| (x, y)))
            .filter(|&(x, y)| !is_white(pixel(frame, 80, x, y)))
            .count()
    };

    let _ = win.frame(view(ClipPath::none(), MaskList::none()));
    let _ = win.run(
        view(ClipPath::none(), MaskList::none()),
        mouse::Cursor::Available(Point::new(4.0, 4.0)),
        &[Event::Mouse(mouse::Event::ButtonPressed(
            mouse::Button::Left,
        ))],
    );
    let open_count = menu_pixels(&win.frame(view(ClipPath::none(), MaskList::none())));
    assert!(open_count > 0, "pick_list menu should paint when unclipped");

    // A fully transparent `mask` MUST NOT suppress the native overlay.
    let transparent_mask = MaskList::from(
        MaskLayer::image(image::Handle::from_rgba(1, 1, vec![0, 0, 0, 0]))
            .with_mode(MaskMode::Alpha),
    );
    let masked_count = menu_pixels(&win.frame(view(ClipPath::none(), transparent_mask)));
    assert!(
        masked_count > 0,
        "transparent Layer::mask must NOT suppress native overlay"
    );

    // Disjoint `clip_path` suppresses the native overlay.
    let centre_circle = ClipPath::circle(ShapeRadius::px(20.0), Position::center());
    let clipped_count = menu_pixels(&win.frame(view(centre_circle.clone(), MaskList::none())));
    assert_eq!(
        clipped_count, 0,
        "clip_path disjoint from pick_list anchor must suppress its native overlay"
    );

    // Intersecting `clip_path` restores the native overlay.
    let corner_circle = ClipPath::circle(
        ShapeRadius::px(20.0),
        Position::new(LengthPercentage::px(4.0), LengthPercentage::px(4.0)),
    );
    let restored_count = menu_pixels(&win.frame(view(corner_circle, MaskList::none())));
    assert!(
        restored_count > 0,
        "clip_path intersecting pick_list anchor must keep native overlay visible"
    );

    // Clicking where the suppressed menu used to be does not select an option.
    assert_eq!(
        menu_pixels(&win.frame(view(centre_circle.clone(), MaskList::none()))),
        0
    );
    let click_at = Point::new(4.0, 18.0);
    let (_, selected) = win.run(
        view(centre_circle, MaskList::none()),
        mouse::Cursor::Available(click_at),
        &click_events(click_at),
    );
    assert_eq!(selected, Vec::<u8>::new());
}

// ---------------------------------------------------------------------------
// 8. Abutting, coincident, and overlapping subpaths: zero seams, zero phantom
//    bars, and exact render / hit-testing agreement
// ---------------------------------------------------------------------------

/// Builds a multi-subpath [`PathData`] from axis-aligned rectangles
/// `([x0, y0, x1, y1], clockwise)`.
fn multi_rect_path(rects: &[([f32; 4], bool)]) -> PathData {
    let mut b = PathData::builder();
    for &([x0, y0, x1, y1], cw) in rects {
        b = if cw {
            b.move_to(Point::new(x0, y0))
                .line_to(Point::new(x1, y0))
                .line_to(Point::new(x1, y1))
                .line_to(Point::new(x0, y1))
                .close()
        } else {
            b.move_to(Point::new(x0, y0))
                .line_to(Point::new(x0, y1))
                .line_to(Point::new(x1, y1))
                .line_to(Point::new(x1, y0))
                .close()
        };
    }
    b.build().expect("valid multi-rect path")
}

/// Builds two abutting opposite-winding triangles covering `[10..70]²` along
/// the main diagonal `x = y`.
fn abutting_opposite_diagonal_triangles() -> PathData {
    PathData::builder()
        // Upper-right triangle (CW)
        .move_to(Point::new(10.0, 10.0))
        .line_to(Point::new(70.0, 10.0))
        .line_to(Point::new(70.0, 70.0))
        .close()
        // Lower-left triangle (CCW — opposite winding)
        .move_to(Point::new(10.0, 10.0))
        .line_to(Point::new(10.0, 70.0))
        .line_to(Point::new(70.0, 70.0))
        .close()
        .build()
        .expect("valid abutting diagonal triangles")
}

#[allow(clippy::too_many_lines)]
pub(super) fn assert_abutting_and_overlapping_clip_path_pixels(
    mut make_renderer: impl FnMut() -> Renderer,
    backend: &str,
) {
    let size = Size::new(80.0, 80.0);
    let bg = Color::from_rgb(1.0, 0.0, 0.0);
    let fg = Color::from_rgb(0.0, 0.0, 1.0);
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];

    // 8a. Abutting opposite-winding diagonal triangles (integer 1× coords):
    //     zero transparent seam along the diagonal under both NonZero and EvenOdd.
    let diag_path = abutting_opposite_diagonal_triangles();
    for rule in [FillRule::NonZero, FillRule::EvenOdd] {
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).clip_path(ClipPath::path(rule, diag_path.clone())),
        ]);
        for d in 14..=66_u32 {
            assert_pixel_near(
                pixel(&shot, 80, d, d),
                blue,
                2,
                &format!("{backend} abutting diagonal ({rule:?}) pixel ({d}, {d})"),
            );
        }
        assert_pixel_near(
            pixel(&shot, 80, 5, 5),
            red,
            2,
            &format!("{backend} abutting diagonal ({rule:?}) exterior"),
        );
    }

    // 8b. Abutting vertical and horizontal opposite-winding subpaths at
    //     fractional (1×) and HiDPI (1.5×) scales: zero transparent seams.
    {
        let v_frac = multi_rect_path(&[
            ([10.0, 10.0, 40.5, 70.0], true),
            ([40.5, 10.0, 70.0, 70.0], false),
        ]);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).clip_path(ClipPath::path(FillRule::NonZero, v_frac)),
        ]);
        for y in 14..=66_u32 {
            assert_pixel_near(
                pixel(&shot, 80, 40, y),
                blue,
                2,
                &format!("{backend} vertical fractional seam at (40, {y})"),
            );
        }

        let h_frac = multi_rect_path(&[
            ([10.0, 10.0, 70.0, 40.5], true),
            ([10.0, 40.5, 70.0, 70.0], false),
        ]);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).clip_path(ClipPath::path(FillRule::NonZero, h_frac)),
        ]);
        for x in 14..=66_u32 {
            assert_pixel_near(
                pixel(&shot, 80, x, 40),
                blue,
                2,
                &format!("{backend} horizontal fractional seam at ({x}, 40)"),
            );
        }

        // Integer logical seam x = 41 at HiDPI 1.5× -> device x = 61.5 (pixel 61).
        let v_int = multi_rect_path(&[
            ([10.0, 10.0, 41.0, 70.0], true),
            ([41.0, 10.0, 70.0, 70.0], false),
        ]);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame_scaled(
            1.5,
            stack![
                solid(bg, 80.0, 80.0),
                layer(solid(fg, 80.0, 80.0)).clip_path(ClipPath::path(FillRule::NonZero, v_int)),
            ],
        );
        for dy in 20..=100_u32 {
            assert_pixel_near(
                pixel(&shot, 120, 61, dy),
                blue,
                2,
                &format!("{backend} HiDPI 1.5x vertical seam at (61, {dy})"),
            );
        }
    }

    // 8c. Coincident same-winding subpaths under EvenOdd: zero phantom opaque bar.
    {
        let coinc_eo = multi_rect_path(&[
            ([14.5, 14.0, 65.5, 66.0], true),
            ([14.5, 14.0, 65.5, 66.0], true),
        ]);
        let mut win = Window::new(make_renderer(), size, Color::BLACK);
        let shot = win.frame(stack![
            solid(bg, 80.0, 80.0),
            layer(solid(fg, 80.0, 80.0)).clip_path(ClipPath::path(FillRule::EvenOdd, coinc_eo)),
        ]);
        for y in (10..=70_u32).step_by(4) {
            for x in [14_u32, 15, 40, 65, 66] {
                assert_pixel_near(
                    pixel(&shot, 80, x, y),
                    red,
                    2,
                    &format!("{backend} coincident EvenOdd zero phantom bar at ({x}, {y})"),
                );
            }
        }
    }

    // 8d. Overlapping subpaths under NonZero vs EvenOdd.
    {
        let overlap = multi_rect_path(&[
            ([10.0, 10.0, 50.0, 70.0], true),
            ([30.0, 10.0, 70.0, 70.0], true),
        ]);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let mut win = Window::new(make_renderer(), size, Color::BLACK);
            let shot = win.frame(stack![
                solid(bg, 80.0, 80.0),
                layer(solid(fg, 80.0, 80.0)).clip_path(ClipPath::path(rule, overlap.clone())),
            ]);
            assert_pixel_near(
                pixel(&shot, 80, 20, 40),
                blue,
                2,
                &format!("{backend} overlap ({rule:?}) left single-cover"),
            );
            assert_pixel_near(
                pixel(&shot, 80, 60, 40),
                blue,
                2,
                &format!("{backend} overlap ({rule:?}) right single-cover"),
            );
            assert_pixel_near(
                pixel(&shot, 80, 40, 40),
                if rule == FillRule::NonZero { blue } else { red },
                2,
                &format!("{backend} overlap ({rule:?}) double-cover centre"),
            );
            assert_pixel_near(
                pixel(&shot, 80, 5, 5),
                red,
                2,
                &format!("{backend} overlap ({rule:?}) exterior"),
            );
        }
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
#[allow(clippy::too_many_lines)]
fn clip_path_abutting_and_overlapping_render_matches_hit_testing() {
    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Msg {
        Back,
        Front,
    }

    let size = Size::new(80.0, 80.0);
    let bg = Color::from_rgb(1.0, 0.0, 0.0);
    let fg = Color::from_rgb(0.0, 0.0, 1.0);
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];

    let check_case = |label: &str, clip: ClipPath, probes: &[(Point, Msg, [u8; 4])]| {
        let mut win: InteractiveWindow<Msg> =
            InteractiveWindow::new(luminate_testkit::gpu::tiny_skia(), size, Color::BLACK);
        let back_cache = TextureCache::new();
        let front_cache = TextureCache::new();
        let solid_box = |colour: Color| {
            container(space())
                .width(80.0)
                .height(80.0)
                .style(move |_| container::Style::default().background(colour))
        };
        let view = || {
            stack![
                Layer::with_cache(
                    back_cache.clone(),
                    button(solid_box(bg)).padding(0).on_press(Msg::Back),
                ),
                Layer::with_cache(
                    front_cache.clone(),
                    button(solid_box(fg)).padding(0).on_press(Msg::Front),
                )
                .clip_path(clip.clone()),
            ]
        };
        let shot = win.frame(view());
        for &(pt, ref want_msg, want_px) in probes {
            let px = pixel(&shot, 80, pt.x.floor() as u32, pt.y.floor() as u32);
            assert_pixel_near(
                px,
                want_px,
                2,
                &format!("{label}: rendered pixel at ({}, {})", pt.x, pt.y),
            );
            let (_, msgs) = win.run(view(), mouse::Cursor::Available(pt), &click_events(pt));
            assert_eq!(
                msgs,
                vec![want_msg.clone()],
                "{label}: pointer hit at ({}, {})",
                pt.x,
                pt.y
            );
        }
    };

    // 1. Abutting opposite-winding diagonal triangles: seam renders foreground & clicks hit Front.
    check_case(
        "abutting_diagonal_nonzero",
        ClipPath::path(FillRule::NonZero, abutting_opposite_diagonal_triangles()),
        &[
            (Point::new(40.0, 40.0), Msg::Front, blue),
            (Point::new(25.5, 25.5), Msg::Front, blue),
            (Point::new(5.0, 5.0), Msg::Back, red),
        ],
    );

    // 2. Abutting fractional vertical and horizontal opposite-winding subpaths.
    check_case(
        "abutting_vertical_fractional",
        ClipPath::path(
            FillRule::NonZero,
            multi_rect_path(&[
                ([10.0, 10.0, 40.5, 70.0], true),
                ([40.5, 10.0, 70.0, 70.0], false),
            ]),
        ),
        &[
            (Point::new(40.5, 40.0), Msg::Front, blue),
            (Point::new(5.0, 40.0), Msg::Back, red),
        ],
    );
    check_case(
        "abutting_horizontal_fractional",
        ClipPath::path(
            FillRule::NonZero,
            multi_rect_path(&[
                ([10.0, 10.0, 70.0, 40.5], true),
                ([10.0, 40.5, 70.0, 70.0], false),
            ]),
        ),
        &[
            (Point::new(40.0, 40.5), Msg::Front, blue),
            (Point::new(40.0, 5.0), Msg::Back, red),
        ],
    );

    // 3. Coincident same-winding subpaths under EvenOdd: zero phantom bar & clicks pass to Back.
    check_case(
        "coincident_evenodd",
        ClipPath::path(
            FillRule::EvenOdd,
            multi_rect_path(&[
                ([14.5, 14.0, 65.5, 66.0], true),
                ([14.5, 14.0, 65.5, 66.0], true),
            ]),
        ),
        &[
            (Point::new(14.5, 40.0), Msg::Back, red),
            (Point::new(40.0, 40.0), Msg::Back, red),
            (Point::new(65.5, 40.0), Msg::Back, red),
        ],
    );

    // 4. Overlapping subpaths under NonZero and EvenOdd: overlap, single-cover, and exterior agree.
    let overlap = multi_rect_path(&[
        ([10.0, 10.0, 50.0, 70.0], true),
        ([30.0, 10.0, 70.0, 70.0], true),
    ]);
    check_case(
        "overlapping_nonzero",
        ClipPath::path(FillRule::NonZero, overlap.clone()),
        &[
            (Point::new(20.0, 40.0), Msg::Front, blue),
            (Point::new(40.0, 40.0), Msg::Front, blue),
            (Point::new(60.0, 40.0), Msg::Front, blue),
            (Point::new(5.0, 5.0), Msg::Back, red),
        ],
    );
    check_case(
        "overlapping_evenodd",
        ClipPath::path(FillRule::EvenOdd, overlap),
        &[
            (Point::new(20.0, 40.0), Msg::Front, blue),
            (Point::new(40.0, 40.0), Msg::Back, red),
            (Point::new(60.0, 40.0), Msg::Front, blue),
            (Point::new(5.0, 5.0), Msg::Back, red),
        ],
    );
}

// ---------------------------------------------------------------------------
// Fast tier (tiny-skia)
// ---------------------------------------------------------------------------

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_clip_path_shapes() {
    assert_clip_path_shapes(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_abutting_and_overlapping_clip_path_pixels() {
    assert_abutting_and_overlapping_clip_path_pixels(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_degenerate_empty_clip_paths() {
    assert_degenerate_empty_clip_paths(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_animated_clip_path() {
    assert_animated_clip_path(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_chunked_clipped_layer() {
    assert_chunked_clipped_layer(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_clip_path_with_genie_and_named_backdrop() {
    assert_clip_path_with_genie_and_named_backdrop(luminate_testkit::gpu::tiny_skia, "tiny-skia");
}
