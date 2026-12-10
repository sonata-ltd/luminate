//! Scene interaction matrix for CSS shadows (run on both `tiny-skia` and
//! `wgpu`):
//! 1. `box_shadow` + `border_radius` + `backdrop_filter` (rounded frosted glass
//!    pane with unclipped outer shadow and inset shadow);
//! 2. `box_shadow` + 2D rotation/scale + `opacity < 1.0` + `filter`;
//! 3. `box_shadow` + `Preserve3d` (3D rotated card with outer & inset shadows
//!    while a 3D child remains 3D and intersects it);
//! 4. `box_shadow` + `text_shadow` + `filter` combined (`text_shadow` shadows
//!    only the content, never the box shadow);
//! 5. `box_shadow` on a `Strategy::Tiled` large layer.

use iced::widget::{container, row, space};
use iced::{Color, Degrees, Padding, Size, Vector};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::shadow::{BoxShadow, BoxShadowList, TextShadow};
use iced_animate::transform::TransformList;
use iced_animate::transform::scene::TransformStyle;
use iced_animate::values::Length;
use iced_texture_cache::testing::{
    force_surface_tiles, force_surface_tiles_setting, force_tiles, force_tiles_setting,
    surface_text_shadow_runs, surface_tile_records,
};
use iced_texture_cache::{GenieShape, Renderer, layer, stack};
use luminate_testkit::tolerance::{ROUNDING, assert_category, assert_close, pixel, rgb};

use super::{El, Window, at, solid};

const RED: Color = Color::from_rgb8(230, 30, 30);
const BLUE: Color = Color::from_rgb8(30, 60, 230);
const GREEN: Color = Color::from_rgb8(20, 190, 60);

struct RestoreForceTiles(bool);

impl RestoreForceTiles {
    fn set(on: bool) -> Self {
        let prev = force_tiles_setting();
        force_tiles(on);
        Self(prev)
    }
}

impl Drop for RestoreForceTiles {
    fn drop(&mut self) {
        force_tiles(self.0);
    }
}

struct RestoreForceSurfaceTiles(Option<u32>);

impl RestoreForceSurfaceTiles {
    fn set(side: Option<u32>) -> Self {
        let prev = force_surface_tiles_setting();
        force_surface_tiles(side);
        Self(prev)
    }
}

impl Drop for RestoreForceSurfaceTiles {
    fn drop(&mut self) {
        force_surface_tiles(self.0);
    }
}

/// 1. Rounded frosted glass pane (`border_radius` + `backdrop_filter`) with
///    both an unclipped outer `box_shadow` and an inset `box_shadow`.
pub(super) fn assert_box_shadow_with_border_radius_and_backdrop_filter(
    make_renderer: fn() -> Renderer,
) {
    let _guard = RestoreForceTiles::set(false);
    let win_size = Size::new(140.0, 140.0);
    let w = win_size.width as u32;

    // Split background: left half red [0..70), right half blue [70..140).
    let bg_split =
        || -> El<'static> { row![solid(RED, 70.0, 140.0), solid(BLUE, 70.0, 140.0)].into() };

    let build = |with_shadows: bool| -> El<'static> {
        let pane_content = solid(Color::from_rgba(1.0, 1.0, 1.0, 0.2), 68.0, 68.0);
        let mut pane = layer(pane_content)
            .border_radius(16.0)
            .backdrop_filter(FilterList::none().blur(Length::px(5.0)));
        if with_shadows {
            pane = pane.box_shadow(BoxShadowList::new([
                // Strong dark outer shadow extending past bottom-right [36..104, 36..104].
                BoxShadow::new(
                    Vector::new(10.0, 10.0),
                    Color::from_rgba(0.0, 0.0, 0.0, 0.85),
                )
                .with_blur_radius(6.0)
                .with_spread(2.0),
                // Green inset shadow along the top-left interior edge.
                BoxShadow::new(
                    Vector::new(6.0, 6.0),
                    Color::from_rgba(0.05, 0.85, 0.15, 0.85),
                )
                .with_blur_radius(4.0)
                .inset(),
            ]));
        }
        stack![bg_split(), at(pane, 36.0, 36.0)].into()
    };

    let mut win_plain = Window::new(make_renderer(), win_size, Color::WHITE);
    let plain = win_plain.frame(build(false));
    let mut win_shadowed = Window::new(make_renderer(), win_size, Color::WHITE);
    let shadowed = win_shadowed.frame(build(true));

    // (a) Backdrop blur blurs the red/blue seam at the pane's centre (70, 70):
    //     both red and blue channels are blended (neither pure red nor pure blue).
    let centre = pixel(&shadowed, w, 70, 70);
    assert!(
        centre[0] > 90 && centre[2] > 90,
        "frosted pane centre (70, 70) must show blurred red+blue seam: got {centre:?}"
    );

    // (b) Outside the rounded pane where the outer shadow falls (108, 75), the
    //     outer shadow is unclipped and visibly darkens the blue background.
    let plain_out = pixel(&plain, w, 108, 75);
    let shadow_out = pixel(&shadowed, w, 108, 75);
    assert!(
        shadow_out[2] + 50 < plain_out[2],
        "outer box_shadow outside rounded frosted glass must not be clipped: \
         plain={plain_out:?}, shadowed={shadow_out:?}"
    );

    // (c) Inside the top-left edge (52, 40), the green inset shadow tints the
    //     pane interior visibly greener than the plain frosted pane.
    let plain_in = pixel(&plain, w, 52, 40);
    let shadow_in = pixel(&shadowed, w, 52, 40);
    assert!(
        shadow_in[1] > plain_in[1] + 40,
        "inset box_shadow inside rounded frosted glass must be visible: \
         plain={plain_in:?}, shadowed={shadow_in:?}"
    );

    // (d) Outside the top-left rounded corner (37, 37) (outside the r=16 arc,
    //     and away from the +10/+10 bottom-right outer shadow), the red
    //     background stays unblurred red (backdrop was clipped to rounded corners).
    assert_category(
        rgb(pixel(&shadowed, w, 37, 37)),
        [230, 30, 30],
        "rounded frosted glass must clip backdrop at top-left corner",
    );
}

/// S6 regression: `backdrop_filter(Invert(1.0))` + `border_radius` +
/// (`outer box_shadow` or `text_shadow`) MUST clip the frosted backdrop to
/// rounded corners (never a square!), across 2D flat, `Preserve3d`, and with
/// a non-identity CSS `filter`.
#[allow(clippy::too_many_lines)]
pub(super) fn assert_backdrop_filter_invert_border_radius_with_shadows(
    make_renderer: fn() -> Renderer,
) {
    let _guard_tiles = RestoreForceTiles::set(false);
    let _guard_surface = RestoreForceSurfaceTiles::set(None);
    let win_size = Size::new(140.0, 140.0);
    let w = win_size.width as u32;

    let is_red = |px: [u8; 4]| px[0] > 180 && px[1] < 70 && px[2] < 70;
    let is_cyan = |px: [u8; 4]| px[0] < 80 && px[1] > 160 && px[2] > 160;

    let run_case = |label: &str, root: El<'static>| {
        let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
        let shot = win.frame(root);
        let corner = pixel(&shot, w, 38, 38);
        let centre = pixel(&shot, w, 70, 70);
        assert!(
            is_red(corner),
            "{label}: outer top-left corner (38, 38) outside r=24 arc must stay un-inverted RED \
             (frosted backdrop painted a square!): got {corner:?}"
        );
        assert!(
            is_cyan(centre),
            "{label}: rounded interior (70, 70) must be inverted CYAN: got {centre:?}"
        );
    };

    let text_content = || -> El<'static> {
        container(solid(BLUE, 10.0, 10.0))
            .padding(Padding {
                top: 44.0,
                right: 29.0,
                bottom: 14.0,
                left: 29.0,
            })
            .width(68.0)
            .height(68.0)
            .into()
    };

    // 1. 2D flat + outer box_shadow.
    run_case(
        "2D flat + outer box_shadow",
        stack![
            solid(RED, 140.0, 140.0),
            at(
                layer(space().width(68.0).height(68.0))
                    .border_radius(24.0)
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .box_shadow(BoxShadow::new(Vector::new(0.0, 18.0), Color::BLACK)),
                36.0,
                36.0,
            ),
        ]
        .into(),
    );

    // 2. 2D flat + text_shadow.
    run_case(
        "2D flat + text_shadow",
        stack![
            solid(RED, 140.0, 140.0),
            at(
                layer(text_content())
                    .border_radius(24.0)
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .text_shadow(TextShadow::new(Vector::new(0.0, 10.0), GREEN)),
                36.0,
                36.0,
            ),
        ]
        .into(),
    );

    // 3. 2D flat + outer box_shadow + filter(Brightness(0.95)).
    run_case(
        "2D flat + outer box_shadow + filter",
        stack![
            solid(RED, 140.0, 140.0),
            at(
                layer(space().width(68.0).height(68.0))
                    .border_radius(24.0)
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .filter(FilterList::from(Filter::Brightness(0.95)))
                    .box_shadow(BoxShadow::new(Vector::new(0.0, 18.0), Color::BLACK)),
                36.0,
                36.0,
            ),
        ]
        .into(),
    );

    // 4. Preserve3d + outer box_shadow + filter(Brightness(0.95)).
    run_case(
        "Preserve3d + outer box_shadow + filter",
        layer(stack![
            solid(RED, 140.0, 140.0),
            at(
                layer(space().width(68.0).height(68.0))
                    .border_radius(24.0)
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .filter(FilterList::from(Filter::Brightness(0.95)))
                    .box_shadow(BoxShadow::new(Vector::new(0.0, 18.0), Color::BLACK)),
                36.0,
                36.0,
            ),
        ])
        .transform_style(TransformStyle::Preserve3d)
        .into(),
    );

    // 5. Preserve3d + text_shadow + filter(Brightness(0.95)).
    run_case(
        "Preserve3d + text_shadow + filter",
        layer(stack![
            solid(RED, 140.0, 140.0),
            at(
                layer(text_content())
                    .border_radius(24.0)
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                    .filter(FilterList::from(Filter::Brightness(0.95)))
                    .text_shadow(TextShadow::new(Vector::new(0.0, 10.0), GREEN)),
                36.0,
                36.0,
            ),
        ])
        .transform_style(TransformStyle::Preserve3d)
        .into(),
    );
}

/// 2. `box_shadow` + 2D rotation/scale + `opacity < 1.0` + `filter` (`grayscale`).
pub(super) fn assert_box_shadow_with_2d_transform_opacity_and_filter(
    make_renderer: fn() -> Renderer,
) {
    let _guard = RestoreForceTiles::set(false);
    let win_size = Size::new(160.0, 160.0);
    let w = win_size.width as u32;

    // 40×40 blue box at (60, 60) -> centre (80, 80).
    // Outer red shadow at local (+22, 0), rotated 90° clockwise about centre ->
    // lands BELOW the box around (80, 106), scaled 1.2× -> (80, 106..118)!
    // Filter::Grayscale(1.0) runs over the whole layer (content + box_shadow),
    // so every non-white pixel must be greyscale (`r ≈ g ≈ b`).
    let build = |with_grayscale: bool| -> El<'static> {
        let mut l = layer(solid(BLUE, 40.0, 40.0))
            .border_radius(6.0)
            .box_shadow(BoxShadowList::new([
                BoxShadow::new(Vector::new(22.0, 0.0), RED)
                    .with_blur_radius(4.0)
                    .with_spread(2.0),
                BoxShadow::new(Vector::new(0.0, 6.0), GREEN)
                    .with_blur_radius(2.0)
                    .inset(),
            ]))
            .transform(TransformList::new().rotate(Degrees(90.0)).scale(1.2, 1.2))
            .opacity(0.65);
        if with_grayscale {
            l = l.filter(FilterList::from(Filter::Grayscale(1.0)));
        }
        at(l, 60.0, 60.0)
    };

    let mut win_colour = Window::new(make_renderer(), win_size, Color::WHITE);
    let shot_colour = win_colour.frame(build(false));
    let mut win_gray = Window::new(make_renderer(), win_size, Color::WHITE);
    let shot_gray = win_gray.frame(build(true));

    // Shadow rotated 90° CW lands below the box around (80, 115), NOT to the
    // right at (115, 80).
    let below_colour = pixel(&shot_colour, w, 80, 115);
    let right_colour = pixel(&shot_colour, w, 115, 80);
    assert!(
        below_colour[0] > below_colour[2] + 40 && below_colour[1] < 220,
        "rotated red outer shadow must appear below the 90°-turned box at (80, 115): got {below_colour:?}"
    );
    assert_eq!(
        right_colour,
        [255, 255, 255, 255],
        "unrotated shadow position (115, 80) must be empty white"
    );

    // With opacity = 0.65 over white, the centre (80, 80) is semi-transparent
    // (brighter than solid blue, darker than pure white).
    let centre_colour = pixel(&shot_colour, w, 80, 80);
    assert!(
        centre_colour[0] > 40 && centre_colour[0] < 220 && centre_colour[2] > 180,
        "opacity < 1.0 must blend the transformed box over white: got {centre_colour:?}"
    );

    // With Filter::Grayscale(1.0), BOTH the box centre and the rotated outer
    // shadow are desaturated (`r ≈ g ≈ b`) and visibly darker than white.
    for (label, pt) in [
        ("box centre", (80, 80)),
        ("rotated outer shadow", (80, 115)),
    ] {
        let px = pixel(&shot_gray, w, pt.0, pt.1);
        let spread = px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]);
        assert!(
            spread <= 4 && px[0] < 230,
            "grayscale filter must desaturate {label} at {pt:?}: got {px:?}"
        );
    }
}

/// 3. `box_shadow` + `Preserve3d`: a 3D rotated card with outer & inset shadows
///    does NOT flatten `Preserve3d`, so an intersecting 3D child crosses
///    through it in depth while both shadows remain visible.
pub(super) fn assert_box_shadow_with_preserve_3d(make_renderer: fn() -> Renderer) {
    let _guard = RestoreForceTiles::set(false);
    let win_size = Size::new(160.0, 120.0);
    let w = win_size.width as u32;

    // Parent card: 80×60 grey card at (40, 30), rotated +25° around Y in a
    // Preserve3d context with perspective(500).
    // Child card: 80×40 bright green card inside the parent, rotated -55°
    // around Y so one half is in front of the parent plane and the other half
    // goes behind it!
    // Parent carries both a bold red outer shadow (offset down by +14) and a
    // bold blue inset shadow (top edge, offset (0, +10)).
    let child = at(
        layer(solid(GREEN, 80.0, 36.0)).transform(TransformList::new().rotate_y(Degrees(-55.0))),
        0.0,
        12.0,
    );
    let card_content: El<'static> =
        stack![solid(Color::from_rgb8(210, 210, 210), 80.0, 60.0), child,].into();
    let card = layer(card_content)
        .transform_style(TransformStyle::Preserve3d)
        .transform(TransformList::new().rotate_y(Degrees(25.0)))
        .box_shadow(BoxShadowList::new([
            BoxShadow::new(Vector::new(0.0, 14.0), RED)
                .with_blur_radius(4.0)
                .with_spread(2.0),
            BoxShadow::new(Vector::new(0.0, 10.0), BLUE)
                .with_blur_radius(2.0)
                .inset(),
        ]));
    let root = layer(at(card, 40.0, 24.0))
        .perspective(500.0)
        .transform_style(TransformStyle::Preserve3d);

    let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
    let shot = win.frame(root);

    // Along the middle row (y = 54), check the left half vs right half of the
    // crossing green child: because `Preserve3d` is NOT flattened by
    // `box_shadow`, one side shows GREEN (in front of the grey card) and the
    // opposite side shows GREY (the child went behind the parent plane)!
    let left_mid = pixel(&shot, w, 58, 54);
    let right_mid = pixel(&shot, w, 102, 54);
    let is_green =
        |px: [u8; 4]| px[1] > px[0].saturating_add(50) && px[1] > px[2].saturating_add(50);
    let is_grey = |px: [u8; 4]| {
        let spread = px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]);
        spread < 25 && px[0] > 150 && px[0] < 240
    };
    assert!(
        (is_green(left_mid) && is_grey(right_mid)) || (is_grey(left_mid) && is_green(right_mid)),
        "box_shadow must NOT flatten Preserve3d: expected intersecting 3D child to show \
         green on one side and grey (occluded) on the other; got left={left_mid:?}, right={right_mid:?}"
    );

    // Outer red shadow below the 3D-projected card around (80, 92).
    let below = pixel(&shot, w, 80, 92);
    assert!(
        below[0] > below[1].saturating_add(60) && below[0] > below[2].saturating_add(60),
        "3D card outer box_shadow must be visible below the card at (80, 92): got {below:?}"
    );

    // Inset blue shadow near the top edge of the card around (80, 28).
    let top_inset = pixel(&shot, w, 80, 28);
    assert!(
        top_inset[2] > top_inset[0].saturating_add(60),
        "3D card inset box_shadow must be visible near the top edge at (80, 28): got {top_inset:?}"
    );
}

/// 4. `box_shadow` + `text_shadow` + `filter` combined: `text_shadow` shadows
///    ONLY the layer's content, NEVER the `box_shadow`!
pub(super) fn assert_box_shadow_text_shadow_and_filter_combined(make_renderer: fn() -> Renderer) {
    let _guard = RestoreForceTiles::set(false);
    let win_size = Size::new(140.0, 140.0);
    let w = win_size.width as u32;

    // Layer border box: 60×60 at (24, 24) -> [24..84, 24..84].
    // Inside it: a 20×20 blue content square at padding 10 -> [34..54, 34..54].
    // - Outer box_shadow: sharp GREEN at (0, +16) -> band at [24..84, 84..100].
    // - text_shadow: sharp RED at (+24, 0) -> casts red square at [58..78, 34..54].
    // - filter: Brightness(0.95) (active non-identity filter running over the
    //   combined layer).
    // Crucial check: to the right of the green box_shadow at (96, 92) (which is
    // 12px past the green band's right edge x=84, well within +24px if
    // text_shadow mistakenly shadowed box_shadow!), the pixel MUST be pure white!
    let content = container(solid(BLUE, 20.0, 20.0))
        .padding(Padding {
            top: 10.0,
            right: 30.0,
            bottom: 30.0,
            left: 10.0,
        })
        .width(60.0)
        .height(60.0);
    let root = at(
        layer(content)
            .box_shadow(BoxShadow::new(Vector::new(0.0, 16.0), GREEN))
            .text_shadow(TextShadow::new(Vector::new(24.0, 0.0), RED))
            .filter(FilterList::from(Filter::Brightness(0.95))),
        24.0,
        24.0,
    );

    let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
    let shot = win.frame(root);

    // 1. Original blue content at (44, 44).
    assert_category(
        rgb(pixel(&shot, w, 44, 44)),
        [28, 57, 218],
        "blue content square must render",
    );
    // 2. Red text_shadow of content at (68, 44).
    assert_category(
        rgb(pixel(&shot, w, 68, 44)),
        [218, 28, 28],
        "red text_shadow of content must appear at (+24, 0)",
    );
    // 3. Green outer box_shadow below border box at (54, 92).
    assert_category(
        rgb(pixel(&shot, w, 54, 92)),
        [19, 180, 57],
        "green outer box_shadow must appear below border box at (0, +16)",
    );
    // 4. Region to the right of the green box_shadow at (96, 92): MUST stay
    //    pure white — text_shadow must NEVER shadow the box_shadow!
    assert_eq!(
        pixel(&shot, w, 96, 92),
        [255, 255, 255, 255],
        "text_shadow must shadow ONLY content, NEVER box_shadow (found leaked pixel at (96, 92))"
    );
}

/// 5. `box_shadow` on a `Strategy::Tiled` layer matches the non-tiled layer.
pub(super) fn assert_box_shadow_on_tiled_layer(make_renderer: fn() -> Renderer) {
    let win_size = Size::new(128.0, 128.0);
    let w = win_size.width as u32;

    let build = || -> El<'static> {
        at(
            layer(solid(Color::from_rgb8(230, 232, 240), 56.0, 52.0))
                .border_radius(10.0)
                .box_shadow(BoxShadowList::new([
                    BoxShadow::new(
                        Vector::new(6.0, 8.0),
                        Color::from_rgba(0.85, 0.1, 0.15, 0.75),
                    )
                    .with_blur_radius(8.0)
                    .with_spread(2.0),
                    BoxShadow::new(
                        Vector::new(4.0, 4.0),
                        Color::from_rgba(0.1, 0.25, 0.85, 0.75),
                    )
                    .with_blur_radius(4.0)
                    .inset(),
                ])),
            32.0,
            28.0,
        )
    };

    let untiled = {
        let _guard = RestoreForceTiles::set(false);
        let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
        win.frame(build())
    };
    let tiled = {
        let _guard = RestoreForceTiles::set(true);
        let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
        // Two frames so tiled recording completes and composites identically.
        let _ = win.frame(build());
        win.frame(build())
    };

    assert_close(
        &tiled,
        &untiled,
        ROUNDING,
        "Strategy::Tiled layer with outer+inset box_shadow must match non-tiled layer",
    );

    // Sanity: both outer (red) and inset (blue) shadows actually painted.
    let outer_px = pixel(&tiled, w, 92, 60);
    let inset_px = pixel(&tiled, w, 36, 40);
    assert!(
        outer_px[0] > outer_px[2].saturating_add(40),
        "tiled layer must paint outer red shadow at (92, 60): got {outer_px:?}"
    );
    assert!(
        inset_px[2] > inset_px[0].saturating_add(40),
        "tiled layer must paint inset blue shadow at (36, 40): got {inset_px:?}"
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_box_shadow_with_border_radius_and_backdrop_filter() {
    assert_box_shadow_with_border_radius_and_backdrop_filter(luminate_testkit::gpu::tiny_skia);
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_box_shadow_with_2d_transform_opacity_and_filter() {
    assert_box_shadow_with_2d_transform_opacity_and_filter(luminate_testkit::gpu::tiny_skia);
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_box_shadow_with_preserve_3d() {
    assert_box_shadow_with_preserve_3d(luminate_testkit::gpu::tiny_skia);
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_box_shadow_text_shadow_and_filter_combined() {
    assert_box_shadow_text_shadow_and_filter_combined(luminate_testkit::gpu::tiny_skia);
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_box_shadow_on_tiled_layer() {
    assert_box_shadow_on_tiled_layer(luminate_testkit::gpu::tiny_skia);
}

/// S7 regression: `Layer::text_shadow` must NEVER be silently dropped under
/// nested child layers (`has_members`), forced tiling (`Strategy::Tiled` /
/// `surface_tiles` / `draw_window`), minification (`scale`), live `genie` warp,
/// or `backdrop_filter` + `filter`!
#[allow(clippy::too_many_lines)]
pub(super) fn assert_text_shadow_with_members_tiling_genie_and_backdrop(
    make_renderer: fn() -> Renderer,
) {
    let win_size = Size::new(140.0, 140.0);
    let w = win_size.width as u32;

    let is_red = |px: [u8; 4]| px[0] > 170 && px[1] < 80 && px[2] < 80;

    // 1. text_shadow + nested child layer (has_members) + box_shadow:
    //    both unscaled (`build_surface`), minified via `scale(0.5)` (`surface_tiles`),
    //    and `force_tiles(true)` (`Strategy::Tiled` + `surface_tiles`)!
    let build_members_box = |scale: Option<f32>| -> El<'static> {
        let child = container(layer(solid(BLUE, 20.0, 20.0)))
            .padding(Padding {
                top: 10.0,
                right: 30.0,
                bottom: 30.0,
                left: 10.0,
            })
            .width(60.0)
            .height(60.0);
        let mut parent = layer(child)
            .box_shadow(BoxShadow::new(Vector::new(0.0, 16.0), GREEN))
            .text_shadow(TextShadow::new(Vector::new(24.0, 0.0), RED));
        if let Some(s) = scale {
            parent = parent.transform(TransformList::new().scale(s, s));
        }
        at(parent, 24.0, 24.0)
    };
    {
        let _guard_tiles = RestoreForceTiles::set(false);
        let _guard_surface = RestoreForceSurfaceTiles::set(None);
        let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
        let shot = win.frame(build_members_box(None));
        let shadow_px = pixel(&shot, w, 68, 44);
        assert!(
            is_red(shadow_px),
            "unscaled text_shadow + has_members + box_shadow must paint red text shadow at (68, 44): got {shadow_px:?}"
        );
    }
    {
        // Minified scale(0.5) routes through `surface_tiles` with `has_members = true`!
        // Layer [24..84, 24..84] scaled 0.5 around centre (54, 54):
        // local (10..30, 10..30) -> centre at local (20, 20) -> world (54 - 10*0.5..54 - 0)
        // More simply: local (x, y) maps to 54 + (x - 30) * 0.5:
        // blue content local [10..30, 10..30] -> world [44..54, 44..54].
        // red text shadow (+24, 0) local [34..54, 10..30] -> world [56..66, 44..54].
        let _guard_tiles = RestoreForceTiles::set(false);
        let _guard_surface = RestoreForceSurfaceTiles::set(Some(32));
        let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
        let shot = win.frame(build_members_box(Some(0.5)));
        let shadow_px = pixel(&shot, w, 61, 49);
        assert!(
            is_red(shadow_px),
            "minified surface_tiles text_shadow + has_members + box_shadow must paint red text shadow at (61, 49): got {shadow_px:?}"
        );
    }
    {
        // Forced Strategy::Tiled with has_members!
        let _guard_tiles = RestoreForceTiles::set(true);
        let _guard_surface = RestoreForceSurfaceTiles::set(None);
        let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
        let _ = win.frame(build_members_box(None));
        let shot = win.frame(build_members_box(None));
        let shadow_px = pixel(&shot, w, 68, 44);
        assert!(
            is_red(shadow_px),
            "tiled text_shadow + has_members + box_shadow must paint red text shadow at (68, 44): got {shadow_px:?}"
        );
    }

    // 2. text_shadow + nested child layer (has_members) WITHOUT box_shadow:
    //    must cast text_shadow ONCE (at +24 -> x=68), NOT twice (at +48 -> x=92)!
    {
        let _guard_tiles = RestoreForceTiles::set(false);
        let _guard_surface = RestoreForceSurfaceTiles::set(None);
        let child = container(layer(solid(BLUE, 20.0, 20.0)))
            .padding(Padding {
                top: 10.0,
                right: 30.0,
                bottom: 30.0,
                left: 10.0,
            })
            .width(60.0)
            .height(60.0);
        let root = at(
            layer(child).text_shadow(TextShadow::new(Vector::new(24.0, 0.0), RED)),
            24.0,
            24.0,
        );
        let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
        let shot = win.frame(root);
        let shadow_px = pixel(&shot, w, 68, 44);
        let double_px = pixel(&shot, w, 92, 44);
        assert!(
            is_red(shadow_px),
            "text_shadow + has_members (no box_shadow) must paint red shadow at (68, 44): got {shadow_px:?}"
        );
        assert_eq!(
            double_px,
            [255, 255, 255, 255],
            "text_shadow + has_members (no box_shadow) must NOT double-apply text_shadow at (92, 44): got {double_px:?}"
        );
    }

    // 3. text_shadow + box_shadow + forced tiling (`Strategy::Tiled`, no members):
    //    must match untiled render!
    let build_tiled_shadow = || -> El<'static> {
        let content = container(solid(BLUE, 20.0, 20.0))
            .padding(Padding {
                top: 10.0,
                right: 30.0,
                bottom: 30.0,
                left: 10.0,
            })
            .width(60.0)
            .height(60.0);
        at(
            layer(content)
                .box_shadow(BoxShadow::new(Vector::new(0.0, 16.0), GREEN))
                .text_shadow(TextShadow::new(Vector::new(24.0, 0.0), RED)),
            24.0,
            24.0,
        )
    };
    {
        let untiled = {
            let _guard_tiles = RestoreForceTiles::set(false);
            let _guard_surface = RestoreForceSurfaceTiles::set(None);
            let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
            win.frame(build_tiled_shadow())
        };
        let tiled = {
            let _guard_tiles = RestoreForceTiles::set(true);
            let _guard_surface = RestoreForceSurfaceTiles::set(None);
            let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
            let _ = win.frame(build_tiled_shadow());
            win.frame(build_tiled_shadow())
        };
        let shadow_px = pixel(&tiled, w, 68, 44);
        assert!(
            is_red(shadow_px),
            "Strategy::Tiled text_shadow + box_shadow must paint red text shadow at (68, 44): got {shadow_px:?}"
        );
        assert_close(
            &tiled,
            &untiled,
            ROUNDING,
            "Strategy::Tiled text_shadow + box_shadow must match untiled render",
        );
    }

    // 4. draw_window path: text_shadow + box_shadow + filter + has_members + Strategy::Tiled!
    {
        let _guard_tiles = RestoreForceTiles::set(true);
        let _guard_surface = RestoreForceSurfaceTiles::set(None);
        let build = || -> El<'static> {
            let child = container(layer(solid(BLUE, 20.0, 20.0)))
                .padding(Padding {
                    top: 10.0,
                    right: 30.0,
                    bottom: 30.0,
                    left: 10.0,
                })
                .width(60.0)
                .height(60.0);
            at(
                layer(child)
                    .box_shadow(BoxShadow::new(Vector::new(0.0, 16.0), GREEN))
                    .text_shadow(TextShadow::new(Vector::new(24.0, 0.0), RED))
                    .filter(FilterList::from(Filter::Brightness(0.95))),
                24.0,
                24.0,
            )
        };
        let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
        let _ = win.frame(build());
        let shot = win.frame(build());
        let shadow_px = pixel(&shot, w, 68, 44);
        assert!(
            is_red(shadow_px),
            "draw_window (tiled + filter + has_members + box_shadow + text_shadow) must paint red text shadow at (68, 44): got {shadow_px:?}"
        );
    }

    // 5. text_shadow + box_shadow + live genie warp (both untiled and forced-tiled).
    for forced in [false, true] {
        let _guard_tiles = RestoreForceTiles::set(forced);
        let _guard_surface = RestoreForceSurfaceTiles::set(None);
        let build = || -> El<'static> {
            // Place the 20×20 blue square vertically centred inside [0..60]
            // and use progress = 0.75 so it stays inside the live genie funnel
            // on both wgpu's exact warp and tiny-skia's affine fallback.
            let content = container(solid(BLUE, 20.0, 20.0))
                .padding(Padding {
                    top: 20.0,
                    right: 30.0,
                    bottom: 20.0,
                    left: 10.0,
                })
                .width(60.0)
                .height(60.0);
            at(
                layer(content)
                    .box_shadow(BoxShadow::new(Vector::new(0.0, 16.0), GREEN))
                    .text_shadow(TextShadow::new(Vector::new(24.0, 0.0), RED))
                    .genie(0.75, GenieShape::default()),
                24.0,
                24.0,
            )
        };
        let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
        let _ = win.frame(build());
        let shot = win.frame(build());
        let red_pixels = shot
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| is_red(**px))
            .count();
        assert!(
            red_pixels > 40,
            "text_shadow + box_shadow + live genie (forced_tiles={forced}) must paint visible red text shadow pixels: got {red_pixels}"
        );
    }

    // 6. text_shadow + backdrop_filter + filter (both untiled and forced-tiled).
    for forced in [false, true] {
        let _guard_tiles = RestoreForceTiles::set(forced);
        let _guard_surface = RestoreForceSurfaceTiles::set(None);
        let build = || -> El<'static> {
            let content = container(solid(BLUE, 20.0, 20.0))
                .padding(Padding {
                    top: 10.0,
                    right: 30.0,
                    bottom: 30.0,
                    left: 10.0,
                })
                .width(60.0)
                .height(60.0);
            stack![
                solid(Color::from_rgb8(240, 240, 240), 140.0, 140.0),
                at(
                    layer(content)
                        .backdrop_filter(FilterList::from(Filter::Invert(1.0)))
                        .filter(FilterList::from(Filter::Brightness(0.95)))
                        .text_shadow(TextShadow::new(Vector::new(24.0, 0.0), RED)),
                    24.0,
                    24.0,
                ),
            ]
            .into()
        };
        let mut win = Window::new(make_renderer(), win_size, Color::WHITE);
        let _ = win.frame(build());
        let shot = win.frame(build());
        let shadow_px = pixel(&shot, w, 68, 44);
        assert!(
            is_red(shadow_px),
            "text_shadow + backdrop_filter + filter (forced_tiles={forced}) must paint red text shadow at (68, 44): got {shadow_px:?}"
        );
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_backdrop_filter_invert_border_radius_with_shadows() {
    assert_backdrop_filter_invert_border_radius_with_shadows(luminate_testkit::gpu::tiny_skia);
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_text_shadow_with_members_tiling_genie_and_backdrop() {
    assert_text_shadow_with_members_tiling_genie_and_backdrop(luminate_testkit::gpu::tiny_skia);
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_surface_tiles_text_shadow_does_not_thrash_stamp() {
    let _guard_tiles = RestoreForceTiles::set(false);
    let _guard_surface = RestoreForceSurfaceTiles::set(Some(32));
    let win_size = Size::new(140.0, 140.0);
    let w = win_size.width as u32;

    let layer_cache = iced_texture_cache::TextureCache::new();
    let build = || -> El<'static> {
        let content = container(solid(BLUE, 20.0, 20.0))
            .padding(Padding {
                top: 10.0,
                right: 30.0,
                bottom: 30.0,
                left: 10.0,
            })
            .width(60.0)
            .height(60.0);
        at(
            layer(content)
                .cache(layer_cache.clone())
                .box_shadow(BoxShadow::new(Vector::new(0.0, 16.0), GREEN))
                .text_shadow(TextShadow::new(Vector::new(24.0, 0.0), RED)),
            24.0,
            24.0,
        )
    };

    let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let tiles_before = surface_tile_records();
    let runs_before = surface_text_shadow_runs();
    let shot = win.frame(build());
    let tiles_recorded = surface_tile_records() - tiles_before;
    let runs_frame1 = surface_text_shadow_runs() - runs_before;

    assert!(
        tiles_recorded >= 4,
        "expected >= 4 forced surface tiles to exercise multi-tile stamp caching; got {tiles_recorded}"
    );
    assert_eq!(
        runs_frame1, 1,
        "surface_tiles must compute text_shadow ONCE across all {tiles_recorded} tiles \
         (not thrash text_shadow_stamp once per tile!): got {runs_frame1} runs"
    );

    let runs_before2 = surface_text_shadow_runs();
    let _ = win.frame(build());
    let runs_frame2 = surface_text_shadow_runs() - runs_before2;
    assert_eq!(
        runs_frame2, 0,
        "steady-state redraw must run 0 surface text_shadow passes: got {runs_frame2}"
    );

    let shadow_px = pixel(&shot, w, 68, 44);
    assert!(
        shadow_px[0] > 170 && shadow_px[1] < 80 && shadow_px[2] < 80,
        "forced multi-tile surface must still paint red text shadow at (68, 44): got {shadow_px:?}"
    );

    // Also verify zero stamp thrashing when `has_members` is true across multi-tile surface!
    let outer_cache = iced_texture_cache::TextureCache::new();
    let member_cache = iced_texture_cache::TextureCache::new();
    let build_members = || -> El<'static> {
        let content = container(layer(solid(BLUE, 20.0, 20.0)).cache(member_cache.clone()))
            .padding(Padding {
                top: 10.0,
                right: 30.0,
                bottom: 30.0,
                left: 10.0,
            })
            .width(60.0)
            .height(60.0);
        at(
            layer(content)
                .cache(outer_cache.clone())
                .box_shadow(BoxShadow::new(Vector::new(0.0, 16.0), GREEN))
                .text_shadow(TextShadow::new(Vector::new(24.0, 0.0), RED)),
            24.0,
            24.0,
        )
    };
    let mut win_m = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
    let tiles_m_before = surface_tile_records();
    let runs_m_before = surface_text_shadow_runs();
    let shot_m = win_m.frame(build_members());
    let tiles_m = surface_tile_records() - tiles_m_before;
    let runs_m1 = surface_text_shadow_runs() - runs_m_before;
    assert!(
        tiles_m >= 4,
        "expected >= 4 surface tiles for has_members; got {tiles_m}"
    );
    assert_eq!(
        runs_m1, 1,
        "surface_tiles with has_members must compute text_shadow ONCE across all {tiles_m} tiles: got {runs_m1}"
    );
    let runs_m_before2 = surface_text_shadow_runs();
    let _ = win_m.frame(build_members());
    assert_eq!(
        surface_text_shadow_runs() - runs_m_before2,
        0,
        "steady-state redraw with has_members must run 0 surface text_shadow passes"
    );
    let shadow_m_px = pixel(&shot_m, w, 68, 44);
    assert!(
        shadow_m_px[0] > 170 && shadow_m_px[1] < 80 && shadow_m_px[2] < 80,
        "forced multi-tile surface with has_members must paint red text shadow at (68, 44): got {shadow_m_px:?}"
    );
}
