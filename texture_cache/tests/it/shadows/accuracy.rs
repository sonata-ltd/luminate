//! Pixel accuracy of `Layer::box_shadow` against the independent brute-force
//! supersampled `f64` 2D Gaussian convolution reference (`super::reference`).
//!
//! Covers outer shadows (sharp, rounded, elliptical, positive & negative
//! spread), inset shadows (sharp, rounded, positive & negative spread,
//! collapsed cutout), multi-shadow CSS front-to-back stacking (mixing outer
//! and inset), and translucent box knockout over an opaque background.

use iced::advanced::renderer;
use iced::widget::space;
use iced::{Color, Point, Rectangle, Size, Vector};
use iced_animate::Corners;
use iced_animate::filter::{Filter, FilterList};
use iced_animate::shadow::{BoxShadow, BoxShadowList};
use iced_animate::transform::TransformList;
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::{
    FrameTarget, Isolation, PixelSnap, Renderer, TextureRenderer, layer, stack,
};
use luminate_testkit::space::Space;
use luminate_testkit::tolerance::{GPU_VS_REFERENCE, Tolerance, assert_close, pixel};

use super::reference::render_box_shadow_scene_f64;
use super::{El, Window, at, solid};

pub(super) const CANVAS: Size = Size::new(96.0, 96.0);
const BOX_RECT: Rectangle = Rectangle {
    x: 26.0,
    y: 26.0,
    width: 44.0,
    height: 40.0,
};

#[derive(Clone)]
pub(super) struct AccuracyCase {
    pub(super) name: &'static str,
    pub(super) border: Rectangle,
    pub(super) corners: Corners,
    pub(super) box_fill: Option<Color>,
    pub(super) shadows: BoxShadowList,
    pub(super) bg: Color,
    pub(super) scale: f32,
}

impl AccuracyCase {
    pub(super) fn build(&self) -> El<'static> {
        let content: El<'static> = match self.box_fill {
            Some(colour) => solid(colour, self.border.width, self.border.height),
            None => space()
                .width(self.border.width)
                .height(self.border.height)
                .into(),
        };
        at(
            layer(content)
                .filter_quality(iced_texture_cache::FilterQuality::Bilinear)
                .pixel_snap(PixelSnap::Never)
                .border_radius(self.corners)
                .box_shadow(self.shadows.clone()),
            self.border.x,
            self.border.y,
        )
    }

    pub(super) fn render(&self, renderer: Renderer) -> (Vec<u8>, Space) {
        let space = Space::of(&renderer);
        let mut win = Window::new(renderer, CANVAS, self.bg);
        // Draw twice when `scale != 1.0`: `screenshot` establishes the scale
        // factor that subsequent frames record and render at.
        if (self.scale - 1.0).abs() > f32::EPSILON {
            let _ = win.frame_at_scale(
                self.build(),
                self.scale,
                &[],
                iced::mouse::Cursor::Unavailable,
            );
        }
        let shot = win.frame_at_scale(
            self.build(),
            self.scale,
            &[],
            iced::mouse::Cursor::Unavailable,
        );
        (shot, space)
    }

    pub(super) fn reference(&self, space: Space) -> Vec<u8> {
        let w = (CANVAS.width * self.scale).round() as usize;
        let h = (CANVAS.height * self.scale).round() as usize;
        render_box_shadow_scene_f64(
            w,
            h,
            f64::from(self.scale),
            self.bg,
            self.border,
            self.corners,
            self.box_fill,
            &self.shadows,
            space,
        )
    }
}

pub(super) fn outer_cases() -> Vec<AccuracyCase> {
    vec![
        AccuracyCase {
            name: "outer_sharp_rect",
            border: BOX_RECT,
            corners: Corners::ZERO,
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(4.0, 6.0), Color::from_rgba(0.0, 0.0, 0.0, 0.55))
                    .with_blur_radius(10.0),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
        AccuracyCase {
            name: "outer_rounded_rect",
            border: BOX_RECT,
            corners: Corners::from(12.0),
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(3.0, 5.0), Color::from_rgba(0.1, 0.2, 0.7, 0.65))
                    .with_blur_radius(10.0),
            ),
            bg: Color::from_rgb8(242, 236, 228),
            scale: 1.0,
        },
        AccuracyCase {
            name: "outer_elliptical_corners",
            border: BOX_RECT,
            corners: Corners {
                top_left: Vector::new(18.0, 10.0),
                top_right: Vector::new(10.0, 16.0),
                bottom_right: Vector::new(16.0, 12.0),
                bottom_left: Vector::new(8.0, 14.0),
            },
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(2.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.6))
                    .with_blur_radius(8.0),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
        AccuracyCase {
            name: "outer_positive_spread",
            border: BOX_RECT,
            corners: Corners::from(5.0),
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(
                    Vector::new(0.0, 3.0),
                    Color::from_rgba(0.15, 0.3, 0.65, 0.7),
                )
                .with_blur_radius(6.0)
                .with_spread(8.0),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
        AccuracyCase {
            name: "outer_negative_spread",
            border: BOX_RECT,
            corners: Corners::from(14.0),
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(6.0, 8.0), Color::from_rgba(0.0, 0.0, 0.0, 0.75))
                    .with_blur_radius(6.0)
                    .with_spread(-6.0),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
        AccuracyCase {
            name: "outer_rounded_hidpi_2x",
            border: Rectangle::new(Point::new(26.0, 26.0), Size::new(44.0, 40.0)),
            corners: Corners::from(10.0),
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(3.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.5))
                    .with_blur_radius(6.0),
            ),
            bg: Color::WHITE,
            scale: 2.0,
        },
    ]
}

pub(super) fn inset_cases() -> Vec<AccuracyCase> {
    vec![
        AccuracyCase {
            name: "inset_sharp",
            border: BOX_RECT,
            corners: Corners::ZERO,
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(4.0, 5.0), Color::from_rgba(0.0, 0.0, 0.0, 0.6))
                    .with_blur_radius(8.0)
                    .inset(),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
        AccuracyCase {
            name: "inset_rounded",
            border: BOX_RECT,
            corners: Corners::from(12.0),
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(3.0, 4.0), Color::from_rgba(0.0, 0.0, 0.0, 0.65))
                    .with_blur_radius(8.0)
                    .inset(),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
        AccuracyCase {
            name: "inset_asymmetric_elliptical_corners",
            border: BOX_RECT,
            corners: Corners {
                top_left: Vector::new(16.0, 10.0),
                top_right: Vector::new(8.0, 14.0),
                bottom_right: Vector::new(18.0, 12.0),
                bottom_left: Vector::new(10.0, 16.0),
            },
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(2.0, 3.0), Color::from_rgba(0.0, 0.0, 0.0, 0.6))
                    .with_blur_radius(8.0)
                    .inset(),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
        AccuracyCase {
            name: "inset_positive_spread",
            border: BOX_RECT,
            corners: Corners::from(14.0),
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(2.0, 2.0), Color::from_rgba(0.5, 0.1, 0.2, 0.7))
                    .with_blur_radius(6.0)
                    .with_spread(6.0)
                    .inset(),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
        AccuracyCase {
            name: "inset_negative_spread",
            border: BOX_RECT,
            corners: Corners::from(8.0),
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(8.0, 8.0), Color::from_rgba(0.1, 0.4, 0.2, 0.7))
                    .with_blur_radius(6.0)
                    .with_spread(-5.0)
                    .inset(),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
        AccuracyCase {
            name: "inset_collapsed_cutout",
            border: BOX_RECT,
            corners: Corners::from(12.0),
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::ZERO, Color::from_rgba(0.2, 0.45, 0.8, 0.55))
                    .with_blur_radius(8.0)
                    .with_spread(30.0)
                    .inset(),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
    ]
}

pub(super) fn multi_and_knockout_cases() -> Vec<AccuracyCase> {
    vec![
        // CSS front-to-back order mixing outer + inset: first in list paints on top.
        AccuracyCase {
            name: "multiple_css_order_outer_and_inset",
            border: BOX_RECT,
            corners: Corners::from(10.0),
            box_fill: None,
            shadows: BoxShadowList::new([
                // First outer: red, narrower spread -> paints ON TOP of blue outer.
                BoxShadow::new(Vector::new(6.0, 0.0), Color::from_rgb8(220, 35, 35))
                    .with_spread(3.0),
                // Second outer: blue, wider spread -> visible beyond red outer.
                BoxShadow::new(Vector::new(6.0, 0.0), Color::from_rgb8(30, 70, 220))
                    .with_spread(9.0),
                // First inset: green -> paints ON TOP of purple inset.
                BoxShadow::new(Vector::new(8.0, 8.0), Color::from_rgb8(25, 170, 60)).inset(),
                // Second inset: purple, deeper offset -> visible beyond green inset.
                BoxShadow::new(Vector::new(14.0, 14.0), Color::from_rgb8(140, 40, 190)).inset(),
            ]),
            bg: Color::WHITE,
            scale: 1.0,
        },
        // Translucent box (alpha = 0.5) over opaque white: outer shadow MUST NOT
        // bleed through inside the border box.
        AccuracyCase {
            name: "translucent_box_knockout",
            border: BOX_RECT,
            corners: Corners::ZERO,
            box_fill: Some(Color::from_rgba(0.1, 0.4, 0.9, 0.5)),
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::ZERO, Color::from_rgba(0.0, 0.0, 0.0, 0.9))
                    .with_blur_radius(12.0)
                    .with_spread(8.0),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
        // Rounded translucent box (alpha = 0.5) knockout over opaque white.
        AccuracyCase {
            name: "translucent_rounded_box_knockout",
            border: BOX_RECT,
            corners: Corners::from(10.0),
            box_fill: Some(Color::from_rgba(0.1, 0.4, 0.9, 0.5)),
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::ZERO, Color::from_rgba(0.0, 0.0, 0.0, 0.9))
                    .with_blur_radius(12.0)
                    .with_spread(8.0),
            ),
            bg: Color::WHITE,
            scale: 1.0,
        },
    ]
}

/// Tolerance for comparing dithered `Layer::box_shadow` output against the
/// undithered `f64` 2D discrete Gaussian convolution oracle:
/// - `Space::Encoded` (`tiny-skia`, `wgpu` with `web-colors`): `<= 3` levels
///   ([`GPU_VS_REFERENCE`] 2 levels + `<= 1` level from triangular blue-noise
///   dither in `(-1, +1)` LSB).
/// - `Space::Linear` (`wgpu` default): `<= 4` levels ([`GPU_VS_REFERENCE`] 2
///   levels + up to 2 encoded levels when a `±1/255` linear-alpha dither step
///   on a dark anti-aliased edge over a light background is amplified by the
///   IEC 61966-2-1 sRGB encode curve).
pub(super) const fn shadow_vs_reference_tolerance(space: Space) -> Tolerance {
    match space {
        Space::Encoded => Tolerance {
            levels: GPU_VS_REFERENCE.levels + 1,
            outliers: 0,
            reason: "dithered shadow against undithered f64 reference (Encoded): <= 3 levels (GPU_VS_REFERENCE + <= 1 level triangular dither)",
        },
        Space::Linear => Tolerance {
            levels: GPU_VS_REFERENCE.levels + 2,
            outliers: 0,
            reason: "dithered shadow against undithered f64 reference (Linear): <= 4 levels (GPU_VS_REFERENCE + linear-alpha dither amplified by sRGB encode)",
        },
    }
}

pub(super) fn assert_case_against_reference(case: &AccuracyCase, renderer: Renderer) -> Vec<u8> {
    let (got, space) = case.render(renderer);
    let want = case.reference(space);
    assert_close(
        &got,
        &want,
        shadow_vs_reference_tolerance(space),
        &format!("{} ({space:?}) against f64 reference", case.name),
    );
    got
}

pub(super) fn assert_translucent_knockout_interior(shot: &[u8], space: Space, label: &str) {
    let w = CANVAS.width as u32;
    let fill = Color::from_rgba(0.1, 0.4, 0.9, 0.5);
    let expected: [u8; 3] = [
        (space.over((fill.r * 255.0).round() as u8, 0.5, 255)).round() as u8,
        (space.over((fill.g * 255.0).round() as u8, 0.5, 255)).round() as u8,
        (space.over((fill.b * 255.0).round() as u8, 0.5, 255)).round() as u8,
    ];
    // Sample well inside the translucent border box (48, 46): must equal pure
    // `fill over WHITE` with zero bleed from the dark outer shadow behind it.
    let centre = pixel(shot, w, 48, 46);
    for ch in 0..3 {
        assert!(
            centre[ch].abs_diff(expected[ch]) <= GPU_VS_REFERENCE.levels,
            "{label}: interior pixel {centre:?} diverged from pure fill-over-white {expected:?} \
             (outer shadow bled through translucent box)"
        );
    }
    // And verify the outer shadow actually painted outside the border box at (20, 46)
    // (clearly darker than white in both linear and sRGB-encoded blending spaces).
    let outside = pixel(shot, w, 20, 46);
    assert!(
        outside[0] < 200 && outside[1] < 200 && outside[2] < 200,
        "{label}: expected visible dark outer shadow at (20, 46), got {outside:?}"
    );
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_outer_shadows_match_f64_reference() {
    for case in outer_cases() {
        let _ = assert_case_against_reference(&case, luminate_testkit::gpu::tiny_skia());
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_inset_shadows_match_f64_reference() {
    for case in inset_cases() {
        let _ = assert_case_against_reference(&case, luminate_testkit::gpu::tiny_skia());
    }
}

#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_multiple_shadows_and_knockout_match_f64_reference() {
    let cases = multi_and_knockout_cases();
    // 1. Multi-shadow CSS order (outer + inset).
    let multi = assert_case_against_reference(&cases[0], luminate_testkit::gpu::tiny_skia());
    let w = CANVAS.width as u32;
    // Box right edge = 26 + 44 = 70. Red outer reaches 70 + 6 + 3 = 79; blue reaches 85.
    let on_red = pixel(&multi, w, 75, 46);
    let on_blue = pixel(&multi, w, 82, 46);
    assert!(
        on_red[0] > 200 && on_red[2] < 60,
        "first outer shadow (red) must paint on top: got {on_red:?}"
    );
    assert!(
        on_blue[2] > 200 && on_blue[0] < 60,
        "second outer shadow (blue) must show beyond first: got {on_blue:?}"
    );
    // Inside box near top-left: green inset (8, 8) on top of purple inset (14, 14).
    let on_green_inset = pixel(&multi, w, 30, 30);
    let on_purple_inset = pixel(&multi, w, 37, 37);
    assert!(
        on_green_inset[1] > 140 && on_green_inset[0] < 60,
        "first inset shadow (green) must paint on top: got {on_green_inset:?}"
    );
    assert!(
        on_purple_inset[0] > 110 && on_purple_inset[2] > 160 && on_purple_inset[1] < 80,
        "second inset shadow (purple) must show beyond first: got {on_purple_inset:?}"
    );

    // 2. Translucent box knockout (sharp and rounded).
    let knockout = assert_case_against_reference(&cases[1], luminate_testkit::gpu::tiny_skia());
    assert_translucent_knockout_interior(&knockout, Space::Encoded, "tiny-skia sharp knockout");
    let (rounded_knockout, _) = cases[2].render(luminate_testkit::gpu::tiny_skia());
    assert_translucent_knockout_interior(
        &rounded_knockout,
        Space::Encoded,
        "tiny-skia rounded knockout",
    );
}

/// F1: Cancelling huge offset and spread (`offset = (-1e19, 0), spread = 1e19`)
/// must not round `nr = border_box[2] + ox + d` to `0.0` and cull the entire
/// visible outer shadow.
#[cfg(feature = "tiny-skia")]
#[test]
fn f1_cancelling_huge_offset_and_spread_outer_shadow_not_culled() {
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
        let mut win = Window::new(luminate_testkit::gpu::tiny_skia(), win_size, Color::WHITE);
        let shot = win.frame(scene);
        let px = pixel(&shot, w, sample.0, sample.1);
        assert!(
            px[0] < 10 && px[1] < 10 && px[2] < 10,
            "F1 ({label}): expected opaque black outer shadow at {sample:?}, got {px:?}"
        );
    }
}

/// Scale factors covering exact binary scales and those whose reciprocals are
/// non-terminating in binary (`1.25`, `1.5`, `1.75`, `3.0`).
pub(super) const FRACTIONAL_SCALES: [f32; 6] = [1.0, 1.25, 1.5, 1.75, 2.0, 3.0];

/// Bounding box `[min_x, min_y, max_x_exclusive, max_y_exclusive]` of pixels
/// that differ from `bg` in at least one RGB channel by more than `threshold`.
#[cfg(feature = "tiny-skia")]
fn non_background_bbox(
    shot: &[u8],
    width: u32,
    height: u32,
    bg: [u8; 3],
    threshold: u8,
) -> Option<[u32; 4]> {
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0_u32;
    let mut max_y = 0_u32;
    for y in 0..height {
        for x in 0..width {
            let p = pixel(shot, width, x, y);
            if p[0].abs_diff(bg[0]) > threshold
                || p[1].abs_diff(bg[1]) > threshold
                || p[2].abs_diff(bg[2]) > threshold
            {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    (min_x < max_x && min_y < max_y).then_some([min_x, min_y, max_x, max_y])
}

/// Box-shadow accuracy cases across all [`FRACTIONAL_SCALES`]: sharp (`blur=0`)
/// and blurred (`blur=4`) outer & inset shadows at non-zero integer and
/// fractional logical origins with odd and even sizes.
pub(super) fn fractional_scale_cases() -> Vec<AccuracyCase> {
    let mut cases = Vec::new();
    for &scale in &FRACTIONAL_SCALES {
        // Outer blur=0 at integer logical origin (10, 4), odd size 31x23.
        cases.push(AccuracyCase {
            name: "fractional_outer_sharp_int_origin",
            border: Rectangle {
                x: 10.0,
                y: 4.0,
                width: 31.0,
                height: 23.0,
            },
            corners: Corners::ZERO,
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::ZERO, Color::from_rgb8(10, 20, 40)).with_spread(4.0),
            ),
            bg: Color::WHITE,
            scale,
        });
        // Outer blur=4 at fractional logical origin (13.5, 7.25), even size 32x24.
        cases.push(AccuracyCase {
            name: "fractional_outer_blur4_frac_origin",
            border: Rectangle {
                x: 13.5,
                y: 7.25,
                width: 32.0,
                height: 24.0,
            },
            corners: Corners::from(6.0),
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(2.0, 3.0), Color::from_rgba(0.1, 0.2, 0.7, 0.7))
                    .with_blur_radius(4.0),
            ),
            bg: Color::WHITE,
            scale,
        });
        // Inset blur=0 at integer logical origin (10, 4), odd size 31x23.
        cases.push(AccuracyCase {
            name: "fractional_inset_sharp_int_origin",
            border: Rectangle {
                x: 10.0,
                y: 4.0,
                width: 31.0,
                height: 23.0,
            },
            corners: Corners::ZERO,
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(4.0, 4.0), Color::from_rgb8(20, 40, 180)).inset(),
            ),
            bg: Color::WHITE,
            scale,
        });
        // Inset blur=4 at fractional logical origin (13.5, 7.25), even size 32x24.
        cases.push(AccuracyCase {
            name: "fractional_inset_blur4_frac_origin",
            border: Rectangle {
                x: 13.5,
                y: 7.25,
                width: 32.0,
                height: 24.0,
            },
            corners: Corners::from(6.0),
            box_fill: None,
            shadows: BoxShadowList::from(
                BoxShadow::new(Vector::new(3.0, 4.0), Color::from_rgba(0.2, 0.1, 0.6, 0.75))
                    .with_blur_radius(4.0)
                    .inset(),
            ),
            bg: Color::WHITE,
            scale,
        });
    }
    cases
}

/// Regression test for fractional-scale software box-shadow 1px truncation:
/// verifies zero device-pixel drift across `[1.0, 1.25, 1.5, 1.75, 2.0, 3.0]`
/// for outer and inset shadows (`blur=0` and `blur=4`), integer and fractional
/// logical origins across `0..40`, and odd/even sizes.
#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_fractional_scale_box_shadows_have_zero_pixel_drift() {
    // 1. Exact device-pixel bounding box sweep across device origins 4..40 for
    //    sharp (`blur = 0`) outer and inset box shadows with odd and even sizes.
    let sizes_dev: [(u32, u32); 3] = [(17, 13), (24, 18), (31, 21)];
    let mut renderer = luminate_testkit::gpu::tiny_skia();
    for &sf in &FRACTIONAL_SCALES {
        let phys = Size::new(160_u32, 160_u32);
        let logical_size = Size::new(phys.width as f32 / sf, phys.height as f32 / sf);
        let target = FrameTarget::new(phys, sf).expect("frame target");

        for (idx, ox_dev) in (4_u32..40).step_by(3).enumerate() {
            let oy_dev = 4 + ((ox_dev * 5) % 33);
            let (dw, dh) = sizes_dev[idx % sizes_dev.len()];
            let spread_dev = 4_u32;

            // Outer sharp shadow: border box at `[ox_dev, oy_dev, ox_dev + dw, oy_dev + dh]`
            // with spread `4` device pixels covers `[ox_dev - 4, oy_dev - 4, ox_dev + dw + 4, oy_dev + dh + 4)`.
            let outer_el: El<'static> = at(
                layer(space().width(dw as f32 / sf).height(dh as f32 / sf)).box_shadow(
                    BoxShadow::new(Vector::ZERO, Color::BLACK).with_spread(spread_dev as f32 / sf),
                ),
                ox_dev as f32 / sf,
                oy_dev as f32 / sf,
            );
            let mut ui = UserInterface::build(
                outer_el,
                logical_size,
                user_interface::Cache::default(),
                &mut renderer,
            );
            renderer.begin_frame(target).expect("begin_frame");
            ui.draw(
                &mut renderer,
                &iced::Theme::Light,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                iced::mouse::Cursor::Unavailable,
            );
            let shot = renderer
                .screenshot_frame(target, Color::WHITE)
                .expect("screenshot");
            let bbox = non_background_bbox(&shot, phys.width, phys.height, [255, 255, 255], 16)
                .expect("outer shadow must draw visible pixels");
            assert_eq!(
                bbox,
                [
                    ox_dev - spread_dev,
                    oy_dev - spread_dev,
                    ox_dev + dw + spread_dev,
                    oy_dev + dh + spread_dev,
                ],
                "outer sharp box shadow drifted at sf={sf} origin=({ox_dev},{oy_dev}) size=({dw},{dh})"
            );

            // Inset sharp shadow: top and left 4-device-pixel bands inside
            // `[ox_dev, oy_dev, ox_dev + dw, oy_dev + dh)`.
            let inset_el: El<'static> = at(
                layer(space().width(dw as f32 / sf).height(dh as f32 / sf)).box_shadow(
                    BoxShadow::new(
                        Vector::new(spread_dev as f32 / sf, spread_dev as f32 / sf),
                        Color::BLACK,
                    )
                    .inset(),
                ),
                ox_dev as f32 / sf,
                oy_dev as f32 / sf,
            );
            let mut ui = UserInterface::build(
                inset_el,
                logical_size,
                user_interface::Cache::default(),
                &mut renderer,
            );
            renderer.begin_frame(target).expect("begin_frame");
            ui.draw(
                &mut renderer,
                &iced::Theme::Light,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                iced::mouse::Cursor::Unavailable,
            );
            let shot = renderer
                .screenshot_frame(target, Color::WHITE)
                .expect("screenshot");
            let bbox = non_background_bbox(&shot, phys.width, phys.height, [255, 255, 255], 16)
                .expect("inset shadow must draw visible pixels");
            assert_eq!(
                bbox,
                [ox_dev, oy_dev, ox_dev + dw, oy_dev + dh],
                "inset sharp box shadow drifted at sf={sf} origin=({ox_dev},{oy_dev}) size=({dw},{dh})"
            );
        }
    }

    // 2. Full `f64` reference pixel accuracy for sharp & blurred (`blur=0`,
    //    `blur=4`) outer & inset shadows at integer and fractional logical
    //    origins across all 6 scales.
    for case in fractional_scale_cases() {
        let _ = assert_case_against_reference(&case, luminate_testkit::gpu::tiny_skia());
    }
}

/// Regression test verifying widget-level box shadows have zero 1px drift
/// under 2D `Layer::transform` and isolated mode (`Isolation::Isolate` +
/// root-reading `backdrop_filter` descendant) across all [`FRACTIONAL_SCALES`].
#[cfg(feature = "tiny-skia")]
#[test]
fn tiny_skia_fractional_scale_box_shadow_transform_and_isolation_have_zero_drift() {
    let mut renderer = luminate_testkit::gpu::tiny_skia();

    for &sf in &FRACTIONAL_SCALES {
        let phys = Size::new(160_u32, 160_u32);
        let logical_size = Size::new(phys.width as f32 / sf, phys.height as f32 / sf);
        let target = FrameTarget::new(phys, sf).expect("frame target");

        // Chosen device origin `(13, 5)` and size `(25, 19)` with spread `4`
        // (shadow bbox `[9, 1, 42, 28)`): triggers 1px truncation at 1.25, 1.5,
        // 1.75, and 3.0 without `exact_strip_bounds`.
        let ox = 13_u32;
        let oy = 5_u32;
        let dw = 25_u32;
        let dh = 19_u32;
        let spread = 4_u32;

        // (a) 2D `Layer::transform` translation (moves the box by `(7, 5)` device pixels).
        let dx = 7_u32;
        let dy = 5_u32;
        let el_t: El<'static> = at(
            layer(space().width(dw as f32 / sf).height(dh as f32 / sf))
                .transform(TransformList::new().translate(dx as f32 / sf, dy as f32 / sf))
                .box_shadow(
                    BoxShadow::new(Vector::ZERO, Color::BLACK).with_spread(spread as f32 / sf),
                ),
            ox as f32 / sf,
            oy as f32 / sf,
        );
        let mut ui = UserInterface::build(
            el_t,
            logical_size,
            user_interface::Cache::default(),
            &mut renderer,
        );
        renderer.begin_frame(target).expect("begin_frame");
        ui.draw(
            &mut renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            iced::mouse::Cursor::Unavailable,
        );
        let shot = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("screenshot");
        let bbox = non_background_bbox(&shot, phys.width, phys.height, [255, 255, 255], 16)
            .expect("transformed outer shadow must draw");
        assert_eq!(
            bbox,
            [
                ox + dx - spread,
                oy + dy - spread,
                ox + dx + dw + spread,
                oy + dy + dh + spread,
            ],
            "transformed box shadow drifted at sf={sf}"
        );

        // (b) Isolated mode (`Isolation::Isolate` + root-reading `backdrop_filter`
        //     descendant forces `run_isolated = true` -> `begin_isolation()` -> `in_iso = true`).
        let iso_el: El<'static> = at(
            layer(stack![
                space().width(dw as f32 / sf).height(dh as f32 / sf),
                layer(space().width(2.0).height(2.0))
                    .backdrop_filter(FilterList::from(Filter::Invert(1.0))),
            ])
            .isolation(Isolation::Isolate)
            .box_shadow(BoxShadow::new(Vector::ZERO, Color::BLACK).with_spread(spread as f32 / sf)),
            ox as f32 / sf,
            oy as f32 / sf,
        );
        let mut ui = UserInterface::build(
            iso_el,
            logical_size,
            user_interface::Cache::default(),
            &mut renderer,
        );
        renderer.begin_frame(target).expect("begin_frame");
        ui.draw(
            &mut renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            iced::mouse::Cursor::Unavailable,
        );
        let shot = renderer
            .screenshot_frame(target, Color::WHITE)
            .expect("screenshot");
        let bbox = non_background_bbox(&shot, phys.width, phys.height, [255, 255, 255], 16)
            .expect("isolated box shadow must draw");
        assert_eq!(
            bbox,
            [ox - spread, oy - spread, ox + dw + spread, oy + dh + spread],
            "isolated box shadow drifted at sf={sf}"
        );
    }
}
