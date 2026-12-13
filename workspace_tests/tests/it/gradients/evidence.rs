//! The plan's §4 acceptance targets, measured: each backend's stored
//! pixels (composited over black and over white) against an independent
//! `f64` reference (`gradient_reference`) — the box filter of the point
//! colour times the painted shape, by adaptive cubature — quantised by
//! rounding. Dithering off. Run in release.
// One table of cases, targets per class as the plan states them, and pixel
// indices that are small.
#![allow(
    clippy::match_same_arms,
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    // Pixel geometry: x, y, s(cale), r(adius), w(idth), h(eight).
    clippy::many_single_char_names,
    // A renderer handed to a drawing closure: `&mut dyn FnMut(&mut dyn
    // FnMut(&mut Renderer))`.
    clippy::type_complexity
)]

use luminate_testkit::space as blending;

use std::time::Duration;

use gradient_reference as reference;
use iced::advanced::Renderer as _;
use iced::advanced::clipboard;
use iced::advanced::renderer::{self, Headless};
use iced::time::Instant;
use iced::{Color, Degrees, Event, Rectangle, Size, mouse, window};
use iced_test::runtime::user_interface::{self, UserInterface};
use iced_texture_cache::iced_animate::gradient::{
    CircleSize, ColorSpace, Component, Corner, Extent, Gradient, HueMethod, Interpolation,
    LineOffset, PolarSpace, Position, RadialShape, RectangularSpace, Side, StopColor,
};
use iced_texture_cache::iced_animate::values::LengthPercentage;
use iced_texture_cache::testing::headless_tiny_skia;
use iced_texture_cache::{Renderer, gradient};
use luminate_testkit::Sweep;
use luminate_testkit::tolerance::{GPU_VS_REFERENCE, ROUNDING, Tolerance};

/// Tests here whose GPU renderer is expected to use more than the file's
/// default video memory (`headless_wgpu`): none.
const GPU_MIB: &[(&str, u64)] = &[];

type El<'a> = iced_texture_cache::Element<'a, ()>;

const SIZE: Size = Size::new(96.0, 64.0);
const RADIUS: f32 = 13.5;

/// One case: the production gradient and the reference's description of
/// the same thing, and the classes its pixels are measured in.
struct Case {
    name: &'static str,
    gradient: Gradient,
    spec: reference::Spec,
    class: Class,
    /// Where the radial or conic centre is, in box pixels.
    centre: Option<(f64, f64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Class {
    /// Smooth, in gamut, rectangular spaces.
    Smooth,
    /// Polar spaces, or samples that are gamut mapped.
    Polar,
    /// Hard stops, repeat wraps, the conic seam.
    Discontinuous,
    /// Within 2 px of a radial or conic centre.
    Centre,
    /// Minified repeating (≥ 4 periods a pixel).
    Minified,
    /// Shape-coverage pixels in the corners.
    Corners,
    /// Corner pixels a hard colour edge (a stop, the conic seam) also
    /// crosses: the case a single footprint colour times coverage gets
    /// wrong (12 LSB measured before), which sub-pixel integration of
    /// partly covered pixels fixes.
    CornerDiscontinuity,
    /// Corner pixels of a repeating gradient whose period (0.2 px) is below
    /// the 4×4 sub-pixel size: 5 LSB measured with 4×4 sub-pixels, hence
    /// the adaptive finer sub-sampling where the period is that fine.
    CornerMinified,
}

/// Pixels within 2 px of a radial or conic centre against the stored
/// reference: the distance and angle there come from `f32` `sqrt` and
/// `atan2` over a few device pixels, whose relative error is largest, so
/// one level more than [`GPU_VS_REFERENCE`].
const CENTRE: Tolerance = Tolerance {
    levels: 3,
    outliers: 0,
    reason: "within 2 px of a gradient centre: f32 sqrt/atan2 lose precision, <= 3 levels",
};

/// A gradient against the reference as stored, on either backend: a hard
/// stop or a seam may land on either side of a pixel's `f32` evaluation.
const STORED_REFERENCE: Tolerance = GPU_VS_REFERENCE.because(
    "a gradient against the stored f64 reference: <= 2 levels (f32 evaluation at hard stops)",
);

impl Class {
    /// The plan's targets: max error (LSB) and the share of exact bytes.
    /// Smooth and minified ramps are one store of the exact value; polar,
    /// discontinuous and corner pixels evaluate in `f32` against the `f64`
    /// reference.
    fn target(self) -> (u8, f64) {
        match self {
            Self::Smooth => (ROUNDING.levels, 0.99),
            Self::Polar => (STORED_REFERENCE.levels, 0.95),
            Self::Discontinuous | Self::Corners => (STORED_REFERENCE.levels, 0.0),
            Self::Centre => (CENTRE.levels, 0.0),
            Self::Minified => (ROUNDING.levels, 0.0),
            Self::CornerDiscontinuity => (STORED_REFERENCE.levels, 0.0),
            Self::CornerMinified => (STORED_REFERENCE.levels, 0.0),
        }
    }
}

fn ref_rgb(c: Color) -> reference::Colour {
    reference::Colour::rgb(c.r.into(), c.g.into(), c.b.into(), c.a.into())
}

fn oklch(l: f32, c: f32, h: f32) -> (StopColor, reference::Colour) {
    (
        StopColor::new(
            ColorSpace::Oklch,
            [
                Component::Value(l),
                Component::Value(c),
                Component::Value(h),
            ],
            Component::Value(1.0),
        )
        .unwrap(),
        reference::Colour::of(
            reference::Space::Oklch,
            [Some(l.into()), Some(c.into()), Some(h.into())],
            1.0,
        ),
    )
}

fn cases() -> Vec<Case> {
    use reference::{Item as I, Shape as S, Space as R};
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let white = Color::WHITE;
    let clear = Color::TRANSPARENT;
    // Near black: a level or a few of encoded storage, where one linear
    // step is up to 13 of them.
    let near_red = Color::from_rgb(0.02, 0.01, 0.0);
    let near_blue = Color::from_rgb(0.0, 0.004, 0.03);
    let near_grey = Color::from_rgb(0.008, 0.008, 0.008);
    let faint_red = Color::from_rgba(1.0, 0.0, 0.0, 0.3);
    let half_blue = Color::from_rgba(0.0, 0.0, 1.0, 0.6);
    let dark_green = Color::from_rgba(0.0, 0.02, 0.0, 0.5);
    let pale_yellow = Color::from_rgba(0.9, 0.9, 0.2, 0.25);
    let stop = |c: Color| I::Stop(ref_rgb(c), None);
    let stop_at = |c: Color, px: f64, f: f64| I::Stop(ref_rgb(c), Some((px, f)));
    let (green_ok, green_ref) = oklch(0.65, 0.2, 140.0);
    let (blue_ok, blue_ref) = oklch(0.5, 0.25, 265.0);
    vec![
        Case {
            name: "linear 30deg srgb",
            gradient: Gradient::linear(Degrees(30.0)).stop(red).stop(blue),
            spec: reference::Spec {
                shape: S::Linear(30.0),
                items: vec![stop(red), stop(blue)],
                space: None,
                repeating: false,
            },
            class: Class::Smooth,
            centre: None,
        },
        Case {
            name: "linear to top right, oklab, hint 20%",
            gradient: Gradient::linear(Corner::TopRight)
                .stop(red)
                .hint(LineOffset::fraction(0.2))
                .stop(white)
                .with_interpolation(Interpolation::Rectangular(RectangularSpace::Oklab)),
            spec: reference::Spec {
                shape: S::LinearCorner {
                    right: true,
                    top: true,
                },
                items: vec![stop(red), I::Hint((0.0, 0.2)), stop(white)],
                space: Some((R::Oklab, reference::Hue::Shorter)),
                repeating: false,
            },
            class: Class::Smooth,
            centre: None,
        },
        Case {
            name: "linear srgb-linear to transparent",
            gradient: Gradient::linear(Side::Right)
                .stop(red)
                .stop(clear)
                .with_interpolation(Interpolation::Rectangular(RectangularSpace::SrgbLinear)),
            spec: reference::Spec {
                shape: S::Linear(90.0),
                items: vec![stop(red), stop(clear)],
                space: Some((R::SrgbLinear, reference::Hue::Shorter)),
                repeating: false,
            },
            class: Class::Smooth,
            centre: None,
        },
        Case {
            name: "linear oklch longer (gamut mapped)",
            gradient: Gradient::linear(Side::Right)
                .stop(green_ok)
                .stop(blue_ok)
                .with_interpolation(Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer)),
            spec: reference::Spec {
                shape: S::Linear(90.0),
                items: vec![I::Stop(green_ref, None), I::Stop(blue_ref, None)],
                space: Some((R::Oklch, reference::Hue::Longer)),
                repeating: false,
            },
            class: Class::Polar,
            centre: None,
        },
        Case {
            name: "linear hsl shorter",
            gradient: Gradient::linear(Degrees(200.0))
                .stop(Color::from_rgb(1.0, 0.8, 0.0))
                .stop(Color::from_rgb(0.1, 0.2, 0.9))
                .with_interpolation(Interpolation::Polar(PolarSpace::Hsl, HueMethod::Shorter)),
            spec: reference::Spec {
                shape: S::Linear(200.0),
                items: vec![
                    stop(Color::from_rgb(1.0, 0.8, 0.0)),
                    stop(Color::from_rgb(0.1, 0.2, 0.9)),
                ],
                space: Some((R::Hsl, reference::Hue::Shorter)),
                repeating: false,
            },
            class: Class::Polar,
            centre: None,
        },
        Case {
            name: "hard stops at 15deg",
            gradient: Gradient::linear(Degrees(15.0))
                .stop_at(red, LineOffset::fraction(0.33))
                .stop_at(blue, LineOffset::fraction(0.33))
                .stop_at(blue, LineOffset::fraction(0.6))
                .stop_at(clear, LineOffset::fraction(0.6)),
            spec: reference::Spec {
                shape: S::Linear(15.0),
                items: vec![
                    stop_at(red, 0.0, 0.33),
                    stop_at(blue, 0.0, 0.33),
                    stop_at(blue, 0.0, 0.6),
                    stop_at(clear, 0.0, 0.6),
                ],
                space: None,
                repeating: false,
            },
            class: Class::Discontinuous,
            centre: None,
        },
        Case {
            name: "repeating radial, circle farthest-corner at 30% 40%",
            gradient: Gradient::radial(
                RadialShape::circle(CircleSize::Extent(Extent::FarthestCorner)).with_center(
                    Position::new(
                        LengthPercentage::fraction(0.3),
                        LengthPercentage::fraction(0.4),
                    ),
                ),
            )
            .stop_at(red, LineOffset::px(0.0))
            .stop_at(blue, LineOffset::px(7.0))
            .stop_at(red, LineOffset::px(14.0))
            .with_repeating(true),
            spec: reference::Spec {
                shape: S::Radial {
                    circle: true,
                    size: reference::Size::FarthestCorner,
                    x: (0.0, 0.3),
                    y: (0.0, 0.4),
                },
                items: vec![
                    stop_at(red, 0.0, 0.0),
                    stop_at(blue, 7.0, 0.0),
                    stop_at(red, 14.0, 0.0),
                ],
                space: None,
                repeating: true,
            },
            class: Class::Smooth,
            centre: Some((0.3 * 96.0, 0.4 * 64.0)),
        },
        Case {
            name: "radial ellipse closest-side",
            gradient: Gradient::radial(RadialShape::ellipse(
                iced_texture_cache::iced_animate::gradient::EllipseSize::Extent(
                    Extent::ClosestSide,
                ),
            ))
            .stop(white)
            .stop(blue),
            spec: reference::Spec {
                shape: S::Radial {
                    circle: false,
                    size: reference::Size::ClosestSide,
                    x: (0.0, 0.5),
                    y: (0.0, 0.5),
                },
                items: vec![stop(white), stop(blue)],
                space: None,
                repeating: false,
            },
            class: Class::Smooth,
            centre: Some((48.0, 32.0)),
        },
        Case {
            name: "repeating linear, period 0.2 px (minified)",
            gradient: Gradient::linear(Side::Right)
                .stop_at(red, LineOffset::px(0.0))
                .stop_at(blue, LineOffset::px(0.2))
                .with_repeating(true),
            spec: reference::Spec {
                shape: S::Linear(90.0),
                items: vec![stop_at(red, 0.0, 0.0), stop_at(blue, 0.2, 0.0)],
                space: None,
                repeating: true,
            },
            class: Class::Minified,
            centre: None,
        },
        Case {
            name: "conic from 20deg at 40% 55%",
            gradient: Gradient::conic(
                Degrees(20.0),
                Position::new(
                    LengthPercentage::fraction(0.4),
                    LengthPercentage::fraction(0.55),
                ),
            )
            .stop(red)
            .stop(Color::from_rgb(1.0, 1.0, 0.0))
            .stop(blue),
            spec: reference::Spec {
                shape: S::Conic {
                    from: 20.0,
                    x: (0.0, 0.4),
                    y: (0.0, 0.55),
                },
                items: vec![stop(red), stop(Color::from_rgb(1.0, 1.0, 0.0)), stop(blue)],
                space: None,
                repeating: false,
            },
            class: Class::Discontinuous,
            centre: Some((0.4 * 96.0, 0.55 * 64.0)),
        },
        Case {
            name: "repeating conic checker",
            gradient: Gradient::conic(Degrees(0.0), Position::center())
                .stop_at(Color::BLACK, LineOffset::deg(0.0))
                .stop_at(Color::BLACK, LineOffset::deg(15.0))
                .stop_at(white, LineOffset::deg(15.0))
                .stop_at(white, LineOffset::deg(30.0))
                .with_repeating(true),
            spec: reference::Spec {
                shape: S::Conic {
                    from: 0.0,
                    x: (0.0, 0.5),
                    y: (0.0, 0.5),
                },
                items: vec![
                    stop_at(Color::BLACK, 0.0, 0.0),
                    stop_at(Color::BLACK, 15.0, 0.0),
                    stop_at(white, 15.0, 0.0),
                    stop_at(white, 30.0, 0.0),
                ],
                space: None,
                repeating: true,
            },
            class: Class::Discontinuous,
            centre: Some((48.0, 32.0)),
        },
        // Hard edges near black (where linear storage magnifies a
        // footprint's error most), translucent ones, and the conic seam
        // near black and translucent.
        Case {
            name: "near-black hard stops at 15deg",
            gradient: Gradient::linear(Degrees(15.0))
                .stop_at(near_red, LineOffset::fraction(0.33))
                .stop_at(near_blue, LineOffset::fraction(0.33))
                .stop_at(near_blue, LineOffset::fraction(0.6))
                .stop_at(near_grey, LineOffset::fraction(0.6)),
            spec: reference::Spec {
                shape: S::Linear(15.0),
                items: vec![
                    stop_at(near_red, 0.0, 0.33),
                    stop_at(near_blue, 0.0, 0.33),
                    stop_at(near_blue, 0.0, 0.6),
                    stop_at(near_grey, 0.0, 0.6),
                ],
                space: None,
                repeating: false,
            },
            class: Class::Discontinuous,
            centre: None,
        },
        Case {
            name: "near-black repeating conic checker from 10deg at 40% 55%",
            gradient: Gradient::conic(
                Degrees(10.0),
                Position::new(
                    LengthPercentage::fraction(0.4),
                    LengthPercentage::fraction(0.55),
                ),
            )
            .stop_at(Color::BLACK, LineOffset::deg(0.0))
            .stop_at(Color::BLACK, LineOffset::deg(20.0))
            .stop_at(near_grey, LineOffset::deg(20.0))
            .stop_at(near_grey, LineOffset::deg(40.0))
            .with_repeating(true),
            spec: reference::Spec {
                shape: S::Conic {
                    from: 10.0,
                    x: (0.0, 0.4),
                    y: (0.0, 0.55),
                },
                items: vec![
                    stop_at(Color::BLACK, 0.0, 0.0),
                    stop_at(Color::BLACK, 20.0, 0.0),
                    stop_at(near_grey, 20.0, 0.0),
                    stop_at(near_grey, 40.0, 0.0),
                ],
                space: None,
                repeating: true,
            },
            class: Class::Discontinuous,
            centre: Some((0.4 * 96.0, 0.55 * 64.0)),
        },
        Case {
            name: "near-black radial hard stops, circle at 35% 45%",
            gradient: Gradient::radial(
                RadialShape::circle(CircleSize::Extent(Extent::FarthestCorner)).with_center(
                    Position::new(
                        LengthPercentage::fraction(0.35),
                        LengthPercentage::fraction(0.45),
                    ),
                ),
            )
            .stop_at(near_red, LineOffset::px(0.0))
            .stop_at(near_red, LineOffset::px(9.3))
            .stop_at(near_blue, LineOffset::px(9.3))
            .stop_at(near_blue, LineOffset::px(23.7))
            .stop_at(near_grey, LineOffset::px(23.7)),
            spec: reference::Spec {
                shape: S::Radial {
                    circle: true,
                    size: reference::Size::FarthestCorner,
                    x: (0.0, 0.35),
                    y: (0.0, 0.45),
                },
                items: vec![
                    stop_at(near_red, 0.0, 0.0),
                    stop_at(near_red, 9.3, 0.0),
                    stop_at(near_blue, 9.3, 0.0),
                    stop_at(near_blue, 23.7, 0.0),
                    stop_at(near_grey, 23.7, 0.0),
                ],
                space: None,
                repeating: false,
            },
            class: Class::Discontinuous,
            centre: Some((0.35 * 96.0, 0.45 * 64.0)),
        },
        Case {
            name: "translucent hard stops at 75deg",
            gradient: Gradient::linear(Degrees(75.0))
                .stop_at(faint_red, LineOffset::fraction(0.4))
                .stop_at(half_blue, LineOffset::fraction(0.4))
                .stop_at(half_blue, LineOffset::fraction(0.7))
                .stop_at(clear, LineOffset::fraction(0.7)),
            spec: reference::Spec {
                shape: S::Linear(75.0),
                items: vec![
                    stop_at(faint_red, 0.0, 0.4),
                    stop_at(half_blue, 0.0, 0.4),
                    stop_at(half_blue, 0.0, 0.7),
                    stop_at(clear, 0.0, 0.7),
                ],
                space: None,
                repeating: false,
            },
            class: Class::Discontinuous,
            centre: None,
        },
        Case {
            name: "translucent near-black conic seam from 45deg at 30% 60%",
            gradient: Gradient::conic(
                Degrees(45.0),
                Position::new(
                    LengthPercentage::fraction(0.3),
                    LengthPercentage::fraction(0.6),
                ),
            )
            .stop(dark_green)
            .stop(pale_yellow),
            spec: reference::Spec {
                shape: S::Conic {
                    from: 45.0,
                    x: (0.0, 0.3),
                    y: (0.0, 0.6),
                },
                items: vec![stop(dark_green), stop(pale_yellow)],
                space: None,
                repeating: false,
            },
            class: Class::Discontinuous,
            centre: Some((0.3 * 96.0, 0.6 * 64.0)),
        },
    ]
}

/// Cases drawn elsewhere than at the window's corner, at their own
/// scales: the element's top-left at a fractional DEVICE position (its
/// edges and corners and the gradient box there), and a case at 3× whose 288 device pixels
/// cross the CPU raster's 256-pixel squares (`Device::shade_rect`: each
/// square measured from its own centre), with the box's corner off the
/// squares' grid.
fn placed_cases() -> Vec<(Case, (f32, f32), Vec<f32>)> {
    let mut all = cases();
    let mut take = |name: &str| {
        let at = all
            .iter()
            .position(|c| c.name == name)
            .expect("a case of that name");
        all.remove(at)
    };
    let near_black = take("near-black hard stops at 15deg");
    let checker = take("repeating conic checker");
    let translucent = take("translucent hard stops at 75deg");
    // Whole logical offsets (iced's layout snaps a fractional padding) at fractional scales: device corners at 1.25 and
    // 3.75, 4.5 and 1.5, 3.75 and 1.25.
    vec![
        (near_black, (1.0, 3.0), vec![1.25, 1.5]),
        (translucent, (3.0, 1.0), vec![1.25]),
        (checker, (5.0, 3.0), vec![3.0]),
    ]
}

/// Every case with its placement (the element's top-left, logical) and
/// scales: [`cases`] at the corner at 1× and 1.5×, then
/// [`placed_cases`].
fn all_cases() -> Vec<(Case, (f32, f32), Vec<f32>)> {
    cases()
        .into_iter()
        .map(|c| (c, (0.0, 0.0), vec![1.0, 1.5]))
        .chain(placed_cases())
        .collect()
}

/// The window an element placed at `offset` is drawn in: the element and
/// whole logical pixels around it.
fn window(offset: (f32, f32)) -> Size {
    Size::new(SIZE.width + offset.0.ceil(), SIZE.height + offset.1.ceil())
}

fn element(g: Gradient) -> El<'static> {
    gradient(g)
        .border_radius(RADIUS)
        .dither(false)
        .width(SIZE.width)
        .height(SIZE.height)
        .into()
}

/// [`element`] with its top-left at `offset` (logical) in its
/// [`window`].
fn placed(g: Gradient, offset: (f32, f32)) -> El<'static> {
    if offset == (0.0, 0.0) {
        return element(g);
    }
    iced::widget::container(element(g))
        .padding(iced::Padding {
            top: offset.1,
            left: offset.0,
            right: 0.0,
            bottom: 0.0,
        })
        .into()
}

fn shot(renderer: &mut Renderer, root: El<'_>, scale: f32, background: Color) -> Vec<u8> {
    shot_in(renderer, root, SIZE, scale, background)
}

fn shot_in(
    renderer: &mut Renderer,
    root: El<'_>,
    size: Size,
    scale: f32,
    background: Color,
) -> Vec<u8> {
    let mut ui: UserInterface<'_, (), iced::Theme, Renderer> =
        UserInterface::build(root, size, user_interface::Cache::default(), renderer);
    let now = Instant::now() + Duration::from_millis(16);
    let _ = ui.update(
        &[Event::Window(window::Event::RedrawRequested(now))],
        mouse::Cursor::Unavailable,
        renderer,
        &mut clipboard::Null,
        &mut Vec::new(),
    );
    // Twice: a screenshot sets the scale factor the next frame draws at,
    // as a window's present does.
    for pass in 0..2 {
        renderer.reset(Rectangle::with_size(size));
        ui.draw(
            renderer,
            &iced::Theme::Light,
            &renderer::Style {
                text_color: Color::BLACK,
            },
            mouse::Cursor::Unavailable,
        );
        let physical = Size::new(
            (size.width * scale).round() as u32,
            (size.height * scale).round() as u32,
        );
        let shot = crate::digest::note(renderer.screenshot(physical, scale, background));
        if pass == 1 {
            return shot;
        }
    }
    unreachable!()
}

/// Chromium renders these two CSS gradients alike. The 80% hint anchors
/// the omitted lime stop at 90% on a 100px line.
#[test]
fn an_implicit_stop_after_a_hint_matches_its_explicit_position() {
    let red = Color::from_rgb(1.0, 0.0, 0.0);
    let lime = Color::from_rgb(0.0, 1.0, 0.0);
    let blue = Color::from_rgb(0.0, 0.0, 1.0);
    let size = Size::new(100.0, 20.0);
    let mut renderer = headless_tiny_skia();
    let mut frames = Vec::new();
    for position in [None, Some(0.9)] {
        let g = Gradient::linear(Side::Right)
            .with_interpolation(Interpolation::Rectangular(RectangularSpace::Srgb))
            .stop_at(red, LineOffset::fraction(0.0))
            .hint(LineOffset::fraction(0.8));
        let g = match position {
            None => g.stop(lime),
            Some(at) => g.stop_at(lime, LineOffset::fraction(at)),
        }
        .stop_at(blue, LineOffset::fraction(1.0));
        let spec = reference::Spec {
            shape: reference::Shape::Linear(90.0),
            items: vec![
                reference::Item::Stop(ref_rgb(red), Some((0.0, 0.0))),
                reference::Item::Hint((0.0, 0.8)),
                reference::Item::Stop(ref_rgb(lime), position.map(|at| (0.0, f64::from(at)))),
                reference::Item::Stop(ref_rgb(blue), Some((0.0, 1.0))),
            ],
            space: Some((reference::Space::Srgb, reference::Hue::Shorter)),
            repeating: false,
        };
        let line = reference::resolve(&spec, 100.0, 20.0, true);
        let expected = [230, 25, 0, 255];
        assert_eq!(
            line.point(60.5, 10.5).map(|c| (c * 255.0).round() as u8),
            expected
        );
        let resolved = g.resolve(size).unwrap();
        assert_eq!(
            resolved
                .sample(
                    60.5,
                    iced_texture_cache::iced_animate::gradient::Encoding::Srgb
                )
                .map(|c| (c * 255.0).round() as u8),
            expected
        );
        let element = gradient(g)
            .width(size.width)
            .height(size.height)
            .dither(false);
        let frame = shot_in(&mut renderer, element.into(), size, 1.0, Color::BLACK);
        let pixel = &frame[60 * 4..61 * 4];
        assert!(
            pixel
                .iter()
                .zip(expected)
                .all(|(a, b)| a.abs_diff(b) <= luminate_testkit::tolerance::ROUNDING.levels),
            "{pixel:?}"
        );
        frames.push(frame);
    }
    assert_eq!(frames[0], frames[1]);
}

/// The reference integrator's tolerance per pixel (its summed `|K − G|`
/// estimate, absolute, premultiplied units), and the error BOUND the
/// stored reference is computed with: every reference pixel's store is
/// taken over `value ± BOUND`. The bound is demonstrated, not assumed:
/// `the_reference_converges_within_its_bound` recomputes every pixel at a
/// tenth of the tolerance and finds every difference at most a tenth of
/// the bound (a hundredth of the tolerance, 1e-14, is at `f64`'s own
/// rounding of the sums and did not finish in 20 minutes); `gradient_reference`'s own tests hold the integrated
/// coverage to its closed form within `1e-10` at every pixel.
///
/// The estimate alone is NOT a bound (measured): at a
/// tolerance of 1e-10 a repeating-radial pixel's blue moved 3.9e-9 when
/// recomputed at 1e-12 (the sRGB decode's piecewise join inside the pixel:
/// a kink no breakpoint marks, which G7 and K15 under-resolve alike);
/// 1e-12 agrees with 1e-14 and with a 4000² midpoint sum. Over every
/// evidence pixel, 1e-12 against 1e-13 differs by at most 5.5e-10 (an HSL
/// pixel: its hue's piecewise max/min, again unmarked kinks), hence the
/// bound: 1e-8, eighteen times that.
const TOL: f64 = 1e-12;
const BOUND: f64 = 1e-8;

/// How far the GPU's value may be from the reference's before it counts
/// as a different store: the shader evaluates in `f32` with the device's
/// approximate division, `sqrt` and `atan2`, about 1e-4 of a unit (0.03 of
/// a level) at worst. Without it a reference a hair under a rounding tie
/// is missed by a store a hair over: at an alpha of 0.487 levels the store
/// is 0 and transparent, at 0.5 it is 1 and its colour may reach 12 (the
/// sRGB cap of alpha 1), 7 levels off for a 5e-5 difference (translucent
/// hard stops at 75deg, measured). `GPU_VS_REFERENCE` holds the GPU to 2 levels against
/// the reference; this is the reference's own range widened by `f32`.
const GPU_F32: f64 = 1e-4;

/// The reference frame: each pixel's premultiplied value (in what the
/// target is given: encoded for tiny-skia, linear for wgpu), its
/// integrator's estimate, and its class.
fn reference_frame(
    case: &Case,
    scale: f64,
    encoded: bool,
    tol: f64,
) -> Vec<([f64; 4], f64, Class)> {
    reference_frame_at(case, (0.0, 0.0), scale, encoded, tol)
}

/// [`reference_frame`] of the case placed at `offset` (logical) in its
/// [`window`]: every pixel of the window.
fn reference_frame_at(
    case: &Case,
    offset: (f32, f32),
    scale: f64,
    encoded: bool,
    tol: f64,
) -> Vec<([f64; 4], f64, Class)> {
    let (w, h) = (f64::from(SIZE.width), f64::from(SIZE.height));
    let line = reference::resolve(&case.spec, w, h, encoded);
    let r = f64::from(RADIUS) * scale;
    // The element's corner on the device, as iced places it: its logical
    // position times the scale.
    let (ox, oy) = (f64::from(offset.0) * scale, f64::from(offset.1) * scale);
    let place = reference::Placement {
        rect: [ox, oy, ox + w * scale, oy + h * scale],
        radii: [[r, r]; 4],
        origin: [ox, oy],
        scale,
        opacity: 1.0,
    };
    let size = window(offset);
    let (pw, ph) = (
        (f64::from(size.width) * scale).round() as usize,
        (f64::from(size.height) * scale).round() as usize,
    );
    let classify = |x: usize, y: usize| {
        let (cx, cy) = (x as f64 + 0.5 - ox, y as f64 + 0.5 - oy);
        let in_corner = [
            (r, r),
            (w * scale - r, r),
            (r, h * scale - r),
            (w * scale - r, h * scale - r),
        ]
        .iter()
        .any(|&(kx, ky)| {
            let d = (cx - kx).hypot(cy - ky);
            (d - r).abs() < 1.5 && (cx < r || cx > w * scale - r) && (cy < r || cy > h * scale - r)
        });
        let near_centre = case
            .centre
            .is_some_and(|(px, py)| (cx - px * scale).hypot(cy - py * scale) < 2.0);
        if near_centre {
            Class::Centre
        } else if in_corner && case.class == Class::Minified {
            Class::CornerMinified
        } else if in_corner && case.class == Class::Discontinuous {
            Class::CornerDiscontinuity
        } else if in_corner {
            Class::Corners
        } else {
            case.class
        }
    };
    // Rows in parallel: the integration is the slow part.
    let rows: Vec<Vec<([f64; 4], f64, Class)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..ph)
            .collect::<Vec<_>>()
            .chunks(ph.div_ceil(16))
            .map(|chunk| {
                let chunk = chunk.to_vec();
                let (line, place, classify) = (&line, &place, &classify);
                scope.spawn(move || {
                    chunk
                        .into_iter()
                        .map(|y| {
                            (0..pw)
                                .map(|x| {
                                    let e = reference::exact::pixel_exact(
                                        line, place, x as i64, y as i64, tol,
                                    );
                                    (e.value, e.estimate, classify(x, y))
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a reference row"))
            .collect()
    });
    rows.into_iter().flatten().collect()
}

/// One class's measurements on one backend.
#[derive(Debug, Default, Clone)]
struct Tally {
    /// IMPLEMENTATION error: stored levels (colour and alpha, read over a
    /// transparent target) against the reference as stored, in levels.
    most: u8,
    bytes: u64,
    exact: u64,
    /// Reference stores that are not one level (the reference within
    /// `BOUND` of a rounding tie): either counts as exact.
    ambiguous: u64,
    worst: String,
    /// STORAGE error (the format's, not the implementation's): the
    /// reference as stored, composited over black and white, against the
    /// continuous reference composited, in displayed steps (real numbers).
    storage: f64,
    storage_at: String,
    /// The displayed bytes against the reference as stored composited and
    /// rounded, and against the continuous reference composited and
    /// rounded, in steps.
    display_vs_stored: u8,
    display_vs_ideal: u8,
}

type Tallies = std::collections::BTreeMap<Class, Tally>;

/// Each backend's stored pixels against the reference AS STORED:
/// the `f64` reference quantised by `gradient_reference::storage` (typed
/// from the declared storage contract, not from the library), for the
/// backend's target: `Srgb` on wgpu (linear values into `Rgba8UnormSrgb`:
/// colour stored encoded, alpha linear, the premultiplied cap in linear
/// light), `Encoded` on tiny-skia. Dithering off.
///
/// The drawn store is read over a TRANSPARENT target (source-over onto 0 is
/// the identity). The same draw over black and over white is then
/// checked to be exactly that store composited in the backend's blending
/// space (`storage::over`, either neighbour of the exact value: the
/// composite's own store), so the displayed bytes follow from the stored
/// levels alone, and the implementation's error is the stored levels'.
/// Reported apart: what storing costs against the continuous ideal.
fn measure(
    renderers: &mut [(&str, &mut dyn FnMut(&mut dyn FnMut(&mut Renderer)))],
    encoded: bool,
) -> Vec<(String, Tallies)> {
    let target = if encoded {
        reference::storage::Target::Encoded
    } else {
        reference::storage::Target::Srgb
    };
    let mut out: Vec<(String, Tallies)> = renderers
        .iter()
        .map(|(name, _)| ((*name).to_owned(), Tallies::new()))
        .collect();
    let mut composite_failures = Vec::new();
    let mut unconverged = Vec::new();
    for (case, offset, scales) in all_cases() {
        let label = if offset == (0.0, 0.0) {
            case.name.to_owned()
        } else {
            format!("{} at {offset:?}", case.name)
        };
        for scale in scales {
            let frame = reference_frame_at(&case, offset, f64::from(scale), encoded, TOL);
            for (i, p) in frame.iter().enumerate() {
                if p.1 > TOL {
                    unconverged.push(format!("{label} @{scale} pixel {i}: estimate {:e}", p.1));
                }
            }
            for ((name, with), (_, tallies)) in renderers.iter_mut().zip(out.iter_mut()) {
                let mut drawn: Vec<Vec<u8>> = Vec::new();
                with(&mut |renderer: &mut Renderer| {
                    for background in [Color::TRANSPARENT, Color::BLACK, Color::WHITE] {
                        drawn.push(shot_in(
                            renderer,
                            placed(case.gradient.clone(), offset),
                            window(offset),
                            scale,
                            background,
                        ));
                    }
                });
                let (stored, black, white) = (&drawn[0], &drawn[1], &drawn[2]);
                for (i, (value, _, class)) in frame.iter().enumerate() {
                    let tally = tallies.entry(*class).or_default();
                    let levels: [u8; 4] = stored[i * 4..i * 4 + 4].try_into().unwrap();
                    let error = if encoded { BOUND } else { GPU_F32 };
                    let range = reference::storage::store_range(target, *value, [0.0; 4], error);
                    let centre = reference::storage::store(target, *value, [0.0; 4]);
                    for c in 0..4 {
                        let (lo, hi) = range[c];
                        let d = if levels[c] < lo {
                            lo - levels[c]
                        } else {
                            levels[c].saturating_sub(hi)
                        };
                        if d > tally.most {
                            tally.worst = format!(
                                "{label} @{scale} pixel {i} channel {c}: stored {levels:?}, \
                                 reference stores {lo}..={hi} (reference {value:?})"
                            );
                        }
                        tally.most = tally.most.max(d);
                        tally.bytes += 1;
                        tally.exact += u64::from(d == 0);
                        tally.ambiguous += u64::from(lo != hi);
                    }
                    for (under, shown) in [(0_u8, black), (255, white)] {
                        let exact = reference::storage::over(target, levels, under);
                        let from_reference = reference::storage::over(target, centre, under);
                        let ideal = reference::storage::over_ideal(target, *value, under);
                        for c in 0..3 {
                            let got = shown[i * 4 + c];
                            if !blending::holds(got, exact[c]) {
                                composite_failures.push(format!(
                                    "{name} {label} @{scale} over {under} pixel {i} channel {c}: \
                                     stored {levels:?} composites to {:.3}, drew {got}",
                                    exact[c]
                                ));
                            }
                            let storage = (from_reference[c] - ideal[c]).abs();
                            if storage > tally.storage {
                                tally.storage = storage;
                                tally.storage_at = format!(
                                    "{label} @{scale} over {under} pixel {i} channel {c}: stored \
                                     {centre:?} shows {:.3}, the ideal {:.3}",
                                    from_reference[c], ideal[c]
                                );
                            }
                            tally.display_vs_stored = tally
                                .display_vs_stored
                                .max(got.abs_diff(from_reference[c].round() as u8));
                            tally.display_vs_ideal = tally
                                .display_vs_ideal
                                .max(got.abs_diff(ideal[c].round() as u8));
                        }
                    }
                }
            }
        }
    }
    assert!(
        unconverged.is_empty(),
        "reference pixels whose estimate exceeds {TOL}:\n{}",
        unconverged.join("\n")
    );
    assert!(
        composite_failures.is_empty(),
        "{} displayed bytes are not their store composited:\n{}",
        composite_failures.len(),
        composite_failures[..composite_failures.len().min(20)].join("\n")
    );
    out
}

fn assert_targets(tallies: &Tallies, backend: &str) {
    for (class, tally) in tallies {
        let (most, share) = class.target();
        let exact = tally.exact as f64 / tally.bytes as f64;
        assert!(
            tally.most <= most && exact >= share,
            "{backend} {class:?}: max {} (target {most}), exact {exact:.4} (target {share}); \
             worst: {}",
            tally.most,
            tally.worst
        );
    }
}

/// A cross-fade (§7.1) against the reference AS STORED: the reference's
/// cross-fade (`gradient_reference::mix`, the declared rendering: the
/// normalised weighted sum of the terms' premultiplied values before the
/// one store) of the cases named, stored, against the drawn store; and the
/// displayed bytes the store composited. Returns the worst stored-level
/// distance and the share exact. (`gradients.rs`'s
/// cross-fade parity held to `gradient_reference`.)
fn check_cross_fade(
    with: &mut dyn FnMut(&mut dyn FnMut(&mut Renderer)),
    encoded: bool,
    name: &str,
    terms: &[(f32, &str)],
) -> (u8, f64) {
    use iced_texture_cache::iced_animate::gradient::GradientMix;
    let target = if encoded {
        reference::storage::Target::Encoded
    } else {
        reference::storage::Target::Srgb
    };
    let all = cases();
    let picked: Vec<(f32, &Case)> = terms
        .iter()
        .map(|(w, n)| (*w, all.iter().find(|c| c.name == *n).expect("a case")))
        .collect();
    let mix = GradientMix::new(picked.iter().map(|(w, c)| (*w, c.gradient.clone())));
    let (mut most, mut bytes, mut exact) = (0_u8, 0_u64, 0_u64);
    let mut failures = Vec::new();
    for scale in [1.0_f32, 1.5] {
        let frames: Vec<_> = picked
            .iter()
            .map(|(w, c)| {
                (
                    f64::from(*w),
                    reference_frame(c, f64::from(scale), encoded, TOL),
                )
            })
            .collect();
        let mut drawn: Vec<Vec<u8>> = Vec::new();
        with(&mut |renderer: &mut Renderer| {
            for background in [Color::TRANSPARENT, Color::BLACK, Color::WHITE] {
                let root: El<'static> = gradient(mix.clone())
                    .border_radius(RADIUS)
                    .dither(false)
                    .width(SIZE.width)
                    .height(SIZE.height)
                    .into();
                drawn.push(shot(renderer, root, scale, background));
            }
        });
        for i in 0..frames[0].1.len() {
            let terms: Vec<(f64, [f64; 4])> = frames.iter().map(|(w, f)| (*w, f[i].0)).collect();
            let value = reference::mix::cross_fade(&terms);
            let levels: [u8; 4] = drawn[0][i * 4..i * 4 + 4].try_into().unwrap();
            let range = reference::storage::store_range(target, value, [0.0; 4], BOUND);
            for c in 0..4 {
                let (lo, hi) = range[c];
                let d = if levels[c] < lo {
                    lo - levels[c]
                } else {
                    levels[c].saturating_sub(hi)
                };
                if d > most {
                    failures.push(format!(
                        "{name} @{scale} pixel {i} channel {c}: stored {levels:?}, reference \
                         stores {lo}..={hi} ({value:?})"
                    ));
                }
                most = most.max(d);
                bytes += 1;
                exact += u64::from(d == 0);
            }
            for (under, shown) in [(0_u8, &drawn[1]), (255, &drawn[2])] {
                let composite = reference::storage::over(target, levels, under);
                for c in 0..3 {
                    assert!(
                        blending::holds(shown[i * 4 + c], composite[c]),
                        "{name} @{scale} over {under} pixel {i}: stored {levels:?} composites to \
                         {:.3}, drew {}",
                        composite[c],
                        shown[i * 4 + c]
                    );
                }
            }
        }
    }
    let share = exact as f64 / bytes as f64;
    (most, share)
}

/// The cross-fades held to the reference: a smooth linear and the conic
/// (whose seam is a hard edge), 1:3, and the conic with the repeating
/// radial, equal weights; the worst class among their terms' sets the
/// target (Discontinuous and the corners: 2 levels).
fn check_cross_fades(
    with: &mut dyn FnMut(&mut dyn FnMut(&mut Renderer)),
    encoded: bool,
    backend: &str,
) {
    for (name, terms) in [
        (
            "linear + conic",
            vec![
                (0.25, "linear 30deg srgb"),
                (0.75, "conic from 20deg at 40% 55%"),
            ],
        ),
        (
            "conic + repeating radial",
            vec![
                (0.5, "conic from 20deg at 40% 55%"),
                (0.5, "repeating radial, circle farthest-corner at 30% 40%"),
            ],
        ),
    ] {
        let (most, _) = check_cross_fade(with, encoded, &format!("{backend} {name}"), &terms);
        assert!(
            most <= STORED_REFERENCE.levels,
            "{backend} {name}: {most} levels from the stored reference ({})",
            STORED_REFERENCE.reason
        );
    }
}

/// SNAPSHOTS against the
/// reference as stored (`gradient_reference::snapshot`, typed from the
/// declared contract): a frozen cross-fade of two cases, alone and mixed
/// with a live third, drawn with its first draw at each scale (one texel
/// per device pixel, so a wholly covered pixel samples one texel at its
/// centre): its texel is the frozen terms' reference cross-fade within
/// half a binary16 step, and the stored pixel that, cross-faded with the
/// live term, stored. Wholly covered pixels (off the corners' boxes): a
/// pixel the shape covers in part samples the texels at its sub-pixels'
/// centres, which this reference does not model. Returns the worst
/// stored-level distance.
fn check_snapshots(with: &mut dyn FnMut(&mut dyn FnMut(&mut Renderer)), encoded: bool) -> u8 {
    use iced_texture_cache::iced_animate::gradient::{GradientMix, MixTerm};
    let target = if encoded {
        reference::storage::Target::Encoded
    } else {
        reference::storage::Target::Srgb
    };
    let all = cases();
    let case = |n: &str| all.iter().find(|c| c.name == n).expect("a case");
    let frozen_terms = [
        (0.25_f32, case("linear 30deg srgb")),
        (0.75, case("conic from 20deg at 40% 55%")),
    ];
    let live = (
        0.6_f32,
        case("repeating radial, circle farthest-corner at 30% 40%"),
    );
    let mut most = 0_u8;
    for mixed in [false, true] {
        for scale in [1.0_f32, 1.5] {
            let frozen =
                GradientMix::frozen(frozen_terms.iter().map(|(w, c)| (*w, c.gradient.clone())));
            let mix = if mixed {
                let snapshot = frozen.terms()[0].1.clone();
                GradientMix::with_terms([
                    (1.0 - live.0, snapshot),
                    (live.0, MixTerm::Gradient(live.1.gradient.clone())),
                ])
            } else {
                frozen
            };
            let s = f64::from(scale);
            let frames: Vec<_> = frozen_terms
                .iter()
                .map(|(w, c)| (f64::from(*w), reference_frame(c, s, encoded, TOL)))
                .collect();
            let live_frame = mixed.then(|| reference_frame(live.1, s, encoded, TOL));
            let mut drawn = Vec::new();
            with(&mut |renderer: &mut Renderer| {
                let root: El<'static> = gradient(mix.clone())
                    .border_radius(RADIUS)
                    .dither(false)
                    .width(SIZE.width)
                    .height(SIZE.height)
                    .into();
                drawn = shot(renderer, root, scale, Color::TRANSPARENT);
            });
            let (pw, ph) = (
                (f64::from(SIZE.width) * s).round() as usize,
                (f64::from(SIZE.height) * s).round() as usize,
            );
            let r = f64::from(RADIUS) * s;
            let mut failures = Vec::new();
            for y in 0..ph {
                for x in 0..pw {
                    let (fx, fy) = (x as f64, y as f64);
                    let side_x = fx < r || fx + 1.0 > pw as f64 - r;
                    let side_y = fy < r || fy + 1.0 > ph as f64 - r;
                    if side_x && side_y {
                        continue;
                    }
                    let i = y * pw + x;
                    let terms: Vec<(f64, [f64; 4])> =
                        frames.iter().map(|(w, f)| (*w, f[i].0)).collect();
                    let texel = reference::mix::cross_fade(&terms);
                    let texel_error = reference::snapshot::texel_error(texel, BOUND);
                    let (value, error) = match &live_frame {
                        Some(f) => {
                            let w = f64::from(live.0);
                            (
                                reference::mix::cross_fade(&[(1.0 - w, texel), (w, f[i].0)]),
                                (1.0 - w) * texel_error + BOUND,
                            )
                        }
                        None => (texel, texel_error),
                    };
                    let levels: [u8; 4] = drawn[i * 4..i * 4 + 4].try_into().unwrap();
                    let range = reference::storage::store_range(target, value, [0.0; 4], error);
                    for c in 0..4 {
                        let (lo, hi) = range[c];
                        let d = if levels[c] < lo {
                            lo - levels[c]
                        } else {
                            levels[c].saturating_sub(hi)
                        };
                        if d > 0 && failures.len() < 4 {
                            failures.push(format!(
                                "({x}, {y}) channel {c}: stored {levels:?}, reference stores \
                                 {lo}..={hi} ({value:?})"
                            ));
                        }
                        most = most.max(d);
                    }
                }
            }
        }
    }
    most
}

/// A repeating linear
/// gradient (hard stops every 7 px) whose gradient box starts 1e9 and 1e12
/// logical pixels left of the shape, so its line is that far along where
/// the shape shows it, against the reference AS STORED. The reference takes
/// the very `f32` box the library is given (its corner and width rounded
/// to `f32`) and evaluates in `f64`, where a pixel's place in the box is
/// exact. Wholly covered pixels and the straight edges alike (every pixel
/// of the window). Returns the worst stored-level distance. Past 1e12 an
/// `f64` reference no longer places a 7 px period to a pixel's footprint
/// (1e30: open, the handback).
fn check_far_boxes(with: &mut dyn FnMut(&mut dyn FnMut(&mut Renderer)), encoded: bool) -> u8 {
    use reference::{Item as I, Shape as S};
    let target = if encoded {
        reference::storage::Target::Encoded
    } else {
        reference::storage::Target::Srgb
    };
    let (red, blue, green) = (
        Color::from_rgb(1.0, 0.0, 0.0),
        Color::from_rgb(0.0, 0.0, 1.0),
        Color::from_rgb(0.0, 0.6, 0.1),
    );
    let g = Gradient::linear(Side::Right)
        .stop_at(red, LineOffset::px(0.0))
        .stop_at(blue, LineOffset::px(7.0))
        .stop_at(green, LineOffset::px(7.0))
        .stop_at(red, LineOffset::px(14.0))
        .with_repeating(true);
    let at = |c: Color, px: f64| I::Stop(ref_rgb(c), Some((px, 0.0)));
    let spec = reference::Spec {
        shape: S::Linear(90.0),
        items: vec![at(red, 0.0), at(blue, 7.0), at(green, 7.0), at(red, 14.0)],
        space: None,
        repeating: true,
    };
    let mut most = 0_u8;
    for far in [1e9_f32, 1e12] {
        for scale in [1.0_f32, 1.5] {
            // Twice as wide as `far`: `far + 96` rounds to `far` in `f32`
            // past 2^30, and the box would end where the shape starts.
            let boxed = Rectangle {
                x: -far,
                y: 0.0,
                width: 2.0 * far,
                height: SIZE.height,
            };
            let mut drawn = Vec::new();
            with(&mut |renderer: &mut Renderer| {
                let root: El<'static> = gradient(g.clone())
                    .gradient_box(boxed)
                    .dither(false)
                    .width(SIZE.width)
                    .height(SIZE.height)
                    .into();
                drawn = shot(renderer, root, scale, Color::TRANSPARENT);
            });
            let s = f64::from(scale);
            let (bw, bh) = (f64::from(boxed.width), f64::from(boxed.height));
            let line = reference::resolve(&spec, bw, bh, encoded);
            let (w, h) = (f64::from(SIZE.width) * s, f64::from(SIZE.height) * s);
            // The box's corner moved by whole periods (14 px; `f32`'s
            // corner is a whole number, the product exact in `f64`): the
            // same repeating line (CSS repeats it exactly), measured near
            // the pixels, where the adaptive integration converges (at
            // 1e9 px of `t` in linear light it did not finish in 20 min).
            let corner = f64::from(boxed.x);
            let corner = corner + 14.0 * (-corner / 14.0).round();
            let place = reference::Placement {
                rect: [0.0, 0.0, w, h],
                radii: [[0.0; 2]; 4],
                origin: [corner * s, 0.0],
                scale: s,
                opacity: 1.0,
            };
            let (pw, ph) = (w.round() as usize, h.round() as usize);
            let mut first = None;
            for y in 0..ph {
                for x in 0..pw {
                    // Every pixel is wholly covered and `t` is x: the
                    // reference's 1D integral along the line over the
                    // pixel's span (`minified_pixel`, split at every stop),
                    // not the 2D cubature (which, in linear light at 1.5×,
                    // did not finish in 20 minutes).
                    let value = reference::minified_pixel(&line, &place, x as i64, y as i64, TOL);
                    let i = y * pw + x;
                    let levels: [u8; 4] = drawn[i * 4..i * 4 + 4].try_into().unwrap();
                    let range = reference::storage::store_range(target, value, [0.0; 4], BOUND);
                    for c in 0..4 {
                        let (lo, hi) = range[c];
                        let d = if levels[c] < lo {
                            lo - levels[c]
                        } else {
                            levels[c].saturating_sub(hi)
                        };
                        if d > 0 && first.is_none() {
                            first = Some(format!(
                                "({x}, {y}) channel {c}: stored {levels:?}, reference stores \
                                 {lo}..={hi} ({value:?})"
                            ));
                        }
                        most = most.max(d);
                    }
                }
            }
        }
    }
    most
}

#[test]
fn far_gradient_boxes_meet_the_stored_reference() {
    let mut renderer = headless_tiny_skia();
    let mut with = |draw: &mut dyn FnMut(&mut Renderer)| draw(&mut renderer);
    let most = check_far_boxes(&mut with, true);
    // A hard stop's pixels: the Discontinuous class's target.
    assert!(
        most <= STORED_REFERENCE.levels,
        "cpu far boxes: {most} levels from the stored reference ({})",
        STORED_REFERENCE.reason
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn far_gradient_boxes_meet_the_stored_reference_on_the_gpu() {
    let mut renderer = luminate_testkit::gpu::wgpu_for(GPU_MIB, 128);
    let mut with = |draw: &mut dyn FnMut(&mut Renderer)| draw(&mut renderer);
    let most = check_far_boxes(&mut with, !iced_texture_cache::CACHE_FORMAT.is_srgb());
    assert!(
        most <= STORED_REFERENCE.levels,
        "gpu far boxes: {most} levels from the stored reference ({})",
        STORED_REFERENCE.reason
    );
}

fn four_pixel_rings(centre: Position) -> Gradient {
    Gradient::radial(
        RadialShape::circle(CircleSize::Extent(Extent::FarthestCorner)).with_center(centre),
    )
    .stop_at(Color::BLACK, LineOffset::px(0.0))
    .stop_at(Color::BLACK, LineOffset::px(2.0))
    .stop_at(Color::WHITE, LineOffset::px(2.0))
    .stop_at(Color::WHITE, LineOffset::px(4.0))
    .with_repeating(true)
}

/// At this distance the curvature over the shown tile displaces the ring
/// by less than 2e-6 px. The tangent's normal is (3/5, 4/5), and its
/// intercept is a whole number of periods. Integrate each stripe over
/// the pixel by the area below its two boundary lines.
fn check_diagonal_rings(renderer: &mut Renderer, target: reference::storage::Target) {
    let unit = (1_u32 << 28) as f32;
    let size = Size::new(64.0, 4.0);
    for scale in [1.0_f32, 1.5] {
        let root = gradient(four_pixel_rings(Position::new(-3.0 * unit, -4.0 * unit)))
            .dither(false)
            .width(size.width)
            .height(size.height)
            .into();
        let bytes = shot_in(renderer, root, size, scale, Color::TRANSPARENT);
        let a = 0.6 / f64::from(scale);
        let b = 0.8 / f64::from(scale);
        let square = |v: f64| v.max(0.0).powi(2);
        let below = |s: f64| {
            ((square(s) - square(s - a) - square(s - b) + square(s - a - b)) / (2.0 * a * b))
                .clamp(0.0, 1.0)
        };
        let width = (size.width * scale) as usize;
        for (i, pixel) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let phase = (a * (i % width) as f64 + b * (i / width) as f64).rem_euclid(4.0);
            let white = below(4.0 - phase) - below(2.0 - phase);
            let want = reference::storage::store(target, [white, white, white, 1.0], [0.0; 4]);
            assert!(
                pixel
                    .iter()
                    .zip(want)
                    .all(|(v, w)| v.abs_diff(w) <= ROUNDING.levels),
                "@{scale} pixel {i}: {pixel:?}, reference {want:?} ({})",
                ROUNDING.reason
            );
        }
    }
}

/// At these radii the rise of a ring over the four shown rows is below
/// 1e-7 px. Its area in each pixel rounds to pure black or white.
fn check_distant_rings_and_calc(renderer: &mut Renderer, radial: bool) {
    use iced_texture_cache::iced_animate::values::Offset;
    let size = Size::new(64.0, 4.0);
    for far in [1e9_f32, 1e12] {
        let calc = |px| LineOffset::from(LengthPercentage::affine(Offset::new(px, 0.5)));
        let g = if radial {
            four_pixel_rings(Position::new(-far, 0.5))
        } else {
            Gradient::linear(Side::Right)
                .stop_at(Color::BLACK, calc(10.0))
                .stop_at(Color::WHITE, calc(10.0))
        };
        let mut layer = gradient(g)
            .dither(false)
            .width(size.width)
            .height(size.height);
        if !radial {
            layer = layer.gradient_box(Rectangle {
                x: -far * 0.5,
                y: 0.0,
                width: far,
                height: size.height,
            });
        }
        let bytes = shot_in(renderer, layer.into(), size, 1.0, Color::TRANSPARENT);
        for (i, rgba) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let x = i % 64;
            let white = if radial { x % 4 >= 2 } else { x >= 10 };
            let c = if white { 255 } else { 0 };
            assert_eq!(*rgba, [c, c, c, 255], "far={far} radial={radial} x={x}");
        }
    }
}

#[test]
fn distant_rings_keep_their_phase() {
    let mut renderer = headless_tiny_skia();
    check_distant_rings_and_calc(&mut renderer, true);
    check_diagonal_rings(&mut renderer, reference::storage::Target::Encoded);
}

#[test]
fn distant_calc_keeps_its_pixel_offset() {
    check_distant_rings_and_calc(&mut headless_tiny_skia(), false);
}

#[test]
#[ignore = "needs a GPU adapter"]
fn distant_rings_and_calc_on_the_gpu() {
    let mut renderer = luminate_testkit::gpu::wgpu_for(GPU_MIB, 128);
    for radial in [true, false] {
        check_distant_rings_and_calc(&mut renderer, radial);
    }
    let target = if iced_texture_cache::CACHE_FORMAT.is_srgb() {
        reference::storage::Target::Srgb
    } else {
        reference::storage::Target::Encoded
    };
    check_diagonal_rings(&mut renderer, target);
}

/// The far-input contract past the exact range (docs/design/gradient.md
/// "Far inputs"): a gradient whose line
/// coordinates at the shown pixels are past 2^40 device pixels (here the
/// box starts 1e20, 1e30 and 1e38 logical pixels away, at scales 1 and
/// 1.5) is measured from an `f64` point whose position on the line is
/// rounded, so a repeating gradient's phase there is unspecified. What
/// holds, on each backend: drawing does not panic; every pixel the shape
/// covers is opaque and each channel within the stop colours' stored
/// range (a colour of the gradient, never garbage); and the same draw
/// gives the same bytes again.
fn check_past_the_exact_range(with: &mut dyn FnMut(&mut dyn FnMut(&mut Renderer)), backend: &str) {
    let stops = [
        Color::from_rgb(1.0, 0.0, 0.0),
        Color::from_rgb(0.0, 0.0, 1.0),
        Color::from_rgb(0.0, 0.6, 0.1),
    ];
    let g = Gradient::linear(Side::Right)
        .stop_at(stops[0], LineOffset::px(0.0))
        .stop_at(stops[1], LineOffset::px(7.0))
        .stop_at(stops[2], LineOffset::px(7.0))
        .stop_at(stops[0], LineOffset::px(14.0))
        .with_repeating(true);
    let level = |v: f32| (v * 255.0).round() as u8;
    let range = |c: usize| {
        let values = stops.map(|s| level([s.r, s.g, s.b][c]));
        (*values.iter().min().unwrap(), *values.iter().max().unwrap())
    };
    for far in [1e20_f32, 1e30, 1e38] {
        for scale in [1.0_f32, 1.5] {
            let boxed = Rectangle {
                x: -far,
                y: 0.0,
                width: 2.0 * far,
                height: SIZE.height,
            };
            let mut drawn = [Vec::new(), Vec::new()];
            for again in &mut drawn {
                with(&mut |renderer: &mut Renderer| {
                    let root: El<'static> = gradient(g.clone())
                        .gradient_box(boxed)
                        .dither(false)
                        .width(SIZE.width)
                        .height(SIZE.height)
                        .into();
                    *again = shot(renderer, root, scale, Color::TRANSPARENT);
                });
            }
            assert_eq!(
                drawn[0], drawn[1],
                "{backend} {far:e} @{scale}: the same draw twice"
            );
            let pixels = drawn[0].chunks(4).count();
            assert!(pixels > 0, "{backend} {far:e} @{scale}: drawn");
            for (i, p) in drawn[0].chunks(4).enumerate() {
                assert_eq!(
                    p[3], 255,
                    "{backend} {far:e} @{scale}: pixel {i} {p:?} opaque"
                );
                for c in 0..3 {
                    let (lo, hi) = range(c);
                    assert!(
                        (lo..=hi).contains(&p[c]),
                        "{backend} {far:e} @{scale}: pixel {i} {p:?} channel {c} outside \
                         {lo}..={hi}"
                    );
                }
            }
        }
    }
}

#[test]
fn far_past_the_exact_range_keeps_the_contract() {
    let mut renderer = headless_tiny_skia();
    let mut with = |draw: &mut dyn FnMut(&mut Renderer)| draw(&mut renderer);
    check_past_the_exact_range(&mut with, "cpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn far_past_the_exact_range_keeps_the_contract_on_the_gpu() {
    let mut renderer = luminate_testkit::gpu::wgpu_for(GPU_MIB, 128);
    let mut with = |draw: &mut dyn FnMut(&mut Renderer)| draw(&mut renderer);
    check_past_the_exact_range(&mut with, "gpu");
}

#[test]
fn snapshots_meet_the_stored_reference() {
    let mut renderer = headless_tiny_skia();
    let mut with = |draw: &mut dyn FnMut(&mut Renderer)| draw(&mut renderer);
    let most = check_snapshots(&mut with, true);
    assert!(
        most <= STORED_REFERENCE.levels,
        "cpu snapshots: {most} levels from the stored reference ({})",
        STORED_REFERENCE.reason
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn snapshots_meet_the_stored_reference_on_the_gpu() {
    let mut renderer = luminate_testkit::gpu::wgpu_for(GPU_MIB, 128);
    let mut with = |draw: &mut dyn FnMut(&mut Renderer)| draw(&mut renderer);
    let most = check_snapshots(&mut with, !iced_texture_cache::CACHE_FORMAT.is_srgb());
    assert!(
        most <= STORED_REFERENCE.levels,
        "gpu snapshots: {most} levels from the stored reference ({})",
        STORED_REFERENCE.reason
    );
}

#[test]
fn cross_fades_meet_the_stored_reference() {
    let mut renderer = headless_tiny_skia();
    let mut with = |draw: &mut dyn FnMut(&mut Renderer)| draw(&mut renderer);
    check_cross_fades(&mut with, true, "cpu");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn cross_fades_meet_the_stored_reference_on_the_gpu() {
    let mut renderer = luminate_testkit::gpu::wgpu_for(GPU_MIB, 128);
    let mut with = |draw: &mut dyn FnMut(&mut Renderer)| draw(&mut renderer);
    check_cross_fades(
        &mut with,
        !iced_texture_cache::CACHE_FORMAT.is_srgb(),
        "gpu",
    );
}

/// The reference is built optimised in every profile (the workspace's
/// `profile.dev.package.gradient_reference`).
#[test]
fn the_software_backend_meets_the_targets() {
    let mut renderer = headless_tiny_skia();
    let mut with = |draw: &mut dyn FnMut(&mut Renderer)| draw(&mut renderer);
    let out = measure(&mut [("cpu", &mut with)], true);
    assert_targets(&out[0].1, "cpu");
}

/// The reference's demonstrated bound: every reference pixel of every case at both
/// scales, in both storages' values, recomputed at a tenth of the
/// tolerance, moves by at most a tenth of the `BOUND` the stored
/// reference is taken over. (An integrator's estimate alone proves
/// nothing; this shows what tightening it changes, pixel by pixel.)
fn assert_the_reference_converges(sweep: Sweep) {
    let mut worst = (0.0_f64, String::new());
    // The pull-request tier: every sixteenth case (shapes, spaces and
    // placements still all represented); the nightly tier, every case.
    let stride = if sweep.is_full() { 1 } else { 16 };
    for (case, offset, scales) in all_cases().into_iter().step_by(stride) {
        for scale in scales.into_iter().map(f64::from) {
            for encoded in [false, true] {
                let a = reference_frame_at(&case, offset, scale, encoded, TOL);
                let b = reference_frame_at(&case, offset, scale, encoded, TOL / 10.0);
                for (i, (p, q)) in a.iter().zip(&b).enumerate() {
                    for c in 0..4 {
                        let d = (p.0[c] - q.0[c]).abs();
                        if d > worst.0 {
                            worst = (
                                d,
                                format!(
                                    "{} at {offset:?} @{scale} encoded {encoded} pixel {i} \
                                     channel {c}",
                                    case.name
                                ),
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(worst.0 <= BOUND / 10.0, "{:e} at {}", worst.0, worst.1);
}

#[test]
fn the_reference_converges_within_its_bound() {
    assert_the_reference_converges(Sweep::Pr);
}

mod nightly {
    #[test]
    #[ignore = "nightly: every case (about six minutes in a debug build)"]
    fn the_reference_converges_within_its_bound() {
        super::assert_the_reference_converges(luminate_testkit::Sweep::Nightly);
    }

    /// Nightly: the aggregate targets over every case on the GPU take about
    /// two minutes on hardware; the pull-request GPU tier keeps the stored
    /// reference checks (snapshots, cross-fades) and the CPU tier the
    /// software backend's targets.
    mod gpu {
        use super::super::*;

        #[test]
        #[ignore = "nightly: every case on a GPU adapter"]
        fn the_gpu_backend_meets_the_targets() {
            fn headless_wgpu() -> Renderer {
                luminate_testkit::gpu::wgpu_for(GPU_MIB, 128)
            }
            let mut shader = headless_wgpu();
            let mut with_shader = |draw: &mut dyn FnMut(&mut Renderer)| draw(&mut shader);
            let out = measure(
                &mut [("gpu", &mut with_shader)],
                !iced_texture_cache::CACHE_FORMAT.is_srgb(),
            );
            for (name, tallies) in &out {
                assert_targets(tallies, name);
            }
        }
    }
}

/// Random transition hints, extreme ones included, on lines a few pixels
/// long, drawn by the software backend over whole pixels at whole and
/// fractional offsets: within half a step of the `f64` reference's mean
/// (a fine midpoint sum, which assumes nothing about where the colour is
/// steep) before the byte is stored, so within one step stored.
#[test]
fn hints_filter_within_a_step_of_the_reference() {
    let mut random = luminate_testkit::rng::Xorshift64(7);
    let mut next = || (random.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let hints = [
        0.001, 0.01, 0.03, 0.05, 0.2, 0.5, 0.8, 0.95, 0.97, 0.99, 0.999, 0.9999,
    ];
    // Every case's inputs are drawn first, serially and in the order the
    // cases have always drawn them, so the seeds and cases stay the same.
    let inputs: Vec<_> = (0..400)
        .map(|case| {
            let hint = if case % 2 == 0 {
                hints[case / 2 % hints.len()]
            } else {
                0.0005 + 0.999 * next()
            };
            let (a, b) = (
                Color::from_rgb(next() as f32, next() as f32, next() as f32),
                Color::from_rgb(next() as f32, next() as f32, next() as f32),
            );
            let width = 1.0 + (next() * 6.0).floor() as f32;
            // Whole pixels, and a footprint offset by a fraction (partial
            // segments at both ends).
            let offsets = [0.0, next() as f32 - 0.5];
            (hint, a, b, width, offsets)
        })
        .collect();
    // The cases in parallel: the fine reference sums are the slow part.
    // Each returns its pixels' values, checked below in case order.
    let values: Vec<Vec<_>> = std::thread::scope(|scope| {
        let handles: Vec<_> = inputs
            .chunks(inputs.len().div_ceil(16))
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|&(hint, a, b, width, offsets)| {
                            let g = Gradient::linear(Side::Right)
                                .stop(a)
                                .hint(LineOffset::fraction(hint as f32))
                                .stop(b);
                            let spec = reference::Spec {
                                shape: reference::Shape::Linear(90.0),
                                items: vec![
                                    reference::Item::Stop(ref_rgb(a), None),
                                    reference::Item::Hint((0.0, hint)),
                                    reference::Item::Stop(ref_rgb(b), None),
                                ],
                                space: None,
                                repeating: false,
                            };
                            let paint = iced_texture_cache::GradientPaint::new(
                                g,
                                Rectangle::with_size(Size::new(width, 1.0)),
                            )
                            .with_dither(false);
                            let line = reference::resolve(&spec, f64::from(width), 1.0, true);
                            let mut pixels = Vec::new();
                            for offset in offsets {
                                // Device x = logical x − offset: pixel x's centre is
                                // logical `x + 0.5 + offset`.
                                let mut row = vec![[0_u8; 4]; width as usize + 2];
                                paint.rasterize(
                                    1.0,
                                    [-offset, 0.0],
                                    [-1, 0, width as i32 + 1, 1],
                                    iced_texture_cache::iced_animate::gradient::Encoding::Srgb,
                                    iced_texture_cache::iced_animate::__internal::dither::Storage::AsComputed,
                                    |rect, bytes| {
                                        for (i, b) in bytes.iter().enumerate() {
                                            row[(rect[0] + 1) as usize + i] = *b;
                                        }
                                    },
                                );
                                // The pixels the box covers whole.
                                let whole = if offset == 0.0 { 0..width as i32 } else { 1..width as i32 - 1 };
                                for x in whole {
                                    let centre = x as f32 + 0.5 + offset;
                                    let drawn = row[(x + 1) as usize].map(|b| f32::from(b) / 255.0);
                                    let t0 = f64::from(centre) - 0.5;
                                    let exact = line.average_fine(t0, t0 + 1.0, 200_000);
                                    pixels.push((offset, x, drawn, exact));
                                }
                            }
                            pixels
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a hint case"))
            .collect()
    });
    for (&(hint, _, _, width, _), pixels) in inputs.iter().zip(&values) {
        for &(offset, x, drawn, exact) in pixels {
            for c in 0..4 {
                let error = (f64::from(drawn[c]) - exact[c]).abs() * 255.0;
                // Half a step for the filter, half for storing a byte:
                // ROUNDING.
                assert!(
                    error <= f64::from(ROUNDING.levels),
                    "hint {hint}, width {width}, pixel {x} offset {offset}: channel {c} \
                     {} vs {} ({error:.3} steps)",
                    drawn[c],
                    exact[c]
                );
            }
        }
    }
}
