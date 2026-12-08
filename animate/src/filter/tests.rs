//! Filter lists: used values, the fluent builders, and §14.1 interpolation
//! (the executor's arithmetic is tested in `iced_texture_cache::effect`).

use iced_core::{Color, Degrees, Vector};

use super::{DropShadow, Filter, FilterKind, FilterList};
use crate::values::Length;
use crate::{Interpolate, InterpolateContext};

/// A small deterministic generator for the property tests.
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub(super) fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(super) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn blur(px: f32) -> Filter {
    Filter::Blur(Length::px(px))
}

fn shadow(x: f32, y: f32, sigma: f32, color: Color) -> Filter {
    Filter::DropShadow(DropShadow::new(Vector::new(x, y), color).with_blur(Length::px(sigma)))
}

// ---- used values ----------------------------------------------------

/// The four "UAs must clamp" amounts clamp to 1 when a list is made
/// (before any interpolation); the others keep any non-negative amount.
#[test]
fn amounts_over_one_clamp_where_css_says() {
    let list = FilterList::new([
        Filter::Grayscale(2.0),
        Filter::Invert(1.5),
        Filter::Opacity(7.0),
        Filter::Sepia(1.0001),
        Filter::Brightness(3.0),
        Filter::Contrast(4.0),
        Filter::Saturate(5.0),
        Filter::HueRotate(Degrees(1000.0)),
        blur(1e6),
    ]);
    assert_eq!(
        list.filters(),
        &[
            Filter::Grayscale(1.0),
            Filter::Invert(1.0),
            Filter::Opacity(1.0),
            Filter::Sepia(1.0),
            Filter::Brightness(3.0),
            Filter::Contrast(4.0),
            Filter::Saturate(5.0),
            // Never normalised.
            Filter::HueRotate(Degrees(1000.0)),
            blur(1e6),
        ]
    );
}

/// A shadow's colour is a used colour: components clamp to `0..=1`.
#[test]
fn shadow_colours_clamp() {
    let list = FilterList::new([shadow(
        1.0,
        2.0,
        3.0,
        Color {
            r: 1.5,
            g: -0.25,
            b: 0.5,
            a: 2.0,
        },
    )]);
    assert_eq!(
        list.filters(),
        &[shadow(1.0, 2.0, 3.0, Color::from_rgba(1.0, 0.0, 0.5, 1.0))]
    );
}

/// A negative amount is a programming error (CSS rejects it).
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "negative")]
fn negative_amounts_assert_in_debug() {
    let _ = FilterList::new([Filter::Brightness(-0.5)]);
}

/// A non-finite number is a programming error.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "non-finite")]
fn non_finite_numbers_assert_in_debug() {
    let _ = FilterList::new([Filter::HueRotate(Degrees(f32::NAN))]);
}

/// In release, the documented degradations: negatives clamp to 0, a
/// function with a non-finite number is its identity.
#[cfg(not(debug_assertions))]
#[test]
fn programming_errors_degrade_in_release() {
    let list = FilterList::new([
        Filter::Brightness(-0.5),
        blur(-3.0),
        Filter::Sepia(f32::NAN),
        Filter::HueRotate(Degrees(f32::INFINITY)),
        shadow(f32::NAN, 0.0, 0.0, Color::BLACK),
        shadow(1.0, 1.0, -2.0, Color::BLACK),
        Filter::Contrast(f32::NEG_INFINITY),
    ]);
    assert_eq!(
        list.filters(),
        &[
            Filter::Brightness(0.0),
            blur(0.0),
            Filter::Sepia(0.0),
            Filter::HueRotate(Degrees(0.0)),
            FilterKind::DropShadow.identity(),
            shadow(1.0, 1.0, 0.0, Color::BLACK),
            Filter::Contrast(1.0),
        ]
    );
}

/// §6.1: omitted arguments and initial values for interpolation.
#[test]
fn omitted_values_and_identities_follow_section_6() {
    use FilterKind as K;
    assert_eq!(K::Blur.omitted(), Some(blur(0.0)));
    assert_eq!(K::Grayscale.omitted(), Some(Filter::Grayscale(1.0)));
    assert_eq!(K::Invert.omitted(), Some(Filter::Invert(1.0)));
    assert_eq!(K::Sepia.omitted(), Some(Filter::Sepia(1.0)));
    assert_eq!(K::Opacity.omitted(), Some(Filter::Opacity(1.0)));
    assert_eq!(K::Brightness.omitted(), Some(Filter::Brightness(1.0)));
    assert_eq!(
        K::HueRotate.omitted(),
        Some(Filter::HueRotate(Degrees(0.0)))
    );
    assert_eq!(K::DropShadow.omitted(), None);
    assert_eq!(K::Grayscale.identity(), Filter::Grayscale(0.0));
    assert_eq!(K::Opacity.identity(), Filter::Opacity(1.0));
    assert_eq!(
        K::DropShadow.identity(),
        shadow(0.0, 0.0, 0.0, Color::TRANSPARENT)
    );
    for kind in [
        K::Blur,
        K::Brightness,
        K::Contrast,
        K::DropShadow,
        K::Grayscale,
        K::HueRotate,
        K::Invert,
        K::Opacity,
        K::Saturate,
        K::Sepia,
    ] {
        assert!(kind.identity().is_identity(), "{kind:?}");
        assert_eq!(kind.identity().kind(), kind);
    }
    assert!(Filter::HueRotate(Degrees(720.0)).is_identity());
    assert!(!Filter::HueRotate(Degrees(360.5)).is_identity());
    assert!(shadow(30.0, 0.0, 4.0, Color::TRANSPARENT).is_identity());
    assert!(!shadow(0.0, 0.0, 0.0, Color::BLACK).is_identity());
    assert!(FilterList::none().is_identity());
    assert!(FilterList::new([Filter::Grayscale(0.0), blur(0.0)]).is_identity());
}

#[test]
fn fluent_builders_chain_filters_in_order() {
    let ds = DropShadow::new(Vector::new(2.0, 4.0), Color::BLACK).with_blur(Length::px(6.0));
    let built = FilterList::none()
        .blur(12.0)
        .brightness(1.1)
        .contrast(0.9)
        .grayscale(0.5)
        .hue_rotate(Degrees(45.0))
        .invert(0.25)
        .opacity(0.8)
        .saturate(1.5)
        .sepia(0.2)
        .drop_shadow(ds);

    let expected = FilterList::new([
        blur(12.0),
        Filter::Brightness(1.1),
        Filter::Contrast(0.9),
        Filter::Grayscale(0.5),
        Filter::HueRotate(Degrees(45.0)),
        Filter::Invert(0.25),
        Filter::Opacity(0.8),
        Filter::Saturate(1.5),
        Filter::Sepia(0.2),
        Filter::DropShadow(ds),
    ]);

    assert_eq!(built, expected);
}

// ---- interpolation (§14.1) ------------------------------------------

fn lerp_list(a: &FilterList, b: &FilterList, t: f32) -> FilterList {
    a.interpolate(b, t, &InterpolateContext::DEFAULT)
}

/// Same kinds: function by function; a prefix: padded with identities;
/// `none`: all identities; otherwise discrete at ½.
#[test]
fn interpolation_follows_section_14() {
    let a = FilterList::new([blur(4.0)]);
    let b = FilterList::new([blur(8.0), Filter::Grayscale(1.0)]);
    assert_eq!(
        lerp_list(&a, &b, 0.5).filters(),
        &[blur(6.0), Filter::Grayscale(0.5)]
    );
    assert_eq!(
        lerp_list(&b, &a, 0.5).filters(),
        &[blur(6.0), Filter::Grayscale(0.5)]
    );
    let none = FilterList::none();
    assert_eq!(
        lerp_list(&none, &FilterList::new([Filter::Opacity(0.2)]), 0.5).filters(),
        &[Filter::Opacity(0.6)]
    );
    let gray = FilterList::new([Filter::Grayscale(1.0)]);
    let invert = FilterList::new([Filter::Invert(1.0)]);
    assert_eq!(lerp_list(&gray, &invert, 0.49), gray);
    assert_eq!(lerp_list(&gray, &invert, 0.5), invert);
    // Ends exactly.
    assert_eq!(lerp_list(&a, &b, 1.0), b);
    assert_eq!(lerp_list(&a, &b, 0.0), a);
    // Overshoot clamps to used values.
    assert_eq!(
        lerp_list(
            &FilterList::new([Filter::Brightness(0.0)]),
            &FilterList::new([Filter::Brightness(1.0)]),
            -0.5
        )
        .filters(),
        &[Filter::Brightness(0.0)]
    );
    // Shadows: offsets, σ and premultiplied colour.
    let red = FilterList::new([shadow(4.0, 4.0, 2.0, Color::from_rgb(1.0, 0.0, 0.0))]);
    let half = lerp_list(&none, &red, 0.5);
    assert_eq!(
        half.filters(),
        &[shadow(2.0, 2.0, 1.0, Color::from_rgba(1.0, 0.0, 0.0, 0.5))]
    );
}

/// A shadow's colour blends as the context says: by default premultiplied
/// in gamma-encoded sRGB (two legacy colours), otherwise in the given
/// space, with the given hue arc.
#[test]
fn shadow_colours_blend_in_the_context_space() {
    use crate::ColorAnimation;
    use crate::color::{HueMethod, Interpolation, PolarSpace, RectangularSpace};

    let red = FilterList::new([shadow(0.0, 0.0, 0.0, Color::from_rgb(1.0, 0.0, 0.0))]);
    let blue = FilterList::new([shadow(0.0, 0.0, 0.0, Color::from_rgb(0.0, 0.0, 1.0))]);
    let colour = |colors: ColorAnimation| {
        let cx = InterpolateContext::DEFAULT.with_colors(colors);
        match red.interpolate(&blue, 0.5, &cx).filters() {
            [Filter::DropShadow(s)] => s.color(),
            other => panic!("{other:?}"),
        }
    };
    // Default: the sRGB midpoint, exactly (f64 lerp of 0 and 1, then f32).
    assert_eq!(
        colour(ColorAnimation::Default),
        Color::from_rgb(0.5, 0.0, 0.5)
    );
    // Oklab's midpoint of red and blue is a different purple.
    let oklab = colour(ColorAnimation::In(Interpolation::Rectangular(
        RectangularSpace::Oklab,
    )));
    assert!(
        (oklab.r - 0.5).abs() > 0.05 || (oklab.b - 0.5).abs() > 0.05,
        "{oklab:?}"
    );
    // Oklch's shorter arc from red (29°) to blue (264°) passes magenta; the
    // longer arc passes green.
    let shorter = colour(ColorAnimation::In(Interpolation::Polar(
        PolarSpace::Oklch,
        HueMethod::Shorter,
    )));
    let longer = colour(ColorAnimation::In(Interpolation::Polar(
        PolarSpace::Oklch,
        HueMethod::Longer,
    )));
    assert!(
        shorter.g < shorter.r && shorter.g < shorter.b,
        "{shorter:?}"
    );
    assert!(longer.g > longer.r, "{longer:?}");
}
