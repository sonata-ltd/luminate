//! CSS Compositing and Blending Level 1 (§9–11): [`BlendMode`], [`Isolation`],
//! and exact gamma-encoded sRGB blending and Porter–Duff `source-over`
//! compositing arithmetic.
//!
//! All blend equations are evaluated internally in `f64` to match the W3C
//! specification precisely without intermediate `f32` cancellation, and
//! exposed in both `f32` and `f64` forms so software renderers, GPU shader
//! reference tests, and custom hosts share one authoritative implementation.

use iced_core::Color;

use crate::{Anim, Interpolate, InterpolateContext};

/// Sanitises a unit-interval scalar to `0.0..=1.0`, mapping non-finite values
/// to `0.0`.
#[inline]
fn sanitise_unit(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// A CSS `mix-blend-mode` / `background-blend-mode` blend mode (CSS
/// Compositing and Blending Level 1 §10).
///
/// The discriminant values (`0..=15`) match [`to_u32`](Self::to_u32) and
/// [`ALL`](Self::ALL), and are stable for GPU shader uniform encoding.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum BlendMode {
    /// `normal`: selects the source colour unchanged.
    #[default]
    Normal = 0,
    /// `multiply`: multiplies backdrop and source channel-wise.
    Multiply = 1,
    /// `screen`: multiplies complements and inverts the result.
    Screen = 2,
    /// `overlay`: [`Multiply`](Self::Multiply) or [`Screen`](Self::Screen)
    /// depending on the backdrop luminance.
    Overlay = 3,
    /// `darken`: selects the darker channel value.
    Darken = 4,
    /// `lighten`: selects the lighter channel value.
    Lighten = 5,
    /// `color-dodge`: brightens the backdrop to reflect the source.
    ColorDodge = 6,
    /// `color-burn`: darkens the backdrop to reflect the source.
    ColorBurn = 7,
    /// `hard-light`: [`Multiply`](Self::Multiply) or [`Screen`](Self::Screen)
    /// depending on the source value.
    HardLight = 8,
    /// `soft-light`: gently darkens or lightens depending on the source value.
    SoftLight = 9,
    /// `difference`: absolute difference between backdrop and source.
    Difference = 10,
    /// `exclusion`: lower-contrast analogue of
    /// [`Difference`](Self::Difference).
    Exclusion = 11,
    /// `hue`: source hue with backdrop saturation and luminosity.
    Hue = 12,
    /// `saturation`: source saturation with backdrop hue and luminosity.
    Saturation = 13,
    /// `color`: source hue and saturation with backdrop luminosity.
    Color = 14,
    /// `luminosity`: source luminosity with backdrop hue and saturation.
    Luminosity = 15,
}

impl BlendMode {
    /// All sixteen CSS Compositing and Blending Level 1 modes, ordered by
    /// discriminant (`0..=15`).
    pub const ALL: [Self; 16] = [
        Self::Normal,
        Self::Multiply,
        Self::Screen,
        Self::Overlay,
        Self::Darken,
        Self::Lighten,
        Self::ColorDodge,
        Self::ColorBurn,
        Self::HardLight,
        Self::SoftLight,
        Self::Difference,
        Self::Exclusion,
        Self::Hue,
        Self::Saturation,
        Self::Color,
        Self::Luminosity,
    ];

    /// Whether this mode is [`BlendMode::Normal`] (plain `source-over`).
    #[must_use]
    pub const fn is_normal(self) -> bool {
        matches!(self, Self::Normal)
    }

    /// Whether this mode is separable (operates independently on each RGB
    /// channel): the twelve modes from [`Normal`](Self::Normal) through
    /// [`Exclusion`](Self::Exclusion).
    #[must_use]
    pub const fn is_separable(self) -> bool {
        (self as u8) <= (Self::Exclusion as u8)
    }

    /// Encodes this mode as its `0..=15` discriminant for GPU shaders and
    /// compact keys.
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }
}

impl Interpolate for BlendMode {
    /// CSS discrete animation: switches at `t = 0.5`.
    fn interpolate(&self, to: &Self, t: f32, _: &InterpolateContext) -> Self {
        if t < 0.5 { *self } else { *to }
    }
}

impl crate::Compose for BlendMode {}

impl From<BlendMode> for Anim<BlendMode> {
    /// A blend mode that never moves.
    fn from(mode: BlendMode) -> Self {
        Self::constant(mode)
    }
}

/// CSS `isolation` (CSS Compositing and Blending Level 1 §5): whether an
/// element creates a new isolated backdrop group for descendant blend modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Isolation {
    /// `auto`: only creates a stacking/isolation context when another property
    /// (such as opacity, filter, clip-path, mask, or non-normal blend mode)
    /// requires one.
    #[default]
    Auto,
    /// `isolate`: unconditionally isolates descendant blending from the
    /// surrounding backdrop.
    Isolate,
}

impl Isolation {
    /// Whether this value explicitly requests isolation
    /// ([`Isolation::Isolate`]).
    #[must_use]
    pub const fn is_isolated(self) -> bool {
        matches!(self, Self::Isolate)
    }
}

impl Interpolate for Isolation {
    /// CSS discrete animation: switches at `t = 0.5`.
    fn interpolate(&self, to: &Self, t: f32, _: &InterpolateContext) -> Self {
        if t < 0.5 { *self } else { *to }
    }
}

impl crate::Compose for Isolation {}

impl From<Isolation> for Anim<Isolation> {
    /// An isolation mode that never moves.
    fn from(isolation: Isolation) -> Self {
        Self::constant(isolation)
    }
}

/// Separable W3C CSS Compositing 1 §10.1 channel blend `B(cb, cs)` in `f64`,
/// with inputs already in `0.0..=1.0`.
#[inline]
fn separable_channel(mode: BlendMode, cb: f64, cs: f64) -> f64 {
    match mode {
        BlendMode::Normal => cs,
        BlendMode::Multiply => cb * cs,
        BlendMode::Screen => cb + cs - cb * cs,
        BlendMode::Overlay => hard_light_channel(cs, cb),
        BlendMode::Darken => cb.min(cs),
        BlendMode::Lighten => cb.max(cs),
        BlendMode::ColorDodge => {
            if cb == 0.0 {
                0.0
            } else if cs == 1.0 {
                1.0
            } else {
                (cb / (1.0 - cs)).min(1.0)
            }
        }
        BlendMode::ColorBurn => {
            if cb == 1.0 {
                1.0
            } else if cs == 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - cb) / cs).min(1.0)
            }
        }
        BlendMode::HardLight => hard_light_channel(cb, cs),
        BlendMode::SoftLight => {
            if cs <= 0.5 {
                cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
            } else {
                let d = if cb <= 0.25 {
                    ((16.0 * cb - 12.0) * cb + 4.0) * cb
                } else {
                    cb.sqrt()
                };
                cb + (2.0 * cs - 1.0) * (d - cb)
            }
        }
        BlendMode::Difference => (cb - cs).abs(),
        BlendMode::Exclusion => cb + cs - 2.0 * cb * cs,
        BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity => {
            blend_rgb_f64(mode, [cb, cb, cb], [cs, cs, cs])[0]
        }
    }
}

/// `HardLight(cb, cs)` (§10.1.9): `Multiply(cb, 2·cs)` when `cs <= 0.5`, else
/// `Screen(cb, 2·cs − 1)`.
#[inline]
fn hard_light_channel(cb: f64, cs: f64) -> f64 {
    if cs <= 0.5 {
        cb * (2.0 * cs)
    } else {
        let s2 = 2.0 * cs - 1.0;
        cb + s2 - cb * s2
    }
}

/// W3C CSS Compositing 1 §10.2 `Lum(C)`: `0.3·R + 0.59·G + 0.11·B`.
#[inline]
fn lum(c: [f64; 3]) -> f64 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

/// W3C CSS Compositing 1 §10.2 `Sat(C)`: `max(R, G, B) − min(R, G, B)`.
#[inline]
fn sat(c: [f64; 3]) -> f64 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

/// W3C CSS Compositing 1 §10.2 `ClipColor(C)`, guarded against division by
/// zero when all channels equal the luminance.
#[inline]
fn clip_color(mut c: [f64; 3]) -> [f64; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 {
        let denom = l - n;
        if denom > 0.0 {
            for ch in &mut c {
                *ch = l + ((*ch - l) * l) / denom;
            }
        } else {
            c = [l, l, l];
        }
    }
    if x > 1.0 {
        let denom = x - l;
        if denom > 0.0 {
            for ch in &mut c {
                *ch = l + ((*ch - l) * (1.0 - l)) / denom;
            }
        } else {
            c = [l, l, l];
        }
    }
    [
        c[0].clamp(0.0, 1.0),
        c[1].clamp(0.0, 1.0),
        c[2].clamp(0.0, 1.0),
    ]
}

/// W3C CSS Compositing 1 §10.2 `SetLum(C, l)`.
#[inline]
fn set_lum(c: [f64; 3], l: f64) -> [f64; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

/// W3C CSS Compositing 1 §10.2 `SetSat(C, s)`.
#[inline]
fn set_sat(c: [f64; 3], s: f64) -> [f64; 3] {
    let mut idx = [0_usize, 1, 2];
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    if c[idx[1]] > c[idx[2]] {
        idx.swap(1, 2);
    }
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    let [lo, mid, hi] = idx;
    let mut out = [0.0; 3];
    if c[hi] > c[lo] {
        out[mid] = ((c[mid] - c[lo]) * s) / (c[hi] - c[lo]);
        out[hi] = s;
    }
    out[lo] = 0.0;
    out
}

/// Evaluates the CSS Compositing 1 §10.1 blend function `B(cb, cs)` on one
/// sRGB channel in `f64`.
///
/// Inputs are clamped to `0.0..=1.0` (non-finite values become `0.0`). For
/// non-separable modes, evaluates [`blend_rgb_f64`] on greyscale triples
/// `[cb, cb, cb]` and `[cs, cs, cs]`; prefer [`blend_rgb_f64`] for full RGB
/// colours.
#[must_use]
pub fn blend_channel_f64(mode: BlendMode, cb: f64, cs: f64) -> f64 {
    separable_channel(mode, sanitise_unit(cb), sanitise_unit(cs)).clamp(0.0, 1.0)
}

/// Evaluates the CSS Compositing 1 §10.1 blend function `B(cb, cs)` on one
/// sRGB channel in `f32` (computed internally in `f64`).
///
/// See [`blend_channel_f64`] for details.
#[must_use]
pub fn blend_channel(mode: BlendMode, cb: f32, cs: f32) -> f32 {
    blend_channel_f64(mode, f64::from(cb), f64::from(cs)) as f32
}

/// Evaluates the CSS Compositing 1 §10 blend function `B(cb, cs)` on straight
/// sRGB triples in `f64`.
///
/// Both separable (§10.1) and non-separable HSL (§10.2) modes are exact.
/// Channels are clamped to `0.0..=1.0` (non-finite values become `0.0`).
#[must_use]
pub fn blend_rgb_f64(mode: BlendMode, cb: [f64; 3], cs: [f64; 3]) -> [f64; 3] {
    let cb = cb.map(sanitise_unit);
    let cs = cs.map(sanitise_unit);
    match mode {
        BlendMode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        BlendMode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        BlendMode::Color => set_lum(cs, lum(cb)),
        BlendMode::Luminosity => set_lum(cb, lum(cs)),
        _ => [
            separable_channel(mode, cb[0], cs[0]).clamp(0.0, 1.0),
            separable_channel(mode, cb[1], cs[1]).clamp(0.0, 1.0),
            separable_channel(mode, cb[2], cs[2]).clamp(0.0, 1.0),
        ],
    }
}

/// Evaluates the CSS Compositing 1 §10 blend function `B(cb, cs)` on straight
/// sRGB triples in `f32` (computed internally in `f64`).
#[must_use]
pub fn blend_rgb(mode: BlendMode, cb: [f32; 3], cs: [f32; 3]) -> [f32; 3] {
    let out = blend_rgb_f64(mode, cb.map(f64::from), cs.map(f64::from));
    [out[0] as f32, out[1] as f32, out[2] as f32]
}

/// Composites premultiplied sRGB `source` over premultiplied sRGB `backdrop`
/// under `mode` using Porter–Duff `source-over` (CSS Compositing 1 §9.1,
/// §11), in `f64`.
///
/// Satisfies premultiplied validity (`0.0 <= co[i] <= ao <= 1.0`) for all
/// inputs; non-finite or out-of-range inputs are sanitised before blending.
#[must_use]
pub fn composite_srgb_premul_f64(
    mode: BlendMode,
    backdrop: [f64; 4],
    source: [f64; 4],
) -> [f64; 4] {
    let ab = sanitise_unit(backdrop[3]);
    let as_ = sanitise_unit(source[3]);
    let rb = [
        sanitise_unit(backdrop[0]).min(ab),
        sanitise_unit(backdrop[1]).min(ab),
        sanitise_unit(backdrop[2]).min(ab),
    ];
    let rs = [
        sanitise_unit(source[0]).min(as_),
        sanitise_unit(source[1]).min(as_),
        sanitise_unit(source[2]).min(as_),
    ];

    if as_ == 0.0 {
        return [rb[0], rb[1], rb[2], ab];
    }
    if ab == 0.0 {
        return [rs[0], rs[1], rs[2], as_];
    }

    let ao = (as_ + ab - as_ * ab).clamp(0.0, 1.0);
    if mode.is_normal() {
        let inv_as = 1.0 - as_;
        return [
            (rs[0] + rb[0] * inv_as).clamp(0.0, ao),
            (rs[1] + rb[1] * inv_as).clamp(0.0, ao),
            (rs[2] + rb[2] * inv_as).clamp(0.0, ao),
            ao,
        ];
    }

    let cb = [
        (rb[0] / ab).clamp(0.0, 1.0),
        (rb[1] / ab).clamp(0.0, 1.0),
        (rb[2] / ab).clamp(0.0, 1.0),
    ];
    let cs = [
        (rs[0] / as_).clamp(0.0, 1.0),
        (rs[1] / as_).clamp(0.0, 1.0),
        (rs[2] / as_).clamp(0.0, 1.0),
    ];
    let blended = blend_rgb_f64(mode, cb, cs);
    let inv_ab = 1.0 - ab;
    let inv_as = 1.0 - as_;
    let both = as_ * ab;
    [
        (inv_ab * rs[0] + inv_as * rb[0] + both * blended[0]).clamp(0.0, ao),
        (inv_ab * rs[1] + inv_as * rb[1] + both * blended[1]).clamp(0.0, ao),
        (inv_ab * rs[2] + inv_as * rb[2] + both * blended[2]).clamp(0.0, ao),
        ao,
    ]
}

/// Composites premultiplied sRGB `source` over premultiplied sRGB `backdrop`
/// under `mode` in `f32` (computed internally in `f64`).
///
/// Guarantees premultiplied validity (`0.0 <= co[i] <= ao <= 1.0`) even after
/// rounding to `f32`.
#[must_use]
pub fn composite_srgb_premul(mode: BlendMode, backdrop: [f32; 4], source: [f32; 4]) -> [f32; 4] {
    let out = composite_srgb_premul_f64(mode, backdrop.map(f64::from), source.map(f64::from));
    let ao = (out[3] as f32).clamp(0.0, 1.0);
    [
        (out[0] as f32).clamp(0.0, ao),
        (out[1] as f32).clamp(0.0, ao),
        (out[2] as f32).clamp(0.0, ao),
        ao,
    ]
}

/// Composites straight (unpremultiplied) sRGB `source` over `backdrop` under
/// `mode` using Porter–Duff `source-over` (CSS Compositing 1 §9.1, §11).
///
/// Returns [`Color::TRANSPARENT`] when the resulting alpha is zero.
#[must_use]
pub fn composite_srgb(mode: BlendMode, backdrop: Color, source: Color) -> Color {
    let premul = |c: Color| {
        let a = sanitise_unit(f64::from(c.a));
        [
            sanitise_unit(f64::from(c.r)) * a,
            sanitise_unit(f64::from(c.g)) * a,
            sanitise_unit(f64::from(c.b)) * a,
            a,
        ]
    };
    let out = composite_srgb_premul_f64(mode, premul(backdrop), premul(source));
    let ao = out[3];
    if ao <= 0.0 {
        return Color::TRANSPARENT;
    }
    Color {
        r: (out[0] / ao).clamp(0.0, 1.0) as f32,
        g: (out[1] / ao).clamp(0.0, 1.0) as f32,
        b: (out[2] / ao).clamp(0.0, 1.0) as f32,
        a: ao as f32,
    }
}

#[cfg(test)]
mod tests {
    use iced_core::Color;

    use super::*;

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    fn approx3(a: [f64; 3], b: [f64; 3], eps: f64) -> bool {
        a.iter().zip(b).all(|(&x, y)| approx(x, y, eps))
    }

    #[test]
    fn metadata_and_discriminants_match_spec_order() {
        assert_eq!(BlendMode::default(), BlendMode::Normal);
        assert!(BlendMode::Normal.is_normal());
        assert!(!BlendMode::Multiply.is_normal());
        assert_eq!(Isolation::default(), Isolation::Auto);
        assert!(!Isolation::Auto.is_isolated());
        assert!(Isolation::Isolate.is_isolated());

        for (i, mode) in BlendMode::ALL.into_iter().enumerate() {
            assert_eq!(mode.to_u32(), i as u32);
            assert_eq!(mode.is_separable(), i < 12, "{mode:?}");
        }
    }

    #[test]
    fn discrete_interpolation_switches_at_half() {
        let cx = InterpolateContext::DEFAULT;
        let a = BlendMode::Multiply;
        let b = BlendMode::Screen;
        assert_eq!(a.interpolate(&b, 0.0, &cx), a);
        assert_eq!(a.interpolate(&b, 0.49, &cx), a);
        assert_eq!(a.interpolate(&b, 0.5, &cx), b);
        assert_eq!(a.interpolate(&b, 1.0, &cx), b);

        assert_eq!(
            Isolation::Auto.interpolate(&Isolation::Isolate, 0.49, &cx),
            Isolation::Auto
        );
        assert_eq!(
            Isolation::Auto.interpolate(&Isolation::Isolate, 0.5, &cx),
            Isolation::Isolate
        );

        assert_eq!(Anim::from(BlendMode::Overlay).get(), BlendMode::Overlay);
        assert_eq!(Anim::from(Isolation::Isolate).get(), Isolation::Isolate);
    }

    #[test]
    fn separable_modes_match_w3c_vectors() {
        let cb = 0.4_f64;
        let cs = 0.7_f64;

        assert!(approx(
            blend_channel_f64(BlendMode::Normal, cb, cs),
            0.7,
            1e-12
        ));
        assert!(approx(
            blend_channel_f64(BlendMode::Multiply, cb, cs),
            0.28,
            1e-12
        ));
        assert!(approx(
            blend_channel_f64(BlendMode::Screen, cb, cs),
            0.4 + 0.7 - 0.28,
            1e-12
        ));
        // Overlay: cb = 0.4 <= 0.5 => 2 * cb * cs = 0.56
        assert!(approx(
            blend_channel_f64(BlendMode::Overlay, cb, cs),
            0.56,
            1e-12
        ));
        // Overlay with cb = 0.8 > 0.5 => HardLight(cs=0.3, cb=0.8) = Screen(0.3, 0.6) = 0.72
        assert!(approx(
            blend_channel_f64(BlendMode::Overlay, 0.8, 0.3),
            0.72,
            1e-12
        ));
        assert!(approx(
            blend_channel_f64(BlendMode::Darken, cb, cs),
            0.4,
            1e-12
        ));
        assert!(approx(
            blend_channel_f64(BlendMode::Lighten, cb, cs),
            0.7,
            1e-12
        ));
        // ColorDodge: min(1, 0.4 / 0.3) = 1.0; and 0.2 / (1 - 0.5) = 0.4
        assert!(approx(
            blend_channel_f64(BlendMode::ColorDodge, cb, cs),
            1.0,
            1e-12
        ));
        assert!(approx(
            blend_channel_f64(BlendMode::ColorDodge, 0.2, 0.5),
            0.4,
            1e-12
        ));
        // Critical W3C §10.1.7 precedence: cb == 0 wins over cs == 1
        assert_eq!(blend_channel_f64(BlendMode::ColorDodge, 0.0, 1.0), 0.0);
        assert_eq!(blend_channel_f64(BlendMode::ColorDodge, 0.1, 1.0), 1.0);
        // ColorBurn: 1 - min(1, (1 - 0.4) / 0.7) = 1 - 6/7 = 1/7
        assert!(approx(
            blend_channel_f64(BlendMode::ColorBurn, cb, cs),
            1.0 / 7.0,
            1e-12
        ));
        // Critical W3C §10.1.8 precedence: cb == 1 wins over cs == 0
        assert_eq!(blend_channel_f64(BlendMode::ColorBurn, 1.0, 0.0), 1.0);
        assert_eq!(blend_channel_f64(BlendMode::ColorBurn, 0.9, 0.0), 0.0);
        // HardLight: cs = 0.7 > 0.5 => Screen(0.4, 0.4) = 0.64; cs = 0.25 <= 0.5 => 0.4 * 0.5 = 0.2
        assert!(approx(
            blend_channel_f64(BlendMode::HardLight, cb, cs),
            0.64,
            1e-12
        ));
        assert!(approx(
            blend_channel_f64(BlendMode::HardLight, cb, 0.25),
            0.2,
            1e-12
        ));
        // SoftLight: all three branches
        // Branch 1: cs <= 0.5 => cb - (1 - 2*cs)*cb*(1 - cb) = 0.4 - 0.5 * 0.24 = 0.28
        assert!(approx(
            blend_channel_f64(BlendMode::SoftLight, 0.4, 0.25),
            0.28,
            1e-12
        ));
        // Branch 2: cs > 0.5, cb <= 0.25 => D(0.2) = ((3.2 - 12)*0.2 + 4)*0.2 = 0.448
        // B = 0.2 + 0.5 * (0.448 - 0.2) = 0.324
        assert!(approx(
            blend_channel_f64(BlendMode::SoftLight, 0.2, 0.75),
            0.324,
            1e-12
        ));
        // Branch 3: cs > 0.5, cb > 0.25 => D(0.64) = 0.8 => B = 0.64 + 0.5 * (0.8 - 0.64) = 0.72
        assert!(approx(
            blend_channel_f64(BlendMode::SoftLight, 0.64, 0.75),
            0.72,
            1e-12
        ));
        // Difference & Exclusion
        assert!(approx(
            blend_channel_f64(BlendMode::Difference, cb, cs),
            0.3,
            1e-12
        ));
        assert!(approx(
            blend_channel_f64(BlendMode::Exclusion, cb, cs),
            0.4 + 0.7 - 0.56,
            1e-12
        ));
    }

    #[test]
    fn non_separable_hsl_modes_match_w3c_spec_including_clip_and_ties() {
        // Luminosity: preserves backdrop hue/sat, adopts source Lum.
        // Backdrop pure red [1, 0, 0] (Lum = 0.3), source white [1, 1, 1] (Lum = 1.0):
        // d = 0.7 => [1.7, 0.7, 0.7] -> ClipColor overflows x=1.7 > 1 -> [1, 1, 1]
        assert!(approx3(
            blend_rgb_f64(BlendMode::Luminosity, [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            [1.0, 1.0, 1.0],
            1e-12
        ));

        // ClipColor underflow (n < 0): backdrop [1, 0.8, 0] (Lum = 0.772),
        // source dark [0.1, 0.1, 0.1] (Lum = 0.1) => d = -0.672
        // shifted = [0.328, 0.128, -0.672], l = 0.1, n = -0.672, denom = 0.772
        let expected_underflow = [
            0.1 + (0.328 - 0.1) * 0.1 / 0.772,
            0.1 + (0.128 - 0.1) * 0.1 / 0.772,
            0.0,
        ];
        assert!(approx3(
            blend_rgb_f64(BlendMode::Luminosity, [1.0, 0.8, 0.0], [0.1, 0.1, 0.1]),
            expected_underflow,
            1e-12
        ));

        // ClipColor overflow (x > 1): Color mode with backdrop [0.8, 0.8, 0.8] (Lum = 0.8)
        // and source pure blue [0, 0, 1] (Lum = 0.11):
        // d = 0.69 => shifted = [0.69, 0.69, 1.69], l = 0.8, x = 1.69, denom = 0.89
        let expected_overflow = [
            0.8 + (0.69 - 0.8) * 0.2 / 0.89,
            0.8 + (0.69 - 0.8) * 0.2 / 0.89,
            1.0,
        ];
        assert!(approx3(
            blend_rgb_f64(BlendMode::Color, [0.8, 0.8, 0.8], [0.0, 0.0, 1.0]),
            expected_overflow,
            1e-12
        ));

        // Hue with SetSat tie at high ([0.2, 0.8, 0.8]) and backdrop sat = 0.5:
        // SetSat([0.2, 0.8, 0.8], 0.5) = [0.0, 0.5, 0.5], Lum = 0.35.
        // Backdrop [0.7, 0.2, 0.2]: Lum = 0.35, Sat = 0.5 => d = 0 => exact [0.0, 0.5, 0.5]!
        assert!(approx3(
            blend_rgb_f64(BlendMode::Hue, [0.7, 0.2, 0.2], [0.2, 0.8, 0.8]),
            [0.0, 0.5, 0.5],
            1e-12
        ));

        // Hue with SetSat tie at low ([0.2, 0.2, 0.8]):
        // SetSat([0.2, 0.2, 0.8], 0.5) = [0.0, 0.0, 0.5], Lum = 0.055.
        // Backdrop [0.5, 0.0, 0.0]: Lum = 0.15, Sat = 0.5 => d = 0.095 => [0.095, 0.095, 0.595]
        assert!(approx3(
            blend_rgb_f64(BlendMode::Hue, [0.5, 0.0, 0.0], [0.2, 0.2, 0.8]),
            [0.095, 0.095, 0.595],
            1e-12
        ));

        // Saturation with achromatic source ([0.5, 0.5, 0.5], sat = 0) gives backdrop greyscale Lum
        let b = [0.8, 0.2, 0.4];
        let l = 0.3 * b[0] + 0.59 * b[1] + 0.11 * b[2];
        assert!(approx3(
            blend_rgb_f64(BlendMode::Saturation, b, [0.5, 0.5, 0.5]),
            [l, l, l],
            1e-12
        ));

        // Saturation with achromatic backdrop ([0.5, 0.5, 0.5]) stays [0.5, 0.5, 0.5]
        assert!(approx3(
            blend_rgb_f64(BlendMode::Saturation, [0.5, 0.5, 0.5], [1.0, 0.0, 0.0]),
            [0.5, 0.5, 0.5],
            1e-12
        ));
    }

    #[test]
    fn premultiplied_compositing_preserves_invariants_and_fast_paths() {
        let b = [0.2_f32, 0.3, 0.4, 0.5];
        let s = [0.4_f32, 0.1, 0.2, 0.6];

        // Transparent source -> backdrop unchanged
        for mode in BlendMode::ALL {
            assert_eq!(composite_srgb_premul(mode, b, [0.0, 0.0, 0.0, 0.0]), b);
            // Transparent backdrop -> source unchanged
            assert_eq!(composite_srgb_premul(mode, [0.0, 0.0, 0.0, 0.0], s), s);
        }

        // Sweep alpha & channel grid across all 16 modes for premultiplied validity
        let alphas = [0.0_f32, 0.01, 0.25, 0.5, 0.75, 1.0];
        let colors = [
            [0.0_f32, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.2, 0.6, 0.9],
            [0.8, 0.8, 0.1],
        ];
        for mode in BlendMode::ALL {
            for &ab in &alphas {
                for &as_ in &alphas {
                    for &cb in &colors {
                        for &cs in &colors {
                            let bp = [cb[0] * ab, cb[1] * ab, cb[2] * ab, ab];
                            let sp = [cs[0] * as_, cs[1] * as_, cs[2] * as_, as_];
                            let out = composite_srgb_premul(mode, bp, sp);
                            let ao = out[3];
                            assert!(
                                (0.0..=1.0).contains(&ao),
                                "{mode:?} alpha out of range: {out:?}"
                            );
                            for &c in &out[..3] {
                                assert!(c >= 0.0 && c <= ao, "{mode:?} premul violated: {out:?}");
                            }
                        }
                    }
                }
            }
        }

        // Explicit hand-computed W3C §9.1 partial-alpha (ab = 0.5, as = 0.5)
        // golden vectors:
        //   ao = 0.5 + 0.5 * 0.5 = 0.75
        //   co_premul = (1 - 0.5) * 0.5 * cs + (1 - 0.5) * 0.5 * cb + 0.5 * 0.5 * B(cb, cs)
        //             = 0.25 * (cs + cb + B(cb, cs))
        // Backdrop cb = [0.8, 0.2, 0.4], ab = 0.5 => premul = [0.4, 0.1, 0.2, 0.5]
        // Source   cs = [0.2, 0.8, 0.6], as = 0.5 => premul = [0.1, 0.4, 0.3, 0.5]
        let bp = [0.4_f64, 0.1, 0.2, 0.5];
        let sp = [0.1_f64, 0.4, 0.3, 0.5];
        // Multiply: B = [0.16, 0.16, 0.24] => co_premul = [0.29, 0.29, 0.31, 0.75]
        let mul = composite_srgb_premul_f64(BlendMode::Multiply, bp, sp);
        assert!(approx3([mul[0], mul[1], mul[2]], [0.29, 0.29, 0.31], 1e-12));
        assert!(approx(mul[3], 0.75, 1e-12));
        // Screen: B = [0.84, 0.84, 0.76] => co_premul = [0.46, 0.46, 0.44, 0.75]
        let scr = composite_srgb_premul_f64(BlendMode::Screen, bp, sp);
        assert!(approx3([scr[0], scr[1], scr[2]], [0.46, 0.46, 0.44], 1e-12));
        assert!(approx(scr[3], 0.75, 1e-12));
        // Straight composite matches the same hand-computed Multiply vector
        // (unpremultiplied: [0.29/0.75, 0.29/0.75, 0.31/0.75, 0.75]).
        let straight = composite_srgb(
            BlendMode::Multiply,
            Color::from_rgba(0.8, 0.2, 0.4, 0.5),
            Color::from_rgba(0.2, 0.8, 0.6, 0.5),
        );
        assert!((f64::from(straight.a) - 0.75).abs() < 1e-6);
        assert!((f64::from(straight.r) - 0.29 / 0.75).abs() < 1e-6);
        assert!((f64::from(straight.g) - 0.29 / 0.75).abs() < 1e-6);
        assert!((f64::from(straight.b) - 0.31 / 0.75).abs() < 1e-6);
    }
}
