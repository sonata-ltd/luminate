//! Independent, from-first-principles `f64` reference oracle for W3C CSS
//! Compositing and Blending Level 1 (§9 & §10) and IEC 61966-2-1 sRGB transfer
//! functions.
//!
//! This module intentionally imports **nothing** from
//! `iced_animate::compositing::blend` so that integration tests across both
//! `tiny-skia` and `wgpu` verify rendered output against an independent
//! specification model rather than product blending code.

use iced::Color;
use iced_texture_cache::BlendMode;
use luminate_testkit::space::Space;

/// Decodes a gamma-encoded sRGB channel in `0.0..=1.0` to linear light per
/// IEC 61966-2-1.
pub(super) fn srgb_to_linear(encoded: f64) -> f64 {
    let c = encoded.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Encodes a linear-light channel in `0.0..=1.0` to gamma-encoded sRGB per
/// IEC 61966-2-1.
pub(super) fn linear_to_srgb(linear: f64) -> f64 {
    let c = linear.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// W3C Compositing 1 §10.1.9 `HardLight(Cb, Cs)`.
fn hard_light(cb: f64, cs: f64) -> f64 {
    if cs <= 0.5 {
        cb * (2.0 * cs)
    } else {
        let s = 2.0 * cs - 1.0;
        cb + s - cb * s
    }
}

/// W3C Compositing 1 §10.1.10 `SoftLight(Cb, Cs)` with exact `D(Cb)` split at
/// `0.25`.
fn soft_light(cb: f64, cs: f64) -> f64 {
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

/// W3C Compositing 1 §10.2 `Lum(C) = 0.3·R + 0.59·G + 0.11·B`.
fn lum(c: [f64; 3]) -> f64 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

/// W3C Compositing 1 §10.2 `Sat(C) = max(R, G, B) - min(R, G, B)`.
fn sat(c: [f64; 3]) -> f64 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

/// W3C Compositing 1 §10.2 `ClipColor(C)`.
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

/// W3C Compositing 1 §10.2 `SetLum(C, l)`.
fn set_lum(c: [f64; 3], l: f64) -> [f64; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

/// W3C Compositing 1 §10.2 `SetSat(C, s)`.
///
/// Sorting the three channel indices handles all equal-channel ties cleanly:
/// when two channels tie at `min`, `(c[mid] - c[lo]) == 0` zeroes both; when
/// two tie at `max`, `(c[mid] - c[lo]) / (c[hi] - c[lo]) == 1` maps both to
/// `s`; when all three tie, `c[hi] > c[lo]` is false and all channels become
/// `0.0`.
fn set_sat(c: [f64; 3], s: f64) -> [f64; 3] {
    let mut order = [0_usize, 1, 2];
    order.sort_by(|&a, &b| c[a].total_cmp(&c[b]));
    let [lo, mid, hi] = order;
    let mut out = [0.0; 3];
    if c[hi] > c[lo] {
        out[mid] = ((c[mid] - c[lo]) * s) / (c[hi] - c[lo]);
        out[hi] = s;
    }
    out[lo] = 0.0;
    out
}

/// Applies a separable W3C Compositing 1 §10.1 channel function to RGB triples.
fn map_channels(cb: [f64; 3], cs: [f64; 3], f: impl Fn(f64, f64) -> f64) -> [f64; 3] {
    [
        f(cb[0], cs[0]).clamp(0.0, 1.0),
        f(cb[1], cs[1]).clamp(0.0, 1.0),
        f(cb[2], cs[2]).clamp(0.0, 1.0),
    ]
}

/// Evaluates the W3C Compositing 1 §10 blend function `B(Cb, Cs)` on straight
/// sRGB triples in `f64`.
pub(super) fn blend_rgb(mode: BlendMode, cb: [f64; 3], cs: [f64; 3]) -> [f64; 3] {
    let cb = cb.map(|v| v.clamp(0.0, 1.0));
    let cs = cs.map(|v| v.clamp(0.0, 1.0));
    match mode {
        BlendMode::Normal => cs,
        BlendMode::Multiply => map_channels(cb, cs, |b, s| b * s),
        BlendMode::Screen => map_channels(cb, cs, |b, s| b + s - b * s),
        BlendMode::Overlay => map_channels(cb, cs, |b, s| hard_light(s, b)),
        BlendMode::Darken => map_channels(cb, cs, f64::min),
        BlendMode::Lighten => map_channels(cb, cs, f64::max),
        BlendMode::ColorDodge => map_channels(cb, cs, |b, s| {
            if b == 0.0 {
                0.0
            } else if s == 1.0 {
                1.0
            } else {
                (b / (1.0 - s)).min(1.0)
            }
        }),
        BlendMode::ColorBurn => map_channels(cb, cs, |b, s| {
            if b == 1.0 {
                1.0
            } else if s == 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - b) / s).min(1.0)
            }
        }),
        BlendMode::HardLight => map_channels(cb, cs, hard_light),
        BlendMode::SoftLight => map_channels(cb, cs, soft_light),
        BlendMode::Difference => map_channels(cb, cs, |b, s| (b - s).abs()),
        BlendMode::Exclusion => map_channels(cb, cs, |b, s| b + s - 2.0 * b * s),
        BlendMode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        BlendMode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        BlendMode::Color => set_lum(cs, lum(cb)),
        BlendMode::Luminosity => set_lum(cb, lum(cs)),
        other => unreachable!("unsupported BlendMode variant in W3C oracle: {other:?}"),
    }
}

/// Evaluates W3C Compositing 1 §9.1 Porter–Duff `source-over` blending on
/// premultiplied sRGB `[r, g, b, a]` tuples in `f64`:
///
/// - `ao = as + ab * (1 - as)`
/// - `co_premul = (1 - ab) * as * cs + (1 - as) * ab * cb + as * ab * B(cb, cs)`
pub(super) fn composite_srgb_premul(
    mode: BlendMode,
    backdrop: [f64; 4],
    source: [f64; 4],
) -> [f64; 4] {
    let ab = backdrop[3].clamp(0.0, 1.0);
    let as_ = source[3].clamp(0.0, 1.0);
    let pb = [
        backdrop[0].clamp(0.0, ab),
        backdrop[1].clamp(0.0, ab),
        backdrop[2].clamp(0.0, ab),
    ];
    let ps = [
        source[0].clamp(0.0, as_),
        source[1].clamp(0.0, as_),
        source[2].clamp(0.0, as_),
    ];

    if as_ == 0.0 {
        return [pb[0], pb[1], pb[2], ab];
    }
    if ab == 0.0 {
        return [ps[0], ps[1], ps[2], as_];
    }

    let ao = (as_ + ab * (1.0 - as_)).clamp(0.0, 1.0);
    let cb = [
        (pb[0] / ab).clamp(0.0, 1.0),
        (pb[1] / ab).clamp(0.0, 1.0),
        (pb[2] / ab).clamp(0.0, 1.0),
    ];
    let cs = [
        (ps[0] / as_).clamp(0.0, 1.0),
        (ps[1] / as_).clamp(0.0, 1.0),
        (ps[2] / as_).clamp(0.0, 1.0),
    ];
    let blended = blend_rgb(mode, cb, cs);
    let mut out = [0.0; 4];
    for i in 0..3 {
        let co = (1.0 - ab) * as_ * cs[i] + (1.0 - as_) * ab * cb[i] + as_ * ab * blended[i];
        out[i] = co.clamp(0.0, ao);
    }
    out[3] = ao;
    out
}

/// Converts a straight sRGB [`Color`] with extra group `opacity` to
/// premultiplied encoded sRGB `[f64; 4]`.
pub(super) fn premul_srgb(c: Color, opacity: f32) -> [f64; 4] {
    let a = (f64::from(c.a) * f64::from(opacity)).clamp(0.0, 1.0);
    [
        f64::from(c.r).clamp(0.0, 1.0) * a,
        f64::from(c.g).clamp(0.0, 1.0) * a,
        f64::from(c.b).clamp(0.0, 1.0) * a,
        a,
    ]
}

/// Quantises a premultiplied encoded sRGB `[f64; 4]` value to `[u8; 4]` RGBA8.
pub(super) fn quantize_rgba8(rgba: [f64; 4]) -> [u8; 4] {
    rgba.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
}

/// Quantises the expected RGBA8 pixel for compositing `fg` (at `opacity`) over
/// `bg` in gamma-encoded sRGB under `mode`.
pub(super) fn expected_rgba8(mode: BlendMode, bg: Color, fg: Color, opacity: f32) -> [u8; 4] {
    quantize_rgba8(composite_srgb_premul(
        mode,
        premul_srgb(bg, 1.0),
        premul_srgb(fg, opacity),
    ))
}

/// Quantises the expected RGBA8 pixel for compositing `fg` (at `opacity`) over
/// `bg` under `mode`, respecting the backend's compositing `space`:
///
/// - `BlendMode::Normal` follows `space` (`Space::Linear` uses independent
///   IEC 61966-2-1 linear `source-over`; `Space::Encoded` uses encoded sRGB);
/// - all non-normal blend modes always blend in gamma-encoded sRGB per W3C CSS
///   Compositing 1 §9–11.
pub(super) fn expected_rgba8_in(
    mode: BlendMode,
    bg: Color,
    fg: Color,
    opacity: f32,
    space: Space,
) -> [u8; 4] {
    if matches!(mode, BlendMode::Normal) && space == Space::Linear {
        let ab = f64::from(bg.a).clamp(0.0, 1.0);
        let as_ = (f64::from(fg.a) * f64::from(opacity)).clamp(0.0, 1.0);
        let ao = (as_ + ab * (1.0 - as_)).clamp(0.0, 1.0);
        let ch = |fg_c: f32, bg_c: f32| {
            let s_lin = srgb_to_linear(f64::from(fg_c)) * as_;
            let b_lin = srgb_to_linear(f64::from(bg_c)) * ab;
            let out_lin = (s_lin + b_lin * (1.0 - as_)).clamp(0.0, ao);
            let straight_lin = if ao > 0.0 { out_lin / ao } else { 0.0 };
            let encoded = linear_to_srgb(straight_lin) * ao;
            (encoded.clamp(0.0, 1.0) * 255.0).round() as u8
        };
        return [
            ch(fg.r, bg.r),
            ch(fg.g, bg.g),
            ch(fg.b, bg.b),
            (ao * 255.0).round() as u8,
        ];
    }
    expected_rgba8(mode, bg, fg, opacity)
}

/// Computes the expected RGBA8 pixel for an isolated group containing
/// translucent `trans_bg` and `fg` (blended under `mode`), then composited
/// `source-over` onto opaque `outer_bg` in `space`.
pub(super) fn expected_isolated_over_opaque(
    mode: BlendMode,
    outer_bg: Color,
    trans_bg: Color,
    fg: Color,
    space: Space,
) -> [u8; 4] {
    if matches!(mode, BlendMode::Normal) && space == Space::Linear {
        let sa = f64::from(fg.a).clamp(0.0, 1.0);
        let ba = f64::from(trans_bg.a).clamp(0.0, 1.0);
        let out_a = (sa + ba * (1.0 - sa)).clamp(0.0, 1.0);
        let ch = |fc: f32, bc: f32, oc: f32| {
            let s = srgb_to_linear(f64::from(fc)) * sa;
            let b = srgb_to_linear(f64::from(bc)) * ba;
            let group = s + b * (1.0 - sa);
            let outer = srgb_to_linear(f64::from(oc));
            let final_lin = (group + outer * (1.0 - out_a)).clamp(0.0, 1.0);
            (linear_to_srgb(final_lin) * 255.0).round() as u8
        };
        return [
            ch(fg.r, trans_bg.r, outer_bg.r),
            ch(fg.g, trans_bg.g, outer_bg.g),
            ch(fg.b, trans_bg.b, outer_bg.b),
            255,
        ];
    }

    let blended = composite_srgb_premul(mode, premul_srgb(trans_bg, 1.0), premul_srgb(fg, 1.0));
    if space == Space::Linear {
        // The isolated surface holds encoded sRGB premultiplied `blended`,
        // which wgpu stores in `Rgba8UnormSrgb` (decoded to linear when
        // compositing onto `outer_bg`).
        let ga = blended[3].clamp(0.0, 1.0);
        let outer = [
            f64::from(outer_bg.r),
            f64::from(outer_bg.g),
            f64::from(outer_bg.b),
        ];
        let ch = |i: usize| {
            let straight = if ga > 0.0 {
                (blended[i] / ga).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let g_lin = srgb_to_linear(straight) * ga;
            let o_lin = srgb_to_linear(outer[i]);
            let final_lin = (g_lin + o_lin * (1.0 - ga)).clamp(0.0, 1.0);
            (linear_to_srgb(final_lin) * 255.0).round() as u8
        };
        [ch(0), ch(1), ch(2), 255]
    } else {
        quantize_rgba8(composite_srgb_premul(
            BlendMode::Normal,
            premul_srgb(outer_bg, 1.0),
            blended,
        ))
    }
}
