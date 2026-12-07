//! CPU-baked 1D piecewise-linear gradient ramps for GPU rendering.
//!
//! All 15 CSS Color 4 interpolation spaces, missing components, polar hue
//! methods, Oklab ray-trace gamut mapping, and transition hints are evaluated
//! on the CPU here into contiguous premultiplied segments in the resolved
//! gradient's storage encoding ([`Encoding::Linear`](super::Encoding::Linear)
//! for gamma-correct targets, or [`Encoding::Srgb`](super::Encoding::Srgb)
//! under `iced/web-colors`). The GPU shader then only evaluates and
//! analytically integrates piecewise-linear segments — zero colour-space math
//! on the GPU.

use std::sync::{Arc, OnceLock};

use crate::color::{self, Decoder};

use super::field::Field;
use super::resolve::{Resolved, Segment};

/// Maximum recursive midpoint subdivision depth per resolved segment.
const MAX_DEPTH: u32 = 10;

/// Soft cap on adaptive subdivisions when a gradient has thousands of stops.
const ADAPTIVE_CAP: usize = 8_192;

/// Exact `f64` geometry of a resolved gradient in gradient-box coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BakedGeometry {
    /// Linear gradient: `t = (p - start) · direction`.
    Linear {
        /// Line start (`0%`) in box coordinates.
        start: [f64; 2],
        /// Unit direction `(sin A, -cos A)`.
        direction: [f64; 2],
    },
    /// Radial gradient: `t = hypot(dx, dy * ratio)`.
    Radial {
        /// Centre in box coordinates.
        centre: [f64; 2],
        /// Ending shape aspect `rx / ry`.
        ratio: f64,
    },
    /// Zero-width radial ellipse: `t = |p.x - centre_x|`.
    ZeroWidth {
        /// Centre X in box coordinates.
        centre_x: f64,
    },
    /// Constant colour everywhere.
    Solid,
    /// Conic gradient: clockwise angle from up, minus `from`, in `[0, 360)`.
    Conic {
        /// Centre in box coordinates.
        centre: [f64; 2],
        /// Starting angle in degrees (`0..360`).
        from: f64,
    },
}

/// One piecewise-linear segment of a CPU-baked premultiplied ramp in the
/// resolved gradient's storage encoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakedSegment {
    /// Start position on the CSS gradient line (`f64`, measured from `0%`).
    pub start: f64,
    /// End position on the CSS gradient line (`end > start`).
    pub end: f64,
    /// Premultiplied colour at `start` (in the resolved gradient's storage encoding).
    pub c0: [f32; 4],
    /// Premultiplied colour at `end` (in the resolved gradient's storage encoding).
    pub c1: [f32; 4],
    /// Cumulative integral `∫ c(u) du` over all preceding segments (`0..k`).
    pub prefix: [f64; 4],
}

/// A resolved gradient baked on the CPU into premultiplied piecewise-linear
/// segments in its storage encoding, ready for the static GPU gradient shader.
#[derive(Debug, Clone, PartialEq)]
pub struct BakedRamp {
    /// Exact `f64` geometry in box coordinates.
    pub geometry: BakedGeometry,
    /// Whether the gradient box is empty (nothing painted).
    pub empty: bool,
    /// Constant premultiplied colour when the whole gradient is solid.
    pub solid: Option<[f32; 4]>,
    /// Premultiplied colour before `first`.
    pub before: [f32; 4],
    /// Premultiplied colour at and after `last`.
    pub after: [f32; 4],
    /// First stop position on the CSS gradient line (`f64`).
    pub first: f64,
    /// Last stop position on the CSS gradient line (`f64`).
    pub last: f64,
    /// Repeating period `(first, length)` in `f64`, when repeating.
    pub period: Option<(f64, f64)>,
    /// Exact `f64` average premultiplied colour over one period.
    pub period_avg: [f32; 4],
    /// Contiguous positive-length segments covering `[first, last]`.
    pub segments: Vec<BakedSegment>,
}

/// Lazy cache attached to [`Resolved`], transparent to [`PartialEq`].
#[derive(Debug, Clone, Default)]
pub(crate) struct BakedCache(Arc<OnceLock<Arc<BakedRamp>>>);

impl PartialEq for BakedCache {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl BakedCache {
    pub(crate) fn get_or_init(&self, init: impl FnOnce() -> BakedRamp) -> &Arc<BakedRamp> {
        self.0.get_or_init(|| Arc::new(init()))
    }
}

fn ease_f64(p: f64, exponent: f32) -> f64 {
    if exponent == 1.0 {
        p
    } else if exponent == 0.0 {
        if p > 0.0 { 1.0 } else { 0.0 }
    } else if exponent == f32::INFINITY {
        if p < 1.0 { 0.0 } else { 1.0 }
    } else if p <= 0.0 {
        0.0
    } else if p >= 1.0 {
        1.0
    } else {
        p.powf(f64::from(exponent))
    }
}

fn decode_at(seg: &Segment, origin: f64, pair_len: f64, u: f64, decoder: &Decoder) -> [f32; 4] {
    if seg.constant {
        return decoder.decode(seg.c0);
    }
    let p = if pair_len > 0.0 {
        ((u - origin) / pair_len).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let factor = ease_f64(p, seg.hint);
    let mix = |a: f32, b: f32| (f64::from(a) + (f64::from(b) - f64::from(a)) * factor) as f32;
    decoder.decode([
        mix(seg.c0[0], seg.c1[0]),
        mix(seg.c0[1], seg.c1[1]),
        mix(seg.c0[2], seg.c1[2]),
        mix(seg.c0[3], seg.c1[3]),
    ])
}

fn lerp4(a: [f32; 4], b: [f32; 4], f: f32) -> [f32; 4] {
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
        a[3] + (b[3] - a[3]) * f,
    ]
}

/// Checks whether a piecewise-linear approximation stays within `< 0.03`
/// stored sRGB LSB (and `< 1/4096` linear-light error when `encoded` is
/// `false`) on every channel.
fn within_tolerance(approx: [f32; 4], exact: [f32; 4], encoded: bool) -> bool {
    if (approx[3] - exact[3]).abs() > 0.03 / 255.0 {
        return false;
    }
    for ch in 0..3 {
        if encoded {
            if (approx[ch] - exact[ch]).abs() > 0.03 / 255.0 {
                return false;
            }
        } else {
            if (approx[ch] - exact[ch]).abs() > 1.0 / 4096.0 {
                return false;
            }
            let ea = color::encode_srgb(approx[ch].clamp(0.0, 1.0));
            let eb = color::encode_srgb(exact[ch].clamp(0.0, 1.0));
            if (ea - eb).abs() > 0.03 / 255.0 {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn subdivide(
    seg: &Segment,
    origin: f64,
    pair_len: f64,
    decoder: &Decoder,
    t0: f64,
    t1: f64,
    c0: [f32; 4],
    c1: [f32; 4],
    depth: u32,
    allow_split: bool,
    out: &mut Vec<BakedSegment>,
) {
    let tm = f64::midpoint(t0, t1);
    let can_split = allow_split && depth < MAX_DEPTH && tm > t0 && tm < t1;
    if can_split {
        let cm = decode_at(seg, origin, pair_len, tm, decoder);
        let mut ok = within_tolerance(lerp4(c0, c1, 0.5), cm, decoder.encode);
        if ok && depth == 0 {
            // Check quarter points at depth 0 so symmetric S-curves never slip past.
            let tq1 = f64::midpoint(t0, tm);
            let tq3 = f64::midpoint(tm, t1);
            let cq1 = decode_at(seg, origin, pair_len, tq1, decoder);
            let cq3 = decode_at(seg, origin, pair_len, tq3, decoder);
            ok = within_tolerance(lerp4(c0, c1, 0.25), cq1, decoder.encode)
                && within_tolerance(lerp4(c0, c1, 0.75), cq3, decoder.encode);
        }
        if !ok {
            subdivide(
                seg,
                origin,
                pair_len,
                decoder,
                t0,
                tm,
                c0,
                cm,
                depth + 1,
                true,
                out,
            );
            subdivide(
                seg,
                origin,
                pair_len,
                decoder,
                tm,
                t1,
                cm,
                c1,
                depth + 1,
                true,
                out,
            );
            return;
        }
    }
    out.push(BakedSegment {
        start: t0,
        end: t1,
        c0,
        c1,
        prefix: [0.0; 4],
    });
}

fn bake_segments(resolved: &Resolved) -> Vec<BakedSegment> {
    let decoder = &resolved.decoder;
    let mut segments = Vec::with_capacity(resolved.segments.len() * 4);
    for (idx, (seg, &[start, end, origin, pair_len])) in resolved
        .segments
        .iter()
        .zip(&resolved.exact.positions)
        .enumerate()
    {
        if !(end > start && start.is_finite() && end.is_finite()) {
            continue;
        }
        if seg.constant {
            let c = decoder.decode(seg.c0);
            segments.push(BakedSegment {
                start,
                end,
                c0: c,
                c1: c,
                prefix: [0.0; 4],
            });
            continue;
        }
        // Step-function limits at hint H = 0 (exponent 0) and H = 1 (exponent +∞).
        if seg.hint == 0.0 {
            let c = decoder.decode(seg.c1);
            segments.push(BakedSegment {
                start,
                end,
                c0: c,
                c1: c,
                prefix: [0.0; 4],
            });
            continue;
        }
        if seg.hint == f32::INFINITY {
            let c = decoder.decode(seg.c0);
            segments.push(BakedSegment {
                start,
                end,
                c0: c,
                c1: c,
                prefix: [0.0; 4],
            });
            continue;
        }
        let c0 = decode_at(seg, origin, pair_len, start, decoder);
        let c1 = decode_at(seg, origin, pair_len, end, decoder);
        let remaining = resolved.segments.len().saturating_sub(idx);
        let allow_split = segments.len() + remaining < ADAPTIVE_CAP;
        subdivide(
            seg,
            origin,
            pair_len,
            decoder,
            start,
            end,
            c0,
            c1,
            0,
            allow_split,
            &mut segments,
        );
    }
    segments
}

pub(crate) fn bake(resolved: &Resolved) -> BakedRamp {
    let geometry = match resolved.field {
        Field::Linear { .. } => BakedGeometry::Linear {
            start: resolved.exact.start,
            direction: resolved.exact.direction,
        },
        Field::Radial { .. } | Field::RadialWindow { .. } => BakedGeometry::Radial {
            centre: resolved.exact.start,
            ratio: resolved.exact.radial_ratio,
        },
        Field::ZeroWidth { .. } => BakedGeometry::ZeroWidth {
            centre_x: resolved.exact.start[0],
        },
        Field::Solid => BakedGeometry::Solid,
        Field::Conic { from, .. } => BakedGeometry::Conic {
            centre: resolved.exact.start,
            from: f64::from(from),
        },
    };

    let before = resolved.before;
    let after = resolved.after;
    let solid = resolved.solid;

    if resolved.empty || solid.is_some() {
        let fill = solid.unwrap_or([0.0; 4]);
        return BakedRamp {
            geometry: if resolved.empty {
                BakedGeometry::Solid
            } else {
                geometry
            },
            empty: resolved.empty,
            solid: Some(fill),
            before: fill,
            after: fill,
            first: 0.0,
            last: 0.0,
            period: None,
            period_avg: fill,
            segments: Vec::new(),
        };
    }

    let mut segments = bake_segments(resolved);

    // Compute exact f64 cumulative prefix integrals.
    let mut running = [0.0_f64; 4];
    for seg in &mut segments {
        seg.prefix = running;
        let len = seg.end - seg.start;
        for (ch, slot) in running.iter_mut().enumerate() {
            *slot += len * 0.5 * (f64::from(seg.c0[ch]) + f64::from(seg.c1[ch]));
        }
    }

    let (first, last) = if let (Some(f), Some(l)) = (segments.first(), segments.last()) {
        (f.start, l.end)
    } else {
        // Single hard stop (all stops at one position): `before` for t < pos, `after` for t >= pos.
        let at = resolved
            .exact
            .positions
            .first()
            .map_or(resolved.origin_t, |p| p[0]);
        (at, at)
    };

    let period = resolved
        .exact
        .period
        .filter(|&(_, len)| len > 0.0 && len.is_finite());
    let period_avg = match period {
        Some((_, len)) => {
            let inv = 1.0 / len;
            running.map(|v| (v * inv) as f32)
        }
        None => after,
    };

    BakedRamp {
        geometry,
        empty: false,
        solid: None,
        before,
        after,
        first,
        last,
        period,
        period_avg,
        segments,
    }
}

#[cfg(test)]
mod tests {
    use iced_core::{Color, Size};

    use crate::color::{
        ColorSpace, Component, HueMethod, Interpolation, PolarSpace, RectangularSpace, StopColor,
    };
    use crate::gradient::{Gradient, LineOffset, Side};

    use super::BakedRamp;

    fn sample_baked(ramp: &BakedRamp, t: f64) -> [f32; 4] {
        if let Some(solid) = ramp.solid {
            return solid;
        }
        if t < ramp.first {
            return ramp.before;
        }
        if t >= ramp.last {
            return ramp.after;
        }
        let idx = ramp
            .segments
            .partition_point(|s| t >= s.end)
            .min(ramp.segments.len() - 1);
        let s = &ramp.segments[idx];
        let f = ((t - s.start) / (s.end - s.start)).clamp(0.0, 1.0) as f32;
        [
            s.c0[0] + (s.c1[0] - s.c0[0]) * f,
            s.c0[1] + (s.c1[1] - s.c0[1]) * f,
            s.c0[2] + (s.c1[2] - s.c0[2]) * f,
            s.c0[3] + (s.c1[3] - s.c0[3]) * f,
        ]
    }

    #[test]
    fn baked_ramp_matches_all_15_css_color_4_spaces_within_half_lsb() {
        use RectangularSpace as R;
        let spaces = [
            Interpolation::Rectangular(R::Srgb),
            Interpolation::Rectangular(R::SrgbLinear),
            Interpolation::Rectangular(R::DisplayP3),
            Interpolation::Rectangular(R::DisplayP3Linear),
            Interpolation::Rectangular(R::A98Rgb),
            Interpolation::Rectangular(R::ProphotoRgb),
            Interpolation::Rectangular(R::Rec2020),
            Interpolation::Rectangular(R::Lab),
            Interpolation::Rectangular(R::Oklab),
            Interpolation::Rectangular(R::XyzD50),
            Interpolation::Rectangular(R::XyzD65),
            Interpolation::Polar(PolarSpace::Hsl, HueMethod::Shorter),
            Interpolation::Polar(PolarSpace::Hwb, HueMethod::Longer),
            Interpolation::Polar(PolarSpace::Lch, HueMethod::Increasing),
            Interpolation::Polar(PolarSpace::Oklch, HueMethod::Longer),
        ];
        let p3_cyan = StopColor::new(
            ColorSpace::DisplayP3,
            [0.0, 0.95, 1.0].map(Component::Value),
            Component::Value(0.8),
        )
        .unwrap();
        let oklch_vivid = StopColor::new(
            ColorSpace::Oklch,
            [0.72, 0.28, 145.0].map(Component::Value),
            Component::Value(1.0),
        )
        .unwrap();

        for encoding in [
            crate::gradient::Encoding::Linear,
            crate::gradient::Encoding::Srgb,
        ] {
            for interp in spaces {
                let g = Gradient::linear(Side::Right)
                    .stop_at(oklch_vivid, LineOffset::fraction(0.0))
                    .hint(LineOffset::fraction(0.2))
                    .stop_at(p3_cyan, LineOffset::fraction(0.5))
                    .stop_at(
                        Color::from_rgba(0.1, 0.05, 0.4, 0.5),
                        LineOffset::fraction(0.5),
                    )
                    .stop_at(Color::from_rgb(0.95, 0.8, 0.1), LineOffset::fraction(1.0))
                    .with_interpolation(interp);
                let resolved = g.resolve_for(Size::new(200.0, 40.0), encoding).unwrap();
                let ramp = resolved.baked_ramp();
                assert_ne!(ramp.segments.len(), 0);
                assert!(
                    ramp.segments.len() < 2048,
                    "compact ramp for {encoding:?} {interp:?}: {}",
                    ramp.segments.len()
                );

                for step in 0..=400 {
                    let u = f64::from(step) * 0.5;
                    if (u - 100.0).abs() < 1e-6 {
                        continue; // hard stop discontinuity
                    }
                    let got = sample_baked(ramp, u);
                    let want = resolved.sample((u - resolved.origin_t()) as f32);
                    for ch in 0..3 {
                        let to_level = |v: f32| match encoding {
                            crate::gradient::Encoding::Linear => {
                                crate::color::encode_srgb(v.clamp(0.0, 1.0)) * 255.0
                            }
                            crate::gradient::Encoding::Srgb => v.clamp(0.0, 1.0) * 255.0,
                        };
                        let e_got = to_level(got[ch]);
                        let e_want = to_level(want[ch]);
                        assert!(
                            (e_got - e_want).abs() <= 0.5,
                            "{encoding:?} {interp:?} u={u} ch={ch}: got {e_got:.3} vs want {e_want:.3}"
                        );
                    }
                    assert!(
                        (got[3] - want[3]).abs() * 255.0 <= 0.5,
                        "{encoding:?} {interp:?} u={u} alpha: {} vs {}",
                        got[3],
                        want[3]
                    );
                }
            }
        }
    }

    #[test]
    fn baked_ramp_respects_srgb_encoding_for_solid_and_translucent_stops() {
        let gray = Color::from_rgb8(128, 128, 128);
        let solid_srgb = Gradient::linear(Side::Right)
            .stop(gray)
            .resolve_for(Size::new(10.0, 10.0), crate::gradient::Encoding::Srgb)
            .unwrap();
        let ramp = solid_srgb.baked_ramp();
        let expected = 128.0 / 255.0;
        let fill = sample_baked(ramp, 5.0);
        assert_eq!(ramp.before, fill);
        assert_eq!(ramp.after, fill);
        for (ch, &val) in fill[..3].iter().enumerate() {
            assert!(
                (val - expected).abs() < 1e-6,
                "sRGB solid gray channel {ch}: got {val} (expected {expected})",
            );
        }
        assert_eq!(fill[3], 1.0);

        let translucent = Gradient::linear(Side::Right)
            .stop(Color::from_rgba8(128, 64, 255, 0.5))
            .stop(Color::from_rgba8(200, 128, 32, 0.75))
            .resolve_for(Size::new(100.0, 10.0), crate::gradient::Encoding::Srgb)
            .unwrap();
        let ramp = translucent.baked_ramp();
        for step in 0..=100 {
            let u = f64::from(step);
            let got = sample_baked(ramp, u);
            let want = translucent.sample((u - translucent.origin_t()) as f32);
            for ch in 0..4 {
                assert!(
                    (got[ch] - want[ch]).abs() * 255.0 <= 0.05,
                    "u={u} ch={ch}: got {} vs want {}",
                    got[ch],
                    want[ch]
                );
            }
        }
    }

    #[test]
    fn baked_ramp_preserves_single_hard_stop_and_step_hints() {
        let hard = Gradient::linear(Side::Right)
            .stop_at(Color::from_rgb(1.0, 0.0, 0.0), LineOffset::fraction(0.5))
            .stop_at(Color::from_rgb(0.0, 0.0, 1.0), LineOffset::fraction(0.5))
            .resolve(Size::new(100.0, 10.0))
            .unwrap();
        let ramp = hard.baked_ramp();
        assert_eq!(ramp.segments.len(), 0);
        assert_eq!(ramp.first, 50.0);
        assert_eq!(ramp.last, 50.0);
        assert_eq!(sample_baked(ramp, 49.9), ramp.before);
        assert_eq!(sample_baked(ramp, 50.0), ramp.after);

        let h0 = Gradient::linear(Side::Right)
            .stop_at(Color::BLACK, LineOffset::fraction(0.0))
            .hint(LineOffset::fraction(0.0))
            .stop_at(Color::WHITE, LineOffset::fraction(1.0))
            .resolve(Size::new(100.0, 10.0))
            .unwrap();
        let r0 = h0.baked_ramp();
        assert_eq!(r0.segments.len(), 1);
        assert_eq!(r0.segments[0].c0, [1.0; 4]);
    }
}
