//! Independent, from-first-principles geometric `f64` coverage oracle for
//! decorative strokes ([`DecorationPaint`]).
//!
//! Uses **zero** imports from `iced_animate::__internal`: all device-space
//! geometry, style defaults, cap geometry, sinusoidal closest-point distance,
//! IEC 61966-2-1 sRGB transfer, and `source-over` compositing are computed
//! independently in `f64` from the public [`DecorationLine`] specification.
//!
//! Coverage over each device pixel cell `[px, px + 1] × [py, py + 1]` is
//! integrated geometrically:
//! - Axis-aligned rectangular strokes (`Solid` / `Double` / `Dashed` with
//!   `Butt`/`Square` caps, `Dotted` with `Square` caps, and straight interior
//!   pixels of axis-aligned `Round`-capped strokes) use exact 2D box-overlap
//!   area intersection, giving exact hairline energy conservation down to
//!   arbitrarily thin strokes.
//! - Curved and diagonal strokes (`Round` caps, `Dotted` disks, diagonal
//!   orientations, and `Wavy` sinusoids with all caps) use stratified 2D
//!   subpixel supersampling over `[px, px + 1] × [py, py + 1]`, testing exact
//!   geometric point-in-shape membership (with independent dense sampling +
//!   golden-section refinement for sinusoidal distance).

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2, TAU};

use iced::{Color, Size, Vector};
use iced_texture_cache::{
    DashPattern, DecorationLine, DecorationPaint, DecorationStyle, StrokeCap, Wave,
};
use luminate_testkit::space::Space;

/// Golden ratio reciprocal `(sqrt(5) - 1) / 2` for golden-section refinement.
const INV_PHI: f64 = 0.618_033_988_749_894_9;

/// Half-diagonal of a `1 × 1` device pixel cell (`sqrt(2) / 2`, padded slightly).
const PIXEL_HALF_DIAG: f64 = FRAC_1_SQRT_2 + 1e-6;

/// IEC 61966-2-1 sRGB decode (encoded `[0, 1]` -> linear `[0, 1]`).
fn srgb_to_linear(e: f64) -> f64 {
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// IEC 61966-2-1 sRGB encode (linear `[0, 1]` -> encoded `[0, 1]`).
fn linear_to_srgb(l: f64) -> f64 {
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// Quantises a normalised `[0, 1]` channel to `0..=255` with nearest-integer
/// rounding.
fn to_u8(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Independent `f64` premultiplied `source-over` compositing of `src` at
/// effective `alpha` over opaque `bg` in `space`.
fn composite_over(src: Color, alpha: f64, bg: Color, space: Space) -> [u8; 4] {
    let blend = |s: f32, d: f32| -> u8 {
        let s64 = f64::from(s).clamp(0.0, 1.0);
        let d64 = f64::from(d).clamp(0.0, 1.0);
        let out = match space {
            Space::Encoded => s64 * alpha + d64 * (1.0 - alpha),
            Space::Linear => {
                let sl = srgb_to_linear(s64);
                let dl = srgb_to_linear(d64);
                linear_to_srgb((sl * alpha + dl * (1.0 - alpha)).clamp(0.0, 1.0))
            }
        };
        to_u8(out)
    };
    [
        blend(src.r, bg.r),
        blend(src.g, bg.g),
        blend(src.b, bg.b),
        255,
    ]
}

fn sanitise_non_negative(v: f32) -> f64 {
    if v.is_finite() && v > 0.0 {
        f64::from(v)
    } else {
        0.0
    }
}

fn sanitise_signed(v: f32) -> f64 {
    if v.is_finite() { f64::from(v) } else { 0.0 }
}

/// Exact 1D interval overlap length between `[a0, a1]` and `[b0, b1]`.
fn overlap_1d(a0: f64, a1: f64, b0: f64, b1: f64) -> f64 {
    (a1.min(b1) - a0.max(b0)).max(0.0)
}

/// Exact 1D union measure of (possibly overlapping) intervals intersected with
/// `[lo, hi]`.
fn union_measure_1d(intervals: &mut Vec<(f64, f64)>, lo: f64, hi: f64) -> f64 {
    if hi <= lo || intervals.is_empty() {
        return 0.0;
    }
    intervals.retain_mut(|(start, end)| {
        *start = start.max(lo);
        *end = end.min(hi);
        *end > *start
    });
    if intervals.is_empty() {
        return 0.0;
    }
    intervals.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
    let mut total = 0.0;
    let (mut cur_lo, mut cur_hi) = intervals[0];
    for &(seg_lo, seg_hi) in &intervals[1..] {
        if seg_lo <= cur_hi {
            cur_hi = cur_hi.max(seg_hi);
        } else {
            total += cur_hi - cur_lo;
            cur_lo = seg_lo;
            cur_hi = seg_hi;
        }
    }
    total + (cur_hi - cur_lo)
}

#[derive(Clone, Copy)]
struct WavyParams {
    amp: f64,
    lam: f64,
    omega: f64,
    phase_rad: f64,
    max_speed: f64,
}

enum GeomStyle {
    Solid,
    Double {
        sep: f64,
    },
    Dotted {
        pitch: f64,
        offset: f64,
    },
    Dashed {
        pairs: Vec<(f64, f64)>,
        period: f64,
        on_sum: f64,
        offset: f64,
    },
    Wavy(WavyParams),
}

fn build_geom_style(
    line: &DecorationLine,
    cap: StrokeCap,
    thickness_dev: f64,
    scale64: f64,
) -> Option<GeomStyle> {
    let style = match line.style() {
        DecorationStyle::Double { gap } => {
            let g_dev = gap.map_or(thickness_dev, |v| sanitise_non_negative(v) * scale64);
            GeomStyle::Double {
                sep: f64::midpoint(thickness_dev, g_dev),
            }
        }
        DecorationStyle::Dotted { gap, offset } => {
            if cap == StrokeCap::Butt {
                return None;
            }
            let g_dev = gap.map_or(thickness_dev, |v| sanitise_non_negative(v) * scale64);
            let pitch = thickness_dev + g_dev;
            if pitch.is_finite() && pitch > 0.0 {
                GeomStyle::Dotted {
                    pitch,
                    offset: sanitise_signed(*offset) * scale64,
                }
            } else {
                GeomStyle::Solid
            }
        }
        DecorationStyle::Dashed { pattern, offset } => {
            let extra = sanitise_signed(*offset);
            let resolved: DashPattern = match pattern {
                Some(p) => p.clone(),
                None => DashPattern::dashed(3.0 * line.thickness(), 2.0 * line.thickness()),
            };
            if resolved.is_solid() {
                GeomStyle::Solid
            } else {
                let segs = resolved.segments();
                let expanded: Vec<f64> = if segs.len() % 2 == 1 {
                    segs.iter()
                        .chain(segs.iter())
                        .map(|&v| f64::from(v) * scale64)
                        .collect()
                } else {
                    segs.iter().map(|&v| f64::from(v) * scale64).collect()
                };
                let period: f64 = expanded.iter().sum();
                if period.is_finite() && period > 0.0 {
                    let pairs: Vec<(f64, f64)> = expanded
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&[on, off]| (on, off))
                        .collect();
                    let on_sum: f64 = pairs.iter().map(|&(on, _)| on).sum();
                    let total_off = (sanitise_signed(resolved.offset()) + extra) * scale64;
                    GeomStyle::Dashed {
                        pairs,
                        period,
                        on_sum,
                        offset: total_off,
                    }
                } else {
                    GeomStyle::Solid
                }
            }
        }
        DecorationStyle::Wavy { wave } => {
            let w = wave.unwrap_or_else(|| Wave::for_thickness(line.thickness()));
            let amp = sanitise_non_negative(w.amplitude()) * scale64;
            let lam = sanitise_non_negative(w.wavelength()) * scale64;
            if amp.is_finite() && lam.is_finite() && amp > 0.0 && lam > 0.0 {
                let omega = TAU / lam;
                let phase_rad = sanitise_signed(w.phase()).rem_euclid(1.0) * TAU;
                let max_speed = 1.0_f64.hypot(amp * omega);
                GeomStyle::Wavy(WavyParams {
                    amp,
                    lam,
                    omega,
                    phase_rad,
                    max_speed,
                })
            } else {
                GeomStyle::Solid
            }
        }
        _ => GeomStyle::Solid,
    };
    Some(style)
}

struct GeomStroke {
    sx: f64,
    sy: f64,
    ux: f64,
    uy: f64,
    nx: f64,
    ny: f64,
    len: f64,
    t: f64,
    half_t: f64,
    cap: StrokeCap,
    clip_ends: bool,
    style: GeomStyle,
    axis_aligned: bool,
}

impl GeomStroke {
    fn build(paint: &DecorationPaint, scale: f32, translation: Vector) -> Option<Self> {
        let line = paint.line();
        let scale64 = f64::from(scale);
        let start = paint.start();
        let end = paint.end();
        let opacity = paint.opacity();

        if line.is_invisible()
            || !opacity.is_finite()
            || opacity <= 0.0
            || !scale64.is_finite()
            || scale64 <= 0.0
            || !start.x.is_finite()
            || !start.y.is_finite()
            || !end.x.is_finite()
            || !end.y.is_finite()
            || !translation.x.is_finite()
            || !translation.y.is_finite()
        {
            return None;
        }

        // Cancel large scroll translations in f64 before multiplying by scale.
        let sx = (f64::from(start.x) + f64::from(translation.x)) * scale64;
        let sy = (f64::from(start.y) + f64::from(translation.y)) * scale64;
        let dx = (f64::from(end.x) - f64::from(start.x)) * scale64;
        let dy = (f64::from(end.y) - f64::from(start.y)) * scale64;
        let len = dx.hypot(dy);
        if !(sx.is_finite() && sy.is_finite() && len.is_finite() && len > 0.0) {
            return None;
        }

        let t = sanitise_non_negative(line.thickness()) * scale64;
        let half_t = 0.5 * t;
        if !(half_t.is_finite() && half_t > 0.0) {
            return None;
        }

        let ux = dx / len;
        let uy = dy / len;
        let cap = line.effective_cap();
        let style = build_geom_style(line, cap, t, scale64)?;

        Some(Self {
            sx,
            sy,
            ux,
            uy,
            nx: -uy,
            ny: ux,
            len,
            t,
            half_t,
            cap,
            clip_ends: line.clip_ends(),
            style,
            axis_aligned: ux.abs() < 1e-12 || uy.abs() < 1e-12,
        })
    }

    #[inline]
    fn to_local(&self, gx: f64, gy: f64) -> (f64, f64) {
        let rx = gx - self.sx;
        let ry = gy - self.sy;
        (rx * self.ux + ry * self.uy, rx * self.nx + ry * self.ny)
    }

    fn pixel_bounds(&self, size: Size<u32>) -> [u32; 4] {
        let perp = match &self.style {
            GeomStyle::Solid | GeomStyle::Dotted { .. } | GeomStyle::Dashed { .. } => self.half_t,
            GeomStyle::Double { sep } => sep + self.half_t,
            GeomStyle::Wavy(wave) => wave.amp + self.half_t * SQRT_2,
        };
        let cap_ext = if self.clip_ends {
            0.0
        } else if matches!(self.style, GeomStyle::Wavy(_)) {
            self.half_t * SQRT_2
        } else {
            self.half_t
        };

        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        for s in [-cap_ext, self.len + cap_ext] {
            for d in [-perp, perp] {
                let gx = self.sx + self.ux * s + self.nx * d;
                let gy = self.sy + self.uy * s + self.ny * d;
                min_x = min_x.min(gx);
                min_y = min_y.min(gy);
                max_x = max_x.max(gx);
                max_y = max_y.max(gy);
            }
        }

        let x0 = (min_x - 2.0).floor().clamp(0.0, f64::from(size.width)) as u32;
        let y0 = (min_y - 2.0).floor().clamp(0.0, f64::from(size.height)) as u32;
        let x1 = (max_x + 2.0).ceil().clamp(0.0, f64::from(size.width)) as u32;
        let y1 = (max_y + 2.0).ceil().clamp(0.0, f64::from(size.height)) as u32;
        [x0, y0, x1, y1]
    }

    fn pixel_coverage(&self, px: u32, py: u32) -> f64 {
        let x0 = f64::from(px);
        let y0 = f64::from(py);

        if self.axis_aligned
            && let Some(exact) = self.exact_axis_aligned_coverage(x0, y0)
        {
            return exact;
        }

        if let GeomStyle::Wavy(wave) = self.style {
            return self.wavy_pixel_coverage(x0, y0, wave);
        }

        let (uc, vc) = self.to_local(x0 + 0.5, y0 + 0.5);
        let max_v = match self.style {
            GeomStyle::Double { sep } => sep + self.half_t,
            _ => self.half_t,
        };
        if vc.abs() > max_v + PIXEL_HALF_DIAG {
            return 0.0;
        }
        let cap_ext = if self.clip_ends { 0.0 } else { self.half_t };
        if uc < -cap_ext - PIXEL_HALF_DIAG || uc > self.len + cap_ext + PIXEL_HALF_DIAG {
            return 0.0;
        }

        let grid: u32 = if self.t < 1.0 {
            (32.0 / self.t).ceil().clamp(32.0, 64.0) as u32
        } else {
            32
        };
        self.supersample_coverage(x0, y0, grid)
    }

    fn exact_axis_aligned_coverage(&self, x0: f64, y0: f64) -> Option<f64> {
        let (ua, va) = self.to_local(x0, y0);
        let (ub, vb) = self.to_local(x0 + 1.0, y0 + 1.0);
        let u_lo = ua.min(ub);
        let u_hi = ua.max(ub);
        let v_lo = va.min(vb);
        let v_hi = va.max(vb);

        let straight_ends = || {
            let ext = if !self.clip_ends && self.cap == StrokeCap::Square {
                self.half_t
            } else {
                0.0
            };
            (-ext, self.len + ext)
        };

        match &self.style {
            GeomStyle::Solid if self.clip_ends || self.cap != StrokeCap::Round => {
                let (s0, s1) = straight_ends();
                Some(
                    overlap_1d(u_lo, u_hi, s0, s1)
                        * overlap_1d(v_lo, v_hi, -self.half_t, self.half_t),
                )
            }
            GeomStyle::Solid if u_lo >= 0.0 && u_hi <= self.len => {
                Some(overlap_1d(v_lo, v_hi, -self.half_t, self.half_t))
            }
            GeomStyle::Double { sep } if self.clip_ends || self.cap != StrokeCap::Round => {
                let (s0, s1) = straight_ends();
                let u_ov = overlap_1d(u_lo, u_hi, s0, s1);
                let v_ov = overlap_1d(v_lo, v_hi, -sep - self.half_t, -sep + self.half_t)
                    + overlap_1d(v_lo, v_hi, sep - self.half_t, sep + self.half_t);
                Some((u_ov * v_ov).min(1.0))
            }
            GeomStyle::Double { sep } if u_lo >= 0.0 && u_hi <= self.len => {
                let v_ov = overlap_1d(v_lo, v_hi, -sep - self.half_t, -sep + self.half_t)
                    + overlap_1d(v_lo, v_hi, sep - self.half_t, sep + self.half_t);
                Some(v_ov.min(1.0))
            }
            GeomStyle::Dotted { pitch, offset } if self.cap == StrokeCap::Square => {
                let v_ov = overlap_1d(v_lo, v_hi, -self.half_t, self.half_t);
                if v_ov <= 0.0 {
                    return Some(0.0);
                }
                let u_ov = self.exact_dotted_square_1d(u_lo, u_hi, *pitch, *offset);
                Some((u_ov * v_ov).min(1.0))
            }
            GeomStyle::Dashed {
                pairs,
                period,
                on_sum,
                offset,
            } if self.cap != StrokeCap::Round => {
                let v_ov = overlap_1d(v_lo, v_hi, -self.half_t, self.half_t);
                if v_ov <= 0.0 {
                    return Some(0.0);
                }
                let u_ov =
                    self.exact_dashed_1d_overlap(u_lo, u_hi, pairs, *period, *on_sum, *offset);
                Some((u_ov * v_ov).min(1.0))
            }
            _ => None,
        }
    }

    fn exact_dotted_square_1d(&self, u_lo: f64, u_hi: f64, pitch: f64, offset: f64) -> f64 {
        let (clip_lo, clip_hi) = if self.clip_ends {
            (u_lo.max(0.0), u_hi.min(self.len))
        } else {
            (u_lo, u_hi)
        };
        if clip_hi <= clip_lo {
            return 0.0;
        }
        let mut intervals = Vec::new();
        if self.clip_ends {
            let k_lo = ((clip_lo - self.half_t + offset) / pitch).floor() as i64 - 1;
            let k_hi = ((clip_hi + self.half_t + offset) / pitch).ceil() as i64 + 1;
            for k in k_lo..=k_hi {
                let dot_u = (k as f64) * pitch - offset;
                intervals.push((dot_u - self.half_t, dot_u + self.half_t));
            }
        } else if self.len <= self.t {
            let mid = 0.5 * self.len;
            intervals.push((mid - self.half_t, mid + self.half_t));
        } else {
            let k_min = (offset / pitch - 1e-4).ceil() as i64;
            let k_max = ((self.len - self.t + offset) / pitch + 1e-4).floor() as i64;
            if k_min <= k_max {
                let k_lo =
                    (((clip_lo - self.half_t) - self.half_t + offset) / pitch).floor() as i64 - 1;
                let k_hi =
                    (((clip_hi + self.half_t) - self.half_t + offset) / pitch).ceil() as i64 + 1;
                for k in k_lo.max(k_min)..=k_hi.min(k_max) {
                    let dot_u = self.half_t + (k as f64) * pitch - offset;
                    intervals.push((dot_u - self.half_t, dot_u + self.half_t));
                }
            }
        }
        union_measure_1d(&mut intervals, clip_lo, clip_hi)
    }

    fn exact_dashed_1d_overlap(
        &self,
        u_lo: f64,
        u_hi: f64,
        pairs: &[(f64, f64)],
        period: f64,
        on_sum: f64,
        offset: f64,
    ) -> f64 {
        let cap_ext = if self.cap == StrokeCap::Square {
            self.half_t
        } else {
            0.0
        };
        let (clip_lo, clip_hi) = if self.clip_ends || self.cap == StrokeCap::Butt {
            (u_lo.max(0.0), u_hi.min(self.len))
        } else {
            (u_lo, u_hi)
        };
        if clip_hi <= clip_lo {
            return 0.0;
        }

        if self.cap == StrokeCap::Butt && (clip_hi - clip_lo) / period > 32.0 {
            let cyc_first = ((clip_lo + offset) / period).floor() as i64;
            let cyc_last = ((clip_hi + offset) / period).floor() as i64;
            let mut total = 0.0;
            if cyc_last > cyc_first + 1 {
                total += ((cyc_last - cyc_first - 1) as f64) * on_sum;
            }
            let partial_cycles: &[i64] = if cyc_first == cyc_last {
                &[cyc_first]
            } else {
                &[cyc_first, cyc_last]
            };
            for &cyc in partial_cycles {
                let mut cursor = (cyc as f64) * period - offset;
                for &(on_len, off_len) in pairs {
                    if on_len > 0.0 {
                        total += overlap_1d(clip_lo, clip_hi, cursor, cursor + on_len);
                    }
                    cursor += on_len + off_len;
                }
            }
            return total.min(clip_hi - clip_lo);
        }

        let search_lo = if self.clip_ends {
            clip_lo - cap_ext
        } else {
            (clip_lo - cap_ext).max(0.0)
        };
        let search_hi = if self.clip_ends {
            clip_hi + cap_ext
        } else {
            (clip_hi + cap_ext).min(self.len)
        };
        if search_hi < search_lo - 1e-9 {
            return 0.0;
        }
        let cyc_lo = ((search_lo + offset) / period).floor() as i64 - 1;
        let cyc_hi = ((search_hi + offset) / period).floor() as i64 + 1;

        let mut intervals = Vec::new();
        for cyc in cyc_lo..=cyc_hi {
            let mut cursor = (cyc as f64) * period - offset;
            for &(on_len, off_len) in pairs {
                let raw_a = cursor;
                let raw_b = cursor + on_len;
                cursor += on_len + off_len;
                if self.clip_ends {
                    if on_len > 0.0 || self.cap == StrokeCap::Square {
                        intervals.push((raw_a - cap_ext, raw_b + cap_ext));
                    }
                } else if on_len == 0.0 {
                    if self.cap == StrokeCap::Square && raw_a >= -1e-4 && raw_a <= self.len + 1e-4 {
                        intervals.push((raw_a - cap_ext, raw_a + cap_ext));
                    }
                } else {
                    let seg_lo = raw_a.max(0.0);
                    let seg_hi = raw_b.min(self.len);
                    if seg_hi > seg_lo {
                        intervals.push((seg_lo - cap_ext, seg_hi + cap_ext));
                    }
                }
            }
        }
        union_measure_1d(&mut intervals, clip_lo, clip_hi)
    }

    fn supersample_coverage(&self, x0: f64, y0: f64, grid: u32) -> f64 {
        let inv_n = 1.0 / f64::from(grid);
        let mut inside = 0_u32;
        for iy in 0..grid {
            let gy = y0 + (f64::from(iy) + 0.5) * inv_n;
            for ix in 0..grid {
                let gx = x0 + (f64::from(ix) + 0.5) * inv_n;
                let (u, v) = self.to_local(gx, gy);
                if self.point_inside(u, v) {
                    inside += 1;
                }
            }
        }
        f64::from(inside) / f64::from(grid * grid)
    }

    fn point_inside(&self, u: f64, v: f64) -> bool {
        if self.clip_ends && (u < 0.0 || u > self.len) {
            return false;
        }
        match &self.style {
            GeomStyle::Solid => {
                point_in_segment(u, v, 0.0, self.len, self.half_t, self.cap, self.clip_ends)
            }
            GeomStyle::Double { sep } => {
                point_in_segment(
                    u,
                    v - sep,
                    0.0,
                    self.len,
                    self.half_t,
                    self.cap,
                    self.clip_ends,
                ) || point_in_segment(
                    u,
                    v + sep,
                    0.0,
                    self.len,
                    self.half_t,
                    self.cap,
                    self.clip_ends,
                )
            }
            GeomStyle::Dotted { pitch, offset } => self.point_in_dotted(u, v, *pitch, *offset),
            GeomStyle::Dashed {
                pairs,
                period,
                offset,
                ..
            } => self.point_in_dashed(u, v, pairs, *period, *offset),
            GeomStyle::Wavy(wave) => self.point_in_wavy(u, v, *wave),
        }
    }

    fn point_in_dotted(&self, u: f64, v: f64, pitch: f64, offset: f64) -> bool {
        if v.abs() > self.half_t {
            return false;
        }
        let in_dot = |dot_u: f64| -> bool {
            point_in_segment(u, v, dot_u, dot_u, self.half_t, self.cap, false)
        };
        if self.clip_ends {
            let k0 = ((u + offset) / pitch).round() as i64;
            for k in (k0 - 1)..=(k0 + 1) {
                if in_dot((k as f64) * pitch - offset) {
                    return true;
                }
            }
            return false;
        }
        if self.len <= self.t {
            return in_dot(0.5 * self.len);
        }
        let k_min = (offset / pitch - 1e-4).ceil() as i64;
        let k_max = ((self.len - self.t + offset) / pitch + 1e-4).floor() as i64;
        if k_min > k_max {
            return false;
        }
        let k0 = ((u - self.half_t + offset) / pitch).round() as i64;
        for k in (k0 - 1).max(k_min)..=(k0 + 1).min(k_max) {
            if in_dot(self.half_t + (k as f64) * pitch - offset) {
                return true;
            }
        }
        false
    }

    fn point_in_dashed(
        &self,
        u: f64,
        v: f64,
        pairs: &[(f64, f64)],
        period: f64,
        offset: f64,
    ) -> bool {
        if v.abs() > self.half_t {
            return false;
        }
        if self.cap == StrokeCap::Butt && (u < 0.0 || u > self.len) {
            return false;
        }
        let cap_ext = if self.cap == StrokeCap::Butt {
            0.0
        } else {
            self.half_t
        };
        let search_lo = if self.clip_ends {
            u - cap_ext
        } else {
            (u - cap_ext).max(0.0)
        };
        let search_hi = if self.clip_ends {
            u + cap_ext
        } else {
            (u + cap_ext).min(self.len)
        };
        if search_hi < search_lo - 1e-9 {
            return false;
        }
        let cyc_lo = ((search_lo + offset) / period).floor() as i64 - 1;
        let cyc_hi = ((search_hi + offset) / period).floor() as i64 + 1;
        for cyc in cyc_lo..=cyc_hi {
            let mut cursor = (cyc as f64) * period - offset;
            for &(on_len, off_len) in pairs {
                let raw_a = cursor;
                let raw_b = cursor + on_len;
                cursor += on_len + off_len;
                if self.clip_ends {
                    if point_in_segment(u, v, raw_a, raw_b, self.half_t, self.cap, false) {
                        return true;
                    }
                } else if on_len == 0.0 {
                    if raw_a >= -1e-4
                        && raw_a <= self.len + 1e-4
                        && point_in_segment(u, v, raw_a, raw_a, self.half_t, self.cap, false)
                    {
                        return true;
                    }
                } else {
                    let seg_lo = raw_a.max(0.0);
                    let seg_hi = raw_b.min(self.len);
                    if seg_hi > seg_lo
                        && point_in_segment(u, v, seg_lo, seg_hi, self.half_t, self.cap, false)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn wavy_pixel_coverage(&self, x0: f64, y0: f64, wave: WavyParams) -> f64 {
        let (uc, vc) = self.to_local(x0 + 0.5, y0 + 0.5);
        let max_v = if self.cap == StrokeCap::Square && !self.clip_ends {
            wave.amp + self.half_t * SQRT_2
        } else {
            wave.amp + self.half_t
        };
        let x_margin = if self.clip_ends {
            0.0
        } else if self.cap == StrokeCap::Square {
            self.half_t * SQRT_2
        } else {
            self.half_t
        };

        if vc.abs() > max_v + PIXEL_HALF_DIAG
            || uc < -x_margin - PIXEL_HALF_DIAG
            || uc > self.len + x_margin + PIXEL_HALF_DIAG
        {
            return 0.0;
        }

        let r_reject = self.half_t + PIXEL_HALF_DIAG;
        let (w_lo, w_hi) = if self.clip_ends {
            (uc - r_reject, uc + r_reject)
        } else {
            ((uc - r_reject).max(0.0), (uc + r_reject).min(self.len))
        };

        let dist_c = if w_hi >= w_lo {
            wavy_min_dist(uc, vc, wave, w_lo, w_hi, r_reject).0
        } else {
            f64::INFINITY
        };

        let mut could_hit = dist_c <= r_reject;
        if !could_hit && !self.clip_ends && self.cap == StrokeCap::Square {
            let sq_reach = self.half_t * SQRT_2 + PIXEL_HALF_DIAG;
            let near_lo = uc.hypot(vc - wave.amp * wave.phase_rad.sin()) <= sq_reach;
            let near_hi = (uc - self.len)
                .hypot(vc - wave.amp * (wave.omega * self.len + wave.phase_rad).sin())
                <= sq_reach;
            could_hit = near_lo || near_hi;
        }
        if !could_hit {
            return 0.0;
        }

        if self.half_t > PIXEL_HALF_DIAG && dist_c < self.half_t - PIXEL_HALF_DIAG {
            let safe_ends = if self.clip_ends {
                uc >= PIXEL_HALF_DIAG && uc <= self.len - PIXEL_HALF_DIAG
            } else if self.cap == StrokeCap::Butt {
                let d_lo = uc.hypot(vc - wave.amp * wave.phase_rad.sin());
                let d_hi = (uc - self.len)
                    .hypot(vc - wave.amp * (wave.omega * self.len + wave.phase_rad).sin());
                d_lo > self.half_t + PIXEL_HALF_DIAG && d_hi > self.half_t + PIXEL_HALF_DIAG
            } else {
                true
            };
            if safe_ends {
                return 1.0;
            }
        }

        let grid: u32 = if self.t < 1.0 {
            (16.0 / self.t).ceil().clamp(16.0, 48.0) as u32
        } else {
            16
        };
        self.supersample_coverage(x0, y0, grid)
    }

    fn point_in_wavy(&self, u: f64, v: f64, wave: WavyParams) -> bool {
        let max_v = if self.cap == StrokeCap::Square && !self.clip_ends {
            wave.amp + self.half_t * SQRT_2
        } else {
            wave.amp + self.half_t
        };
        if v.abs() > max_v {
            return false;
        }

        if self.clip_ends {
            return wavy_point_within(u, v, wave, u - self.half_t, u + self.half_t, self.half_t);
        }

        if self.cap == StrokeCap::Square
            && (in_wavy_square_cap(u, v, 0.0, -1.0, wave, self.half_t)
                || in_wavy_square_cap(u, v, self.len, 1.0, wave, self.half_t))
        {
            return true;
        }

        let w_lo = (u - self.half_t).max(0.0);
        let w_hi = (u + self.half_t).min(self.len);
        if w_hi < w_lo {
            return false;
        }

        if self.cap != StrokeCap::Butt {
            return wavy_point_within(u, v, wave, w_lo, w_hi, self.half_t);
        }

        wavy_butt_contains(u, v, wave, w_lo, w_hi, self.len, self.half_t)
    }
}

fn point_in_segment(
    u: f64,
    v: f64,
    seg_lo: f64,
    seg_hi: f64,
    half_t: f64,
    cap: StrokeCap,
    clip_ends: bool,
) -> bool {
    if v.abs() > half_t {
        return false;
    }
    if clip_ends {
        return u >= seg_lo && u <= seg_hi;
    }
    match cap {
        StrokeCap::Butt => seg_hi > seg_lo && u >= seg_lo && u <= seg_hi,
        StrokeCap::Square => u >= seg_lo - half_t && u <= seg_hi + half_t,
        StrokeCap::Round => {
            let clamped = u.clamp(seg_lo, seg_hi);
            let du = u - clamped;
            du * du + v * v <= half_t * half_t
        }
        _ => false,
    }
}

fn wavy_endpoint_coords(u: f64, v: f64, t_e: f64, out_sign: f64, wave: WavyParams) -> (f64, f64) {
    let theta = wave.omega * t_e + wave.phase_rad;
    let (sin_t, cos_t) = theta.sin_cos();
    let ce_v = wave.amp * sin_t;
    let slope = wave.amp * wave.omega * cos_t;
    let inv_len = 1.0 / 1.0_f64.hypot(slope);
    let tx = inv_len;
    let ty = slope * inv_len;
    let ox = out_sign * tx;
    let oy = out_sign * ty;
    let nx = -ty;
    let ny = tx;
    let du = u - t_e;
    let dv = v - ce_v;
    (du * ox + dv * oy, (du * nx + dv * ny).abs())
}

fn in_wavy_square_cap(
    u: f64,
    v: f64,
    t_e: f64,
    out_sign: f64,
    wave: WavyParams,
    half_t: f64,
) -> bool {
    let (along_out, perp) = wavy_endpoint_coords(u, v, t_e, out_sign, wave);
    along_out >= 0.0 && along_out <= half_t && perp <= half_t
}

fn golden_min_wavy(u: f64, v: f64, wave: WavyParams, mut lo: f64, mut hi: f64) -> (f64, f64) {
    let dist_sq = |param: f64| -> f64 {
        let du = param - u;
        let dv = wave.amp * (wave.omega * param + wave.phase_rad).sin() - v;
        du * du + dv * dv
    };
    let mut left = hi - INV_PHI * (hi - lo);
    let mut right = lo + INV_PHI * (hi - lo);
    let mut f_left = dist_sq(left);
    let mut f_right = dist_sq(right);
    for _ in 0..24 {
        if f_left < f_right {
            hi = right;
            right = left;
            f_right = f_left;
            left = hi - INV_PHI * (hi - lo);
            f_left = dist_sq(left);
        } else {
            lo = left;
            left = right;
            f_left = f_right;
            right = lo + INV_PHI * (hi - lo);
            f_right = dist_sq(right);
        }
    }
    let mid = f64::midpoint(lo, hi);
    let mut best_t = mid;
    let mut best_d2 = dist_sq(mid);
    for (cand, cand_d2) in [(lo, dist_sq(lo)), (hi, dist_sq(hi))] {
        if cand_d2 < best_d2 {
            best_d2 = cand_d2;
            best_t = cand;
        }
    }
    (best_d2, best_t)
}

fn wavy_subdivisions(span: f64, wave: WavyParams, radius: f64) -> usize {
    if span <= 0.0 {
        return 1;
    }
    let by_wave = (span / (wave.lam / 16.0)).ceil();
    let by_speed = (span * wave.max_speed / radius.max(0.25)).ceil();
    let count = by_wave.max(by_speed).max(8.0);
    (count as usize).min(256)
}

fn wavy_min_dist(
    u: f64,
    v: f64,
    wave: WavyParams,
    w_lo: f64,
    w_hi: f64,
    radius: f64,
) -> (f64, f64) {
    let span = w_hi - w_lo;
    if span <= 1e-12 {
        let dist = (w_lo - u).hypot(wave.amp * (wave.omega * w_lo + wave.phase_rad).sin() - v);
        return (dist, w_lo);
    }

    let steps = wavy_subdivisions(span, wave, radius);
    let step = span / (steps as f64);
    let half_arc = 0.5 * step * wave.max_speed;

    let mut best_d = f64::INFINITY;
    let mut best_t = w_lo;

    for idx in 0..steps {
        let lo = w_lo + (idx as f64) * step;
        let hi = if idx + 1 == steps { w_hi } else { lo + step };
        let mid = f64::midpoint(lo, hi);
        let d_mid = (mid - u).hypot(wave.amp * (wave.omega * mid + wave.phase_rad).sin() - v);
        if d_mid - half_arc > radius.min(best_d) {
            continue;
        }
        let (d2, t_min) = golden_min_wavy(u, v, wave, lo, hi);
        let dist = d2.sqrt();
        if dist < best_d {
            best_d = dist;
            best_t = t_min;
        }
    }

    (best_d, best_t)
}

fn wavy_point_within(u: f64, v: f64, wave: WavyParams, w_lo: f64, w_hi: f64, half_t: f64) -> bool {
    let half_t2 = half_t * half_t;

    let t0 = u.clamp(w_lo, w_hi);
    let du0 = t0 - u;
    let dv0 = wave.amp * (wave.omega * t0 + wave.phase_rad).sin() - v;
    if du0 * du0 + dv0 * dv0 <= half_t2 {
        return true;
    }

    let span = w_hi - w_lo;
    if span <= 1e-12 {
        return false;
    }

    let steps = wavy_subdivisions(span, wave, half_t);
    let step = span / (steps as f64);
    let half_arc = 0.5 * step * wave.max_speed;
    let prune_dist = half_t + half_arc;

    for idx in 0..steps {
        let lo = w_lo + (idx as f64) * step;
        let hi = if idx + 1 == steps { w_hi } else { lo + step };
        let mid = f64::midpoint(lo, hi);
        let d_mid = (mid - u).hypot(wave.amp * (wave.omega * mid + wave.phase_rad).sin() - v);
        if d_mid <= half_t {
            return true;
        }
        if d_mid > prune_dist {
            continue;
        }
        let (d2, _) = golden_min_wavy(u, v, wave, lo, hi);
        if d2 <= half_t2 {
            return true;
        }
    }
    false
}

fn wavy_butt_contains(
    u: f64,
    v: f64,
    wave: WavyParams,
    w_lo: f64,
    w_hi: f64,
    len: f64,
    half_t: f64,
) -> bool {
    let half_t2 = half_t * half_t;
    let span = w_hi - w_lo;
    if span <= 1e-12 {
        return false;
    }

    let steps = wavy_subdivisions(span, wave, half_t);
    let step = span / (steps as f64);
    let half_arc = 0.5 * step * wave.max_speed;
    let prune_dist = half_t + half_arc;

    let d_prime = |param: f64| -> f64 {
        let (sin_t, cos_t) = (wave.omega * param + wave.phase_rad).sin_cos();
        (param - u) + (wave.amp * sin_t - v) * (wave.amp * wave.omega * cos_t)
    };
    let out_lo = wavy_endpoint_coords(u, v, 0.0, -1.0, wave).0;
    let out_hi = wavy_endpoint_coords(u, v, len, 1.0, wave).0;

    for idx in 0..steps {
        let lo = w_lo + (idx as f64) * step;
        let hi = if idx + 1 == steps { w_hi } else { lo + step };
        let mid = f64::midpoint(lo, hi);
        let d_mid = (mid - u).hypot(wave.amp * (wave.omega * mid + wave.phase_rad).sin() - v);
        if d_mid > prune_dist {
            continue;
        }
        let (d2, t_min) = golden_min_wavy(u, v, wave, lo, hi);
        if d2 > half_t2 {
            continue;
        }
        let eps = (hi - lo) * 1e-6 + 1e-12;
        if t_min > lo + eps && t_min < hi - eps {
            return true;
        }
        if t_min <= 1e-9 || t_min >= len - 1e-9 {
            let clipped_lo = t_min <= 1e-9 && out_lo > 0.0;
            let clipped_hi = t_min >= len - 1e-9 && out_hi > 0.0;
            if !clipped_lo && !clipped_hi {
                return true;
            }
        } else if d_prime((t_min - 1e-7).max(0.0)) <= 0.0 && d_prime((t_min + 1e-7).min(len)) >= 0.0
        {
            return true;
        }
    }
    false
}

/// Computes the independent geometric `f64`-blended reference RGBA8 frame for
/// `paint` composited over opaque `bg` in `space`, at `scale` with optional
/// logical `translation`.
pub(super) fn reference_rgba(
    paint: &DecorationPaint,
    size: Size<u32>,
    scale: f32,
    translation: Vector,
    bg: Color,
    space: Space,
) -> Vec<u8> {
    let bg_px = [
        to_u8(f64::from(bg.r)),
        to_u8(f64::from(bg.g)),
        to_u8(f64::from(bg.b)),
        255_u8,
    ];
    let total_px = (size.width * size.height) as usize;
    let mut out = Vec::with_capacity(total_px * 4);
    for _ in 0..total_px {
        out.extend_from_slice(&bg_px);
    }

    let Some(geom) = GeomStroke::build(paint, scale, translation) else {
        return out;
    };

    let color = paint.line().color();
    let color_alpha = (f64::from(color.a) * f64::from(paint.opacity())).clamp(0.0, 1.0);
    if color_alpha <= 0.0 {
        return out;
    }

    let [x0, y0, x1, y1] = geom.pixel_bounds(size);
    let stride = size.width as usize;

    for py in y0..y1 {
        for px in x0..x1 {
            let cov = geom.pixel_coverage(px, py);
            if cov <= 0.0 {
                continue;
            }
            let alpha = (color_alpha * cov).clamp(0.0, 1.0);
            if alpha <= 0.0 {
                continue;
            }
            let px_rgba = composite_over(color, alpha, bg, space);
            let idx = (py as usize * stride + px as usize) * 4;
            out[idx..idx + 4].copy_from_slice(&px_rgba);
        }
    }

    out
}
