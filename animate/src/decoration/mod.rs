//! Decorative strokes — solid, double, dotted, dashed, and $G^2$ wavy lines —
//! as backend-free geometry, animation targets, and optional `geometry::Frame`
//! drawing helpers.
//!
//! - **Pure arithmetic by default.** [`StrokeCap`], [`Wave`],
//!   [`DecorationStyle`], [`DecorationLine`], and [`PathData::wavy`] compile
//!   with `--no-default-features` and need no renderer crate.
//! - **Exact $G^2$ wavy Béziers.** [`PathData::wavy`] uses a curvature-matched
//!   quarter-wave cubic Bézier (4 cubics per full wavelength) with exact $C^1$
//!   tangents, exact zero-crossing and crest curvature, and `< 0.0006 · A`
//!   maximum vertical error, clipped cleanly at arbitrary leading `phase` and
//!   trailing `length` via `f64` Newton–Raphson and de Casteljau subdivision.
//! - **Animation.** [`Wave`] implements [`Animatable`] (velocity-preserving
//!   springs across retargets). [`DecorationLine`] implements [`Interpolate`],
//!   [`Target`] (with [`ColorAnimation`]), and [`Playable`](crate::Playable).

pub(crate) mod eval;

use std::hash::{Hash, Hasher};

use iced_core::{Color, Point, Rectangle, Size};

use crate::engine::Target;
use crate::key::MotionKey;
use crate::path::{Cubic, DashPattern, MAX_PATH_SEGMENTS, PathData, PathError, Subpath};
use crate::structured::{self, ColorAnimation};
use crate::track::{self, Curve};
use crate::{Anim, Animatable, Interpolate, InterpolateContext, Motion};

/// Sanitises a non-negative scalar: non-finite or negative values become `+0.0`.
#[inline]
const fn sanitise_non_negative(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

/// Sanitises a signed scalar: non-finite values become `+0.0`, and `-0.0`
/// normalises to `+0.0`.
#[inline]
const fn sanitise_signed(v: f32) -> f32 {
    if v.is_finite() {
        if v == 0.0 { 0.0 } else { v }
    } else {
        0.0
    }
}

/// Sanitises a colour channel into `0.0..=1.0`, mapping non-finite values to
/// `0.0`.
#[inline]
const fn sanitise_unit(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        if v > 1.0 { 1.0 } else { v }
    } else {
        0.0
    }
}

/// Sanitises a colour so every channel is finite and in `0.0..=1.0`.
#[inline]
const fn sanitise_color(c: Color) -> Color {
    Color {
        r: sanitise_unit(c.r),
        g: sanitise_unit(c.g),
        b: sanitise_unit(c.b),
        a: sanitise_unit(c.a),
    }
}

/// Backend-independent stroke line-cap style for [`DecorationLine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum StrokeCap {
    /// Flat cap ending flush at the stroke endpoint.
    #[default]
    Butt,
    /// Semicircular cap extending half a stroke thickness beyond the endpoint.
    Round,
    /// Square cap extending half a stroke thickness beyond the endpoint.
    Square,
}

#[cfg(feature = "geometry")]
impl From<StrokeCap> for iced_graphics::geometry::LineCap {
    fn from(cap: StrokeCap) -> Self {
        match cap {
            StrokeCap::Butt => Self::Butt,
            StrokeCap::Round => Self::Round,
            StrokeCap::Square => Self::Square,
        }
    }
}

#[cfg(feature = "geometry")]
impl From<iced_graphics::geometry::LineCap> for StrokeCap {
    fn from(cap: iced_graphics::geometry::LineCap) -> Self {
        match cap {
            iced_graphics::geometry::LineCap::Butt => Self::Butt,
            iced_graphics::geometry::LineCap::Round => Self::Round,
            iced_graphics::geometry::LineCap::Square => Self::Square,
        }
    }
}

/// Parameters of a sinusoidal wave along a line: `y(s) = amplitude · sin(2π(s / wavelength + phase))`.
///
/// `wavelength` and `amplitude` are in logical pixels (or path units) and are
/// clamped to `>= 0.0`. `phase` is measured in whole wave cycles (`1.0` shifts
/// the wave by one full wavelength).
///
/// Implements [`Animatable`] as three scalars so wavelength, amplitude, and
/// phase animate with velocity-preserving springs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wave {
    wavelength: f32,
    amplitude: f32,
    phase: f32,
}

impl Default for Wave {
    fn default() -> Self {
        Self::for_thickness(1.0)
    }
}

impl Wave {
    /// Creates a wave with the given `wavelength` and `amplitude` and zero
    /// phase. Negative or non-finite values clamp to `0.0`.
    #[must_use]
    pub const fn new(wavelength: f32, amplitude: f32) -> Self {
        Self {
            wavelength: sanitise_non_negative(wavelength),
            amplitude: sanitise_non_negative(amplitude),
            phase: 0.0,
        }
    }

    /// Default CSS-like wavy underline proportions for a stroke of `thickness`:
    /// `wavelength = (6.0 * thickness).max(4.0)` and
    /// `amplitude = (1.5 * thickness).max(1.0)`, with zero phase.
    #[must_use]
    pub fn for_thickness(thickness: f32) -> Self {
        let t = sanitise_non_negative(thickness);
        Self {
            wavelength: (6.0 * t).max(4.0),
            amplitude: (1.5 * t).max(1.0),
            phase: 0.0,
        }
    }

    /// Replaces the wavelength (clamping negative or non-finite values to `0.0`).
    #[must_use]
    pub const fn with_wavelength(mut self, wavelength: f32) -> Self {
        self.wavelength = sanitise_non_negative(wavelength);
        self
    }

    /// Replaces the peak amplitude (clamping negative or non-finite values to
    /// `0.0`).
    #[must_use]
    pub const fn with_amplitude(mut self, amplitude: f32) -> Self {
        self.amplitude = sanitise_non_negative(amplitude);
        self
    }

    /// Sets the wave phase in cycles (`1.0` equals one full wavelength).
    #[must_use]
    pub const fn with_phase(mut self, phase: f32) -> Self {
        self.phase = sanitise_signed(phase);
        self
    }

    /// Sets the wave phase from a distance offset in the same units as
    /// `wavelength` (`phase = offset_px / wavelength`, or `0.0` when
    /// `wavelength == 0.0`).
    #[must_use]
    pub fn with_phase_offset(mut self, offset_px: f32) -> Self {
        self.phase = if self.wavelength > 0.0 {
            sanitise_signed(offset_px / self.wavelength)
        } else {
            0.0
        };
        self
    }

    /// The wavelength, in logical pixels / path units.
    #[must_use]
    pub const fn wavelength(&self) -> f32 {
        self.wavelength
    }

    /// The peak amplitude from the centreline, in logical pixels / path units.
    #[must_use]
    pub const fn amplitude(&self) -> f32 {
        self.amplitude
    }

    /// The phase offset, in full wave cycles (`1.0` = one wavelength).
    #[must_use]
    pub const fn phase(&self) -> f32 {
        self.phase
    }

    fn bits(&self) -> [u32; 3] {
        [
            self.wavelength.to_bits(),
            self.amplitude.to_bits(),
            self.phase.to_bits(),
        ]
    }

    /// Whether two waves have bitwise-identical fields (suitable for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.bits() == other.bits()
    }

    /// Feeds every field's bits to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.bits().hash(state);
    }
}

impl Animatable for Wave {
    const COMPONENTS: usize = 3;

    fn write(self, out: &mut [f32]) {
        out[0] = self.wavelength;
        out[1] = self.amplitude;
        out[2] = self.phase;
    }

    fn read(src: &[f32]) -> Self {
        Self {
            wavelength: sanitise_non_negative(src[0]),
            amplitude: sanitise_non_negative(src[1]),
            phase: sanitise_signed(src[2]),
        }
    }
}

// ============================================================================
// G^2 curvature-matched quarter-wave cubic Bézier (`PathData::wavy`)
// ============================================================================

/// Quarter-wave cubic Bézier `x` control coordinate `X2 = 2 / π`.
const WAVE_X2: f64 = 2.0 / std::f64::consts::PI;

/// Quarter-wave cubic Bézier `y` control coordinate
/// `Y1 = 1 - 3 · (π - 2)² / 8`, matching `κ(1) = -π² / 4` exactly.
const WAVE_Y1: f64 = 1.0 - 3.0 * (std::f64::consts::PI - 2.0) * (std::f64::consts::PI - 2.0) / 8.0;

/// Quarter-wave cubic Bézier `x` control coordinate `C1 = (2 / π) · Y1`,
/// matching `dy/dx = π / 2` and `κ(0) = 0` exactly.
const WAVE_C1: f64 = WAVE_X2 * WAVE_Y1;

/// Returns the four `(x, y)` control points on `[0, 1] × [-1, 1]` for quarter
/// `q_mod ∈ 0..4` of `sin(2π u)`.
fn quarter_wave_control_points(q_mod: i64) -> [[f64; 2]; 4] {
    match q_mod {
        // 0 -> +1 (sin(π/2 · x))
        0 => [[0.0, 0.0], [WAVE_C1, WAVE_Y1], [WAVE_X2, 1.0], [1.0, 1.0]],
        // +1 -> 0 (cos(π/2 · x))
        1 => [
            [0.0, 1.0],
            [1.0 - WAVE_X2, 1.0],
            [1.0 - WAVE_C1, WAVE_Y1],
            [1.0, 0.0],
        ],
        // 0 -> -1 (-sin(π/2 · x))
        2 => [
            [0.0, 0.0],
            [WAVE_C1, -WAVE_Y1],
            [WAVE_X2, -1.0],
            [1.0, -1.0],
        ],
        // -1 -> 0 (-cos(π/2 · x))
        _ => [
            [0.0, -1.0],
            [1.0 - WAVE_X2, -1.0],
            [1.0 - WAVE_C1, -WAVE_Y1],
            [1.0, 0.0],
        ],
    }
}

/// Solves `x(t) = target` for a strictly monotone cubic Bézier on `[0, 1]`
/// with `x0 = 0`, `x1 = a`, `x2 = b`, `x3 = 1` using 4 iterations of `f64`
/// Newton–Raphson.
fn solve_quarter_x(a: f64, b: f64, target: f64) -> f64 {
    if target <= 0.0 {
        return 0.0;
    }
    if target >= 1.0 {
        return 1.0;
    }
    let mut t = target;
    for _ in 0..4 {
        let u = 1.0 - t;
        let val = 3.0 * u * u * t * a + 3.0 * u * t * t * b + t * t * t;
        let deriv = 3.0 * (u * u * a + 2.0 * u * t * (b - a) + t * t * (1.0 - b));
        if deriv > 1e-12 {
            t = (t - (val - target) / deriv).clamp(0.0, 1.0);
        }
    }
    t
}

/// De Casteljau split in `f64`.
fn split_cubic_f64(pts: [[f64; 2]; 4], t: f64) -> ([[f64; 2]; 4], [[f64; 2]; 4]) {
    let lerp =
        |u: [f64; 2], v: [f64; 2]| [u[0] * (1.0 - t) + v[0] * t, u[1] * (1.0 - t) + v[1] * t];
    let p01 = lerp(pts[0], pts[1]);
    let p12 = lerp(pts[1], pts[2]);
    let p23 = lerp(pts[2], pts[3]);
    let p012 = lerp(p01, p12);
    let p123 = lerp(p12, p23);
    let mid = lerp(p012, p123);
    ([pts[0], p01, p012, mid], [mid, p123, p23, pts[3]])
}

/// De Casteljau subsegment `[t0, t1]` in `f64`.
fn subsegment_cubic_f64(p: [[f64; 2]; 4], t0: f64, t1: f64) -> [[f64; 2]; 4] {
    if t0 <= 0.0 && t1 >= 1.0 {
        return p;
    }
    if t1 <= 0.0 {
        return [p[0]; 4];
    }
    let (before, _) = split_cubic_f64(p, t1);
    split_cubic_f64(before, (t0 / t1).clamp(0.0, 1.0)).1
}

impl PathData {
    /// Builds a $G^2$ curvature-matched wavy sinusoidal path from `start` to
    /// `end`, oscillating perpendicular to `(start -> end)` along the unit
    /// normal `n = (-u.y, u.x)` as `A · sin(2π(s / λ + phase))`.
    ///
    /// - Uses 4 exact curvature-matched quarter-wave cubic Béziers per full
    ///   wavelength (`< 0.0006 · amplitude` max vertical error).
    /// - Partial leading (from `wave.phase`) and trailing (at `length`)
    ///   quarters are clipped cleanly via `f64` Newton–Raphson and de Casteljau
    ///   subdivision so the curve starts exactly at `s = 0` and ends exactly at
    ///   `s = length`.
    /// - When `wave.amplitude() == 0.0` or `wave.wavelength() == 0.0`, falls
    ///   back to a single straight line segment from `start` to `end`.
    ///
    /// # Errors
    ///
    /// - [`PathError::NonFinite`] if `start` or `end` has a non-finite
    ///   coordinate.
    /// - [`PathError::Empty`] if `start == end` (zero length).
    /// - [`PathError::TooManySegments`] if the segment requires more than
    ///   [`MAX_PATH_SEGMENTS`] quarter-wave cubics.
    pub fn wavy(start: Point, end: Point, wave: Wave) -> Result<Self, PathError> {
        if !(start.x.is_finite() && start.y.is_finite() && end.x.is_finite() && end.y.is_finite()) {
            return Err(PathError::NonFinite);
        }

        let sx = f64::from(start.x);
        let sy = f64::from(start.y);
        let dx = f64::from(end.x) - sx;
        let dy = f64::from(end.y) - sy;
        let len = dx.hypot(dy);
        if !len.is_finite() {
            return Err(PathError::NonFinite);
        }
        if len <= 0.0 {
            return Err(PathError::Empty);
        }

        let amp = f64::from(wave.amplitude());
        let lam = f64::from(wave.wavelength());
        if amp <= 0.0 || lam <= 0.0 {
            return Self::from_subpaths(vec![Subpath {
                segments: vec![Cubic::line(start, end)],
                closed: false,
            }]);
        }

        let ux = dx / len;
        let uy = dy / len;
        let nx = -uy;
        let ny = ux;

        let quarter_len = lam * 0.25;
        let phase_wrapped = f64::from(wave.phase()).rem_euclid(1.0);
        let q_start = 4.0 * phase_wrapped;
        let q_span = 4.0 * (len / lam);
        let q_end = q_start + q_span;
        if !q_end.is_finite() || q_span > (MAX_PATH_SEGMENTS as f64) + 2.0 {
            return Err(PathError::TooManySegments);
        }

        let q_first = q_start.floor() as i64;
        let q_last = q_end.ceil() as i64 - 1;
        let count = q_last.saturating_sub(q_first).saturating_add(1);
        if count <= 0 {
            return Self::from_subpaths(vec![Subpath {
                segments: vec![Cubic::line(start, end)],
                closed: false,
            }]);
        }
        let Ok(count_usize) = usize::try_from(count) else {
            return Err(PathError::TooManySegments);
        };
        if count_usize > MAX_PATH_SEGMENTS {
            return Err(PathError::TooManySegments);
        }

        let mut segments = Vec::with_capacity(count_usize);
        for q in q_first..=q_last {
            let qf = q as f64;
            let x0 = (q_start - qf).clamp(0.0, 1.0);
            let x1 = (q_end - qf).clamp(0.0, 1.0);
            if x1 <= x0 + 1e-12 {
                continue;
            }

            let ctrl = quarter_wave_control_points(q.rem_euclid(4));
            let t0 = if x0 <= 0.0 {
                0.0
            } else {
                solve_quarter_x(ctrl[1][0], ctrl[2][0], x0)
            };
            let t1 = if x1 >= 1.0 {
                1.0
            } else {
                solve_quarter_x(ctrl[1][0], ctrl[2][0], x1)
            };
            let sub = subsegment_cubic_f64(ctrl, t0, t1);

            let to_world = |pt: [f64; 2]| -> Point {
                let s = ((qf + pt[0]) - q_start) * quarter_len;
                let d = pt[1] * amp;
                Point::new((sx + ux * s + nx * d) as f32, (sy + uy * s + ny * d) as f32)
            };

            let mut p0 = to_world(sub[0]);
            let p1 = to_world(sub[1]);
            let p2 = to_world(sub[2]);
            let p3 = to_world(sub[3]);

            // Snap consecutive joints bit-for-bit in f32.
            if let Some(prev) = segments.last() {
                let prev: &Cubic = prev;
                p0 = prev.p3;
            }
            segments.push(Cubic::new(p0, p1, p2, p3));
        }

        if segments.is_empty() {
            return Self::from_subpaths(vec![Subpath {
                segments: vec![Cubic::line(start, end)],
                closed: false,
            }]);
        }

        Self::from_subpaths(vec![Subpath {
            segments,
            closed: false,
        }])
    }
}

// ============================================================================
// DecorationStyle & DecorationLine
// ============================================================================

/// The stroke pattern of a [`DecorationLine`] (matching CSS Text Decoration 3
/// `text-decoration-style` plus explicit customisation hooks).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum DecorationStyle {
    /// A single continuous line.
    #[default]
    Solid,
    /// Two parallel lines separated by a clear gap (`gap.unwrap_or(thickness)`).
    Double {
        /// Clear gap between the inner edges of the two lines (`None` = `thickness`).
        gap: Option<f32>,
    },
    /// Round dots separated by a clear gap (`gap.unwrap_or(thickness)`), with
    /// pitch `thickness + gap`.
    Dotted {
        /// Clear gap between adjacent dots (`None` = `thickness`).
        gap: Option<f32>,
        /// Phase offset along the line, in logical pixels.
        offset: f32,
    },
    /// A dashed line (`pattern.unwrap_or([3T, 2T])`).
    Dashed {
        /// Custom dash pattern (`None` = `[3 * thickness, 2 * thickness]`).
        pattern: Option<DashPattern>,
        /// Additional phase offset along the line, in logical pixels.
        offset: f32,
    },
    /// A sinusoidal $G^2$ wavy line (`wave.unwrap_or(Wave::for_thickness(T))`).
    Wavy {
        /// Custom wave parameters (`None` = [`Wave::for_thickness`]).
        wave: Option<Wave>,
    },
}

impl DecorationStyle {
    /// A solid line.
    #[must_use]
    pub const fn solid() -> Self {
        Self::Solid
    }

    /// A double line with default clear gap equal to the stroke thickness.
    #[must_use]
    pub const fn double() -> Self {
        Self::Double { gap: None }
    }

    /// A double line with an explicit clear gap between the two strokes.
    #[must_use]
    pub const fn double_with_gap(gap: f32) -> Self {
        Self::Double {
            gap: Some(sanitise_non_negative(gap)),
        }
    }

    /// A dotted line with default clear gap equal to the stroke thickness.
    #[must_use]
    pub const fn dotted() -> Self {
        Self::Dotted {
            gap: None,
            offset: 0.0,
        }
    }

    /// A dotted line with an explicit clear gap between adjacent dots.
    #[must_use]
    pub const fn dotted_with_gap(gap: f32) -> Self {
        Self::Dotted {
            gap: Some(sanitise_non_negative(gap)),
            offset: 0.0,
        }
    }

    /// A dashed line with the default `[3T, 2T]` pattern.
    #[must_use]
    pub const fn dashed() -> Self {
        Self::Dashed {
            pattern: None,
            offset: 0.0,
        }
    }

    /// A dashed line with a custom [`DashPattern`].
    #[must_use]
    pub fn dashed_with_pattern(pattern: DashPattern) -> Self {
        Self::Dashed {
            pattern: Some(pattern),
            offset: 0.0,
        }
    }

    /// A wavy line with default thickness-scaled [`Wave::for_thickness`].
    #[must_use]
    pub const fn wavy() -> Self {
        Self::Wavy { wave: None }
    }

    /// A wavy line with explicit [`Wave`] parameters.
    #[must_use]
    pub const fn wavy_with(wave: Wave) -> Self {
        Self::Wavy { wave: Some(wave) }
    }

    /// Sets the phase offset (in logical pixels) for styles that carry one
    /// ([`Dotted`](Self::Dotted), [`Dashed`](Self::Dashed), and
    /// [`Wavy`](Self::Wavy) with an explicit [`Wave`]).
    #[must_use]
    pub fn with_offset(self, offset: f32) -> Self {
        let off = sanitise_signed(offset);
        match self {
            Self::Solid => Self::Solid,
            Self::Double { gap } => Self::Double {
                gap: gap.map(sanitise_non_negative),
            },
            Self::Dotted { gap, .. } => Self::Dotted {
                gap: gap.map(sanitise_non_negative),
                offset: off,
            },
            Self::Dashed { pattern, .. } => Self::Dashed {
                pattern,
                offset: off,
            },
            Self::Wavy { wave } => Self::Wavy {
                wave: wave.map(|w| w.with_phase_offset(off)),
            },
        }
    }

    /// Returns a sanitised copy of `self` (protecting against direct struct
    /// literals containing `NaN` or negative gaps).
    fn sanitised(self) -> Self {
        match self {
            Self::Solid => Self::Solid,
            Self::Double { gap } => Self::Double {
                gap: gap.map(sanitise_non_negative),
            },
            Self::Dotted { gap, offset } => Self::Dotted {
                gap: gap.map(sanitise_non_negative),
                offset: sanitise_signed(offset),
            },
            Self::Dashed { pattern, offset } => Self::Dashed {
                pattern,
                offset: sanitise_signed(offset),
            },
            Self::Wavy { wave } => Self::Wavy {
                wave: wave.map(|w| Wave::new(w.wavelength(), w.amplitude()).with_phase(w.phase())),
            },
        }
    }

    /// Whether two decoration styles are bitwise identical (suitable for cache
    /// keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        let opt_f32_eq = |a: Option<f32>, b: Option<f32>| match (a, b) {
            (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
            (None, None) => true,
            _ => false,
        };
        match (self, other) {
            (Self::Solid, Self::Solid) => true,
            (Self::Double { gap: a }, Self::Double { gap: b }) => opt_f32_eq(*a, *b),
            (
                Self::Dotted {
                    gap: ga,
                    offset: oa,
                },
                Self::Dotted {
                    gap: gb,
                    offset: ob,
                },
            ) => opt_f32_eq(*ga, *gb) && oa.to_bits() == ob.to_bits(),
            (
                Self::Dashed {
                    pattern: pa,
                    offset: oa,
                },
                Self::Dashed {
                    pattern: pb,
                    offset: ob,
                },
            ) => {
                oa.to_bits() == ob.to_bits()
                    && match (pa, pb) {
                        (Some(x), Some(y)) => x.exact_eq(y),
                        (None, None) => true,
                        _ => false,
                    }
            }
            (Self::Wavy { wave: a }, Self::Wavy { wave: b }) => match (a, b) {
                (Some(x), Some(y)) => x.exact_eq(y),
                (None, None) => true,
                _ => false,
            },
            _ => false,
        }
    }

    /// Feeds the style's discriminant and field bits to `state`, consistently
    /// with [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        let hash_opt_f32 = |v: Option<f32>, s: &mut H| {
            v.is_some().hash(s);
            if let Some(x) = v {
                x.to_bits().hash(s);
            }
        };
        match self {
            Self::Solid => 0_u8.hash(state),
            Self::Double { gap } => {
                1_u8.hash(state);
                hash_opt_f32(*gap, state);
            }
            Self::Dotted { gap, offset } => {
                2_u8.hash(state);
                hash_opt_f32(*gap, state);
                offset.to_bits().hash(state);
            }
            Self::Dashed { pattern, offset } => {
                3_u8.hash(state);
                pattern.is_some().hash(state);
                if let Some(p) = pattern {
                    p.hash_exact(state);
                }
                offset.to_bits().hash(state);
            }
            Self::Wavy { wave } => {
                4_u8.hash(state);
                wave.is_some().hash(state);
                if let Some(w) = wave {
                    w.hash_exact(state);
                }
            }
        }
    }
}

/// Resolves the clear gap of a [`DecorationStyle::Double`] or
/// [`DecorationStyle::Dotted`] against `thickness`.
#[inline]
pub(crate) fn effective_gap(gap: Option<f32>, thickness: f32) -> f32 {
    gap.map_or(thickness, sanitise_non_negative)
}

/// Resolves the effective [`DashPattern`] of a [`DecorationStyle::Dashed`]
/// against `thickness`.
pub(crate) fn effective_dash_pattern(
    pattern: Option<&DashPattern>,
    offset: f32,
    thickness: f32,
) -> DashPattern {
    let extra = sanitise_signed(offset);
    match pattern {
        Some(p) => p.clone().with_offset(p.offset() + extra),
        None => DashPattern::dashed(3.0 * thickness, 2.0 * thickness).with_offset(extra),
    }
}

/// Resolves the effective [`Wave`] of a [`DecorationStyle::Wavy`] against
/// `thickness`.
#[inline]
pub(crate) fn effective_wave(wave: Option<Wave>, thickness: f32) -> Wave {
    wave.map_or_else(
        || Wave::for_thickness(thickness),
        |w| Wave::new(w.wavelength(), w.amplitude()).with_phase(w.phase()),
    )
}

/// A styled decorative line: underline, strikethrough, overline, divider, or
/// arbitrary oriented segment.
///
/// Every constructor and builder sanitises non-finite inputs, negative
/// thicknesses, and out-of-range colour channels eagerly so [`PartialEq`] stays
/// reflexive for [`Motion`] idempotency.
#[derive(Debug, Clone, PartialEq)]
pub struct DecorationLine {
    style: DecorationStyle,
    thickness: f32,
    color: Color,
    cap: Option<StrokeCap>,
    clip_ends: bool,
}

impl Default for DecorationLine {
    fn default() -> Self {
        Self::solid(1.0, Color::BLACK)
    }
}

impl DecorationLine {
    /// Creates a decoration line with the given `style`, `thickness` (logical
    /// pixels), and `color`.
    #[must_use]
    pub fn new(style: DecorationStyle, thickness: f32, color: Color) -> Self {
        Self {
            style: style.sanitised(),
            thickness: sanitise_non_negative(thickness),
            color: sanitise_color(color),
            cap: None,
            clip_ends: false,
        }
    }

    /// Creates a solid decoration line.
    #[must_use]
    pub fn solid(thickness: f32, color: Color) -> Self {
        Self::new(DecorationStyle::Solid, thickness, color)
    }

    /// Creates a double decoration line with default clear gap `thickness`.
    #[must_use]
    pub fn double(thickness: f32, color: Color) -> Self {
        Self::new(DecorationStyle::double(), thickness, color)
    }

    /// Creates a dotted decoration line with default clear gap `thickness`.
    #[must_use]
    pub fn dotted(thickness: f32, color: Color) -> Self {
        Self::new(DecorationStyle::dotted(), thickness, color)
    }

    /// Creates a dashed decoration line with default `[3T, 2T]` dashes.
    #[must_use]
    pub fn dashed(thickness: f32, color: Color) -> Self {
        Self::new(DecorationStyle::dashed(), thickness, color)
    }

    /// Creates a wavy decoration line with default [`Wave::for_thickness`].
    #[must_use]
    pub fn wavy(thickness: f32, color: Color) -> Self {
        Self::new(DecorationStyle::wavy(), thickness, color)
    }

    /// Replaces the decoration style.
    #[must_use]
    pub fn with_style(mut self, style: DecorationStyle) -> Self {
        self.style = style.sanitised();
        self
    }

    /// Replaces the stroke thickness, clamping negative or non-finite values to
    /// `0.0`.
    #[must_use]
    pub const fn with_thickness(mut self, thickness: f32) -> Self {
        self.thickness = sanitise_non_negative(thickness);
        self
    }

    /// Replaces the stroke colour (clamping channels into `0.0..=1.0`).
    #[must_use]
    pub const fn with_color(mut self, color: Color) -> Self {
        self.color = sanitise_color(color);
        self
    }

    /// Sets an explicit line cap, overriding the style's default cap.
    #[must_use]
    pub const fn with_cap(mut self, cap: StrokeCap) -> Self {
        self.cap = Some(cap);
        self
    }

    /// Sets whether stroke ink is clipped flush at `start` and `end` along the
    /// line axis (`false` by default).
    #[must_use]
    pub const fn with_clip_ends(mut self, clip: bool) -> Self {
        self.clip_ends = clip;
        self
    }

    /// The decoration style.
    #[must_use]
    pub fn style(&self) -> &DecorationStyle {
        &self.style
    }

    /// The stroke thickness, in logical pixels.
    #[must_use]
    pub const fn thickness(&self) -> f32 {
        self.thickness
    }

    /// The stroke colour.
    #[must_use]
    pub const fn color(&self) -> Color {
        self.color
    }

    /// The explicitly configured line cap, if any.
    #[must_use]
    pub const fn cap(&self) -> Option<StrokeCap> {
        self.cap
    }

    /// The line cap used when rendering: [`cap`](Self::cap) if set, otherwise
    /// [`StrokeCap::Round`] for `Dotted` and `Wavy` and [`StrokeCap::Butt`] for
    /// `Solid`, `Double`, and `Dashed`.
    #[must_use]
    pub fn effective_cap(&self) -> StrokeCap {
        self.cap.unwrap_or(match &self.style {
            DecorationStyle::Solid
            | DecorationStyle::Double { .. }
            | DecorationStyle::Dashed { .. } => StrokeCap::Butt,
            DecorationStyle::Dotted { .. } | DecorationStyle::Wavy { .. } => StrokeCap::Round,
        })
    }

    /// Whether stroke ink is clipped flush at `start` and `end`.
    #[must_use]
    pub const fn clip_ends(&self) -> bool {
        self.clip_ends
    }

    /// `true` when the line paints nothing (`thickness == 0.0` or
    /// `color.a == 0.0`).
    #[must_use]
    pub const fn is_invisible(&self) -> bool {
        self.thickness <= 0.0 || self.color.a <= 0.0
    }

    /// Maximum perpendicular half-extent from the centreline `(start -> end)`
    /// to the outer ink edge, in logical pixels:
    ///
    /// - `Solid`, `Dotted`, `Dashed`: `thickness / 2`
    /// - `Double`: `thickness + gap / 2`
    /// - `Wavy`: `amplitude + thickness / 2`
    #[must_use]
    pub fn perpendicular_extent(&self) -> f32 {
        let t = self.thickness;
        match &self.style {
            DecorationStyle::Solid
            | DecorationStyle::Dotted { .. }
            | DecorationStyle::Dashed { .. } => 0.5 * t,
            DecorationStyle::Double { gap } => t + 0.5 * effective_gap(*gap, t),
            DecorationStyle::Wavy { wave } => effective_wave(*wave, t).amplitude() + 0.5 * t,
        }
    }

    /// Converts this decoration line along `(start -> end)` into a [`PathData`]
    /// centreline ready to stroke at [`thickness`](Self::thickness) with
    /// [`effective_cap`](Self::effective_cap).
    ///
    /// # Errors
    ///
    /// - [`PathError::NonFinite`] if `start` or `end` is non-finite.
    /// - [`PathError::Empty`] if `start == end` or a dash/dot offset leaves no
    ///   visible strokes on the segment.
    /// - [`PathError::TooManySegments`] if dashing or wavy subdivision exceeds
    ///   [`MAX_PATH_SEGMENTS`].
    pub fn to_path(&self, start: Point, end: Point) -> Result<PathData, PathError> {
        if !(start.x.is_finite() && start.y.is_finite() && end.x.is_finite() && end.y.is_finite()) {
            return Err(PathError::NonFinite);
        }

        let sx = f64::from(start.x);
        let sy = f64::from(start.y);
        let dx = f64::from(end.x) - sx;
        let dy = f64::from(end.y) - sy;
        let len = dx.hypot(dy);
        if !len.is_finite() {
            return Err(PathError::NonFinite);
        }
        if len <= 0.0 {
            return Err(PathError::Empty);
        }

        let ux = dx / len;
        let uy = dy / len;
        let nx = -uy;
        let ny = ux;

        match &self.style {
            DecorationStyle::Solid => PathData::from_subpaths(vec![Subpath {
                segments: vec![Cubic::line(start, end)],
                closed: false,
            }]),
            DecorationStyle::Double { gap } => {
                let g = f64::from(effective_gap(*gap, self.thickness));
                let half_sep = f64::midpoint(f64::from(self.thickness), g);
                let shift = |sign: f64| -> Subpath {
                    let ox = nx * sign * half_sep;
                    let oy = ny * sign * half_sep;
                    let a = Point::new((sx + ox) as f32, (sy + oy) as f32);
                    let b = Point::new(
                        (f64::from(end.x) + ox) as f32,
                        (f64::from(end.y) + oy) as f32,
                    );
                    Subpath {
                        segments: vec![Cubic::line(a, b)],
                        closed: false,
                    }
                };
                PathData::from_subpaths(vec![shift(-1.0), shift(1.0)])
            }
            DecorationStyle::Dotted { gap, offset } => {
                let t = f64::from(self.thickness);
                let g = f64::from(effective_gap(*gap, self.thickness));
                let pitch = t + g;
                if pitch <= 0.0 {
                    return PathData::from_subpaths(vec![Subpath {
                        segments: vec![Cubic::line(start, end)],
                        closed: false,
                    }]);
                }
                let pat = DashPattern::dotted(pitch as f32).with_offset(sanitise_signed(*offset));
                if self.clip_ends {
                    let base = PathData::from_subpaths(vec![Subpath {
                        segments: vec![Cubic::line(start, end)],
                        closed: false,
                    }])?;
                    base.dashed(&pat)
                } else if len <= t {
                    let mid = Point::new((sx + 0.5 * dx) as f32, (sy + 0.5 * dy) as f32);
                    PathData::from_subpaths(vec![Subpath {
                        segments: vec![Cubic::point(mid)],
                        closed: false,
                    }])
                } else {
                    let half_t = 0.5 * t;
                    let a = Point::new((sx + ux * half_t) as f32, (sy + uy * half_t) as f32);
                    let b = Point::new(
                        (f64::from(end.x) - ux * half_t) as f32,
                        (f64::from(end.y) - uy * half_t) as f32,
                    );
                    let base = PathData::from_subpaths(vec![Subpath {
                        segments: vec![Cubic::line(a, b)],
                        closed: false,
                    }])?;
                    base.dashed(&pat)
                }
            }
            DecorationStyle::Dashed { pattern, offset } => {
                let pat = effective_dash_pattern(pattern.as_ref(), *offset, self.thickness);
                let base = PathData::from_subpaths(vec![Subpath {
                    segments: vec![Cubic::line(start, end)],
                    closed: false,
                }])?;
                base.dashed(&pat)
            }
            DecorationStyle::Wavy { wave } => {
                PathData::wavy(start, end, effective_wave(*wave, self.thickness))
            }
        }
    }

    /// Conservative axis-aligned ink bounding rectangle for this decoration
    /// drawn from `start` to `end`, in logical pixels.
    ///
    /// Returns [`Rectangle::default`] when invisible, non-finite, or zero
    /// length.
    #[must_use]
    pub fn ink_bounds(&self, start: Point, end: Point) -> Rectangle {
        if self.is_invisible()
            || !(start.x.is_finite()
                && start.y.is_finite()
                && end.x.is_finite()
                && end.y.is_finite())
        {
            return Rectangle::default();
        }
        let sx = f64::from(start.x);
        let sy = f64::from(start.y);
        let dx = f64::from(end.x) - sx;
        let dy = f64::from(end.y) - sy;
        let len = dx.hypot(dy);
        if !(len.is_finite() && len > 0.0) {
            return Rectangle::default();
        }

        let ux = dx / len;
        let uy = dy / len;
        let nx = -uy;
        let ny = ux;

        let half_t = 0.5 * f64::from(self.thickness);
        let perp = if let DecorationStyle::Wavy { wave } = self.style
            && self.effective_cap() == StrokeCap::Square
            && !self.clip_ends
        {
            f64::from(effective_wave(wave, self.thickness).amplitude())
                + half_t * std::f64::consts::SQRT_2
        } else {
            f64::from(self.perpendicular_extent())
        };
        let cap_ext = if self.clip_ends {
            0.0
        } else if matches!(self.style, DecorationStyle::Dotted { .. }) {
            (half_t - 0.5 * len).max(0.0)
        } else {
            match self.effective_cap() {
                StrokeCap::Butt => {
                    if matches!(self.style, DecorationStyle::Wavy { .. }) {
                        half_t
                    } else {
                        0.0
                    }
                }
                StrokeCap::Round => half_t,
                StrokeCap::Square => {
                    if matches!(self.style, DecorationStyle::Wavy { .. }) {
                        half_t * std::f64::consts::SQRT_2
                    } else {
                        half_t
                    }
                }
            }
        };

        let s_lo = -cap_ext;
        let s_hi = len + cap_ext;
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        for s in [s_lo, s_hi] {
            for d in [-perp, perp] {
                let px = sx + ux * s + nx * d;
                let py = sy + uy * s + ny * d;
                min_x = min_x.min(px);
                min_y = min_y.min(py);
                max_x = max_x.max(px);
                max_y = max_y.max(py);
            }
        }

        if !(min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite()) {
            return Rectangle::default();
        }
        Rectangle::new(
            Point::new(min_x as f32, min_y as f32),
            Size::new((max_x - min_x) as f32, (max_y - min_y) as f32),
        )
    }

    /// Whether two decoration lines are bitwise identical in every field
    /// (suitable for cache keys).
    #[must_use]
    pub fn exact_eq(&self, other: &Self) -> bool {
        self.style.exact_eq(&other.style)
            && self.thickness.to_bits() == other.thickness.to_bits()
            && self.color.r.to_bits() == other.color.r.to_bits()
            && self.color.g.to_bits() == other.color.g.to_bits()
            && self.color.b.to_bits() == other.color.b.to_bits()
            && self.color.a.to_bits() == other.color.a.to_bits()
            && self.cap == other.cap
            && self.clip_ends == other.clip_ends
    }

    /// Feeds every field's bits to `state`, consistently with
    /// [`exact_eq`](Self::exact_eq).
    pub fn hash_exact<H: Hasher>(&self, state: &mut H) {
        self.style.hash_exact(state);
        self.thickness.to_bits().hash(state);
        self.color.r.to_bits().hash(state);
        self.color.g.to_bits().hash(state);
        self.color.b.to_bits().hash(state);
        self.color.a.to_bits().hash(state);
        self.cap.hash(state);
        self.clip_ends.hash(state);
    }

    /// Draws this decoration line directly into an iced [`geometry::Frame`]
    /// from `start` to `end`.
    ///
    /// Does nothing if the line is invisible or produces an empty/invalid path.
    ///
    /// [`geometry::Frame`]: iced_graphics::geometry::Frame
    #[cfg(feature = "geometry")]
    pub fn draw<R: iced_graphics::geometry::Renderer>(
        &self,
        frame: &mut iced_graphics::geometry::Frame<R>,
        start: Point,
        end: Point,
    ) {
        use iced_graphics::geometry::{LineJoin, Stroke, Style};

        if self.is_invisible() {
            return;
        }
        let Ok(path) = self.to_path(start, end) else {
            return;
        };
        let stroke = Stroke {
            style: Style::Solid(self.color),
            width: self.thickness,
            line_cap: self.effective_cap().into(),
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        path.stroke_into(frame, stroke);
    }
}

#[cfg(feature = "geometry")]
impl PathData {
    /// Converts this path into an [`iced_graphics::geometry::Path`].
    #[must_use]
    pub fn to_geometry(&self) -> iced_graphics::geometry::Path {
        crate::path_render::to_geometry(&self.subpaths, None)
    }

    /// Strokes this path directly into an [`iced_graphics::geometry::Frame`].
    pub fn stroke_into<R: iced_graphics::geometry::Renderer>(
        &self,
        frame: &mut iced_graphics::geometry::Frame<R>,
        stroke: iced_graphics::geometry::Stroke<'_>,
    ) {
        frame.stroke(&self.to_geometry(), stroke);
    }
}

impl From<DecorationLine> for Anim<DecorationLine> {
    /// A decoration line that never moves.
    fn from(line: DecorationLine) -> Self {
        Self::constant(line)
    }
}

fn interpolate_style(
    from: &DecorationLine,
    to: &DecorationLine,
    t: f32,
    cx: &InterpolateContext,
) -> DecorationStyle {
    match (&from.style, &to.style) {
        (DecorationStyle::Solid, DecorationStyle::Solid) => DecorationStyle::Solid,
        (DecorationStyle::Double { gap: a }, DecorationStyle::Double { gap: b }) => {
            let gap = if let (None, None) = (a, b) {
                None
            } else {
                Some(sanitise_non_negative(track::lerp(
                    effective_gap(*a, from.thickness),
                    effective_gap(*b, to.thickness),
                    t,
                )))
            };
            DecorationStyle::Double { gap }
        }
        (
            DecorationStyle::Dotted {
                gap: ga,
                offset: oa,
            },
            DecorationStyle::Dotted {
                gap: gb,
                offset: ob,
            },
        ) => {
            let gap = if let (None, None) = (ga, gb) {
                None
            } else {
                Some(sanitise_non_negative(track::lerp(
                    effective_gap(*ga, from.thickness),
                    effective_gap(*gb, to.thickness),
                    t,
                )))
            };
            DecorationStyle::Dotted {
                gap,
                offset: sanitise_signed(track::lerp(sanitise_signed(*oa), sanitise_signed(*ob), t)),
            }
        }
        (
            DecorationStyle::Dashed {
                pattern: pa,
                offset: oa,
            },
            DecorationStyle::Dashed {
                pattern: pb,
                offset: ob,
            },
        ) => {
            let pattern = if let (None, None) = (pa, pb) {
                None
            } else {
                let a_pat = pa.clone().unwrap_or_else(|| {
                    DashPattern::dashed(3.0 * from.thickness, 2.0 * from.thickness)
                });
                let b_pat = pb
                    .clone()
                    .unwrap_or_else(|| DashPattern::dashed(3.0 * to.thickness, 2.0 * to.thickness));
                Some(a_pat.interpolate(&b_pat, t, cx))
            };
            DecorationStyle::Dashed {
                pattern,
                offset: sanitise_signed(track::lerp(sanitise_signed(*oa), sanitise_signed(*ob), t)),
            }
        }
        (DecorationStyle::Wavy { wave: wa }, DecorationStyle::Wavy { wave: wb }) => {
            let wave = if let (None, None) = (wa, wb) {
                None
            } else {
                let a_w = effective_wave(*wa, from.thickness);
                let b_w = effective_wave(*wb, to.thickness);
                Some(a_w.interpolate(&b_w, t, cx))
            };
            DecorationStyle::Wavy { wave }
        }
        _ => {
            if t < 0.5 {
                from.style.clone()
            } else {
                to.style.clone()
            }
        }
    }
}

impl crate::Compose for DecorationLine {}

impl Interpolate for DecorationLine {
    /// Interpolates two decoration lines:
    ///
    /// - `thickness` blends linearly (clamping negative overshoot to `0.0`).
    /// - `color` blends in `cx.colors`.
    /// - Matching style variants blend their parameters smoothly (`gap`,
    ///   `offset`, `DashPattern`, `Wave`); differing style variants, `cap`, and
    ///   `clip_ends` switch discretely at `t = 0.5`.
    /// - Exact endpoints (`t == 0.0`, `t == 1.0`) preserve authored values.
    fn interpolate(&self, to: &Self, t: f32, cx: &InterpolateContext) -> Self {
        if t == 0.0 {
            return self.clone();
        }
        if t == 1.0 {
            return to.clone();
        }

        let thickness = sanitise_non_negative(track::lerp(self.thickness, to.thickness, t));
        let color = sanitise_color(structured::interpolate_color(
            self.color, to.color, t, cx.colors,
        ));
        let cap = if t < 0.5 { self.cap } else { to.cap };
        let clip_ends = if t < 0.5 {
            self.clip_ends
        } else {
            to.clip_ends
        };
        let style = interpolate_style(self, to, t, cx);

        Self {
            style,
            thickness,
            color,
            cap,
            clip_ends,
        }
    }
}

impl Target for DecorationLine {
    type Output = Self;
    type Options = ColorAnimation;

    fn animate(
        self,
        motion: &Motion,
        key: MotionKey,
        curve: &Curve,
        options: ColorAnimation,
    ) -> Anim<Self> {
        motion.transition_with(
            key,
            curve,
            self,
            InterpolateContext::DEFAULT.with_colors(options),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::time::Duration;

    use iced_core::{Color, Point};

    use super::*;
    use crate::color::{Interpolation, RectangularSpace};
    use crate::testing::FrameClock;
    use crate::{Curve, Motion, TimingFunction, key};

    const CX: InterpolateContext = InterpolateContext::DEFAULT;

    fn hash_line(line: &DecorationLine) -> u64 {
        let mut h = DefaultHasher::new();
        line.hash_exact(&mut h);
        h.finish()
    }

    #[test]
    fn wavy_path_matches_sine_to_within_one_thousandth_of_amplitude() {
        let cases = [
            // (length, wavelength, amplitude, phase)
            (120.0_f32, 20.0_f32, 6.0_f32, 0.0_f32),
            (73.5, 16.0, 4.0, 0.0),       // partial trailing wavelength
            (85.0, 18.0, 5.0, 0.37),      // partial leading + trailing
            (60.0, 12.0, 3.0, -0.22),     // negative phase
            (10.0, 20.0, 4.0, 0.15),      // shorter than half a wave
            (5.0, 40.0, 8.0, 0.05),       // shorter than a single quarter
            (100.0, 15.0, 15.0, 123.456), // steep wave + large phase
        ];

        for (len, lam, amp, phase) in cases {
            let wave = Wave::new(lam, amp).with_phase(phase);
            let path =
                PathData::wavy(Point::new(10.0, 50.0), Point::new(10.0 + len, 50.0), wave).unwrap();

            // Exact [start, end] x-termination.
            let first = path.subpaths[0].segments.first().unwrap().p0;
            let last = path.subpaths[0].segments.last().unwrap().p3;
            assert!(
                (first.x - 10.0).abs() < 1e-3,
                "start x mismatch for {cases:?}: {first:?}"
            );
            assert!(
                (last.x - (10.0 + len)).abs() < 1e-3,
                "end x mismatch: {last:?}"
            );

            // Dense sweep across every cubic verifying vertical error < 0.001 * amplitude.
            let mut max_err = 0.0_f64;
            for seg in &path.subpaths[0].segments {
                for step in 0..=40 {
                    let t = f64::from(step) / 40.0;
                    let p = seg.eval_f64(t);
                    let s = p[0] - 10.0;
                    assert!(
                        s >= -1e-3 && s <= f64::from(len) + 1e-3,
                        "s out of bounds: {s}"
                    );
                    let expected_y = 50.0
                        + f64::from(amp)
                            * (std::f64::consts::TAU * (s / f64::from(lam) + f64::from(phase)))
                                .sin();
                    let err = (p[1] - expected_y).abs();
                    max_err = max_err.max(err);
                }
            }
            assert!(
                max_err < 0.001 * f64::from(amp),
                "case ({len}, {lam}, {amp}, {phase}): max_err = {max_err} (limit {})",
                0.001 * f64::from(amp)
            );
        }
    }

    #[test]
    fn wavy_path_has_c1_tangent_and_g2_zero_crossing_continuity() {
        let wave = Wave::new(24.0, 6.0);
        let path = PathData::wavy(Point::new(0.0, 0.0), Point::new(48.0, 0.0), wave).unwrap();
        let segs = &path.subpaths[0].segments;
        assert_eq!(segs.len(), 8, "2 full wavelengths = 8 quarter cubics");

        // Every joint matches in position and tangent direction (C1).
        for pair in segs.windows(2) {
            assert_eq!(pair[0].p3, pair[1].p0);
            let d_out = pair[0].derivative(1.0);
            let d_in = pair[1].derivative(0.0);
            let len_out = (d_out.x * d_out.x + d_out.y * d_out.y).sqrt();
            let len_in = (d_in.x * d_in.x + d_in.y * d_in.y).sqrt();
            let cross = (d_out.x * d_in.y - d_out.y * d_in.x).abs() / (len_out * len_in);
            assert!(cross < 1e-5, "C1 tangent mismatch: cross = {cross}");
        }

        // Exact G2 zero curvature at zero crossing (t = 0 of Q0):
        // κ(0) ∝ x'(0) y''(0) - y'(0) x''(0) == 0.
        let q0 = segs[0];
        let d1x = 3.0 * f64::from(q0.p1.x - q0.p0.x);
        let d1y = 3.0 * f64::from(q0.p1.y - q0.p0.y);
        let d2x = 6.0 * f64::from(q0.p2.x - 2.0 * q0.p1.x + q0.p0.x);
        let d2y = 6.0 * f64::from(q0.p2.y - 2.0 * q0.p1.y + q0.p0.y);
        let kappa0 = (d1x * d2y - d1y * d2x) / (d1x * d1x + d1y * d1y).powf(1.5);
        assert!(kappa0.abs() < 1e-5, "zero crossing curvature: {kappa0}");

        // Exact G2 curvature at crest (t = 1 of Q0):
        // For y(s) = A sin(ω s), κ_crest = -A ω².
        let e1x = 3.0 * f64::from(q0.p3.x - q0.p2.x);
        let e1y = 3.0 * f64::from(q0.p3.y - q0.p2.y);
        let e2x = 6.0 * f64::from(q0.p3.x - 2.0 * q0.p2.x + q0.p1.x);
        let e2y = 6.0 * f64::from(q0.p3.y - 2.0 * q0.p2.y + q0.p1.y);
        let kappa1 = (e1x * e2y - e1y * e2x) / (e1x * e1x + e1y * e1y).powf(1.5);
        let omega = std::f64::consts::TAU / 24.0;
        let expected_kappa = -6.0 * omega * omega;
        assert!(
            (kappa1 - expected_kappa).abs() < 1e-4,
            "crest curvature {kappa1} vs expected {expected_kappa}"
        );
    }

    #[test]
    fn wavy_path_orientations_and_fallbacks() {
        let wave = Wave::new(20.0, 5.0);

        // Vertical downward (u = (0, 1), n = (-1, 0)).
        let vert = PathData::wavy(Point::new(50.0, 0.0), Point::new(50.0, 40.0), wave).unwrap();
        let b = vert.bounds();
        assert!(
            (b.x - 45.0).abs() < 0.1 && (b.width - 10.0).abs() < 0.1,
            "{b:?}"
        );
        assert!(
            (b.y - 0.0).abs() < 0.1 && (b.height - 40.0).abs() < 0.1,
            "{b:?}"
        );

        // Diagonal 45°: verify exact perpendicular displacement against sine.
        let start = Point::new(10.0, 20.0);
        let end = Point::new(70.0, 80.0);
        let diag = PathData::wavy(start, end, wave).unwrap();
        let dx = 60.0_f64;
        let dy = 60.0_f64;
        let len = dx.hypot(dy);
        let (ux, uy) = (dx / len, dy / len);
        let (nx, ny) = (-uy, ux);
        for seg in &diag.subpaths[0].segments {
            let p = seg.eval_f64(0.5);
            let rx = p[0] - 10.0;
            let ry = p[1] - 20.0;
            let s = rx * ux + ry * uy;
            let d = rx * nx + ry * ny;
            let expected = 5.0 * (std::f64::consts::TAU * s / 20.0).sin();
            assert!((d - expected).abs() < 0.01, "diag err: {d} vs {expected}");
        }

        // Amplitude 0 or wavelength 0 -> straight line.
        let flat_a =
            PathData::wavy(Point::ORIGIN, Point::new(40.0, 0.0), Wave::new(10.0, 0.0)).unwrap();
        assert_eq!(flat_a.segment_count(), 1);
        assert!(flat_a.subpaths[0].segments[0].is_line());

        let flat_l =
            PathData::wavy(Point::ORIGIN, Point::new(40.0, 0.0), Wave::new(0.0, 5.0)).unwrap();
        assert_eq!(flat_l.segment_count(), 1);

        // Errors.
        assert_eq!(
            PathData::wavy(Point::new(1.0, 1.0), Point::new(1.0, 1.0), wave),
            Err(PathError::Empty)
        );
        assert_eq!(
            PathData::wavy(Point::new(f32::NAN, 0.0), Point::new(10.0, 0.0), wave),
            Err(PathError::NonFinite)
        );
        assert_eq!(
            PathData::wavy(
                Point::ORIGIN,
                Point::new(1_000_000.0, 0.0),
                Wave::new(1.0, 2.0)
            ),
            Err(PathError::TooManySegments)
        );
    }

    #[test]
    fn decoration_line_extents_caps_bounds_and_animation() {
        let solid = DecorationLine::solid(2.0, Color::BLACK);
        assert_eq!(solid.effective_cap(), StrokeCap::Butt);
        assert_eq!(solid.perpendicular_extent(), 1.0);

        let dbl = DecorationLine::double(2.0, Color::BLACK);
        assert_eq!(dbl.effective_cap(), StrokeCap::Butt);
        assert_eq!(dbl.perpendicular_extent(), 3.0, "T + T/2 = 2 + 1");

        let dot = DecorationLine::dotted(4.0, Color::BLACK);
        assert_eq!(dot.effective_cap(), StrokeCap::Round);
        assert_eq!(dot.perpendicular_extent(), 2.0);
        // Dotted !clip_ends on [0, 20] with T=4, gap=4 (pitch=8) puts dots at 2, 10, 18.
        let dot_path = dot.to_path(Point::ORIGIN, Point::new(20.0, 0.0)).unwrap();
        assert_eq!(dot_path.subpath_count(), 3);
        assert!((dot_path.subpaths[0].segments[0].p0.x - 2.0).abs() < 1e-4);
        assert!((dot_path.subpaths[1].segments[0].p0.x - 10.0).abs() < 1e-4);
        assert!((dot_path.subpaths[2].segments[0].p0.x - 18.0).abs() < 1e-4);

        // Short dotted line (L < T) puts a single midpoint dot.
        let short_dot = dot.to_path(Point::ORIGIN, Point::new(2.0, 0.0)).unwrap();
        assert_eq!(short_dot.subpath_count(), 1);
        assert!((short_dot.subpaths[0].segments[0].p0.x - 1.0).abs() < 1e-4);

        let wavy = DecorationLine::wavy(2.0, Color::BLACK);
        assert_eq!(wavy.effective_cap(), StrokeCap::Round);
        assert_eq!(wavy.perpendicular_extent(), 3.0 + 1.0);

        // Ink bounds include caps & perpendicular extent.
        let bounds = wavy.ink_bounds(Point::new(10.0, 50.0), Point::new(90.0, 50.0));
        assert!((bounds.x - 9.0).abs() < 1e-3);
        assert!((bounds.width - 82.0).abs() < 1e-3);
        assert!((bounds.y - 46.0).abs() < 1e-3);
        assert!((bounds.height - 8.0).abs() < 1e-3);

        // Exact eq / hash consistency.
        let line_a = DecorationLine::dashed(2.0, Color::BLACK).with_style(
            DecorationStyle::dashed_with_pattern(DashPattern::dashed(6.0, 4.0)).with_offset(1.0),
        );
        let line_b = line_a.clone();
        assert!(line_a.exact_eq(&line_b));
        assert_eq!(hash_line(&line_a), hash_line(&line_b));

        // Interpolation with ColorAnimation & Motion::to_with.
        let from = DecorationLine::wavy(2.0, Color::from_rgb(1.0, 0.0, 0.0))
            .with_style(DecorationStyle::wavy_with(Wave::new(10.0, 2.0)));
        let to = DecorationLine::wavy(6.0, Color::from_rgb(0.0, 0.0, 1.0))
            .with_style(DecorationStyle::wavy_with(Wave::new(20.0, 6.0)));
        let mid = from.interpolate(
            &to,
            0.5,
            &CX.with_colors(ColorAnimation::In(Interpolation::Rectangular(
                RectangularSpace::Srgb,
            ))),
        );
        assert_eq!(mid.thickness(), 4.0);
        assert!((mid.color().r - 0.5).abs() < 1e-4);
        assert!((mid.color().b - 0.5).abs() < 1e-4);
        let DecorationStyle::Wavy {
            wave: Some(mid_wave),
        } = mid.style()
        else {
            panic!("expected wavy");
        };
        assert_eq!(mid_wave.wavelength(), 15.0);
        assert_eq!(mid_wave.amplitude(), 4.0);

        let motion = Motion::new();
        let mut clock = FrameClock::new(&motion);
        let motion_key = key!();
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
        let _ = motion.to_with(motion_key, &curve, from, ColorAnimation::Default);
        let anim = motion.to_with(motion_key, &curve, to.clone(), ColorAnimation::Default);
        assert!(anim.is_animating());
        let _ = clock.run_until_settled();
        assert_eq!(anim.get(), to);
    }

    #[test]
    fn wave_is_animatable_with_sanitised_read() {
        let m = Motion::new();
        let mut clock = FrameClock::new(&m);
        let k = key!();
        let curve = Curve::ease(TimingFunction::Linear, Duration::from_millis(200));
        let start = Wave::new(12.0, 3.0).with_phase(0.0);
        let end = Wave::new(24.0, 6.0).with_phase(2.0);
        let _ = m.to(k, &curve, start);
        let anim = m.to(k, &curve, end);
        let _ = clock.run(6);
        let mid = anim.get();
        assert!(mid.wavelength() > 12.0 && mid.wavelength() < 24.0);
        assert!(mid.amplitude() > 3.0 && mid.amplitude() < 6.0);
        assert!(mid.phase() > 0.0 && mid.phase() < 2.0);
        let _ = clock.run_until_settled();
        assert_eq!(anim.get(), end);

        // Negative overshoot on Wave::read clamps wavelength and amplitude >= 0.
        let clamped = Wave::read(&[-5.0, f32::NAN, -1.5]);
        assert_eq!(clamped.wavelength(), 0.0);
        assert_eq!(clamped.amplitude(), 0.0);
        assert_eq!(clamped.phase(), -1.5);
    }

    #[test]
    fn d7_wavy_square_cap_ink_bounds_includes_sqrt2_perpendicular_reach() {
        let line = DecorationLine::wavy(10.0, Color::BLACK)
            .with_style(DecorationStyle::wavy_with(Wave::new(20.0, 10.0)))
            .with_cap(StrokeCap::Square)
            .with_clip_ends(false);
        let bounds = line.ink_bounds(Point::new(0.0, 50.0), Point::new(100.0, 50.0));
        let expected_perp = 10.0 + 5.0 * std::f32::consts::SQRT_2;
        assert!(
            (bounds.y - (50.0 - expected_perp)).abs() < 1e-3,
            "D7: expected y ~ {}, got {bounds:?}",
            50.0 - expected_perp
        );
        assert!(
            (bounds.height - 2.0 * expected_perp).abs() < 1e-3,
            "D7: expected height ~ {}, got {bounds:?}",
            2.0 * expected_perp
        );
    }
}
