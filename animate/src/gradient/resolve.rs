//! A gradient resolved for one box: geometry, fixed-up stops, segments
//! ready to interpolate, and the integrals the footprint filter reads.

use std::sync::Arc;

use iced_core::Size;

use super::color::{self, Decoder, InSpace, Invalid};
use super::field::Field;
use super::{
    CircleSize, Corner, Direction, EllipseSize, Ending, Extent, Gradient, Item, MAX_ITEMS, Shape,
    Side,
};

/// How the destination stores colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Encoding {
    /// Gamma-encoded sRGB, premultiplied after encoding: iced's
    /// `web-colors`, the default on both backends.
    #[default]
    Srgb,
    /// Linear-light sRGB, premultiplied: a gamma-correcting target.
    Linear,
}

/// The colour between two adjacent stops, `start..end` of the gradient
/// line, and its integrals.
///
/// Colours `c0`/`c1` are in the interpolation space, premultiplied (all
/// but a polar space's hue), with missing components filled and the hue
/// fixed up for this pair of stops. `m0`/`m1` are the integrals over the
/// segment of the decoded colour `g` (premultiplied, storage encoding) and
/// of `(u − start)·g`. Sums over runs of whole segments come from the
/// [`Resolved`]'s moment tree (built by `resolve::moment_tree`), not from prefix sums.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    /// Where it starts on the line.
    pub start: f32,
    /// Where it ends.
    pub end: f32,
    /// Where the colour's parameter starts: the stop pair's start. A
    /// segment is a stop pair's interval or a piece of it (cut where the
    /// decoded colour needs it, see `filter::split`); every piece keeps its
    /// pair's parameter, so the colour is the pair's wherever it is cut.
    pub origin: f32,
    /// `1 / length` of the stop pair, `0` for a hard stop (zero length).
    pub inv_len: f32,
    /// The hint's exponent `ln 0.5 / ln H`: `1` is linear, `0` the limit
    /// at `H = 0`, `+∞` the limit at `H = 1`.
    pub hint: f32,
    /// The colour at the start.
    pub c0: [f32; 4],
    /// The colour at the end.
    pub c1: [f32; 4],
    /// `∫ g` over the segment.
    pub m0: [f32; 4],
    /// `∫ (u − start) g` over the segment.
    pub m1: [f32; 4],
    /// Whether its colour is the same throughout.
    pub constant: bool,
}

/// One repetition of a repeating gradient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Period {
    /// The first stop's position: where a period starts.
    pub(crate) first: f32,
    /// Its length.
    pub(crate) length: f32,
}

/// A [`Gradient`] resolved for one gradient box. See the module docs.
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    pub(crate) field: Field,
    /// The field origin's position on the line, from its start (see
    /// [`origin_t`](Self::origin_t)): every `t`, stop and segment position
    /// here is measured from it.
    pub(crate) origin_t: f64,
    pub(crate) line_length: f32,
    pub(crate) segments: Arc<[Segment]>,
    pub(crate) decoder: Decoder,
    /// Before the first stop and after the last (non-repeating).
    pub(crate) before: [f32; 4],
    pub(crate) after: [f32; 4],
    /// Sums of whole segments' moments, as a binary tree in heap order
    /// (built by `resolve::moment_tree`): `[Σ m0, Σ (m1 + (start − first)·m0)]` per
    /// node, each about the start of its own first segment.
    pub(crate) moments: Arc<[[[f32; 4]; 2]]>,
    /// The total `Σ m0` over every segment.
    pub(crate) total0: [f32; 4],
    /// `∫ (u − first)·g` over one period of a repeating gradient.
    pub(crate) period1: [f32; 4],
    pub(crate) period: Option<Period>,
    /// A conic gradient's integrals of the line over one turn, `[0, 360)`.
    pub(crate) turn0: [f32; 4],
    pub(crate) turn1: [f32; 4],
    /// One colour throughout (premultiplied, storage encoding).
    pub(crate) solid: Option<[f32; 4]>,
    /// Nothing to paint: the gradient box is empty.
    pub(crate) empty: bool,
    /// Every integral (segment moments, prefix sums, period and turn
    /// totals) is finite. Not so for a line some 10¹⁹ units long, whose
    /// second moments overflow `f32`: the filter then takes the centre's
    /// colour rather than integrate (`filter::limit`).
    pub(crate) finite: bool,
    /// The positions every `f32` one here is narrowed from, in `f64`: what
    /// [`measured_from`](Self::measured_from) measures afresh.
    pub(crate) exact: Arc<Exact>,
}

/// A resolved gradient's positions on its line in `f64`, measured from
/// the line's start (CSS's `0%`; a radial or conic centre): stops, hints
/// and segment bounds as CSS places them, before any is narrowed to `f32`
/// (review round 8). The `f32` positions of a [`Resolved`] are these less
/// its [`origin_t`](Resolved::origin_t), subtracted here and only then
/// narrowed, so near the field's origin they keep `f32`'s precision
/// however far the line's other stops are.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Exact {
    /// Per segment: its start, its end and its stop pair's start (the
    /// colour's parameter origin).
    pub(crate) positions: Vec<[f64; 3]>,
    /// Direction used to place linear stops before narrowing the local field.
    direction: [f64; 2],
    /// Original radial axis ratio, before narrowing.
    radial_ratio: f64,
    /// A radial centre or linear line's start (CSS's `0%`) in box coordinates, `f64`.
    pub(crate) start: [f64; 2],
    /// A repeating gradient's first stop and period, `f64`.
    pub(crate) period: Option<(f64, f64)>,
}

impl Exact {
    /// The segments placed with their positions measured from `origin_t`
    /// on the line, subtracted in `f64` and then narrowed; and the period,
    /// its start measured alike. A repeating gradient's positions are
    /// moved by the whole periods that bring its first stop nearest
    /// `origin_t` (in `f64`, a fused multiply-add: the phase is kept to
    /// `f64`'s rounding of `origin_t` itself), so a point near the origin
    /// is near a period of the table however many periods from the first
    /// stop it is.
    fn place(&self, template: &[Segment], origin_t: f64) -> (Arc<[Segment]>, Option<Period>) {
        // `pos'` = `(pos − first) + first'` for a repeating gradient,
        // `pos − origin_t` otherwise: one rounding of a small value each.
        let (base, first) = match self.period {
            Some((first, length)) => {
                let k = ((origin_t - first) / length).round();
                let k = if k.is_finite() { k } else { 0.0 };
                (first, (-k).mul_add(-length, first - origin_t))
            }
            None => (origin_t, 0.0),
        };
        let at = |pos: f64| ((pos - base) + first) as f32;
        let segments = template
            .iter()
            .zip(&self.positions)
            .map(|(segment, [start, end, origin])| Segment {
                start: at(*start),
                end: at(*end),
                origin: at(*origin),
                ..*segment
            })
            .collect();
        let period = self.period.map(|(_, length)| Period {
            first: first as f32,
            length: length as f32,
        });
        (segments, period)
    }
}

impl Resolved {
    /// The geometry.
    #[must_use]
    pub fn field(&self) -> Field {
        self.field
    }

    /// Box-space measuring point before narrowing a radial or conic centre
    /// to the field's public `f32` coordinates.
    #[must_use]
    pub fn field_origin(&self) -> [f64; 2] {
        match self.field {
            Field::Radial { .. } | Field::Conic { .. } => self.exact.start,
            Field::ZeroWidth { .. } => [self.exact.start[0], 0.0],
            _ => self.field.origin().map(f64::from),
        }
    }

    /// The gradient line's length (100%), in line units.
    #[must_use]
    pub fn line_length(&self) -> f32 {
        self.line_length
    }

    /// The segments, in order along the line.
    #[must_use]
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Whether the gradient box is empty, so nothing is painted (CSS
    /// Backgrounds 3: an image of zero width or height draws nothing).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.empty
    }

    /// The colour, when it is one colour throughout.
    #[must_use]
    pub fn solid(&self) -> Option<[f32; 4]> {
        self.solid
    }

    /// Whether every integral the filter uses is finite (not so for a line
    /// some 10¹⁹ units long, whose second moments overflow `f32`).
    #[must_use]
    pub fn finite_integrals(&self) -> bool {
        self.finite
    }

    /// Where the field's [`origin`](Field::origin) is on the gradient
    /// line, measured from the line's start (CSS's `0%`, the corner a
    /// linear gradient's line starts at): add it to a `t` of this
    /// gradient ([`Field::t`], [`sample`](Self::sample), a
    /// [`Segment`]'s positions) for the position CSS gives it (to whole
    /// periods, for a repeating gradient measured from a point other than
    /// its first stop: see [`measured_from`](Self::measured_from)). For a
    /// linear gradient as resolved, its first stop's position (to the
    /// rounding of the origin to `f32` box coordinates), or where the
    /// point it is [`measured_from`](Self::measured_from) is. For a
    /// [`Field::RadialWindow`] this is its reference radius. All other
    /// fields use zero.
    #[must_use]
    pub fn origin_t(&self) -> f64 {
        self.origin_t
    }

    /// The same gradient measured from the point `origin` (box
    /// coordinates, `f64`) of a linear line: its field's origin there (to
    /// `f32` box coordinates), [`origin_t`](Self::origin_t) where `origin`
    /// is on the line, and every stop, hint, segment bound and the
    /// period's start measured from it — subtracted in `f64` from the
    /// positions CSS gives them, and only then narrowed to `f32` (review
    /// round 8). So the stops near `origin` keep `f32`'s precision
    /// however far the line's other stops are from them (a stop 1e9
    /// before `blue 0, green 100px` no longer rounds them to multiples of
    /// 64), and the whole-segment moments, which are sums local to their
    /// segments (see `moment_tree`), are shared unchanged. A repeating
    /// line's positions are moved by whole periods as well, to the period
    /// nearest `origin` (its phase kept in `f64`).
    ///
    /// The gradient is the same function of the plane wherever it is
    /// measured from, to `f32`'s rounding near the origin: a renderer
    /// measures from a point near what it draws, and hands the shader and
    /// the filter points relative to that same point (placed exactly, see
    /// `iced_texture_cache`'s `Device::localise`).
    ///
    /// Returns `None` for other shapes, solid or empty gradients, and
    /// nonfinite origins. Renderers use [`Self::measured_for_pixels`]
    /// to place distant radial fields as well.
    #[must_use]
    pub fn measured_from(&self, origin: [f64; 2]) -> Option<Resolved> {
        let Field::Linear { direction, .. } = self.field else {
            return None;
        };
        if self.solid.is_some() || self.empty || !origin.iter().all(|v| v.is_finite()) {
            return None;
        }
        let d = self.exact.direction;
        let s = self.exact.start;
        let origin_t = (origin[0] - s[0]) * d[0] + (origin[1] - s[1]) * d[1];
        if !origin_t.is_finite() {
            return None;
        }
        let template = Arc::clone(&self.segments);
        let (segments, period) = self.exact.place(&template, origin_t);
        Some(Resolved {
            field: Field::Linear {
                origin: origin.map(crate::spring::saturate),
                direction,
            },
            origin_t,
            segments,
            period,
            ..self.clone()
        })
    }

    /// Measures a gradient for rendering near `origin`, with a logical
    /// pixel of size `step`. At large radii, keep only the change in
    /// distance on the local line so pixel offsets and repeat phase survive.
    #[must_use]
    pub fn measured_for_pixels(&self, origin: [f64; 2], step: f64) -> Option<Self> {
        let ratio = match self.field {
            Field::Radial { .. } | Field::ZeroWidth { .. } | Field::RadialWindow { .. } => {
                self.exact.radial_ratio
            }
            _ => return self.measured_from(origin),
        };
        if self.solid.is_some() || self.empty {
            return None;
        }
        let start = self.exact.start;
        let delta = [origin[0] - start[0], (origin[1] - start[1]) * ratio];
        let radius = delta[0].hypot(delta[1]);
        // A few thousand pixel widths from the centre, f32 spacing
        // approaches a thousandth of a pixel. Keep the ordinary near-centre
        // geometry and its exact disk integration there.
        if !(step > 0.0
            && (ratio as f32).is_finite()
            && radius.is_finite()
            && (radius.recip() as f32).is_finite()
            && radius > 8192.0 * step * ratio.max(1.0))
        {
            return None;
        }
        let (segments, period) = self.exact.place(&self.segments, radius);
        Some(Self {
            field: Field::RadialWindow {
                origin: origin.map(crate::spring::saturate),
                normal: delta.map(|d| (d / radius) as f32),
                inverse_radius: (1.0 / radius) as f32,
                ratio: ratio as f32,
            },
            origin_t: radius,
            segments,
            period,
            ..self.clone()
        })
    }

    /// The period of a repeating gradient, in line units.
    #[must_use]
    pub fn period(&self) -> Option<f32> {
        self.period.map(|p| p.length)
    }

    /// The colour at `t` on the line: premultiplied, storage encoding.
    #[must_use]
    pub fn sample(&self, t: f32) -> [f32; 4] {
        if let Some(solid) = self.solid {
            return solid;
        }
        let t = match self.period {
            Some(period) => period.first + (t - period.first).rem_euclid(period.length),
            None => t,
        };
        let segments = &self.segments;
        let (Some(first), Some(last)) = (segments.first(), segments.last()) else {
            return self.before;
        };
        if t < first.start {
            return self.before;
        }
        if t >= last.end {
            // Right-continuous at the last stop; a repeating gradient never
            // gets here (its `t` is below `first + length`).
            return self.after;
        }
        let k = super::filter::find(segments, t);
        sample_in(&segments[k], t, &self.decoder)
    }
}

/// The colour of `segment` at `u`, `start ≤ u ≤ end` (clamped).
pub(crate) fn sample_in(segment: &Segment, u: f32, decoder: &Decoder) -> [f32; 4] {
    if segment.constant {
        return decoder.decode(segment.c0);
    }
    let p = ((u - segment.origin) * segment.inv_len).clamp(0.0, 1.0);
    let c = ease(p, segment.hint);
    let mix = |a: f32, b: f32| a + (b - a) * c;
    decoder.decode([
        mix(segment.c0[0], segment.c1[0]),
        mix(segment.c0[1], segment.c1[1]),
        mix(segment.c0[2], segment.c1[2]),
        mix(segment.c0[3], segment.c1[3]),
    ])
}

/// CSS Images 4 §3.5.2's `C = P^(log_H 0.5)`, with its limits at `H = 0`
/// (exponent 0) and `H = 1` (exponent `+∞`).
pub(crate) fn ease(p: f32, exponent: f32) -> f32 {
    if exponent == 1.0 {
        p
    } else if exponent == 0.0 {
        if p > 0.0 { 1.0 } else { 0.0 }
    } else if exponent == f32::INFINITY {
        if p < 1.0 { 0.0 } else { 1.0 }
    } else if p <= 0.0 {
        0.0
    } else {
        p.powf(exponent)
    }
}

fn hint_exponent(h: f64) -> f32 {
    if h <= 0.0 {
        return 0.0;
    }
    if h >= 1.0 {
        return f32::INFINITY;
    }
    let e = 0.5_f64.ln() / h.ln();
    if e > 65_536.0 {
        f32::INFINITY
    } else if e < 1.0 / 65_536.0 {
        0.0
    } else {
        e as f32
    }
}

/// The angle of a linear gradient, degrees clockwise from up.
pub(crate) fn linear_angle(direction: Direction, size: Size) -> f64 {
    match direction {
        Direction::Angle(angle) => f64::from(angle.0),
        Direction::To(Side::Top) => 0.0,
        Direction::To(Side::Right) => 90.0,
        Direction::To(Side::Bottom) => 180.0,
        Direction::To(Side::Left) => 270.0,
        Direction::ToCorner(corner) => {
            // Perpendicular to the diagonal between the neighbouring
            // corners, into the corner's quadrant.
            let a = f64::from(size.height)
                .atan2(f64::from(size.width))
                .to_degrees();
            match corner {
                Corner::TopRight => a,
                Corner::BottomRight => 180.0 - a,
                Corner::BottomLeft => 180.0 + a,
                Corner::TopLeft => 360.0 - a,
            }
        }
    }
}

/// The radii of a radial gradient's ending shape, or an error.
pub(crate) fn radii(
    ending: &Ending,
    centre: [f64; 2],
    bounds: Size,
) -> Result<(f64, f64, bool), Invalid> {
    let (w, h) = (f64::from(bounds.width), f64::from(bounds.height));
    let sx = [centre[0].abs(), (w - centre[0]).abs()];
    let sy = [centre[1].abs(), (h - centre[1]).abs()];
    let (sxc, sxf) = (sx[0].min(sx[1]), sx[0].max(sx[1]));
    let (syc, syf) = (sy[0].min(sy[1]), sy[0].max(sy[1]));
    let axis = |extent: Extent, closest: f64, farthest: f64| match extent {
        Extent::ClosestSide => closest,
        Extent::FarthestSide => farthest,
        Extent::ClosestCorner => closest * std::f64::consts::SQRT_2,
        Extent::FarthestCorner => farthest * std::f64::consts::SQRT_2,
    };
    Ok(match ending {
        Ending::Circle(size) => {
            let r = match size {
                CircleSize::Extent(Extent::ClosestSide) => sxc.min(syc),
                CircleSize::Extent(Extent::FarthestSide) => sxf.max(syf),
                CircleSize::Extent(Extent::ClosestCorner) => sxc.hypot(syc),
                CircleSize::Extent(Extent::FarthestCorner) => sxf.hypot(syf),
                CircleSize::Radius(radius) => {
                    if !radius.is_finite() {
                        return Err(Invalid::NotFinite);
                    }
                    let r = radius.resolve_wide(w.hypot(h) / std::f64::consts::SQRT_2);
                    if r < 0.0 {
                        return Err(Invalid::Negative);
                    }
                    r
                }
            };
            (r, r, true)
        }
        Ending::Ellipse(size) => match size {
            EllipseSize::Extent(extent) => {
                (axis(*extent, sxc, sxf), axis(*extent, syc, syf), false)
            }
            EllipseSize::Extents(x, y) => (axis(*x, sxc, sxf), axis(*y, syc, syf), false),
            EllipseSize::Radii(rx, ry) => {
                if !rx.is_finite() || !ry.is_finite() {
                    return Err(Invalid::NotFinite);
                }
                let (rx, ry) = (rx.resolve_wide(w), ry.resolve_wide(h));
                if rx < 0.0 || ry < 0.0 {
                    return Err(Invalid::Negative);
                }
                (rx, ry, false)
            }
        },
    })
}

struct Stop {
    color: InSpace,
    at: f64,
}

#[allow(clippy::too_many_lines)] // CSS's steps in order: geometry, fix-up, segments, integrals, repetition
pub(crate) fn resolve(
    gradient: &Gradient,
    size: Size,
    encoding: Encoding,
) -> Result<Resolved, Invalid> {
    let items = gradient.items();
    if items.len() > MAX_ITEMS {
        return Err(Invalid::TooManyItems);
    }
    if !items.iter().any(|item| matches!(item, Item::Stop { .. })) {
        return Err(Invalid::NoStops);
    }
    if !size.width.is_finite() || !size.height.is_finite() {
        return Err(Invalid::NotFinite);
    }
    for item in items {
        let offset = match item {
            Item::Stop { at: Some(at), .. } | Item::Hint(at) => &at.0,
            Item::Stop { at: None, .. } => continue,
        };
        if !offset.is_finite() {
            return Err(Invalid::NotFinite);
        }
    }
    let (space, method) = gradient.used_interpolation();
    let decoder = Decoder::new(space, encoding == Encoding::Srgb);
    let empty = Resolved {
        field: Field::Solid,
        origin_t: 0.0,
        line_length: 0.0,
        segments: Arc::from([]),
        moments: Arc::from([]),
        decoder,
        before: [0.0; 4],
        after: [0.0; 4],
        total0: [0.0; 4],
        period1: [0.0; 4],
        period: None,
        turn0: [0.0; 4],
        turn1: [0.0; 4],
        solid: Some([0.0; 4]),
        empty: true,
        finite: true,
        exact: Arc::new(Exact {
            positions: Vec::new(),
            start: [0.0; 2],
            radial_ratio: 1.0,
            direction: [0.0; 2],
            period: None,
        }),
    };
    if size.width <= 0.0 || size.height <= 0.0 {
        return Ok(empty);
    }
    let (w, h) = (f64::from(size.width), f64::from(size.height));

    let mut line_start = [0.0; 2];
    let mut radial_ratio = 1.0;
    let mut line_direction = [0.0; 2];
    // Geometry.
    let mut zero_height = false;
    let (mut field, line_length) = match gradient.shape() {
        Shape::Linear(direction) => {
            let angle = linear_angle(*direction, size);
            if !angle.is_finite() {
                return Err(Invalid::NotFinite);
            }
            let (s, c) = sin_cos_degrees(angle);
            line_direction = [s, -c];
            let length = (w * s).abs() + (h * c).abs();
            // The corner the line starts at (CSS's `0%`); the field's
            // origin moves from it to the first stop once the stops are
            // placed, below.
            let start = [
                if s >= 0.0 { 0.0 } else { size.width },
                if -c >= 0.0 { 0.0 } else { size.height },
            ];
            (
                Field::Linear {
                    origin: start,
                    direction: [s as f32, -c as f32],
                },
                length,
            )
        }
        Shape::Radial(shape) => {
            let centre = position(&shape.center, size)?;
            let (rx, ry, circle) = radii(&shape.ending, centre, size)?;
            line_start = centre;
            radial_ratio = if circle {
                1.0
            } else if ry > 0.0 {
                rx / ry
            } else {
                0.0
            };
            let c = [centre[0] as f32, centre[1] as f32];
            if circle {
                // A zero radius renders as a vanishingly small circle:
                // percentages resolve to 0, lengths still make rings.
                (
                    Field::Radial {
                        centre: c,
                        ratio: 1.0,
                    },
                    rx,
                )
            } else if rx == 0.0 {
                (Field::ZeroWidth { centre: c[0] }, 0.0)
            } else if ry == 0.0 {
                zero_height = true;
                (Field::Solid, rx)
            } else {
                (
                    Field::Radial {
                        centre: c,
                        ratio: (rx / ry) as f32,
                    },
                    rx,
                )
            }
        }
        Shape::Conic { from, center } => {
            if !from.0.is_finite() {
                return Err(Invalid::NotFinite);
            }
            let centre = position(center, size)?;
            line_start = centre;
            (
                Field::Conic {
                    centre: [centre[0] as f32, centre[1] as f32],
                    from: from.0.rem_euclid(360.0),
                },
                360.0,
            )
        }
    };

    // Stop fix-up (CSS Images 4 §3.5.3).
    let (stops, hints) = fix_up(items, line_length, space);

    // A linear field is measured by default from its first stop's point
    // on the line (round 7, decision 2). The point is rounded to `f32`
    // box coordinates, and `origin_t` is where that rounded point is on
    // the line, in `f64`. Every position stays in `f64` from the line's
    // start (`Exact`) and is narrowed only once measured from the origin
    // (round 8): a renderer measures afresh from a point near what it
    // draws (`Resolved::measured_from`), so a stop far from the first one
    // keeps its own precision there.
    let mut origin_t = 0.0;
    if let Field::Linear { origin, .. } = &mut field {
        let d = line_direction;
        let first = stops[0].at;
        let start = origin.map(f64::from);
        line_start = start;
        let moved = [0, 1].map(|i| crate::spring::saturate(start[i] + d[i] * first));
        // As the field measures it: `(p − start)·d` is `(p − origin)·d`
        // plus this.
        origin_t =
            (f64::from(moved[0]) - start[0]) * d[0] + (f64::from(moved[1]) - start[1]) * d[1];
        *origin = moved;
    }

    // Segments, each stop pair resolved, cut (where the decoded colour
    // turns faster than the filter's quadrature follows: a hue route
    // through HSL's sectors, a gamut boundary, a transfer function's knee)
    // and integrated in its own frame, from its midpoint (so a pair as
    // long as two `f32::MAX`s still has finite bounds in it): its pieces'
    // bounds and moments are as precise however far along the line the
    // pair is. Their positions on the line are kept in `f64`.
    let mut template = Vec::with_capacity(stops.len().saturating_sub(1));
    let mut positions = Vec::with_capacity(stops.len().saturating_sub(1));
    let mut integrals = Vec::with_capacity(stops.len().saturating_sub(1));
    for i in 0..stops.len().saturating_sub(1) {
        let (a, b) = (&stops[i], &stops[i + 1]);
        let (c0, c1) = color::pair(&a.color, &b.color, space, method);
        let length = b.at - a.at;
        let hint = match hints[i] {
            Some(hint) if length > 0.0 => hint_exponent((hint - a.at) / length),
            _ => 1.0,
        };
        let c0 = c0.map(|v| v as f32);
        let c1 = c1.map(|v| v as f32);
        let (mid, half) = (a.at + 0.5 * length, (0.5 * length) as f32);
        let pair = Segment {
            start: -half,
            end: half,
            origin: -half,
            inv_len: if length > 0.0 {
                (1.0 / length) as f32
            } else {
                0.0
            },
            hint,
            c0,
            c1,
            m0: [0.0; 4],
            m1: [0.0; 4],
            constant: c0 == c1,
        };
        let pieces = super::filter::split(vec![pair], &decoder);
        let last = pieces.len().saturating_sub(1);
        for (k, mut piece) in pieces.into_iter().enumerate() {
            // ∫ (u − start)·g is the same wherever the piece is measured
            // from: its moments are its own.
            let (m0, m1) = super::filter::segment_integrals(&piece, &decoder);
            piece.m0 = m0.map(|v| v as f32);
            piece.m1 = m1.map(|v| v as f32);
            integrals.push((m0, m1));
            let start = if k == 0 {
                a.at
            } else {
                mid + f64::from(piece.start)
            };
            let end = if k == last {
                b.at
            } else {
                mid + f64::from(piece.end)
            };
            positions.push([start, end, a.at]);
            template.push(piece);
        }
    }
    let own = |stop: &Stop| {
        let (c, _) = color::pair(&stop.color, &stop.color, space, method);
        decoder.decode(c.map(|v| v as f32))
    };
    let before = own(&stops[0]);
    let after = own(stops.last().expect("a stop"));
    let starts: Vec<f64> = positions.iter().map(|[start, _, _]| *start).collect();
    let (moments, (whole0, whole1)) = moment_tree(&starts, &integrals);

    // Repetition: the period, in `f64`, when `f32` holds it (measured from
    // the default origin, as before round 8).
    let mut period = None;
    let mut solid = None;
    if gradient.repeating() {
        let first = stops[0].at;
        let last = stops.last().expect("a stop").at;
        let length = last - first;
        let (near_first, near_last) = (first - origin_t, last - origin_t);
        let representable =
            length > 2f64.powi(-16) * near_first.abs().max(near_last.abs()).max(1.0);
        let fits = (length as f32).is_finite() && (near_first as f32).is_finite();
        if !fits {
            // A period past `f32` (stops some 10³⁸ units apart): no
            // repetition can show, and the line is drawn as it is.
        } else if representable {
            period = Some((first, length));
        } else {
            // CSS Images 3 §3.3: the average of the same stops, evenly
            // spaced an arbitrary distance apart (hints dropped).
            solid = Some(evenly_spaced_average(&stops, space, method, &decoder));
        }
    }
    let exact = Exact {
        positions,
        start: line_start,
        radial_ratio,
        direction: line_direction,
        period,
    };
    let (segments, placed_period) = exact.place(&template, origin_t);

    let mut resolved = Resolved {
        field,
        origin_t,
        line_length: line_length as f32,
        segments,
        moments: moments.into(),
        decoder,
        before,
        after,
        total0: whole0.map(|v| v as f32),
        // About the first segment's start: the first stop's position.
        period1: whole1.map(|v| v as f32),
        period: placed_period,
        turn0: [0.0; 4],
        turn1: [0.0; 4],
        solid,
        empty: false,
        finite: true,
        exact: Arc::new(exact),
    };
    if zero_height && resolved.solid.is_none() {
        if resolved.period.is_some() {
            resolved.solid = Some(average(&resolved));
        } else if !gradient.repeating() {
            resolved.solid = Some(after);
        }
    }
    if resolved.solid.is_none() && field.is_conic() {
        let (t0, t1) = super::filter::turn_integrals(&resolved);
        resolved.turn0 = t0;
        resolved.turn1 = t1;
    }
    let finite = |v: &[f32; 4]| v.iter().all(|c| c.is_finite());
    resolved.finite = resolved
        .segments
        .iter()
        .all(|s| finite(&s.m0) && finite(&s.m1))
        && resolved
            .moments
            .iter()
            .all(|[m0, m1]| finite(m0) && finite(m1))
        && [
            resolved.total0,
            resolved.period1,
            resolved.turn0,
            resolved.turn1,
        ]
        .iter()
        .all(finite);
    Ok(resolved)
}

/// `sin` and `cos` of `angle` degrees, exact on the axes: reduced to its
/// quadrant first, so `to right` is `(1, 0)`, not `(1, 6e-17)` — a tilt
/// that, in a box 1e30 tall, moved the line's start 6e13 along it (review
/// round 6).
pub(crate) fn sin_cos_degrees(angle: f64) -> (f64, f64) {
    let a = angle.rem_euclid(360.0);
    let quadrant = (a / 90.0).floor();
    let (s, c) = (a - 90.0 * quadrant).to_radians().sin_cos();
    // (`rem_euclid` can round up to 360 itself: the first quadrant.)
    match (quadrant as u8) % 4 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// The moment tree of the segments starting at `starts` (their positions
/// on the line in `f64`, see `Exact`) with the integrals `(m0, m1)` (in
/// `f64`):
/// a complete binary tree over `n.next_power_of_two()` leaves in heap order
/// (node 1 the root, node `v`'s children `2v` and `2v + 1`, leaf `k` at
/// `size + k`; node 0 and the leaves past `n` are zero). Each node holds
/// `Σ m0` and `Σ (m1 + (start − first)·m0)` over its segments, `first`
/// its own first segment's start: every sum is of its own segments, about
/// a point among them, so none is a difference of large sums. The filter
/// takes a run of whole segments as `O(log n)` nodes (`filter::whole`),
/// each shifted by its distance from the run's start, which is never more
/// than the run's length: no cancellation however far along the line the
/// run is (review round 6, finding 4: prefix sums from the line's start,
/// subtracted, made five identical greys 1e6 along it 0.35% bright). The
/// shifts are differences of the `f64` positions, so the tree is the same
/// wherever the gradient is measured from (`Resolved::measured_from`
/// shares it). Also returns the root's sums in `f64`.
#[allow(clippy::type_complexity)]
pub(crate) fn moment_tree(
    starts: &[f64],
    integrals: &[([f64; 4], [f64; 4])],
) -> (Vec<[[f32; 4]; 2]>, ([f64; 4], [f64; 4])) {
    let n = starts.len();
    if n == 0 {
        return (Vec::new(), ([0.0; 4], [0.0; 4]));
    }
    let size = n.next_power_of_two();
    let mut tree = vec![([0.0_f64; 4], [0.0_f64; 4]); 2 * size];
    tree[size..size + n].copy_from_slice(integrals);
    // The first segment under node `v`.
    let first = |mut v: usize| {
        while v < size {
            v *= 2;
        }
        v - size
    };
    for v in (1..size).rev() {
        let (left, right) = (tree[2 * v], tree[2 * v + 1]);
        let k = first(2 * v + 1);
        let shift = if k < n {
            starts[k] - starts[first(2 * v)]
        } else {
            0.0
        };
        tree[v] = (
            [0, 1, 2, 3].map(|i| left.0[i] + right.0[i]),
            [0, 1, 2, 3].map(|i| left.1[i] + right.1[i] + shift * right.0[i]),
        );
    }
    let root = tree[1];
    let packed = tree
        .iter()
        .map(|(m0, m1)| [m0.map(|v| v as f32), m1.map(|v| v as f32)])
        .collect();
    (packed, root)
}

fn position(position: &super::Position, size: Size) -> Result<[f64; 2], Invalid> {
    if !position.x.is_finite() || !position.y.is_finite() {
        return Err(Invalid::NotFinite);
    }
    Ok([
        position.x.resolve_wide(f64::from(size.width)),
        position.y.resolve_wide(f64::from(size.height)),
    ])
}

/// The average colour over one period of a repeating gradient: the
/// integral of the line's colour divided by its length.
pub(crate) fn average(resolved: &Resolved) -> [f32; 4] {
    let Some(period) = resolved.period else {
        return resolved.after;
    };
    let inv = 1.0 / f64::from(period.length);
    [0, 1, 2, 3].map(|i| (f64::from(resolved.total0[i]) * inv) as f32)
}

fn evenly_spaced_average(
    stops: &[Stop],
    space: color::ColorSpace,
    method: color::HueMethod,
    decoder: &Decoder,
) -> [f32; 4] {
    if stops.len() < 2 {
        let (c, _) = color::pair(&stops[0].color, &stops[0].color, space, method);
        return decoder.decode(c.map(|v| v as f32));
    }
    let mut sum = [0.0_f64; 4];
    for pair in stops.windows(2) {
        let (c0, c1) = color::pair(&pair[0].color, &pair[1].color, space, method);
        let c0 = c0.map(|v| v as f32);
        let c1 = c1.map(|v| v as f32);
        let segment = Segment {
            start: 0.0,
            end: 1.0,
            origin: 0.0,
            inv_len: 1.0,
            hint: 1.0,
            c0,
            c1,
            m0: [0.0; 4],
            m1: [0.0; 4],
            constant: c0 == c1,
        };
        let (m0, _) = super::filter::segment_integrals(&segment, decoder);
        for i in 0..4 {
            sum[i] += m0[i];
        }
    }
    let n = (stops.len() - 1) as f64;
    sum.map(|v| (v / n) as f32)
}

/// CSS Images 4 §3.5.3. Returns the stops with their positions and, for
/// each interval `i` (between stops `i` and `i + 1`), the hint in it.
///
/// A hint that is not between two stops (first, last, or after another
/// hint) is ignored; this is the typed form of a syntax error.
fn fix_up(items: &[Item], line: f64, space: color::ColorSpace) -> (Vec<Stop>, Vec<Option<f64>>) {
    // Positions resolved, in list order; `None` for an omitted stop.
    let mut list: Vec<(bool, Option<f64>, Option<&super::StopColor>)> = Vec::new();
    for item in items {
        match item {
            Item::Stop { color, at } => list.push((
                true,
                at.as_ref().map(|at| at.0.resolve_wide(line)),
                Some(color),
            )),
            Item::Hint(at) => {
                let after_stop = list.last().is_some_and(|(stop, _, _)| *stop);
                if after_stop {
                    list.push((false, Some(at.0.resolve_wide(line)), None));
                }
            }
        }
    }
    // A trailing hint has no stop after it.
    while list.last().is_some_and(|(stop, _, _)| !*stop) {
        list.pop();
    }
    // 1. The first and last stops.
    if let Some(first) = list.first_mut()
        && first.1.is_none()
    {
        first.1 = Some(0.0);
    }
    if let Some(last) = list.last_mut()
        && last.1.is_none()
    {
        last.1 = Some(line);
    }
    // 2. Nothing before the largest specified position before it.
    let mut largest = f64::NEG_INFINITY;
    for entry in &mut list {
        if let Some(at) = &mut entry.1 {
            if *at < largest {
                *at = largest;
            }
            largest = largest.max(*at);
        }
    }
    // 3. Each positioned item, including a hint, bounds the adjacent run.
    let mut left = 0;
    for right in 1..list.len() {
        if let Some(to) = list[right].1 {
            let from = list[left].1.expect("the first stop is positioned");
            let intervals = (right - left) as f64;
            for (i, entry) in list[left + 1..right].iter_mut().enumerate() {
                entry.1 = Some(from + (to - from) * (i + 1) as f64 / intervals);
            }
            left = right;
        }
    }
    let mut stops = Vec::new();
    let mut hints = Vec::new();
    let mut pending_hint = None;
    for (stop, at, color) in list {
        let at = at.expect("every position is resolved");
        if stop {
            if !stops.is_empty() {
                hints.push(pending_hint.take());
            }
            stops.push(Stop {
                color: color::convert(color.expect("a stop has a colour"), space),
                at,
            });
        } else {
            pending_hint = Some(at);
        }
    }
    (stops, hints)
}

/// A resolved gradient laid out for a GPU shader: the header and the
/// segments as `vec4<f32>`s, in the order `iced_texture_cache`'s
/// `gradient.wgsl` reads them (it mirrors this crate's arithmetic).
#[derive(Debug, Clone, PartialEq)]
pub struct Packed {
    /// [`HEADER_LEN`] vectors: geometry, decoder, period and integrals.
    pub header: [[f32; 4]; HEADER_LEN],
    /// [`SEGMENT_LEN`] vectors per segment.
    pub segments: Vec<[f32; 4]>,
    /// The moment tree (see [`Resolved`]'s `moments`): two vectors per
    /// node, `Σ m0` then `Σ (m1 + (start − first)·m0)`, node 0 first; as
    /// many nodes as twice the header's tree size (`header[7].w`). The
    /// shader reads it right after the segments.
    pub moments: Vec<[f32; 4]>,
}

/// Vectors in a [`Packed`] header.
pub const HEADER_LEN: usize = 16;
/// Vectors per segment in [`Packed::segments`].
pub const SEGMENT_LEN: usize = 6;

impl Resolved {
    /// The gradient as the GPU shader reads it.
    #[must_use]
    pub fn packed(&self) -> Packed {
        let mut header = [[0.0_f32; 4]; HEADER_LEN];
        let (h0, h1) = match self.field {
            // The origin (`h0.yz`) is the CPU's: the shader is handed
            // points relative to it.
            Field::Linear { origin, direction } => (
                [0.0, origin[0], origin[1], 0.0],
                [direction[0], direction[1], 0.0, 0.0],
            ),
            Field::Radial { centre, ratio } => ([1.0, centre[0], centre[1], ratio], [0.0; 4]),
            Field::RadialWindow {
                origin,
                normal,
                inverse_radius,
                ratio,
            } => (
                [5.0, origin[0], origin[1], ratio],
                [normal[0], normal[1], inverse_radius, 0.0],
            ),
            Field::ZeroWidth { centre } => ([2.0, centre, 0.0, 0.0], [0.0; 4]),
            Field::Solid => ([3.0, 0.0, 0.0, 0.0], [0.0; 4]),
            Field::Conic { centre, from } => ([4.0, centre[0], centre[1], from], [0.0; 4]),
        };
        header[0] = h0;
        header[1] = h1;
        let d = &self.decoder;
        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        header[2] = [
            d.kind as u32 as f32,
            flag(d.encode),
            flag(d.passthrough),
            0.0,
        ];
        for row in 0..3 {
            header[3 + row] = [
                d.matrix[row * 3],
                d.matrix[row * 3 + 1],
                d.matrix[row * 3 + 2],
                0.0,
            ];
        }
        let (has_period, first, length) = match self.period {
            Some(p) => (1.0, p.first, p.length),
            None => (0.0, 0.0, 0.0),
        };
        header[6] = [self.segments.len() as f32, has_period, first, length];
        header[7] = [
            flag(self.solid.is_some()),
            flag(self.empty),
            flag(self.finite),
            (self.moments.len() / 2) as f32,
        ];
        header[8] = self.solid.unwrap_or([0.0; 4]);
        header[9] = self.before;
        header[10] = self.after;
        header[11] = self.total0;
        // D89: where the colour jumps (`jump.rs`), computed here once so
        // the shader finds jumps without decoding a colour: a repeating
        // line's wrap, the conic seam, the line's end (its last colour
        // against the pad after it); each segment's start in its own
        // vector 5's `y`.
        header[12] = [
            self.wrap_jump(),
            self.seam_jump(),
            self.end_jump_size(),
            0.0,
        ];
        header[13] = self.period1;
        header[14] = self.turn0;
        header[15] = self.turn1;
        let mut segments = Vec::with_capacity(self.segments.len() * SEGMENT_LEN);
        for s in self.segments.iter() {
            // The shader takes a negative exponent for the limit at H = 1
            // (WGSL implementations need not support infinities).
            let hint = if s.hint == f32::INFINITY {
                -1.0
            } else {
                s.hint
            };
            segments.push([s.start, s.end, s.inv_len, hint]);
            segments.extend([s.c0, s.c1, s.m0, s.m1]);
            segments.push([s.origin, self.jump_size_at(s.start), 0.0, 0.0]);
        }
        let moments = self.moments.iter().flatten().copied().collect();
        Packed {
            header,
            segments,
            moments,
        }
    }
}
