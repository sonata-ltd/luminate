//! A gradient resolved for one gradient box: its geometry in `f64`, the
//! stop list fixed up (CSS Images 4 §3.5.3) and cut into stop pairs whose
//! colours are ready to interpolate. Renderers bake it into a ramp
//! ([`Resolved::baked_ramp`]) and evaluate that; [`Resolved::sample`] is
//! the exact colour at one point of the line.

use std::sync::Arc;

use iced_core::Size;

use super::bake::{BakedCache, BakedRamp};
use super::{
    CircleSize, Corner, Direction, EllipseSize, Ending, Extent, Gradient, Item, MAX_ITEMS, Shape,
    Side,
};
use crate::color::{self, ColorSpace, Decoder, InSpace, Invalid};

/// How the destination stores colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Encoding {
    /// Gamma-encoded sRGB, premultiplied after encoding: iced's
    /// `web-colors` (used by stock `iced_tiny_skia`).
    Srgb,
    /// Linear-light sRGB, premultiplied: a gamma-correcting target (the
    /// default, used by `wgpu`).
    #[default]
    Linear,
}

/// Where a point of the gradient box falls on the gradient line, in
/// `f64`: each shape's map from a point (logical pixels from the box's
/// top-left corner) to its position `t` on the line, in line units
/// (pixels, or degrees on a conic gradient), measured from the line's
/// start (CSS's `0%`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Geometry {
    /// A linear gradient: `t = (p − start) · direction`.
    Linear {
        /// The line's start (`0%`): the corner the line starts at.
        start: [f64; 2],
        /// The unit direction, `(sin A, −cos A)` with `y` pointing down.
        direction: [f64; 2],
    },
    /// A radial gradient: `t = hypot(dx, dy · ratio)`, measured along the
    /// `+x` ray (CSS Images 3 §3.2.2). A circle has `ratio` 1.
    Radial {
        /// The centre.
        centre: [f64; 2],
        /// The ending shape's `rx / ry`.
        ratio: f64,
    },
    /// An ellipse of zero width (CSS Images 3 §3.2.3): `t = |dx|`, a
    /// horizontal gradient mirrored about the centre.
    ZeroWidth {
        /// The centre's `x`.
        centre_x: f64,
    },
    /// A conic gradient: `t` the angle clockwise from up, less `from`, in
    /// `[0, 360)`.
    Conic {
        /// The centre.
        centre: [f64; 2],
        /// The rotation, in degrees (`0..360`).
        from: f64,
    },
    /// One colour throughout: an ellipse of zero height, a repeating
    /// gradient whose period is zero, or an empty box.
    Solid,
}

impl Geometry {
    /// The position on the gradient line of the point `p` of the box.
    #[must_use]
    pub fn t(&self, p: [f64; 2]) -> f64 {
        match *self {
            Self::Linear { start, direction } => {
                (p[0] - start[0]) * direction[0] + (p[1] - start[1]) * direction[1]
            }
            Self::Radial { centre, ratio } => (p[0] - centre[0]).hypot((p[1] - centre[1]) * ratio),
            Self::ZeroWidth { centre_x } => (p[0] - centre_x).abs(),
            Self::Conic { centre, from } => {
                let (dx, dy) = (p[0] - centre[0], p[1] - centre[1]);
                if dx == 0.0 && dy == 0.0 {
                    return 0.0;
                }
                let t = (dx.atan2(-dy).to_degrees() - from).rem_euclid(360.0);
                if t >= 360.0 { 0.0 } else { t }
            }
            Self::Solid => 0.0,
        }
    }
}

/// Two adjacent stops: the colour between them, `start..end` of the line.
///
/// Colours are in the interpolation space, premultiplied (all but a polar
/// space's hue), with missing components filled and the hue fixed up for
/// this pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pair {
    pub(crate) start: f64,
    pub(crate) end: f64,
    pub(crate) c0: [f32; 4],
    pub(crate) c1: [f32; 4],
    /// The hint's exponent `ln 0.5 / ln H`: `1` is linear, `0` the limit
    /// at `H = 0`, `+∞` the limit at `H = 1`.
    pub(crate) hint: f32,
}

impl Pair {
    /// The interpolated (not yet decoded) colour at parameter `p` in
    /// `0..=1` of the pair.
    pub(crate) fn mix(&self, p: f64) -> [f32; 4] {
        let f = ease(p, self.hint);
        std::array::from_fn(|i| {
            let (a, b) = (f64::from(self.c0[i]), f64::from(self.c1[i]));
            (a + (b - a) * f) as f32
        })
    }

    pub(crate) fn constant(&self) -> bool {
        self.c0 == self.c1
    }
}

/// What a gradient that is one colour throughout is filled with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fill {
    /// Not one colour.
    None,
    /// The box is empty: nothing is painted.
    Empty,
    /// The last stop's colour (an ellipse of zero height).
    Last,
    /// The average over one period (a repeating ellipse of zero height).
    PeriodAverage,
    /// CSS Images 3 §3.3: a repeating gradient whose period is zero is the
    /// average of the same stops evenly spaced over any length.
    EvenAverage,
}

/// A [`Gradient`] resolved for one gradient box. See the module docs.
///
/// It is independent of how a renderer stores colour: the renderer bakes
/// it for its [`Encoding`].
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    pub(crate) gradient: Gradient,
    pub(crate) size: Size,
    pub(crate) geometry: Geometry,
    pub(crate) line_length: f64,
    pub(crate) space: ColorSpace,
    pub(crate) pairs: Arc<[Pair]>,
    /// The first and the last stop's own colours (interpolation space).
    pub(crate) before: [f32; 4],
    pub(crate) after: [f32; 4],
    /// The first stop's position and the period's length, when repeating.
    pub(crate) period: Option<(f64, f64)>,
    pub(crate) fill: Fill,
    /// The first and last stop's positions.
    pub(crate) span: (f64, f64),
    pub(crate) baked: [BakedCache; 2],
}

impl Resolved {
    /// The gradient this was resolved from.
    #[must_use]
    pub fn gradient(&self) -> &Gradient {
        &self.gradient
    }

    /// The gradient box size it was resolved for.
    #[must_use]
    pub fn size(&self) -> Size {
        self.size
    }

    /// The geometry.
    #[must_use]
    pub fn geometry(&self) -> Geometry {
        self.geometry
    }

    /// The gradient line's length (100%), in line units.
    #[must_use]
    pub fn line_length(&self) -> f64 {
        self.line_length
    }

    /// Whether the gradient box is empty, so nothing is painted (CSS
    /// Backgrounds 3: an image of zero width or height draws nothing).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fill == Fill::Empty
    }

    /// Whether it is one colour throughout.
    #[must_use]
    pub fn is_solid(&self) -> bool {
        self.fill != Fill::None
    }

    /// The period of a repeating gradient, in line units.
    #[must_use]
    pub fn period(&self) -> Option<f64> {
        self.period.map(|(_, length)| length)
    }

    /// The ramp a renderer storing `encoding` draws, baked on first use
    /// and kept with this resolution: see [`bake`](super::bake).
    #[must_use]
    pub fn baked_ramp(&self, encoding: Encoding) -> &Arc<BakedRamp> {
        let index = usize::from(encoding == Encoding::Srgb);
        self.baked[index].get_or_init(|| super::bake::bake(self, encoding))
    }

    pub(crate) fn decoder(&self, encoding: Encoding) -> Decoder {
        Decoder::new(self.space, encoding == Encoding::Srgb)
    }

    /// The exact colour at `t` on the line (CSS's position, from `0%`),
    /// premultiplied, in `encoding`.
    #[must_use]
    pub fn sample(&self, t: f64, encoding: Encoding) -> [f32; 4] {
        if self.fill != Fill::None {
            return self.baked_ramp(encoding).solid.unwrap_or([0.0; 4]);
        }
        let decoder = self.decoder(encoding);
        let (first, last) = self.span;
        let t = match self.period {
            Some((first, length)) if t.is_finite() => {
                let wrapped = first + (t - first).rem_euclid(length);
                if wrapped >= first + length {
                    first
                } else {
                    wrapped
                }
            }
            _ => t,
        };
        if t.is_nan() || t < first {
            return decoder.decode(self.before);
        }
        if t >= last {
            return decoder.decode(self.after);
        }
        // The first pair ending past `t`: its start is at or before `t`,
        // and it has a length.
        let k = self.pairs.partition_point(|pair| pair.end <= t);
        let pair = &self.pairs[k.min(self.pairs.len() - 1)];
        let p = ((t - pair.start) / (pair.end - pair.start)).clamp(0.0, 1.0);
        decoder.decode(pair.mix(p))
    }

    /// The resolved pairs of stops, for tests.
    #[cfg(test)]
    pub(crate) fn segments(&self) -> &[Pair] {
        &self.pairs
    }

    /// The exact colour at the point `p` of the box (logical pixels from
    /// its top-left corner), premultiplied, in `encoding`.
    #[must_use]
    pub fn sample_at(&self, p: [f64; 2], encoding: Encoding) -> [f32; 4] {
        self.sample(self.geometry.t(p), encoding)
    }
}

/// CSS Images 4 §3.5.2's `C = P^(log_H 0.5)`, with its limits at `H = 0`
/// (exponent 0) and `H = 1` (exponent `+∞`).
pub(crate) fn ease(p: f64, exponent: f32) -> f64 {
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

/// The radii of a radial gradient's ending shape, and whether it is a
/// circle; or an error.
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

/// `sin` and `cos` of `angle` degrees, exact on the axes: reduced to its
/// quadrant first, so `to right` is `(1, 0)`, not `(1, 6e-17)`, a tilt that
/// in a very tall box would move the line's start along it.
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

fn position(position: &super::Position, size: Size) -> Result<[f64; 2], Invalid> {
    if !position.x.is_finite() || !position.y.is_finite() {
        return Err(Invalid::NotFinite);
    }
    let pos = [
        position.x.resolve_wide(f64::from(size.width)),
        position.y.resolve_wide(f64::from(size.height)),
    ];
    if !pos.iter().all(|&v| v.is_finite() && (v as f32).is_finite()) {
        return Err(Invalid::NotFinite);
    }
    Ok(pos)
}

struct Stop {
    color: InSpace,
    at: f64,
}

/// The geometry of `shape` in a box of `size`, its line's length, and
/// whether it is an ellipse of zero height (one colour).
fn geometry(shape: &Shape, size: Size) -> Result<(Geometry, f64, bool), Invalid> {
    let (w, h) = (f64::from(size.width), f64::from(size.height));
    Ok(match shape {
        Shape::Linear(direction) => {
            let angle = linear_angle(*direction, size);
            if !angle.is_finite() {
                return Err(Invalid::NotFinite);
            }
            let (s, c) = sin_cos_degrees(angle);
            let start = [
                if s >= 0.0 { 0.0 } else { w },
                if -c >= 0.0 { 0.0 } else { h },
            ];
            (
                Geometry::Linear {
                    start,
                    direction: [s, -c],
                },
                (w * s).abs() + (h * c).abs(),
                false,
            )
        }
        Shape::Radial(shape) => {
            let centre = position(&shape.center, size)?;
            let (rx, ry, circle) = radii(&shape.ending, centre, size)?;
            if circle {
                // A zero radius renders as a vanishingly small circle:
                // percentages resolve to 0, lengths still make rings.
                (Geometry::Radial { centre, ratio: 1.0 }, rx, false)
            } else if rx == 0.0 {
                (
                    Geometry::ZeroWidth {
                        centre_x: centre[0],
                    },
                    0.0,
                    false,
                )
            } else if ry == 0.0 {
                (Geometry::Solid, rx, true)
            } else {
                // The renderers measure the ratio in `f32`.
                let ratio = rx / ry;
                let narrow = ratio as f32;
                if !narrow.is_finite() {
                    (Geometry::Solid, rx, true)
                } else if narrow == 0.0 || !narrow.recip().is_finite() {
                    (
                        Geometry::ZeroWidth {
                            centre_x: centre[0],
                        },
                        rx,
                        false,
                    )
                } else {
                    (Geometry::Radial { centre, ratio }, rx, false)
                }
            }
        }
        Shape::Conic { from, center } => {
            if !from.0.is_finite() {
                return Err(Invalid::NotFinite);
            }
            let centre = position(center, size)?;
            let from = f64::from(from.0).rem_euclid(360.0);
            let from = if from >= 360.0 { 0.0 } else { from };
            (Geometry::Conic { centre, from }, 360.0, false)
        }
    })
}

pub(crate) fn resolve(gradient: &Gradient, size: Size) -> Result<Resolved, Invalid> {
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
            Item::Stop { at: Some(at), .. } | Item::Hint(at) => &at.length,
            Item::Stop { at: None, .. } => continue,
        };
        if !offset.is_finite() {
            return Err(Invalid::NotFinite);
        }
    }
    let (space, method) = gradient.used_interpolation();
    let mut resolved = Resolved {
        gradient: gradient.clone(),
        size,
        geometry: Geometry::Solid,
        line_length: 0.0,
        space,
        pairs: Arc::from([]),
        before: [0.0; 4],
        after: [0.0; 4],
        period: None,
        fill: Fill::Empty,
        span: (0.0, 0.0),
        baked: Default::default(),
    };
    if size.width <= 0.0 || size.height <= 0.0 {
        return Ok(resolved);
    }
    let (geometry, line_length, zero_height) = geometry(gradient.shape(), size)?;
    let (stops, hints) = fix_up(items, line_length, space);
    let pairs: Vec<Pair> = stops
        .windows(2)
        .zip(&hints)
        .map(|(ab, hint)| {
            let (a, b) = (&ab[0], &ab[1]);
            let (c0, c1) = color::pair(&a.color, &b.color, space, method);
            let length = b.at - a.at;
            let hint = match hint {
                Some(hint) if length > 0.0 => hint_exponent((hint - a.at) / length),
                _ => 1.0,
            };
            Pair {
                start: a.at,
                end: b.at,
                c0: c0.map(|v| v as f32),
                c1: c1.map(|v| v as f32),
                hint,
            }
        })
        .collect();
    let own = |stop: &Stop| {
        let (c, _) = color::pair(&stop.color, &stop.color, space, method);
        c.map(|v| v as f32)
    };
    let (first, last) = (stops[0].at, stops.last().expect("a stop").at);
    resolved.geometry = geometry;
    resolved.line_length = line_length;
    resolved.before = own(&stops[0]);
    resolved.after = own(stops.last().expect("a stop"));
    resolved.pairs = pairs.into();
    resolved.span = (first, last);
    resolved.fill = Fill::None;
    if gradient.repeating() {
        let length = last - first;
        if length > 0.0 && length.is_finite() {
            resolved.period = Some((first, length));
        } else if length == 0.0 {
            resolved.fill = Fill::EvenAverage;
        }
        // An infinite period: no repetition can show; drawn as it is.
    }
    if zero_height && resolved.fill == Fill::None {
        resolved.fill = if resolved.period.is_some() {
            Fill::PeriodAverage
        } else {
            Fill::Last
        };
    }
    if resolved.fill != Fill::None {
        resolved.geometry = Geometry::Solid;
    }
    Ok(resolved)
}

/// CSS Images 4 §3.5.3. Returns the stops with their positions and, for
/// each interval `i` (between stops `i` and `i + 1`), the hint in it.
///
/// A hint that is not between two stops (first, last, or after another
/// hint) is ignored, with a warning: CSS rejects such a list as a syntax
/// error, which a typed list cannot express.
fn fix_up(items: &[Item], line: f64, space: ColorSpace) -> (Vec<Stop>, Vec<Option<f64>>) {
    // Positions resolved, in list order; `None` for an omitted stop.
    let mut list: Vec<(bool, Option<f64>, Option<&super::StopColor>)> = Vec::new();
    let mut misplaced = false;
    for item in items {
        match item {
            Item::Stop { color, at } => list.push((
                true,
                at.as_ref().map(|at| at.length.resolve_wide(line)),
                Some(color),
            )),
            Item::Hint(at) => {
                let after_stop = list.last().is_some_and(|(stop, _, _)| *stop);
                if after_stop {
                    list.push((false, Some(at.length.resolve_wide(line)), None));
                } else {
                    misplaced = true;
                }
            }
        }
    }
    // A trailing hint has no stop after it.
    while list.last().is_some_and(|(stop, _, _)| !*stop) {
        list.pop();
        misplaced = true;
    }
    if misplaced {
        log::warn!("a gradient hint not between two colour stops is ignored");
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
    // 3. Each positioned item, including a hint, bounds the adjacent run
    // of unpositioned stops (as Chromium keeps hints in its stop list).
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
