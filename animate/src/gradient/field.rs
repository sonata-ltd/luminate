//! Where a point of the gradient box falls on the gradient line: the
//! parameter `t` of each shape, and its gradient.

use crate::color::atan2_degrees;

/// A resolved gradient's geometry, in the gradient box's own coordinates
/// (logical pixels from its top-left corner): the map from a point to its
/// position `t` on the gradient line, in line units (pixels, or degrees on
/// a conic gradient).
///
/// Each field is measured from its own [`origin`](Self::origin), where
/// `t` is 0 — a point on a linear gradient's line (its first stop as
/// resolved, or the point it is [measured from], round 8), a radial or
/// conic centre — and the `*_at` methods take a point relative to it: the
/// detail of the field is there, and a point near it keeps `f32`'s full
/// precision however far the origin is from the box's corner, or the
/// box's corner from the screen (review round 6, finding 3), or the first
/// stop from the line's start (round 7), or the line's other stops from
/// it (round 8).
///
/// A distant radial field may likewise measure the change in radius from
/// a point near the shown pixels (see [`Field::RadialWindow`]).
///
/// So a linear gradient's `t` is **not** CSS's position on the line (from
/// the corner it starts at, `0%`) but that less the origin's: as
/// resolved, the first stop is at `t = 0` (to the rounding of the origin
/// to `f32`), a point before it has a negative `t`. Every `t` of a [`Resolved`]
/// gradient — [`Resolved::sample`], segment positions, the period's
/// start — is measured alike; [`Resolved::origin_t`] is the difference.
///
/// [`Resolved`]: super::Resolved
/// [measured from]: super::Resolved::measured_from
/// [`Resolved::sample`]: super::Resolved::sample
/// [`Resolved::origin_t`]: super::Resolved::origin_t
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Field {
    /// A linear gradient: `t = (p − origin) · direction`.
    Linear {
        /// The point `t` is measured from (`t = 0` on the line's
        /// perpendicular through it), rounded to `f32`: as resolved, the
        /// point of the line at its first stop — the corner the line
        /// starts at (`0` or the box's width, `0` or its height) plus the
        /// first stop's position along `direction` —; the point given to
        /// [`Resolved::measured_from`](super::Resolved::measured_from)
        /// otherwise.
        origin: [f32; 2],
        /// The unit direction, `(sin A, −cos A)` with `y` pointing down.
        direction: [f32; 2],
    },
    /// A radial gradient: `t = hypot(dx, dy · ratio)`, measured along the
    /// `+x` ray (CSS Images 3 §3.2.2). A circle has `ratio` 1.
    Radial {
        /// The centre.
        centre: [f32; 2],
        /// The ending shape's `rx / ry`.
        ratio: f32,
    },
    /// A radial field measured from a distant point on the plane. Its
    /// parameter is the change in radius from this point.
    RadialWindow {
        /// Measuring point in the box.
        origin: [f32; 2],
        /// Unit vector from the centre in ellipse coordinates.
        normal: [f32; 2],
        /// Reciprocal distance from the centre in ellipse coordinates.
        inverse_radius: f32,
        /// Horizontal radius divided by vertical radius (zero for a folded line).
        ratio: f32,
    },
    /// An ellipse of zero width (CSS Images 3 §3.2.3): `t = |dx|`, a
    /// horizontal gradient mirrored about the centre.
    ZeroWidth {
        /// The centre's `x`.
        centre: f32,
    },
    /// An ellipse of zero height and non-zero width: one colour throughout
    /// (the last stop's, or the average of a repeating gradient).
    Solid,
    /// A conic gradient: `t` the angle clockwise from up, less `from`, in
    /// `[0, 360)`.
    Conic {
        /// The centre.
        centre: [f32; 2],
        /// The rotation, in degrees.
        from: f32,
    },
}

impl Field {
    /// The point the field is measured from (where `t` is 0), in box
    /// coordinates: a linear gradient's point on its line at its first
    /// stop, a radial or conic centre (a zero-width ellipse's `x`), the
    /// box's corner for a solid.
    #[must_use]
    pub fn origin(&self) -> [f32; 2] {
        match *self {
            Self::Linear { origin, .. } | Self::RadialWindow { origin, .. } => origin,
            Self::Radial { centre, .. } | Self::Conic { centre, .. } => centre,
            Self::ZeroWidth { centre } => [centre, 0.0],
            Self::Solid => [0.0, 0.0],
        }
    }

    /// `p` relative to the [`origin`](Self::origin).
    #[must_use]
    pub fn relative(&self, p: [f32; 2]) -> [f32; 2] {
        let o = self.origin();
        [p[0] - o[0], p[1] - o[1]]
    }

    /// The position on the gradient line of the point `rel` from the
    /// [`origin`](Self::origin).
    #[must_use]
    pub fn t_at(&self, rel: [f32; 2]) -> f32 {
        match *self {
            Self::Linear { direction, .. } => rel[0] * direction[0] + rel[1] * direction[1],
            Self::Radial { ratio, .. } => {
                let (dx, dy) = (rel[0], rel[1] * ratio);
                (dx * dx + dy * dy).sqrt()
            }
            Self::RadialWindow {
                normal,
                inverse_radius,
                ratio,
                ..
            } => {
                // Rationalise |R*n + d| - R. Only d (the local offset)
                // and d/R enter the calculation, even for a trillion-pixel R.
                let d = [rel[0], rel[1] * ratio];
                let scaled = d.map(|v| v * inverse_radius);
                let norm = (normal[0] + scaled[0]).hypot(normal[1] + scaled[1]);
                (d[0] * (2.0 * normal[0] + scaled[0]) + d[1] * (2.0 * normal[1] + scaled[1]))
                    / (1.0 + norm)
            }
            Self::ZeroWidth { .. } => rel[0].abs(),
            Self::Solid => 0.0,
            Self::Conic { from, .. } => {
                let angle = atan2_degrees(rel[0], -rel[1]);
                let t = (angle - from).rem_euclid(360.0);
                if t >= 360.0 { 0.0 } else { t }
            }
        }
    }

    /// `∂t/∂p` at the point `rel` from the [`origin`](Self::origin).
    #[must_use]
    pub fn gradient_at(&self, rel: [f32; 2]) -> [f32; 2] {
        match *self {
            Self::Linear { direction, .. } => direction,
            Self::Radial { ratio, .. } => {
                let (dx, dy) = (rel[0], rel[1]);
                let t = (dx * dx + dy * ratio * dy * ratio).sqrt();
                if t == 0.0 {
                    [0.0, 0.0]
                } else {
                    [dx / t, dy * ratio * ratio / t]
                }
            }
            Self::RadialWindow {
                normal,
                inverse_radius,
                ratio,
                ..
            } => {
                let dx = normal[0] + rel[0] * inverse_radius;
                let dy = normal[1] + rel[1] * ratio * inverse_radius;
                let length = dx.hypot(dy);
                if length > 0.0 {
                    [dx / length, dy / length * ratio]
                } else {
                    [0.0; 2]
                }
            }
            Self::ZeroWidth { .. } => [if rel[0] < 0.0 { -1.0 } else { 1.0 }, 0.0],
            Self::Solid => [0.0, 0.0],
            Self::Conic { .. } => {
                let (dx, dy) = (rel[0], rel[1]);
                let r2 = dx * dx + dy * dy;
                if r2 == 0.0 {
                    [0.0, 0.0]
                } else {
                    let k = crate::color::DEGREES / r2;
                    [-dy * k, dx * k]
                }
            }
        }
    }

    /// How far the point `rel` from the [`origin`](Self::origin) is from
    /// where `t` stops being smooth (a radial or conic centre, a
    /// zero-width ellipse's axis), in box units; `None` where it is smooth
    /// everywhere (linear, solid).
    #[must_use]
    pub fn singular_distance_at(&self, rel: [f32; 2]) -> Option<f32> {
        match *self {
            Self::Linear { .. } | Self::Solid => None,
            Self::Radial { ratio, .. } => {
                // In the ellipse's own metric, so a flat ellipse is judged
                // by its short axis.
                let (dx, dy) = (rel[0], rel[1]);
                let scale = ratio.max(1.0);
                Some((dx * dx + dy * ratio * dy * ratio).sqrt() / scale)
            }
            Self::RadialWindow {
                normal,
                inverse_radius,
                ratio,
                ..
            } => {
                let dx = normal[0] + rel[0] * inverse_radius;
                let dy = normal[1] + rel[1] * ratio * inverse_radius;
                Some(dx.hypot(dy) / inverse_radius / ratio.max(1.0))
            }
            Self::ZeroWidth { .. } => Some(rel[0].abs()),
            Self::Conic { .. } => {
                let (dx, dy) = (rel[0], rel[1]);
                Some((dx * dx + dy * dy).sqrt())
            }
        }
    }

    /// The position of `p` (box coordinates) on the gradient line, from
    /// the [`origin`](Self::origin).
    #[must_use]
    pub fn t(&self, p: [f32; 2]) -> f32 {
        self.t_at(self.relative(p))
    }

    /// `∂t/∂p` at `p` (box coordinates).
    #[must_use]
    pub fn gradient(&self, p: [f32; 2]) -> [f32; 2] {
        self.gradient_at(self.relative(p))
    }

    /// [`singular_distance_at`](Self::singular_distance_at) of `p` (box
    /// coordinates).
    #[must_use]
    pub fn singular_distance(&self, p: [f32; 2]) -> Option<f32> {
        self.singular_distance_at(self.relative(p))
    }

    /// Whether `t` wraps around at 360 (a conic gradient).
    #[must_use]
    pub fn is_conic(&self) -> bool {
        matches!(self, Self::Conic { .. })
    }
}
