//! The 2D matrix decomposition CSS interpolates matrices through: CSS
//! Transforms 1 §11.2, "Interpolation of 2D matrices".

use std::f32::consts::PI;

use iced_core::{Radians, Vector};

use super::affine::Affine;

/// An [`Affine`] taken apart into the pieces CSS interpolates separately: a
/// translation, a rotation, a residual 2×2 matrix and a scale per axis.
///
/// The map is `translate(translation) · residual · rotate(angle) ·
/// scale(scale)`. The residual is the identity for any map built from
/// rotations, translations and scales alone; a skew is what it holds.
///
/// Made by [`Affine::decompose`] (§11.2.1, "unmatrix"), blended by
/// [`interpolate`](Self::interpolate) (§11.2.2) and put back together by
/// [`recompose`](Self::recompose) (§11.2.3).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Decomposed {
    /// Where the origin goes.
    pub translation: Vector,
    /// The scale along each axis; one is negative when the map mirrors.
    pub scale: Vector,
    /// The rotation, clockwise on screen, in `(-π, π]`.
    pub angle: Radians,
    /// What remains: `[m11, m12, m21, m22]`, the first column then the
    /// second, as the specification names them.
    pub residual: [f32; 4],
}

impl Decomposed {
    /// CSS Transforms 1 §11.2.1, transcribed. `matrix[0][0..2]` there is the
    /// first column, `(a, b)`; `matrix[1][0..2]` the second, `(c, d)`.
    #[allow(clippy::many_single_char_names)] // CSS's `matrix(a, b, c, d, e, f)`
    pub(super) fn of(map: Affine) -> Self {
        let [a, b, c, d, e, f] = map.to_array();
        let (mut row0x, mut row0y, mut row1x, mut row1y) = (a, b, c, d);

        let translation = Vector::new(e, f);
        let mut scale = Vector::new(row0x.hypot(row0y), row1x.hypot(row1y));

        // If the determinant is negative, one axis was flipped: flip the
        // axis with the smaller unit vector dot product. Its sign is read
        // from `Affine::determinant`, computed in `f64`: two `f32` products
        // that overflow would leave `∞ − ∞`, NaN, and lose the mirror.
        let determinant = map.determinant();
        if determinant < 0.0 {
            if row0x < row1y {
                scale.x = -scale.x;
            } else {
                scale.y = -scale.y;
            }
        }

        // Renormalise to remove the scale.
        if scale.x != 0.0 {
            row0x /= scale.x;
            row0y /= scale.x;
        }
        if scale.y != 0.0 {
            row1x /= scale.y;
            row1y /= scale.y;
        }

        // The rotation, and the matrix renormalised by `rotate(-angle)`.
        let angle = row0y.atan2(row0x);
        if angle != 0.0 {
            let (sn, cs) = (-row0y, row0x);
            let (m11, m12, m21, m22) = (row0x, row0y, row1x, row1y);
            row0x = cs * m11 + sn * m21;
            row0y = cs * m12 + sn * m22;
            row1x = -sn * m11 + cs * m21;
            row1y = -sn * m12 + cs * m22;
        }

        Self {
            translation,
            scale,
            angle: Radians(angle),
            residual: [row0x, row0y, row1x, row1y],
        }
    }

    /// The blend `t` of the way from `self` to `to`: CSS Transforms 1
    /// §11.2.2. Two fix-ups run first, then every component is
    /// interpolated linearly. `t` outside `0..=1` extrapolates.
    ///
    /// * When one map mirrors its x axis and the other its y axis, `self`
    ///   is turned into the equivalent unmirrored rotation, so the blend
    ///   rotates instead of collapsing through a zero scale.
    /// * The rotation never goes the long way round: angles more than a
    ///   half turn apart are brought within one by a whole turn.
    #[must_use]
    pub fn interpolate(self, to: Self, t: f32) -> Self {
        let mut from = self;
        let mut to = to;

        if (from.scale.x < 0.0 && to.scale.y < 0.0) || (from.scale.y < 0.0 && to.scale.x < 0.0) {
            from.scale = Vector::new(-from.scale.x, -from.scale.y);
            from.angle.0 += if from.angle.0 < 0.0 { PI } else { -PI };
        }

        // The specification's own steps: a zero angle is a whole turn, then
        // the nearer of the two ways round is chosen.
        if from.angle.0 == 0.0 {
            from.angle.0 = 2.0 * PI;
        }
        if to.angle.0 == 0.0 {
            to.angle.0 = 2.0 * PI;
        }
        if (from.angle.0 - to.angle.0).abs() > PI {
            if from.angle.0 > to.angle.0 {
                from.angle.0 -= 2.0 * PI;
            } else {
                to.angle.0 -= 2.0 * PI;
            }
        }

        // In `f64`, saturated: see `track::lerp`.
        let lerp = |a: f32, b: f32| crate::track::lerp(a, b, t);
        let lerp_vector = |a: Vector, b: Vector| Vector::new(lerp(a.x, b.x), lerp(a.y, b.y));

        Self {
            translation: lerp_vector(from.translation, to.translation),
            scale: lerp_vector(from.scale, to.scale),
            angle: Radians(lerp(from.angle.0, to.angle.0)),
            residual: [0, 1, 2, 3].map(|i| lerp(from.residual[i], to.residual[i])),
        }
    }

    /// Accumulates `count` copies of `underlying` onto `self` (Web Animations
    /// 2D matrix accumulation): translation and angle add 0-based; scale and
    /// the residual matrix's diagonal accumulate 1-based.
    #[must_use]
    pub fn accumulate(self, underlying: Self, count: u32) -> Self {
        if count == 0 {
            return self;
        }
        let n = f64::from(count);
        let add_zero = |e: f32, u: f32| crate::spring::saturate(f64::from(e) + n * f64::from(u));
        let add_one =
            |e: f32, u: f32| crate::spring::saturate(f64::from(e) + n * (f64::from(u) - 1.0));
        Self {
            translation: Vector::new(
                add_zero(self.translation.x, underlying.translation.x),
                add_zero(self.translation.y, underlying.translation.y),
            ),
            scale: Vector::new(
                add_one(self.scale.x, underlying.scale.x),
                add_one(self.scale.y, underlying.scale.y),
            ),
            angle: Radians(add_zero(self.angle.0, underlying.angle.0)),
            residual: [
                add_one(self.residual[0], underlying.residual[0]),
                add_zero(self.residual[1], underlying.residual[1]),
                add_zero(self.residual[2], underlying.residual[2]),
                add_one(self.residual[3], underlying.residual[3]),
            ],
        }
    }

    /// The map these pieces make: `translate · residual · rotate · scale`.
    ///
    /// CSS Transforms 1 §11.2.3 builds the same linear part. Its pseudo-code
    /// also multiplies the translation by the residual, which
    /// [`Affine::decompose`] (§11.2.1) never divided it by, so a skewed,
    /// translated matrix would not come back as itself. This places the
    /// translation as §11.2.1 read it, which makes recomposition the exact
    /// inverse of decomposition; the two agree whenever the residual is the
    /// identity, which is every map built without a skew.
    #[must_use]
    pub fn recompose(self) -> Affine {
        let [m11, m12, m21, m22] = self.residual;
        Affine::with_translation(self.translation)
            * Affine::new(m11, m12, m21, m22, 0.0, 0.0)
            * Affine::with_rotation(self.angle)
            * Affine::with_scale(self.scale.x, self.scale.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::Degrees;

    fn close(a: Affine, b: Affine) -> bool {
        a.to_array()
            .iter()
            .zip(b.to_array())
            .all(|(x, y)| (x - y).abs() < 1e-4)
    }

    /// A deterministic spread of matrices: rotations, skews, mirrors and
    /// non-uniform scales, composed.
    fn samples() -> Vec<Affine> {
        let mut out = Vec::new();
        let mut seed = 12_345_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
        };
        for _ in 0..200 {
            out.push(Affine::new(
                next() * 3.0,
                next() * 3.0,
                next() * 3.0,
                next() * 3.0,
                next() * 100.0,
                next() * 100.0,
            ));
        }
        out.push(Affine::with_scale(-1.0, 1.0));
        out.push(Affine::with_scale(1.0, -2.0));
        out.push(Affine::with_skew(Degrees(30.0), Degrees(0.0)));
        out.push(Affine::with_rotation(Degrees(180.0)));
        out
    }

    #[test]
    fn decomposition_round_trips_including_mirrors() {
        for map in samples() {
            if map.is_singular() {
                continue;
            }
            let back = map.decompose().recompose();
            assert!(close(back, map), "{map:?} came back as {back:?}");
        }
    }

    #[test]
    fn a_rotation_decomposes_into_its_angle_and_an_identity_residual() {
        let parts = (Affine::with_translation(Vector::new(4.0, 5.0))
            * Affine::with_rotation(Degrees(30.0))
            * Affine::with_scale(2.0, 3.0))
        .decompose();
        assert!((parts.angle.0 - 30_f32.to_radians()).abs() < 1e-5);
        assert!((parts.scale.x - 2.0).abs() < 1e-5);
        assert!((parts.scale.y - 3.0).abs() < 1e-5);
        assert_eq!(parts.translation, Vector::new(4.0, 5.0));
        for (got, want) in parts.residual.iter().zip([1.0, 0.0, 0.0, 1.0]) {
            assert!((got - want).abs() < 1e-5);
        }
    }

    #[test]
    fn both_ends_are_exact_and_extrapolation_stays_finite() {
        let a = Affine::with_rotation(Degrees(20.0)) * Affine::with_scale(2.0, 1.0);
        let b =
            Affine::with_translation(Vector::new(10.0, 0.0)) * Affine::with_rotation(Degrees(80.0));
        let (da, db) = (a.decompose(), b.decompose());
        assert!(close(da.interpolate(db, 0.0).recompose(), a));
        assert!(close(da.interpolate(db, 1.0).recompose(), b));
        assert!(da.interpolate(db, 1.2).recompose().is_finite());
        assert!(da.interpolate(db, -0.3).recompose().is_finite());
    }

    #[test]
    fn a_rotation_takes_the_short_way_round() {
        // 350 degrees is -10: from there to 10 is twenty degrees, through 0.
        let from = Affine::with_rotation(Degrees(350.0)).decompose();
        let to = Affine::with_rotation(Degrees(10.0)).decompose();
        let half = from.interpolate(to, 0.5).recompose();
        assert!(close(half, Affine::IDENTITY), "{half:?}");
    }

    #[test]
    fn opposite_mirrors_blend_as_a_rotation() {
        // scale(-1, 1) to scale(1, -1) is the same as a half turn apart: the
        // fix-up turns it into rotate(180deg) · scale(1, -1)... so no
        // intermediate frame collapses to a zero scale.
        let from = Affine::with_scale(-1.0, 1.0).decompose();
        let to = Affine::with_scale(1.0, -1.0).decompose();
        for step in 0..=10 {
            let blend = from.interpolate(to, step as f32 / 10.0).recompose();
            assert!(
                blend.determinant().abs() > 0.5,
                "step {step} collapsed: {blend:?}"
            );
        }
    }

    #[test]
    fn a_mirror_against_the_identity_passes_through_zero() {
        // Only one axis flips: there is no rotation that does that, so the
        // x scale runs from -1 to 1 and the halfway frame is singular, as
        // the specification's own example says.
        let from = Affine::with_scale(-1.0, 1.0).decompose();
        let to = Affine::IDENTITY.decompose();
        let half = from.interpolate(to, 0.5).recompose();
        assert!(half.is_singular());
    }

    #[test]
    fn the_translation_interpolates_linearly() {
        let from = Affine::with_translation(Vector::new(0.0, 10.0)).decompose();
        let to = Affine::with_translation(Vector::new(100.0, 30.0)).decompose();
        assert!(close(
            from.interpolate(to, 0.25).recompose(),
            Affine::with_translation(Vector::new(25.0, 15.0))
        ));
    }
}
