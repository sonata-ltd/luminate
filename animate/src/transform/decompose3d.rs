//! The 3D matrix decomposition CSS interpolates through: CSS Transforms 2
//! §13.1, with its quaternion slerp.

use super::matrix3d::{Matrix3d, determinant4, inverse4, multiply4};

/// A rotation as a unit quaternion `(x, y, z, w)`, laid out as CSS
/// Transforms 2 §13.1 lays it out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quaternion {
    /// The vector part's x.
    pub x: f32,
    /// The vector part's y.
    pub y: f32,
    /// The vector part's z.
    pub z: f32,
    /// The scalar part.
    pub w: f32,
}

impl Quaternion {
    /// No rotation.
    pub const IDENTITY: Self = Self::new(0.0, 0.0, 0.0, 1.0);

    /// The quaternion `(x, y, z, w)`.
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    fn wide(self) -> [f64; 4] {
        [self.x, self.y, self.z, self.w].map(f64::from)
    }

    fn from_wide(q: [f64; 4]) -> Self {
        Self::new(q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32)
    }

    /// Spherical interpolation along the shortest arc from `self` to `to`:
    /// `to` is negated first when `dot(self, to) < 0` so `q` and `−q` blend
    /// as the same rotation and never turn more than half a turn.
    ///
    /// Both ends are taken as rotations: normalised first, so a quaternion
    /// rounded off unit length — or one and its negation — blend as the
    /// rotations they are. Evaluated in a numerically stable form of the
    /// slerp formula, so the result varies continuously across coincidence
    /// and antipodes; coincident or opposite ends return `self`. `t` outside
    /// `0..=1` extrapolates along the arc.
    ///
    /// See [`slerp_raw`](Self::slerp_raw) for the unflipped great arc without
    /// shortest-arc negation.
    #[must_use]
    pub fn slerp(self, to: Self, t: f32) -> Self {
        let (Some(a), Some(mut b)) = (unit(self.wide()), unit(to.wide())) else {
            return self;
        };
        if dot(a, b) < 0.0 {
            b = b.map(|v| -v);
        }
        Self::slerp_unit(a, b, t).unwrap_or(self)
    }

    /// Spherical interpolation along the raw great arc from `self` to `to`
    /// as given, *without* flipping `to` when `dot(self, to) < 0` (the
    /// literal CSS Transforms 2 §13.1.2 formula).
    ///
    /// Between two nearly opposite quaternions this sweeps the long way
    /// round; prefer [`slerp`](Self::slerp) for rotation blending so
    /// rounding noise near a half turn cannot trigger a spurious full spin.
    /// Exactly parallel or opposite ends return `self`. `t` outside `0..=1`
    /// extrapolates along the arc.
    #[must_use]
    pub fn slerp_raw(self, to: Self, t: f32) -> Self {
        let (Some(a), Some(b)) = (unit(self.wide()), unit(to.wide())) else {
            return self;
        };
        Self::slerp_unit(a, b, t).unwrap_or(self)
    }

    fn slerp_unit(a: [f64; 4], b: [f64; 4], t: f32) -> Option<Self> {
        // `a·(cos tθ − p·w) + b·w` with `w = sin tθ / sin θ` is
        // `a·cos tθ + v·sin tθ` where `v` is the unit vector of `b`
        // orthogonal to `a`. That component is taken as
        // `Σⱼ aⱼ (aⱼ bᵢ − aᵢ bⱼ)` — `b − (a·b)·a` for a unit `a` — whose
        // terms cancel exactly when `b` is `a` or `−a`, and which otherwise
        // is the true orthogonal part however small: no cut-off decides
        // which directions count as distinct. `θ` comes from both of its
        // legs, so it is exact near either end.
        let product = dot(a, b);
        let perpendicular: [f64; 4] =
            std::array::from_fn(|i| (0..4).map(|j| a[j] * (a[j] * b[i] - a[i] * b[j])).sum());
        let length = dot(perpendicular, perpendicular).sqrt();
        // Exactly parallel or opposite quaternions have no arc between them.
        if length == 0.0 || !length.is_finite() {
            return None;
        }
        let theta = length.atan2(product);
        let angle = f64::from(t) * theta;
        let (sin, cos) = angle.sin_cos();
        Some(Self::from_wide(
            [0, 1, 2, 3].map(|i| a[i] * cos + perpendicular[i] / length * sin),
        ))
    }

    /// Raises this rotation to the integer power `count` along its canonical
    /// (`w >= 0`) shortest-arc axis-angle representation.
    #[must_use]
    pub fn pow(self, count: u32) -> Self {
        if count == 0 {
            return Self::IDENTITY;
        }
        let Some(mut q) = unit(self.wide()) else {
            return Self::IDENTITY;
        };
        if q[3] < 0.0 {
            q = q.map(|v| -v);
        }
        if count == 1 {
            return Self::from_wide(q);
        }
        let v_len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        if v_len == 0.0 || !v_len.is_finite() {
            return Self::IDENTITY;
        }
        let half_theta = v_len.atan2(q[3]);
        let (sin_s, cos_s) = (f64::from(count) * half_theta).sin_cos();
        let scale = sin_s / v_len;
        Self::from_wide([q[0] * scale, q[1] * scale, q[2] * scale, cos_s])
    }
}

impl std::ops::Mul for Quaternion {
    type Output = Self;

    /// Normalised Hamilton product `self * other` (composing rotation `other`
    /// followed by `self`).
    fn mul(self, other: Self) -> Self {
        let [ax, ay, az, aw] = unit(self.wide()).unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let [bx, by, bz, bw] = unit(other.wide()).unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let prod = [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ];
        Self::from_wide(unit(prod).unwrap_or([0.0, 0.0, 0.0, 1.0]))
    }
}

/// `q` scaled to unit length; `None` for a zero or non-finite one.
fn unit(q: [f64; 4]) -> Option<[f64; 4]> {
    let length = dot(q, q).sqrt();
    (length.is_finite() && length > 0.0).then(|| q.map(|v| v / length))
}

fn dot(a: [f64; 4], b: [f64; 4]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A [`Matrix3d`] taken apart into what CSS Transforms 2 §13.1 interpolates
/// separately: a perspective, a translation, a rotation, three skews and a
/// scale per axis.
///
/// Made by [`Matrix3d::decompose`] (§13.1.1), blended by
/// [`interpolate`](Self::interpolate) (§13.1.2) and put back together by
/// [`recompose`](Self::recompose) (§13.1.3).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Decomposed3d {
    /// The translation, `x y z`.
    pub translation: [f32; 3],
    /// The scale along each axis; all three are negated when the matrix
    /// mirrors.
    pub scale: [f32; 3],
    /// The skew factors `XY`, `XZ` and `YZ`.
    pub skew: [f32; 3],
    /// The perspective row, `m14 m24 m34 m44` of the perspective part.
    pub perspective: [f32; 4],
    /// The rotation.
    pub quaternion: Quaternion,
}

fn length3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn combine(a: [f64; 3], b: [f64; 3], ascl: f64, bscl: f64) -> [f64; 3] {
    [0, 1, 2].map(|i| ascl * a[i] + bscl * b[i])
}

fn normalise(v: [f64; 3]) -> [f64; 3] {
    let length = length3(v);
    if length > 0.0 {
        v.map(|x| x / length)
    } else {
        v
    }
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl Decomposed3d {
    /// CSS Transforms 2 §13.1.1, transcribed. The specification's
    /// `matrix[i][j]` is column `i`, row `j` (`translate[i] =
    /// matrix[3][i]`), which is [`Matrix3d`]'s own layout. Computed in
    /// `f64`.
    #[allow(clippy::many_single_char_names, clippy::too_many_lines)]
    pub(super) fn of(matrix: Matrix3d) -> Option<Self> {
        if !matrix.is_finite() {
            return None;
        }
        let mut m = matrix.to_array_f64();
        let at = |m: &[f64; 16], i: usize, j: usize| m[i * 4 + j];

        // Normalise the matrix.
        let m33 = at(&m, 3, 3);
        if m33 == 0.0 {
            return None;
        }
        for value in &mut m {
            *value /= m33;
        }

        // `perspectiveMatrix` solves for perspective and tests the upper
        // 3×3 for singularity.
        let mut perspective_matrix = m;
        for i in 0..3 {
            perspective_matrix[i * 4 + 3] = 0.0;
        }
        perspective_matrix[15] = 1.0;
        let det = determinant4(&perspective_matrix);
        if det == 0.0 || !det.is_finite() {
            return None;
        }

        // First, isolate perspective. `perspective = rhs ·
        // transpose(inverse(perspectiveMatrix))` as a row vector times a
        // matrix: `p[i] = Σⱼ rhs[j] · inverse[i][j]`.
        let perspective = if at(&m, 0, 3) != 0.0 || at(&m, 1, 3) != 0.0 || at(&m, 2, 3) != 0.0 {
            let rhs = [at(&m, 0, 3), at(&m, 1, 3), at(&m, 2, 3), at(&m, 3, 3)];
            let inverse = inverse4(&perspective_matrix, det);
            [0, 1, 2, 3].map(|i| (0..4).map(|j| rhs[j] * inverse[i * 4 + j]).sum::<f64>())
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };

        // Next take care of translation.
        let translate = [at(&m, 3, 0), at(&m, 3, 1), at(&m, 3, 2)];

        // Now get scale and shear. `row[i]` is `matrix[i][0..3]`.
        let mut row = [0, 1, 2].map(|i| [at(&m, i, 0), at(&m, i, 1), at(&m, i, 2)]);
        let mut scale = [0.0; 3];
        let mut skew = [0.0; 3];

        scale[0] = length3(row[0]);
        row[0] = normalise(row[0]);

        skew[0] = dot3(row[0], row[1]);
        row[1] = combine(row[1], row[0], 1.0, -skew[0]);

        scale[1] = length3(row[1]);
        row[1] = normalise(row[1]);
        skew[0] /= scale[1];

        skew[1] = dot3(row[0], row[2]);
        row[2] = combine(row[2], row[0], 1.0, -skew[1]);
        skew[2] = dot3(row[1], row[2]);
        row[2] = combine(row[2], row[1], 1.0, -skew[2]);

        scale[2] = length3(row[2]);
        row[2] = normalise(row[2]);
        skew[1] /= scale[2];
        skew[2] /= scale[2];

        // A coordinate system flip negates the matrix and the scales.
        let pdum3 = cross(row[1], row[2]);
        if dot3(row[0], pdum3) < 0.0 {
            for i in 0..3 {
                scale[i] = -scale[i];
                row[i] = row[i].map(|v| -v);
            }
        }

        // Now, get the rotations out. The specification takes each
        // component's size from the diagonal and its sign from the
        // antisymmetric part; at an exact half turn that part is zero, and
        // every sign is lost — a turn about (1, −1, 0) comes back as one
        // about (1, 1, 0). Shepperd's extraction is the same quaternion
        // wherever the specification's is defined, and stable everywhere:
        // the largest component from the diagonal, the others from sums
        // and differences of the off-diagonal pairs. The rotation `R` it
        // reads is the one §13.1.3 builds back (see `recompose`): `R[i][j]`
        // is `row[j][i]` here.
        let at = |i: usize, j: usize| row[j][i];
        let trace = at(0, 0) + at(1, 1) + at(2, 2);
        let mut q = if trace > 0.0 {
            let w = 0.5 * (1.0 + trace).sqrt();
            let k = 0.25 / w;
            [
                (at(2, 1) - at(1, 2)) * k,
                (at(0, 2) - at(2, 0)) * k,
                (at(1, 0) - at(0, 1)) * k,
                w,
            ]
        } else if at(0, 0) >= at(1, 1) && at(0, 0) >= at(2, 2) {
            let x = 0.5 * (1.0 + at(0, 0) - at(1, 1) - at(2, 2)).max(0.0).sqrt();
            let k = 0.25 / x;
            [
                x,
                (at(0, 1) + at(1, 0)) * k,
                (at(0, 2) + at(2, 0)) * k,
                (at(2, 1) - at(1, 2)) * k,
            ]
        } else if at(1, 1) >= at(2, 2) {
            let y = 0.5 * (1.0 - at(0, 0) + at(1, 1) - at(2, 2)).max(0.0).sqrt();
            let k = 0.25 / y;
            [
                (at(0, 1) + at(1, 0)) * k,
                y,
                (at(1, 2) + at(2, 1)) * k,
                (at(0, 2) - at(2, 0)) * k,
            ]
        } else {
            let z = 0.5 * (1.0 - at(0, 0) - at(1, 1) + at(2, 2)).max(0.0).sqrt();
            let k = 0.25 / z;
            [
                (at(0, 2) + at(2, 0)) * k,
                (at(1, 2) + at(2, 1)) * k,
                z,
                (at(1, 0) - at(0, 1)) * k,
            ]
        };
        // The specification's quaternion has `w ≥ 0` (a square root); keeping
        // that canonical sign gives a deterministic decomposition. At `w = 0` —
        // a half turn, where either sign is the same rotation — the first
        // non-zero component is made positive, which is what the
        // specification gives for a half turn about a positive axis.
        // `Quaternion::slerp` takes the shortest arc, so 1-ULP sign flips
        // across `w = 0` stay steady instead of sweeping a full turn.
        let flip = if q[3] == 0.0 {
            q.iter().find(|v| **v != 0.0).is_some_and(|v| *v < 0.0)
        } else {
            q[3] < 0.0
        };
        if flip {
            q = q.map(|v| -v);
        }

        let narrow3 = |v: [f64; 3]| v.map(|x| x as f32);
        let parts = Self {
            translation: narrow3(translate),
            scale: narrow3(scale),
            skew: narrow3(skew),
            perspective: perspective.map(|x| x as f32),
            quaternion: Quaternion::from_wide(q),
        };
        parts.is_finite().then_some(parts)
    }

    fn is_finite(self) -> bool {
        self.translation
            .iter()
            .chain(&self.scale)
            .chain(&self.skew)
            .chain(&self.perspective)
            .chain(&[
                self.quaternion.x,
                self.quaternion.y,
                self.quaternion.z,
                self.quaternion.w,
            ])
            .all(|v| v.is_finite())
    }

    /// The blend `t` of the way from `self` to `to` (CSS Transforms 2
    /// §13.1.2): translation, scale, skew and perspective linearly, the
    /// rotation by shortest-arc [`Quaternion::slerp`]. `t` outside `0..=1`
    /// extrapolates.
    #[must_use]
    pub fn interpolate(self, to: Self, t: f32) -> Self {
        // In `f64`, saturated: see `track::lerp`.
        let lerp = |a: f32, b: f32| crate::track::lerp(a, b, t);
        let lerp3 = |a: [f32; 3], b: [f32; 3]| [0, 1, 2].map(|i| lerp(a[i], b[i]));
        Self {
            translation: lerp3(self.translation, to.translation),
            scale: lerp3(self.scale, to.scale),
            skew: lerp3(self.skew, to.skew),
            perspective: [0, 1, 2, 3].map(|i| lerp(self.perspective[i], to.perspective[i])),
            quaternion: self.quaternion.slerp(to.quaternion, t),
        }
    }

    /// Accumulates `count` copies of `underlying` onto `self` (Web Animations
    /// 3D matrix accumulation): translation, skew, and perspective `x/y/z` add
    /// 0-based; scale and perspective `w` accumulate 1-based; the rotation
    /// quaternion composes as `underlying.quaternion.pow(count) * self.quaternion`.
    #[must_use]
    pub fn accumulate(self, underlying: Self, count: u32) -> Self {
        if count == 0 {
            return self;
        }
        let n = f64::from(count);
        let add_zero = |e: f32, u: f32| crate::spring::saturate(f64::from(e) + n * f64::from(u));
        let add_one =
            |e: f32, u: f32| crate::spring::saturate(f64::from(e) + n * (f64::from(u) - 1.0));
        let add_zero3 = |e: [f32; 3], u: [f32; 3]| [0, 1, 2].map(|i| add_zero(e[i], u[i]));
        let add_one3 = |e: [f32; 3], u: [f32; 3]| [0, 1, 2].map(|i| add_one(e[i], u[i]));
        Self {
            translation: add_zero3(self.translation, underlying.translation),
            scale: add_one3(self.scale, underlying.scale),
            skew: add_zero3(self.skew, underlying.skew),
            perspective: [
                add_zero(self.perspective[0], underlying.perspective[0]),
                add_zero(self.perspective[1], underlying.perspective[1]),
                add_zero(self.perspective[2], underlying.perspective[2]),
                add_one(self.perspective[3], underlying.perspective[3]),
            ],
            quaternion: underlying.quaternion.pow(count) * self.quaternion,
        }
    }

    /// The matrix these parts make: CSS Transforms 2 §13.1.3, transcribed,
    /// in `f64`.
    #[must_use]
    #[allow(clippy::many_single_char_names)] // the specification's own names
    pub fn recompose(self) -> Matrix3d {
        let mut m = Matrix3d::IDENTITY.to_array_f64();
        let perspective = self.perspective.map(f64::from);
        let translation = self.translation.map(f64::from);
        let scale = self.scale.map(f64::from);
        let skew = self.skew.map(f64::from);

        // Apply perspective.
        for i in 0..4 {
            m[i * 4 + 3] = perspective[i];
        }
        // Apply translation.
        for i in 0..4 {
            for j in 0..3 {
                m[3 * 4 + i] += translation[j] * m[j * 4 + i];
            }
        }

        // Apply rotation. §13.1.1 reads its quaternion with
        // `matrix[i][j]` as column `i`, row `j`; built the same way, the
        // §13.1.3 rotation matrix is the transpose of the rotation that
        // quaternion was read from, and recomposing a turn would undo it.
        // Its `rotationMatrix[i][j]` is therefore read as row `i`, column
        // `j` — the one reading under which recomposition inverts
        // decomposition.
        // §16's rotation matrix assumes a unit quaternion; a rounded or
        // hand-built one would scale or shear instead of turning.
        let [x, y, z, w] = unit(self.quaternion.wide()).unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let mut rotation = Matrix3d::IDENTITY.to_array_f64();
        let set = |r: &mut [f64; 16], i: usize, j: usize, v: f64| r[j * 4 + i] = v;
        set(&mut rotation, 0, 0, 1.0 - 2.0 * (y * y + z * z));
        set(&mut rotation, 0, 1, 2.0 * (x * y - z * w));
        set(&mut rotation, 0, 2, 2.0 * (x * z + y * w));
        set(&mut rotation, 1, 0, 2.0 * (x * y + z * w));
        set(&mut rotation, 1, 1, 1.0 - 2.0 * (x * x + z * z));
        set(&mut rotation, 1, 2, 2.0 * (y * z - x * w));
        set(&mut rotation, 2, 0, 2.0 * (x * z - y * w));
        set(&mut rotation, 2, 1, 2.0 * (y * z + x * w));
        set(&mut rotation, 2, 2, 1.0 - 2.0 * (x * x + y * y));
        // The specification's `multiply(a, b)`, "the 4x4 matrix product of
        // a * b", with its `matrix[i][j]` read as column `i`, row `j`.
        m = multiply4(&m, &rotation);

        // Apply skew. The specification reuses one temporary matrix and
        // clears only the entry set by the step before; when a step is
        // skipped (its skew zero), the entry before it survives and is
        // applied again. Each step here starts from the identity, which is
        // what the steps mean.
        let shear = |column: usize, row: usize, factor: f64| {
            let mut temp = Matrix3d::IDENTITY.to_array_f64();
            temp[column * 4 + row] = factor;
            temp
        };
        if skew[2] != 0.0 {
            m = multiply4(&m, &shear(2, 1, skew[2]));
        }
        if skew[1] != 0.0 {
            m = multiply4(&m, &shear(2, 0, skew[1]));
        }
        if skew[0] != 0.0 {
            m = multiply4(&m, &shear(1, 0, skew[0]));
        }

        // Apply scale.
        for i in 0..3 {
            for j in 0..4 {
                m[i * 4 + j] *= scale[i];
            }
        }

        Matrix3d::new_f64(m)
    }
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)] // points, matrices and their coordinates
mod tests {
    use super::*;
    use iced_core::Degrees;

    /// Equal as projective maps: §13.1.1 starts by dividing by `m44`, so a
    /// matrix comes back normalised, which maps every point the same.
    fn close(a: Matrix3d, b: Matrix3d, tolerance: f32) -> bool {
        let normalised = |m: Matrix3d| {
            let m = m.to_array();
            m.map(|v| v / m[15])
        };
        normalised(a)
            .iter()
            .zip(normalised(b))
            .all(|(x, y)| (x - y).abs() <= tolerance * (1.0 + y.abs()))
    }

    /// A deterministic spread: rotations about arbitrary axes, skews,
    /// non-uniform and mirrored scales, translations and perspective.
    fn samples() -> Vec<Matrix3d> {
        let mut seed = 99_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
        };
        let mut out = vec![
            Matrix3d::with_rotation_x(Degrees(30.0)),
            Matrix3d::with_rotation_y(Degrees(-70.0)),
            Matrix3d::with_rotation_z(Degrees(170.0)),
            Matrix3d::with_rotation([1.0, 1.0, 1.0], Degrees(120.0)),
            Matrix3d::with_scale(-1.0, 2.0, 3.0),
            Matrix3d::with_perspective(Some(400.0)) * Matrix3d::with_rotation_y(Degrees(40.0)),
        ];
        for _ in 0..200 {
            let rotation =
                Matrix3d::with_rotation([next(), next(), next()], Degrees(next() * 180.0));
            let scale = Matrix3d::with_scale(1.0 + next(), 1.5 + next(), 1.2 + next() * 0.9);
            let mut skew = Matrix3d::IDENTITY.to_array();
            skew[4] = next() * 0.5;
            skew[8] = next() * 0.5;
            skew[9] = next() * 0.5;
            let translation =
                Matrix3d::with_translation(next() * 100.0, next() * 100.0, next() * 50.0);
            let perspective = if next() > 0.0 {
                Matrix3d::with_perspective(Some(300.0 + next() * 200.0))
            } else {
                Matrix3d::IDENTITY
            };
            out.push(perspective * translation * rotation * Matrix3d::new(skew) * scale);
        }
        out
    }

    #[test]
    fn decomposition_round_trips() {
        for matrix in samples() {
            let parts = matrix.decompose().expect("decomposable");
            let back = parts.recompose();
            assert!(
                close(back, matrix, 1e-4),
                "{matrix:?}\n came back as\n{back:?}\n via {parts:?}"
            );
        }
    }

    /// With an XZ skew of zero, the YZ shear left in the
    /// shared temporary matrix must not be applied a second time with the
    /// XY one.
    #[test]
    fn each_skew_is_applied_once() {
        let parts = Decomposed3d {
            translation: [0.0; 3],
            scale: [1.0; 3],
            skew: [1.0, 0.0, 1.0],
            perspective: [0.0, 0.0, 0.0, 1.0],
            quaternion: Quaternion::IDENTITY,
        };
        // `I · Syz · Sxy`: the YZ shear (column 2, row 1), then the XY one
        // (column 1, row 0), each once.
        let mut yz = Matrix3d::IDENTITY.to_array();
        yz[9] = 1.0;
        let mut xy = Matrix3d::IDENTITY.to_array();
        xy[4] = 1.0;
        let expected = Matrix3d::new(yz) * Matrix3d::new(xy);
        let got = parts.recompose();
        assert!(close(got, expected, 1e-6), "{got:?}");
        let back = expected.decompose().expect("decomposable").recompose();
        assert!(close(back, expected, 1e-5), "{back:?}");
    }

    /// At an exact half turn the antisymmetric part of the
    /// rotation vanishes, so it cannot give the axis' signs; the symmetric
    /// part must.
    #[test]
    fn exact_half_turns_keep_their_axis() {
        // `2nnᵀ − I`, written out exactly as a `matrix3d()` would state it:
        // its antisymmetric part is exactly zero.
        let half_turn = |n: [f32; 3]| {
            let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let n = n.map(|v| v / length);
            let mut m = Matrix3d::IDENTITY.to_array();
            for column in 0..3 {
                for row in 0..3 {
                    let identity = if row == column { 1.0 } else { 0.0 };
                    m[column * 4 + row] = 2.0 * n[row] * n[column] - identity;
                }
            }
            Matrix3d::new(m)
        };
        for axis in [
            [1.0, -1.0, 0.0],
            [1.0, 1.0, -1.0],
            [-1.0, 2.0, 3.0],
            [0.0, 1.0, -1.0],
            [1.0, 0.0, 0.0],
        ] {
            let m = half_turn(axis);
            let back = m.decompose().expect("decomposable").recompose();
            assert!(
                close(back, m, 1e-5),
                "{axis:?}: {m:?}\n came back as {back:?}"
            );
        }
    }

    /// Two distinct, nearly opposite quaternions: `slerp_raw` follows the
    /// raw long arc without switching near the antipode, while shortest-arc
    /// `slerp` stays close to `a`.
    #[test]
    fn a_nearly_antipodal_slerp_takes_shortest_arc_while_raw_keeps_its_arc() {
        let a = Quaternion::IDENTITY;
        // Deltas whose `w` still differs from −1 in `f32`: a distinct,
        // nearly opposite quaternion, with a defined arc.
        for delta in [1e-2_f32, 1e-3, 3e-4] {
            let b = Quaternion::new(delta, 0.0, 0.0, -(1.0 - delta * delta).sqrt());
            let raw_half = a.slerp_raw(b, 0.5);
            // The raw long arc's midpoint is a quarter of the way round the
            // quaternion sphere: (±1, 0, 0, ~0).
            assert!(raw_half.x.abs() > 0.99, "δ = {delta}: {raw_half:?}");
            let length = (raw_half.x * raw_half.x
                + raw_half.y * raw_half.y
                + raw_half.z * raw_half.z
                + raw_half.w * raw_half.w)
                .sqrt();
            assert!((length - 1.0).abs() < 1e-5);

            // Shortest-arc `slerp` flips `b` so the midpoint stays near `a`.
            let short_half = a.slerp(b, 0.5);
            assert!(short_half.w > 0.999, "δ = {delta}: {short_half:?}");
            assert!(short_half.x.abs() < delta, "δ = {delta}: {short_half:?}");
        }
        // Opposite rotations (`dot = −1`) have no arc: `self` comes back,
        // even when rounded off unit length.
        assert_eq!(a.slerp(Quaternion::new(0.0, 0.0, 0.0, -1.0), 0.5), a);
        assert_eq!(
            a.slerp(Quaternion::new(0.0, 0.0, 0.0, -1.000_000_1), 0.5),
            a
        );
        assert_eq!(a.slerp_raw(Quaternion::new(0.0, 0.0, 0.0, -1.0), 0.5), a);
        assert_eq!(
            a.slerp_raw(Quaternion::new(0.0, 0.0, 0.0, -1.000_000_1), 0.5),
            a
        );
    }

    /// Rounded quaternions are not exactly unit, and a
    /// quaternion and its negation are the same rotation. Blending them must
    /// stay on that rotation, not collapse towards zero.
    #[test]
    fn rounding_never_turns_a_rotation_into_nothing() {
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let q = Quaternion::new(s, s, 0.0, 0.0);
        let minus = Quaternion::new(-s, -s, 0.0, 0.0);
        for t in [0.25, 0.5, 0.75] {
            for r in [q.slerp(minus, t), q.slerp_raw(minus, t)] {
                let length = (r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w).sqrt();
                assert!((length - 1.0).abs() < 1e-5, "t = {t}: {r:?}");
                let dot = r.x * q.x + r.y * q.y + r.z * q.z + r.w * q.w;
                assert!(
                    dot.abs() > 0.999_99,
                    "t = {t}: {r:?} is not the rotation of {q:?}"
                );
            }
        }
    }

    /// Two visually identical 180° rotations differing by 1-ULP rounding noise
    /// (one built exactly, one by `with_rotation` which `f32` rounding makes
    /// π + 8.7e-8 rad) decompose with opposite quaternion signs when
    /// canonicalised to `w ≥ 0` (`dot ≈ −1`). Shortest-arc slerp keeps the
    /// blend steady at 180° throughout instead of sweeping a 360° spin.
    #[test]
    fn nearly_equal_half_turns_stay_steady_along_the_shortest_arc() {
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let axis = [1.0, 1.0, 0.0];
        let exact = {
            let n = [s, s, 0.0];
            let mut m = Matrix3d::IDENTITY.to_array();
            for column in 0..3 {
                for row in 0..3 {
                    let identity = if row == column { 1.0 } else { 0.0 };
                    m[column * 4 + row] = 2.0 * n[row] * n[column] - identity;
                }
            }
            Matrix3d::new(m)
        };
        let built = Matrix3d::with_rotation(axis, Degrees(180.0));
        let (from, to) = (exact.decompose().unwrap(), built.decompose().unwrap());
        let quaternion = |q: Quaternion| [q.x, q.y, q.z, q.w].map(f64::from);
        let unit = |q: [f64; 4]| {
            let length = q.iter().map(|v| v * v).sum::<f64>().sqrt();
            q.map(|v| v / length)
        };
        let dot = |a: [f64; 4], b: [f64; 4]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let (a, b) = (
            unit(quaternion(from.quaternion)),
            unit(quaternion(to.quaternion)),
        );
        // The two decompositions have opposite signs (`dot ≈ −1`).
        assert!(dot(a, b) < -1.0 + 1e-6, "dot = {}", dot(a, b));
        // Throughout the blend, the rotation stays at the 180° half turn (no
        // 360° spin).
        for t in [0.0_f32, 0.25, 0.5, 0.75, 1.0] {
            let blend = from.interpolate(to, t).recompose();
            assert!(
                close(blend, exact, 1e-4),
                "t = {t}: drifted away from 180°: {blend:?}"
            );
        }
        // Halfway, the relative rotation `R_startᵀ · R_half` is the identity
        // (trace = +3), not a 180° excursion (trace = −1).
        let half = from.interpolate(to, 0.5).recompose().to_array();
        let start = exact.to_array();
        let relative_trace: f32 = (0..3)
            .map(|i| {
                (0..3)
                    .map(|k| start[i * 4 + k] * half[i * 4 + k])
                    .sum::<f32>()
            })
            .sum();
        assert!((relative_trace - 3.0).abs() < 1e-4, "{relative_trace}");
        // `slerp_raw` still follows the unflipped long arc when explicitly
        // requested.
        let raw = from.quaternion.slerp_raw(to.quaternion, 0.5);
        let raw_dot =
            raw.x * from.quaternion.x + raw.y * from.quaternion.y + raw.w * from.quaternion.w;
        assert!(raw_dot.abs() < 1e-4, "{raw:?}");
    }

    /// `slerp_raw` keeps its arc continuously up to the exact antipode, and
    /// shortest-arc `slerp` is continuous across both coincidence and the
    /// antipode.
    #[test]
    fn slerp_is_continuous_up_to_and_across_the_antipode() {
        let a = Quaternion::new(1.0, 0.0, 0.0, 0.0);
        let near = a.slerp_raw(Quaternion::new(-1.0, 4e-7, 0.0, 0.0), 0.5);
        let nearer = a.slerp_raw(Quaternion::new(-1.0, 5e-7, 0.0, 0.0), 0.5);
        for q in [near, nearer] {
            assert!(q.y > 0.999 && q.x.abs() < 1e-3, "{q:?}");
        }
        // Sweep the end towards the antipode, from both sides and along
        // several directions: `slerp_raw`'s midpoint stays put along each
        // approach, and `slerp`'s midpoint converges smoothly to `a`.
        for direction in [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.6, 0.0, 0.8],
        ] {
            let mut previous: Option<(Quaternion, f32)> = None;
            for k in 2..24 {
                let delta = 10_f32.powf(-(k as f32) / 3.0);
                let end = Quaternion::new(
                    -1.0,
                    delta * direction[1],
                    delta * direction[2],
                    delta * direction[3],
                );
                let mid = a.slerp_raw(end, 0.5);
                if let Some((p, previous_delta)) = previous {
                    let p: Quaternion = p;
                    let step = (mid.x - p.x).abs()
                        + (mid.y - p.y).abs()
                        + (mid.z - p.z).abs()
                        + (mid.w - p.w).abs();
                    assert!(
                        step <= 4.0 * (previous_delta - delta) + 1e-6,
                        "δ = {delta}: {p:?} → {mid:?}"
                    );
                }
                previous = Some((mid, delta));

                let short = a.slerp(end, 0.5);
                assert!(
                    (short.x - 1.0).abs() < delta + 1e-5,
                    "δ = {delta}: {short:?}"
                );
            }
        }
        // And through a sweep across coincidence and across the antipode.
        let mut previous: Option<Quaternion> = None;
        for k in -20_i32..=20 {
            let delta = k as f32 * 1e-6;
            let mid = a.slerp(Quaternion::new(1.0, delta, 0.0, 0.0), 0.5);
            if let Some(p) = previous {
                assert!((mid.y - p.y).abs() < 1e-6 && (mid.x - p.x).abs() < 1e-6);
            }
            previous = Some(mid);
        }
        let mut previous: Option<Quaternion> = None;
        for k in -20_i32..=20 {
            let delta = k as f32 * 1e-6;
            let mid = a.slerp(Quaternion::new(-1.0, delta, 0.0, 0.0), 0.5);
            if let Some(p) = previous {
                assert!((mid.y - p.y).abs() < 1e-6 && (mid.x - p.x).abs() < 1e-6);
            }
            previous = Some(mid);
        }
    }

    #[test]
    fn a_rotation_decomposes_into_its_half_angle_quaternion() {
        let parts = Matrix3d::with_rotation_z(Degrees(90.0))
            .decompose()
            .expect("decomposable");
        let half = std::f32::consts::FRAC_PI_4;
        assert!((parts.quaternion.z.abs() - half.sin()).abs() < 1e-6);
        assert!((parts.quaternion.w - half.cos()).abs() < 1e-6);
        assert!(parts.scale.iter().all(|s| (s - 1.0).abs() < 1e-6));
    }

    #[test]
    fn an_undecomposable_matrix_is_none() {
        assert!(Matrix3d::with_scale(1.0, 0.0, 1.0).decompose().is_none());
        let mut zero_w = Matrix3d::IDENTITY.to_array();
        zero_w[15] = 0.0;
        assert!(Matrix3d::new(zero_w).decompose().is_none());
        let mut broken = Matrix3d::IDENTITY.to_array();
        broken[0] = f32::INFINITY;
        assert!(Matrix3d::new(broken).decompose().is_none());
    }

    #[test]
    fn the_ends_of_a_blend_are_the_matrices() {
        let a = Matrix3d::with_rotation_x(Degrees(20.0)) * Matrix3d::with_scale(2.0, 1.0, 1.0);
        let b = Matrix3d::with_perspective(Some(500.0))
            * Matrix3d::with_translation(10.0, 0.0, 30.0)
            * Matrix3d::with_rotation_y(Degrees(80.0));
        let (da, db) = (a.decompose().unwrap(), b.decompose().unwrap());
        assert!(close(da.interpolate(db, 0.0).recompose(), a, 1e-4));
        assert!(close(da.interpolate(db, 1.0).recompose(), b, 1e-4));
        assert!(da.interpolate(db, 1.3).recompose().is_finite());
        assert!(da.interpolate(db, -0.4).recompose().is_finite());
    }

    /// Halfway between no turn and rotateY(90deg) is rotateY(45deg).
    #[test]
    fn a_single_axis_blend_turns_about_that_axis() {
        let from = Matrix3d::IDENTITY.decompose().unwrap();
        let to = Matrix3d::with_rotation_y(Degrees(90.0))
            .decompose()
            .unwrap();
        let half = from.interpolate(to, 0.5).recompose();
        assert!(
            close(half, Matrix3d::with_rotation_y(Degrees(45.0)), 1e-5),
            "{half:?}"
        );
    }

    /// `slerp` flips a quaternion with `dot < 0` to take the shortest arc;
    /// `slerp_raw` keeps the arc as given.
    #[test]
    fn slerp_takes_shortest_arc_and_slerp_raw_keeps_given_arc() {
        let a = Quaternion::IDENTITY;
        // Written with a negative scalar part: the same rotation as
        // (0, 0, -0.6, 0.8), so the raw arc from the identity goes the long
        // way through w < 0 while `slerp` flips it.
        let b = Quaternion::new(0.0, 0.0, 0.6, -0.8);
        let shortest = a.slerp(b, 0.5);
        let raw = a.slerp_raw(b, 0.5);
        assert!(raw.w < shortest.w);
        // Both stay unit length.
        for q in [raw, shortest] {
            let length = (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).sqrt();
            assert!((length - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn slerp_is_finite_at_coincident_and_opposite_quaternions() {
        let a = Quaternion::new(0.0, 0.6, 0.0, 0.8);
        let nearly = Quaternion::new(0.0, 0.600_000_1, 0.0, 0.799_999_9);
        let opposite = Quaternion::new(0.0, -0.6, 0.0, -0.8);
        for (to, t) in [(a, 0.3), (nearly, 0.5), (opposite, 0.5), (opposite, 1.0)] {
            let q = a.slerp(to, t);
            assert!([q.x, q.y, q.z, q.w].iter().all(|v| v.is_finite()), "{q:?}");
        }
        // Opposite quaternions are one rotation: the blend stays on it.
        let q = a.slerp(opposite, 0.5);
        assert!((q.y.abs() - 0.6).abs() < 1e-5 && (q.w.abs() - 0.8).abs() < 1e-5);
    }
}
