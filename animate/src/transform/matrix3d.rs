//! [`Matrix3d`]: a 4×4 homogeneous matrix, CSS's `matrix3d()`.

use std::ops::Mul;

use iced_core::Radians;

use super::affine::Affine;
use super::decompose3d::Decomposed3d;
use super::homography::Homography;

/// A 3D transform as a 4×4 homogeneous matrix: CSS's `matrix3d()`.
///
/// The sixteen values are stored in CSS's own column-major order, so
/// [`new`](Self::new) takes exactly what `matrix3d(…)` lists: the first four
/// are the first column, `m11 m12 m13 m14`. A point `(x, y, z)` maps to the
/// homogeneous `M·(x, y, z, 1)`; the y axis points down and the z axis
/// towards the viewer, as in CSS.
///
/// Products follow [`Affine`]'s convention: in `outer * inner`, `inner`
/// applies first, and [`then`](Self::then) reads in application order.
/// Values are held in `f64`, so a chain of products (an element's matrix in
/// its 3D rendering context) keeps planes that are coplanar by construction
/// coplanar to within `f64` rounding. They are authored and read back as
/// `f32` ([`new`](Self::new), [`to_array`](Self::to_array)), or at full
/// width ([`new_f64`](Self::new_f64), [`to_array_f64`](Self::to_array_f64)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matrix3d {
    m: [f64; 16],
}

impl Default for Matrix3d {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// The smallest `perspective()` distance CSS renders with: anything nearer
/// is treated as one pixel (CSS Transforms 2 §12.2).
pub(super) const MIN_PERSPECTIVE: f32 = 1.0;

impl Matrix3d {
    /// The matrix that changes nothing.
    pub const IDENTITY: Self = Self::new([
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ]);

    /// CSS `matrix3d(…)`: the sixteen values in column-major order.
    #[must_use]
    pub const fn new(columns: [f32; 16]) -> Self {
        let mut m = [0.0; 16];
        let mut i = 0;
        while i < 16 {
            m[i] = columns[i] as f64;
            i += 1;
        }
        Self { m }
    }

    /// [`new`](Self::new) at full width.
    #[must_use]
    pub const fn new_f64(columns: [f64; 16]) -> Self {
        Self { m: columns }
    }

    /// The sixteen values in `matrix3d()` (column-major) order, rounded to
    /// `f32`.
    #[must_use]
    pub fn to_array(self) -> [f32; 16] {
        self.m.map(|value| value as f32)
    }

    /// The sixteen values in `matrix3d()` (column-major) order, at full
    /// width.
    #[must_use]
    pub const fn to_array_f64(self) -> [f64; 16] {
        self.m
    }

    /// The value in `column` and `row`, both `0..4`: CSS's
    /// `m{column+1}{row+1}`, rounded to `f32`.
    #[must_use]
    pub const fn get(self, column: usize, row: usize) -> f32 {
        self.m[column * 4 + row] as f32
    }

    /// CSS `translate3d(x, y, z)`.
    #[must_use]
    pub const fn with_translation(x: f32, y: f32, z: f32) -> Self {
        let mut m = Self::IDENTITY.m;
        m[12] = x as f64;
        m[13] = y as f64;
        m[14] = z as f64;
        Self { m }
    }

    /// CSS `scale3d(x, y, z)`. Negative factors mirror; zero collapses.
    #[must_use]
    pub const fn with_scale(x: f32, y: f32, z: f32) -> Self {
        let mut m = Self::IDENTITY.m;
        m[0] = x as f64;
        m[5] = y as f64;
        m[10] = z as f64;
        Self { m }
    }

    /// CSS `rotateX(angle)`: the top edge tips away from the viewer for a
    /// positive angle.
    #[must_use]
    pub fn with_rotation_x(angle: impl Into<Radians>) -> Self {
        Self::with_rotation([1.0, 0.0, 0.0], angle)
    }

    /// CSS `rotateY(angle)`.
    #[must_use]
    pub fn with_rotation_y(angle: impl Into<Radians>) -> Self {
        Self::with_rotation([0.0, 1.0, 0.0], angle)
    }

    /// CSS `rotateZ(angle)`: the same map as the 2D `rotate(angle)`,
    /// clockwise on screen.
    #[must_use]
    pub fn with_rotation_z(angle: impl Into<Radians>) -> Self {
        Self::with_rotation([0.0, 0.0, 1.0], angle)
    }

    /// CSS `rotate3d(x, y, z, angle)`: a rotation by `angle` about the
    /// direction `axis`, clockwise as one looks from the end of the vector
    /// towards the origin. An axis that cannot be normalised (zero, or not
    /// finite) is no rotation at all (CSS Transforms 2 §12.2).
    ///
    /// Built exactly as §16 writes it, from `sin(α/2)·cos(α/2)` and
    /// `sin²(α/2)`, in `f64`.
    #[must_use]
    pub fn with_rotation(axis: [f32; 3], angle: impl Into<Radians>) -> Self {
        let [x, y, z] = axis.map(f64::from);
        let length = (x * x + y * y + z * z).sqrt();
        if !(length.is_finite() && length > 0.0) {
            return Self::IDENTITY;
        }
        let (x, y, z) = (x / length, y / length, z / length);
        let half = f64::from(angle.into().0) / 2.0;
        let (sin, cos) = half.sin_cos();
        let sc = sin * cos;
        let sq = sin * sin;

        // §16, written by rows; stored by columns below.
        let rows = [
            [
                1.0 - 2.0 * (y * y + z * z) * sq,
                2.0 * (x * y * sq - z * sc),
                2.0 * (x * z * sq + y * sc),
            ],
            [
                2.0 * (x * y * sq + z * sc),
                1.0 - 2.0 * (x * x + z * z) * sq,
                2.0 * (y * z * sq - x * sc),
            ],
            [
                2.0 * (x * z * sq - y * sc),
                2.0 * (y * z * sq + x * sc),
                1.0 - 2.0 * (x * x + y * y) * sq,
            ],
        ];
        let mut m = Self::IDENTITY.m;
        for (row, values) in rows.iter().enumerate() {
            for (column, value) in values.iter().enumerate() {
                m[column * 4 + row] = *value;
            }
        }
        Self { m }
    }

    /// CSS `perspective(distance)`; `None` is `perspective(none)`, the
    /// identity. A distance below one pixel is treated as one pixel, as CSS
    /// requires; a non-finite or negative one is `none`.
    #[must_use]
    pub fn with_perspective(distance: Option<f32>) -> Self {
        match distance {
            Some(d) if d.is_finite() && d >= 0.0 => {
                let mut m = Self::IDENTITY.m;
                m[11] = -1.0 / f64::from(d.max(MIN_PERSPECTIVE));
                Self { m }
            }
            _ => Self::IDENTITY,
        }
    }

    /// This matrix, then `next`: the product `next * self`.
    #[must_use]
    pub fn then(self, next: Self) -> Self {
        next * self
    }

    /// This matrix applied about `origin` rather than about `(0, 0, 0)`:
    /// `T(origin) · self · T(−origin)`.
    #[must_use]
    pub fn around(self, origin: [f32; 3]) -> Self {
        let [x, y, z] = origin;
        Self::with_translation(x, y, z) * self * Self::with_translation(-x, -y, -z)
    }

    /// Whether every value is a finite number that `f32` can hold.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.m
            .iter()
            .all(|value| value.is_finite() && value.abs() <= f64::from(f32::MAX))
    }

    fn wide(self) -> [f64; 16] {
        self.m
    }

    /// The determinant, computed in `f64`.
    #[must_use]
    pub fn determinant(self) -> f32 {
        determinant4(&self.wide()) as f32
    }

    /// Whether the matrix has no [inverse](Self::inverse), as
    /// [`Affine::is_singular`]: a determinant of exactly zero, a value that
    /// is not finite, or an inverse past `f32`. However small, a matrix that
    /// can be undone is not singular.
    ///
    /// A matrix singular in depth alone — `scaleZ(0)`, say — can still be
    /// drawn: what draws is its [flattening](Self::flatten), which has its
    /// own inverse.
    #[must_use]
    pub fn is_singular(self) -> bool {
        self.inverse().is_none()
    }

    /// The matrix that undoes this one; `None` when it is
    /// [singular](Self::is_singular).
    #[must_use]
    pub fn inverse(self) -> Option<Self> {
        let wide = self.wide();
        let det = determinant4(&wide);
        if !self.is_finite() || det == 0.0 || !det.is_finite() {
            return None;
        }
        let inverse = Self::new_f64(inverse4(&wide, det));
        // It must undo this one: finite, held by `f32` when read back, and
        // with the reciprocal determinant (which rounding in a matrix too
        // ill-conditioned to invert would break).
        let undoes = (determinant4(&inverse.wide()) * det - 1.0).abs() < 1e-3;
        (inverse.is_finite() && undoes).then_some(inverse)
    }

    /// Whether this is a CSS "2D matrix": `m31 m32 m13 m23 m43 m14 m24 m34`
    /// all zero and `m33 = m44 = 1`. Exact, with no tolerance.
    #[must_use]
    pub fn is_2d(self) -> bool {
        let m = &self.m;
        [m[8], m[9], m[2], m[6], m[14], m[3], m[7], m[11]]
            .iter()
            .all(|value| *value == 0.0)
            && m[10] == 1.0
            && m[15] == 1.0
    }

    /// The same map as a 2D [`Affine`], when it [is one](Self::is_2d)
    /// exactly; `None` whenever depth or perspective would be lost.
    #[must_use]
    pub fn to_affine(self) -> Option<Affine> {
        let m = &self.m;
        self.is_2d().then(|| {
            Affine::new(
                m[0] as f32,
                m[1] as f32,
                m[4] as f32,
                m[5] as f32,
                m[12] as f32,
                m[13] as f32,
            )
        })
    }

    /// Where `point` goes, as the homogeneous `(x, y, z, w)` before the
    /// perspective division.
    #[must_use]
    pub fn map_point(self, point: [f32; 3]) -> [f32; 4] {
        let [x, y, z] = point.map(f64::from);
        let m = &self.m;
        [0, 1, 2, 3].map(|row| (m[row] * x + m[4 + row] * y + m[8 + row] * z + m[12 + row]) as f32)
    }

    /// The plane `z = 0` drawn flat: the projective map of the plane this
    /// matrix draws a box under, with depth dropped (rows and columns x, y
    /// and w).
    ///
    /// Returned [normalised](Homography::normalised): scaled so its `w` row
    /// is at most one in size. Every positive multiple of a homogeneous
    /// matrix is the same map, and this is the one every renderer is handed,
    /// so a matrix scaled by `1e-20` or `1e20` draws as it does unscaled
    /// instead of underflowing or overflowing `f32` downstream. A matrix
    /// whose `w` row is already `(0, 0, 1)` is returned exactly.
    #[must_use]
    pub fn flatten(self) -> Homography {
        let m = &self.m;
        let h = [
            m[0], m[4], m[12], //
            m[1], m[5], m[13], //
            m[3], m[7], m[15],
        ];
        // Scaled in `f64` first, so a matrix past `f32` at its own scale
        // still reaches `f32` intact.
        let size = h[6].abs().max(h[7].abs()).max(h[8].abs());
        let scale = if size.is_finite() && size > 0.0 && [h[6], h[7], h[8]] != [0.0, 0.0, 1.0] {
            size
        } else {
            1.0
        };
        Homography::new(h.map(|value| (value / scale) as f32)).normalised()
    }

    /// This matrix with its depth output dropped: CSS's flattening of a
    /// plane into its parent's (`transform-style: flat`). Composed with a
    /// parent's matrix, it draws exactly what flattening then transforming
    /// would.
    #[must_use]
    pub fn flattened(self) -> Self {
        let mut m = self.m;
        for column in 0..4 {
            m[column * 4 + 2] = 0.0;
        }
        Self { m }
    }

    /// Whether the front of a box drawn under this matrix faces the viewer.
    /// `false` is CSS's "back face showing": the state in which
    /// `backface-visibility: hidden` culls the box.
    ///
    /// CSS Transforms 2 §10 says to test the sign of `m33`, and its own issue
    /// (#917) says that cannot be enough. This tests the front's normal
    /// instead: with the eye at infinity along `+z` after the perspective
    /// division, the front faces the viewer when `(M⁻¹)₃₃ > 0`, which is the
    /// sign of `cof₃₃(M) · det(M)`. For a rotation that is the spec's `m33`;
    /// a mirror such as `scale(-1, 1)` stays visible, as a mirror is not a
    /// back; and an off-axis perspective is judged as drawn. When the
    /// determinant is zero (`scaleZ(0)`), the spec's own `m33 ≥ 0` decides.
    #[must_use]
    pub fn is_front_facing(self) -> bool {
        let wide = self.wide();
        let det = determinant4(&wide);
        if det == 0.0 || !det.is_finite() {
            return self.m[10] >= 0.0;
        }
        let cofactor = minor(&wide, 2, 2);
        cofactor.is_finite() && ((cofactor > 0.0 && det > 0.0) || (cofactor < 0.0 && det < 0.0))
    }

    /// The decomposition CSS interpolates a 3D matrix through (CSS
    /// Transforms 2 §13.1.1); `None` when the matrix cannot be decomposed.
    #[must_use]
    pub fn decompose(self) -> Option<Decomposed3d> {
        Decomposed3d::of(self)
    }
}

impl Mul for Matrix3d {
    type Output = Self;

    /// The matrix product: `rhs` applies first, then `self`.
    fn mul(self, rhs: Self) -> Self {
        Self::new_f64(multiply4(&self.m, &rhs.m))
    }
}

impl From<Affine> for Matrix3d {
    #[allow(clippy::many_single_char_names)] // CSS's `matrix(a, b, c, d, e, f)`
    fn from(affine: Affine) -> Self {
        let [a, b, c, d, e, f] = affine.to_array();
        Self::new([
            a, b, 0.0, 0.0, //
            c, d, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            e, f, 0.0, 1.0,
        ])
    }
}

/// `a · b` for column-major 4×4 matrices.
pub(super) fn multiply4(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0; 16];
    for column in 0..4 {
        for row in 0..4 {
            out[column * 4 + row] = (0..4).map(|k| a[k * 4 + row] * b[column * 4 + k]).sum();
        }
    }
    out
}

/// The 3×3 minor of `m` without `skip_column` and `skip_row`.
fn minor(m: &[f64; 16], skip_column: usize, skip_row: usize) -> f64 {
    let mut values = [0.0; 9];
    let mut at = 0;
    for column in (0..4).filter(|c| *c != skip_column) {
        for row in (0..4).filter(|r| *r != skip_row) {
            values[at] = m[column * 4 + row];
            at += 1;
        }
    }
    determinant3(&values)
}

/// The determinant of a 3×3 matrix (any consistent layout).
pub(super) fn determinant3(m: &[f64; 9]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[3] * (m[1] * m[8] - m[2] * m[7])
        + m[6] * (m[1] * m[5] - m[2] * m[4])
}

pub(super) fn determinant4(m: &[f64; 16]) -> f64 {
    (0..4)
        .map(|column| {
            let sign = if column % 2 == 0 { 1.0 } else { -1.0 };
            sign * m[column * 4] * minor(m, column, 0)
        })
        .sum()
}

/// The inverse of `m`, whose determinant is `det` (non-zero): the adjugate
/// over the determinant.
pub(super) fn inverse4(m: &[f64; 16], det: f64) -> [f64; 16] {
    let mut out = [0.0; 16];
    for column in 0..4 {
        for row in 0..4 {
            let sign = if (row + column) % 2 == 0 { 1.0 } else { -1.0 };
            // The adjugate is the transposed cofactor matrix.
            out[column * 4 + row] = sign * minor(m, row, column) / det;
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)] // points, matrices and their coordinates
mod tests {
    use super::*;
    use iced_core::{Degrees, Point};

    /// Only a matrix with no inverse is singular, whatever its scale: a
    /// tiny but drawable plane is invertible in 3D as it is in 2D.
    #[test]
    fn tiny_invertible_matrices_are_not_singular() {
        for m in [
            Matrix3d::with_scale(0.01, 0.01, 1e-4),
            Matrix3d::with_scale(5e-5, 5e-5, 1.0),
            Matrix3d::with_scale(1e-20, 1e-20, 1e-20),
        ] {
            assert!(!m.is_singular(), "{m:?}");
            let inverse = m.inverse().expect("invertible");
            assert!(close(inverse * m, Matrix3d::IDENTITY), "{inverse:?}");
        }
        assert!(Matrix3d::with_scale(1.0, 1.0, 0.0).is_singular());
        assert_eq!(
            Matrix3d::with_scale(1e-39, 1.0, 1.0).inverse(),
            None,
            "inverse past f32"
        );
    }

    fn close(a: Matrix3d, b: Matrix3d) -> bool {
        a.m.iter().zip(b.m).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    fn project(m: Matrix3d, p: [f32; 3]) -> [f32; 3] {
        let [x, y, z, w] = m.map_point(p);
        [x / w, y / w, z / w]
    }

    #[test]
    fn the_axis_rotations_are_rotate3d_about_their_axes() {
        let angle = Degrees(33.0);
        let general = |axis| Matrix3d::with_rotation(axis, angle);
        assert_eq!(Matrix3d::with_rotation_x(angle), general([1.0, 0.0, 0.0]));
        assert_eq!(Matrix3d::with_rotation_y(angle), general([0.0, 1.0, 0.0]));
        assert_eq!(Matrix3d::with_rotation_z(angle), general([0.0, 0.0, 1.0]));
        // An axis is normalised first.
        assert!(close(general([0.0, 0.0, 7.0]), general([0.0, 0.0, 1.0])));
    }

    /// §16's matrices, entry by entry: rotateX moves y towards z.
    #[test]
    fn rotations_match_the_specification_matrices() {
        let (sin, cos) = 30_f32.to_radians().sin_cos();
        let x = Matrix3d::with_rotation_x(Degrees(30.0));
        // m22 = cos, m23 = sin, m32 = −sin, m33 = cos.
        assert!((x.get(1, 1) - cos).abs() < 1e-6);
        assert!((x.get(1, 2) - sin).abs() < 1e-6);
        assert!((x.get(2, 1) + sin).abs() < 1e-6);
        let y = Matrix3d::with_rotation_y(Degrees(30.0));
        // m31 = sin, m13 = −sin.
        assert!((y.get(2, 0) - sin).abs() < 1e-6);
        assert!((y.get(0, 2) + sin).abs() < 1e-6);
    }

    #[test]
    fn rotate_z_is_the_2d_rotation() {
        let z = Matrix3d::with_rotation_z(Degrees(25.0));
        let flat = z.to_affine().expect("rotateZ is a 2D matrix");
        let two_d = Affine::with_rotation(Degrees(25.0));
        assert!(
            flat.to_array()
                .iter()
                .zip(two_d.to_array())
                .all(|(a, b)| (a - b).abs() < 1e-6)
        );
    }

    #[test]
    fn an_unnormalisable_axis_is_no_rotation() {
        assert_eq!(
            Matrix3d::with_rotation([0.0, 0.0, 0.0], Degrees(90.0)),
            Matrix3d::IDENTITY
        );
        assert_eq!(
            Matrix3d::with_rotation([f32::NAN, 0.0, 1.0], Degrees(90.0)),
            Matrix3d::IDENTITY
        );
    }

    #[test]
    fn perspective_scales_by_d_over_d_minus_z() {
        let p = Matrix3d::with_perspective(Some(500.0));
        assert_eq!(p.get(2, 3), -1.0 / 500.0);
        // z = 250 is half way to the eye: twice the size.
        let [x, y, _] = project(p, [10.0, 20.0, 250.0]);
        assert!((x - 20.0).abs() < 1e-4 && (y - 40.0).abs() < 1e-4);
        // The plane z = 0 is unchanged.
        assert_eq!(project(p, [3.0, 4.0, 0.0]), [3.0, 4.0, 0.0]);
        assert_eq!(Matrix3d::with_perspective(None), Matrix3d::IDENTITY);
        // Below one pixel is one pixel.
        assert_eq!(Matrix3d::with_perspective(Some(0.0)).get(2, 3), -1.0);
        assert_eq!(Matrix3d::with_perspective(Some(0.25)).get(2, 3), -1.0);
    }

    #[test]
    fn products_apply_right_to_left_and_then_reads_in_order() {
        let move_z = Matrix3d::with_translation(0.0, 0.0, 10.0);
        let turn = Matrix3d::with_rotation_y(Degrees(90.0));
        // Move then turn: (0, 0, 10) turns onto the x axis.
        let p = project(move_z.then(turn), [0.0, 0.0, 0.0]);
        assert!((p[0] - 10.0).abs() < 1e-4 && p[2].abs() < 1e-4, "{p:?}");
        assert_eq!(move_z.then(turn), turn * move_z);
    }

    #[test]
    fn an_affine_round_trips_and_only_2d_matrices_are_affine() {
        let affine = Affine::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
        let matrix = Matrix3d::from(affine);
        assert!(matrix.is_2d());
        assert_eq!(matrix.to_affine(), Some(affine));
        // A singular 2D map is still affine.
        let flat = Matrix3d::from(Affine::with_scale(0.0, 1.0));
        assert_eq!(flat.to_affine(), Some(Affine::with_scale(0.0, 1.0)));

        for three_d in [
            Matrix3d::with_translation(0.0, 0.0, 1.0),
            Matrix3d::with_rotation_x(Degrees(10.0)),
            Matrix3d::with_perspective(Some(800.0)),
            Matrix3d::with_scale(1.0, 1.0, 2.0),
        ] {
            assert!(!three_d.is_2d());
            assert_eq!(three_d.to_affine(), None, "{three_d:?}");
        }
    }

    #[test]
    fn the_inverse_undoes_a_perspective_turn() {
        let m = Matrix3d::with_translation(10.0, -5.0, 3.0)
            * Matrix3d::with_perspective(Some(400.0))
            * Matrix3d::with_rotation([1.0, 2.0, 0.5], Degrees(40.0))
            * Matrix3d::with_scale(2.0, -1.0, 0.5);
        let inverse = m.inverse().expect("invertible");
        assert!(close(inverse * m, Matrix3d::IDENTITY));
        assert!(close(m * inverse, Matrix3d::IDENTITY));
    }

    #[test]
    fn collapsed_and_broken_matrices_have_no_inverse() {
        assert_eq!(Matrix3d::with_scale(1.0, 1.0, 0.0).inverse(), None);
        let mut broken = Matrix3d::IDENTITY.to_array();
        broken[5] = f32::NAN;
        assert_eq!(Matrix3d::new(broken).inverse(), None);
        // Huge but invertible: exact in f64.
        let huge = Matrix3d::with_scale(1e20, 1e20, 1.0);
        let inverse = huge.inverse().expect("a uniform scale is invertible");
        assert!((inverse.get(0, 0) * 1e20 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn flattening_keeps_the_plane_and_drops_depth() {
        let m = Matrix3d::with_perspective(Some(500.0)) * Matrix3d::with_rotation_y(Degrees(60.0));
        let h = m.flatten();
        for (x, y) in [(10.0, 0.0), (-30.0, 20.0), (0.0, -7.0)] {
            let full = project(m, [x, y, 0.0]);
            let drawn = h.map_point(Point::new(x, y)).expect("in front");
            assert!((drawn.x - full[0]).abs() < 1e-3 && (drawn.y - full[1]).abs() < 1e-3);
        }
        // Composed with a parent, `flattened` is flatten-then-transform.
        let child = Matrix3d::with_rotation_x(Degrees(50.0));
        let flat = child.flattened();
        let p = flat.map_point([3.0, 8.0, 0.0]);
        assert_eq!(p[2], 0.0);
    }

    #[test]
    fn back_faces_follow_the_normal_not_the_mirror() {
        assert!(Matrix3d::IDENTITY.is_front_facing());
        assert!(!Matrix3d::with_rotation_y(Degrees(180.0)).is_front_facing());
        assert!(!Matrix3d::with_rotation_x(Degrees(120.0)).is_front_facing());
        assert!(Matrix3d::with_rotation_y(Degrees(60.0)).is_front_facing());
        // A 2D mirror is not a back face.
        assert!(Matrix3d::with_scale(-1.0, 1.0, 1.0).is_front_facing());
        assert!(Matrix3d::from(Affine::with_scale(-1.0, -1.0)).is_front_facing());
        // scaleZ(-1) turns the front away; scaleZ(0) falls back to m33.
        assert!(!Matrix3d::with_scale(1.0, 1.0, -1.0).is_front_facing());
        assert!(Matrix3d::with_scale(1.0, 1.0, 0.0).is_front_facing());
    }

    /// Off axis under perspective, a plane turned by less than 90° can show
    /// its back: the eye looks at it from the side. `rotateY(80deg)` turns
    /// the front towards `+x`, so a plane far to the right of the eye faces
    /// away from it, while one on the eye's axis faces the viewer.
    #[test]
    fn perspective_judges_the_face_as_drawn() {
        let perspective = Matrix3d::with_perspective(Some(100.0));
        let turned = Matrix3d::with_rotation_y(Degrees(80.0));
        let centred = perspective * turned;
        assert!(centred.is_front_facing());
        let right = perspective * Matrix3d::with_translation(1000.0, 0.0, 0.0) * turned;
        assert!(!right.is_front_facing());
    }

    /// Computing `cof₃₃(M)` directly in `f64` avoids overflowing `f32` when
    /// `m[0..13] / w_max > f32::MAX` (where `flatten().normalised()` overflows
    /// to infinity) and avoids underflowing `cofactor * det` for tiny scales.
    #[test]
    fn is_front_facing_handles_extreme_scales_without_f32_overflow() {
        let mut front = Matrix3d::IDENTITY.to_array();
        front[0] = 10.0;
        front[5] = 10.0;
        front[15] = 1e-38;
        let front = Matrix3d::new(front);
        assert!(
            !front.flatten().is_finite(),
            "test setup: flatten().normalised() overflows f32"
        );
        assert!(front.is_front_facing());

        let mut back = front.to_array();
        back[10] = -1.0;
        assert!(!Matrix3d::new(back).is_front_facing());

        // Very small entries whose `cofactor * det` product would underflow
        // `f64` to zero, even though both signs are well-defined.
        let tiny_front = Matrix3d::new([
            1e-45, 0.0, 0.0, 0.0, //
            0.0, 1e-45, 0.0, 0.0, //
            0.0, 0.0, 1e-45, 0.0, //
            0.0, 0.0, 0.0, 1e-45,
        ]);
        assert!(tiny_front.is_front_facing());
        let mut tiny_back = tiny_front.to_array();
        tiny_back[10] = -1e-45;
        assert!(!Matrix3d::new(tiny_back).is_front_facing());
    }
}
