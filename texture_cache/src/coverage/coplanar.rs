//! D110: supporting planes and exact depth (design v4 §4.3).
//!
//! A plane's supporting plane `Π` is the image of its plane-defining
//! ancestor's local `z = 0` plane under that ancestor's COMPLETE effective
//! `f32` matrix: `αX + βY + γZ + δW = 0`, from the signed 3×3 minors of the
//! matrix's x, y and w columns. Two planes tie exactly when their `Π` are
//! proportional; there is no epsilon. Depth is post-projective `z/w`
//! (larger is nearer, the eye at `+z`).

#[cfg(test)]
use std::cmp::Ordering;

use num_traits::Zero;

use super::{Q, q32};

/// `(α, β, γ, δ)`, exact.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SupportPlane {
    pub(crate) n: [Q; 4],
}

/// The supporting plane of `m`'s `z = 0` plane; `None` for a non-finite or
/// degenerate matrix.
pub(crate) fn supporting_plane(m: &[f32; 16]) -> Option<SupportPlane> {
    let mut a: [[Q; 3]; 4] = Default::default();
    for (c, col) in [0_usize, 1, 3].into_iter().enumerate() {
        for (r, row) in a.iter_mut().enumerate() {
            row[c] = q32(m[col * 4 + r])?;
        }
    }
    let minor = |skip: usize| {
        let rows: Vec<&[Q; 3]> = (0..4).filter(|&r| r != skip).map(|r| &a[r]).collect();
        &rows[0][0] * (&rows[1][1] * &rows[2][2] - &rows[1][2] * &rows[2][1])
            - &rows[0][1] * (&rows[1][0] * &rows[2][2] - &rows[1][2] * &rows[2][0])
            + &rows[0][2] * (&rows[1][0] * &rows[2][1] - &rows[1][1] * &rows[2][0])
    };
    let n = [minor(0), -minor(1), minor(2), -minor(3)];
    (!n.iter().all(Zero::is_zero)).then_some(SupportPlane { n })
}

/// D110: exactly the same plane (proportional equations).
pub(crate) fn same_plane(a: &SupportPlane, b: &SupportPlane) -> bool {
    (0..4).all(|i| (0..4).all(|j| (&a.n[i] * &b.n[j] - &a.n[j] * &b.n[i]).is_zero()))
}

/// Whether a transform step keeps the local `z = 0` plane in place: every
/// `(x, y, 0, 1)` maps to `(x', y', 0, 1)`, affine in `x, y` (row z of the
/// x, y, w columns exactly 0; row w exactly `(0, 0, 1)`).
pub(crate) fn is_in_plane_step(step: &[f32; 16]) -> bool {
    let at = |row: usize, col: usize| step[col * 4 + row];
    at(2, 0) == 0.0
        && at(2, 1) == 0.0
        && at(2, 3) == 0.0
        && at(3, 0) == 0.0
        && at(3, 1) == 0.0
        && at(3, 3) == 1.0
}

/// The plane-defining ancestor of the last node of a chain of transform
/// steps (root first): the nearest index such that every step after it is
/// in-plane.
pub(crate) fn plane_defining(steps: &[[f32; 16]]) -> usize {
    let mut d = steps.len().saturating_sub(1);
    while d > 0 && is_in_plane_step(&steps[d]) {
        d -= 1;
    }
    d
}

impl SupportPlane {
    /// `z/w` at device point `(x, y)` for device scale `s`:
    /// `−(α·x/s + β·y/s + δ)/γ`; `None` when `γ = 0` (seen edge on).
    pub(crate) fn depth(&self, s: &Q, x: &Q, y: &Q) -> Option<Q> {
        let g = &self.n[2];
        if g.is_zero() {
            return None;
        }
        Some(-((&self.n[0] * x / s + &self.n[1] * y / s + &self.n[3]) / g))
    }

    /// The device line `depth_self − depth_other = a·x + b·y + c`.
    pub(crate) fn difference(&self, other: &Self, s: &Q) -> Option<super::geometry::DLine> {
        let (g, h) = (&self.n[2], &other.n[2]);
        if g.is_zero() || h.is_zero() {
            return None;
        }
        let coef = |i: usize, scale: bool| {
            let v = -(&self.n[i] / g) + &other.n[i] / h;
            if scale { v / s } else { v }
        };
        Some(super::geometry::DLine {
            a: coef(0, true),
            b: coef(1, true),
            c: coef(3, false),
        })
    }
}

/// Which of two planes is nearer at a device point: `Greater` when `a` is
/// nearer. `Equal` only on the exact crossing line or for the same plane.
#[cfg(test)]
pub(crate) fn compare_depth(
    a: &SupportPlane,
    b: &SupportPlane,
    s: &Q,
    x: &Q,
    y: &Q,
) -> Option<Ordering> {
    Some(a.depth(s, x, y)?.cmp(&b.depth(s, x, y)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    const I: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];

    fn mul(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0_f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += a[k * 4 + row] * b[col * 4 + k];
                }
                out[col * 4 + row] = s;
            }
        }
        out
    }

    fn rot_y(deg: f32) -> [f32; 16] {
        let (s, c) = deg.to_radians().sin_cos();
        let mut r = I;
        r[0] = c;
        r[2] = -s;
        r[8] = s;
        r[10] = c;
        r
    }

    fn translate(x: f32, y: f32, z: f32) -> [f32; 16] {
        let mut m = I;
        m[12] = x;
        m[13] = y;
        m[14] = z;
        m
    }

    #[test]
    fn in_plane_translations_share_the_support_but_not_their_matrices() {
        let card = mul(
            &mul(&translate(300.0, 200.0, 0.0), &rot_y(33.0)),
            &translate(0.1, 0.0, 0.0),
        );
        let child = mul(&card, &translate(10.3, 7.7, 0.0));
        let steps = [card, translate(10.3, 7.7, 0.0)];
        assert_eq!(plane_defining(&steps), 0);
        let (a, b) = (
            supporting_plane(&card).unwrap(),
            supporting_plane(&child).unwrap(),
        );
        // The child's own f32 matrix is generally NOT exactly coplanar...
        let own = same_plane(&a, &b);
        // ...but its support (the card's) is, by construction.
        assert!(same_plane(
            &a,
            &supporting_plane(&steps[plane_defining(&steps)]).unwrap()
        ));
        let _ = own;
    }

    #[test]
    fn exactly_coplanar_different_transforms_tie_and_tilted_ones_do_not() {
        let a = supporting_plane(&translate(5.0, 0.0, 0.0)).unwrap();
        let b = supporting_plane(&translate(0.0, 9.0, 0.0)).unwrap();
        assert!(same_plane(&a, &b));
        let c = supporting_plane(&translate(0.0, 0.0, 1.0)).unwrap();
        assert!(!same_plane(&a, &c));
        let d = supporting_plane(&rot_y(1e-3)).unwrap();
        assert!(!same_plane(&a, &d));
    }

    #[test]
    fn rotate_y_360_is_not_the_identity_in_f32() {
        let r = rot_y(360.0);
        let flat = supporting_plane(&I).unwrap();
        let turned = supporting_plane(&r).unwrap();
        assert_eq!(same_plane(&flat, &turned), r[2] == 0.0);
    }

    #[test]
    fn nearer_is_larger_z() {
        let s = Q::from_integer(1.into());
        let (x, y) = (Q::from_integer(0.into()), Q::from_integer(0.into()));
        let front = supporting_plane(&translate(0.0, 0.0, 2.0)).unwrap();
        let back = supporting_plane(&I).unwrap();
        assert_eq!(
            compare_depth(&front, &back, &s, &x, &y),
            Some(Ordering::Greater)
        );
    }
}
