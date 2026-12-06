//! The read object of a texture read (D44 R2, `d44-r14-revision.md` §2):
//! where each device pixel of a composite reads its texture, built ONCE on
//! the CPU in `f64` and evaluated by one fixed sequence of `f32` operations
//! per backend (`ReadMap::eval` here and in `resample.rs`, `read_point` in
//! `composite.wgsl`), for snapshot reads, group surfaces, tiles and glass
//! alike.
//!
//! - `H`: the map from a device pixel's position (its centre `m + ½`,
//!   measured from the integer anchor `L`) to the texel coordinate in the
//!   layer's grid (texel `k` covers `[k, k + 1)`), measured from the integer
//!   anchor `U`. Composed in `f64` from the `f32` matrices the scene drew
//!   with (exact in `f64`), rebased by `L` and `U`, normalised so its `w` is
//!   one at the anchor pixel, and rounded to `f32` once: nine coefficients.
//! - Evaluation: `m = pixel − L` (integers), `x = f32(m) + ½`,
//!   `n = (h0·x + h1·y) + h2` per row, each product and sum rounded on its
//!   own (the shader guards them against contraction and reassociation),
//!   `u = n_u / n_w` exactly rounded (the shader's `divide`; `n_w` is exactly
//!   one for an affine map, whose division is then skipped bit for bit),
//!   then the texel coordinate `f32(U) + u`.
//! - Every input is the same bits for a pixel whatever partition (tile,
//!   part, one texture) draws it, so the coordinate is too: partitioning
//!   changes no read.
//! - A whole-texel copy (D52.3) is decided EXACTLY: the `f64` map is an
//!   integer translation at unit scale (no tolerance). `H′` is then the
//!   identity exactly, so every pixel lands on a texel centre exactly.

use iced_animate::transform::{Affine, Homography, Matrix3d};
use iced_core::Rectangle;

/// The largest anchor magnitude carried: an `f32` holds every integer to
/// `2^24`, and `pixel − L` stays exact in `f32` below `2^22` (D53's limit).
const ANCHOR_LIMIT: f64 = 8_388_608.0; // 2^23

/// Translation-invariant operands of a [`ReadMap`] relative to an integer
/// device origin: `(h_bits, rel_anchor, source_anchor, limit_bits, is_copy)`.
#[cfg(feature = "wgpu")]
pub(crate) type TranslationInvariantKey = ([u32; 9], [i64; 2], (i64, i64), u32, bool);

/// A homography in `f64`, row-major: `x' = (h0·x + h1·y + h2) / w`,
/// `y' = (h3·x + h4·y + h5) / w`, `w = h6·x + h7·y + h8`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Map64(pub(crate) [f64; 9]);

impl Map64 {
    #[cfg(test)]
    pub(crate) const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    /// `affine` exactly (every `f32` is an `f64`).
    #[allow(clippy::many_single_char_names)] // the matrix's own names
    pub(crate) fn from_affine(affine: Affine) -> Self {
        let [a, b, c, d, e, f] = affine.to_array().map(f64::from);
        Self([a, c, e, b, d, f, 0.0, 0.0, 1.0])
    }

    /// `map` exactly.
    pub(crate) fn from_homography(map: Homography) -> Self {
        Self(map.to_array().map(f64::from))
    }

    /// The authored z=0 plane, widened before any homogeneous
    /// normalization. `Matrix3d::flatten` normalizes in f32; a non-dyadic
    /// divisor can change the map and move its authored near cut before
    /// the canonical f64 composition has even begun.
    pub(crate) fn from_plane(map: Matrix3d) -> Self {
        let m = map.to_array();
        Self([m[0], m[4], m[12], m[1], m[5], m[13], m[3], m[7], m[15]].map(f64::from))
    }

    pub(crate) fn scale(x: f64, y: f64) -> Self {
        Self([x, 0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 1.0])
    }

    pub(crate) fn translate(x: f64, y: f64) -> Self {
        Self([1.0, 0.0, x, 0.0, 1.0, y, 0.0, 0.0, 1.0])
    }

    /// `self ∘ rhs`: `rhs` first.
    pub(crate) fn then_after(self, rhs: Self) -> Self {
        let (a, b) = (self.0, rhs.0);
        let mut out = [0.0; 9];
        for row in 0..3 {
            for column in 0..3 {
                out[row * 3 + column] = a[row * 3] * b[column]
                    + a[row * 3 + 1] * b[3 + column]
                    + a[row * 3 + 2] * b[6 + column];
            }
        }
        Self(out)
    }

    /// Whether the last row is `(0, 0, 1)` exactly.
    pub(crate) fn is_affine(self) -> bool {
        self.0[6] == 0.0 && self.0[7] == 0.0 && self.0[8] == 1.0
    }

    /// The inverse, by the adjugate; `None` when singular or not finite.
    pub(crate) fn inverse(self) -> Option<Self> {
        let h = self.0;
        let c00 = h[4] * h[8] - h[5] * h[7];
        let c01 = h[5] * h[6] - h[3] * h[8];
        let c02 = h[3] * h[7] - h[4] * h[6];
        let det = h[0] * c00 + h[1] * c01 + h[2] * c02;
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let adjugate = [
            c00,
            h[2] * h[7] - h[1] * h[8],
            h[1] * h[5] - h[2] * h[4],
            c01,
            h[0] * h[8] - h[2] * h[6],
            h[2] * h[3] - h[0] * h[5],
            c02,
            h[1] * h[6] - h[0] * h[7],
            h[0] * h[4] - h[1] * h[3],
        ];
        let inverse = if self.is_affine() {
            // Keep the last row exact: `(0, 0, det) / det`.
            let mut m = adjugate.map(|v| v / det);
            m[6] = 0.0;
            m[7] = 0.0;
            m[8] = 1.0;
            m
        } else {
            adjugate.map(|v| v / det)
        };
        inverse
            .iter()
            .all(|v| v.is_finite())
            .then_some(Self(inverse))
    }

    /// The homogeneous image of `(x, y)`.
    pub(crate) fn apply(self, x: f64, y: f64) -> [f64; 3] {
        let h = self.0;
        [
            h[0] * x + h[1] * y + h[2],
            h[3] * x + h[4] * y + h[5],
            h[6] * x + h[7] * y + h[8],
        ]
    }
}

/// One texture read's position map; see the module.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ReadMap {
    /// `H′`, row-major, in `f32`.
    h: [f32; 9],
    /// `L`: the device pixel the lattice index is measured from.
    anchor: (i64, i64),
    /// `U`: the layer texel the evaluated coordinate is measured from.
    source: (i64, i64),
    /// Largest normalised inverse `w` still in front of the authored near
    /// cut. Zero for affine maps.
    limit: f32,
    /// The `f64` map is exactly an integer translation at unit scale.
    copy: bool,
}

impl ReadMap {
    pub(crate) fn hash_canonical(&self, hasher: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        for v in self.h {
            crate::node::hash_f32(v, hasher);
        }
        self.anchor.hash(hasher);
        self.source.hash(hasher);
        crate::node::hash_f32(self.limit, hasher);
        self.copy.hash(hasher);
    }

    /// The read of a texel grid spanning `layer` (local units) with
    /// `texels` texels a side, drawn through `to_device` (local units to the
    /// device pixels of the target's grid, in `f64` from the scene's own
    /// `f32` maps). `None` when the map is singular or anything is not
    /// finite.
    pub(crate) fn new(to_device: Map64, layer: Rectangle, texels: (f32, f32)) -> Option<Self> {
        Self::with_near_domain(to_device, layer, texels, layer)
    }

    /// The texel-grid parameterization and the authored near-cut domain
    /// are independent. A canonical sample grid may use a synthetic unit
    /// rectangle; storage windows cannot thereby redefine the near plane.
    pub(crate) fn with_near_domain(
        to_device: Map64,
        layer: Rectangle,
        texels: (f32, f32),
        near_domain: Rectangle,
    ) -> Option<Self> {
        // Match the authored rectangle endpoint operations in near_w: add
        // x+width/y+height in f32, then widen the declared endpoints.
        let x1 = near_domain.x + near_domain.width;
        let y1 = near_domain.y + near_domain.height;
        let largest = [
            (near_domain.x, near_domain.y),
            (x1, near_domain.y),
            (x1, y1),
            (near_domain.x, y1),
        ]
        .into_iter()
        .map(|(x, y)| to_device.apply(f64::from(x), f64::from(y))[2])
        .fold(0.0_f64, f64::max);
        Self::with_near_plane(to_device, layer, texels, 1.0e-6 * largest)
    }

    /// Uses the exact same authored near value as coverage geometry.
    /// An affine device placement leaves the original plane's w row intact.
    pub(crate) fn with_near_plane(
        to_device: Map64,
        layer: Rectangle,
        texels: (f32, f32),
        near: f64,
    ) -> Option<Self> {
        let (x0, y0) = (f64::from(layer.x), f64::from(layer.y));
        let per_unit = (
            f64::from(texels.0) / f64::from(layer.width),
            f64::from(texels.1) / f64::from(layer.height),
        );
        if !(per_unit.0.is_finite() && per_unit.1.is_finite()) || per_unit.0 == 0.0 {
            return None;
        }
        // L: the device pixel under the layer's origin corner (R2's read
        // minimum), the same for every partition of the layer, and for
        // layers of any size that start there (a huge canvas reads as a
        // small one, `tests/tiles.rs`). Behind the eye, the centre's; then 0.
        let centre = to_device.apply(
            x0 + f64::from(layer.width) / 2.0,
            y0 + f64::from(layer.height) / 2.0,
        );
        let origin = to_device.apply(x0, y0);
        let anchor = if origin[2] > 0.0 {
            (whole(origin[0] / origin[2]), whole(origin[1] / origin[2]))
        } else if centre[2] > 0.0 {
            (whole(centre[0] / centre[2]), whole(centre[1] / centre[2]))
        } else {
            (0, 0)
        };
        #[allow(clippy::cast_precision_loss)] // `whole` keeps them within 2^23
        let (lx, ly) = (anchor.0 as f64, anchor.1 as f64);

        // The exact copy (D52.3): device = per_unit·local + t with no turn,
        // and the texel grid's corner `t + per_unit·layer.xy` on a whole
        // device pixel `k`. Then texel = device − k: `H′` is the identity
        // once `U = L − k`.
        let corner = to_device.apply(x0, y0);
        let h = to_device.0;
        let copy = to_device.is_affine()
            && h[0] == per_unit.0
            && h[4] == per_unit.1
            && h[1] == 0.0
            && h[3] == 0.0
            && corner[0].fract() == 0.0
            && corner[1].fract() == 0.0
            && corner[0].abs() < ANCHOR_LIMIT
            && corner[1].abs() < ANCHOR_LIMIT;
        if copy {
            #[allow(clippy::cast_possible_truncation)] // whole, within 2^23
            let source = (anchor.0 - corner[0] as i64, anchor.1 - corner[1] as i64);
            return Some(Self {
                h: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                anchor,
                source,
                limit: 0.0,
                copy: true,
            });
        }

        // Device (from L) → local → texels of the layer's grid.
        let to_texels = Map64::scale(per_unit.0, per_unit.1)
            .then_after(Map64::translate(-x0, -y0))
            .then_after(to_device.inverse()?)
            .then_after(Map64::translate(lx, ly));
        // U: the texel under the anchor pixel's centre.
        let at = to_texels.apply(0.5, 0.5);
        let (source, w) = if at[2] > 0.0 && at[2].is_finite() {
            ((whole(at[0] / at[2]), whole(at[1] / at[2])), at[2])
        } else {
            ((0, 0), 1.0)
        };
        #[allow(clippy::cast_precision_loss)] // within 2^23
        let (ux, uy) = (source.0 as f64, source.1 as f64);
        let m = to_texels.0;
        let rebased = [
            m[0] - ux * m[6],
            m[1] - ux * m[7],
            m[2] - ux * m[8],
            m[3] - uy * m[6],
            m[4] - uy * m[7],
            m[5] - uy * m[8],
            m[6],
            m[7],
            m[8],
        ];
        // An affine map keeps `w` exactly one: no division at all.
        let normalised = if to_device.is_affine() {
            let mut r = rebased;
            r[6] = 0.0;
            r[7] = 0.0;
            r[8] = 1.0;
            r
        } else {
            rebased.map(|v| v / w)
        };
        #[allow(clippy::cast_possible_truncation)] // rounded to `f32` once, on purpose
        let h = normalised.map(|v| v as f32);
        let limit = if to_device.is_affine() {
            0.0
        } else if near > 0.0 && near.is_finite() {
            (1.0 / (near * w)).min(f64::from(f32::MAX)) as f32
        } else {
            return None;
        };
        h.iter().all(|v| v.is_finite()).then_some(Self {
            h,
            anchor,
            source,
            limit,
            copy: false,
        })
    }

    /// Whether each pixel reads one texel alone, exactly (D52.3).
    pub(crate) fn copies(&self) -> bool {
        self.copy
    }

    /// Translation-invariant operands of a [`ReadMap`] relative to an integer
    /// device origin.
    #[cfg(feature = "wgpu")]
    pub(crate) fn translation_invariant_key(
        &self,
        origin: (i32, i32),
    ) -> Option<TranslationInvariantKey> {
        let rel = [
            i64::from(origin.0).checked_sub(self.anchor.0)?,
            i64::from(origin.1).checked_sub(self.anchor.1)?,
        ];
        Some((
            self.h.map(f32::to_bits),
            rel,
            self.source,
            self.limit.to_bits(),
            self.copy,
        ))
    }

    /// The texel coordinate in the layer's grid that the device pixel
    /// `pixel` (of the target's grid) reads, `None` behind the eye: the
    /// fixed sequence the shader's `read_point` runs (see the module). Rust
    /// never contracts `a·b + c` into a fused multiply-add.
    #[allow(clippy::cast_precision_loss)] // within 2^22: exact
    #[allow(clippy::many_single_char_names)] // the shader's names
    pub(crate) fn eval(&self, pixel: (i64, i64)) -> Option<(f32, f32)> {
        self.eval_at(pixel, (0.5, 0.5))
    }

    /// The source-grid point at one offset in `pixel`'s unit square.
    #[allow(clippy::cast_precision_loss)] // within 2^22: exact
    #[allow(clippy::many_single_char_names)]
    pub(crate) fn eval_at(&self, pixel: (i64, i64), offset: (f32, f32)) -> Option<(f32, f32)> {
        let h = &self.h;
        let x = (pixel.0 - self.anchor.0) as f32 + offset.0;
        let y = (pixel.1 - self.anchor.1) as f32 + offset.1;
        let nu = (h[0] * x + h[1] * y) + h[2];
        let nv = (h[3] * x + h[4] * y) + h[5];
        let (u, v) = if h[6] == 0.0 && h[7] == 0.0 && h[8] == 1.0 {
            (nu, nv)
        } else {
            let nw = (h[6] * x + h[7] * y) + h[8];
            // NaN too, as the shader's `!(w > 0.0)`.
            if nw.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                return None;
            }
            (nu / nw, nv / nw)
        };
        Some((self.source.0 as f32 + u, self.source.1 as f32 + v))
    }

    /// The shader's four `read_*` rows (`composite.wgsl`): `H′` by rows
    /// with `L` in the first two `w`s, then `U`, the guard's zero, and
    /// `1` to read through it (`2` for a copy).
    #[cfg(feature = "wgpu")]
    #[allow(clippy::cast_precision_loss)] // within 2^23: exact
    pub(crate) fn uniform(&self) -> [[f32; 4]; 4] {
        let h = self.h;
        [
            [h[0], h[1], h[2], self.anchor.0 as f32],
            [h[3], h[4], h[5], self.anchor.1 as f32],
            [h[6], h[7], h[8], if self.copy { 2.0 } else { 1.0 }],
            [self.source.0 as f32, self.source.1 as f32, 0.0, self.limit],
        ]
    }

    /// Recover the exact read object carried by the GPU sample parameters,
    /// for CPU window ownership and the flagged-sample path.
    #[cfg(any(feature = "wgpu", test))]
    pub(crate) fn from_uniform(rows: [[f32; 4]; 4]) -> Self {
        Self {
            h: [
                rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2], rows[2][0],
                rows[2][1], rows[2][2],
            ],
            anchor: (rows[0][3] as i64, rows[1][3] as i64),
            source: (rows[3][0] as i64, rows[3][1] as i64),
            limit: rows[3][3],
            copy: rows[2][3] == 2.0,
        }
    }
}

/// `value`'s floor, held within the anchors' range.
#[allow(clippy::cast_possible_truncation)] // clamped first
fn whole(value: f64) -> i64 {
    if value.is_finite() {
        value.floor().clamp(-ANCHOR_LIMIT, ANCHOR_LIMIT) as i64
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::{Point, Size};

    #[test]
    fn original_matrix_rows_preserve_the_authored_near_cut() {
        let matrix = Matrix3d::new([
            203_192.,
            40960.,
            0.,
            4096.,
            0.,
            2.,
            0.,
            0.,
            0.,
            0.,
            1.,
            0.,
            -1_219_120.,
            -245_772.,
            0.,
            -24576.,
        ]);
        let map = Map64::from_plane(matrix);
        assert_eq!(
            map.0,
            [
                203_192.,
                0.,
                -1_219_120.,
                40960.,
                2.,
                -245_772.,
                4096.,
                0.,
                -24576.
            ]
        );
        let layer = Rectangle::with_size(Size::new(262., 260.));
        let read = ReadMap::new(map, layer, (262., 260.)).unwrap();
        // The previous intermediate f32 normalization changes the map.
        let old = ReadMap::new(
            Map64::from_homography(matrix.flatten()),
            layer,
            (262., 260.),
        )
        .unwrap();
        assert_ne!(read, old);
        assert_ne!(read.eval((80, 10)), old.eval((80, 10)));
        assert_eq!(read.eval((80, 10)), read.eval_at((80, 10), (0.5, 0.5)));
    }

    #[test]
    fn plane_row_conversion_preserves_affine_copy_contract() {
        let matrix = Matrix3d::with_translation(4., 7., 0.) * Matrix3d::with_scale(1.25, 1.25, 1.);
        let map = Map64::from_plane(matrix);
        assert_eq!(map, Map64::from_homography(matrix.flatten()));
        let layer = Rectangle::with_size(Size::new(16., 8.));
        let read = ReadMap::new(map, layer, (20., 10.)).unwrap();
        assert!(read.copies());
        assert_eq!(read.eval((7, 9)), Some((3.5, 2.5)));
    }

    fn layer() -> Rectangle {
        Rectangle::new(Point::new(32.0, 8.0), Size::new(300.0, 200.0))
    }

    /// D52.3: a copy only for an EXACT integer translation at unit scale.
    #[test]
    fn a_copy_is_decided_exactly() {
        let to_device =
            |scale: f64, dx: f64| Map64::translate(dx, 4.0).then_after(Map64::scale(scale, scale));
        let texels = |scale: f32| (300.0 * scale, 200.0 * scale);
        assert!(
            ReadMap::new(to_device(1.0, 3.0), layer(), texels(1.0))
                .unwrap()
                .copies()
        );
        // At 1.25 the layer's corner lands at 40: whole.
        assert!(
            ReadMap::new(to_device(1.25, 0.0), layer(), texels(1.25))
                .unwrap()
                .copies()
        );
        // A ten-thousandth of a pixel off: a resample.
        let near = ReadMap::new(to_device(1.0, 3.0001), layer(), texels(1.0)).unwrap();
        assert!(!near.copies());
        // A texture one texel wider than the layer at its scale: no copy.
        assert!(
            !ReadMap::new(to_device(1.0, 3.0), layer(), (301.0, 200.0))
                .unwrap()
                .copies()
        );
        // Turned by a quarter: no copy.
        let turned = Map64([0.0, -1.0, 400.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert!(!ReadMap::new(turned, layer(), texels(1.0)).unwrap().copies());
    }

    /// At 1.25 with the layer at 32 (device 40), the `f32` inverse (0.8 is
    /// not an `f32`) lands a hair off every texel centre; the read object
    /// lands on them exactly, at every pixel, and so does a near map whose
    /// rebased coefficients round to the exact ones.
    #[test]
    fn whole_translations_read_texel_centres_exactly() {
        let to_device = Map64::scale(1.25, 1.25);
        let read = ReadMap::new(to_device, layer(), (375.0, 250.0)).unwrap();
        for px in 40..415_i64 {
            let (x, y) = read.eval((px, 20)).unwrap();
            assert_eq!(x, (px - 40) as f32 + 0.5, "pixel {px}");
            assert_eq!(y, (20 - 10) as f32 + 0.5);
        }
        // The old arithmetic: `(to_local(device) − layer.x)·per_unit`, `f32`.
        let to_local = 1.0_f32 / 1.25;
        let off = (40..415)
            .filter(|&px| {
                let device = px as f32 + 0.5;
                (device * to_local - 32.0) * 1.25 != (px - 40) as f32 + 0.5
            })
            .count();
        assert!(off > 0, "the f32 inverse reads off centre somewhere");
    }

    /// Under perspective the read divides: it agrees with the `f64` map to
    /// a small fraction of a texel, and is behind the eye where `w ≤ 0`.
    #[test]
    fn perspective_reads_follow_the_f64_map() {
        // Local to device with w = 1 − 0.0005·x: in front for x < 2000.
        let to_device = Map64([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.000_5, 0.0, 1.0]);
        let read = ReadMap::new(to_device, layer(), (300.0, 200.0)).unwrap();
        assert!(!read.copies());
        let back = to_device.inverse().unwrap();
        for (px, py) in [(40_i64, 20_i64), (100, 50), (300, 190)] {
            let [x, y, w] = back.apply(px as f64 + 0.5, py as f64 + 0.5);
            let want = (x / w - 32.0, y / w - 8.0);
            let (gx, gy) = read.eval((px, py)).unwrap();
            assert!(
                (f64::from(gx) - want.0).abs() < 1e-3,
                "{px}: {gx} vs {}",
                want.0
            );
            assert!(
                (f64::from(gy) - want.1).abs() < 1e-3,
                "{py}: {gy} vs {}",
                want.1
            );
        }
        // Device x past 1/0.0005·… maps behind: the inverse's w is negative.
        assert!(read.eval((-1_000_000, 20)).is_none());
    }
}
