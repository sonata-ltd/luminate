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

/// One visible projective footprint for R2-F. `points` is the projected
/// source polygon; `sum` and `det2` are the explicitly defined LOD metrics.
/// A clipped near-eye footprint may have more than four vertices.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AreaFootprint {
    pub(crate) points: Vec<[f32; 2]>,
    pub(crate) sum: f32,
    pub(crate) det2: f32,
    pub(crate) visible_fraction: f32,
    pub(crate) domain: AreaDomain,
}

/// Projection domain of one destination lattice square. A nonsingular
/// homography which crosses inverse `w=0` covers an unbounded source area;
/// against a finite logical snapshot with transparent exterior its exact
/// area mean is therefore transparent. This is distinct from a square with
/// no point in front of the eye and from invalid/degenerate arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AreaDomain {
    Finite,
    NoFront,
    Unbounded,
}

#[derive(Clone, Copy)]
struct FootprintVertex {
    lattice: [f32; 2],
    value: [f32; 3],
}

fn clip_footprint(input: Vec<FootprintVertex>, edge: f32, greater: bool) -> Vec<FootprintVertex> {
    let inside = |v: FootprintVertex| {
        if greater {
            v.value[2] >= edge
        } else {
            v.value[2] <= edge
        }
    };
    let mut out = Vec::with_capacity(input.len() + 1);
    let Some(mut previous) = input.last().copied() else {
        return out;
    };
    let mut previous_in = inside(previous);
    for current in input {
        let current_in = inside(current);
        if current_in != previous_in {
            let t = (edge - previous.value[2]) / (current.value[2] - previous.value[2]);
            out.push(FootprintVertex {
                lattice: std::array::from_fn(|i| {
                    previous.lattice[i] + t * (current.lattice[i] - previous.lattice[i])
                }),
                value: [
                    previous.value[0] + t * (current.value[0] - previous.value[0]),
                    previous.value[1] + t * (current.value[1] - previous.value[1]),
                    edge,
                ],
            });
        }
        if current_in {
            out.push(current);
        }
        previous = current;
        previous_in = current_in;
    }
    out
}

fn projected_footprint(polygon: &[FootprintVertex], source: (i64, i64)) -> Option<AreaFootprint> {
    let lattice: Vec<_> = polygon.iter().map(|v| v.lattice).collect();
    let points: Vec<_> = polygon
        .iter()
        .map(|v| {
            [
                source.0 as f32 + v.value[0] / v.value[2],
                source.1 as f32 + v.value[1] / v.value[2],
            ]
        })
        .collect();
    let lattice_area = rebased_area(&lattice);
    let projected_area = rebased_area(&points);
    if !(lattice_area > 0.0 && projected_area.is_finite()) {
        return None;
    }
    let mut maximum = 0.0_f32;
    for index in 0..points.len() {
        let next = (index + 1) % points.len();
        let dl = [
            lattice[next][0] - lattice[index][0],
            lattice[next][1] - lattice[index][1],
        ];
        let dp = [
            points[next][0] - points[index][0],
            points[next][1] - points[index][1],
        ];
        let l2 = dl[0] * dl[0] + dl[1] * dl[1];
        if l2 > 0.0 {
            maximum = maximum.max((dp[0] * dp[0] + dp[1] * dp[1]) / l2);
        }
    }
    if !(maximum > 0.0 && maximum.is_finite()) {
        return None;
    }
    let determinant = projected_area / lattice_area;
    let det2 = determinant * determinant;
    let sum = maximum + det2 / maximum;
    (sum.is_finite() && det2.is_finite()).then_some(AreaFootprint {
        points,
        sum,
        det2,
        visible_fraction: lattice_area,
        domain: AreaDomain::Finite,
    })
}

impl ReadMap {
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
    #[cfg(test)]
    pub(crate) fn copies(&self) -> bool {
        self.copy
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

    /// The source-grid point at one offset in `pixel`'s unit square. R2-F
    /// evaluates `(0,0)`, `(1,0)`, `(1,1)`, `(0,1)` with this exact same
    /// guarded sequence; neighbouring pixels therefore share identical
    /// footprint corners.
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

    /// Four source-grid corners of one destination pixel, in clockwise
    /// order. `None` when any corner is behind the eye; the clipped
    /// projective-footprint path handles mixed-front pixels separately.
    pub(crate) fn footprint(&self, pixel: (i64, i64)) -> Option<[[f32; 2]; 4]> {
        let point = |offset| self.eval_at(pixel, offset).map(|(x, y)| [x, y]);
        Some([
            point((0.0, 0.0))?,
            point((1.0, 0.0))?,
            point((1.0, 1.0))?,
            point((0.0, 1.0))?,
        ])
    }

    /// The visible source polygon of a destination lattice square. Fully
    /// visible quads retain the original mid-edge LOD arithmetic exactly.
    /// A square crossing the authored near cut is clipped in destination
    /// lattice space before projection. Its LOD proxy is explicit: the
    /// greatest projected edge stretch supplies `sigma_max²`, while the
    /// projected/lattice area ratio supplies the determinant; the other
    /// singular value follows from their product. This is the explicit
    /// clipped-footprint quality proxy (not a bound on every interior
    /// Jacobian) and is shared literally with `snapshot_area.wgsl`.
    pub(crate) fn area_footprint(&self, pixel: (i64, i64)) -> Option<AreaFootprint> {
        if self.limit == 0.0 {
            let points = self.footprint(pixel)?;
            let (sum, det2) = footprint_metrics(points);
            return Some(AreaFootprint {
                points: points.into(),
                sum,
                det2,
                visible_fraction: 1.0,
                domain: AreaDomain::Finite,
            });
        }
        let raw = |offset: (f32, f32)| {
            let h = self.h;
            let x = (pixel.0 - self.anchor.0) as f32 + offset.0;
            let y = (pixel.1 - self.anchor.1) as f32 + offset.1;
            FootprintVertex {
                lattice: [offset.0, offset.1],
                value: [
                    (h[0] * x + h[1] * y) + h[2],
                    (h[3] * x + h[4] * y) + h[5],
                    (h[6] * x + h[7] * y) + h[8],
                ],
            }
        };
        let mut polygon = vec![
            raw((0.0, 0.0)),
            raw((1.0, 0.0)),
            raw((1.0, 1.0)),
            raw((0.0, 1.0)),
        ];
        if polygon
            .iter()
            .all(|vertex| vertex.value[2] > 0.0 && vertex.value[2] <= self.limit)
        {
            let points: Vec<_> = polygon
                .iter()
                .map(|v| {
                    [
                        self.source.0 as f32 + v.value[0] / v.value[2],
                        self.source.1 as f32 + v.value[1] / v.value[2],
                    ]
                })
                .collect();
            let corners: [[f32; 2]; 4] = points.clone().try_into().ok()?;
            let (sum, det2) = footprint_metrics(corners);
            return Some(AreaFootprint {
                points,
                sum,
                det2,
                visible_fraction: 1.0,
                domain: AreaDomain::Finite,
            });
        }
        let any_front = polygon.iter().any(|vertex| vertex.value[2] > 0.0);
        if !any_front {
            return Some(AreaFootprint {
                points: Vec::new(),
                sum: 0.0,
                det2: 0.0,
                visible_fraction: 0.0,
                domain: AreaDomain::NoFront,
            });
        }
        if polygon.iter().any(|vertex| vertex.value[2] <= 0.0) {
            // For a nonsingular projective map, approaching inverse w=0
            // sends the projected footprint to infinity. A finite logical
            // source with transparent exterior has exact mean zero over
            // that unbounded area. Reject a degenerate test-only map rather
            // than assigning that proof to it.
            let h = self.h;
            let determinant = (h[0] * (h[4] * h[8] - h[5] * h[7])
                - h[1] * (h[3] * h[8] - h[5] * h[6]))
                + h[2] * (h[3] * h[7] - h[4] * h[6]);
            if determinant == 0.0 || !determinant.is_finite() {
                return None;
            }
            return Some(AreaFootprint {
                points: Vec::new(),
                sum: 0.0,
                det2: 0.0,
                visible_fraction: 0.0,
                domain: AreaDomain::Unbounded,
            });
        }
        // The authored forward near plane is the sole finite cut. In the
        // normalised inverse map it is the upper bound `limit`; there is no
        // invented reciprocal lower epsilon.
        polygon = clip_footprint(polygon, self.limit, false);
        if polygon.len() < 3 {
            return Some(AreaFootprint {
                points: Vec::new(),
                sum: 0.0,
                det2: 0.0,
                visible_fraction: 0.0,
                domain: AreaDomain::NoFront,
            });
        }
        projected_footprint(&polygon, self.source)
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

    /// Preserve integer lattice/source anchors for canonical AREA geometry;
    /// transport uniforms intentionally narrow them only at the GPU boundary.
    pub(crate) fn area_input(
        &self,
        pixel: (i64, i64),
        logical: iced_core::Size<u32>,
    ) -> Option<crate::snapshot_stencil::Input> {
        Some(crate::snapshot_stencil::Input {
            h: self.h,
            pixel: [
                pixel.0.checked_sub(self.anchor.0)?,
                pixel.1.checked_sub(self.anchor.1)?,
            ],
            source: [self.source.0, self.source.1],
            near: self.limit,
            logical: [logical.width, logical.height],
        })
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

fn rebased_area(points: &[[f32; 2]]) -> f32 {
    let Some(origin) = points.first().copied() else {
        return 0.0;
    };
    let mut twice = 0.0;
    for index in 0..points.len() {
        let a = [points[index][0] - origin[0], points[index][1] - origin[1]];
        let b = [
            points[(index + 1) % points.len()][0] - origin[0],
            points[(index + 1) % points.len()][1] - origin[1],
        ];
        twice += a[0] * b[1] - a[1] * b[0];
    }
    twice.abs() * 0.5
}

fn footprint_metrics(corners: [[f32; 2]; 4]) -> (f32, f32) {
    let half = |a: f32, b: f32, c: f32, d: f32| ((a + b) - (c + d)) * 0.5;
    let e1 = [
        half(corners[1][0], corners[2][0], corners[0][0], corners[3][0]),
        half(corners[1][1], corners[2][1], corners[0][1], corners[3][1]),
    ];
    let e2 = [
        half(corners[3][0], corners[2][0], corners[0][0], corners[1][0]),
        half(corners[3][1], corners[2][1], corners[0][1], corners[1][1]),
    ];
    let sum = ((e1[0] * e1[0] + e1[1] * e1[1]) + e2[0] * e2[0]) + e2[1] * e2[1];
    let determinant = e1[0] * e2[1] - e1[1] * e2[0];
    (sum, determinant * determinant)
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
        assert_eq!(
            read.area_footprint((80, 10)).unwrap().visible_fraction,
            0.125
        );
        // The previous intermediate f32 normalization changes the map.
        let old = ReadMap::new(
            Map64::from_homography(matrix.flatten()),
            layer,
            (262., 260.),
        )
        .unwrap();
        assert_ne!(
            old.area_footprint((80, 10)).unwrap().visible_fraction,
            0.125
        );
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

    #[test]
    fn near_eye_square_is_clipped_before_projection() {
        let read = ReadMap {
            h: [4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 1.0, 1.0, 0.5],
            anchor: (0, 0),
            source: (0, 0),
            limit: 1.75,
            copy: false,
        };
        let footprint = read.area_footprint((0, 0)).unwrap();
        assert_eq!(footprint.domain, AreaDomain::Finite);
        assert!(
            footprint.points.len() > 4,
            "a diagonal near cut is not a four-corner footprint"
        );
        assert!(
            footprint
                .points
                .iter()
                .flatten()
                .all(|value| value.is_finite())
        );
        assert!(footprint.visible_fraction > 0.0 && footprint.visible_fraction < 1.0);
        assert!(
            matches!(
                crate::snapshot_mip::choose_metrics(footprint.sum, footprint.det2),
                crate::snapshot_mip::FootprintLevels::Minified(_)
            ),
            "the finite clipped footprint has an explicit R2-F LOD"
        );
    }

    #[test]
    fn inverse_eye_crossing_and_touch_are_explicit_unbounded_area() {
        let read = |h| ReadMap {
            h,
            anchor: (0, 0),
            source: (0, 0),
            limit: 4.0,
            copy: false,
        };
        let crossing = read([4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, -0.5]);
        assert_eq!(
            crossing.area_footprint((0, 0)).unwrap().domain,
            AreaDomain::Unbounded
        );
        let touching = read([4.0, 0.0, 1.0, 0.0, 4.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(
            touching.area_footprint((0, 0)).unwrap().domain,
            AreaDomain::Unbounded
        );
        let no_front = read([4.0, 0.0, 1.0, 0.0, 4.0, 0.0, -1.0, 0.0, -0.5]);
        assert_eq!(
            no_front.area_footprint((0, 0)).unwrap().domain,
            AreaDomain::NoFront
        );
        let degenerate = read([4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 0.0]);
        assert!(degenerate.area_footprint((0, 0)).is_none());
    }

    #[test]
    fn neighbouring_footprints_share_the_same_evaluated_corners() {
        let read = ReadMap::new(
            Map64([1.0, 0.2, 3.0, -0.1, 1.0, 4.0, 0.000_2, -0.000_1, 1.0]),
            layer(),
            (600.0, 400.0),
        )
        .unwrap();
        let left = read.footprint((90, 40)).unwrap();
        let right = read.footprint((91, 40)).unwrap();
        assert_eq!(left[1], right[0]);
        assert_eq!(left[2], right[3]);
        assert_eq!(read.eval((90, 40)), read.eval_at((90, 40), (0.5, 0.5)));
    }
}
