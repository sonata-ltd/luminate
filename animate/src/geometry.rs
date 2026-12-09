//! Device-pixel rounded rectangle geometry and exact sub-pixel area coverage.
//!
//! Shared by gradient rasterisation, future box-shadow rendering, and
//! `iced_texture_cache`'s CPU/GPU backends; the GPU shader mirrors this
//! arithmetic operation for operation.

// Mirrored by the shader operation for operation: `0.5·(a + b)` stays as
// written (`midpoint` rounds differently), and the geometry keeps its
// single-letter names.
#![allow(clippy::many_single_char_names, clippy::manual_midpoint)]

/// A rounded rectangle in device pixels: its edges `[left, top, right,
/// bottom]` and each corner's radii `(rx, ry)`, top-left, top-right,
/// bottom-right, bottom-left. Radii are expected normalised
/// ([`normalise_radii`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoundedRect {
    /// `[left, top, right, bottom]`.
    pub rect: [f32; 4],
    /// `(rx, ry)` per corner.
    pub radii: [[f32; 2]; 4],
}

/// Each corner's radii `(rx, ry)` in logical pixels: CSS `border-radius`
/// with elliptical corners. Radii that overlap are scaled down together
/// (CSS Backgrounds 3, "Overlapping Curves", [`normalise_radii`]); an
/// infinite radius is the largest that fits (four make a capsule), and a
/// NaN or negative one is 0.
///
/// Animates as its eight radii, so a `border_radius` can take an
/// [`Anim<Corners>`](crate::Anim), and a plain `f32` or iced
/// [`border::Radius`](iced_core::border::Radius) where one is expected.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Corners {
    /// Top left.
    pub top_left: iced_core::Vector,
    /// Top right.
    pub top_right: iced_core::Vector,
    /// Bottom right.
    pub bottom_right: iced_core::Vector,
    /// Bottom left.
    pub bottom_left: iced_core::Vector,
}

impl Corners {
    /// Square corners.
    pub const ZERO: Self = Self {
        top_left: iced_core::Vector::ZERO,
        top_right: iced_core::Vector::ZERO,
        bottom_right: iced_core::Vector::ZERO,
        bottom_left: iced_core::Vector::ZERO,
    };

    /// Every corner `rx` wide and `ry` tall.
    #[must_use]
    pub fn uniform(rx: f32, ry: f32) -> Self {
        let r = iced_core::Vector::new(rx, ry);
        Self {
            top_left: r,
            top_right: r,
            bottom_right: r,
            bottom_left: r,
        }
    }

    /// The radii `[rx, ry]`, top-left, top-right, bottom-right, bottom-left:
    /// what [`normalise_radii`] and [`RoundedRect::radii`] take.
    #[must_use]
    pub fn radii(self) -> [[f32; 2]; 4] {
        [
            self.top_left,
            self.top_right,
            self.bottom_right,
            self.bottom_left,
        ]
        .map(|v| [v.x, v.y])
    }
}

impl From<iced_core::border::Radius> for Corners {
    /// Circular corners.
    fn from(radius: iced_core::border::Radius) -> Self {
        let r = |v: f32| iced_core::Vector::new(v, v);
        Self {
            top_left: r(radius.top_left),
            top_right: r(radius.top_right),
            bottom_right: r(radius.bottom_right),
            bottom_left: r(radius.bottom_left),
        }
    }
}

impl From<f32> for Corners {
    /// Every corner a circle of this radius.
    fn from(radius: f32) -> Self {
        Self::uniform(radius, radius)
    }
}

impl crate::Animatable for Corners {
    const COMPONENTS: usize = 8;

    fn write(self, out: &mut [f32]) {
        for (slot, radius) in out.as_chunks_mut::<2>().0.iter_mut().zip(self.radii()) {
            *slot = radius;
        }
    }

    fn read(src: &[f32]) -> Self {
        let r = |i: usize| iced_core::Vector::new(src[2 * i], src[2 * i + 1]);
        Self {
            top_left: r(0),
            top_right: r(1),
            bottom_right: r(2),
            bottom_left: r(3),
        }
    }
}

impl From<f32> for crate::Anim<Corners> {
    /// Every corner a circle of this radius, at rest.
    fn from(radius: f32) -> Self {
        Corners::from(radius).into()
    }
}

impl From<iced_core::border::Radius> for crate::Anim<Corners> {
    /// Circular corners, at rest.
    fn from(radius: iced_core::border::Radius) -> Self {
        Corners::from(radius).into()
    }
}

#[cfg(test)]
mod corners_tests {
    use super::Corners;
    use crate::{Anim, Animatable};

    #[test]
    fn corners_round_trip_through_their_components() {
        let corners = Corners {
            top_left: iced_core::Vector::new(1.0, 2.0),
            top_right: iced_core::Vector::new(3.0, 4.0),
            bottom_right: iced_core::Vector::new(5.0, 6.0),
            bottom_left: iced_core::Vector::new(7.0, 8.0),
        };
        let mut out = [0.0; 8];
        corners.write(&mut out);
        // Exact: a copy.
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(Corners::read(&out), corners);
        assert_eq!(
            Anim::<Corners>::from(12.0).get(),
            Corners::uniform(12.0, 12.0)
        );
    }
}

/// CSS Backgrounds 3, "Overlapping Curves", in `f64`.
///
/// Mirrors [`normalise_radii`] without `f32` width/height overflow so huge
/// device-pixel boxes (whose span exceeds [`f32::MAX`]) still normalise corner
/// radii cleanly before clamping. Returns all zeros when `width` or `height`
/// is non-positive or non-finite.
#[must_use]
pub fn normalise_radii_f64(width: f64, height: f64, radii: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
    if !(width.is_finite() && width > 0.0 && height.is_finite() && height > 0.0) {
        return [[0.0; 2]; 4];
    }
    if radii.iter().flatten().any(|&v| v == f64::INFINITY) {
        return infinite_radii_f64(width, height, radii);
    }
    let radii = radii.map(|r| r.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 }));
    let [tl, tr, br, bl] = radii;
    let ratio = |length: f64, a: f64, b: f64| {
        let sum = a + b;
        if sum.is_infinite() {
            (0.5 * length) / (0.5 * a + 0.5 * b)
        } else if sum > 0.0 {
            length / sum
        } else {
            f64::INFINITY
        }
    };
    let f = ratio(width, tl[0], tr[0])
        .min(ratio(width, bl[0], br[0]))
        .min(ratio(height, tl[1], bl[1]))
        .min(ratio(height, tr[1], br[1]));
    if f < 1.0 {
        radii.map(|r| r.map(|v| v * f))
    } else {
        radii
    }
}

/// [`normalise_radii_f64`] where some radius is `+∞`: a box whose every radius
/// is infinite is a capsule, `min(width, height) / 2` at each corner, and a
/// lone infinite circular corner is the largest circle that fits it.
fn infinite_radii_f64(width: f64, height: f64, radii: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
    let [tl, tr, br, bl] = radii;
    let side = |length: f64, a: f64, b: f64| {
        let n = u8::from(a == f64::INFINITY) + u8::from(b == f64::INFINITY);
        if n > 0 {
            length / f64::from(n)
        } else {
            f64::INFINITY
        }
    };
    let lambda = side(width, tl[0], tr[0])
        .min(side(width, bl[0], br[0]))
        .min(side(height, tl[1], bl[1]))
        .min(side(height, tr[1], br[1]));
    radii.map(|r| r.map(|v| if v == f64::INFINITY { lambda } else { 0.0 }))
}

/// CSS Backgrounds 3, "Overlapping Curves": if adjacent radii overlap,
/// every radius is scaled by the same `f = min(L / S)`. In `f64`, where
/// the sum `S` of two `f32` radii cannot overflow (in `f32`, `f32::MAX + f32::MAX` would make `f`
/// zero, and every corner square).
///
/// An infinite radius is the limit of a huge one, as CSS draws it: the
/// largest that fits. As every infinite radius grows alike, `f` shrinks
/// as `1 / R`, so each finite radius goes to 0 and each infinite one to
/// `min(L / n)`, over the sides with `n > 0` infinite radii, of the side's
/// length over that count: all four infinite is a capsule. A negative or
/// NaN radius is 0.
#[must_use]
pub fn normalise_radii(width: f32, height: f32, radii: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    normalise_radii_f64(
        f64::from(width),
        f64::from(height),
        radii.map(|r| r.map(f64::from)),
    )
    .map(|r| r.map(|v| v as f32))
}

/// A corner whose smaller radius is under this share of the square
/// measured is left square: what it would cut away lies in a strip that
/// narrow along an edge, so under this share of the square, while its
/// terms (`1 / r`) grow without bound.
pub const SQUARE_CORNER: f32 = 1.0 / 1_048_576.0;

/// `1/√2`: a corner's arc is split at its 45° point in its own radii, the
/// point `(rx, ry) / √2` from its centre.
const DIAGONAL: f32 = 0.707_106_77;

/// Three-point Gauss–Legendre on `[−1, 1]`: `(node, weight)`.
const GAUSS: [(f32, f32); 3] = [
    (-0.774_596_7, 0.555_555_6),
    (0.0, 0.888_888_9),
    (0.774_596_7, 0.555_555_6),
];

/// The share of the square of side `size` (device pixels) centred at `p`
/// that `shape` covers: its area within the square, exactly along the
/// straight (axis-aligned) edges, and in a corner to the quadrature error
/// of three Gauss–Legendre points (at most 3·10⁻⁵ of the square, where
/// one interval spans a band's whole 45°).
///
/// The square's area within the rectangle, less what each corner cuts
/// away from it: the corners' cut-aways (each the part of its box outside
/// its ellipse) never overlap once the radii are normalised
/// ([`normalise_radii`]). Every quantity is formed without overflow or
/// underflow for every finite radius and shape, and every length the area is made of is a difference of the
/// square's own device coordinates where the square bounds it, so a pixel
/// by a long side of a huge corner keeps its precision. A corner whose
/// smaller radius is under [`SQUARE_CORNER`] of `size` is left square.
#[must_use]
pub fn coverage(shape: &RoundedRect, p: [f32; 2], size: f32) -> f32 {
    let h = 0.5 * size;
    coverage_box(shape, p, [h, h])
}

/// [`coverage`] of the rectangle `p ± half` (device pixels; `half` its
/// half width and height): the share of it that `shape` covers. For a
/// square of side `size` (`half` both `size / 2`), exactly [`coverage`].
#[must_use]
pub fn coverage_box(shape: &RoundedRect, p: [f32; 2], half: [f32; 2]) -> f32 {
    let [l, t, r, b] = shape.rect;
    let [hx, hy] = half;
    let (width, height) = (2.0 * hx, 2.0 * hy);
    let cx = (((p[0] + hx).min(r) - (p[0] - hx).max(l)) / width).clamp(0.0, 1.0);
    let cy = (((p[1] + hy).min(b) - (p[1] - hy).max(t)) / height).clamp(0.0, 1.0);
    let mut cover = cx * cy;
    if cover <= 0.0 {
        return 0.0;
    }
    for (i, radius) in shape.radii.into_iter().enumerate() {
        let m = radius[0].min(radius[1]);
        // A non-finite radius only comes of a shape past `f32` in device
        // pixels: its corner is past the viewport. (NaN is caught too.)
        let finite = radius[0].is_finite() && radius[1].is_finite();
        if !finite || m <= SQUARE_CORNER * width.min(height) {
            continue;
        }
        let left = i == 0 || i == 3;
        let top = i < 2;
        // Mirrored (exactly: negation) so that the corner is a top-left
        // one: its edges at `edge`, its centre down and right of them.
        let x = if left {
            [p[0] - hx, p[0] + hx]
        } else {
            [-(p[0] + hx), -(p[0] - hx)]
        };
        let y = if top {
            [p[1] - hy, p[1] + hy]
        } else {
            [-(p[1] + hy), -(p[1] - hy)]
        };
        let edge = [if left { l } else { -r }, if top { t } else { -b }];
        let centre = [edge[0] + radius[0], edge[1] + radius[1]];
        if x[1] <= edge[0] || x[0] >= centre[0] || y[1] <= edge[1] || y[0] >= centre[1] {
            continue;
        }
        cover -= cut_away(x, y, edge, centre, radius) / (width * height);
    }
    cover.clamp(0.0, 1.0)
}

/// The area of the square `x × y` that a top-left corner (mirrored there
/// by [`coverage`]) cuts away: the part of its box, from `edge` to
/// `centre`, outside its ellipse of `radius`.
///
/// In three pieces that tile it, split at the arc's 45° point `k`: the
/// rectangle from the corner point to `k`, wholly outside; and the two
/// bands beyond it, each between an edge and the arc where the arc is
/// within 45° of that edge ([`band`]).
fn cut_away(x: [f32; 2], y: [f32; 2], edge: [f32; 2], centre: [f32; 2], radius: [f32; 2]) -> f32 {
    let k = [
        centre[0] - radius[0] * DIAGONAL,
        centre[1] - radius[1] * DIAGONAL,
    ];
    let span = |z: [f32; 2], from: f32, to: f32| (z[1].min(to) - z[0].max(from)).max(0.0);
    span(x, edge[0], k[0]) * span(y, edge[1], k[1])
        + band(x, centre[0], radius[0], y, edge[1], radius[1])
        + band(y, centre[1], radius[1], x, edge[0], radius[0])
}

/// The area of the square `along × across` in one band of a top-left
/// corner's cut-away: along the band's axis from the 45° point to the
/// corner's `centre` (radius `ra` on that axis), across it from the
/// shape's `edge` to the arc (radius `rb`).
///
/// There the arc is a function of the position along the band, its depth
/// in from the edge `rb·(1 − √(1 − u²))`, `u` the offset out from the
/// centre over `ra`, at most `1/√2`: formed as `rb·u² / (1 + √(1 − u²))`,
/// with no cancellation, and smooth on the scale of `ra`, its singularity
/// (the edge's tangent at `u = 1`) left to the other band. The two points
/// where the arc crosses the square's sides across are solved exactly
/// (the inverse, `ra·√(β·(2 − β))`, `β` the depth over `rb`); between
/// them the square is cut by the arc alone, and that part is integrated
/// by three Gauss–Legendre points; beyond them it is wholly in or out.
fn band(along: [f32; 2], centre: f32, ra: f32, across: [f32; 2], edge: f32, rb: f32) -> f32 {
    let start = along[0].max(centre - ra * DIAGONAL);
    let end = along[1].min(centre);
    let (w0, w1) = (across[0].max(edge), across[1]);
    if end <= start || w1 <= w0 {
        return 0.0;
    }
    let depth = |z: f32| {
        let u = (centre - z) / ra;
        rb * u * u / (1.0 + (1.0 - u * u).sqrt())
    };
    let reach = |w: f32| {
        let beta = (w - edge) / rb;
        ra * (beta * (2.0 - beta)).sqrt()
    };
    // The arc is deepest at `start`.
    let deepest = edge + depth(start);
    if deepest <= w0 {
        return 0.0;
    }
    // Before `outer` the arc is past `w1` (the square cut away across its
    // whole height); past `inner` it is short of `w0` (nothing).
    let outer = if deepest > w1 {
        (centre - reach(w1)).clamp(start, end)
    } else {
        start
    };
    let inner = (centre - reach(w0)).min(end);
    let mut area = (w1 - w0) * (outer - start);
    if inner > outer {
        let mid = 0.5 * (outer + inner);
        let half = 0.5 * (inner - outer);
        let mut sum = 0.0;
        for (node, weight) in GAUSS {
            let arc = (edge + depth(mid + half * node)).clamp(w0, w1);
            sum += weight * (arc - w0);
        }
        area += half * sum;
    }
    area
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radii_are_normalised_as_css_backgrounds_does() {
        // Two 60 px radii on a 100 px side: scaled by 100 / 120.
        let r = normalise_radii(
            100.0,
            200.0,
            [[60.0, 10.0], [60.0, 10.0], [0.0; 2], [0.0; 2]],
        );
        assert!((r[0][0] - 50.0).abs() < 1e-4 && (r[0][1] - 100.0 / 12.0).abs() < 1e-4);
        let same = normalise_radii(100.0, 100.0, [[10.0, 20.0]; 4]);
        assert_eq!(same, [[10.0, 20.0]; 4]);
    }

    #[test]
    fn straight_edges_cover_exactly_and_corners_round() {
        let shape = RoundedRect {
            rect: [10.25, 0.0, 20.0, 10.0],
            radii: [[0.0; 2]; 4],
        };
        assert!((coverage(&shape, [10.5, 5.5], 1.0) - 0.75).abs() < 1e-6);
        assert_eq!(coverage(&shape, [15.5, 5.5], 1.0), 1.0);
        assert_eq!(coverage(&shape, [9.0, 5.5], 1.0), 0.0);
        let round = RoundedRect {
            rect: [0.0, 0.0, 100.0, 100.0],
            radii: [[20.0, 10.0]; 4],
        };
        assert_eq!(coverage(&round, [0.5, 0.5], 1.0), 0.0);
        assert_eq!(coverage(&round, [20.5, 10.5], 1.0), 1.0);
        // A corner's area, not a tangent half-plane's — a unit
        // quarter circle filling its pixel covers π/4 of it, and of the
        // 2 px square around it all but `1 − π/4` (to the quadrature's
        // 3·10⁻⁵, its worst: each band one interval across its whole
        // 45°).
        let unit = RoundedRect {
            rect: [0.0, 0.0, 100.0, 100.0],
            radii: [[1.0; 2]; 4],
        };
        let quarter = std::f32::consts::FRAC_PI_4;
        assert!((coverage(&unit, [0.5, 0.5], 1.0) - quarter).abs() < 1e-4);
        assert!((coverage(&unit, [1.0, 1.0], 2.0) - (3.0 + quarter) / 4.0).abs() < 1e-4);
        assert!((coverage(&unit, [99.5, 99.5], 1.0) - quarter).abs() < 1e-4);
    }

    /// Radii past `f32` when summed still
    /// scale by the "Overlapping Curves" factor rather than overflowing
    /// it to zero.
    #[test]
    fn radii_summing_past_f32_still_normalise() {
        let r = normalise_radii(100.0, 100.0, [[f32::MAX; 2]; 4]);
        assert_eq!(r, [[50.0; 2]; 4]);
        let r = normalise_radii(
            100.0,
            40.0,
            [[f32::MAX, 0.0], [0.0, f32::MAX], [0.0; 2], [0.0; 2]],
        );
        // One factor for every radius: the 40 px side's.
        assert_eq!(r[0][0], 40.0, "{r:?}");
        assert_eq!(r[1][1], 40.0, "{r:?}");
        let r = normalise_radii(f32::MAX, f32::MAX, [[f32::MAX; 2]; 4]);
        assert_eq!(r, [[f32::MAX / 2.0; 2]; 4]);
    }

    /// An infinite radius is the limit of a huge one, as CSS
    /// draws it (the largest that fits), not a square corner.
    #[test]
    fn infinite_radii_are_the_largest_that_fit() {
        let inf = f32::INFINITY;
        assert_eq!(normalise_radii(100.0, 40.0, [[inf; 2]; 4]), [[20.0; 2]; 4]);
        // One infinite circular corner: the largest circle its sides
        // allow; every finite radius goes to 0, as beside a huge one.
        let r = normalise_radii(100.0, 40.0, [[inf; 2], [10.0; 2], [5.0; 2], [7.0; 2]]);
        assert_eq!(r, [[40.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]]);
        // The same as a huge finite radius, to `f32`.
        let huge = normalise_radii(100.0, 40.0, [[1e30; 2], [10.0; 2], [5.0; 2], [7.0; 2]]);
        assert_eq!(huge[0], [40.0; 2]);
        assert!(huge[1..].iter().flatten().all(|&v| v < 1e-20), "{huge:?}");
        // An infinite radius on one axis only: the other is 0 beside it.
        let r = normalise_radii(100.0, 40.0, [[inf, 5.0], [0.0; 2], [0.0; 2], [0.0; 2]]);
        assert_eq!(r[0], [100.0, 0.0]);
        // Two on the top side share its 100 px, one has the left side's
        // 40: the smaller holds. NaN and −∞ are 0.
        let r = normalise_radii(
            100.0,
            40.0,
            [[inf; 2], [inf, 1.0], [f32::NAN; 2], [-inf; 2]],
        );
        assert_eq!(r, [[40.0; 2], [40.0, 0.0], [0.0; 2], [0.0; 2]]);
        let r = normalise_radii(100.0, 40.0, [[inf, 0.0], [inf, 0.0], [0.0; 2], [0.0; 2]]);
        assert_eq!(r, [[50.0, 0.0], [50.0, 0.0], [0.0; 2], [0.0; 2]]);
        // And the shape draws as that capsule.
        let capsule = RoundedRect {
            rect: [0.0, 0.0, 100.0, 40.0],
            radii: normalise_radii(100.0, 40.0, [[inf; 2]; 4]),
        };
        assert_eq!(coverage(&capsule, [0.5, 0.5], 1.0), 0.0);
        assert_eq!(coverage(&capsule, [20.5, 0.5], 1.0), 1.0);
    }

    /// A corner's squared terms underflowing
    /// (a circle of radius 1e23) does not drop the corner.
    #[test]
    fn huge_corners_keep_excluded_pixels_out() {
        let circle = RoundedRect {
            rect: [0.0, 0.0, 2e23, 2e23],
            radii: [[1e23; 2]; 4],
        };
        assert_eq!(coverage(&circle, [0.5, 0.5], 1.0), 0.0);
        assert_eq!(coverage(&circle, [0.5, 0.5], 0.25), 0.0);
        let max = RoundedRect {
            rect: [0.0, 0.0, f32::MAX, f32::MAX],
            radii: [[f32::MAX / 2.0; 2]; 4],
        };
        assert_eq!(coverage(&max, [0.5, 0.5], 1.0), 0.0);
        // Near the end of a long side of a huge arc, where `|q|` rounds to
        // 1 and `q.x` cannot tell the pixels apart: the corner's centre one
        // ulp (2³¹) below the top edge puts the arc ~77 px in from the left.
        let r = 3e16_f32;
        let t = f32::from_bits((-r).to_bits() - 1); // one ulp toward zero
        let shape = RoundedRect {
            rect: [0.0, t, 2.0 * r, r],
            radii: [[r; 2], [0.0; 2], [0.0; 2], [0.0; 2]],
        };
        let centre_y = f64::from(t) + f64::from(r);
        let x_arc = |y: f64| {
            let s = (centre_y - y) / f64::from(r);
            f64::from(r) * s * s / (1.0 + (1.0 - s * s).sqrt())
        };
        let arc = x_arc(0.5);
        assert!(arc > 50.0 && arc < 100.0, "{arc}");
        for x in [arc - 3.0, arc - 0.25, arc, arc + 0.25, arc + 3.0] {
            let p = [x.floor() as f32 + 0.5, 0.5];
            let want = (f64::from(p[0]) + 0.5 - arc).clamp(0.0, 1.0) as f32;
            let got = coverage(&shape, p, 1.0);
            assert!((got - want).abs() < 0.01, "at {p:?}: {got}, want {want}");
        }
    }
}
