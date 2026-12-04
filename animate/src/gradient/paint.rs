//! From a filtered colour to a stored pixel: the painted shape's coverage,
//! opacity, dithering and quantisation. Shared by both backends; the GPU
//! shader mirrors it.

// Mirrored by the shader operation for operation: `0.5·(a + b)` stays as
// written (`midpoint` rounds differently), and the geometry keeps its
// single-letter names.
#![allow(clippy::many_single_char_names, clippy::manual_midpoint)]

/// A rounded rectangle in device pixels: its edges `[left, top, right,
/// bottom]` and each corner's radii `(rx, ry)`, top-left, top-right,
/// bottom-right, bottom-left. Radii are expected normalised
/// ([`normalise_radii`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceShape {
    /// `[left, top, right, bottom]`.
    pub rect: [f32; 4],
    /// `(rx, ry)` per corner.
    pub radii: [[f32; 2]; 4],
}

/// CSS Backgrounds 3, "Overlapping Curves": if adjacent radii overlap,
/// every radius is scaled by the same `f = min(L / S)`. In `f64`, where
/// the sum `S` of two `f32` radii cannot overflow (review round 6,
/// finding 5: `f32::MAX + f32::MAX` made `f` zero, and every corner
/// square).
///
/// An infinite radius is the limit of a huge one, as CSS draws it: the
/// largest that fits. As every infinite radius grows alike, `f` shrinks
/// as `1 / R`, so each finite radius goes to 0 and each infinite one to
/// `min(L / n)`, over the sides with `n > 0` infinite radii, of the side's
/// length over that count: all four infinite is a capsule. A negative or
/// NaN radius is 0.
#[must_use]
pub fn normalise_radii(width: f32, height: f32, radii: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    if radii.iter().flatten().any(|&v| v == f32::INFINITY) {
        return infinite_radii(width, height, radii);
    }
    let radii = radii.map(|r| r.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 }));
    let [tl, tr, br, bl] = radii;
    let ratio = |length: f32, a: f32, b: f32| {
        let sum = f64::from(a) + f64::from(b);
        if sum > 0.0 {
            f64::from(length) / sum
        } else {
            f64::INFINITY
        }
    };
    let f = ratio(width, tl[0], tr[0])
        .min(ratio(width, bl[0], br[0]))
        .min(ratio(height, tl[1], bl[1]))
        .min(ratio(height, tr[1], br[1]));
    if f < 1.0 {
        radii.map(|r| r.map(|v| (f64::from(v) * f) as f32))
    } else {
        radii
    }
}

/// [`normalise_radii`] where some radius is `+∞` (see there): a box whose
/// every radius is infinite is a capsule, `min(width, height) / 2` at each
/// corner, and a lone infinite circular corner the largest circle that
/// fits it.
fn infinite_radii(width: f32, height: f32, radii: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let [tl, tr, br, bl] = radii;
    let side = |length: f32, a: f32, b: f32| {
        let n = u8::from(a == f32::INFINITY) + u8::from(b == f32::INFINITY);
        if n > 0 {
            f64::from(length) / f64::from(n)
        } else {
            f64::INFINITY
        }
    };
    let lambda = side(width, tl[0], tr[0])
        .min(side(width, bl[0], br[0]))
        .min(side(height, tl[1], bl[1]))
        .min(side(height, tr[1], br[1])) as f32;
    radii.map(|r| r.map(|v| if v == f32::INFINITY { lambda } else { 0.0 }))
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
/// underflow for every finite radius and shape (review round 6, findings
/// 5 and 6), and every length the area is made of is a difference of the
/// square's own device coordinates where the square bounds it, so a pixel
/// by a long side of a huge corner keeps its precision. A corner whose
/// smaller radius is under [`SQUARE_CORNER`] of `size` is left square.
#[must_use]
pub fn coverage(shape: &DeviceShape, p: [f32; 2], size: f32) -> f32 {
    let h = 0.5 * size;
    coverage_box(shape, p, [h, h])
}

/// [`coverage`] of the rectangle `p ± half` (device pixels; `half` its
/// half width and height): the share of it that `shape` covers. For a
/// square of side `size` (`half` both `size / 2`), exactly [`coverage`].
#[must_use]
pub fn coverage_box(shape: &DeviceShape, p: [f32; 2], half: [f32; 2]) -> f32 {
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

/// A 64×64 blue-noise table (void-and-cluster, σ = 1.5; each value 0–255
/// sixteen times), the dither's source. The shader holds the same bytes.
#[doc(hidden)]
pub const BLUE_NOISE: [u8; 4096] = [
    162, 207, 107, 72, 123, 46, 169, 116, 49, 208, 108, 39, 250, 61, 181, 98, 16, 178, 82, 32, 211,
    184, 127, 204, 13, 143, 73, 106, 229, 159, 207, 186, 219, 39, 87, 134, 210, 187, 241, 48, 203,
    11, 250, 165, 201, 242, 40, 60, 200, 117, 89, 143, 167, 106, 180, 140, 220, 117, 65, 163, 106,
    85, 242, 10, 93, 60, 237, 149, 29, 233, 76, 194, 240, 149, 4, 186, 142, 20, 238, 157, 203, 48,
    106, 253, 63, 94, 37, 107, 235, 91, 214, 169, 41, 90, 28, 73, 102, 166, 248, 20, 158, 4, 123,
    154, 80, 139, 95, 33, 134, 105, 180, 148, 20, 171, 226, 23, 205, 254, 19, 52, 89, 184, 38, 232,
    206, 26, 174, 225, 33, 129, 15, 178, 202, 102, 12, 130, 32, 95, 229, 74, 213, 92, 37, 120, 74,
    224, 187, 155, 11, 141, 223, 174, 53, 191, 23, 135, 199, 120, 247, 141, 3, 201, 67, 114, 230,
    54, 96, 215, 21, 192, 53, 233, 74, 16, 220, 88, 251, 67, 132, 48, 97, 67, 126, 201, 242, 5,
    128, 77, 143, 51, 110, 145, 217, 165, 250, 84, 51, 139, 247, 179, 61, 165, 133, 46, 116, 198,
    147, 216, 3, 138, 27, 119, 234, 193, 73, 2, 150, 118, 253, 66, 7, 219, 47, 177, 229, 129, 34,
    179, 80, 197, 251, 37, 167, 226, 125, 183, 161, 205, 51, 139, 111, 33, 185, 238, 155, 189, 35,
    149, 107, 166, 220, 191, 14, 252, 199, 68, 188, 101, 36, 118, 221, 160, 24, 89, 224, 201, 15,
    235, 176, 10, 62, 166, 104, 245, 55, 80, 168, 47, 112, 244, 83, 33, 173, 102, 187, 77, 156,
    108, 58, 92, 153, 221, 23, 145, 129, 63, 111, 76, 2, 100, 29, 120, 240, 5, 195, 217, 80, 107,
    0, 229, 86, 218, 70, 31, 59, 98, 159, 83, 124, 4, 232, 75, 147, 191, 3, 71, 209, 123, 47, 111,
    82, 153, 103, 254, 85, 230, 41, 174, 203, 101, 216, 23, 136, 199, 161, 225, 55, 145, 239, 128,
    26, 208, 19, 254, 193, 50, 102, 174, 7, 189, 238, 150, 202, 253, 68, 151, 84, 169, 57, 152, 18,
    175, 138, 52, 170, 14, 196, 141, 246, 121, 42, 227, 177, 48, 129, 21, 210, 56, 234, 107, 186,
    151, 25, 243, 192, 32, 56, 136, 26, 191, 129, 71, 142, 6, 250, 157, 89, 59, 21, 126, 211, 11,
    41, 94, 230, 185, 75, 137, 8, 120, 237, 70, 214, 93, 46, 25, 132, 49, 218, 188, 39, 231, 98,
    126, 247, 69, 208, 117, 250, 132, 102, 228, 7, 168, 211, 21, 103, 154, 182, 247, 96, 164, 134,
    40, 253, 62, 174, 131, 69, 226, 180, 213, 158, 94, 12, 221, 36, 188, 123, 42, 212, 237, 186,
    100, 78, 176, 202, 162, 54, 114, 169, 224, 60, 161, 206, 41, 124, 163, 222, 184, 87, 171, 108,
    10, 133, 199, 26, 220, 44, 189, 24, 94, 34, 62, 178, 82, 49, 192, 70, 139, 242, 62, 88, 42,
    120, 17, 180, 86, 10, 97, 219, 14, 162, 108, 0, 119, 43, 205, 114, 243, 154, 84, 62, 180, 110,
    11, 139, 45, 245, 119, 67, 250, 2, 146, 29, 100, 189, 83, 26, 146, 249, 21, 62, 116, 242, 19,
    146, 236, 92, 66, 162, 112, 86, 145, 237, 166, 219, 146, 18, 208, 152, 114, 90, 35, 199, 9,
    161, 226, 193, 76, 239, 210, 146, 189, 115, 50, 203, 89, 248, 63, 231, 77, 171, 54, 104, 209,
    234, 27, 148, 76, 167, 227, 16, 152, 28, 132, 81, 212, 238, 45, 134, 245, 110, 196, 77, 104,
    156, 205, 37, 76, 212, 50, 182, 252, 2, 209, 181, 16, 127, 55, 80, 190, 242, 126, 27, 252, 223,
    173, 121, 216, 67, 139, 30, 154, 57, 125, 29, 231, 73, 244, 150, 34, 137, 177, 149, 28, 198,
    21, 138, 8, 163, 95, 255, 194, 55, 113, 198, 93, 218, 187, 109, 179, 70, 200, 5, 168, 56, 17,
    176, 225, 0, 138, 179, 103, 161, 118, 28, 128, 154, 76, 53, 224, 101, 204, 6, 111, 46, 96, 163,
    60, 1, 147, 46, 100, 14, 254, 111, 200, 1, 103, 168, 43, 135, 19, 187, 78, 212, 16, 98, 128,
    252, 160, 223, 71, 199, 52, 121, 0, 216, 81, 37, 170, 58, 231, 41, 17, 159, 119, 93, 205, 142,
    234, 126, 47, 91, 255, 53, 232, 7, 198, 84, 222, 39, 241, 118, 164, 38, 255, 135, 170, 231, 73,
    215, 195, 110, 78, 240, 185, 207, 50, 80, 219, 178, 248, 84, 213, 179, 95, 227, 125, 53, 241,
    193, 60, 87, 117, 43, 100, 134, 228, 36, 172, 132, 156, 241, 126, 6, 148, 92, 136, 244, 49,
    221, 78, 33, 69, 213, 166, 199, 26, 131, 70, 215, 143, 55, 175, 99, 141, 9, 199, 84, 150, 64,
    32, 187, 11, 136, 34, 177, 220, 23, 135, 108, 170, 147, 38, 132, 66, 150, 12, 117, 59, 160, 5,
    105, 158, 34, 221, 3, 189, 236, 169, 12, 186, 87, 244, 68, 18, 104, 210, 76, 253, 191, 61, 173,
    23, 148, 181, 251, 100, 13, 117, 73, 158, 107, 187, 39, 94, 243, 13, 214, 188, 63, 231, 25,
    183, 102, 224, 117, 153, 237, 91, 129, 55, 158, 89, 224, 9, 236, 99, 19, 222, 48, 238, 202, 35,
    254, 189, 209, 71, 134, 178, 152, 74, 29, 210, 57, 154, 110, 202, 46, 223, 188, 31, 175, 111,
    15, 206, 99, 229, 111, 9, 127, 155, 190, 38, 238, 207, 20, 246, 168, 116, 155, 71, 123, 35, 90,
    157, 127, 244, 2, 202, 86, 40, 64, 208, 17, 248, 197, 37, 180, 125, 71, 190, 160, 119, 186, 96,
    141, 72, 129, 89, 23, 233, 112, 47, 246, 104, 143, 122, 250, 75, 17, 141, 165, 95, 137, 60,
    156, 47, 225, 128, 74, 43, 193, 65, 218, 52, 230, 136, 98, 57, 144, 82, 11, 230, 32, 203, 165,
    248, 113, 218, 45, 77, 143, 54, 163, 250, 186, 109, 167, 79, 122, 63, 246, 29, 208, 49, 251,
    87, 31, 165, 8, 216, 175, 50, 147, 182, 9, 88, 211, 17, 196, 44, 94, 189, 226, 32, 239, 73, 4,
    247, 200, 82, 146, 30, 166, 249, 138, 91, 165, 25, 85, 169, 4, 185, 222, 122, 52, 188, 88, 140,
    17, 54, 175, 11, 198, 109, 179, 214, 22, 122, 7, 143, 45, 227, 3, 150, 83, 164, 107, 139, 6,
    215, 66, 197, 113, 245, 27, 106, 240, 67, 204, 124, 169, 60, 224, 158, 2, 167, 129, 54, 120,
    176, 217, 101, 122, 11, 238, 185, 114, 2, 204, 36, 244, 119, 209, 68, 252, 110, 30, 172, 207,
    132, 63, 217, 104, 232, 84, 148, 65, 240, 32, 131, 99, 220, 75, 235, 93, 184, 212, 103, 198,
    15, 229, 79, 176, 122, 150, 228, 45, 81, 155, 209, 128, 41, 155, 232, 33, 138, 83, 112, 238,
    67, 216, 102, 204, 25, 144, 40, 171, 212, 97, 62, 218, 80, 156, 108, 180, 10, 143, 193, 38,
    156, 72, 241, 93, 1, 252, 169, 42, 192, 127, 212, 24, 164, 80, 233, 61, 173, 197, 30, 157, 59,
    130, 37, 55, 127, 187, 39, 237, 56, 21, 97, 134, 188, 62, 6, 91, 190, 19, 74, 105, 254, 185,
    24, 200, 40, 146, 10, 78, 243, 58, 192, 72, 22, 132, 45, 148, 25, 233, 50, 73, 228, 98, 53,
    130, 217, 18, 140, 44, 158, 113, 22, 143, 71, 5, 250, 97, 138, 194, 13, 154, 43, 135, 110, 252,
    18, 174, 240, 215, 161, 69, 148, 105, 207, 159, 241, 14, 215, 166, 230, 144, 248, 115, 172,
    203, 12, 51, 152, 123, 88, 250, 187, 161, 132, 94, 226, 151, 255, 168, 196, 242, 99, 189, 132,
    214, 160, 27, 242, 171, 79, 190, 100, 222, 195, 79, 235, 211, 178, 110, 53, 184, 35, 116, 210,
    92, 243, 9, 68, 207, 144, 77, 112, 92, 29, 255, 2, 195, 34, 83, 181, 42, 103, 120, 30, 77, 44,
    217, 56, 140, 93, 219, 73, 228, 174, 19, 110, 45, 201, 1, 119, 34, 84, 108, 5, 124, 67, 169,
    12, 40, 84, 202, 108, 5, 123, 236, 59, 169, 30, 56, 125, 92, 39, 231, 151, 206, 69, 236, 50,
    177, 121, 219, 186, 95, 35, 226, 12, 193, 122, 210, 91, 140, 120, 217, 66, 142, 253, 57, 203,
    176, 101, 155, 4, 242, 182, 115, 162, 28, 59, 140, 215, 71, 230, 167, 53, 185, 222, 60, 211,
    42, 225, 90, 251, 119, 146, 183, 66, 210, 42, 151, 13, 109, 244, 150, 201, 8, 165, 129, 17, 85,
    170, 1, 146, 74, 28, 141, 50, 160, 120, 182, 153, 231, 77, 47, 166, 60, 246, 10, 169, 90, 193,
    1, 127, 239, 25, 197, 125, 71, 41, 17, 198, 100, 235, 190, 90, 29, 130, 99, 246, 141, 13, 158,
    179, 135, 19, 157, 193, 59, 230, 23, 134, 253, 87, 186, 218, 137, 82, 21, 183, 255, 64, 220,
    102, 246, 123, 214, 105, 253, 202, 86, 235, 3, 249, 64, 44, 8, 145, 182, 233, 18, 188, 106,
    227, 27, 158, 221, 81, 148, 62, 229, 89, 163, 225, 136, 251, 44, 124, 10, 157, 242, 179, 16,
    69, 196, 112, 91, 249, 73, 204, 47, 110, 0, 172, 94, 50, 163, 117, 31, 68, 177, 227, 51, 113,
    87, 144, 43, 179, 25, 54, 162, 38, 183, 15, 115, 171, 75, 196, 101, 133, 246, 107, 24, 127, 96,
    153, 40, 136, 62, 114, 46, 173, 15, 109, 180, 31, 207, 98, 61, 155, 78, 173, 222, 63, 111, 43,
    210, 133, 33, 236, 49, 23, 117, 149, 240, 81, 213, 140, 238, 196, 7, 228, 206, 103, 9, 128,
    204, 159, 28, 212, 115, 201, 78, 133, 236, 91, 65, 151, 222, 46, 131, 23, 218, 173, 61, 202,
    223, 72, 197, 237, 81, 177, 240, 205, 93, 249, 195, 133, 48, 245, 13, 120, 194, 0, 209, 104,
    28, 137, 200, 86, 153, 228, 78, 173, 146, 221, 184, 94, 30, 168, 125, 69, 36, 112, 79, 144, 57,
    165, 249, 39, 93, 240, 69, 170, 12, 242, 150, 190, 9, 204, 129, 32, 190, 104, 231, 152, 85, 33,
    156, 92, 46, 147, 27, 53, 212, 8, 125, 19, 144, 33, 71, 216, 157, 81, 140, 174, 38, 243, 133,
    49, 239, 181, 4, 254, 56, 108, 12, 204, 122, 67, 4, 232, 58, 197, 20, 223, 178, 155, 247, 19,
    185, 121, 75, 149, 193, 0, 137, 223, 53, 98, 34, 62, 227, 108, 167, 244, 72, 13, 178, 54, 206,
    124, 192, 15, 174, 252, 121, 167, 142, 103, 195, 76, 164, 232, 123, 3, 103, 201, 55, 220, 73,
    112, 184, 87, 150, 73, 120, 167, 26, 189, 160, 90, 35, 210, 105, 160, 130, 254, 107, 52, 90,
    27, 204, 101, 44, 236, 25, 220, 60, 180, 112, 81, 194, 164, 120, 177, 83, 47, 18, 211, 95, 144,
    248, 114, 5, 240, 106, 137, 212, 80, 1, 231, 65, 33, 246, 46, 187, 96, 57, 226, 179, 26, 255,
    96, 162, 27, 230, 15, 219, 35, 211, 94, 222, 125, 234, 57, 247, 134, 189, 40, 85, 9, 143, 188,
    237, 123, 60, 137, 198, 84, 170, 128, 102, 44, 234, 19, 132, 252, 4, 220, 135, 238, 153, 121,
    56, 199, 36, 83, 170, 68, 227, 30, 58, 113, 196, 97, 183, 219, 155, 111, 211, 21, 136, 161, 44,
    116, 148, 6, 197, 138, 58, 167, 98, 191, 61, 146, 43, 75, 5, 149, 175, 17, 75, 223, 173, 209,
    67, 160, 12, 212, 168, 229, 8, 154, 214, 15, 250, 141, 201, 158, 40, 68, 200, 95, 22, 193, 75,
    182, 0, 224, 162, 130, 215, 43, 85, 189, 152, 234, 43, 137, 18, 82, 128, 7, 69, 252, 183, 82,
    233, 69, 186, 50, 235, 85, 205, 115, 251, 135, 11, 241, 178, 199, 97, 216, 112, 49, 239, 146,
    28, 118, 231, 42, 83, 108, 36, 75, 116, 48, 95, 67, 177, 29, 64, 100, 214, 114, 152, 46, 163,
    110, 31, 253, 139, 105, 64, 23, 184, 142, 115, 244, 13, 173, 72, 213, 163, 48, 239, 176, 149,
    105, 34, 207, 10, 130, 214, 101, 125, 37, 156, 7, 47, 78, 164, 103, 23, 130, 251, 31, 81, 192,
    126, 99, 57, 196, 95, 135, 241, 193, 149, 248, 175, 194, 237, 121, 209, 86, 166, 241, 13, 185,
    79, 243, 208, 62, 219, 88, 43, 178, 231, 93, 251, 7, 159, 64, 101, 129, 27, 254, 114, 199, 98,
    27, 219, 52, 124, 153, 92, 248, 160, 16, 175, 245, 72, 224, 185, 213, 118, 231, 46, 159, 59,
    172, 142, 209, 14, 165, 249, 1, 177, 24, 163, 56, 4, 99, 23, 136, 32, 151, 5, 228, 129, 50,
    145, 225, 30, 119, 6, 142, 169, 121, 198, 10, 149, 123, 51, 202, 221, 39, 180, 202, 82, 145, 6,
    64, 229, 133, 76, 195, 235, 21, 191, 39, 60, 82, 209, 24, 130, 95, 143, 20, 63, 194, 86, 208,
    119, 10, 237, 44, 71, 216, 85, 150, 222, 74, 114, 214, 130, 199, 63, 216, 84, 53, 184, 105, 27,
    176, 95, 66, 133, 178, 91, 231, 20, 52, 238, 79, 211, 32, 174, 77, 21, 148, 240, 52, 227, 100,
    188, 159, 39, 184, 3, 163, 102, 68, 171, 115, 223, 144, 106, 194, 56, 173, 248, 40, 179, 148,
    0, 235, 74, 190, 96, 116, 181, 133, 31, 111, 49, 187, 251, 34, 82, 236, 156, 113, 255, 162,
    205, 70, 247, 196, 1, 209, 253, 48, 201, 73, 184, 135, 102, 165, 63, 233, 106, 131, 196, 94,
    117, 11, 168, 33, 214, 79, 116, 243, 88, 215, 38, 246, 133, 200, 1, 240, 36, 159, 220, 5, 113,
    80, 126, 223, 98, 137, 36, 157, 219, 25, 246, 55, 200, 236, 136, 10, 95, 145, 179, 17, 45, 189,
    9, 96, 40, 143, 118, 54, 154, 109, 164, 14, 149, 111, 244, 36, 207, 15, 140, 191, 2, 247, 62,
    31, 217, 140, 68, 127, 249, 14, 139, 51, 157, 112, 144, 12, 81, 49, 96, 176, 67, 123, 86, 47,
    233, 161, 206, 31, 58, 171, 254, 52, 84, 146, 168, 103, 14, 156, 70, 206, 164, 60, 226, 107,
    140, 67, 222, 127, 237, 16, 216, 87, 230, 38, 70, 97, 214, 24, 62, 160, 85, 255, 115, 53, 88,
    164, 229, 171, 80, 183, 207, 106, 54, 174, 202, 225, 18, 63, 205, 182, 229, 157, 210, 138, 22,
    254, 203, 141, 190, 66, 14, 239, 110, 198, 20, 126, 205, 3, 68, 222, 191, 89, 35, 241, 123, 25,
    201, 78, 242, 166, 30, 181, 77, 152, 175, 28, 129, 172, 197, 237, 132, 176, 223, 118, 194, 25,
    177, 224, 37, 145, 13, 105, 244, 42, 0, 230, 147, 86, 36, 103, 168, 253, 124, 44, 105, 19, 72,
    225, 107, 180, 11, 99, 33, 124, 89, 180, 151, 75, 227, 104, 183, 244, 118, 41, 130, 175, 217,
    108, 49, 174, 131, 2, 206, 92, 115, 212, 48, 106, 193, 66, 250, 8, 116, 51, 32, 88, 2, 145, 46,
    70, 153, 97, 202, 121, 191, 55, 131, 159, 74, 191, 22, 241, 127, 192, 76, 31, 88, 172, 242,
    127, 196, 32, 55, 151, 73, 229, 155, 246, 200, 48, 132, 8, 163, 64, 27, 142, 87, 234, 19, 61,
    147, 8, 195, 91, 253, 41, 153, 56, 15, 138, 246, 7, 221, 96, 141, 210, 83, 185, 154, 249, 200,
    100, 241, 210, 129, 6, 249, 75, 142, 223, 22, 203, 119, 93, 165, 66, 216, 3, 151, 227, 198, 9,
    61, 148, 93, 165, 243, 122, 211, 48, 175, 2, 105, 218, 32, 248, 96, 213, 173, 51, 194, 161,
    205, 99, 245, 76, 224, 160, 66, 188, 122, 233, 174, 198, 64, 158, 126, 36, 56, 160, 25, 228,
    72, 121, 59, 172, 15, 83, 181, 59, 162, 33, 82, 172, 100, 252, 50, 224, 134, 41, 113, 177, 48,
    130, 104, 159, 207, 37, 233, 3, 79, 190, 19, 112, 81, 138, 63, 167, 84, 194, 147, 40, 239, 109,
    6, 74, 138, 27, 181, 118, 35, 135, 13, 101, 216, 79, 34, 108, 90, 24, 233, 171, 198, 239, 109,
    136, 9, 217, 36, 142, 109, 230, 39, 220, 104, 236, 200, 5, 65, 148, 30, 175, 10, 248, 198, 94,
    237, 66, 25, 248, 80, 117, 182, 135, 218, 42, 145, 251, 185, 223, 24, 235, 114, 55, 124, 14,
    81, 133, 217, 253, 112, 50, 211, 153, 59, 199, 236, 169, 21, 140, 250, 164, 218, 186, 77, 114,
    1, 91, 49, 189, 162, 93, 195, 236, 24, 150, 119, 195, 17, 128, 44, 218, 122, 193, 87, 206, 104,
    155, 77, 15, 147, 213, 184, 139, 48, 223, 22, 63, 108, 170, 96, 57, 30, 121, 203, 152, 7, 177,
    225, 201, 158, 181, 59, 34, 168, 233, 89, 0, 248, 85, 113, 48, 74, 204, 54, 4, 130, 38, 146,
    250, 66, 153, 224, 28, 254, 55, 129, 75, 184, 53, 168, 89, 62, 153, 111, 240, 165, 16, 234, 69,
    139, 54, 222, 171, 39, 118, 91, 5, 172, 97, 156, 246, 197, 11, 233, 207, 159, 74, 94, 42, 255,
    70, 99, 48, 233, 20, 100, 191, 147, 23, 194, 130, 164, 29, 142, 227, 187, 118, 154, 88, 232,
    58, 213, 21, 176, 208, 128, 79, 108, 177, 11, 204, 98, 244, 20, 208, 253, 183, 29, 78, 50, 101,
    128, 38, 242, 187, 26, 128, 252, 58, 194, 237, 69, 213, 124, 34, 83, 151, 67, 130, 4, 243, 183,
    141, 197, 128, 18, 145, 116, 72, 214, 125, 82, 58, 103, 224, 70, 209, 175, 6, 91, 26, 238, 178,
    109, 196, 85, 136, 98, 45, 17, 201, 145, 39, 238, 155, 34, 126, 80, 139, 9, 94, 133, 204, 148,
    189, 217, 170, 4, 115, 97, 210, 80, 163, 28, 111, 147, 16, 181, 54, 227, 110, 178, 41, 196,
    105, 54, 14, 81, 220, 168, 243, 36, 156, 247, 8, 206, 239, 178, 13, 120, 40, 100, 251, 130,
    217, 42, 68, 11, 161, 32, 186, 228, 118, 245, 171, 67, 218, 113, 60, 214, 173, 230, 45, 162,
    225, 174, 2, 245, 22, 57, 89, 153, 228, 52, 179, 8, 138, 224, 203, 43, 250, 93, 200, 134, 21,
    244, 90, 221, 126, 172, 235, 113, 32, 61, 205, 88, 179, 53, 135, 43, 115, 154, 51, 185, 232,
    156, 50, 71, 168, 144, 202, 255, 127, 219, 65, 6, 161, 52, 96, 8, 187, 88, 138, 1, 104, 68,
    197, 112, 61, 234, 69, 92, 116, 143, 255, 70, 192, 29, 148, 234, 55, 100, 76, 131, 162, 65, 0,
    167, 210, 49, 158, 17, 70, 37, 206, 147, 186, 99, 131, 1, 226, 103, 196, 166, 18, 76, 245, 138,
    86, 11, 206, 188, 104, 16, 119, 90, 44, 150, 105, 237, 82, 142, 225, 125, 251, 28, 165, 191,
    247, 26, 145, 215, 37, 125, 151, 182, 208, 36, 175, 16, 131, 208, 90, 118, 170, 16, 184, 25,
    212, 114, 239, 99, 71, 118, 190, 139, 240, 162, 91, 56, 13, 236, 192, 70, 143, 24, 80, 235,
    212, 97, 194, 22, 217, 112, 134, 30, 245, 58, 176, 228, 73, 192, 23, 180, 205, 27, 178, 41,
    151, 78, 232, 52, 127, 87, 180, 12, 97, 203, 24, 47, 225, 78, 121, 234, 102, 63, 249, 40, 198,
    243, 108, 227, 50, 140, 187, 39, 152, 251, 28, 85, 213, 3, 131, 252, 166, 115, 29, 216, 172,
    252, 124, 58, 140, 37, 122, 61, 171, 75, 236, 152, 85, 221, 36, 157, 0, 241, 137, 45, 122, 71,
    212, 107, 58, 201, 116, 20, 158, 222, 64, 239, 170, 81, 249, 106, 160, 6, 198, 47, 162, 183, 1,
    83, 141, 64, 153, 86, 171, 17, 79, 230, 13, 200, 106, 54, 182, 109, 66, 216, 44, 85, 156, 58,
    109, 44, 161, 14, 183, 229, 157, 254, 34, 197, 51, 4, 121, 194, 139, 97, 213, 114, 86, 167,
    249, 99, 12, 240, 167, 6, 219, 94, 197, 38, 110, 133, 49, 16, 188, 67, 132, 242, 93, 140, 22,
    226, 152, 214, 122, 11, 205, 32, 254, 103, 206, 121, 64, 172, 134, 228, 34, 152, 196, 20, 180,
    137, 202, 240, 19, 191, 90, 207, 72, 104, 8, 82, 144, 102, 226, 161, 211, 66, 15, 185, 57, 30,
    203, 63, 20, 154, 184, 139, 81, 127, 181, 65, 136, 254, 9, 211, 161, 115, 143, 215, 20, 59,
    176, 209, 79, 55, 107, 35, 172, 232, 53, 117, 192, 157, 52, 142, 220, 89, 6, 164, 75, 247, 124,
    95, 232, 68, 5, 123, 76, 222, 134, 241, 47, 176, 221, 190, 124, 18, 179, 91, 38, 109, 231, 125,
    252, 141, 182, 233, 128, 218, 57, 30, 228, 44, 245, 26, 170, 79, 152, 92, 235, 205, 41, 96,
    166, 221, 37, 111, 251, 133, 186, 244, 72, 101, 182, 136, 71, 3, 234, 28, 183, 45, 238, 104,
    201, 16, 51, 165, 33, 107, 218, 150, 176, 35, 106, 3, 149, 119, 25, 63, 208, 239, 56, 135, 247,
    170, 81, 45, 164, 77, 7, 98, 40, 88, 192, 119, 203, 97, 154, 111, 209, 51, 192, 33, 65, 0, 181,
    253, 124, 76, 144, 4, 194, 29, 92, 9, 158, 41, 215, 22, 244, 97, 197, 77, 109, 152, 209, 59,
    146, 88, 224, 139, 243, 186, 47, 90, 249, 59, 162, 200, 86, 249, 164, 98, 41, 149, 79, 12, 192,
    24, 145, 201, 19, 112, 226, 146, 174, 238, 3, 70, 169, 15, 61, 232, 5, 126, 229, 106, 170, 120,
    85, 53, 24, 191, 235, 159, 65, 227, 143, 207, 123, 235, 83, 149, 173, 40, 133, 164, 245, 20,
    125, 31, 189, 117, 208, 69, 12, 126, 206, 22, 117, 190, 26, 232, 64, 38, 131, 223, 174, 114,
    199, 221, 119, 64, 225, 99, 241, 181, 35, 211, 60, 113, 157, 253, 131, 217, 186, 144, 87, 177,
    21, 147, 245, 210, 155, 229, 138, 101, 46, 87, 117, 172, 39, 59, 190, 18, 110, 57, 202, 120,
    228, 14, 65, 191, 87, 255, 158, 3, 42, 182, 95, 156, 73, 169, 226, 83, 137, 113, 181, 208, 22,
    78, 1, 248, 33, 99, 154, 185, 35, 131, 58, 154, 74, 126, 21, 203, 43, 101, 28, 82, 45, 105,
    247, 66, 219, 77, 45, 26, 65, 195, 8, 218, 166, 243, 14, 217, 106, 238, 75, 135, 183, 226, 7,
    87, 51, 213, 102, 136, 220, 49, 78, 229, 167, 113, 251, 52, 234, 0, 144, 43, 213, 12, 94, 151,
    235, 187, 137, 54, 163, 72, 8, 255, 88, 215, 2, 199, 96, 250, 166, 84, 232, 149, 193, 225, 161,
    22, 199, 41, 166, 102, 135, 239, 95, 171, 114, 71, 31, 125, 200, 80, 153, 2, 169, 247, 35, 98,
    160, 252, 142, 175, 35, 159, 10, 179, 107, 140, 62, 216, 18, 188, 131, 103, 195, 65, 255, 168,
    47, 121, 61, 90, 206, 109, 183, 230, 134, 51, 176, 159, 115, 43, 221, 14, 137, 182, 65, 13,
    117, 58, 132, 234, 116, 142, 7, 203, 182, 18, 151, 38, 249, 204, 144, 181, 60, 37, 192, 120,
    92, 52, 147, 214, 70, 27, 110, 195, 72, 239, 118, 208, 23, 237, 30, 90, 151, 38, 76, 215, 29,
    157, 111, 79, 204, 245, 10, 159, 37, 242, 17, 89, 211, 107, 22, 69, 246, 141, 185, 56, 109, 31,
    215, 93, 248, 172, 1, 74, 175, 91, 254, 57, 113, 84, 231, 132, 56, 89, 20, 100, 255, 137, 232,
    24, 221, 197, 10, 116, 170, 207, 61, 0, 222, 92, 51, 148, 86, 195, 122, 177, 204, 115, 243,
    171, 92, 236, 7, 184, 31, 141, 178, 223, 129, 68, 149, 42, 188, 145, 227, 193, 29, 101, 77,
    157, 243, 195, 126, 156, 45, 205, 102, 195, 49, 219, 31, 155, 215, 46, 180, 2, 190, 226, 155,
    213, 9, 86, 173, 68, 160, 128, 84, 228, 42, 131, 241, 150, 124, 167, 18, 246, 65, 163, 46, 247,
    5, 61, 136, 16, 55, 122, 147, 225, 57, 105, 74, 26, 101, 173, 220, 116, 64, 4, 83, 123, 163,
    234, 6, 212, 42, 72, 7, 230, 78, 26, 150, 245, 15, 134, 188, 69, 127,
];

/// Triangular-PDF dither noise in `(−1, 1)` LSB for `channel` of the
/// texel `(x, y)` of the grid being written, measured from the gradient
/// box's rounded origin: two decorrelated reads of [`BLUE_NOISE`].
///
/// Periodic in 64 along each axis for every `i32` `x` and `y`: the reads'
/// offsets are added wrapping, which is exact modulo 64 (2³² is a
/// multiple of 64), so no texel overflows.
#[must_use]
pub fn noise(x: i32, y: i32, channel: i32) -> f32 {
    let c = channel;
    let at = |dx: i32, dy: i32| {
        let (u, v) = (
            x.wrapping_add(dx).rem_euclid(64),
            y.wrapping_add(dy).rem_euclid(64),
        );
        f32::from(BLUE_NOISE[(v * 64 + u) as usize])
    };
    let first = at(13 * c, 7 * c);
    let second = at(13 * c + 19, 7 * c + 32);
    (first + second + 1.0) / 256.0 - 1.0
}

/// The alpha from which [`quantise`] takes a pixel as opaque, `1 − 2⁻¹²`:
/// a pixel's alpha is a sum of coverage-weighted alphas normalised by the
/// weights' own mass, which for an opaque gradient fully covering the
/// pixel comes out under 1 by up to `5.1·10⁻⁵` (an opaque conic gradient
/// at device scales 1 to 3, on either backend at different pixels). Kept
/// from the dither, such a pixel is 255 on both; dithered, it stored 254
/// at random — a level of every channel over a light background, two
/// apart from the other backend where the colour's own dither also
/// differed (review round 8, the llvmpipe difference of 2). A pixel truly
/// that close to opaque loses at most `2⁻¹²·255` (0.06) of a level of
/// alpha on average. The shader takes the same.
pub const OPAQUE: f32 = 1.0 - 1.0 / 4_096.0;

/// How the target stores the colour [`quantise`] is given (D68: dithering
/// and quantisation happen in the STORED encoding).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Storage {
    /// Stored as computed: sRGB-encoded values on an encoded target
    /// (tiny-skia), or linear values on a linear one.
    #[default]
    AsComputed,
    /// Linear-light values on a target that stores each colour channel
    /// sRGB-encoded and alpha linearly (an `*Srgb` texture: `wgpu`'s caches
    /// and windows). A colour's level is `255·encode(c)`; the value written
    /// is that level decoded ([`srgb_decoded`]).
    Srgb,
}

/// The `f32` nearest `decode(k/255)` (the IEC 61966-2-1 transfer, in
/// `f64`) for every level `k`: what is written for level `k` of an
/// [`Storage::Srgb`] target, which stores it back as `k` (a level's
/// centre). The shader and the `wgpu` fallback's blit hold the same bits.
#[must_use]
pub fn srgb_decoded() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|k| srgb_decode_f64(level(k)) as f32))
}

/// The largest colour level `k` of an [`Storage::Srgb`] target whose
/// linear value `decode(k/255)` is at most alpha level `qa`'s `qa/255`, for
/// every `qa`: a premultiplied colour never exceeds its alpha in the space
/// the target blends in. D85's one definition,
/// [`premultiplied::srgb_cap`](crate::premultiplied::srgb_cap), shared by
/// every arithmetic store.
#[must_use]
pub fn srgb_cap() -> &'static [u8; 256] {
    crate::premultiplied::srgb_cap()
}

/// Level `k` (`0..=255`) as a value in `0..=1`.
fn level(k: usize) -> f64 {
    u8::try_from(k).map_or(1.0, |k| f64::from(k) / 255.0)
}

/// The sRGB decode in `f64` (encoded `0..=1` to linear).
fn srgb_decode_f64(e: f64) -> f64 {
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// A premultiplied colour in `0..=1` to stored levels, in the encoding the
/// target stores (`storage`): with `dither`, the triangular noise of
/// [`noise`] added in stored levels before the one rounding (to nearest,
/// an exact half away from zero), alpha's exact 0 and its 1 (from
/// [`OPAQUE`]) kept, and every colour channel kept at or below alpha (in
/// the target's blending space). See docs/design/gradient.md, "Dithering
/// and quantisation".
#[must_use]
pub fn quantise(color: [f32; 4], dither: Option<[f32; 4]>, storage: Storage) -> [u8; 4] {
    // A NaN (which no path should produce) quantises as 0, never panics.
    let color = color.map(|c| if c.is_nan() { 0.0 } else { c });
    let n = dither.unwrap_or([0.0; 4]);
    let a = color[3].clamp(0.0, 1.0);
    if a == 0.0 {
        return [0; 4];
    }
    let qa = if a >= OPAQUE {
        255.0
    } else {
        (a * 255.0 + n[3]).round().clamp(0.0, 255.0)
    };
    let (cap, stored): (f32, fn(f32) -> f32) = match storage {
        Storage::AsComputed => (qa, |c| c),
        Storage::Srgb => (
            f32::from(srgb_cap()[usize::from(qa as u8)]),
            super::color::encode_srgb,
        ),
    };
    let q = |c: f32, n: f32| {
        (stored(c.clamp(0.0, 1.0)) * 255.0 + n)
            .round()
            .clamp(0.0, cap)
    };
    [
        q(color[0], n[0]) as u8,
        q(color[1], n[1]) as u8,
        q(color[2], n[2]) as u8,
        qa as u8,
    ]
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
        let shape = DeviceShape {
            rect: [10.25, 0.0, 20.0, 10.0],
            radii: [[0.0; 2]; 4],
        };
        assert!((coverage(&shape, [10.5, 5.5], 1.0) - 0.75).abs() < 1e-6);
        assert_eq!(coverage(&shape, [15.5, 5.5], 1.0), 1.0);
        assert_eq!(coverage(&shape, [9.0, 5.5], 1.0), 0.0);
        let round = DeviceShape {
            rect: [0.0, 0.0, 100.0, 100.0],
            radii: [[20.0, 10.0]; 4],
        };
        assert_eq!(coverage(&round, [0.5, 0.5], 1.0), 0.0);
        assert_eq!(coverage(&round, [20.5, 10.5], 1.0), 1.0);
        // Round 7: a corner's area, not a tangent half-plane's — a unit
        // quarter circle filling its pixel covers π/4 of it, and of the
        // 2 px square around it all but `1 − π/4` (to the quadrature's
        // 3·10⁻⁵, its worst: each band one interval across its whole
        // 45°).
        let unit = DeviceShape {
            rect: [0.0, 0.0, 100.0, 100.0],
            radii: [[1.0; 2]; 4],
        };
        let quarter = std::f32::consts::FRAC_PI_4;
        assert!((coverage(&unit, [0.5, 0.5], 1.0) - quarter).abs() < 1e-4);
        assert!((coverage(&unit, [1.0, 1.0], 2.0) - (3.0 + quarter) / 4.0).abs() < 1e-4);
        assert!((coverage(&unit, [99.5, 99.5], 1.0) - quarter).abs() < 1e-4);
    }

    /// Review round 6, finding 5: radii past `f32` when summed still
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

    /// Round 7: an infinite radius is the limit of a huge one, as CSS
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
        let capsule = DeviceShape {
            rect: [0.0, 0.0, 100.0, 40.0],
            radii: normalise_radii(100.0, 40.0, [[inf; 2]; 4]),
        };
        assert_eq!(coverage(&capsule, [0.5, 0.5], 1.0), 0.0);
        assert_eq!(coverage(&capsule, [20.5, 0.5], 1.0), 1.0);
    }

    /// Review round 6, finding 6: a corner's squared terms underflowing
    /// (a circle of radius 1e23) does not drop the corner.
    #[test]
    fn huge_corners_keep_excluded_pixels_out() {
        let circle = DeviceShape {
            rect: [0.0, 0.0, 2e23, 2e23],
            radii: [[1e23; 2]; 4],
        };
        assert_eq!(coverage(&circle, [0.5, 0.5], 1.0), 0.0);
        assert_eq!(coverage(&circle, [0.5, 0.5], 0.25), 0.0);
        let max = DeviceShape {
            rect: [0.0, 0.0, f32::MAX, f32::MAX],
            radii: [[f32::MAX / 2.0; 2]; 4],
        };
        assert_eq!(coverage(&max, [0.5, 0.5], 1.0), 0.0);
        // Near the end of a long side of a huge arc, where `|q|` rounds to
        // 1 and `q.x` cannot tell the pixels apart: the corner's centre one
        // ulp (2³¹) below the top edge puts the arc ~77 px in from the left.
        let r = 3e16_f32;
        let t = f32::from_bits((-r).to_bits() - 1); // one ulp toward zero
        let shape = DeviceShape {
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

    /// Review round 5, finding 2's class: any `i32` texel reads the noise
    /// at its phase in the 64-texel period, never overflowing.
    #[test]
    fn noise_is_periodic_over_every_i32() {
        for channel in 0..4 {
            assert_eq!(noise(i32::MAX, i32::MIN, channel), noise(63, 0, channel));
            assert_eq!(noise(i32::MIN, i32::MAX, channel), noise(0, 63, channel));
            assert_eq!(noise(-1, -65, channel), noise(63, 63, channel));
        }
    }

    #[test]
    fn noise_is_triangular_and_zero_mean() {
        let mut sum = 0.0_f64;
        let mut inside = 0;
        for y in 0..64 {
            for x in 0..64 {
                let n = noise(x, y, 0);
                assert!(n > -1.0 && n < 1.0);
                sum += f64::from(n);
                if n.abs() < 0.5 {
                    inside += 1;
                }
            }
        }
        assert!((sum / 4096.0).abs() < 0.01, "{sum}");
        // A triangle on (−1, 1) puts 3/4 of its mass within ±½.
        assert!((f64::from(inside) / 4096.0 - 0.75).abs() < 0.03, "{inside}");
    }

    #[test]
    fn quantisation_keeps_premultiplied_validity_and_alpha_ends() {
        for storage in [Storage::AsComputed, Storage::Srgb] {
            assert_eq!(
                quantise([0.0, 0.0, 0.0, 0.0], Some([0.9; 4]), storage),
                [0; 4]
            );
            assert_eq!(
                quantise([1.0, 1.0, 1.0, 1.0], Some([0.9; 4]), storage)[3],
                255
            );
            assert_eq!(
                quantise([1.0, 1.0, 1.0, 1.0], Some([0.9; 4]), storage),
                [255; 4]
            );
        }
        let q = quantise(
            [0.5, 0.5, 0.5, 0.5],
            Some([0.9, 0.9, 0.9, -0.9]),
            Storage::AsComputed,
        );
        assert!(q[0] <= q[3]);
        assert_eq!(
            quantise([0.5, 0.25, 0.0, 1.0], None, Storage::AsComputed),
            [128, 64, 0, 255]
        );
        // sRGB storage: the level of the ENCODED value (encode(0.5) is
        // 187.5 levels, encode(0.25) 137.0), alpha linear.
        assert_eq!(
            quantise([0.5, 0.25, 0.0, 1.0], None, Storage::Srgb),
            [188, 137, 0, 255]
        );
        // D68: a linear value of half a linear step, 0.00196, is level 6.4
        // encoded: stored 6 (as computed it would be 0 or 1, i.e. 0 or
        // 13 once a target encodes it).
        assert_eq!(
            quantise([0.00196, 0.0, 0.0, 1.0], None, Storage::Srgb)[0],
            6
        );
        // The colour's cap is its alpha in linear light: at alpha 1/255,
        // level 12 (decode(13/255) = 0.0040 > 1/255 = 0.0039).
        // Unclamped the red would be level 12.7: 13.
        let q = quantise([1.0 / 255.0, 0.0, 0.0, 1.0 / 255.0], None, Storage::Srgb);
        assert_eq!(q, [12, 0, 0, 1]);
    }

    /// The sRGB storage tables: every level's decoded value encodes back to
    /// that level (to `f64` noise), increasing; each cap is the last level
    /// at or under its alpha, the next one over it, by a margin far past
    /// `f64`'s noise (no near tie decided by rounding).
    #[test]
    fn the_srgb_storage_tables_are_exact() {
        let decoded = srgb_decoded();
        for k in 0..256 {
            let e = 1.055 * f64::from(decoded[k]).powf(1.0 / 2.4) - 0.055;
            let e = if f64::from(decoded[k]) <= 0.003_130_8 {
                f64::from(decoded[k]) * 12.92
            } else {
                e
            };
            assert!((e * 255.0 - k as f64).abs() < 1e-4, "{k}: {}", e * 255.0);
            if k > 0 {
                assert!(decoded[k] > decoded[k - 1], "{k}");
            }
        }
        let cap = srgb_cap();
        assert_eq!((cap[0], cap[1], cap[255]), (0, 12, 255));
        for (qa, &level) in cap.iter().enumerate() {
            let alpha = qa as f64 / 255.0;
            let k = usize::from(level);
            assert!(
                srgb_decode_f64(k as f64 / 255.0) <= alpha - 1e-9 || k == qa,
                "{qa}"
            );
            if k < 255 {
                assert!(
                    srgb_decode_f64((k + 1) as f64 / 255.0) > alpha + 1e-9,
                    "{qa}"
                );
            }
        }
    }

    /// Dithered, an sRGB-stored value stays within the noise's level of
    /// its encoded level (never a linear step: up to 13 near black).
    #[test]
    fn srgb_storage_dithers_by_stored_levels() {
        for y in 0..64 {
            for x in 0..64 {
                let n = [0, 1, 2, 3].map(|c| noise(x, y, c));
                for v in [0.0005_f32, 0.002, 0.01, 0.2, 0.9] {
                    let level = f64::from(super::super::color::encode_srgb(v)) * 255.0;
                    let q = quantise([v, v, v, 1.0], Some(n), Storage::Srgb);
                    for c in 0..3 {
                        assert!(
                            (f64::from(q[c]) - level).abs() < 1.5,
                            "{v} at {x},{y}: {q:?}"
                        );
                    }
                }
            }
        }
    }
}
