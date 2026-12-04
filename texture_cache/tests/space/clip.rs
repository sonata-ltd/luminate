//! An independent `f64` reference for a clip (`clip.rs`'s documented
//! contract): a convex polygon covering a device pixel by the product, over
//! its edges, of `clamp(0.5 + d, 0, 1)`, `d` the pixel centre's signed
//! distance in device pixels to the edge, positive inside. Polygons are
//! clockwise on screen (y down), and intersect by Sutherland–Hodgman. Shares
//! no code with the renderer.
#![allow(dead_code, clippy::many_single_char_names)]

/// A convex polygon, clockwise on screen.
pub(crate) type Polygon = Vec<(f64, f64)>;

/// A `width × height` rectangle centred on `centre`, turned `degrees`
/// clockwise on screen (CSS `rotate`) about `pivot`.
pub(crate) fn turned_rect(
    centre: (f64, f64),
    (width, height): (f64, f64),
    degrees: f64,
    pivot: (f64, f64),
) -> Polygon {
    let (s, c) = degrees.to_radians().sin_cos();
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .iter()
        .map(|(u, v)| {
            let (x, y) = (
                centre.0 + u * width / 2.0 - pivot.0,
                centre.1 + v * height / 2.0 - pivot.1,
            );
            (pivot.0 + x * c - y * s, pivot.1 + x * s + y * c)
        })
        .collect()
}

/// The intersection of convex polygons `a` and `b`.
pub(crate) fn cut(a: &[(f64, f64)], b: &[(f64, f64)]) -> Polygon {
    let mut out = a.to_vec();
    for i in 0..b.len() {
        let (p, q) = (b[i], b[(i + 1) % b.len()]);
        let side = |r: (f64, f64)| (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0);
        let input = std::mem::take(&mut out);
        for j in 0..input.len() {
            let (r, t) = (input[j], input[(j + 1) % input.len()]);
            let (sr, st) = (side(r), side(t));
            if sr >= 0.0 {
                out.push(r);
            }
            if (sr >= 0.0) != (st >= 0.0) {
                let f = sr / (sr - st);
                out.push((r.0 + (t.0 - r.0) * f, r.1 + (t.1 - r.1) * f));
            }
        }
    }
    out
}

/// A polygon's edges as half-planes `(a, b, c)`: `a·x + b·y + c` is the
/// signed distance, positive inside.
pub(crate) fn half_planes(polygon: &[(f64, f64)]) -> Vec<(f64, f64, f64)> {
    (0..polygon.len())
        .filter_map(|i| {
            let (p, q) = (polygon[i], polygon[(i + 1) % polygon.len()]);
            let (dx, dy) = (q.0 - p.0, q.1 - p.1);
            let length = dx.hypot(dy);
            (length > 0.0).then(|| {
                let (a, b) = (-dy / length, dx / length);
                (a, b, -(a * p.0 + b * p.1))
            })
        })
        .collect()
}

/// How much of device pixel `(x, y)` the half-planes cover: the product
/// of `clamp(0.5 + d, 0, 1)` at its centre.
pub(crate) fn coverage(planes: &[(f64, f64, f64)], x: u32, y: u32) -> f64 {
    let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
    planes
        .iter()
        .map(|(a, b, c)| (0.5 + a * px + b * py + c).clamp(0.0, 1.0))
        .product()
}

/// The EXACT area of device pixel `(x, y)` that `polygon` covers (D77, the
/// composition runs' coverage; finish pass RUNSON): the pixel square cut by
/// the polygon (Sutherland–Hodgman), measured by the shoelace, in `f64`.
pub(crate) fn area(polygon: &[(f64, f64)], x: u32, y: u32) -> f64 {
    let (x0, y0) = (f64::from(x), f64::from(y));
    let square = [
        (x0, y0),
        (x0 + 1.0, y0),
        (x0 + 1.0, y0 + 1.0),
        (x0, y0 + 1.0),
    ];
    let inside = cut(&square, polygon);
    let n = inside.len();
    let twice: f64 = (0..n)
        .map(|i| {
            let (p, q) = (inside[i], inside[(i + 1) % n]);
            p.0 * q.1 - q.0 * p.1
        })
        .sum();
    (twice / 2.0).abs().min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_edge_on_a_pixel_boundary_clips_as_a_scissor() {
        let planes = half_planes(&turned_rect((5.0, 5.0), (4.0, 4.0), 0.0, (0.0, 0.0)));
        // The square is [3, 7] on both axes.
        assert_eq!(coverage(&planes, 3, 3), 1.0);
        assert_eq!(coverage(&planes, 2, 3), 0.0);
        assert_eq!(coverage(&planes, 6, 6), 1.0);
        assert_eq!(coverage(&planes, 7, 6), 0.0);
        // Half a pixel in: half covered.
        let planes = half_planes(&turned_rect((5.0, 5.5), (4.0, 4.0), 0.0, (0.0, 0.0)));
        assert!((coverage(&planes, 4, 3) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_quarter_turn_about_the_centre_keeps_a_square() {
        let a = turned_rect((5.0, 5.0), (4.0, 4.0), 90.0, (5.0, 5.0));
        let planes = half_planes(&a);
        assert_eq!(coverage(&planes, 3, 3), 1.0);
        assert_eq!(coverage(&planes, 2, 3), 0.0);
        // Two squares 45° apart cut an octagon: the corner pixel goes.
        let b = turned_rect((5.0, 5.0), (4.0, 4.0), 45.0, (5.0, 5.0));
        let octagon = half_planes(&cut(&a, &b));
        assert_eq!(octagon.len(), 8);
        assert!(coverage(&octagon, 3, 3) < 1.0);
        assert_eq!(coverage(&octagon, 4, 4), 1.0);
    }
}
