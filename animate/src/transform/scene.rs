//! A 3D rendering context's geometry: which part of which plane is drawn in
//! what order, and which plane a point is over. Backend-free, so a host
//! that draws through something else still hit-tests what is drawn.

use iced_core::{Point, Rectangle};

use super::homography::clip_near;
use super::matrix3d::Matrix3d;

/// CSS `backface-visibility`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BackfaceVisibility {
    /// The back of the box is drawn, mirrored: CSS's default.
    #[default]
    Visible,
    /// The box is not drawn, nor hit, while its back faces the viewer
    /// ([`Matrix3d::is_backface_visible`]).
    Hidden,
}

/// CSS `transform-style`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TransformStyle {
    /// Descendants are flattened into the box's plane: CSS's default.
    #[default]
    Flat,
    /// Descendants keep their own planes in the box's 3D rendering context,
    /// sorted and intersected with every other plane of it.
    Preserve3d,
}

/// One plane of a 3D rendering context: a box laid out at `bounds` and
/// placed by `transform`, its accumulated matrix in the context.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    /// The accumulated matrix: from the box's layout space to the space the
    /// context is drawn into.
    pub transform: Matrix3d,
    /// The box, in its layout space.
    pub bounds: Rectangle,
    /// Whether the box is drawn while its back faces the viewer.
    pub backface: BackfaceVisibility,
}

impl Plane {
    /// Whether the plane is drawn at all: not culled as a hidden back face.
    #[must_use]
    pub fn is_shown(&self) -> bool {
        self.backface == BackfaceVisibility::Visible || self.transform.is_backface_visible()
    }

    /// Whether the plane draws anything when the space its context is drawn
    /// into is shown at `scale_factor` device pixels per unit: it is
    /// [shown](Self::is_shown), part of it is in front of the eye, every
    /// corner of that part lands on screen within what `f32` holds, and it
    /// is at least [`THINNEST`] of a device pixel across (measured as twice
    /// its area over its diameter, which for a convex polygon is between
    /// its true width and twice that, never below it) — not a box of no
    /// size, nor one seen edge on, which projects onto a line.
    ///
    /// A plane that does not draw takes no part in [`order`], neither as
    /// content nor as a cut through the planes that do, and is never hit.
    /// The judgement is the whole plane's: the pieces [`order`] cuts a plane
    /// that draws into are all kept, however thin.
    ///
    /// A `scale_factor` that is not positive and finite counts as one.
    #[must_use]
    pub fn draws(&self, scale_factor: f32) -> bool {
        self.is_shown() && polygon_of(0, self).is_some_and(|p| draws(&p, scale_factor))
    }
}

/// Whether a plane's projected, clipped polygon draws at `scale_factor`:
/// see [`Plane::draws`].
fn draws(polygon: &Polygon, scale_factor: f32) -> bool {
    let scale = if scale_factor > 0.0 && scale_factor.is_finite() {
        f64::from(scale_factor)
    } else {
        1.0
    };
    // As drawn: the fragments' points are `f32`.
    let on_screen = polygon
        .vertices
        .iter()
        .all(|v| (v[0] as f32).is_finite() && (v[1] as f32).is_finite());
    on_screen
        && thickness(polygon.vertices.iter().map(|v| (v[0], v[1])))
            .is_some_and(|thickness| thickness * scale >= THINNEST)
}

/// How thin a polygon given by its `x, y` vertices is: twice its area over
/// its diameter (the greatest distance between two vertices). For a convex
/// polygon of width `w` (its narrowest extent) this lies between `w` and
/// `2w`, since its area lies between `w·D/2` and `w·D`. `None` when a vertex
/// is not finite or there are fewer than three.
fn thickness(vertices: impl Iterator<Item = (f64, f64)>) -> Option<f64> {
    let points: Vec<(f64, f64)> = vertices.collect();
    let n = points.len();
    if n < 3 || !points.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
        return None;
    }
    let (mut twice_area, mut diameter) = (0.0_f64, 0.0_f64);
    for i in 0..n {
        let ((ax, ay), (bx, by)) = (points[i], points[(i + 1) % n]);
        twice_area += ax * by - bx * ay;
        for &(cx, cy) in &points[i + 1..] {
            diameter = diameter.max((cx - ax).hypot(cy - ay));
        }
    }
    Some(if diameter > 0.0 {
        twice_area.abs() / diameter
    } else {
        0.0
    })
}

/// What made an edge of a [`Fragment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Edge {
    /// Part of the box's own outline.
    Original,
    /// Where the part of the box behind the eye was cut away.
    Near,
    /// Where the ordering cut a plane in two: either the line where it meets
    /// another plane, or a subdivision with nothing visible along it. Two
    /// fragments of one plane meet exactly here.
    Split,
}

/// A convex piece of one plane, as drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct Fragment {
    /// Which plane, by its index in the slice given to [`order`].
    pub plane: usize,
    /// Its outline in the space the context is drawn into, in order.
    pub polygon: Vec<Point>,
    /// `edges[i]` made the edge from `polygon[i]` to `polygon[i + 1]`
    /// (the last one closing back to the first).
    pub edges: Vec<Edge>,
}

impl Fragment {
    /// Whether `point` lies in the fragment, its edges included: the one
    /// containment rule the hit test and anything drawn from the fragments
    /// share. Measured in `f64` on the fragment's own vertices, whichever
    /// way round they wind.
    ///
    /// A fragment with a non-finite vertex, or with no area at all, contains
    /// nothing: the sign test would take a polygon collapsed onto a line to
    /// cover the whole line. [`order`] keeps every piece of a plane that
    /// draws, however thin, so such a piece covers what it covers and no
    /// more.
    #[must_use]
    pub fn contains(&self, point: Point) -> bool {
        if !(point.x.is_finite() && point.y.is_finite()) {
            return false;
        }
        let vertices = self
            .polygon
            .iter()
            .map(|p| (f64::from(p.x), f64::from(p.y)));
        if !thickness(vertices).is_some_and(|thickness| thickness > 0.0) {
            return false;
        }
        let n = self.polygon.len();
        let (px, py) = (f64::from(point.x), f64::from(point.y));
        let (mut positive, mut negative) = (false, false);
        for i in 0..n {
            let (a, b) = (self.polygon[i], self.polygon[(i + 1) % n]);
            let (ax, ay) = (f64::from(a.x), f64::from(a.y));
            let (bx, by) = (f64::from(b.x), f64::from(b.y));
            let cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
            positive |= cross > 0.0;
            negative |= cross < 0.0;
        }
        !(positive && negative)
    }
}

/// How thin a plane may be, in device pixels, before it draws nothing and
/// is never hit: a sixty-fourth of one, the tolerance the composites'
/// decisions use. [`Plane::draws`] measures a whole plane against it at the
/// device scale [`order`] and [`front_most`] are given; the pieces the
/// ordering cuts a plane into are never measured.
pub const THINNEST: f64 = 1.0 / 64.0;

/// A polygon in post-projective space, where the eye is at infinity along
/// `+z`: the space the ordering is decided in.
#[derive(Debug, Clone)]
struct Polygon {
    plane: usize,
    vertices: Vec<[f64; 3]>,
    edges: Vec<Edge>,
}

/// A plane through a polygon: `normal · (p − centre)`, the normal of unit
/// length, so the value is a distance.
#[derive(Debug, Clone, Copy)]
struct Splitter {
    normal: [f64; 3],
    centre: [f64; 3],
}

impl Splitter {
    /// Newell's normal, robust for any convex polygon, taken about the
    /// polygon's own centre so its rounding scales with the polygon's size,
    /// not with where it is; `None` for a polygon with no area in 3D.
    fn of(polygon: &Polygon) -> Option<Self> {
        let v = &polygon.vertices;
        let count = v.len() as f64;
        let mut centre = [0.0; 3];
        for p in v {
            for k in 0..3 {
                centre[k] += p[k] / count;
            }
        }
        let local = |p: &[f64; 3]| [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
        let mut normal = [0.0; 3];
        for (i, a) in v.iter().enumerate() {
            let (a, b) = (local(a), local(&v[(i + 1) % v.len()]));
            normal[0] += (a[1] - b[1]) * (a[2] + b[2]);
            normal[1] += (a[2] - b[2]) * (a[0] + b[0]);
            normal[2] += (a[0] - b[0]) * (a[1] + b[1]);
        }
        let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if !(length.is_finite() && length > 0.0) {
            return None;
        }
        Some(Self {
            normal: normal.map(|n| n / length),
            centre,
        })
    }

    /// The signed distance of `p` from the plane, and how far from it `p`
    /// still counts as on it: a margin of sixteen units of `f64` rounding on
    /// the magnitudes this evaluation and the coordinates it is made from
    /// involve — generous for the evaluation itself, but an estimate, not a
    /// proof: it does not account for the error of the normal of a very thin
    /// polygon. Each coordinate's rounding counts only along the normal, so
    /// moving everything across the screen — parallel to a screen-facing
    /// plane — widens nothing in depth.
    fn distance(&self, p: [f64; 3]) -> (f64, f64) {
        let mut distance = 0.0;
        let mut scale = 0.0;
        for ((coordinate, centre), normal) in p.iter().zip(self.centre).zip(self.normal) {
            let away = coordinate - centre;
            distance += normal * away;
            scale += normal.abs() * (coordinate.abs() + centre.abs()) + away.abs();
        }
        (distance, 16.0 * f64::EPSILON * scale)
    }
}

/// Where a polygon lies against a splitter.
enum Side {
    Front(Polygon),
    Back(Polygon),
    Coplanar(Polygon),
    Spanning(Polygon, Polygon),
}

fn classify(splitter: &Splitter, polygon: Polygon) -> Side {
    let distances: Vec<(f64, f64)> = polygon
        .vertices
        .iter()
        .map(|p| splitter.distance(*p))
        .collect();
    let front = distances.iter().any(|(d, tolerance)| *d > *tolerance);
    let back = distances.iter().any(|(d, tolerance)| *d < -*tolerance);
    match (front, back) {
        (false, false) => Side::Coplanar(polygon),
        (true, false) => Side::Front(polygon),
        (false, true) => Side::Back(polygon),
        (true, true) => {
            let (f, b) = split(&polygon, &distances);
            Side::Spanning(f, b)
        }
    }
}

/// Cuts `polygon` along the plane its vertices are `distances` from (each
/// with the tolerance it counts as on the plane within): the front piece and
/// the back piece, the cut tagged [`Edge::Split`] on both, with the very
/// same new vertices in each.
#[allow(clippy::many_single_char_names)] // indices and endpoints of an edge
fn split(polygon: &Polygon, distances: &[(f64, f64)]) -> (Polygon, Polygon) {
    let n = polygon.vertices.len();
    let mut front = Polygon {
        plane: polygon.plane,
        vertices: Vec::new(),
        edges: Vec::new(),
    };
    let mut back = front.clone();
    // A vertex within its tolerance counts as on the plane, and goes to
    // both pieces.
    let side = |(d, tolerance): (f64, f64)| {
        if d > tolerance {
            1
        } else if d < -tolerance {
            -1
        } else {
            0
        }
    };
    for i in 0..n {
        let j = (i + 1) % n;
        let (a, b) = (polygon.vertices[i], polygon.vertices[j]);
        let (sa, sb) = (side(distances[i]), side(distances[j]));
        let edge = polygon.edges[i];
        if sa >= 0 {
            front.vertices.push(a);
            front
                .edges
                .push(if sa == 0 && sb < 0 { Edge::Split } else { edge });
        }
        if sa <= 0 {
            back.vertices.push(a);
            back.edges
                .push(if sa == 0 && sb > 0 { Edge::Split } else { edge });
        }
        if sa * sb < 0 {
            let t = distances[i].0 / (distances[i].0 - distances[j].0);
            let cut = [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t);
            // The new vertex starts the rest of edge `i` on the far side
            // and closes the cut on the near one.
            if sa > 0 {
                front.vertices.push(cut);
                front.edges.push(Edge::Split);
                back.vertices.push(cut);
                back.edges.push(edge);
            } else {
                back.vertices.push(cut);
                back.edges.push(Edge::Split);
                front.vertices.push(cut);
                front.edges.push(edge);
            }
        }
    }
    (front, back)
}

/// Partition each batch with a BSP splitter and visit the partitions in
/// painting order. A middle splitter halves a depth-sorted stack of parallel
/// cards in either direction. Each partition preserves input order, including
/// the polygons coincident with the splitter.
fn order_polygons(polygons: Vec<Polygon>) -> Vec<Polygon> {
    enum Work {
        Partition(Vec<Polygon>),
        Emit(Vec<Polygon>),
    }
    let mut ordered = Vec::with_capacity(polygons.len());
    let mut pending = vec![Work::Partition(polygons)];
    while let Some(work) = pending.pop() {
        let polygons = match work {
            Work::Partition(polygons) => polygons,
            Work::Emit(batch) => {
                ordered.extend(batch);
                continue;
            }
        };
        if polygons.is_empty() {
            continue;
        }
        // A very thin fragment can have no usable normal of its own.
        let mid = (polygons.len() - 1) / 2;
        let candidate = |i: usize| Splitter::of(&polygons[i]).map(|s| (i, s));
        let Some((pivot, splitter)) =
            candidate(mid).or_else(|| (0..polygons.len()).find_map(candidate))
        else {
            continue;
        };
        let (mut far, mut same, mut near) = (Vec::new(), Vec::new(), Vec::new());
        let (front, back) = if splitter.normal[2] >= 0.0 {
            (&mut near, &mut far)
        } else {
            (&mut far, &mut near)
        };
        for (i, polygon) in polygons.into_iter().enumerate() {
            if i == pivot {
                same.push(polygon);
                continue;
            }
            match classify(&splitter, polygon) {
                Side::Coplanar(p) => same.push(p),
                Side::Front(p) => front.push(p),
                Side::Back(p) => back.push(p),
                Side::Spanning(f, b) => {
                    front.push(f);
                    back.push(b);
                }
            }
        }
        // Explicit work also keeps traversal and destruction off the call
        // stack when a geometric partition is severely unbalanced.
        if !near.is_empty() {
            pending.push(Work::Partition(near));
        }
        pending.push(Work::Emit(same));
        if !far.is_empty() {
            pending.push(Work::Partition(far));
        }
    }
    ordered
}

/// The box of `plane` cut at the eye's plane, in post-projective space.
fn polygon_of(index: usize, plane: &Plane) -> Option<Polygon> {
    let b = plane.bounds;
    let m = plane.transform.to_array().map(f64::from);
    let corners = [
        (b.x, b.y),
        (b.x + b.width, b.y),
        (b.x + b.width, b.y + b.height),
        (b.x, b.y + b.height),
    ]
    .map(|(x, y)| {
        let (x, y) = (f64::from(x), f64::from(y));
        [0, 1, 2, 3].map(|row| m[row] * x + m[4 + row] * y + m[12 + row])
    });

    // The shared cut at the eye's plane, keeping edge kinds.
    let clipped = clip_near(&corners);
    let vertices: Vec<[f64; 4]> = clipped.iter().map(|(v, _)| *v).collect();
    let edges: Vec<Edge> = clipped
        .iter()
        .map(|(_, cut)| if *cut { Edge::Near } else { Edge::Original })
        .collect();
    if vertices.len() < 3 {
        return None;
    }
    let vertices: Vec<[f64; 3]> = vertices
        .iter()
        .map(|[x, y, z, w]| [x / w, y / w, z / w])
        .collect();
    vertices
        .iter()
        .all(|v| v.iter().all(|c| c.is_finite()))
        .then_some(Polygon {
            plane: index,
            vertices,
            edges,
        })
}

/// The pieces of `planes` to draw, back to front, so that drawing each over
/// the ones before shows every plane where it is nearest the viewer, with
/// planes that intersect cut along the line where they meet.
///
/// Only planes that [draw](Plane::draws) at `scale_factor`, the device
/// pixels per unit of the space the context is drawn into, take part —
/// as content and as cuts through each other; a hidden back facing the
/// viewer, a plane behind the eye, of no size, seen edge on or past `f32`
/// on screen is left out entirely. Of a plane that draws, only what lies
/// behind the eye is cut away, and every piece the ordering cuts it into is
/// kept, however thin: the pieces tile it exactly, meeting along shared
/// edges. Planes in one plane draw in their order in `planes`, which is
/// painting order. The order is exact — there is no depth approximation —
/// and the pieces are convex.
#[must_use]
pub fn order(planes: &[Plane], scale_factor: f32) -> Vec<Fragment> {
    let mut polygons = Vec::with_capacity(planes.len());
    // Only planes that draw enter: one that does not would cut the others
    // along its line for nothing, and could leave them in pieces each too
    // thin to judge on its own.
    for (index, plane) in planes.iter().enumerate() {
        if !plane.is_shown() {
            continue;
        }
        if let Some(polygon) = polygon_of(index, plane).filter(|p| draws(p, scale_factor)) {
            polygons.push(polygon);
        }
    }
    order_polygons(polygons)
        .into_iter()
        .map(|polygon| Fragment {
            plane: polygon.plane,
            polygon: polygon
                .vertices
                .iter()
                .map(|v| Point::new(v[0] as f32, v[1] as f32))
                .collect(),
            edges: polygon.edges,
        })
        .collect()
}

/// Which plane is drawn at `point`, and the point of its box there: the hit
/// test of a 3D rendering context drawn at `scale_factor` device pixels per
/// unit.
///
/// It is [`order`]'s answer, by construction: the plane of the last fragment
/// [`order`] draws over `point` at that scale ([`Fragment::contains`]),
/// whose plane can say where on its box the point is, so hit testing and drawing
/// share one geometry, one depth comparison (the ordering's, in `f64`) and
/// one rule for ties — the later plane in `planes`, as painting order draws
/// it on top. The point of the box comes from that plane's own inverse
/// map. Planes shown only from behind, or behind the eye, are never hit,
/// since they are never drawn.
#[must_use]
pub fn front_most(planes: &[Plane], scale_factor: f32, point: Point) -> Option<(usize, Point)> {
    // The last fragment drawn over the point whose plane can say where on
    // its box the point is; one that cannot is passed over, never the end
    // of the search.
    order(planes, scale_factor)
        .into_iter()
        .rev()
        .filter(|f| f.contains(point))
        .find_map(|f| Some((f.plane, local_point(planes[f.plane].transform, point)?)))
}

/// The point of a plane's box drawn at `point`: its flattened map inverted
/// and applied in `f64`. The fragment it lies in has decided the hit, so no
/// side of the eye is asked again — a point that close to the eye's plane
/// would only ask `f32` rounding — and the ratio does not depend on the
/// inverse's scale or sign. `None` only for a map with no inverse.
#[allow(clippy::many_single_char_names)] // a homography's rows and coordinates
fn local_point(transform: Matrix3d, point: Point) -> Option<Point> {
    let m = transform.to_array().map(f64::from);
    // Rows x, y, w; columns x, y and the translation.
    let h = [m[0], m[4], m[12], m[1], m[5], m[13], m[3], m[7], m[15]];
    let cofactor = |r0: usize, r1: usize, c0: usize, c1: usize| {
        h[r0 * 3 + c0] * h[r1 * 3 + c1] - h[r0 * 3 + c1] * h[r1 * 3 + c0]
    };
    let adjugate = [
        cofactor(1, 2, 1, 2),
        -cofactor(0, 2, 1, 2),
        cofactor(0, 1, 1, 2),
        -cofactor(1, 2, 0, 2),
        cofactor(0, 2, 0, 2),
        -cofactor(0, 1, 0, 2),
        cofactor(1, 2, 0, 1),
        -cofactor(0, 2, 0, 1),
        cofactor(0, 1, 0, 1),
    ];
    let (x, y) = (f64::from(point.x), f64::from(point.y));
    let [u, v, w] =
        [0, 1, 2].map(|r| adjugate[r * 3] * x + adjugate[r * 3 + 1] * y + adjugate[r * 3 + 2]);
    let local = Point::new((u / w) as f32, (v / w) as f32);
    (local.x.is_finite() && local.y.is_finite()).then_some(local)
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)] // points, matrices and their coordinates
mod tests {
    use super::*;
    use iced_core::{Degrees, Size};

    fn card(transform: Matrix3d) -> Plane {
        Plane {
            transform,
            bounds: Rectangle::new(Point::new(-50.0, -50.0), Size::new(100.0, 100.0)),
            backface: BackfaceVisibility::Visible,
        }
    }

    fn contains(polygon: &[Point], p: Point) -> bool {
        let n = polygon.len();
        let mut sign = 0.0_f32;
        for i in 0..n {
            let (a, b) = (polygon[i], polygon[(i + 1) % n]);
            let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
            if cross.abs() < 1e-3 {
                return false;
            }
            if sign == 0.0 {
                sign = cross.signum();
            } else if cross.signum() != sign {
                return false;
            }
        }
        true
    }

    /// Over a grid, the last fragment covering a point is the plane the hit
    /// test finds there: drawing and hit-testing agree.
    fn assert_order_agrees_with_front_most(planes: &[Plane]) {
        let fragments = order(planes, 1.0);
        let mut checked = 0;
        for i in 0..60 {
            for j in 0..60 {
                // Off any grid a split line could fall on exactly.
                let p = Point::new(
                    -90.0 + i as f32 * 3.0 + 0.137,
                    -90.0 + j as f32 * 3.0 + 0.291,
                );
                let drawn = fragments
                    .iter()
                    .rev()
                    .find(|f| contains(&f.polygon, p))
                    .map(|f| f.plane);
                let hit = front_most(planes, 1.0, p).map(|(plane, _)| plane);
                if drawn.is_some() || hit.is_some() {
                    checked += 1;
                }
                // Points within rounding of an edge may fall either way.
                if drawn != hit {
                    let near_edge = fragments.iter().any(|f| {
                        f.polygon.iter().enumerate().any(|(k, a)| {
                            let b = f.polygon[(k + 1) % f.polygon.len()];
                            let (dx, dy) = (b.x - a.x, b.y - a.y);
                            let len = dx.hypot(dy);
                            len > 0.0 && ((p.x - a.x) * dy - (p.y - a.y) * dx).abs() / len < 0.05
                        })
                    });
                    assert!(near_edge, "at {p:?}: drawn {drawn:?}, hit {hit:?}");
                }
            }
        }
        assert!(checked > 100, "the grid covers the planes");
    }

    #[test]
    fn two_crossing_planes_are_cut_where_they_meet() {
        let perspective = Matrix3d::with_perspective(Some(400.0));
        let planes = [
            card(perspective * Matrix3d::with_rotation_y(Degrees(40.0))),
            card(perspective * Matrix3d::with_rotation_y(Degrees(-40.0))),
        ];
        let fragments = order(&planes, 1.0);
        assert_eq!(
            fragments.len(),
            3,
            "one plane split by the other: {fragments:#?}"
        );
        assert!(
            fragments.iter().any(|f| f.edges.contains(&Edge::Split)),
            "the cut is tagged"
        );
        assert_order_agrees_with_front_most(&planes);
    }

    /// Three planes overlapping in a cycle, each partly over the next: no
    /// order of whole planes draws them; split pieces do.
    #[test]
    fn a_cycle_of_three_planes_is_resolved() {
        let perspective = Matrix3d::with_perspective(Some(600.0));
        let planes: Vec<Plane> = (0..3)
            .map(|k| {
                let turn = Matrix3d::with_rotation_z(Degrees(120.0 * k as f32));
                let tilt = Matrix3d::with_rotation_x(Degrees(25.0));
                let shift = Matrix3d::with_translation(30.0, 0.0, 0.0);
                card(perspective * turn * shift * tilt)
            })
            .collect();
        assert!(order(&planes, 1.0).len() > 3);
        assert_order_agrees_with_front_most(&planes);
    }

    /// Review finding 6: far from the origin, two parallel cards half a
    /// pixel apart in depth are still apart: the drawing order and the hit
    /// test agree on the nearer one.
    #[test]
    fn depth_order_does_not_depend_on_screen_translation() {
        for x in [0.0, 1_000.0, 1_000_000.0] {
            let planes = [
                card(Matrix3d::with_translation(x, 0.0, 0.5)),
                card(Matrix3d::with_translation(x, 0.0, 0.0)),
            ];
            let drawn = order(&planes, 1.0).last().map(|f| f.plane);
            let hit = front_most(&planes, 1.0, Point::new(x + 1.0, 1.0)).map(|h| h.0);
            assert_eq!(drawn, Some(0), "at x = {x}: the nearer card is drawn last");
            assert_eq!(hit, Some(0), "at x = {x}");
        }
    }

    /// The ordering's cut at the eye's plane does not depend on the
    /// homogeneous scale of a plane's matrix either.
    #[test]
    fn a_scaled_matrix_orders_like_the_matrix() {
        let m = Matrix3d::with_translation(0.0, 0.0, 10.0);
        let scaled = Matrix3d::new(m.to_array().map(|v| v * 1e-7));
        let planes = [card(Matrix3d::IDENTITY), card(scaled)];
        assert_eq!(order(&planes, 1.0).last().map(|f| f.plane), Some(1));
    }

    /// Review 3, finding 4, in a scene: the plane is drawn where it is hit.
    #[test]
    fn a_sliver_in_front_of_the_eye_is_drawn_where_it_is_hit() {
        let mut m = Matrix3d::IDENTITY.to_array();
        m[3] = -1.0;
        m[15] = 1e-5;
        let planes = [Plane {
            transform: Matrix3d::new(m),
            bounds: Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0)),
            backface: BackfaceVisibility::Visible,
        }];
        let point = Point::new(1.0, 1.0);
        assert_eq!(front_most(&planes, 1.0, point).map(|h| h.0), Some(0));
        assert!(
            order(&planes, 1.0)
                .iter()
                .any(|f| contains(&f.polygon, point)),
            "{:?}",
            order(&planes, 1.0)
        );
    }

    /// Whatever is hit is drawn: over random planes, some partly behind the
    /// eye, a point the hit test finds on a plane lies in a fragment of that
    /// plane (or within rounding of one's edge).
    #[test]
    fn every_hit_lies_in_a_drawn_fragment() {
        let mut seed = 0x2545_f491_u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
        };
        let mut hits = 0;
        for _ in 0..60 {
            let planes: Vec<Plane> = (0..3)
                .map(|_| {
                    let transform = Matrix3d::with_perspective(Some(60.0 + 200.0 * next().abs()))
                        * Matrix3d::with_translation(40.0 * next(), 40.0 * next(), 80.0 * next())
                        * Matrix3d::with_rotation(
                            [next(), next(), next()],
                            Degrees(120.0 * next()),
                        );
                    card(transform)
                })
                .collect();
            let fragments = order(&planes, 1.0);
            for i in 0..30 {
                for j in 0..30 {
                    let p = Point::new(-150.0 + i as f32 * 10.3, -150.0 + j as f32 * 10.3);
                    let Some((plane, _)) = front_most(&planes, 1.0, p) else {
                        continue;
                    };
                    hits += 1;
                    let inside = fragments.iter().filter(|f| f.plane == plane).any(|f| {
                        contains(&f.polygon, p)
                            || f.polygon.iter().enumerate().any(|(k, a)| {
                                let b = f.polygon[(k + 1) % f.polygon.len()];
                                let (dx, dy) = (b.x - a.x, b.y - a.y);
                                let length = dx.hypot(dy);
                                length > 0.0
                                    && ((p.x - a.x) * dy - (p.y - a.y) * dx).abs() / length
                                        < 1e-2 * (1.0 + a.x.abs().max(a.y.abs()) * 1e-4)
                            })
                    });
                    assert!(inside, "{p:?} hits plane {plane} but no fragment of it");
                }
            }
        }
        assert!(hits > 1000, "the planes are hit: {hits}");
    }

    /// Review 4, finding 2, in a scene.
    #[test]
    fn a_sliver_far_from_a_distant_corner_is_drawn_where_it_is_hit() {
        let mut m = Matrix3d::IDENTITY.to_array();
        m[3] = -1.0;
        m[15] = 1e-8;
        let planes = [Plane {
            transform: Matrix3d::new(m),
            bounds: Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0)),
            backface: BackfaceVisibility::Visible,
        }];
        let point = Point::new(1.0, 1.0);
        assert_eq!(front_most(&planes, 1.0, point).map(|h| h.0), Some(0));
        assert!(
            order(&planes, 1.0).iter().any(|f| f.contains(point)),
            "{:?}",
            order(&planes, 1.0)
        );
    }

    /// Review 4, finding 3: depth far from zero is not lost to `f32` — the
    /// hit test agrees with the drawing order.
    #[test]
    fn depth_far_from_zero_orders_and_hits_alike() {
        // Plane 0 at z = 1e8 + x, plane 1 at z = 1e8.
        let mut tilted = Matrix3d::with_translation(0.0, 0.0, 1e8).to_array();
        tilted[2] = 1.0;
        let planes = [
            card(Matrix3d::new(tilted)),
            card(Matrix3d::with_translation(0.0, 0.0, 1e8)),
        ];
        let point = Point::new(1.0, 1.0);
        let drawn = order(&planes, 1.0)
            .iter()
            .rev()
            .find(|f| f.contains(point))
            .map(|f| f.plane);
        assert_eq!(drawn, Some(0));
        assert_eq!(front_most(&planes, 1.0, point).map(|h| h.0), drawn);
    }

    /// The hit test is the drawing order: for random scenes — planes turned,
    /// tilted, partly behind the eye, and slivers in front of it whose `w`
    /// spans from 1e-8 to 1e8 against corners deep behind it — the plane
    /// `front_most` finds at a point is the plane of the last fragment
    /// `order` draws over it, and every hit lies in a fragment of its plane.
    #[test]
    fn the_hit_test_is_the_last_fragment_drawn() {
        let mut seed = 0x6c07_8965_u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
        };
        let sliver = |near: f32| {
            let mut m = Matrix3d::IDENTITY.to_array();
            m[3] = -1.0;
            m[15] = near;
            Plane {
                transform: Matrix3d::new(m),
                bounds: Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0)),
                backface: BackfaceVisibility::Visible,
            }
        };
        let mut hits = 0;
        for scene in 0..40 {
            let near = 10_f32.powi((scene % 17) - 8);
            let mut planes: Vec<Plane> = (0..2)
                .map(|_| {
                    card(
                        Matrix3d::with_perspective(Some(60.0 + 200.0 * next().abs()))
                            * Matrix3d::with_translation(
                                40.0 * next(),
                                40.0 * next(),
                                80.0 * next(),
                            )
                            * Matrix3d::with_rotation(
                                [next(), next(), next()],
                                Degrees(120.0 * next()),
                            ),
                    )
                })
                .collect();
            planes.push(sliver(near));
            // An edge-on plane, and one whose corners overflow `f32` on
            // screen: neither the first nor the overflowing pieces of the
            // second may take part in a hit.
            planes.push(edge_on());
            planes.push(card(Matrix3d::with_scale(1e38, 1.0, 1.0)));
            let fragments = order(&planes, 1.0);
            // A grid, and points the sliver itself puts on screen.
            let mut points: Vec<Point> = (0..900)
                .map(|n| {
                    Point::new(
                        -150.0 + (n % 30) as f32 * 10.3,
                        -150.0 + (n / 30) as f32 * 10.3,
                    )
                })
                .collect();
            points.extend((0..20).map(|n| Point::new(-50.0 + n as f32 * 13.7, 0.0)));
            let h = planes[2].transform.flatten();
            // The visible part of the sliver's box: `x < near`, within the box.
            let visible = near.min(100.0);
            for u in [0.1_f32, 0.5, 0.9] {
                for v in [1.0_f32, 50.0, 99.0] {
                    if let Some(p) = h.map_point(Point::new(visible * u, v)) {
                        points.push(p);
                    }
                }
            }
            for p in points {
                let drawn = fragments
                    .iter()
                    .rev()
                    .find(|f| f.contains(p))
                    .map(|f| f.plane);
                let hit = front_most(&planes, 1.0, p).map(|h| h.0);
                assert_eq!(hit, drawn, "scene {scene}, {p:?}");
                // The edge-on plane and the overflowing one never draw, so
                // are never hit.
                assert!(hit != Some(3) && hit != Some(4), "scene {scene}, {p:?}");
                if let Some(plane) = hit {
                    hits += 1;
                    assert!(fragments.iter().any(|f| f.plane == plane && f.contains(p)));
                }
            }
            // The sliver is drawn where it is seen — when it is large enough
            // to be drawn at all (a far eye shrinks it below `THINNEST`).
            let extent = h.bounds_of(planes[2].bounds);
            let seen = extent.width.min(extent.height) >= 1.0;
            if let Some(p) = h
                .map_point(Point::new(visible * 0.5, 50.0))
                .filter(|_| seen)
            {
                assert!(
                    fragments.iter().any(|f| f.plane == 2 && f.contains(p)),
                    "scene {scene}: the sliver at w = {near} is not drawn at {p:?}"
                );
            }
        }
        assert!(hits > 1000, "{hits}");
    }

    /// An exactly edge-on plane: its box `(x, y)` goes to `(x, 0, y)`, a
    /// segment on screen from `(0, 0)` to `(100, 0)`, nearer the viewer than
    /// whatever is behind it.
    fn edge_on() -> Plane {
        Plane {
            transform: Matrix3d::new([
                1.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 20.0, 1.0,
            ]),
            bounds: Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0)),
            backface: BackfaceVisibility::Visible,
        }
    }

    /// Review 5, finding 1: a fragment with no area — an edge-on plane — is
    /// never hit, so the plane behind it is, even on its line.
    #[test]
    fn a_plane_seen_edge_on_does_not_block_the_one_behind() {
        let background = card(Matrix3d::with_translation(500.0, 0.0, -10.0));
        let planes = [background, edge_on()];
        assert_eq!(
            front_most(&planes, 1.0, Point::new(500.0, 0.0)).map(|h| h.0),
            Some(0)
        );
        assert_eq!(
            front_most(&planes, 1.0, Point::new(50.0, 0.0)).map(|h| h.0),
            None
        );
    }

    /// The visibility cutoff is a sixty-fourth of a *device* pixel: a strip
    /// 0.006 of a unit thick (measured as 0.012, twice the area over the
    /// diameter) is thinner than that at one device pixel per unit, and
    /// thicker at two — so the same scene drops it at scale 1 and draws and
    /// hits it at scale 2.
    #[test]
    fn a_sliver_is_judged_by_its_thickness_in_device_pixels() {
        let strip = Plane {
            transform: Matrix3d::IDENTITY,
            bounds: Rectangle::new(Point::ORIGIN, Size::new(100.0, 0.006)),
            backface: BackfaceVisibility::Visible,
        };
        let planes = [strip];
        let on_it = Point::new(50.0, 0.003);
        const { assert!(1.0 * 0.012 < THINNEST && 2.0 * 0.012 >= THINNEST) };

        assert_eq!(order(&planes, 1.0), Vec::<Fragment>::new());
        assert_eq!(front_most(&planes, 1.0, on_it), None);

        let fragments = order(&planes, 2.0);
        assert_eq!(fragments.len(), 1);
        assert!(strip.draws(2.0) && !strip.draws(1.0));
        assert_eq!(front_most(&planes, 2.0, on_it).map(|h| h.0), Some(0));
    }

    /// A plane seen exactly edge on, standing at `x` across the screen's
    /// `y` from 0 to 100: its box's `u` goes into depth.
    fn edge_on_at(x: f32) -> Plane {
        Plane {
            transform: Matrix3d::new([
                0.0, 0.0, 1.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                1.0, 0.0, 0.0, 0.0, //
                x, 0.0, 0.0, 1.0,
            ]),
            bounds: Rectangle::new(Point::new(-50.0, 0.0), Size::new(100.0, 100.0)),
            backface: BackfaceVisibility::Visible,
        }
    }

    /// Review 6: planes that draw nothing must not cut what does. 199
    /// edge-on planes at `x = i / 200`, then a 1×100 card: the card alone is
    /// one fragment, and stays whole with the edge-on planes before it.
    #[test]
    fn invisible_planes_do_not_erase_a_visible_one() {
        let card = Plane {
            transform: Matrix3d::IDENTITY,
            bounds: Rectangle::new(Point::ORIGIN, Size::new(1.0, 100.0)),
            backface: BackfaceVisibility::Visible,
        };
        assert_eq!(order(&[card], 1.0).len(), 1);
        let mut planes: Vec<Plane> = (1..200).map(|i| edge_on_at(i as f32 / 200.0)).collect();
        planes.push(card);
        let fragments = order(&planes, 1.0);
        assert_eq!(fragments.len(), 1, "{fragments:?}");
        assert_eq!(fragments[0].plane, 199);
        assert_eq!(
            front_most(&planes, 1.0, Point::new(0.5, 50.0)).map(|h| h.0),
            Some(199)
        );
    }

    /// Twice the signed area of a polygon given by `x, y` pairs, in `f64`.
    fn twice_area(points: impl Iterator<Item = (f64, f64)>) -> f64 {
        let points: Vec<(f64, f64)> = points.collect();
        let n = points.len();
        (0..n)
            .map(|i| {
                let ((ax, ay), (bx, by)) = (points[i], points[(i + 1) % n]);
                ax * by - bx * ay
            })
            .sum()
    }

    /// Review 6, the invariant: planes that cannot draw — edge on, behind
    /// the eye, of no size, a hidden back facing the viewer, past `f32` on
    /// screen — never enter the ordering, as cutters or as content. Mixed
    /// into random scenes anywhere in painting order, they change neither
    /// `order`'s fragments nor `front_most`'s answers; and the fragments of
    /// each plane that draws tile exactly its projected, clipped polygon,
    /// however thin the pieces its splits leave.
    #[test]
    fn planes_that_draw_nothing_change_nothing() {
        let mut seed = 0x2545_f491_u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
        };
        for scene in 0..40 {
            let drawn: Vec<Plane> = (0..3)
                .map(|_| {
                    card(
                        Matrix3d::with_perspective(Some(60.0 + 200.0 * next().abs()))
                            * Matrix3d::with_translation(
                                40.0 * next(),
                                40.0 * next(),
                                80.0 * next(),
                            )
                            * Matrix3d::with_rotation(
                                [next(), next(), next()],
                                Degrees(120.0 * next()),
                            ),
                    )
                })
                .collect();
            let mut behind = Matrix3d::IDENTITY.to_array();
            behind[15] = -1.0;
            let mut nothing: Vec<Plane> = (0..12)
                .map(|_| {
                    // Turned in the screen's plane and moved, still edge on.
                    Matrix3d::with_translation(60.0 * next(), 60.0 * next(), 60.0 * next())
                        * Matrix3d::with_rotation_z(Degrees(180.0 * next()))
                        * edge_on_at(0.0).transform
                })
                .map(|transform| Plane {
                    transform,
                    ..edge_on_at(0.0)
                })
                .collect();
            nothing.push(card(Matrix3d::new(behind)));
            nothing.push(Plane {
                bounds: Rectangle::new(Point::ORIGIN, Size::new(0.0, 80.0)),
                ..card(Matrix3d::IDENTITY)
            });
            nothing.push(Plane {
                backface: BackfaceVisibility::Hidden,
                ..card(Matrix3d::with_rotation_y(Degrees(180.0)))
            });
            nothing.push(card(Matrix3d::with_scale(1e38, 1.0, 1.0)));
            assert!(nothing.iter().all(|plane| !plane.draws(1.0)));

            // Everything: the planes that draw, in their painting order, with
            // the rest scattered before, between and after them.
            let (mut planes, mut at) = (Vec::new(), Vec::new());
            let mut rest = nothing.iter();
            for plane in &drawn {
                let before = ((next() + 1.0) * 3.0) as usize;
                planes.extend(rest.by_ref().take(before).copied());
                at.push(planes.len());
                planes.push(*plane);
            }
            planes.extend(rest.copied());

            let alone = order(&drawn, 1.0);
            let mixed: Vec<Fragment> = order(&planes, 1.0)
                .into_iter()
                .map(|f| Fragment {
                    plane: at
                        .iter()
                        .position(|i| *i == f.plane)
                        .expect("a plane that draws"),
                    ..f
                })
                .collect();
            assert_eq!(mixed, alone, "scene {scene}");

            for (index, plane) in drawn.iter().enumerate() {
                let expected = if plane.draws(1.0) {
                    polygon_of(index, plane).map_or(0.0, |p| {
                        twice_area(p.vertices.iter().map(|v| (v[0], v[1]))).abs()
                    })
                } else {
                    0.0
                };
                let tiled: f64 = alone
                    .iter()
                    .filter(|f| f.plane == index)
                    .map(|f| {
                        twice_area(f.polygon.iter().map(|p| (f64::from(p.x), f64::from(p.y)))).abs()
                    })
                    .sum();
                assert!(
                    (tiled - expected).abs() <= 1e-4 * expected + 0.05,
                    "scene {scene}, plane {index}: {tiled} tiled of {expected}"
                );
            }

            for n in 0..900 {
                let p = Point::new(
                    -150.0 + (n % 30) as f32 * 10.3,
                    -150.0 + (n / 30) as f32 * 10.3,
                );
                let hit = front_most(&planes, 1.0, p)
                    .map(|(plane, _)| at.iter().position(|i| *i == plane));
                let hit_alone = front_most(&drawn, 1.0, p).map(|(plane, _)| Some(plane));
                assert_eq!(hit, hit_alone, "scene {scene}, {p:?}");
            }
        }
    }

    #[test]
    fn long_parallel_stacks_keep_depth_and_tie_order_on_a_small_stack() {
        std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(|| {
                const N: usize = 8_192;
                for reversed in [false, true] {
                    let depth = |i: usize| (if reversed { N - 1 - i } else { i }) / 2;
                    // Tilted cards overlap in their z ranges as well as on screen.
                    let tilt = Matrix3d::with_rotation_y(Degrees(25.0));
                    let planes: Vec<_> = (0..N)
                        .map(|i| card(Matrix3d::with_translation(0.0, 0.0, depth(i) as f32) * tilt))
                        .collect();
                    let fragments = order(&planes, 1.0);
                    let mut expected: Vec<_> = (0..N).collect();
                    expected.sort_by_key(|&i| depth(i));
                    assert!(fragments.iter().map(|f| f.plane).eq(expected));
                    assert!(fragments.iter().all(|f| f.edges == [Edge::Original; 4]));
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn coplanar_planes_keep_painting_order() {
        let planes = [
            card(Matrix3d::IDENTITY),
            card(Matrix3d::with_translation(20.0, 0.0, 0.0)),
        ];
        let fragments = order(&planes, 1.0);
        assert_eq!(
            fragments.iter().map(|f| f.plane).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(
            front_most(&planes, 1.0, Point::new(10.0, 0.0)).map(|h| h.0),
            Some(1)
        );
    }

    #[test]
    fn a_plane_in_front_is_drawn_last_whatever_its_index() {
        let planes = [
            card(Matrix3d::with_translation(0.0, 0.0, 30.0)),
            card(Matrix3d::IDENTITY),
        ];
        let fragments = order(&planes, 1.0);
        assert_eq!(fragments.last().map(|f| f.plane), Some(0));
        assert_eq!(
            front_most(&planes, 1.0, Point::ORIGIN).map(|h| h.0),
            Some(0)
        );
    }

    #[test]
    fn a_hidden_back_face_is_neither_drawn_nor_hit() {
        let mut back = card(Matrix3d::with_rotation_y(Degrees(180.0)));
        back.backface = BackfaceVisibility::Hidden;
        let front = card(Matrix3d::with_translation(0.0, 0.0, -10.0));
        let planes = [front, back];
        assert!(order(&planes, 1.0).iter().all(|f| f.plane == 0));
        assert_eq!(
            front_most(&planes, 1.0, Point::ORIGIN).map(|h| h.0),
            Some(0)
        );
        // Shown, the same back face wins the hit: it is nearer.
        let shown = [front, card(Matrix3d::with_rotation_y(Degrees(180.0)))];
        assert_eq!(front_most(&shown, 1.0, Point::ORIGIN).map(|h| h.0), Some(1));
    }

    #[test]
    fn the_part_behind_the_eye_is_left_out_and_tagged() {
        // CSS Transforms 2 §4.2's example: a 200×100 box whose right edge
        // swings to z ≈ 70.7, past a 50 px perspective.
        let planes = [Plane {
            bounds: Rectangle::new(Point::new(-100.0, -50.0), Size::new(200.0, 100.0)),
            ..card(
                Matrix3d::with_perspective(Some(50.0)) * Matrix3d::with_rotation_y(Degrees(-45.0)),
            )
        }];
        let fragments = order(&planes, 1.0);
        assert_eq!(fragments.len(), 1);
        assert!(fragments[0].edges.contains(&Edge::Near));
        let behind = [card(
            Matrix3d::with_perspective(Some(50.0)) * Matrix3d::with_translation(0.0, 0.0, 100.0),
        )];
        assert_eq!(order(&behind, 1.0), Vec::<Fragment>::new());
        assert_eq!(front_most(&behind, 1.0, Point::ORIGIN), None);
    }

    /// Splitting never leaves a crack: the pieces of one plane share their
    /// cut vertices exactly.
    #[test]
    fn the_pieces_of_a_plane_share_their_cut_exactly() {
        let planes = [
            card(Matrix3d::with_rotation_x(Degrees(60.0))),
            card(Matrix3d::IDENTITY),
        ];
        let fragments = order(&planes, 1.0);
        // The first plane inserted is the one the other is cut by.
        let pieces: Vec<&Fragment> = fragments.iter().filter(|f| f.plane == 1).collect();
        assert_eq!(pieces.len(), 2, "{fragments:#?}");
        let cut = |f: &Fragment| -> Vec<Point> {
            (0..f.polygon.len())
                .filter(|&i| f.edges[i] == Edge::Split)
                .flat_map(|i| [f.polygon[i], f.polygon[(i + 1) % f.polygon.len()]])
                .collect()
        };
        let (a, b) = (cut(pieces[0]), cut(pieces[1]));
        assert_eq!(a.len(), 2);
        assert!(a.iter().all(|p| b.contains(p)), "{a:?} vs {b:?}");
    }

    #[test]
    fn extreme_planes_never_yield_non_finite_fragments() {
        for transform in [
            Matrix3d::with_scale(1e20, 1e20, 1.0),
            Matrix3d::with_perspective(Some(1.0)) * Matrix3d::with_translation(0.0, 0.0, 0.999_999),
            Matrix3d::with_scale(0.0, 1.0, 1.0),
            Matrix3d::new([f32::NAN; 16]),
        ] {
            let planes = [card(transform), card(Matrix3d::IDENTITY)];
            for f in order(&planes, 1.0) {
                assert!(
                    f.polygon.iter().all(|p| p.x.is_finite() && p.y.is_finite()),
                    "{transform:?}: {f:?}"
                );
            }
            let _ = front_most(&planes, 1.0, Point::ORIGIN);
        }
    }
}
