//! A 3D rendering context's geometry: which part of which plane is drawn in
//! what order, and which plane a point is over. Backend-free, so a host
//! that draws through something else still hit-tests what is drawn.

use iced_core::{Point, Rectangle};

use super::homography::clip_near_quad;
use super::matrix3d::Matrix3d;

/// CSS `backface-visibility`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BackfaceVisibility {
    /// The back of the box is drawn, mirrored: CSS's default.
    #[default]
    Visible,
    /// The box is not drawn, nor hit, while its back faces the viewer
    /// (when [`Matrix3d::is_front_facing`] is `false`).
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
        self.backface == BackfaceVisibility::Visible || self.transform.is_front_facing()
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
    /// The threshold is a heuristic, not a coverage computation: a plane
    /// thinner than [`THINNEST`] covers less than a sixty-fourth of any pixel
    /// it crosses (four levels of an 8-bit store at most), and is left out
    /// of drawing, cutting and hit testing alike so the three agree.
    ///
    /// A `scale_factor` that is not positive and finite counts as one.
    #[must_use]
    pub fn draws(&self, scale_factor: f32) -> bool {
        self.is_shown()
            && clip_plane(self)
                .is_some_and(|clipped| draws_vertices(clipped.vertices(), scale_factor))
    }
}

/// Whether a plane's projected, clipped vertices draw at `scale_factor`:
/// see [`Plane::draws`].
fn draws_vertices(vertices: &[[f64; 3]], scale_factor: f32) -> bool {
    let scale = if scale_factor > 0.0 && scale_factor.is_finite() {
        f64::from(scale_factor)
    } else {
        1.0
    };
    // As drawn: the fragments' points are `f32`.
    let on_screen = vertices
        .iter()
        .all(|v| (v[0] as f32).is_finite() && (v[1] as f32).is_finite());
    on_screen && thickness(vertices).is_some_and(|thickness| thickness * scale >= THINNEST)
}

/// How thin a polygon given by its post-projective vertices is in screen
/// `(x, y)`: twice its area over its diameter (the greatest distance between
/// two vertices). For a convex polygon of width `w` (its narrowest extent)
/// this lies between `w` and `2w`, since its area lies between `w·D/2` and
/// `w·D`. `None` when a vertex is not finite or there are fewer than three.
fn thickness(vertices: &[[f64; 3]]) -> Option<f64> {
    let n = vertices.len();
    if n < 3
        || !vertices
            .iter()
            .all(|v| v[0].is_finite() && v[1].is_finite())
    {
        return None;
    }
    let (x0, y0) = (vertices[0][0], vertices[0][1]);
    let (mut twice_area, mut diameter) = (0.0_f64, 0.0_f64);
    for i in 0..n {
        let (ax, ay) = (vertices[i][0], vertices[i][1]);
        if i > 0 && i + 1 < n {
            let (bx, by) = (vertices[i + 1][0], vertices[i + 1][1]);
            twice_area += (ax - x0) * (by - y0) - (bx - x0) * (ay - y0);
        }
        for c in &vertices[i + 1..] {
            diameter = diameter.max((c[0] - ax).hypot(c[1] - ay));
        }
    }
    Some(if diameter > 0.0 {
        twice_area.abs() / diameter
    } else {
        0.0
    })
}

/// Allocation-free `O(n)` containment test in `f64` for a convex screen-space
/// polygon, edges included: rejects non-finite points or vertices and
/// zero-area polygons without allocating.
fn polygon_contains(polygon: &[Point], point: Point) -> bool {
    if !(point.x.is_finite() && point.y.is_finite()) {
        return false;
    }
    let n = polygon.len();
    if n < 3 {
        return false;
    }
    let (x0, y0) = (f64::from(polygon[0].x), f64::from(polygon[0].y));
    if !(x0.is_finite() && y0.is_finite()) {
        return false;
    }
    let (px, py) = (f64::from(point.x), f64::from(point.y));
    let mut twice_area = 0.0_f64;
    let (mut positive, mut negative) = (false, false);
    let (mut ax, mut ay) = (x0, y0);
    for i in 0..n {
        let next = polygon[(i + 1) % n];
        let (bx, by) = (f64::from(next.x), f64::from(next.y));
        if !(bx.is_finite() && by.is_finite()) {
            return false;
        }
        if i > 0 && i + 1 < n {
            twice_area += (ax - x0) * (by - y0) - (bx - x0) * (ay - y0);
        }
        let cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
        positive |= cross > 0.0;
        negative |= cross < 0.0;
        if positive && negative {
            return false;
        }
        (ax, ay) = (bx, by);
    }
    twice_area != 0.0 && twice_area.is_finite()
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
        polygon_contains(&self.polygon, point)
    }
}

/// How thin a plane may be, in device pixels, before it draws nothing and
/// is never hit: a sixty-fourth of one, the tolerance the composites'
/// decisions use. [`Plane::draws`] measures a whole plane against it at the
/// device scale [`order`] and [`front_most`] are given; the pieces the
/// ordering cuts a plane into are never measured.
pub const THINNEST: f64 = 1.0 / 64.0;

/// The pieces a [`Budget`] allows by default: what one frame of a 3D
/// rendering context may cut its planes into. Every piece is drawn on its
/// own, so this is sized for the frame time of drawing them, not of
/// cutting them.
pub const MAX_FRAGMENTS: usize = 4_096;

/// Maximum evenly spaced candidate splitters evaluated per `BSP` node.
const MAX_SPLITTER_CANDIDATES: usize = 12;

/// A plane's near-clipped polygon in post-projective space, stored inline
/// without heap allocation.
struct ClippedQuad {
    vertices: [[f64; 3]; 8],
    edges: [Edge; 8],
    len: usize,
}

impl ClippedQuad {
    fn vertices(&self) -> &[[f64; 3]] {
        &self.vertices[..self.len]
    }

    fn into_polygon(self, plane: usize) -> Polygon {
        Polygon {
            plane,
            vertices: self.vertices[..self.len].to_vec(),
            edges: self.edges[..self.len].to_vec(),
        }
    }
}

/// A convex polygon in post-projective space, where the eye is at infinity
/// along `+z`: what [`order_pieces`] places and cuts. [`order`] orders the
/// pieces of whole planes; a caller with its own pieces (a renderer
/// re-ordering what one plane holds, say) orders them with the same code.
pub trait Piece: Sized {
    /// The corners, in order around the polygon.
    fn vertices(&self) -> &[[f64; 3]];

    /// The kind of each edge: edge `i` runs from vertex `i` to the next.
    fn edges(&self) -> &[Edge];

    /// This piece cut down to `vertices` and `edges`, keeping all else.
    #[must_use]
    fn cut(&self, vertices: Vec<[f64; 3]>, edges: Vec<Edge>) -> Self;

    /// Its place in painting order: what decides among pieces in one plane.
    fn painting_order(&self) -> usize;

    /// The plane it lies in. By default Newell's plane of its vertices; a
    /// piece that knows its plane exactly says so.
    fn plane(&self) -> Option<Splitter> {
        Splitter::of_vertices(self.vertices())
    }

    /// A class of pieces known to lie in one plane, which are then never
    /// cut by each other however rounding falls; `None` for none.
    fn coplanar_class(&self) -> Option<usize> {
        None
    }
}

/// A polygon cut from one of [`order`]'s planes.
#[derive(Debug, Clone)]
struct Polygon {
    plane: usize,
    vertices: Vec<[f64; 3]>,
    edges: Vec<Edge>,
}

impl Piece for Polygon {
    fn vertices(&self) -> &[[f64; 3]] {
        &self.vertices
    }

    fn edges(&self) -> &[Edge] {
        &self.edges
    }

    fn cut(&self, vertices: Vec<[f64; 3]>, edges: Vec<Edge>) -> Self {
        Self {
            plane: self.plane,
            vertices,
            edges,
        }
    }

    fn painting_order(&self) -> usize {
        self.plane
    }
}

/// A plane in post-projective space: `normal · (p − centre)`, the normal
/// of unit length, so the value is a distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Splitter {
    /// The unit normal.
    pub normal: [f64; 3],
    /// A point of the plane.
    pub centre: [f64; 3],
}

impl Splitter {
    /// Newell's normal, robust for any convex polygon, taken about the
    /// polygon's own centre so its rounding scales with the polygon's size,
    /// not with where it is; `None` for a polygon with no area in 3D.
    #[cfg(test)]
    fn of(polygon: &Polygon) -> Option<Self> {
        Self::of_vertices(&polygon.vertices)
    }

    /// Newell's plane of the convex polygon `v`; `None` for one with no area
    /// in 3D.
    #[must_use]
    pub fn of_vertices(v: &[[f64; 3]]) -> Option<Self> {
        if v.len() < 3 {
            return None;
        }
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
    #[must_use]
    pub fn distance(&self, p: [f64; 3]) -> (f64, f64) {
        let mut distance = 0.0;
        let mut scale = 0.0;
        for ((coordinate, centre), normal) in p.iter().zip(self.centre).zip(self.normal) {
            let away = coordinate - centre;
            distance += normal * away;
            scale += normal.abs() * (coordinate.abs() + centre.abs() + away.abs());
        }
        (distance, 16.0 * f64::EPSILON * scale)
    }
}

/// Which side of a splitter a piece falls on, without allocating or
/// splitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PolygonSide {
    Coplanar,
    Front,
    Back,
    Spanning,
}

/// The splitter a batch is cut by: its plane, and the coplanar class of the
/// piece it came from.
#[derive(Debug, Clone, Copy)]
struct Cutter {
    splitter: Splitter,
    class: Option<usize>,
}

fn classify_side<P: Piece>(cutter: &Cutter, piece: &P) -> PolygonSide {
    if cutter.class.is_some() && piece.coplanar_class() == cutter.class {
        return PolygonSide::Coplanar;
    }
    let (mut front, mut back) = (false, false);
    for p in piece.vertices() {
        let (d, tolerance) = cutter.splitter.distance(*p);
        front |= d > tolerance;
        back |= d < -tolerance;
        if front && back {
            return PolygonSide::Spanning;
        }
    }
    match (front, back) {
        (false, false) => PolygonSide::Coplanar,
        (true, false) => PolygonSide::Front,
        (false, true) => PolygonSide::Back,
        (true, true) => PolygonSide::Spanning,
    }
}

/// Where a piece lies against a splitter.
enum Side<P> {
    Front(P),
    Back(P),
    Coplanar(P),
    Spanning(P, P),
}

fn classify<P: Piece>(cutter: &Cutter, piece: P) -> Side<P> {
    match classify_side(cutter, &piece) {
        PolygonSide::Coplanar => Side::Coplanar(piece),
        PolygonSide::Front => Side::Front(piece),
        PolygonSide::Back => Side::Back(piece),
        PolygonSide::Spanning => {
            let distances: Vec<(f64, f64)> = piece
                .vertices()
                .iter()
                .map(|p| cutter.splitter.distance(*p))
                .collect();
            let (f, b) = split(&piece, &distances);
            match (f.vertices().len() >= 3, b.vertices().len() >= 3) {
                (true, true) => Side::Spanning(f, b),
                (true, false) => Side::Front(f),
                (false, true) => Side::Back(b),
                (false, false) => Side::Coplanar(piece),
            }
        }
    }
}

/// Appends `(vertex, edge)`, collapsing a zero-length duplicate against the
/// previous vertex while preserving the real outgoing edge tag.
fn push_vertex(vertices: &mut Vec<[f64; 3]>, edges: &mut Vec<Edge>, vertex: [f64; 3], edge: Edge) {
    if vertices.last() == Some(&vertex) {
        if let Some(last_edge) = edges.last_mut() {
            *last_edge = edge;
        }
    } else {
        vertices.push(vertex);
        edges.push(edge);
    }
}

/// Interpolates where segment `(a, b)` with opposite-sign distances `(da, db)`
/// crosses zero, starting from the endpoint nearer the plane so cancellation
/// near `t ≈ 1` never loses digits and large distances cannot overflow.
fn interpolate_cut(a: [f64; 3], b: [f64; 3], da: f64, db: f64) -> [f64; 3] {
    let (nearer, farther, dn, df) = if da.abs() <= db.abs() {
        (a, b, da, db)
    } else {
        (b, a, db, da)
    };
    let r = -dn / df;
    let t = r / (1.0 + r);
    if !t.is_finite() {
        return nearer;
    }
    let mut cut = [0.0; 3];
    for k in 0..3 {
        let diff = farther[k] - nearer[k];
        let coord = if diff.is_finite() {
            nearer[k] + diff * t
        } else {
            nearer[k] * (1.0 - t) + farther[k] * t
        };
        if !coord.is_finite() {
            return nearer;
        }
        cut[k] = coord;
    }
    cut
}

/// Cuts `piece` along the plane its vertices are `distances` from (each
/// with the tolerance it counts as on the plane within): the front piece and
/// the back piece, the cut tagged [`Edge::Split`] on both, with the very
/// same new vertices in each.
#[allow(clippy::many_single_char_names)] // indices and endpoints of an edge
fn split<P: Piece>(piece: &P, distances: &[(f64, f64)]) -> (P, P) {
    let (vertices, edges) = (piece.vertices(), piece.edges());
    let n = vertices.len();
    let (mut fv, mut fe) = (Vec::with_capacity(n + 1), Vec::with_capacity(n + 1));
    let (mut bv, mut be) = (Vec::with_capacity(n + 1), Vec::with_capacity(n + 1));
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
        let (a, b) = (vertices[i], vertices[j]);
        let (sa, sb) = (side(distances[i]), side(distances[j]));
        let edge = edges[i];
        if sa >= 0 {
            let tag = if sa == 0 && sb < 0 { Edge::Split } else { edge };
            push_vertex(&mut fv, &mut fe, a, tag);
        }
        if sa <= 0 {
            let tag = if sa == 0 && sb > 0 { Edge::Split } else { edge };
            push_vertex(&mut bv, &mut be, a, tag);
        }
        if sa * sb < 0 {
            let cut = interpolate_cut(a, b, distances[i].0, distances[j].0);
            // The new vertex starts the rest of edge `i` on the far side
            // and closes the cut on the near one.
            if sa > 0 {
                push_vertex(&mut fv, &mut fe, cut, Edge::Split);
                push_vertex(&mut bv, &mut be, cut, edge);
            } else {
                push_vertex(&mut bv, &mut be, cut, Edge::Split);
                push_vertex(&mut fv, &mut fe, cut, edge);
            }
        }
    }
    for (vertices, edges) in [(&mut fv, &mut fe), (&mut bv, &mut be)] {
        while vertices.len() > 1 && vertices.last() == vertices.first() {
            vertices.pop();
            edges.pop();
        }
    }
    (piece.cut(fv, fe), piece.cut(bv, be))
}

#[derive(Debug, Clone, Copy)]
struct Aabb2d {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl Aabb2d {
    fn of(vertices: &[[f64; 3]]) -> Self {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for v in vertices {
            min_x = min_x.min(v[0]);
            max_x = max_x.max(v[0]);
            min_y = min_y.min(v[1]);
            max_y = max_y.max(v[1]);
        }
        Self {
            min_x,
            max_x,
            min_y,
            max_y,
        }
    }

    fn overlaps(&self, other: &Self) -> bool {
        self.min_x < other.max_x
            && other.min_x < self.max_x
            && self.min_y < other.max_y
            && other.min_y < self.max_y
    }

    fn contains(&self, other: &Self) -> bool {
        self.min_x <= other.min_x
            && self.max_x >= other.max_x
            && self.min_y <= other.min_y
            && self.max_y >= other.max_y
    }
}

struct DisjointSet {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let (mut ra, mut rb) = (self.find(a), self.find(b));
        if ra == rb {
            return;
        }
        if self.size[ra] < self.size[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra;
        self.size[ra] += self.size[rb];
    }
}

/// Partitions `pieces` into connected components by 2D screen-space `AABB`
/// overlap, ordering components by their earliest input index and preserving
/// painting order within each component. Disjoint screen regions can never
/// occlude or split each other.
fn connected_components<P: Piece>(pieces: Vec<P>) -> Vec<Vec<P>> {
    let n = pieces.len();
    if n <= 1 {
        return if n == 0 { Vec::new() } else { vec![pieces] };
    }
    let aabbs: Vec<Aabb2d> = pieces.iter().map(|p| Aabb2d::of(p.vertices())).collect();
    let mut by_x: Vec<usize> = (0..n).collect();
    by_x.sort_unstable_by(|&a, &b| {
        aabbs[a]
            .min_x
            .total_cmp(&aabbs[b].min_x)
            .then_with(|| aabbs[b].max_x.total_cmp(&aabbs[a].max_x))
    });
    let mut dsu = DisjointSet::new(n);
    let mut active: Vec<(usize, Aabb2d)> = Vec::new();
    for i in by_x {
        let aabb = aabbs[i];
        active.retain(|(_, b)| b.max_x > aabb.min_x);
        let mut covered = false;
        for &(j, b) in &active {
            if b.contains(&aabb) {
                dsu.union(i, j);
                covered = true;
                break;
            }
            if b.overlaps(&aabb) {
                dsu.union(i, j);
            }
        }
        if !covered {
            active.push((i, aabb));
        }
    }
    let mut slot = vec![usize::MAX; n];
    let mut components: Vec<Vec<P>> = Vec::new();
    for (i, piece) in pieces.into_iter().enumerate() {
        let root = dsu.find(i);
        let comp = if slot[root] == usize::MAX {
            slot[root] = components.len();
            components.push(Vec::new());
            components.len() - 1
        } else {
            slot[root]
        };
        components[comp].push(piece);
    }
    components
}

/// Chooses a splitter from a bounded evenly spaced sample (always testing the
/// middle element first) minimising split count and breaking ties by balance
/// `|front − back|`. Returns `(pivot, cutter, split_count)`.
fn select_splitter<P: Piece>(pieces: &[P]) -> Option<(usize, Cutter, usize)> {
    let m = pieces.len();
    let mid = (m - 1) / 2;
    let mut candidates = [0_usize; MAX_SPLITTER_CANDIDATES];
    let mut count = 0;
    let mut add = |idx: usize| {
        if count < candidates.len() && !candidates[..count].contains(&idx) {
            candidates[count] = idx;
            count += 1;
        }
    };
    add(mid);
    if m <= MAX_SPLITTER_CANDIDATES {
        for i in 0..m {
            add(i);
        }
    } else {
        let samples = MAX_SPLITTER_CANDIDATES - 1;
        for s in 0..samples {
            add(s * (m - 1) / (samples - 1));
        }
    }
    let cutter = |piece: &P| {
        piece.plane().map(|splitter| Cutter {
            splitter,
            class: piece.coplanar_class(),
        })
    };

    let good_balance = (m / 8).max(1);
    let mut best: Option<(usize, Cutter, usize, usize)> = None;
    for &idx in &candidates[..count] {
        let Some(cutter) = cutter(&pieces[idx]) else {
            continue;
        };
        let (mut splits, mut front, mut back) = (0_usize, 0_usize, 0_usize);
        let mut aborted = false;
        for (i, piece) in pieces.iter().enumerate() {
            if i == idx {
                continue;
            }
            match classify_side(&cutter, piece) {
                PolygonSide::Coplanar => {}
                PolygonSide::Front => front += 1,
                PolygonSide::Back => back += 1,
                PolygonSide::Spanning => {
                    splits += 1;
                    front += 1;
                    back += 1;
                    if best.is_some_and(|(_, _, best_splits, _)| splits > best_splits) {
                        aborted = true;
                        break;
                    }
                }
            }
        }
        if aborted {
            continue;
        }
        let imbalance = front.abs_diff(back);
        if best.is_none_or(|(_, _, best_splits, best_imbalance)| {
            (splits, imbalance) < (best_splits, best_imbalance)
        }) {
            best = Some((idx, cutter, splits, imbalance));
            if splits == 0 && imbalance <= good_balance {
                break;
            }
        }
    }

    if let Some((pivot, cutter, splits, _)) = best {
        return Some((pivot, cutter, splits));
    }

    // Fallback when none of the sampled candidates had a usable 3D normal.
    pieces.iter().enumerate().find_map(|(idx, piece)| {
        let cutter = cutter(piece)?;
        let splits = pieces
            .iter()
            .enumerate()
            .filter(|&(i, p)| i != idx && classify_side(&cutter, p) == PolygonSide::Spanning)
            .count();
        Some((idx, cutter, splits))
    })
}

fn centroid_z(vertices: &[[f64; 3]]) -> f64 {
    if vertices.is_empty() {
        return f64::NEG_INFINITY;
    }
    vertices.iter().map(|v| v[2]).sum::<f64>() / vertices.len() as f64
}

/// Sorts `pieces` back to front by the depth of their centres, painting
/// order breaking ties. The pieces of one coplanar class share their mean
/// depth, so a tilted plane's pieces keep their painting order.
fn centroid_depth_sort<P: Piece>(pieces: &mut Vec<P>) {
    let mut keys: Vec<f64> = pieces.iter().map(|p| centroid_z(p.vertices())).collect();
    let mut classes: std::collections::HashMap<usize, (f64, usize)> =
        std::collections::HashMap::new();
    for (piece, &z) in pieces.iter().zip(&keys) {
        if let Some(class) = piece.coplanar_class() {
            let entry = classes.entry(class).or_insert((0.0, 0));
            entry.0 += z;
            entry.1 += 1;
        }
    }
    for (piece, key) in pieces.iter().zip(&mut keys) {
        if let Some((sum, count)) = piece.coplanar_class().and_then(|c| classes.get(&c)) {
            *key = sum / *count as f64;
        }
    }
    let mut indices: Vec<usize> = (0..pieces.len()).collect();
    indices.sort_by(|&a, &b| {
        keys[a]
            .total_cmp(&keys[b])
            .then_with(|| pieces[a].painting_order().cmp(&pieces[b].painting_order()))
    });
    let mut slots: Vec<Option<P>> = pieces.drain(..).map(Some).collect();
    pieces.extend(indices.into_iter().filter_map(|i| slots[i].take()));
}

/// How many pieces the ordering may still make in one frame. Cutting is the
/// expensive part of [`order`], and the pieces it makes are drawn one by
/// one, so a frame that would pass the budget orders what is left by depth
/// alone: no piece is lost, but where such pieces cross, the nearer may draw
/// behind. Share one budget among every ordering a frame makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    left: usize,
    exceeded: bool,
}

impl Budget {
    /// A budget of `pieces` pieces.
    #[must_use]
    pub const fn new(pieces: usize) -> Self {
        Self {
            left: pieces,
            exceeded: false,
        }
    }

    /// Whether some ordering under this budget ran out, and fell back to
    /// depth alone.
    #[must_use]
    pub const fn is_exceeded(&self) -> bool {
        self.exceeded
    }

    fn charge(&mut self, pieces: usize) {
        self.left = self.left.saturating_sub(pieces);
    }

    fn exceed(&mut self) {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !self.exceeded && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            log::warn!(
                "3D ordering budget reached: the pieces left are ordered by depth alone, \
                 so crossing planes may draw out of order (reported once)"
            );
        }
        self.exceeded = true;
    }
}

impl Default for Budget {
    /// [`MAX_FRAGMENTS`].
    fn default() -> Self {
        Self::new(MAX_FRAGMENTS)
    }
}

/// `pieces` back to front: each 2D-overlapping group of them partitioned by
/// split-minimising `BSP` splitters, the pieces cut where they cross, those
/// in one plane (by geometry or by [class](Piece::coplanar_class)) in
/// painting order. The cuts are charged to `budget`; once it runs out the
/// rest is sorted by depth (see [`Budget`]). A group in which no piece has a
/// plane is kept in painting order.
pub fn order_pieces<P: Piece>(pieces: Vec<P>, budget: &mut Budget) -> Vec<P> {
    enum Work<P> {
        Partition(Vec<P>),
        Emit(Vec<P>),
    }
    let mut ordered = Vec::with_capacity(pieces.len());
    for component in connected_components(pieces) {
        let mut pending = vec![Work::Partition(component)];
        while let Some(work) = pending.pop() {
            let mut batch = match work {
                Work::Partition(pieces) if pieces.len() > 1 => pieces,
                Work::Partition(pieces) | Work::Emit(pieces) => {
                    ordered.extend(pieces);
                    continue;
                }
            };
            if budget.exceeded {
                centroid_depth_sort(&mut batch);
                ordered.extend(batch);
                continue;
            }
            // Only slivers with no plane of their own: nothing to cut by.
            let Some((pivot, cutter, expected_splits)) = select_splitter(&batch) else {
                ordered.extend(batch);
                continue;
            };
            if expected_splits > budget.left {
                budget.exceed();
                centroid_depth_sort(&mut batch);
                ordered.extend(batch);
                continue;
            }
            let (mut far, mut same, mut near) = (Vec::new(), Vec::new(), Vec::new());
            let (front, back) = if cutter.splitter.normal[2] >= 0.0 {
                (&mut near, &mut far)
            } else {
                (&mut far, &mut near)
            };
            for (i, piece) in batch.into_iter().enumerate() {
                if i == pivot {
                    same.push(piece);
                    continue;
                }
                match classify(&cutter, piece) {
                    Side::Coplanar(p) => same.push(p),
                    Side::Front(p) => front.push(p),
                    Side::Back(p) => back.push(p),
                    Side::Spanning(f, b) => {
                        budget.charge(1);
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
    }
    ordered
}

/// The box of `plane` cut at the eye's plane, in post-projective space,
/// without heap allocation.
fn clip_plane(plane: &Plane) -> Option<ClippedQuad> {
    let bounds = plane.bounds;
    let matrix = plane.transform.to_array_f64();
    let corners = [
        (bounds.x, bounds.y),
        (bounds.x + bounds.width, bounds.y),
        (bounds.x + bounds.width, bounds.y + bounds.height),
        (bounds.x, bounds.y + bounds.height),
    ]
    .map(|(x, y)| {
        let (x, y) = (f64::from(x), f64::from(y));
        [0, 1, 2, 3].map(|row| matrix[row] * x + matrix[4 + row] * y + matrix[12 + row])
    });

    // The shared cut at the eye's plane, keeping edge kinds.
    let (clipped, len) = clip_near_quad(&corners);
    if len < 3 {
        return None;
    }
    let mut vertices = [[0.0; 3]; 8];
    let mut edges = [Edge::Original; 8];
    for i in 0..len {
        let ([x, y, z, w], cut) = clipped[i];
        let projected = [x / w, y / w, z / w];
        if !projected.iter().all(|c| c.is_finite()) {
            return None;
        }
        vertices[i] = projected;
        edges[i] = if cut { Edge::Near } else { Edge::Original };
    }
    Some(ClippedQuad {
        vertices,
        edges,
        len,
    })
}

/// The box of `plane` cut at the eye's plane, in post-projective space.
#[cfg(test)]
fn polygon_of(index: usize, plane: &Plane) -> Option<Polygon> {
    clip_plane(plane).map(|clipped| clipped.into_polygon(index))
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
/// painting order. The pieces are convex.
///
/// The corners are rounded to `f32`, which far from the origin (a corner
/// the eye's plane cuts can lie `1e9` pixels away) moves them by up to half
/// a unit there; [`order_deep`] keeps them in `f64`. The cutting is bounded
/// by a [`Budget`] of [`MAX_FRAGMENTS`] pieces; see [`order_within`] to
/// share one budget among several orderings.
#[must_use]
pub fn order(planes: &[Plane], scale_factor: f32) -> Vec<Fragment> {
    order_within(planes, scale_factor, &mut Budget::default())
}

/// [`order`], its pieces charged to `budget`.
#[must_use]
pub fn order_within(planes: &[Plane], scale_factor: f32, budget: &mut Budget) -> Vec<Fragment> {
    order_deep(planes, scale_factor, budget)
        .into_iter()
        .map(|piece| Fragment {
            plane: piece.plane,
            polygon: piece
                .vertices
                .iter()
                .map(|v| Point::new(v[0] as f32, v[1] as f32))
                .collect(),
            edges: piece.edges,
        })
        .collect()
}

/// A [`Fragment`] at full precision: its corners in post-projective space
/// (`x`, `y` in the space the context is drawn into, and depth), in `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepFragment {
    /// Which plane, by its index in the slice given to [`order_deep`].
    pub plane: usize,
    /// Its corners, in order.
    pub vertices: Vec<[f64; 3]>,
    /// `edges[i]` made the edge from `vertices[i]` to the next.
    pub edges: Vec<Edge>,
}

/// [`order_within`], its pieces' corners kept in `f64`.
#[must_use]
pub fn order_deep(planes: &[Plane], scale_factor: f32, budget: &mut Budget) -> Vec<DeepFragment> {
    let mut polygons = Vec::with_capacity(planes.len());
    // Only planes that draw enter: one that does not would cut the others
    // along its line for nothing, and could leave them in pieces each too
    // thin to judge on its own.
    for (index, plane) in planes.iter().enumerate() {
        if !plane.is_shown() {
            continue;
        }
        if let Some(clipped) =
            clip_plane(plane).filter(|c| draws_vertices(c.vertices(), scale_factor))
        {
            polygons.push(clipped.into_polygon(index));
        }
    }
    budget.charge(polygons.len());
    order_pieces(polygons, budget)
        .into_iter()
        .map(|polygon| DeepFragment {
            plane: polygon.plane,
            vertices: polygon.vertices,
            edges: polygon.edges,
        })
        .collect()
}

/// Which plane is drawn at `point`, and the point of its box there: the hit
/// test of a 3D rendering context drawn at `scale_factor` device pixels per
/// unit.
///
/// Runs directly in `O(N)` time with zero heap allocations: for each plane
/// that [draws](Plane::draws) at `scale_factor`, tests `point` against its
/// near-clipped projected polygon with the same rule as [`Fragment::contains`],
/// inverts its homography in `f64` to find the local point, evaluates its
/// post-projective depth `z = Z / W` in `f64`, and returns the nearest plane
/// (breaking coplanar ties in favour of the later plane in `planes`, matching
/// [`order`]'s painting order). Planes shown only from behind, or behind the
/// eye, are never hit, since they are never drawn.
///
/// It judges depth exactly, point by point. An ordering that ran out of its
/// [`Budget`] ([`Budget::is_exceeded`]) drew some crossing pieces by depth
/// alone, so where they cross the hit may be a plane drawn underneath:
/// hit-test those fragments with [`front_most_in`] instead.
#[must_use]
pub fn front_most(planes: &[Plane], scale_factor: f32, point: Point) -> Option<(usize, Point)> {
    if !(point.x.is_finite() && point.y.is_finite()) {
        return None;
    }
    let mut best: Option<(usize, Point, f64, f64)> = None;
    for (index, plane) in planes.iter().enumerate() {
        if !plane.is_shown() {
            continue;
        }
        let Some(clipped) = clip_plane(plane) else {
            continue;
        };
        let verts = clipped.vertices();
        if !draws_vertices(verts, scale_factor) {
            continue;
        }
        let mut screen = [Point::ORIGIN; 8];
        for (dst, src) in screen.iter_mut().zip(verts) {
            *dst = Point::new(src[0] as f32, src[1] as f32);
        }
        if !polygon_contains(&screen[..verts.len()], point) {
            continue;
        }
        let Some((lu, lv, local)) = local_point_wide(plane.transform, point) else {
            continue;
        };
        let Some((z, z_scale)) = depth_at(plane.transform, lu, lv, verts, point) else {
            continue;
        };
        let replaces = match best {
            None => true,
            Some((_, _, best_z, best_scale)) => {
                let tol = 16.0 * f64::EPSILON * (z_scale.max(best_scale) + (z - best_z).abs());
                // Later planes in painting order win coplanar ties.
                z >= best_z - tol
            }
        };
        if replaces {
            best = Some((index, local, z, z_scale));
        }
    }
    best.map(|(index, local, _, _)| (index, local))
}

/// Which plane of `planes` is drawn at `point` according to precomputed
/// `fragments` from [`order`], and the point of its box there.
///
/// Useful when the caller already holds [`order`]'s fragments for drawing;
/// otherwise [`front_most`] answers the same query directly in `O(N)` time
/// without building a `BSP` tree.
#[must_use]
pub fn front_most_in(
    planes: &[Plane],
    fragments: &[Fragment],
    point: Point,
) -> Option<(usize, Point)> {
    fragments
        .iter()
        .rev()
        .filter(|f| f.contains(point))
        .find_map(|f| {
            let plane = planes.get(f.plane)?;
            Some((f.plane, local_point(plane.transform, point)?))
        })
}

/// Post-projective depth `z = Z / W` at local `(lu, lv)` in `f64`, together
/// with a scale-invariant rounding magnitude for coplanar tie comparison.
fn depth_at(
    transform: Matrix3d,
    lu: f64,
    lv: f64,
    verts: &[[f64; 3]],
    point: Point,
) -> Option<(f64, f64)> {
    let m = transform.to_array_f64();
    let z_num = m[2] * lu + m[6] * lv + m[14];
    let w_den = m[3] * lu + m[7] * lv + m[15];
    if w_den > 0.0 && w_den.is_finite() {
        let z = z_num / w_den;
        if z.is_finite() {
            let z_mag = (m[2] * lu).abs() + (m[6] * lv).abs() + m[14].abs();
            let w_mag = (m[3] * lu).abs() + (m[7] * lv).abs() + m[15].abs();
            let scale = (z_mag + z.abs() * w_mag) / w_den;
            if scale.is_finite() {
                return Some((z, scale));
            }
        }
    }
    // Fallback if `f32` rounding on a near-cut boundary pushed `w_den`
    // non-positive: evaluate depth on the clipped polygon's supporting plane.
    let splitter = Splitter::of_vertices(verts)?;
    if splitter.normal[2] == 0.0 {
        return None;
    }
    let (px, py) = (f64::from(point.x), f64::from(point.y));
    let dx = px - splitter.centre[0];
    let dy = py - splitter.centre[1];
    let z = splitter.centre[2]
        - (splitter.normal[0] * dx + splitter.normal[1] * dy) / splitter.normal[2];
    if !z.is_finite() {
        return None;
    }
    let scale = (splitter.normal[0].abs() * (px.abs() + splitter.centre[0].abs() + dx.abs())
        + splitter.normal[1].abs() * (py.abs() + splitter.centre[1].abs() + dy.abs()))
        / splitter.normal[2].abs()
        + z.abs()
        + splitter.centre[2].abs();
    Some((z, if scale.is_finite() { scale } else { z.abs() }))
}

/// The point of a plane's box drawn at `point`: its flattened map inverted
/// and applied in `f64`, returning both the `f64` coordinates and the `f32`
/// [`Point`]. The polygon it lies in has decided the hit, so no side of the
/// eye is asked again — a point that close to the eye's plane would only ask
/// `f32` rounding — and the ratio does not depend on the inverse's scale or
/// sign. `None` only for a map with no inverse.
#[allow(clippy::many_single_char_names)] // a homography's rows and coordinates
fn local_point_wide(transform: Matrix3d, point: Point) -> Option<(f64, f64, Point)> {
    let m = transform.to_array_f64();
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
    let (lu, lv) = (u / w, v / w);
    let local = Point::new(lu as f32, lv as f32);
    (local.x.is_finite() && local.y.is_finite()).then_some((lu, lv, local))
}

fn local_point(transform: Matrix3d, point: Point) -> Option<Point> {
    local_point_wide(transform, point).map(|(_, _, local)| local)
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

    /// Far from the origin, two parallel cards half a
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

    /// In a scene, the plane is drawn where it is hit.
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

    /// A thin piece far from a distant corner, in a scene: drawn where it
    /// is hit.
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

    /// Depth far from zero is not lost to `f32` — the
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
            let seen = h
                .map_bounds(planes[2].bounds)
                .is_some_and(|extent| extent.width.min(extent.height) >= 1.0);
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

    /// A fragment with no area — an edge-on plane — is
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

    /// Planes that draw nothing must not cut what does. 199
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

    /// The invariant: planes that cannot draw — edge on, behind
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

    #[test]
    fn disjoint_3d_cards_produce_zero_bsp_splits() {
        let perspective = Matrix3d::with_perspective(Some(800.0));
        // 30 tilted 3D cards laid out in a 6×5 grid with non-overlapping screen
        // bounds: tilted planes would otherwise slice through distant cards if
        // BSP ran globally without 2D-AABB connected-component partitioning.
        let planes: Vec<Plane> = (0..30)
            .map(|i| {
                let col = (i % 6) as f32;
                let row = (i / 6) as f32;
                let tx = (col - 2.5) * 140.0;
                let ty = (row - 2.0) * 140.0;
                let angle_y = -35.0 + col * 14.0;
                let angle_x = -20.0 + row * 10.0;
                let transform = perspective
                    * Matrix3d::with_translation(tx, ty, (i as f32 - 15.0) * 4.0)
                    * Matrix3d::with_rotation_y(Degrees(angle_y))
                    * Matrix3d::with_rotation_x(Degrees(angle_x));
                Plane {
                    transform,
                    bounds: Rectangle::new(Point::new(-30.0, -30.0), Size::new(60.0, 60.0)),
                    backface: BackfaceVisibility::Visible,
                }
            })
            .collect();

        let fragments = order(&planes, 1.0);
        assert_eq!(
            fragments.len(),
            planes.len(),
            "disjoint cards must produce zero BSP splits"
        );
        assert!(
            fragments.iter().all(|f| !f.edges.contains(&Edge::Split)),
            "no fragment should have a split edge"
        );
        // Each card is hit accurately at its projected centre by both
        // `front_most` and `front_most_in`.
        for (i, plane) in planes.iter().enumerate() {
            let projected = plane
                .transform
                .flatten()
                .map_point(Point::ORIGIN)
                .expect("card centre is in front of the eye");
            let direct = front_most(&planes, 1.0, projected);
            let cached = front_most_in(&planes, &fragments, projected);
            assert_eq!(direct.map(|h| h.0), Some(i), "card {i} at {projected:?}");
            assert_eq!(
                cached, direct,
                "front_most_in matches front_most on card {i}"
            );
        }
    }

    #[test]
    fn adversarial_mutually_intersecting_planes_respect_fragment_budget() {
        let perspective = Matrix3d::with_perspective(Some(600.0));
        // 25 and 40 mutually intersecting planes through the origin: without
        // the `MAX_FRAGMENTS` budget, BSP splitting blows up exponentially.
        for count in [25_usize, 40_usize] {
            let planes: Vec<Plane> = (0..count)
                .map(|i| {
                    let yaw = Degrees((i as f32) * 13.7 + 7.0);
                    let pitch = Degrees(-55.0 + (i as f32) * 3.1);
                    let roll = Degrees((i as f32) * 29.3);
                    let dz = ((i % 7) as f32 - 3.0) * 1.25;
                    card(
                        perspective
                            * Matrix3d::with_translation(0.0, 0.0, dz)
                            * Matrix3d::with_rotation_z(roll)
                            * Matrix3d::with_rotation_y(yaw)
                            * Matrix3d::with_rotation_x(pitch),
                    )
                })
                .collect();

            let fragments = order(&planes, 1.0);
            assert!(
                !fragments.is_empty(),
                "{count} intersecting planes still produce drawable fragments"
            );
            assert!(
                fragments.len() <= MAX_FRAGMENTS,
                "{count} planes: fragments {} exceeded MAX_FRAGMENTS ({MAX_FRAGMENTS})",
                fragments.len()
            );
            assert!(fragments.iter().all(|f| {
                f.polygon.len() >= 3
                    && f.polygon.len() == f.edges.len()
                    && f.polygon.iter().all(|p| p.x.is_finite() && p.y.is_finite())
            }));

            // `front_most` evaluates exact depth in O(N) without splitting.
            let hit = front_most(&planes, 1.0, Point::new(5.0, -3.0));
            assert!(hit.is_some());
        }
    }

    #[test]
    fn splitter_distance_does_not_merge_parallel_planes_at_large_lateral_coords() {
        // Direct `Splitter::distance` check: a screen-facing splitter at z = 0
        // must not treat vertices at x = 1e12 or x = 1e15 with z = 0.5 / 1.0
        // as coplanar.
        let base = Polygon {
            plane: 0,
            vertices: vec![
                [0.0, 0.0, 0.0],
                [100.0, 0.0, 0.0],
                [100.0, 100.0, 0.0],
                [0.0, 100.0, 0.0],
            ],
            edges: vec![Edge::Original; 4],
        };
        let splitter = Splitter::of(&base).expect("screen-facing quad has normal");
        for (x, z) in [
            (1e12_f64, 0.5_f64),
            (1e15_f64, 1.0_f64),
            (1e15_f64, 0.01_f64),
        ] {
            let (dist, tol) = splitter.distance([x, 0.0, z]);
            assert!(
                dist.abs() > tol,
                "at x = {x:e}, z = {z}: |dist| = {} <= tol = {tol}",
                dist.abs()
            );
        }

        // End-to-end `order` + `front_most` check: plane 0 at z = 1.0 is in
        // front of plane 1 at z = 0.0 even when plane 1 spans out to x = 1e15.
        for extent in [1e12_f32, 1e15_f32] {
            let planes = [
                Plane {
                    transform: Matrix3d::with_translation(0.0, 0.0, 1.0),
                    bounds: Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0)),
                    backface: BackfaceVisibility::Visible,
                },
                Plane {
                    transform: Matrix3d::IDENTITY,
                    bounds: Rectangle::new(Point::ORIGIN, Size::new(extent, 100.0)),
                    backface: BackfaceVisibility::Visible,
                },
            ];
            let fragments = order(&planes, 1.0);
            assert_eq!(
                fragments.last().map(|f| f.plane),
                Some(0),
                "extent {extent:e}: plane 0 (z = 1) must draw over plane 1 (z = 0)"
            );
            assert_eq!(
                front_most(&planes, 1.0, Point::new(50.0, 50.0)).map(|h| h.0),
                Some(0),
                "extent {extent:e}: front_most must pick plane 0"
            );
        }
    }

    #[test]
    fn split_interpolates_from_nearer_endpoint_without_duplicates() {
        let polygon = Polygon {
            plane: 0,
            vertices: vec![
                [0.0, 0.0, 1.0],
                [100.0, 0.0, -1e12],
                [100.0, 100.0, -1e12],
                [0.0, 100.0, 1.0],
            ],
            edges: vec![Edge::Original; 4],
        };
        let splitter = Splitter {
            normal: [0.0, 0.0, 1.0],
            centre: [0.0, 0.0, 0.0],
        };
        // Also test the reversed edge direction (far negative to near positive)
        // where naive `a + (b - a) * t` has `t ≈ 1.0` and loses precision.
        let distances: Vec<(f64, f64)> = polygon
            .vertices
            .iter()
            .map(|p| splitter.distance(*p))
            .collect();
        let (front, back) = split(&polygon, &distances);
        for piece in [&front, &back] {
            assert!(piece.vertices.len() >= 3);
            assert_eq!(piece.vertices.len(), piece.edges.len());
            for i in 0..piece.vertices.len() {
                let a = piece.vertices[i];
                let b = piece.vertices[(i + 1) % piece.vertices.len()];
                assert!(a.iter().all(|c| c.is_finite()), "non-finite vertex: {a:?}");
                assert_ne!(a, b, "duplicate consecutive vertex in {piece:?}");
            }
        }
        // Cut vertices should sit accurately at z ≈ 0 (not shifted by 1e12 * eps).
        let cut_zs: Vec<f64> = front
            .vertices
            .iter()
            .filter(|v| v[0] > 0.0)
            .map(|v| v[2])
            .collect();
        assert_eq!(cut_zs.len(), 2);
        for z in cut_zs {
            assert!(z.abs() < 1e-12, "cut z drifted from 0: {z}");
        }

        // Underflowing `t` (|da| = 1e-300, |db| = 1e300) must not emit duplicate
        // consecutive vertices or lose finite coordinates.
        let extreme = Polygon {
            plane: 1,
            vertices: vec![
                [0.0, 0.0, 1e-300],
                [10.0, 0.0, -1e300],
                [10.0, 10.0, -1e300],
                [0.0, 10.0, 1e-300],
            ],
            edges: vec![Edge::Original; 4],
        };
        let extreme_distances = [(1e-300, 0.0), (-1e300, 0.0), (-1e300, 0.0), (1e-300, 0.0)];
        let (ef, eb) = split(&extreme, &extreme_distances);
        for piece in [&ef, &eb] {
            assert_eq!(piece.vertices.len(), piece.edges.len());
            for i in 0..piece.vertices.len() {
                let a = piece.vertices[i];
                let b = piece.vertices[(i + 1) % piece.vertices.len()];
                assert!(a.iter().all(|c| c.is_finite()));
                assert_ne!(
                    a, b,
                    "duplicate consecutive vertex on extreme split: {piece:?}"
                );
            }
        }
    }

    #[test]
    fn fragment_contains_handles_degenerate_and_far_polygons() {
        let empty = Fragment {
            plane: 0,
            polygon: vec![],
            edges: vec![],
        };
        assert!(!empty.contains(Point::ORIGIN));

        let collinear = Fragment {
            plane: 0,
            polygon: vec![
                Point::new(0.0, 0.0),
                Point::new(50.0, 0.0),
                Point::new(100.0, 0.0),
            ],
            edges: vec![Edge::Original; 3],
        };
        assert!(!collinear.contains(Point::new(50.0, 0.0)));

        let non_finite = Fragment {
            plane: 0,
            polygon: vec![
                Point::new(0.0, 0.0),
                Point::new(f32::NAN, 0.0),
                Point::new(0.0, 10.0),
            ],
            edges: vec![Edge::Original; 3],
        };
        assert!(!non_finite.contains(Point::new(1.0, 1.0)));

        // Far-from-origin small quad in both windings.
        let x0 = 1_000_000.0_f32;
        let ccw = Fragment {
            plane: 0,
            polygon: vec![
                Point::new(x0, x0),
                Point::new(x0 + 10.0, x0),
                Point::new(x0 + 10.0, x0 + 10.0),
                Point::new(x0, x0 + 10.0),
            ],
            edges: vec![Edge::Original; 4],
        };
        let mut cw = ccw.clone();
        cw.polygon.reverse();
        let inside = Point::new(x0 + 5.0, x0 + 5.0);
        let on_edge = Point::new(x0, x0 + 5.0);
        let outside = Point::new(x0 - 1.0, x0 + 5.0);
        for frag in [&ccw, &cw] {
            assert!(frag.contains(inside));
            assert!(frag.contains(on_edge));
            assert!(!frag.contains(outside));
            assert!(!frag.contains(Point::new(f32::NAN, x0)));
        }
    }

    #[test]
    fn front_most_handles_hundred_plane_scene_and_edge_cases() {
        let perspective = Matrix3d::with_perspective(Some(800.0));
        let mut planes = Vec::with_capacity(100);
        for i in 0..100 {
            let z = ((i % 20) as f32 - 10.0) * 5.0;
            let tx = ((i % 10) as f32 - 4.5) * 20.0;
            let ty = ((i / 10) as f32 - 4.5) * 20.0;
            let mut plane = card(
                perspective
                    * Matrix3d::with_translation(tx, ty, z)
                    * Matrix3d::with_rotation_y(Degrees(if i % 7 == 0 { 180.0 } else { 0.0 })),
            );
            if i % 7 == 0 {
                plane.backface = BackfaceVisibility::Hidden;
            }
            planes.push(plane);
        }

        // Exact coplanar ties at the top depth: among planes sharing the
        // front-most depth covering the query point, the latest visible one
        // in paint order wins.
        let query = Point::new(0.0, 0.0);
        let hit = front_most(&planes, 1.0, query).expect("query hits stack");
        // Verify against brute-force order + front_most_in on the same scene.
        let fragments = order(&planes, 1.0);
        let from_fragments = front_most_in(&planes, &fragments, query);
        assert_eq!(Some(hit), from_fragments);

        // Coplanar tilted ties prefer later plane in paint order.
        let tilt = perspective * Matrix3d::with_rotation_y(Degrees(30.0));
        let coplanar_tilted = [card(tilt), card(tilt), card(tilt)];
        assert_eq!(
            front_most(&coplanar_tilted, 1.0, Point::new(5.0, -5.0)).map(|h| h.0),
            Some(2)
        );

        // Non-finite query points return `None`.
        assert_eq!(front_most(&planes, 1.0, Point::new(f32::NAN, 0.0)), None);
        assert_eq!(
            front_most(&planes, 1.0, Point::new(f32::INFINITY, 0.0)),
            None
        );

        // `front_most_in` safely ignores fragments with out-of-range plane indices.
        let bogus = [Fragment {
            plane: 999,
            polygon: vec![
                Point::new(-10.0, -10.0),
                Point::new(10.0, -10.0),
                Point::new(10.0, 10.0),
                Point::new(-10.0, 10.0),
            ],
            edges: vec![Edge::Original; 4],
        }];
        assert_eq!(front_most_in(&planes, &bogus, Point::ORIGIN), None);
    }

    #[test]
    fn front_most_distinguishes_close_planes_at_large_z() {
        let cases = [
            // Positive large Z: front plane declared first beats rear.
            (100_000.5_f32, 100_000.0_f32, 0),
            // Negative large Z: front plane declared first beats rear.
            (-100_000.0_f32, -100_000.5_f32, 0),
            // Exact coplanar at large Z: later plane in painting order wins.
            (100_000.0_f32, 100_000.0_f32, 1),
            (-100_000.0_f32, -100_000.0_f32, 1),
        ];
        for (z0, z1, expected) in cases {
            let planes = [
                card(Matrix3d::with_translation(0.0, 0.0, z0)),
                card(Matrix3d::with_translation(0.0, 0.0, z1)),
            ];
            let fragments = order(&planes, 1.0);
            assert_eq!(
                fragments.last().map(|f| f.plane),
                Some(expected),
                "order mismatch for ({z0}, {z1})"
            );
            assert_eq!(
                front_most(&planes, 1.0, Point::ORIGIN).map(|(p, _)| p),
                Some(expected),
                "front_most mismatch for ({z0}, {z1})"
            );
            assert_eq!(
                front_most_in(&planes, &fragments, Point::ORIGIN).map(|(p, _)| p),
                Some(expected),
                "front_most_in mismatch for ({z0}, {z1})"
            );
        }
    }

    /// A batch in which no piece has a plane of its own is kept, in
    /// painting order, rather than dropped (exact: indices).
    #[test]
    fn slivers_with_no_plane_are_kept() {
        let sliver = |plane| Polygon {
            plane,
            vertices: vec![[0.0, 0.0, 0.0], [10.0, 10.0, 1.0], [5.0, 5.0, 0.5]],
            edges: vec![Edge::Original; 3],
        };
        let ordered = order_pieces(vec![sliver(0), sliver(1)], &mut Budget::default());
        assert_eq!(ordered.iter().map(|p| p.plane).collect::<Vec<_>>(), [0, 1]);
    }

    /// One budget shared by two orderings: what the first cuts, the second
    /// cannot, and it falls back to depth alone without losing a plane
    /// (exact: counts).
    #[test]
    fn a_budget_is_shared_between_orderings() {
        let perspective = Matrix3d::with_perspective(Some(600.0));
        let crossing: Vec<Plane> = (0..12)
            .map(|i| {
                card(
                    perspective
                        * Matrix3d::with_rotation_y(Degrees(i as f32 * 15.0 - 80.0))
                        * Matrix3d::with_rotation_x(Degrees(i as f32 * 7.0 - 40.0)),
                )
            })
            .collect();
        let alone = order(&crossing, 1.0).len();
        assert!(alone > crossing.len(), "the planes cross: {alone} pieces");

        let mut budget = Budget::new(alone + 1);
        let first = order_within(&crossing, 1.0, &mut budget);
        assert_eq!(first.len(), alone);
        assert!(!budget.is_exceeded());
        let second = order_within(&crossing, 1.0, &mut budget);
        assert!(budget.is_exceeded(), "the second ordering is out of budget");
        assert_eq!(
            second.len(),
            crossing.len(),
            "out of budget, every plane is still drawn, uncut"
        );
    }

    /// Far from the origin, `order_deep` keeps the corners `f32` cannot
    /// (exact: the corner is a sum of `f32` values).
    #[test]
    fn deep_fragments_keep_far_corners() {
        let far = Plane {
            transform: Matrix3d::with_translation(1e9, 0.0, 0.0),
            bounds: Rectangle::new(Point::new(0.25, 0.0), Size::new(10.0, 10.0)),
            backface: BackfaceVisibility::Visible,
        };
        let deep = order_deep(&[far], 1.0, &mut Budget::default());
        assert_eq!(deep.len(), 1);
        assert!(
            deep[0].vertices.iter().any(|v| v[0] == 1e9 + 0.25),
            "{:?}",
            deep[0].vertices
        );
        let narrow = order(&[far], 1.0);
        assert!(
            narrow[0]
                .polygon
                .iter()
                .all(|p| f64::from(p.x) != 1e9 + 0.25)
        );
    }
}
