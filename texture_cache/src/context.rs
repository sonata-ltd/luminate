//! Drawing a 3D rendering context: back-to-front `f64` BSP splitting via
//! [`iced_animate::transform::scene::order`], analytic 1-pixel edge anti-aliasing
//! on original/near edges, crisp top-left ownership on shared BSP split edges
//! (eliminating seams without double-blending), rounded corners, clips, opacity,
//! and `O(N)` `f64` hit-testing.

use std::cmp::Ordering;

#[cfg(feature = "tiny-skia")]
use iced_animate::transform::Homography;
use iced_animate::transform::scene::{self, BackfaceVisibility};
use iced_animate::transform::{Affine, Matrix3d};
use iced_core::{Point, Rectangle, Size};

use crate::glass_graph::RunOp;
#[cfg(feature = "tiny-skia")]
use crate::glass_graph::{Group, GroupMode, GroupRole};
use crate::texture_cache::TextureCache;

/// Whether a transform step keeps the local `z = 0` plane in place: every
/// `(x, y, 0, 1)` maps to `(x', y', 0, 1)`, affine in `x, y`.
pub(crate) fn is_in_plane_step(step: Matrix3d) -> bool {
    let step = step.to_array_f64();
    let at = |row: usize, col: usize| step[col * 4 + row];
    at(2, 0) == 0.0
        && at(2, 1) == 0.0
        && at(2, 3) == 0.0
        && at(3, 0) == 0.0
        && at(3, 1) == 0.0
        && at(3, 3) == 1.0
}

/// Supporting-plane provenance along a 3D context walk: returns `Some(start)`
/// when every intermediate step stays in-plane, else `None`.
pub(crate) fn support_through(start: Matrix3d, steps: &[Matrix3d]) -> Option<Matrix3d> {
    steps
        .iter()
        .all(|step| is_in_plane_step(*step))
        .then_some(start)
}

/// Exact identity of the authored/storage source selected for a plane before
/// a backend freezes it into a fresh allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ContextSourceEvidence {
    pub(crate) id: crate::TextureCacheId,
    pub(crate) generation: u64,
}

impl From<&TextureCache> for ContextSourceEvidence {
    fn from(cache: &TextureCache) -> Self {
        Self {
            id: cache.id(),
            generation: cache.generation(),
        }
    }
}

/// One plane of a 3D rendering context, as a
/// [`TextureRenderer::draw_context`](crate::TextureRenderer::draw_context)
/// draws it: a recorded texture placed in the context by a 4×4 matrix.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ContextPlane {
    /// The texture the plane shows.
    pub cache: TextureCache,
    /// The semantic storage source accepted before deferred backend freezing.
    pub(crate) source_evidence: ContextSourceEvidence,
    /// Where the texture lies in the plane's own layout space, padding
    /// included.
    pub bounds: Rectangle,
    /// The plane's box in the same space: what is drawn, ordered and hit.
    pub content: Rectangle,
    /// From the plane's layout space to the space the context is drawn into.
    pub transform: Matrix3d,
    /// Whether the plane is drawn while its back faces the viewer.
    pub backface: BackfaceVisibility,
    /// Its opacity, `0.0..=1.0`.
    pub opacity: f32,
    /// The box's corners, rounded in the plane's own space.
    pub corners: iced_animate::Corners,
    /// How the texture is reconstructed, as a composite of it would be.
    pub filter: crate::FilterQuality,
    /// The clips of the layers around the plane, in the space the context
    /// is drawn into: its footprint is cut to it.
    pub(crate) clip: Option<crate::clip::ClipPolygon>,
    /// The box whose corners are rounded, when it is more than `content`:
    /// for one tile of a layer, the whole layer's.
    pub(crate) shape: Option<Rectangle>,
    /// For a tile of a layer, or a surface of part of one: the layer's
    /// rectangle and texels per unit.
    pub(crate) window: Option<(Rectangle, f32)>,
    /// For a bounded mip window of a snapshot: `(origin, full_level_size)` in
    /// the mip level's texel grid.
    pub(crate) mip_window: Option<((u32, u32), Size<u32>)>,
    /// Storage pieces share one centre-selected source, independently
    /// of their clipped footprints and their paint order.
    pub(crate) sample_family: u64,
    pub(crate) sample_grid: Option<crate::sampling::SourceGrid>,
    pub(crate) sample_owned: Option<[f32; 4]>,
    /// Immutable native snapshot bytes sampled by this deferred plane.
    pub(crate) snapshot: Option<crate::snapshot::Sampling>,
    /// A sampling map independent of this plane's coverage transform.
    pub(crate) sample_read: Option<crate::read::ReadMap>,
    /// Source data retained, so the other pieces of its family sample it,
    /// although its authored cut has no surviving geometry.
    pub(crate) sample_only: bool,
    /// The GPU's inverse warp and corner mask.
    pub(crate) warp: Option<crate::warp::SampleWarp>,
    /// One piece of the plane, already ordered: its outline in the space
    /// the context is drawn into (see [`piece`](Self::piece)).
    pub(crate) piece: Option<Vec<Point>>,
    /// The box a pointer hits, when narrower than `content`.
    pub(crate) hit: Option<Rectangle>,
    /// Source-space radii when filtering has baked the corners into the texture.
    pub(crate) hit_radii: crate::geometry::Radii,
    /// Supporting-plane provenance along a 3D context walk.
    pub(crate) support: Option<Matrix3d>,
    /// Nested contexts below flat boundaries, outermost first.
    pub(crate) nested_order: Vec<(u64, Matrix3d)>,
    /// Painting-order block: a later block is in front of an earlier one;
    /// depth orders planes only within a block.
    pub(crate) block: u32,
    /// How this plane combines with the destination.
    pub(crate) op: RunOp,
    /// Edges of `draw_rect()` (`[top, right, bottom, left]`) that lie on an
    /// internal partition boundary (such as a disjoint `Cut` decomposition)
    /// and must use crisp `Edge::Split` ownership rather than an anti-aliased
    /// edge ramp.
    pub(crate) split_edges: [bool; 4],
    /// Active CSS `isolation: isolate` scope identifiers enclosing this plane
    /// (outermost first) when it participates in an in-run isolated blend
    /// group rather than an offscreen surface.
    pub(crate) isolation: Vec<u32>,
    /// Backdrop-filter glass metadata resolved by `glass_graph`.
    pub(crate) glass: Option<crate::glass_graph::GlassPlane>,
    /// Shared slot recording the [`scene::Budget`] snapshot entering this
    /// context's block at draw time so [`LastContext`] reproduces the exact
    /// same budget cut-off during hit-testing.
    pub(crate) budget_slot: Option<BudgetSlot>,
}

/// Shared slot recording the [`scene::Budget`] snapshot entering a 3D context
/// block during drawing, so hit-testing replays the exact same budget cut-off
/// even when ordering was deferred into a composition run.
#[derive(Debug, Clone, Default)]
pub(crate) struct BudgetSlot(std::sync::Arc<std::sync::Mutex<Option<scene::Budget>>>);

impl BudgetSlot {
    /// Records `budget` if no snapshot has been recorded yet.
    pub(crate) fn record_once(&self, budget: scene::Budget) {
        let mut slot = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(budget);
        }
    }

    /// Returns the recorded draw-time budget snapshot, if any.
    pub(crate) fn get(&self) -> Option<scene::Budget> {
        *self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl ContextPlane {
    /// Selects a different authored/storage source (a tile, chunk or retained
    /// picture).
    pub(crate) fn set_source(&mut self, cache: TextureCache) {
        self.source_evidence = ContextSourceEvidence::from(&cache);
        self.cache = cache;
    }

    /// Captures a public plane for this draw.
    pub(crate) fn for_draw(&self, root: crate::TextureCacheId) -> Self {
        let mut plane = self.clone();
        plane.source_evidence = ContextSourceEvidence::from(&self.cache);
        if let Some(glass) = plane.glass.as_mut() {
            glass.root = root;
        }
        plane
    }

    /// Carries the drawing and every level of its ordering geometry.
    pub(crate) fn carry(&mut self, map: Matrix3d) {
        self.transform = map * self.transform;
        if let Some(grid) = &mut self.sample_grid {
            grid.carry(map);
        }
        self.support = self.support.map(|support| map * support);
        for (_, support) in &mut self.nested_order {
            *support = map * *support;
        }
    }

    /// The rectangle the texture is read through: its own, or its layer's.
    pub(crate) fn layer(&self) -> Rectangle {
        self.window.map_or(self.bounds, |(layer, _)| layer)
    }

    /// The box whose corners are rounded.
    pub(crate) fn shape(&self) -> Rectangle {
        self.shape.unwrap_or(self.content)
    }

    /// The rectangle whose projected quad forms the plane's geometry.
    /// Live genie warps draw across the full warp frame: `bounds`, or for a
    /// piece of a layer (a tile, a filter chunk) the whole layer's, since
    /// the warp moves what a piece holds anywhere in the frame; each piece
    /// keeps the destination pixels whose source texels it owns.
    pub(crate) fn draw_rect(&self) -> Rectangle {
        if self.warp.is_some() {
            self.layer().union(&self.bounds)
        } else {
            self.content
        }
    }

    /// The texture of `cache`, recorded over `bounds`, showing `content`
    /// under `transform`; visible from behind, opaque and square.
    #[must_use]
    pub fn new(
        cache: TextureCache,
        bounds: Rectangle,
        content: Rectangle,
        transform: Matrix3d,
    ) -> Self {
        let source_evidence = ContextSourceEvidence::from(&cache);
        Self {
            cache,
            source_evidence,
            bounds,
            content,
            transform,
            backface: BackfaceVisibility::Visible,
            opacity: 1.0,
            corners: iced_animate::Corners::default(),
            filter: crate::FilterQuality::Bilinear,
            clip: None,
            shape: None,
            window: None,
            mip_window: None,
            sample_family: 0,
            sample_grid: None,
            sample_owned: None,
            snapshot: None,
            sample_read: None,
            sample_only: false,
            warp: None,
            piece: None,
            hit: None,
            hit_radii: [[0.; 2]; 4],
            support: None,
            nested_order: Vec::new(),
            block: 0,
            op: RunOp::Over,
            split_edges: [false; 4],
            isolation: Vec::new(),
            glass: None,
            budget_slot: None,
        }
    }

    /// The plane as the scene geometry orders and hit-tests it.
    #[must_use]
    pub fn as_scene_plane(&self) -> scene::Plane {
        scene::Plane {
            transform: self.transform,
            bounds: if self.sample_only {
                Rectangle::new(self.content.position(), Size::ZERO)
            } else {
                self.draw_rect()
            },
            backface: self.backface,
        }
    }
}

/// One inward unit-normal half-plane edge of a convex device-space fragment.
///
/// For `split == false` (`Edge::Original` or `Edge::Near`), coverage is the
/// analytic 1-device-pixel ramp `(0.5 + a*x + b*y + c).clamp(0.0, 1.0)`.
/// For `split == true` (`Edge::Split`), coverage is binary with a canonical
/// top-left tie-breaker so adjacent fragments split along a line never leave
/// a seam and never double-blend.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EdgePlane {
    pub(crate) a: f64,
    pub(crate) b: f64,
    pub(crate) c: f64,
    pub(crate) split: bool,
    pub(crate) top_left: bool,
}

impl EdgePlane {
    /// Constructs an inward unit-normal half-plane for a directed edge `p -> q`
    /// of a positively-oriented (screen-space CW) convex polygon.
    ///
    /// Computes the normal and midpoint offset in canonical vertex order so
    /// that opposite split edges `(p -> q)` and `(q -> p)` evaluate to exact
    /// IEEE-754 negations of each other.
    #[allow(clippy::many_single_char_names)]
    fn from_edge(p: [f64; 2], q: [f64; 2], split: bool) -> Option<Self> {
        let dx = q[0] - p[0];
        let dy = q[1] - p[1];
        let len = dx.hypot(dy);
        if !(len.is_finite() && len > 1e-12) {
            return None;
        }
        // Canonical ordering of endpoints ensures `d(p->q) == -d(q->p)` bit-for-bit.
        let forward = (p[0] < q[0]) || (p[0] == q[0] && p[1] < q[1]);
        let (u, v) = if forward { (p, q) } else { (q, p) };
        let cdx = v[0] - u[0];
        let cdy = v[1] - u[1];
        let clen = cdx.hypot(cdy);
        let mut a = -cdy / clen;
        let mut b = cdx / clen;
        let mx = f64::midpoint(u[0], v[0]);
        let my = f64::midpoint(u[1], v[1]);
        let mut c = -(a * mx + b * my);
        if !forward {
            a = -a;
            b = -b;
            c = -c;
        }
        // Top-left rule: upward-going edge (dy < 0 in y-down) or horizontal
        // top edge (dy == 0 && dx > 0). Exact complement for reversed edge.
        let top_left = (dy < 0.0) || (dy == 0.0 && dx > 0.0);
        Some(Self {
            a,
            b,
            c,
            split,
            top_left,
        })
    }

    #[cfg(any(feature = "tiny-skia", test))]
    #[inline]
    pub(crate) fn coverage(&self, cx: f64, cy: f64) -> f64 {
        let d = self.a * cx + self.b * cy + self.c;
        if self.split {
            if d > 0.0 || (d == 0.0 && self.top_left) {
                1.0
            } else {
                0.0
            }
        } else {
            (0.5 + d).clamp(0.0, 1.0)
        }
    }
}

/// One convex piece of a plane in device space, ordered back-to-front.
#[derive(Debug, Clone)]
pub(crate) struct DeviceFragment {
    pub(crate) plane: usize,
    pub(crate) polygon: Vec<[f64; 2]>,
    pub(crate) edge_tags: Vec<scene::Edge>,
    pub(crate) edges: Vec<EdgePlane>,
    /// Inclusive-exclusive integer pixel bounds `[x0, y0, x1, y1]`, expanded
    /// by 1 px for anti-aliasing.
    pub(crate) bbox: [i32; 4],
}

impl DeviceFragment {
    /// Builds a `DeviceFragment` from a convex device-space polygon,
    /// orienting it consistently (positive signed area in screen space) and
    /// optionally clipping it against a device-space `ClipPolygon`.
    fn from_polygon(
        plane: usize,
        mut polygon: Vec<[f64; 2]>,
        mut edge_tags: Vec<scene::Edge>,
        clip_planes: Option<&[[f64; 3]]>,
    ) -> Option<Self> {
        if polygon.len() < 3 || polygon.len() != edge_tags.len() {
            return None;
        }
        // Ensure positive signed area in screen coordinates (y down).
        let area2 = polygon_twice_area(&polygon);
        if !(area2.is_finite() && area2.abs() > 1e-12) {
            return None;
        }
        if area2 < 0.0 {
            reverse_polygon(&mut polygon, &mut edge_tags);
        }
        if let Some(planes) = clip_planes {
            for &hp in planes {
                let (next_poly, next_tags) =
                    clip_polygon_half_plane(&polygon, &edge_tags, hp, scene::Edge::Original);
                if next_poly.len() < 3 {
                    return None;
                }
                polygon = next_poly;
                edge_tags = next_tags;
            }
        }
        let area2 = polygon_twice_area(&polygon);
        if !(area2.is_finite() && area2 > 1e-12) {
            return None;
        }
        let mut edges = Vec::with_capacity(polygon.len());
        let n = polygon.len();
        for i in 0..n {
            let p = polygon[i];
            let q = polygon[(i + 1) % n];
            if let Some(edge) = EdgePlane::from_edge(p, q, edge_tags[i] == scene::Edge::Split) {
                edges.push(edge);
            }
        }
        if edges.len() < 3 {
            return None;
        }
        let bbox = polygon_bbox_aa(&polygon)?;
        Some(Self {
            plane,
            polygon,
            edge_tags,
            edges,
            bbox,
        })
    }

    /// Splits a fragment with more than `max_edges` vertices into convex
    /// sub-fragments of at most `max_edges` edges, tagging internal diagonals
    /// as `Edge::Split` so they compose seamlessly.
    #[cfg(feature = "wgpu")]
    pub(crate) fn split_to_max_edges(&self, max_edges: usize) -> Vec<Self> {
        if self.edges.len() <= max_edges || max_edges < 3 {
            return vec![self.clone()];
        }
        let n = self.polygon.len();
        let step = max_edges - 2;
        let mut out = Vec::new();
        let mut start = 1;
        while start + 1 < n {
            let end = (start + step).min(n - 1);
            let mut poly = Vec::with_capacity(end - start + 2);
            let mut tags = Vec::with_capacity(end - start + 2);
            poly.push(self.polygon[0]);
            tags.push(if start == 1 {
                self.edge_tags[0]
            } else {
                scene::Edge::Split
            });
            for idx in start..end {
                poly.push(self.polygon[idx]);
                tags.push(self.edge_tags[idx]);
            }
            poly.push(self.polygon[end]);
            tags.push(if end == n - 1 {
                self.edge_tags[n - 1]
            } else {
                scene::Edge::Split
            });
            if let Some(sub) = Self::from_polygon(self.plane, poly, tags, None) {
                out.push(sub);
            }
            start = end;
        }
        out
    }

    #[cfg(any(feature = "tiny-skia", test))]
    #[inline]
    pub(crate) fn edge_coverage(&self, cx: f64, cy: f64) -> f64 {
        let mut cov = 1.0_f64;
        for edge in &self.edges {
            cov *= edge.coverage(cx, cy);
            if cov <= 0.0 {
                return 0.0;
            }
        }
        cov
    }
}

fn polygon_twice_area(poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let (x0, y0) = (poly[0][0], poly[0][1]);
    let mut sum = 0.0_f64;
    for i in 1..n - 1 {
        let (ax, ay) = (poly[i][0] - x0, poly[i][1] - y0);
        let (bx, by) = (poly[i + 1][0] - x0, poly[i + 1][1] - y0);
        sum += ax * by - bx * ay;
    }
    sum
}

fn reverse_polygon(poly: &mut [[f64; 2]], tags: &mut [scene::Edge]) {
    let n = poly.len();
    // Edge `i` connects poly[i] -> poly[(i+1)%n]. After reversing `poly`,
    // the new edge `k` connects old `poly[n-1-k]` -> old `poly[n-2-k]`,
    // which was old edge `(n-2-k) mod n`.
    let old_tags: Vec<scene::Edge> = tags.to_vec();
    poly.reverse();
    for (k, tag) in tags.iter_mut().enumerate() {
        let old_idx = (n + n - 2 - k) % n;
        *tag = old_tags[old_idx];
    }
}

/// Clips a positively-oriented convex polygon against an inward half-plane
/// `a*x + b*y + c >= 0`, preserving tags on kept edges and tagging the new
/// cut edge with `new_tag`.
#[allow(clippy::many_single_char_names)]
fn clip_polygon_half_plane(
    poly: &[[f64; 2]],
    tags: &[scene::Edge],
    [a, b, c]: [f64; 3],
    new_tag: scene::Edge,
) -> (Vec<[f64; 2]>, Vec<scene::Edge>) {
    let n = poly.len();
    let mut out_poly = Vec::with_capacity(n + 1);
    let mut out_tags = Vec::with_capacity(n + 1);
    let dist = |p: [f64; 2]| a * p[0] + b * p[1] + c;
    let push = |out_poly: &mut Vec<[f64; 2]>,
                out_tags: &mut Vec<scene::Edge>,
                pt: [f64; 2],
                tag: scene::Edge| {
        if out_poly.last().is_some_and(|prev| {
            (prev[0] - pt[0]).abs() <= 1e-11 && (prev[1] - pt[1]).abs() <= 1e-11
        }) {
            if let Some(last_tag) = out_tags.last_mut() {
                *last_tag = tag;
            }
        } else {
            out_poly.push(pt);
            out_tags.push(tag);
        }
    };
    for i in 0..n {
        let j = (i + 1) % n;
        let p = poly[i];
        let q = poly[j];
        let dp = dist(p);
        let dq = dist(q);
        let p_in = dp >= -1e-11;
        let q_in = dq >= -1e-11;
        if p_in && q_in {
            push(&mut out_poly, &mut out_tags, p, tags[i]);
        } else if p_in && !q_in {
            push(&mut out_poly, &mut out_tags, p, tags[i]);
            let t = (dp / (dp - dq)).clamp(0.0, 1.0);
            let cut = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
            push(&mut out_poly, &mut out_tags, cut, new_tag);
        } else if !p_in && q_in {
            let t = (dp / (dp - dq)).clamp(0.0, 1.0);
            let cut = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
            push(&mut out_poly, &mut out_tags, cut, tags[i]);
        }
    }
    while out_poly.len() > 1
        && (out_poly[0][0] - out_poly[out_poly.len() - 1][0]).abs() <= 1e-11
        && (out_poly[0][1] - out_poly[out_poly.len() - 1][1]).abs() <= 1e-11
    {
        out_poly.pop();
        out_tags.pop();
    }
    (out_poly, out_tags)
}

fn clip_half_planes_f64(
    clip: &crate::clip::ClipPolygon,
    to_device: Affine,
) -> Option<Vec<[f64; 3]>> {
    let mapped = clip.map_affine(to_device)?;
    let pts = mapped.points();
    if pts.len() < 3 {
        return None;
    }
    let mut poly: Vec<[f64; 2]> = pts
        .iter()
        .map(|p| [f64::from(p.x), f64::from(p.y)])
        .collect();
    if polygon_twice_area(&poly) < 0.0 {
        poly.reverse();
    }
    let mut planes = Vec::with_capacity(poly.len());
    for i in 0..poly.len() {
        let p = poly[i];
        let q = poly[(i + 1) % poly.len()];
        if let Some(edge) = EdgePlane::from_edge(p, q, false) {
            planes.push([edge.a, edge.b, edge.c]);
        }
    }
    (!planes.is_empty()).then_some(planes)
}

fn polygon_bbox_aa(poly: &[[f64; 2]]) -> Option<[i32; 4]> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in poly {
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    if !(min_x <= max_x && min_y <= max_y) {
        return None;
    }
    let x0 = (min_x - 0.5)
        .floor()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    let y0 = (min_y - 0.5)
        .floor()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    let x1 = (max_x + 0.5)
        .ceil()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    let y1 = (max_y + 0.5)
        .ceil()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    (x0 < x1 && y0 < y1).then_some([x0, y0, x1, y1])
}

fn polygon_bbox_exact(poly: &[[f64; 2]]) -> Option<[i32; 4]> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in poly {
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    if !(min_x <= max_x && min_y <= max_y) {
        return None;
    }
    let x0 = min_x
        .floor()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    let y0 = min_y
        .floor()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    let x1 = max_x.ceil().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    let y1 = max_y.ceil().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    (x0 < x1 && y0 < y1).then_some([x0, y0, x1, y1])
}

/// Projects `plane`'s box (or `piece`) to device space, clips against near
/// plane and `plane.clip`, and returns its integer pixel bounding box
/// `[x0, y0, x1, y1]`, or `None` if hidden/empty/clipped away.
pub(crate) fn plane_device_bbox(plane: &ContextPlane, to_device: Affine) -> Option<[i32; 4]> {
    if plane.sample_only || !plane.as_scene_plane().is_shown() {
        return None;
    }
    let (mut poly, mut tags) = project_plane_2d(plane, to_device)?;
    if polygon_twice_area(&poly) < 0.0 {
        reverse_polygon(&mut poly, &mut tags);
    }
    if let Some(clip) = &plane.clip {
        let clip_planes = clip_half_planes_f64(clip, to_device)?;
        for &hp in &clip_planes {
            let (next_poly, next_tags) =
                clip_polygon_half_plane(&poly, &tags, hp, scene::Edge::Original);
            if next_poly.len() < 3 {
                return None;
            }
            poly = next_poly;
            tags = next_tags;
        }
    }
    let area2 = polygon_twice_area(&poly);
    if !(area2.is_finite() && area2 > 1e-12) {
        return None;
    }
    polygon_bbox_exact(&poly)
}

/// Returns `[top, right, bottom, left]` indicating which edges of
/// `plane.draw_rect()` are internal tile/chunk or disjoint-cut partition
/// boundaries, so they use crisp `Edge::Split` ownership rather than an
/// anti-aliased edge ramp.
fn internal_tile_edges(plane: &ContextPlane) -> [bool; 4] {
    let mut internal = plane.split_edges;
    if plane.sample_owned.is_some() {
        let rect = plane.draw_rect();
        let whole = plane.shape();
        internal[0] |= rect.y > whole.y;
        internal[1] |= rect.x + rect.width < whole.x + whole.width;
        internal[2] |= rect.y + rect.height < whole.y + whole.height;
        internal[3] |= rect.x > whole.x;
    }
    internal
}

/// Projects `rect` through `mat` in `f64`, cut where the scene cuts in front
/// of the eye ([`clip_near_edges`](iced_animate::transform::clip_near_edges)),
/// and returns post-projective `[x, y, z]` vertices with per-edge tags:
/// `quad_tags` on what is left of the quad's edges, `Edge::Near` on the cut.
fn clip_near_quad_tagged(
    mat: Matrix3d,
    rect: Rectangle,
    quad_tags: [scene::Edge; 4],
) -> Option<(Vec<[f64; 3]>, Vec<scene::Edge>)> {
    let a = mat.to_array_f64();
    let project = |lx: f32, ly: f32| -> [f64; 4] {
        let (x, y) = (f64::from(lx), f64::from(ly));
        [0, 1, 2, 3].map(|row| a[row] * x + a[4 + row] * y + a[12 + row])
    };
    let corners = [
        project(rect.x, rect.y),
        project(rect.x + rect.width, rect.y),
        project(rect.x + rect.width, rect.y + rect.height),
        project(rect.x, rect.y + rect.height),
    ];
    let clipped = iced_animate::transform::clip_near_edges(&corners);
    if clipped.len() < 3 {
        return None;
    }
    let mut out = Vec::with_capacity(clipped.len());
    let mut tags = Vec::with_capacity(clipped.len());
    for (v, edge) in clipped {
        if !(v[0].is_finite() && v[1].is_finite() && v[2].is_finite() && v[3] > 0.0) {
            return None;
        }
        out.push([v[0] / v[3], v[1] / v[3], v[2] / v[3]]);
        tags.push(edge.map_or(scene::Edge::Near, |i| quad_tags[i]));
    }
    Some((out, tags))
}

fn clip_near_quad(mat: Matrix3d, rect: Rectangle) -> Option<Vec<[f64; 3]>> {
    clip_near_quad_tagged(mat, rect, [scene::Edge::Original; 4]).map(|(verts, _)| verts)
}

/// Marks `Edge::Original` edges of a BSP fragment that lie on an internal tile
/// partition boundary of `plane` as `Edge::Split`, preventing double-blended
/// seams between adjacent tiles of the same layer.
fn mark_internal_tile_splits(
    plane: &ContextPlane,
    to_device: Affine,
    poly: &[[f64; 2]],
    tags: &mut [scene::Edge],
) {
    let internal = internal_tile_edges(plane);
    if !internal.iter().any(|&b| b) {
        return;
    }
    let rect = plane.draw_rect();
    let mat = Matrix3d::from(to_device) * plane.transform;
    let quad_tags = internal.map(|is_split| {
        if is_split {
            scene::Edge::Split
        } else {
            scene::Edge::Original
        }
    });
    let Some((ref_verts, ref_tags)) = clip_near_quad_tagged(mat, rect, quad_tags) else {
        return;
    };
    let mut split_lines = Vec::new();
    let rn = ref_verts.len();
    for i in 0..rn {
        if ref_tags[i] != scene::Edge::Split {
            continue;
        }
        let start = ref_verts[i];
        let end = ref_verts[(i + 1) % rn];
        let dx = end[0] - start[0];
        let dy = end[1] - start[1];
        let len = dx.hypot(dy);
        if len > 1e-9 {
            let nx = -dy / len;
            let ny = dx / len;
            let offset = -(nx * start[0] + ny * start[1]);
            split_lines.push([nx, ny, offset]);
        }
    }
    if split_lines.is_empty() {
        return;
    }
    let n = poly.len();
    for i in 0..n {
        if tags[i] != scene::Edge::Original {
            continue;
        }
        let start = poly[i];
        let end = poly[(i + 1) % n];
        if split_lines.iter().any(|&[nx, ny, offset]| {
            (nx * start[0] + ny * start[1] + offset).abs() < 1e-2
                && (nx * end[0] + ny * end[1] + offset).abs() < 1e-2
        }) {
            tags[i] = scene::Edge::Split;
        }
    }
}

fn project_plane_2d(
    plane: &ContextPlane,
    to_device: Affine,
) -> Option<(Vec<[f64; 2]>, Vec<scene::Edge>)> {
    if let Some(piece) = &plane.piece {
        if piece.len() < 3 {
            return None;
        }
        let poly: Vec<[f64; 2]> = piece
            .iter()
            .map(|&p| {
                let d = to_device.map_point(p);
                [f64::from(d.x), f64::from(d.y)]
            })
            .collect();
        let tags = vec![scene::Edge::Original; poly.len()];
        return Some((poly, tags));
    }
    let rect = plane.draw_rect();
    if !(rect.width > 0.0 && rect.height > 0.0 && crate::geometry::is_finite(rect)) {
        return None;
    }
    let mat = Matrix3d::from(to_device) * plane.transform;
    let quad_tags = internal_tile_edges(plane).map(|is_split| {
        if is_split {
            scene::Edge::Split
        } else {
            scene::Edge::Original
        }
    });
    let (clipped, tags) = clip_near_quad_tagged(mat, rect, quad_tags)?;
    if clipped.len() < 3 {
        return None;
    }
    let poly: Vec<[f64; 2]> = clipped.iter().map(|v| [v[0], v[1]]).collect();
    Some((poly, tags))
}

/// Computes post-projective depth `z(x, y)` of a supporting `Matrix3d` in
/// device space at `(dx, dy)` in `f64`, together with a scale-invariant
/// rounding magnitude for coplanar tie comparison (matching
/// [`scene::front_most`]'s depth scale), or `None` if edge-on/singular.
#[allow(clippy::many_single_char_names)]
fn support_depth_with_scale(
    support: Matrix3d,
    to_device: Affine,
    dx: f64,
    dy: f64,
) -> Option<(f64, f64)> {
    let mat = (Matrix3d::from(to_device) * support).to_array_f64();
    // Solve `(M * [u, v, 0, 1]^T) = w * [dx, dy, z, 1]^T` for `(u, v)`.
    let m = |row: usize, col: usize| mat[col * 4 + row];
    // (m00 - dx*m30)*u + (m01 - dx*m31)*v = dx*m33 - m03
    // (m10 - dy*m30)*u + (m11 - dy*m31)*v = dy*m33 - m13
    let a00 = m(0, 0) - dx * m(3, 0);
    let a01 = m(0, 1) - dx * m(3, 1);
    let b0 = dx * m(3, 3) - m(0, 3);
    let a10 = m(1, 0) - dy * m(3, 0);
    let a11 = m(1, 1) - dy * m(3, 1);
    let b1 = dy * m(3, 3) - m(1, 3);
    let det = a00 * a11 - a01 * a10;
    if !(det.is_finite() && det.abs() > 1e-18) {
        return None;
    }
    let u = (b0 * a11 - a01 * b1) / det;
    let v = (a00 * b1 - b0 * a10) / det;
    let w = m(3, 0) * u + m(3, 1) * v + m(3, 3);
    if !(w.is_finite() && w > 0.0) {
        return None;
    }
    let z = (m(2, 0) * u + m(2, 1) * v + m(2, 3)) / w;
    if !z.is_finite() {
        return None;
    }
    let z_mag = (m(2, 0) * u).abs() + (m(2, 1) * v).abs() + m(2, 3).abs();
    let w_mag = (m(3, 0) * u).abs() + (m(3, 1) * v).abs() + m(3, 3).abs();
    let scale = (z_mag + z.abs() * w_mag) / w;
    let scale = if scale.is_finite() { scale } else { z.abs() };
    Some((z, scale))
}

/// Computes `z(x, y)` of a supporting `Matrix3d` in post-projective device
/// space at `(x, y)` in `f64`, or `None` if edge-on/singular.
fn support_depth_at(support: Matrix3d, to_device: Affine, dx: f64, dy: f64) -> Option<f64> {
    support_depth_with_scale(support, to_device, dx, dy).map(|(z, _)| z)
}

/// `polygon`, in device space, lifted onto `support`'s plane: each vertex
/// with its post-projective depth. `None` when a vertex has no depth there
/// (the plane is seen edge on, so the polygon covers no area), rather than
/// a made-up depth that would sort it against its neighbours.
fn lift(support: Matrix3d, to_device: Affine, polygon: &[[f64; 2]]) -> Option<Vec<[f64; 3]>> {
    polygon
        .iter()
        .map(|&[x, y]| Some([x, y, support_depth_at(support, to_device, x, y)?]))
        .collect()
}

/// How close two post-projective depths may be and still count as one in
/// [`LastContext::hit`]: `f64` rounding on their magnitudes, a little wider
/// than the ordering's own (`scene::Splitter::distance`), so planes the
/// drawing finds coplanar are coplanar here too.
fn depth_tie_tolerance(za: f64, scale_a: f64, zb: f64, scale_b: f64) -> f64 {
    let scale = scale_a.max(scale_b) + (za - zb).abs();
    64.0 * f64::EPSILON * scale
}

/// Projects a plane's 3D quad to post-projective device coordinates `[x, y, z]`.
fn plane_post_projective_3d(plane: &ContextPlane, to_device: Affine) -> Option<Vec<[f64; 3]>> {
    if let Some(piece) = &plane.piece {
        if piece.len() < 3 {
            return None;
        }
        let device: Vec<[f64; 2]> = piece
            .iter()
            .map(|&p| {
                let d = to_device.map_point(p);
                [f64::from(d.x), f64::from(d.y)]
            })
            .collect();
        return lift(plane.support.unwrap_or(plane.transform), to_device, &device);
    }
    let rect = plane.draw_rect();
    if !(rect.width > 0.0 && rect.height > 0.0 && crate::geometry::is_finite(rect)) {
        return None;
    }
    let mat = Matrix3d::from(to_device) * plane.transform;
    let clipped = clip_near_quad(mat, rect)?;
    (clipped.len() >= 3).then_some(clipped)
}

/// The plane `support` draws its `z = 0` on, mapped by `to_device`, in
/// post-projective device space: `(normal, centre)`, the normal of unit length
/// with `normal[2] >= 0`, so `normal · (p - centre) < 0` is behind the plane
/// (smaller `z`). `centre` is a point of the plane drawn in front of the eye,
/// the first of `rect`'s centre and corners that is.
///
/// Exact in `f64`, with no point projected to find the normal: the image of
/// `z = 0` is the projective plane through the columns `x`, `y` and `w` of
/// the matrix, whose dual is their generalised cross product. `None` for a
/// plane seen edge on, or one wholly behind the eye.
#[allow(clippy::many_single_char_names)]
fn plane_equation(
    support: Matrix3d,
    to_device: Affine,
    rect: Rectangle,
) -> Option<([f64; 3], [f64; 3])> {
    let m = (Matrix3d::from(to_device) * support).to_array_f64();
    let column = |c: usize| [m[c * 4], m[c * 4 + 1], m[c * 4 + 2], m[c * 4 + 3]];
    let (a, b, c) = (column(0), column(1), column(3));
    // The 3×3 minor of the 4×3 matrix `[a b c]` without row `skip`.
    let minor = |skip: usize| {
        let rows: Vec<usize> = (0..4).filter(|&r| r != skip).collect();
        let at = |i: usize, v: [f64; 4]| v[rows[i]];
        at(0, a) * (at(1, b) * at(2, c) - at(2, b) * at(1, c))
            - at(0, b) * (at(1, a) * at(2, c) - at(2, a) * at(1, c))
            + at(0, c) * (at(1, a) * at(2, b) - at(2, a) * at(1, b))
    };
    // `π · (x, y, z, 1) = 0` on the plane.
    let pi = [minor(0), -minor(1), minor(2), -minor(3)];
    let length = (pi[0] * pi[0] + pi[1] * pi[1] + pi[2] * pi[2]).sqrt();
    if !(length.is_finite() && length > 0.0) {
        return None;
    }
    let sign = if pi[2] < 0.0 { -1.0 } else { 1.0 };
    let normal = [pi[0], pi[1], pi[2]].map(|v| sign * v / length);
    let rect = if crate::geometry::is_finite(rect) {
        rect
    } else {
        Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0))
    };
    let centre = [
        rect.center(),
        rect.position(),
        Point::new(rect.x + rect.width, rect.y),
        Point::new(rect.x, rect.y + rect.height),
        Point::new(rect.x + rect.width, rect.y + rect.height),
    ]
    .into_iter()
    .find_map(|p| {
        let (u, v) = (f64::from(p.x), f64::from(p.y));
        let [x, y, z, w] = [0, 1, 2, 3].map(|r| m[r] * u + m[4 + r] * v + m[12 + r]);
        let projected = [x / w, y / w, z / w];
        (w > 0.0 && projected.iter().all(|v| v.is_finite())).then_some(projected)
    })?;
    Some((normal, centre))
}

/// The plane equation of `marker`'s supporting plane: see [`plane_equation`].
fn marker_plane_equation(marker: &ContextPlane, to_device: Affine) -> Option<([f64; 3], [f64; 3])> {
    plane_equation(
        marker.support.unwrap_or(marker.transform),
        to_device,
        marker.draw_rect(),
    )
}

/// Clips a 3D post-projective convex polygon, its edges tagged `tags`, to the
/// half-space strictly behind `marker` (`normal · (p - centre) <= tol`, with
/// `normal[2] >= 0`). Returns `None` if wholly in front, or
/// `Some(clipped_2d, edge_tags)`: kept edges keep their tags (a BSP split
/// stays crisp), and only the new cut along the marker's plane is tagged
/// `Edge::Original`.
#[allow(clippy::many_single_char_names)]
fn clip_behind_marker_3d(
    verts: &[[f64; 3]],
    tags: &[scene::Edge],
    normal: [f64; 3],
    centre: [f64; 3],
    allow_coplanar: bool,
) -> Option<(Vec<[f64; 2]>, Vec<scene::Edge>)> {
    let n = verts.len();
    if n < 3 || tags.len() != n {
        return None;
    }
    let dist = |p: [f64; 3]| -> (f64, f64) {
        let mut d = 0.0;
        let mut scale = 0.0;
        for k in 0..3 {
            let away = p[k] - centre[k];
            d += normal[k] * away;
            scale += normal[k].abs() * (p[k].abs() + centre[k].abs() + away.abs());
        }
        (d, (16.0 * f64::EPSILON * scale).max(1e-9))
    };
    let ds: Vec<(f64, f64)> = verts.iter().map(|&p| dist(p)).collect();
    let any_behind = ds.iter().any(|&(d, tol)| d < -tol);
    let any_front = ds.iter().any(|&(d, tol)| d > tol);
    let whole = || (verts.iter().map(|v| [v[0], v[1]]).collect(), tags.to_vec());
    if !any_behind && !any_front {
        // Coplanar with marker.
        return allow_coplanar.then(whole);
    }
    if !any_behind {
        // Wholly in front of marker.
        return None;
    }
    if !any_front {
        // Wholly behind marker.
        return Some(whole());
    }
    // Spanning: clip to `d <= 0`.
    let mut out_poly = Vec::with_capacity(n + 1);
    let mut out_tags = Vec::with_capacity(n + 1);
    for i in 0..n {
        let j = (i + 1) % n;
        let a = verts[i];
        let b = verts[j];
        let (da, ta) = ds[i];
        let (db, tb) = ds[j];
        if da <= ta {
            out_poly.push([a[0], a[1]]);
            // From a vertex on the marker's plane towards the front, the
            // outline runs along the new cut.
            out_tags.push(if da >= -ta && db > tb {
                scene::Edge::Original
            } else {
                tags[i]
            });
        }
        if (da > ta && db < -tb) || (da < -ta && db > tb) {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            let cut = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            out_poly.push(cut);
            // Entering the back: the rest of edge `i`. Leaving it: the cut.
            out_tags.push(if da > ta {
                tags[i]
            } else {
                scene::Edge::Original
            });
        }
    }
    (out_poly.len() >= 3).then_some((out_poly, out_tags))
}

/// Checks whether candidate plane `cand` can lie behind reference plane `ref_plane`
/// (in `f64`, conservative for glass dependency graph construction).
pub(crate) fn can_be_behind(
    cand: &ContextPlane,
    cand_painting: usize,
    ref_plane: &ContextPlane,
    ref_painting: usize,
    to_device: Affine,
    region: [i32; 4],
) -> bool {
    if cand.block > ref_plane.block {
        return false;
    }
    let Some(cand_bbox) = plane_device_bbox(cand, to_device) else {
        return false;
    };
    if cand_bbox[2] <= region[0]
        || cand_bbox[0] >= region[2]
        || cand_bbox[3] <= region[1]
        || cand_bbox[1] >= region[3]
    {
        return false;
    }
    if cand.block < ref_plane.block {
        return true;
    }
    // Same block: test 3D depth against ref_plane's supporting plane.
    let Some((normal, centre)) = marker_plane_equation(ref_plane, to_device) else {
        return cand_painting < ref_painting;
    };
    let Some(verts) = plane_post_projective_3d(cand, to_device) else {
        return false;
    };
    clip_behind_marker_3d(
        &verts,
        &vec![scene::Edge::Original; verts.len()],
        normal,
        centre,
        cand_painting < ref_painting,
    )
    .is_some()
}

/// Builds back-to-front convex [`DeviceFragment`]s for `planes` mapped through
/// `to_device`, clipped against each plane's `ClipPolygon` and optionally cut
/// to the region strictly behind `marker`.
///
/// `painting_order` (when `Some`) gives each plane's original painting rank so
/// coplanar ties follow semantic painting order even when roles were reordered.
#[allow(clippy::too_many_lines)]
pub(crate) fn build_fragments(
    planes: &[ContextPlane],
    to_device: Affine,
    painting_order: Option<&[usize]>,
    marker: Option<usize>,
    budget: &mut scene::Budget,
) -> Vec<DeviceFragment> {
    if planes.is_empty() {
        return Vec::new();
    }
    let marker_block = marker.map(|m| planes[m].block);
    let marker_paint = marker.map(|m| painting_order.map_or(m, |p| p[m]));
    let marker_eq = marker.and_then(|m| marker_plane_equation(&planes[m], to_device));

    // Precompute device-space clip half-planes per plane.
    let mut clips: Vec<Option<Vec<[f64; 3]>>> = Vec::with_capacity(planes.len());
    let mut clip_empty: Vec<bool> = vec![false; planes.len()];
    for (i, plane) in planes.iter().enumerate() {
        if let Some(clip) = &plane.clip {
            if let Some(hp) = clip_half_planes_f64(clip, to_device) {
                clips.push(Some(hp));
            } else {
                clips.push(None);
                clip_empty[i] = true;
            }
        } else {
            clips.push(None);
        }
    }

    // Group active plane indices by `block` (ascending) and painting order within block.
    let mut order: Vec<usize> = (0..planes.len())
        .filter(|&i| {
            if Some(i) == marker {
                return false;
            }
            if planes[i].sample_only || clip_empty[i] || !planes[i].as_scene_plane().is_shown() {
                return false;
            }
            if let Some(mb) = marker_block
                && planes[i].block > mb
            {
                return false;
            }
            true
        })
        .collect();
    order.sort_by_key(|&i| (planes[i].block, painting_order.map_or(i, |p| p[i]), i));

    let dev_mat = Matrix3d::from(to_device);
    let mut fragments = Vec::new();

    let mut pos = 0;
    while pos < order.len() {
        let block = planes[order[pos]].block;
        let end = order[pos..]
            .iter()
            .position(|&i| planes[i].block != block)
            .map_or(order.len(), |offset| pos + offset);
        let group = &order[pos..end];
        pos = end;

        if marker.is_none() {
            for &i in group {
                if let Some(slot) = &planes[i].budget_slot {
                    slot.record_once(*budget);
                }
            }
        }

        let in_marker_block = marker_block == Some(block);

        // If every plane in this block carries a pre-ordered `piece`, emit directly.
        if group.iter().all(|&i| planes[i].piece.is_some()) {
            for &i in group {
                let Some(piece) = &planes[i].piece else {
                    continue;
                };
                if in_marker_block && let Some((normal, centre)) = marker_eq {
                    let allow_cop =
                        painting_order.map_or(i, |p| p[i]) < marker_paint.unwrap_or(usize::MAX);
                    if let Some(verts) = plane_post_projective_3d(&planes[i], to_device)
                        && let Some((poly, tags)) = clip_behind_marker_3d(
                            &verts,
                            &vec![scene::Edge::Original; verts.len()],
                            normal,
                            centre,
                            allow_cop,
                        )
                        && let Some(frag) =
                            DeviceFragment::from_polygon(i, poly, tags, clips[i].as_deref())
                    {
                        fragments.push(frag);
                    }
                    continue;
                }
                let poly: Vec<[f64; 2]> = piece
                    .iter()
                    .map(|&p| {
                        let d = to_device.map_point(p);
                        [f64::from(d.x), f64::from(d.y)]
                    })
                    .collect();
                let tags = vec![scene::Edge::Original; poly.len()];
                if let Some(frag) = DeviceFragment::from_polygon(i, poly, tags, clips[i].as_deref())
                {
                    fragments.push(frag);
                }
            }
            continue;
        }

        // Planes sharing a `support` matrix lie in one plane of the outer
        // context by construction: one class each, found by hashing.
        let (support_classes, distinct_supports) = support_classes(planes, group);
        let has_shared_support = support_classes.iter().flatten().count() > distinct_supports;

        let mut block_frags = Vec::with_capacity(group.len());
        if has_shared_support {
            let single_coplanar_class =
                distinct_supports == 1 && support_classes.iter().all(Option::is_some);

            let mut items = Vec::with_capacity(group.len());
            for (slot, &i) in group.iter().enumerate() {
                let p = &planes[i];
                let Some((mut poly, mut tags)) = project_plane_2d(p, to_device) else {
                    continue;
                };
                if polygon_twice_area(&poly) < 0.0 {
                    reverse_polygon(&mut poly, &mut tags);
                }
                if in_marker_block && let Some((normal, centre)) = marker_eq {
                    let allow_cop =
                        painting_order.map_or(i, |po| po[i]) < marker_paint.unwrap_or(usize::MAX);
                    let Some(verts) = lift(p.support.unwrap_or(p.transform), to_device, &poly)
                    else {
                        continue;
                    };
                    let Some((bp, bt)) =
                        clip_behind_marker_3d(&verts, &tags, normal, centre, allow_cop)
                    else {
                        continue;
                    };
                    poly = bp;
                    tags = bt;
                }
                if single_coplanar_class {
                    if let Some(df) =
                        DeviceFragment::from_polygon(i, poly, tags, clips[i].as_deref())
                    {
                        block_frags.push(df);
                    }
                } else {
                    let sup = p.support.unwrap_or(p.transform);
                    let eq = plane_equation(sup, to_device, p.draw_rect());
                    let Some(verts) = lift(sup, to_device, &poly) else {
                        continue;
                    };
                    items.push(NestedItem {
                        plane: i,
                        order: slot,
                        verts,
                        tags,
                        eq,
                        support_class: support_classes[slot],
                    });
                }
            }
            if !single_coplanar_class {
                for item in order_nested(items, budget) {
                    if let Some(df) = DeviceFragment::from_polygon(
                        item.plane,
                        item.polygon(),
                        item.tags,
                        clips[item.plane].as_deref(),
                    ) {
                        block_frags.push(df);
                    }
                }
            }
        } else {
            // Build `scene::Plane` slice in device space and run `scene::order` (BSP).
            let mut scene_planes = Vec::with_capacity(group.len());
            let mut original_idx = Vec::with_capacity(group.len());
            for &i in group {
                let p = &planes[i];
                let rect = p.draw_rect();
                if !(rect.width > 0.0 && rect.height > 0.0 && crate::geometry::is_finite(rect)) {
                    continue;
                }
                scene_planes.push(scene::Plane {
                    transform: dev_mat * p.transform,
                    bounds: rect,
                    backface: p.backface,
                });
                original_idx.push(i);
            }
            if scene_planes.is_empty() {
                continue;
            }
            // In `f64` throughout: a corner the eye's plane cuts can lie far
            // off screen, where `f32` would move it.
            let ordered = scene::order_deep(&scene_planes, 1.0, budget);
            block_frags.reserve(ordered.len());
            for frag in ordered {
                let plane_idx = original_idx[frag.plane];
                let poly: Vec<[f64; 2]> = frag.vertices.iter().map(|&[x, y, _]| [x, y]).collect();
                let mut tags = frag.edges;
                mark_internal_tile_splits(&planes[plane_idx], to_device, &poly, &mut tags);
                if in_marker_block && let Some((normal, centre)) = marker_eq {
                    let allow_cop = painting_order.map_or(plane_idx, |p| p[plane_idx])
                        < marker_paint.unwrap_or(usize::MAX);
                    let own = &planes[plane_idx];
                    if let Some(verts) =
                        lift(own.support.unwrap_or(own.transform), to_device, &poly)
                        && let Some((behind_poly, behind_tags)) =
                            clip_behind_marker_3d(&verts, &tags, normal, centre, allow_cop)
                        && let Some(df) = DeviceFragment::from_polygon(
                            plane_idx,
                            behind_poly,
                            behind_tags,
                            clips[plane_idx].as_deref(),
                        )
                    {
                        block_frags.push(df);
                    }
                } else if let Some(df) =
                    DeviceFragment::from_polygon(plane_idx, poly, tags, clips[plane_idx].as_deref())
                {
                    block_frags.push(df);
                }
            }
        }
        if block_frags
            .iter()
            .any(|f| !planes[f.plane].nested_order.is_empty())
        {
            reorder_nested(&mut block_frags, planes, to_device, 0, budget);
        }
        fragments.extend(block_frags);
    }
    weld_shared_edges(&mut fragments);
    fragments
}

/// Where two fragments meet along a whole edge — the faces of a cube, the
/// halves of a fold, two abutting planes — each would ramp its own coverage
/// across it, and at a fractional position the background shows through,
/// up to a quarter at the middle of a pixel. Their shared edge is drawn as
/// a cut within one plane is: each pixel to one side only (`Split`, by the
/// top-left rule), its two half-planes exact negations of each other.
///
/// An edge is shared when the other fragment runs it the other way (lies
/// on its other side) between the same ends, to within 1/4096 px; those
/// ends are then made one exact point. A plane that only partly meets
/// another along an edge (a T-junction) keeps its ramp there.
fn weld_shared_edges(fragments: &mut [DeviceFragment]) {
    type Key = (i64, i64);
    const SNAP: f64 = 4096.0;
    let key = |p: [f64; 2]| ((p[0] * SNAP).round() as i64, (p[1] * SNAP).round() as i64);
    let mut open: std::collections::HashMap<(Key, Key), (usize, usize)> =
        std::collections::HashMap::new();
    let mut welds = Vec::new();
    for (this, fragment) in fragments.iter().enumerate() {
        let count = fragment.polygon.len();
        for edge in 0..count {
            if fragment.edge_tags[edge] != scene::Edge::Original {
                continue;
            }
            let start = key(fragment.polygon[edge]);
            let end = key(fragment.polygon[(edge + 1) % count]);
            if start == end {
                continue;
            }
            match open.remove(&(end, start)) {
                Some((other, other_edge)) if other != this => {
                    welds.push((this, edge, other, other_edge));
                }
                Some(same) => {
                    open.insert((end, start), same);
                }
                None => {
                    open.insert((start, end), (this, edge));
                }
            }
        }
    }
    if welds.is_empty() {
        return;
    }
    // One exact point for each welded end, whichever fragment named it
    // first, in every fragment that has it (the cuts meeting there too).
    let mut points: std::collections::HashMap<Key, [f64; 2]> = std::collections::HashMap::new();
    let mut touched = vec![false; fragments.len()];
    for &(this, edge, other, other_edge) in &welds {
        for (fragment, edge) in [(this, edge), (other, other_edge)] {
            let count = fragments[fragment].polygon.len();
            for vertex in [edge, (edge + 1) % count] {
                let at = fragments[fragment].polygon[vertex];
                points.entry(key(at)).or_insert(at);
            }
            fragments[fragment].edge_tags[edge] = scene::Edge::Split;
            touched[fragment] = true;
        }
    }
    for (fragment, touched) in fragments.iter_mut().zip(&mut touched) {
        for vertex in &mut fragment.polygon {
            if let Some(&point) = points.get(&key(*vertex))
                && point != *vertex
            {
                *vertex = point;
                *touched = true;
            }
        }
    }
    for (fragment, touched) in fragments.iter_mut().zip(touched) {
        if !touched {
            continue;
        }
        if let Some(welded) = DeviceFragment::from_polygon(
            fragment.plane,
            fragment.polygon.clone(),
            fragment.edge_tags.clone(),
            None,
        ) {
            *fragment = welded;
        }
    }
}

/// The class of each plane of `group` by its `support` matrix (equal
/// matrices, one class), and how many classes there are.
fn support_classes(planes: &[ContextPlane], group: &[usize]) -> (Vec<Option<usize>>, usize) {
    let mut seen = std::collections::HashMap::new();
    let classes = group
        .iter()
        .map(|&i| {
            let key = planes[i].support?.to_array_f64().map(support_key);
            let next = seen.len();
            Some(*seen.entry(key).or_insert(next))
        })
        .collect();
    (classes, seen.len())
}

/// A matrix entry as a hash key: equal values, equal keys (`0.0` and
/// `-0.0` alike).
fn support_key(value: f64) -> u64 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

type NestedPlaneEq = ([f64; 3], [f64; 3]);

/// A device fragment ordered by [`scene::order_pieces`] against its
/// neighbours in a plane known exactly: its support's, or a nested
/// context's.
struct NestedItem {
    plane: usize,
    order: usize,
    verts: Vec<[f64; 3]>,
    tags: Vec<scene::Edge>,
    eq: Option<NestedPlaneEq>,
    support_class: Option<usize>,
}

impl NestedItem {
    fn polygon(&self) -> Vec<[f64; 2]> {
        self.verts.iter().map(|&[x, y, _]| [x, y]).collect()
    }
}

impl scene::Piece for NestedItem {
    fn vertices(&self) -> &[[f64; 3]] {
        &self.verts
    }

    fn edges(&self) -> &[scene::Edge] {
        &self.tags
    }

    fn cut(&self, verts: Vec<[f64; 3]>, tags: Vec<scene::Edge>) -> Self {
        Self {
            plane: self.plane,
            order: self.order,
            verts,
            tags,
            eq: self.eq,
            support_class: self.support_class,
        }
    }

    fn painting_order(&self) -> usize {
        self.order
    }

    /// The exact plane only: a piece without one (a sliver seen edge on)
    /// cuts nothing, and is ordered with its neighbours.
    fn plane(&self) -> Option<scene::Splitter> {
        self.eq
            .map(|(normal, centre)| scene::Splitter { normal, centre })
    }

    fn coplanar_class(&self) -> Option<usize> {
        self.support_class
    }
}

/// `items` back to front, in painting order where coplanar: their position
/// in `items` is that order.
fn order_nested(mut items: Vec<NestedItem>, budget: &mut scene::Budget) -> Vec<NestedItem> {
    for (index, item) in items.iter_mut().enumerate() {
        item.order = index;
    }
    scene::order_pieces(items, budget)
}

/// Re-orders contiguous runs of coplanar fragments that share a nested 3D
/// context scope (`nested_order[level].0`) using their preserved nested 3D
/// plane equations (`nested_order[level].1`), keeping each fragment's exact
/// outer 2D polygon intact, recursively for deeper nested contexts.
fn reorder_nested(
    frags: &mut Vec<DeviceFragment>,
    planes: &[ContextPlane],
    to_device: Affine,
    level: usize,
    budget: &mut scene::Budget,
) {
    if frags.len() < 2 {
        return;
    }
    let mut out = Vec::with_capacity(frags.len());
    let mut i = 0;
    while i < frags.len() {
        let Some((scope_id, _)) = planes[frags[i].plane].nested_order.get(level).copied() else {
            out.push(frags[i].clone());
            i += 1;
            continue;
        };
        let start = i;
        while i < frags.len()
            && planes[frags[i].plane]
                .nested_order
                .get(level)
                .is_some_and(|(s, _)| *s == scope_id)
        {
            i += 1;
        }
        let run = &frags[start..i];
        if run.len() < 2 {
            out.push(run[0].clone());
            continue;
        }
        let items: Vec<NestedItem> = run
            .iter()
            .enumerate()
            .filter_map(|(order, f)| {
                let p = &planes[f.plane];
                let (_, nested_mat) = p.nested_order[level];
                let eq = plane_equation(nested_mat, to_device, p.draw_rect());
                let verts = lift(nested_mat, to_device, &f.polygon)?;
                Some(NestedItem {
                    plane: f.plane,
                    order,
                    verts,
                    tags: f.edge_tags.clone(),
                    eq,
                    support_class: None,
                })
            })
            .collect();
        let ordered = order_nested(items, budget);
        let mut sub_out = Vec::with_capacity(ordered.len());
        for item in ordered {
            if let Some(df) =
                DeviceFragment::from_polygon(item.plane, item.polygon(), item.tags, None)
            {
                sub_out.push(df);
            }
        }
        reorder_nested(&mut sub_out, planes, to_device, level + 1, budget);
        out.extend(sub_out);
    }
    *frags = out;
}

// ---------------------------------------------------------------------------
// CPU 3D Context & Glass-Run Preparation and Rasterisation
// ---------------------------------------------------------------------------

#[cfg(feature = "tiny-skia")]
type SampleRead = (Size<u32>, Option<crate::sampling::WindowRead>);

/// A 3D context prepared for CPU rasterisation.
#[cfg(any(feature = "tiny-skia", test))]
#[derive(Clone)]
pub(crate) struct Prepared {
    /// Device pixels the context may write, on whole pixels.
    pub(crate) device: Rectangle,
    pub(crate) to_device: Affine,
    pub(crate) fragments: Vec<DeviceFragment>,
    #[cfg(feature = "tiny-skia")]
    reads: std::cell::RefCell<Vec<Option<SampleRead>>>,
}

#[cfg(feature = "tiny-skia")]
impl Prepared {
    /// Lightweight sampling context for [`sample_at`]: initialises only the
    /// device transform and lazy per-plane reads, without building fragments,
    /// spending `order_budget`, or locking any plane's `BudgetSlot`.
    pub(crate) fn for_sampling(to_device: Affine, planes: usize) -> Self {
        Self {
            device: Rectangle::default(),
            to_device,
            fragments: Vec::new(),
            reads: std::cell::RefCell::new(vec![None; planes]),
        }
    }
}

/// Orders `planes` (in `painting_order` when given; `marker` names the
/// glass marker plane, if any) and prepares the fragments that land in
/// `clip`, in device pixels, for CPU rasterisation. `None` when nothing does.
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) fn prepare_with_options(
    planes: &[ContextPlane],
    to_device: Affine,
    clip: Rectangle,
    painting_order: Option<&[usize]>,
    marker: Option<usize>,
    budget: &mut scene::Budget,
) -> Option<Prepared> {
    let fragments = build_fragments(planes, to_device, painting_order, marker, budget);
    if fragments.is_empty() {
        return None;
    }
    let clip_x0 = f64::from(clip.x).floor();
    let clip_y0 = f64::from(clip.y).floor();
    let clip_x1 = (f64::from(clip.x) + f64::from(clip.width)).ceil();
    let clip_y1 = (f64::from(clip.y) + f64::from(clip.height)).ceil();
    if !(clip_x0.is_finite()
        && clip_y0.is_finite()
        && clip_x1.is_finite()
        && clip_y1.is_finite()
        && clip_x0 < clip_x1
        && clip_y0 < clip_y1)
    {
        return None;
    }
    let mut x0 = f64::INFINITY;
    let mut y0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    for frag in &fragments {
        x0 = x0.min(f64::from(frag.bbox[0]));
        y0 = y0.min(f64::from(frag.bbox[1]));
        x1 = x1.max(f64::from(frag.bbox[2]));
        y1 = y1.max(f64::from(frag.bbox[3]));
    }
    let left = x0.max(clip_x0);
    let top = y0.max(clip_y0);
    let right = x1.min(clip_x1);
    let bottom = y1.min(clip_y1);
    if !(left < right && top < bottom) {
        return None;
    }
    let device = Rectangle::new(
        Point::new(left as f32, top as f32),
        Size::new((right - left) as f32, (bottom - top) as f32),
    );
    if !(device.width > 0.0 && device.height > 0.0) {
        return None;
    }
    Some(Prepared {
        device,
        to_device,
        fragments,
        #[cfg(feature = "tiny-skia")]
        reads: std::cell::RefCell::new(vec![None; planes.len()]),
    })
}

/// Plane `index`'s sample at pixel `(px, py)` in premultiplied BGRA steps
/// (`0..=255`), opacity applied once for `RunOp::Over`.
#[cfg(feature = "tiny-skia")]
pub(crate) fn sample_at(
    prepared: &Prepared,
    planes: &[ContextPlane],
    textures: &[Option<crate::resample::Texels<'_>>],
    index: usize,
    px: i32,
    py: i32,
) -> [f64; 4] {
    use crate::resample::Kernel;
    // Each plane's read is made the first time a pixel needs it (and again
    // only if its texture changes size), so a pixel costs the planes it
    // reads, not every plane.
    let read = |i: usize| {
        let texture = textures[i].as_ref()?;
        let mut reads = prepared.reads.borrow_mut();
        if reads[i]
            .as_ref()
            .is_none_or(|(size, _)| *size != texture.size)
        {
            reads[i] = Some((
                texture.size,
                crate::sampling::WindowRead::new(&planes[i], prepared.to_device, texture.size),
            ));
        }
        reads[i].and_then(|(_, read)| read)
    };
    let pixel = (i64::from(px), i64::from(py));
    let plane = &planes[index];
    let point = || {
        let owner = crate::sampling::owner(
            index,
            pixel,
            |i| planes[i].sample_family,
            read,
            planes.len(),
        )?;
        let texels = textures[owner].as_ref()?;
        let read = read(owner)?;
        let (x, y) = read.point(pixel, plane.filter == crate::FilterQuality::Snap)?;
        let value = texels.sample_domain(
            Kernel::for_filter(plane.filter),
            x,
            y,
            read.offset,
            read.grid,
            read.domain,
        );
        Some(value)
    };
    let Some(colour) = point() else {
        return [0.0; 4];
    };
    let opacity = match plane.op {
        RunOp::Over | RunOp::Blend { .. } => f64::from(plane.opacity.clamp(0.0, 1.0)),
        RunOp::Replace { .. } => 1.0,
    };
    let a = colour[3].clamp(0.0, 255.0);
    let held = |c: f32| f64::from(c.clamp(0.0, a)) * opacity;
    [held(colour[0]), held(colour[1]), held(colour[2]), held(a)]
}

/// Evaluates rounded-corner coverage of `plane` at device pixel centre `(cx, cy)`.
#[cfg(feature = "tiny-skia")]
fn corner_coverage(plane: &ContextPlane, from_device: Option<Homography>, cx: f32, cy: f32) -> f32 {
    let shape = plane.shape();
    let radii = crate::geometry::clamp_corners(shape.size(), plane.corners.radii());
    if !crate::geometry::rounds(radii) {
        return 1.0;
    }
    let Some(from_device) = from_device else {
        return 1.0;
    };
    let device = Point::new(cx, cy);
    let Some(local) = from_device.map_point(device) else {
        return 0.0;
    };
    let jacobian = crate::geometry::jacobian(from_device, device);
    crate::geometry::rounded_coverage_corners(
        Point::new(local.x - shape.x, local.y - shape.y),
        shape.size(),
        radii,
        jacobian,
    )
}

#[cfg(feature = "tiny-skia")]
fn from_device_homography(plane: &ContextPlane, to_device: Affine) -> Option<Homography> {
    (Homography::from(to_device) * plane.transform.flatten()).inverse()
}

/// Quantises a premultiplied encoded `0..=1` RGBA pixel to `[u8; 4]` with
/// `c <= a` clamped.
#[cfg(feature = "tiny-skia")]
#[inline]
pub(crate) fn quantise_premultiplied_rgba(rgba: [f32; 4]) -> [u8; 4] {
    let a = (rgba[3].clamp(0.0, 1.0) * 255.0 + 0.5)
        .floor()
        .clamp(0.0, 255.0) as u8;
    let ch = |v: f32| {
        ((v.clamp(0.0, 1.0) * 255.0 + 0.5)
            .floor()
            .clamp(0.0, f32::from(a))) as u8
    };
    [ch(rgba[0]), ch(rgba[1]), ch(rgba[2]), a]
}

/// Rasterises `prepared` over transparent into straight-alpha RGBA8 bytes for
/// `TinySkiaCacheStore::rasterise_context`.
#[cfg(feature = "tiny-skia")]
#[allow(clippy::cast_possible_wrap)]
pub(crate) fn rasterise(
    prepared: &Prepared,
    planes: &[ContextPlane],
    textures: &[Option<crate::resample::Texels<'_>>],
) -> Vec<u8> {
    let device = prepared.device;
    let width = device.width as usize;
    let height = device.height as usize;
    let origin = (device.x as i32, device.y as i32);
    let mut accum = vec![[0.0_f32; 4]; width * height];

    let from_devices: Vec<Option<Homography>> = planes
        .iter()
        .map(|p| from_device_homography(p, prepared.to_device))
        .collect();

    for frag in &prepared.fragments {
        let p = &planes[frag.plane];
        let fx0 = frag.bbox[0].max(origin.0);
        let fy0 = frag.bbox[1].max(origin.1);
        let fx1 = frag.bbox[2].min(origin.0 + width as i32);
        let fy1 = frag.bbox[3].min(origin.1 + height as i32);
        if fx0 >= fx1 || fy0 >= fy1 {
            continue;
        }
        let from_dev = from_devices[frag.plane];
        for py in fy0..fy1 {
            let cy = f64::from(py) + 0.5;
            let row_off = (py - origin.1) as usize * width;
            for px in fx0..fx1 {
                let cx = f64::from(px) + 0.5;
                let edge_cov = frag.edge_coverage(cx, cy);
                if edge_cov <= 0.0 {
                    continue;
                }
                let cov = (edge_cov as f32) * corner_coverage(p, from_dev, cx as f32, cy as f32);
                if cov <= 0.0 {
                    continue;
                }
                let bgra = sample_at(prepared, planes, textures, frag.plane, px, py);
                let src = [
                    (bgra[2] / 255.0) as f32,
                    (bgra[1] / 255.0) as f32,
                    (bgra[0] / 255.0) as f32,
                    (bgra[3] / 255.0) as f32,
                ];
                let dst = &mut accum[row_off + (px - origin.0) as usize];
                match p.op {
                    RunOp::Over => {
                        let s = src.map(|c| c * cov);
                        let keep = 1.0 - s[3];
                        for c in 0..4 {
                            dst[c] = s[c] + keep * dst[c];
                        }
                    }
                    RunOp::Replace { opacity, blend } => {
                        let o = opacity.clamp(0.0, 1.0) * cov;
                        if blend.is_normal() {
                            let keep = 1.0 - o;
                            for c in 0..4 {
                                dst[c] = src[c] * o + keep * dst[c];
                            }
                        } else {
                            let s = src.map(|c| f64::from(c) * f64::from(o));
                            let out = iced_animate::compositing::blend::composite_srgb_premul_f64(
                                blend,
                                dst.map(f64::from),
                                s,
                            );
                            *dst = out.map(|v| v as f32);
                        }
                    }
                    RunOp::Blend { mode } => {
                        let s = src.map(|c| f64::from(c) * f64::from(cov));
                        let out = iced_animate::compositing::blend::composite_srgb_premul_f64(
                            mode,
                            dst.map(f64::from),
                            s,
                        );
                        *dst = out.map(|v| v as f32);
                    }
                }
            }
        }
    }

    let mut out = vec![0_u8; width * height * 4];
    for (idx, rgba) in accum.into_iter().enumerate() {
        let q = quantise_premultiplied_rgba(rgba);
        if q[3] == 0 {
            continue;
        }
        // `write_straight` takes premultiplied BGRA in 0..=255.
        let bgra = [
            f32::from(q[2]),
            f32::from(q[1]),
            f32::from(q[0]),
            f32::from(q[3]),
        ];
        crate::resample::write_straight(&mut out[idx * 4..idx * 4 + 4], bgra, 1.0);
    }
    out
}

#[cfg(feature = "tiny-skia")]
struct IsoLayer {
    id: u32,
    accum: Vec<[f64; 4]>,
    keep: Vec<f64>,
}

/// Premultiplied encoded RGBA8 compositing of `prepared` directly into `rgba`
/// (in-place, sized `size` at global device origin `grid`), supporting both
/// ordinary `Over`/`Replace` planes and grouped glass (`GroupMode`).
#[cfg(feature = "tiny-skia")]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_wrap
)]
pub(crate) fn composite_over(
    prepared: &Prepared,
    planes: &[ContextPlane],
    groups: &[Option<Group>],
    sample_rgba: &dyn Fn(usize, i32, i32) -> [f64; 4],
    rgba: &mut [u8],
    size: Size<u32>,
    grid: (i32, i32),
) {
    let width = size.width as usize;
    let height = size.height as usize;
    if width == 0 || height == 0 {
        return;
    }
    let rx0 = (prepared.device.x as i32).max(grid.0);
    let ry0 = (prepared.device.y as i32).max(grid.1);
    let rx1 = ((prepared.device.x + prepared.device.width) as i32).min(grid.0 + width as i32);
    let ry1 = ((prepared.device.y + prepared.device.height) as i32).min(grid.1 + height as i32);
    if rx0 >= rx1 || ry0 >= ry1 {
        return;
    }

    let rw = (rx1 - rx0) as usize;
    let rh = (ry1 - ry0) as usize;
    let mut accum = vec![[0.0_f64; 4]; rw * rh];
    for py in ry0..ry1 {
        let src_row = (py - grid.1) as usize * width;
        let dst_row = (py - ry0) as usize * rw;
        for px in rx0..rx1 {
            let at = (src_row + (px - grid.0) as usize) * 4;
            accum[dst_row + (px - rx0) as usize] = [
                f64::from(rgba[at]) / 255.0,
                f64::from(rgba[at + 1]) / 255.0,
                f64::from(rgba[at + 2]) / 255.0,
                f64::from(rgba[at + 3]) / 255.0,
            ];
        }
    }

    let from_devices: Vec<Option<Homography>> = planes
        .iter()
        .map(|p| from_device_homography(p, prepared.to_device))
        .collect();

    let mut iso_stack: Vec<IsoLayer> = Vec::new();
    let pop_isolation = |iso_stack: &mut Vec<IsoLayer>, accum: &mut [[f64; 4]]| {
        if let Some(layer) = iso_stack.pop() {
            match iso_stack.last_mut() {
                Some(parent) => {
                    for ((d, s), (dk, sk)) in parent
                        .accum
                        .iter_mut()
                        .zip(&layer.accum)
                        .zip(parent.keep.iter_mut().zip(&layer.keep))
                    {
                        for c in 0..4 {
                            d[c] = s[c] + *sk * d[c];
                        }
                        *dk *= *sk;
                    }
                }
                None => {
                    for ((d, s), &sk) in accum.iter_mut().zip(&layer.accum).zip(&layer.keep) {
                        for c in 0..4 {
                            d[c] = s[c] + sk * d[c];
                        }
                    }
                }
            }
        }
    };
    let sync_isolation = |iso_stack: &mut Vec<IsoLayer>, accum: &mut [[f64; 4]], want: &[u32]| {
        let lcp = iso_stack
            .iter()
            .zip(want)
            .take_while(|(layer, w)| layer.id == **w)
            .count();
        while iso_stack.len() > lcp {
            pop_isolation(iso_stack, accum);
        }
        while iso_stack.len() < want.len() {
            let id = want[iso_stack.len()];
            iso_stack.push(IsoLayer {
                id,
                accum: vec![[0.0_f64; 4]; rw * rh],
                keep: vec![1.0_f64; rw * rh],
            });
        }
    };

    let mut idx = 0;
    while idx < prepared.fragments.len() {
        let first_plane = prepared.fragments[idx].plane;
        sync_isolation(&mut iso_stack, &mut accum, &planes[first_plane].isolation);
        let (target_accum, mut target_keep): (&mut [[f64; 4]], Option<&mut [f64]>) =
            match iso_stack.last_mut() {
                Some(layer) => (layer.accum.as_mut_slice(), Some(layer.keep.as_mut_slice())),
                None => (accum.as_mut_slice(), None),
            };
        if let Some(group) = groups.get(first_plane).copied().flatten() {
            // Collect all contiguous fragments belonging to this group identity.
            let start = idx;
            while idx < prepared.fragments.len()
                && groups
                    .get(prepared.fragments[idx].plane)
                    .copied()
                    .flatten()
                    .is_some_and(|g| g.identity == group.identity)
            {
                idx += 1;
            }
            let batch = &prepared.fragments[start..idx];
            let mut bx0 = i32::MAX;
            let mut by0 = i32::MAX;
            let mut bx1 = i32::MIN;
            let mut by1 = i32::MIN;
            for f in batch {
                bx0 = bx0.min(f.bbox[0]);
                by0 = by0.min(f.bbox[1]);
                bx1 = bx1.max(f.bbox[2]);
                by1 = by1.max(f.bbox[3]);
            }
            bx0 = bx0.max(rx0);
            by0 = by0.max(ry0);
            bx1 = bx1.min(rx1);
            by1 = by1.min(ry1);
            if bx0 >= bx1 || by0 >= by1 {
                continue;
            }
            let opacity = f64::from(group.opacity.clamp(0.0, 1.0));
            for py in by0..by1 {
                let cy = f64::from(py) + 0.5;
                let dst_row = (py - ry0) as usize * rw;
                for px in bx0..bx1 {
                    let cx = f64::from(px) + 0.5;
                    let mut r_cov = 0.0_f64;
                    let mut m_cov = 0.0_f64;
                    let mut f_sample = [0.0_f64; 4];
                    let mut p_sample = [0.0_f64; 4];
                    let mut has_r = false;
                    let mut has_p = false;
                    for frag in batch {
                        if px < frag.bbox[0]
                            || px >= frag.bbox[2]
                            || py < frag.bbox[1]
                            || py >= frag.bbox[3]
                        {
                            continue;
                        }
                        let ec = frag.edge_coverage(cx, cy);
                        if ec <= 0.0 {
                            continue;
                        }
                        let pl = &planes[frag.plane];
                        let cov = ec
                            * f64::from(corner_coverage(
                                pl,
                                from_devices[frag.plane],
                                cx as f32,
                                cy as f32,
                            ));
                        if cov <= 0.0 {
                            continue;
                        }
                        let role = groups[frag.plane].unwrap().role;
                        match role {
                            GroupRole::Reader => {
                                r_cov = (r_cov + cov).min(1.0);
                                if !has_r {
                                    f_sample = sample_rgba(frag.plane, px, py);
                                    has_r = true;
                                }
                            }
                            GroupRole::Picture => {
                                m_cov = (m_cov + cov).min(1.0);
                                if !has_p {
                                    p_sample = sample_rgba(frag.plane, px, py);
                                    has_p = true;
                                }
                            }
                        }
                    }
                    if r_cov <= 0.0 && m_cov <= 0.0 {
                        continue;
                    }
                    let m = m_cov.max(r_cov);
                    let r = r_cov;
                    let behind = 1.0 - p_sample[3];
                    let (value, coverage): ([f64; 4], f64) = match group.mode {
                        GroupMode::BackdropPicture => {
                            let val: [f64; 4] =
                                std::array::from_fn(|c| m * p_sample[c] + r * behind * f_sample[c]);
                            (val, r + (m - r) * p_sample[3])
                        }
                        GroupMode::FilteredGroup => {
                            let val: [f64; 4] = std::array::from_fn(|c| m * p_sample[c]);
                            (val, r + (m - r) * p_sample[3])
                        }
                        GroupMode::MaskedFilteredGroup => {
                            let mask = f_sample[0].clamp(0.0, 1.0);
                            let val: [f64; 4] = std::array::from_fn(|c| m * p_sample[c]);
                            (val, mask * r + (m - r) * p_sample[3])
                        }
                        GroupMode::NamedFilteredGroup => {
                            let val: [f64; 4] = std::array::from_fn(|c| m * p_sample[c]);
                            (val, m * p_sample[3])
                        }
                        GroupMode::NamedBackdropPicture => {
                            let val: [f64; 4] =
                                std::array::from_fn(|c| m * p_sample[c] + r * behind * f_sample[c]);
                            (val, m * p_sample[3] + r * behind * f_sample[3])
                        }
                    };
                    let keep_pane = (1.0 - opacity * coverage).clamp(0.0, 1.0);
                    let source = value.map(|v| v * opacity);
                    let dst_idx = dst_row + (px - rx0) as usize;
                    let dst = &mut target_accum[dst_idx];
                    if group.blend.is_normal() {
                        for c in 0..4 {
                            dst[c] = source[c] + keep_pane * dst[c];
                        }
                    } else {
                        *dst = iced_animate::compositing::blend::composite_srgb_premul_f64(
                            group.blend,
                            *dst,
                            source,
                        );
                    }
                    if let Some(keep_buf) = target_keep.as_deref_mut() {
                        keep_buf[dst_idx] *= keep_pane;
                    }
                }
            }
        } else {
            let frag = &prepared.fragments[idx];
            idx += 1;
            let pl = &planes[frag.plane];
            let fx0 = frag.bbox[0].max(rx0);
            let fy0 = frag.bbox[1].max(ry0);
            let fx1 = frag.bbox[2].min(rx1);
            let fy1 = frag.bbox[3].min(ry1);
            if fx0 >= fx1 || fy0 >= fy1 {
                continue;
            }
            let from_dev = from_devices[frag.plane];
            for py in fy0..fy1 {
                let cy = f64::from(py) + 0.5;
                let dst_row = (py - ry0) as usize * rw;
                for px in fx0..fx1 {
                    let cx = f64::from(px) + 0.5;
                    let ec = frag.edge_coverage(cx, cy);
                    if ec <= 0.0 {
                        continue;
                    }
                    let cov = ec * f64::from(corner_coverage(pl, from_dev, cx as f32, cy as f32));
                    if cov <= 0.0 {
                        continue;
                    }
                    let src = sample_rgba(frag.plane, px, py);
                    let dst_idx = dst_row + (px - rx0) as usize;
                    let dst = &mut target_accum[dst_idx];
                    match pl.op {
                        RunOp::Over => {
                            let s = src.map(|c| c * cov);
                            let keep = (1.0 - s[3]).clamp(0.0, 1.0);
                            for c in 0..4 {
                                dst[c] = s[c] + keep * dst[c];
                            }
                            if let Some(keep_buf) = target_keep.as_deref_mut() {
                                keep_buf[dst_idx] *= keep;
                            }
                        }
                        RunOp::Replace { opacity, blend } => {
                            let o = f64::from(opacity.clamp(0.0, 1.0)) * cov;
                            let keep_pane = (1.0 - o).clamp(0.0, 1.0);
                            let source = src.map(|c| c * o);
                            if blend.is_normal() {
                                for c in 0..4 {
                                    dst[c] = source[c] + keep_pane * dst[c];
                                }
                            } else {
                                *dst = iced_animate::compositing::blend::composite_srgb_premul_f64(
                                    blend, *dst, source,
                                );
                            }
                            if let Some(keep_buf) = target_keep.as_deref_mut() {
                                keep_buf[dst_idx] *= keep_pane;
                            }
                        }
                        RunOp::Blend { mode } => {
                            let source = src.map(|c| c * cov);
                            *dst = iced_animate::compositing::blend::composite_srgb_premul_f64(
                                mode, *dst, source,
                            );
                            if let Some(keep_buf) = target_keep.as_deref_mut() {
                                keep_buf[dst_idx] *= (1.0 - source[3]).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            }
        }
    }

    while !iso_stack.is_empty() {
        pop_isolation(&mut iso_stack, &mut accum);
    }

    // Store, rounding once.
    for py in ry0..ry1 {
        let dst_row = (py - ry0) as usize * rw;
        let grid_row = (py - grid.1) as usize * width;
        for px in rx0..rx1 {
            let value = accum[dst_row + (px - rx0) as usize];
            let at = (grid_row + (px - grid.0) as usize) * 4;
            let a = (value[3].clamp(0.0, 1.0) * 255.0 + 0.5)
                .floor()
                .clamp(0.0, 255.0) as u8;
            let ch = |v: f64| {
                ((v.clamp(0.0, 1.0) * 255.0 + 0.5)
                    .floor()
                    .clamp(0.0, f64::from(a))) as u8
            };
            rgba[at..at + 4].copy_from_slice(&[ch(value[0]), ch(value[1]), ch(value[2]), a]);
        }
    }
}

/// Evaluates one pixel `(px, py)` of `prepared` over transparent into
/// premultiplied encoded RGBA8, used for streamed post-filter evaluation.
#[cfg(feature = "tiny-skia")]
pub(crate) fn composite_pixel_rgba(
    prepared: &Prepared,
    planes: &[ContextPlane],
    groups: &[Option<Group>],
    sample_rgba: &dyn Fn(usize, i32, i32) -> [f64; 4],
    px: i32,
    py: i32,
) -> [u8; 4] {
    let mut out = [0_u8; 4];
    composite_over(
        prepared,
        planes,
        groups,
        sample_rgba,
        &mut out,
        Size::new(1, 1),
        (px, py),
    );
    out
}

/// Materialises one named-source backdrop pixel on CPU (premultiplied encoded RGBA8).
#[cfg(feature = "tiny-skia")]
pub(crate) fn named_source_pixel(
    prepared: &Prepared,
    plane: &ContextPlane,
    texture: Option<crate::resample::Texels<'_>>,
    _read: Option<crate::sampling::WindowRead>,
    px: i32,
    py: i32,
) -> [u8; 4] {
    let Some(frag) = prepared.fragments.first() else {
        return [0; 4];
    };
    let cx = f64::from(px) + 0.5;
    let cy = f64::from(py) + 0.5;
    let ec = frag.edge_coverage(cx, cy);
    if ec <= 0.0 {
        return [0; 4];
    }
    let from_dev = from_device_homography(plane, prepared.to_device);
    let cov = (ec as f32) * corner_coverage(plane, from_dev, cx as f32, cy as f32);
    if cov <= 0.0 {
        return [0; 4];
    }
    let bgra = sample_at(
        prepared,
        std::slice::from_ref(plane),
        std::slice::from_ref(&texture),
        0,
        px,
        py,
    );
    let rgba = [
        (bgra[2] / 255.0) as f32 * cov,
        (bgra[1] / 255.0) as f32 * cov,
        (bgra[0] / 255.0) as f32 * cov,
        (bgra[3] / 255.0) as f32 * cov,
    ];
    quantise_premultiplied_rgba(rgba)
}

// ---------------------------------------------------------------------------
// O(N) f64 3D Hit-Testing
// ---------------------------------------------------------------------------

/// Per-layer capture transform metadata indexed by [`TextureCacheId`](crate::TextureCacheId).
///
/// Stored independently of render-time tile/glass splitting so drag capture
/// and local-viewport projection always see the layer's exact logical plane.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CapturePlane {
    pub(crate) transform: Matrix3d,
    pub(crate) warp: Option<crate::warp::SampleWarp>,
}

/// One logical plane of a 3D rendering context in the context's own local/parent
/// space, retained for `O(N)` `f64` hit-testing.
#[derive(Debug, Clone)]
pub(crate) struct HitPlane {
    pub(crate) owner: crate::TextureCacheId,
    pub(crate) bounds: Rectangle,
    pub(crate) content: Rectangle,
    pub(crate) transform: Matrix3d,
    pub(crate) backface: BackfaceVisibility,
    pub(crate) corners: iced_animate::Corners,
    pub(crate) clip: Option<crate::clip::ClipPolygon>,
    pub(crate) shape: Option<Rectangle>,
    pub(crate) warp: Option<crate::warp::SampleWarp>,
    pub(crate) hit: Option<Rectangle>,
    pub(crate) hit_radii: crate::geometry::Radii,
    /// Optional CSS `clip-path` and its reference box (`content_bounds`)
    /// clipping hit-testing in source-local coordinates (CSS `mask` never
    /// clips pointer events and is excluded here).
    pub(crate) clip_path: Option<(iced_animate::compositing::ClipPath, Rectangle)>,
    pub(crate) support: Option<Matrix3d>,
    pub(crate) nested_order: Vec<(u64, Matrix3d)>,
    pub(crate) block: u32,
}

impl HitPlane {
    #[cfg(test)]
    pub(crate) fn from_context_plane(owner: crate::TextureCacheId, plane: &ContextPlane) -> Self {
        Self {
            owner,
            bounds: plane.bounds,
            content: plane.content,
            transform: plane.transform,
            backface: plane.backface,
            corners: plane.corners,
            clip: plane.clip.clone(),
            shape: plane.shape,
            warp: plane.warp,
            hit: plane.hit,
            hit_radii: plane.hit_radii,
            clip_path: None,
            support: plane.support,
            nested_order: plane.nested_order.clone(),
            block: plane.block,
        }
    }

    fn draw_rect(&self) -> Rectangle {
        if self.warp.is_some() {
            self.bounds
        } else {
            self.content
        }
    }

    fn shape(&self) -> Rectangle {
        self.shape.unwrap_or(self.content)
    }

    fn as_scene_plane(&self) -> scene::Plane {
        scene::Plane {
            transform: self.transform,
            bounds: self.draw_rect(),
            backface: self.backface,
        }
    }

    fn hits_source(&self, point: Point) -> bool {
        if let Some(bounds) = self.hit {
            if !bounds.contains(point) {
                return false;
            }
            if crate::geometry::rounds(self.hit_radii)
                && !crate::geometry::point_in_corners(point, bounds, self.hit_radii)
            {
                return false;
            }
        }
        if let Some((clip_path, clip_bounds)) = &self.clip_path
            && !clip_path.contains_in(point, *clip_bounds)
        {
            return false;
        }
        true
    }
}

/// The last 3D context placement retained for pointer hit-testing and drag
/// capture, stored in the context's own local/parent space (un-offset by outer
/// flat parent transforms and un-sliced by per-tile surface bounds).
#[derive(Debug, Default)]
pub(crate) struct LastContext {
    scale: f32,
    planes: Vec<HitPlane>,
    captures: std::collections::HashMap<crate::TextureCacheId, CapturePlane>,
    /// The pieces the planes were drawn in, back to front, when ordering
    /// them ran out of its [`scene::Budget`] (`None` when it did not):
    /// worked out at the first hit test after an update.
    drawn: std::cell::OnceCell<Option<Vec<DrawnPiece>>>,
    /// The ordering's budget, [`scene::MAX_FRAGMENTS`] unless a test lowers it.
    budget: Option<scene::Budget>,
    /// The draw-time frame budget recorded when this context's block was
    /// ordered, so hit-testing reproduces the exact same budget cut-off.
    budget_slot: Option<BudgetSlot>,
}

/// A piece of a hit plane as the context draws it: the plane's index and
/// its outline in the context's own space.
#[derive(Debug)]
struct DrawnPiece {
    plane: usize,
    outline: Vec<[f64; 2]>,
}

impl DrawnPiece {
    /// Whether `point` lies in the (convex) outline, edges included.
    fn contains(&self, point: Point) -> bool {
        let (px, py) = (f64::from(point.x), f64::from(point.y));
        let n = self.outline.len();
        if n < 3 {
            return false;
        }
        let (mut positive, mut negative) = (false, false);
        for i in 0..n {
            let [ax, ay] = self.outline[i];
            let [bx, by] = self.outline[(i + 1) % n];
            let cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
            positive |= cross > 0.0;
            negative |= cross < 0.0;
        }
        !(positive && negative)
    }
}

impl LastContext {
    pub(crate) fn update_hit_planes(
        &mut self,
        scale: f32,
        planes: Vec<HitPlane>,
        captures: std::collections::HashMap<crate::TextureCacheId, CapturePlane>,
        budget_slot: Option<BudgetSlot>,
    ) {
        self.scale = scale;
        self.planes = planes;
        self.captures = captures;
        self.budget_slot = budget_slot;
        self.drawn = std::cell::OnceCell::new();
    }

    /// The planes' pieces in the order the context draws them, if ordering
    /// them ran out of its budget: then crossing pieces are drawn by depth
    /// alone (see [`scene::Budget`]), and a hit must follow that order, not
    /// the exact depth at the point. Ordered as [`build_fragments`] orders
    /// them: by block, each block's planes split by [`scene::order_deep`]
    /// under the exact budget that entered this context when it drew.
    fn drawn(&self, scale: f32) -> Option<&[DrawnPiece]> {
        self.drawn
            .get_or_init(|| {
                let mut budget = self
                    .budget
                    .or_else(|| self.budget_slot.as_ref().and_then(BudgetSlot::get))
                    .unwrap_or_default();
                let mut order: Vec<usize> = (0..self.planes.len())
                    .filter(|&i| self.planes[i].as_scene_plane().is_shown())
                    .collect();
                order.sort_by_key(|&i| (self.planes[i].block, i));
                let mut pieces = Vec::new();
                for block in order.chunk_by(|&a, &b| self.planes[a].block == self.planes[b].block) {
                    let planes: Vec<scene::Plane> = block
                        .iter()
                        .map(|&i| self.planes[i].as_scene_plane())
                        .collect();
                    for fragment in scene::order_deep(&planes, scale, &mut budget) {
                        pieces.push(DrawnPiece {
                            plane: block[fragment.plane],
                            outline: fragment.vertices.iter().map(|&[x, y, _]| [x, y]).collect(),
                        });
                    }
                }
                budget.is_exceeded().then_some(pieces)
            })
            .as_deref()
    }

    /// Lowers the ordering's budget, as a context past it would be.
    #[cfg(test)]
    fn with_budget(&mut self, pieces: usize) {
        self.budget = Some(scene::Budget::new(pieces));
        self.drawn = std::cell::OnceCell::new();
    }

    #[cfg(test)]
    pub(crate) fn update(
        &mut self,
        scale: f32,
        planes: &[ContextPlane],
        ids: &[crate::TextureCacheId],
    ) {
        let mut hit_planes = Vec::with_capacity(planes.len());
        let mut captures = std::collections::HashMap::new();
        for (plane, &owner) in planes.iter().zip(ids) {
            if plane.sample_only {
                continue;
            }
            captures.entry(owner).or_insert(CapturePlane {
                transform: plane.transform,
                warp: plane.warp,
            });
            hit_planes.push(HitPlane::from_context_plane(owner, plane));
        }
        self.update_hit_planes(scale, hit_planes, captures, None);
    }

    /// Front-most plane hit at `point` (in the context's own local/parent
    /// space), evaluated directly in `O(N)` `f64` with clip polygons, rounded
    /// corners, near-plane check, and inverse genie warp.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn hit(&self, point: Point) -> Option<(crate::TextureCacheId, Point)> {
        if !(point.x.is_finite() && point.y.is_finite()) {
            return None;
        }
        let scale = if self.scale > 0.0 && self.scale.is_finite() {
            self.scale
        } else {
            1.0
        };
        // Past the ordering's budget, the last piece drawn at the point is
        // what shows there: its rank decides between planes of one block.
        let drawn = self.drawn(scale);
        let rank = |plane: usize| {
            drawn.and_then(|pieces| {
                pieces
                    .iter()
                    .rposition(|piece| piece.plane == plane && piece.contains(point))
            })
        };
        let mut best: Option<(usize, Point, u32, f64, f64)> = None;
        for (i, plane) in self.planes.iter().enumerate() {
            let scene_plane = plane.as_scene_plane();
            if !scene_plane.draws(scale) {
                continue;
            }
            if let Some(clip) = &plane.clip
                && !clip.contains(point)
            {
                continue;
            }
            let Some(inv) = plane.transform.flatten().inverse() else {
                continue;
            };
            let Some(local) = inv.map_point(point) else {
                continue;
            };
            // Verify the point is in front of the near plane in `f64`.
            let near = crate::sampling::near_w(&plane.transform.to_array(), plane.draw_rect())
                .unwrap_or(0.0);
            let m = plane.transform.to_array_f64();
            let w = m[3] * f64::from(local.x) + m[7] * f64::from(local.y) + m[15];
            if !(w.is_finite() && w > near) {
                continue;
            }
            if !plane.draw_rect().contains(local) {
                continue;
            }
            // Check rounded corners on `shape()`.
            let shape = plane.shape();
            let radii = crate::geometry::clamp_corners(shape.size(), plane.corners.radii());
            if crate::geometry::rounds(radii)
                && !crate::geometry::point_in_corners(local, shape, radii)
            {
                continue;
            }
            // Undo genie warp (applying destination-space rounded corners when
            // `warp.corners` is active) and check baked hit box/radii.
            let Some(source_pt) = plane.warp.map_or(Some(local), |warp| {
                warp.warp
                    .source_point_with_corners(warp.content, warp.corners, local)
            }) else {
                continue;
            };
            if !plane.hits_source(source_pt) {
                continue;
            }
            let Some((z, z_scale)) = support_depth_with_scale(
                plane.support.unwrap_or(plane.transform),
                Affine::IDENTITY,
                f64::from(point.x),
                f64::from(point.y),
            ) else {
                continue;
            };
            let replaces = match best {
                None => true,
                Some((best_i, _, best_block, best_z, best_scale)) => {
                    match plane.block.cmp(&best_block) {
                        Ordering::Greater => true,
                        Ordering::Less => false,
                        Ordering::Equal if drawn.is_some() => rank(i) > rank(best_i),
                        Ordering::Equal => {
                            let best_plane = &self.planes[best_i];
                            let same_support =
                                plane.support.is_some() && plane.support == best_plane.support;
                            let tol = depth_tie_tolerance(z, z_scale, best_z, best_scale);
                            if !same_support && z > best_z + tol {
                                true
                            } else if !same_support && z < best_z - tol {
                                false
                            } else {
                                // Coplanar in the outer context: resolve through
                                // shared nested 3D scopes before painting order.
                                let mut decided = None;
                                for ((s_a, m_a), (s_b, m_b)) in
                                    plane.nested_order.iter().zip(&best_plane.nested_order)
                                {
                                    if s_a != s_b {
                                        break;
                                    }
                                    if m_a == m_b {
                                        continue;
                                    }
                                    if let (Some((za, scale_a)), Some((zb, scale_b))) = (
                                        support_depth_with_scale(
                                            *m_a,
                                            Affine::IDENTITY,
                                            f64::from(point.x),
                                            f64::from(point.y),
                                        ),
                                        support_depth_with_scale(
                                            *m_b,
                                            Affine::IDENTITY,
                                            f64::from(point.x),
                                            f64::from(point.y),
                                        ),
                                    ) {
                                        let ntol = depth_tie_tolerance(za, scale_a, zb, scale_b);
                                        if za > zb + ntol {
                                            decided = Some(true);
                                            break;
                                        } else if za < zb - ntol {
                                            decided = Some(false);
                                            break;
                                        }
                                    }
                                }
                                decided.unwrap_or(i > best_i)
                            }
                        }
                    }
                }
            };
            if replaces {
                best = Some((i, source_pt, plane.block, z, z_scale));
            }
        }
        let (index, source_pt, _, _, _) = best?;
        Some((self.planes[index].owner, source_pt))
    }

    pub(crate) fn capture_plane(&self, owner: crate::TextureCacheId) -> Option<CapturePlane> {
        self.captures.get(&owner).copied()
    }

    pub(crate) fn captured_point(
        &self,
        owner: crate::TextureCacheId,
        point: Point,
    ) -> Option<Point> {
        let plane = self.captures.get(&owner)?;
        let local = plane.transform.flatten().inverse()?.map_point(point)?;
        plane.warp.map_or(Some(local), |warp| {
            warp.warp
                .source_point_unconstrained(true, warp.content, local)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::Degrees;

    /// A polygon on a plane seen edge on has no depth to sort by: `lift` says
    /// so rather than putting it at depth 0 among its neighbours.
    #[test]
    fn a_polygon_on_an_edge_on_plane_has_no_depth() {
        let square = [[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]];
        let edge_on = Matrix3d::with_scale(0.0, 1.0, 1.0);
        assert_eq!(lift(edge_on, Affine::IDENTITY, &square), None);
        // Exact (CPU arithmetic): a plane at z = 5 lifts every corner to 5.
        let flat = Matrix3d::with_translation(0.0, 0.0, 5.0);
        let lifted = lift(flat, Affine::IDENTITY, &square).expect("a facing plane has depth");
        assert!(lifted.iter().all(|v| v[2] == 5.0), "{lifted:?}");
    }

    #[test]
    fn intersecting_planes_produce_seamless_bsp_fragments_and_hit_front_half() {
        let a = TextureCache::new();
        let b = TextureCache::new();
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 100.0));
        let around = |deg: f32| {
            Matrix3d::with_translation(50.0, 50.0, 0.0)
                * Matrix3d::with_rotation_y(Degrees(deg))
                * Matrix3d::with_translation(-50.0, -50.0, 0.0)
        };
        let ta = around(45.0);
        let tb = around(-45.0);
        let planes = [
            ContextPlane::new(a.clone(), rect, rect, ta),
            ContextPlane::new(b.clone(), rect, rect, tb),
        ];
        let frags = build_fragments(
            &planes,
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        assert!(frags.len() >= 3, "intersecting planes must split");
        // Verify split edges have complementary top-left ownership.
        let split_edges: Vec<&EdgePlane> = frags
            .iter()
            .flat_map(|f| f.edges.iter().filter(|e| e.split))
            .collect();
        assert!(!split_edges.is_empty());

        let mut last = LastContext::default();
        last.update(1.0, &planes, &[a.id(), b.id()]);
        // Left side (x=25): check front-most hit vs right side (x=75).
        let left_hit = last.hit(Point::new(25.0, 50.0)).expect("hit left");
        let right_hit = last.hit(Point::new(75.0, 50.0)).expect("hit right");
        assert_ne!(
            left_hit.0, right_hit.0,
            "crossing planes must swap front-most owner across the intersection line"
        );
    }

    /// Two planes meeting along an edge at a fractional position (a fold
    /// through the middle of column 40) are welded there: every pixel along
    /// the edge is covered once, wholly, by one of them, not each half by
    /// its own ramp (a quarter of the background through). Exact (CPU).
    #[test]
    fn abutting_planes_share_their_edge_without_a_seam() {
        let left = Rectangle::new(Point::new(0.0, 0.0), Size::new(40.5, 50.0));
        let right = Rectangle::new(Point::new(0.0, 0.0), Size::new(59.5, 50.0));
        let to_right = Matrix3d::with_translation(40.5, 0.0, 0.0);
        let planes = [
            ContextPlane::new(TextureCache::new(), left, left, Matrix3d::IDENTITY),
            ContextPlane::new(TextureCache::new(), right, right, to_right),
        ];
        let frags = build_fragments(
            &planes,
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        assert_eq!(frags.len(), 2);
        for frag in &frags {
            assert_eq!(
                frag.edges.iter().filter(|e| e.split).count(),
                1,
                "the shared edge only: {:?}",
                frag.edge_tags
            );
        }
        for y in 0..50 {
            let cy = f64::from(y) + 0.5;
            for x in 38..43 {
                let cx = f64::from(x) + 0.5;
                let total: f64 = frags.iter().map(|f| f.edge_coverage(cx, cy)).sum();
                assert_eq!(total, 1.0, "({x}, {y}): covered {total}");
            }
        }
    }

    /// Past the ordering's budget the crossing planes are drawn whole, by
    /// depth alone (their centres tie, so in painting order: `b` over all
    /// of `a`), and the hit follows what is drawn: `b` on both sides.
    #[test]
    fn a_hit_past_the_budget_follows_the_drawing_order() {
        let a = TextureCache::new();
        let b = TextureCache::new();
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 100.0));
        let around = |deg: f32| {
            Matrix3d::with_translation(50.0, 50.0, 0.0)
                * Matrix3d::with_rotation_y(Degrees(deg))
                * Matrix3d::with_translation(-50.0, -50.0, 0.0)
        };
        let planes = [
            ContextPlane::new(a.clone(), rect, rect, around(45.0)),
            ContextPlane::new(b.clone(), rect, rect, around(-45.0)),
        ];
        let scene_planes = planes.each_ref().map(ContextPlane::as_scene_plane);
        let mut budget = scene::Budget::new(0);
        let drawn = scene::order_deep(&scene_planes, 1.0, &mut budget);
        assert!(budget.is_exceeded());
        assert_eq!(
            drawn.iter().map(|f| f.plane).collect::<Vec<_>>(),
            [0, 1],
            "drawn whole, b last"
        );
        let mut last = LastContext::default();
        last.update(1.0, &planes, &[a.id(), b.id()]);
        let exact = [25.0, 75.0].map(|x| last.hit(Point::new(x, 50.0)).expect("hit").0);
        assert_ne!(exact[0], exact[1], "within budget: the front-most plane");
        last.with_budget(0);
        for x in [25.0, 75.0] {
            let hit = last.hit(Point::new(x, 50.0)).expect("hit");
            assert_eq!(hit.0, b.id(), "at x = {x}: the plane drawn last");
        }
    }

    #[test]
    fn the_cut_behind_a_marker_keeps_the_split_edges() {
        // A glass pane's backdrop is the part of the context behind it: the
        // BSP pieces of two crossing planes wholly behind the marker must
        // keep their crisp split ownership, or every split line shows a seam.
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 100.0));
        let around = |deg: f32| {
            Matrix3d::with_translation(50.0, 50.0, 0.0)
                * Matrix3d::with_rotation_y(Degrees(deg))
                * Matrix3d::with_translation(-50.0, -50.0, 0.0)
        };
        let glass = Rectangle::new(Point::new(-50.0, -50.0), Size::new(200.0, 200.0));
        let planes = [
            ContextPlane::new(TextureCache::new(), rect, rect, around(45.0)),
            ContextPlane::new(TextureCache::new(), rect, rect, around(-45.0)),
            ContextPlane::new(
                TextureCache::new(),
                glass,
                glass,
                Matrix3d::with_translation(0.0, 0.0, 400.0),
            ),
        ];
        let splits = |frags: &[DeviceFragment]| {
            frags
                .iter()
                .flat_map(|f| f.edges.iter().filter(|e| e.split))
                .count()
        };
        let whole = build_fragments(
            &planes[..2],
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        let behind = build_fragments(
            &planes,
            Affine::IDENTITY,
            None,
            Some(2),
            &mut scene::Budget::default(),
        );
        assert!(splits(&whole) > 0, "crossing planes must split");
        assert_eq!(
            splits(&behind),
            splits(&whole),
            "the marker cut must not re-tag split edges as anti-aliased"
        );
    }

    #[test]
    fn hit_test_respects_rounded_corners_and_clips() {
        let a = TextureCache::new();
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 100.0));
        let mut plane = ContextPlane::new(a.clone(), rect, rect, Matrix3d::IDENTITY);
        plane.corners = 30.0.into();
        let mut last = LastContext::default();
        last.update(1.0, &[plane], &[a.id()]);
        // Corner (2, 2) is outside radius-30 arc.
        assert!(last.hit(Point::new(2.0, 2.0)).is_none());
        // Centre (50, 50) is inside.
        assert_eq!(
            last.hit(Point::new(50.0, 50.0)).map(|(id, _)| id),
            Some(a.id())
        );
    }

    #[test]
    fn shared_support_71_plane_stack_orders_front_plane_after_depth_64() {
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 100.0));
        let mut planes = Vec::with_capacity(71);
        // Two planes sharing `support = Some(Matrix3d::IDENTITY)` at Z = 0
        // trigger `has_shared_support && !single_coplanar_class` -> the nested ordering.
        for _ in 0..2 {
            let mut p = ContextPlane::new(TextureCache::new(), rect, rect, Matrix3d::IDENTITY);
            p.support = Some(Matrix3d::IDENTITY);
            planes.push(p);
        }
        for z in 1..=68 {
            let t = Matrix3d::with_translation(0.0, 0.0, z as f32);
            planes.push(ContextPlane::new(TextureCache::new(), rect, rect, t));
        }
        // Z = 70 declared BEFORE Z = 69 (indices 70 and 71? -> 2 + 68 = 70, wait: 72 planes;
        // let's make it exact 71: 2 at Z=0, 67 at Z=1..=67, Z=70 at index 69, Z=69 at index 70).
        planes.pop(); // Z = 1..=67 -> 69 planes so far
        let z70_idx = planes.len();
        planes.push(ContextPlane::new(
            TextureCache::new(),
            rect,
            rect,
            Matrix3d::with_translation(0.0, 0.0, 70.0),
        ));
        let z69_idx = planes.len();
        planes.push(ContextPlane::new(
            TextureCache::new(),
            rect,
            rect,
            Matrix3d::with_translation(0.0, 0.0, 69.0),
        ));
        assert_eq!(planes.len(), 71);

        let frags = build_fragments(
            &planes,
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        assert_eq!(frags.len(), 71);

        let order: Vec<usize> = frags.iter().map(|f| f.plane).collect();
        // Shared-support Z=0 pair preserves painting order [0, 1].
        assert_eq!(&order[0..2], &[0, 1]);
        // Z=1..=67 follow in ascending Z order.
        let expected_mid: Vec<usize> = (2..69).collect();
        assert_eq!(&order[2..69], expected_mid.as_slice());
        // Z=69 must paint BEFORE Z=70 even though Z=70 was declared first.
        assert_eq!(order[69], z69_idx);
        assert_eq!(order[70], z70_idx);
    }

    #[test]
    fn shared_support_500_reverse_z_planes_order_accurately() {
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(80.0, 80.0));
        let mut planes = Vec::with_capacity(500);
        // 498 planes in strictly descending Z order: Z = 498 down to Z = 1.
        for k in 0..498 {
            let z = (498 - k) as f32;
            planes.push(ContextPlane::new(
                TextureCache::new(),
                rect,
                rect,
                Matrix3d::with_translation(0.0, 0.0, z),
            ));
        }
        // Two shared-support planes at Z = 0 at the end of declaration order.
        for _ in 0..2 {
            let mut p = ContextPlane::new(TextureCache::new(), rect, rect, Matrix3d::IDENTITY);
            p.support = Some(Matrix3d::IDENTITY);
            planes.push(p);
        }
        assert_eq!(planes.len(), 500);

        let frags = build_fragments(
            &planes,
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        assert_eq!(frags.len(), 500);

        let order: Vec<usize> = frags.iter().map(|f| f.plane).collect();
        // Z=0 pair first in painting order [498, 499], then Z=1..=498 => indices 497 down to 0.
        assert_eq!(&order[0..2], &[498, 499]);
        let expected_rest: Vec<usize> = (0..498).rev().collect();
        assert_eq!(&order[2..], expected_rest.as_slice());
    }

    #[test]
    fn deep_stack_with_intersecting_planes_splits_and_orders_accurately() {
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 100.0));
        let mut planes = Vec::new();
        // Two shared-support planes at Z = 0.
        for _ in 0..2 {
            let mut p = ContextPlane::new(TextureCache::new(), rect, rect, Matrix3d::IDENTITY);
            p.support = Some(Matrix3d::IDENTITY);
            planes.push(p);
        }
        // 70 parallel planes at Z = 1..=70.
        for z in 1..=70 {
            planes.push(ContextPlane::new(
                TextureCache::new(),
                rect,
                rect,
                Matrix3d::with_translation(0.0, 0.0, z as f32),
            ));
        }
        // Two intersecting tilted planes centred at Z = 150 (strictly in front of Z=0..=70).
        let around = |deg: f32| {
            Matrix3d::with_translation(50.0, 50.0, 150.0)
                * Matrix3d::with_rotation_y(Degrees(deg))
                * Matrix3d::with_translation(-50.0, -50.0, 0.0)
        };
        let cross_a = planes.len();
        planes.push(ContextPlane::new(
            TextureCache::new(),
            rect,
            rect,
            around(45.0),
        ));
        let cross_b = planes.len();
        planes.push(ContextPlane::new(
            TextureCache::new(),
            rect,
            rect,
            around(-45.0),
        ));
        // And two more parallel planes in front of the crossing pair, reversed in declaration order.
        let front_far = planes.len();
        planes.push(ContextPlane::new(
            TextureCache::new(),
            rect,
            rect,
            Matrix3d::with_translation(0.0, 0.0, 260.0),
        ));
        let front_near = planes.len();
        planes.push(ContextPlane::new(
            TextureCache::new(),
            rect,
            rect,
            Matrix3d::with_translation(0.0, 0.0, 250.0),
        ));

        let frags = build_fragments(
            &planes,
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        // The two crossing planes must split into >= 3 fragments total.
        let cross_frags: Vec<&DeviceFragment> = frags
            .iter()
            .filter(|f| f.plane == cross_a || f.plane == cross_b)
            .collect();
        assert!(
            cross_frags.len() >= 3,
            "crossing planes in deep stack must split; got {} fragments",
            cross_frags.len()
        );
        // All Z=0..=70 fragments must precede the crossing fragments.
        let first_cross = frags
            .iter()
            .position(|f| f.plane == cross_a || f.plane == cross_b)
            .expect("crossing fragments present");
        let last_cross = frags
            .iter()
            .rposition(|f| f.plane == cross_a || f.plane == cross_b)
            .expect("crossing fragments present");
        assert_eq!(first_cross, 72);
        // Front parallel planes (Z=250 before Z=260) must follow the crossing fragments.
        assert_eq!(frags[last_cross + 1].plane, front_near);
        assert_eq!(frags[last_cross + 2].plane, front_far);
    }

    /// Two planes sharing a support at `z = 0` and 69 parallel planes in
    /// front: the nearest (declared before the one just behind it) is drawn
    /// last (exact: plane indices).
    #[test]
    fn a_deep_stack_with_a_shared_support_orders_by_depth() {
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(40.0, 40.0));
        let mut planes = Vec::new();
        for _ in 0..2 {
            let mut p = ContextPlane::new(TextureCache::new(), rect, rect, Matrix3d::IDENTITY);
            p.support = Some(Matrix3d::IDENTITY);
            planes.push(p);
        }
        for z in (1..=68).chain([70, 69]) {
            planes.push(ContextPlane::new(
                TextureCache::new(),
                rect,
                rect,
                Matrix3d::with_translation(0.0, 0.0, z as f32),
            ));
        }
        let frags = build_fragments(
            &planes,
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        let order: Vec<usize> = frags.iter().map(|f| f.plane).collect();
        assert_eq!(order.len(), 72, "{order:?}");
        assert_eq!(order[71], 70, "z = 70 is drawn last: {order:?}");
    }

    #[test]
    fn nested_order_deep_scope_orders_past_depth_64() {
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(60.0, 60.0));
        let mut planes = Vec::with_capacity(80);
        // All 80 planes are coplanar in the outer context (`support = Some(IDENTITY)`),
        // but belong to a shared nested 3D scope `scope_id = 42` with Z=0..=77, then Z=79 before Z=78.
        for z in 0..78 {
            let mut p = ContextPlane::new(TextureCache::new(), rect, rect, Matrix3d::IDENTITY);
            p.support = Some(Matrix3d::IDENTITY);
            p.nested_order
                .push((42, Matrix3d::with_translation(0.0, 0.0, z as f32)));
            planes.push(p);
        }
        let z79_idx = planes.len();
        let mut p79 = ContextPlane::new(TextureCache::new(), rect, rect, Matrix3d::IDENTITY);
        p79.support = Some(Matrix3d::IDENTITY);
        p79.nested_order
            .push((42, Matrix3d::with_translation(0.0, 0.0, 79.0)));
        planes.push(p79);

        let z78_idx = planes.len();
        let mut p78 = ContextPlane::new(TextureCache::new(), rect, rect, Matrix3d::IDENTITY);
        p78.support = Some(Matrix3d::IDENTITY);
        p78.nested_order
            .push((42, Matrix3d::with_translation(0.0, 0.0, 78.0)));
        planes.push(p78);

        let frags = build_fragments(
            &planes,
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        assert_eq!(frags.len(), 80);
        let order: Vec<usize> = frags.iter().map(|f| f.plane).collect();
        assert_eq!(order[78], z78_idx);
        assert_eq!(order[79], z79_idx);
    }

    #[test]
    fn nested_bsp_budget_fallback_sorts_by_centroid_z_with_painting_order_ties() {
        let make_plane = |plane: usize, z_left: f64, z_right: f64, normal: [f64; 3]| NestedItem {
            plane,
            order: 0,
            verts: vec![
                [0.0, 0.0, z_left],
                [10.0, 0.0, z_right],
                [10.0, 10.0, z_right],
                [0.0, 10.0, z_left],
            ],
            tags: vec![scene::Edge::Original; 4],
            eq: Some((normal, [5.0, 5.0, f64::midpoint(z_left, z_right)])),
            support_class: None,
        };
        let s = std::f64::consts::FRAC_1_SQRT_2;
        // Mutually intersecting tilted planes so `expected_splits > 0` for every candidate,
        // triggering the fallback at once under a budget of no cuts.
        let items = vec![
            make_plane(0, 20.0, 40.0, [-s, 0.0, s]), // centroid z = 30, order 0
            make_plane(1, 0.0, 20.0, [-s, 0.0, s]),  // centroid z = 10, order 1
            make_plane(2, 20.0, 0.0, [s, 0.0, s]),   // centroid z = 10, order 2
            make_plane(3, 40.0, 20.0, [s, 0.0, s]),  // centroid z = 30, order 3
        ];
        let mut budget = scene::Budget::new(0);
        let ordered = order_nested(items, &mut budget);
        assert!(budget.is_exceeded());
        let planes: Vec<usize> = ordered.iter().map(|it| it.plane).collect();
        // Centroid z = 10 pair (1 before 2 by painting order), then centroid z = 30 pair (0 before 3).
        assert_eq!(planes, vec![1, 2, 0, 3]);
    }

    #[test]
    fn shared_support_classes_preserve_painting_order_across_middle_pivots() {
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(50.0, 50.0));
        let sup_back = Matrix3d::IDENTITY;
        let sup_front = Matrix3d::with_translation(0.0, 0.0, 10.0);

        let make_supported = |sup: Matrix3d| {
            let mut p = ContextPlane::new(TextureCache::new(), rect, rect, sup);
            p.support = Some(sup);
            p
        };

        // Interleave two coplanar classes (Z=0 and Z=10) so the middle pivot is inside
        // a class with earlier and later siblings in painting order.
        let planes = [
            make_supported(sup_front), // 0: Z=10 (first in front class)
            make_supported(sup_back),  // 1: Z=0  (first in back class)
            make_supported(sup_front), // 2: Z=10 (second in front class)
            make_supported(sup_back),  // 3: Z=0  (second in back class)
            make_supported(sup_front), // 4: Z=10 (third in front class)
            make_supported(sup_back),  // 5: Z=0  (third in back class)
        ];

        let frags = build_fragments(
            &planes,
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        let order: Vec<usize> = frags.iter().map(|f| f.plane).collect();
        assert_eq!(order, vec![1, 3, 5, 0, 2, 4]);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn large_z_hit_matches_drawing_for_positive_negative_and_coplanar_planes() {
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 100.0));
        let centre = Point::new(50.0, 50.0);

        let check_pair =
            |front_z: f32, rear_z: f32, expected_front_idx: usize, with_shared: bool| {
                let a = TextureCache::new();
                let b = TextureCache::new();
                let mut planes = Vec::new();
                let mut ids = Vec::new();
                if with_shared {
                    // Add two background shared-support planes at a far rear depth so
                    // the block takes the `has_shared_support` / nested ordering path.
                    let bg = Matrix3d::with_translation(0.0, 0.0, front_z.min(rear_z) - 10.0);
                    for _ in 0..2 {
                        let c = TextureCache::new();
                        let mut p = ContextPlane::new(c.clone(), rect, rect, bg);
                        p.support = Some(bg);
                        planes.push(p);
                        ids.push(c.id());
                    }
                }
                let offset = planes.len();
                planes.push(ContextPlane::new(
                    a.clone(),
                    rect,
                    rect,
                    Matrix3d::with_translation(0.0, 0.0, front_z),
                ));
                ids.push(a.id());
                planes.push(ContextPlane::new(
                    b.clone(),
                    rect,
                    rect,
                    Matrix3d::with_translation(0.0, 0.0, rear_z),
                ));
                ids.push(b.id());

                let frags = build_fragments(
                    &planes,
                    Affine::IDENTITY,
                    None,
                    None,
                    &mut scene::Budget::default(),
                );
                let drawn_top = frags.last().expect("non-empty fragments").plane;
                assert_eq!(
                    drawn_top,
                    offset + expected_front_idx,
                    "drawing top plane mismatch for ({front_z}, {rear_z}), shared={with_shared}"
                );

                let mut last = LastContext::default();
                last.update(1.0, &planes, &ids);
                let hit = last.hit(centre).expect("hit at centre").0;
                assert_eq!(
                    hit,
                    ids[offset + expected_front_idx],
                    "hit owner mismatch for ({front_z}, {rear_z}), shared={with_shared}"
                );
            };

        for with_shared in [false, true] {
            // Positive large Z: front plane declared first (Z = 100_000.5) beats rear (Z = 100_000.0).
            check_pair(100_000.5, 100_000.0, 0, with_shared);
            // Negative large Z: front plane declared first (Z = -100_000.0) beats rear (Z = -100_000.5).
            check_pair(-100_000.0, -100_000.5, 0, with_shared);
            // Exact coplanar at large Z: declaration / painting order wins (index 1 beats index 0).
            check_pair(100_000.0, 100_000.0, 1, with_shared);
            check_pair(-100_000.0, -100_000.0, 1, with_shared);
        }

        // Nested 3D scope at large Z: front nested plane (Z = 100_000.5) declared first
        // must beat rear nested plane (Z = 100_000.0) in both drawing and hit-testing.
        let nested_front = TextureCache::new();
        let nested_rear = TextureCache::new();
        let mut pf = ContextPlane::new(nested_front.clone(), rect, rect, Matrix3d::IDENTITY);
        pf.support = Some(Matrix3d::IDENTITY);
        pf.nested_order
            .push((7, Matrix3d::with_translation(0.0, 0.0, 100_000.5)));
        let mut pr = ContextPlane::new(nested_rear.clone(), rect, rect, Matrix3d::IDENTITY);
        pr.support = Some(Matrix3d::IDENTITY);
        pr.nested_order
            .push((7, Matrix3d::with_translation(0.0, 0.0, 100_000.0)));
        let nested_planes = [pf, pr];
        let nested_ids = [nested_front.id(), nested_rear.id()];

        let frags = build_fragments(
            &nested_planes,
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        assert_eq!(frags.last().expect("nested fragments").plane, 0);
        let mut last = LastContext::default();
        last.update(1.0, &nested_planes, &nested_ids);
        assert_eq!(last.hit(centre).map(|(id, _)| id), Some(nested_front.id()));

        // Nested 3D scope exact coplanar at large Z: painting order wins.
        let nested_a = TextureCache::new();
        let nested_b = TextureCache::new();
        let mut pa = ContextPlane::new(nested_a.clone(), rect, rect, Matrix3d::IDENTITY);
        pa.support = Some(Matrix3d::IDENTITY);
        pa.nested_order
            .push((7, Matrix3d::with_translation(0.0, 0.0, 100_000.0)));
        let mut pb = ContextPlane::new(nested_b.clone(), rect, rect, Matrix3d::IDENTITY);
        pb.support = Some(Matrix3d::IDENTITY);
        pb.nested_order
            .push((7, Matrix3d::with_translation(0.0, 0.0, 100_000.0)));
        let nested_coplanar = [pa, pb];
        let nested_coplanar_ids = [nested_a.id(), nested_b.id()];

        let frags = build_fragments(
            &nested_coplanar,
            Affine::IDENTITY,
            None,
            None,
            &mut scene::Budget::default(),
        );
        assert_eq!(frags.last().expect("nested coplanar fragments").plane, 1);
        last.update(1.0, &nested_coplanar, &nested_coplanar_ids);
        assert_eq!(last.hit(centre).map(|(id, _)| id), Some(nested_b.id()));
    }

    #[test]
    fn context_hit_clips_rounded_gpu_genie_in_destination_space() {
        use crate::warp::{Genie, GenieShape, SampleWarp, Warp};

        let bounds = Rectangle::with_size(Size::new(200.0, 200.0));
        let genie = Genie::new(0.5, GenieShape::default());
        let front = TextureCache::new();
        let back = TextureCache::new();

        // Unfiltered rounded GPU genie in front of a rear plane: corners are
        // stored on `plane.warp.corners` (with `plane.corners` zeroed).
        let mut front_plane = ContextPlane::new(
            front.clone(),
            bounds,
            bounds,
            Matrix3d::with_translation(0.0, 0.0, 10.0),
        );
        front_plane.hit = Some(bounds);
        front_plane.warp = Some(SampleWarp {
            warp: Warp::Genie(genie),
            content: bounds,
            corners: 40.0.into(),
            reader: None,
        });
        let back_plane = ContextPlane::new(back.clone(), bounds, bounds, Matrix3d::IDENTITY);

        let mut last = LastContext::default();
        last.update(1.0, &[back_plane, front_plane], &[back.id(), front.id()]);

        // Clipped corner (2.5, 2.5) misses the front genie and hits the rear plane.
        assert_eq!(
            last.hit(Point::new(2.5, 2.5)).map(|(id, _)| id),
            Some(back.id())
        );
        // Visible neck interior hits the front genie.
        assert_eq!(
            last.hit(Point::new(12.0, 40.0)).map(|(id, _)| id),
            Some(front.id())
        );
        // Visible near-far-edge pixel hits the front genie even though source-space
        // rounded-rect hit-testing would falsely reject it.
        let far_px = genie.far_edge() * bounds.height;
        assert_eq!(
            last.hit(Point::new(12.0, far_px - 12.0)).map(|(id, _)| id),
            Some(front.id())
        );

        // Filtered rounded GPU genie: corners are baked into `hit_radii` in
        // source space and `warp.corners` is zeroed.
        let mut filtered_front = ContextPlane::new(
            front.clone(),
            bounds,
            bounds,
            Matrix3d::with_translation(0.0, 0.0, 10.0),
        );
        filtered_front.hit = Some(bounds);
        filtered_front.hit_radii = [[40.0; 2]; 4];
        filtered_front.warp = Some(SampleWarp {
            warp: Warp::Genie(genie),
            content: bounds,
            corners: iced_animate::Corners::default(),
            reader: None,
        });
        let back_plane2 = ContextPlane::new(back.clone(), bounds, bounds, Matrix3d::IDENTITY);
        last.update(
            1.0,
            &[back_plane2, filtered_front],
            &[back.id(), front.id()],
        );
        // In source space, (2.5, 2.5) maps to ~(20.76, 83.04) which IS inside the
        // source-space rounded rect, while near-far-edge (12, far - 12) maps outside it.
        assert_eq!(
            last.hit(Point::new(2.5, 2.5)).map(|(id, _)| id),
            Some(front.id())
        );
        assert_eq!(
            last.hit(Point::new(12.0, far_px - 12.0)).map(|(id, _)| id),
            Some(back.id())
        );
    }

    #[test]
    fn shared_frame_budget_carries_across_contexts_and_matches_last_context_hits() {
        let rect = Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 100.0));
        let around = |deg: f32| {
            Matrix3d::with_translation(50.0, 50.0, 0.0)
                * Matrix3d::with_rotation_y(Degrees(deg))
                * Matrix3d::with_translation(-50.0, -50.0, 0.0)
        };
        // Context 1 charges 2 initial planes + 1 split = 3 pieces from a shared
        // budget of 3, leaving 0 for Context 2.
        let mut frame_budget = scene::Budget::new(3);
        let c1_a = TextureCache::new();
        let c1_b = TextureCache::new();
        let ctx1_planes = [
            ContextPlane::new(c1_a, rect, rect, around(45.0)),
            ContextPlane::new(c1_b, rect, rect, around(-45.0)),
        ];
        let frags1 = build_fragments(
            &ctx1_planes,
            Affine::IDENTITY,
            None,
            None,
            &mut frame_budget,
        );
        assert!(
            frags1.len() >= 3 && !frame_budget.is_exceeded(),
            "context 1 should split within its budget of 1"
        );

        // Context 2 draws in the same frame with a BudgetSlot wired into its
        // LastContext: with 0 budget left, it falls back to depth-tie paint order
        // (B over all of A) and LastContext hits must match (B on both sides).
        let c2_a = TextureCache::new();
        let c2_b = TextureCache::new();
        let slot2 = BudgetSlot::default();
        let mut p2_a = ContextPlane::new(c2_a.clone(), rect, rect, around(45.0));
        let mut p2_b = ContextPlane::new(c2_b.clone(), rect, rect, around(-45.0));
        p2_a.budget_slot = Some(slot2.clone());
        p2_b.budget_slot = Some(slot2.clone());
        let ctx2_planes = [p2_a, p2_b];

        let mut last2 = LastContext::default();
        let hit_planes = vec![
            HitPlane::from_context_plane(c2_a.id(), &ctx2_planes[0]),
            HitPlane::from_context_plane(c2_b.id(), &ctx2_planes[1]),
        ];
        last2.update_hit_planes(
            1.0,
            hit_planes,
            std::collections::HashMap::new(),
            Some(slot2),
        );

        let frags2 = build_fragments(
            &ctx2_planes,
            Affine::IDENTITY,
            None,
            None,
            &mut frame_budget,
        );
        assert!(
            frame_budget.is_exceeded(),
            "context 2 must exhaust the shared frame budget"
        );
        assert_eq!(
            frags2.iter().map(|f| f.plane).collect::<Vec<_>>(),
            vec![0, 1],
            "exhausted context 2 must emit unsplit planes in paint order [A, B]"
        );
        for x in [25.0, 75.0] {
            assert_eq!(
                last2.hit(Point::new(x, 50.0)).map(|(id, _)| id),
                Some(c2_b.id()),
                "LastContext hit at x={x} must follow exhausted draw order (B)"
            );
        }

        // Next frame: fresh default budget splits Context 2 cleanly again.
        let mut next_frame = scene::Budget::default();
        let slot2_next = BudgetSlot::default();
        let mut p2_a_next = ContextPlane::new(c2_a.clone(), rect, rect, around(45.0));
        let mut p2_b_next = ContextPlane::new(c2_b.clone(), rect, rect, around(-45.0));
        p2_a_next.budget_slot = Some(slot2_next.clone());
        p2_b_next.budget_slot = Some(slot2_next.clone());
        let next_planes = [p2_a_next, p2_b_next];
        let mut last2_next = LastContext::default();
        let next_hits = vec![
            HitPlane::from_context_plane(c2_a.id(), &next_planes[0]),
            HitPlane::from_context_plane(c2_b.id(), &next_planes[1]),
        ];
        last2_next.update_hit_planes(
            1.0,
            next_hits,
            std::collections::HashMap::new(),
            Some(slot2_next),
        );
        let frags2_next =
            build_fragments(&next_planes, Affine::IDENTITY, None, None, &mut next_frame);
        assert!(frags2_next.len() >= 3 && !next_frame.is_exceeded());
        let left_hit = last2_next.hit(Point::new(25.0, 50.0)).expect("hit left").0;
        let right_hit = last2_next.hit(Point::new(75.0, 50.0)).expect("hit right").0;
        assert_ne!(
            left_hit, right_hit,
            "next frame restores exact 3D hit ordering"
        );
    }
}
