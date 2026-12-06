//! Clips between a layer and its members, as luminate applies them itself.
//!
//! A clip is a convex polygon. Between two layers only iced's own
//! translations, scales and axis-aligned clip layers exist, so the clips a
//! member is drawn under within its parent's content intersect to one
//! rectangle in the parent's layout space; carried out through each
//! ancestor's map — turned, skewed, or seen through perspective, where the
//! shared cut at the eye's plane can make a rectangle a pentagon — they stay
//! convex, and their intersection is one convex polygon.
//!
//! Both backends cover a pixel by the product, over the polygon's edges, of
//! `clamp(0.5 + d, 0, 1)`, `d` being the pixel centre's signed distance in
//! device pixels to the edge, positive inside: an edge on a pixel boundary
//! clips exactly as a scissor would, and a slanted one is anti-aliased
//! alike on both. `composite.wgsl` and `resample.rs` evaluate it; keep them
//! in step.

//! There is no fixed clip-complexity limit, and rendering is consistent
//! across the supported backends, within available resources and numerical
//! precision: a nest of turned clips intersects to the polygon it is, every
//! vertex kept, and on wgpu a frame's half-planes live in storage that
//! grows (`composite.rs`, `ClipStorage`).
//! The polygon is immutable shared data (`Arc<[Point]>`): cloning a
//! composite or retaining a display list shares it, and the layer that
//! carries a clip keeps it while it is unchanged (`ClipPolygon::reuse`), so
//! an unchanged clip keeps its allocation frame after frame. Nothing else
//! holds a clip: it is freed with the last composite, list or layer that
//! carries it. No clip (`None` where one is
//! carried) clips nothing; a clip that is empty — an intersection with no
//! area — draws nothing.

use std::cell::RefCell;
use std::sync::Arc;
#[cfg(any(test, feature = "internal-testing"))]
use std::sync::atomic::Ordering;

use iced_animate::transform::{Affine, Homography};
use iced_core::{Point, Rectangle};

/// A clip's edges as device half-planes (see [`ClipPolygon::half_planes`]),
/// shared: what carries it clones it cheaply.
#[cfg(any(feature = "tiny-skia", test))]
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Planes(Option<Arc<[[f32; 3]]>>);

#[cfg(any(feature = "tiny-skia", test))]
impl Planes {
    /// The half-planes `planes`, all of them.
    #[cfg_attr(not(feature = "tiny-skia"), allow(dead_code))]
    pub(crate) fn new(planes: &[[f32; 3]]) -> Self {
        Self((!planes.is_empty()).then(|| Arc::from(planes)))
    }

    /// The half-planes.
    pub(crate) fn as_slice(&self) -> &[[f32; 3]] {
        self.0.as_deref().unwrap_or(&[])
    }
}

// Clips allocated to be carried — each a clip that differs from the one its
// holder carried before (see [`ClipPolygon::reuse`]) — are counted per
// drawing thread (`diagnostics::Local::clip_allocations`).

/// A convex polygon, wound either way, in some space the holder names: any
/// number of vertices, shared.
#[derive(Debug, Clone)]
pub(crate) struct ClipPolygon {
    points: Arc<[Point]>,
    /// Shared by the polygon's clones, counting it alive while one is.
    #[cfg(any(test, feature = "internal-testing"))]
    _alive: Arc<Alive>,
}

/// One polygon alive, counted in the live clips (`testing::live_clips`) of
/// the thread that made it: a polygon is shared with the primitives that
/// carry it and may be dropped on any thread, so it takes its count with
/// it. Diagnostics only.
#[cfg(any(test, feature = "internal-testing"))]
#[derive(Debug)]
struct Alive(crate::diagnostics::GpuCounters);

#[cfg(any(test, feature = "internal-testing"))]
impl Alive {
    fn new() -> Self {
        let counters = crate::diagnostics::gpu();
        let _ = counters.live_clips.fetch_add(1, Ordering::Relaxed);
        Self(counters)
    }
}

#[cfg(any(test, feature = "internal-testing"))]
impl Drop for Alive {
    fn drop(&mut self) {
        let _ = self.0.live_clips.fetch_sub(1, Ordering::Relaxed);
    }
}

impl PartialEq for ClipPolygon {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.points, &other.points) || self.points == other.points
    }
}

#[allow(clippy::many_single_char_names)] // points, edges and their coordinates
impl ClipPolygon {
    /// The polygon of `points` (convex), all of them, or `None` when there
    /// are fewer than three, any is not finite, or they enclose no area:
    /// an empty clip, which draws nothing.
    pub(crate) fn new(points: &[Point]) -> Option<Self> {
        if points.len() < 3 || !points.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
            return None;
        }
        // No area — a segment, a point, two polygons touching along an
        // edge — is an empty clip. Zero as computed: the shoelace sum
        // against the size of its terms, so rounding in the sum of a
        // segment's terms is not taken for area (`0.0.signum()` is `1.0`,
        // so a zero area must not reach `half_planes`).
        let n = points.len();
        let terms = (0..n).map(|i| {
            let (a, b) = (points[i], points[(i + 1) % n]);
            f64::from(a.x) * f64::from(b.y) - f64::from(b.x) * f64::from(a.y)
        });
        let (area, size) = terms.fold((0.0_f64, 0.0_f64), |(area, size), term| {
            (area + term, size + term.abs())
        });
        if area.abs() <= size * 1e-12 {
            return None;
        }
        Some(Self {
            points: Arc::from(points),
            #[cfg(any(test, feature = "internal-testing"))]
            _alive: Arc::new(Alive::new()),
        })
    }

    /// `fresh`, or — when it has the same points as the clip `held` carried
    /// before — that one: an unchanged clip keeps its allocation, frame
    /// after frame, and whatever shares it (a composite, a retained display
    /// list) keeps sharing it. A changed one replaces it in `held`. Nothing
    /// is kept anywhere else: a clip lives as long as what holds it.
    pub(crate) fn reuse(fresh: Option<Self>, held: &RefCell<Option<Self>>) -> Option<Self> {
        let fresh = fresh?;
        let mut held = held.borrow_mut();
        if let Some(kept) =
            held.as_ref().filter(|kept| {
                kept.points.len() == fresh.points.len()
                    && kept.points.iter().zip(fresh.points.iter()).all(|(a, b)| {
                        a.x.to_bits() == b.x.to_bits() && a.y.to_bits() == b.y.to_bits()
                    })
            })
        {
            return Some(kept.clone());
        }
        crate::diagnostics::add(|local| &local.clip_allocations, 1);
        *held = Some(fresh.clone());
        Some(fresh)
    }

    /// The rectangle `rect`.
    pub(crate) fn rect(rect: Rectangle) -> Option<Self> {
        Self::new(&[
            Point::new(rect.x, rect.y),
            Point::new(rect.x + rect.width, rect.y),
            Point::new(rect.x + rect.width, rect.y + rect.height),
            Point::new(rect.x, rect.y + rect.height),
        ])
    }

    /// Its vertices.
    pub(crate) fn points(&self) -> &[Point] {
        &self.points
    }

    /// `rect` carried through `map`, cut at the eye's plane as every drawn
    /// quad is: what of it lies in front, as a polygon. `None` when nothing
    /// does.
    pub(crate) fn mapped_rect(map: Homography, rect: Rectangle) -> Option<Self> {
        Self::new(&map.clip_quad(rect))
    }

    /// This polygon through the projective `map`; `None` when a vertex has
    /// no image (behind the eye) or the image is degenerate.
    pub(crate) fn map_homography(&self, map: Homography) -> Option<Self> {
        let points: Option<Vec<Point>> = self.points().iter().map(|p| map.map_point(*p)).collect();
        Self::new(&points?)
    }

    /// This polygon through the affine `map`.
    pub(crate) fn map_affine(&self, map: Affine) -> Option<Self> {
        let points: Vec<Point> = self.points().iter().map(|p| map.map_point(*p)).collect();
        Self::new(&points)
    }

    /// Twice the signed area: positive when it winds clockwise on screen,
    /// with `y` down.
    fn twice_area(points: &[Point]) -> f64 {
        let n = points.len();
        (0..n)
            .map(|i| {
                let (a, b) = (points[i], points[(i + 1) % n]);
                f64::from(a.x) * f64::from(b.y) - f64::from(b.x) * f64::from(a.y)
            })
            .sum()
    }

    /// The intersection with `other`: Sutherland–Hodgman in `f64`. `None`
    /// when they do not overlap: an empty clip.
    pub(crate) fn intersect(&self, other: &Self) -> Option<Self> {
        Self::new(&other.cut(self.points()))
    }

    /// The convex `polygon` cut to this one, any number of vertices: empty
    /// when they do not overlap.
    pub(crate) fn cut(&self, polygon: &[Point]) -> Vec<Point> {
        let other = self;
        let mut out: Vec<(f64, f64)> = polygon
            .iter()
            .map(|p| (f64::from(p.x), f64::from(p.y)))
            .collect();
        let clip = other.points();
        let orientation = Self::twice_area(clip).signum();
        if orientation == 0.0 {
            return Vec::new();
        }
        for i in 0..clip.len() {
            let (a, b) = (clip[i], clip[(i + 1) % clip.len()]);
            let (ax, ay, bx, by) = (
                f64::from(a.x),
                f64::from(a.y),
                f64::from(b.x),
                f64::from(b.y),
            );
            let side =
                |(x, y): (f64, f64)| orientation * ((bx - ax) * (y - ay) - (by - ay) * (x - ax));
            let input = std::mem::take(&mut out);
            for j in 0..input.len() {
                let (p, q) = (input[j], input[(j + 1) % input.len()]);
                let (sp, sq) = (side(p), side(q));
                if sp >= 0.0 {
                    out.push(p);
                }
                if (sp >= 0.0) != (sq >= 0.0) {
                    let t = sp / (sp - sq);
                    out.push((p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t));
                }
            }
            if out.is_empty() {
                return Vec::new();
            }
        }
        out.into_iter()
            .map(|(x, y)| Point::new(x as f32, y as f32))
            .collect()
    }

    /// Its bounding rectangle.
    pub(crate) fn bounds(&self) -> Rectangle {
        let (mut min, mut max) = (
            Point::new(f32::MAX, f32::MAX),
            Point::new(f32::MIN, f32::MIN),
        );
        for p in self.points() {
            min = Point::new(min.x.min(p.x), min.y.min(p.y));
            max = Point::new(max.x.max(p.x), max.y.max(p.y));
        }
        Rectangle::new(min, iced_core::Size::new(max.x - min.x, max.y - min.y))
    }

    /// Its edges as half-planes `[a, b, c]`, `a·x + b·y + c` the signed
    /// distance to the edge, positive inside. A degenerate edge is skipped.
    pub(crate) fn half_planes(&self) -> Vec<[f32; 3]> {
        let points = self.points();
        let orientation = Self::twice_area(points).signum();
        let n = points.len();
        (0..n)
            .filter_map(|i| {
                let (p, q) = (points[i], points[(i + 1) % n]);
                // In `f64`: an edge from −2e38 to 2e38 overflows `f32`.
                let (dx, dy) = (
                    f64::from(q.x) - f64::from(p.x),
                    f64::from(q.y) - f64::from(p.y),
                );
                let length = dx.hypot(dy);
                if length == 0.0 || orientation == 0.0 {
                    return None;
                }
                // Inside is to the side `orientation` names: for a clockwise
                // polygon on screen, `(−dy, dx)` points inside.
                let (a, b) = (-dy / length * orientation, dx / length * orientation);
                let c = -(a * f64::from(p.x) + b * f64::from(p.y));
                Some([a as f32, b as f32, c as f32])
            })
            .collect()
    }

    /// How much of the pixel centred on `point` (in the polygon's space,
    /// which must be device pixels) the polygon covers: see the module.
    #[cfg(any(feature = "tiny-skia", test))]
    pub(crate) fn coverage(planes: &[[f32; 3]], point: Point) -> f32 {
        planes
            .iter()
            .map(|[a, b, c]| (0.5 + a * point.x + b * point.y + c).clamp(0.0, 1.0))
            .product()
    }

    /// Whether `point` lies inside, edges included.
    pub(crate) fn contains(&self, point: Point) -> bool {
        self.half_planes()
            .iter()
            .all(|[a, b, c]| a * point.x + b * point.y + c >= -1e-4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::Size;

    fn rect(x: f32, y: f32, w: f32, h: f32) -> Rectangle {
        Rectangle::new(Point::new(x, y), Size::new(w, h))
    }

    /// Review round 6, findings 5 and 6's class: an edge longer than `f32`
    /// holds (from −2e38 to 2e38) still gives a finite half-plane.
    #[test]
    fn edges_past_f32_give_finite_half_planes() {
        let (a, b) = (-2e38, 2e38);
        let square = ClipPolygon::new(&[
            Point::new(a, a),
            Point::new(b, a),
            Point::new(b, b),
            Point::new(a, b),
        ])
        .expect("a square");
        let planes = square.half_planes();
        assert_eq!(planes.len(), 4);
        assert!(planes.iter().flatten().all(|v| v.is_finite()), "{planes:?}");
        assert!(square.contains(Point::ORIGIN));
        assert_eq!(ClipPolygon::coverage(&planes, Point::ORIGIN), 1.0);
    }

    /// `count` squares of half-side 50 about one centre, each turned `step`
    /// degrees from the last, intersected one after another.
    fn nest(count: usize, step: f32) -> ClipPolygon {
        let centre = Point::new(100.0, 100.0);
        let square = |turn: f32| {
            let points: Vec<Point> = (0..4)
                .map(|corner| {
                    let angle = turn
                        + std::f32::consts::FRAC_PI_4
                        + corner as f32 * std::f32::consts::FRAC_PI_2;
                    let radius = 50.0 * std::f32::consts::SQRT_2;
                    Point::new(
                        centre.x + radius * angle.cos(),
                        centre.y + radius * angle.sin(),
                    )
                })
                .collect();
            ClipPolygon::new(&points).expect("a square")
        };
        let mut clip = square(0.0);
        for k in 1..count {
            clip = clip
                .intersect(&square((k as f32 * step).to_radians()))
                .expect("concentric squares share their centre");
        }
        clip
    }

    /// Five squares 18° apart intersect to a regular 20-gon and ten 9° apart
    /// to a 40-gon: every vertex kept, each at the 20-gon's (40-gon's)
    /// circumradius, `50 / cos(180° / n)`, to within `f32` — no fixed limit
    /// on vertices, no enclosing approximation.
    #[test]
    fn nests_of_turned_clips_keep_every_vertex() {
        for (count, step, sides) in [(5, 18.0, 20), (10, 9.0, 40)] {
            let clip = nest(count, step);
            assert_eq!(clip.points().len(), sides, "{count} squares");
            let radius = 50.0 / (std::f32::consts::PI / sides as f32).cos();
            for point in clip.points() {
                let distance = (point.x - 100.0).hypot(point.y - 100.0);
                assert!(
                    (distance - radius).abs() < 1e-3,
                    "{count} squares: a vertex at {distance}, not {radius}"
                );
            }
            assert_eq!(clip.half_planes().len(), sides);
        }
    }

    /// A clip is shared, not copied: a clone is the same allocation, and
    /// a holder keeps its clip while an equal one is offered.
    #[test]
    fn a_held_clip_is_kept_while_unchanged() {
        let a = nest(5, 18.0);
        let b = a.clone();
        assert!(Arc::ptr_eq(&a.points, &b.points));
        let held = RefCell::new(None);
        let first = ClipPolygon::reuse(Some(nest(5, 18.0)), &held).unwrap();
        let again = ClipPolygon::reuse(Some(nest(5, 18.0)), &held).unwrap();
        assert!(
            Arc::ptr_eq(&first.points, &again.points),
            "kept while unchanged"
        );
        let changed = ClipPolygon::reuse(Some(nest(5, 17.0)), &held).unwrap();
        assert!(
            !Arc::ptr_eq(&first.points, &changed.points),
            "replaced when changed"
        );
    }

    /// Nothing keeps a clip nobody holds: unique polygons, each dropped at
    /// once, leave none alive — however many.
    #[test]
    fn dropped_clips_are_freed() {
        let live = || crate::diagnostics::gpu().live_clips.load(Ordering::Relaxed);
        let before = live();
        for k in 0..100_000 {
            let shift = k as f32 * 0.001;
            let clip = ClipPolygon::rect(rect(shift, 0.0, 10.0, 10.0)).unwrap();
            drop(clip);
        }
        // Counted for this thread: other tests' clips are not in it.
        assert_eq!(live(), before, "clips kept");
    }

    /// Two turned squares sharing only an edge along a diagonal meet in a
    /// segment: no area, an empty clip — not a polygon whose coverage is
    /// a quarter along that diagonal.
    #[test]
    fn squares_touching_along_a_diagonal_meet_in_an_empty_clip() {
        let p = |x: f32, y: f32| Point::new(x, y);
        let above = ClipPolygon::new(&[p(0.0, 0.0), p(10.0, 10.0), p(0.0, 20.0), p(-10.0, 10.0)])
            .expect("a square");
        let below = ClipPolygon::new(&[p(0.0, 0.0), p(10.0, 10.0), p(20.0, 0.0), p(10.0, -10.0)])
            .expect("a square");
        let met = above.intersect(&below);
        assert!(
            met.is_none(),
            "a zero-area intersection is an empty clip, not {:?} covering {}",
            met.as_ref().map(ClipPolygon::points),
            met.as_ref().map_or(0.0, |clip| ClipPolygon::coverage(
                &clip.half_planes(),
                p(5.0, 5.0)
            ))
        );
        // Nor does a degenerate polygon given directly make a clip.
        assert!(
            ClipPolygon::new(&[p(0.0, 0.0), p(5.0, 5.0), p(10.0, 10.0), p(5.0, 5.0)]).is_none()
        );
    }

    #[test]
    fn a_pixel_boundary_clips_as_a_scissor() {
        let clip = ClipPolygon::rect(rect(10.0, 10.0, 20.0, 20.0)).unwrap();
        let planes = clip.half_planes();
        assert_eq!(ClipPolygon::coverage(&planes, Point::new(10.5, 15.5)), 1.0);
        assert_eq!(ClipPolygon::coverage(&planes, Point::new(9.5, 15.5)), 0.0);
        assert_eq!(ClipPolygon::coverage(&planes, Point::new(29.5, 29.5)), 1.0);
        assert_eq!(ClipPolygon::coverage(&planes, Point::new(30.5, 29.5)), 0.0);
    }

    #[test]
    fn intersections_are_convex_and_either_winding_works() {
        let a = ClipPolygon::rect(rect(0.0, 0.0, 10.0, 10.0)).unwrap();
        let reversed: Vec<Point> = a.points().iter().rev().copied().collect();
        let b = ClipPolygon::new(&reversed).unwrap();
        let c = ClipPolygon::rect(rect(5.0, 5.0, 10.0, 10.0)).unwrap();
        for clip in [
            a.intersect(&c).unwrap(),
            b.intersect(&c).unwrap(),
            c.intersect(&b).unwrap(),
        ] {
            let bounds = clip.bounds();
            assert_eq!(
                (bounds.x, bounds.y, bounds.width, bounds.height),
                (5.0, 5.0, 5.0, 5.0)
            );
            assert!(clip.contains(Point::new(7.0, 7.0)) && !clip.contains(Point::new(3.0, 7.0)));
        }
        assert!(
            a.intersect(&ClipPolygon::rect(rect(20.0, 0.0, 5.0, 5.0)).unwrap())
                .is_none()
        );
    }
}
