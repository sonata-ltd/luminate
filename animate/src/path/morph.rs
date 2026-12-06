//! Morphing one path into another: the two are matched once, then every
//! frame is a lerp of control points.

use iced_core::{Point, Rectangle, Size};

use super::cubic::Cubic;
use super::data::{MAX_PATH_SEGMENTS, PathData, Subpath};

/// Closed subpaths with more nodes than this try rotations on a stride, so
/// matching stays near-linear in the size of the path.
const ALIGN_BUDGET: usize = 256;

/// Two paths brought to one structure, ready to be blended at any `t`.
///
/// Building a morph does the work: subpaths are paired, each pair is given
/// the same number of segments by splitting the longest ones, and each
/// closed pair is rotated and, if need be, reversed so that corresponding
/// nodes are as close as they can be. Whether the target contours run
/// backwards is one choice for the whole path, open contours included (a
/// fill closes them implicitly): reversing some of them but not others
/// would change their winding relative to each other, and with it what the
/// nonzero rule fills at `t = 1`. [`at`](Self::at) is then a lerp of
/// control points, cheap enough for every frame.
///
/// Because the matching splits cubics rather than resampling points, curves
/// stay curves at every `t` and every scale.
///
/// Subpaths are paired by bounding-box area, largest first, before matching
/// (`pair_subpaths` below). A partial `draw` range on a morphing path with
/// more than one subpath therefore walks them in that area order, which need
/// not be the order either source path listed them in.
#[derive(Debug, Clone, PartialEq)]
pub struct Morph {
    pairs: Vec<Pair>,
    /// The union of `from`'s and `to`'s bounds: a still target for a path
    /// widget's default view box, since the in-between shape's own bounds
    /// shrink and grow every frame while it moves.
    bounds: Rectangle,
}

#[derive(Debug, Clone, PartialEq)]
struct Pair {
    from: Vec<Cubic>,
    to: Vec<Cubic>,
    from_closed: bool,
    to_closed: bool,
}

impl Morph {
    /// Matches `from` against `to`.
    #[must_use]
    pub fn new(from: &PathData, to: &PathData) -> Self {
        let matched: Vec<Matched> = pair_subpaths(&from.subpaths, &to.subpaths)
            .into_iter()
            .map(|(a, b)| match_pair(&a, &b))
            .collect();

        // One direction for every target contour, whichever costs less in
        // all: reversing some but not others would change their winding
        // relative to each other, and with it the target's nonzero fill.
        // Open contours count too — a fill closes them implicitly, so their
        // winding matters as much as a loop's.
        let (forward, backward) = matched.iter().fold((0.0, 0.0), |(f, b), m| {
            (f + m.alignment.forward.0, b + m.alignment.reversed.0)
        });
        let reverse = backward < forward;

        let pairs = matched.into_iter().map(|m| m.into_pair(reverse)).collect();
        let bounds = from.bounds().union(&to.bounds());

        Self { pairs, bounds }
    }

    /// The union of `from`'s and `to`'s bounds.
    ///
    /// The default view box for a path drawn from this morph: the
    /// in-between shape's own bounds shrink and grow as it moves, so fitting
    /// to them every frame would re-fit the view box every frame too, and an
    /// icon would appear to hold still on screen while it changed shape
    /// underneath the frame.
    #[must_use]
    pub fn bounds(&self) -> Rectangle {
        self.bounds
    }

    /// The shape at `t`: `from` at `0`, `to` at `1`.
    ///
    /// `t` is not clamped. Outside `[0, 1]` the shape extrapolates, which is
    /// what a spring's overshoot looks like on a morph. A subpath is closed
    /// if the nearer end has it closed.
    #[must_use]
    pub fn at(&self, t: f32) -> PathData {
        PathData::from_subpaths_unchecked(
            self.pairs
                .iter()
                .map(|pair| Subpath {
                    segments: pair
                        .from
                        .iter()
                        .zip(&pair.to)
                        .map(|(a, b)| Cubic::lerp(a, b, t))
                        .collect(),
                    closed: if t < 0.5 {
                        pair.from_closed
                    } else {
                        pair.to_closed
                    },
                })
                .collect(),
        )
    }
}

/// Bounds of the control points: cheap, and good enough to rank and pair.
fn hull(subpath: &Subpath) -> Rectangle {
    let mut min = Point::new(f32::INFINITY, f32::INFINITY);
    let mut max = Point::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
    for c in &subpath.segments {
        for p in [c.p0, c.p1, c.p2, c.p3] {
            min = Point::new(min.x.min(p.x), min.y.min(p.y));
            max = Point::new(max.x.max(p.x), max.y.max(p.y));
        }
    }
    Rectangle::new(min, Size::new(max.x - min.x, max.y - min.y))
}

fn area(subpath: &Subpath) -> f32 {
    let hull = hull(subpath);
    hull.width * hull.height
}

/// The same structure as `subpath`, every point at its centre: what a
/// subpath with no partner grows out of or shrinks into.
fn collapsed(subpath: &Subpath) -> Subpath {
    let centre = hull(subpath).center();
    Subpath {
        segments: vec![Cubic::point(centre); subpath.segments.len()],
        closed: subpath.closed,
    }
}

/// Pairs the largest subpaths first, each with the nearest one left on the
/// other side; the rest pair with a collapsed copy of themselves.
fn pair_subpaths(from: &[Subpath], to: &[Subpath]) -> Vec<(Subpath, Subpath)> {
    // A `fn` item, not a closure: a closure's parameter type is fixed to one
    // concrete lifetime on first use, which `from` and `to` do not share.
    fn by_area(subpaths: &[Subpath]) -> Vec<&Subpath> {
        let mut sorted: Vec<&Subpath> = subpaths.iter().collect();
        sorted.sort_by(|a, b| area(b).total_cmp(&area(a)));
        sorted
    }
    let from = by_area(from);
    let mut left: Vec<Option<&Subpath>> = by_area(to).into_iter().map(Some).collect();
    let mut pairs = Vec::with_capacity(from.len().max(left.len()));

    for a in from {
        let centre = hull(a).center();
        let nearest = left
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.map(|b| (i, hull(b).center().distance(centre))))
            .min_by(|x, y| x.1.total_cmp(&y.1));

        match nearest.and_then(|(i, _)| left[i].take()) {
            Some(b) => pairs.push((a.clone(), b.clone())),
            None => pairs.push((a.clone(), collapsed(a))),
        }
    }

    for b in left.into_iter().flatten() {
        pairs.push((collapsed(b), b.clone()));
    }

    pairs
}

fn match_pair(a: &Subpath, b: &Subpath) -> Matched {
    let n = a.segments.len().max(b.segments.len());
    let from = subdivide_to(&a.segments, n);
    let to = subdivide_to(&b.segments, n);
    // Only a pair of closed loops may rotate; every pair still has a
    // direction, since the whole path reverses together.
    let alignment = Alignment::of(&from, &to, a.closed && b.closed);

    Matched {
        pair: Pair {
            from,
            to,
            from_closed: a.closed,
            to_closed: b.closed,
        },
        alignment,
    }
}

/// Subdivides `segments` to `n` pieces (capped at [`MAX_PATH_SEGMENTS`]) in
/// `O(n)` time into a fresh vector, allocating splits proportionally to
/// segment arc length so the new nodes fall evenly without quadratic
/// `Vec::insert` shifting.
fn subdivide_to(segments: &[Cubic], n: usize) -> Vec<Cubic> {
    let m = segments.len();
    let target = n.min(MAX_PATH_SEGMENTS);
    if m == 0 || target <= m {
        return segments.to_vec();
    }

    let lengths: Vec<f32> = segments.iter().map(Cubic::length).collect();
    let total: f64 = lengths.iter().map(|&l| f64::from(l)).sum();
    let extra = target - m;
    let mut counts = vec![1_usize; m];

    if total > 0.0 {
        let mut remaining = extra;
        for (count, &len) in counts.iter_mut().zip(&lengths) {
            let share = ((f64::from(len) / total) * extra as f64).floor() as usize;
            let add = share.min(remaining);
            *count += add;
            remaining -= add;
        }
        if remaining >= m {
            let uniform = remaining / m;
            for count in &mut counts {
                *count += uniform;
            }
            remaining %= m;
        }
        if remaining > 0 {
            let mut order: Vec<usize> = (0..m).collect();
            let piece_len = |i: usize| f64::from(lengths[i]) / counts[i] as f64;
            let cmp =
                |&a: &usize, &b: &usize| piece_len(b).total_cmp(&piece_len(a)).then(b.cmp(&a));
            if remaining < m {
                order.select_nth_unstable_by(remaining - 1, cmp);
            }
            for &idx in &order[..remaining] {
                counts[idx] += 1;
            }
        }
    } else {
        let base = extra / m;
        let rem = extra % m;
        for (i, count) in counts.iter_mut().enumerate() {
            *count += base + usize::from(i < rem);
        }
    }

    let mut out = Vec::with_capacity(target);
    for (&segment, count) in segments.iter().zip(counts) {
        split_into(segment, count, &mut out);
    }
    debug_assert_eq!(out.len(), target);
    out
}

/// Recursively splits `cubic` into `count` equal-arc-length pieces by binary
/// de Casteljau subdivision (`O(count)` splits, `O(log count)` stack depth).
fn split_into(cubic: Cubic, count: usize, out: &mut Vec<Cubic>) {
    if count <= 1 {
        out.push(cubic);
        return;
    }
    let left_count = count / 2;
    let right_count = count - left_count;
    let fraction = left_count as f32 / count as f32;
    let (left, right) = cubic.split(cubic.fraction_length_t(fraction));
    split_into(left, left_count, out);
    split_into(right, right_count, out);
}

/// A pair matched in structure, its alignment still an open choice.
struct Matched {
    pair: Pair,
    alignment: Alignment,
}

impl Matched {
    /// The pair with its alignment applied, `to` run backwards or not as the
    /// whole path decided.
    fn into_pair(self, reverse: bool) -> Pair {
        let mut pair = self.pair;
        let (_, shift) = if reverse {
            self.alignment.reversed
        } else {
            self.alignment.forward
        };
        let source = if reverse {
            pair.to.iter().rev().map(Cubic::reversed).collect()
        } else {
            pair.to
        };
        let n = source.len();
        pair.to = (0..n).map(|i| source[(i + shift) % n]).collect();
        pair
    }
}

/// The cheapest alignment of `to` against `from` — the summed squared
/// distance between corresponding nodes — taken once for each direction of
/// `to`. A pair of closed loops tries every rotation; any other pair only
/// its direction, since an open subpath's ends are its ends.
struct Alignment {
    forward: (f32, usize),
    reversed: (f32, usize),
}

impl Alignment {
    fn of(from: &[Cubic], to: &[Cubic], rotate: bool) -> Self {
        let n = to.len();
        let stride = n.div_ceil(ALIGN_BUDGET).max(1);
        let shifts: Vec<usize> = if rotate {
            (0..n).step_by(stride).collect()
        } else {
            vec![0]
        };

        let best = |candidate: &[Cubic]| -> (f32, usize) {
            shifts
                .iter()
                .map(|&shift| {
                    let cost: f32 = (0..n)
                        .map(|i| {
                            let d = from[i].p0 - candidate[(i + shift) % n].p0;
                            d.x * d.x + d.y * d.y
                        })
                        .sum();
                    (cost, shift)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .expect("a subpath has at least one segment")
        };

        let backwards: Vec<Cubic> = to.iter().rev().map(Cubic::reversed).collect();
        Self {
            forward: best(to),
            reversed: best(&backwards),
        }
    }
}

/// The most velocity, in morph progress per second, a retarget carries into
/// the next morph. A retarget onto a shape almost where the current one is
/// would otherwise turn a gentle motion into a lurch.
#[cfg(any(test, feature = "geometry"))]
pub(crate) const MAX_CARRIED_VELOCITY: f32 = 8.0;

/// How many points along the paths compare the old motion with the new.
#[cfg(any(test, feature = "geometry"))]
const VELOCITY_SAMPLES: usize = 64;

/// A morph that follows a target: the high-level API of the path widget.
///
/// It rests at its target. A new target starts a morph from the shape on
/// screen right now — mid-flight included — so a retarget never jumps back.
/// Its progress is a widget-owned [`Spring`](crate::Spring) from `0` to `1`.
#[cfg(any(test, feature = "geometry"))]
#[derive(Debug, Clone)]
pub(crate) struct MorphDriver {
    params: crate::SpringParams,
    carry: bool,
    target: std::sync::Arc<PathData>,
    /// `None` at rest on `target`.
    morph: Option<Morph>,
    spring: crate::Spring,
    /// The default view box at the moment of the last retarget: where
    /// [`view_box`](Self::view_box) sets out from.
    from_box: Rectangle,
    /// Bumped on every change of shape, for the widget's geometry cache.
    generation: u64,
}

#[cfg(any(test, feature = "geometry"))]
impl MorphDriver {
    pub(crate) fn new(
        target: std::sync::Arc<PathData>,
        params: crate::SpringParams,
        carry: bool,
    ) -> Self {
        let from_box = target.bounds();
        Self {
            params,
            carry,
            target,
            morph: None,
            spring: crate::Spring::new(params, 1.0),
            from_box,
            generation: 0,
        }
    }

    /// Takes the view's current tuning; applies from the next retarget.
    #[allow(dead_code)] // only called by the path widget (feature `geometry`)
    pub(crate) fn set_tuning(&mut self, params: crate::SpringParams, carry: bool) {
        self.params = params;
        self.carry = carry;
    }

    pub(crate) fn retarget(&mut self, target: std::sync::Arc<PathData>) {
        if std::sync::Arc::ptr_eq(&target, &self.target) || *target == *self.target {
            return;
        }

        let snapshot = self.shape();
        let velocity = if self.carry {
            self.carried_velocity(&snapshot, &target)
        } else {
            0.0
        };

        // The box on screen right now: with default fitting, a box that
        // jumped here would move the rendered shape before any time passed.
        self.from_box = self.view_box();
        self.morph = Some(Morph::new(&snapshot, &target));
        self.spring = crate::Spring::new(self.params, 0.0).with_velocity(velocity);
        self.spring.set_target(1.0);
        self.target = target;
        self.generation += 1;
    }

    pub(crate) fn tick(&mut self, dt: f32) {
        if self.morph.is_none() {
            return;
        }

        self.spring.tick(dt);
        if self.spring.is_settled() {
            self.spring.snap();
            self.morph = None;
        }
        self.generation += 1;
    }

    pub(crate) fn is_settled(&self) -> bool {
        self.morph.is_none()
    }

    pub(crate) fn shape(&self) -> PathData {
        match &self.morph {
            Some(morph) => morph.at(self.spring.position()),
            None => (*self.target).clone(),
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// The default view box for the shape currently on screen: the target's
    /// bounds at rest, and mid-flight a lerp from the box at the moment of
    /// the retarget to the target's bounds, riding the same spring as the
    /// shape. It sets out from where the box already was and arrives exactly
    /// on the target's, so with default fitting neither a retarget nor
    /// settling moves the rendered shape by itself. It deliberately never
    /// tracks the in-between shape's own bounds, which shrink and grow every
    /// frame, the same reason [`Morph::bounds`] exists.
    #[allow(dead_code)] // only called by the path widget (feature `geometry`)
    pub(crate) fn view_box(&self) -> Rectangle {
        let target = self.target.bounds();
        if self.morph.is_none() {
            return target;
        }

        // Clamped: an overshooting spring must not turn the box inside out.
        let t = self.spring.position().clamp(0.0, 1.0);
        let lerp = |a: f32, b: f32| a * (1.0 - t) + b * t;
        Rectangle::new(
            Point::new(
                lerp(self.from_box.x, target.x),
                lerp(self.from_box.y, target.y),
            ),
            Size::new(
                lerp(self.from_box.width, target.width),
                lerp(self.from_box.height, target.height),
            ),
        )
    }

    /// The progress velocity of a new morph that keeps the shape's points
    /// moving as they were.
    ///
    /// The old progress and the new one measure different displacements
    /// (`to_old − from_old` against `target − snapshot`), and their nodes no
    /// longer correspond after the new matching, so both are sampled at
    /// equal fractions of arc length and the old point velocities are
    /// projected onto the new displacement by least squares.
    fn carried_velocity(&self, snapshot: &PathData, target: &PathData) -> f32 {
        let Some(morph) = &self.morph else {
            return 0.0;
        };

        let old = displacements(&morph.at(0.0), &morph.at(1.0));
        let new = displacements(snapshot, target);
        let v = self.spring.velocity();

        let along: f32 = old
            .iter()
            .zip(&new)
            .map(|(a, b)| v * (a.x * b.x + a.y * b.y))
            .sum();
        let norm: f32 = new.iter().map(|b| b.x * b.x + b.y * b.y).sum();

        if norm <= f32::EPSILON {
            return 0.0;
        }

        // Negative when the new target lies against the motion: the shape
        // keeps going its old way briefly (progress below 0 extrapolates past
        // the snapshot, as an overshoot does past 1) before turning back.
        (along / norm).clamp(-MAX_CARRIED_VELOCITY, MAX_CARRIED_VELOCITY)
    }
}

/// Point by point, at equal fractions of each path's length, how far `to`
/// is from `from`.
#[cfg(any(test, feature = "geometry"))]
fn displacements(from: &PathData, to: &PathData) -> Vec<iced_core::Vector> {
    let (a, b) = (super::ArcLength::new(from), super::ArcLength::new(to));
    (0..VELOCITY_SAMPLES)
        .map(|k| {
            let u = k as f32 / (VELOCITY_SAMPLES - 1) as f32;
            b.point_at(to, u) - a.point_at(from, u)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use iced_core::Point;

    use super::Morph;
    use crate::path::PathData;

    fn polygon(points: &[(f32, f32)], closed: bool) -> PathData {
        let mut builder = PathData::builder().move_to(Point::new(points[0].0, points[0].1));
        for &(x, y) in &points[1..] {
            builder = builder.line_to(Point::new(x, y));
        }
        if closed {
            builder = builder.close();
        }
        builder.build().unwrap()
    }

    fn square(side: f32) -> PathData {
        polygon(&[(0.0, 0.0), (side, 0.0), (side, side), (0.0, side)], true)
    }

    fn nodes(path: &PathData) -> Vec<Point> {
        path.subpaths[0].segments.iter().map(|s| s.p0).collect()
    }

    fn near(a: &[Point], b: &[Point]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.distance(*b) < 1e-3)
    }

    #[test]
    fn the_default_view_box_is_the_union_of_both_ends_bounds() {
        // Neither end contains the other, so the union is a real test of
        // both being taken into account, not just the larger one winning.
        let from = polygon(&[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], true);
        let to = polygon(&[(5.0, 5.0), (25.0, 5.0), (25.0, 15.0), (5.0, 15.0)], true);
        let expected = from.bounds().union(&to.bounds());

        assert_eq!(Morph::new(&from, &to).bounds(), expected);
    }

    #[test]
    fn the_ends_of_a_morph_are_its_paths_exactly() {
        let (small, large) = (square(10.0), square(20.0));
        let morph = Morph::new(&small, &large);
        assert_eq!(morph.at(0.0), small);
        assert_eq!(morph.at(1.0), large);
    }

    #[test]
    fn a_path_morphed_into_itself_stays_put() {
        let path = square(10.0);
        let morph = Morph::new(&path, &path);
        for t in [0.1, 0.37, 0.5, 0.93] {
            assert!(near(&nodes(&morph.at(t)), &nodes(&path)), "t = {t}");
        }
    }

    #[test]
    fn a_loop_started_elsewhere_or_run_backwards_is_aligned() {
        let path = square(10.0);
        let shifted = polygon(&[(10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)], true);
        let backwards = polygon(&[(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0)], true);

        for other in [shifted, backwards] {
            let morph = Morph::new(&path, &other);
            assert!(
                near(&nodes(&morph.at(0.5)), &nodes(&path)),
                "halfway between one square and the same square is that square"
            );
        }
    }

    #[test]
    fn matching_keeps_the_targets_relative_winding() {
        // Both source squares wind the same way; the target's inner square
        // winds the other way, cutting a hole under the nonzero rule.
        // Reversing only that loop during matching would fill the hole at
        // `t = 1`, so the direction must be one choice for the whole path.
        let two_squares = |inner: &[(f32, f32)]| -> PathData {
            let mut builder = PathData::builder()
                .move_to(Point::new(0.0, 0.0))
                .line_to(Point::new(10.0, 0.0))
                .line_to(Point::new(10.0, 10.0))
                .line_to(Point::new(0.0, 10.0))
                .close()
                .move_to(Point::new(inner[0].0, inner[0].1));
            for &(x, y) in &inner[1..] {
                builder = builder.line_to(Point::new(x, y));
            }
            builder.close().build().unwrap()
        };
        let same_winding = two_squares(&[(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)]);
        let with_hole = two_squares(&[(3.0, 3.0), (3.0, 7.0), (7.0, 7.0), (7.0, 3.0)]);

        // Twice the shoelace area over the segment endpoints: its sign is
        // the loop's winding.
        let winding = |subpath: &crate::path::Subpath| -> f32 {
            subpath
                .segments
                .iter()
                .map(|s| s.p0.x * s.p3.y - s.p3.x * s.p0.y)
                .sum()
        };

        let end = Morph::new(&same_winding, &with_hole).at(1.0);
        assert_eq!(end.subpath_count(), 2);
        assert!(
            winding(&end.subpaths[0]) * winding(&end.subpaths[1]) < 0.0,
            "the hole still winds against the outline"
        );

        let start = Morph::new(&same_winding, &with_hole).at(0.0);
        assert!(
            winding(&start.subpaths[0]) * winding(&start.subpaths[1]) > 0.0,
            "and the source is untouched"
        );
    }

    #[test]
    fn an_open_contour_reverses_with_the_rest_of_the_path() {
        // The outer loop of the target runs backwards, so the whole path
        // reverses to align it — and the open inner contour must reverse
        // with it. A fill closes open contours implicitly, so leaving one
        // as it lies would flip its winding relative to the loop, turning
        // the target's hole solid (or its solid into a hole) at `t = 1`.
        let with_open_inner = |outer: &[(f32, f32)]| -> PathData {
            let mut builder = PathData::builder().move_to(Point::new(outer[0].0, outer[0].1));
            for &(x, y) in &outer[1..] {
                builder = builder.line_to(Point::new(x, y));
            }
            builder
                .close()
                .move_to(Point::new(3.0, 3.0))
                .line_to(Point::new(7.0, 3.0))
                .line_to(Point::new(7.0, 7.0))
                .line_to(Point::new(3.0, 7.0))
                .build()
                .unwrap()
        };
        let from = with_open_inner(&[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]);
        let to = with_open_inner(&[(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0)]);

        // Shoelace over the nodes, the implicit closing edge included, so an
        // open contour's winding is the one a fill gives it.
        let winding = |subpath: &crate::path::Subpath| -> f32 {
            let closing = subpath
                .segments
                .last()
                .zip(subpath.segments.first())
                .map_or(0.0, |(last, first)| {
                    last.p3.x * first.p0.y - first.p0.x * last.p3.y
                });
            subpath
                .segments
                .iter()
                .map(|s| s.p0.x * s.p3.y - s.p3.x * s.p0.y)
                .sum::<f32>()
                + closing
        };
        let relative = |path: &PathData| -> f32 {
            assert_eq!(path.subpath_count(), 2);
            winding(&path.subpaths[0]) * winding(&path.subpaths[1])
        };

        let end = Morph::new(&from, &to).at(1.0);
        assert!(
            relative(&end) * relative(&to) > 0.0,
            "the inner contour still winds with the outline, as the target has it"
        );
    }

    #[test]
    fn unlike_structures_are_equalised() {
        let triangle = polygon(&[(0.0, 0.0), (10.0, 0.0), (5.0, 8.0)], true);
        let morph = Morph::new(&triangle, &square(10.0));
        assert_eq!(morph.at(0.3).segment_count(), 4);

        let one = square(10.0);
        let two = PathData::builder()
            .move_to(Point::ORIGIN)
            .line_to(Point::new(10.0, 0.0))
            .move_to(Point::new(40.0, 40.0))
            .line_to(Point::new(50.0, 40.0))
            .build()
            .unwrap();
        let grown = Morph::new(&one, &two);
        let start = grown.at(0.0);
        assert_eq!(start.subpath_count(), 2);
        let seed = &start.subpaths[1];
        assert!(
            seed.segments
                .iter()
                .all(|s| s.p0 == s.p3 && s.p0 == seed.segments[0].p0),
            "the subpath with no partner grows out of a point"
        );
    }

    #[test]
    fn morphs_between_unlike_paths_stay_finite() {
        // Review Focus 3: one open segment into a closed fifty-gon, and far
        // outside the unit range, as an overshooting spring asks for.
        let line = polygon(&[(0.0, 0.0), (10.0, 0.0)], false);
        let ring: Vec<(f32, f32)> = (0..50)
            .map(|k| {
                let a = k as f32 / 50.0 * std::f32::consts::TAU;
                (20.0 * a.cos(), 20.0 * a.sin())
            })
            .collect();
        let ring = polygon(&ring, true);

        let morph = Morph::new(&line, &ring);
        for t in [-0.5, 0.0, 0.5, 1.0, 1.5] {
            let shape = morph.at(t);
            assert_eq!(shape.segment_count(), 50);
            assert!(
                shape
                    .subpaths
                    .iter()
                    .flat_map(|s| &s.segments)
                    .all(super::Cubic::is_finite),
                "t = {t}"
            );
        }
        assert!(
            !morph.at(0.2).is_closed_loop(),
            "the open end wins below one half"
        );
        assert!(morph.at(0.8).is_closed_loop(), "the closed end wins above");
    }

    use std::sync::Arc;

    use super::{MAX_CARRIED_VELOCITY, MorphDriver};
    use crate::SpringParams;

    const DT: f32 = 1.0 / 60.0;

    fn centred_square(side: f32) -> Arc<PathData> {
        let h = side / 2.0;
        Arc::new(polygon(&[(-h, -h), (h, -h), (h, h), (-h, h)], true))
    }

    fn width(driver: &MorphDriver) -> f32 {
        driver.shape().bounds().width
    }

    /// How fast the shape grows in the frame before a retarget, against its
    /// instantaneous speed right after.
    ///
    /// "After" is sampled over a 1 ms tick rather than a full `DT` frame: a
    /// 400 ms spring's velocity changes fast enough that a 16.67 ms average
    /// blurs the very thing being measured (the speed the instant the new
    /// morph starts), so the reported speed for "after" is not what a
    /// same-length "before" average would suggest.
    fn growth_around_a_retarget(carry: bool) -> (f32, f32) {
        growth_around_a_retarget_to(carry, 30.0)
    }

    fn growth_around_a_retarget_to(carry: bool, side: f32) -> (f32, f32) {
        const INSTANT: f32 = 0.001;

        let params = SpringParams::new(0.0, std::time::Duration::from_millis(400));
        let mut driver = MorphDriver::new(centred_square(10.0), params, carry);
        driver.retarget(centred_square(20.0));
        for _ in 0..9 {
            driver.tick(DT);
        }
        let before = width(&driver);
        driver.tick(DT);
        let speed_before = (width(&driver) - before) / DT;

        driver.retarget(centred_square(side));
        let at_retarget = width(&driver);
        driver.tick(INSTANT);
        let speed_after = (width(&driver) - at_retarget) / INSTANT;

        (speed_before, speed_after)
    }

    #[test]
    fn carrying_velocity_keeps_the_shape_moving_through_a_retarget() {
        let (before, after) = growth_around_a_retarget(true);
        assert!(before > 1.0, "mid-flight: {before}");
        assert!(
            after > 0.6 * before && after < 1.6 * before,
            "carried: {before} then {after}"
        );
    }

    #[test]
    fn carrying_velocity_keeps_outward_momentum_when_the_target_shrinks() {
        let (before, after) = growth_around_a_retarget_to(true, 5.0);
        assert!(before > 1.0, "mid-flight: {before}");
        assert!(
            after > 0.6 * before && after < 1.6 * before,
            "still growing at first: {before} then {after}"
        );
    }

    #[test]
    fn without_carrying_a_retarget_starts_from_rest() {
        let (before, after) = growth_around_a_retarget(false);
        assert!(after < 0.35 * before, "from rest: {before} then {after}");
    }

    #[test]
    fn a_retarget_does_not_jump_and_the_same_target_changes_nothing() {
        let params = SpringParams::default();
        let mut driver = MorphDriver::new(centred_square(10.0), params, false);
        driver.retarget(centred_square(20.0));
        for _ in 0..6 {
            driver.tick(DT);
        }
        let shape = driver.shape();
        driver.retarget(centred_square(30.0));
        assert!((driver.shape().bounds().width - shape.bounds().width).abs() < 1e-3);

        let generation = driver.generation();
        driver.retarget(centred_square(30.0));
        assert_eq!(
            driver.generation(),
            generation,
            "an equal target is not a retarget"
        );

        for _ in 0..600 {
            driver.tick(DT);
        }
        assert!(driver.is_settled());
        assert_eq!(driver.shape(), *centred_square(30.0));
    }

    #[test]
    fn the_default_view_box_is_continuous_across_retarget_and_settle() {
        // The ends overlap without containing each other, so under the old
        // union box both the retarget (10 wide to 25) and settling (25 to
        // 20) would snap the box, moving a default-fitted shape in one frame.
        let params = SpringParams::new(0.0, std::time::Duration::from_millis(400));
        let from = Arc::new(polygon(
            &[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
            true,
        ));
        let to = Arc::new(polygon(
            &[(5.0, 5.0), (25.0, 5.0), (25.0, 15.0), (5.0, 15.0)],
            true,
        ));

        let mut driver = MorphDriver::new(Arc::clone(&from), params, false);
        let resting = driver.view_box();
        driver.retarget(Arc::clone(&to));
        assert_eq!(driver.view_box(), resting, "a retarget holds the box");

        let mut previous = driver.view_box();
        let mut largest = 0.0_f32;
        for _ in 0..600 {
            driver.tick(DT);
            let now = driver.view_box();
            for (a, b) in [
                (now.x, previous.x),
                (now.y, previous.y),
                (now.width, previous.width),
                (now.height, previous.height),
            ] {
                largest = largest.max((a - b).abs());
            }
            previous = now;
            if driver.is_settled() {
                break;
            }
        }

        assert!(driver.is_settled());
        assert_eq!(driver.view_box(), to.bounds(), "and it lands on the target");
        assert!(largest < 3.0, "no frame jumps the box: {largest}");
    }

    #[test]
    fn a_carried_velocity_is_bounded() {
        const {
            assert!(
                MAX_CARRIED_VELOCITY > 3.0,
                "room for the mid-flight speed above"
            );
        };
    }

    #[test]
    fn subdivide_to_preserves_geometry_in_linear_time_and_respects_budget() {
        use crate::path::ArcLength;
        use crate::path::data::{MAX_PATH_SEGMENTS, Subpath};

        // Curve with mixed straight and bent segments of unequal lengths.
        let original = PathData::builder()
            .move_to(Point::new(0.0, 0.0))
            .cubic_to(
                Point::new(0.0, 80.0),
                Point::new(100.0, 80.0),
                Point::new(100.0, 0.0),
            )
            .line_to(Point::new(120.0, 0.0))
            .line_to(Point::new(120.0, 40.0))
            .build()
            .unwrap();
        let orig_len = ArcLength::new(&original);

        // Subdivide to 10,000 segments in O(N) — would be ~10^8 shifts under O(N^2).
        let subdivided_segs = super::subdivide_to(&original.subpaths[0].segments, 10_000);
        assert_eq!(subdivided_segs.len(), 10_000);

        // Continuous chain from start to end.
        assert_eq!(subdivided_segs[0].p0, original.subpaths[0].segments[0].p0);
        assert_eq!(
            subdivided_segs.last().unwrap().p3,
            original.subpaths[0].segments.last().unwrap().p3
        );
        for pair in subdivided_segs.windows(2) {
            assert!(
                pair[0].p3.distance(pair[1].p0) < 1e-4,
                "gap between {:?} and {:?}",
                pair[0].p3,
                pair[1].p0
            );
        }

        let subdivided = PathData::from_subpaths_unchecked(vec![Subpath {
            segments: subdivided_segs,
            closed: false,
        }]);
        let sub_len = ArcLength::new(&subdivided);
        assert!(
            (orig_len.length() - sub_len.length()).abs() < 0.25,
            "arc length drifted: {} vs {}",
            orig_len.length(),
            sub_len.length()
        );
        for k in 0..=40 {
            let u = k as f32 / 40.0;
            let p_orig = orig_len.point_at(&original, u);
            let p_sub = sub_len.point_at(&subdivided, u);
            assert!(
                p_orig.distance(p_sub) < 0.2,
                "geometry drifted at u={u}: {p_orig:?} vs {p_sub:?}"
            );
        }

        // Requesting past MAX_PATH_SEGMENTS caps cleanly at MAX_PATH_SEGMENTS.
        let capped = super::subdivide_to(&original.subpaths[0].segments, MAX_PATH_SEGMENTS + 500);
        assert_eq!(capped.len(), MAX_PATH_SEGMENTS);
    }
}
