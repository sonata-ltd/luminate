//! Interactive coverage for dense arrangements. Exact curved intersection areas
//! require 2^k subsets of k partial curves. Instead, take one joint visibility
//! sample in each of 32×32 strata. Only strata crossed by a footprint or
//! depth boundary can contribute area error (at most 1/1024 per such stratum).
//! Geometry and ordering use the same positions on both rendering backends.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use num_traits::{ToPrimitive, Zero};

use super::Q;
use super::geometry::{Class, DLine, Footprint};
use super::partition::Visible;

const SIDE: u32 = 32;
pub(crate) const SAMPLES: u32 = SIDE * SIDE;
pub(crate) const MAX_ANALYTIC_CURVES: usize = 3;
const CURVES: usize = MAX_ANALYTIC_CURVES + 1;

/// Identical footprints share their exact intersection, so only distinct
/// curved footprints count towards the budget.
pub(crate) fn dense<'a>(
    footprints: impl ExactSizeIterator<Item = &'a Footprint>,
    px: i32,
    py: i32,
) -> bool {
    if footprints.len() < CURVES {
        return false;
    }
    let mut keys = [None; CURVES];
    let mut count = 0;
    for f in footprints {
        if !f.arcs.is_empty()
            && !keys[..count].contains(&Some(f.key.as_slice()))
            && f.classify(px, py) == Class::Edge
            && f.support.as_ref().is_none_or(|s| !s.n[2].is_zero())
            && f.arcs.iter().any(|a| !a.misses(px, py))
        {
            keys[count] = Some(&f.key);
            count += 1;
            if count == CURVES {
                return true;
            }
        }
    }
    false
}

/// With k crossing straight and depth lines, the analytic arrangement can
/// have 1 + k(k+1)/2 faces. Bound the combined cuts before either walker
/// subdivides, leaving at most 121 faces for the analytic fold.
pub(crate) const MAX_CUTS: usize = 15;

pub(crate) fn dense_cuts(elements: &[Visible<'_>], px: i32, py: i32) -> bool {
    let mut present = Vec::new();
    let mut cuts = 0;
    for (i, e) in elements.iter().enumerate() {
        let f = e.footprint;
        if f.support.as_ref().is_some_and(|s| s.n[2].is_zero()) {
            continue;
        }
        match f.classify(px, py) {
            Class::Outside => continue,
            Class::Inside => {}
            Class::Edge => {
                for line in &f.lines {
                    cuts += usize::from(line.crosses(px, py));
                    if cuts > MAX_CUTS {
                        return true;
                    }
                }
            }
        }
        present.push(i);
    }
    super::partition::depth_cuts(elements, &present, px, py)
        .nth(MAX_CUTS - cuts)
        .is_some()
}

// Translate exactly before rounding, even when device coordinates are large.
fn local(line: &DLine, origin: &[Q; 2]) -> [Q; 3] {
    [
        line.a.clone(),
        line.b.clone(),
        line.eval(&origin[0], &origin[1]),
    ]
}

// Normalize to unit coefficients. For coordinates in [0, 1] the coefficient
// and evaluation errors of the six-term polynomial sum to < 32 epsilon.
fn normalized<const N: usize>(q: &[Q; N]) -> [f64; N] {
    let scale = q.iter().map(Q::abs).max().unwrap();
    if scale.is_zero() {
        return [0.0; N];
    }
    std::array::from_fn(|i| (&q[i] / &scale).to_f64().expect("unit coefficient"))
}

fn sign(v: f64) -> Option<Ordering> {
    (v.abs() > 32.0 * f64::EPSILON).then(|| v.total_cmp(&0.0))
}

fn linear(l: &[f64; 3], x: f64, y: f64) -> f64 {
    l[0] * x + l[1] * y + l[2]
}

#[derive(Debug, Clone)]
struct Corner {
    quadrant: [[f64; 3]; 2],
    ellipse: [f64; 6],
}

#[derive(Debug, Clone)]
pub(crate) struct Shape {
    lines: Box<[[f64; 3]]>,
    corners: Box<[Corner]>,
}

impl Shape {
    /// Charge the lazy predicate allocation even before its first use.
    #[cfg(feature = "wgpu")]
    pub(crate) fn heap_bytes_for(f: &Footprint) -> usize {
        size_of::<Self>()
            + f.lines.len() * size_of::<[f64; 3]>()
            + f.arcs.len() * size_of::<Corner>()
    }

    fn new(f: &Footprint, ox: i32, oy: i32) -> Self {
        let origin = &[Q::from_integer(ox.into()), Q::from_integer(oy.into())];
        let lines = f
            .lines
            .iter()
            .map(|l| normalized(&local(l, origin)))
            .collect();
        let corners = f
            .arcs
            .iter()
            .map(|arc| {
                // The quadrant lines are sx·(U-cx·S), sy·(V-cy·S), both
                // multiplied by sign(det). The ellipse's inside predicate is
                // S² - ((U-cx·S)/rx)² - ((V-cy·S)/ry)² >= 0.
                let [u, v] = arc.square.each_ref().map(|l| local(l, origin));
                let quadrant = [normalized(&u), normalized(&v)];
                let u = u.map(|a| a / &arc.radii.0);
                let v = v.map(|a| a / &arc.radii.1);
                let [a, b, c] = &f.h.adj[2];
                let s = [a.clone(), b.clone(), a * &origin[0] + b * &origin[1] + c];
                let coef = |i: usize, j: usize| &s[i] * &s[j] - &u[i] * &u[j] - &v[i] * &v[j];
                let twice = |a: Q| &a + &a;
                let ellipse = normalized(&[
                    coef(0, 0),
                    twice(coef(0, 1)),
                    coef(1, 1),
                    twice(coef(0, 2)),
                    twice(coef(1, 2)),
                    coef(2, 2),
                ]);
                Corner { quadrant, ellipse }
            })
            .collect();
        Self { lines, corners }
    }

    /// Move the predicates into this pixel once. Coefficients were rounded
    /// after exact translation to the footprint origin. For |x|, |y| <= m
    /// the shift and evaluation errors are below 64 epsilon·m² (m >= 1).
    fn pixel(&self, dx: f64, dy: f64) -> Pixel {
        let m = dx.abs().max(dy.abs()) + 1.;
        let linear_error = 64. * f64::EPSILON * m;
        let conic_error = linear_error * m;
        let shift = |l: &[f64; 3]| [l[0], l[1], linear(l, dx, dy)];
        let minimum = |[a, b, c]: [f64; 3]| a.min(0.) + b.min(0.) + c;
        let maximum = |[a, b, c]: [f64; 3]| a.max(0.) + b.max(0.) + c;
        let lines = self
            .lines
            .iter()
            .map(shift)
            .filter(|l| minimum(*l) <= linear_error)
            .collect();
        let corners = self
            .corners
            .iter()
            .filter_map(|c| {
                let quadrant = c.quadrant.each_ref().map(shift);
                if quadrant.iter().any(|l| maximum(*l) < -linear_error) {
                    return None;
                }
                let [xx, xy, yy, lx, ly, k] = c.ellipse;
                let ellipse = [
                    xx,
                    xy,
                    yy,
                    2. * xx * dx + xy * dy + lx,
                    2. * yy * dy + xy * dx + ly,
                    (xx * dx + xy * dy + lx) * dx + (yy * dy + ly) * dy + k,
                ];
                Some(Corner { quadrant, ellipse })
            })
            .collect();
        Pixel {
            lines,
            corners,
            linear_error,
            conic_error,
        }
    }
}

struct Pixel {
    lines: Vec<[f64; 3]>,
    corners: Vec<Corner>,
    linear_error: f64,
    conic_error: f64,
}

impl Pixel {
    fn contains(&self, x: f64, y: f64) -> Option<bool> {
        for l in &self.lines {
            let v = linear(l, x, y);
            if v.abs() <= self.linear_error {
                return None;
            }
            if v < 0. {
                return Some(false);
            }
        }
        for c in &self.corners {
            let [xx, xy, yy, lx, ly, k] = c.ellipse;
            let v = (xx * x + xy * y + lx) * x + (yy * y + ly) * y + k;
            if v > self.conic_error {
                continue;
            }
            let quadrant = c.quadrant.each_ref().map(|l| linear(l, x, y));
            if quadrant.iter().any(|v| *v < -self.linear_error) {
                continue;
            }
            if v < -self.conic_error && quadrant.iter().all(|v| *v > self.linear_error) {
                return Some(false);
            }
            return None;
        }
        Some(true)
    }
}

/// Count equal ordered covering sets, including the empty set. The result
/// has at most SAMPLES entries regardless of plane count.
pub(crate) fn regions(elements: &[Visible<'_>], px: i32, py: i32) -> BTreeMap<Vec<usize>, u32> {
    let origin = [Q::from_integer(px.into()), Q::from_integer(py.into())];
    let mut present: Vec<_> = elements
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            if e.footprint
                .support
                .as_ref()
                .is_some_and(|s| s.n[2].is_zero())
            {
                return None;
            }
            match e.footprint.classify(px, py) {
                Class::Outside => None,
                Class::Inside => Some((i, None)),
                Class::Edge => {
                    let f = e.footprint;
                    let dx = f64::from(px) - f64::from(f.bbox[0]);
                    let dy = f64::from(py) - f64::from(f.bbox[1]);
                    // A huge projected box can make the origin-shift error
                    // swamp every test. Rebase exactly for that pixel.
                    let pixel = if dx.max(dy) > 4096. {
                        Shape::new(f, px, py).pixel(0., 0.)
                    } else {
                        f.sampled
                            .get_or_init(|| Box::new(Shape::new(f, f.bbox[0], f.bbox[1])))
                            .pixel(dx, dy)
                    };
                    Some((i, Some(pixel)))
                }
            }
        })
        .collect();
    // Painting order is the tie-break everywhere. Only pairs whose depth
    // actually differs need a further comparison at a sample.
    let painting = |i: usize| (elements[i].block, elements[i].painting.unwrap_or(i), i);
    let flat: BTreeSet<_> = elements
        .iter()
        .filter(|e| e.footprint.support.is_none())
        .map(|e| e.block)
        .collect();
    let mut pairs = BTreeMap::new();
    let mut crossing = false;
    for (p, (i, _)) in present.iter().enumerate() {
        for (j, _) in &present[p + 1..] {
            let (i, j) = ((*i).min(*j), (*i).max(*j));
            let (a, b) = (elements[i], elements[j]);
            if a.block != b.block {
                continue;
            }
            let (Some(sa), Some(sb)) = a.footprint.order_supports(b.footprint) else {
                continue;
            };
            if sa == sb || flat.contains(&a.block) {
                continue;
            }
            let scale = super::q32(a.footprint.scale).expect("finite scale");
            if let Some(l) = sa.difference(sb, &scale) {
                let q = local(&l, &origin);
                if q.iter().any(|c| !c.is_zero()) {
                    let line @ [a, b, c] = normalized(&q);
                    let lo = c + a.min(0.) + b.min(0.);
                    let hi = c + a.max(0.) + b.max(0.);
                    crossing |= lo <= 32. * f64::EPSILON && hi >= -32. * f64::EPSILON;
                    pairs.insert((i, j), (line, l));
                }
            }
        }
    }
    let exact_point = |x: f64, y: f64| {
        (
            super::q64(f64::from(px) + x).unwrap(),
            super::q64(f64::from(py) + y).unwrap(),
        )
    };
    let compare = |i: usize, j: usize, x: f64, y: f64| {
        let tie = || painting(j).cmp(&painting(i));
        let Some((l, exact)) = pairs.get(&(i.min(j), i.max(j))) else {
            return tie();
        };
        let depth = sign(linear(l, x, y)).unwrap_or_else(|| {
            let (x, y) = exact_point(x, y);
            exact.eval(&x, &y).cmp(&Q::zero())
        });
        (if i < j { depth.reverse() } else { depth }).then_with(tie)
    };
    present.sort_by(|(i, _), (j, _)| compare(*i, *j, 0.5, 0.5));
    let mut counts = BTreeMap::new();
    let mut order = Vec::with_capacity(present.len());
    for row in 0..SIDE {
        for col in 0..SIDE {
            // Permute offsets within the strata so a straight edge does
            // not land at the same phase on every row or column.
            let x = (f64::from(col * SIDE + (row * 13) % SIDE) + 0.5) / f64::from(SAMPLES);
            let y = (f64::from(row * SIDE + (col * 19) % SIDE) + 0.5) / f64::from(SAMPLES);
            order.clear();
            order.extend(present.iter().filter_map(|(i, s)| {
                let inside = s.as_ref().is_none_or(|s| {
                    s.contains(x, y).unwrap_or_else(|| {
                        let (x, y) = exact_point(x, y);
                        elements[*i].footprint.contains(&x, &y)
                    })
                });
                inside.then_some(*i)
            }));
            if crossing {
                order.sort_by(|&i, &j| compare(i, j, x, y));
            }
            if let Some(n) = counts.get_mut(order.as_slice()) {
                *n += 1;
            } else {
                counts.insert(order.clone(), 1);
            }
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_projective_predicates_match_exact_containment() {
        // A reflected projective box with unequal radii and a diagonal clip.
        let f = super::super::geometry::footprint_mapped(
            [-1.2, 0.4, 7.0, 0.2, 1.3, -1.5, 0.05, -0.01, 1.],
            [0., 0., 7., 6.],
            [[3., 1.], [2., 2.], [1., 3.], [3., 2.]],
            &[[1., 0.5, -1.0]],
        )
        .unwrap()
        .unwrap();
        let [x0, y0, x1, y1] = f.bbox;
        let shape = Shape::new(&f, x0, y0);
        let mut hits = 0;
        let mut misses = 0;
        for py in y0..y1 {
            for px in x0..x1 {
                let pixel = shape.pixel(f64::from(px - x0), f64::from(py - y0));
                for (x, y) in [(0.09, 0.67), (0.42, 0.25), (0.91, 0.75)] {
                    if let Some(hit) = pixel.contains(x, y) {
                        let exact = f.contains(
                            &super::super::q64(f64::from(px) + x).unwrap(),
                            &super::super::q64(f64::from(py) + y).unwrap(),
                        );
                        assert_eq!(hit, exact, "pixel ({px}, {py}), offset ({x}, {y})");
                        if hit {
                            hits += 1;
                        } else {
                            misses += 1;
                        }
                    }
                }
            }
        }
        assert!(hits > 20 && misses > 20);
    }
}
