//! The per-pixel visibility partition (design v4 §5.1, D77/D78): the pixel
//! is cut by every line where two non-coplanar planes of one block (one 3D
//! context) are at equal depth, so each depth CELL has one front-to-back
//! order; inside a cell the regions are the covering sets, their areas the
//! Möbius inversion of the (convex) footprint intersections' areas. Planes
//! of different blocks keep painting order; coplanar planes (D110) too.

use std::cmp::Ordering;

use num_traits::{One, Zero};

use super::Q;
use super::area::Region;
use super::coplanar::same_plane;
use super::geometry::{Class, DLine, Footprint};
use super::interval::Iv;

/// One element as visibility sees it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Visible<'a> {
    pub(crate) footprint: &'a Footprint,
    /// Painting order between blocks; elements of one 3D context share it.
    pub(crate) block: u32,
    /// Original logical painting rank; synthetic coverage roles share it.
    pub(crate) painting: Option<usize>,
}

/// A region of constant covering set and order.
#[derive(Debug, Clone)]
pub(crate) struct PixelRegion {
    /// Element indices, front to back.
    pub(crate) order: Vec<usize>,
    pub(crate) area: Iv,
    pub(crate) form: super::separation::Form,
}

/// A pixel's partition.
#[derive(Debug, Clone)]
pub(crate) struct Partition {
    pub(crate) regions: Vec<PixelRegion>,
    /// Diagnostic arc pieces, NOT a bound on affine-log term count.
    pub(crate) arcs: crate::coverage::backend::BigUint,
    /// Whether every area is exact.
    pub(crate) exact: bool,
}

/// What the partition could not do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoverageError {
    /// D80: the memory for one cell's arc intersections (2^n for `n` arc
    /// elements partly covering one face of the cell's arrangement) could
    /// not be allocated: a genuine resource failure, reported explicitly.
    /// There is no scene-size ceiling (finish pass RUNSON: `MAX_PARTIAL`
    /// removed).
    Allocation,
    /// The precision was too low for a closed-form step; raise it.
    Precision,
}

fn int(v: i32) -> Q {
    Q::from_integer(v.into())
}

fn square_lines(px: i32, py: i32) -> Vec<DLine> {
    let (o, z) = (Q::one(), Q::zero());
    vec![
        DLine {
            a: o.clone(),
            b: z.clone(),
            c: -int(px),
        },
        DLine {
            a: -o.clone(),
            b: z.clone(),
            c: int(px + 1),
        },
        DLine {
            a: z.clone(),
            b: o.clone(),
            c: -int(py),
        },
        DLine {
            a: z,
            b: -o,
            c: int(py + 1),
        },
    ]
}

fn square(px: i32, py: i32) -> Vec<(Q, Q)> {
    vec![
        (int(px), int(py)),
        (int(px + 1), int(py)),
        (int(px + 1), int(py + 1)),
        (int(px), int(py + 1)),
    ]
}

fn clip(poly: &[(Q, Q)], l: &DLine) -> Vec<(Q, Q)> {
    let n = poly.len();
    let val: Vec<Q> = poly.iter().map(|(x, y)| l.eval(x, y)).collect();
    let mut out = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        if !val[i].is_negative() {
            out.push(poly[i].clone());
        }
        if (val[i].is_negative() && val[j].is_positive())
            || (val[i].is_positive() && val[j].is_negative())
        {
            let t = &val[i] / (&val[i] - &val[j]);
            out.push((
                &poly[i].0 + (&poly[j].0 - &poly[i].0) * &t,
                &poly[i].1 + (&poly[j].1 - &poly[i].1) * &t,
            ));
        }
    }
    out
}

fn area2(poly: &[(Q, Q)]) -> Q {
    let n = poly.len();
    let mut s = Q::zero();
    for i in 0..n {
        let (p, q) = (&poly[i], &poly[(i + 1) % n]);
        s += &p.0 * &q.1 - &q.0 * &p.1;
    }
    s.abs()
}

pub(crate) struct Cell {
    poly: Vec<(Q, Q)>,
    lines: Vec<DLine>,
}

/// `cells` cut by `line`: a cell it crosses becomes its two sides (each
/// keeping the side as one of its lines); one it does not cross is kept.
fn split(cells: Vec<Cell>, line: &DLine) -> Vec<Cell> {
    let mut next = Vec::with_capacity(cells.len());
    for cell in cells {
        let vals: Vec<Q> = cell.poly.iter().map(|(x, y)| line.eval(x, y)).collect();
        if vals.iter().all(|v| !v.is_negative()) || vals.iter().all(|v| !v.is_positive()) {
            next.push(cell);
            continue;
        }
        for side in [line.clone(), line.negated()] {
            let poly = clip(&cell.poly, &side);
            if area2(&poly).is_positive() {
                let mut lines = cell.lines.clone();
                lines.push(side);
                next.push(Cell { poly, lines });
            }
        }
    }
    next
}

/// A point strictly inside a cell (the mean of its vertices; a cell has
/// positive area and is convex).
fn interior(poly: &[(Q, Q)]) -> (Q, Q) {
    let n = Q::from_integer(poly.len().into());
    (
        poly.iter().fold(Q::zero(), |a, p| a + &p.0) / &n,
        poly.iter().fold(Q::zero(), |a, p| a + &p.1) / &n,
    )
}

/// Pair boundaries that actually cut the open pixel. Callers checking for
/// constant order can stop at the first one, without constructing any cells.
pub(super) fn depth_cuts<'a>(
    elements: &'a [Visible<'_>],
    present: &'a [usize],
    px: i32,
    py: i32,
) -> impl Iterator<Item = DLine> + 'a {
    present.iter().enumerate().flat_map(move |(n, &i)| {
        present[n + 1..].iter().filter_map(move |&j| {
            let (a, b) = (elements[i], elements[j]);
            if a.block != b.block {
                return None;
            }
            let (sa, sb) = a.footprint.order_supports(b.footprint);
            let (sa, sb) = (sa?, sb?);
            if sa == sb {
                return None;
            }
            let line = sa.difference(sb, &super::q32(a.footprint.scale)?)?;
            line.crosses(px, py).then_some(line)
        })
    })
}

fn cells(elements: &[Visible<'_>], present: &[usize], px: i32, py: i32) -> Vec<Cell> {
    let mut cells = vec![Cell {
        poly: square(px, py),
        lines: square_lines(px, py),
    }];
    for line in depth_cuts(elements, present, px, py) {
        cells = split(cells, &line);
    }
    cells
}

/// Whether a block orders its elements by depth: only when every element
/// of it has a supporting plane. A block holding one without (a flat
/// element) keeps painting order throughout, so the order stays total.
pub(crate) fn by_depth(elements: &[Visible<'_>], block: u32) -> bool {
    elements
        .iter()
        .filter(|e| e.block == block)
        .all(|e| e.footprint.support.is_some())
}

/// Front-to-back comparison at a cell's interior point.
pub(crate) fn front_first(elements: &[Visible<'_>], x: &Q, y: &Q, i: usize, j: usize) -> Ordering {
    let (a, b) = (&elements[i], &elements[j]);
    if a.block != b.block {
        return b.block.cmp(&a.block);
    }
    let (sa, sb) = a.footprint.order_supports(b.footprint);
    let coplanar = match (sa, sb) {
        (Some(p), Some(q)) => !by_depth(elements, a.block) || same_plane(p, q),
        _ => true,
    };
    let by_depth = if coplanar {
        Ordering::Equal
    } else {
        let depth = |support: Option<&super::coplanar::SupportPlane>, scale: f32| {
            support?.depth(&super::q32(scale)?, x, y)
        };
        match (depth(sa, a.footprint.scale), depth(sb, b.footprint.scale)) {
            (Some(da), Some(db)) => db.cmp(&da),
            _ => Ordering::Equal,
        }
    };
    by_depth
        .then(b.painting.unwrap_or(j).cmp(&a.painting.unwrap_or(i)))
        .then(j.cmp(&i))
}

/// The partition of pixel `(px, py)` at precision `p`.
pub(crate) fn partition(
    elements: &[Visible<'_>],
    px: i32,
    py: i32,
    p: u128,
) -> Result<Partition, CoverageError> {
    let classes: Vec<Class> = elements
        .iter()
        .map(|e| e.footprint.classify(px, py))
        .collect();
    let present: Vec<usize> = (0..elements.len())
        .filter(|&i| {
            classes[i] != Class::Outside
                && elements[i]
                    .footprint
                    .support
                    .as_ref()
                    .is_none_or(|s| !s.n[2].is_zero())
        })
        .collect();
    let mut regions = Vec::new();
    let mut arcs = crate::coverage::backend::BigUint::zero();
    let mut exact = true;
    let two = Q::from_integer(2.into());
    // Whether any of an element's corner arcs reaches the pixel's interior.
    let arc_reaches = |i: usize| elements[i].footprint.arcs.iter().any(|a| !a.misses(px, py));
    for cell in cells(elements, &present, px, py) {
        let (cx, cy) = interior(&cell.poly);
        let mut order = present.clone();
        order.sort_by(|&i, &j| front_first(elements, &cx, &cy, i, j));
        // D80, no ceiling (finish pass RUNSON): the elements whose edges in
        // this pixel are all straight are resolved by the ARRANGEMENT of
        // their lines (each face is in or out of each of them, exactly);
        // only elements with an arc in the pixel stay partial in a face and
        // go through the inclusion–exclusion of their joint areas.
        let straight: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&i| classes[i] == Class::Edge && !arc_reaches(i))
            .collect();
        let mut faces = vec![cell];
        for &i in &straight {
            for l in &elements[i].footprint.lines {
                if l.crosses(px, py) {
                    faces = split(faces, l);
                }
            }
        }
        for face in faces {
            let (fx, fy) = interior(&face.poly);
            // Strictly on one side of every line that does not cut the face.
            let inside = |i: usize| {
                elements[i]
                    .footprint
                    .lines
                    .iter()
                    .all(|l| l.eval(&fx, &fy).is_positive())
            };
            let mut full: Vec<usize> = order
                .iter()
                .copied()
                .filter(|&i| classes[i] == Class::Inside || (straight.contains(&i) && inside(i)))
                .collect();
            // An arc element one of whose lines leaves the face wholly
            // outside it is absent from the face.
            let out_of_face = |i: usize| {
                elements[i]
                    .footprint
                    .lines
                    .iter()
                    .any(|l| face.poly.iter().all(|(x, y)| !l.eval(x, y).is_positive()))
            };
            // Identical footprints cover identically: keep one representative.
            let mut partial: Vec<usize> = Vec::new();
            let mut twin: Vec<(usize, usize)> = Vec::new();
            for &i in order
                .iter()
                .filter(|&&i| classes[i] == Class::Edge && !straight.contains(&i))
            {
                if out_of_face(i) {
                    continue;
                }
                let fi = elements[i].footprint;
                // A projected rounded box clipped to the visible half-space
                // is convex. Its closed boundary can contain face vertices
                // exactly, even when an arc's square reaches this pixel.
                if face.poly.iter().all(|(x, y)| fi.contains(x, y)) {
                    full.push(i);
                    continue;
                }
                match partial
                    .iter()
                    .find(|&&k| elements[k].footprint.key == fi.key)
                {
                    Some(&k) => twin.push((i, k)),
                    None => partial.push(i),
                }
            }
            let k = partial.len();
            // 2^k joint areas: a genuine allocation failure is reported (D80).
            let size = u32::try_from(k)
                .ok()
                .and_then(|k| 1_usize.checked_shl(k))
                .ok_or(CoverageError::Allocation)?;
            let face_area = Iv::point(area2(&face.poly) / &two);
            let mut inter: Vec<Iv> = Vec::new();
            let mut forms = Vec::new();
            forms
                .try_reserve_exact(size)
                .map_err(|_| CoverageError::Allocation)?;
            inter
                .try_reserve_exact(size)
                .map_err(|_| CoverageError::Allocation)?;
            forms.push(super::separation::Form::rational(&face_area.lo));
            inter.push(face_area);
            for mask in 1..size {
                let fps: Vec<&Footprint> = (0..k)
                    .filter(|b| mask & (1 << b) != 0)
                    .map(|b| elements[partial[b]].footprint)
                    .collect();
                let straight_mask = fps.iter().all(|f| f.arcs.iter().all(|a| a.misses(px, py)));
                let (a, form) = match Region::new(&face.lines, &fps, px, py) {
                    None => (Iv::zero(), super::separation::Form::zero()),
                    // No arc reaches the pixel: the region is the face
                    // polygon cut by straight lines, its area exact by the
                    // shoelace.
                    Some(_) if straight_mask => {
                        let mut poly = face.poly.clone();
                        for l in fps.iter().flat_map(|f| f.lines.iter()) {
                            poly = clip(&poly, l);
                            if poly.is_empty() {
                                break;
                            }
                        }
                        let area = area2(&poly) / &two;
                        (
                            Iv::point(area.clone()),
                            super::separation::Form::rational(&area),
                        )
                    }
                    Some(r) => {
                        let res = r.area(p).ok_or(CoverageError::Precision)?;
                        // R1 metadata accompanies the complete expression;
                        // this separate piece count is diagnostic only.
                        arcs += res.arcs;
                        (res.area, res.form)
                    }
                };
                exact &= a.lo == a.hi;
                inter.push(a);
                forms.push(form);
            }
            // Möbius: exactly T = Σ_{U ⊇ T} (−1)^{|U \ T|} A(U).
            for t in 0..size {
                let mut acc = Iv::zero();
                let mut form = super::separation::Form::zero();
                let rest = !t & (size - 1);
                let mut sub = rest;
                loop {
                    let u = t | sub;
                    let a = &inter[u];
                    form = form.add(&forms[u].scale(&Q::from_integer(
                        if sub.count_ones() % 2 == 0 {
                            1.into()
                        } else {
                            (-1).into()
                        },
                    )));
                    acc = if sub.count_ones() % 2 == 0 {
                        acc.add(a, super::precision::add(p, 64))
                    } else {
                        acc.sub(a, super::precision::add(p, 64))
                    };
                    if sub == 0 {
                        break;
                    }
                    sub = (sub - 1) & rest;
                }
                if acc.hi <= Q::zero() && acc.lo == acc.hi {
                    continue;
                }
                let covered = |i: usize| {
                    full.contains(&i)
                        || partial
                            .iter()
                            .position(|&q| q == i)
                            .is_some_and(|b| t & (1 << b) != 0)
                        || twin.iter().any(|&(w, q)| {
                            w == i
                                && partial
                                    .iter()
                                    .position(|&r| r == q)
                                    .is_some_and(|b| t & (1 << b) != 0)
                        })
                };
                regions.push(PixelRegion {
                    order: order.iter().copied().filter(|&i| covered(i)).collect(),
                    area: acc,
                    form,
                });
            }
        }
    }
    Ok(Partition {
        regions,
        arcs,
        exact,
    })
}

/// D78 hit test: of the elements whose exact footprint contains device
/// point `(x, y)`, the front-most (blocks by painting order, depth inside a
/// block, ties by painting order).
pub(crate) fn front_most(elements: &[Visible<'_>], x: f64, y: f64) -> Option<usize> {
    let (x, y) = (super::q64(x)?, super::q64(y)?);
    // An edge-on plane (γ = 0) has no area: never drawn, never hit.
    let hits: Vec<usize> = (0..elements.len())
        .filter(|&i| {
            let f = elements[i].footprint;
            f.support.as_ref().is_none_or(|s| !s.n[2].is_zero()) && f.contains(&x, &y)
        })
        .collect();
    hits.into_iter()
        .min_by(|&i, &j| front_first(elements, &x, &y, i, j))
}
