//! The certified area of a convex device region bounded by straight lines
//! and the conic images of corner arcs (design v4 §5.1–§5.3), by Green's
//! theorem along its boundary:
//! - every boundary curve (a device line inside the pixel, or one corner
//!   arc `t ∈ [0, 1]`) is cut at the EXACT real roots of every other
//!   constraint restricted to it (Sturm isolation over rationals); between
//!   consecutive roots, membership is decided at a rational point exactly;
//! - a straight piece contributes `½(s_b − s_a)(A_x·d_y − A_y·d_x)`, exact
//!   when its end points are rational;
//! - an arc piece contributes `½∫(XY' − YX')/W² dt` in closed form, made
//!   uniform as `Δ → 0` through `G(w)` (interval.rs), enclosed at `p` bits.
//!
//! Without arcs every root is rational and the area is an exact point.

use num_traits::{One, Zero};

use super::Q;
use super::geometry::{Arc, DLine, Footprint, Homography};
use super::interval::{self, Iv};
use super::poly::{Isolator, Poly, Root};
use super::separation::{Algebraic, Form};

fn half() -> Q {
    Q::new(1.into(), 2.into())
}

/// A polynomial in the curve parameter for `a·x + b·y + c·w` along
/// homogeneous `(X, Y, W)` polynomials.
fn combine(l: &[Q; 3], xyw: &[Poly; 3]) -> Poly {
    xyw[0]
        .scale(&l[0])
        .add(&xyw[1].scale(&l[1]))
        .add(&xyw[2].scale(&l[2]))
}

/// The plane-k homogeneous point `(U, V, S)` of device `(X, Y, W)`.
fn to_plane(h: &Homography, xyw: &[Poly; 3]) -> [Poly; 3] {
    std::array::from_fn(|j| combine(&h.adj[j], xyw))
}

/// `ry²(U − cx·S)² + rx²(V − cy·S)² − rx²·ry²·S²`: negative inside.
fn ellipse(arc: &Arc, uvs: &[Poly; 3]) -> Poly {
    let (rx2, ry2) = (&arc.radii.0 * &arc.radii.0, &arc.radii.1 * &arc.radii.1);
    let du = uvs[0].add(&uvs[2].scale(&-arc.centre.0.clone()));
    let dv = uvs[1].add(&uvs[2].scale(&-arc.centre.1.clone()));
    du.mul(&du)
        .scale(&ry2)
        .add(&dv.mul(&dv).scale(&rx2))
        .add(&uvs[2].mul(&uvs[2]).scale(&-(&rx2 * &ry2)))
}

/// The region: inward device lines plus planes' rounded corners.
pub(crate) struct Region<'a> {
    lines: Vec<DLine>,
    planes: Vec<&'a Footprint>,
    px: i32,
    py: i32,
}

/// The enclosure of a region's area and how many arcs bound it.
#[derive(Debug, Clone)]
pub(crate) struct AreaResult {
    pub(crate) area: Iv,
    pub(crate) arcs: crate::coverage::backend::BigUint,
    pub(crate) form: Form,
}

impl<'a> Region<'a> {
    /// `cell` (inward lines within the pixel, including the pixel's sides)
    /// intersected with every footprint in `planes`. `None` when two lines
    /// are opposite (the region has no area).
    pub(crate) fn new(cell: &[DLine], planes: &[&'a Footprint], px: i32, py: i32) -> Option<Self> {
        let mut lines: Vec<DLine> = Vec::new();
        for l in cell
            .iter()
            .chain(planes.iter().flat_map(|p| p.lines.iter()))
        {
            if l.a.is_zero() && l.b.is_zero() {
                if l.c.is_negative() {
                    return None;
                }
                continue;
            }
            let mut skip = false;
            for m in &lines {
                match m.same(l) {
                    Some(true) => skip = true,
                    Some(false) => return None,
                    None => {}
                }
            }
            if !skip {
                lines.push(l.clone());
            }
        }
        Some(Self {
            lines,
            planes: planes.to_vec(),
            px,
            py,
        })
    }

    fn contains(&self, x: &Q, y: &Q) -> bool {
        if !self.lines.iter().all(|l| !l.eval(x, y).is_negative()) {
            return false;
        }
        self.planes.iter().all(|p| {
            p.arcs.is_empty()
                || p.h.unmap(x, y).is_some_and(|(u, v)| {
                    !p.arcs
                        .iter()
                        .any(|a| a.in_square(&u, &v) && !a.in_ellipse(&u, &v))
                })
        })
    }

    /// The segment of line `l` inside the closed pixel square, oriented along
    /// `(b, −a)` (the region on its left); `None` when it misses or touches.
    fn segment(&self, l: &DLine) -> Option<((Q, Q), (Q, Q))> {
        let i = |v: i32| Q::from_integer(v.into());
        let sq = [
            (i(self.px), i(self.py)),
            (i(self.px + 1), i(self.py)),
            (i(self.px + 1), i(self.py + 1)),
            (i(self.px), i(self.py + 1)),
        ];
        let val: Vec<Q> = sq.iter().map(|(x, y)| l.eval(x, y)).collect();
        let mut pts: Vec<(Q, Q)> = Vec::new();
        for k in 0..4 {
            let j = (k + 1) % 4;
            if val[k].is_zero() {
                pts.push(sq[k].clone());
            }
            if (val[k].is_negative() && val[j].is_positive())
                || (val[k].is_positive() && val[j].is_negative())
            {
                let t = &val[k] / (&val[k] - &val[j]);
                pts.push((
                    &sq[k].0 + (&sq[j].0 - &sq[k].0) * &t,
                    &sq[k].1 + (&sq[j].1 - &sq[k].1) * &t,
                ));
            }
        }
        let key = |p: &(Q, Q)| &l.b * &p.0 - &l.a * &p.1;
        let first = pts.iter().min_by(|p, q| key(p).cmp(&key(q)))?.clone();
        let last = pts.iter().max_by(|p, q| key(p).cmp(&key(q)))?.clone();
        (key(&first) < key(&last)).then_some((first, last))
    }

    /// Every critical polynomial along a curve given by homogeneous device
    /// polynomials, skipping line `skip_line` and arc `skip_arc` (its own),
    /// plus the arcs `(plane, corner)` of LOWER-index planes this curve lies
    /// on (the same ellipse): inside such an arc's corner square that arc
    /// carries the shared boundary and this curve's piece is dropped; outside
    /// it (another quarter of the same ellipse, or past its range) this curve
    /// carries its own boundary (review GATE F-R3: the whole curve was
    /// dropped).
    fn critical(
        &self,
        xyw: &[Poly; 3],
        skip_line: Option<usize>,
        skip_arc: Option<(usize, usize)>,
    ) -> (Vec<Poly>, Vec<(usize, usize)>) {
        let mut dominated = Vec::new();
        let mut polys = Vec::new();
        for (i, l) in self.lines.iter().enumerate() {
            if Some(i) == skip_line {
                continue;
            }
            polys.push(combine(&[l.a.clone(), l.b.clone(), l.c.clone()], xyw));
        }
        for (k, p) in self.planes.iter().enumerate() {
            if p.arcs.is_empty() {
                continue;
            }
            let uvs = to_plane(&p.h, xyw);
            polys.push(uvs[2].clone());
            for (c, arc) in p.arcs.iter().enumerate() {
                // Own plane: its other corners' squares are disjoint.
                if skip_arc.is_some_and(|(sk, _)| sk == k) || arc.misses(self.px, self.py) {
                    continue;
                }
                for side in &arc.square {
                    polys.push(combine(
                        &[side.a.clone(), side.b.clone(), side.c.clone()],
                        xyw,
                    ));
                }
                let e = ellipse(arc, &uvs);
                if e.is_zero() {
                    // This curve lies on that ellipse.
                    if skip_arc.is_some_and(|(sk, _)| k < sk) {
                        dominated.push((k, c));
                    }
                    continue;
                }
                polys.push(e);
            }
        }
        (
            polys
                .into_iter()
                .filter(|p| !p.is_zero() && p.degree() > 0)
                .collect(),
            dominated,
        )
    }

    /// Whether device point `(x, y)` lies in the open corner square of one
    /// of the `dominated` arcs.
    fn dominated_at(&self, dominated: &[(usize, usize)], x: &Q, y: &Q) -> bool {
        dominated.iter().any(|&(k, c)| {
            let plane = self.planes[k];
            plane
                .h
                .unmap(x, y)
                .is_some_and(|(u, v)| plane.arcs[c].in_square(&u, &v))
        })
    }

    /// The parameter pieces in `[0, 1]` where `point(s)` is inside, with
    /// end points refined to `2^-p`.
    fn pieces(
        &self,
        (polys, dominated): (Vec<Poly>, Vec<(usize, usize)>),
        point: impl Fn(&Q) -> Option<(Q, Q)>,
        p: u128,
    ) -> Vec<(Root, Root, Algebraic, Algebraic)> {
        let (zero, one) = (Q::zero(), Q::one());
        let isolators: Vec<Isolator> = polys.into_iter().map(Isolator::new).collect();
        let mut roots: Vec<Root> = vec![
            Root {
                lo: zero.clone(),
                hi: zero.clone(),
                of: usize::MAX,
            },
            Root {
                lo: one.clone(),
                hi: one.clone(),
                of: usize::MAX,
            },
        ];
        for (i, iso) in isolators.iter().enumerate() {
            roots.extend(iso.roots(&zero, &one, i));
        }
        let same = |a: &Root, b: &Root| -> bool {
            match (a.is_exact(), b.is_exact()) {
                (true, true) => a.lo == b.lo,
                (true, false) => {
                    b.lo < a.lo
                        && a.lo <= b.hi
                        && b.of != usize::MAX
                        && isolators[b.of].is_root(&a.lo)
                }
                (false, true) => {
                    a.lo < b.lo
                        && b.lo <= a.hi
                        && a.of != usize::MAX
                        && isolators[a.of].is_root(&b.lo)
                }
                (false, false) => {
                    if a.of == b.of {
                        return false;
                    }
                    let lo = a.lo.clone().max(b.lo.clone());
                    let hi = a.hi.clone().min(b.hi.clone());
                    lo <= hi && isolators[a.of].shares_root(&isolators[b.of], &lo, &hi)
                }
            }
        };
        // Isolating intervals are half-open `(lo, hi]` (the root strictly
        // inside: a root at `hi` is made exact), exact roots are points.
        let overlaps = |a: &Root, b: &Root| match (a.is_exact(), b.is_exact()) {
            (true, true) => a.lo == b.lo,
            (true, false) => b.lo < a.lo && a.lo <= b.hi,
            (false, true) => a.lo < b.lo && b.lo <= a.hi,
            (false, false) => a.lo < b.hi && b.lo < a.hi,
        };
        // Cluster until every cluster is one real number.
        let clusters: Vec<Vec<Root>> = loop {
            roots.sort_by(|a, b| a.lo.cmp(&b.lo).then(b.is_exact().cmp(&a.is_exact())));
            let mut clusters: Vec<Vec<Root>> = Vec::new();
            for r in roots.drain(..) {
                match clusters.last_mut() {
                    Some(c) if c.iter().any(|m| overlaps(m, &r)) => c.push(r),
                    _ => clusters.push(vec![r]),
                }
            }
            let mut settled = true;
            for c in &mut clusters {
                if c.len() > 1 && !c[1..].iter().all(|r| same(&c[0], r)) {
                    settled = false;
                    for r in c.iter_mut() {
                        if r.of != usize::MAX {
                            isolators[r.of].halve(r);
                        }
                    }
                }
            }
            if settled {
                break clusters;
            }
            roots = clusters.into_iter().flatten().collect();
        };
        // One representative per cluster (prefer an exact one), refined.
        let width = Q::new(1.into(), crate::coverage::backend::BigInt::one() << p);
        let reps: Vec<Root> = clusters
            .into_iter()
            .map(|c| {
                let mut r = c
                    .iter()
                    .find(|r| r.is_exact())
                    .cloned()
                    .unwrap_or_else(|| c[0].clone());
                while r.hi.clone() - r.lo.clone() > width && r.of != usize::MAX {
                    isolators[r.of].halve(&mut r);
                }
                r
            })
            .filter(|r| r.hi >= zero && r.lo <= one)
            .collect();
        let mut out = Vec::new();
        for w in reps.windows(2) {
            // A point strictly between the two roots.
            let m = if w[0].hi < w[1].lo {
                (&w[0].hi + &w[1].lo) * half()
            } else if !w[0].is_exact() {
                w[0].hi.clone()
            } else {
                // w[0] is exactly x = w[1].lo; w[1]'s root lies in (x, hi]:
                // find m in (x, root) by Sturm counts on w[1]'s polynomial.
                let iso = &isolators[w[1].of];
                let x = w[0].lo.clone();
                let mut hi = w[1].hi.clone();
                loop {
                    let m = (&x + &hi) * half();
                    if iso.is_root(&m) {
                        break (&x + &m) * half();
                    }
                    let mut probe = Root {
                        lo: x.clone(),
                        hi: hi.clone(),
                        of: w[1].of,
                    };
                    iso.halve(&mut probe); // (x, m] or (m, hi]
                    if probe.lo == m {
                        break m;
                    }
                    hi = m;
                }
            };
            // A probe where the curve's W vanishes is behind the eye: not
            // in any footprint (review GATE F-R14: it divided by zero).
            if let Some((x, y)) = point(&m)
                && self.contains(&x, &y)
                && !self.dominated_at(&dominated, &x, &y)
            {
                let bound = |root: &Root| {
                    if root.is_exact() {
                        Algebraic::rational(&root.lo)
                    } else {
                        Algebraic::root(&isolators[root.of].poly)
                    }
                };
                out.push((w[0].clone(), w[1].clone(), bound(&w[0]), bound(&w[1])));
            }
        }
        out
    }

    /// Whether this bounded convex region has positive area. Root ordering
    /// and membership of each open boundary piece are exact; endpoint
    /// enclosure widths are irrelevant. A lower-dimensional convex region
    /// is a point or a segment. A point has no open boundary piece. A segment
    /// would require opposite coincident straight constraints (rejected by
    /// `new`): a nonsingular ellipse cannot contain a straight interval.
    /// Thus any surviving open boundary piece certifies positive area.
    pub(crate) fn has_positive_area(&self) -> bool {
        for (i, l) in self.lines.iter().enumerate() {
            let Some((a, b)) = self.segment(l) else {
                continue;
            };
            let (dx, dy) = (&b.0 - &a.0, &b.1 - &a.1);
            let xyw = [
                Poly::new(vec![a.0.clone(), dx.clone()]),
                Poly::new(vec![a.1.clone(), dy.clone()]),
                Poly::new(vec![Q::one()]),
            ];
            let pieces = self.pieces(
                self.critical(&xyw, Some(i), None),
                |s| Some((&a.0 + s * &dx, &a.1 + s * &dy)),
                0,
            );
            if !pieces.is_empty() {
                return true;
            }
        }
        for (k, plane) in self.planes.iter().enumerate() {
            for (c, arc) in plane.arcs.iter().enumerate() {
                if arc.misses(self.px, self.py) {
                    continue;
                }
                let xyw = arc_polys(&plane.h, arc);
                let pieces = self.pieces(
                    self.critical(&xyw, None, Some((k, c))),
                    |t| {
                        let w = xyw[2].eval(t);
                        (!w.is_zero()).then(|| (xyw[0].eval(t) / &w, xyw[1].eval(t) / w))
                    },
                    0,
                );
                if !pieces.is_empty() {
                    return true;
                }
            }
        }
        false
    }

    /// The area enclosure at precision `p`; `None` when `p` is too low for a
    /// closed-form step (the caller raises it).
    pub(crate) fn area(&self, p: u128) -> Option<AreaResult> {
        let mut total = Iv::zero();
        let mut form = Form::zero();
        // Straight pieces.
        for (i, l) in self.lines.iter().enumerate() {
            let Some((a, b)) = self.segment(l) else {
                continue;
            };
            let (dx, dy) = (&b.0 - &a.0, &b.1 - &a.1);
            let xyw = [
                Poly::new(vec![a.0.clone(), dx.clone()]),
                Poly::new(vec![a.1.clone(), dy.clone()]),
                Poly::new(vec![Q::one()]),
            ];
            let polys = self.critical(&xyw, Some(i), None);
            let k = &a.0 * &dy - &a.1 * &dx;
            let point = |s: &Q| Some((&a.0 + s * &dx, &a.1 + s * &dy));
            for (ra, rb, a_bound, b_bound) in self.pieces(polys, point, p) {
                form = form.add(&Form::algebraic(&b_bound.sub(&a_bound)).scale(&(&k * half())));
                let len = Iv::new(&rb.lo - &ra.hi, &rb.hi - &ra.lo);
                let len = if ra.is_exact() && rb.is_exact() {
                    Iv::point(&rb.lo - &ra.lo)
                } else {
                    len
                };
                total = total.add(
                    &len.scale(&(&k * half()), super::precision::add(p, 32)),
                    super::precision::add(p, 32),
                );
            }
        }
        // Arc pieces.
        let mut arcs = crate::coverage::backend::BigUint::zero();
        for (k, plane) in self.planes.iter().enumerate() {
            for (c, arc) in plane.arcs.iter().enumerate() {
                if arc.misses(self.px, self.py) {
                    continue;
                }
                let xyw = arc_polys(&plane.h, arc);
                let polys = self.critical(&xyw, None, Some((k, c)));
                let point = |t: &Q| {
                    let w = xyw[2].eval(t);
                    if w.is_zero() {
                        return None;
                    }
                    Some((xyw[0].eval(t) / &w, xyw[1].eval(t) / w))
                };
                let pieces = self.pieces(polys, point, p);
                // Diagnostic arc-piece count. R1's full expression metadata
                // independently counts every endpoint logarithm and coefficient.
                arcs += pieces.len();
                let sigma =
                    i64::from(arc.signs.0) * i64::from(arc.signs.1) * i64::from(plane.h.det_sign);
                for (ra, rb, a_bound, b_bound) in pieces {
                    let ta = Iv::new(ra.lo, ra.hi);
                    let tb = Iv::new(rb.lo, rb.hi);
                    let i = integral(&xyw, &ta, &tb, p)?;
                    let factor = half() * Q::from_integer(sigma.into());
                    let piece = super::separation::primitive(&xyw, &b_bound)
                        .add(&super::separation::primitive(&xyw, &a_bound).scale(&-Q::one()));
                    form = form.add(&piece.scale(&factor));
                    total = total.add(
                        &i.scale(&factor, super::precision::add(p, 32)),
                        super::precision::add(p, 32),
                    );
                }
            }
        }
        Some(AreaResult {
            area: total,
            arcs,
            form,
        })
    }
}

/// The device homogeneous polynomials `(X, Y, W)(t)` of an arc.
fn arc_polys(h: &Homography, arc: &Arc) -> [Poly; 3] {
    let sx = Q::from_integer(arc.signs.0.into());
    let sy = Q::from_integer(arc.signs.1.into());
    let (cx, cy) = (&arc.centre.0, &arc.centre.1);
    let (rx, ry) = (&arc.radii.0, &arc.radii.1);
    let up = Poly::new(vec![cx + &sx * rx, Q::zero(), cx - &sx * rx]);
    let vp = Poly::new(vec![
        cy.clone(),
        Q::from_integer(2.into()) * &sy * ry,
        cy.clone(),
    ]);
    let d = Poly::new(vec![Q::one(), Q::zero(), Q::one()]);
    let plane = [up, vp, d];
    std::array::from_fn(|r| combine(&h.rows[r], &plane))
}

fn coef(p: &Poly, i: usize) -> Q {
    p.0.get(i).cloned().unwrap_or_else(Q::zero)
}

/// `∫_{ta}^{tb} (XY' − YX')/W² dt` (W of constant sign on the piece).
fn integral(xyw: &[Poly; 3], ta: &Iv, tb: &Iv, p: u128) -> Option<Iv> {
    let n = derivative_cross(&xyw[0], &xyw[1]);
    let (n0, n1, n2) = (coef(&n, 0), coef(&n, 1), coef(&n, 2));
    let (c, b, a) = (coef(&xyw[2], 0), coef(&xyw[2], 1), coef(&xyw[2], 2));
    let q = super::precision::add(p, 32);
    if !a.is_zero() {
        // Split at t* = −b/2a also when an endpoint's isolating
        // interval contains it. The identity ∫a..b = ∫a..t* + ∫t*..b
        // holds on either side of t*. An uncertain short piece is
        // enclosed by the same formula: its other endpoint has z=0,
        // hence qq=delta, so no atan branch crossing is introduced.
        // Refusing such an interval never terminates when its algebraic
        // endpoint equals a nondyadic rational t* (F-R7).
        let star = -(&b / (Q::from_integer(2.into()) * &a));
        if ta.lo < star && star < tb.hi {
            let s = Iv::point(star);
            let left =
                quadratic_piece(&[n0.clone(), n1.clone(), n2.clone()], &a, &b, &c, ta, &s, q)?;
            let right = quadratic_piece(&[n0, n1, n2], &a, &b, &c, &s, tb, q)?;
            return Some(left.add(&right, q));
        }
        return quadratic_piece(&[n0, n1, n2], &a, &b, &c, ta, tb, q);
    }
    if !b.is_zero() {
        // W = b·t + c, s = W
        let s0 = ta.scale(&b, q).add(&Iv::point(c.clone()), q);
        let s1 = tb.scale(&b, q).add(&Iv::point(c.clone()), q);
        let b2 = &b * &b;
        let m2 = &n2 / &b2;
        let m1 = &n1 / &b - Q::from_integer(2.into()) * &c * &n2 / &b2;
        let m0 = &n0 - &n1 * &c / &b + &n2 * &c * &c / &b2;
        let diff = s1.sub(&s0, q);
        let sum = s1.add(&s0, q);
        let tau = diff.div(&sum, q)?;
        let w = tau.mul(&tau, q).neg();
        let ln = tau
            .mul(&interval::g(&w, q)?, q)
            .scale(&Q::from_integer(2.into()), q);
        let inv0 = Iv::point(Q::one()).div(&s0, q)?;
        let inv1 = Iv::point(Q::one()).div(&s1, q)?;
        let total = diff
            .scale(&m2, q)
            .add(&ln.scale(&m1, q), q)
            .add(&inv0.sub(&inv1, q).scale(&m0, q), q);
        return Some(total.scale(&(Q::one() / b), q));
    }
    if c.is_zero() {
        return None;
    }
    // W constant: ∫N dt / c²
    let anti = |t: &Iv| {
        let t2 = t.mul(t, q);
        let t3 = t2.mul(t, q);
        t.scale(&n0, q)
            .add(&t2.scale(&(&n1 * half()), q), q)
            .add(&t3.scale(&(&n2 / Q::from_integer(3.into())), q), q)
    };
    Some(anti(tb).sub(&anti(ta), q).scale(&(Q::one() / (&c * &c)), q))
}

/// `X·Y' − Y·X'` (degree ≤ 2 for quadratics).
fn derivative_cross(x: &Poly, y: &Poly) -> Poly {
    let d = |p: &Poly| {
        Poly::new(
            p.0.iter()
                .enumerate()
                .skip(1)
                .map(|(i, c)| c * Q::from_integer(i.into()))
                .collect(),
        )
    };
    x.mul(&d(y)).add(&y.mul(&d(x)).scale(&-Q::one()))
}

/// The `a ≠ 0` closed form on a piece where `z = 2at + b` keeps its sign.
fn quadratic_piece(n: &[Q; 3], a: &Q, b: &Q, c: &Q, ta: &Iv, tb: &Iv, q: u128) -> Option<Iv> {
    let two = Q::from_integer(2.into());
    let four = Q::from_integer(4.into());
    let delta = &four * a * c - b * b;
    let z = |t: &Iv| t.scale(&(&two * a), q).add(&Iv::point(b.clone()), q);
    let (z0, z1) = (z(ta), z(tb));
    let d = tb.sub(ta, q).scale(&(&two * a), q);
    let dq = Iv::point(delta.clone());
    let qq = dq.add(&z0.mul(&z1, q), q);
    if qq.contains_zero() {
        return None;
    }
    let w = dq.mul(&d.mul(&d, q), q).div(&qq.mul(&qq, q), q)?;
    let g = interval::g(&w, q)?;
    let gp = interval::g_prime(&w, q)?;
    let j1 = d.mul(&g, q).div(&qq, q)?;
    // J2 = (d/q²)G − (d/q)·G'·d²(q − 2Δ)/q³
    let q2 = qq.mul(&qq, q);
    let q3 = q2.mul(&qq, q);
    let t1 = d.mul(&g, q).div(&q2, q)?;
    let t2 = d
        .mul(&gp, q)
        .mul(&d.mul(&d, q), q)
        .mul(&qq.sub(&dq.scale(&two, q), q), q)
        .div(&qq.mul(&q3, q), q)?;
    let j2 = t1.sub(&t2, q);
    // N in z
    let a2 = a * a;
    let n2z = &n[2] / (&four * &a2);
    let n1z = &n[1] / (&two * a) - b * &n[2] / (&two * &a2);
    let n0z = &n[0] - &n[1] * b / (&two * a) + &n[2] * b * b / (&four * &a2);
    let e0 = Iv::point(Q::one()).div(&z0.mul(&z0, q).add(&dq, q), q)?;
    let e1 = Iv::point(Q::one()).div(&z1.mul(&z1, q).add(&dq, q), q)?;
    let inner = j1
        .sub(&j2.scale(&delta, q), q)
        .scale(&n2z, q)
        .add(&e1.sub(&e0, q).scale(&(-(&n1z) * half()), q), q)
        .add(&j2.scale(&n0z, q), q);
    Some(inner.scale(&(Q::from_integer(8.into()) * a), q))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_discriminant_integral_stays_exactly_algebraic() {
        // Integral_0^1 t²/(1+t)^4 dt = 1/24. G(0)=1 and G'(0)=-1/3
        // must stay exact points, not require a transcendental separation.
        let q = |n: i64| Q::from_integer(n.into());
        let curve = [
            Poly::new(vec![q(0), q(1)]),
            Poly::new(vec![q(0), q(0), q(1)]),
            Poly::new(vec![q(1), q(2), q(1)]),
        ];
        assert_eq!(
            integral(&curve, &Iv::point(q(0)), &Iv::point(q(1)), 64),
            Some(Iv::point(Q::new(1.into(), 24.into())))
        );
    }

    #[test]
    fn positive_area_is_topological_including_tangencies_and_thin_regions() {
        use super::super::geometry::{PlaneInput, footprint};
        let identity = [
            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
        ];
        let mut input = PlaneInput::plain(identity, [0., 0., 2., 2.]);
        input.radii = [[1., 1.]; 4];
        let disk = footprint(&input, 1.).unwrap().unwrap();
        let q = |v: i64| Q::from_integer(v.into());
        let line = |a, b, c| DLine {
            a: q(a),
            b: q(b),
            c: q(c),
        };
        // The disk touches y=0 at exactly (1,0). There is no open
        // surviving piece, even though membership is closed.
        let tangent = [
            line(1, 0, -1),
            line(-1, 0, 2),
            line(0, 1, 0),
            line(0, -1, 0),
        ];
        assert!(Region::new(&tangent, &[&disk], 1, 0).is_none());
        // Oblique rational tangent at (2/5,1/5), without an opposing
        // straight side: 3x+4y reaches its minimum 2 on this circle.
        let tangent_halfplane = [line(1, 0, 0), line(0, 1, 0), line(-3, -4, 2)];
        assert!(
            !Region::new(&tangent_halfplane, &[&disk], 0, 0)
                .unwrap()
                .has_positive_area()
        );
        let square = [line(1, 0, 0), line(-1, 0, 1), line(0, 1, 0), line(0, -1, 1)];
        assert!(
            Region::new(&square, &[&disk, &disk], 0, 0)
                .unwrap()
                .has_positive_area()
        );
        // Three halfplanes meet only at a point; no opposite pair exists.
        assert!(
            !Region::new(&[line(1, 0, 0), line(0, 1, 0), line(-1, -1, 0)], &[], 0, 0)
                .unwrap()
                .has_positive_area()
        );
        // A line-only overlap is rejected exactly, without an epsilon.
        assert!(Region::new(&[line(1, 0, 0), line(-1, 0, 0)], &[], 0, 0).is_none());
        for bits in [80, 300] {
            let mut thin = square.to_vec();
            thin.push(DLine {
                a: q(-1),
                b: q(0),
                c: Q::new(1.into(), crate::coverage::backend::BigInt::one() << bits),
            });
            assert!(Region::new(&thin, &[], 0, 0).unwrap().has_positive_area());
        }
    }

    #[test]
    fn a_nondyadic_vertex_inside_an_endpoint_interval_is_integrable() {
        // X = W = 9t² − 6t + 2, Y = t. The integrand is exactly
        // (t/W)', so from 1/3 to 2/3 its integral is exactly zero.
        // A bisected interval around 1/3 never becomes a point.
        let q = |n: i64, d: i64| Q::new(n.into(), d.into());
        let xyw = [
            Poly::new(vec![q(2, 1), q(-6, 1), q(9, 1)]),
            Poly::new(vec![q(0, 1), q(1, 1)]),
            Poly::new(vec![q(2, 1), q(-6, 1), q(9, 1)]),
        ];
        for bits in [32, 64, 128] {
            let epsilon = Q::new(1.into(), crate::coverage::backend::BigInt::from(1) << bits);
            let ta = Iv::new(q(1, 3) - &epsilon, q(1, 3) + &epsilon);
            let tb = Iv::point(q(2, 3));
            let value = integral(&xyw, &ta, &tb, bits).expect("a regular rational integrand");
            assert!(value.contains_zero());
            assert!(value.hi - value.lo < epsilon * q(16, 1));
        }
    }
}
