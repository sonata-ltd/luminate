//! Finish pass GPUK (A1, A2 on wgpu): what the GPU needs to decide every
//! byte of a 3D context (and so of a composition run, D93), built on the
//! CPU from the exact geometry (`certified.rs`: exact conic corners, D79;
//! exact supporting planes, D110) and cached at rest.
//!
//! **Two kinds of pixel.**
//! - A *cut* pixel is one a boundary may touch: an element's straight
//!   edge, a corner's cap (the sliver between a coarse chord and the exact
//!   conic), the neighbourhood of a sharp vertex, or the line where two
//!   planes of one block are at equal depth. The CPU cuts it into regions of
//!   one covering set and one order and encloses each region's area: exactly
//!   (dyadic fixed point) where every edge in it is an axis-aligned dyadic
//!   line, else by the certified tier (`certified::Context::regions`), else
//!   by the exact partition (`coverage::partition`). For dense curved
//!   overlaps, the CPU supplies the fraction of fixed subpixel samples
//!   belonging to each region (`coverage::sampled`). The GPU folds the
//!   regions with the samples and the destination.
//! - Every other pixel is covered wholly or not at all by each element, in
//!   one order. The GPU tests coverage at the pixel centre against each
//!   element's lines and chords. The planner resolves the pairs' depth
//!   lines in the same tile-local fixed point. Both tests are exact here:
//!   - inside an element's chord polygon, every one of its lines is at
//!     least half a pixel from the centre (the polygon is convex and no
//!     boundary touches the pixel), so its value is at least ½;
//!   - outside it, the nearest feature is an edge (value ≤ −½) or a vertex
//!     of interior angle `α` (some edge's value ≤ −½·sin(α/2)); a vertex
//!     sharper than [`ACUTE`] allows has its neighbourhood cut;
//!   - a pair's depth line, where both elements cover the pixel, is at
//!     least half a pixel away (its segment inside both is cut);
//!   - every line is normalised (`max(|a|, |b|) = 1`, so its value is at
//!     least the distance) and rounded to [`LINE_SCALE`], an error below
//!     `2^-15` over a tile, far below [`ACUTE`].
//!
//!   So no rounded test decides a byte; chords stand for the arc only where
//!   they are provably the same (the caps are cut), and their count is
//!   whatever keeps a cap within [`SAGITTA`] (no cap on it).
//!
//! The GPU decides each byte by an integer enclosure of the exact value
//! (`context.wgsl`).

#![allow(
    clippy::many_single_char_names, // lines and points: a, b, c, x, y
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines // one plan, built top to bottom
)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use num_traits::{ToPrimitive, Zero};

use super::ContextPlane;
use super::certified::{Context, Element, TOLERANCES};
use crate::coverage::Q;
use crate::coverage::geometry::Class;

/// The side of a tile, in device pixels.
pub(crate) const TILE: i32 = 16;

/// Fixed-point scale of the GPU's lines (tile coordinates, normalised).
pub(crate) const LINE_SCALE: f64 = (1_u32 << 20) as f64;

/// The largest device height of a chord's cap, in pixels.
const SAGITTA: f64 = 1.0;

/// How far, in device pixels, around a boundary pixels are cut: covers the
/// `f64` error of the boundaries the CPU marks with.
const MARGIN: f64 = 1.0 / 1024.0;

/// The least normalised value of a line at an uncut pixel's centre that
/// decides it (the fixed-point error is below `2^-15`).
const ACUTE: f64 = 1.0 / 4096.0;

/// Fixed-point scale of region areas: `2^62`.
const AREA_SCALE: f64 = 4_611_686_018_427_387_904.0;

/// Fixed-point coordinate distance across one device pixel.
const PIXEL_UNITS: i128 = 1 << 31;

/// A pixel's regions, ready for the GPU: each area's fixed-point enclosure
/// (`2^-62` units, `lo ≤ hi`), its elements front to back; and the slack
/// (`2^-31` units, ceiling) every channel may be over by.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct PixelRegions {
    pub(crate) list: Vec<([u64; 2], Vec<u32>)>,
    pub(crate) slack: u32,
}

/// What the GPU reads to decide a context's pixels (see the module docs).
#[derive(Debug, Clone)]
pub(crate) struct GpuPlan {
    /// Geometry retained until every GPU-undecided pixel is exact.
    #[cfg(feature = "wgpu")]
    pub(crate) context: Context,
    /// The device pixels covered: `[x, y]` of the first, and the size.
    pub(crate) origin: [i32; 2],
    pub(crate) size: [u32; 2],
    pub(crate) tiles_x: u32,
    /// Per element (in the planes' order): its plane, and the plan pixels
    /// `[x0, y0, x1, y1)` its samples may be read at.
    pub(crate) elements: Vec<(usize, [u32; 4])>,
    /// The data texture's texels, by section (`sections`).
    pub(crate) texels: Vec<[u32; 4]>,
    /// Where each section starts: tiles, entries, lines, orders, records,
    /// regions, members.
    pub(crate) sections: [u32; 7],
    /// Whether any captured tile has pixel-dependent depth ranks (tile flag2).
    #[cfg(feature = "wgpu")]
    pub(crate) has_depth: bool,
    /// Every pixel has precisely one whole covering element.
    #[cfg(feature = "wgpu")]
    pub(crate) full_single: bool,
    /// How many pixels are cut on the CPU.
    pub(crate) cut: usize,
    /// How many of them have no certified regions (reported).
    #[cfg_attr(not(test), allow(dead_code))] // logged at build; tests read it
    pub(crate) unsupported: usize,
}

/// The cut pixels of a plan, as a bit per pixel.
struct Marks {
    width: usize,
    height: usize,
    bits: Vec<u64>,
}

impl Marks {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            bits: vec![0; (width * height).div_ceil(64)],
        }
    }

    fn set(&mut self, x: i64, y: i64) {
        if x < 0 || y < 0 || x >= self.width as i64 || y >= self.height as i64 {
            return;
        }
        let i = y as usize * self.width + x as usize;
        self.bits[i / 64] |= 1 << (i % 64);
    }

    fn get(&self, x: usize, y: usize) -> bool {
        let i = y * self.width + x;
        self.bits[i / 64] & (1 << (i % 64)) != 0
    }

    /// Marks every pixel the convex polygon `poly` (plan coordinates; two
    /// points are a segment) touches, grown by `margin`.
    fn convex(&mut self, poly: &[(f64, f64)], margin: f64) {
        if poly.is_empty() || poly.iter().any(|p| !(p.0.is_finite() && p.1.is_finite())) {
            return;
        }
        let (y0, y1) = poly
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| {
                (a.min(p.1), b.max(p.1))
            });
        let first = ((y0 - margin).floor() as i64).saturating_sub(1).max(0);
        let last = ((y1 + margin).floor() as i64).min(self.height as i64 - 1);
        for row in first..=last {
            let (top, bottom) = (row as f64 - margin, row as f64 + 1.0 + margin);
            let band = clip(&clip(poly, [0.0, 1.0, -top]), [0.0, -1.0, bottom]);
            if band.is_empty() {
                continue;
            }
            let (x0, x1) = band
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| {
                    (a.min(p.0), b.max(p.0))
                });
            let from = ((x0 - margin).floor() as i64).saturating_sub(1).max(0);
            let to = ((x1 + margin).floor() as i64).min(self.width as i64 - 1);
            for x in from..=to {
                // Pixel `x` is `[x, x + 1]`: it touches `[x0, x1]` grown.
                if (x as f64) <= x1 + margin && (x as f64) + 1.0 >= x0 - margin {
                    self.set(x, row);
                }
            }
        }
    }
}

/// `poly` cut to `a·x + b·y + c ≥ 0` (a closed half-plane; a segment is a
/// polygon of two points).
fn clip(poly: &[(f64, f64)], [a, b, c]: [f64; 3]) -> Vec<(f64, f64)> {
    let n = poly.len();
    let mut out = Vec::with_capacity(n + 2);
    for i in 0..n {
        let (p, q) = (poly[i], poly[(i + 1) % n]);
        let (fp, fq) = (a * p.0 + b * p.1 + c, a * q.0 + b * q.1 + c);
        if fp >= 0.0 {
            out.push(p);
        }
        if (fp >= 0.0) != (fq >= 0.0) && n > 1 {
            let t = fp / (fp - fq);
            out.push((p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t));
        }
    }
    if n == 2 {
        out.dedup();
    }
    out
}

/// Where `line` meets the convex polygon `poly`: a segment (or a point).
fn on_line(poly: &[(f64, f64)], [a, b, c]: [f64; 3]) -> Vec<(f64, f64)> {
    let n = poly.len();
    let f = |p: (f64, f64)| a * p.0 + b * p.1 + c;
    let mut out = Vec::new();
    for i in 0..n {
        let (p, q) = (poly[i], poly[(i + 1) % n]);
        let (fp, fq) = (f(p), f(q));
        if fp == 0.0 {
            out.push(p);
        }
        if (fp < 0.0 && fq > 0.0) || (fp > 0.0 && fq < 0.0) {
            let t = fp / (fp - fq);
            out.push((p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t));
        }
    }
    out
}

/// `line` normalised to `max(|a|, |b|) = 1`; `None` when it has no
/// direction (then it holds everywhere or nowhere, by the sign of `c`).
fn normalised([a, b, c]: [f64; 3]) -> Result<[f64; 3], bool> {
    let m = a.abs().max(b.abs());
    if m > 0.0 && m.is_finite() {
        Ok([a / m, b / m, c / m])
    } else {
        Err(c >= 0.0)
    }
}

/// The fixed-point line the GPU evaluates at doubled centre coordinates:
/// `A·(2dx + 1) + B·(2dy + 1) + C2`, `≈ 2^21` times the value at pixel
/// `(dx, dy)` of the tile whose corner is `origin` (device pixels).
fn fixed([a, b, c]: [f64; 3], origin: (f64, f64)) -> [u32; 4] {
    let c = c + a * origin.0 + b * origin.1;
    let round = |v: f64| (v * LINE_SCALE).round() as i32;
    [round(a) as u32, round(b) as u32, round(2.0 * c) as u32, 0]
}

/// The least and greatest value of `line` at the pixel centres of the
/// tile `[ox, ox + w) × [oy, oy + h)`.
fn range([a, b, c]: [f64; 3], ox: f64, oy: f64, w: f64, h: f64) -> (f64, f64) {
    let xs = [ox + 0.5, ox + w - 0.5];
    let ys = [oy + 0.5, oy + h - 0.5];
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for x in xs {
        for y in ys {
            let v = a * x + b * y + c;
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    (lo, hi)
}

/// One element's GPU geometry, in plan coordinates.
struct Shape {
    /// Its lines (box, near, clips, then chords), normalised.
    lines: Vec<[f64; 3]>,
    /// Its chord polygon.
    polygon: Vec<(f64, f64)>,
    /// Its caps, as device polygons.
    caps: Vec<Vec<(f64, f64)>>,
    /// Its pixels that may be touched, `[x0, y0, x1, y1)` (plan pixels).
    bbox: [i64; 4],
    /// No line at all: empty (`false`) only if some line holds nowhere.
    empty: bool,
}

/// `line` (device) moved into plan coordinates.
fn to_plan([a, b, c]: [f64; 3], origin: [i32; 2]) -> [f64; 3] {
    [
        a,
        b,
        c + a * f64::from(origin[0]) + b * f64::from(origin[1]),
    ]
}

fn shape_of(element: &Element, origin: [i32; 2], size: [u32; 2]) -> Shape {
    let mut lines = Vec::new();
    let mut empty = false;
    let mut push =
        |line: [f64; 3], lines: &mut Vec<[f64; 3]>| match normalised(to_plan(line, origin)) {
            Ok(l) => lines.push(l),
            Err(holds) => empty |= !holds,
        };
    for line in element.lines() {
        push(line.coefficients(), &mut lines);
    }
    let shift = |p: (f64, f64)| (p.0 - f64::from(origin[0]), p.1 - f64::from(origin[1]));
    let mut caps = Vec::new();
    let w_scale = {
        // `W`'s magnitude over the plane, for a positive cut.
        let r = element.rough_w(0.0, 0.0).abs();
        r.max(f64::MIN_POSITIVE)
    };
    for corner in &element.footprint.shape.corners {
        let Some(arc) = &corner.arc else { continue };
        for chord in element.chords(arc, SAGITTA) {
            push(chord.line.coefficients(), &mut lines);
            let cap: Vec<(f64, f64)> = element
                .device_polygon(&chord.cap, 1e-9 * w_scale)
                .into_iter()
                .map(shift)
                .collect();
            caps.push(cap);
        }
    }
    // The chord polygon: the plan's rectangle (grown) cut to every line.
    let (w, h) = (f64::from(size[0]), f64::from(size[1]));
    let mut polygon = vec![
        (-4.0, -4.0),
        (w + 4.0, -4.0),
        (w + 4.0, h + 4.0),
        (-4.0, h + 4.0),
    ];
    for line in &lines {
        polygon = clip(&polygon, *line);
        if polygon.len() < 3 {
            break;
        }
    }
    let [bx0, by0, bx1, by1] = element.footprint.bbox;
    let bbox = [
        (i64::from(bx0) - i64::from(origin[0]) - 1).max(0),
        (i64::from(by0) - i64::from(origin[1]) - 1).max(0),
        (i64::from(bx1) - i64::from(origin[0]) + 1).min(i64::from(size[0])),
        (i64::from(by1) - i64::from(origin[1]) + 1).min(i64::from(size[1])),
    ];
    Shape {
        lines,
        polygon,
        caps,
        bbox,
        empty,
    }
}

/// Marks a shape's boundary: its polygon's edges, its caps, and around its
/// sharp vertices (not those of the grown plan rectangle the polygon was
/// cut from, `size`).
fn mark_shape(marks: &mut Marks, shape: &Shape, size: [u32; 2]) {
    let n = shape.polygon.len();
    let (w, h) = (f64::from(size[0]), f64::from(size[1]));
    let artificial = |p: (f64, f64)| p.0 <= -3.5 || p.1 <= -3.5 || p.0 >= w + 3.5 || p.1 >= h + 3.5;
    if n >= 3 {
        for i in 0..n {
            let (p, q) = (shape.polygon[i], shape.polygon[(i + 1) % n]);
            marks.convex(&[p, q], MARGIN);
            if artificial(q) {
                continue;
            }
            // Interior angle at `q`.
            let r = shape.polygon[(i + 2) % n];
            let (u, v) = ((p.0 - q.0, p.1 - q.1), (r.0 - q.0, r.1 - q.1));
            let angle = (u.0 * v.1 - u.1 * v.0).abs().atan2(u.0 * v.0 + u.1 * v.1);
            let s = (angle / 2.0).sin();
            if 0.5 * s < 2.0 * ACUTE {
                let reach = (2.0 * ACUTE / s.max(f64::MIN_POSITIVE)).min(1e7) + 1.0;
                let square = [
                    (q.0 - reach, q.1 - reach),
                    (q.0 + reach, q.1 - reach),
                    (q.0 + reach, q.1 + reach),
                    (q.0 - reach, q.1 + reach),
                ];
                marks.convex(&square, MARGIN);
            }
        }
    }
    for cap in &shape.caps {
        marks.convex(cap, MARGIN);
    }
}

/// An element's rectangle in pixel `(px, py)` (`2^-31` units, clamped to
/// the pixel) when every line of it near the pixel is axis-aligned and
/// dyadic, no arc reaches it, and it is not seen edge on.
struct AxisRect {
    /// `[x0, x1, y0, y1]` in device pixels, `2^-31` units; `None` when a
    /// line is not axis-aligned or not representable.
    bounds: Option<[i128; 4]>,
}

impl AxisRect {
    fn lies_on_pixel_edges(&self) -> bool {
        self.bounds
            .is_some_and(|bounds| bounds.into_iter().all(|edge| edge % PIXEL_UNITS == 0))
    }
}

fn axis_rect(element: &Element) -> AxisRect {
    let two31 = Q::from_integer(PIXEL_UNITS.into());
    let mut b = [i128::MIN / 4, i128::MAX / 4, i128::MIN / 4, i128::MAX / 4];
    let as_fixed = |q: &Q| -> Option<i128> {
        let s = q * &two31;
        s.is_integer().then(|| s.to_integer().to_i128()).flatten()
    };
    for line in &element.footprint.lines {
        let (a, bb, c) = (&line.a, &line.b, &line.c);
        if a.is_zero() && bb.is_zero() {
            if c.is_negative() {
                return AxisRect { bounds: None };
            }
            continue;
        }
        if bb.is_zero() {
            // a·x + c ≥ 0.
            let Some(at) = as_fixed(&(-c / a)) else {
                return AxisRect { bounds: None };
            };
            if a.is_positive() {
                b[0] = b[0].max(at);
            } else {
                b[1] = b[1].min(at);
            }
        } else if a.is_zero() {
            let Some(at) = as_fixed(&(-c / bb)) else {
                return AxisRect { bounds: None };
            };
            if bb.is_positive() {
                b[2] = b[2].max(at);
            } else {
                b[3] = b[3].min(at);
            }
        } else {
            return AxisRect { bounds: None };
        }
    }
    AxisRect { bounds: Some(b) }
}

/// The exact regions of pixel `(px, py)` when every element present in it
/// is an axis rectangle there and the order is painting order throughout
/// (no depth line between any two of them); `None` otherwise.
fn axis_regions(context: &Context, rects: &[AxisRect], px: i32, py: i32) -> Option<PixelRegions> {
    let one = PIXEL_UNITS;
    let (ox, oy) = (i128::from(px) << 31, i128::from(py) << 31);
    // Front to back: later block first, then later element.
    let mut present: Vec<(usize, [i128; 4])> = Vec::new();
    for (index, element) in context.elements.iter().enumerate() {
        let footprint = &element.footprint;
        if footprint.classify(px, py) == Class::Outside {
            continue;
        }
        if footprint.support.as_ref().is_some_and(|s| s.n[2].is_zero()) {
            continue;
        }
        if footprint.arcs.iter().any(|a| !a.misses(px, py)) {
            return None;
        }
        let [x0, x1, y0, y1] = rects[index].bounds?;
        let r = [
            (x0 - ox).clamp(0, one),
            (x1 - ox).clamp(0, one),
            (y0 - oy).clamp(0, one),
            (y1 - oy).clamp(0, one),
        ];
        if r[1] <= r[0] || r[3] <= r[2] {
            continue;
        }
        present.push((index, r));
    }
    for i in 0..present.len() {
        for j in i + 1..present.len() {
            let (a, b) = (
                present[i].0.min(present[j].0),
                present[i].0.max(present[j].0),
            );
            if context.has_pair(a, b) {
                return None;
            }
        }
    }
    present.sort_by(|(i, _), (j, _)| {
        let (ei, ej) = (&context.elements[*i], &context.elements[*j]);
        ej.block
            .cmp(&ei.block)
            .then(ej.painting.cmp(&ei.painting))
            .then(j.cmp(i))
    });
    let mut xs: Vec<i128> = vec![0, one];
    let mut ys: Vec<i128> = vec![0, one];
    let mut possible_cuts = 0;
    for &(index, r) in &present {
        if r != [0, one, 0, one] {
            // The rectangle combines all its half-planes, including clips.
            // Let the shared classifier count actual crossings when this
            // upper bound exceeds the arrangement budget.
            possible_cuts += context.elements[index].footprint.lines.len();
            if possible_cuts > crate::coverage::sampled::MAX_CUTS {
                return None;
            }
        }
        xs.extend([r[0], r[1]]);
        ys.extend([r[2], r[3]]);
    }
    xs.sort_unstable();
    xs.dedup();
    ys.sort_unstable();
    ys.dedup();
    let mut out = PixelRegions::default();
    for xw in xs.windows(2) {
        for yw in ys.windows(2) {
            let members: Vec<u32> = present
                .iter()
                .filter(|(_, r)| r[0] <= xw[0] && xw[1] <= r[1] && r[2] <= yw[0] && yw[1] <= r[3])
                .map(|(i, _)| *i as u32)
                .collect();
            // (No member: the destination alone shows there.)
            // `2^-31 · 2^-31 = 2^-62` units, exactly.
            let area = ((xw[1] - xw[0]) * (yw[1] - yw[0])) as u64;
            add_region(&mut out, area, area, members);
        }
    }
    Some(out)
}

/// Adds a region, merged with an equal covering set.
fn add_region(out: &mut PixelRegions, lo: u64, hi: u64, members: Vec<u32>) {
    if hi == 0 {
        return;
    }
    if let Some((area, _)) = out.list.iter_mut().find(|(_, m)| *m == members) {
        area[0] = area[0].saturating_add(lo);
        area[1] = area[1].saturating_add(hi);
    } else {
        out.list.push(([lo, hi], members));
    }
}

/// `v` (an area in `[0, 1]`) in `2^-62` units, rounded down or up.
fn area_fixed(v: f64, up: bool) -> u64 {
    let s = v.clamp(0.0, 1.0) * AREA_SCALE;
    let r = if up { s.ceil() } else { s.floor() };
    r as u64
}

/// The regions of a cut pixel: exactly when it is all axis rectangles; by
/// the certified tier; else by the exact partition. `None`: none of them
/// cut it (reported).
fn pixel_regions(context: &Context, rects: &[AxisRect], px: i32, py: i32) -> Option<PixelRegions> {
    if let Some(regions) = axis_regions(context, rects, px, py) {
        return Some(regions);
    }
    for &tol in &TOLERANCES {
        if let Some(r) = context.regions(px, py, tol) {
            let mut out = PixelRegions::default();
            for (area, members) in r.list {
                let members = members.into_iter().map(|m| m as u32).collect();
                add_region(
                    &mut out,
                    area_fixed(area.lo, false),
                    area_fixed(area.hi, true),
                    members,
                );
            }
            out.slack = (r.slack.hi.clamp(0.0, 2.0) * 2_147_483_648.0).ceil() as u32;
            return Some(out);
        }
    }
    exact_regions(context, px, py)
}

/// The exact partition's regions (D111's evaluator), at the first
/// precision it completes at.
fn exact_regions(context: &Context, px: i32, py: i32) -> Option<PixelRegions> {
    use crate::coverage::partition::{CoverageError, Visible, partition};
    use crate::coverage::sampled;
    let visible: Vec<Visible<'_>> = context
        .elements
        .iter()
        .map(|e| Visible {
            footprint: &e.footprint,
            block: e.block,
            painting: Some(e.painting),
        })
        .collect();
    if sampled::dense(visible.iter().map(|e| e.footprint), px, py)
        || sampled::dense_cuts(&visible, px, py)
    {
        let mut out = PixelRegions::default();
        for (order, count) in sampled::regions(&visible, px, py) {
            let area = u64::from(count) * ((1 << 62) / u64::from(sampled::SAMPLES));
            out.list
                .push(([area, area], order.into_iter().map(|i| i as u32).collect()));
        }
        return Some(out);
    }
    let scale = Q::from_integer(crate::coverage::backend::BigInt::from(1_u128 << 62));
    let fixed = |q: &Q, up: bool| -> Option<u64> {
        let s = q.clamp(&Q::zero(), &Q::from_integer(1.into())) * &scale;
        let r = if up { s.ceil() } else { s.floor() };
        r.to_integer().to_u64()
    };
    let mut p = 64;
    loop {
        match partition(&visible, px, py, p) {
            Ok(part) => {
                let mut out = PixelRegions::default();
                for region in part.regions {
                    let members = region.order.iter().map(|&m| m as u32).collect();
                    add_region(
                        &mut out,
                        fixed(&region.area.lo, false)?,
                        fixed(&region.area.hi, true)?,
                        members,
                    );
                }
                return Some(out);
            }
            Err(CoverageError::Precision) if p < 1024 => p *= 2,
            Err(_) => return None,
        }
    }
}

type TileEntry = (usize, Vec<[u32; 4]>);

struct TileDepth<'a> {
    context: &'a Context,
    origin: [i32; 2],
    corner: (f64, f64),
    size: (i64, i64),
}

#[derive(Clone, Copy)]
enum RelativeOrder {
    Earlier,
    Later,
    Crossing([u32; 4]),
}

fn line_holds(line: [u32; 4], x: i32, y: i32) -> bool {
    let [a, b, c, _] = line.map(|v| i64::from(v as i32));
    a * i64::from(2 * x + 1) + b * i64::from(2 * y + 1) + c >= 0
}

// Distinct ranks prove a total order (a tournament with scores 0..n-1
// is transitive). Validate before modifying the list.
fn apply_ranks<T>(list: &mut [T], mut ranks: Vec<usize>) -> bool {
    let mut seen = vec![false; list.len()];
    for &rank in &ranks {
        if std::mem::replace(&mut seen[rank], true) {
            return false;
        }
    }
    for i in 0..list.len() {
        while ranks[i] != i {
            let j = ranks[i];
            list.swap(i, j);
            ranks.swap(i, j);
        }
    }
    true
}

impl TileDepth<'_> {
    // a precedes b in painting order. Keep that tie break for coplanar
    // elements, including independent painting blocks.
    fn pair(&self, a: usize, b: usize) -> RelativeOrder {
        let Some(w) = self.context.pair(a.min(b), a.max(b)) else {
            return RelativeOrder::Earlier;
        };
        let line = to_plan(w.coefficients(), self.origin);
        let oriented = if a < b { line } else { line.map(|v| -v) };
        match normalised(oriented) {
            Err(true) => RelativeOrder::Earlier,
            Err(false) => RelativeOrder::Later,
            Ok(line) => {
                let (lo, hi) = range(
                    line,
                    self.corner.0,
                    self.corner.1,
                    self.size.0 as f64,
                    self.size.1 as f64,
                );
                if lo > 1e-9 {
                    RelativeOrder::Earlier
                } else if hi < -1e-9 {
                    RelativeOrder::Later
                } else {
                    RelativeOrder::Crossing(fixed(line, self.corner))
                }
            }
        }
    }

    // Start with painting ranks. Every constant inversion moves its two
    // endpoints one place. Disjoint footprints can make the tile-wide
    // comparisons cyclic even though each pixel has a total order.
    fn sort_constant(&self, list: &mut [TileEntry]) -> bool {
        let mut ranks: Vec<usize> = (0..list.len()).collect();
        for (a, &(ea, _)) in list.iter().enumerate() {
            for (b, &(eb, _)) in list.iter().enumerate().skip(a + 1) {
                if self.context.elements[ea].block != self.context.elements[eb].block {
                    break;
                }
                match self.pair(ea, eb) {
                    RelativeOrder::Earlier => {}
                    RelativeOrder::Later => {
                        ranks[a] += 1;
                        ranks[b] -= 1;
                    }
                    RelativeOrder::Crossing(_) => return false,
                }
            }
        }
        apply_ranks(list, ranks)
    }

    // A tile has at most 256 different whole-pixel orders. A byte per
    // pixel selects a shared rank vector, so storage is bounded by the
    // number of entries times the fixed tile area, even for dense crossings.
    fn mixed(
        &self,
        list: &[TileEntry],
        marks: &Marks,
        origin: (usize, usize),
        orders: &mut Vec<u32>,
    ) {
        let start = orders.len();
        orders.resize(start + 64, 0);
        let mut distinct = HashMap::new();
        for dy in 0..self.size.1 as i32 {
            for dx in 0..self.size.0 as i32 {
                if marks.get(origin.0 + dx as usize, origin.1 + dy as usize) {
                    continue;
                }
                let mut present: Vec<usize> = (0..list.len())
                    .filter(|&i| list[i].1.iter().all(|&line| line_holds(line, dx, dy)))
                    .collect();
                present.sort_unstable_by(|&l, &m| {
                    if l == m {
                        return std::cmp::Ordering::Equal;
                    }
                    let (a, b) = (l.min(m), l.max(m));
                    let earlier = match self.pair(list[a].0, list[b].0) {
                        RelativeOrder::Earlier => true,
                        RelativeOrder::Later => false,
                        RelativeOrder::Crossing(line) => line_holds(line, dx, dy),
                    };
                    if earlier { l.cmp(&m) } else { m.cmp(&l) }
                });
                let next = distinct.len() as u32;
                let order = *distinct.entry(present).or_insert_with_key(|present| {
                    let base = orders.len();
                    orders.resize(base + list.len(), 0);
                    for (rank, &i) in present.iter().enumerate() {
                        orders[base + i] = rank as u32;
                    }
                    next
                });
                let bit = (dy * TILE + dx) as usize;
                orders[start + bit / 4] |= order << (8 * (bit % 4));
            }
        }
    }
}

/// Builds the plan of `context`'s elements over the device pixels
/// `origin`, `size`.
pub(crate) fn build(context: &Context, origin: [i32; 2], size: [u32; 2]) -> GpuPlan {
    #[cfg(feature = "wgpu")]
    let _span = crate::timing::cpu_span("context plan build");
    let (width, height) = (size[0] as usize, size[1] as usize);
    let shapes: Vec<Shape> = context
        .elements
        .iter()
        .map(|e| shape_of(e, origin, size))
        .collect();
    let rects: Vec<AxisRect> = context.elements.iter().map(axis_rect).collect();
    let mut marks = Marks::new(width, height);
    for ((shape, rect), element) in shapes.iter().zip(&rects).zip(&context.elements) {
        // Exact integer rectangle edges can only touch a pixel boundary.
        // The centre is at least half a pixel from every edge, so the
        // normal whole-pixel test decides coverage without cut records.
        let aligned = element.footprint.arcs.is_empty() && rect.lies_on_pixel_edges();
        if !shape.empty && !aligned {
            mark_shape(&mut marks, shape, size);
        }
    }
    // Depth lines, inside both elements; one that is not representable
    // cuts the elements' whole overlap.
    let depth_pairs = context.depth_pairs();
    let has_depth_pairs = depth_pairs.len() != 0;
    for (i, j, line) in depth_pairs {
        if shapes[i].empty || shapes[j].empty {
            continue;
        }
        let mut both = shapes[i].polygon.clone();
        for line in &shapes[j].lines {
            both = clip(&both, *line);
        }
        if both.len() < 3 {
            continue;
        }
        match line.map(|w| to_plan(w.coefficients(), origin)) {
            Some(line) => marks.convex(&on_line(&both, line), MARGIN),
            None => marks.convex(&both, MARGIN),
        }
    }

    // Try one order for the entire view before considering individual
    // tiles. Only prepared depth pairs can invert painting order.
    let mut indices: Vec<_> = (0..shapes.len()).collect();
    indices.sort_unstable_by_key(|&i| {
        let e = &context.elements[i];
        std::cmp::Reverse((e.block, e.painting, i))
    });
    let local_depth = has_depth_pairs && {
        let view = TileDepth {
            context,
            origin,
            corner: (0., 0.),
            size: (width as i64, height as i64),
        };
        let mut paint = vec![0; indices.len()];
        for (i, &element) in indices.iter().enumerate() {
            paint[element] = i;
        }
        let mut rank: Vec<_> = (0..indices.len()).collect();
        let constant = context.depth_pairs().all(|(i, j, _)| {
            let (a, b) = (paint[i].min(paint[j]), paint[i].max(paint[j]));
            match view.pair(indices[a], indices[b]) {
                RelativeOrder::Earlier => {}
                RelativeOrder::Later => {
                    rank[a] += 1;
                    rank[b] -= 1;
                }
                RelativeOrder::Crossing(_) => return false,
            }
            true
        });
        !constant || !apply_ranks(&mut indices, rank)
    };

    let tiles_x = size[0].div_ceil(TILE as u32);
    let tiles_y = size[1].div_ceil(TILE as u32);
    // Per tile: the elements whose box meets it.
    let mut per_tile: Vec<Vec<usize>> = vec![Vec::new(); (tiles_x * tiles_y) as usize];
    for index in indices {
        let shape = &shapes[index];
        if shape.empty || shape.bbox[2] <= shape.bbox[0] || shape.bbox[3] <= shape.bbox[1] {
            continue;
        }
        let t = |v: i64, tiles: u32| ((v / i64::from(TILE)) as u32).min(tiles - 1);
        for ty in t(shape.bbox[1], tiles_y)..=t(shape.bbox[3] - 1, tiles_y) {
            for tx in t(shape.bbox[0], tiles_x)..=t(shape.bbox[2] - 1, tiles_x) {
                per_tile[(ty * tiles_x + tx) as usize].push(index);
            }
        }
    }

    let mut tiles: Vec<[u32; 4]> = Vec::with_capacity(4 * per_tile.len());
    let mut entries: Vec<[u32; 4]> = Vec::new();
    let mut lines: Vec<[u32; 4]> = Vec::new();
    let mut orders: Vec<u32> = Vec::new();
    let mut records: Vec<[u32; 4]> = Vec::new();
    let mut regions: Vec<[u32; 4]> = Vec::new();
    let mut members: Vec<u32> = Vec::new();
    let mut cut = 0;
    let mut unsupported = 0;
    let eps = 1e-9;
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let (ox, oy) = (
                i64::from(tx) * i64::from(TILE),
                i64::from(ty) * i64::from(TILE),
            );
            let (tw, th) = (
                (i64::from(TILE)).min(width as i64 - ox),
                (i64::from(TILE)).min(height as i64 - oy),
            );
            let (oxf, oyf) = (ox as f64, oy as f64);
            let mut list: Vec<(usize, Vec<[u32; 4]>)> = Vec::new();
            'elements: for &index in &per_tile[(ty * tiles_x + tx) as usize] {
                let mut kept = Vec::new();
                for line in &shapes[index].lines {
                    let (lo, hi) = range(*line, oxf, oyf, tw as f64, th as f64);
                    if hi < -eps {
                        continue 'elements;
                    }
                    if lo > eps {
                        continue;
                    }
                    kept.push(fixed(*line, (oxf, oyf)));
                }
                list.push((index, kept));
            }
            let count = list.len();
            let order_start = orders.len();
            let depth = TileDepth {
                context,
                origin,
                corner: (oxf, oyf),
                size: (tw, th),
            };
            let any = local_depth && !depth.sort_constant(&mut list);
            if any {
                depth.mixed(&list, &marks, (ox as usize, oy as usize), &mut orders);
            }
            let entry_start = entries.len() as u32;
            let mut no_lines = true;
            for (index, kept) in &list {
                no_lines &= kept.is_empty();
                entries.push([*index as u32, lines.len() as u32, kept.len() as u32, 0]);
                lines.extend(kept.iter().copied());
            }
            // The tile's cut pixels, in bit order.
            let record_start = records.len() as u32;
            let mut mask = [0_u32; 8];
            for dy in 0..th {
                for dx in 0..tw {
                    let (x, y) = ((ox + dx) as usize, (oy + dy) as usize);
                    if !marks.get(x, y) {
                        continue;
                    }
                    let bit = (dy * i64::from(TILE) + dx) as usize;
                    mask[bit / 32] |= 1 << (bit % 32);
                    cut += 1;
                    let (px, py) = (origin[0] + x as i32, origin[1] + y as i32);
                    if let Some(r) = pixel_regions(context, &rects, px, py) {
                        let first = regions.len();
                        // For a single plane, coalescing in add_region leaves
                        // at most one covered set. Pack its certified area in
                        // the spans' spare words. Bit 1 is the exact
                        // whole-area identity certificate used by sole_element.
                        let (coverage, flags) = if context.elements.len() == 1 {
                            let area = r
                                .list
                                .iter()
                                .find(|(_, m)| !m.is_empty())
                                .map_or([0; 2], |(area, _)| *area);
                            let one = 1_u64 << 31;
                            let lo = (area[0] >> 31).min(one) as u32;
                            let hi = (area[1].div_ceil(one) + u64::from(r.slack)).min(one) as u32;
                            (
                                [lo, hi],
                                u32::from(
                                    r.list.len() == 1 && area == [1_u64 << 62; 2] && r.slack == 0,
                                ) << 1,
                            )
                        } else {
                            ([0; 2], 0)
                        };
                        records.push([first as u32 / 2, r.list.len() as u32, r.slack, flags]);
                        for ([lo, hi], m) in r.list {
                            regions.push([
                                (lo >> 32) as u32,
                                lo as u32,
                                (hi >> 32) as u32,
                                hi as u32,
                            ]);
                            regions.push([
                                members.len() as u32,
                                m.len() as u32,
                                coverage[0],
                                coverage[1],
                            ]);
                            members.extend(m);
                        }
                    } else {
                        unsupported += 1;
                        records.push([0, 0, 0, 1]);
                    }
                }
            }
            let simple = mask == [0; 8] && no_lines && !any;
            tiles.push([entry_start, count as u32, order_start as u32, record_start]);
            tiles.push([u32::from(simple) | (u32::from(any) << 1), 0, 0, 0]);
            tiles.push([mask[0], mask[1], mask[2], mask[3]]);
            tiles.push([mask[4], mask[5], mask[6], mask[7]]);
        }
    }
    if unsupported > 0 {
        log::error!(
            "{unsupported} pixels of a 3D context could not be cut into certified regions; \
             the GPU reports them undecided"
        );
    }
    let pack = |values: &[u32]| -> Vec<[u32; 4]> {
        values
            .chunks(4)
            .map(|c| std::array::from_fn(|i| c.get(i).copied().unwrap_or(0)))
            .collect()
    };
    let mut texels = Vec::new();
    // A simple tile has no cuts or lines to test. If every tile holds the
    // same lone element, scissoring to the plan covers only whole pixels.
    #[cfg(feature = "wgpu")]
    let full_single = context.elements.len() == 1
        && tiles
            .as_chunks::<4>()
            .0
            .iter()
            .all(|tile| tile[0][1] == 1 && tile[1][0] & 1 != 0);
    #[cfg(feature = "wgpu")]
    let has_depth = tiles
        .as_chunks::<4>()
        .0
        .iter()
        .any(|tile| tile[1][0] & 2 != 0);
    let mut sections = [0_u32; 7];
    for (k, part) in [
        tiles,
        entries,
        lines,
        pack(&orders),
        records,
        regions,
        pack(&members),
    ]
    .into_iter()
    .enumerate()
    {
        sections[k] = texels.len() as u32;
        texels.extend(part);
    }
    let elements = context
        .elements
        .iter()
        .zip(&shapes)
        .map(|(e, s)| {
            let b = if s.empty { [0; 4] } else { s.bbox };
            (
                e.plane,
                [
                    b[0] as u32,
                    b[1] as u32,
                    b[2].max(b[0]) as u32,
                    b[3].max(b[1]) as u32,
                ],
            )
        })
        .collect();
    GpuPlan {
        #[cfg(feature = "wgpu")]
        context: context.clone(),
        origin,
        size,
        tiles_x,
        elements,
        texels,
        sections,
        #[cfg(feature = "wgpu")]
        has_depth,
        #[cfg(feature = "wgpu")]
        full_single,
        cut,
        unsupported,
    }
}

/// The bits a plan depends on: the planes' geometry and order (not their
/// textures or opacity), which have textures, the device map and the
/// pixels shown.
pub(crate) fn key(
    planes: &[ContextPlane],
    has_texture: &[bool],
    to_device: iced_animate::transform::Affine,
    shown: iced_core::Rectangle,
) -> Vec<u32> {
    let mut key = Vec::with_capacity(64 * planes.len() + 16);
    let rect = |key: &mut Vec<u32>, r: iced_core::Rectangle| {
        key.extend([r.x, r.y, r.width, r.height].map(f32::to_bits));
    };
    key.extend(to_device.to_array().map(f32::to_bits));
    rect(&mut key, shown);
    for (plane, textured) in planes.iter().zip(has_texture) {
        key.push(u32::MAX);
        key.push(u32::from(plane.sample_only));
        // Retain the plane-index slot, but sample-only data never changes
        // the geometry plan. Its current read inputs belong to Stage S.
        if plane.sample_only {
            continue;
        }
        key.push(u32::from(*textured));
        key.extend(plane.transform.to_array().map(f32::to_bits));
        rect(&mut key, plane.content);
        rect(&mut key, plane.shape());
        let r = plane.corners;
        key.extend([r.top_left, r.top_right, r.bottom_right, r.bottom_left].map(f32::to_bits));
        key.push(u32::from(
            plane.backface == iced_animate::transform::scene::BackfaceVisibility::Visible,
        ));
        key.push(plane.block);
        key.extend(
            (plane.nested_order.len() as u64)
                .to_le_bytes()
                .map(u32::from),
        );
        for (scope, support) in &plane.nested_order {
            key.extend(scope.to_le_bytes().map(u32::from));
            key.extend(support.to_array().map(f32::to_bits));
        }
        if let Some(s) = plane.support {
            key.push(1);
            key.extend(s.to_array().map(f32::to_bits));
        }
        if let Some(clip) = &plane.clip {
            key.push(2);
            key.extend(
                clip.points()
                    .iter()
                    .flat_map(|p| [p.x.to_bits(), p.y.to_bits()]),
            );
        }
        if let Some(piece) = &plane.piece {
            key.push(3);
            key.extend(piece.iter().flat_map(|p| [p.x.to_bits(), p.y.to_bits()]));
        }
    }
    key
}

/// Window-local working set. Metadata is bounded even for empty draws.
const PLAN_BYTES: usize = 16 * 1024 * 1024;
const MAX_ENTRIES: usize = 64;

type Kept = Option<Arc<GpuPlan>>;

struct Entry {
    key: Box<[u32]>,
    plan: Kept,
    bytes: usize,
    idle: u8,
}

#[derive(Default)]
struct Entries {
    // Least recently used first. A short list also avoids keeping a hash
    // table's high-water allocation after a scene closes.
    plans: Vec<Entry>,
    bytes: usize,
}

impl Entries {
    fn get(&mut self, key: &[u32]) -> Option<Kept> {
        let index = self.plans.iter().rposition(|e| e.key.as_ref() == key)?;
        let mut entry = self.plans.remove(index);
        entry.idle = 0;
        let plan = entry.plan.clone();
        self.plans.push(entry);
        Some(plan)
    }
}

#[derive(Default)]
pub(crate) struct Cache(Mutex<Entries>);

impl Cache {
    /// Keep a plan across adjacent frames, and retire a departed scene
    /// after two boundaries even when the next scene draws no contexts.
    pub(crate) fn begin_frame(&self) {
        let mut entries = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let Entries { plans, bytes } = &mut *entries;
        plans.retain_mut(|entry| {
            entry.idle += 1;
            if entry.idle >= 2 {
                *bytes -= entry.bytes;
                false
            } else {
                true
            }
        });
        if plans.is_empty() {
            *plans = Vec::new();
        }
    }

    pub(crate) fn cached(&self, key: Vec<u32>, make: impl FnOnce() -> Option<GpuPlan>) -> Kept {
        let lock = || self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = lock().get(&key) {
            return hit;
        }
        let started = std::time::Instant::now();
        let plan = make().map(Arc::new);
        log::debug!(
            "a context plan built in {:.2} ms: {} cut pixels",
            started.elapsed().as_secs_f64() * 1e3,
            plan.as_ref().map_or(0, |p| p.cut)
        );
        // The key is compacted at insertion. Reserve space for the full
        // metadata array, including vacant slots.
        let budget = PLAN_BYTES - MAX_ENTRIES * size_of::<Entry>();
        let bytes = key.len() * size_of::<u32>() + plan.as_ref().map_or(0, |p| p.retained_bytes());
        if bytes > budget {
            return plan;
        }
        let mut entries = lock();
        // Building outside the lock lets independent nested draws proceed.
        if let Some(hit) = entries.get(&key) {
            return hit;
        }
        while entries.plans.len() >= MAX_ENTRIES || bytes > budget - entries.bytes {
            entries.bytes -= entries.plans.remove(0).bytes;
        }
        entries.plans.push(Entry {
            key: key.into_boxed_slice(),
            plan: plan.clone(),
            bytes,
            idle: 0,
        });
        entries.bytes += bytes;
        plan
    }
}

impl GpuPlan {
    fn retained_bytes(&self) -> usize {
        // The two Arc reference counts, the plan, and its owned allocations.
        let bytes = 2 * size_of::<usize>()
            + size_of::<Self>()
            + self.texels.capacity() * size_of::<[u32; 4]>()
            + self.elements.capacity() * size_of::<(usize, [u32; 4])>();
        #[cfg(feature = "wgpu")]
        let bytes = bytes + self.context.cloned_heap_bytes();
        bytes
    }
}

/// What a plan says of one pixel (the CPU's use of the plan: `rasterise`).
#[cfg(any(feature = "tiny-skia", test))]
#[derive(Debug, Clone)]
pub(crate) enum PlanPixel {
    /// Covered wholly by these elements, front to back (none: nothing).
    Whole(Vec<u32>),
    /// Cut: each region's area (`2^-62` units, enclosed) and elements front
    /// to back, and the slack (`2^-31` units).
    #[cfg_attr(
        not(feature = "tiny-skia"),
        allow(
            dead_code,
            reason = "the software renderer consumes the cut payload; GPU-only tests inspect whole order"
        )
    )]
    Cut(Vec<([u64; 2], Vec<u32>)>, u32),
    /// Cut, without certified regions.
    Unsupported,
}

#[cfg(any(feature = "tiny-skia", test))]
impl GpuPlan {
    fn datum(&self, index: u32) -> [u32; 4] {
        self.texels[index as usize]
    }

    fn holds(&self, line: u32, d: (i32, i32)) -> bool {
        line_holds(self.datum(self.sections[2] + line), d.0, d.1)
    }

    /// Plan pixel `(x, y)` (from the plan's origin), as the GPU reads it
    /// (`context.wgsl`'s `compose_pixel`; `gpu_tests.rs` holds the two to
    /// the same bytes).
    pub(crate) fn at(&self, x: i32, y: i32) -> PlanPixel {
        let (tx, ty) = (x / TILE, y / TILE);
        let d = (x - tx * TILE, y - ty * TILE);
        let at = self.sections[0] + 4 * (ty as u32 * self.tiles_x + tx as u32);
        let tile = self.datum(at);
        let flags = self.datum(at + 1)[0];
        let masks = [self.datum(at + 2), self.datum(at + 3)];
        let bit = (d.1 * TILE + d.0) as u32;
        let word = bit / 32;
        let mask = masks[(word / 4) as usize][(word % 4) as usize];
        if (mask >> (bit % 32)) & 1 != 0 {
            let mut rank = (mask & ((1 << (bit % 32)) - 1)).count_ones();
            for w in 0..word {
                rank += masks[(w / 4) as usize][(w % 4) as usize].count_ones();
            }
            let record = self.datum(self.sections[4] + tile[3] + rank);
            if record[3] & 1 != 0 {
                return PlanPixel::Unsupported;
            }
            let regions = (0..record[1])
                .map(|r| {
                    let at = self.sections[5] + 2 * (record[0] + r);
                    let [a, b, c, e] = self.datum(at);
                    let span = self.datum(at + 1);
                    let members = (0..span[1])
                        .map(|i| {
                            let k = span[0] + i;
                            self.datum(self.sections[6] + k / 4)[(k % 4) as usize]
                        })
                        .collect();
                    (
                        [
                            (u64::from(a) << 32) | u64::from(b),
                            (u64::from(c) << 32) | u64::from(e),
                        ],
                        members,
                    )
                })
                .collect();
            return PlanPixel::Cut(regions, record[2]);
        }
        let (start, count) = (tile[0], tile[1]);
        let entry = |i: u32| self.datum(self.sections[1] + start + i);
        let covers = |e: [u32; 4]| flags & 1 != 0 || (0..e[2]).all(|i| self.holds(e[1] + i, d));
        let present: Vec<u32> = (0..count).filter(|&i| covers(entry(i))).collect();
        if flags & 2 == 0 {
            return PlanPixel::Whole(present.iter().map(|&i| entry(i)[0]).collect());
        }
        let word = |at: u32| self.datum(self.sections[3] + at / 4)[(at % 4) as usize];
        let order = (word(tile[2] + bit / 4) >> (8 * (bit % 4))) & 255;
        let base = tile[2] + 64 + order * count;
        let mut present = present;
        present.sort_unstable_by_key(|&i| word(base + i));
        PlanPixel::Whole(present.iter().map(|&i| entry(i)[0]).collect())
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Rectangle, Size};

    fn usage(cache: &Cache) -> (usize, usize) {
        let entries = cache.0.lock().unwrap();
        let charge: usize = entries
            .plans
            .iter()
            .map(|e| {
                e.key.len() * size_of::<u32>() + e.plan.as_ref().map_or(0, |p| p.retained_bytes())
            })
            .sum();
        assert_eq!(entries.bytes, charge);
        let bytes = charge + entries.plans.capacity() * size_of::<Entry>();
        assert!(bytes <= PLAN_BYTES, "{bytes} bytes retained");
        (entries.plans.len(), bytes)
    }

    #[test]
    fn animated_placements_stay_within_budget_and_static_frames_reuse() {
        for (width, height) in [(1920, 1080), (3840, 2160)] {
            let cache = Cache::default();
            let shown = Rectangle::with_size(Size::new(width as f32, height as f32));
            let mut plane =
                ContextPlane::new(crate::TextureCache::new(), shown, shown, Matrix3d::IDENTITY);
            let prepare = |plane: &ContextPlane| {
                super::super::prepare_gpu(
                    &cache,
                    std::slice::from_ref(plane),
                    &[true],
                    Affine::IDENTITY,
                    shown,
                )
                .unwrap()
                .plan
            };
            let first = Arc::downgrade(&prepare(&plane));
            let mut peak = 0;
            for x in 1..40 {
                plane.transform = Matrix3d::with_translation(x as f32, 0., 0.);
                let _ = prepare(&plane);
                peak = peak.max(usage(&cache).1);
            }
            assert!(first.upgrade().is_none());
            eprintln!(
                "{width}x{height} peak cache charge {peak} bytes; {} recent plans",
                usage(&cache).0
            );
            let warm = Arc::downgrade(&prepare(&plane));
            cache.begin_frame();
            let live = prepare(&plane);
            assert!(Arc::ptr_eq(&live, &warm.upgrade().unwrap()));
            drop(live);
            cache.begin_frame();
            cache.begin_frame();
            assert_eq!(usage(&cache), (0, 0));
            assert!(warm.upgrade().is_none());
        }
    }

    #[test]
    fn oversized_payloads_and_negative_keys_respect_the_budget() {
        let cache = Cache::default();
        let huge = || vec![0; PLAN_BYTES / size_of::<u32>() + 1];
        assert!(cache.cached(huge(), || None).is_none());
        assert_eq!(usage(&cache), (0, 0));
        let plan = cache
            .cached(vec![1], || {
                let mut plan = build(&Context::new(vec![]), [0, 0], [1, 1]);
                plan.texels
                    .reserve_exact(PLAN_BYTES / size_of::<[u32; 4]>());
                Some(plan)
            })
            .unwrap();
        assert_eq!(usage(&cache), (0, 0));
        assert_eq!(Arc::strong_count(&plan), 1);
        for x in 0..200 {
            let _ = cache.cached(vec![x; 65536], || None);
            let _ = usage(&cache);
        }
        assert!(
            cache
                .cached(vec![199; 65536], || panic!("warm negative entry"))
                .is_none()
        );
        assert!(usage(&cache).0 < MAX_ENTRIES);
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn plans_follow_the_window_store() {
        use crate::record::TinySkiaCacheStore;
        let store = TinySkiaCacheStore::new(iced_core::Font::DEFAULT, iced_core::Pixels(16.));
        let sibling = store.fork_window();
        let shown = Rectangle::with_size(Size::new(8., 8.));
        let plane = ContextPlane::new(crate::TextureCache::new(), shown, shown, Matrix3d::IDENTITY);
        let prepare = |owner: &TinySkiaCacheStore| {
            super::super::prepare_gpu(
                &owner.geometry_plans,
                std::slice::from_ref(&plane),
                &[true],
                Affine::IDENTITY,
                shown,
            )
            .unwrap()
            .plan
        };
        let live = prepare(&store);
        let sibling_plan = Arc::downgrade(&prepare(&sibling));
        assert!(!Arc::ptr_eq(&live, &sibling_plan.upgrade().unwrap()));
        drop(sibling);
        assert!(sibling_plan.upgrade().is_none());
        store.begin_frame();
        assert!(Arc::ptr_eq(&live, &prepare(&store)));
        store.begin_frame();
        store.begin_frame();
        assert_eq!(
            Arc::strong_count(&live),
            1,
            "an in-flight draw remains usable"
        );
    }
}
