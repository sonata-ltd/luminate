//! A `wgpu` gradient draw's CPU share (build round, 2026-12-02: the release
//! blocker). The shader (`gradient.wgsl`) runs only the exact algorithm's
//! fast path: a pixel the painted shape covers wholly, every term taken by
//! its affine footprint (`Resolved::takes_exact_path` false). Every other
//! pixel the draw shows — one the shape covers in part (its sub-pixels and
//! D89's refinement), one near a radial or conic centre, a conic or radial
//! pixel over a jump of the colour, a radial one where the circles bow
//! across it — is computed here by [`Device::shade_local`], the very
//! function the CPU raster runs for it, and handed to the shader as stored
//! bytes.
//!
//! The pixels are FOUND geometrically, then decided by the predicates
//! themselves: per shown row, the columns where the shape's boundary may
//! cross (bands around the straight edges and the corners' arcs, a whole
//! row where a horizontal edge crosses it), which bound the fast span
//! between them; and the candidates where a term may take an exact path
//! (a disk about a centre, an annulus about each jump circle of a radial
//! gradient, a band along each jump ray of a conic one), each kept only
//! where `takes_exact_path` holds. Every bound is conservative (the margins
//! are derived below); `tests::every_exact_pixel_is_listed` checks it over
//! a corpus, pixel by pixel.

// `!(a <= b)` is meant: true for a NaN, which `a > b` is not. Row offsets
// are within `shown`'s rows, an `i32` range.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::cast_possible_wrap)]

use std::sync::Arc;

use iced_animate::gradient::Field;

use super::{Device, Local, PaintTerm};

/// One shown row: the columns `[fast[0], fast[1])` the shader's fast path
/// draws (those not listed), and the row's listed pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Row {
    pub(crate) fast: [i32; 2],
    /// The row's first listed pixel in [`Edges::pixels`], and how many.
    pub(crate) first: u32,
    pub(crate) count: u32,
}

/// The CPU's share of one draw over the device pixels `shown`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Edges {
    /// The first shown row.
    pub(crate) top: i32,
    pub(crate) rows: Vec<Row>,
    /// The listed pixels, by row then column: column and stored bytes
    /// (premultiplied levels, as `paint::quantise` gives them). A pixel
    /// whose bytes are all 0 outside the fast span is not listed (the
    /// shader draws nothing there).
    pub(crate) pixels: Vec<(i32, [u8; 4])>,
}

/// At most this many jump positions per term are followed; past it the
/// draw is the CPU's raster.
const JUMP_LIMIT: usize = 4096;

/// At most this many candidate pixels per share (16 bytes each in the
/// store once listed); past it the draw is the CPU's raster.
const LISTED_LIMIT: i64 = 4 * 1024 * 1024;

/// Of a conic gradient's pixels, those within this many device pixels of
/// the centre are `near` (`reach · 16 > d`, the reach one device pixel's
/// in box units), with a margin.
const CONIC_NEAR: f64 = 17.5;

/// How far (device pixels) from a conic jump's ray a pixel's centre can
/// be and its angle range (`jump.rs` `t_range`) still reach the ray: its
/// corners lie within `√2/2` of its centre, the affine model reaches
/// `(|u_x| + |u_y|)/2 ≤ √2/2` further along the circle, and the range's
/// widening by `over` is at most that reach again; 2 with a margin.
const RAY_BAND: f64 = 2.5;

impl Edges {
    /// The vectors the shader reads: the rows' table and the pixels, all
    /// small integers (exact in `f32`).
    pub(crate) fn packed(&self) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let rows = self
            .rows
            .iter()
            .map(|r| {
                [
                    r.fast[0] as f32,
                    r.fast[1] as f32,
                    r.first as f32,
                    r.count as f32,
                ]
            })
            .collect();
        let pixels = self
            .pixels
            .iter()
            .map(|(x, [r, g, b, a])| {
                [
                    *x as f32,
                    f32::from(u16::from(*r) << 8 | u16::from(*g)),
                    f32::from(u16::from(*b) << 8 | u16::from(*a)),
                    0.0,
                ]
            })
            .collect();
        (rows, pixels)
    }
}

/// How many `f32` units in the last place of a corner's largest magnitude
/// [`Outline::slack`] allows `paint::coverage`'s arc to stray from the
/// exact one (see there).
const ARC_ULPS: f64 = 4.0;

/// The painted outline in `f64`: where its left and right boundaries are
/// at a height.
struct Outline {
    rect: [f64; 4],
    corners: [f64; 4],
    radii: [[f64; 2]; 4],
    /// Per corner, how far (device pixels, either axis) the arc that
    /// `paint::coverage` integrates in `f32` may be from this exact one.
    slack: [f64; 4],
}

impl Outline {
    /// The outline of `device`'s painted area, for the pixels `shown`.
    fn of(device: &Device, shown: [i32; 4]) -> Self {
        let r = |v: f32| {
            if v.is_finite() {
                f64::from(v).max(0.0)
            } else {
                0.0
            }
        };
        let rect = device.shape.rect.map(f64::from);
        let corners = device.corners_rect.map(f64::from);
        let radii = device.shape.radii.map(|c| c.map(r));
        let pixels = shown
            .iter()
            .map(|v| f64::from(*v).abs() + 1.0)
            .fold(0.0, f64::max);
        let slack = [0, 1, 2, 3].map(|i| Self::slack(corners, radii[i], i, pixels));
        Self {
            rect,
            corners,
            radii,
            slack,
        }
    }

    /// How far the arc of corner `i` (radii `rad`, of the rectangle
    /// `corners`) as `paint::coverage` computes it in `f32` may be from the
    /// exact arc of the same `f32` values, in device pixels along either
    /// axis, for pixels within `pixels` of the origin.
    ///
    /// `coverage` forms the corner's centre (`edge + radius`), the pixel's
    /// offsets from it, the arc's depth and the points where the arc
    /// crosses the pixel's sides, each rounded in `f32`: every one an
    /// error of a few units in the last place of the largest magnitude
    /// involved, `M` (the corner's edges and centre, its radii, the
    /// pixel). The arc it integrates is the exact one moved by such
    /// errors, both across (the depth) and along (the position the depth
    /// is taken at) — so the band is widened by them in both directions.
    /// Beside a UI-sized shape this is about a thousandth of a pixel; for a
    /// radius of `10⁸` about 60 pixels (the build round's single column
    /// missed it: `tests::huge_shapes_and_radii_share_exactly`).
    /// `ARC_ULPS` (4) units is not a proven bound but a measured one with a
    /// margin: `tests::random_huge_arcs_share_exactly` (random elliptic
    /// arcs, radii `10²`–`10³⁰`) and the fixed huge cases pass at 0.25
    /// units and fail at 0.03 (review round, 2026-12-02); 4 is 16 times the
    /// passing value. A wider band only lists more pixels, each computed by
    /// the CPU raster's own function: never a wrong one.
    fn slack(corners: [f64; 4], rad: [f64; 2], i: usize, pixels: f64) -> f64 {
        let edge = [
            if i == 0 || i == 3 {
                corners[0]
            } else {
                corners[2]
            },
            if i < 2 { corners[1] } else { corners[3] },
        ];
        let largest = [
            edge[0].abs(),
            edge[1].abs(),
            edge[0].abs() + rad[0],
            edge[1].abs() + rad[1],
            pixels,
        ]
        .into_iter()
        .fold(0.0, f64::max);
        ARC_ULPS * largest * f64::from(f32::EPSILON)
    }

    /// How far in from its straight side a corner of radii `rad` is at the
    /// depth `d` into it from where its arc starts (0 there, `rad[1]` at
    /// the corner's own edge).
    fn inset(rad: [f64; 2], d: f64) -> f64 {
        if !(rad[0] > 0.0 && rad[1] > 0.0) {
            return 0.0;
        }
        let u = (d / rad[1]).clamp(0.0, 1.0);
        rad[0] * (1.0 - (1.0 - u * u).max(0.0).sqrt())
    }

    /// The corners' inset on the side of corners `top` and `bottom` (radii
    /// indices) at height `y`.
    fn side_inset(&self, top: usize, bottom: usize, y: f64) -> f64 {
        let [_, t, _, b] = self.corners;
        let (rt, rb) = (self.radii[top], self.radii[bottom]);
        if rt[1] > 0.0 && y < t + rt[1] {
            Self::inset(rt, t + rt[1] - y)
        } else if rb[1] > 0.0 && y > b - rb[1] {
            Self::inset(rb, y - (b - rb[1]))
        } else {
            0.0
        }
    }

    fn left(&self, y: f64) -> f64 {
        self.rect[0].max(self.corners[0] + self.side_inset(0, 3, y))
    }

    fn right(&self, y: f64) -> f64 {
        self.rect[2].min(self.corners[2] - self.side_inset(1, 2, y))
    }

    /// Whether the heights `[y0, y1]` meet the arc of corner `top` or
    /// `bottom` (radii indices).
    fn arcs_in(&self, top: usize, bottom: usize, y0: f64, y1: f64) -> bool {
        let [_, t, _, b] = self.corners;
        let (rt, rb) = (self.radii[top], self.radii[bottom]);
        let round = |r: [f64; 2]| r[0] > 0.0 && r[1] > 0.0;
        (round(rt) && y0 < t + rt[1] && y1 > t) || (round(rb) && y1 > b - rb[1] && y0 < b)
    }

    /// The columns of row `y` (`[y, y + 1]` within the painted area's
    /// straight top and bottom) the left and the right boundary may cross,
    /// `[from, to)` each. Where the boundary is a straight edge there, the
    /// columns it crosses exactly (`f64` holds the `f32` edge, and a pixel
    /// wholly one side of it is covered 0 or 1 exactly in `f32`); where it
    /// is a corner's arc, one column more each way (`paint::coverage`'s
    /// arc at UI sizes is within `3·10⁻⁵` of a pixel of this one) and the
    /// corners' [`slack`](Self::slack) more, along the row and up and down
    /// from it.
    ///
    /// A boundary past `i64`'s range (a shape as large as `f32` allows)
    /// saturates there (the widening is done in `f64`, before the
    /// conversion: no `i64` arithmetic that can overflow); saturation is
    /// monotone, so bands that overlap still overlap, and the caller
    /// clamps every column to what shows.
    fn bands(&self, y: f64) -> ([i64; 2], [i64; 2]) {
        (self.band(true, y), self.band(false, y))
    }

    /// [`bands`](Self::bands)' band of the left (`left`) or right side.
    fn band(&self, left: bool, y: f64) -> [i64; 2] {
        let (top, bottom) = if left { (0, 3) } else { (1, 2) };
        let slack = self.slack[top].max(self.slack[bottom]);
        let (y0, y1, margin) = if self.arcs_in(top, bottom, y - slack, y + 1.0 + slack) {
            (y - slack, y + 1.0 + slack, 1.0 + slack)
        } else {
            (y, y + 1.0, 0.0)
        };
        let [least, most] = self.extent(left, y0, y1);
        [
            (least - margin).floor() as i64,
            (most + margin).ceil() as i64,
        ]
    }

    /// Over the heights `[y0, y1]`, the least and most of the left
    /// (`left`) or right boundary: each is monotone on each corner and
    /// constant between, so its extremes are at the ends or, where
    /// `[y0, y1]` meets the straight part, the straight value.
    fn extent(&self, left: bool, y0: f64, y1: f64) -> [f64; 2] {
        let [_, t, _, b] = self.corners;
        let straight = |top: usize, bottom: usize| {
            let (from, to) = (t + self.radii[top][1], b - self.radii[bottom][1]);
            y1 >= from && y0 <= to
        };
        if left {
            let (l0, l1) = (self.left(y0), self.left(y1));
            let (mut lmin, lmax) = (l0.min(l1), l0.max(l1));
            if straight(0, 3) {
                lmin = lmin.min(self.rect[0].max(self.corners[0]));
            }
            [lmin, lmax]
        } else {
            let (r0, r1) = (self.right(y0), self.right(y1));
            let (rmin, mut rmax) = (r0.min(r1), r0.max(r1));
            if straight(1, 2) {
                rmax = rmax.max(self.rect[2].min(self.corners[2]));
            }
            [rmin, rmax]
        }
    }
}

/// Column intervals `[a, b)` per shown row.
struct Spans {
    top: i32,
    left: i32,
    right: i32,
    rows: Vec<Vec<(i32, i32)>>,
}

impl Spans {
    fn new(shown: [i32; 4]) -> Self {
        let height = usize::try_from(i64::from(shown[3]) - i64::from(shown[1])).unwrap_or(0);
        Self {
            top: shown[1],
            left: shown[0],
            right: shown[2],
            rows: vec![Vec::new(); height],
        }
    }

    /// The pixels of row `y` whose centres `x + 0.5` lie within
    /// `[from, to]` (device `f64`), widened by one column each way.
    fn add_centres(&mut self, y: i32, from: f64, to: f64) {
        if !(from <= to) {
            return;
        }
        let a = (from - 0.5).floor() - 1.0;
        let b = (to - 0.5).floor() + 2.0;
        let clamp = |v: f64| v.clamp(f64::from(self.left), f64::from(self.right)) as i32;
        self.add(y, clamp(a), clamp(b));
    }

    /// Every shown pixel.
    fn everything(&mut self) {
        for k in 0..self.rows.len() {
            let row = &mut self.rows[k];
            row.clear();
            row.push((self.left, self.right));
        }
    }

    fn add(&mut self, y: i32, a: i32, b: i32) {
        let (a, b) = (a.max(self.left), b.min(self.right));
        if b <= a {
            return;
        }
        let Some(row) = usize::try_from(i64::from(y) - i64::from(self.top))
            .ok()
            .and_then(|k| self.rows.get_mut(k))
        else {
            return;
        };
        row.push((a, b));
    }

    /// Each row's intervals sorted and merged.
    fn merged(mut self) -> Vec<Vec<(i32, i32)>> {
        for row in &mut self.rows {
            row.sort_unstable();
            let mut out: Vec<(i32, i32)> = Vec::with_capacity(row.len());
            for &(a, b) in row.iter() {
                match out.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => out.push((a, b)),
                }
            }
            *row = out;
        }
        self.rows
    }

    /// Row `y`'s pixel centre height.
    fn centre(y: i32) -> f64 {
        f64::from(y) + 0.5
    }

    /// The pixels whose centres lie within the ellipse about `c` of radius
    /// `radius` in the metric where `y` is scaled by `ratio`
    /// (`hypot(x, y·ratio) < radius`).
    fn disk(&mut self, c: [f64; 2], radius: f64, ratio: f64) {
        self.annulus(c, 0.0, radius, ratio);
    }

    /// The pixels whose centres lie within `inner ≤ hypot(x, y·ratio) ≤
    /// outer` about `c`.
    fn annulus(&mut self, c: [f64; 2], inner: f64, outer: f64, ratio: f64) {
        // A bound that is not a number, unbounded, or about a centre or in
        // a metric that is not one: every pixel (never a candidate
        // silently dropped, GATE G-R4).
        let finite = c.iter().all(|v| v.is_finite());
        if outer.is_nan()
            || outer == f64::INFINITY
            || !finite
            || !(ratio > 0.0 && ratio.is_finite())
        {
            self.everything();
            return;
        }
        if !(outer > 0.0) {
            return;
        }
        // Rows whose centres can be within: |dy·ratio| ≤ outer.
        let reach = outer / ratio + 1.0;
        let first = (c[1] - reach).floor().max(f64::from(self.top)) as i32;
        let last = (c[1] + reach)
            .ceil()
            .min(f64::from(self.top) + self.rows.len() as f64) as i32;
        for y in first..last {
            let dy = (Self::centre(y) - c[1]) * ratio;
            if dy.abs() > outer {
                continue;
            }
            let xo = (outer * outer - dy * dy).max(0.0).sqrt();
            if dy.abs() < inner {
                let xi = (inner * inner - dy * dy).max(0.0).sqrt();
                self.add_centres(y, c[0] - xo, c[0] - xi);
                self.add_centres(y, c[0] + xi, c[0] + xo);
            } else {
                self.add_centres(y, c[0] - xo, c[0] + xo);
            }
        }
    }

    /// The pixels whose centres lie within `band` of the ray from `c` in
    /// the unit direction `d`, and not more than `band` behind `c`.
    fn ray(&mut self, c: [f64; 2], d: [f64; 2], band: f64) {
        if !c.iter().chain(&d).all(|v| v.is_finite()) || !(band >= 0.0) {
            // Not a ray: every pixel, as `annulus`.
            self.everything();
            return;
        }
        let bottom = f64::from(self.top) + self.rows.len() as f64;
        for y in self.top..(bottom as i32) {
            let dy = Self::centre(y) - c[1];
            // Across the ray: |(x − cx)·d.y − dy·d.x| ≤ band.
            let (mut from, mut to) = if d[1].abs() > 1e-12 {
                let a = c[0] + (dy * d[0] - band) / d[1];
                let b = c[0] + (dy * d[0] + band) / d[1];
                (a.min(b), a.max(b))
            } else if (dy * d[0]).abs() <= band {
                (f64::NEG_INFINITY, f64::INFINITY)
            } else {
                continue;
            };
            // Along it: (x − cx)·d.x + dy·d.y ≥ −band.
            if d[0] > 1e-12 {
                from = from.max(c[0] + (-band - dy * d[1]) / d[0]);
            } else if d[0] < -1e-12 {
                to = to.min(c[0] + (-band - dy * d[1]) / d[0]);
            } else if dy * d[1] < -band {
                continue;
            }
            let from = from.max(f64::from(self.left) - 2.0);
            let to = to.min(f64::from(self.right) + 2.0);
            self.add_centres(y, from, to);
        }
    }
}

impl Device {
    /// The CPU's share of drawing `local` over the device pixels `shown`
    /// (see the module): `None` past [`LISTED_LIMIT`] candidates, or where
    /// a term's jumps are too many to follow ([`JUMP_LIMIT`]) — the draw
    /// is then the CPU's raster whole, as for a store that cannot hold it.
    #[allow(clippy::too_many_lines)] // the boundary bands, the candidates, the shading
    pub(crate) fn edges(&self, local: &Local, shown: [i32; 4]) -> Option<Edges> {
        let outline = Outline::of(self, shown);
        let width = i64::from(shown[2]) - i64::from(shown[0]);
        let height = i64::from(shown[3]) - i64::from(shown[1]);
        if width <= 0 || height <= 0 {
            return Some(Edges {
                top: shown[1],
                rows: Vec::new(),
                pixels: Vec::new(),
            });
        }
        let area = width.saturating_mul(height);
        // The shape's boundary: per row, the bands it may cross and the
        // fast span between them.
        let mut bands = Spans::new(shown);
        let mut fast = vec![[shown[0], shown[0]]; bands.rows.len()];
        let [rl, rt, rr, rb] = outline.rect;
        let [_, ct, _, cb] = outline.corners;
        let (top, bottom) = (rt.max(ct), rb.min(cb));
        let columns = [
            (rl.floor() as i32).max(shown[0]),
            (rr.ceil() as i32).min(shown[2]),
        ];
        for (k, span) in fast.iter_mut().enumerate() {
            let y = shown[1] + k as i32;
            let (y0, y1) = (f64::from(y), f64::from(y) + 1.0);
            if y1 <= top || y0 >= bottom {
                continue;
            }
            if y0 < top || y1 > bottom {
                // A horizontal edge crosses the row: every pixel.
                bands.add(y, columns[0], columns[1]);
                continue;
            }
            let (band_l, band_r) = outline.bands(y0);
            if band_l[1] >= band_r[0] {
                bands.add(y, columns[0], columns[1]);
                continue;
            }
            let column = |v: i64| v.clamp(i64::from(shown[0]), i64::from(shown[2])) as i32;
            bands.add(y, column(band_l[0]), column(band_l[1]));
            bands.add(y, column(band_r[0]), column(band_r[1]));
            *span = [column(band_l[1]), column(band_r[0])];
        }
        // Where a term may take an exact path: candidates, each kept where
        // it does.
        let mut candidates = Spans::new(shown);
        let scale = f64::from(self.scale);
        let mut any = false;
        for ((_, term), origin) in local.terms.iter().zip(&local.origins) {
            let PaintTerm::Gradient(resolved) = term else {
                continue;
            };
            let c = origin.map(f64::from);
            // The predicates run on `f32` offsets from the centre (and, for
            // a conic, `f32` angles): far from it they err by whole
            // pixels, every margin below wider by `slack` (GATE G-R3).
            let slack = centre_slack(c, shown);
            match resolved.field() {
                Field::Conic { from, .. } => {
                    any = true;
                    candidates.disk(c, CONIC_NEAR + slack, 1.0);
                    let jumps = resolved.jump_positions(-1.0, 361.0, JUMP_LIMIT)?;
                    if jumps.is_empty() {
                        continue;
                    }
                    // A pixel whose angles span two periods is given the
                    // period's jumps as a bound (`jumps_within`): within
                    // r < √2/P (P the period in radians) of the centre, and
                    // more by a quarter. (A period too small for that to be
                    // finite: every pixel.)
                    if let Some(period) = resolved.period() {
                        let p = f64::from(period).to_radians();
                        candidates.disk(c, 1.77 / p + 2.0 + slack, 1.0);
                    }
                    for t in jumps {
                        let theta = (f64::from(t) + f64::from(from)).to_radians();
                        candidates.ray(c, [theta.sin(), -theta.cos()], RAY_BAND + slack);
                    }
                }
                Field::Radial { ratio, .. } => {
                    any = true;
                    let ratio = f64::from(ratio);
                    // `slack` in the metric whose y is scaled by the ratio.
                    let slack = slack * ratio.max(1.0);
                    // `near` (`singular_distance`, in box units, under 16
                    // reaches: T < 16·max(ratio, 1) device pixels, T the
                    // distance with y scaled by the ratio) and
                    // `curves_across` (T < 8·(1 + ratio), or T <
                    // 32·along²/spread ≤ 32·(1 + ratio²)/min(1, ratio)).
                    let curves = (16.0 * ratio.max(1.0))
                        .max(8.0 * (1.0 + ratio))
                        .max(32.0 * (1.0 + ratio * ratio) / ratio.min(1.0));
                    candidates.disk(c, curves + 3.0 + slack, ratio);
                    // The jump circles, out to the farthest shown corner:
                    // T within the pixel's range of t (`t_range`: its
                    // corners within √(1 + ratio²)/2, the affine model's
                    // reach as far), with a margin.
                    let corners = [
                        [shown[0], shown[1]],
                        [shown[2], shown[1]],
                        [shown[0], shown[3]],
                        [shown[2], shown[3]],
                    ];
                    let farthest = corners
                        .iter()
                        .map(|p| {
                            let dx = f64::from(p[0]) - c[0];
                            let dy = (f64::from(p[1]) - c[1]) * ratio;
                            dx.hypot(dy)
                        })
                        .fold(0.0_f64, f64::max);
                    // And the nearest point of what shows: only the jump
                    // circles between the two can cross it (review round:
                    // a far centre's circles from 0 on were past
                    // `JUMP_LIMIT`, the whole draw the CPU's).
                    let nearest = {
                        let dx = c[0].clamp(f64::from(shown[0]), f64::from(shown[2])) - c[0];
                        let dy =
                            (c[1].clamp(f64::from(shown[1]), f64::from(shown[3])) - c[1]) * ratio;
                        dx.hypot(dy)
                    };
                    let margin = 0.5 * (1.0 + ratio * ratio).sqrt() + 1.5 + slack;
                    let reach = ((farthest + margin) / scale) as f32;
                    let from = ((nearest - margin) / scale).max(-1.0) as f32;
                    if !reach.is_finite() {
                        return None;
                    }
                    let jumps = resolved.jump_positions(from, reach, JUMP_LIMIT)?;
                    for t in jumps {
                        let at = f64::from(t) * scale;
                        candidates.annulus(c, (at - margin).max(0.0), at + margin, ratio);
                    }
                }
                Field::Linear { .. }
                | Field::ZeroWidth { .. }
                | Field::RadialWindow { .. }
                | Field::Solid => {}
            }
        }
        let bands = bands.merged();
        let candidates = if any {
            candidates.merged()
        } else {
            vec![Vec::new(); bands.len()]
        };
        // Bounded before anything is shaded: a share past `LISTED_LIMIT`
        // candidates (most of a very large draw) is the CPU's raster.
        let count = |rows: &[Vec<(i32, i32)>]| -> i64 {
            rows.iter()
                .flatten()
                .map(|(a, b)| i64::from(*b) - i64::from(*a))
                .sum()
        };
        if (count(&bands) + count(&candidates)).min(area) > LISTED_LIMIT {
            return None;
        }
        let inverse = 1.0 / self.scale;
        let jacobian = [[inverse, 0.0], [0.0, inverse]];
        let exact = |x: i32, y: i32| {
            let centre = [x as f32 + 0.5, y as f32 + 0.5];
            local
                .terms
                .iter()
                .zip(&local.origins)
                .any(|((_, term), origin)| {
                    let PaintTerm::Gradient(resolved) = term else {
                        return false;
                    };
                    let rel = [
                        (centre[0] - origin[0]) * inverse,
                        (centre[1] - origin[1]) * inverse,
                    ];
                    resolved.takes_exact_path(rel, jacobian)
                })
        };
        // Per row: the columns to compute, in order.
        let listed: Vec<Vec<i32>> = bands
            .iter()
            .zip(&candidates)
            .zip(&fast)
            .enumerate()
            .map(|(k, ((band, candidate), span))| {
                let y = shown[1] + k as i32;
                let mut xs: Vec<i32> = band.iter().flat_map(|&(a, b)| a..b).collect();
                for &(a, b) in candidate {
                    for x in a.max(span[0])..b.min(span[1]) {
                        if exact(x, y) {
                            xs.push(x);
                        }
                    }
                }
                xs.sort_unstable();
                xs.dedup();
                xs
            })
            .collect();
        let shaded = shade_rows(self, local, shown[1], &listed);
        let mut rows = Vec::with_capacity(listed.len());
        let mut pixels = Vec::new();
        for ((xs, bytes), span) in listed.iter().zip(shaded).zip(&fast) {
            let first = pixels.len();
            for (&x, value) in xs.iter().zip(bytes) {
                let inside = x >= span[0] && x < span[1];
                if inside || value != [0; 4] {
                    pixels.push((x, value));
                }
            }
            rows.push(Row {
                fast: *span,
                first: u32::try_from(first).ok()?,
                count: u32::try_from(pixels.len() - first).ok()?,
            });
        }
        Some(Edges {
            top: shown[1],
            rows,
            pixels,
        })
    }
}

/// How many `f32` units in the last place of the farthest shown pixel's
/// distance from a centre [`centre_slack`] allows.
const CENTRE_ULPS: f64 = 64.0;

/// How far (device pixels) a pixel's offset from the centre `c` as the
/// predicates see it (`f32`: the centre's own rounding, the subtraction, an
/// angle and a jump position each rounded) may be from the exact one, for
/// the pixels `shown`: some units in the last place of the farthest
/// distance (a conic's angles are `f32` degrees: one rounding of an angle
/// near 360° is already 2.2 units of the distance). Not a proven bound but
/// a measured one with a margin: `tests::far_centres_share_exactly`
/// (centres `10⁴`–`10⁸` px away) fails at 6 units and passes at 16 (review
/// round, 2026-12-02); 64 is 4 times that. Beside a UI it is about a
/// hundredth of a pixel; a wider band only lists more pixels, each the CPU
/// raster's own.
fn centre_slack(c: [f64; 2], shown: [i32; 4]) -> f64 {
    let farthest = [
        [shown[0], shown[1]],
        [shown[2], shown[1]],
        [shown[0], shown[3]],
        [shown[2], shown[3]],
    ]
    .iter()
    .map(|p| (f64::from(p[0]) - c[0]).hypot(f64::from(p[1]) - c[1]))
    .fold(0.0_f64, f64::max);
    CENTRE_ULPS * farthest * f64::from(f32::EPSILON)
}

/// The stored bytes of the listed columns of each row (`top` the first),
/// by [`Device::shade_local`]: on threads of their own when there are
/// many.
fn shade_rows(device: &Device, local: &Local, top: i32, listed: &[Vec<i32>]) -> Vec<Vec<[u8; 4]>> {
    let total: usize = listed.iter().map(Vec::len).sum();
    let row = |k: usize, xs: &[i32]| -> Vec<[u8; 4]> {
        let y = top + k as i32;
        xs.iter()
            .map(|&x| device.shade_local(local, x, y))
            .collect()
    };
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    #[cfg(test)]
    let threads = if tests::ALONE.get() { 1 } else { threads };
    if total < 2048 || threads < 2 || listed.len() < 2 {
        return listed
            .iter()
            .enumerate()
            .map(|(k, xs)| row(k, xs))
            .collect();
    }
    // Rows in interleaved shares (the exact pixels cluster about a centre).
    // A worker's panic is this thread's (never rows left empty), and its
    // refinement counts are added to this thread's, as when it shades alone.
    let threads = threads.min(listed.len());
    let mut out: Vec<Vec<[u8; 4]>> = vec![Vec::new(); listed.len()];
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|share| {
                let row = &row;
                scope.spawn(move || {
                    let rows = (share..listed.len())
                        .step_by(threads)
                        .map(|k| (k, row(k, &listed[k])))
                        .collect::<Vec<_>>();
                    (rows, super::refinement())
                })
            })
            .collect();
        for worker in workers {
            let (done, counted) = worker
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            for (k, bytes) in done {
                out[k] = bytes;
            }
            super::add_refinement(counted);
        }
    });
    out
}

/// A share computed on a thread of its own: its edges (`None`: the draw is
/// the CPU's raster) and the refinement counts it made.
type Computed = (Option<Arc<Edges>>, super::Refinement);

/// A draw's share: computed, or being computed in the background.
enum State {
    Ready(Option<Arc<Edges>>),
    Computing(Arc<super::gpu::Background<Computed>>),
}

/// A draw's share, computed once and kept while it is drawn unchanged.
pub(crate) struct Cached {
    terms: Arc<[(f32, PaintTerm)]>,
    device: Device,
    shown: [i32; 4],
    state: State,
    /// Last used in the owning store's logical frame, not a stock segment.
    pub(crate) used: super::gpu::FrameUse,
}

/// What [`share`] gives a draw.
pub(crate) enum Shared {
    /// The share; `None`: the draw is the CPU's raster (see
    /// [`Device::edges`]).
    Ready(Option<Arc<Edges>>),
    /// Being computed on a thread of its own: the draw keeps the CPU's
    /// raster it drew last frame meanwhile, and its widget draws again
    /// when this is over.
    Pending(Arc<dyn super::gpu::Waited>),
}

/// The share of drawing `terms` (measured as `local`) placed as `device`
/// over `shown`: from `cache` when the same was drawn last frame, else
/// computed and kept there. Counts what is computed in `counters`.
///
/// `defer` (finish pass, GRADIENT: the llvmpipe first frames): the draw has
/// the CPU's raster of this very placement at hand (drawn last frame while
/// its pipeline was built), so a share not yet computed is computed on a
/// thread of its own, the raster drawn until it is over — the frame its
/// pipeline lands in no longer pays every share at once. The raster is the
/// frame the window already shows: nothing changes on screen until the
/// share is ready, then the switch is the one the pipeline's landing makes
/// anyway (raster to shader). Without a raster at hand (a paint that moved,
/// a headless renderer), the share is computed at once, as before.
pub(crate) fn share(
    cache: &mut Vec<Cached>,
    terms: &Arc<[(f32, PaintTerm)]>,
    placement: (&Device, &Local),
    shown: [i32; 4],
    counters: &Arc<crate::diagnostics::Gpu>,
    defer: bool,
    frame: &super::gpu::FrameClock,
) -> Shared {
    let (device, local) = placement;
    if let Some(entry) = cache.iter_mut().find(|e| {
        e.used.belongs_to(frame)
            && e.shown == shown
            && e.device == *device
            && (Arc::ptr_eq(&e.terms, terms) || e.terms == *terms)
    }) {
        entry.used.touch();
        let edges = match &entry.state {
            State::Ready(edges) => edges.clone(),
            State::Computing(work) => {
                let Some((edges, counted)) = work.take() else {
                    return Shared::Pending(Arc::clone(work) as Arc<dyn super::gpu::Waited>);
                };
                // Counted as if computed on this thread, as a share
                // computed at once is.
                super::add_refinement(counted);
                entry.state = State::Ready(edges.clone());
                edges
            }
        };
        return Shared::Ready(edges);
    }
    let diagnostic_stamp = crate::timing::cpu_enabled().then(|| frame.diagnostic_stamp());
    if let Some((namespace, logical_frame)) = diagnostic_stamp {
        eprintln!(
            "overview gradient share miss: namespace={namespace} frame={logical_frame:?} shown={shown:?} defer_requested={defer} at_us={}",
            crate::timing::host_timestamp_us(std::time::Instant::now()),
        );
    }
    let compute = {
        let (device, local, counters) = (*device, local.clone(), Arc::clone(counters));
        move |execution| {
            let _span = crate::timing::cpu_span(execution);
            let start = std::time::Instant::now();
            let edges = device.edges(&local, shown).map(Arc::new);
            crate::diagnostics::count(&counters.gradient_edge_sets);
            if let Some(edges) = &edges {
                crate::diagnostics::count_by(
                    &counters.gradient_edge_pixels,
                    edges.pixels.len() as u64,
                );
            }
            log::trace!(
                "A gradient draw's CPU share: {:?} pixels in {:?}",
                edges.as_ref().map(|e| e.pixels.len()),
                start.elapsed()
            );
            edges
        }
    };
    let state = if defer {
        let work = Arc::new(super::gpu::Background::<Computed>::default());
        let done = Arc::clone(&work);
        let spawned = std::thread::Builder::new()
            .name("iced_texture_cache gradient share".to_owned())
            .spawn(move || {
                // A panic is the share's failure: the draw is the CPU's
                // raster, as past the limits.
                let edges = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    compute("gradient exact share background")
                }))
                .unwrap_or_else(|_| {
                    log::error!(
                        "A gradient draw's CPU share failed; it is drawn from the CPU's raster"
                    );
                    None
                });
                done.finish((edges, super::refinement()));
                super::wake::notify();
            });
        if spawned.is_ok() {
            State::Computing(work)
        } else {
            // No thread: the closure is gone; the draw keeps the CPU's
            // raster it has.
            log::error!(
                "No thread to compute a gradient draw's CPU share; it is drawn from the CPU's \
                 raster"
            );
            State::Ready(None)
        }
    } else {
        State::Ready(compute("gradient exact share foreground"))
    };
    let shared = match &state {
        State::Ready(edges) => Shared::Ready(edges.clone()),
        State::Computing(work) => Shared::Pending(Arc::clone(work) as Arc<dyn super::gpu::Waited>),
    };
    cache.push(Cached {
        terms: Arc::clone(terms),
        device: *device,
        shown,
        state,
        used: super::gpu::FrameUse::new(frame),
    });
    shared
}

#[cfg(test)]
mod tests;
