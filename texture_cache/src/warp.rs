//! A non-affine warp applied when a cached texture is composited.
//!
//! Affine motion — translate, scale — rides on the `Transformation` the
//! compositor already applies to the destination rectangle. A warp cannot:
//! it is evaluated per destination pixel, as an *inverse* map that answers
//! "which source texel does this pixel show?". The shader runs it; this
//! module is the same arithmetic in Rust, which is what makes it testable
//! and what the software backend approximates.
//!
//! The shape is taken from two reference implementations rather than
//! invented — `KWin`'s magic lamp effects and a published recreation of the
//! macOS original — and two of their properties are what make it read as a
//! suction rather than a squeeze: the content *travels* along the axis
//! toward the anchor, and the neck's shape curve is argued by a row's
//! position along that travel path rather than within the content, so rows
//! enter the neck one after another instead of narrowing all together.

use iced_core::{Point, Rectangle, Transformation, mouse};

/// Collapse at which the stretch is complete.
const STRETCH_END: f32 = 0.4;

/// Collapse at which the squash begins. Well before [`STRETCH_END`], so the
/// two overlap heavily: run end to end they read as two animations rather
/// than one. The references disagree here and these are `GenieWarpMesh`'s,
/// which is the one calibrated against the real effect.
const SQUASH_START: f32 = 0.15;

/// The largest lag the map stays invertible at.
///
/// `Genie::row` is monotonic — and so has an inverse for the shader to run —
/// only while `stretch_power * stretch < e`. Past that it folds over itself,
/// and a fragment shader has no way to report that: the image simply
/// corrupts. So [`GenieShape::stretch_power`] is clamped to this on
/// construction rather than trusted to the caller.
pub const MAX_STRETCH_POWER: f32 = 2.7;

/// The lag `GenieShape::default` uses: `GenieWarpMesh`'s value.
const DEFAULT_STRETCH_POWER: f32 = 2.0;

/// The target width `GenieShape::default` uses.
const DEFAULT_TARGET_WIDTH: f32 = 0.12;

/// The side-curve controls `GenieShape::default` uses: the pair that makes
/// [`bend`] the smoothstep, which is `GenieWarpMesh`'s own side curve.
const DEFAULT_CURVE_IN: f32 = 0.0;
const DEFAULT_CURVE_OUT: f32 = 1.0;

/// How far the corner mask's edge is spread, in device pixels, so it is not
/// a hard staircase.
#[cfg(test)]
const CORNER_FEATHER: f32 = 1.0;

/// A row narrower than this has closed. Dividing by it would turn rounding
/// into a visible streak across the rest of the row.
const CLOSED: f32 = 1e-4;

/// The corner a [`Genie`] collapses into.
///
/// A corner of the *content*, not a point in the window. Callers that think
/// in terms of where a popup was anchored map that onto a corner themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Corner {
    /// The content's top-left corner.
    TopLeft,
    /// The content's top-right corner.
    TopRight,
    /// The content's bottom-left corner.
    BottomLeft,
    /// The content's bottom-right corner.
    BottomRight,
}

impl Corner {
    /// Whether the normalised axes are mirrored to put this corner at the
    /// origin.
    const fn flips(self) -> (bool, bool) {
        match self {
            Self::TopLeft => (false, false),
            Self::TopRight => (true, false),
            Self::BottomLeft => (false, true),
            Self::BottomRight => (true, true),
        }
    }

    /// Where this corner sits in `bounds`: the point a scale about the
    /// corner holds still.
    pub(crate) fn fixed_point(self, bounds: iced_core::Rectangle) -> (f32, f32) {
        let (right, bottom) = match self {
            Self::TopLeft => (false, false),
            Self::TopRight => (true, false),
            Self::BottomLeft => (false, true),
            Self::BottomRight => (true, true),
        };

        (
            if right {
                bounds.x + bounds.width
            } else {
                bounds.x
            },
            if bottom {
                bounds.y + bounds.height
            } else {
                bounds.y
            },
        )
    }
}

/// Everything about a genie except how far along it is.
///
/// A struct rather than a row of arguments: the shape is tuned by eye, and
/// this way another knob costs no signature change anywhere downstream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenieShape {
    /// The corner the content collapses into.
    pub anchor: Corner,
    /// How wide the band it collapses into is, as a fraction of the
    /// content's own width. Clamped to `0..=1`.
    pub target_width: f32,
    /// How sharply a row's travel is delayed by its distance from the
    /// anchor, clamped to `0..=`[`MAX_STRETCH_POWER`].
    ///
    /// The shift is `squash^(1 + stretch_power * stretch * y)`, so the row at
    /// the anchor moves by the whole squash and the row at the far edge
    /// barely moves at all. That is what keeps the wide end of the S on
    /// screen. At `0` every row travels together, the far edge leaves as
    /// fast as the near one, and all that is left to see is the concave half
    /// — an inward arch.
    pub stretch_power: f32,
    /// The side curve's control value at the wide end, clamped to `0..=1`.
    ///
    /// `bend`'s slope there is `3 * curve_in`, so `0` leaves the side
    /// exactly parallel to the travel — a flat run before anything happens —
    /// and raising it bends the side sooner.
    pub curve_in: f32,
    /// The side curve's control value at the neck end, clamped to `0..=1`.
    ///
    /// `bend`'s slope there is `3 * (1 - curve_out)`, so `1` arrives
    /// parallel to the travel and lowering it bends the side later.
    pub curve_out: f32,
}

impl Default for GenieShape {
    fn default() -> Self {
        Self {
            anchor: Corner::TopLeft,
            target_width: DEFAULT_TARGET_WIDTH,
            stretch_power: DEFAULT_STRETCH_POWER,
            curve_in: DEFAULT_CURVE_IN,
            curve_out: DEFAULT_CURVE_OUT,
        }
    }
}

/// A collapse into one corner, in the manner of a window minimising into a
/// dock icon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Genie {
    progress: f32,
    shape: GenieShape,
}

impl Genie {
    pub(crate) fn hash_canonical(&self, hasher: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        crate::node::hash_f32(self.progress, hasher);
        (self.shape.anchor as u8).hash(hasher);
        crate::node::hash_f32(self.shape.target_width, hasher);
        crate::node::hash_f32(self.shape.stretch_power, hasher);
        crate::node::hash_f32(self.shape.curve_in, hasher);
        crate::node::hash_f32(self.shape.curve_out, hasher);
    }

    /// `progress` is `1.0` fully open and `0.0` fully collapsed, clamped to
    /// that range: the map only stays inside the content's own rectangle
    /// while it is, and a curve that overshoots would otherwise tear the
    /// image out of its texture. A non-finite progress is treated as open.
    ///
    /// `shape` is clamped here rather than on the caller's behalf
    /// elsewhere: `target_width` into `0..=1`, and `stretch_power` into
    /// `0..=`[`MAX_STRETCH_POWER`], past which the map would fold over
    /// itself and corrupt the image with nothing to report it. A non-finite
    /// field falls back to its default.
    #[must_use]
    pub fn new(progress: f32, shape: GenieShape) -> Self {
        let progress = if progress.is_finite() {
            progress.clamp(0.0, 1.0)
        } else {
            1.0
        };

        let shape = GenieShape {
            anchor: shape.anchor,
            target_width: if shape.target_width.is_finite() {
                shape.target_width.clamp(0.0, 1.0)
            } else {
                DEFAULT_TARGET_WIDTH
            },
            stretch_power: if shape.stretch_power.is_finite() {
                shape.stretch_power.clamp(0.0, MAX_STRETCH_POWER)
            } else {
                DEFAULT_STRETCH_POWER
            },
            // Inside `0..=1` the Bézier stays inside its own convex hull,
            // which is what keeps the width from exceeding the content's
            // rectangle and being clipped at its edge.
            curve_in: if shape.curve_in.is_finite() {
                shape.curve_in.clamp(0.0, 1.0)
            } else {
                DEFAULT_CURVE_IN
            },
            curve_out: if shape.curve_out.is_finite() {
                shape.curve_out.clamp(0.0, 1.0)
            } else {
                DEFAULT_CURVE_OUT
            },
        };

        Self { progress, shape }
    }

    /// The shape it collapses with, as clamped.
    #[must_use]
    pub const fn shape(self) -> GenieShape {
        self.shape
    }

    /// The width of the band the rows converge on, as a fraction of the
    /// content's own width.
    #[must_use]
    pub const fn target_width(self) -> f32 {
        self.shape.target_width
    }

    /// The clamped progress this genie will actually draw at.
    #[must_use]
    pub const fn progress(self) -> f32 {
        self.progress
    }

    /// The corner it collapses into.
    #[must_use]
    pub const fn anchor(self) -> Corner {
        self.shape.anchor
    }

    /// Whether it is anywhere but fully open, and so has something to draw
    /// differently.
    #[must_use]
    pub fn is_live(self) -> bool {
        self.progress < 1.0
    }

    /// How far from the anchor the last row is drawn, as a fraction of the
    /// content's height: the shape's visible far edge in destination space.
    /// `1.0` until the squash begins, falling to `0.0` when the whole
    /// content has been drawn through the anchor.
    ///
    /// The corner mask measures a pixel's distance to this edge, and the
    /// distance has to be taken here, in the space the pixel is drawn in.
    /// `1 - v` is the same distance in *source* rows, and the squash makes
    /// a source row longer than the destination row that shows it, so a
    /// mask that used it would round the far corners to a radius that
    /// shrinks as the collapse runs.
    ///
    /// The edge is the same for every column, so it is solved once here
    /// rather than per pixel in the shader.
    #[must_use]
    pub fn far_edge(self) -> f32 {
        let (_, s) = self.phases();
        if s <= 0.0 {
            return 1.0;
        }

        // `row` is strictly increasing, `row(0) = s <= 1` and `row(1) > 1`,
        // so a bisection finds the one `y` whose row is the last one.
        let mut lo = 0.0_f32;
        let mut hi = 1.0_f32;
        for _ in 0..40 {
            let mid = f32::midpoint(lo, hi);
            if self.row(mid) < 1.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        f32::midpoint(lo, hi)
    }

    /// How far the stretch and the squash have each run, derived from one
    /// animated progress so a caller has one number to drive.
    pub(crate) fn phases(self) -> (f32, f32) {
        let collapse = 1.0 - self.progress;
        let stretch = (collapse / STRETCH_END).clamp(0.0, 1.0);
        let squash = ((collapse - SQUASH_START) / (1.0 - SQUASH_START)).clamp(0.0, 1.0);

        (stretch, squash)
    }

    /// The axis mirrors that put this genie's anchor at the origin.
    pub(crate) const fn flips(self) -> (bool, bool) {
        self.shape.anchor.flips()
    }

    /// The content's corner radii, given in iced's order, reordered into
    /// anchor space: the space the shader rounds the collapsing shape in,
    /// where the anchor corner is the top-left one.
    ///
    /// The corners keep their radius however far the shape is squeezed: a
    /// rounded corner recorded into the texture is *pixels*, so squeezing a
    /// row to `target_width` would squeeze its corner with it — an 8px
    /// radius at a target of 0.12 is drawn about 1px wide and reads as a
    /// straight cut. The shader rounds in destination space instead, per
    /// row, clamped to half the visible shape so a narrow end becomes a
    /// stadium rather than growing corners bigger than itself.
    pub(crate) fn anchor_corners(self, corners: [f32; 4]) -> [f32; 4] {
        // iced's order, as (right, bottom) pairs.
        const ORDER: [(bool, bool); 4] =
            [(false, false), (true, false), (true, true), (false, true)];
        let index = |corner: (bool, bool)| {
            ORDER
                .iter()
                .position(|&c| c == corner)
                .expect("every corner is in the order")
        };

        let (flip_x, flip_y) = self.flips();
        ORDER.map(|(right, bottom)| corners[index((right != flip_x, bottom != flip_y))])
    }

    /// Where a source point lands, or `None` once it has been drawn through
    /// the anchor. The shader runs [`source`](Self::source) in the other
    /// direction. A layer uses this forward map to place its IME caret.
    ///
    /// Solved by bisection. Lagging each row by its *destination* position
    /// is what keeps the inverse closed-form, and it is the inverse the
    /// shader runs every frame; this direction is implicit as a result.
    #[must_use]
    #[allow(clippy::many_single_char_names)]
    pub fn destination(self, u: f32, v: f32) -> Option<(f32, f32)> {
        // `u`, `v`, `x`, `y`, `k`, `s` are the map's own notation, shared
        // with the spec and the shader. Renaming them here would break that
        // correspondence for no gain.
        let (flip_x, flip_y) = self.flips();
        let (u, v) = (flip(u, flip_x), flip(v, flip_y));
        let (k, _) = self.phases();

        // `row(y)` is strictly increasing, so a bisection converges on the
        // one `y` that shows this row. Below `row(0)` the row has already
        // been drawn through the anchor.
        if v < self.row(0.0) {
            return None;
        }

        let mut lo = 0.0_f32;
        let mut hi = 1.0_f32;
        for _ in 0..40 {
            let mid = f32::midpoint(lo, hi);
            if self.row(mid) < v {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let y = f32::midpoint(lo, hi);

        let w = width(y, k, self.shape);
        if w <= CLOSED {
            return None;
        }

        Some((flip(u * w, flip_x), flip(y, flip_y)))
    }

    /// Which source row the row drawn at `y` shows, before the `0..=1` test.
    ///
    /// The exponent is the lag: `1` at the anchor, rising with distance from
    /// it, so a far row's shift is a high power of a number below one and is
    /// therefore small.
    fn row(self, y: f32) -> f32 {
        let (k, s) = self.phases();

        y + s.powf(1.0 + self.shape.stretch_power * k * y)
    }

    /// Which source point a destination point shows, or `None` where the
    /// collapsed shape does not reach.
    #[must_use]
    #[allow(clippy::many_single_char_names)]
    pub fn source(self, x: f32, y: f32) -> Option<(f32, f32)> {
        let (flip_x, flip_y) = self.flips();
        let (x, y) = (flip(x, flip_x), flip(y, flip_y));
        let (k, s) = self.phases();

        // Fully collapsed, everything has been drawn through the anchor;
        // the one row the arithmetic still admits, at `y = 0`, is a line of
        // no height. The shader makes the same cut.
        if s >= 1.0 {
            return None;
        }

        // The width comes straight from the destination row, which is what
        // keeps the inverse closed-form.
        let w = width(y, k, self.shape);
        if w <= CLOSED {
            return None;
        }

        let u = x / w;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }

        let v = self.row(y);
        if !(0.0..=1.0).contains(&v) {
            return None;
        }

        Some((flip(u, flip_x), flip(v, flip_y)))
    }

    /// Which source point `point` (in destination `bounds` space) shows on the
    /// GPU genie shader, rejecting pixels clipped by `warp.wgsl`'s
    /// destination-space rounded-corner mask (`sample_warp_geometry`).
    ///
    /// Mirrors `warp.wgsl` at the 50% geometric boundary
    /// `(r - dx).hypot(r - dy) <= r`: corner distances `dl`, `dr`, `dt`, `db`
    /// are measured against the live row span `0..w` and visible travel
    /// `0..far` in logical `bounds` units, with each corner radius clamped to
    /// `0.5 * min(w * bounds.width, far * bounds.height)`.
    #[must_use]
    #[allow(clippy::many_single_char_names)]
    pub(crate) fn source_point_with_corners(
        self,
        bounds: Rectangle,
        corners: iced_animate::Corners,
        point: Point,
    ) -> Option<Point> {
        let raw = corners.radii();
        if !self.is_live() {
            return (!crate::geometry::rounds(raw)
                || crate::geometry::point_in_corners(point, bounds, raw))
            .then_some(point);
        }
        if self.progress <= CLOSED || bounds.width <= 0.0 || bounds.height <= 0.0 {
            return None;
        }
        let x = (point.x - bounds.x) / bounds.width;
        let y = (point.y - bounds.y) / bounds.height;
        if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
            return None;
        }
        let (flip_x, flip_y) = self.flips();
        let (px, py) = (flip(x, flip_x), flip(y, flip_y));
        let (k, s) = self.phases();
        if s >= 1.0 {
            return None;
        }
        let w = width(py, k, self.shape);
        if w <= CLOSED {
            return None;
        }
        let u = px / w;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let v = self.row(py);
        if !(0.0..=1.0).contains(&v) {
            return None;
        }

        let clamped = crate::geometry::clamp_corners(bounds.size(), raw);
        if crate::geometry::rounds(clamped) {
            let anchor_x = self.anchor_corners(clamped.map(|[x, _]| x));
            let anchor_y = self.anchor_corners(clamped.map(|[_, y]| y));
            let far = self.far_edge();
            let width_px = w * bounds.width;
            let dl = px * bounds.width;
            let dr = (w - px) * bounds.width;
            let dt = py * bounds.height;
            let db = (far - py) * bounds.height;
            let corner = match (dl <= dr, dt <= db) {
                (true, true) => 0,
                (false, true) => 1,
                (false, false) => 2,
                (true, false) => 3,
            };
            let (corner_x, corner_y) = (anchor_x[corner], anchor_y[corner]);
            let (dx, dy) = (dl.min(dr), dt.min(db));
            if corner_x == corner_y {
                let r = corner_x.min(0.5 * width_px.min(far * bounds.height));
                if r > 0.0 && dx < r && dy < r && (r - dx).hypot(r - dy) > r {
                    return None;
                }
            } else {
                // An ellipse: each radius clamped to half the visible shape
                // along its own axis, as `warp_corner_alpha` does.
                let rx = corner_x.min(0.5 * width_px);
                let ry = corner_y.min(0.5 * far * bounds.height);
                if rx > 0.0
                    && ry > 0.0
                    && dx < rx
                    && dy < ry
                    && ((rx - dx) / rx).hypot((ry - dy) / ry) > 1.0
                {
                    return None;
                }
            }
        }

        Some(Point::new(
            bounds.x + flip(u, flip_x) * bounds.width,
            bounds.y + flip(v, flip_y) * bounds.height,
        ))
    }

    /// Whether destination point `point` (in `bounds` space) survives the GPU
    /// genie shader's destination-space rounded-corner mask (`warp.wgsl`).
    #[must_use]
    pub(crate) fn contains_destination_corners(
        self,
        bounds: Rectangle,
        corners: iced_animate::Corners,
        point: Point,
    ) -> bool {
        self.source_point_with_corners(bounds, corners, point)
            .is_some()
    }

    /// The live row width fraction at normalised anchor-space row `py`,
    /// matching `sample_warp_geometry` in `shader/warp.wgsl`.
    #[must_use]
    pub(crate) fn row_width(self, py: f32) -> f32 {
        let (k, _) = self.phases();
        width(py, k, self.shape)
    }

    /// Conservative source-space bounding rectangle `[x0, y0, x1, y1]` (in
    /// `warp_frame` logical units) covering every source pixel reachable from
    /// destination rectangle `dest_rect` under *either* the exact GPU genie
    /// shader (`shader/warp.wgsl`) or `TinySkia`'s affine fallback
    /// (`scale(progress)` about the anchor corner).
    #[must_use]
    pub(crate) fn inverse_demand_bounds(
        self,
        warp_frame: Rectangle,
        dest_rect: Rectangle,
    ) -> InverseDemand {
        if !self.is_live() {
            let x0 = f64::from(dest_rect.x);
            let y0 = f64::from(dest_rect.y);
            let x1 = x0 + f64::from(dest_rect.width);
            let y1 = y0 + f64::from(dest_rect.height);
            return if [x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
                InverseDemand::Bounds([x0, y0, x1, y1])
            } else {
                InverseDemand::Unbounded
            };
        }
        let (_, s) = self.phases();
        if self.progress <= CLOSED || s >= 1.0 {
            return InverseDemand::Empty;
        }

        // (1) `TinySkia` affine fallback inverse: `scale(1 / progress)` about
        // the anchor corner of `warp_frame`.
        let (fixed_x, fixed_y) = self.shape.anchor.fixed_point(warp_frame);
        let fx = f64::from(fixed_x);
        let fy = f64::from(fixed_y);
        let inv_progress = 1.0 / f64::from(self.progress);
        let dx0 = f64::from(dest_rect.x);
        let dy0 = f64::from(dest_rect.y);
        let dx1 = dx0 + f64::from(dest_rect.width);
        let dy1 = dy0 + f64::from(dest_rect.height);
        let mut x0 = fx + (dx0 - fx) * inv_progress;
        let mut y0 = fy + (dy0 - fy) * inv_progress;
        let mut x1 = fx + (dx1 - fx) * inv_progress;
        let mut y1 = fy + (dy1 - fy) * inv_progress;
        if ![x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
            return InverseDemand::Unbounded;
        }

        // (2) Exact GPU genie inverse (`shader/warp.wgsl:95-183`) over
        // `dest_rect` in `warp_frame` coordinates (where `layer` cancels out).
        if warp_frame.width > 0.0 && warp_frame.height > 0.0 {
            match self.gpu_inverse_demand_bounds(warp_frame, [dx0, dy0, dx1, dy1]) {
                InverseDemand::Empty => {}
                InverseDemand::Unbounded => return InverseDemand::Unbounded,
                InverseDemand::Bounds([gx0, gy0, gx1, gy1]) => {
                    x0 = x0.min(gx0);
                    y0 = y0.min(gy0);
                    x1 = x1.max(gx1);
                    y1 = y1.max(gy1);
                }
            }
        }

        InverseDemand::Bounds([x0, y0, x1, y1])
    }

    /// Exact conservative source-space bounding box of `sample_warp_geometry`
    /// (`shader/warp.wgsl`) over destination rectangle `[dx0, dy0, dx1, dy1]`.
    #[allow(clippy::many_single_char_names)]
    fn gpu_inverse_demand_bounds(
        self,
        warp_frame: Rectangle,
        [dx0, dy0, dx1, dy1]: [f64; 4],
    ) -> InverseDemand {
        let (k, _) = self.phases();
        let wf_x = f64::from(warp_frame.x);
        let wf_y = f64::from(warp_frame.y);
        let wf_w = f64::from(warp_frame.width);
        let wf_h = f64::from(warp_frame.height);
        let nx0 = (dx0 - wf_x) / wf_w;
        let nx1 = (dx1 - wf_x) / wf_w;
        let ny0 = (dy0 - wf_y) / wf_h;
        let ny1 = (dy1 - wf_y) / wf_h;
        let (flip_x, flip_y) = self.flips();
        let (px_min, px_max) = if flip_x {
            (1.0 - nx1, 1.0 - nx0)
        } else {
            (nx0, nx1)
        };
        let (py_min, py_max) = if flip_y {
            (1.0 - ny1, 1.0 - ny0)
        } else {
            (ny0, ny1)
        };

        let k = f64::from(k);
        let target_width = f64::from(self.shape.target_width);
        let curve_in = f64::from(self.shape.curve_in);
        let curve_out = f64::from(self.shape.curve_out);

        // `bend(along)` is monotonically non-decreasing in `along` for all
        // `curve_in, curve_out in [0, 1]`, so `w(py)` is monotonically
        // non-decreasing in `py`.
        let width_at = |py: f64| -> f64 {
            let along = (1.0 - py).clamp(0.0, 1.0);
            let u_along = 1.0 - along;
            let bend = 3.0 * u_along * u_along * along * curve_in
                + 3.0 * u_along * along * along * curve_out
                + along * along * along;
            1.0 - k * bend * (1.0 - target_width)
        };
        let w_min = width_at(py_min);
        let w_max = width_at(py_max);
        if w_max <= f64::from(CLOSED) {
            return InverseDemand::Empty;
        }
        let w_lo = w_min.max(f64::from(CLOSED));
        let w_hi = w_max.max(w_lo);
        let u_min = (px_min / w_lo).min(px_min / w_hi);
        let u_max = (px_max / w_lo).max(px_max / w_hi);

        let Some((v_min, v_max)) = self.gpu_inverse_row_range(py_min, py_max) else {
            return InverseDemand::Empty;
        };
        let (src_u0, src_u1) = if flip_x {
            (1.0 - u_max, 1.0 - u_min)
        } else {
            (u_min, u_max)
        };
        let (src_v0, src_v1) = if flip_y {
            (1.0 - v_max, 1.0 - v_min)
        } else {
            (v_min, v_max)
        };
        let gpu = [
            wf_x + src_u0 * wf_w,
            wf_y + src_v0 * wf_h,
            wf_x + src_u1 * wf_w,
            wf_y + src_v1 * wf_h,
        ];
        if gpu.iter().all(|v| v.is_finite()) {
            InverseDemand::Bounds(gpu)
        } else {
            InverseDemand::Unbounded
        }
    }

    /// Exact range of unconsumed source rows `v(py) = py + s^(1 + a * py)` over
    /// anchor-space rows `[py_min, py_max]`.
    fn gpu_inverse_row_range(self, py_min: f64, py_max: f64) -> Option<(f64, f64)> {
        let (k, s) = self.phases();
        let a = f64::from(self.shape.stretch_power) * f64::from(k);
        let s = f64::from(s);
        let row_at = |py: f64| -> f64 {
            if s <= 0.0 {
                py
            } else {
                py + s.powf(1.0 + a * py)
            }
        };
        let mut v_range: Option<(f64, f64)> = None;
        let mut include_v = |lo: f64, hi: f64| {
            if lo.is_finite() && hi.is_finite() && lo <= hi {
                v_range = Some(match v_range {
                    Some((cur_lo, cur_hi)) => (cur_lo.min(lo), cur_hi.max(hi)),
                    None => (lo, hi),
                });
            }
        };

        // For `py < 0`, `warp.wgsl` discards any pixel with `v >= 0` (`consumed`),
        // so surviving pixels satisfy `v < 0`, and `v` is convex on `(-inf, 0]`
        // when `a > 0 && s > 0`.
        if py_min < 0.0 {
            let neg_hi = py_max.min(0.0);
            if s <= 0.0 || a <= 0.0 {
                let lo = py_min + s;
                if lo < 0.0 {
                    include_v(lo, (neg_hi + s).min(0.0));
                }
            } else {
                let ln_s = s.ln();
                let py_star = (((-1.0 / (a * ln_s)).ln() / ln_s) - 1.0) / a;
                let py_best = if py_star.is_finite() {
                    py_star.clamp(py_min, neg_hi)
                } else {
                    py_min
                };
                let v_min_neg = row_at(py_best);
                if v_min_neg < 0.0 {
                    let v_end = row_at(py_min).max(row_at(neg_hi));
                    include_v(v_min_neg.max(py_min), v_end.min(0.0));
                }
            }
        }
        // For `py >= 0`, `v` is strictly increasing (since `a <= 2.7 < e`).
        if py_max >= 0.0 {
            let pos_lo = py_min.max(0.0);
            include_v(row_at(pos_lo), row_at(py_max));
        }
        v_range
    }

    /// Continuous unconstrained inverse mapping for an active drag capture
    /// that started inside the genie shape and crossed outside its boundary.
    #[must_use]
    #[allow(clippy::many_single_char_names)]
    pub(crate) fn source_clamped(self, x: f32, y: f32) -> Option<(f32, f32)> {
        let (flip_x, flip_y) = self.flips();
        let (x, y) = (flip(x, flip_x), flip(y, flip_y));
        let (k, s) = self.phases();

        if s >= 1.0 {
            return None;
        }

        let far = self.far_edge();
        let y_clamped = y.clamp(0.0, far);
        let w = width(y_clamped, k, self.shape);
        if w <= CLOSED {
            return None;
        }

        let u = x / w;
        let v = if y < 0.0 {
            self.row(0.0) + y
        } else if y > far {
            1.0 + (y - far)
        } else {
            self.row(y)
        };
        let (u, v) = (flip(u, flip_x), flip(v, flip_y));
        (u.is_finite() && v.is_finite()).then_some((u, v))
    }
}

/// Conservative source-space inverse demand box for a [`Warp`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum InverseDemand {
    /// The warp has collapsed and draws nothing.
    Empty,
    /// Non-finite inverse bounds; callers must treat demand as unbounded.
    Unbounded,
    /// `[x0, y0, x1, y1]` in `warp_frame` logical units covering every source
    /// pixel reachable by either the GPU shader or `TinySkia`'s affine fallback.
    Bounds([f64; 4]),
}

/// What a warp is, if it is anything.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Warp {
    /// No warp: the composite is the affine one it has always been.
    #[default]
    None,
    /// A collapse into one corner; see [`Genie`].
    Genie(Genie),
}

impl Warp {
    pub(crate) fn hash_canonical(&self, hasher: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        match self {
            Self::None => 0_u8.hash(hasher),
            Self::Genie(genie) => {
                1_u8.hash(hasher);
                genie.hash_canonical(hasher);
            }
        }
    }
}

/// A composite-tier warp of an already recorded picture. Its content frame
/// is the authored border box, independently of overflow/filter storage
/// and texture windows. It changes sampling, never creates a colour store.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SampleWarp {
    pub(crate) warp: Warp,
    pub(crate) content: Rectangle,
    pub(crate) corners: iced_animate::Corners,
    pub(crate) reader: Option<SampleReader>,
}

impl SampleWarp {
    pub(crate) fn hash_canonical(&self, hasher: &mut impl std::hash::Hasher) {
        use std::hash::Hash;
        self.warp.hash_canonical(hasher);
        crate::node::hash_rect(self.content, hasher);
        crate::node::hash_corners(self.corners, hasher);
        match self.reader {
            Some(reader) => {
                1_u8.hash(hasher);
                crate::node::hash_rect(reader.bounds, hasher);
                crate::node::hash_corners(reader.corners, hasher);
            }
            None => 0_u8.hash(hasher),
        }
    }
}

/// The authored Reader domain before the same outer warp. It is never a
/// second warp or a proxy inferred from the picture's alpha.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SampleReader {
    pub(crate) bounds: Rectangle,
    pub(crate) corners: iced_animate::Corners,
}

#[cfg(feature = "wgpu")]
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ReaderUniform {
    pub(crate) bounds: [f32; 4],
    pub(crate) rows: [f32; 4],
    /// The corners' horizontal radii, in anchor space; the vertical ones
    /// are `radius_y` (equal for a circle).
    pub(crate) radius: [f32; 4],
    pub(crate) radius_y: [f32; 4],
}

/// Shared layout of the legacy composite and run Stage-S warp inputs.
#[cfg(feature = "wgpu")]
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SampleUniform {
    pub(crate) phases: [f32; 4],
    pub(crate) curve: [f32; 4],
    pub(crate) extent: [f32; 4],
    pub(crate) inset_span: [f32; 4],
    /// The corners' horizontal radii, in anchor space; the vertical ones
    /// are `radius_y` (equal for a circle).
    pub(crate) radius: [f32; 4],
    pub(crate) radius_y: [f32; 4],
}

impl Warp {
    /// Whether the warp is doing anything this frame. A warp that is not
    /// live composites exactly as `None` does.
    #[must_use]
    pub fn is_live(self) -> bool {
        match self {
            Self::None => false,
            Self::Genie(genie) => genie.is_live(),
        }
    }

    /// The affine approximation as a transform of `content`, the rectangle
    /// the warp is defined on: a scale about its anchor corner by the
    /// progress, composed *after* whatever transform the content is drawn
    /// under. `None` once the content has closed to nothing, which a scale
    /// of zero cannot express (its inverse is not finite) and which draws
    /// nothing anyway.
    #[must_use]
    pub(crate) fn affine_transform(self, content: Rectangle) -> Option<Transformation> {
        let Some((progress, anchor)) = self.affine_fallback() else {
            return Some(Transformation::IDENTITY);
        };
        if progress <= CLOSED {
            return None;
        }
        let (fixed_x, fixed_y) = anchor.fixed_point(content);
        Some(
            Transformation::translate(fixed_x, fixed_y)
                * Transformation::scale(progress)
                * Transformation::translate(-fixed_x, -fixed_y),
        )
    }

    /// The affine approximation a backend without shaders composites
    /// instead: a scale about the anchor corner, by the same progress. It
    /// loses the neck and keeps the timing, which is the right trade on a
    /// software renderer.
    #[must_use]
    pub(crate) fn affine_fallback(self) -> Option<(f32, Corner)> {
        match self {
            Self::None => None,
            Self::Genie(genie) => Some((genie.progress(), genie.anchor())),
        }
    }

    /// Conservative source-space bounding box covering every source pixel
    /// reachable from `dest_rect` under this warp (both GPU shader and
    /// `TinySkia`'s affine fallback).
    #[must_use]
    pub(crate) fn inverse_demand_bounds(
        self,
        warp_frame: Rectangle,
        dest_rect: Rectangle,
    ) -> InverseDemand {
        match self {
            Self::None => {
                let x0 = f64::from(dest_rect.x);
                let y0 = f64::from(dest_rect.y);
                let x1 = x0 + f64::from(dest_rect.width);
                let y1 = y0 + f64::from(dest_rect.height);
                if [x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
                    InverseDemand::Bounds([x0, y0, x1, y1])
                } else {
                    InverseDemand::Unbounded
                }
            }
            Self::Genie(genie) => genie.inverse_demand_bounds(warp_frame, dest_rect),
        }
    }
}

impl Warp {
    /// Which point of the content a pointer at `point` is over, or `None`
    /// where the warped image does not reach: the inverse of what the
    /// backend draws, so a widget's hit-testing agrees with its pixels.
    ///
    /// `bounds` is the content's rectangle, the one the warp is defined on.
    /// `exact` says the shader is drawing the genie itself, so the inverse
    /// is [`Genie::source`]; otherwise what is drawn is the affine
    /// approximation of [`affine_fallback`](Self::affine_fallback) — on the
    /// software backend, or for content too large for a texture — and its
    /// inverse is a scale about the same anchor.
    pub(crate) fn source_point(
        self,
        exact: bool,
        bounds: Rectangle,
        point: Point,
    ) -> Option<Point> {
        let Self::Genie(genie) = self else {
            return Some(point);
        };
        if !genie.is_live() {
            return Some(point);
        }
        // Fully collapsed there is nothing on screen. The inverse map still
        // admits the one row drawn *at* the anchor, a line of no height
        // that no pixel centre ever lands on; a pointer must not either.
        if genie.progress() <= CLOSED || bounds.width <= 0.0 || bounds.height <= 0.0 {
            return None;
        }

        if exact {
            let x = (point.x - bounds.x) / bounds.width;
            let y = (point.y - bounds.y) / bounds.height;
            if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
                return None;
            }
            let (u, v) = genie.source(x, y)?;
            Some(Point::new(
                bounds.x + u * bounds.width,
                bounds.y + v * bounds.height,
            ))
        } else {
            let (progress, anchor) = self.affine_fallback()?;
            let (fixed_x, fixed_y) = anchor.fixed_point(bounds);
            let source = Point::new(
                fixed_x + (point.x - fixed_x) / progress,
                fixed_y + (point.y - fixed_y) / progress,
            );
            bounds.contains(source).then_some(source)
        }
    }

    /// Unconstrained / clamped inverse warp mapping for an active drag capture
    /// that started inside the warped shape and moved past its boundary.
    pub(crate) fn source_point_unconstrained(
        self,
        exact: bool,
        bounds: Rectangle,
        point: Point,
    ) -> Option<Point> {
        let Self::Genie(genie) = self else {
            return Some(point);
        };
        if !genie.is_live() {
            return Some(point);
        }
        if genie.progress() <= CLOSED || bounds.width <= 0.0 || bounds.height <= 0.0 {
            return None;
        }

        if exact {
            let x = (point.x - bounds.x) / bounds.width;
            let y = (point.y - bounds.y) / bounds.height;
            let (u, v) = genie.source_clamped(x, y)?;
            let mapped = Point::new(bounds.x + u * bounds.width, bounds.y + v * bounds.height);
            (mapped.x.is_finite() && mapped.y.is_finite()).then_some(mapped)
        } else {
            let (progress, anchor) = self.affine_fallback()?;
            let (fixed_x, fixed_y) = anchor.fixed_point(bounds);
            let source = Point::new(
                fixed_x + (point.x - fixed_x) / progress,
                fixed_y + (point.y - fixed_y) / progress,
            );
            (source.x.is_finite() && source.y.is_finite()).then_some(source)
        }
    }

    /// [`source_point`](Self::source_point) applied to a cursor: a cursor
    /// over nothing becomes [`mouse::Cursor::Unavailable`], so collapsed
    /// content is neither clickable nor hovered where it no longer is.
    pub(crate) fn map_cursor(
        self,
        exact: bool,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Cursor {
        let map = |point| self.source_point(exact, bounds, point);
        match cursor {
            mouse::Cursor::Available(point) => {
                map(point).map_or(mouse::Cursor::Unavailable, mouse::Cursor::Available)
            }
            mouse::Cursor::Levitating(point) => {
                map(point).map_or(mouse::Cursor::Unavailable, mouse::Cursor::Levitating)
            }
            mouse::Cursor::Unavailable => mouse::Cursor::Unavailable,
        }
    }

    /// Like [`source_point`](Self::source_point) with `exact = true`, also
    /// applying the GPU genie shader's destination-space rounded-corner mask
    /// (`warp.wgsl`).
    pub(crate) fn source_point_with_corners(
        self,
        bounds: Rectangle,
        corners: iced_animate::Corners,
        point: Point,
    ) -> Option<Point> {
        match self {
            Self::None => {
                let raw = corners.radii();
                (!crate::geometry::rounds(raw)
                    || crate::geometry::point_in_corners(point, bounds, raw))
                .then_some(point)
            }
            Self::Genie(genie) => genie.source_point_with_corners(bounds, corners, point),
        }
    }

    /// [`source_point_with_corners`](Self::source_point_with_corners) applied
    /// to a cursor.
    pub(crate) fn map_cursor_with_corners(
        self,
        bounds: Rectangle,
        corners: iced_animate::Corners,
        cursor: mouse::Cursor,
    ) -> mouse::Cursor {
        let map = |point| self.source_point_with_corners(bounds, corners, point);
        match cursor {
            mouse::Cursor::Available(point) => {
                map(point).map_or(mouse::Cursor::Unavailable, mouse::Cursor::Available)
            }
            mouse::Cursor::Levitating(point) => {
                map(point).map_or(mouse::Cursor::Unavailable, mouse::Cursor::Levitating)
            }
            mouse::Cursor::Unavailable => mouse::Cursor::Unavailable,
        }
    }
}

impl From<Genie> for Warp {
    fn from(genie: Genie) -> Self {
        Self::Genie(genie)
    }
}

/// The width of the row drawn at `y`, stretched by `k`, with `shape`'s
/// target width and side curve.
///
/// `1 - y` is the row's position along the travel path, which is what makes
/// the neck sweep.
fn width(y: f32, k: f32, shape: GenieShape) -> f32 {
    let along = (1.0 - y).clamp(0.0, 1.0);

    1.0 - k * bend(along, shape.curve_in, shape.curve_out) * (1.0 - shape.target_width)
}

/// The side curve: the cubic Bézier through `(0, c_in, c_out, 1)`.
///
/// `GenieWarpMesh` builds each side as a Bézier whose control points sit on
/// its endpoints' cross-axis coordinates, which is this with `c_in = 0` and
/// `c_out = 1` — and that pair is exactly `3t² - 2t³`, the smoothstep. So
/// the default is the reference's own curve, and the two controls open up
/// the shape either side of it: the slope is `3·c_in` at the wide end and
/// `3·(1 - c_out)` at the neck.
fn bend(t: f32, c_in: f32, c_out: f32) -> f32 {
    let u = 1.0 - t;

    3.0 * u * u * t * c_in + 3.0 * u * t * t * c_out + t * t * t
}

/// How much of a pixel survives the corner mask.
///
/// `dl`, `dr`, `dt`, `db` are its distances to the shape's four edges and
/// `r` the corner radius, all in device pixels. Away from a corner this is
/// `1`; inside one it is the coverage of a circle of radius `r` centred `r`
/// in from both edges, feathered over [`CORNER_FEATHER`].
///
/// Measuring from the edges rather than from a rectangle's corners is what
/// lets it follow a shape whose right edge is curved: each row is rounded
/// against its own width.
///
/// The mask that actually runs is `corner_alpha` in `composite.wgsl`; this
/// is its mirror, and exists so the arithmetic can be tested without a GPU.
/// Nothing but the tests calls it, and the two must be kept in step by hand.
#[cfg(test)]
pub(crate) fn corner_alpha(dl: f32, dr: f32, dt: f32, db: f32, r: f32) -> f32 {
    if r <= 0.0 {
        return 1.0;
    }

    let dx = dl.min(dr);
    let dy = dt.min(db);
    if dx >= r || dy >= r {
        return 1.0;
    }

    // Not squared: past 1.8e19 that overflows.
    let reach = (r - dx).hypot(r - dy);

    ((r - reach) / CORNER_FEATHER + 0.5).clamp(0.0, 1.0)
}

/// Mirrors a normalised coordinate when the anchor is on the far side.
fn flip(value: f32, flip: bool) -> f32 {
    if flip { 1.0 - value } else { value }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::Size;

    /// Every progress a test sweeps, including both ends.
    const PROGRESSES: [f32; 7] = [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0];

    /// A shape with the default lag, so a test says only what it is about.
    fn shape(anchor: Corner, target_width: f32) -> GenieShape {
        GenieShape {
            anchor,
            target_width,
            ..GenieShape::default()
        }
    }

    fn grid() -> impl Iterator<Item = (f32, f32)> {
        (0..=10).flat_map(|i| (0..=10).map(move |j| (i as f32 / 10.0, j as f32 / 10.0)))
    }

    #[test]
    fn fully_open_is_the_identity() {
        let genie = Genie::new(1.0, shape(Corner::TopLeft, 0.0));
        for (x, y) in grid() {
            let (u, v) = genie.source(x, y).expect("nothing is clipped when open");
            assert!((u - x).abs() < 1e-6, "u {u} != x {x}");
            assert!((v - y).abs() < 1e-6, "v {v} != y {y}");
        }
    }

    #[test]
    fn the_map_round_trips() {
        // Tested destination-first. The other direction divides by the row
        // width, which magnifies error by `1 / w` and says nothing useful
        // about a row that has closed to a point.
        for t in PROGRESSES {
            let genie = Genie::new(t, shape(Corner::TopLeft, 0.0));
            for (x, y) in grid() {
                let Some((u, v)) = genie.source(x, y) else {
                    continue;
                };
                let (x2, y2) = genie
                    .destination(u, v)
                    .expect("a source the inverse found is drawn somewhere");
                assert!((x2 - x).abs() < 1e-4, "t {t}: x {x} -> {u},{v} -> {x2}");
                assert!((y2 - y).abs() < 1e-4, "t {t}: y {y} -> {u},{v} -> {y2}");
            }
        }
    }

    #[test]
    fn the_map_never_leaves_the_source_rectangle() {
        for t in PROGRESSES {
            let genie = Genie::new(t, shape(Corner::TopLeft, 0.0));
            for (u, v) in grid() {
                // `None` is content drawn through the anchor: consumed, not
                // drawn outside, which is the property under test.
                let Some((x, y)) = genie.destination(u, v) else {
                    continue;
                };
                assert!(
                    (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y),
                    "t {t}: ({u},{v}) left the rectangle at ({x},{y})"
                );
            }
        }
    }

    #[test]
    fn the_neck_sweeps_so_rows_nearer_the_anchor_are_narrower() {
        // The row's width is the destination of its far edge, `u = 1`.
        let genie = Genie::new(0.5, shape(Corner::TopLeft, 0.0));
        let (near, _) = genie.destination(1.0, 0.5).expect("still drawn");
        let (far, _) = genie.destination(1.0, 1.0).expect("still drawn");
        assert!(near < far, "row at 0.5 is {near} wide, row at 1.0 is {far}");
    }

    #[test]
    fn the_side_profile_is_a_wave_not_an_arch() {
        // Flat at both ends, steepest in the middle. An arch is steepest at
        // one end and passes every other test in this module, so this is
        // asserted directly: it is the shape that was shipped and rejected.
        let flat = shape(Corner::TopLeft, 0.0);
        let slope = |a: f32, b: f32| (width(b, 1.0, flat) - width(a, 1.0, flat)).abs() / (b - a);

        let at_anchor = slope(0.0, 0.05);
        let middle = slope(0.475, 0.525);
        let far = slope(0.95, 1.0);

        assert!(
            middle > at_anchor * 4.0,
            "middle {middle} vs anchor {at_anchor}"
        );
        assert!(middle > far * 4.0, "middle {middle} vs far {far}");
    }

    #[test]
    fn the_far_edge_is_where_the_last_row_is_drawn() {
        for t in PROGRESSES {
            let genie = Genie::new(t, shape(Corner::TopLeft, 0.12));
            let far = genie.far_edge();
            assert!((0.0..=1.0).contains(&far), "t {t}: far edge {far}");
            let (_, s) = genie.phases();
            if s <= 0.0 {
                assert!((far - 1.0).abs() < f32::EPSILON, "t {t}: no squash yet");
            } else {
                // The last source row, `v = 1`, is the one drawn there.
                let v = genie.row(far);
                assert!((v - 1.0).abs() < 1e-5, "t {t}: row({far}) = {v}");
            }
            // Nothing is drawn past it.
            assert!(
                genie.source(0.0, (far + 1e-3).min(1.0)).is_none() || far >= 1.0 - 1e-3,
                "t {t}: something is drawn beyond the far edge {far}"
            );
        }
    }

    #[test]
    fn the_far_edge_is_measured_in_destination_rows() {
        // The reviewer's case: a quarter of the way in, a point eight
        // pixels short of the visible far edge is eight pixels short of it,
        // not the five that `1 - v` (in source rows) would say.
        let genie = Genie::new(0.25, GenieShape::default());
        let height = 200.0;
        let far = genie.far_edge();
        let y = far - 8.0 / height;
        let (_, v) = genie.source(0.0, y).expect("still drawn");
        let in_source = (1.0 - v) * height;
        let in_destination = (far - y) * height;
        assert!((in_destination - 8.0).abs() < 1e-3, "{in_destination}");
        assert!(in_source < 6.0, "source rows are longer: {in_source}");
    }

    #[test]
    fn a_pointer_follows_the_shader_on_wgpu() {
        let bounds = Rectangle::new(Point::new(10.0, 20.0), Size::new(100.0, 50.0));
        let open = Warp::Genie(Genie::new(1.0, GenieShape::default()));
        let point = Point::new(60.0, 45.0);
        assert_eq!(open.source_point(true, bounds, point), Some(point));

        // Half way in, the rows past the visible far edge have been drawn
        // through a top-left anchor: nothing is there to click.
        let genie = Genie::new(0.5, GenieShape::default());
        let half = Warp::Genie(genie);
        let far = genie.far_edge();
        assert!(far < 1.0, "the squash has begun by half way");
        assert_eq!(
            half.source_point(true, bounds, Point::new(20.0, 20.0 + (far + 0.01) * 50.0)),
            None
        );
        assert!(
            half.source_point(true, bounds, Point::new(20.0, 20.0 + (far - 0.01) * 50.0))
                .is_some()
        );
        // What is drawn maps back onto the content, exactly as the shader
        // samples it.
        let (u, v) = genie.source(0.1, 0.1).expect("drawn");
        assert_eq!(
            half.source_point(true, bounds, Point::new(20.0, 25.0)),
            Some(Point::new(10.0 + u * 100.0, 20.0 + v * 50.0))
        );
        // Outside the content there is nothing, whatever the map would say.
        assert_eq!(half.source_point(true, bounds, Point::new(5.0, 25.0)), None);
    }

    #[test]
    fn a_pointer_follows_the_affine_fallback_on_tiny_skia() {
        let bounds = Rectangle::new(Point::new(10.0, 20.0), Size::new(100.0, 50.0));
        let half = Warp::Genie(Genie::new(0.5, GenieShape::default()));
        // The software backend scales about the anchor, so the content's
        // centre is drawn a quarter of the way in from the top-left.
        assert_eq!(
            half.source_point(false, bounds, Point::new(35.0, 32.5)),
            Some(Point::new(60.0, 45.0))
        );
        // Where the content used to be, and is no longer drawn.
        assert_eq!(
            half.source_point(false, bounds, Point::new(90.0, 60.0)),
            None
        );
        // The anchor is the content's corner, not a padded one.
        let bottom_right = Warp::Genie(Genie::new(
            0.5,
            GenieShape {
                anchor: Corner::BottomRight,
                ..GenieShape::default()
            },
        ));
        assert_eq!(
            bottom_right.source_point(false, bounds, Point::new(109.0, 69.0)),
            Some(Point::new(108.0, 68.0))
        );
    }

    #[test]
    fn a_collapsed_genie_draws_nothing_not_even_the_anchor_row() {
        // At progress 0 the arithmetic still admits `y = 0`, whose source
        // is the last row: a line of no height that a pixel centre in the
        // texture's padding can land on exactly.
        let gone = Genie::new(0.0, GenieShape::default());
        assert_eq!(gone.source(0.0, 0.0), None);
        assert_eq!(gone.source(0.05, 0.0), None);
    }

    #[test]
    fn the_affine_transform_scales_about_the_contents_anchor() {
        let content = Rectangle::new(Point::new(10.0, 20.0), Size::new(100.0, 50.0));
        let open = Warp::Genie(Genie::new(1.0, GenieShape::default()));
        assert_eq!(
            open.affine_transform(content),
            Some(Transformation::IDENTITY)
        );
        assert_eq!(
            Warp::None.affine_transform(content),
            Some(Transformation::IDENTITY)
        );

        let half = Warp::Genie(Genie::new(
            0.5,
            GenieShape {
                anchor: Corner::BottomRight,
                ..GenieShape::default()
            },
        ));
        let transform = half.affine_transform(content).expect("still drawn");
        // The anchor corner holds still; the opposite corner travels half
        // way towards it.
        let corner = Point::new(110.0, 70.0);
        let far = Point::new(10.0, 20.0);
        assert_eq!(corner * transform, corner);
        assert_eq!(far * transform, Point::new(60.0, 45.0));

        let gone = Warp::Genie(Genie::new(0.0, GenieShape::default()));
        assert_eq!(gone.affine_transform(content), None);
    }

    #[test]
    fn a_collapsed_genie_takes_no_pointer_at_all() {
        let bounds = Rectangle::new(Point::new(0.0, 0.0), Size::new(100.0, 50.0));
        let gone = Warp::Genie(Genie::new(0.0, GenieShape::default()));
        for exact in [true, false] {
            for (x, y) in grid() {
                let point = Point::new(x * 100.0, y * 50.0);
                assert_eq!(
                    gone.map_cursor(exact, bounds, mouse::Cursor::Available(point)),
                    mouse::Cursor::Unavailable,
                    "exact {exact}: {point:?}"
                );
            }
        }
        assert_eq!(
            Warp::None.map_cursor(true, bounds, mouse::Cursor::Available(Point::ORIGIN)),
            mouse::Cursor::Available(Point::ORIGIN)
        );
    }

    #[test]
    fn the_far_edge_lingers_while_the_near_edge_travels() {
        // The wide end of the S has to stay on screen, or all that is left
        // is its concave half and the silhouette reads as an inward arch.
        // Without the per-row lag this row was down to about 0.68 by here.
        let genie = Genie::new(0.5, shape(Corner::TopLeft, 0.12));
        let (far, _) = genie
            .destination(1.0, 1.0)
            .expect("the far edge is still drawn half way through");

        assert!(far > 0.9, "far edge is {far} wide, so the S has left frame");
    }

    #[test]
    // The bound is the point: asserting it is what stops a future edit of
    // `MAX_STRETCH_POWER` from folding the map over itself silently.
    #[allow(clippy::assertions_on_constants)]
    fn the_lag_keeps_the_map_invertible() {
        // `row` folds over itself once stretch_power * stretch reaches `e`,
        // which would corrupt the image rather than fail loudly. The clamp
        // is what keeps a caller on the right side of that.
        assert!(
            MAX_STRETCH_POWER < std::f32::consts::E,
            "MAX_STRETCH_POWER {MAX_STRETCH_POWER} is past the monotonic bound"
        );

        for power in [0.0, 1.0, DEFAULT_STRETCH_POWER, MAX_STRETCH_POWER] {
            for step in 0u8..=20 {
                let genie = Genie::new(
                    f32::from(step) / 20.0,
                    GenieShape {
                        anchor: Corner::TopLeft,
                        target_width: 0.0,
                        stretch_power: power,
                        ..GenieShape::default()
                    },
                );

                let mut previous = f32::NEG_INFINITY;
                for row in 0u8..=20 {
                    let current = genie.row(f32::from(row) / 20.0);
                    assert!(current > previous, "row {row} went backwards at {genie:?}");
                    previous = current;
                }
            }
        }
    }

    #[test]
    fn the_default_bend_is_the_smoothstep_it_replaces() {
        // Generalising the side curve has to be a refactor, not a change of
        // shape: at its defaults the Bézier is the reference's own curve.
        for step in 0u8..=20 {
            let t = f32::from(step) / 20.0;
            let smoothstep = t * t * (3.0 - 2.0 * t);
            let bend = bend(t, DEFAULT_CURVE_IN, DEFAULT_CURVE_OUT);
            assert!(
                (bend - smoothstep).abs() < 1e-6,
                "at {t}: {bend} != {smoothstep}"
            );
        }
    }

    #[test]
    fn the_curve_controls_move_the_ends_they_name() {
        // `curve_in` bends the wide end sooner...
        let flat = bend(0.15, 0.0, DEFAULT_CURVE_OUT);
        let bent = bend(0.15, 0.6, DEFAULT_CURVE_OUT);
        assert!(
            bent > flat,
            "curve_in did not bend the wide end: {bent} vs {flat}"
        );

        // ...and `curve_out` bends the neck end later.
        let arrives_flat = bend(0.85, DEFAULT_CURVE_IN, 1.0);
        let arrives_late = bend(0.85, DEFAULT_CURVE_IN, 0.4);
        assert!(
            arrives_late < arrives_flat,
            "curve_out did not bend the neck end: {arrives_late} vs {arrives_flat}"
        );
    }

    #[test]
    fn the_curve_controls_keep_the_width_inside_the_rectangle() {
        // A Bézier lies inside the convex hull of its control values, so a
        // clamped pair can never widen a row past the content itself. That
        // is what the whole no-inflation design rests on.
        for control in 0u8..=10 {
            let c = f32::from(control) / 10.0;
            for step in 0u8..=20 {
                let t = f32::from(step) / 20.0;
                for (c_in, c_out) in [(c, DEFAULT_CURVE_OUT), (DEFAULT_CURVE_IN, c)] {
                    let b = bend(t, c_in, c_out);
                    assert!(
                        (0.0..=1.0).contains(&b),
                        "bend({t}, {c_in}, {c_out}) = {b} left the unit range"
                    );
                }
            }
        }
    }

    #[test]
    fn a_curve_control_outside_the_unit_range_is_clamped() {
        let over = Genie::new(
            0.5,
            GenieShape {
                curve_in: 4.0,
                curve_out: 9.0,
                ..GenieShape::default()
            },
        );
        assert!((over.shape().curve_in - 1.0).abs() < f32::EPSILON);
        assert!((over.shape().curve_out - 1.0).abs() < f32::EPSILON);

        let under = Genie::new(
            0.5,
            GenieShape {
                curve_in: -2.0,
                curve_out: -2.0,
                ..GenieShape::default()
            },
        );
        assert!(under.shape().curve_in.abs() < f32::EPSILON);
        assert!(under.shape().curve_out.abs() < f32::EPSILON);
    }

    #[test]
    fn a_stretch_power_past_the_bound_is_clamped() {
        let over = Genie::new(
            0.5,
            GenieShape {
                stretch_power: 9.0,
                ..GenieShape::default()
            },
        );
        assert!((over.shape().stretch_power - MAX_STRETCH_POWER).abs() < f32::EPSILON);

        let under = Genie::new(
            0.5,
            GenieShape {
                stretch_power: -4.0,
                ..GenieShape::default()
            },
        );
        assert!(under.shape().stretch_power.abs() < f32::EPSILON);
    }

    #[test]
    fn no_lag_moves_every_row_together() {
        // `stretch_power` of zero is the un-lagged map: one shift for all.
        let genie = Genie::new(
            0.5,
            GenieShape {
                anchor: Corner::TopLeft,
                target_width: 0.0,
                stretch_power: 0.0,
                ..GenieShape::default()
            },
        );
        let (_, squash) = genie.phases();

        for row in 0u8..=10 {
            let y = f32::from(row) / 10.0;
            assert!(
                (genie.row(y) - (y + squash)).abs() < 1e-6,
                "row {y} was lagged"
            );
        }
    }

    #[test]
    fn the_rows_converge_on_a_band_not_a_point() {
        // Fully stretched, the row at the anchor is the target width.
        let band = shape(Corner::TopLeft, 0.25);
        assert!((width(0.0, 1.0, band) - 0.25).abs() < 1e-6);
        // A target width of zero still collapses to a point.
        assert!(width(0.0, 1.0, shape(Corner::TopLeft, 0.0)).abs() < 1e-6);
        // The far row keeps its width whatever the target is.
        assert!((width(1.0, 1.0, band) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn the_phases_overlap_as_researched() {
        // Open: neither phase has started.
        assert_eq!(
            Genie::new(1.0, shape(Corner::TopLeft, 0.0)).phases(),
            (0.0, 0.0)
        );

        // Stretch is complete by collapse 0.4...
        let (stretch, _) = Genie::new(0.6, shape(Corner::TopLeft, 0.0)).phases();
        assert!(
            (stretch - 1.0).abs() < 1e-6,
            "stretch {stretch} != 1 at c = 0.4"
        );

        // ...and squash has not started at collapse 0.15.
        let (_, squash) = Genie::new(0.85, shape(Corner::TopLeft, 0.0)).phases();
        assert!(squash.abs() < 1e-6, "squash {squash} != 0 at c = 0.15");

        // Between the two they run together, which is the whole point.
        let (stretch, squash) = Genie::new(0.7, shape(Corner::TopLeft, 0.0)).phases();
        assert!(
            stretch > 0.0 && stretch < 1.0,
            "stretch {stretch} is not mid-flight"
        );
        assert!(squash > 0.0, "squash {squash} has not started");
    }

    #[test]
    fn a_target_width_outside_the_unit_range_is_clamped() {
        let over = Genie::new(0.5, shape(Corner::TopLeft, 3.0));
        assert!((over.target_width() - 1.0).abs() < f32::EPSILON);

        let under = Genie::new(0.5, shape(Corner::TopLeft, -1.0));
        assert!(under.target_width().abs() < f32::EPSILON);
    }

    #[test]
    fn a_non_finite_field_falls_back_to_its_default() {
        // Not the same thing as clamping. A NaN is not a value out of range,
        // it is the absence of one, and the crate's own default is a better
        // answer to that than either end of the range. Zero in particular
        // would be the wrong guess: it collapses to a point, which is the
        // failure this shape exists to avoid. A caller who wants that still
        // passes `0.0`, which is finite and survives the clamp untouched.
        let width = Genie::new(0.5, shape(Corner::TopLeft, f32::NAN));
        assert!((width.target_width() - DEFAULT_TARGET_WIDTH).abs() < f32::EPSILON);

        let power = Genie::new(
            0.5,
            GenieShape {
                stretch_power: f32::NAN,
                ..GenieShape::default()
            },
        );
        assert!((power.shape().stretch_power - DEFAULT_STRETCH_POWER).abs() < f32::EPSILON);
    }

    #[test]
    fn a_point_outside_the_collapsed_shape_is_clipped() {
        // Half collapsed, the far corner of the destination shows nothing.
        let genie = Genie::new(0.5, shape(Corner::TopLeft, 0.0));
        assert!(genie.source(0.99, 0.99).is_none());
    }

    #[test]
    fn a_collapsed_genie_shows_nothing() {
        let genie = Genie::new(0.0, shape(Corner::TopLeft, 0.0));
        for (x, y) in grid() {
            assert!(genie.source(x, y).is_none(), "({x},{y}) survived collapse");
        }
    }

    #[test]
    fn each_corner_collapses_toward_the_corner_it_names() {
        for (corner, toward) in [
            (Corner::TopLeft, (0.0, 0.0)),
            (Corner::TopRight, (1.0, 0.0)),
            (Corner::BottomLeft, (0.0, 1.0)),
            (Corner::BottomRight, (1.0, 1.0)),
        ] {
            let (x, y) = Genie::new(0.5, shape(corner, 0.0))
                .destination(0.5, 0.5)
                .expect("the centre is still drawn half way");
            let before = (0.5_f32 - toward.0).hypot(0.5 - toward.1);
            let after = (x - toward.0).hypot(y - toward.1);
            assert!(
                after < before,
                "{corner:?}: {after} is no closer than {before}"
            );
        }
    }

    #[test]
    fn the_corners_are_mirror_images() {
        // Sampled well away from the anchor: by half collapsed the squash
        // has carried the nearer rows through it, and a row that is gone
        // has no mirror to compare.
        let (x, y) = Genie::new(0.5, shape(Corner::TopLeft, 0.0))
            .destination(0.7, 0.9)
            .expect("drawn");
        let (mx, my) = Genie::new(0.5, shape(Corner::TopRight, 0.0))
            .destination(0.3, 0.9)
            .expect("drawn");
        assert!(
            (x - (1.0 - mx)).abs() < 1e-6,
            "{x} is not the mirror of {mx}"
        );
        assert!((y - my).abs() < 1e-6, "{y} != {my}");
    }

    #[test]
    fn progress_is_clamped_so_a_bouncy_curve_cannot_expand_it() {
        let over = Genie::new(1.4, shape(Corner::TopLeft, 0.0));
        assert!((over.progress() - 1.0).abs() < f32::EPSILON);
        let under = Genie::new(-0.3, shape(Corner::TopLeft, 0.0));
        assert!(under.progress().abs() < f32::EPSILON);
    }

    #[test]
    fn a_corner_radius_of_zero_masks_nothing() {
        assert!((corner_alpha(0.0, 0.0, 0.0, 0.0, 0.0) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn the_mask_only_touches_the_corners() {
        // Further than the radius from either pair of edges is nowhere near
        // a corner and must be left alone.
        assert!((corner_alpha(40.0, 40.0, 2.0, 400.0, 8.0) - 1.0).abs() < f32::EPSILON);
        assert!((corner_alpha(2.0, 400.0, 40.0, 40.0, 8.0) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn the_masked_corner_is_round() {
        let r = 8.0;

        // The very corner falls outside the circle entirely.
        assert!(corner_alpha(0.0, 500.0, 0.0, 500.0, r) < f32::EPSILON);
        // Its centre is well inside.
        assert!((corner_alpha(r, 500.0, r, 500.0, r) - 1.0).abs() < f32::EPSILON);
        // And a point on the arc is partly covered, which is the curve.
        let on_arc = r - r / 2.0_f32.sqrt();
        let alpha = corner_alpha(on_arc, 500.0, on_arc, 500.0, r);
        assert!((0.2..=0.8).contains(&alpha), "arc coverage was {alpha}");
    }

    #[test]
    fn the_mask_does_not_care_which_corner() {
        // Distances are to the nearest edge on each axis, so all four
        // corners are masked alike.
        let a = corner_alpha(1.0, 90.0, 2.0, 90.0, 8.0);
        let b = corner_alpha(90.0, 1.0, 90.0, 2.0, 8.0);
        assert!((a - b).abs() < f32::EPSILON, "{a} != {b}");
    }

    #[test]
    fn the_corners_follow_the_anchor_into_anchor_space() {
        // iced's order: top-left, top-right, bottom-right, bottom-left.
        let corners = [1.0, 2.0, 3.0, 4.0];
        let anchored = |anchor| Genie::new(0.5, shape(anchor, 0.0)).anchor_corners(corners);

        // The anchor corner is always the first, and the one diagonally
        // opposite it the third.
        assert_eq!(anchored(Corner::TopLeft), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(anchored(Corner::TopRight), [2.0, 1.0, 4.0, 3.0]);
        assert_eq!(anchored(Corner::BottomRight), [3.0, 4.0, 1.0, 2.0]);
        assert_eq!(anchored(Corner::BottomLeft), [4.0, 3.0, 2.0, 1.0]);
    }

    #[test]
    fn a_non_finite_progress_is_treated_as_open() {
        assert!(
            (Genie::new(f32::NAN, shape(Corner::TopLeft, 0.0)).progress() - 1.0).abs()
                < f32::EPSILON
        );
    }

    #[test]
    fn only_a_running_genie_is_live() {
        assert!(!Warp::None.is_live());
        assert!(!Warp::Genie(Genie::new(1.0, shape(Corner::TopLeft, 0.0))).is_live());
        assert!(Warp::Genie(Genie::new(0.4, shape(Corner::TopLeft, 0.0))).is_live());
    }

    #[test]
    fn the_affine_fallback_scales_toward_the_anchor() {
        // Fully open, the fallback is the identity.
        let open = Warp::Genie(Genie::new(1.0, shape(Corner::TopLeft, 0.0)));
        assert_eq!(open.affine_fallback(), Some((1.0, Corner::TopLeft)));

        // Half collapsed, it is a half scale about the same corner.
        let half = Warp::Genie(Genie::new(0.5, shape(Corner::BottomRight, 0.0)));
        assert_eq!(half.affine_fallback(), Some((0.5, Corner::BottomRight)));

        // No warp, nothing to apply.
        assert_eq!(Warp::None.affine_fallback(), None);
    }

    #[test]
    fn a_corner_fixes_its_own_position() {
        let bounds = iced_core::Rectangle {
            x: 10.0,
            y: 20.0,
            width: 100.0,
            height: 50.0,
        };

        assert_eq!(Corner::TopLeft.fixed_point(bounds), (10.0, 20.0));
        assert_eq!(Corner::TopRight.fixed_point(bounds), (110.0, 20.0));
        assert_eq!(Corner::BottomLeft.fixed_point(bounds), (10.0, 70.0));
        assert_eq!(Corner::BottomRight.fixed_point(bounds), (110.0, 70.0));
    }

    #[test]
    fn destination_rounded_genie_reproducer_and_near_far_edge_and_tiny_skia() {
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(200.0, 200.0));
        let radius = iced_core::border::Radius::from(40.0);
        let corners = iced_animate::Corners::from(radius);
        let genie = Genie::new(0.5, GenieShape::default());
        let warp = Warp::Genie(genie);

        // Exact reproducer: (2.5, 2.5) is 100% clipped by `warp.wgsl` even
        // though its source-space image (~20.76, ~83.04) lies deep inside the
        // source-space rounded rect.
        let clipped_corner = Point::new(2.5, 2.5);
        let mapped_unrounded = warp
            .source_point(true, bounds, clipped_corner)
            .expect("unrounded genie reaches (2.5, 2.5)");
        assert!(
            crate::geometry::point_in_rounded_rect(mapped_unrounded, bounds, radius.into()),
            "source-space check falsely accepts (2.5, 2.5) via {mapped_unrounded:?}"
        );
        assert!(
            !genie.contains_destination_corners(bounds, corners, clipped_corner),
            "destination-space GPU genie hit-test must reject clipped corner (2.5, 2.5)"
        );
        assert_eq!(
            warp.source_point_with_corners(bounds, corners, clipped_corner),
            None
        );

        // Visible interior pixel in the neck must hit.
        let interior = Point::new(12.0, 40.0);
        assert!(genie.contains_destination_corners(bounds, corners, interior));
        assert!(
            warp.source_point_with_corners(bounds, corners, interior)
                .is_some()
        );

        // Converse case near the squashed far edge: destination-space corner is
        // visible (`dx = 12, dy = 12, (40-12)*sqrt(2) ≈ 39.6 <= 40`), whereas
        // row squash pushes the source point closer to the bottom edge so
        // source-space `point_in_rounded_rect` falsely rejects it.
        let far_px = genie.far_edge() * bounds.height;
        let near_far_corner = Point::new(12.0, far_px - 12.0);
        let mapped_far = warp
            .source_point(true, bounds, near_far_corner)
            .expect("near-far-corner lies inside genie");
        assert!(
            !crate::geometry::point_in_rounded_rect(mapped_far, bounds, radius.into()),
            "source-space check falsely rejects visible near-far-corner via {mapped_far:?}"
        );
        assert!(
            genie.contains_destination_corners(bounds, corners, near_far_corner),
            "destination-space GPU genie hit-test must accept visible near-far-corner"
        );

        // TinySkia (`exact = false`) keeps the affine scale approximation +
        // source-space rounded rect check.
        let skia_corner = warp
            .source_point(false, bounds, clipped_corner)
            .expect("affine stand-in maps (2.5, 2.5) to (5, 5)");
        assert!(!crate::geometry::point_in_rounded_rect(
            skia_corner,
            bounds,
            radius.into()
        ));
        let skia_inside = warp
            .source_point(false, bounds, Point::new(20.0, 20.0))
            .expect("affine stand-in maps (20, 20) to (40, 40)");
        assert!(crate::geometry::point_in_rounded_rect(
            skia_inside,
            bounds,
            radius.into()
        ));
    }

    #[test]
    fn destination_rounded_genie_matches_shader_across_anchors_and_non_uniform_radii() {
        let offset_bounds = Rectangle::new(Point::new(17.0, 23.0), Size::new(200.0, 160.0));
        let non_uniform = iced_core::border::Radius {
            top_left: 44.0,
            top_right: 26.0,
            bottom_right: 14.0,
            bottom_left: 0.0,
        };
        let clamped = crate::geometry::clamp_radii(offset_bounds.size(), non_uniform.into());
        for anchor in [
            Corner::TopLeft,
            Corner::TopRight,
            Corner::BottomLeft,
            Corner::BottomRight,
        ] {
            let genie = Genie::new(
                0.5,
                GenieShape {
                    anchor,
                    ..GenieShape::default()
                },
            );
            let (flip_x, flip_y) = genie.flips();
            let (stretch, _) = genie.phases();
            let far = genie.far_edge();
            let anchor_radii = genie.anchor_corners(clamped);

            for ix in 0..=40 {
                for iy in 0..=40 {
                    let norm_x = (ix as f32 + 0.5) / 41.0;
                    let norm_y = (iy as f32 + 0.5) / 41.0;
                    let pt = Point::new(
                        offset_bounds.x + norm_x * offset_bounds.width,
                        offset_bounds.y + norm_y * offset_bounds.height,
                    );
                    let got = genie.contains_destination_corners(
                        offset_bounds,
                        iced_animate::Corners::from(non_uniform),
                        pt,
                    );
                    let Some(_) = genie.source(norm_x, norm_y) else {
                        assert!(
                            !got,
                            "anchor {anchor:?} at ({norm_x}, {norm_y}) outside genie"
                        );
                        continue;
                    };
                    let (px, py) = (flip(norm_x, flip_x), flip(norm_y, flip_y));
                    let row_width = width(py, stretch, genie.shape());
                    let width_px = row_width * offset_bounds.width;
                    let dl = px * offset_bounds.width;
                    let dr = (row_width - px) * offset_bounds.width;
                    let dt = py * offset_bounds.height;
                    let db = (far - py) * offset_bounds.height;
                    let corner_r = if dt <= db {
                        if dl <= dr {
                            anchor_radii[0]
                        } else {
                            anchor_radii[1]
                        }
                    } else if dl <= dr {
                        anchor_radii[3]
                    } else {
                        anchor_radii[2]
                    };
                    let radius = corner_r.min(0.5 * width_px.min(far * offset_bounds.height));
                    let alpha = corner_alpha(dl, dr, dt, db, radius);
                    if (alpha - 0.5).abs() > 1e-4 {
                        assert_eq!(
                            got,
                            alpha >= 0.5,
                            "anchor {anchor:?} at ({norm_x}, {norm_y}): got {got}, alpha {alpha}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn inverse_demand_bounds_covers_gpu_shader_and_affine_fallback_across_all_anchors() {
        let warp_frame = Rectangle::new(Point::new(10.0, 20.0), Size::new(8.0, 8.0));
        let dest_rects = [
            Rectangle::new(Point::new(0.0, 0.0), Size::new(32.0, 32.0)),
            Rectangle::new(Point::new(10.0, 20.0), Size::new(8.0, 8.0)),
            Rectangle::new(Point::new(-12.0, -4.0), Size::new(20.0, 20.0)),
            Rectangle::new(Point::new(14.0, 24.0), Size::new(24.0, 24.0)),
        ];
        for anchor in [
            Corner::TopLeft,
            Corner::TopRight,
            Corner::BottomLeft,
            Corner::BottomRight,
        ] {
            // Closed genie produces Empty demand.
            let closed = Genie::new(
                0.0,
                GenieShape {
                    anchor,
                    ..Default::default()
                },
            );
            assert_eq!(
                closed.inverse_demand_bounds(warp_frame, dest_rects[0]),
                InverseDemand::Empty
            );

            for progress in [0.2, 0.5, 0.85, 0.95] {
                let genie = Genie::new(
                    progress,
                    GenieShape {
                        anchor,
                        ..Default::default()
                    },
                );
                let (stretch, squash) = genie.phases();
                let (flip_x, flip_y) = genie.flips();
                let (fx, fy) = anchor.fixed_point(warp_frame);

                for dest in dest_rects {
                    let InverseDemand::Bounds([bx0, by0, bx1, by1]) =
                        genie.inverse_demand_bounds(warp_frame, dest)
                    else {
                        panic!("expected bounded demand for anchor={anchor:?} progress={progress}");
                    };
                    assert!(bx0 <= bx1 && by0 <= by1);

                    // Sample dense grid over `dest` and verify BOTH TinySkia's
                    // affine inverse and every unconsumed GPU shader sample sit
                    // inside `[bx0, bx1] × [by0, by1]`.
                    for iy in 0..=20 {
                        let dy = dest.y + dest.height * (iy as f32 / 20.0);
                        for ix in 0..=20 {
                            let dx = dest.x + dest.width * (ix as f32 / 20.0);

                            // (1) TinySkia affine inverse.
                            let aff_x = f64::from(fx)
                                + (f64::from(dx) - f64::from(fx)) / f64::from(progress);
                            let aff_y = f64::from(fy)
                                + (f64::from(dy) - f64::from(fy)) / f64::from(progress);
                            assert!(
                                aff_x >= bx0 - 1e-4
                                    && aff_x <= bx1 + 1e-4
                                    && aff_y >= by0 - 1e-4
                                    && aff_y <= by1 + 1e-4,
                                "affine miss anchor={anchor:?} progress={progress} ({aff_x}, {aff_y}) outside [{bx0}..{bx1}, {by0}..{by1}]"
                            );

                            // (2) Exact GPU `sample_warp_geometry` inverse.
                            let nx = (dx - warp_frame.x) / warp_frame.width;
                            let ny = (dy - warp_frame.y) / warp_frame.height;
                            let (px, py) = (flip(nx, flip_x), flip(ny, flip_y));
                            let row_w = width(py, stretch, genie.shape());
                            if row_w <= CLOSED {
                                continue;
                            }
                            let src_u = px / row_w;
                            let src_v = if squash <= 0.0 {
                                py
                            } else {
                                py + squash.powf(1.0 + genie.shape().stretch_power * stretch * py)
                            };
                            if !src_v.is_finite() || (py < 0.0 && src_v >= 0.0) {
                                continue;
                            }
                            let src_x = f64::from(warp_frame.x)
                                + f64::from(flip(src_u, flip_x)) * f64::from(warp_frame.width);
                            let src_y = f64::from(warp_frame.y)
                                + f64::from(flip(src_v, flip_y)) * f64::from(warp_frame.height);
                            assert!(
                                src_x >= bx0 - 1e-3
                                    && src_x <= bx1 + 1e-3
                                    && src_y >= by0 - 1e-3
                                    && src_y <= by1 + 1e-3,
                                "gpu miss anchor={anchor:?} progress={progress} dest=({dx},{dy}) src=({src_x},{src_y}) outside [{bx0}..{bx1}, {by0}..{by1}]"
                            );
                        }
                    }
                }
            }
        }
    }
}
