//! Supply layout-based overlays with their owner's projected window position
//! and its native size. Member layers keep layout-space coordinates until
//! they compose their own placement with the parent's full matrix.

use super::{BackfaceVisibility, Matrix3d, Node, Picture, Rectangle, Vector, scene_node};
use crate::clip::ClipPolygon;
use crate::discovery::Announcement;
use crate::renderer::Backend;
use crate::warp::{Genie, Warp};
use iced_animate::transform::Homography;
use iced_animate::transform::scene::Plane;
use iced_core::{
    Layout, Point, layout,
    widget::{Id, Operation, operation::Scrollable},
};
use std::any::Any;
use std::cell::{Cell, RefCell};

#[derive(Clone)]
struct Parent {
    members: Matrix3d,
    clip_map: Matrix3d,
    warps: Vec<WarpStage>,
    rounded_masks: Vec<RoundedMask>,
    clip_path_masks: Vec<ClipPathMask>,
    clip: ClipPolygon,
    viewport: Rectangle,
    preserves: bool,
    member_overlay: bool,
}

thread_local! {
    static PARENT: RefCell<Option<Parent>> = const { RefCell::new(None) };
}

pub(super) fn standalone() -> bool {
    PARENT.with_borrow(Option::is_none)
}

fn inside<T>(parent: Parent, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Parent>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PARENT.set(self.0.take());
        }
    }
    let _restore = Restore(PARENT.replace(Some(parent)));
    f()
}

/// iced's widget and layout trees can have different shapes. An operation
/// with lossless 48-bit preorder indices encoded as exact 24-bit integer
/// `(x, y)` pairs identifies the nodes handed to scrollables and member
/// layers, even when siblings have identical bounds. Scroll offsets depend on
/// sizes, which this traversal keeps unchanged (and verified on lookup).
#[derive(Default)]
struct Branch {
    size: iced_core::Size,
    member: bool,
    scroll: Option<Vector>,
    clip: bool,
}

const INDEX_LO_MASK: usize = (1 << 24) - 1;
const INDEX_MAX_PART: f32 = INDEX_LO_MASK as f32;

fn encode_index(index: usize) -> (f32, f32) {
    (
        (index & INDEX_LO_MASK) as f32,
        ((index >> 24) & INDEX_LO_MASK) as f32,
    )
}

fn decode_index(bounds: Rectangle, branches: &[Branch]) -> Option<usize> {
    if !(bounds.x.is_finite()
        && bounds.y.is_finite()
        && bounds.x >= 0.0
        && bounds.y >= 0.0
        && bounds.x <= INDEX_MAX_PART
        && bounds.y <= INDEX_MAX_PART
        && bounds.x.fract() == 0.0
        && bounds.y.fract() == 0.0)
    {
        return None;
    }
    let lo = bounds.x as usize;
    let hi = bounds.y as usize;
    let index = (hi << 24) | lo;
    branches
        .get(index)
        .is_some_and(|branch| branch.size == bounds.size())
        .then_some(index)
}

fn indexed(layout: Layout<'_>, parent: (f32, f32), branches: &mut Vec<Branch>) -> layout::Node {
    let index = branches.len();
    let size = layout.bounds().size();
    branches.push(Branch {
        size,
        ..Branch::default()
    });
    let coords = encode_index(index);
    let children = layout
        .children()
        .map(|child| indexed(child, coords, branches))
        .collect();
    layout::Node::with_children(size, children).move_to((coords.0 - parent.0, coords.1 - parent.1))
}

struct Branches(Vec<Branch>);

thread_local! {
    static INDEXING: Cell<bool> = const { Cell::new(false) };
    #[cfg(test)]
    pub(crate) static OVERLAY_WALKS: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn indexing() -> bool {
    INDEXING.get()
}

impl Operation for Branches {
    fn traverse(&mut self, walk: &mut dyn FnMut(&mut dyn Operation)) {
        walk(self);
    }

    fn scrollable(
        &mut self,
        _: Option<&Id>,
        bounds: Rectangle,
        _: Rectangle,
        offset: Vector,
        _: &mut dyn Scrollable,
    ) {
        if let Some(index) = decode_index(bounds, &self.0) {
            self.0[index].scroll = Some(-offset);
        }
    }

    fn custom(&mut self, _: Option<&Id>, bounds: Rectangle, state: &mut dyn Any) {
        let Some(index) = decode_index(bounds, &self.0) else {
            return;
        };
        let branch = &mut self.0[index];
        match state.downcast_ref::<Announcement>() {
            Some(Announcement::Layer(_)) => branch.member = true,
            Some(Announcement::Clip) if branch.scroll.is_none() => branch.clip = true,
            _ => {}
        }
    }
}

/// Bit-exact cache key for a GPU [`Genie`] warp carried by a [`Projection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GenieWarpKey {
    progress: u32,
    anchor: u8,
    target_width: u32,
    stretch_power: u32,
    curve_in: u32,
    curve_out: u32,
    frame: [u32; 4],
}

/// Forward GPU genie warp applied in `picture.content` space before the
/// layer's composite transform.
#[derive(Debug, Clone, Copy)]
struct GenieWarp {
    genie: Genie,
    frame: Rectangle,
}

impl GenieWarp {
    fn cache_key(self) -> GenieWarpKey {
        let shape = self.genie.shape();
        GenieWarpKey {
            progress: self.genie.progress().to_bits(),
            anchor: shape.anchor as u8,
            target_width: shape.target_width.to_bits(),
            stretch_power: shape.stretch_power.to_bits(),
            curve_in: shape.curve_in.to_bits(),
            curve_out: shape.curve_out.to_bits(),
            frame: [
                self.frame.x.to_bits(),
                self.frame.y.to_bits(),
                self.frame.width.to_bits(),
                self.frame.height.to_bits(),
            ],
        }
    }

    fn map_point(self, point: Point) -> Option<Point> {
        if self.frame.width <= 0.0 || self.frame.height <= 0.0 {
            return None;
        }
        let u = (point.x - self.frame.x) / self.frame.width;
        let v = (point.y - self.frame.y) / self.frame.height;
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return None;
        }
        let (du, dv) = self.genie.destination(u, v)?;
        let mapped = Point::new(
            self.frame.x + du * self.frame.width,
            self.frame.y + dv * self.frame.height,
        );
        (mapped.x.is_finite() && mapped.y.is_finite()).then_some(mapped)
    }

    fn map_rect(self, rect: Rectangle) -> Option<Rectangle> {
        if self.frame.width <= 0.0 || self.frame.height <= 0.0 {
            return None;
        }
        let clipped = rect.intersection(&self.frame)?;
        let (_, swallowed) = self.genie.phases();
        let (flip_x, from_bottom) = self.genie.flips();
        let mut top = (clipped.y - self.frame.y) / self.frame.height;
        let mut bottom = (clipped.y + clipped.height - self.frame.y) / self.frame.height;
        let swallowed_row = if from_bottom {
            bottom = bottom.min(1.0 - swallowed);
            1.0 - swallowed
        } else {
            top = top.max(swallowed);
            swallowed
        };
        if top > bottom {
            return None;
        }
        let u0 = (clipped.x - self.frame.x) / self.frame.width;
        let u1 = (clipped.x + clipped.width - self.frame.x) / self.frame.width;
        let anchor_corner = (
            if flip_x { 1.0 } else { 0.0 },
            if from_bottom { 1.0 } else { 0.0 },
        );
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut any = false;
        for u in [u0, u1] {
            for row in [top, bottom] {
                let mapped = self.genie.destination(u, row).or_else(|| {
                    (top < bottom && (row - swallowed_row).abs() <= f32::EPSILON)
                        .then_some(anchor_corner)
                });
                if let Some((du, dv)) = mapped {
                    let x = self.frame.x + du * self.frame.width;
                    let y = self.frame.y + dv * self.frame.height;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                    any = true;
                }
            }
        }
        if !any {
            return None;
        }
        let out = Rectangle::new(
            Point::new(min_x, min_y),
            iced_core::Size::new((max_x - min_x).max(0.0), (max_y - min_y).max(0.0)),
        );
        crate::geometry::is_finite(out).then_some(out)
    }
    /// Horizontal visible interval `[left_px, right_px]` surviving `warp.wgsl`'s
    /// destination-space rounded-corner mask on anchor-space row `py`, or `None`
    /// when the row is closed or clipped out.
    #[allow(clippy::many_single_char_names)]
    fn destination_row_span(
        self,
        py: f32,
        anchor_radii: [f32; 4],
        far: f32,
    ) -> Option<(f32, f32, f32)> {
        let w = self.genie.row_width(py);
        if w <= 1e-4 {
            return None;
        }
        let width_px = w * self.frame.width;
        let far_px = far * self.frame.height;
        let dt = py * self.frame.height;
        let db = (far - py) * self.frame.height;
        let max_r = 0.5 * width_px.min(far_px);
        let inset_for = |corner_r: f32, edge_d: f32| -> f32 {
            let r = corner_r.min(max_r);
            if r > 0.0 && edge_d < r {
                let dy = r - edge_d;
                r - (r * r - dy * dy).max(0.0).sqrt()
            } else {
                0.0
            }
        };
        let (r_left, r_right, edge_d) = if dt <= db {
            (anchor_radii[0], anchor_radii[1], dt)
        } else {
            (anchor_radii[3], anchor_radii[2], db)
        };
        let lo = inset_for(r_left, edge_d);
        let hi = width_px - inset_for(r_right, edge_d);
        (hi > lo + 1e-4).then_some((width_px, lo, hi))
    }

    /// Anchor-space source bounds `(u0, u1, py0, py1)` for `rect` inside
    /// `self.frame`, after discarding swallowed rows.
    fn anchor_row_bounds(self, rect: Rectangle) -> Option<(f32, f32, f32, f32)> {
        if self.frame.width <= 0.0 || self.frame.height <= 0.0 {
            return None;
        }
        let clipped = rect.intersection(&self.frame)?;
        let (_, swallowed) = self.genie.phases();
        let (flip_x, from_bottom) = self.genie.flips();
        let nx0 = (clipped.x - self.frame.x) / self.frame.width;
        let nx1 = (clipped.x + clipped.width - self.frame.x) / self.frame.width;
        let ny0 = (clipped.y - self.frame.y) / self.frame.height;
        let ny1 = (clipped.y + clipped.height - self.frame.y) / self.frame.height;
        let (u0, u1) = if flip_x {
            (1.0 - nx1, 1.0 - nx0)
        } else {
            (nx0, nx1)
        };
        let (mut v0, v1) = if from_bottom {
            (1.0 - ny1, 1.0 - ny0)
        } else {
            (ny0, ny1)
        };
        v0 = v0.max(swallowed);
        if v0 > v1 || v1 <= swallowed + 1e-6 {
            return None;
        }
        let row_y = |v: f32| {
            let mut lo = 0.0_f32;
            let mut hi = 1.0_f32;
            let (_, s) = self.genie.phases();
            let (k, _) = self.genie.phases();
            let sp = self.genie.shape().stretch_power;
            for _ in 0..40 {
                let mid = f32::midpoint(lo, hi);
                let val = mid + s.powf(1.0 + sp * k * mid);
                if val < v {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            f32::midpoint(lo, hi)
        };
        Some((u0, u1, row_y(v0), row_y(v1)))
    }

    fn map_rect_with_corners(self, rect: Rectangle, corners: [f32; 4]) -> Option<Rectangle> {
        const SAMPLES: usize = 16;
        if corners == [0.0; 4] {
            return self.map_rect(rect);
        }
        let (u0, u1, py0, py1) = self.anchor_row_bounds(rect)?;
        let anchor_radii = self.genie.anchor_corners(corners);
        let far = self.genie.far_edge();
        let (flip_x, flip_y) = self.genie.flips();
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut any = false;
        let mut sample_row = |py: f32| {
            let Some((width_px, mask_lo, mask_hi)) =
                self.destination_row_span(py, anchor_radii, far)
            else {
                return;
            };
            let lo = (u0 * width_px).max(mask_lo);
            let hi = (u1 * width_px).min(mask_hi);
            if hi <= lo + 1e-4 {
                return;
            }
            let x_lo = lo / self.frame.width;
            let x_hi = hi / self.frame.width;
            let (dx0, dx1) = if flip_x {
                (1.0 - x_hi, 1.0 - x_lo)
            } else {
                (x_lo, x_hi)
            };
            let dy = if flip_y { 1.0 - py } else { py };
            let gx0 = self.frame.x + dx0 * self.frame.width;
            let gx1 = self.frame.x + dx1 * self.frame.width;
            let gy = self.frame.y + dy * self.frame.height;
            min_x = min_x.min(gx0);
            max_x = max_x.max(gx1);
            min_y = min_y.min(gy);
            max_y = max_y.max(gy);
            any = true;
        };
        for i in 0..=SAMPLES {
            let t = i as f32 / SAMPLES as f32;
            sample_row(py0 + (py1 - py0) * t);
        }
        let mid_far = 0.5 * far;
        if mid_far > py0 && mid_far < py1 {
            sample_row(mid_far);
        }
        if !any {
            return None;
        }
        let out = Rectangle::new(
            Point::new(min_x, min_y),
            iced_core::Size::new((max_x - min_x).max(0.0), (max_y - min_y).max(0.0)),
        );
        crate::geometry::is_finite(out).then_some(out)
    }

    fn clamp_destination_point_with_corners(
        self,
        rect: Rectangle,
        corners: [f32; 4],
        target: Option<Point>,
    ) -> Option<Point> {
        const SAMPLES: usize = 32;
        if corners == [0.0; 4] {
            return target;
        }
        if let Some(point) = target {
            let radius = iced_core::border::Radius {
                top_left: corners[0],
                top_right: corners[1],
                bottom_right: corners[2],
                bottom_left: corners[3],
            };
            if self
                .genie
                .contains_destination_corners(self.frame, radius.into(), point)
            {
                return Some(point);
            }
        }
        let (u0, u1, py0, py1) = self.anchor_row_bounds(rect)?;
        let anchor_radii = self.genie.anchor_corners(corners);
        let far = self.genie.far_edge();
        let (flip_x, flip_y) = self.genie.flips();
        let mut best: Option<Point> = None;
        let mut best_score = f64::INFINITY;
        let mut consider = |py: f32| {
            let Some((width_px, mask_lo, mask_hi)) =
                self.destination_row_span(py, anchor_radii, far)
            else {
                return;
            };
            let lo = (u0 * width_px).max(mask_lo);
            let hi = (u1 * width_px).min(mask_hi);
            if hi <= lo + 1e-4 {
                return;
            }
            let (dx0, dx1) = if flip_x {
                (
                    self.frame.x + (1.0 - hi / self.frame.width) * self.frame.width,
                    self.frame.x + (1.0 - lo / self.frame.width) * self.frame.width,
                )
            } else {
                (self.frame.x + lo, self.frame.x + hi)
            };
            let gy = self.frame.y + (if flip_y { 1.0 - py } else { py }) * self.frame.height;
            let cand = match target {
                Some(t) => Point::new(t.x.clamp(dx0, dx1), gy),
                None => Point::new(dx0, gy),
            };
            let score = match target {
                Some(t) => {
                    let dx = f64::from(cand.x) - f64::from(t.x);
                    let dy = f64::from(cand.y) - f64::from(t.y);
                    dx * dx + dy * dy
                }
                None => f64::from(cand.y) * 1e6 + f64::from(cand.x),
            };
            if score < best_score {
                best_score = score;
                best = Some(cand);
            }
        };
        for i in 0..=SAMPLES {
            let t = i as f32 / SAMPLES as f32;
            consider(py0 + (py1 - py0) * t);
        }
        let mid_far = 0.5 * far;
        if mid_far > py0 && mid_far < py1 {
            consider(mid_far);
        }
        best
    }

    /// Searches the genie's surviving destination band for a point whose image
    /// under `after` lies inside `stage_poly` AND every exact mask in
    /// `stage_masks`, returning the closest surviving image to `target` (or
    /// `None` if no point simultaneously survives the genie destination corners,
    /// `stage_poly`, and all masks).
    fn find_joint_destination_point(
        self,
        rect: Rectangle,
        corners: [f32; 4],
        after: Homography,
        stage_poly: &ClipPolygon,
        stage_masks: &[(RoundedMask, Homography, Homography)],
        target: Option<Point>,
    ) -> Option<Point> {
        const ROW_SAMPLES: usize = 32;
        const COL_SAMPLES: usize = 16;
        let (u0, u1, py0, py1) = self.anchor_row_bounds(rect)?;
        let anchor_radii = self.genie.anchor_corners(corners);
        let far = self.genie.far_edge();
        let (flip_x, flip_y) = self.genie.flips();
        let radius = iced_core::border::Radius {
            top_left: corners[0],
            top_right: corners[1],
            bottom_right: corners[2],
            bottom_left: corners[3],
        };
        let mut best: Option<Point> = None;
        let mut best_score = f64::INFINITY;
        let mut test_candidate = |p_genie: Point| {
            if !self
                .genie
                .contains_destination_corners(self.frame, radius.into(), p_genie)
            {
                return;
            }
            let Some(p_after) = after.map_point(p_genie) else {
                return;
            };
            if !stage_poly.contains(p_after) {
                return;
            }
            let masks_ok = stage_masks.iter().all(|&(mask, to_mask, _)| {
                to_mask.map_point(p_after).is_some_and(|pm| {
                    crate::geometry::point_in_rounded_rect(pm, mask.frame, mask.radii)
                })
            });
            if !masks_ok {
                return;
            }
            let score = match target {
                Some(t) => {
                    let dx = f64::from(p_after.x) - f64::from(t.x);
                    let dy = f64::from(p_after.y) - f64::from(t.y);
                    dx * dx + dy * dy
                }
                None => f64::from(p_after.y) * 1e6 + f64::from(p_after.x),
            };
            if score < best_score {
                best_score = score;
                best = Some(p_after);
            }
        };
        let target_genie = target.and_then(|t| after.inverse().and_then(|inv| inv.map_point(t)));
        let mut consider_row = |py: f32| {
            let Some((width_px, mask_lo, mask_hi)) =
                self.destination_row_span(py, anchor_radii, far)
            else {
                return;
            };
            let lo = (u0 * width_px).max(mask_lo);
            let hi = (u1 * width_px).min(mask_hi);
            if hi <= lo + 1e-4 {
                return;
            }
            let (dx0, dx1) = if flip_x {
                (
                    self.frame.x + (1.0 - hi / self.frame.width) * self.frame.width,
                    self.frame.x + (1.0 - lo / self.frame.width) * self.frame.width,
                )
            } else {
                (self.frame.x + lo, self.frame.x + hi)
            };
            let gy = self.frame.y + (if flip_y { 1.0 - py } else { py }) * self.frame.height;
            if let Some(tg) = target_genie {
                test_candidate(Point::new(tg.x.clamp(dx0, dx1), gy));
            }
            for col in 0..=COL_SAMPLES {
                let s = col as f32 / COL_SAMPLES as f32;
                test_candidate(Point::new(dx0 + (dx1 - dx0) * s, gy));
            }
        };
        for i in 0..=ROW_SAMPLES {
            let t = i as f32 / ROW_SAMPLES as f32;
            consider_row(py0 + (py1 - py0) * t);
        }
        let mid_far = 0.5 * far;
        if mid_far > py0 && mid_far < py1 {
            consider_row(mid_far);
        }
        best
    }
}

/// Bit-exact cache key for one [`WarpStage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WarpStageKey {
    genie: GenieWarpKey,
    corners: [u32; 4],
    after: [u32; 9],
}

/// One live GPU genie warp and the projective transform applied after it,
/// taking warped coordinates in `genie.frame` space into the enclosing
/// warp's surface space (or window space for the outermost stage).
#[derive(Debug, Clone, Copy)]
struct WarpStage {
    genie: GenieWarp,
    /// Clamped destination-space corner radii when
    /// `VisualEffects::clips_corners_in_warp_destination` holds; `[0.0; 4]`
    /// otherwise.
    corners: [f32; 4],
    after: Homography,
}

impl WarpStage {
    fn cache_key(self) -> WarpStageKey {
        WarpStageKey {
            genie: self.genie.cache_key(),
            corners: self.corners.map(f32::to_bits),
            after: self.after.to_array().map(f32::to_bits),
        }
    }
}

/// Bit-exact cache key for one source-space [`ClipPathMask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ClipPathMaskKey {
    frame: [u32; 4],
    clip_hash: u64,
    to_mask: [u32; 9],
    warp_depth: usize,
}

/// Source-space CSS `clip-path` mask carried from a layer or ancestor.
///
/// CSS `mask` never suppresses native overlays and is deliberately excluded.
#[derive(Debug, Clone)]
struct ClipPathMask {
    frame: Rectangle,
    clip_path: iced_animate::compositing::ClipPath,
    to_mask: Homography,
    warp_depth: usize,
}

impl ClipPathMask {
    fn cache_key(&self) -> ClipPathMaskKey {
        use std::hash::Hasher as _;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.clip_path.hash_exact(&mut hasher);
        ClipPathMaskKey {
            frame: [
                self.frame.x.to_bits(),
                self.frame.y.to_bits(),
                self.frame.width.to_bits(),
                self.frame.height.to_bits(),
            ],
            clip_hash: hasher.finish(),
            to_mask: self.to_mask.to_array().map(f32::to_bits),
            warp_depth: self.warp_depth,
        }
    }

    /// Whether `rect` (in the coordinate space before `self.to_mask`) intersects
    /// this layer's resolved `clip-path`.
    fn intersects_local_rect(&self, rect: Rectangle) -> bool {
        let Some(mapped) = ClipPolygon::mapped_rect(self.to_mask, rect) else {
            return false;
        };
        let Some(bounds) = polygon_bounds(&mapped) else {
            return false;
        };
        let rel = Rectangle::new(
            Point::new(bounds.x - self.frame.x, bounds.y - self.frame.y),
            bounds.size(),
        );
        self.clip_path
            .resolve(self.frame.size())
            .intersects_rect(rel)
    }
}

/// Bit-exact cache key for one source-space [`RoundedMask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RoundedMaskKey {
    frame: [u32; 4],
    radii: [u32; 4],
    to_mask: [u32; 9],
    warp_depth: usize,
}

/// Source-space rounded-rectangle clip mask carried from a layer or ancestor.
///
/// `warp_depth` counts how many trailing [`WarpStage`]s sit *after* this mask.
#[derive(Debug, Clone, Copy)]
struct RoundedMask {
    frame: Rectangle,
    radii: [f32; 4],
    to_mask: Homography,
    warp_depth: usize,
}

impl RoundedMask {
    fn cache_key(self) -> RoundedMaskKey {
        RoundedMaskKey {
            frame: [
                self.frame.x.to_bits(),
                self.frame.y.to_bits(),
                self.frame.width.to_bits(),
                self.frame.height.to_bits(),
            ],
            radii: self.radii.map(f32::to_bits),
            to_mask: self.to_mask.to_array().map(f32::to_bits),
            warp_depth: self.warp_depth,
        }
    }
}

fn polygon_bounds(polygon: &ClipPolygon) -> Option<Rectangle> {
    let points = polygon.points();
    let first = *points.first()?;
    let (mut min_x, mut min_y) = (first.x, first.y);
    let (mut max_x, mut max_y) = (first.x, first.y);
    for &point in &points[1..] {
        min_x = min_x.min(point.x);
        min_y = min_y.min(point.y);
        max_x = max_x.max(point.x);
        max_y = max_y.max(point.y);
    }
    let out = Rectangle::new(
        Point::new(min_x, min_y),
        iced_core::Size::new((max_x - min_x).max(0.0), (max_y - min_y).max(0.0)),
    );
    crate::geometry::is_finite(out).then_some(out)
}

fn map_point_chain(local: Homography, warps: &[WarpStage], point: Point) -> Option<Point> {
    let mut point = local.map_point(point)?;
    for stage in warps {
        point = stage.genie.map_point(point)?;
        point = stage.after.map_point(point)?;
    }
    Some(point)
}

fn map_rect_chain(local: Homography, warps: &[WarpStage], rect: Rectangle) -> Option<ClipPolygon> {
    let Some((last, init)) = warps.split_last() else {
        return ClipPolygon::mapped_rect(local, rect);
    };
    let mut current = if local == Homography::IDENTITY {
        rect
    } else {
        polygon_bounds(&ClipPolygon::mapped_rect(local, rect)?)?
    };
    for stage in init {
        let warped = stage.genie.map_rect_with_corners(current, stage.corners)?;
        current = if stage.after == Homography::IDENTITY {
            warped
        } else {
            polygon_bounds(&ClipPolygon::mapped_rect(stage.after, warped)?)?
        };
    }
    let warped = last.genie.map_rect_with_corners(current, last.corners)?;
    ClipPolygon::mapped_rect(last.after, warped)
}

/// Corner descriptors `(center, radius, quadrant_box)` for the 4 corners of
/// `frame` with already-clamped `radii`.
fn rounded_corners(frame: Rectangle, radii: [f32; 4]) -> [(Point, f32, [f32; 4]); 4] {
    let x0 = frame.x;
    let y0 = frame.y;
    let x1 = frame.x + frame.width;
    let y1 = frame.y + frame.height;
    let [tl, tr, br, bl] = radii;
    [
        (Point::new(x0 + tl, y0 + tl), tl, [x0, y0, x0 + tl, y0 + tl]),
        (Point::new(x1 - tr, y0 + tr), tr, [x1 - tr, y0, x1, y0 + tr]),
        (Point::new(x1 - br, y1 - br), br, [x1 - br, y1 - br, x1, y1]),
        (Point::new(x0 + bl, y1 - bl), bl, [x0, y1 - bl, x0 + bl, y1]),
    ]
}

/// Whether convex polygon `clipped` (already intersected with `frame`) has
/// positive interior overlap with the rounded rectangle `(frame, radii)`.
fn polygon_intersects_rounded_rect(
    clipped: &ClipPolygon,
    frame: Rectangle,
    radii: [f32; 4],
) -> bool {
    const EPS: f64 = 1e-4;
    if radii == [0.0; 4] {
        return true;
    }
    let pts = clipped.points();
    for (center, radius, [qx0, qy0, qx1, qy1]) in rounded_corners(frame, radii) {
        if radius <= 0.0 {
            continue;
        }
        // `clipped ⊆ frame` is connected and the 4 corner cut-offs are
        // pairwise disjoint, so `clipped` misses the rounded rectangle iff it
        // lies entirely inside one corner square and stays outside (or tangent
        // to) that corner's quarter-circle.
        let in_quadrant = pts.iter().all(|pt| {
            pt.x >= qx0 - 1e-4 && pt.x <= qx1 + 1e-4 && pt.y >= qy0 - 1e-4 && pt.y <= qy1 + 1e-4
        });
        if !in_quadrant {
            continue;
        }
        if clipped.contains(center) {
            return true;
        }
        let nearest = nearest_point_on_polygon(pts, center);
        let dist = (f64::from(nearest.x) - f64::from(center.x))
            .hypot(f64::from(nearest.y) - f64::from(center.y));
        if dist >= f64::from(radius) - EPS {
            return false;
        }
    }
    true
}

/// Builds a convex circumscribed tangent polygon around the rounded rectangle
/// `(frame, radii)` using 16 tangent segments per rounded quarter-arc. Every
/// straight edge is exact and the polygon is strictly a convex superset of the
/// true rounded rectangle, so intersecting it with a clip polygon never
/// falsely rejects a visible pixel.
fn circumscribed_rounded_rect(frame: Rectangle, radii: [f32; 4]) -> Option<ClipPolygon> {
    const ARC_SEGMENTS: usize = 16;
    let radii = crate::geometry::clamp_radii(frame.size(), radii);
    if radii == [0.0; 4] {
        return ClipPolygon::rect(frame);
    }
    let x0 = f64::from(frame.x);
    let y0 = f64::from(frame.y);
    let x1 = x0 + f64::from(frame.width);
    let y1 = y0 + f64::from(frame.height);
    let [tl, tr, br, bl] = radii;
    let delta = std::f64::consts::FRAC_PI_2 / ARC_SEGMENTS as f64;
    let sec_half = 1.0 / (0.5 * delta).cos();
    let corners = [
        (
            x0 + f64::from(tl),
            y0 + f64::from(tl),
            f64::from(tl),
            std::f64::consts::PI,
            Point::new(frame.x, frame.y),
        ),
        (
            x1 - f64::from(tr),
            y0 + f64::from(tr),
            f64::from(tr),
            1.5 * std::f64::consts::PI,
            Point::new(frame.x + frame.width, frame.y),
        ),
        (
            x1 - f64::from(br),
            y1 - f64::from(br),
            f64::from(br),
            0.0,
            Point::new(frame.x + frame.width, frame.y + frame.height),
        ),
        (
            x0 + f64::from(bl),
            y1 - f64::from(bl),
            f64::from(bl),
            std::f64::consts::FRAC_PI_2,
            Point::new(frame.x, frame.y + frame.height),
        ),
    ];
    let mut pts = Vec::with_capacity(4 * ARC_SEGMENTS);
    for (cx, cy, r, start_angle, sharp) in corners {
        if r <= 0.0 {
            pts.push(sharp);
            continue;
        }
        let radius_ext = r * sec_half;
        for step in 0..ARC_SEGMENTS {
            let angle = start_angle + (step as f64 + 0.5) * delta;
            let px = (cx + radius_ext * angle.cos()).clamp(x0, x1) as f32;
            let py = (cy + radius_ext * angle.sin()).clamp(y0, y1) as f32;
            let pt = Point::new(px, py);
            if pts.last().copied() != Some(pt) {
                pts.push(pt);
            }
        }
    }
    if pts.len() >= 2 && pts.first() == pts.last() {
        let _ = pts.pop();
    }
    ClipPolygon::new(&pts)
}

/// Whether `point` lies inside the rounded rectangle `(frame, radii)` with
/// each rounded corner's radius tightened by `shrink` (`0.0` matches
/// [`crate::geometry::point_in_rounded_rect`] exactly).
fn point_in_rounded_rect_margin(
    point: Point,
    frame: Rectangle,
    radii: [f32; 4],
    shrink: f64,
) -> bool {
    if !frame.contains(point) {
        return false;
    }
    let radii = crate::geometry::clamp_radii(frame.size(), radii);
    if radii == [0.0; 4] {
        return true;
    }
    let left = f64::from(point.x) - f64::from(frame.x);
    let top = f64::from(point.y) - f64::from(frame.y);
    let right = f64::from(frame.width) - left;
    let bottom = f64::from(frame.height) - top;
    [(left, top), (right, top), (right, bottom), (left, bottom)]
        .into_iter()
        .zip(radii.map(f64::from))
        .all(|((x, y), r)| {
            if r <= 0.0 {
                return true;
            }
            let limit = (r - shrink.min(r * 0.25)).max(0.0);
            x >= r || y >= r || (r - x).hypot(r - y) <= limit
        })
}

/// Euclidean projection of `point` onto the rounded rectangle `(frame, radii)`
/// with rounded corner radii tightened by `shrink`.
fn project_onto_rounded_rect(
    point: Point,
    frame: Rectangle,
    radii: [f32; 4],
    shrink: f64,
) -> Point {
    let x0 = frame.x;
    let y0 = frame.y;
    let x1 = frame.x + frame.width;
    let y1 = frame.y + frame.height;
    let clamped = Point::new(point.x.clamp(x0, x1), point.y.clamp(y0, y1));
    let radii = crate::geometry::clamp_radii(frame.size(), radii);
    if radii == [0.0; 4] {
        return clamped;
    }
    for (center, radius, [qx0, qy0, qx1, qy1]) in rounded_corners(frame, radii) {
        if radius <= 0.0 {
            continue;
        }
        if !(clamped.x >= qx0 - 1e-4
            && clamped.x <= qx1 + 1e-4
            && clamped.y >= qy0 - 1e-4
            && clamped.y <= qy1 + 1e-4)
        {
            continue;
        }
        let cx = f64::from(center.x);
        let cy = f64::from(center.y);
        let r64 = f64::from(radius);
        let target_r = (r64 - shrink.min(r64 * 0.25)).max(0.0);
        let vx = f64::from(clamped.x) - cx;
        let vy = f64::from(clamped.y) - cy;
        let dist = vx.hypot(vy);
        if dist > target_r && dist > 0.0 {
            let px = (cx + vx / dist * target_r).clamp(f64::from(x0), f64::from(x1)) as f32;
            let py = (cy + vy / dist * target_r).clamp(f64::from(y0), f64::from(y1)) as f32;
            return Point::new(px, py);
        }
    }
    clamped
}

/// Vertex centroid of a convex polygon (strictly interior whenever the polygon
/// has positive area).
fn polygon_centroid(poly: &ClipPolygon) -> Point {
    let pts = poly.points();
    let n = pts.len().max(1) as f64;
    let (sx, sy) = pts.iter().fold((0.0_f64, 0.0_f64), |(ax, ay), p| {
        (ax + f64::from(p.x), ay + f64::from(p.y))
    });
    Point::new((sx / n) as f32, (sy / n) as f32)
}

/// Jointly intersects `visible` with every rounded mask in `masks` (each tuple
/// is `(mask, to_mask, from_mask)` mapping between `visible`'s coordinate space
/// and `mask`'s own coordinate space).
///
/// 1. Intersects `visible` with every mask's circumscribed convex tangent
///    polygon, rejecting disjoint mask pairs immediately.
/// 2. Runs alternating projections (POCS) onto `joint` and the exact rounded
///    boundary of every mask to verify a non-empty joint interior and pull
///    `preferred` into the joint intersection.
/// 3. Returns `Some((joint, anchor))` ONLY when `visible.contains(anchor)` AND
///    `point_in_rounded_rect(to_mask(anchor), mask.frame, mask.radii)` holds
///    for EVERY mask in `masks`.
fn resolve_joint_rounded_masks(
    visible: &ClipPolygon,
    masks: &[(RoundedMask, Homography, Homography)],
    preferred: Option<Point>,
) -> Option<(ClipPolygon, Point)> {
    const POCS_ITERS: usize = 32;
    const FEASIBLE_SHRINK: f64 = 1e-5;
    const ANCHOR_SHRINK: f64 = 1e-6;

    if masks.is_empty() {
        let anchor =
            preferred
                .filter(|p| visible.contains(*p))
                .unwrap_or_else(|| match preferred {
                    Some(t) => nearest_point_on_polygon(visible.points(), t),
                    None => top_left_vertex(visible.points()),
                });
        return Some((visible.clone(), anchor));
    }

    let mut joint = visible.clone();
    for &(mask, to_mask, from_mask) in masks {
        let mask_poly = circumscribed_rounded_rect(mask.frame, mask.radii)?;
        let joint_in_mask = joint.map_homography(to_mask)?;
        let clipped = joint_in_mask.intersect(&mask_poly)?;
        if !polygon_intersects_rounded_rect(&clipped, mask.frame, mask.radii) {
            return None;
        }
        joint = clipped.map_homography(from_mask)?;
    }

    let satisfies_all = |p: Point, margin: f64| -> bool {
        visible.contains(p)
            && masks.iter().all(|&(mask, to_mask, _)| {
                to_mask.map_point(p).is_some_and(|pm| {
                    point_in_rounded_rect_margin(pm, mask.frame, mask.radii, margin)
                })
            })
    };

    let pocs = |start: Point, shrink: f64, verify_margin: f64| -> Option<Point> {
        let mut p = start;
        for _ in 0..POCS_ITERS {
            if !joint.contains(p) {
                p = nearest_point_on_polygon(joint.points(), p);
            }
            let mut moved = false;
            for &(mask, to_mask, from_mask) in masks {
                let pm = to_mask.map_point(p)?;
                if !point_in_rounded_rect_margin(pm, mask.frame, mask.radii, shrink) {
                    let proj = project_onto_rounded_rect(pm, mask.frame, mask.radii, shrink);
                    p = from_mask.map_point(proj)?;
                    moved = true;
                }
            }
            if !moved && satisfies_all(p, verify_margin) {
                return Some(p);
            }
        }
        satisfies_all(p, verify_margin).then_some(p)
    };

    let seed_pref = preferred
        .filter(|p| joint.contains(*p))
        .unwrap_or_else(|| match preferred {
            Some(t) => nearest_point_on_polygon(joint.points(), t),
            None => top_left_vertex(joint.points()),
        });
    if satisfies_all(seed_pref, FEASIBLE_SHRINK) {
        return Some((joint, seed_pref));
    }

    // Prove the exact joint intersection has positive interior (starting from
    // the strictly interior centroid of the narrowed convex envelope).
    let centroid = polygon_centroid(&joint);
    let feasible = pocs(centroid, FEASIBLE_SHRINK, FEASIBLE_SHRINK)?;

    // Pull the preferred target into the verified joint intersection when
    // possible; otherwise fall back to the verified interior point.
    if satisfies_all(seed_pref, 0.0) {
        return Some((joint, seed_pref));
    }
    let anchor = pocs(seed_pref, ANCHOR_SHRINK, 0.0).unwrap_or(feasible);
    satisfies_all(anchor, 0.0).then_some((joint, anchor))
}

/// Bit-exact cache key for a [`Projection`], allowing [`Layer`](crate::Layer)
/// to reuse its projected overlay layout tree across repeated `overlay()` calls
/// without re-running `operate` or cloning `layout::Node`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ProjectionKey {
    map: [u32; 9],
    warps: Vec<WarpStageKey>,
    rounded_masks: Vec<RoundedMaskKey>,
    clip_path_masks: Vec<ClipPathMaskKey>,
    shift: [u32; 2],
    outside: [u32; 2],
    clip: Option<Vec<[u32; 2]>>,
}

pub(super) struct Projection {
    map: Homography,
    warps: Vec<WarpStage>,
    rounded_masks: Vec<RoundedMask>,
    clip_path_masks: Vec<ClipPathMask>,
    clip: Option<ClipPolygon>,
    shift: Vector,
    outside: Point,
}

impl Projection {
    pub(super) fn cache_key(&self) -> ProjectionKey {
        ProjectionKey {
            map: self.map.to_array().map(f32::to_bits),
            warps: self
                .warps
                .iter()
                .copied()
                .map(WarpStage::cache_key)
                .collect(),
            rounded_masks: self
                .rounded_masks
                .iter()
                .copied()
                .map(RoundedMask::cache_key)
                .collect(),
            clip_path_masks: self
                .clip_path_masks
                .iter()
                .map(ClipPathMask::cache_key)
                .collect(),
            shift: [self.shift.x.to_bits(), self.shift.y.to_bits()],
            outside: [self.outside.x.to_bits(), self.outside.y.to_bits()],
            clip: self.clip.as_ref().map(|clip| {
                clip.points()
                    .iter()
                    .map(|p| [p.x.to_bits(), p.y.to_bits()])
                    .collect()
            }),
        }
    }

    fn map_point(&self, point: Point) -> Option<Point> {
        map_point_chain(self.map, &self.warps, point)
    }

    fn mapped_rect(&self, rect: Rectangle) -> Option<ClipPolygon> {
        map_rect_chain(self.map, &self.warps, rect)
    }

    /// Resolves the window-space overlay anchor for a control at `rect`,
    /// returning `None` when completely clipped out by `clip`, any enclosing
    /// CSS `clip-path`, any enclosing source-space [`RoundedMask`], or any GPU
    /// genie destination-space rounded-corner mask.
    fn resolve_anchor(&self, rect: Rectangle, clip: &ClipPolygon) -> Option<Point> {
        if self.warps.is_empty()
            && !self
                .clip_path_masks
                .iter()
                .all(|mask| mask.intersects_local_rect(rect))
        {
            return None;
        }
        let has_warp_corners = self.warps.iter().any(|stage| stage.corners != [0.0; 4]);
        if self.rounded_masks.is_empty()
            && !has_warp_corners
            && (self.warps.is_empty() || self.clip_path_masks.is_empty())
        {
            let at = self.map_point(rect.position());
            // An origin exactly on a clip edge can belong to a control
            // entirely on the other side. Require visible area there.
            if let Some(at) = at
                && clip
                    .half_planes()
                    .iter()
                    .all(|[a, b, c]| a * at.x + b * at.y + c > 1e-4)
            {
                return Some(at);
            }
            let visible = clip.intersect(&self.mapped_rect(rect)?)?;
            return Some(
                at.filter(|at| clip.contains(*at))
                    .unwrap_or_else(|| match at {
                        Some(at) => nearest_point_on_polygon(visible.points(), at),
                        None => top_left_vertex(visible.points()),
                    }),
            );
        }

        // Non-warped path with one or more source-space rounded masks: evaluate
        // the joint intersection of `visible` with EVERY mask simultaneously so
        // nested opposing rounded corners that jointly hide the owner are
        // rejected instead of passing independent single-mask checks.
        if self.warps.is_empty() {
            let visible = clip.intersect(&ClipPolygon::mapped_rect(self.map, rect)?)?;
            let inv_map = self.map.inverse()?;
            let mut masks = Vec::with_capacity(self.rounded_masks.len());
            for &mask in &self.rounded_masks {
                let to_mask = mask.to_mask * inv_map;
                let from_mask = to_mask.inverse()?;
                masks.push((mask, to_mask, from_mask));
            }
            let at = self.map.map_point(rect.position());
            let (_, anchor) = resolve_joint_rounded_masks(&visible, &masks, at)?;
            return Some(anchor);
        }

        self.resolve_anchor_warped(rect, clip)
    }

    fn masks_at_depth(&self, depth: usize) -> Option<Vec<(RoundedMask, Homography, Homography)>> {
        let mut out = Vec::new();
        for &mask in self.rounded_masks.iter().filter(|m| m.warp_depth == depth) {
            out.push((mask, mask.to_mask, mask.to_mask.inverse()?));
        }
        Some(out)
    }

    /// Warped anchor resolution: advances through source-space masks and each
    /// GPU genie stage (including destination-space genie rounded corners),
    /// evaluating all masks at each coordinate space jointly.
    #[allow(clippy::too_many_lines)]
    fn resolve_anchor_warped(&self, rect: Rectangle, clip: &ClipPolygon) -> Option<Point> {
        let total_warps = self.warps.len();
        if !self
            .clip_path_masks
            .iter()
            .filter(|m| m.warp_depth == total_warps)
            .all(|mask| mask.intersects_local_rect(rect))
        {
            return None;
        }
        let mut cur_poly = ClipPolygon::rect(rect)?;
        let mut cur_at = Some(rect.position());

        let source_masks = self.masks_at_depth(total_warps)?;
        if !source_masks.is_empty() {
            let (narrowed, anchor) = resolve_joint_rounded_masks(&cur_poly, &source_masks, cur_at)?;
            cur_poly = narrowed;
            cur_at = Some(anchor);
        }

        let mut cur_rect = if self.map == Homography::IDENTITY {
            polygon_bounds(&cur_poly)?
        } else {
            polygon_bounds(&cur_poly.map_homography(self.map)?)?
        };
        cur_at = cur_at.and_then(|p| self.map.map_point(p));

        for (idx, stage) in self.warps.iter().enumerate() {
            let remaining = total_warps - 1 - idx;
            let warped = stage.genie.map_rect_with_corners(cur_rect, stage.corners)?;
            let mapped_at = cur_at.and_then(|p| stage.genie.map_point(p));
            cur_at = if stage.corners == [0.0; 4] {
                mapped_at
            } else {
                stage
                    .genie
                    .clamp_destination_point_with_corners(cur_rect, stage.corners, mapped_at)
            };
            let mut stage_poly = ClipPolygon::mapped_rect(stage.after, warped)?;
            cur_at = cur_at.and_then(|p| stage.after.map_point(p));

            if remaining == 0 {
                stage_poly = clip.intersect(&stage_poly)?;
            }

            let stage_masks = self.masks_at_depth(remaining)?;
            if !self
                .clip_path_masks
                .iter()
                .filter(|m| m.warp_depth == remaining)
                .all(|mask| {
                    polygon_bounds(&stage_poly)
                        .is_some_and(|stage_rect| mask.intersects_local_rect(stage_rect))
                })
            {
                return None;
            }
            if !stage_masks.is_empty() {
                let (narrowed, anchor) =
                    resolve_joint_rounded_masks(&stage_poly, &stage_masks, cur_at)?;
                stage_poly = narrowed;
                cur_at = Some(anchor);
            } else if remaining == 0 {
                cur_at =
                    Some(cur_at.filter(|at| stage_poly.contains(*at)).unwrap_or_else(
                        || match cur_at {
                            Some(at) => nearest_point_on_polygon(stage_poly.points(), at),
                            None => top_left_vertex(stage_poly.points()),
                        },
                    ));
            }

            if stage.corners != [0.0; 4] {
                let radius = iced_core::border::Radius {
                    top_left: stage.corners[0],
                    top_right: stage.corners[1],
                    bottom_right: stage.corners[2],
                    bottom_left: stage.corners[3],
                };
                let dest_ok = cur_at.is_some_and(|at| {
                    stage
                        .after
                        .inverse()
                        .and_then(|inv| inv.map_point(at))
                        .is_some_and(|p_genie| {
                            stage.genie.genie.contains_destination_corners(
                                stage.genie.frame,
                                radius.into(),
                                p_genie,
                            )
                        })
                });
                if !dest_ok {
                    cur_at = Some(stage.genie.find_joint_destination_point(
                        cur_rect,
                        stage.corners,
                        stage.after,
                        &stage_poly,
                        &stage_masks,
                        cur_at,
                    )?);
                }
            }

            if remaining == 0 {
                return cur_at.filter(|anchor| clip.contains(*anchor));
            }
            cur_rect = polygon_bounds(&stage_poly)?;
        }

        None
    }

    pub(super) fn layout(
        &self,
        layout: Layout<'_>,
        walk: impl FnOnce(Layout<'_>, &mut dyn Operation),
    ) -> layout::Node {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                INDEXING.set(self.0);
            }
        }
        #[cfg(test)]
        OVERLAY_WALKS.with(|walks| walks.set(walks.get() + 1));
        let mut branches = Branches(Vec::new());
        let indices = indexed(layout, (0.0, 0.0), &mut branches.0);
        {
            let _restore = Restore(INDEXING.replace(true));
            walk(Layout::new(&indices), &mut branches);
        }
        self.project(
            layout,
            Point::ORIGIN,
            &mut branches.0.iter(),
            Vector::ZERO,
            self.clip.clone(),
            false,
        )
    }

    fn project(
        &self,
        layout: Layout<'_>,
        parent: Point,
        branches: &mut std::slice::Iter<'_, Branch>,
        mut offset: Vector,
        mut clip: Option<ClipPolygon>,
        member: bool,
    ) -> layout::Node {
        let branch = branches.next().expect("one branch per layout node");
        let member = member || branch.member;
        let bounds = layout.bounds();
        let clipped = |clip: Option<ClipPolygon>, offset: Vector| {
            clip?.intersect(&self.mapped_rect(bounds + self.shift + offset)?)
        };
        if branch.clip {
            clip = clipped(clip, offset);
        }
        // Members enter their own overlay traversal with their original
        // layout and the translation accumulated by the actual containers.
        let position = if member {
            layout.position()
        } else {
            let rect = bounds + self.shift + offset;
            let anchor = clip
                .as_ref()
                .and_then(|clip| self.resolve_anchor(rect, clip));
            anchor.unwrap_or(self.outside) - offset
        };
        if let Some(by) = branch.scroll {
            clip = clipped(clip, offset);
            offset += by;
        }
        let children = layout
            .children()
            .map(|child| self.project(child, position, branches, offset, clip.clone(), member))
            .collect();
        let relative = position - parent;
        layout::Node::with_children(bounds.size(), children).move_to((relative.x, relative.y))
    }
}

/// Nearest point on the boundary of convex polygon `points` to `target`.
///
/// Used to clamp a partially clipped overlay anchor continuously onto the
/// visible polygon edge instead of jumping to an arbitrary Sutherland–Hodgman
/// vertex.
fn nearest_point_on_polygon(points: &[Point], target: Point) -> Point {
    let tx = f64::from(target.x);
    let ty = f64::from(target.y);
    let mut best = points[0];
    let mut best_d2 = f64::INFINITY;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        let (ax, ay) = (f64::from(a.x), f64::from(a.y));
        let (dx, dy) = (f64::from(b.x) - ax, f64::from(b.y) - ay);
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 0.0 {
            (((tx - ax) * dx + (ty - ay) * dy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = ax + dx * t;
        let py = ay + dy * t;
        let d2 = (tx - px) * (tx - px) + (ty - py) * (ty - py);
        if d2 < best_d2 {
            best_d2 = d2;
            best = Point::new(px as f32, py as f32);
        }
    }
    best
}

/// Deterministic top-leftmost vertex fallback when the original logical anchor
/// lies behind the eye plane under perspective.
fn top_left_vertex(points: &[Point]) -> Point {
    points
        .iter()
        .copied()
        .min_by(|a, b| a.y.total_cmp(&b.y).then_with(|| a.x.total_cmp(&b.x)))
        .unwrap_or(Point::ORIGIN)
}

struct EnteredParent {
    to_window: Matrix3d,
    warps: Vec<WarpStage>,
    rounded_masks: Vec<RoundedMask>,
    clip_path_masks: Vec<ClipPathMask>,
    clip: ClipPolygon,
    viewport: Rectangle,
}

fn enter_parent(
    parent: Option<&Parent>,
    node: &Node,
    viewport: Rectangle,
    translation: Vector,
) -> Option<EnteredParent> {
    let shift = |v: Vector| Matrix3d::with_translation(v.x, v.y, 0.0);
    let (to_window, warps, rounded_masks, clip_path_masks, clip, viewport) = if let Some(p) = parent
    {
        let mut clip = p.clip.clone();
        if let Some(rect) = node.attachment.get().clip {
            clip = clip.intersect(&map_rect_chain(p.clip_map.flatten(), &p.warps, rect)?)?;
        }
        (
            p.members * shift(translation),
            p.warps.clone(),
            p.rounded_masks.clone(),
            p.clip_path_masks.clone(),
            clip,
            p.viewport,
        )
    } else {
        (
            shift(translation),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            ClipPolygon::rect(viewport)?,
            viewport,
        )
    };
    // A fixed-layout Pager already includes the carried slide in iced's translation.
    let to_window = to_window * shift(-node.lifecycle_state.carried.get());
    Some(EnteredParent {
        to_window,
        warps,
        rounded_masks,
        clip_path_masks,
        clip,
        viewport,
    })
}

#[allow(clippy::too_many_lines)]
pub(super) fn place<T>(
    picture: &Picture,
    node: &Node,
    viewport: Rectangle,
    translation: Vector,
    scale: f32,
    backend: Backend,
    content: impl FnOnce(&Projection, &Rectangle) -> Option<T>,
) -> Option<T> {
    if picture.hidden {
        return None;
    }
    let parent = PARENT.with_borrow(Clone::clone);
    let EnteredParent {
        to_window,
        warps: parent_warps,
        rounded_masks: parent_masks,
        clip_path_masks: parent_clip_paths,
        mut clip,
        viewport,
    } = enter_parent(parent.as_ref(), node, viewport, translation)?;
    let base_transform = to_window * picture.composite.transform.to_matrix();
    let warp = picture.composite.warp.affine_transform(picture.content)?;
    let affine_transform = base_transform * scene_node::matrix_of(warp);
    let genie = match picture.composite.warp {
        Warp::Genie(genie) if backend == Backend::Wgpu && genie.is_live() => Some(GenieWarp {
            genie,
            frame: picture.content,
        }),
        _ => None,
    };
    // Overlay placement treats each corner as a circle of its larger radius:
    // that circle cuts at least what the ellipse cuts (each `(r - d) / r`
    // grows with `r`), so a point kept here is inside the drawn shape.
    let clamped_corners =
        crate::geometry::clamp_corners(picture.content.size(), picture.composite.corners.radii())
            .map(|[x, y]| x.max(y));
    let has_corners = clamped_corners != [0.0; 4];
    let destination_warp_corners = genie.is_some()
        && has_corners
        && picture.effects.clips_corners_in_warp_destination(backend);
    let warp_corners = if destination_warp_corners {
        clamped_corners
    } else {
        [0.0; 4]
    };
    let (transform, plane_bounds) = if let Some(genie) = genie {
        (
            base_transform,
            genie.map_rect_with_corners(picture.content, warp_corners)?,
        )
    } else {
        (affine_transform, picture.content)
    };
    let (local_map, projection_warps) = if let Some(genie) = genie {
        let mut warps = Vec::with_capacity(parent_warps.len() + 1);
        warps.push(WarpStage {
            genie,
            corners: warp_corners,
            after: base_transform.flatten(),
        });
        warps.extend_from_slice(&parent_warps);
        (Homography::IDENTITY, warps)
    } else {
        (affine_transform.flatten(), parent_warps.clone())
    };
    let mut projection_masks: Vec<RoundedMask> = parent_masks
        .iter()
        .copied()
        .map(|mut mask| {
            if genie.is_none() && mask.warp_depth == parent_warps.len() {
                mask.to_mask = mask.to_mask * local_map;
            }
            mask
        })
        .collect();
    if has_corners && !destination_warp_corners {
        projection_masks.push(RoundedMask {
            frame: picture.content,
            radii: clamped_corners,
            to_mask: Homography::IDENTITY,
            warp_depth: projection_warps.len(),
        });
    }
    let mut projection_clip_paths: Vec<ClipPathMask> = parent_clip_paths
        .iter()
        .cloned()
        .map(|mut mask| {
            if genie.is_none() && mask.warp_depth == parent_warps.len() {
                mask.to_mask = mask.to_mask * local_map;
            }
            mask
        })
        .collect();
    if picture.effects.has_clip_path() {
        projection_clip_paths.push(ClipPathMask {
            frame: picture.geometry.content_bounds,
            clip_path: picture.effects.clip_path.clone(),
            to_mask: Homography::IDENTITY,
            warp_depth: projection_warps.len(),
        });
    }
    let plane = Plane {
        transform,
        bounds: plane_bounds,
        backface: if picture.preserves || parent.is_some_and(|p| p.preserves) {
            picture.backface
        } else {
            BackfaceVisibility::Visible
        },
    };
    let shown = plane
        .draws(scale)
        .then(|| {
            clip.intersect(&map_rect_chain(
                local_map,
                &projection_warps,
                picture.content,
            )?)
        })
        .flatten();
    if picture.crop.is_some() {
        clip = shown.clone()?;
    }
    // A member may overflow an offscreen layer or turn back into view in
    // a preserving context. Traverse those members even if the parent's
    // own plane has no visible area.
    if shown.is_none() && node.members.borrow().is_empty() {
        return None;
    }
    let projection = Projection {
        map: local_map,
        warps: projection_warps.clone(),
        rounded_masks: projection_masks,
        clip_path_masks: projection_clip_paths,
        clip: shown.as_ref().map(|_| clip.clone()),
        shift: picture.geometry.content_bounds.position() - picture.layout_origin,
        outside: viewport.position()
            - Vector::new(
                viewport.width + plane.bounds.width + 1.0,
                viewport.height + plane.bounds.height + 1.0,
            ),
    };
    let (members, child_warps) = if genie.is_some() && picture.grouped {
        // A live GPU genie renders its members into its own unwarped group
        // surface first, then applies its genie shader and outer transforms.
        (scene_node::flattening(Matrix3d::IDENTITY), projection_warps)
    } else if picture.grouped {
        // A group draws its members into its own surface before placing it.
        (scene_node::flattening(affine_transform), parent_warps)
    } else {
        (to_window * picture.children, parent_warps)
    };
    let mut child_masks = parent_masks;
    if has_corners && !destination_warp_corners {
        if genie.is_some() && picture.grouped {
            child_masks.push(RoundedMask {
                frame: picture.content,
                radii: clamped_corners,
                to_mask: Homography::IDENTITY,
                warp_depth: child_warps.len(),
            });
        } else if let Some(inv) = affine_transform.flatten().inverse() {
            child_masks.push(RoundedMask {
                frame: picture.content,
                radii: clamped_corners,
                to_mask: inv,
                warp_depth: child_warps.len(),
            });
        }
    }
    let mut child_clip_paths = parent_clip_paths;
    if picture.effects.has_clip_path() {
        if genie.is_some() && picture.grouped {
            child_clip_paths.push(ClipPathMask {
                frame: picture.geometry.content_bounds,
                clip_path: picture.effects.clip_path.clone(),
                to_mask: Homography::IDENTITY,
                warp_depth: child_warps.len(),
            });
        } else if let Some(inv) = affine_transform.flatten().inverse() {
            child_clip_paths.push(ClipPathMask {
                frame: picture.geometry.content_bounds,
                clip_path: picture.effects.clip_path.clone(),
                to_mask: inv,
                warp_depth: child_warps.len(),
            });
        }
    }
    let parent = Parent {
        members: members * picture.perspective.unwrap_or(Matrix3d::IDENTITY),
        clip_map: members,
        warps: child_warps,
        rounded_masks: child_masks,
        clip_path_masks: child_clip_paths,
        clip,
        viewport,
        preserves: picture.preserves,
        member_overlay: false,
    };
    let overlay = inside(parent, || {
        let overlay = content(&projection, &viewport)?;
        let visible_member = PARENT.with_borrow(|p| p.as_ref().is_some_and(|p| p.member_overlay));
        (shown.is_some() || visible_member).then_some(overlay)
    })?;
    PARENT.with_borrow_mut(|p| {
        if let Some(p) = p {
            p.member_overlay = true;
        }
    });
    Some(overlay)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::Size;

    #[test]
    fn index_encoding_is_lossless_past_24_bits_and_rejects_shifted_bounds() {
        let large = (1usize << 24) + 12_345;
        let (x, y) = encode_index(large);
        assert_eq!(x.fract(), 0.0);
        assert_eq!(y.fract(), 0.0);
        assert_eq!(((y as usize) << 24) | (x as usize), large);

        let branches = vec![
            Branch {
                size: Size::new(50.0, 20.0),
                ..Branch::default()
            },
            Branch {
                size: Size::new(80.0, 30.0),
                ..Branch::default()
            },
        ];
        // Exact match succeeds.
        assert_eq!(
            decode_index(
                Rectangle::new(Point::new(1.0, 0.0), Size::new(80.0, 30.0)),
                &branches
            ),
            Some(1)
        );
        // Fractional shift or mismatched size is rejected.
        assert_eq!(
            decode_index(
                Rectangle::new(Point::new(1.5, 0.0), Size::new(80.0, 30.0)),
                &branches
            ),
            None
        );
        assert_eq!(
            decode_index(
                Rectangle::new(Point::new(1.0, 0.0), Size::new(99.0, 30.0)),
                &branches
            ),
            None
        );
    }

    #[test]
    fn partially_clipped_anchor_clamps_to_nearest_polygon_point() {
        // Visible clipped rectangle [50..150, 0..20] in arbitrary vertex order
        // (starting at bottom-right so `points[0]` would have jumped!).
        let poly = [
            Point::new(150.0, 20.0),
            Point::new(50.0, 20.0),
            Point::new(50.0, 0.0),
            Point::new(150.0, 0.0),
        ];
        // Logical top-left scrolled 10px above the top clip edge.
        let clamped = nearest_point_on_polygon(&poly, Point::new(50.0, -10.0));
        assert_eq!(clamped, Point::new(50.0, 0.0));

        // Logical top-left clipped on the left edge.
        let clamped_left = nearest_point_on_polygon(&poly, Point::new(20.0, 12.0));
        assert_eq!(clamped_left, Point::new(50.0, 12.0));

        // Deterministic fallback when logical anchor is behind the eye.
        assert_eq!(top_left_vertex(&poly), Point::new(50.0, 0.0));
    }

    #[test]
    fn genie_overlay_follows_gpu_forward_map_on_wgpu_and_affine_standin_on_tiny_skia() {
        use crate::filter::FilterQuality;
        use crate::geometry::CompositeGeometry;
        use crate::node::VisualEffects;
        use crate::record::Composite;
        use crate::texture_cache::TextureCache;
        use crate::warp::GenieShape;
        use iced_animate::transform::Transform;

        let layer_rect = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let viewport = Rectangle::new(Point::ORIGIN, Size::new(400.0, 400.0));
        let control_size = Size::new(40.0, 24.0);
        let control_node = layout::Node::new(control_size).move_to((10.0, 60.0));
        let root_node = layout::Node::with_children(layer_rect.size(), vec![control_node]);

        let make_picture = |progress: f32, translate: Vector| {
            let warp = Warp::Genie(Genie::new(progress, GenieShape::default()));
            let transform = Matrix3d::with_translation(translate.x, translate.y, 0.0);
            Picture {
                layout_origin: layer_rect.position(),
                geometry: CompositeGeometry {
                    physical: Size::new(100, 100),
                    texture_scale: 1.0,
                    cache_bounds: layer_rect,
                    content_bounds: layer_rect,
                    inset_x: 0.0,
                    inset_y: 0.0,
                },
                content: layer_rect,
                crop: None,
                composite: Composite::new(FilterQuality::Bilinear)
                    .transform(Transform::from(transform))
                    .warp(warp),
                children: transform,
                perspective: None,
                preserves: false,
                grouped: true,
                backface: BackfaceVisibility::Visible,
                hidden: false,
                grown_from: None,
                effects: VisualEffects {
                    warp,
                    ..VisualEffects::default()
                },
            }
        };

        let project_for = |progress: f32, translate: Vector, backend: Backend| {
            let picture = make_picture(progress, translate);
            let node = Node::new(TextureCache::new());
            place(
                &picture,
                &node,
                viewport,
                Vector::ZERO,
                1.0,
                backend,
                |projection, _| {
                    let projected = projection.layout(Layout::new(&root_node), |_, _| {});
                    let child = Layout::new(&projected)
                        .children()
                        .next()
                        .expect("control child")
                        .bounds();
                    Some((child, projection.cache_key()))
                },
            )
            .expect("genie overlay should be visible at progress 0.8")
        };

        // Wgpu: follows Genie::destination (~(8.38, 58.89)) and keeps native popup size.
        let (wgpu_bounds, wgpu_key) = project_for(0.8, Vector::ZERO, Backend::Wgpu);
        assert!(
            (wgpu_bounds.x - 8.38).abs() < 0.05 && (wgpu_bounds.y - 58.89).abs() < 0.05,
            "expected wgpu genie anchor near (8.38, 58.89), got ({}, {})",
            wgpu_bounds.x,
            wgpu_bounds.y
        );
        assert_eq!(wgpu_bounds.size(), control_size);

        // TinySkia: matches the software uniform-scale affine stand-in (8.0, 48.0).
        let (skia_bounds, skia_key) = project_for(0.8, Vector::ZERO, Backend::TinySkia);
        assert!(
            (skia_bounds.x - 8.0).abs() < 1e-4 && (skia_bounds.y - 48.0).abs() < 1e-4,
            "expected tiny-skia affine anchor at (8.0, 48.0), got ({}, {})",
            skia_bounds.x,
            skia_bounds.y
        );
        assert_eq!(skia_bounds.size(), control_size);

        // Cache keys distinguish backends and genie progress.
        assert_ne!(wgpu_key, skia_key);
        let (_, wgpu_key_half) = project_for(0.5, Vector::ZERO, Backend::Wgpu);
        assert_ne!(wgpu_key, wgpu_key_half);

        // Outer layer translation composes after the GPU genie forward map.
        let (wgpu_shifted, _) = project_for(0.8, Vector::new(30.0, 50.0), Backend::Wgpu);
        assert!(
            (wgpu_shifted.x - 38.38).abs() < 0.05 && (wgpu_shifted.y - 108.89).abs() < 0.05,
            "expected shifted wgpu genie anchor near (38.38, 108.89), got ({}, {})",
            wgpu_shifted.x,
            wgpu_shifted.y
        );
        assert_eq!(wgpu_shifted.size(), control_size);
    }

    fn test_picture(rect: Rectangle, warp: Warp, transform: Matrix3d, grouped: bool) -> Picture {
        use crate::filter::FilterQuality;
        use crate::geometry::CompositeGeometry;
        use crate::node::VisualEffects;
        use crate::record::Composite;
        use iced_animate::transform::Transform;

        Picture {
            layout_origin: rect.position(),
            geometry: CompositeGeometry {
                physical: Size::new(rect.width as u32, rect.height as u32),
                texture_scale: 1.0,
                cache_bounds: rect,
                content_bounds: rect,
                inset_x: 0.0,
                inset_y: 0.0,
            },
            content: rect,
            crop: None,
            composite: Composite::new(FilterQuality::Bilinear)
                .transform(Transform::from(transform))
                .warp(warp),
            children: transform,
            perspective: None,
            preserves: false,
            grouped,
            backface: BackfaceVisibility::Visible,
            hidden: false,
            grown_from: None,
            effects: VisualEffects {
                warp,
                ..VisualEffects::default()
            },
        }
    }

    #[test]
    fn nested_plain_layer_inside_gpu_genie_preserves_forward_map_and_invalidates_key() {
        use crate::texture_cache::TextureCache;
        use crate::warp::GenieShape;

        let layer_rect = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let viewport = Rectangle::new(Point::ORIGIN, Size::new(400.0, 400.0));
        let control_size = Size::new(40.0, 24.0);

        let run_nested_plain = |progress: f32, backend: Backend| {
            let outer_pic = test_picture(
                layer_rect,
                Warp::Genie(Genie::new(progress, GenieShape::default())),
                Matrix3d::IDENTITY,
                true,
            );
            let inner_pic = test_picture(layer_rect, Warp::None, Matrix3d::IDENTITY, false);
            let inner_root = layout::Node::with_children(
                layer_rect.size(),
                vec![layout::Node::new(control_size).move_to((10.0, 60.0))],
            );

            place(
                &outer_pic,
                &Node::new(TextureCache::new()),
                viewport,
                Vector::ZERO,
                1.0,
                backend,
                |_, visible| {
                    place(
                        &inner_pic,
                        &Node::new(TextureCache::new()),
                        *visible,
                        Vector::ZERO,
                        1.0,
                        backend,
                        |projection, _| {
                            let projected = projection.layout(Layout::new(&inner_root), |_, _| {});
                            let child = Layout::new(&projected)
                                .children()
                                .next()
                                .expect("control child")
                                .bounds();
                            Some((child, projection.cache_key()))
                        },
                    )
                },
            )
            .expect("nested overlay inside genie should be visible")
        };

        let (wgpu_bounds, wgpu_key_08) = run_nested_plain(0.8, Backend::Wgpu);
        assert!(
            (wgpu_bounds.x - 8.38).abs() < 0.05 && (wgpu_bounds.y - 58.89).abs() < 0.05,
            "nested plain layer inside GPU genie must anchor near (8.38, 58.89), got ({}, {})",
            wgpu_bounds.x,
            wgpu_bounds.y
        );
        assert_eq!(wgpu_bounds.size(), control_size);

        let (_, wgpu_key_05) = run_nested_plain(0.5, Backend::Wgpu);
        assert_ne!(
            wgpu_key_08, wgpu_key_05,
            "child ProjectionKey must invalidate when ancestor genie progress changes"
        );

        let (skia_bounds, skia_key_08) = run_nested_plain(0.8, Backend::TinySkia);
        assert!(
            (skia_bounds.x - 8.0).abs() < 1e-4 && (skia_bounds.y - 48.0).abs() < 1e-4,
            "TinySkia nested layer must keep affine fallback (8.0, 48.0), got ({}, {})",
            skia_bounds.x,
            skia_bounds.y
        );
        assert_eq!(skia_bounds.size(), control_size);
        assert_ne!(wgpu_key_08, skia_key_08);
    }

    fn first_child_bounds(projection: &Projection, root: &layout::Node) -> Rectangle {
        let projected = projection.layout(Layout::new(root), |_, _| {});
        Layout::new(&projected)
            .children()
            .next()
            .expect("control child")
            .bounds()
    }

    #[test]
    fn multi_level_nested_and_scaled_layers_compose_inside_gpu_genie() {
        use crate::texture_cache::TextureCache;
        use crate::warp::GenieShape;

        let layer_rect = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let viewport = Rectangle::new(Point::ORIGIN, Size::new(400.0, 400.0));
        let control_size = Size::new(40.0, 24.0);
        let outer_pic = test_picture(
            layer_rect,
            Warp::Genie(Genie::new(0.8, GenieShape::default())),
            Matrix3d::IDENTITY,
            true,
        );

        let mid_pic = test_picture(layer_rect, Warp::None, Matrix3d::IDENTITY, false);
        let leaf_pic = test_picture(
            layer_rect,
            Warp::None,
            Matrix3d::with_translation(10.0, 20.0, 0.0),
            false,
        );
        let leaf_root = layout::Node::with_children(
            layer_rect.size(),
            vec![layout::Node::new(control_size).move_to((0.0, 40.0))],
        );
        let translated = place(
            &outer_pic,
            &Node::new(TextureCache::new()),
            viewport,
            Vector::ZERO,
            1.0,
            Backend::Wgpu,
            |_, visible| {
                place(
                    &mid_pic,
                    &Node::new(TextureCache::new()),
                    *visible,
                    Vector::ZERO,
                    1.0,
                    Backend::Wgpu,
                    |_, visible| {
                        place(
                            &leaf_pic,
                            &Node::new(TextureCache::new()),
                            *visible,
                            Vector::ZERO,
                            1.0,
                            Backend::Wgpu,
                            |projection, _| Some(first_child_bounds(projection, &leaf_root)),
                        )
                    },
                )
            },
        )
        .expect("multi-level nested overlay should be visible");
        assert!(
            (translated.x - 8.38).abs() < 0.05 && (translated.y - 58.89).abs() < 0.05,
            "got ({}, {})",
            translated.x,
            translated.y
        );
        assert_eq!(translated.size(), control_size);

        let scaled_pic = test_picture(
            layer_rect,
            Warp::None,
            Matrix3d::with_scale(2.0, 2.0, 1.0),
            false,
        );
        let scaled_root = layout::Node::with_children(
            layer_rect.size(),
            vec![layout::Node::new(control_size).move_to((5.0, 30.0))],
        );
        let scaled = place(
            &outer_pic,
            &Node::new(TextureCache::new()),
            viewport,
            Vector::ZERO,
            1.0,
            Backend::Wgpu,
            |_, visible| {
                place(
                    &scaled_pic,
                    &Node::new(TextureCache::new()),
                    *visible,
                    Vector::ZERO,
                    1.0,
                    Backend::Wgpu,
                    |projection, _| Some(first_child_bounds(projection, &scaled_root)),
                )
            },
        )
        .expect("scaled nested overlay should be visible");
        assert!(
            (scaled.x - 8.38).abs() < 0.05 && (scaled.y - 58.89).abs() < 0.05,
            "got ({}, {})",
            scaled.x,
            scaled.y
        );
    }

    #[test]
    fn nested_gpu_genies_and_attachment_clip_compose_forward_chain() {
        use crate::node::Attachment;
        use crate::texture_cache::TextureCache;
        use crate::warp::GenieShape;

        let layer_rect = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let viewport = Rectangle::new(Point::ORIGIN, Size::new(400.0, 400.0));
        let control_size = Size::new(40.0, 24.0);

        let g_outer = Genie::new(0.8, GenieShape::default());
        let g_inner = Genie::new(0.8, GenieShape::default());
        let outer_pic = test_picture(layer_rect, Warp::Genie(g_outer), Matrix3d::IDENTITY, true);
        let inner_pic = test_picture(layer_rect, Warp::Genie(g_inner), Matrix3d::IDENTITY, true);
        let inner_root = layout::Node::with_children(
            layer_rect.size(),
            vec![layout::Node::new(control_size).move_to((10.0, 60.0))],
        );
        let (ix, iy) = g_inner.destination(0.1, 0.6).expect("inner destination");
        let (ox, oy) = g_outer.destination(ix, iy).expect("outer destination");

        let bounds = place(
            &outer_pic,
            &Node::new(TextureCache::new()),
            viewport,
            Vector::ZERO,
            1.0,
            Backend::Wgpu,
            |_, visible| {
                place(
                    &inner_pic,
                    &Node::new(TextureCache::new()),
                    *visible,
                    Vector::ZERO,
                    1.0,
                    Backend::Wgpu,
                    |projection, _| {
                        let projected = projection.layout(Layout::new(&inner_root), |_, _| {});
                        Some(
                            Layout::new(&projected)
                                .children()
                                .next()
                                .expect("control child")
                                .bounds(),
                        )
                    },
                )
            },
        )
        .expect("nested genie overlay should be visible");
        assert!(
            (bounds.x - ox * 100.0).abs() < 1e-3 && (bounds.y - oy * 100.0).abs() < 1e-3,
            "genie inside genie expected ({}, {}), got ({}, {})",
            ox * 100.0,
            oy * 100.0,
            bounds.x,
            bounds.y
        );
        assert_eq!(bounds.size(), control_size);

        let half_pic = test_picture(
            layer_rect,
            Warp::Genie(Genie::new(0.5, GenieShape::default())),
            Matrix3d::IDENTITY,
            true,
        );
        let plain_pic = test_picture(layer_rect, Warp::None, Matrix3d::IDENTITY, false);
        let inner_node = Node::new(TextureCache::new());
        inner_node.attachment.set(Attachment {
            clip: Some(Rectangle::new(Point::ORIGIN, Size::new(100.0, 20.0))),
            ..Attachment::default()
        });
        let result = place(
            &half_pic,
            &Node::new(TextureCache::new()),
            viewport,
            Vector::ZERO,
            1.0,
            Backend::Wgpu,
            |_, visible| {
                place(
                    &plain_pic,
                    &inner_node,
                    *visible,
                    Vector::ZERO,
                    1.0,
                    Backend::Wgpu,
                    |_, _| Some(()),
                )
            },
        );
        assert_eq!(result, None);
    }

    #[test]
    fn rounded_corners_clip_corner_overlay_clamp_partial_and_invalidate_key() {
        use crate::texture_cache::TextureCache;

        let layer_rect = Rectangle::new(Point::ORIGIN, Size::new(80.0, 80.0));
        let viewport = Rectangle::new(Point::ORIGIN, Size::new(400.0, 400.0));
        let root = layout::Node::with_children(
            layer_rect.size(),
            vec![
                layout::Node::new(Size::new(8.0, 8.0)).move_to((0.0, 0.0)),
                layout::Node::new(Size::new(20.0, 20.0)).move_to((0.0, 0.0)),
                layout::Node::new(Size::new(8.0, 8.0)).move_to((36.0, 36.0)),
            ],
        );

        let project_with_radius = |radius: f32| {
            let mut pic = test_picture(layer_rect, Warp::None, Matrix3d::IDENTITY, radius > 0.0);
            let r = iced_core::border::Radius::from(radius);
            pic.composite = pic.composite.corners(r);
            pic.effects.corners = r.into();
            place(
                &pic,
                &Node::new(TextureCache::new()),
                viewport,
                Vector::ZERO,
                1.0,
                Backend::TinySkia,
                |projection, _| {
                    let projected = projection.layout(Layout::new(&root), |_, _| {});
                    let kids: Vec<Rectangle> = Layout::new(&projected)
                        .children()
                        .map(|c| c.bounds())
                        .collect();
                    Some((kids, projection.cache_key()))
                },
            )
            .expect("layer itself is visible")
        };

        let (kids_0, key_0) = project_with_radius(0.0);
        assert_eq!(kids_0[0].position(), Point::new(0.0, 0.0));
        assert_eq!(kids_0[1].position(), Point::new(0.0, 0.0));
        assert_eq!(kids_0[2].position(), Point::new(36.0, 36.0));

        let (kids_40, key_40) = project_with_radius(40.0);
        assert_ne!(
            key_0, key_40,
            "ProjectionKey must invalidate when border_radius changes"
        );
        // Corner 8×8 control lies completely outside the radius-40 circle -> moved outside viewport.
        assert!(
            kids_40[0].x < 0.0 && kids_40[0].y < 0.0,
            "corner 8×8 control must move outside viewport, got {:?}",
            kids_40[0]
        );
        // Partially clipped 20×20 control stays visible and clamps onto the rounded boundary.
        let expected_arc = 40.0 - 40.0 / std::f32::consts::SQRT_2;
        assert!(
            (kids_40[1].x - expected_arc).abs() < 0.05
                && (kids_40[1].y - expected_arc).abs() < 0.05,
            "partial 20×20 control must clamp to ({expected_arc}, {expected_arc}), got {:?}",
            kids_40[1]
        );
        // Center 8×8 control stays unchanged.
        assert_eq!(kids_40[2].position(), Point::new(36.0, 36.0));
    }

    #[test]
    fn nested_plain_layer_inside_rounded_layer_clips_corner_overlay() {
        use crate::texture_cache::TextureCache;

        let layer_rect = Rectangle::new(Point::ORIGIN, Size::new(80.0, 80.0));
        let viewport = Rectangle::new(Point::ORIGIN, Size::new(400.0, 400.0));
        let mut outer = test_picture(layer_rect, Warp::None, Matrix3d::IDENTITY, true);
        let r = iced_core::border::Radius::from(40.0);
        outer.composite = outer.composite.corners(r);
        outer.effects.corners = r.into();

        let inner = test_picture(layer_rect, Warp::None, Matrix3d::IDENTITY, false);
        let inner_root = layout::Node::with_children(
            layer_rect.size(),
            vec![
                layout::Node::new(Size::new(8.0, 8.0)).move_to((0.0, 0.0)),
                layout::Node::new(Size::new(8.0, 8.0)).move_to((36.0, 36.0)),
            ],
        );

        let kids = place(
            &outer,
            &Node::new(TextureCache::new()),
            viewport,
            Vector::ZERO,
            1.0,
            Backend::TinySkia,
            |_, visible| {
                place(
                    &inner,
                    &Node::new(TextureCache::new()),
                    *visible,
                    Vector::ZERO,
                    1.0,
                    Backend::TinySkia,
                    |projection, _| {
                        let projected = projection.layout(Layout::new(&inner_root), |_, _| {});
                        Some(
                            Layout::new(&projected)
                                .children()
                                .map(|c| c.bounds())
                                .collect::<Vec<_>>(),
                        )
                    },
                )
            },
        )
        .expect("nested plain layer inside rounded layer");

        assert!(
            kids[0].x < 0.0 && kids[0].y < 0.0,
            "nested corner control must be hidden outside viewport, got {:?}",
            kids[0]
        );
        assert_eq!(kids[1].position(), Point::new(36.0, 36.0));
    }

    #[test]
    fn wgpu_rounded_genie_destination_corners_clip_corner_overlay_and_invalidate_key() {
        use crate::texture_cache::TextureCache;
        use crate::warp::GenieShape;

        let layer_rect = Rectangle::new(Point::ORIGIN, Size::new(80.0, 80.0));
        let viewport = Rectangle::new(Point::ORIGIN, Size::new(400.0, 400.0));
        let warp = Warp::Genie(Genie::new(0.8, GenieShape::default()));
        let root = layout::Node::with_children(
            layer_rect.size(),
            vec![
                layout::Node::new(Size::new(8.0, 8.0)).move_to((0.0, 0.0)),
                layout::Node::new(Size::new(8.0, 8.0)).move_to((36.0, 56.0)),
            ],
        );

        let run = |radius: f32| {
            let mut pic = test_picture(layer_rect, warp, Matrix3d::IDENTITY, true);
            let r = iced_core::border::Radius::from(radius);
            pic.composite = pic.composite.corners(r);
            pic.effects.corners = r.into();
            assert!(pic.effects.clips_corners_in_warp_destination(Backend::Wgpu));
            place(
                &pic,
                &Node::new(TextureCache::new()),
                viewport,
                Vector::ZERO,
                1.0,
                Backend::Wgpu,
                |projection, _| {
                    let projected = projection.layout(Layout::new(&root), |_, _| {});
                    let kids: Vec<Rectangle> = Layout::new(&projected)
                        .children()
                        .map(|c| c.bounds())
                        .collect();
                    Some((kids, projection.cache_key()))
                },
            )
            .expect("rounded genie layer is visible")
        };

        let (kids_0, key_0) = run(0.0);
        let (kids_40, key_40) = run(40.0);
        assert_ne!(
            key_0, key_40,
            "WarpStageKey must invalidate when destination genie corner radius changes"
        );
        assert!(
            kids_0[0].x >= 0.0 && kids_0[0].y >= 0.0,
            "at radius 0, unswallowed part of (0,0,8,8) is visible, got {:?}",
            kids_0[0]
        );
        assert!(
            kids_40[0].x < 0.0 && kids_40[0].y < 0.0,
            "at radius 40, corner (0,0,8,8) must be clipped out by genie destination corners, got {:?}",
            kids_40[0]
        );
        assert!(
            kids_40[1].x >= 0.0 && kids_40[1].y >= 0.0,
            "center control inside genie must remain visible, got {:?}",
            kids_40[1]
        );
    }

    #[test]
    fn wgpu_rounded_genie_with_outer_box_shadow_or_text_shadow_clips_in_source_space() {
        use crate::texture_cache::TextureCache;
        use crate::warp::GenieShape;
        use iced_animate::filter::{Filter, FilterList};
        use iced_animate::shadow::{BoxShadow, BoxShadowList, TextShadow, TextShadowList};
        use iced_animate::values::Length;
        use iced_core::Color;

        let layer_rect = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let viewport = Rectangle::new(Point::ORIGIN, Size::new(400.0, 400.0));
        let genie = Genie::new(0.5, GenieShape::default());
        let warp = Warp::Genie(genie);
        let r = iced_core::border::Radius::from(40.0);
        // Probe a control near the top-left corner of source space (outside
        // the r=40 source circle) and a control inside the source circle.
        let root = layout::Node::with_children(
            layer_rect.size(),
            vec![
                layout::Node::new(Size::new(6.0, 6.0)).move_to((2.0, 2.0)),
                layout::Node::new(Size::new(8.0, 8.0)).move_to((46.0, 46.0)),
            ],
        );

        let project = |mut pic: Picture| {
            pic.composite = pic.composite.corners(r);
            pic.effects.corners = r.into();
            place(
                &pic,
                &Node::new(TextureCache::new()),
                viewport,
                Vector::ZERO,
                1.0,
                Backend::Wgpu,
                |projection, _| {
                    let projected = projection.layout(Layout::new(&root), |_, _| {});
                    let kids: Vec<Rectangle> = Layout::new(&projected)
                        .children()
                        .map(|c| c.bounds())
                        .collect();
                    Some((kids, projection.cache_key()))
                },
            )
            .expect("rounded genie layer is visible")
        };

        // Reference: non-identity CSS filter clips in source space (warp_corners = [0; 4]).
        let mut filtered = test_picture(layer_rect, warp, Matrix3d::IDENTITY, true);
        filtered.effects.filter = FilterList::new([Filter::Blur(Length::px(4.0))]);
        let (filtered_kids, filtered_key) = project(filtered);

        // Outer box_shadow must match source-space clipping identically.
        let mut outer_shadow = test_picture(layer_rect, warp, Matrix3d::IDENTITY, true);
        outer_shadow.effects.box_shadow =
            BoxShadowList::from(BoxShadow::new(Vector::new(0.0, 12.0), Color::BLACK));
        let (outer_kids, outer_key) = project(outer_shadow);
        assert_eq!(
            outer_kids, filtered_kids,
            "outer box_shadow rounded GPU genie must clip native overlays in source space"
        );
        assert_eq!(
            outer_key, filtered_key,
            "outer box_shadow rounded GPU genie overlay key must use source-space mask, not warp destination corners"
        );

        // text_shadow must match source-space clipping identically.
        let mut text_shadow = test_picture(layer_rect, warp, Matrix3d::IDENTITY, true);
        text_shadow.effects.text_shadow =
            TextShadowList::from(TextShadow::new(Vector::new(8.0, 0.0), Color::BLACK));
        let (text_kids, text_key) = project(text_shadow);
        assert_eq!(
            text_kids, filtered_kids,
            "text_shadow rounded GPU genie must clip native overlays in source space"
        );
        assert_eq!(
            text_key, filtered_key,
            "text_shadow rounded GPU genie overlay key must use source-space mask, not warp destination corners"
        );
    }

    #[test]
    fn opposing_rounded_masks_with_empty_joint_intersection_reject_anchor() {
        let clip = ClipPolygon::rect(Rectangle::new(Point::ORIGIN, Size::new(200.0, 200.0)))
            .expect("valid viewport clip");
        let owner = Rectangle::new(Point::ORIGIN, Size::new(20.0, 20.0));

        // Mask A: top-left corner radius 40 on [0, 80]^2 (center (40, 40), r=40).
        // Individually overlaps `owner` near (20, 20).
        let mask_a = RoundedMask {
            frame: Rectangle::new(Point::ORIGIN, Size::new(80.0, 80.0)),
            radii: [40.0, 0.0, 0.0, 0.0],
            to_mask: Homography::IDENTITY,
            warp_depth: 0,
        };
        // Mask B: bottom-right corner radius 40 on [-60, 20]^2 (center (-20, -20), r=40).
        // Individually overlaps `owner` near (0, 0), but center distance is
        // hypot(60, 60) = 84.85 > 80 so mask_a ∩ mask_b = ∅!
        let mask_b_disjoint = RoundedMask {
            frame: Rectangle::new(Point::new(-60.0, -60.0), Size::new(80.0, 80.0)),
            radii: [0.0, 0.0, 40.0, 0.0],
            to_mask: Homography::IDENTITY,
            warp_depth: 0,
        };

        let disjoint = Projection {
            map: Homography::IDENTITY,
            warps: Vec::new(),
            rounded_masks: vec![mask_a, mask_b_disjoint],
            clip_path_masks: Vec::new(),
            clip: Some(clip.clone()),
            shift: Vector::ZERO,
            outside: Point::new(-500.0, -500.0),
        };
        assert_eq!(
            disjoint.resolve_anchor(owner, &clip),
            None,
            "two opposing rounded masks with empty joint intersection must reject the anchor"
        );

        // Shift Mask B to [-50, 30]^2 (center (-10, -10), r=40): center distance
        // is hypot(50, 50) = 70.71 < 80, overlapping inside `owner` around (15, 15).
        let mask_b_overlap = RoundedMask {
            frame: Rectangle::new(Point::new(-50.0, -50.0), Size::new(80.0, 80.0)),
            radii: [0.0, 0.0, 40.0, 0.0],
            to_mask: Homography::IDENTITY,
            warp_depth: 0,
        };
        let overlapping = Projection {
            map: Homography::IDENTITY,
            warps: Vec::new(),
            rounded_masks: vec![mask_a, mask_b_overlap],
            clip_path_masks: Vec::new(),
            clip: Some(clip.clone()),
            shift: Vector::ZERO,
            outside: Point::new(-500.0, -500.0),
        };
        let anchor = overlapping
            .resolve_anchor(owner, &clip)
            .expect("jointly overlapping rounded masks must resolve a valid anchor");
        assert!(clip.contains(anchor), "anchor {anchor:?} outside clip");
        assert!(
            crate::geometry::point_in_rounded_rect(anchor, mask_a.frame, mask_a.radii),
            "anchor {anchor:?} outside mask_a"
        );
        assert!(
            crate::geometry::point_in_rounded_rect(
                anchor,
                mask_b_overlap.frame,
                mask_b_overlap.radii
            ),
            "anchor {anchor:?} outside mask_b_overlap"
        );
    }

    #[test]
    fn warped_genie_jointly_evaluates_opposing_rounded_masks() {
        use crate::warp::GenieShape;

        let clip = ClipPolygon::rect(Rectangle::new(Point::ORIGIN, Size::new(200.0, 200.0)))
            .expect("valid viewport clip");
        let owner = Rectangle::new(Point::ORIGIN, Size::new(20.0, 20.0));
        let stage = WarpStage {
            genie: GenieWarp {
                genie: Genie::new(0.4, GenieShape::default()),
                frame: Rectangle::new(Point::ORIGIN, Size::new(80.0, 80.0)),
            },
            corners: [40.0, 0.0, 0.0, 0.0],
            after: Homography::IDENTITY,
        };

        // 1. Source-space opposing rounded masks inside a genie (`warp_depth == 1`).
        let src_a = RoundedMask {
            frame: Rectangle::new(Point::ORIGIN, Size::new(80.0, 80.0)),
            radii: [40.0, 0.0, 0.0, 0.0],
            to_mask: Homography::IDENTITY,
            warp_depth: 1,
        };
        let src_b_disjoint = RoundedMask {
            frame: Rectangle::new(Point::new(-60.0, -60.0), Size::new(80.0, 80.0)),
            radii: [0.0, 0.0, 40.0, 0.0],
            to_mask: Homography::IDENTITY,
            warp_depth: 1,
        };
        let proj_src_disjoint = Projection {
            map: Homography::IDENTITY,
            warps: vec![stage],
            rounded_masks: vec![src_a, src_b_disjoint],
            clip_path_masks: Vec::new(),
            clip: Some(clip.clone()),
            shift: Vector::ZERO,
            outside: Point::new(-500.0, -500.0),
        };
        assert_eq!(
            proj_src_disjoint.resolve_anchor(owner, &clip),
            None,
            "disjoint source-space rounded masks inside a warped genie must return None"
        );

        // 2. Destination-space genie corners (TL r=40 on [0,80]^2) + outer mask
        //    (BR r=40 on [-60,20]^2) whose joint intersection with the warped
        //    owner is empty.
        let outer_disjoint = RoundedMask {
            frame: Rectangle::new(Point::new(-60.0, -60.0), Size::new(80.0, 80.0)),
            radii: [0.0, 0.0, 40.0, 0.0],
            to_mask: Homography::IDENTITY,
            warp_depth: 0,
        };
        let proj_dest_disjoint = Projection {
            map: Homography::IDENTITY,
            warps: vec![stage],
            rounded_masks: vec![outer_disjoint],
            clip_path_masks: Vec::new(),
            clip: Some(clip.clone()),
            shift: Vector::ZERO,
            outside: Point::new(-500.0, -500.0),
        };
        assert_eq!(
            proj_dest_disjoint.resolve_anchor(owner, &clip),
            None,
            "genie destination corners and an opposing outer mask with empty joint overlap must return None"
        );

        // 3. When the outer mask jointly overlaps the surviving genie interior,
        //    resolve_anchor returns a point inside clip, outer mask, AND genie corners.
        let outer_overlap = RoundedMask {
            frame: Rectangle::new(Point::ORIGIN, Size::new(80.0, 80.0)),
            radii: [0.0, 0.0, 40.0, 0.0],
            to_mask: Homography::IDENTITY,
            warp_depth: 0,
        };
        let proj_dest_overlap = Projection {
            map: Homography::IDENTITY,
            warps: vec![stage],
            rounded_masks: vec![outer_overlap],
            clip_path_masks: Vec::new(),
            clip: Some(clip.clone()),
            shift: Vector::ZERO,
            outside: Point::new(-500.0, -500.0),
        };
        let center_owner = Rectangle::new(Point::new(20.0, 20.0), Size::new(40.0, 40.0));
        let anchor = proj_dest_overlap
            .resolve_anchor(center_owner, &clip)
            .expect("jointly overlapping genie destination corners and outer mask must resolve");
        assert!(clip.contains(anchor));
        assert!(crate::geometry::point_in_rounded_rect(
            anchor,
            outer_overlap.frame,
            outer_overlap.radii
        ));
    }

    #[test]
    fn c1_genie_clip_path_without_border_radius_suppresses_outside_overlay() {
        use crate::warp::GenieShape;
        use iced_animate::compositing::{ClipPath, Position, ShapeRadius};

        let frame = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let clip = ClipPolygon::rect(Rectangle::new(Point::ORIGIN, Size::new(200.0, 200.0)))
            .expect("valid viewport clip");
        let stage = WarpStage {
            genie: GenieWarp {
                genie: Genie::new(0.8, GenieShape::default()),
                frame,
            },
            corners: [0.0; 4],
            after: Homography::IDENTITY,
        };
        let circle = ClipPath::circle(ShapeRadius::px(20.0), Position::center());
        let projection = Projection {
            map: Homography::IDENTITY,
            warps: vec![stage],
            rounded_masks: Vec::new(),
            clip_path_masks: vec![ClipPathMask {
                frame,
                clip_path: circle,
                to_mask: Homography::IDENTITY,
                warp_depth: 1,
            }],
            clip: Some(clip.clone()),
            shift: Vector::ZERO,
            outside: Point::new(-500.0, -500.0),
        };
        let outside = Rectangle::new(Point::new(0.0, 0.0), Size::new(8.0, 8.0));
        assert_eq!(
            projection.resolve_anchor(outside, &clip),
            None,
            "C1: warped genie + clip_path(circle) without border_radius must suppress outside overlay"
        );
        let inside = Rectangle::new(Point::new(46.0, 46.0), Size::new(8.0, 8.0));
        assert!(
            projection.resolve_anchor(inside, &clip).is_some(),
            "C1: warped genie + clip_path(circle) without border_radius must keep inside overlay"
        );
    }
}
