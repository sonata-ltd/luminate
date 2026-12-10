//! A retained layer's [`Picture`], its [`VisualEffects`], [`IsolationScope`],
//! [`Attachment`], and drawing [`Strategy`].
//!
//! [`VisualEffects`] is the single source of truth for effect capability
//! queries (isolation scope, grouping, 3D flattening, live-draw eligibility,
//! local ink/filter bounds outset, and local hit-test clipping) shared by
//! [`Layer`](crate::Layer) and the retained scene graph.

use std::hash::Hasher;

use iced_animate::compositing::{BlendMode, ClipPath, Isolation, MaskList};
use iced_animate::filter::FilterList;
use iced_animate::shadow::{BLUR_OUTSET_SIGMAS, BoxShadowList, TextShadowList};
use iced_animate::transform::Matrix3d;
use iced_animate::transform::scene::BackfaceVisibility;
use iced_core::{Padding, Point, Rectangle, Size, Transformation};

use crate::effect::Backdrop;
use crate::geometry::CompositeGeometry;
use crate::record::Composite;
use crate::warp::Warp;

/// How a layer's visual effects isolate backdrop reads and compositing groups
/// (CSS Filter Effects 2 §3 and Compositing & Blending 1 §3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(crate) enum IsolationScope {
    /// No isolation boundary: backdrop reads pass through to enclosing layers.
    #[default]
    None,
    /// Establishes a backdrop root boundary without requiring an offscreen
    /// group surface of its own (for example, a non-`none` identity CSS
    /// `filter` such as `filter: invert(0)`).
    PassiveRoot,
    /// Requires an isolated compositing group / backdrop root driven by an
    /// active visual effect (`opacity < 1`, non-identity `filter`,
    /// `backdrop-filter`, live `warp`, active `morph`, and future blend/mask
    /// effects).
    EffectGroup,
}

/// Upper logical-pixel ceiling for host-declared [`Layer::ink_overflow`](crate::Layer::ink_overflow)
/// padding per side so extreme inputs (e.g. `f32::MAX`) never overflow rectangle
/// expansion or collapse the renderer's addressable texel grid.
pub(crate) const MAX_INK_OVERFLOW: f32 = 1_000_000.0;

/// Safe finite logical-pixel coordinate ceiling used when expanding rectangles
/// by arbitrary outsets in `f64` before narrowing back to `f32`.
const MAX_EXPANDED_COORD: f64 = 1e35;

/// Local-space logical-pixel outset painted outside a layer's layout box
/// (e.g., CSS filter ink overflow and future box/text shadows).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct InkOutset {
    /// Outset to the left (`-x`), in logical pixels (`>= 0`).
    pub(crate) left: f32,
    /// Outset above (`-y`), in logical pixels (`>= 0`).
    pub(crate) top: f32,
    /// Outset to the right (`+x`), in logical pixels (`>= 0`).
    pub(crate) right: f32,
    /// Outset below (`+y`), in logical pixels (`>= 0`).
    pub(crate) bottom: f32,
}

impl InkOutset {
    /// Zero outset on every side.
    pub(crate) const ZERO: Self = Self {
        left: 0.0,
        top: 0.0,
        right: 0.0,
        bottom: 0.0,
    };

    /// Whether no side reaches out: every side zero, negative or NaN (which
    /// `expand_rect` reads as zero).
    pub(crate) fn is_zero(self) -> bool {
        let reaches = |side: f32| side > 0.0;
        !reaches(self.left) && !reaches(self.top) && !reaches(self.right) && !reaches(self.bottom)
    }

    /// Converts a [`Padding`] into a sanitised non-negative finite outset,
    /// clamped to [`MAX_INK_OVERFLOW`] per side.
    pub(crate) fn from_padding(padding: Padding) -> Self {
        let sanitise = |v: f32| {
            if v.is_finite() && v > 0.0 {
                v.min(MAX_INK_OVERFLOW)
            } else {
                0.0
            }
        };
        Self {
            left: sanitise(padding.left),
            top: sanitise(padding.top),
            right: sanitise(padding.right),
            bottom: sanitise(padding.bottom),
        }
    }

    /// Bitwise equality suitable for cache keys.
    pub(crate) fn exact_eq(self, other: Self) -> bool {
        let norm = |v: f32| {
            if v == 0.0 {
                0.0_f32.to_bits()
            } else {
                v.to_bits()
            }
        };
        norm(self.left) == norm(other.left)
            && norm(self.top) == norm(other.top)
            && norm(self.right) == norm(other.right)
            && norm(self.bottom) == norm(other.bottom)
    }

    /// Feeds every side's canonical bits to `hasher`.
    pub(crate) fn hash_exact(self, hasher: &mut impl Hasher) {
        crate::node::hash_f32(self.left, hasher);
        crate::node::hash_f32(self.top, hasher);
        crate::node::hash_f32(self.right, hasher);
        crate::node::hash_f32(self.bottom, hasher);
    }

    /// Component-wise maximum of two outsets.
    pub(crate) fn union(self, other: Self) -> Self {
        Self {
            left: self.left.max(other.left),
            top: self.top.max(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }

    /// Component-wise saturating sum of two non-negative outsets in `f64`.
    pub(crate) fn add(self, other: Self) -> Self {
        let sum = |a: f32, b: f32| {
            let a = if a.is_finite() && a > 0.0 {
                f64::from(a)
            } else {
                0.0
            };
            let b = if b.is_finite() && b > 0.0 {
                f64::from(b)
            } else {
                0.0
            };
            (a + b).min(f64::from(f32::MAX)) as f32
        };
        Self {
            left: sum(self.left, other.left),
            top: sum(self.top, other.top),
            right: sum(self.right, other.right),
            bottom: sum(self.bottom, other.bottom),
        }
    }

    /// Expands `rect` outward by this outset in logical pixels, computing in
    /// `f64` and clamping coordinates to finite bounds so extreme outsets never
    /// produce `±∞` or `NaN`.
    pub(crate) fn expand_rect(self, rect: Rectangle) -> Rectangle {
        if self.is_zero() {
            return rect;
        }
        let side = |v: f32| {
            if v.is_finite() && v > 0.0 {
                f64::from(v)
            } else {
                0.0
            }
        };
        let left = side(self.left);
        let top = side(self.top);
        let right = side(self.right);
        let bottom = side(self.bottom);
        let x0 = (f64::from(rect.x) - left).clamp(-MAX_EXPANDED_COORD, MAX_EXPANDED_COORD);
        let y0 = (f64::from(rect.y) - top).clamp(-MAX_EXPANDED_COORD, MAX_EXPANDED_COORD);
        let x1 = (f64::from(rect.x) + f64::from(rect.width) + right)
            .clamp(-MAX_EXPANDED_COORD, MAX_EXPANDED_COORD);
        let y1 = (f64::from(rect.y) + f64::from(rect.height) + bottom)
            .clamp(-MAX_EXPANDED_COORD, MAX_EXPANDED_COORD);
        Rectangle {
            x: x0 as f32,
            y: y0 as f32,
            width: (x1 - x0).max(0.0) as f32,
            height: (y1 - y0).max(0.0) as f32,
        }
    }
}

/// Unified visual-effect configuration carried on a layer's [`Picture`].
///
/// Centralises all effect-driven capability queries so isolation, grouping,
/// 3D flattening, live drawing, ink/filter bounds expansion, and local hit
/// testing consult one authoritative model.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct VisualEffects {
    /// The CSS filter the layer and its members are drawn through, as one
    /// picture, before it is composited (`draw_filtered`). A nonempty
    /// identity list still bounds descendants' backdrop reads.
    pub(crate) filter: FilterList,
    /// Its CSS backdrop filter, if any: the list and how it reads.
    pub(crate) backdrop: Option<(FilterList, Backdrop)>,
    /// CSS box shadows painted around (outer) and inside (inset) the border box.
    pub(crate) box_shadow: BoxShadowList,
    /// CSS text shadows painted beneath the layer's recorded content alpha.
    pub(crate) text_shadow: TextShadowList,
    /// CSS `mix-blend-mode` applied when compositing this layer over its backdrop.
    pub(crate) blend: BlendMode,
    /// CSS `isolation` controlling whether descendant blend modes are isolated.
    pub(crate) isolation: Isolation,
    /// CSS `clip-path` clipping painted pixels and pointer hit-testing.
    pub(crate) clip_path: ClipPath,
    /// CSS `mask` modulating painted alpha without affecting pointer hit-testing.
    pub(crate) mask: MaskList,
    /// Host-declared ink overflow outside the layer's layout box.
    pub(crate) ink_overflow: InkOutset,
    /// Rounded corners applied to the composited layer.
    pub(crate) corners: iced_animate::Corners,
    /// Non-affine warp applied when compositing.
    pub(crate) warp: Warp,
    /// Whether an active morph crop is applied this frame.
    pub(crate) morph: bool,
    /// Group opacity in `0.0..=1.0`.
    pub(crate) opacity: f32,
}

impl Default for VisualEffects {
    fn default() -> Self {
        Self {
            filter: FilterList::none(),
            backdrop: None,
            box_shadow: BoxShadowList::none(),
            text_shadow: TextShadowList::none(),
            blend: BlendMode::Normal,
            isolation: Isolation::Auto,
            clip_path: ClipPath::none(),
            mask: MaskList::none(),
            ink_overflow: InkOutset::ZERO,
            corners: iced_animate::Corners::ZERO,
            warp: Warp::None,
            morph: false,
            opacity: 1.0,
        }
    }
}

impl VisualEffects {
    /// Whether `corners` round any corner at all.
    pub(crate) fn has_corners(&self) -> bool {
        crate::geometry::rounds(self.corners.radii())
    }

    /// Whether any outer box shadow is visible.
    pub(crate) fn has_outer_box_shadow(&self) -> bool {
        self.box_shadow
            .shadows()
            .iter()
            .any(|s| !s.is_inset() && !s.is_invisible())
    }

    /// Whether any inset box shadow is visible.
    pub(crate) fn has_inset_box_shadow(&self) -> bool {
        self.box_shadow
            .shadows()
            .iter()
            .any(|s| s.is_inset() && !s.is_invisible())
    }

    /// Whether any box shadow (outer or inset) is visible.
    pub(crate) fn has_box_shadow(&self) -> bool {
        !self.box_shadow.is_invisible()
    }

    /// Whether any text shadow is visible.
    pub(crate) fn has_text_shadow(&self) -> bool {
        !self.text_shadow.is_invisible()
    }

    /// Whether a CSS `clip-path` is active on this layer.
    pub(crate) fn has_clip_path(&self) -> bool {
        !self.clip_path.is_none()
    }

    /// Whether a CSS `mask` is active on this layer.
    pub(crate) fn has_mask(&self) -> bool {
        !self.mask.is_none()
    }

    /// Whether either a CSS `clip-path` or `mask` is active on this layer.
    pub(crate) fn has_clip_or_mask(&self) -> bool {
        self.has_clip_path() || self.has_mask()
    }

    /// The isolation scope established by these effects (CSS Filter Effects 2 §3).
    ///
    /// Opacity below one, a non-identity filter, any backdrop filter, a
    /// non-normal `mix-blend-mode`, an active `clip-path` or `mask`, a live
    /// warp, or an active morph establishes an [`IsolationScope::EffectGroup`].
    /// A non-`none` identity filter (e.g. `invert(0)`) establishes a
    /// [`IsolationScope::PassiveRoot`]. Rounded corners and `isolation: isolate`
    /// do not establish a backdrop root, matching CSS.
    pub(crate) fn isolation_scope(&self) -> IsolationScope {
        if self.opacity < 1.0
            || !self.filter.is_identity()
            || self.backdrop.is_some()
            || !self.blend.is_normal()
            || self.has_clip_or_mask()
            || self.warp.is_live()
            || self.morph
        {
            IsolationScope::EffectGroup
        } else if !self.filter.is_none() {
            IsolationScope::PassiveRoot
        } else {
            IsolationScope::None
        }
    }

    /// Whether these effects establish a backdrop root / isolation boundary.
    pub(crate) fn requires_isolation(&self) -> bool {
        self.isolation_scope() != IsolationScope::None
    }

    /// Whether these effects isolate descendant `mix-blend-mode` layers from
    /// what lies behind this layer (CSS Compositing and Blending 1 §5).
    pub(crate) fn isolates_blending(&self) -> bool {
        self.isolation.is_isolated() || self.forces_grouped() || self.requires_isolation()
    }

    /// Whether a grouping property requires this layer and its members to be
    /// composited as one picture (`Layer::grouped`).
    pub(crate) fn forces_grouped(&self) -> bool {
        self.opacity < 1.0
            || self.has_corners()
            || self.warp.is_live()
            || self.morph
            || !self.filter.is_identity()
            || !self.blend.is_normal()
            || self.has_clip_or_mask()
    }

    /// Whether these effects force `transform-style: preserve-3d` to a used
    /// style of `flat` (CSS Transforms 2 §7.1 + backdrop-filter interop).
    pub(crate) fn flattens_3d(&self) -> bool {
        self.forces_grouped() || self.requires_isolation() || self.isolation.is_isolated()
    }

    /// Whether these effects allow the layer to be drawn live directly without
    /// an intermediate texture (`Layer::live_at_rest`).
    pub(crate) fn supports_live_draw(&self) -> bool {
        self.opacity >= 1.0
            && self.filter.is_identity()
            && self.backdrop.is_none()
            && self.blend.is_normal()
            && !self.isolation.is_isolated()
            && !self.has_clip_or_mask()
            && !self.warp.is_live()
            && !self.morph
            && !self.has_corners()
            && !self.has_box_shadow()
            && !self.has_text_shadow()
    }

    /// Local logical-pixel outset painted outside the layer's border box
    /// (`content_bounds`) by visible outer `box_shadow`s.
    pub(crate) fn box_shadow_outset(&self) -> InkOutset {
        let max_sigma = crate::effect::kernel::MAX_SIGMA;
        let clamp = |v: f64| v.clamp(0.0, f64::from(f32::MAX)) as f32;
        let mut out = InkOutset::ZERO;
        for s in self.box_shadow.shadows() {
            if s.is_inset() || s.is_invisible() {
                continue;
            }
            let sigma = f64::from(s.sigma()).min(max_sigma);
            let pad = f64::from(BLUR_OUTSET_SIGMAS) * sigma + 1.0 + f64::from(s.spread());
            let ox = f64::from(s.offset().x);
            let oy = f64::from(s.offset().y);
            out = out.union(InkOutset {
                left: clamp(pad - ox),
                top: clamp(pad - oy),
                right: clamp(pad + ox),
                bottom: clamp(pad + oy),
            });
        }
        out
    }

    /// Local logical-pixel outset painted outside the layer's recorded plane
    /// (`cache_bounds`, which already includes `ink_overflow`) by visible
    /// `text_shadow`s.
    pub(crate) fn text_shadow_outset(&self) -> InkOutset {
        let max_sigma = crate::effect::kernel::MAX_SIGMA;
        let clamp = |v: f64| v.clamp(0.0, f64::from(f32::MAX)) as f32;
        let mut out = InkOutset::ZERO;
        for s in self.text_shadow.shadows() {
            if s.is_invisible() {
                continue;
            }
            let sigma = f64::from(s.sigma()).min(max_sigma);
            let pad = f64::from(BLUR_OUTSET_SIGMAS) * sigma + 1.0;
            let ox = f64::from(s.offset().x);
            let oy = f64::from(s.offset().y);
            out = out.union(InkOutset {
                left: clamp(pad - ox),
                top: clamp(pad - oy),
                right: clamp(pad + ox),
                bottom: clamp(pad + oy),
            });
        }
        out
    }

    /// Whether outer `box_shadow`s or `text_shadow`s can extend painted pixels
    /// beyond `cache_bounds` itself.
    pub(crate) fn has_shadow_outset(&self) -> bool {
        !self.box_shadow_outset().is_zero() || !self.text_shadow_outset().is_zero()
    }

    /// Local logical-pixel rectangle painted by the layer's own plane
    /// (`cache_bounds`, which already includes `ink_overflow`) together with
    /// its outer `box_shadow`s (anchored to `content_bounds`), before
    /// `text_shadow` and CSS `filter`.
    pub(crate) fn pre_filter_painted_bounds(
        &self,
        content_bounds: Rectangle,
        cache_bounds: Rectangle,
    ) -> Rectangle {
        let box_outset = self.box_shadow_outset();
        if box_outset.is_zero() {
            cache_bounds
        } else {
            cache_bounds.union(&box_outset.expand_rect(content_bounds))
        }
    }

    /// Total local logical-pixel rectangle painted by the layer's own plane
    /// (`cache_bounds`, which already includes `ink_overflow`) together with
    /// its outer `box_shadow`s (anchored to `content_bounds`) and
    /// `text_shadow`s (anchored to `cache_bounds`), before CSS `filter`.
    pub(crate) fn painted_bounds(
        &self,
        content_bounds: Rectangle,
        cache_bounds: Rectangle,
    ) -> Rectangle {
        let mut rect = self.text_shadow_outset().expand_rect(cache_bounds);
        let box_outset = self.box_shadow_outset();
        if !box_outset.is_zero() {
            rect = rect.union(&box_outset.expand_rect(content_bounds));
        }
        rect
    }

    /// Local logical-pixel outset painted outside the layer's border box
    /// (`content_bounds`) by own-plane decorative effects before CSS `filter`:
    /// host-declared `ink_overflow` plus any `text_shadow` outset (which reads
    /// the recorded plane covering `ink_overflow`), unioned with outer
    /// `box_shadow` outset (anchored to `content_bounds`).
    pub(crate) fn ink_outset(&self) -> InkOutset {
        self.ink_overflow
            .add(self.text_shadow_outset())
            .union(self.box_shadow_outset())
    }

    /// Total logical-pixel outset around the layer's layout box at `scale`,
    /// combining [`Self::ink_outset`] with any CSS `filter` outset.
    pub(crate) fn bounds_outset(&self, scale: f32) -> InkOutset {
        let own = self.ink_outset();
        if self.filter.is_identity() {
            return own;
        }
        let probe = Rectangle::new(Point::ORIGIN, Size::ZERO);
        let grown = crate::effect::extent(&self.filter, probe, scale);
        let filter_outset = InkOutset {
            left: (-grown.x).max(0.0),
            top: (-grown.y).max(0.0),
            right: (grown.x + grown.width).max(0.0),
            bottom: (grown.y + grown.height).max(0.0),
        };
        InkOutset {
            left: own.left + filter_outset.left,
            top: own.top + filter_outset.top,
            right: own.right + filter_outset.right,
            bottom: own.bottom + filter_outset.bottom,
        }
    }

    /// Local-space hit-test predicate for CSS `clip-path` alone.
    ///
    /// CSS `mask` NEVER clips pointer events and is deliberately ignored here.
    pub(crate) fn hit_test_clip_path(&self, bounds: Rectangle, point: Point) -> bool {
        if !self.has_clip_path() {
            return true;
        }
        self.clip_path.contains_in(point, bounds)
    }

    /// Local-space hit-test predicate evaluated in the layer's layout space.
    ///
    /// Rejects pointer hits outside rounded corners (normalised per CSS
    /// Backgrounds 3, matching rendering and 3D context hit-testing) and
    /// outside CSS `clip-path` (CSS Masking 1 §6.1). CSS `mask` never clips
    /// pointer hit-testing.
    pub(crate) fn hit_test_local(&self, bounds: Rectangle, point: Point) -> bool {
        if self.has_corners()
            && !crate::geometry::point_in_corners(point, bounds, self.corners.radii())
        {
            return false;
        }
        self.hit_test_clip_path(bounds, point)
    }

    /// Whether rounded corners are cut in source space (before any composite
    /// warp) rather than in destination space by the GPU genie shader.
    ///
    /// This holds whenever a non-identity CSS `filter`, an active `clip-path`
    /// or `mask`, an outer `box_shadow`, or a `text_shadow` runs:
    /// - CSS `filter`, `clip-path`/`mask`, and fused `text_shadow` cut corners
    ///   via `CornerMask` before filtering/masking and clear corners on the
    ///   warped output.
    /// - Outer `box_shadow` and surface `text_shadow` cut corners inside the
    ///   pre-composite surface (`corners_in_surface`) so shadows outside the
    ///   rounded box stay unclipped, and clear corners on the warped output.
    pub(crate) fn rounds_corners_before_warp(&self) -> bool {
        !self.filter.is_identity()
            || self.has_clip_or_mask()
            || self.has_outer_box_shadow()
            || self.has_text_shadow()
    }

    /// Whether rounded corners are clipped in destination space by the GPU
    /// genie shader (`warp.wgsl`) rather than in source space.
    ///
    /// On `Backend::Wgpu`, a live genie skips the source-space `coverage()`
    /// mask and rounds in destination space inside `sample_warp_geometry` only
    /// when [`rounds_corners_before_warp`](Self::rounds_corners_before_warp) is
    /// `false`. On `Backend::TinySkia`, genie falls back to an affine scale
    /// with source-space `rounded_coverage`.
    pub(crate) fn clips_corners_in_warp_destination(
        &self,
        backend: crate::renderer::Backend,
    ) -> bool {
        backend == crate::renderer::Backend::Wgpu
            && self.warp.is_live()
            && !self.rounds_corners_before_warp()
    }
}

/// One stage a layer and its members pass through as one picture, before
/// that picture is composited into the parent: the group stage of the
/// effect pipeline (CSS Compositing 1 §3, Filter Effects 1 §5, Filter
/// Effects 2 §3), in paint order.
///
/// `render` folds these in order; an effect that groups (a mask, a
/// clip-path, a blend mode, a box shadow under the content) becomes a
/// variant here, and the exhaustive `match` there is a compile error until
/// it is drawn. What applies as the picture is composited (opacity, corners,
/// a warp, a morph's crop) is the composite's (`Picture::composite`), not a
/// stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GroupOp {
    /// `backdrop-filter`: the backdrop under it read, filtered and painted,
    /// with it and its members (one picture, filtered by its CSS `filter`
    /// and/or `clip-path`/`mask` if it has them) over it, drawn as one
    /// composition run. Groups whatever follows.
    Backdrop,
    /// Its CSS `filter` (and fused `clip-path`/`mask` when present), over it
    /// and its members as one picture.
    Filter,
    /// CSS `clip-path` and/or `mask` without a CSS `filter` (fused into the
    /// single-pass masked output).
    ClipMask,
    /// A grouping property: it and its members as one picture.
    Group,
}

impl VisualEffects {
    /// The group stages these effects put a layer through, in order:
    /// `grouped` when a grouping property applies, `members` when it has
    /// any. A layer with none is drawn plane by plane.
    pub(crate) fn group_ops(&self, grouped: bool, members: bool) -> impl Iterator<Item = GroupOp> {
        let Self {
            filter,
            backdrop,
            box_shadow,
            text_shadow,
            clip_path,
            mask,
            // Applied at the composite, own_cache, or via `grouped`.
            blend: _,
            isolation: _,
            corners: _,
            warp: _,
            morph: _,
            opacity: _,
            ink_overflow: _,
        } = self;
        let has_filter = !filter.is_identity();
        let has_box = !box_shadow.is_invisible();
        let has_text = !text_shadow.is_invisible();
        let has_clip_mask = !clip_path.is_none() || !mask.is_none();
        // In order; no allocation, as every node asks every frame.
        let ops = if backdrop.is_some() {
            // The run draws the group and its filter/mask itself.
            [Some(GroupOp::Backdrop), None, None]
        } else {
            let filter_stage = (has_filter || (has_text && !has_box)).then_some(GroupOp::Filter);
            let clip_mask_stage =
                (has_clip_mask && filter_stage.is_none()).then_some(GroupOp::ClipMask);
            [
                filter_stage,
                clip_mask_stage,
                ((grouped && members) || has_box).then_some(GroupOp::Group),
            ]
        };
        ops.into_iter().flatten()
    }
}

/// A node's [`Picture`], read and written whole as a `Cell` would be (it
/// is `Clone`, not `Copy`: its composite may carry a shared clip).
#[derive(Debug, Default)]
pub(crate) struct PictureCell(std::cell::RefCell<Option<Picture>>);

impl PictureCell {
    /// A copy of the picture.
    pub(crate) fn get(&self) -> Option<Picture> {
        self.0.borrow().clone()
    }

    /// Replaces the picture.
    pub(crate) fn set(&self, picture: Option<Picture>) {
        *self.0.borrow_mut() = picture;
    }
}

/// What a layer draws, in its parent's layout space: written by the layer
/// whenever it is updated or drawn.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Picture {
    /// The authored layout box's origin in this picture's layout space.
    /// This remains distinct from `geometry.cache_bounds`: overflow may
    /// extend before the layout box and must not redefine source-local S.
    pub(crate) layout_origin: Point,
    /// Where and how large its texture is.
    pub(crate) geometry: CompositeGeometry,
    /// What of the texture is shown: the content, or a morph's crop.
    pub(crate) content: Rectangle,
    /// A morph's crop, which the composite is cut to: its frame on screen.
    pub(crate) crop: Option<Rectangle>,
    /// How the texture is composited: its map (snapped, morph included),
    /// opacity, corners, warp and kernel. The map is from the layer's own
    /// layout space to its parent's.
    pub(crate) composite: Composite,
    /// The map its members are carried by: the layer's own placement,
    /// snapped as drawn, without a morph.
    pub(crate) children: Matrix3d,
    /// The perspective its members are seen through, in its layout space.
    pub(crate) perspective: Option<Matrix3d>,
    /// Whether it keeps its members in 3D.
    pub(crate) preserves: bool,
    /// Whether a grouping property makes it and its members one picture.
    pub(crate) grouped: bool,
    pub(crate) backface: BackfaceVisibility,
    /// Nothing to draw: fully transparent, or a morph with nothing showing.
    pub(crate) hidden: bool,
    /// For a group surface's grid (see `surface_picture`): the layer's own
    /// extent it was grown from to hold its members' overflow. Its corner
    /// is where the texels of every level of the surface's tiles are
    /// anchored (`anchored`), and the surface's quadtree has every level
    /// (`visible_tiles`), so that how far the members reach — to the left
    /// or the top, or anywhere — never moves a level's texels or caps the
    /// level a view gets. `None`: a layer's own grid, anchored at its
    /// corner, its levels its extent's.
    pub(crate) grown_from: Option<Rectangle>,
    /// Unified visual effects (CSS filter, backdrop filter, corners, warp,
    /// morph, opacity) and their isolation / bounds / hit-testing hooks.
    pub(crate) effects: VisualEffects,
}

/// Where a member lies in its parent's content: the translations and the
/// clip layers of the content between the two.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Attachment {
    /// From the parent's layout space to the member's.
    pub(crate) relative: Transformation,
    /// The clips between, as one rectangle in the parent's layout space.
    pub(crate) clip: Option<Rectangle>,
}

impl Default for Attachment {
    fn default() -> Self {
        Self {
            relative: Transformation::IDENTITY,
            clip: None,
        }
    }
}

/// How a node's own plane is drawn, chosen from the layer's settings and
/// size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Strategy {
    /// One recorded texture.
    #[default]
    Texture,
    /// The content drawn directly, from its display list, at the layer's
    /// place (`live_at_rest`).
    Live,
    /// Content too large for one texture: recorded, through its own
    /// drawing, into the tiles of a quadtree over what is visible, coarser
    /// where it is minified.
    Tiled,
}

/// Whether `a` and `b` draw the same: [`same_content`], placed the same.
pub(super) fn same_picture(a: &Picture, b: &Picture) -> bool {
    a.composite == b.composite && a.children == b.children && same_content(a, b)
}

/// [`same_picture`] but for where and how the picture is composited
/// (`Picture::composite`: its transform, opacity, clip, warp, quality; and
/// `children`, the same placement its members are carried by in its
/// parent's space): what its own content and a filter of it depend on. The
/// texture's geometry (scale, extent, grid) stays: the content is recorded
/// on it; and a group surface holds its members in the layer's own layout
/// space, which neither placement moves.
///
/// Both pictures are destructured without `..`: a field added to `Picture`
/// or `VisualEffects` is a compile error here until it is compared (or
/// named as a placement only).
pub(super) fn same_content(a: &Picture, b: &Picture) -> bool {
    let Picture {
        // Placement only: where the layout box is, how it is composited,
        // how its members are carried, and a surface grid's anchor.
        layout_origin: _,
        geometry,
        content,
        crop,
        composite: _,
        children: _,
        perspective,
        preserves,
        grouped,
        backface,
        hidden,
        grown_from: _,
        effects,
    } = a;
    *geometry == b.geometry
        && *content == b.content
        && *crop == b.crop
        && *perspective == b.perspective
        && *preserves == b.preserves
        && *grouped == b.grouped
        && *backface == b.backface
        && *hidden == b.hidden
        && same_drawn_effects(effects, &b.effects)
}

/// Whether two layers' effects draw their picture the same, before it is
/// composited: what a layer's filter, backdrop filter, shadows, and declared
/// ink overflow draw is its picture too, so a change reaches every surface
/// built from its version.
fn same_drawn_effects(a: &VisualEffects, b: &VisualEffects) -> bool {
    let VisualEffects {
        filter,
        backdrop,
        box_shadow,
        text_shadow,
        isolation,
        clip_path,
        mask,
        ink_overflow,
        // Applied at the composite (`Picture::composite`), except when
        // box shadows or clip-path/mask bake corners into the layer's surface
        // or filter job; the morph by the picture's crop.
        blend: _,
        corners,
        warp: _,
        morph: _,
        opacity: _,
    } = a;
    filter.exact_eq(&b.filter)
        && *backdrop == b.backdrop
        && box_shadow.exact_eq(&b.box_shadow)
        && text_shadow.exact_eq(&b.text_shadow)
        && *isolation == b.isolation
        && clip_path.exact_eq(&b.clip_path)
        && mask.exact_eq(&b.mask)
        && ink_overflow.exact_eq(b.ink_overflow)
        && (!(a.has_box_shadow()
            || b.has_box_shadow()
            || a.has_clip_or_mask()
            || b.has_clip_or_mask())
            || *corners == b.corners)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_animate::filter::Filter;
    use iced_animate::values::Length;

    #[test]
    fn default_effects_require_no_isolation_and_allow_live_draw() {
        let fx = VisualEffects::default();
        assert_eq!(fx.isolation_scope(), IsolationScope::None);
        assert!(!fx.requires_isolation());
        assert!(!fx.forces_grouped());
        assert!(!fx.flattens_3d());
        assert!(fx.supports_live_draw());
        assert!(fx.ink_outset().is_zero());
        assert!(fx.bounds_outset(2.0).is_zero());
        assert!(fx.hit_test_local(Rectangle::with_size(Size::new(10.0, 10.0)), Point::ORIGIN));
    }

    #[test]
    fn identity_filter_is_passive_root_and_flattens_3d_without_grouping() {
        let fx = VisualEffects {
            filter: FilterList::new([Filter::Invert(0.0)]),
            ..VisualEffects::default()
        };
        assert_eq!(fx.isolation_scope(), IsolationScope::PassiveRoot);
        assert!(fx.requires_isolation());
        assert!(!fx.forces_grouped());
        assert!(fx.flattens_3d());
        assert!(fx.supports_live_draw());
    }

    #[test]
    fn opacity_filter_backdrop_morph_and_corners_match_css_semantics() {
        let faded = VisualEffects {
            opacity: 0.5,
            ..VisualEffects::default()
        };
        assert_eq!(faded.isolation_scope(), IsolationScope::EffectGroup);
        assert!(faded.requires_isolation());
        assert!(faded.forces_grouped());
        assert!(faded.flattens_3d());
        assert!(!faded.supports_live_draw());

        let rounded = VisualEffects {
            corners: iced_animate::Corners::from(8.0),
            ..VisualEffects::default()
        };
        // Corners group and flatten 3D, and disallow live draw, but are NOT a backdrop root.
        assert_eq!(rounded.isolation_scope(), IsolationScope::None);
        assert!(!rounded.requires_isolation());
        assert!(rounded.forces_grouped());
        assert!(rounded.flattens_3d());
        assert!(!rounded.supports_live_draw());

        let blurred = VisualEffects {
            filter: FilterList::new([Filter::Blur(Length::px(4.0))]),
            ..VisualEffects::default()
        };
        assert_eq!(blurred.isolation_scope(), IsolationScope::EffectGroup);
        let outset = blurred.bounds_outset(1.0);
        assert!(outset.left > 0.0 && outset.top > 0.0 && outset.right > 0.0 && outset.bottom > 0.0);

        let backdrop = VisualEffects {
            backdrop: Some((
                FilterList::new([Filter::Invert(0.0)]),
                Backdrop::root().into(),
            )),
            ..VisualEffects::default()
        };
        assert_eq!(backdrop.isolation_scope(), IsolationScope::EffectGroup);
        assert!(backdrop.requires_isolation());
        assert!(backdrop.flattens_3d());
        assert!(!backdrop.supports_live_draw());
    }

    #[test]
    fn ink_outset_expands_rect_and_unions_edges() {
        let a = InkOutset {
            left: 2.0,
            top: 4.0,
            right: 6.0,
            bottom: 8.0,
        };
        let b = InkOutset {
            left: 5.0,
            top: 1.0,
            right: 3.0,
            bottom: 10.0,
        };
        let u = a.union(b);
        assert_eq!(
            u,
            InkOutset {
                left: 5.0,
                top: 4.0,
                right: 6.0,
                bottom: 10.0
            }
        );
        let rect = Rectangle::new(Point::new(10.0, 20.0), Size::new(100.0, 50.0));
        assert_eq!(
            u.expand_rect(rect),
            Rectangle::new(Point::new(5.0, 16.0), Size::new(111.0, 64.0))
        );
    }

    #[test]
    fn hit_test_local_respects_rounded_corners_and_css_normalisation() {
        let bounds = Rectangle::with_size(Size::new(40.0, 40.0));

        // Zero radii leave flat hit-testing unclipped (including overflow).
        let square = VisualEffects::default();
        assert!(square.hit_test_local(bounds, Point::new(2.0, 2.0)));
        assert!(square.hit_test_local(bounds, Point::new(-5.0, 20.0)));

        // Circle of radius 20 on a 40×40 box: corners at (2, 2) are clipped,
        // centre at (20, 20) and interior points within radius 20 hit.
        let circle = VisualEffects {
            corners: iced_animate::Corners::from(20.0),
            ..VisualEffects::default()
        };
        assert!(!circle.hit_test_local(bounds, Point::new(2.0, 2.0)));
        assert!(!circle.hit_test_local(bounds, Point::new(38.0, 2.0)));
        assert!(!circle.hit_test_local(bounds, Point::new(2.0, 38.0)));
        assert!(!circle.hit_test_local(bounds, Point::new(38.0, 38.0)));
        assert!(!circle.hit_test_local(bounds, Point::new(-1.0, 20.0)));
        assert!(circle.hit_test_local(bounds, Point::new(20.0, 20.0)));
        assert!(circle.hit_test_local(bounds, Point::new(20.0, 0.0)));
        // Distance from (20, 20) to (6, 6) is 14*sqrt(2) ≈ 19.80 <= 20.
        assert!(circle.hit_test_local(bounds, Point::new(6.0, 6.0)));

        // Oversized radii are normalised per CSS Backgrounds 3 (clamped to 20).
        let oversized = VisualEffects {
            corners: iced_animate::Corners::from(100.0),
            ..VisualEffects::default()
        };
        assert!(!oversized.hit_test_local(bounds, Point::new(2.0, 2.0)));
        assert!(oversized.hit_test_local(bounds, Point::new(6.0, 6.0)));
        assert!(oversized.hit_test_local(bounds, Point::new(20.0, 20.0)));

        // Infinite radius normalises to a circle/capsule rather than NaN.
        let infinite = VisualEffects {
            corners: iced_animate::Corners::from(f32::INFINITY),
            ..VisualEffects::default()
        };
        assert!(!infinite.hit_test_local(bounds, Point::new(2.0, 2.0)));
        assert!(infinite.hit_test_local(bounds, Point::new(20.0, 20.0)));

        // Asymmetric radii: only top-left is rounded (radius 40 covers whole box).
        let top_left_only = VisualEffects {
            corners: iced_core::border::Radius {
                top_left: 40.0,
                top_right: 0.0,
                bottom_right: 0.0,
                bottom_left: 0.0,
            }
            .into(),
            ..VisualEffects::default()
        };
        assert!(!top_left_only.hit_test_local(bounds, Point::new(2.0, 2.0)));
        assert!(top_left_only.hit_test_local(bounds, Point::new(38.0, 2.0)));
        assert!(top_left_only.hit_test_local(bounds, Point::new(2.0, 38.0)));
        assert!(top_left_only.hit_test_local(bounds, Point::new(38.0, 38.0)));

        // Elliptical: 20 wide, 10 tall. (3, 3) lies outside that ellipse
        // (((20-3)/20)^2 + ((10-3)/10)^2 = 1.21), (8, 6) inside (0.52), and
        // (4, 12) is below the arc altogether. Exact geometry, no tolerance.
        let oval = VisualEffects {
            corners: iced_animate::Corners::uniform(20.0, 10.0),
            ..VisualEffects::default()
        };
        assert!(!oval.hit_test_local(bounds, Point::new(3.0, 3.0)));
        assert!(oval.hit_test_local(bounds, Point::new(8.0, 6.0)));
        assert!(oval.hit_test_local(bounds, Point::new(4.0, 12.0)));
    }

    #[test]
    fn clips_corners_in_warp_destination_matches_backend_and_filter_state() {
        use crate::renderer::Backend;
        use crate::warp::{Genie, GenieShape};

        let live_genie = Warp::Genie(Genie::new(0.5, GenieShape::default()));
        let open_genie = Warp::Genie(Genie::new(1.0, GenieShape::default()));

        let unfiltered_live = VisualEffects {
            corners: iced_animate::Corners::from(40.0),
            warp: live_genie,
            ..VisualEffects::default()
        };
        assert!(unfiltered_live.clips_corners_in_warp_destination(Backend::Wgpu));
        assert!(!unfiltered_live.clips_corners_in_warp_destination(Backend::TinySkia));

        // Non-identity CSS filter bakes corners in source space before warping.
        let filtered_live = VisualEffects {
            filter: FilterList::new([Filter::Blur(Length::px(4.0))]),
            corners: iced_animate::Corners::from(40.0),
            warp: live_genie,
            ..VisualEffects::default()
        };
        assert!(!filtered_live.clips_corners_in_warp_destination(Backend::Wgpu));
        assert!(!filtered_live.clips_corners_in_warp_destination(Backend::TinySkia));

        // Identity filter still warps unfiltered corners in destination space on Wgpu.
        let identity_filtered_live = VisualEffects {
            filter: FilterList::new([Filter::Invert(0.0)]),
            corners: iced_animate::Corners::from(40.0),
            warp: live_genie,
            ..VisualEffects::default()
        };
        assert!(identity_filtered_live.clips_corners_in_warp_destination(Backend::Wgpu));

        // Open genie is not live -> source space.
        let open = VisualEffects {
            corners: iced_animate::Corners::from(40.0),
            warp: open_genie,
            ..VisualEffects::default()
        };
        assert!(!open.clips_corners_in_warp_destination(Backend::Wgpu));

        // Outer box_shadow rounds corners inside the pre-composite surface
        // (source space) before warping on Wgpu.
        let outer_shadow_live = VisualEffects {
            box_shadow: iced_animate::shadow::BoxShadowList::from(
                iced_animate::shadow::BoxShadow::new(
                    iced_core::Vector::new(0.0, 12.0),
                    iced_core::Color::BLACK,
                ),
            ),
            corners: iced_animate::Corners::from(40.0),
            warp: live_genie,
            ..VisualEffects::default()
        };
        assert!(!outer_shadow_live.clips_corners_in_warp_destination(Backend::Wgpu));
        assert!(!outer_shadow_live.clips_corners_in_warp_destination(Backend::TinySkia));

        // Inset-only box_shadow stays inside the border box so unfiltered live
        // genie still clips corners in destination space on Wgpu.
        let inset_shadow_live = VisualEffects {
            box_shadow: iced_animate::shadow::BoxShadowList::from(
                iced_animate::shadow::BoxShadow::new(
                    iced_core::Vector::new(0.0, 6.0),
                    iced_core::Color::BLACK,
                )
                .inset(),
            ),
            corners: iced_animate::Corners::from(40.0),
            warp: live_genie,
            ..VisualEffects::default()
        };
        assert!(inset_shadow_live.clips_corners_in_warp_destination(Backend::Wgpu));
        assert!(!inset_shadow_live.clips_corners_in_warp_destination(Backend::TinySkia));

        // text_shadow rounds corners in source space (via CornerMask or surface)
        // before warping on Wgpu.
        let text_shadow_live = VisualEffects {
            text_shadow: iced_animate::shadow::TextShadowList::from(
                iced_animate::shadow::TextShadow::new(
                    iced_core::Vector::new(8.0, 0.0),
                    iced_core::Color::BLACK,
                ),
            ),
            corners: iced_animate::Corners::from(40.0),
            warp: live_genie,
            ..VisualEffects::default()
        };
        assert!(!text_shadow_live.clips_corners_in_warp_destination(Backend::Wgpu));
        assert!(!text_shadow_live.clips_corners_in_warp_destination(Backend::TinySkia));
    }

    #[test]
    fn group_ops_follow_css_order() {
        use super::GroupOp;
        let plain = VisualEffects::default();
        assert_eq!(plain.group_ops(false, true).count(), 0);
        assert!(plain.group_ops(true, true).eq([GroupOp::Group]));
        // A group with no members is its own plane alone.
        assert_eq!(plain.group_ops(true, false).count(), 0);
        let blurred = VisualEffects {
            filter: FilterList::new([Filter::Invert(1.0)]),
            ..VisualEffects::default()
        };
        assert!(
            blurred
                .group_ops(true, true)
                .eq([GroupOp::Filter, GroupOp::Group])
        );

        let boxed = VisualEffects {
            box_shadow: BoxShadowList::from(iced_animate::shadow::BoxShadow::new(
                iced_core::Vector::new(2.0, 4.0),
                iced_core::Color::BLACK,
            )),
            ..VisualEffects::default()
        };
        assert!(boxed.group_ops(false, false).eq([GroupOp::Group]));

        let texted = VisualEffects {
            text_shadow: TextShadowList::from(iced_animate::shadow::TextShadow::new(
                iced_core::Vector::new(1.0, 2.0),
                iced_core::Color::BLACK,
            )),
            ..VisualEffects::default()
        };
        assert!(texted.group_ops(false, false).eq([GroupOp::Filter]));

        let both = VisualEffects {
            box_shadow: boxed.box_shadow.clone(),
            text_shadow: texted.text_shadow.clone(),
            ..VisualEffects::default()
        };
        assert!(both.group_ops(false, false).eq([GroupOp::Group]));
    }

    #[test]
    fn shadows_and_ink_overflow_match_css_isolation_and_outset_rules() {
        use iced_animate::shadow::{BoxShadow, TextShadow};
        use iced_core::{Color, Padding, Vector};

        let outer = BoxShadow::new(Vector::new(4.0, -2.0), Color::BLACK)
            .with_blur_radius(10.0)
            .with_spread(3.0);
        let inset = BoxShadow::new(Vector::new(10.0, 10.0), Color::BLACK)
            .with_blur_radius(20.0)
            .with_spread(10.0)
            .inset();
        let text = TextShadow::new(Vector::new(-6.0, 8.0), Color::BLACK).with_blur_radius(4.0);
        let fx = VisualEffects {
            box_shadow: BoxShadowList::new([outer, inset]),
            text_shadow: TextShadowList::from(text),
            ink_overflow: InkOutset::from_padding(Padding {
                top: 2.0,
                right: 30.0,
                bottom: 0.0,
                left: 1.0,
            }),
            ..VisualEffects::default()
        };
        // Shadows do not establish a backdrop root, do not force grouping, and
        // do not flatten preserve-3d, but disallow live draw.
        assert_eq!(fx.isolation_scope(), IsolationScope::None);
        assert!(!fx.requires_isolation());
        assert!(!fx.forces_grouped());
        assert!(!fx.flattens_3d());
        assert!(!fx.supports_live_draw());
        assert!(fx.has_outer_box_shadow());
        assert!(fx.has_inset_box_shadow());
        assert!(fx.has_box_shadow());
        assert!(fx.has_text_shadow());

        // Outer shadow: sigma = 5, pad = 3.5*5 + 1 = 18.5, + spread 3 = 21.5.
        //   left = 21.5 - 4 = 17.5, top = 21.5 + 2 = 23.5, right = 25.5, bottom = 19.5.
        // Inset shadow contributes 0.
        // Text shadow: sigma = 2, pad = 3.5*2 + 1 = 8.0.
        //   left = 8 + 6 = 14, top = 8 - 8 = 0, right = 8 - 6 = 2, bottom = 8 + 8 = 16.
        // Ink overflow + text shadow (anchored to recorded plane):
        //   left = 1 + 14 = 15, top = 2 + 0 = 2, right = 30 + 2 = 32, bottom = 0 + 16 = 16.
        // Union with outer box shadow (anchored to border box):
        //   left = 17.5, top = 23.5, right = 32.0, bottom = 19.5.
        let outset = fx.ink_outset();
        assert_eq!(outset.left, 17.5);
        assert_eq!(outset.top, 23.5);
        assert_eq!(outset.right, 32.0);
        assert_eq!(outset.bottom, 19.5);

        // painted_bounds must NOT double-count ink_overflow already present in cache_bounds.
        let content = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let cache = fx.ink_overflow.expand_rect(content);
        let painted = fx.painted_bounds(content, cache);
        assert_eq!(painted.x, -17.5);
        assert_eq!(painted.y, -23.5);
        assert_eq!(painted.x + painted.width, 132.0);
        assert_eq!(painted.y + painted.height, 119.5);

        // Huge padding clamps to MAX_INK_OVERFLOW and expand_rect stays finite.
        let huge = InkOutset::from_padding(Padding::new(f32::MAX));
        assert_eq!(huge.left, MAX_INK_OVERFLOW);
        let expanded = InkOutset {
            left: f32::MAX,
            top: f32::MAX,
            right: f32::MAX,
            bottom: f32::MAX,
        }
        .expand_rect(content);
        assert!(
            [
                expanded.x,
                expanded.y,
                expanded.width,
                expanded.height,
                expanded.x + expanded.width,
                expanded.y + expanded.height,
            ]
            .iter()
            .all(|v| v.is_finite())
        );
    }

    #[test]
    fn blend_mode_and_isolation_match_css_compositing_rules() {
        let plain = VisualEffects::default();
        assert_eq!(plain.isolation_scope(), IsolationScope::None);
        assert!(!plain.isolates_blending());
        assert!(!plain.forces_grouped());
        assert!(!plain.flattens_3d());
        assert!(plain.supports_live_draw());

        // Non-normal mix-blend-mode establishes an EffectGroup backdrop root,
        // isolates blending, forces grouping, flattens preserve-3d, and
        // disallows live draw.
        let blended = VisualEffects {
            blend: BlendMode::Multiply,
            ..VisualEffects::default()
        };
        assert_eq!(blended.isolation_scope(), IsolationScope::EffectGroup);
        assert!(blended.requires_isolation());
        assert!(blended.isolates_blending());
        assert!(blended.forces_grouped());
        assert!(blended.flattens_3d());
        assert!(!blended.supports_live_draw());
        // `blend` is composite-tier, so drawn effects remain equal to `plain`.
        assert!(same_drawn_effects(&plain, &blended));

        // `isolation: isolate` does NOT establish a backdrop root, does NOT
        // unconditionally force grouping on its own, DOES isolate blending,
        // DOES flatten preserve-3d, and disallows live draw.
        let isolated = VisualEffects {
            isolation: Isolation::Isolate,
            ..VisualEffects::default()
        };
        assert_eq!(isolated.isolation_scope(), IsolationScope::None);
        assert!(!isolated.requires_isolation());
        assert!(isolated.isolates_blending());
        assert!(!isolated.forces_grouped());
        assert!(isolated.flattens_3d());
        assert!(!isolated.supports_live_draw());
        assert!(!same_drawn_effects(&plain, &isolated));
    }

    #[test]
    fn clip_path_and_mask_match_css_masking_rules() {
        use iced_animate::compositing::clip_path::{ClipPath, ShapeRadius};
        use iced_animate::compositing::mask::{MaskLayer, MaskList};

        let bounds = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let plain = VisualEffects::default();

        // Active `clip-path`: EffectGroup backdrop root, forces grouping,
        // flattens 3D, disallows live draw, rounds corners before warp, emits
        // `GroupOp::ClipMask`, and clips local hit-testing.
        let clipped = VisualEffects {
            clip_path: ClipPath::circle(
                ShapeRadius::px(25.0),
                iced_animate::compositing::Position::center(),
            ),
            ..VisualEffects::default()
        };
        assert_eq!(clipped.isolation_scope(), IsolationScope::EffectGroup);
        assert!(clipped.requires_isolation());
        assert!(clipped.forces_grouped());
        assert!(clipped.flattens_3d());
        assert!(!clipped.supports_live_draw());
        assert!(clipped.rounds_corners_before_warp());
        assert_eq!(
            clipped.group_ops(true, false).collect::<Vec<_>>(),
            vec![GroupOp::ClipMask]
        );
        assert!(!same_drawn_effects(&plain, &clipped));
        assert!(clipped.hit_test_local(bounds, Point::new(50.0, 50.0)));
        assert!(!clipped.hit_test_local(bounds, Point::new(5.0, 5.0)));

        // Active `mask`: same grouping/isolation/pipeline properties, but MUST
        // NEVER clip local hit-testing!
        let transparent_px = vec![0_u8; 4];
        let masked = VisualEffects {
            mask: MaskList::from(MaskLayer::image(iced_core::image::Handle::from_rgba(
                1,
                1,
                transparent_px,
            ))),
            ..VisualEffects::default()
        };
        assert_eq!(masked.isolation_scope(), IsolationScope::EffectGroup);
        assert!(masked.forces_grouped());
        assert!(masked.flattens_3d());
        assert!(!masked.supports_live_draw());
        assert!(masked.rounds_corners_before_warp());
        assert_eq!(
            masked.group_ops(true, false).collect::<Vec<_>>(),
            vec![GroupOp::ClipMask]
        );
        assert!(!same_drawn_effects(&plain, &masked));
        // Even with a fully transparent mask, local hit-testing passes everywhere.
        assert!(masked.hit_test_local(bounds, Point::new(5.0, 5.0)));
        assert!(masked.hit_test_local(bounds, Point::new(50.0, 50.0)));
    }
}
