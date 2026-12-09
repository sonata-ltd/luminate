//! A retained layer's [`Picture`], its [`VisualEffects`], [`IsolationScope`],
//! [`Attachment`], and drawing [`Strategy`].
//!
//! [`VisualEffects`] is the single source of truth for effect capability
//! queries (isolation scope, grouping, 3D flattening, live-draw eligibility,
//! local ink/filter bounds outset, and local hit-test clipping) shared by
//! [`Layer`](crate::Layer) and the retained scene graph.

use iced_animate::filter::FilterList;
use iced_animate::transform::Matrix3d;
use iced_animate::transform::scene::BackfaceVisibility;
use iced_core::{Point, Rectangle, Size, Transformation};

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

    /// Component-wise maximum of two outsets.
    #[allow(dead_code)] // forward hook for Item 5 multi-shadow ink-bounds union
    pub(crate) fn union(self, other: Self) -> Self {
        Self {
            left: self.left.max(other.left),
            top: self.top.max(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }

    /// Expands `rect` outward by this outset in logical pixels.
    pub(crate) fn expand_rect(self, rect: Rectangle) -> Rectangle {
        if self.is_zero() {
            return rect;
        }
        let left = self.left.max(0.0);
        let top = self.top.max(0.0);
        let right = self.right.max(0.0);
        let bottom = self.bottom.max(0.0);
        Rectangle {
            x: rect.x - left,
            y: rect.y - top,
            width: rect.width + left + right,
            height: rect.height + top + bottom,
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

    /// The isolation scope established by these effects (CSS Filter Effects 2 §3).
    ///
    /// Opacity below one, a non-identity filter, any backdrop filter, a live
    /// warp, or an active morph establishes an [`IsolationScope::EffectGroup`].
    /// A non-`none` identity filter (e.g. `invert(0)`) establishes a
    /// [`IsolationScope::PassiveRoot`]. Rounded corners do not establish a
    /// backdrop root, matching CSS.
    pub(crate) fn isolation_scope(&self) -> IsolationScope {
        if self.opacity < 1.0
            || !self.filter.is_identity()
            || self.backdrop.is_some()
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

    /// Whether a grouping property requires this layer and its members to be
    /// composited as one picture (`Layer::grouped`).
    pub(crate) fn forces_grouped(&self) -> bool {
        self.opacity < 1.0
            || self.has_corners()
            || self.warp.is_live()
            || self.morph
            || !self.filter.is_identity()
    }

    /// Whether these effects force `transform-style: preserve-3d` to a used
    /// style of `flat` (CSS Transforms 2 §7.1 + backdrop-filter interop).
    pub(crate) fn flattens_3d(&self) -> bool {
        self.forces_grouped() || self.requires_isolation()
    }

    /// Whether these effects allow the layer to be drawn live directly without
    /// an intermediate texture (`Layer::live_at_rest`).
    pub(crate) fn supports_live_draw(&self) -> bool {
        self.opacity >= 1.0
            && self.filter.is_identity()
            && self.backdrop.is_none()
            && !self.warp.is_live()
            && !self.morph
            && !self.has_corners()
    }

    /// Local logical-pixel outset painted outside the layer's own layout box
    /// by own-plane decorative effects before filtering.
    ///
    /// Hook for future own-plane ink-overflow effects (`box-shadow`,
    /// `text-shadow`): returning a non-zero outset here expands own-plane
    /// extent, culling, damage, and group surface bounds from one place.
    #[allow(clippy::unused_self)] // extension hook for own-plane shadows
    pub(crate) fn ink_outset(&self) -> InkOutset {
        InkOutset::ZERO
    }

    /// Total logical-pixel outset around the layer's layout box at `scale`,
    /// combining [`Self::ink_outset`] with any CSS `filter` outset.
    #[allow(dead_code)] // forward hook for Item 5 shadow + filter bounds queries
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

    /// Local-space hit-test predicate evaluated in the layer's layout space.
    ///
    /// Rejects pointer hits outside rounded corners (normalised per CSS
    /// Backgrounds 3, matching rendering and 3D context hit-testing) and
    /// serves as the hook for future geometric clipping effects (`clip-path`,
    /// `mask`) across both flat and 3D layers.
    pub(crate) fn hit_test_local(&self, bounds: Rectangle, point: Point) -> bool {
        if !self.has_corners() {
            return true;
        }
        crate::geometry::point_in_corners(point, bounds, self.corners.radii())
    }

    /// Whether rounded corners are clipped in destination space by the GPU
    /// genie shader (`warp.wgsl`) rather than in source space.
    ///
    /// On `Backend::Wgpu`, an unfiltered live genie skips the source-space
    /// `coverage()` mask and rounds in destination space inside
    /// `sample_warp_geometry`. When a non-identity CSS filter runs, corners
    /// are cut in source space before filtering and zeroed before warping; on
    /// `Backend::TinySkia`, genie falls back to an affine scale with
    /// source-space `rounded_coverage`.
    pub(crate) fn clips_corners_in_warp_destination(
        &self,
        backend: crate::renderer::Backend,
    ) -> bool {
        backend == crate::renderer::Backend::Wgpu
            && self.warp.is_live()
            && self.filter.is_identity()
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
    /// if it has one) over it, drawn as one composition run. Groups whatever
    /// follows.
    Backdrop,
    /// Its CSS `filter`, over it and its members as one picture.
    Filter,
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
            // Applied at the composite.
            corners: _,
            warp: _,
            morph: _,
            opacity: _,
        } = self;
        // In order; no allocation, as every node asks every frame.
        let ops = if backdrop.is_some() {
            // The run draws the group and its filter itself.
            [Some(GroupOp::Backdrop), None]
        } else {
            [
                (!filter.is_identity()).then_some(GroupOp::Filter),
                (grouped && members).then_some(GroupOp::Group),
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
/// composited: what a layer's filter and backdrop filter draw is its
/// picture too, so a change reaches every surface built from its version.
fn same_drawn_effects(a: &VisualEffects, b: &VisualEffects) -> bool {
    let VisualEffects {
        filter,
        backdrop,
        // Applied at the composite (`Picture::composite`), which carries
        // them; the morph by the picture's crop.
        corners: _,
        warp: _,
        morph: _,
        opacity: _,
    } = a;
    *filter == b.filter && *backdrop == b.backdrop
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
    }
}
