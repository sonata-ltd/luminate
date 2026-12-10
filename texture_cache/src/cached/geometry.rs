//! Snapping, morphs, warps, local/outer transform projections,
//! `inverse_viewport`, and unified [`VisualEffects`] / [`Picture`] construction.

use iced_animate::transform::scene::TransformStyle;
use iced_animate::transform::{
    Affine, Homography, Matrix3d, Transform, TransformList, TransformOrigin,
};
use iced_core::{Point, Rectangle, Size, Vector, renderer};

use crate::filter::FilterQuality;
use crate::geometry;
use crate::morph::MorphFrame;
use crate::node::{self as scene_node, InkOutset, Picture, VisualEffects};
use crate::record::{Composite, SnapshotRenderer};
use crate::renderer::Backend;
use crate::warp::{Genie, Warp};

use super::{Layer, PixelSnap, State};

/// Inverse-projects `viewport` (in the enclosing space) into a layer's local
/// content space so child widgets (`Scrollable`, `TextInput`, `Pager`,
/// clipping `Stack`) clip clicks and queries against the right
/// rectangle.
pub(super) fn inverse_viewport(
    viewport: Rectangle,
    bounds: Rectangle,
    map: Homography,
    morph: Option<MorphFrame>,
    warp: Warp,
    backend: Backend,
) -> Rectangle {
    if !geometry::is_finite(viewport) {
        return viewport;
    }
    let empty = Rectangle::new(bounds.position(), Size::ZERO);
    if viewport.width <= 0.0 || viewport.height <= 0.0 {
        return empty;
    }
    let mut local = if let Some(affine) = map.to_affine() {
        if affine == Affine::IDENTITY {
            viewport
        } else {
            let Some(inv) = affine.inverse() else {
                return empty;
            };
            let Some(rect) = inv.map_bounds(viewport) else {
                return empty;
            };
            rect
        }
    } else {
        let Some(inv) = map.inverse() else {
            return empty;
        };
        if let Some(rect) = inv.map_bounds(viewport) {
            rect
        } else {
            let clipped = crate::clip::ClipPolygon::mapped_rect(map, bounds).and_then(|poly| {
                crate::clip::ClipPolygon::rect(viewport).and_then(|vp| poly.intersect(&vp))
            });
            let Some(clipped) = clipped else {
                return empty;
            };
            let mut min = Point::new(f32::INFINITY, f32::INFINITY);
            let mut max = Point::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
            let mut any = false;
            for &p in clipped.points() {
                if let Some(q) = inv.map_point(p) {
                    min = Point::new(min.x.min(q.x), min.y.min(q.y));
                    max = Point::new(max.x.max(q.x), max.y.max(q.y));
                    any = true;
                }
            }
            if !any {
                return empty;
            }
            let fallback = Rectangle::new(
                min,
                Size::new((max.x - min.x).max(0.0), (max.y - min.y).max(0.0)),
            );
            if geometry::is_finite(fallback) {
                fallback
            } else {
                bounds
            }
        }
    };

    if let Some(morph) = morph {
        if morph.is_empty() {
            return empty;
        }
        let Some(visible) = local.intersection(&morph.frame) else {
            return empty;
        };
        local = Rectangle::new(
            Point::new(
                morph.crop.x + (visible.x - morph.frame.x) / morph.scale,
                morph.crop.y + (visible.y - morph.frame.y) / morph.scale,
            ),
            Size::new(visible.width / morph.scale, visible.height / morph.scale),
        );
        if !geometry::is_finite(local) {
            return empty;
        }
    } else if warp.is_live() {
        if backend == Backend::Wgpu {
            if local.intersection(&bounds).is_none() {
                return empty;
            }
            local = bounds;
        } else {
            let Some(affine) = warp.affine_transform(bounds).map(Affine::from) else {
                return empty;
            };
            let Some(inv) = affine.inverse() else {
                return empty;
            };
            let Some(rect) = inv.map_bounds(local) else {
                return empty;
            };
            local = rect;
        }
    }

    local
}

/// Logical pixels of content padding recorded around the layout bounds, so
/// bilinear filtering at the texture's edge does not clip anti-aliasing.
pub(super) const BLEED: u32 = 2;

/// The corners a morph composites with under `transform`, on a renderer at
/// `scale`.
///
/// The frame crops the content, and an axis-aligned crop is the clip
/// rectangle. Under a rotation or a skew the clip can only be the frame's
/// bounding rectangle, so the crop is left to the mask, which cuts the
/// shape — straight edges included — whenever any corner is round: a radius
/// far below a device pixel makes it cut a square frame exactly. A skew too
/// slight to show across the frame leaves the clip exact enough.
fn morph_corners(morph: MorphFrame, transform: Affine, scale: f32) -> iced_animate::Corners {
    const SQUARE: f32 = 1e-3;
    let corners = morph.corners();
    if geometry::nearly_axis_aligned(transform, morph.frame, scale) || has_corners(corners) {
        corners
    } else {
        iced_animate::Corners::from(SQUARE)
    }
}

/// Whether `corners` round anything at all.
pub(crate) fn has_corners(corners: iced_animate::Corners) -> bool {
    crate::geometry::rounds(corners.radii())
}

impl<Message, Theme, Renderer> Layer<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    /// The morph composited this frame for content at `bounds`, or `None`
    /// at rest.
    pub(super) fn morph_frame(&self, bounds: Rectangle) -> Option<MorphFrame> {
        let effects = self.effects.as_deref()?;
        let (frame, radius) = effects
            .morph
            .as_ref()?
            .shape(bounds, effects.morph_progress.get())?;
        MorphFrame::cover(bounds, frame, radius)
    }

    /// Whether a morph is anywhere but at rest. The same test as
    /// [`Morph::at`](crate::Morph::at)'s, without needing the bounds.
    pub(super) fn is_morphing(&self) -> bool {
        self.effects.as_deref().is_some_and(|effects| {
            effects
                .morph
                .as_ref()
                .is_some_and(|path| !path.at_rest(effects.morph_progress.get()))
        })
    }

    /// The warp composited this frame, built from the anchor and whatever
    /// progress has reached.
    pub(super) fn warp(&self) -> Warp {
        match self.effects.as_deref().and_then(|e| e.warp_shape) {
            None => Warp::None,
            Some(shape) => Warp::Genie(Genie::new(self.warp_progress_value(), shape)),
        }
    }

    /// Whether the transform is still moving. Opacity is deliberately not
    /// part of it: a fade changes no texel phase.
    pub(super) fn is_moving(&self) -> bool {
        self.translate.is_animating()
            || self.scale.is_animating()
            || self
                .transform
                .as_deref()
                .is_some_and(|t| t.transform.is_animating() || t.origin.is_animating())
            || self
                .effects
                .as_deref()
                .is_some_and(|e| e.warp_progress.is_animating() || e.morph_progress.is_animating())
    }

    /// Unified visual effects snapshot for this frame, used as the single
    /// source of truth for grouping, isolation, 3D flattening, live drawing,
    /// ink outset, and local hit testing.
    pub(super) fn visual_effects(&self) -> VisualEffects {
        let raw = self.opacity.get();
        let opacity = if raw.is_nan() || raw <= 0.0 {
            0.0
        } else {
            raw.min(1.0)
        };
        let Some(effects) = self.effects.as_deref() else {
            return VisualEffects {
                opacity,
                ..VisualEffects::default()
            };
        };
        let backdrop_list = effects.backdrop_filter.get();
        VisualEffects {
            filter: effects.filter.get(),
            backdrop: (!backdrop_list.is_none())
                .then_some((backdrop_list, effects.backdrop.clone())),
            box_shadow: effects.box_shadow.get(),
            text_shadow: effects.text_shadow.get(),
            blend: effects.mix_blend_mode.get(),
            isolation: effects.isolation,
            clip_path: effects.clip_path.get(),
            mask: effects.mask.get(),
            ink_overflow: InkOutset::from_padding(effects.ink_overflow),
            corners: effects.corners.get(),
            warp: self.warp(),
            morph: self.is_morphing(),
            opacity,
        }
    }

    /// Whether this frame is drawn live rather than composited from a
    /// texture; see [`Cached::live_at_rest`](crate::Cached::live_at_rest).
    pub(super) fn draws_live(&self, bounds: Rectangle, scale: f32) -> bool {
        self.policy.live_at_rest
            && !self.is_moving()
            && !self.opacity.is_animating()
            // A filter, shadow, blend, clip-path or mask needs the picture's pixels or analytic paint.
            && !self.filter_animating()
            && !self.shadow_animating()
            && !self.blend_animating()
            && !self.clip_mask_animating()
            && self.visual_effects().supports_live_draw()
            // Live drawing goes through iced's own transformations, which
            // only translate and scale uniformly: the map must be one of
            // those to within a negligible fraction of a device pixel
            // anywhere over the content, or live and composited frames
            // would differ.
            && self
                .affine(bounds, scale)
                .is_some_and(|affine| geometry::expressible(affine, bounds, scale).is_some())
    }

    /// The reconstruction kernel this frame composites through: the widget's
    /// own, else the renderer's tier.
    ///
    /// The genie's neck minifies hard, and a cache texture has no mip chain
    /// to minify through. `CatmullRom`'s high-frequency boost makes that
    /// worse rather than better, so a live warp drops to a single bilinear
    /// tap and the configured tier returns at rest.
    ///
    /// A rotated or skewed grid never lands on the device's, so `Snap` has
    /// nothing to snap there — unless the turn or skew moves nothing
    /// visibly across the content at `bounds`.
    ///
    /// Two answers: the tier the geometry is snapped by, and the quality
    /// the composite reads with. An explicit `Snap` (the
    /// widget's own, or `read` being `Snap`: the app-wide override) reads
    /// the nearest texel wherever it lands; the automatic `Snap` (`tier`
    /// `Snap` but `read` not) snaps the same geometry and reads bilinearly.
    /// `tiers` is the renderer's `(filter_quality, read_quality)`.
    fn composite_filter(
        &self,
        (tier, read): (FilterQuality, FilterQuality),
        scale: f32,
        warp: Warp,
        transform: Affine,
        bounds: Rectangle,
    ) -> (FilterQuality, FilterQuality) {
        let filter = self.policy.quality.unwrap_or(tier);
        let reads = self.policy.quality.unwrap_or(read);

        let minifies = (warp.is_live() || self.is_morphing()) && !filter.snaps();
        let off_the_grid =
            filter.snaps() && !geometry::nearly_axis_aligned(transform, bounds, scale);
        let geometry = if minifies || off_the_grid {
            FilterQuality::Bilinear
        } else {
            filter
        };
        let reads = if minifies {
            FilterQuality::Bilinear
        } else {
            reads
        };
        (geometry, reads)
    }

    /// What this layer draws, in its parent's layout space: its texture's
    /// geometry, the map and the rest of the composite it is drawn with,
    /// the map its members are carried by. Computed from its own settings
    /// alone — a parent's perspective is applied by the scene — so that the
    /// scene can draw it without visiting the widget.
    #[allow(clippy::too_many_lines)] // one composite decision, read top to bottom
    pub(super) fn picture(
        &self,
        state: &State,
        bounds: Rectangle,
        scale: f32,
        tiers: (FilterQuality, FilterQuality),
    ) -> Picture {
        let raw = self.opacity.get();
        let transparent = raw.is_nan() || raw <= 0.0;
        let opacity = if transparent { 0.0 } else { raw.min(1.0) };
        let warp = self.warp();
        let flat = self.flat_map_of(self.own_placement(bounds), bounds, scale);
        // A translation the holder carries the layer by (a content stack's
        // slide) moves what is drawn, members included.
        let carried = state.node.lifecycle_state.carried.get();
        let carry = |matrix: Matrix3d| {
            if carried == Vector::ZERO {
                matrix
            } else {
                Matrix3d::with_translation(carried.x, carried.y, 0.0) * matrix
            }
        };
        // The effects as authored (`visual_effects`, which hit testing and
        // live drawing read too); what applies as the picture is composited
        // is taken from the composite actually drawn (a morph's frame has
        // its own corners).
        let VisualEffects {
            filter: filter_list,
            backdrop,
            box_shadow,
            text_shadow,
            blend,
            isolation,
            clip_path,
            mask,
            ink_overflow,
            corners: _,
            warp: _,
            morph: _,
            opacity: _,
        } = self.visual_effects();
        let corners = self.corners_radius();
        let preserves = self.preserves();
        let grouped = self.grouped();
        let backface = self.backface_value();
        let picture = |geometry,
                       content,
                       mut composite: Composite,
                       children,
                       hidden,
                       crop: Option<Rectangle>| {
            // The authored frame precedes all later overflow/filter storage
            // growth and is also the frame used by the pointer inverse.
            composite.warp_frame = Some(content);
            let effects = VisualEffects {
                filter: filter_list.clone(),
                backdrop: backdrop.clone(),
                box_shadow: box_shadow.clone(),
                text_shadow: text_shadow.clone(),
                blend: composite.blend,
                isolation,
                clip_path: clip_path.clone(),
                mask: mask.clone(),
                ink_overflow,
                corners: composite.corners,
                warp: composite.warp,
                morph: crop.is_some(),
                opacity: composite.opacity,
            };
            Picture {
                layout_origin: bounds.position(),
                geometry,
                content,
                crop,
                composite: composite
                    .clone()
                    .transform(Transform::from(carry(composite.transform.to_matrix()))),
                // A flat layer's members are flattened into its plane; a
                // 3D context keeps their depth.
                children: carry(if preserves {
                    children
                } else {
                    scene_node::flattening(children)
                }),
                perspective: self.perspective_matrix(bounds),
                preserves,
                grouped,
                backface,
                hidden,
                grown_from: None,
                effects,
            }
        };

        let Some(user_transform) = flat.to_affine() else {
            // Under perspective nothing snaps; an explicit `Snap` still
            // reads the nearest texel, the automatic one bilinearly.
            let filter = {
                let filter = self.policy.quality.unwrap_or(tiers.0);
                let minifies = (warp.is_live() || self.is_morphing()) && !filter.snaps();
                if minifies {
                    FilterQuality::Bilinear
                } else {
                    self.policy.quality.unwrap_or(tiers.1)
                }
            };
            let composite = self.projective_geometry(state, bounds, scale);
            let morph = self.morph_frame(composite.content_bounds);
            let placement = self.own_placement(bounds).to_matrix();
            let (content, drawn) = match morph {
                Some(morph) => {
                    // Off the axes the crop is left to the mask, as under a
                    // rotation: a square frame is cut by a hair of a radius.
                    let corners = morph.corners();
                    let corners = if has_corners(corners) {
                        corners
                    } else {
                        iced_animate::Corners::from(1e-3)
                    };
                    (
                        morph.crop,
                        Composite::new(filter)
                            .transform(placement * Matrix3d::from(Affine::from(morph.transform())))
                            .opacity(opacity)
                            .blend(blend)
                            .corners(corners),
                    )
                }
                None => (
                    composite.content_bounds,
                    Composite::new(filter)
                        .transform(placement)
                        .opacity(opacity)
                        .blend(blend)
                        .corners(corners)
                        .warp(warp),
                ),
            };
            let empty = morph.is_some_and(MorphFrame::is_empty);
            return picture(
                composite,
                content,
                drawn,
                placement,
                transparent || empty,
                morph.map(|morph| morph.crop),
            );
        };

        let (snaps_by, filter) = self.composite_filter(tiers, scale, warp, user_transform, bounds);
        let supersample = geometry::record_supersample(
            self.policy.effective_supersample(),
            self.policy.supersample_in_motion,
            state.at_rest,
        );
        // A widget that has never been through a redraw has no anchor yet;
        // where it is now is the best available answer, and it is a resting
        // position by definition.
        let layout_anchor = (self.policy.pixel_snap == PixelSnap::LayoutOnly)
            .then(|| state.snap_anchor.unwrap_or_else(|| bounds.position()));
        let composite = geometry::composite_geometry_with_overflow(
            BLEED,
            self.ink_overflow_padding(),
            bounds,
            scale,
            supersample,
            layout_anchor,
        );
        let snap = geometry::snap_decision(
            snaps_by,
            self.policy.pixel_snap,
            self.scale.is_live()
                || self
                    .transform
                    .as_deref()
                    .is_some_and(|t| t.transform.is_live())
                || warp.is_live()
                || self.is_morphing(),
            geometry::nearly_translation(user_transform, bounds, scale),
            state.at_rest,
        );
        // Snapping moves the texture origin onto the grid, which lands the
        // whole texel grid there only when the map keeps it axis-aligned.
        let transform = if snap && geometry::nearly_axis_aligned(user_transform, bounds, scale) {
            geometry::snap_transform(user_transform, composite.cache_bounds.position(), scale)
        } else {
            user_transform
        };
        // A 3D placement that happens to draw flat (a turn about an axis in
        // the screen, without perspective) keeps its depth: a perspective
        // around it, or a 3D rendering context, sees it.
        let depth = self.own_placement(bounds).to_affine().is_none();
        let carried = if depth {
            self.own_placement(bounds).to_matrix()
        } else {
            Matrix3d::from(transform)
        };
        // A morph is measured on the content as composited, so a snapped
        // layout origin moves its frame with the picture.
        let morph = self.morph_frame(composite.content_bounds);
        let (content, drawn) = match morph {
            Some(morph) => (
                morph.crop,
                Composite::new(filter)
                    .transform(carried * Matrix3d::from(Affine::from(morph.transform())))
                    .opacity(opacity)
                    .blend(blend)
                    .corners(morph_corners(morph, transform, scale)),
            ),
            None => (
                composite.content_bounds,
                Composite::new(filter)
                    .transform(Transform::from(carried))
                    .opacity(opacity)
                    .blend(blend)
                    .corners(corners)
                    .warp(warp),
            ),
        };
        // An invertible 3D turn can put this plane edge-on in its parent's
        // space. Its descendants can still face the viewer, and an ancestor
        // can turn this plane back into view. The scene culls each plane
        // under its accumulated transform.
        let collapsed = user_transform.is_singular() && (!depth || carried.is_singular());
        let hidden = transparent || collapsed || morph.is_some_and(MorphFrame::is_empty);
        picture(
            composite,
            content,
            drawn,
            carried,
            hidden,
            morph.map(|morph| morph.crop),
        )
    }

    /// The placement composited this frame, before any snapping, for
    /// content laid out at `bounds`, its transform resolved against that
    /// box.
    fn placement(&self, bounds: Rectangle) -> Transform {
        let own = self.own_placement(bounds);
        match self.inherited_perspective() {
            None => own,
            Some(perspective) => Transform::from(perspective * own.to_matrix()),
        }
    }

    /// This layer's own placement, without the perspective of a layer
    /// around it.
    fn own_placement(&self, bounds: Rectangle) -> Transform {
        let (list, origin) = match self.transform.as_deref() {
            Some(t) => (t.transform.get().resolve(bounds.size()), t.origin.get()),
            None => (TransformList::new(), TransformOrigin::CENTER),
        };
        geometry::effective_transform(
            self.translate.get(),
            self.scale.get(),
            &list,
            &origin,
            bounds,
        )
    }

    /// The perspective this layer's members are seen through, in its layout
    /// space; `None` for `perspective: none`.
    pub(super) fn perspective_matrix(&self, bounds: Rectangle) -> Option<Matrix3d> {
        let space_3d = self.space_3d.as_deref()?;
        let distance = space_3d.perspective.get();
        if !(distance.is_finite() && distance >= 0.0) {
            return None;
        }
        let origin = space_3d.perspective_origin.get().resolve(bounds);
        Some(Matrix3d::with_perspective(Some(distance)).around([origin.x, origin.y, 0.0]))
    }

    /// Whether a grouping property forces this layer flat.
    pub(super) fn grouped(&self) -> bool {
        self.visual_effects().forces_grouped()
    }

    /// Whether this layer keeps its members in 3D: see
    /// [`transform_style`](Self::transform_style). The used style, derived
    /// each frame: the authored one is kept as it is. A backdrop filter
    /// other than `none` — an identity such as `invert(0)` included —
    /// makes it flat, and so does a `filter` other than `none` (
    /// a list that changes nothing groups nothing, but flattens); neither
    /// identity makes the layer a group.
    pub(super) fn preserves(&self) -> bool {
        self.transform_style_value() == TransformStyle::Preserve3d
            && !self.visual_effects().flattens_3d()
    }

    /// The map the content is drawn under this frame, before any snapping:
    /// the placement's plane drawn flat, taken as the affine map it is to
    /// within a negligible fraction of a device pixel (see
    /// [`geometry::nearly_affine`]) over everything it draws — so drawing,
    /// the pointer, rest and overlays all see the same map.
    pub(super) fn projective_geometry(
        &self,
        state: &State,
        bounds: Rectangle,
        scale: f32,
    ) -> geometry::CompositeGeometry {
        let supersample = geometry::record_supersample(
            self.policy.effective_supersample(),
            self.policy.supersample_in_motion,
            state.at_rest,
        );
        let layout_anchor = (self.policy.pixel_snap == PixelSnap::LayoutOnly)
            .then(|| state.snap_anchor.unwrap_or_else(|| bounds.position()));
        geometry::composite_geometry_with_overflow(
            BLEED,
            self.ink_overflow_padding(),
            bounds,
            scale,
            supersample,
            layout_anchor,
        )
    }

    /// The quad drawn under perspective, in the space `bounds` is laid out
    /// in: the padded texture, carried by a morph's frame when there is
    /// one. The cut at the eye's plane is made on it, by the renderer that
    /// draws it and by the pointer alike.
    pub(super) fn drawn_quad(&self, state: &State, bounds: Rectangle, scale: f32) -> Rectangle {
        let composite = self.projective_geometry(state, bounds, scale);
        match self.morph_frame(composite.content_bounds) {
            // A uniform scale and a translation: the image of a rectangle is
            // the rectangle its corners span.
            Some(morph) => Affine::from(morph.transform())
                .map_bounds(composite.cache_bounds)
                .unwrap_or(composite.cache_bounds),
            None => composite.cache_bounds,
        }
    }

    pub(super) fn flat_map(&self, bounds: Rectangle, scale: f32) -> Homography {
        self.flat_map_of(self.placement(bounds), bounds, scale)
    }

    /// [`flat_map`](Self::flat_map) of `placement`.
    fn flat_map_of(&self, placement: Transform, bounds: Rectangle, scale: f32) -> Homography {
        let flat = placement.flatten();
        geometry::nearly_affine(flat, self.drawn_extent(bounds, scale), scale)
            .map_or(flat, Homography::from)
    }

    /// Where, in the space `bounds` is laid out in, the placement is
    /// applied to anything drawn: the padded texture, and a morph's frame,
    /// which may reach far outside the layout box. A pixel more covers the
    /// layout snap, which moves the texture by up to half of one. Whether
    /// perspective may be drawn as an affine map is judged over all of it:
    /// judged over the layout box alone, a morph that grows the picture
    /// would be drawn unforeshortened where the box never reached. The
    /// padding is `BLEED` made whole texels at rest, with the snap's
    /// half device pixel: within `BLEED + 1` but for scales below 1.
    fn drawn_extent(&self, bounds: Rectangle, scale: f32) -> Rectangle {
        let snap = if scale > 0.0 && scale.is_finite() {
            0.5 / scale
        } else {
            0.5
        };
        let reach = geometry::bleed_inset(BLEED, scale) + snap;
        let base = self.visual_effects().ink_outset().expand_rect(bounds);
        let padded = base.expand((BLEED as f32 + 1.0).max(reach));
        match self.morph_frame(bounds) {
            Some(morph) if !morph.is_empty() => padded.union(&morph.frame.expand(1.0)),
            _ => padded,
        }
    }

    /// [`flat_map`](Self::flat_map) as a 2D affine map; `None` when the
    /// content is drawn through perspective.
    pub(super) fn affine(&self, bounds: Rectangle, scale: f32) -> Option<Affine> {
        self.flat_map(bounds, scale).to_affine()
    }

    fn filter_animating(&self) -> bool {
        self.effects
            .as_deref()
            .is_some_and(|e| e.filter.is_animating())
    }

    fn shadow_animating(&self) -> bool {
        self.effects
            .as_deref()
            .is_some_and(|e| e.box_shadow.is_animating() || e.text_shadow.is_animating())
    }

    fn blend_animating(&self) -> bool {
        self.effects
            .as_deref()
            .is_some_and(|e| e.mix_blend_mode.is_animating())
    }

    fn clip_mask_animating(&self) -> bool {
        self.effects
            .as_deref()
            .is_some_and(|e| e.clip_path.is_animating() || e.mask.is_animating())
    }
}
