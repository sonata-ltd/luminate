//! [`Layer`]: rasterise a subtree's own plane once, composite it every
//! frame, with the layers inside it composited separately.

mod geometry;
pub(crate) mod ime;
mod input;
mod native_overlay;
mod tiles;

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use iced_animate::compositing::{BlendMode, ClipPath, Isolation, MaskList};
use iced_animate::filter::FilterList;
use iced_animate::shadow::{BoxShadowList, TextShadowList};

use crate::effect::Backdrop;
use iced_animate::transform::scene::{BackfaceVisibility, TransformStyle};
use iced_animate::transform::{
    Affine, Homography, Matrix3d, Transform, TransformList, TransformOrigin, TransformPose,
};
use iced_animate::{Anim, Tier, settle};
use iced_core::layout::{self, Layout};
use iced_core::widget::{Operation, Tree, Widget, tree};
use iced_core::{
    Clipboard, Element, Event, Length, Padding, Point, Rectangle, Shell, Size, Vector, mouse,
    overlay, renderer, window,
};

use crate::ancestors;
use crate::discovery;
use crate::filter::FilterQuality;
use crate::geometry as geom;
use crate::layer_context::{self, Frame, Role};
#[cfg(doc)]
use crate::morph::Morph;
use crate::morph::MorphPath;
use crate::node::{self as scene_node, Node, Picture};
use crate::reaction::{Activity, observe};
use crate::record::{Record, SnapshotRenderer};
use crate::renderer::Backend;
use crate::texture_cache::{TextureCache, TextureCacheId};
use crate::warp::GenieShape;

use self::geometry::BLEED;
pub(crate) use self::geometry::has_corners;
use self::input::UpdateFrame;

/// Whether the composited texture is snapped to the device-pixel grid.
///
/// Snapping the texel grid onto the device grid avoids the resampling that
/// softens a texture composited at a fractional position, but quantizes
/// motion to whole device pixels, which reads as jitter while moving.
///
/// # Examples
///
/// ```no_run
/// use iced::widget::text;
/// use iced_texture_cache::{PixelSnap, layer};
///
/// let _: iced_texture_cache::Element<'_, ()> =
///     layer(text("crisp when still")).pixel_snap(PixelSnap::Auto).into();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum PixelSnap {
    /// Snap only a pure translation that is **at rest**: crisp when stopped,
    /// smooth while moving. Never snaps while a live scale is bound (the
    /// snap→unsnap flip at the first frame of a scale would read as a jerk).
    ///
    /// The flip is the catch. A layer that glides sub-pixel and then lands on
    /// the grid changes its rendering in one frame, at the moment the eye has
    /// just been told the motion is over — which reads worse than the steady
    /// roughness of [`LayoutOnly`](PixelSnap::LayoutOnly), even though less
    /// total movement is quantised. Reach for `Auto` when smooth motion
    /// matters more than the frame it ends on.
    Auto,
    /// Always snap the composited origin to the device grid.
    Always,
    /// Never snap; rely on [`Layer::supersample`] or accept the softness of
    /// a fractional position.
    Never,
    /// Snap the *discrete* part of the origin and carry the smooth part on
    /// top of it untouched. The default, and the only policy whose rendering
    /// never switches modes: nothing is rounded that is moving, and nothing
    /// that has stopped is left off the grid, so there is no frame in which
    /// the layer changes how it is drawn.
    ///
    /// Which part is discrete depends on where the motion comes from, and
    /// this tier covers both:
    ///
    /// * With a running [`translate`](Layer::translate) or
    ///   [`scale`](Layer::scale), the layout box is the discrete part: it is
    ///   snapped every frame, so the resampling phase varies only with the
    ///   animation and the blur level cannot "breathe" when the surrounding
    ///   layout reshuffles mid-animation.
    /// * With no animation of its own, a widget can still be moving, because
    ///   an ancestor is animating the space it is laid out in — the way a card
    ///   re-centres its header as the page stack below it interpolates its
    ///   height. Then the *last resting position* is the discrete part; it
    ///   stays snapped while the travel since rides on top fractionally,
    ///   instead of the creep being rounded into a staircase of whole-pixel
    ///   jumps.
    ///
    /// The cost is up to ½ device pixel of displacement between the layout box
    /// and the image. The texture and its viewport still agree exactly: the
    /// record translates by the snapped origin too.
    #[default]
    LayoutOnly,
}

/// A compositing layer: caches the rasterisation of `content` in a
/// [`TextureCache`] and composites that texture, optionally transformed, on
/// every frame.
///
/// A layer has no size of its own: it reports and lays out exactly as its
/// content does. Build one with [`layer`] or [`Layer::new`], which keeps a
/// private texture in the widget tree and refreshes it whenever the view
/// rebuilds (while still reusing it across idle redraws and compositor-tier
/// animations), or [`Layer::with_cache`] / [`.cache(handle)`](Self::cache),
/// which records under a [`TextureCache`] you hold so it persists across view
/// rebuilds until you invalidate it (or read it through
/// [`Frosted`](crate::Frosted)).
///
/// # Members
///
/// A layer's texture holds its **own plane** only: its content without the
/// layers inside it. Those are its *members*, composited separately, after
/// it — CSS's paint order for a transformed box — under its map composed
/// with theirs, through whatever clips and translations of the content lie
/// between. So a member that moves, turns, fades or warps re-records
/// nothing, neither its own texture nor its parent's; only its own content
/// changing re-records it, and only it.
///
/// Members are kept in a retained scene: each layer's picture, its
/// members, and where each lies in its content are stored and updated only
/// when they change, and the scene is drawn from them. A member is
/// composited once, straight to the screen, under every map around it —
/// turned, skewed, seen through perspective — and clipped by the clips of
/// the content between, carried through those maps, on both backends
/// alike.
///
/// Only when the layer and its members must be drawn as one picture — the
/// layer fades, has rounded corners, or is warped or morphed — are they
/// composited into the layer's *surface* first, in the texture's own space.
/// The surface is re-composited when a member changes, never re-rasterised.
/// A pane of glass over the layer reads that flattened picture.
///
/// A [`Pager`](crate::Pager)'s pages are layers too, so a layer inside a page is a member of it.
///
/// A member drawn live ([`live_at_rest`](Self::live_at_rest)) keeps its
/// content as a [`DisplayList`](crate::DisplayList) and draws it at its
/// place; content too large for one texture keeps one too, and records only
/// the tiles of it that are visible.
///
/// # When the texture is recorded
///
/// * the cache is new or was [`invalidated`](TextureCache::invalidate);
/// * the layer has no explicit [`.cache(handle)`](Self::cache) and the view
///   rebuilt (its widget tree diffed); idle redraws and compositor-tier
///   animations reuse the texture without re-recording;
/// * the draw-time theme (`iced_core::theme::Base` name, mode, base style, or
///   palette) or base `renderer::Style` changed, for both private and explicit
///   caches;
/// * the layout size or the window's scale factor changed;
/// * the content's widget tree changed shape (another widget, or another
///   number of children, anywhere above the layers it holds), as when one
///   layer takes another's place in a view;
/// * the [`supersample`](Self::supersample) factor changed, including the
///   1.5× step of [`supersample_in_motion`](Self::supersample_in_motion);
/// * the content reacted to an event and
///   [`auto_invalidate`](Self::auto_invalidate) is on (the default);
/// * a texture-recording widget inside the content that is not a layer (a
///   pager mid-slide, a radial gradient in motion) changed: its picture is
///   baked into this texture.
///
/// # Hit-testing and overlays
///
/// The cursor and the positions carried by mouse and touch events are mapped
/// through the inverse of the layer's transform, so pressing and dragging
/// follow the drawn content. A move with no corresponding point on the
/// layer signals cursor departure. A touch ending there signals finger loss.
/// Operations (focus, scroll-to) see layout bounds. Native overlays such
/// as pick-list menus follow their owning widget's projected layout position.
/// iced lays out each popup at its native size within the window. A fully hidden
/// layer offers no overlay. Custom overlays anchored to private state, such as a
/// saved pointer position, control their own placement. A singular map
/// (determinant zero, or no inverse representable in `f32`, such as `scale(0)`
/// or a 90° skew) collapses the content, draws nothing, and disables
/// hit-testing (the cursor becomes `Unavailable`).
///
/// # Z-order
///
/// A member is drawn over its parent's whole plane, including the parent's
/// content laid out after it. Anything else drawn *after* a layer within the
/// same iced layer renders beneath its texture (iced's layer stack reopens
/// the previous layer after a clip; the same happens for `image`/`text`
/// versus quads). Put overlapping siblings in a `stack`, which gives every
/// child its own layer.
///
/// # Limits
///
/// * The texture covers the **whole layout box**, not the visible part: a
///   `Cached` around a long list inside a `scrollable` records the entire
///   list.
/// * Content larger than the backend's texture limit (8192 px on wgpu's
///   default limits, 16 384 px on the software backend) is recorded in
///   tiles of 1024 texels around its visible part, through its own `draw`
///   under each tile's translation and viewport; it stays one layer —
///   transform, clip, order, hit testing, group opacity, warps and 3D
///   alike — drawn exactly as the layer in one texture would be. Far or
///   minified parts take coarser levels of detail, built from the content
///   at full resolution by area averages in linear light (images inside
///   included), so any visible region fits 64 tiles; a group's surface is
///   in tiles too. Tiles that come into view
///   are recorded, those that leave are dropped. Each tile draws the
///   content again: a widget that ignores the viewport (iced's
///   `text_editor` and `canvas` do) costs its whole draw per tile recorded.
/// * Content outside the parent's clip, or with an opacity of zero, is
///   neither recorded nor composited.
/// * The scale factor used for recording lags one frame behind a DPI
///   change, so the first frames after one record twice.
/// * Paint-only animation *inside* the subtree is not detected (the engine
///   ticks outside it); call [`TextureCache::invalidate`] or animate on the
///   outside.
/// * Composited through a surface, members are cut to the layer's own
///   padded box; drawn straight after the layer they are not.
/// * A pane of glass that starts reading a layer with members sees its own
///   plane alone for one frame, until the layer composites its surface.
///
/// # Examples
///
/// ```no_run
/// use iced::widget::text;
/// use iced_texture_cache::{TextureCache, layer};
///
/// let cache = TextureCache::new();
/// let _: iced_texture_cache::Element<'_, ()> = layer(text("expensive")).cache(cache).into();
/// ```
pub struct Layer<'a, Message, Theme = iced_core::Theme, Renderer = crate::Renderer> {
    content: Element<'a, Message, Theme, Renderer>,
    /// The texture of the layer's own plane: the one given to
    /// [`cache`](Self::cache), or once layout adopts it, the one the layer
    /// keeps in its tree state; `None` before that (no placeholder is
    /// allocated per `view`).
    cache: Option<TextureCache>,
    /// Cache, snapping, supersampling, and discovery policy.
    policy: LayerPolicy,
    translate: Anim<Vector>,
    scale: Anim<f32>,
    opacity: Anim<f32>,
    /// Boxed transform list & origin (allocated only when configured).
    transform: Option<Box<LayerTransform>>,
    /// Boxed visual effects (allocated only when configured).
    effects: Option<Box<LayerEffects>>,
    /// Boxed 3D perspective & transform-style (allocated only when configured).
    space_3d: Option<Box<Layer3d>>,
    /// The perspective of the layer this one is a flat member of, which its
    /// placement is seen through: set at each traversal from the frame it
    /// is reached in.
    inherited: RefCell<Option<Box<Matrix3d>>>,
}

/// Cache, snapping, supersampling, and discovery policy knobs for a [`Layer`].
#[derive(Debug, Clone, Copy)]
pub(super) struct LayerPolicy {
    /// Whether `cache` was given; see [`Layer::cache`].
    pub(super) explicit: bool,
    pub(super) auto_invalidate: bool,
    /// See [`Layer::live_at_rest`].
    pub(super) live_at_rest: bool,
    /// Whether its content may be drawn culled: see [`Layer::culled_discovery`].
    pub(super) culled_discovery: bool,
    pub(super) supersample_in_motion: bool,
    pub(super) supersample: f32,
    /// A factor on the recording resolution, below one too: tests only, see
    /// [`Layer::test_resolution`].
    #[cfg(any(test, feature = "internal-testing"))]
    pub(super) test_resolution: f32,
    pub(super) pixel_snap: PixelSnap,
    /// `None` inherits the renderer's tier; see [`Layer::filter_quality`].
    pub(super) quality: Option<FilterQuality>,
}

impl LayerPolicy {
    pub(super) fn effective_supersample(&self) -> f32 {
        #[cfg(any(test, feature = "internal-testing"))]
        {
            self.supersample * self.test_resolution
        }
        #[cfg(not(any(test, feature = "internal-testing")))]
        {
            self.supersample
        }
    }
}

impl Default for LayerPolicy {
    fn default() -> Self {
        Self {
            explicit: false,
            auto_invalidate: true,
            live_at_rest: false,
            culled_discovery: false,
            supersample_in_motion: false,
            supersample: 1.0,
            #[cfg(any(test, feature = "internal-testing"))]
            test_resolution: 1.0,
            pixel_snap: PixelSnap::LayoutOnly,
            quality: None,
        }
    }
}

/// Boxed CSS transform list and transform-origin configuration for a [`Layer`].
#[derive(Debug)]
pub(super) struct LayerTransform {
    /// See [`Layer::transform`].
    pub(super) transform: Anim<TransformPose>,
    /// See [`Layer::transform_origin`].
    pub(super) origin: Anim<TransformOrigin>,
}

impl Default for LayerTransform {
    fn default() -> Self {
        Self {
            transform: Anim::constant(TransformList::new().into()),
            origin: Anim::constant(TransformOrigin::CENTER),
        }
    }
}

/// Boxed visual-effect configuration (filters, backdrop, shadows, ink
/// overflow, warp, morph, corners) allocated on demand so plain layers stay
/// compact on the stack.
pub(super) struct LayerEffects {
    /// See [`Layer::filter`].
    pub(super) filter: Anim<FilterList>,
    /// See [`Layer::backdrop_filter`].
    pub(super) backdrop_filter: Anim<FilterList>,
    /// See [`Layer::backdrop`].
    pub(super) backdrop: Backdrop,
    /// See [`Layer::box_shadow`].
    pub(super) box_shadow: Anim<BoxShadowList>,
    /// See [`Layer::text_shadow`].
    pub(super) text_shadow: Anim<TextShadowList>,
    /// See [`Layer::mix_blend_mode`].
    pub(super) mix_blend_mode: Anim<BlendMode>,
    /// See [`Layer::isolation`].
    pub(super) isolation: Isolation,
    /// See [`Layer::clip_path`].
    pub(super) clip_path: Anim<ClipPath>,
    /// See [`Layer::mask`].
    pub(super) mask: Anim<MaskList>,
    /// See [`Layer::ink_overflow`].
    pub(super) ink_overflow: Padding,
    /// The shape a genie collapses with, or `None` for no warp at all.
    pub(super) warp_shape: Option<GenieShape>,
    /// Genie progress. Meaningless without an anchor.
    pub(super) warp_progress: Anim<f32>,
    /// Where a morph takes the content, or `None` for no morph at all.
    pub(super) morph: Option<Rc<dyn MorphPath>>,
    /// Morph progress. Meaningless without a target.
    pub(super) morph_progress: Anim<f32>,
    /// See [`Layer::border_radius`].
    pub(super) corners: Anim<iced_animate::Corners>,
}

impl Default for LayerEffects {
    fn default() -> Self {
        Self {
            filter: Anim::constant(FilterList::none()),
            backdrop_filter: Anim::constant(FilterList::none()),
            backdrop: Backdrop::default(),
            box_shadow: Anim::constant(BoxShadowList::none()),
            text_shadow: Anim::constant(TextShadowList::none()),
            mix_blend_mode: Anim::constant(BlendMode::Normal),
            isolation: Isolation::Auto,
            clip_path: Anim::constant(ClipPath::none()),
            mask: Anim::constant(MaskList::none()),
            ink_overflow: Padding::ZERO,
            warp_shape: None,
            warp_progress: Anim::constant(1.0),
            morph: None,
            morph_progress: Anim::constant(1.0),
            corners: Anim::constant(iced_animate::Corners::ZERO),
        }
    }
}

/// Boxed 3D perspective & transform-style configuration allocated on demand.
#[derive(Debug)]
pub(super) struct Layer3d {
    /// See [`Layer::perspective`]: the distance, `∞` for none.
    pub(super) perspective: Anim<f32>,
    /// See [`Layer::perspective_origin`].
    pub(super) perspective_origin: Anim<TransformOrigin>,
    /// See [`Layer::transform_style`].
    pub(super) transform_style: TransformStyle,
    /// See [`Layer::backface_visibility`].
    pub(super) backface: BackfaceVisibility,
}

impl Default for Layer3d {
    fn default() -> Self {
        Self {
            perspective: Anim::constant(f32::INFINITY),
            perspective_origin: Anim::constant(TransformOrigin::CENTER),
            transform_style: TransformStyle::Flat,
            backface: BackfaceVisibility::Visible,
        }
    }
}

impl<Message, Theme, Renderer> std::fmt::Debug for Layer<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Layer");
        s.field("cache", &self.cache)
            .field("policy", &self.policy)
            .field("translate", &self.translate)
            .field("scale", &self.scale)
            .field("opacity", &self.opacity)
            .field("transform", &self.transform)
            .field("space_3d", &self.space_3d);
        if let Some(effects) = self.effects.as_deref() {
            s.field("filter", &effects.filter)
                .field("backdrop_filter", &effects.backdrop_filter)
                .field("backdrop", &effects.backdrop)
                .field("box_shadow", &effects.box_shadow)
                .field("text_shadow", &effects.text_shadow)
                .field("mix_blend_mode", &effects.mix_blend_mode)
                .field("isolation", &effects.isolation)
                .field("clip_path", &effects.clip_path)
                .field("mask", &effects.mask)
                .field("ink_overflow", &effects.ink_overflow)
                .field("warp_shape", &effects.warp_shape)
                .field("warp_progress", &effects.warp_progress)
                .field("morph", &effects.morph.is_some())
                .field("morph_progress", &effects.morph_progress)
                .field("corners", &effects.corners);
        }
        s.finish_non_exhaustive()
    }
}

/// A [`Layer`] of `content`, which keeps a private texture in its own tree
/// state. Because the caller holds no [`TextureCache`] handle, the cached
/// plane refreshes whenever the view rebuilds while still reusing the texture
/// across idle redraws and compositor-tier animations. Attach
/// [`.cache(handle)`](Layer::cache) to persist across view rebuilds. See
/// [`Layer`].
#[must_use]
pub fn layer<'a, Message, Theme, Renderer>(
    content: impl Into<Element<'a, Message, Theme, Renderer>>,
) -> Layer<'a, Message, Theme, Renderer> {
    Layer::new(content)
}

/// A page drawn live at rest and recorded for a slide. Its caller has no
/// cache handle with which to signal a change to the page's own pixels.
pub(crate) fn page_layer<Message, Theme, Renderer>(
    content: Element<'_, Message, Theme, Renderer>,
    quality: Option<FilterQuality>,
    pixel_snap: PixelSnap,
) -> Layer<'_, Message, Theme, Renderer> {
    let mut page = layer(content);
    page.policy.live_at_rest = true;
    page.policy.quality = quality;
    page.policy.pixel_snap = pixel_snap;
    page
}

impl<'a, Message, Theme, Renderer> Layer<'a, Message, Theme, Renderer> {
    /// Creates a [`Layer`] of `content` that keeps a private texture in its
    /// own widget-tree state (matching [`layer`]). Refreshes on view rebuilds
    /// and theme changes, and reuses the texture across idle redraws and
    /// compositor-tier animations.
    #[must_use]
    pub fn new(content: impl Into<Element<'a, Message, Theme, Renderer>>) -> Self {
        Self {
            content: content.into(),
            cache: None,
            policy: LayerPolicy::default(),
            translate: Anim::constant(Vector::ZERO),
            scale: Anim::constant(1.0),
            opacity: Anim::constant(1.0),
            transform: None,
            effects: None,
            space_3d: None,
            inherited: RefCell::new(None),
        }
    }

    /// Creates a [`Layer`] of `content` recorded under the explicit `cache`
    /// handle (equivalent to `Layer::new(content).cache(cache)`). The texture
    /// persists across view rebuilds until `cache` is invalidated (or size,
    /// scale, shape, theme, or an observed event triggers a refresh).
    #[must_use]
    pub fn with_cache(
        cache: TextureCache,
        content: impl Into<Element<'a, Message, Theme, Renderer>>,
    ) -> Self {
        Self::new(content).cache(cache)
    }

    /// Records the layer's own plane under `cache`: to persist across view
    /// rebuilds and control invalidation from outside, or to read it as a
    /// [`Frosted`](crate::Frosted) or
    /// [`Backdrop::of`](crate::effect::Backdrop::of) source. Without one the
    /// layer keeps a private texture in its tree state that refreshes on view
    /// rebuilds.
    #[must_use]
    pub fn cache(mut self, cache: TextureCache) -> Self {
        self.cache = Some(cache);
        self.policy.explicit = true;
        self
    }

    /// The texture of the layer's own plane. Bound from `layout` on (the
    /// explicit one from the start): every caller runs after layout.
    fn own_cache(&self) -> &TextureCache {
        self.cache
            .as_ref()
            .expect("a layer's cache is bound by `cache` or by layout")
    }

    pub(crate) fn configure_page(&mut self, quality: Option<FilterQuality>, snap: PixelSnap) {
        self.policy.quality = quality;
        self.policy.pixel_snap = snap;
    }

    fn effects_mut(&mut self) -> &mut LayerEffects {
        self.effects
            .get_or_insert_with(|| Box::new(LayerEffects::default()))
    }

    fn transform_mut(&mut self) -> &mut LayerTransform {
        self.transform
            .get_or_insert_with(|| Box::new(LayerTransform::default()))
    }

    fn space_3d_mut(&mut self) -> &mut Layer3d {
        self.space_3d
            .get_or_insert_with(|| Box::new(Layer3d::default()))
    }

    pub(super) fn backdrop_filter_list(&self) -> FilterList {
        self.effects
            .as_deref()
            .map_or_else(FilterList::none, |e| e.backdrop_filter.get())
    }

    pub(super) fn backdrop_source(&self) -> Option<&TextureCache> {
        self.effects.as_deref().and_then(|e| e.backdrop.source())
    }

    pub(super) fn corners_radius(&self) -> iced_animate::Corners {
        self.effects
            .as_deref()
            .map_or(iced_animate::Corners::ZERO, |e| e.corners.get())
    }

    pub(super) fn ink_overflow_padding(&self) -> Padding {
        self.effects
            .as_deref()
            .map_or(Padding::ZERO, |e| e.ink_overflow)
    }

    pub(super) fn warp_progress_value(&self) -> f32 {
        self.effects
            .as_deref()
            .map_or(1.0, |e| e.warp_progress.get())
    }

    pub(super) fn morph_progress_value(&self) -> f32 {
        self.effects
            .as_deref()
            .map_or(1.0, |e| e.morph_progress.get())
    }

    pub(super) fn transform_style_value(&self) -> TransformStyle {
        self.space_3d
            .as_deref()
            .map_or(TransformStyle::Flat, |s| s.transform_style)
    }

    pub(super) fn backface_value(&self) -> BackfaceVisibility {
        self.space_3d
            .as_deref()
            .map_or(BackfaceVisibility::Visible, |s| s.backface)
    }

    pub(super) fn inherited_perspective(&self) -> Option<Matrix3d> {
        self.inherited.borrow().as_deref().copied()
    }

    pub(super) fn set_inherited_perspective(&self, perspective: Option<Matrix3d>) {
        *self.inherited.borrow_mut() = perspective.map(Box::new);
    }
}

impl<Message, Theme, Renderer> Layer<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    /// CSS `perspective`: the distance, in logical pixels, from which the
    /// layers inside this one — its members — are seen. `f32::INFINITY` (the
    /// default) is `none`; a distance below one pixel is one pixel, and a
    /// negative or non-finite one other than `∞` is `none`.
    ///
    /// It applies to the members' placements, flat or not, about
    /// [`perspective_origin`](Self::perspective_origin), and not to this
    /// layer's own plane: give the layer around it a perspective for that.
    #[must_use]
    pub fn perspective(mut self, distance: impl Into<Anim<f32>>) -> Self {
        let distance = distance.into();
        distance.mark_tier(Tier::Composite);
        self.space_3d_mut().perspective = distance;
        self
    }

    /// CSS `perspective-origin`: where in this layer's box the eye of
    /// [`perspective`](Self::perspective) looks from. The centre by default;
    /// the origin's depth is ignored.
    #[must_use]
    pub fn perspective_origin(mut self, origin: impl Into<Anim<TransformOrigin>>) -> Self {
        let origin = origin.into();
        origin.mark_tier(Tier::Composite);
        self.space_3d_mut().perspective_origin = origin;
        self
    }

    /// CSS `transform-style`. [`TransformStyle::Flat`], the default, draws
    /// the members flattened into this layer's plane.
    /// With [`TransformStyle::Preserve3d`], this layer's plane and its
    /// members share the 3D rendering context of the outermost preserving
    /// layer. Each pixel blends planes in depth order and weights the blends
    /// by their visible areas (see [`TextureRenderer::draw_context`](crate::TextureRenderer::draw_context)).
    /// Hit testing selects the front-most eligible plane at the pointer.
    /// When its content captures a press, that plane receives the drag in
    /// its own coordinates through release or loss, even outside its footprint.
    ///
    /// As in CSS, a grouping property forces flat: a layer with an opacity
    /// below one, rounded corners, a running warp or a morph draws its
    /// members into its own plane, which then takes part in the context as
    /// one plane.
    ///
    /// So does any [`backdrop_filter`](Self::backdrop_filter) other than
    /// `none`, an identity such as `invert(0)` or `blur(0)` included. This
    /// is an interoperability choice: CSS Transforms 2 §7.1 does not list
    /// `backdrop-filter` (fxtf-drafts#357 is open), but Chromium draws such
    /// a layer flat (verified by its pixels). Safari's and Firefox's
    /// engines point the same way in their source, but their pixels were
    /// not checked. The authored style is kept: back at `none`, the layer
    /// is 3D again.
    ///
    /// So does any [`filter`](Self::filter) other than `none`, identities
    /// included, as CSS Transforms 2 §7.1 lists it ("other than none") and
    /// as Chromium and Firefox draw `filter: invert(0)`. An identity list
    /// still filters nothing, and back at `none` the layer is 3D again.
    #[must_use]
    pub fn transform_style(mut self, style: TransformStyle) -> Self {
        self.space_3d_mut().transform_style = style;
        self
    }

    /// CSS `backface-visibility`: whether this layer's plane is drawn, and
    /// hit, while its back faces the viewer inside a 3D rendering context.
    #[must_use]
    pub fn backface_visibility(mut self, visibility: BackfaceVisibility) -> Self {
        self.space_3d_mut().backface = visibility;
        self
    }

    /// Rounds the corners of the composited texture. Zero (the default) is a
    /// rectangle.
    ///
    /// A composite is a rectangle unless it is told otherwise, and nothing
    /// in iced rounds it for you: `iced_tiny_skia` never reads
    /// `image::Image::border_radius`, and this crate's wgpu composite draws
    /// an unmasked quad. Without this, a `Cached` sitting on a rounded card
    /// shows square corners.
    ///
    /// Costs nothing on wgpu (a mask in the shader that a zero radius skips)
    /// and one pass over the texture on the software backend, kept until the
    /// radius or the recording changes. Changing it never re-records.
    ///
    /// The same corners round a [`genie`](Self::genie) as it collapses, at
    /// the same radius on screen however far the rows are squeezed, so the
    /// shape stays a rounded card all the way into its anchor. That needs
    /// the shader: the software backend's affine stand-in scales the
    /// rounded texture, corners included.
    ///
    /// A layer with corners is never drawn live
    /// ([`live_at_rest`](Self::live_at_rest)): there would be no texture to
    /// cut.
    ///
    /// Each corner may be elliptical, and the radii animate: pass an
    /// [`Anim`] of [`Corners`](iced_animate::Corners) (a plain `f32` or
    /// iced `border::Radius` gives circles at rest). An animating radius
    /// redraws the composite and never re-records.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use iced::widget::text;
    /// use iced_animate::Corners;
    /// use iced_texture_cache::layer;
    ///
    /// let _: iced_texture_cache::Element<'_, ()> =
    ///     layer(text("rounded")).border_radius(12.0).into();
    /// let _: iced_texture_cache::Element<'_, ()> =
    ///     layer(text("oval")).border_radius(Corners::uniform(40.0, 16.0)).into();
    /// ```
    #[must_use]
    pub fn border_radius(mut self, radius: impl Into<Anim<iced_animate::Corners>>) -> Self {
        let effects = self.effects_mut();
        effects.corners = radius.into();
        effects.corners.mark_tier(Tier::Composite);
        self
    }

    /// Overrides the [`FilterQuality`] used to composite this texture.
    ///
    /// Without it the widget inherits the renderer's tier: the app-wide
    /// [`set_filter_quality`](crate::set_filter_quality) override if one is
    /// set, otherwise the tier chosen for the graphics adapter.
    ///
    /// [`FilterQuality::Snap`] also forces the composite onto the device-pixel
    /// grid, overriding [`pixel_snap`](Self::pixel_snap). Changing the tier
    /// never re-records the texture.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use iced::widget::text;
    /// use iced_texture_cache::{FilterQuality, layer};
    ///
    /// let _: iced_texture_cache::Element<'_, ()> = layer(text("sharp"))
    ///     .filter_quality(FilterQuality::CatmullRom)
    ///     .into();
    /// ```
    #[must_use]
    pub fn filter_quality(mut self, quality: FilterQuality) -> Self {
        self.policy.quality = Some(quality);
        self
    }

    /// CSS `filter`: the functions applied, in order, to this layer and its
    /// members as one picture — a grouping property, so the layer is
    /// flattened (as CSS Transforms 2 §7.1 has it, for any value other than
    /// `none`, an identity such as `invert(0)` included) — in its own layout space,
    /// before its corners' clip by an ancestor, its opacity and its
    /// transform (Filter Effects 1 §5, Compositing 1 §3.1). Lengths are the
    /// layer's own logical pixels; blurs and shadows draw past its box (the
    /// filter's ink overflow), which hit testing ignores, as in CSS.
    ///
    /// The layer's [`border_radius`](Self::border_radius) is an overflow
    /// clip of its content, so it cuts the picture before the filter: a
    /// shadow follows the rounding. Animating the list re-runs the filter on
    /// the recorded picture each frame; it never re-records the content.
    #[must_use]
    pub fn filter(mut self, filter: impl Into<Anim<FilterList>>) -> Self {
        let filter = filter.into();
        filter.mark_tier(Tier::Composite);
        self.effects_mut().filter = filter;
        self
    }

    /// CSS `backdrop-filter`: what lies behind the layer — everything
    /// painted, in paint order, from its nearest backdrop root up to it
    /// (Filter Effects 2 §2.1, §3) — filtered, cut to its border box with
    /// its corners, and drawn under its own content; its opacity applies to
    /// both. A backdrop root is a layer with an opacity below one, a filter
    /// or backdrop filter other than `none` (including an identity such
    /// as `blur(0)`), a warp or a morph (corners are not one, as in
    /// CSS). With no backdrop root above the layer, its backdrop is
    /// everything painted in the window before it, the window's clear
    /// colour and stock iced content included.
    ///
    /// The backdrop is filtered in the layer's own grid — lengths are its
    /// local pixels — with mirrored edges by default ([`Backdrop`]).
    ///
    /// Any list but `none`, identities included, gives a
    /// [`preserve-3d`](Self::transform_style) layer a used style of flat:
    /// its members are drawn into its plane, as Chromium draws them.
    #[must_use]
    pub fn backdrop_filter(mut self, filter: impl Into<Anim<FilterList>>) -> Self {
        let filter = filter.into();
        filter.mark_tier(Tier::Composite);
        self.effects_mut().backdrop_filter = filter;
        self
    }

    /// Where a [`backdrop_filter`](Self::backdrop_filter) reads its
    /// backdrop and how it treats its edges (default [`Backdrop::root`]).
    #[must_use]
    pub fn backdrop(mut self, backdrop: impl Into<Backdrop>) -> Self {
        self.effects_mut().backdrop = backdrop.into();
        self
    }

    /// CSS `box-shadow`: outer shadows painted behind the layer's border box
    /// (knocked out underneath it) and inset shadows painted inside it,
    /// sharing [`border_radius`](Self::border_radius).
    ///
    /// Painted front-to-back in CSS list order (the first shadow on top).
    /// Shadows do not establish a backdrop root, do not flatten
    /// `preserve-3d`, and do not capture pointer hits. Animating the list
    /// redraws the shadow at the composite tier ([`Tier::Composite`]) without
    /// re-recording the layer's content texture.
    #[must_use]
    pub fn box_shadow(mut self, shadow: impl Into<Anim<BoxShadowList>>) -> Self {
        let shadow = shadow.into();
        shadow.mark_tier(Tier::Composite);
        self.effects_mut().box_shadow = shadow;
        self
    }

    /// CSS `text-shadow`: blurred, tinted, offset copies of the layer's
    /// recorded content alpha painted beneath the content in CSS front-to-back
    /// order.
    ///
    /// Text shadows do not establish a backdrop root, do not flatten
    /// `preserve-3d`, and do not capture pointer hits. Animating the list runs
    /// at the composite tier ([`Tier::Composite`]) without re-recording the
    /// layer's content texture.
    #[must_use]
    pub fn text_shadow(mut self, shadow: impl Into<Anim<TextShadowList>>) -> Self {
        let shadow = shadow.into();
        shadow.mark_tier(Tier::Composite);
        self.effects_mut().text_shadow = shadow;
        self
    }

    /// CSS `mix-blend-mode`: how this layer and its members blend with what
    /// lies behind them, evaluated in gamma-encoded sRGB per CSS Compositing
    /// and Blending Level 1 (§9–11).
    ///
    /// Any value other than [`BlendMode::Normal`] establishes a compositing
    /// group and a backdrop root (Filter Effects 2 §3), flattens
    /// `preserve-3d` (CSS Transforms 2 §7.1), and bakes any box shadows into
    /// the group so they blend with the layer. Animating the mode runs at
    /// [`Tier::Composite`] without re-recording the layer's content texture.
    #[must_use]
    pub fn mix_blend_mode(mut self, mode: impl Into<Anim<BlendMode>>) -> Self {
        let mode = mode.into();
        mode.mark_tier(Tier::Composite);
        self.effects_mut().mix_blend_mode = mode;
        self
    }

    /// CSS `isolation`: whether this layer creates a new isolated compositing
    /// group for descendant [`mix_blend_mode`](Self::mix_blend_mode) layers
    /// (CSS Compositing and Blending Level 1 §5).
    ///
    /// [`Isolation::Isolate`] prevents blended descendants from blending with
    /// anything painted behind this layer — including stock iced widgets
    /// beneath a root-level layer — and flattens `preserve-3d` (CSS
    /// Transforms 2 §7.1). Unlike [`mix_blend_mode`](Self::mix_blend_mode),
    /// `isolation: isolate` does not establish a backdrop root for
    /// [`backdrop_filter`](Self::backdrop_filter).
    #[must_use]
    pub fn isolation(mut self, isolation: Isolation) -> Self {
        self.effects_mut().isolation = isolation;
        self
    }

    /// CSS `clip-path`: clips this layer and its members (including outer box
    /// shadows, filters, and backdrop filters) to a geometric shape per CSS
    /// Masking Level 1 (§6).
    ///
    /// Any value other than [`ClipPath::none()`] establishes a compositing
    /// group and a backdrop root (Filter Effects 2 §3), flattens
    /// `preserve-3d` (CSS Transforms 2 §7.1), clips pointer hit-testing in
    /// 2D and 3D (so clicks outside the clip pass through to layers behind),
    /// and suppresses native overlays whose anchor lies wholly outside the
    /// shape. Animating the clip path runs at [`Tier::Composite`] without
    /// re-recording the layer's content texture.
    #[must_use]
    pub fn clip_path(mut self, clip_path: impl Into<Anim<ClipPath>>) -> Self {
        let clip_path = clip_path.into();
        clip_path.mark_tier(Tier::Composite);
        self.effects_mut().clip_path = clip_path;
        self
    }

    /// CSS `mask`: modulates the alpha of this layer and its members using
    /// one or more image or gradient mask layers per CSS Masking Level 1 (§7).
    ///
    /// Any value other than [`MaskList::none()`] establishes a compositing
    /// group and a backdrop root (Filter Effects 2 §3) and flattens
    /// `preserve-3d` (CSS Transforms 2 §7.1). Unlike
    /// [`clip_path`](Self::clip_path), `mask` affects painted output only and
    /// never clips pointer hit-testing or suppresses native overlays.
    /// Animating the mask runs at [`Tier::Composite`] without re-recording
    /// the layer's content texture.
    #[must_use]
    pub fn mask(mut self, mask: impl Into<Anim<MaskList>>) -> Self {
        let mask = mask.into();
        mask.mark_tier(Tier::Composite);
        self.effects_mut().mask = mask;
        self
    }

    /// Declares host-known ink overflow extending outside this layer's layout
    /// box (in logical pixels, sanitised to non-negative finite values).
    ///
    /// Expands the layer's recorded texture padding (while keeping its layout
    /// content box unchanged), live-draw clip, culling footprint, and damage
    /// region so overflowing strokes, outlines, or custom paint outside the
    /// layout box are never clipped.
    #[must_use]
    pub fn ink_overflow(mut self, overflow: impl Into<Padding>) -> Self {
        let sanitised = scene_node::InkOutset::from_padding(overflow.into());
        self.effects_mut().ink_overflow = Padding {
            top: sanitised.top,
            right: sanitised.right,
            bottom: sanitised.bottom,
            left: sanitised.left,
        };
        self
    }

    /// Sets the [`PixelSnap`] policy (default [`PixelSnap::LayoutOnly`]).
    ///
    /// [`FilterQuality::Snap`] overrides this: see
    /// [`filter_quality`](Self::filter_quality).
    #[must_use]
    pub fn pixel_snap(mut self, mode: PixelSnap) -> Self {
        self.policy.pixel_snap = mode;
        self
    }

    /// Records the texture at `factor` times the device scale. `NaN` or
    /// values below 1 are treated as 1. Costs `factor²` memory; changing it
    /// re-records.
    #[must_use]
    pub fn supersample(mut self, factor: f32) -> Self {
        self.policy.supersample = factor.max(1.0);
        self
    }

    /// Records this layer at `factor` times its resolution — for a power of
    /// two below one, the content at full resolution halved that many times
    /// by area averages, as a tiled layer's coarser levels are (or, where
    /// the content at full resolution is too large for one texture, drawn at
    /// that resolution directly): a reference for what a tiled layer shows at
    /// a coarser level of detail. For tests; not part of the API.
    #[doc(hidden)]
    #[cfg(any(test, feature = "internal-testing"))]
    #[must_use]
    pub fn test_resolution(mut self, factor: f32) -> Self {
        self.policy.test_resolution = factor;
        self
    }

    /// Records at `max(supersample, 1.5)`× **only while the texture is
    /// moving**, dropping back to the plain factor at rest (where `Auto`
    /// snaps for a 1:1 blit). Off by default: it costs one extra record at
    /// each rest↔motion transition.
    ///
    /// Meant for `Anim`-driven motion. A constant offset supplied from
    /// `view()` that dwells on one value for a frame counts as a rest, so
    /// app-driven motion pays the transition cost at every dwell. An opacity
    /// fade is not motion.
    #[must_use]
    pub fn supersample_in_motion(mut self, on: bool) -> Self {
        self.policy.supersample_in_motion = on;
        self
    }

    /// Re-record automatically when the content reacts to an event
    /// (captures it, publishes a message, invalidates layout/widgets,
    /// requests a redraw) or its cursor-dependent appearance changes.
    /// Enabled by default; disable it so that events no longer re-record.
    /// Explicit [`TextureCache::invalidate`], size and scale changes, and
    /// textures baked into this one, still do.
    ///
    /// Engine tracks that change only *paint* inside the subtree are not
    /// detected (the engine ticks in [`Host`](iced_animate::widget::Host),
    /// outside the subtree, so the child's shell stays silent); size changes
    /// are, because the renderer compares the recorded size.
    #[must_use]
    pub fn auto_invalidate(mut self, enabled: bool) -> Self {
        self.policy.auto_invalidate = enabled;
        self
    }

    /// Draw the content live, in place, whenever nothing needs a texture, and
    /// record only while the layer moves.
    ///
    /// Disabled by default. Enable it to keep an animation wrapper in the tree
    /// permanently: iced rebuilds a subtree whose wrapper appears or
    /// disappears, losing its scroll offsets and focus, so a wrapper added
    /// only for the length of an animation costs the content its state. With
    /// this on, the resting wrapper costs no record at all.
    ///
    /// "Nothing needs a texture" means the translation, scale and warp are
    /// not animating, the warp is not live, the opacity is `1.0` and there
    /// is no [`border_radius`](Self::border_radius) to cut; a
    /// resting translation or scale is drawn live under the same transform.
    /// The first frame of any movement records, and that record is always
    /// fresh: the texture is invalidated whenever the layer leaves live
    /// drawing, so content that changed while live is never shown stale. A
    /// layer carried by a moving ancestor is moving too.
    ///
    /// A member layer drawn live keeps its content as a display list,
    /// captured when the content changes and drawn at the layer's place
    /// every frame, without its ancestors being visited; under a map iced
    /// cannot draw, or a clip that is not a rectangle, the list is recorded
    /// into the texture instead.
    #[must_use]
    pub fn live_at_rest(mut self, enabled: bool) -> Self {
        self.policy.live_at_rest = enabled;
        self
    }

    /// Lets this layer find its members by drawing its content only for
    /// what is in view and the way to each member in view (a *culled*
    /// pass). Off by default: the layer then draws all of its content
    /// whenever it finds its members, which is always sound.
    ///
    /// Works directly with stock `iced::widget::*` containers (`Column`,
    /// `Row`, `Container`, `Scrollable`, `Button`, `Grid`, `KeyedColumn`,
    /// `MouseArea`, `Themer`, `Stack`, …), luminate's [`Stack`](crate::Stack),
    /// [`Pager`](crate::Pager), and
    /// third-party widgets.
    ///
    /// Turning it on is a promise about the content, which the layer cannot
    /// fully check: a widget can hand its tree tag, state, children, layout,
    /// `operate` and drawing to its content and stay invisible to every walk,
    /// while drawing differently under the viewport of a full traversal. With
    /// `true`, the application states that its content
    /// - holds no hidden widget whose drawing depends on the viewport beyond
    ///   skipping what lies outside it or clipping to its own bounds;
    /// - translates children only through standard `Operation::scrollable`
    ///   (such as `iced::widget::Scrollable`);
    /// - paints every widget within its layout box, so that a widget skipped
    ///   because its box lies outside the culled viewport paints nothing in
    ///   view (a drop shadow past the box breaks this).
    ///
    /// Where the promise holds, the culled pass draws what a full traversal
    /// draws in view; where it does not, the layer still validates joining
    /// members' order and translations as it draws, and redraws in full when
    /// it finds something unexpected.
    #[must_use]
    pub fn culled_discovery(mut self, trusted: bool) -> Self {
        self.policy.culled_discovery = trusted;
        self
    }

    /// Offsets the cached texture when compositing, without moving its
    /// layout box. Resolved every frame inside the widget, so an animated
    /// value keeps moving between view rebuilds. Costs neither a relayout
    /// nor a re-record ([`Tier::Composite`]); pointer input follows the
    /// moved image (see "Hit-testing and overlays" on [`Layer`]).
    #[must_use]
    pub fn translate(mut self, offset: impl Into<Anim<Vector>>) -> Self {
        self.translate = offset.into();
        self.translate.mark_tier(Tier::Composite);
        self
    }

    /// Scales the cached texture about its
    /// [`transform_origin`](Self::transform_origin) — its own centre unless
    /// told otherwise — when compositing. The layout box is unchanged, so
    /// siblings do not move. Pair a scale-up with
    /// [`supersample`](Self::supersample) to keep it sharp. A scale within
    /// `1e-4` of zero draws nothing and disables hit-testing; a negative one
    /// mirrors, as a [`transform`](Self::transform) with `scale(-1, -1)`
    /// would.
    #[must_use]
    pub fn scale(mut self, scale: impl Into<Anim<f32>>) -> Self {
        self.scale = scale.into();
        self.scale.mark_tier(Tier::Composite);
        self
    }

    /// Transforms the cached texture when compositing, by a CSS transform
    /// list: rotations, skews, non-uniform and negative scales, matrices and
    /// translations, applied in order about the
    /// [`transform_origin`](Self::transform_origin). Resolved every frame
    /// inside the widget, and costs neither a relayout nor a re-record
    /// ([`Tier::Composite`]): the texture is recorded upright and resampled
    /// under the whole map.
    ///
    /// The map composited is CSS's, with [`translate`](Self::translate) and
    /// [`scale`](Self::scale) standing in for the `translate` and `scale`
    /// properties: `translate · T(origin) · scale · list · T(−origin)`.
    /// Percentages in the list are of the layout box, resolved as it is
    /// laid out, so they follow it when it changes size.
    ///
    /// 3D functions (`rotateY`, `translateZ`, `perspective`, `matrix3d`…)
    /// are accepted; the box's plane is drawn flattened into the space it
    /// is laid out in.
    ///
    /// Animate it with [`Motion::to`](iced_animate::Motion::to),
    /// which interpolates lists the CSS way (see [`TransformList`]) and is
    /// resolved here against the layout box. Both backends resample through the
    /// [`FilterQuality`] and anti-alias the rotated quad's edges; a map that
    /// collapses the content draws nothing.
    ///
    /// The pointer follows the picture: the cursor handed to the content is
    /// mapped through the inverse, so a press lands on what it is drawn
    /// over. Native menus open at their owning widget's projected layout
    /// position and keep their ordinary window size. Content too large for
    /// a texture is recorded in tiles and drawn as one, under the same map.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use iced::Degrees;
    /// use iced::widget::text;
    /// use iced_texture_cache::layer;
    /// use iced_texture_cache::transform::TransformList;
    ///
    /// let _: iced_texture_cache::Element<'_, ()> = layer(text("tilted"))
    ///     .transform(TransformList::new().rotate(Degrees(-8.0)).skew_x(Degrees(4.0)))
    ///     .into();
    /// ```
    #[must_use]
    pub fn transform(mut self, transform: impl Into<Anim<TransformPose>>) -> Self {
        let transform = transform.into();
        transform.mark_tier(Tier::Composite);
        self.transform_mut().transform = transform;
        self
    }

    /// The point [`transform`](Self::transform) and [`scale`](Self::scale)
    /// act about, in the layout box: CSS `transform-origin`, the centre by
    /// default. Composite-tier like the transform itself.
    #[must_use]
    pub fn transform_origin(mut self, origin: impl Into<Anim<TransformOrigin>>) -> Self {
        let origin = origin.into();
        origin.mark_tier(Tier::Composite);
        self.transform_mut().origin = origin;
        self
    }

    /// Group opacity applied to the composited texture: the subtree fades as
    /// one image, not piece by piece. The cheapest thing to animate; it
    /// never affects snapping or supersampling.
    #[must_use]
    pub fn opacity(mut self, opacity: impl Into<Anim<f32>>) -> Self {
        self.opacity = opacity.into();
        self.opacity.mark_tier(Tier::Composite);
        self
    }

    /// Warps the cached texture when compositing: a non-affine collapse that
    /// [`scale`](Self::scale) cannot express. Resolved every frame inside the
    /// widget, and costs neither a relayout nor a re-record
    /// ([`Tier::Composite`]).
    ///
    /// A warp only ever shrinks the image inside its own rectangle, so
    /// siblings do not move and nothing has to make room. Drive it with a
    /// curve that does not overshoot — `curves::QUICK` and `curves::SMOOTH`
    /// are zero-bounce springs — since progress is clamped to `0..=1` and a
    /// bouncy curve would simply flatten against that ceiling.
    ///
    /// The pointer follows the picture: a press lands on the content it is
    /// drawn over, and where the collapsed shape does not reach — all of
    /// it, at progress `0` — the content sees no cursor at all.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use iced::widget::text;
    /// use iced_texture_cache::{GenieShape, layer};
    ///
    /// let _: iced_texture_cache::Element<'_, ()> = layer(text("collapsing"))
    ///     .genie(0.5, GenieShape::default())
    ///     .into();
    /// ```
    #[must_use]
    pub fn genie(mut self, progress: impl Into<Anim<f32>>, shape: GenieShape) -> Self {
        let progress = progress.into();
        progress.mark_tier(Tier::Composite);
        let effects = self.effects_mut();
        effects.warp_shape = Some(shape);
        effects.warp_progress = progress;
        self
    }

    /// Carries the content into another rectangle when compositing, the way
    /// an app's screen closes into its icon. `path` says where: at each
    /// progress, the rectangle the content is shown in and its corner
    /// radius, from the content's own bounds at progress `1`. [`Morph`] is
    /// the straight path; implement [`MorphPath`] to choreograph your own.
    ///
    /// The content is not stretched with the rectangle. It is scaled
    /// uniformly by whatever makes it cover the rectangle, centred on it,
    /// and the rectangle cuts away what overhangs, with a rounded mask on
    /// wgpu that keeps the corners at their radius in screen pixels
    /// ([`crate::MorphFrame::cover`]). Resolved every frame inside the widget, like
    /// [`genie`](Self::genie): no relayout, no re-record
    /// ([`Tier::Composite`]). The same path and [`crate::MorphFrame::cover`] give
    /// whatever has to follow the same rectangle — a shadow drawn outside
    /// the texture, say — the very same frame.
    ///
    /// While the morph runs the composite drops to
    /// [`FilterQuality::Bilinear`], since a small rectangle is a heavy
    /// minification of a texture with no mip chain, and the layer is never
    /// drawn live. [`translate`](Self::translate) and [`scale`](Self::scale)
    /// still apply, on top of the morph. A morph and a genie are not
    /// combined: while a morph runs it is what is drawn.
    ///
    /// The pointer follows the picture: a press lands on the content it is
    /// drawn over, and outside the rectangle the content sees no cursor.
    ///
    /// On the software backend the rounded mask is cut on the CPU again
    /// on every frame of the morph, and its edges scale with the content.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use iced::Rectangle;
    /// use iced::widget::text;
    /// use iced_texture_cache::{Morph, layer};
    ///
    /// let icon = Morph {
    ///     target: Rectangle::new([900.0, 10.0].into(), [32.0, 32.0].into()),
    ///     radius: 16.0,
    ///     target_radius: 8.0,
    /// };
    /// let _: iced_texture_cache::Element<'_, ()> = layer(text("closing"))
    ///     .morph(0.5, icon)
    ///     .into();
    /// ```
    #[must_use]
    pub fn morph(mut self, progress: impl Into<Anim<f32>>, path: impl MorphPath) -> Self {
        let progress = progress.into();
        progress.mark_tier(Tier::Composite);
        let effects = self.effects_mut();
        effects.morph = Some(Rc::new(path));
        effects.morph_progress = progress;
        self
    }

    /// Draws the content in place for [`Cached::live_at_rest`], in its own
    /// layer, so the z-order is the same as when composited. The transform is not snapped, so at rest the content
    /// lands exactly where it would without this wrapper.
    #[allow(clippy::too_many_arguments)]
    fn draw_live(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        // `draws_live` admits only maps that draw as affine ones.
        let Some(affine) = self.affine(bounds, renderer.scale_factor()) else {
            return;
        };
        // `draws_live` admits only maps iced can express to within a
        // negligible fraction of a pixel; the pointer follows what is drawn.
        let Some(transform) = geom::expressible(affine, bounds, renderer.scale_factor()) else {
            return;
        };
        let cursor = self.content_cursor(
            cursor,
            bounds,
            Affine::from(transform).into(),
            tree.state.downcast_ref::<State>(),
            renderer,
        );
        // Drawn where the holder carries it, which the clip and the culling
        // must see too (a page of a content stack is laid out beside the
        // viewport and carried into it); the pointer is the holder's to map.
        let carried = tree
            .state
            .downcast_ref::<State>()
            .node
            .lifecycle_state
            .carried
            .get();
        let transform = iced_core::Transformation::translate(carried.x, carried.y) * transform;
        let placed = Affine::with_translation(carried) * affine;
        // Its own plane is cut to its box (grown by any declared ink outset),
        // as its texture would be; its members are not (overflow is visible),
        // only by the viewport.
        let inset = geom::bleed_inset(BLEED, renderer.scale_factor());
        let own_bounds = self
            .visual_effects()
            .ink_outset()
            .expand_rect(bounds)
            .expand(inset);
        let own_clip = geom::composite_clip(own_bounds, placed, viewport);
        let members_viewport = *viewport * transform.inverse();
        if let Some(clip) = own_clip {
            renderer.with_layer(clip, |r| {
                r.with_transformation(transform, |r| {
                    self.draw_own_plane_shown(tree, r, theme, style, layout, cursor);
                });
            });
        } else {
            // Its own box is out of view, its members may not be: they join
            // it all the same, its whole content reached with nothing drawn.
            renderer.with_primitives(false, |r| {
                r.with_transformation(transform, |r| {
                    let _ = self.draw_own_plane_culled(tree, r, theme, style, layout, cursor);
                });
            });
        }
        renderer.with_transformation(transform, |r| {
            scene_node::render_members(
                &tree.state.downcast_ref::<State>().node,
                r,
                None,
                self.perspective_matrix(layout.bounds()),
                None,
                members_viewport,
            );
        });
    }

    /// Plans what a `Role::Own` scene needs (the tiles it will show) at most
    /// once on steady-state frames, skipping full planning altogether for plain
    /// leaf `Strategy::Texture` layers. Only when [`Self::prepare`] mutates the
    /// scene (a member joined, content recorded freshly, or strategy changed)
    /// does it re-plan in the same frame.
    #[allow(clippy::too_many_arguments)]
    fn plan_and_prepare(
        &self,
        node: &Rc<scene_node::Node>,
        picture: &scene_node::Picture,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: Rectangle,
    ) {
        let planned = if scene_node::needs_plan(node, picture, renderer, viewport) {
            scene_node::plan(node, renderer, viewport);
            true
        } else {
            false
        };
        let was_pending = node.is_pending() || node.tile_state.needs_tiles.get();
        let prev_strategy = node.lifecycle_state.strategy.get();
        let prev_version = node.damage_state.version.get();
        let prev_members = node.members.borrow().len();
        let record = self.prepare(tree, renderer, theme, style, layout, cursor);
        let mutated = was_pending
            || matches!(record, Record::Fresh)
            || node.lifecycle_state.strategy.get() != prev_strategy
            || node.damage_state.version.get() != prev_version
            || node.members.borrow().len() != prev_members
            || node.is_pending()
            || node.tile_state.needs_tiles.get();
        if mutated && (planned || scene_node::needs_plan(node, picture, renderer, viewport)) {
            scene_node::plan(node, renderer, viewport);
            if node.is_pending() || node.tile_state.needs_tiles.get() {
                let _ = self.prepare(tree, renderer, theme, style, layout, cursor);
            }
        }
    }

    /// Records this layer's own plane if it is stale — its content drawn,
    /// the layers inside joining it as members — and otherwise, when a
    /// member inside needs recording, reaches it: the content drawn once
    /// more with every primitive dropped.
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
    ) -> Record {
        let state = tree.state.downcast_ref::<State>();
        let node = &state.node;
        let Some(picture) = node.picture.get() else {
            return Record::Reused;
        };
        node.refresh_reader_selections(renderer);
        let geometry = picture.geometry;
        let bounds = layout.bounds();
        let cursor = self.content_cursor(
            cursor,
            bounds,
            self.flat_map(bounds, renderer.scale_factor()),
            state,
            renderer,
        );
        let key = (geometry.physical, geometry.texture_scale);
        // A live member keeps its content as a display list, drawn at its
        // place each frame without a texture.
        // Only content one texture holds: drawn turned, a live member falls
        // back to that texture.
        // A layer moving from one strategy to another starts over in the
        // new one: what it kept there predates changes the old one took in
        // (an invalidation consumed by tiles, a list or a texture).
        let previous = node.lifecycle_state.strategy.get();
        let entering = |strategy: scene_node::Strategy| {
            if previous != strategy {
                self.own_cache().invalidate();
            }
        };
        let mut unreplayable = false;
        if state.member.get()
            && state.at_rest
            && renderer.fits(geometry.physical)
            && self.draws_live(bounds, renderer.scale_factor())
        {
            let current_stamp = UnreplayableStamp {
                generation: self.own_cache().generation(),
                shape: state.shape,
                key,
            };
            if state.unreplayable.get() != Some(current_stamp) {
                if self.keep_content(
                    tree,
                    renderer,
                    theme,
                    style,
                    layout,
                    cursor,
                    key,
                    previous != scene_node::Strategy::Live,
                ) {
                    state.unreplayable.set(None);
                    node.lifecycle_state
                        .strategy
                        .set(scene_node::Strategy::Live);
                    return Record::Reused;
                }
                unreplayable = true;
            }
        }
        // Too large for one texture: recorded in tiles of what is visible,
        // through the content's own drawing, one logical layer still. So is
        // a layer the plan draws minified past `EXACT_LEVELS` anywhere: its
        // tiles' coarse levels and one texture's would show it a few levels
        // apart (`node::minified_past_exact`).
        if !renderer.fits(geometry.physical) || scene_node::tiled_past_exact(node) {
            node.discovery_state.covered.set(None);
            let was_tiled = node
                .lifecycle_state
                .strategy
                .replace(scene_node::Strategy::Tiled)
                == scene_node::Strategy::Tiled;
            self.record_tiles(tree, renderer, theme, style, layout, cursor, !was_tiled);
            state.recorded.set(Some(key));
            if node.is_pending() {
                node.set_pending(false);
                self.reach(tree, renderer, theme, style, layout, cursor);
            }
            return Record::Reused;
        }
        entering(scene_node::Strategy::Texture);
        if unreplayable {
            state.unreplayable.set(Some(UnreplayableStamp {
                generation: self.own_cache().generation(),
                shape: state.shape,
                key,
            }));
        }
        node.discovery_state.covered.set(None);
        let told = self.own_cache().generation() == state.propagated_generation;
        let record = self.record(tree, renderer, theme, style, layout, cursor, &geometry);
        state.recorded.set(Some(key));
        node.lifecycle_state
            .strategy
            .set(scene_node::Strategy::Texture);
        match record {
            Record::Fresh => {
                // A record of a change no ancestor was told of yet: the group
                // around accounts for this layer's whole footprint.
                if !told {
                    node.damage_state
                        .untold
                        .set(node.damage_state.untold.get().wrapping_add(1));
                }
                node.changed();
                node.set_pending(false);
            }
            Record::Reused if node.is_pending() => {
                node.set_pending(false);
                self.reach(tree, renderer, theme, style, layout, cursor);
            }
            _ => {}
        }
        record
    }

    /// Keeps the content as a display list, if it is stale: drawn with the
    /// layers inside joining this one as members. Returns whether the list
    /// can stand in for the content; when it cannot (it holds a text
    /// editor's buffer or a canvas's geometry, which cannot be kept), a
    /// warning is logged once and the caller records a texture instead.
    #[allow(clippy::too_many_arguments)]
    fn keep_content(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        key: (Size<u32>, f32),
        entering_live: bool,
    ) -> bool {
        let state = tree.state.downcast_ref::<State>();
        let node = &state.node;
        let told = self.own_cache().generation() == state.propagated_generation;
        let invalidated = self.own_cache().is_invalidated();
        let stale = invalidated
            || entering_live
            || node.lifecycle_state.list.borrow().is_none()
            || state.listed.get() != Some(key)
            || node.discovery_state.uncovered.get();
        if stale {
            // The content for a culled viewport when its reports allow
            // (what is in view, and the way to every member that shows
            // there: `crate::discovery`), else all of it; captured again in
            // full when the culled pass turns out unsound.
            let culling = self.culling(tree, layout, renderer.frame());
            let (mut list, sound) = Self::capture_plane(tree, renderer, |r| {
                self.draw_own_plane(tree, r, theme, style, layout, cursor, culling.as_ref())
            });
            let covered = if sound {
                culling.map(|culling| culling.viewport)
            } else {
                list = renderer.capture(|r| {
                    let _ = self.draw_own_plane(tree, r, theme, style, layout, cursor, None);
                });
                None
            };
            if !list.is_replayable() {
                if !state.warned_unkept.replace(true) {
                    log::warn!(
                        "{} holds content that cannot be kept as a display list (a text editor or \
                         a canvas): it is drawn from a texture rather than live",
                        self.own_cache().id()
                    );
                }
                return false;
            }
            let _ = self.own_cache().take_invalidated();
            if !told {
                node.damage_state
                    .untold
                    .set(node.damage_state.untold.get().wrapping_add(1));
            }
            node.discovery_state.covered.set(covered);
            *node.lifecycle_state.list.borrow_mut() = Some(list);
            node.lifecycle_state
                .list_version
                .set(node.lifecycle_state.list_version.get().wrapping_add(1));
            node.changed();
            node.set_pending(false);
            state.listed.set(Some(key));
            true
        } else {
            if node.is_pending() {
                node.set_pending(false);
                self.reach(tree, renderer, theme, style, layout, cursor);
            }
            let replayable = node
                .lifecycle_state
                .list
                .borrow()
                .as_ref()
                .is_some_and(crate::DisplayList::is_replayable);
            if !replayable && !state.warned_unkept.replace(true) {
                log::warn!(
                    "{} holds content that cannot be kept as a display list (a text editor or \
                     a canvas): it is drawn from a texture rather than live",
                    self.own_cache().id()
                );
            }
            replayable
        }
    }

    /// Reaches the members inside whose textures need recording: the
    /// content drawn with every primitive dropped, the layers inside joining
    /// this one again on the way.
    #[allow(clippy::too_many_arguments)]
    fn reach(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
    ) {
        renderer.with_primitives(false, |r| {
            let _ = self.draw_own_plane_culled(tree, r, theme, style, layout, cursor);
        });
    }

    /// After a pass over the content that drew or kept quads soft-edged
    /// where snapping is on (`unsnapped`, the count before the pass): the
    /// layer is unsettled. A widget may draw by what it drew before:
    /// `iced_animate`'s `Shape` snaps its quad to the device grid only when
    /// its box is where its last draw put it, so its first draw, and a draw
    /// after a move, is soft-edged. Kept in a texture or a display list,
    /// such a draw would stay for as long as nothing records the layer
    /// again, and the pixels would depend on the history — whether an
    /// earlier pass or frame drew the content where it is — so a retained
    /// window would differ from a fresh one (by up to 128 at a half-covered
    /// edge, on wgpu at fractional scales). An unsettled layer is recorded
    /// again at the first frame its content holds still (`update`), once
    /// for that layout: soft-edged then too, it is so at rest. Only where
    /// the backend snaps: tiny-skia draws a quad alike either way.
    ///
    /// A first draw is not one: [`first_draw`](Self::first_draw) makes it
    /// one drawn as at rest, as Shape draws content drawn there before.
    pub(super) fn settle(tree: &Tree, renderer: &Renderer, layout: Layout<'_>, counts: (u64, u64)) {
        let state = tree.state.downcast_ref::<State>();
        let (unsnapped, quads) = counts;
        let soft = crate::renderer::UNSNAPPED.with(Cell::get) != unsnapped;
        // A pass that drew no quad (its primitives dropped) tells nothing.
        if crate::renderer::QUADS.with(Cell::get) != quads {
            state.soft.set(soft);
        }
        if renderer.backend() != crate::Backend::Wgpu || !soft {
            return;
        }
        let content = content_hash(state.shape, layout);
        if state.retried.get() != Some(content) {
            state.unsettled.set(Some(content));
        }
    }

    /// Before the first pass over new content — the layer's first, or the
    /// first after its content tree took another shape, which makes widget
    /// states anew — a pass with every primitive dropped, under the same
    /// culling: a widget that draws by its last draw (`Shape`) then
    /// draws new content as content drawn there before, whatever passes or
    /// frames came first; a fresh window's first frame draws what a window
    /// that drew the content before does. Only where the backend snaps
    /// (see [`settle`](Self::settle)).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn first_draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        culling: Option<&discovery::Culling>,
    ) {
        let state = tree.state.downcast_ref::<State>();
        if renderer.backend() != crate::Backend::Wgpu
            || state.first_drawn.replace(state.shape) == state.shape
        {
            return;
        }
        with_warming(state.node.id, || {
            renderer.with_primitives(false, |r| {
                let _ = self.draw_own_plane(tree, r, theme, style, layout, cursor, culling);
            });
        });
    }

    /// A pass over the layer's own plane (`pass`, which returns whether it
    /// was sound) captured as a display list, made up for as a first draw
    /// is at no extra cost where nothing needs it: instead of a
    /// warm-up before, a first pass over new content is captured again
    /// when it drew or kept quads soft-edged, which the capture before then
    /// made up the history of — the list kept is the one a warm-up and a
    /// pass make. The first capture is discarded whole, and so is what it
    /// told `settle`. Content that draws by no history (no soft-edged
    /// quad) is traversed once, as on tiny-skia.
    fn capture_plane(
        tree: &Tree,
        renderer: &mut Renderer,
        mut pass: impl FnMut(&mut Renderer) -> bool,
    ) -> (crate::DisplayList, bool) {
        let state = tree.state.downcast_ref::<State>();
        let mut sound = true;
        let first = renderer.backend() == crate::Backend::Wgpu
            && state.first_drawn.replace(state.shape) != state.shape;
        let unsnapped = crate::renderer::UNSNAPPED.with(Cell::get);
        let unsettled = state.unsettled.get();
        let list = renderer.capture(|r| sound = pass(r));
        if !first || crate::renderer::UNSNAPPED.with(Cell::get) == unsnapped {
            return (list, sound);
        }
        state.unsettled.set(unsettled);
        crate::renderer::UNSNAPPED.with(|count| count.set(unsnapped));
        let list = renderer.capture(|r| sound = pass(r));
        (list, sound)
    }

    /// Draws the layer's own plane: its content, the layers inside joining
    /// it as members instead of drawing — for the layer's box, or, under
    /// `culling`, for its culled viewport (`crate::discovery`). Returns
    /// whether the pass was sound (always, for a full one); an unsound one
    /// leaves its content untrusted until it reports something new.
    #[allow(clippy::too_many_arguments)]
    fn draw_own_plane(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        culling: Option<&discovery::Culling>,
    ) -> bool {
        self.first_draw(tree, renderer, theme, style, layout, cursor, culling);
        let counts = pass_counts();
        #[cfg(test)]
        TRAVERSALS.with(|count| count.set(count.get() + 1));
        let state = tree.state.downcast_ref::<State>();
        state.joined_for.set(Some(layout.bounds()));
        let node = &state.node;
        // The members as they were, given back if the content's draw
        // unwinds: a panic leaves the scene as it was before the pass.
        let before = MembersBefore {
            node,
            members: Some(std::mem::take(&mut *node.members.borrow_mut())),
        };
        node.members_drawn_again();
        node.changed();
        // Every pass that joins members draws the content for its own box,
        // whatever part of it the pass needs: a layer the content opens
        // over its viewport (a stock iced `Stack`'s), which clips members,
        // then clips them alike in every pass — recorded, captured, reached
        // or drawn live — as a fresh window's first frame does (measured:
        // the differential test's seeds 3, 12, 17 and 28 differ with each
        // pass's own viewport, the stack's clip following it). A culled pass
        // draws for less, only where every container reported how it draws:
        // a clip opened there cuts members as it does for the box
        // (`report::clip`).
        let viewport = culling.map_or_else(
            || {
                scene_node::InkOutset::from_padding(self.ink_overflow_padding())
                    .expand_rect(layout.bounds())
            },
            |culling| culling.viewport,
        );
        let parent = layer_context::Parent {
            node: Rc::clone(node),
            origin: renderer.transformation(),
            depth: renderer.clip_depth(),
            perspective: self.perspective_matrix(layout.bounds()),
        };
        let sound = discovery::with_pass(node, culling, || {
            layer_context::with_frame(Frame::Exclude(parent), || {
                self.content.as_widget().draw(
                    &tree.children[0],
                    renderer,
                    theme,
                    style,
                    layout,
                    cursor,
                    &viewport,
                );
            });
        });
        // A member this pass did not find (culled out of view) holds
        // textures nothing draws any more: they are freed once a frame
        // passes unused, and recorded again if it is found again.
        let before = before.finish();
        let found: std::collections::HashSet<scene_node::NodeId> = node
            .members
            .borrow()
            .iter()
            .map(|member| member.id)
            .collect();
        for dropped in &before {
            if !found.contains(&dropped.id) {
                scene_node::release_dropped(dropped, renderer);
            }
        }
        if sound {
            node.discovery_state
                .joined_under
                .set(culling.map(|culling| culling.viewport));
            node.discovery_state.joined.set(true);
            node.discovery_state.uncovered.set(false);
        } else {
            node.discovery_state.untrusted.set(true);
        }
        Self::settle(tree, renderer, layout, counts);
        sound
    }

    /// Draws the layer's own plane for its culled viewport when its content
    /// reports how it draws (see [`Self::draw_own_plane`]); when that pass
    /// is unsound, finds the members again in full, primitives dropped (what
    /// the culled pass drew of its own plane stands: it drew what is in
    /// view). Returns the viewport the members were found for, `None` for
    /// the box.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_own_plane_culled(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
    ) -> Option<Rectangle> {
        let culling = self.culling(tree, layout, renderer.frame());
        if self.draw_own_plane(
            tree,
            renderer,
            theme,
            style,
            layout,
            cursor,
            culling.as_ref(),
        ) {
            return culling.map(|culling| culling.viewport);
        }
        renderer.with_primitives(false, |r| {
            let _ = self.draw_own_plane(tree, r, theme, style, layout, cursor, None);
        });
        None
    }

    /// Draws the layer's own plane where it is seen (drawn live): for its
    /// culled viewport when it may be, captured first and shown only if the
    /// pass turns out sound — an unsound pass is discarded whole, pixels
    /// included, and the content drawn again for its box. A culled pass
    /// that is sound but holds content a display list cannot keep (a
    /// canvas) is drawn again directly, culled.
    #[allow(clippy::too_many_arguments)]
    fn draw_own_plane_shown(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
    ) {
        let Some(culling) = self.culling(tree, layout, renderer.frame()) else {
            let _ = self.draw_own_plane(tree, renderer, theme, style, layout, cursor, None);
            return;
        };
        let (list, sound) = Self::capture_plane(tree, renderer, |r| {
            self.draw_own_plane(tree, r, theme, style, layout, cursor, Some(&culling))
        });
        if !sound {
            let _ = self.draw_own_plane(tree, renderer, theme, style, layout, cursor, None);
        } else if !renderer.replay(&list) {
            let _ =
                self.draw_own_plane(tree, renderer, theme, style, layout, cursor, Some(&culling));
        }
    }

    /// The culled pass this layer's content can be drawn for now, if any:
    /// what is in view is known this frame, the layer is not in or a 3D
    /// rendering context, no pane of glass reads it or a layer around it
    /// (a blur reads past what is in view), and its content reported how it
    /// draws.
    fn culling(&self, tree: &Tree, layout: Layout<'_>, frame: u64) -> Option<discovery::Culling> {
        if !self.policy.culled_discovery || !discovery::enabled() {
            return None;
        }
        let node = &tree.state.downcast_ref::<State>().node;
        let (at, visible) = node.discovery_state.visible.get()?;
        if at != frame || !discovery::may_cull(node) {
            return None;
        }
        discovery::Culling::new(node, layout.bounds(), visible)
    }

    /// Records the content into the texture if it is stale, at the place
    /// and scale `composite` gives it; see [`crate::TextureRenderer::record`].
    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        composite: &geom::CompositeGeometry,
    ) -> Record {
        let bounds = layout.bounds();
        // The content's layout origin lands `BLEED` texels into the texture,
        // whatever the texture is composited at: with `LayoutOnly` that is
        // the snapped origin, which displaces the image by the snap delta
        // (up to ½ device pixel) instead of resampling it. The content is
        // drawn in full, for its box (`draw_own_plane`): the texture holds
        // all of it.
        // `inset_x`/`inset_y` are `BLEED` (+ host `ink_overflow`) made whole texels.
        let origin = Vector::new(composite.inset_x - bounds.x, composite.inset_y - bounds.y);

        let state = tree.state.downcast_ref::<State>();
        #[cfg(any(test, feature = "internal-testing"))]
        {
            // `test_resolution` of a power of two below one: the texture is the
            // content at full resolution halved that many times, as a tiled
            // layer's coarser levels are.
            let halvings = if self.policy.test_resolution < 1.0 {
                (1.0 / self.policy.test_resolution).log2().round().max(0.0) as u32
            } else {
                0
            };
            let full_physical = Size::new(
                (composite.cache_bounds.width
                    * composite.texture_scale
                    * (1_u32 << halvings) as f32)
                    .round() as u32,
                (composite.cache_bounds.height
                    * composite.texture_scale
                    * (1_u32 << halvings) as f32)
                    .round() as u32,
            );
            if halvings > 0 && renderer.fits(full_physical) {
                let full = &state.test_full;
                if self.own_cache().take_invalidated() {
                    full.invalidate();
                }
                let scale = composite.texture_scale * (1_u32 << halvings) as f32;
                let physical = Size::new(
                    (composite.cache_bounds.width * scale).round() as u32,
                    (composite.cache_bounds.height * scale).round() as u32,
                );
                let record =
                    state
                        .node
                        .record_own(renderer, full, physical, scale, Vector::ZERO, |r| {
                            r.with_translation(origin, |r| {
                                let _ = discovery::recording(|| {
                                    self.draw_own_plane(tree, r, theme, style, layout, cursor, None)
                                });
                            });
                        });
                if matches!(record, Record::Fresh)
                    || self.own_cache().record_count() == 0
                    || !renderer.holds(self.own_cache())
                {
                    let _ = renderer.reduce(
                        full,
                        self.own_cache(),
                        halvings,
                        (0, 0),
                        composite.physical,
                        composite.texture_scale,
                        None,
                    );
                    return Record::Fresh;
                }
                return record;
            }
        }

        state.node.record_own(
            renderer,
            self.own_cache(),
            composite.physical,
            composite.texture_scale,
            Vector::ZERO,
            |r| {
                // Texture space: `(0, 0)` is the (padded, possibly snapped) origin.
                r.with_translation(origin, |r| {
                    let _ = discovery::recording(|| {
                        self.draw_own_plane(tree, r, theme, style, layout, cursor, None)
                    });
                });
            },
        )
    }

    /// Invalidates the texture when recording follows live drawing. `update`
    /// does this on each frame's `RedrawRequested`; a frame drawn before that
    /// reached `update` still has the flag from its live spell, and a texture
    /// that predates it.
    fn leave_live(&self, state: &State) {
        if state.live.replace(false) {
            self.own_cache().invalidate();
        }
    }
}

#[cfg(test)]
thread_local! {
    /// How many times any layer on this thread drew its own content: what a
    /// retained scene keeps to changes.
    pub(crate) static TRAVERSALS: Cell<usize> = const { Cell::new(0) };
}

/// Carries the layer whose tree is `tree` by `by`, as its holder draws it
/// (see `Node::carried`). Returns whether it changed. A no-op for a tree
/// that is not a layer's.
///
/// `moving` says the holder is carrying it somewhere (a slide in progress):
/// the layer is then not at rest, whatever this frame's translation.
pub(crate) fn carry(tree: &Tree, by: Vector, moving: bool) -> bool {
    if tree.tag != tree::Tag::of::<State>() {
        return false;
    }
    let node = &tree.state.downcast_ref::<State>().node;
    let changed = node.lifecycle_state.carried.get() != by;
    node.lifecycle_state.carried.set(by);
    node.lifecycle_state.carried_moving.set(moving);
    changed
}

/// How many times the layer whose tree is `tree` has recorded its texture;
/// `None` when `tree` is not a layer's.
#[cfg(all(test, feature = "tiny-skia"))]
pub(crate) fn record_count(tree: &Tree) -> Option<u64> {
    if tree.tag != tree::Tag::of::<State>() {
        return None;
    }
    Some(
        tree.state
            .downcast_ref::<State>()
            .node
            .own
            .borrow()
            .record_count(),
    )
}

/// Leaving the tree: the layer around must reach its content again, or it
/// keeps drawing this one as a member; and a snapshot source is kept for
/// its renderer's next boundary, which takes it as the frame before
/// completed it (absence is published one boundary later).
impl Drop for State {
    fn drop(&mut self) {
        scene_node::left_tree(&self.node);
        if let Some(parent) = self.node.parent() {
            // Before the next boundary, which takes the parent as last drawn.
            parent.remove_member(&self.node);
            parent.set_pending(true);
            parent.mark_pending();
            parent.changed();
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OverlayCacheKey {
    epoch: u64,
    backend: Backend,
    bounds: [u32; 4],
    children: usize,
    projection: native_overlay::ProjectionKey,
}

#[derive(Debug)]
pub(super) struct State {
    overlay_layout: layout::Node,
    overlay_epoch: u64,
    overlay_cache: Option<OverlayCacheKey>,
    pub(super) flat_captures: std::cell::RefCell<crate::pointer::Captures<Point>>,
    pub(super) event_to_content: Cell<iced_core::Transformation>,
    cache_id: TextureCacheId,
    /// Whether the layer was given its cache; see [`Layer::cache`].
    explicit: bool,
    /// The layer's own texture when it was given none.
    own: TextureCache,
    /// The layer in the retained scene: its picture, its members, its
    /// surface.
    pub(super) node: Rc<Node>,
    /// Whether the layer was a member of another when it was last drawn.
    member: Cell<bool>,
    /// The size and scale its texture was last recorded at.
    recorded: Cell<Option<(Size<u32>, f32)>>,
    /// The size and scale its content was last kept at, as a display list.
    listed: Cell<Option<(Size<u32>, f32)>>,
    /// The size and scale its tiles were last recorded at.
    pub(super) tiled: Cell<Option<(Size<u32>, f32)>>,
    /// For [`Layer::test_resolution`]: the content at full resolution, which
    /// the layer's texture is reduced from.
    #[cfg(any(test, feature = "internal-testing"))]
    test_full: TextureCache,
    /// Whether the warning that content which cannot be kept draws as a
    /// texture has been logged. Once per widget.
    warned_unkept: Cell<bool>,
    /// When `keep_content` found unreplayable content (a canvas or text
    /// editor): the stamp at which it was found unreplayable, so idle frames
    /// stay on `Strategy::Texture` without re-capturing or invalidating.
    unreplayable: Cell<Option<UnreplayableStamp>>,
    activity: Activity,
    /// The child's `mouse::Interaction` on the previous frame. A change means
    /// its cursor-dependent appearance changed, even when it was the layer
    /// that moved, not the cursor, so the cache must be re-recorded.
    last_interaction: mouse::Interaction,
    /// The effective transform seen on the previous `RedrawRequested`.
    last_transform: Option<Homography>,
    /// The translation the holder carried the layer by on the previous
    /// `RedrawRequested`: a carried layer is moving too.
    last_carried: Option<Vector>,
    /// The layout bounds seen on the previous `RedrawRequested`.
    ///
    /// A `Cached` with no animation of its own can still be moving: an
    /// ancestor may be animating the space it is laid out in, the way a card
    /// re-centres its header as the page stack below it interpolates its
    /// height. Comparing bounds between frames is how it finds out — the
    /// same question `Shape` asks, for the same reason.
    last_bounds: Option<Rectangle>,
    /// The layout bounds the last pass that joined the members drew the
    /// content for ([`Layer::draw_own_plane`]). The members' attachments
    /// hold what the content opened around them where it drew them — a
    /// stock `Stack`'s layer over this layer's box, a clip — in the layout
    /// space; laid out anywhere else, the layer joins them again.
    joined_for: Cell<Option<Rectangle>>,
    /// Where the layout put this widget the last time nothing was moving it.
    ///
    /// [`PixelSnap::LayoutOnly`] snaps *this* rather than the live bounds, and
    /// adds the travel since on top untouched. Holding it for the length of a
    /// move is what separates the discrete part of the origin from the smooth
    /// one when the motion arrives through layout — as it does for a card
    /// header re-centred by the page stack below it, which has no transform of
    /// its own to split the two.
    pub(super) snap_anchor: Option<Point>,
    /// The transform is not animating and did not change since the previous
    /// frame: the texture may snap to the device grid.
    pub(super) at_rest: bool,
    /// The cache generation last propagated to the ancestors.
    propagated_generation: u64,
    /// The composite (transform, opacity, genie and morph progress) seen on
    /// the previous `RedrawRequested`. These change the picture without
    /// re-recording this texture, so an enclosing texture that bakes it in
    /// must be told about them separately.
    last_composite: Option<(Homography, f32, f32, f32)>,
    /// Hash of composite-tier visual effects (filters, corners, box/text
    /// shadows, ink overflow) seen on the previous `RedrawRequested`, so
    /// animating them notifies non-layer recording ancestors too.
    last_effects_hash: Option<u64>,
    /// Whether the previous frame was drawn live in place (`Role::Own`,
    /// [`Layer::live_at_rest`]). Starts `true`, so a layer that is moving from
    /// its very first frame records afresh even with a cache that holds
    /// another tree's picture.
    live: Cell<bool>,
    /// The content tree's shape after the last diff ([`content_shape`]): a
    /// new one re-records the layer's own plane.
    shape: Option<u64>,
    /// A pass drew some of the content soft-edged as moving
    /// ([`Layer::settle`]): the content as laid out last seen
    /// ([`content_hash`]), recorded again once it holds still.
    unsettled: Cell<Option<u64>>,
    /// The content last recorded again by [`Layer::settle`]: soft-edged in
    /// that record too, it is so at rest, and is not recorded once more.
    retried: Cell<Option<u64>>,
    /// The content tree's shape its first draw was last made up for
    /// ([`Layer::first_draw`]): `None` before the first pass.
    first_drawn: Cell<Option<u64>>,
    /// The last pass over the content that drew or kept quads drew some
    /// soft-edged ([`Layer::settle`]): a record of it asks for a settling
    /// frame.
    soft: Cell<bool>,
    /// Fingerprint of the draw-time theme (`iced_core::theme::Base`) and
    /// `renderer::Style` last drawn with; a change re-records this layer's
    /// own plane so theme switches never leave stale pixels behind.
    draw_theme: Cell<Option<u64>>,
}

impl State {
    fn new(cache: Option<&TextureCache>, explicit: bool) -> Self {
        let own = match cache {
            Some(cache) if explicit => cache.for_layer(),
            _ => TextureCache::new(),
        };
        Self {
            overlay_layout: layout::Node::default(),
            overlay_epoch: 0,
            overlay_cache: None,
            flat_captures: std::cell::RefCell::default(),
            event_to_content: Cell::new(iced_core::Transformation::IDENTITY),
            cache_id: own.id(),
            explicit,
            node: Node::new(own.clone()),
            own,
            member: Cell::new(false),
            recorded: Cell::new(None),
            listed: Cell::new(None),
            tiled: Cell::new(None),
            #[cfg(any(test, feature = "internal-testing"))]
            test_full: TextureCache::new(),
            warned_unkept: Cell::new(false),
            unreplayable: Cell::new(None),
            activity: Activity::default(),
            last_interaction: mouse::Interaction::None,
            last_transform: None,
            last_bounds: None,
            joined_for: Cell::new(None),
            last_carried: None,
            snap_anchor: None,
            at_rest: false,
            propagated_generation: 0,
            last_composite: None,
            last_effects_hash: None,
            live: Cell::new(true),
            shape: None,
            unsettled: Cell::new(None),
            retried: Cell::new(None),
            first_drawn: Cell::new(None),
            soft: Cell::new(false),
            draw_theme: Cell::new(None),
        }
    }
}

/// Stamp recording the content state at which `keep_content` found an
/// unreplayable draw call (a canvas or text editor).
#[derive(Debug, Clone, Copy, PartialEq)]
struct UnreplayableStamp {
    generation: u64,
    shape: Option<u64>,
    key: (Size<u32>, f32),
}

thread_local! {
    /// A feedback read inside a layer asked for the next frame, for the
    /// outermost layer to ask of the window (see `Layer::update`).
    static FEEDBACK_ASK: Cell<bool> = const { Cell::new(false) };
    /// The node of the layer whose warm-up pass is drawing
    /// ([`Layer::first_draw`]), `None` outside one.
    static WARMING: Cell<Option<scene_node::NodeId>> = const { Cell::new(None) };
}

/// Runs `f` with `WARMING` set to `Some(node_id)`, restoring the previous
/// value when `f` returns or unwinds.
fn with_warming<R>(node_id: scene_node::NodeId, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<scene_node::NodeId>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = WARMING.try_with(|warming| warming.set(self.0));
        }
    }
    let outer = WARMING.with(|warming| warming.replace(Some(node_id)));
    let _restore = Restore(outer);
    f()
}

/// Runs `f` with `UNSNAPPED` preserved across the call, restoring it even if
/// `f` unwinds.
fn with_preserved_unsnapped<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(u64);
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = crate::renderer::UNSNAPPED.try_with(|count| count.set(self.0));
        }
    }
    let unsnapped = crate::renderer::UNSNAPPED.with(Cell::get);
    let _restore = Restore(unsnapped);
    f()
}

/// Runs `f` inside an outermost-layer feedback-ask scope when `outermost` is
/// `true`, returning `f`'s result and whether any layer inside asked for a
/// feedback redraw. Restores the outer `FEEDBACK_ASK` state even on unwind so
/// a flag never leaks across sibling trees.
fn with_feedback_ask_scope<R>(outermost: bool, f: impl FnOnce() -> R) -> (R, bool) {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = FEEDBACK_ASK.try_with(|ask| ask.set(self.0));
        }
    }
    if !outermost {
        return (f(), false);
    }
    let outer = FEEDBACK_ASK.with(|ask| ask.replace(false));
    let _restore = Restore(outer);
    let result = f();
    let asked = FEEDBACK_ASK.with(|ask| ask.replace(false));
    (result, asked)
}

/// The quads drawn or kept so far, soft-edged and all, for
/// [`Layer::settle`] to judge a pass by.
pub(super) fn pass_counts() -> (u64, u64) {
    (
        crate::renderer::UNSNAPPED.with(Cell::get),
        crate::renderer::QUADS.with(Cell::get),
    )
}

/// Whether `node`'s warm-up pass ([`Layer::first_draw`]) is drawing: its
/// members join it, and do no work of their own.
fn warming(node: &Rc<Node>) -> bool {
    WARMING.with(Cell::get) == Some(node.id)
}

/// The shape of a layer's content tree: each widget's tag and its number of
/// children, down to the layers it holds (which keep their own planes and
/// shapes) but not into them. iced keeps a widget's state, and with it an
/// explicit layer's texture, while the tags match; a new shape is new content,
/// which no event or size change need announce. Widgets without state share
/// one tag, so for an explicit [`.cache(handle)`](Layer::cache) layer,
/// replacing a stateless widget with another of the same child count keeps
/// the shape: like a paint change, that must be signalled via
/// [`TextureCache::invalidate`]. Uncached layers (`layer(content)`) refresh
/// automatically on every view rebuild.
fn content_shape(tree: &Tree) -> u64 {
    use std::hash::{Hash, Hasher};
    fn walk(tree: &Tree, hasher: &mut std::collections::hash_map::DefaultHasher) {
        tree.tag.hash(hasher);
        if tree.tag == tree::Tag::of::<State>() {
            return;
        }
        tree.children.len().hash(hasher);
        for child in &tree.children {
            walk(child, hasher);
        }
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    walk(tree, &mut hasher);
    hasher.finish()
}

/// The content as a pass draws it ([`Layer::settle`]): its tree's
/// shape and every box of its layout, exactly.
fn content_hash(shape: Option<u64>, layout: Layout<'_>) -> u64 {
    use std::hash::{Hash, Hasher};
    fn walk(layout: Layout<'_>, hasher: &mut std::collections::hash_map::DefaultHasher) {
        let bounds = layout.bounds();
        [bounds.x, bounds.y, bounds.width, bounds.height]
            .map(f32::to_bits)
            .hash(hasher);
        let mut children = 0_usize;
        for child in layout.children() {
            walk(child, hasher);
            children += 1;
        }
        children.hash(hasher);
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    shape.hash(&mut hasher);
    walk(layout, &mut hasher);
    hasher.finish()
}

/// Fingerprint of the draw-time theme and base renderer style used to detect
/// theme switches and `Themer` overrides in [`Layer::draw`].
fn draw_theme_stamp<Theme: iced_core::theme::Base>(theme: &Theme, style: &renderer::Style) -> u64 {
    use std::hash::{Hash, Hasher};

    fn hash_color(color: iced_core::Color, hasher: &mut std::collections::hash_map::DefaultHasher) {
        let canonical = |v: f32| {
            if v == 0.0 {
                0.0_f32.to_bits()
            } else {
                v.to_bits()
            }
        };
        [
            canonical(color.r),
            canonical(color.g),
            canonical(color.b),
            canonical(color.a),
        ]
        .hash(hasher);
    }

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    theme.name().hash(&mut hasher);
    match theme.mode() {
        iced_core::theme::Mode::None => 0_u8,
        iced_core::theme::Mode::Light => 1_u8,
        iced_core::theme::Mode::Dark => 2_u8,
    }
    .hash(&mut hasher);
    let base = theme.base();
    hash_color(base.background_color, &mut hasher);
    hash_color(base.text_color, &mut hasher);
    match theme.palette() {
        Some(palette) => {
            1_u8.hash(&mut hasher);
            hash_color(palette.background, &mut hasher);
            hash_color(palette.text, &mut hasher);
            hash_color(palette.primary, &mut hasher);
            hash_color(palette.success, &mut hasher);
            hash_color(palette.warning, &mut hasher);
            hash_color(palette.danger, &mut hasher);
        }
        None => 0_u8.hash(&mut hasher),
    }
    hash_color(style.text_color, &mut hasher);
    hasher.finish()
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer>
    for Layer<'_, Message, Theme, Renderer>
where
    Theme: iced_core::theme::Base,
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::new(self.cache.as_ref(), self.policy.explicit))
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        let state = tree.state.downcast_ref::<State>();
        if state.explicit != self.policy.explicit
            || (self.policy.explicit
                && self
                    .cache
                    .as_ref()
                    .is_some_and(|cache| cache.id() != state.cache_id))
        {
            tree.state = self.state();
        }
        tree.diff_children(std::slice::from_ref(&self.content));
        // The same layer widget in the slot, with content of another shape
        // (one layer replaced by another): its texture holds the old
        // content, which nothing else would re-record.
        let shape = content_shape(&tree.children[0]);
        let state = tree.state.downcast_mut::<State>();
        state.overlay_epoch = state.overlay_epoch.wrapping_add(1);
        let shape_changed = state.shape.replace(shape).is_some_and(|old| old != shape);
        // An uncached layer (`!explicit`) has no handle with which its caller
        // can signal a content change, so every view rebuild refreshes its
        // cached representation (texture, tiles, or live-member display list).
        // A standalone `live_at_rest` layer draws its content directly without
        // caching, and `update` already invalidates when it leaves live
        // drawing.
        let caches_content = !state.live.get() || state.member.get();
        if (!self.policy.explicit && caches_content) || shape_changed {
            state.own.invalidate();
        }
    }

    fn size(&self) -> Size<Length> {
        self.content.as_widget().size()
    }

    fn size_hint(&self) -> Size<Length> {
        self.content.as_widget().size_hint()
    }

    fn layout(
        &mut self,
        tree: &mut Tree,
        renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        // Every rebuild uses this tree's invalidation cursor for the cache.
        {
            let state = tree.state.downcast_mut::<State>();
            self.cache = Some(state.own.clone());
            state.overlay_epoch = state.overlay_epoch.wrapping_add(1);
        }
        // A new layer's shape, for the next diff to compare with.
        if tree.state.downcast_ref::<State>().shape.is_none() {
            let shape = content_shape(&tree.children[0]);
            tree.state.downcast_mut::<State>().shape = Some(shape);
        }
        // A named backdrop is read as glass is: its source draws its content
        // in full from now on (see `Frosted`'s layout).
        if let Some(source) = self.backdrop_source()
            && !self.backdrop_filter_list().is_none()
        {
            source.mark_glass_source();
        }
        let owner = Rc::clone(&tree.state.downcast_ref::<State>().node);
        layer_context::with_reader_owner(owner, || {
            self.content
                .as_widget_mut()
                .layout(&mut tree.children[0], renderer, limits)
        })
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        // A layer reports itself, through `Operation::custom`: the walk of
        // the layer around takes it for a member and goes no further
        // (`crate::discovery`); any other operation traverses its content.
        let state = tree.state.downcast_ref::<State>();
        let node = Rc::clone(&state.node);
        if native_overlay::indexing() {
            discovery::announce(
                operation,
                layout.bounds(),
                discovery::Announcement::Layer(node),
            );
            return;
        }
        {
            let state = tree.state.downcast_mut::<State>();
            state.overlay_epoch = state.overlay_epoch.wrapping_add(1);
        }
        let state = tree.state.downcast_ref::<State>();
        // Where it shows now, for the walk of the layer around to select it
        // by: its picture as drawn now, when its transform stands still (a
        // moving one is sampled when drawn, not here).
        node.set_walked((!self.is_moving()).then(|| {
            self.picture(
                state,
                layout.bounds(),
                renderer.scale_factor(),
                (renderer.filter_quality(), renderer.read_quality()),
            )
        }));
        discovery::announce(
            operation,
            layout.bounds(),
            discovery::Announcement::Layer(node),
        );
        operation.traverse(&mut |operation| {
            self.content.as_widget_mut().operate(
                &mut tree.children[0],
                layout,
                renderer,
                operation,
            );
        });
    }

    #[allow(clippy::too_many_lines)] // one event, read top to bottom
    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        clipboard: &mut dyn Clipboard,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        let UpdateFrame {
            cursor,
            event: local_event,
            viewport: local_viewport,
            frame,
            claim,
            flat_claim,
        } = self.update_frame(
            tree.state.downcast_ref::<State>(),
            cursor,
            Some(event),
            bounds,
            *viewport,
            renderer,
        );
        let user_transform = self.flat_map(bounds, renderer.scale_factor());

        let redraw_now = match event {
            Event::Window(window::Event::RedrawRequested(now)) => Some(*now),
            _ => None,
        };

        let Tree {
            state, children, ..
        } = tree;
        let state = state.downcast_mut::<State>();
        let content_tree = &mut children[0];
        // Whether this frame records the layer's content.
        let mut records = false;

        // Preserve first-draw detection before installing this frame's picture.
        let undrawn = state.node.picture.get().is_none() && self.backdrop_source().is_some();

        if redraw_now.is_some() {
            // Rest is decided once per frame, here, so a second `draw` of the
            // same frame cannot flip the snap decision.
            // The first observed frame counts as rest: nothing has moved yet,
            // so it must not pay a supersample-in-motion record.
            let carried = state.node.lifecycle_state.carried.get();
            state.at_rest = !self.is_moving()
                && state
                    .last_transform
                    .is_none_or(|last| last == user_transform)
                && state.last_bounds.is_none_or(|last| last == bounds)
                && state.last_carried.is_none_or(|last| last == carried)
                && !state.node.lifecycle_state.carried_moving.get();
            state.last_carried = Some(carried);
            state.last_transform = Some(user_transform);
            state.last_bounds = Some(bounds);
            // Which part of the origin is the discrete one depends on where
            // the motion comes from. A widget animating its own transform has
            // the layout as its discrete part, so the anchor follows the
            // bounds every frame and a mid-animation reshuffle is still
            // snapped away — the case this tier was written for. A widget
            // standing still that is nonetheless being carried has the
            // opposite split: the anchor holds at its last resting position
            // and the travel since rides on top unrounded.
            if state.at_rest || self.is_moving() {
                state.snap_anchor = Some(bounds.position());
            }
            // Leaving live drawing: whatever the texture holds predates what
            // was drawn live, so the first moving frame must record afresh.
            // Tracked whatever the option says now: switching it off leaves
            // live drawing as well. Members and `preserve-3d` layers never
            // draw live in place — they go through `prepare`.
            // Carried by a moving ancestor, a layer is not at rest either.
            let live = !state.member.get()
                && !self.preserves()
                && state.at_rest
                && self.draws_live(bounds, renderer.scale_factor());
            if state.live.replace(live) && !live {
                self.own_cache().invalidate();
            }

            // The picture the scene draws this frame, and whether a layer
            // around must reach this one to record it.
            let picture = self.picture(
                state,
                bounds,
                renderer.scale_factor(),
                (renderer.filter_quality(), renderer.read_quality()),
            );
            state.node.set_own(self.own_cache());
            state.node.set_picture(Some(&picture), renderer.frame());
            // Laid out elsewhere than its members were joined for (moved by
            // its layout alone, its texture kept): they are joined again
            // this frame, as a fresh window joins them there, so the clips
            // their attachments hold follow it. The layers around
            // reach it to do so.
            if state
                .joined_for
                .get()
                .is_some_and(|joined| joined != bounds)
                && !state.node.members.borrow().is_empty()
            {
                state.node.set_pending(true);
                state.node.mark_pending();
            }
            // A snapshot read asks for its source's snapshot before the
            // frame's boundary, which then takes it for this frame.
            if redraw_now.is_some() {
                scene_node::demand_backdrop(&state.node, renderer, *viewport);
            }
            let geometry = (picture.geometry.physical, picture.geometry.texture_scale);
            // Stale by what the layer's strategy keeps: its texture, or its
            // display list.
            // (Tiles record under `recorded` too: see `prepare`.)
            let kept = match state.node.lifecycle_state.strategy.get() {
                scene_node::Strategy::Texture | scene_node::Strategy::Tiled => state.recorded.get(),
                scene_node::Strategy::Live => state.listed.get(),
            };
            // `settle`: drawn soft-edged as moving, the layer records
            // again at the first frame its content holds still, once.
            if let Some(unsettled) = state.unsettled.get() {
                let content = content_hash(state.shape, layout);
                if unsettled == content {
                    state.unsettled.set(None);
                    state.retried.set(Some(content));
                    self.own_cache().invalidate();
                } else {
                    state.unsettled.set(Some(content));
                }
            }
            let stale = self.own_cache().is_invalidated() || kept != Some(geometry);
            if stale && !picture.hidden && state.member.get() {
                state.node.mark_pending();
            }
            records = stale && !picture.hidden;
        }

        // New in the tree (never joined a layer around): the layer around
        // must reach its content to find it, this frame. (One that leaves
        // the tree tells it when its state drops.) Asked once: a layer the
        // reach does not find (culled where its parent's content is drawn)
        // waits for a change that could bring it in — a layout change, an
        // invalidation, a refresh — rather than asking every frame.
        if state.node.parent().is_none()
            && let Some(enclosing) = ancestors::enclosing_layer()
        {
            let at = Some(enclosing.id);
            if state.node.discovery_state.asked.replace(at) != at {
                enclosing.set_pending(true);
                enclosing.mark_pending();
                enclosing.changed();
            }
        }

        let mut local_messages = Vec::new();
        let mut local = Shell::new(&mut local_messages);

        let surface = state.node.surface_peek();
        let own = self.own_cache().clone();
        let outermost = ancestors::enclosing_layer().is_none();
        // How a region of a member reaches the layers further out: this
        // layer's node as last drawn (see `ancestors::with_layer`). Its
        // content's settling asks are this layer's to pass on.
        let ((child_caret, asks), child_feedback_asked) =
            with_feedback_ask_scope(outermost, || {
                settle::with_quads_snap(renderer.backend() == Backend::Wgpu, || {
                    settle::capture(|| {
                        ancestors::with_layer(&own, &surface, &state.node, || {
                            layer_context::with_update_shell(frame.clone(), &mut local, |local| {
                                self.content.as_widget_mut().update(
                                    content_tree,
                                    local_event.as_ref().unwrap_or(event),
                                    layout,
                                    cursor,
                                    renderer,
                                    clipboard,
                                    local,
                                    &local_viewport,
                                );
                            })
                        })
                    })
                })
            });

        if local.is_event_captured() {
            if let Some(claim) = claim {
                claim.accept();
            }
            if let Some(flat_claim) = flat_claim {
                state
                    .flat_captures
                    .borrow_mut()
                    .claim(flat_claim.contact, flat_claim.point);
            }
        }
        if local.is_event_captured()
            || local.is_layout_invalid()
            || !matches!(local.redraw_request(), window::RedrawRequest::Wait)
        {
            state.overlay_epoch = state.overlay_epoch.wrapping_add(1);
        }

        // What its content reports of how it draws (a walk, nothing drawn),
        // once a frame, after the content took its events: when that
        // changes — layout, structure, a scroll offset, a report's
        // generation — the members a culled pass found are found again.
        if redraw_now.is_some() && self.policy.culled_discovery && discovery::enabled() {
            let found = discovery::discover(renderer, bounds, |operation| {
                self.content
                    .as_widget_mut()
                    .operate(content_tree, layout, renderer, operation);
            });
            let node = &state.node;
            if node.discovery_state.discovery.borrow().as_deref() != Some(&found) {
                *node.discovery_state.discovery.borrow_mut() = Some(Rc::new(found));
                node.discovery_state.untrusted.set(false);
                // Found again whether the last pass was culled or full: a
                // change no older invalidation covers (members reordered
                // with nothing else changed) leaves a full one stale too.
                if node.discovery_state.joined.get() {
                    node.discovery_state.uncovered.set(true);
                    node.set_pending(true);
                    node.mark_pending();
                }
            }
        }

        if self.policy.auto_invalidate {
            // A cursor-driven appearance change the child applies silently on
            // `RedrawRequested` (a moving layer crossing the cursor over/off
            // an interactive child): `mouse_interaction` flips at the boundary.
            // The walk is skipped while the cursor is away and the previous
            // frame already showed no interaction: nothing can have changed.
            let worth_checking = redraw_now.is_some()
                && (cursor.is_over(bounds) || state.last_interaction != mouse::Interaction::None);
            let interaction_changed = worth_checking && {
                let interaction = layer_context::with_frame(frame, || {
                    self.content.as_widget().mouse_interaction(
                        content_tree,
                        layout,
                        cursor,
                        &local_viewport,
                        renderer,
                    )
                });
                let changed = state.last_interaction != interaction;
                state.last_interaction = interaction;
                changed
            };

            if observe(&local, redraw_now, interaction_changed, &mut state.activity) {
                self.own_cache().invalidate();
            }
        }

        // Invalidated by its own content's update (or the observation just
        // above), after the check before it: the layer around must still
        // reach this one this frame, or the frame shows what it held.
        if self.own_cache().is_invalidated()
            && state.member.get()
            && state
                .node
                .picture
                .get()
                .is_some_and(|picture| !picture.hidden)
        {
            state.node.mark_pending();
        }

        // Our texture is baked into every ancestor's: tell them once per
        // invalidation, not once per event while we are hidden. A region of
        // it changed: every ancestor learns where, carried by our map (as
        // last drawn) and then by each one's own.
        let _ = ancestors::propagate_from_layer(
            self.own_cache(),
            &mut state.propagated_generation,
            &ancestors::Source::of(&state.node),
        );

        // A composite change (a genie, a morph, a fade, a move, or animated
        // shadows/effects) changes our picture without invalidating our
        // texture: the ancestors must re-record whenever it differs from the
        // previous frame, including the frame it settles on.
        if redraw_now.is_some() {
            let composite = (
                user_transform,
                self.opacity.get(),
                self.warp_progress_value(),
                self.morph_progress_value(),
            );
            let effects_hash = {
                use std::hash::{Hash as _, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                let effects = self.visual_effects();
                scene_node::hash_effects(&effects, &mut hasher);
                scene_node::hash_corners(effects.corners, &mut hasher);
                effects.blend.hash(&mut hasher);
                match self.perspective_matrix(bounds) {
                    Some(matrix) => {
                        hasher.write_u8(1);
                        scene_node::hash_matrix3d(matrix, &mut hasher);
                    }
                    None => hasher.write_u8(0),
                }
                hasher.finish()
            };
            if state.last_composite.is_some_and(|last| last != composite)
                || state
                    .last_effects_hash
                    .is_some_and(|last| last != effects_hash)
            {
                ancestors::invalidate_from_layer(Some(&state.node));
            }
            state.last_composite = Some(composite);
            state.last_effects_hash = Some(effects_hash);
        }

        // A frame that draws some of the layer soft-edged as moving asks for
        // the one after, which draws it at rest: a layer inside that
        // asked for itself; the layer composited in motion (`at_rest`, its
        // origin unsnapped, its texture supersampled for motion), at rest
        // next frame; and, on wgpu, a record of content that a `Shape`
        // inside says it draws soft-edged as moved, or whose last pass drew
        // soft-edged quads (`soft`): it is recorded again once it holds
        // still (`settle`). New content asks for nothing: it is drawn as
        // drawn before (`first_draw`).
        if redraw_now.is_some() {
            let shown = state
                .node
                .picture
                .get()
                .is_some_and(|picture| !picture.hidden);
            let records = records || (self.own_cache().is_invalidated() && shown);
            if asks.layer
                || (!state.at_rest && shown)
                || (renderer.backend() == crate::Backend::Wgpu
                    && records
                    && ((asks.moved && state.first_drawn.get() == state.shape) || state.soft.get()))
            {
                settle::ask(shell, settle::Reason::Layer);
            }
        }

        // Judge feedback against the picture and child inputs this update
        // actually installed. An earlier check can mistake the old inputs
        // for a fixed point, then miss a pane change applied later here.
        // A source updated after its readers must also wake them for the
        // boundary that adopts this frame's completed content.
        if redraw_now.is_some()
            && (state.node.feedback_redraw(renderer.frame())
                || undrawn
                || scene_node::read_late_changed(&state.node, renderer))
        {
            // Bypass ancestors' content observation: requesting feedback
            // must not invalidate the source and prevent a fixed point.
            if ancestors::enclosing_layer().is_some() {
                FEEDBACK_ASK.with(|ask| ask.set(true));
            } else {
                shell.request_redraw();
            }
        }

        // A feedback read inside asked for the next frame: the outermost
        // layer asks the window, past every layer's observation.
        if outermost && child_feedback_asked {
            shell.request_redraw();
        }
        if local.input_method().is_enabled()
            && let Some(mut picture) = state.node.picture.get()
        {
            // A standalone live draw uses iced's unsnapped transform. Members
            // are still placed by their retained pictures. The holder
            // (a fixed-layout `Pager`) already translates pointer events and IME output
            // by its carried offset, so remove `carried` here so `ime::forward`
            // runs in the same uncarried space as `*viewport`.
            if state.live.get()
                && !picture.preserves
                && ancestors::enclosing_layer().is_none()
                && let Some(affine) = user_transform.to_affine()
                && let Some(live) = geom::expressible(affine, bounds, renderer.scale_factor())
            {
                picture.composite.transform = Affine::from(live).into();
                picture.geometry.content_bounds = bounds;
            } else {
                let carried = state.node.lifecycle_state.carried.get();
                if carried != Vector::ZERO {
                    let uncarry = Matrix3d::with_translation(-carried.x, -carried.y, 0.0);
                    picture.composite.transform =
                        Transform::from(uncarry * picture.composite.transform.to_matrix());
                }
            }
            ime::forward(
                &mut local,
                shell,
                child_caret,
                &picture,
                renderer.backend(),
                *viewport,
            );
        }
        shell.merge(local, |m| m);
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        let bounds = layout.bounds();
        let UpdateFrame {
            cursor,
            viewport: local_viewport,
            frame,
            ..
        } = self.update_frame(
            tree.state.downcast_ref::<State>(),
            cursor,
            None,
            bounds,
            *viewport,
            renderer,
        );

        layer_context::with_frame(frame, || {
            self.content.as_widget().mouse_interaction(
                &tree.children[0],
                layout,
                cursor,
                &local_viewport,
                renderer,
            )
        })
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        let state = tree.state.downcast_ref::<State>();
        let scale = renderer.scale_factor();
        let bounds = layout.bounds();
        let mut picture = self.picture(
            state,
            bounds,
            scale,
            (renderer.filter_quality(), renderer.read_quality()),
        );
        // The standalone live path draws directly through iced, without the
        // texture's snapping. Members still use their composite placements.
        if native_overlay::standalone()
            && !picture.preserves
            && state.at_rest
            && self.draws_live(bounds, scale)
            && let Some(live) = self
                .affine(bounds, scale)
                .and_then(|affine| geom::expressible(affine, bounds, scale))
        {
            let live = Affine::with_translation(state.node.lifecycle_state.carried.get())
                * Affine::from(live);
            picture.composite.transform = live.into();
            picture.children = live.into();
            picture.content = bounds;
            picture.geometry.content_bounds = bounds;
        }
        native_overlay::place(
            &picture,
            &Rc::clone(&state.node),
            *viewport,
            translation,
            scale,
            renderer.backend(),
            |projection, visible| {
                let key = OverlayCacheKey {
                    epoch: tree.state.downcast_ref::<State>().overlay_epoch,
                    backend: renderer.backend(),
                    bounds: [
                        bounds.x.to_bits(),
                        bounds.y.to_bits(),
                        bounds.width.to_bits(),
                        bounds.height.to_bits(),
                    ],
                    children: layout.children().len(),
                    projection: projection.cache_key(),
                };
                let cached =
                    tree.state.downcast_ref::<State>().overlay_cache.as_ref() == Some(&key);
                if !cached {
                    let projected = projection.layout(layout, |indices, operation| {
                        self.content.as_widget_mut().operate(
                            &mut tree.children[0],
                            indices,
                            renderer,
                            operation,
                        );
                    });
                    let state = tree.state.downcast_mut::<State>();
                    state.overlay_layout = projected;
                    state.overlay_cache = Some(key);
                }
                let state = tree.state.downcast_ref::<State>();
                self.content.as_widget_mut().overlay(
                    &mut tree.children[0],
                    Layout::new(&state.overlay_layout),
                    renderer,
                    visible,
                    Vector::ZERO,
                )
            },
        )
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let role = layer_context::role();
        if matches!(role, Role::Skip) {
            return;
        }
        let state = tree.state.downcast_ref::<State>();
        if !matches!(role, Role::Skip) {
            state
                .event_to_content
                .set(layer_context::event_to_content(renderer));
        }
        let node = Rc::clone(&state.node);
        // Drawn by a pass again: what it let go of while dropped is
        // recorded again before it is read.
        node.forget_evicted(renderer, true);
        node.set_own(self.own_cache());
        let theme_stamp = draw_theme_stamp(theme, style);
        if state
            .draw_theme
            .replace(Some(theme_stamp))
            .is_some_and(|previous| previous != theme_stamp)
        {
            self.own_cache().invalidate_layer_recording();
            node.damage_state
                .untold
                .set(node.damage_state.untold.get().wrapping_add(1));
        }
        state.member.set(matches!(role, Role::Member(_)));
        self.set_inherited_perspective(match &role {
            Role::Member(parent) => parent.perspective,
            Role::Own | Role::Skip => None,
        });
        let (bounds, scale) = (layout.bounds(), renderer.scale_factor());
        let tiers = (renderer.filter_quality(), renderer.read_quality());
        let picture = self.picture(state, bounds, scale, tiers);
        node.set_picture(Some(&picture), renderer.frame());
        node.set_walked(None);

        settle::with_quads_snap(renderer.backend() == Backend::Wgpu, || match role {
            Role::Skip => {}
            // A member of the layer drawing its own content: it joins it,
            // and records its own texture if that is stale. The scene draws
            // it.
            Role::Member(parent) => {
                parent.join(&node, renderer);
                // What of it is in view, from what of the parent is.
                let frame = renderer.frame();
                if let Some((at, around)) = parent.node.discovery_state.visible.get()
                    && at == frame
                {
                    let shown = discovery::member_visible(around, parent.perspective, &node)
                        .unwrap_or(Rectangle::INFINITE);
                    scene_node::note_visible(&node, frame, shown, false);
                }
                // The parent's warm-up (`Layer::first_draw`) only makes up
                // the history of its own plane's widgets: this layer's own
                // passes make up theirs, in the parent's pass that follows. Joined, so the warm-up keeps it as a member.
                if !picture.hidden && !warming(&parent.node) {
                    self.leave_live(state);
                    // Its own drawing is no part of the parent's pass, nor
                    // are its soft-edged quads: they are in its own texture
                    // or list, which settles itself (`Layer::settle`).
                    with_preserved_unsnapped(|| {
                        let _ = discovery::outside(|| {
                            self.prepare(tree, renderer, theme, style, layout, cursor)
                        });
                    });
                }
            }
            Role::Own => {
                node.glass_state
                    .root_to_window
                    .set(scene_node::to_window(renderer, Homography::IDENTITY));
                // Before anything of the frame is drawn, feedback reads
                // publish the frame before.
                scene_node::publish_feedback(renderer);
                let shown = scene_node::visible_part(&picture, &picture.composite, *viewport);
                scene_node::note_visible(&node, renderer.frame(), shown, true);
                if state.at_rest && self.draws_live(bounds, scale) && !picture.preserves {
                    state.live.set(true);
                    self.draw_live(tree, renderer, theme, style, layout, cursor, viewport);
                    return;
                }
                self.leave_live(state);
                if picture.hidden {
                    return;
                }
                // Its records' soft-edged quads are in its own textures,
                // which settle themselves, not in whatever this frame draws
                // into; what `render` draws of it is counted there.
                with_preserved_unsnapped(|| {
                    self.plan_and_prepare(
                        &node, &picture, tree, renderer, theme, style, layout, cursor, *viewport,
                    );
                });
                scene_node::render(&node, renderer, None, None, None, *viewport);
            }
        });
    }
}

impl<'a, Message, Theme, Renderer> From<Layer<'a, Message, Theme, Renderer>>
    for Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: iced_core::theme::Base + 'a,
    Renderer: renderer::Renderer + SnapshotRenderer + 'a,
{
    fn from(cached: Layer<'a, Message, Theme, Renderer>) -> Self {
        Element::new(cached)
    }
}

/// A layer's members as they were before a pass that finds them anew:
/// given back to the node if the pass unwinds, handed out by
/// [`finish`](Self::finish) once it completes.
struct MembersBefore<'a> {
    node: &'a Rc<Node>,
    members: Option<Vec<Rc<Node>>>,
}

impl MembersBefore<'_> {
    fn finish(mut self) -> Vec<Rc<Node>> {
        self.members.take().unwrap_or_default()
    }
}

impl Drop for MembersBefore<'_> {
    fn drop(&mut self) {
        if let Some(members) = self.members.take() {
            *self.node.members.borrow_mut() = members;
        }
    }
}

// The harness is software-only (see `test_support`).
#[cfg(all(test, feature = "tiny-skia"))]
mod tests;
