//! [`Layer`] (also [`Cached`]): rasterize a subtree's own plane once,
//! composite it every frame, with the layers inside it composited
//! separately.

pub(crate) mod ime;
mod native_overlay;

use std::rc::Rc;

use std::cell::Cell;

use iced_animate::filter::FilterList;

use crate::effect::Backdrop;
use iced_animate::transform::scene::{BackfaceVisibility, TransformStyle};
use iced_animate::transform::{
    Affine, Homography, Matrix3d, Transform, TransformList, TransformOrigin, TransformPose,
};
use iced_animate::{Anim, Tier, settle};
use iced_core::layout::{self, Layout};
use iced_core::widget::{Operation, Tree, Widget, tree};
use iced_core::{
    Clipboard, Element, Event, Length, Point, Rectangle, Shell, Size, Vector, border, mouse,
    overlay, renderer, window,
};

use crate::ancestors;
use crate::discovery;
use crate::filter::FilterQuality;
use crate::geometry;
use crate::layer_context::{self, CaptureRequest, Frame, Hit, PointerHits, Role};
#[cfg(doc)]
use crate::morph::Morph;
use crate::morph::{MorphFrame, MorphPath};
use crate::node::{self as scene_node, Node, Picture};
use crate::pointer::Pointer;
use crate::reaction::{Activity, observe};
use crate::record::{Composite, Record, SnapshotRenderer};
use crate::renderer::Backend;
use crate::report;
use crate::texture_cache::{TextureCache, TextureCacheId};
use crate::warp::{Genie, GenieShape, Warp};

struct UpdateFrame {
    cursor: mouse::Cursor,
    event: Option<Event>,
    frame: Frame,
    claim: Option<CaptureRequest>,
}

/// Logical pixels of content padding recorded around the layout bounds, so
/// bilinear filtering at the texture's edge does not clip anti-aliasing.
const BLEED: u32 = 2;

/// The corners a morph composites with under `transform`, on a renderer at
/// `scale`.
///
/// The frame crops the content, and an axis-aligned crop is the clip
/// rectangle. Under a rotation or a skew the clip can only be the frame's
/// bounding rectangle, so the crop is left to the mask, which cuts the
/// shape — straight edges included — whenever any corner is round: a radius
/// far below a device pixel makes it cut a square frame exactly. A skew too
/// slight to show across the frame leaves the clip exact enough.
fn morph_corners(morph: MorphFrame, transform: Affine, scale: f32) -> border::Radius {
    const SQUARE: f32 = 1e-3;
    let corners = morph.corners();
    if geometry::nearly_axis_aligned(transform, morph.frame, scale) || has_corners(corners) {
        corners
    } else {
        border::Radius::from(SQUARE)
    }
}

/// Whether `corners` round anything at all.
pub(crate) fn has_corners(corners: border::Radius) -> bool {
    <[f32; 4]>::from(corners).iter().any(|radius| *radius > 0.0)
}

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
/// use iced_texture_cache::{PixelSnap, TextureCache, cached};
///
/// let cache = TextureCache::new();
/// let _: iced_texture_cache::Element<'_, ()> =
///     cached(cache, text("crisp when still")).pixel_snap(PixelSnap::Auto).into();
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
    /// Never snap; rely on [`Cached::supersample`] or accept the softness of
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
    /// * With a running [`translate`](Cached::translate) or
    ///   [`scale`](Cached::scale), the layout box is the discrete part: it is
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

/// A compositing layer: caches the rasterization of `content` in a
/// [`TextureCache`] and composites that texture, optionally transformed, on
/// every frame.
///
/// A layer has no size of its own: it reports and lays out exactly as its
/// content does. Build one with [`layer`], which keeps its texture in the
/// widget tree, or [`cached`], which records under a [`TextureCache`] you
/// hold (to invalidate it, or read it through [`Frosted`](crate::Frosted)).
/// `Cached` is the same type under its older name.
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
/// A [`Pager`](crate::Pager)'s and a [`ContentStack`](crate::ContentStack)'s
/// pages are layers too, so a layer inside a page is a member of it.
///
/// A member drawn live ([`live_at_rest`](Self::live_at_rest)) keeps its
/// content as a [`DisplayList`](crate::DisplayList) and draws it at its
/// place; content too large for one texture keeps one too, and records only
/// the tiles of it that are visible.
///
/// # When the texture is recorded
///
/// * the cache is new or was [`invalidated`](TextureCache::invalidate);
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
/// saved pointer position, control their own placement. A map that
/// collapses the content (a scale within `1e-4` of zero, a skew of 90°)
/// draws nothing and disables hit-testing (the cursor becomes
/// `Unavailable`).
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
/// use iced_texture_cache::{TextureCache, cached};
///
/// let cache = TextureCache::new();
/// let _: iced_texture_cache::Element<'_, ()> = cached(cache, text("expensive")).into();
/// ```
pub struct Layer<'a, Message, Theme = iced_core::Theme, Renderer = crate::Renderer> {
    content: Element<'a, Message, Theme, Renderer>,
    /// The texture of the layer's own plane: the one given to
    /// [`cache`](Self::cache), or until layout adopts it, a placeholder for
    /// the one the layer keeps in its tree state.
    cache: TextureCache,
    /// Whether `cache` was given; see [`Layer::cache`].
    explicit: bool,
    /// Refresh a private page texture when its view rebuilds during a slide.
    refresh_on_diff: bool,
    supersample: f32,
    /// A factor on the recording resolution, below one too: tests only, see
    /// [`Layer::test_resolution`].
    test_resolution: f32,
    translate: Anim<Vector>,
    scale: Anim<f32>,
    /// See [`Cached::transform`].
    transform: Anim<TransformPose>,
    /// See [`Cached::transform_origin`].
    origin: Anim<TransformOrigin>,
    opacity: Anim<f32>,
    auto_invalidate: bool,
    /// See [`Cached::live_at_rest`].
    live_at_rest: bool,
    /// Whether its content may be drawn culled: see [`Layer::culled_discovery`].
    culled_discovery: bool,
    pixel_snap: PixelSnap,
    supersample_in_motion: bool,
    /// `None` inherits the renderer's tier; see [`Cached::filter_quality`].
    quality: Option<FilterQuality>,
    /// See [`Layer::filter`].
    filter: Anim<FilterList>,
    /// See [`Layer::backdrop_filter`].
    backdrop_filter: Anim<FilterList>,
    /// See [`Layer::backdrop`].
    backdrop: Backdrop,
    /// The shape a genie collapses with, or `None` for no warp at all.
    warp_shape: Option<GenieShape>,
    /// Genie progress. Meaningless without an anchor.
    warp_progress: Anim<f32>,
    /// Where a morph takes the content, or `None` for no morph at all.
    morph: Option<Rc<dyn MorphPath>>,
    /// Morph progress. Meaningless without a target.
    morph_progress: Anim<f32>,
    /// See [`Cached::border_radius`].
    corners: border::Radius,
    /// See [`Layer::perspective`]: the distance, `∞` for none.
    perspective: Anim<f32>,
    /// See [`Layer::perspective_origin`].
    perspective_origin: Anim<TransformOrigin>,
    /// See [`Layer::transform_style`].
    transform_style: TransformStyle,
    /// See [`Layer::backface_visibility`].
    backface: BackfaceVisibility,
    /// The perspective of the layer this one is a flat member of, which its
    /// placement is seen through: set at each traversal from the frame it
    /// is reached in.
    inherited: Cell<Option<Matrix3d>>,
}

impl<Message, Theme, Renderer> std::fmt::Debug for Layer<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Layer")
            .field("cache", &self.cache)
            .field("supersample", &self.supersample)
            .field("translate", &self.translate)
            .field("scale", &self.scale)
            .field("transform", &self.transform)
            .field("origin", &self.origin)
            .field("opacity", &self.opacity)
            .field("auto_invalidate", &self.auto_invalidate)
            .field("live_at_rest", &self.live_at_rest)
            .field("pixel_snap", &self.pixel_snap)
            .field("supersample_in_motion", &self.supersample_in_motion)
            .field("quality", &self.quality)
            .field("filter", &self.filter)
            .field("backdrop_filter", &self.backdrop_filter)
            .field("backdrop", &self.backdrop)
            .field("warp_shape", &self.warp_shape)
            .field("warp_progress", &self.warp_progress)
            .field("morph", &self.morph.is_some())
            .field("morph_progress", &self.morph_progress)
            .field("corners", &self.corners)
            .finish_non_exhaustive()
    }
}

/// The name [`Layer`] had before it composited the layers inside it
/// separately; every `Cached` is a `Layer`.
pub type Cached<'a, Message, Theme = iced_core::Theme, Renderer = crate::Renderer> =
    Layer<'a, Message, Theme, Renderer>;

/// A [`Layer`] of `content`, which keeps its texture in its own tree state.
/// See [`Layer`].
#[must_use]
pub fn layer<'a, Message, Theme, Renderer>(
    content: impl Into<Element<'a, Message, Theme, Renderer>>,
) -> Layer<'a, Message, Theme, Renderer> {
    let mut layer = Layer::new(TextureCache::new(), content);
    layer.explicit = false;
    layer
}

/// A page drawn live at rest and recorded for a slide. Its caller has no
/// cache handle with which to signal a change to the page's own pixels.
pub(crate) fn page_layer<Message, Theme, Renderer>(
    content: Element<'_, Message, Theme, Renderer>,
    quality: Option<FilterQuality>,
    pixel_snap: PixelSnap,
) -> Layer<'_, Message, Theme, Renderer> {
    Layer {
        refresh_on_diff: true,
        live_at_rest: true,
        quality,
        pixel_snap,
        ..layer(content)
    }
}

/// A [`Layer`] of `content` recorded under `cache`: `layer(content)
/// .cache(cache)`. See [`Layer`].
#[must_use]
pub fn cached<'a, Message, Theme, Renderer>(
    cache: TextureCache,
    content: impl Into<Element<'a, Message, Theme, Renderer>>,
) -> Layer<'a, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    Layer::new(cache, content)
}

impl<'a, Message, Theme, Renderer> Layer<'a, Message, Theme, Renderer> {
    /// Caches the rasterization of `content` under `cache`.
    #[must_use]
    pub fn new(
        cache: TextureCache,
        content: impl Into<Element<'a, Message, Theme, Renderer>>,
    ) -> Self {
        Self {
            content: content.into(),
            cache,
            explicit: true,
            refresh_on_diff: false,
            supersample: 1.0,
            test_resolution: 1.0,
            translate: Anim::constant(Vector::ZERO),
            scale: Anim::constant(1.0),
            transform: Anim::constant(TransformList::new().into()),
            origin: Anim::constant(TransformOrigin::CENTRE),
            opacity: Anim::constant(1.0),
            auto_invalidate: true,
            live_at_rest: false,
            culled_discovery: false,
            pixel_snap: PixelSnap::LayoutOnly,
            supersample_in_motion: false,
            quality: None,
            filter: Anim::constant(FilterList::none()),
            backdrop_filter: Anim::constant(FilterList::none()),
            backdrop: Backdrop::root(),
            warp_shape: None,
            warp_progress: Anim::constant(1.0),
            morph: None,
            morph_progress: Anim::constant(1.0),
            corners: border::Radius::default(),
            perspective: Anim::constant(f32::INFINITY),
            perspective_origin: Anim::constant(TransformOrigin::CENTRE),
            transform_style: TransformStyle::Flat,
            backface: BackfaceVisibility::Visible,
            inherited: Cell::new(None),
        }
    }

    pub(crate) fn configure_page(&mut self, quality: Option<FilterQuality>, snap: PixelSnap) {
        self.quality = quality;
        self.pixel_snap = snap;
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
        self.perspective = distance.into();
        self
    }

    /// CSS `perspective-origin`: where in this layer's box the eye of
    /// [`perspective`](Self::perspective) looks from. The centre by default;
    /// the origin's depth is ignored.
    #[must_use]
    pub fn perspective_origin(mut self, origin: impl Into<Anim<TransformOrigin>>) -> Self {
        self.perspective_origin = origin.into();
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
        self.transform_style = style;
        self
    }

    /// CSS `backface-visibility`: whether this layer's plane is drawn, and
    /// hit, while its back faces the viewer inside a 3D rendering context.
    #[must_use]
    pub fn backface_visibility(mut self, visibility: BackfaceVisibility) -> Self {
        self.backface = visibility;
        self
    }

    /// Records the layer's own plane under `cache`: to invalidate it from
    /// outside, or to read it as a [`Frosted`](crate::Frosted) source.
    /// Without one the layer keeps a texture in its tree state.
    #[must_use]
    pub fn cache(mut self, cache: TextureCache) -> Self {
        self.cache = cache;
        self.explicit = true;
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
    /// # Examples
    ///
    /// ```no_run
    /// use iced::widget::text;
    /// use iced_texture_cache::{TextureCache, cached};
    ///
    /// let cache = TextureCache::new();
    /// let _: iced_texture_cache::Element<'_, ()> =
    ///     cached(cache, text("rounded")).border_radius(12.0).into();
    /// ```
    #[must_use]
    pub fn border_radius(mut self, radius: impl Into<border::Radius>) -> Self {
        self.corners = radius.into();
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
    /// use iced_texture_cache::{FilterQuality, TextureCache, cached};
    ///
    /// let cache = TextureCache::new();
    /// let _: iced_texture_cache::Element<'_, ()> = cached(cache, text("sharp"))
    ///     .filter_quality(FilterQuality::CatmullRom)
    ///     .into();
    /// ```
    #[must_use]
    pub fn filter_quality(mut self, quality: FilterQuality) -> Self {
        self.quality = Some(quality);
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
        self.filter = filter.into();
        self.filter.mark_tier(Tier::Composite);
        self
    }

    /// CSS `backdrop-filter`: what lies behind the layer — everything
    /// painted, in paint order, from its nearest backdrop root up to it
    /// (Filter Effects 2 §2.1, §3) — filtered, cut to its border box with
    /// its corners, and drawn under its own content; its opacity applies to
    /// both. A backdrop root is a layer with an opacity below one, a filter
    /// or backdrop filter other than `none` (including an identity such
    /// as `blur(0)`), a warp or a morph (corners are not one, as in
    /// CSS), or else the outermost layer: content outside every layer is
    /// not part of any backdrop.
    ///
    /// The backdrop is filtered in the layer's own grid — lengths are its
    /// local pixels — with mirrored edges by default ([`Backdrop`]).
    ///
    /// Any list but `none`, identities included, gives a
    /// [`preserve-3d`](Self::transform_style) layer a used style of flat:
    /// its members are drawn into its plane, as Chromium draws them.
    #[must_use]
    pub fn backdrop_filter(mut self, filter: impl Into<Anim<FilterList>>) -> Self {
        self.backdrop_filter = filter.into();
        self.backdrop_filter.mark_tier(Tier::Composite);
        self
    }

    /// Where a [`backdrop_filter`](Self::backdrop_filter) reads its
    /// backdrop and how it treats its edges (default [`Backdrop::root`]).
    #[must_use]
    pub fn backdrop(mut self, backdrop: Backdrop) -> Self {
        self.backdrop = backdrop;
        self
    }

    /// Sets the [`PixelSnap`] policy (default [`PixelSnap::LayoutOnly`]).
    ///
    /// [`FilterQuality::Snap`] overrides this: see
    /// [`filter_quality`](Self::filter_quality).
    #[must_use]
    pub fn pixel_snap(mut self, mode: PixelSnap) -> Self {
        self.pixel_snap = mode;
        self
    }

    /// Records the texture at `factor` times the device scale. `NaN` or
    /// values below 1 are treated as 1. Costs `factor²` memory; changing it
    /// re-records.
    #[must_use]
    pub fn supersample(mut self, factor: f32) -> Self {
        self.supersample = factor.max(1.0);
        self
    }

    /// Records this layer at `factor` times its resolution — for a power of
    /// two below one, the content at full resolution halved that many times
    /// by area averages, as a tiled layer's coarser levels are (or, where
    /// the content at full resolution is too large for one texture, drawn at
    /// that resolution directly): a reference for what a tiled layer shows at
    /// a coarser level of detail. For tests; not part of the API.
    #[doc(hidden)]
    #[must_use]
    pub fn test_resolution(mut self, factor: f32) -> Self {
        self.test_resolution = factor;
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
        self.supersample_in_motion = on;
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
        self.auto_invalidate = enabled;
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
        self.live_at_rest = enabled;
        self
    }

    /// Lets this layer find its members by drawing its content only for
    /// what is in view and the way to each member in view (a *culled*
    /// pass), where its content reports how it draws; see
    /// [`report`](crate::report). Off by default: the layer then draws all
    /// of its content whenever it finds its members, which is always sound.
    ///
    /// Turning it on is a promise about the content, which the layer cannot
    /// check: a widget can hand its tree tag, state, children, layout,
    /// `operate` and drawing to its content and stay invisible to every walk
    /// and every observation, while drawing differently under the viewport
    /// of a full traversal. With `true`, the application states that its
    /// content
    /// - holds no such hidden widget whose drawing depends on the viewport
    ///   beyond skipping what lies outside it (clipping, translating,
    ///   narrowing the viewport or drawing differently by it); widgets that
    ///   report how they draw (luminate's containers, [`report::Reported`],
    ///   any [`report::DrawReporting`] widget) and widgets that report
    ///   themselves as unknown (every stock iced container: the layer then
    ///   traverses in full) are fine;
    /// - paints every widget within its layout box, so that a widget
    ///   skipped because its box lies outside the culled viewport paints
    ///   nothing in view (a drop shadow past the box breaks this).
    ///
    /// Where the promise holds, the culled pass draws what a full traversal
    /// draws in view; where it does not, it may not. What the layer can
    /// check it still checks as it draws, and redraws in full when it finds
    /// something unexpected (`report`'s safety net).
    ///
    /// [`report::Reported`]: crate::report::Reported
    /// [`report::DrawReporting`]: crate::report::DrawReporting
    #[must_use]
    pub fn culled_discovery(mut self, trusted: bool) -> Self {
        self.culled_discovery = trusted;
        self
    }

    /// Offsets the cached texture when compositing, without moving its
    /// layout box. Resolved every frame inside the widget, so an animated
    /// value keeps moving between view rebuilds. Costs neither a relayout
    /// nor a re-record ([`Tier::Composite`]); pointer input follows the
    /// moved image (see "Hit-testing and overlays" on [`Cached`]).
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
    /// Animate it with [`Motion::transform`](iced_animate::Motion::transform),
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
    /// use iced_texture_cache::transform::TransformList;
    /// use iced_texture_cache::{TextureCache, cached};
    ///
    /// let cache = TextureCache::new();
    /// let _: iced_texture_cache::Element<'_, ()> = cached(cache, text("tilted"))
    ///     .transform(TransformList::new().rotate(Degrees(-8.0)).skew_x(Degrees(4.0)))
    ///     .into();
    /// ```
    #[must_use]
    pub fn transform(mut self, transform: impl Into<Anim<TransformPose>>) -> Self {
        self.transform = transform.into();
        self.transform.mark_tier(Tier::Composite);
        self
    }

    /// The point [`transform`](Self::transform) and [`scale`](Self::scale)
    /// act about, in the layout box: CSS `transform-origin`, the centre by
    /// default. Composite-tier like the transform itself.
    #[must_use]
    pub fn transform_origin(mut self, origin: impl Into<Anim<TransformOrigin>>) -> Self {
        self.origin = origin.into();
        self.origin.mark_tier(Tier::Composite);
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
    /// use iced_texture_cache::{GenieShape, TextureCache, cached};
    ///
    /// let cache = TextureCache::new();
    /// let _: iced_texture_cache::Element<'_, ()> = cached(cache, text("collapsing"))
    ///     .genie(0.5, GenieShape::default())
    ///     .into();
    /// ```
    #[must_use]
    pub fn genie(mut self, progress: impl Into<Anim<f32>>, shape: GenieShape) -> Self {
        self.warp_shape = Some(shape);
        self.warp_progress = progress.into();
        self.warp_progress.mark_tier(Tier::Composite);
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
    /// ([`MorphFrame::cover`]). Resolved every frame inside the widget, like
    /// [`genie`](Self::genie): no relayout, no re-record
    /// ([`Tier::Composite`]). The same path and [`MorphFrame::cover`] give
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
    /// use iced_texture_cache::{Morph, TextureCache, cached};
    ///
    /// let icon = Morph {
    ///     target: Rectangle::new([900.0, 10.0].into(), [32.0, 32.0].into()),
    ///     radius: 16.0,
    ///     target_radius: 8.0,
    /// };
    /// let _: iced_texture_cache::Element<'_, ()> = cached(TextureCache::new(), text("closing"))
    ///     .morph(0.5, icon)
    ///     .into();
    /// ```
    #[must_use]
    pub fn morph(mut self, progress: impl Into<Anim<f32>>, path: impl MorphPath) -> Self {
        self.morph = Some(Rc::new(path));
        self.morph_progress = progress.into();
        self.morph_progress.mark_tier(Tier::Composite);
        self
    }

    /// The morph composited this frame for content at `bounds`, or `None`
    /// at rest.
    fn morph_frame(&self, bounds: Rectangle) -> Option<MorphFrame> {
        let (frame, radius) = self
            .morph
            .as_ref()?
            .shape(bounds, self.morph_progress.get())?;
        MorphFrame::cover(bounds, frame, radius)
    }

    /// Whether a morph is anywhere but at rest. The same test as
    /// [`Morph::at`]'s, without needing the bounds.
    fn is_morphing(&self) -> bool {
        self.morph
            .as_ref()
            .is_some_and(|path| !path.at_rest(self.morph_progress.get()))
    }

    /// The warp composited this frame, built from the anchor and whatever
    /// progress has reached.
    fn warp(&self) -> Warp {
        match self.warp_shape {
            None => Warp::None,
            Some(shape) => Warp::Genie(Genie::new(self.warp_progress.get(), shape)),
        }
    }

    /// Whether the transform is still moving. Opacity is deliberately not
    /// part of it: a fade changes no texel phase.
    fn is_moving(&self) -> bool {
        self.translate.is_animating()
            || self.scale.is_animating()
            || self.transform.is_animating()
            || self.origin.is_animating()
            || self.warp_progress.is_animating()
            || self.morph_progress.is_animating()
    }

    /// Whether this frame is drawn live rather than composited from a
    /// texture; see [`Cached::live_at_rest`].
    fn draws_live(&self, bounds: Rectangle, scale: f32) -> bool {
        self.live_at_rest
            && !self.is_moving()
            && !self.opacity.is_animating()
            && self.opacity.get() >= 1.0
            // A filter needs the picture's pixels.
            && !self.filter.is_animating()
            && !self.is_filtered()
            && self.backdrop_filter.get().is_none()
            && !self.warp().is_live()
            && !self.is_morphing()
            // Drawn live there is no texture to cut, and a rounded layer
            // would show square corners at rest and round ones in motion.
            && !has_corners(self.corners)
            // Live drawing goes through iced's own transformations, which
            // only translate and scale uniformly: the map must be one of
            // those to within a negligible fraction of a device pixel
            // anywhere over the content, or live and composited frames
            // would differ.
            && self
                .affine(bounds, scale)
                .is_some_and(|affine| geometry::expressible(affine, bounds, scale).is_some())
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
        let Some(transform) = geometry::expressible(affine, bounds, renderer.scale_factor()) else {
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
        let carried = tree.state.downcast_ref::<State>().node.carried.get();
        let transform = iced_core::Transformation::translate(carried.x, carried.y) * transform;
        let placed = Affine::with_translation(carried) * affine;
        // Its own plane is cut to its box, as its texture would be; its
        // members are not (overflow is visible), only by the viewport.
        let inset = geometry::bleed_inset(BLEED, renderer.scale_factor());
        let own_clip = geometry::composite_clip(bounds.expand(inset), placed, viewport);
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
    /// the composite reads with (D54, D55.1). An explicit `Snap` (the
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
        let filter = self.quality.unwrap_or(tier);
        let reads = self.quality.unwrap_or(read);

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
    fn picture(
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
        let carried = state.node.carried.get();
        let carry = |matrix: Matrix3d| {
            if carried == Vector::ZERO {
                matrix
            } else {
                Matrix3d::with_translation(carried.x, carried.y, 0.0) * matrix
            }
        };
        let picture = |geometry, content, mut composite: Composite, children, hidden, crop| {
            // The authored frame precedes all later overflow/filter storage
            // growth and is also the frame used by the pointer inverse.
            composite.warp_frame = Some(content);
            Picture {
                layout_origin: bounds.position(),
                geometry,
                content,
                crop,
                composite: composite
                    .clone()
                    .transform(Transform::from(carry(composite.transform.to_matrix()))),
                // A flat layer's members are flattened into its plane (D29); a
                // 3D context keeps their depth.
                children: carry(if self.preserves() {
                    children
                } else {
                    scene_node::flattening(children)
                }),
                perspective: self.perspective_matrix(bounds),
                preserves: self.preserves(),
                grouped: self.grouped(),
                backface: self.backface,
                hidden,
                grown_from: None,
                filter: self.filter.get(),
                backdrop: {
                    let list = self.backdrop_filter.get();
                    (!list.is_none()).then_some((list, self.backdrop.clone()))
                },
            }
        };

        let Some(user_transform) = flat.to_affine() else {
            // Under perspective nothing snaps; an explicit `Snap` still
            // reads the nearest texel (D45), the automatic one bilinearly.
            let filter = {
                let filter = self.quality.unwrap_or(tiers.0);
                let minifies = (warp.is_live() || self.is_morphing()) && !filter.snaps();
                if minifies {
                    FilterQuality::Bilinear
                } else {
                    self.quality.unwrap_or(tiers.1)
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
                        border::Radius::from(1e-3)
                    };
                    (
                        morph.crop,
                        Composite::new(filter)
                            .transform(placement * Matrix3d::from(Affine::from(morph.transform())))
                            .opacity(opacity)
                            .corners(corners),
                    )
                }
                None => (
                    composite.content_bounds,
                    Composite::new(filter)
                        .transform(placement)
                        .opacity(opacity)
                        .corners(self.corners)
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
            self.supersample * self.test_resolution,
            self.supersample_in_motion,
            state.at_rest,
        );
        // A widget that has never been through a redraw has no anchor yet;
        // where it is now is the best available answer, and it is a resting
        // position by definition.
        let layout_anchor = (self.pixel_snap == PixelSnap::LayoutOnly)
            .then(|| state.snap_anchor.unwrap_or_else(|| bounds.position()));
        let composite =
            geometry::composite_geometry(BLEED, bounds, scale, supersample, layout_anchor);
        let snap = geometry::snap_decision(
            snaps_by,
            self.pixel_snap,
            self.scale.is_live()
                || self.transform.is_live()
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
                    .corners(morph_corners(morph, transform, scale)),
            ),
            None => (
                composite.content_bounds,
                Composite::new(filter)
                    .transform(Transform::from(carried))
                    .opacity(opacity)
                    .corners(self.corners)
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
        let previous = node.strategy.get();
        let entering = |strategy: scene_node::Strategy| {
            if previous != strategy {
                self.cache.invalidate();
            }
        };
        if state.member.get()
            && state.at_rest
            && renderer.fits(geometry.physical)
            && self.draws_live(bounds, renderer.scale_factor())
            && {
                entering(scene_node::Strategy::Live);
                self.keep_content(tree, renderer, theme, style, layout, cursor, key)
            }
        {
            node.strategy.set(scene_node::Strategy::Live);
            return Record::Reused;
        }
        // Too large for one texture: recorded in tiles of what is visible,
        // through the content's own drawing, one logical layer still. So is
        // a layer the plan draws minified past `EXACT_LEVELS` anywhere: its
        // tiles' coarse levels and one texture's would show it a few levels
        // apart (`node::minified_past_exact`).
        if !renderer.fits(geometry.physical) || scene_node::tiled_past_exact(node) {
            node.covered.set(None);
            let was_tiled =
                node.strategy.replace(scene_node::Strategy::Tiled) == scene_node::Strategy::Tiled;
            self.record_tiles(tree, renderer, theme, style, layout, cursor, !was_tiled);
            state.recorded.set(Some(key));
            if node.pending.get() {
                node.pending.set(false);
                self.reach(tree, renderer, theme, style, layout, cursor);
            }
            return Record::Reused;
        }
        entering(scene_node::Strategy::Texture);
        node.covered.set(None);
        let told = self.cache.generation() == state.propagated_generation;
        let record = self.record(tree, renderer, theme, style, layout, cursor, &geometry);
        state.recorded.set(Some(key));
        node.strategy.set(scene_node::Strategy::Texture);
        match record {
            Record::Fresh => {
                // A record of a change no ancestor was told of yet: the group
                // around accounts for this layer's whole footprint.
                if !told {
                    node.untold.set(node.untold.get().wrapping_add(1));
                }
                node.changed();
                node.pending.set(false);
            }
            Record::Reused if node.pending.get() => {
                node.pending.set(false);
                self.reach(tree, renderer, theme, style, layout, cursor);
            }
            _ => {}
        }
        record
    }

    /// Records the tiles of this layer's content that the scene's plan
    /// wants and that are missing or stale, through the content's own
    /// drawing — each tile under its own translation and viewport — and
    /// drops the tiles it no longer wants. When the content changed, every
    /// tile goes stale, and the content is drawn once more, primitives
    /// dropped, so that the layers inside join it as members.
    #[allow(clippy::too_many_arguments)]
    fn record_tiles(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        fresh: bool,
    ) {
        // Its tiles' content draws, made up for and settled as a pass's are
        // (D30): the tiles draw alike.
        self.first_draw(tree, renderer, theme, style, layout, cursor, None);
        let counts = pass_counts();
        self.record_tiles_counted(tree, renderer, theme, style, layout, cursor, fresh);
        Self::settle(tree, renderer, layout, counts);
    }

    /// [`record_tiles`](Self::record_tiles), its content draws not yet
    /// counted for [`settle`](Self::settle).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn record_tiles_counted(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        fresh: bool,
    ) {
        use scene_node::{Area, AreaKey, TILE_TEXELS, TileEntry};
        let state = tree.state.downcast_ref::<State>();
        let node = &state.node;
        let Some(picture) = node.picture.get() else {
            return;
        };
        // The grid its tiles are addressed on: past one grid, the window of
        // the layer's around what is in view (`node::addressed`). A new
        // window starts over (`tiles_released`), as a new size or scale
        // does.
        let plane_origin = picture.geometry.cache_bounds.position();
        let picture = scene_node::addressed(node, &picture);
        let key = (picture.geometry.physical, picture.geometry.texture_scale);
        let content = picture.geometry.cache_bounds;
        // Where the content's layout origin lies in the picture's frame: one
        // texture records it `inset` (`BLEED` in whole texels) into the
        // texture (`record`), at
        // the composited origin, so a snapped origin (`PixelSnap::
        // LayoutOnly`) displaces the image by the snap delta rather than
        // resampling it. The tiles hold that same image (D87): the layout
        // point `p` lands at `p - laid` in the picture's frame, `laid` the
        // layout origin less the composited one (zero unsnapped). In `f64`:
        // the two origins are close, their difference exact.
        let bounds = layout.bounds();
        let placed = picture.geometry.content_bounds;
        let laid = (
            f64::from(bounds.x) - f64::from(placed.x),
            f64::from(bounds.y) - f64::from(placed.y),
        );
        let to_picture = |rect: Rectangle| {
            Rectangle::new(
                Point::new(
                    (f64::from(rect.x) - laid.0) as f32,
                    (f64::from(rect.y) - laid.1) as f32,
                ),
                rect.size(),
            )
        };
        // Full resolution: the layer's own texels per unit; an area drawn
        // at level `base` has `TILE_TEXELS` texels of `2^base` of those a
        // side, on a grid from the window's corner. In `f64`: indices and
        // texel offsets are exact whatever the layer's extent (the grid
        // addressed is at most `MAX_GRID_TEXELS` a side).
        let finest = key.1;
        let side =
            |base: u32| f64::from(TILE_TEXELS) * f64::from(1_u32 << base) / f64::from(finest);
        // The cells, at level `base`, a rectangle (layout space) overlaps,
        // as index ranges within the layer.
        let cells_over = |rect: Rectangle, base: u32| {
            let side = side(base);
            let range = |start: f32, length: f32, origin: f32, size: f32| {
                let index = |value: f64| (value - f64::from(origin)) / side;
                let first = index(f64::from(start)).floor();
                let last = index(f64::from(start) + f64::from(length)).ceil();
                // A NaN is no cell (before `max` and `min`, which drop it).
                if first.is_nan() || last.is_nan() {
                    return 0..0;
                }
                let (first, last) = (first.max(0.0), last.min((f64::from(size) / side).ceil()));
                if first >= last {
                    return 0..0;
                }
                first as i32..last as i32
            };
            (
                range(rect.x, rect.width, content.x, content.width),
                range(rect.y, rect.height, content.y, content.height),
            )
        };
        // The areas at level `base` a rectangle overlaps.
        let areas_over = |rect: Rectangle, base: u32| -> Vec<AreaKey> {
            let (columns, rows) = cells_over(rect, base);
            rows.flat_map(|y| columns.clone().map(move |x| (base, x, y)))
                .collect()
        };

        // What changed. A new size or scale starts over; `invalidate` makes
        // every tile and area stale (areas are drawn again and their bytes
        // compared before anything is reduced); `invalidate_region` only
        // those it overlaps.
        let damage = if fresh || state.tiled.get() != Some(key) || node.tiles_released.take() {
            let _ = self.cache.take_damage();
            // Starting over: no area and no tile of an earlier tiling may
            // stand — a coarse tile remembers its areas by their content
            // counts, which a new area restarts and could match.
            node.areas.borrow_mut().clear();
            node.tiles.borrow_mut().clear();
            // And the surface tiles recorded from them: their stamps name the
            // old tiles by key and generation, which the new ones restart.
            node.surface_tiles.borrow_mut().clear();
            Some(None)
        } else {
            self.cache.take_damage()
        };
        let changed = damage.is_some();
        match &damage {
            Some(None) => {
                node.tile_version
                    .set(node.tile_version.get().wrapping_add(1));
                state.tiled.set(Some(key));
            }
            Some(Some(rects)) => {
                // Damage is given in layout space; the cells and tiles lie in
                // the picture's frame.
                for rect in rects.iter().map(|rect| to_picture(*rect)) {
                    let rect = &rect;
                    // The areas kept that it overlaps, at whatever level they
                    // are drawn: never every cell under a large region.
                    for ((base, x, y), area) in node.areas.borrow_mut().iter_mut() {
                        let (columns, rows) = cells_over(*rect, *base);
                        if columns.contains(x) && rows.contains(y) {
                            area.checked = u64::MAX;
                        }
                    }
                    for (key, entry) in node.tiles.borrow_mut().iter_mut() {
                        if scene_node::tile_of(&picture, *key)
                            .is_some_and(|tile| tile.texture.intersection(rect).is_some())
                        {
                            entry.version = u64::MAX;
                        }
                    }
                }
            }
            None => {}
        }
        let version = node.tile_version.get();
        // The plan's tiles, as the picture recorded now lays them out: a
        // plan made for an earlier picture (another size, or before the layer
        // left tiles and came back) names keys, not their old rectangles.
        let wanted: Vec<scene_node::Tile> = node
            .wanted
            .borrow()
            .1
            .iter()
            .filter_map(|tile| scene_node::tile_of(&picture, tile.key))
            .collect();
        if std::env::var_os("LUMINATE_TRACE_CULLING_TILES").is_some()
            && picture.content.height >= 1000.0
            && picture.content.width <= 64.0
        {
            eprintln!(
                "culling tiles store={} frame={} source={:?} content={:?} fresh={fresh} changed={changed} version={version} wanted={:?} recorded_before={:?}",
                renderer.frames_of(),
                renderer.frame(),
                self.cache.id(),
                picture.content,
                wanted.iter().map(|tile| tile.key).collect::<Vec<_>>(),
                node.tiles
                    .borrow()
                    .iter()
                    .map(|(key, entry)| (
                        *key,
                        entry.generation,
                        entry.version,
                        renderer.holds(&entry.cache)
                    ))
                    .collect::<Vec<_>>(),
            );
        }
        node.tiles
            .borrow_mut()
            .retain(|key, _| wanted.iter().any(|tile| tile.key == *key));
        // Content drawn at full resolution into `cache`, `physical` texels
        // over `area` (in the picture's frame), at `scale` texels per unit.
        let draw = |renderer: &mut Renderer,
                    cache: &TextureCache,
                    area: Rectangle,
                    physical: Size<u32>,
                    scale: f32| {
            // The layout point at the area's corner: `area` moved back by
            // `laid` (see above), so the content lands where one texture
            // holds it.
            let corner = (f64::from(area.x) + laid.0, f64::from(area.y) + laid.1);
            let origin = Vector::new(-(corner.0 as f32), -(corner.1 as f32));
            let offset = area.position() - plane_origin;
            let area = Rectangle::new(Point::new(corner.0 as f32, corner.1 as f32), area.size());
            cache.invalidate();
            let _ = node.record_own(renderer, cache, physical, scale, offset, |r| {
                r.with_translation(origin, |r| {
                    #[cfg(test)]
                    TRAVERSALS.with(|count| count.set(count.get() + 1));
                    crate::diagnostics::add(|local| &local.content_draws, 1);
                    // The layers inside are drawn by the scene, not here;
                    // they join this layer in the membership pass below.
                    let origin = r.transformation();
                    layer_context::with_frame(Frame::Skip(origin), || {
                        self.content.as_widget().draw(
                            &tree.children[0],
                            r,
                            theme,
                            style,
                            layout,
                            cursor,
                            &area,
                        );
                    });
                });
            });
        };
        let frame = scene_node::next_frame(node);
        // A transient full-resolution texture an area is drawn into.
        let chunk = TextureCache::new();
        let full = Size::new(TILE_TEXELS as u32, TILE_TEXELS as u32);
        // Area `at`'s reduction `level` levels below the one it is drawn at,
        // drawn, verified and reduced as little as it needs: kept reductions
        // are reused; an area not verified since the content changed is
        // drawn again and, if its bytes are the same, keeps them; a level
        // missing is reduced from the finest one kept, or from a new draw.
        let reduction =
            |renderer: &mut Renderer, at: AreaKey, level: u32| -> Option<TextureCache> {
                let (base, x, y) = at;
                let units = side(base);
                let rect = Rectangle::new(
                    Point::new(
                        (f64::from(content.x) + f64::from(x) * units) as f32,
                        (f64::from(content.y) + f64::from(y) * units) as f32,
                    ),
                    Size::new(units as f32, units as f32),
                );
                // Its texels per unit.
                let finest = finest / (1_u32 << base) as f32;
                let mut areas = node.areas.borrow_mut();
                let area = areas.entry(at).or_insert_with(|| Area {
                    checked: u64::MAX,
                    ..Area::default()
                });
                area.used = frame;
                // Drawn again (not yet verified since the content changed):
                // its hash says whether its reductions change — known now on
                // the CPU; on wgpu decided on the GPU, which gates the
                // reductions below, so they are all passed again.
                let mut gated = false;
                let mut drawn = false;
                if area.checked != version {
                    draw(renderer, &chunk, rect, full, finest);
                    crate::diagnostics::add(|local| &local.area_draws, 1);
                    drawn = true;
                    match renderer.hash_area(&chunk, &area.slot) {
                        Some(false) if !area.levels.is_empty() => {}
                        Some(_) => {
                            area.levels.clear();
                            area.content = area.content.wrapping_add(1);
                        }
                        None => {
                            gated = true;
                            area.content = area.content.wrapping_add(1);
                        }
                    }
                    area.checked = version;
                }
                if gated {
                    // Every level kept, again from the new draw, each written
                    // only if the GPU found the area changed.
                    let mut from = chunk.clone();
                    let kept: Vec<(u32, TextureCache)> =
                        area.levels.iter().map(|(l, t)| (*l, t.clone())).collect();
                    let mut from_level = 0;
                    for (kept_level, texture) in kept {
                        if kept_level != from_level + 1 {
                            break;
                        }
                        let size = (TILE_TEXELS as u32 >> kept_level).max(1);
                        let _ = renderer.reduce(
                            &from,
                            &texture,
                            1,
                            (0, 0),
                            Size::new(size, size),
                            finest / (1_u32 << kept_level) as f32,
                            Some(&area.slot),
                        );
                        crate::diagnostics::add(|local| &local.area_reductions, 1);
                        from = texture;
                        from_level = kept_level;
                    }
                    // A level past a gap is forgotten: it is made again
                    // below when needed.
                    area.levels.retain(|l, _| *l <= from_level);
                }
                if let Some(texture) = area.levels.get(&level) {
                    return Some(texture.clone());
                }
                // From the finest kept level below, else from full resolution.
                let below = area
                    .levels
                    .range(..level)
                    .next_back()
                    .map(|(l, t)| (*l, t.clone()));
                let (mut from_level, mut from) = if let Some(found) = below {
                    found
                } else {
                    if !drawn {
                        draw(renderer, &chunk, rect, full, finest);
                        crate::diagnostics::add(|local| &local.area_draws, 1);
                    }
                    (0, chunk.clone())
                };
                while from_level < level {
                    let next = from_level + 1;
                    let texture = TextureCache::new();
                    let size = (TILE_TEXELS as u32 >> next).max(1);
                    let _ = renderer.reduce(
                        &from,
                        &texture,
                        1,
                        (0, 0),
                        Size::new(size, size),
                        finest / (1_u32 << next) as f32,
                        None,
                    );
                    crate::diagnostics::add(|local| &local.area_reductions, 1);
                    let _ = area.levels.insert(next, texture.clone());
                    from = texture;
                    from_level = next;
                }
                Some(from)
            };
        for tile in &wanted {
            let scale = tile.scale;
            let level = tile.key.0;
            let physical = Size::new(
                (tile.texture.width * scale).round().max(1.0) as u32,
                (tile.texture.height * scale).round().max(1.0) as u32,
            );
            let entry = {
                let mut tiles = node.tiles.borrow_mut();
                let entry = tiles.entry(tile.key).or_insert_with(TileEntry::new);
                if entry.version == version {
                    continue;
                }
                entry.clone()
            };
            crate::diagnostics::add(|local| &local.tile_records, 1);
            let mut generation = entry.generation;
            let mut assembled = entry.areas;
            if level == 0 {
                draw(renderer, &entry.cache, tile.texture, physical, scale);
                generation = scene_node::fresh_generation();
            } else {
                // A coarser level is assembled from the reductions of the
                // areas under it — its gutter included — each a whole
                // area's, on the level's grid: every embedded image filtered
                // over its whole footprint, whatever iced samples it with.
                // The areas are drawn at full resolution, or for the
                // coarsest levels a few levels finer than the tile
                // (`area_level`), so a tile costs a bounded number of draws.
                use std::hash::{Hash, Hasher};
                let base = scene_node::area_level(level);
                let below = level - base;
                let areas = areas_over(tile.texture, base);
                let textures: Vec<(AreaKey, Option<TextureCache>)> = areas
                    .iter()
                    .map(|at| (*at, reduction(renderer, *at, below)))
                    .collect();
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                for (at, _) in &textures {
                    at.hash(&mut hasher);
                    node.areas
                        .borrow()
                        .get(at)
                        .map(|area| area.content)
                        .hash(&mut hasher);
                }
                let stamp = hasher.finish();
                if stamp != entry.areas || entry.cache.record_count() == 0 {
                    // Where the tile's texture starts, in texels of the
                    // areas' level from the layer's corner: in `i64`, exact
                    // (at most `MAX_GRID_TEXELS`), never overflowing.
                    let per_unit = f64::from(finest) / f64::from(1_u32 << base);
                    let origin = (
                        ((f64::from(tile.texture.x) - f64::from(content.x)) * per_unit).round()
                            as i64,
                        ((f64::from(tile.texture.y) - f64::from(content.y)) * per_unit).round()
                            as i64,
                    );
                    let per = i64::from(TILE_TEXELS as u32);
                    // Within the tile (and its neighbour areas): far inside
                    // `i32`.
                    let narrow = |value: i64| {
                        i32::try_from(value).unwrap_or(if value < 0 { i32::MIN } else { i32::MAX })
                    };
                    let mut first = true;
                    for ((_, x, y), texture) in &textures {
                        let Some(texture) = texture else {
                            continue;
                        };
                        let offset = (
                            narrow((i64::from(*x) * per - origin.0) >> below),
                            narrow((i64::from(*y) * per - origin.1) >> below),
                        );
                        if first {
                            // A clean texture: what no area covers is clear.
                            entry.cache.invalidate();
                            let _ = renderer.record(&entry.cache, physical, scale, |_| {});
                            first = false;
                        }
                        let _ = renderer.reduce(
                            texture,
                            &entry.cache,
                            0,
                            offset,
                            physical,
                            scale,
                            None,
                        );
                    }
                    if first {
                        entry.cache.invalidate();
                        let _ = renderer.record(&entry.cache, physical, scale, |_| {});
                    }
                    generation = scene_node::fresh_generation();
                    assembled = stamp;
                }
            }
            if let Some(stored) = node.tiles.borrow_mut().get_mut(&tile.key) {
                stored.version = version;
                stored.areas = assembled;
                if stored.generation != generation {
                    stored.generation = generation;
                    crate::diagnostics::local(|local| {
                        local
                            .tile_levels
                            .set(local.tile_levels.get() | 1 << level.min(31));
                    });
                    node.changed();
                }
            }
        }
        scene_node::evict_areas(node);
        node.needs_tiles.set(false);
        if changed {
            renderer.with_primitives(false, |r| {
                let _ = self.draw_own_plane_culled(tree, r, theme, style, layout, cursor);
            });
        }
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
    ) -> bool {
        let state = tree.state.downcast_ref::<State>();
        let node = &state.node;
        let told = self.cache.generation() == state.propagated_generation;
        let invalidated = self.cache.take_invalidated();
        let stale = invalidated
            || node.list.borrow().is_none()
            || state.listed.get() != Some(key)
            || node.uncovered.get();
        if stale {
            if !told {
                node.untold.set(node.untold.get().wrapping_add(1));
            }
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
            node.covered.set(covered);
            *node.list.borrow_mut() = Some(list);
            node.list_version
                .set(node.list_version.get().wrapping_add(1));
            node.changed();
            node.pending.set(false);
            state.listed.set(Some(key));
        } else if node.pending.get() {
            node.pending.set(false);
            self.reach(tree, renderer, theme, style, layout, cursor);
        }
        let replayable = node
            .list
            .borrow()
            .as_ref()
            .is_some_and(crate::DisplayList::is_replayable);
        if !replayable && !state.warned_unkept.replace(true) {
            log::warn!(
                "{} holds content that cannot be kept as a display list (a text editor or \
                 a canvas): it is drawn from a texture rather than live",
                self.cache.id()
            );
        }
        // Not kept: the layer falls back to its texture, which must still
        // see the invalidation this took.
        if !replayable && invalidated {
            self.cache.invalidate();
        }
        replayable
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
    /// layer is unsettled (D30). A widget may draw by what it drew before:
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
    fn settle(tree: &Tree, renderer: &Renderer, layout: Layout<'_>, counts: (u64, u64)) {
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
    /// culling (D30): a widget that draws by its last draw (`Shape`) then
    /// draws new content as content drawn there before, whatever passes or
    /// frames came first; a fresh window's first frame draws what a window
    /// that drew the content before does. Only where the backend snaps
    /// (see [`settle`](Self::settle)).
    #[allow(clippy::too_many_arguments)]
    fn first_draw(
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
        let node = Rc::as_ptr(&state.node) as usize;
        let outer = WARMING.with(|warming| warming.replace(node));
        renderer.with_primitives(false, |r| {
            let _ = self.draw_own_plane(tree, r, theme, style, layout, cursor, culling);
        });
        WARMING.with(|warming| warming.set(outer));
    }

    /// A pass over the layer's own plane (`pass`, which returns whether it
    /// was sound) captured as a display list, made up for as a first draw
    /// is (D30) at no extra cost where nothing needs it (D33): instead of a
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
        let before = std::mem::take(&mut *node.members.borrow_mut());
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
        let viewport = culling.map_or_else(|| layout.bounds(), |culling| culling.viewport);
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
        for dropped in &before {
            if !node
                .members
                .borrow()
                .iter()
                .any(|member| Rc::ptr_eq(member, dropped))
            {
                scene_node::release_dropped(dropped, renderer);
            }
        }
        if sound {
            node.joined_under
                .set(culling.map(|culling| culling.viewport));
            node.joined.set(true);
            node.uncovered.set(false);
        } else {
            node.untrusted.set(true);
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
    fn draw_own_plane_culled(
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
        if !self.culled_discovery || !discovery::enabled() {
            return None;
        }
        let node = &tree.state.downcast_ref::<State>().node;
        let (at, visible) = node.visible.get()?;
        if at != frame || !discovery::may_cull(node) {
            return None;
        }
        discovery::Culling::new(node, layout.bounds(), visible)
    }

    /// The pointer as this layer's own content sees it inside a 3D
    /// rendering context whose pointer is over `hit`: on its box where it is
    /// over this layer's plane, nowhere otherwise.
    fn hit_cursor(&self, cursor: mouse::Cursor, hit: Hit) -> mouse::Cursor {
        match hit {
            Some((id, local)) if id == self.cache.id() => match cursor {
                mouse::Cursor::Levitating(_) => mouse::Cursor::Levitating(local),
                _ => mouse::Cursor::Available(local),
            },
            _ => mouse::Cursor::Unavailable,
        }
    }

    /// The cursor this layer's content sees, and the frame its content is
    /// updated in, from the frame this layer is updated in.
    fn update_frame(
        &self,
        state: &State,
        cursor: mouse::Cursor,
        event: Option<&Event>,
        bounds: Rectangle,
        renderer: &Renderer,
    ) -> UpdateFrame {
        let (perspective, inherited_hits) = layer_context::updating();
        self.inherited.set(if inherited_hits.is_some() {
            None
        } else {
            perspective
        });
        let preserves = self.preserves();
        let hits = inherited_hits
            .or_else(|| preserves.then(|| PointerHits::new(&state.node, cursor, event)));
        // An ungrouped flat layer still paints its members as separate
        // planes. A group or an isolated backdrop root is itself the hit
        // plane, so its members receive the local cursor and event.
        let frame = Frame::Updating {
            perspective: self.perspective_matrix(bounds),
            hit: hits
                .as_ref()
                .filter(|_| {
                    !self.grouped()
                        && !state.node.picture.get().is_some_and(|picture| {
                            scene_node::isolates_backdrop_reads(&state.node, &picture)
                        })
                })
                .cloned(),
            ime_shell: None,
            caret: None,
        };
        if let Some(hits) = hits {
            let event = hits.event_for(self.cache.id(), bounds.position());
            let claim = hits.press.filter(|press| press.target == self.cache.id());
            UpdateFrame {
                cursor: self.hit_cursor(cursor, hits.cursor),
                event,
                frame,
                claim,
            }
        } else {
            let transform = self.flat_map(bounds, renderer.scale_factor());
            let map = |cursor| self.content_cursor(cursor, bounds, transform, state, renderer);
            let local = map(cursor);
            let event = event.and_then(Pointer::read).map(|(pointer, point)| {
                let position = if cursor.land().position() == Some(point) {
                    local.land().position()
                } else {
                    map(mouse::Cursor::Available(point)).position()
                };
                position.map_or_else(|| pointer.outside(bounds.position()), |p| pointer.at(p))
            });
            UpdateFrame {
                cursor: local,
                event,
                frame,
                claim: None,
            }
        }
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
        composite: &geometry::CompositeGeometry,
    ) -> Record {
        let bounds = layout.bounds();
        // The content's layout origin lands `BLEED` texels into the texture,
        // whatever the texture is composited at: with `LayoutOnly` that is
        // the snapped origin, which displaces the image by the snap delta
        // (up to ½ device pixel) instead of resampling it. The content is
        // drawn in full, for its box (`draw_own_plane`): the texture holds
        // all of it.
        // `inset` is `BLEED` made whole texels (D104).
        let origin = Vector::new(composite.inset - bounds.x, composite.inset - bounds.y);

        // `test_resolution` of a power of two below one: the texture is the
        // content at full resolution halved that many times, as a tiled
        // layer's coarser levels are.
        let halvings = if self.test_resolution < 1.0 {
            (1.0 / self.test_resolution).log2().round().max(0.0) as u32
        } else {
            0
        };
        let full_physical = Size::new(
            (composite.cache_bounds.width * composite.texture_scale * (1_u32 << halvings) as f32)
                .round() as u32,
            (composite.cache_bounds.height * composite.texture_scale * (1_u32 << halvings) as f32)
                .round() as u32,
        );
        let state = tree.state.downcast_ref::<State>();
        if halvings > 0 && renderer.fits(full_physical) {
            let full = &state.test_full;
            if self.cache.take_invalidated() {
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
            if matches!(record, Record::Fresh) || self.cache.record_count() == 0 {
                let _ = renderer.reduce(
                    full,
                    &self.cache,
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

        state.node.record_own(
            renderer,
            &self.cache,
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
        if state.live {
            self.cache.invalidate();
        }
    }

    /// The placement composited this frame, before any snapping, for
    /// content laid out at `bounds`, its transform resolved against that
    /// box.
    fn placement(&self, bounds: Rectangle) -> Transform {
        let own = self.own_placement(bounds);
        match self.inherited.get() {
            None => own,
            Some(perspective) => Transform::from(perspective * own.to_matrix()),
        }
    }

    /// This layer's own placement, without the perspective of a layer
    /// around it.
    fn own_placement(&self, bounds: Rectangle) -> Transform {
        geometry::effective_transform(
            self.translate.get(),
            self.scale.get(),
            &self.transform.get().resolve(bounds.size()),
            &self.origin.get(),
            bounds,
        )
    }

    /// The perspective this layer's members are seen through, in its layout
    /// space; `None` for `perspective: none`.
    fn perspective_matrix(&self, bounds: Rectangle) -> Option<Matrix3d> {
        let distance = self.perspective.get();
        if !(distance.is_finite() && distance >= 0.0) {
            return None;
        }
        let origin = self.perspective_origin.get().resolve(bounds);
        Some(Matrix3d::with_perspective(Some(distance)).around([origin.x, origin.y, 0.0]))
    }

    /// Whether a grouping property forces this layer flat.
    fn grouped(&self) -> bool {
        self.opacity.get() < 1.0
            || has_corners(self.corners)
            || self.warp().is_live()
            || self.is_morphing()
            || self.is_filtered()
    }

    /// Whether a filter changes what the layer draws: a list with anything
    /// but identities.
    fn is_filtered(&self) -> bool {
        !self.filter.get().is_identity()
    }

    /// Whether this layer keeps its members in 3D: see
    /// [`transform_style`](Self::transform_style). The used style, derived
    /// each frame: the authored one is kept as it is. A backdrop filter
    /// other than `none` — an identity such as `invert(0)` included —
    /// makes it flat (D16), and so does a `filter` other than `none` (D18:
    /// a list that changes nothing groups nothing, but flattens); neither
    /// identity makes the layer a group.
    fn preserves(&self) -> bool {
        self.transform_style == TransformStyle::Preserve3d
            && !self.grouped()
            && self.backdrop_filter.get().is_none()
            && self.filter.get().is_none()
    }

    /// The map the content is drawn under this frame, before any snapping:
    /// the placement's plane drawn flat, taken as the affine map it is to
    /// within a negligible fraction of a device pixel (see
    /// [`geometry::nearly_affine`]) over everything it draws — so drawing,
    /// the pointer, rest and overlays all see the same map.
    /// The texture's geometry as [`draw_projective`](Self::draw_projective)
    /// lays it out.
    fn projective_geometry(
        &self,
        state: &State,
        bounds: Rectangle,
        scale: f32,
    ) -> geometry::CompositeGeometry {
        let supersample = geometry::record_supersample(
            self.supersample * self.test_resolution,
            self.supersample_in_motion,
            state.at_rest,
        );
        let layout_anchor = (self.pixel_snap == PixelSnap::LayoutOnly)
            .then(|| state.snap_anchor.unwrap_or_else(|| bounds.position()));
        geometry::composite_geometry(BLEED, bounds, scale, supersample, layout_anchor)
    }

    /// The quad drawn under perspective, in the space `bounds` is laid out
    /// in: the padded texture, carried by a morph's frame when there is
    /// one. The cut at the eye's plane is made on it, by the renderer that
    /// draws it and by the pointer alike.
    fn drawn_quad(&self, state: &State, bounds: Rectangle, scale: f32) -> Rectangle {
        let composite = self.projective_geometry(state, bounds, scale);
        match self.morph_frame(composite.content_bounds) {
            // A uniform scale and a translation: the image of a rectangle is
            // the rectangle its corners span.
            Some(morph) => Affine::from(morph.transform()).bounds_of(composite.cache_bounds),
            None => composite.cache_bounds,
        }
    }

    fn flat_map(&self, bounds: Rectangle, scale: f32) -> Homography {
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
    /// padding is `BLEED` made whole texels at rest (D104), with the snap's
    /// half device pixel: within `BLEED + 1` but for scales below 1.
    fn drawn_extent(&self, bounds: Rectangle, scale: f32) -> Rectangle {
        let snap = if scale > 0.0 && scale.is_finite() {
            0.5 / scale
        } else {
            0.5
        };
        let reach = geometry::bleed_inset(BLEED, scale) + snap;
        let padded = bounds.expand((BLEED as f32 + 1.0).max(reach));
        match self.morph_frame(bounds) {
            Some(morph) if !morph.is_empty() => padded.union(&morph.frame.expand(1.0)),
            _ => padded,
        }
    }

    /// [`flat_map`](Self::flat_map) as a 2D affine map; `None` when the
    /// content is drawn through perspective.
    fn affine(&self, bounds: Rectangle, scale: f32) -> Option<Affine> {
        self.flat_map(bounds, scale).to_affine()
    }

    /// The cursor as the content sees it: back through the affine
    /// transform, then through the morph or whatever warp is actually being
    /// drawn, so a press lands on the pixel it was aimed at and collapsed
    /// content is not clickable where it used to be. The shader draws the genie
    /// itself; the software backend, and content too large for a texture
    /// on either, draw the affine approximation.
    fn content_cursor(
        &self,
        cursor: mouse::Cursor,
        bounds: Rectangle,
        transform: Homography,
        state: &State,
        renderer: &Renderer,
    ) -> mouse::Cursor {
        // Under perspective the pointer finds only what is drawn: the part of
        // the drawn quad in front of the cut at the eye's plane, the one
        // condition both renderers draw by (see `Homography::is_in_front`).
        let cursor = if transform.to_affine().is_some() {
            cursor
        } else {
            let drawn = self.drawn_quad(state, bounds, renderer.scale_factor());
            match cursor {
                mouse::Cursor::Available(point) | mouse::Cursor::Levitating(point)
                    if !transform.is_in_front(drawn, point) =>
                {
                    mouse::Cursor::Unavailable
                }
                cursor => cursor,
            }
        };
        let cursor = geometry::map_cursor_through(cursor, transform);

        if let Some(morph) = self.morph_frame(bounds) {
            let map = |point| morph.source_point(point);
            return match cursor {
                mouse::Cursor::Available(point) => {
                    map(point).map_or(mouse::Cursor::Unavailable, mouse::Cursor::Available)
                }
                mouse::Cursor::Levitating(point) => {
                    map(point).map_or(mouse::Cursor::Unavailable, mouse::Cursor::Levitating)
                }
                mouse::Cursor::Unavailable => mouse::Cursor::Unavailable,
            };
        }

        let exact = renderer.backend() == Backend::Wgpu;
        self.warp().map_cursor(exact, bounds, cursor)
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
    let changed = node.carried.get() != by;
    node.carried.set(by);
    node.carried_moving.set(moving);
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
/// completed it (D31: absence is published one boundary later).
impl Drop for State {
    fn drop(&mut self) {
        scene_node::left_tree(&self.node);
        if let Some(parent) = self.node.parent.borrow().upgrade() {
            // Before the next boundary, which takes the parent as last drawn
            // (D26).
            parent.remove_member(&self.node);
            parent.pending.set(true);
            parent.mark_pending();
            parent.changed();
        }
    }
}

#[derive(Debug)]
struct State {
    overlay_layout: layout::Node,
    cache_id: TextureCacheId,
    /// Whether the layer was given its cache; see [`Layer::cache`].
    explicit: bool,
    /// The layer's own texture when it was given none.
    own: TextureCache,
    /// The layer in the retained scene: its picture, its members, its
    /// surface.
    node: Rc<Node>,
    /// Whether the layer was a member of another when it was last drawn.
    member: Cell<bool>,
    /// The size and scale its texture was last recorded at.
    recorded: Cell<Option<(Size<u32>, f32)>>,
    /// The size and scale its content was last kept at, as a display list.
    listed: Cell<Option<(Size<u32>, f32)>>,
    /// The size and scale its tiles were last recorded at.
    tiled: Cell<Option<(Size<u32>, f32)>>,
    /// For [`Layer::test_resolution`]: the content at full resolution, which
    /// the layer's texture is reduced from.
    test_full: TextureCache,
    /// Whether the warning that content which cannot be kept draws as a
    /// texture has been logged. Once per widget.
    warned_unkept: Cell<bool>,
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
    /// space; laid out anywhere else, the layer joins them again (D49).
    joined_for: Cell<Option<Rectangle>>,
    /// Where the layout put this widget the last time nothing was moving it.
    ///
    /// [`PixelSnap::LayoutOnly`] snaps *this* rather than the live bounds, and
    /// adds the travel since on top untouched. Holding it for the length of a
    /// move is what separates the discrete part of the origin from the smooth
    /// one when the motion arrives through layout — as it does for a card
    /// header re-centred by the page stack below it, which has no transform of
    /// its own to split the two.
    snap_anchor: Option<Point>,
    /// The transform is not animating and did not change since the previous
    /// frame: the texture may snap to the device grid.
    at_rest: bool,
    /// The cache generation last propagated to the ancestors.
    propagated_generation: u64,
    /// The composite (transform, opacity, genie and morph progress) seen on
    /// the previous `RedrawRequested`. These change the picture without
    /// re-recording this texture, so an enclosing texture that bakes it in
    /// must be told about them separately.
    last_composite: Option<(Homography, f32, f32, f32)>,
    /// Whether the previous frame was drawn live ([`Cached::live_at_rest`]).
    /// Starts `true`, so a layer that is moving from its very first frame
    /// records afresh even with a cache that holds another tree's picture.
    live: bool,
    /// The content tree's shape after the last diff ([`content_shape`]): a
    /// new one re-records the layer's own plane.
    shape: Option<u64>,
    /// A pass drew some of the content soft-edged as moving
    /// ([`Layer::settle`], D30): the content as laid out last seen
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
    /// frame (D32).
    soft: Cell<bool>,
}

impl State {
    fn new(cache: &TextureCache, explicit: bool) -> Self {
        let own = if explicit {
            cache.for_layer()
        } else {
            TextureCache::new()
        };
        Self {
            overlay_layout: layout::Node::default(),
            cache_id: own.id(),
            explicit,
            node: Node::new(own.clone()),
            own,
            member: Cell::new(false),
            recorded: Cell::new(None),
            listed: Cell::new(None),
            tiled: Cell::new(None),
            test_full: TextureCache::new(),
            warned_unkept: Cell::new(false),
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
            live: true,
            shape: None,
            unsettled: Cell::new(None),
            retried: Cell::new(None),
            first_drawn: Cell::new(None),
            soft: Cell::new(false),
        }
    }
}

thread_local! {
    /// A feedback read (D8) inside a layer asked for the next frame, for the
    /// outermost layer to ask of the window (see `Layer::update`).
    static FEEDBACK_ASK: Cell<bool> = const { Cell::new(false) };
    /// The node of the layer whose warm-up pass is drawing
    /// ([`Layer::first_draw`]), `0` outside one.
    static WARMING: Cell<usize> = const { Cell::new(0) };
}

/// The quads drawn or kept so far, soft-edged and all, for
/// [`Layer::settle`] to judge a pass by.
fn pass_counts() -> (u64, u64) {
    (
        crate::renderer::UNSNAPPED.with(Cell::get),
        crate::renderer::QUADS.with(Cell::get),
    )
}

/// Whether `node`'s warm-up pass ([`Layer::first_draw`]) is drawing: its
/// members join it, and do no work of their own (D33).
fn warming(node: &Rc<Node>) -> bool {
    WARMING.with(Cell::get) == Rc::as_ptr(node) as usize
}

/// The shape of a layer's content tree: each widget's tag and its number of
/// children, down to the layers it holds (which keep their own planes and
/// shapes) but not into them. iced keeps a widget's state, and with it the
/// layer's texture, while the tags match; a new shape is new content, which
/// no event or size change need announce. Widgets without state share one
/// tag, so a stateless widget replaced by another with as many children
/// keeps the shape: like a paint change, that must be told
/// ([`TextureCache::invalidate`]).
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

/// The content as a pass draws it (D30, [`Layer::settle`]): its tree's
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

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer>
    for Layer<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + SnapshotRenderer,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::new(&self.cache, self.explicit))
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        let state = tree.state.downcast_ref::<State>();
        if state.explicit != self.explicit || (self.explicit && state.cache_id != self.cache.id()) {
            tree.state = self.state();
        }
        tree.diff_children(std::slice::from_ref(&self.content));
        // The same layer widget in the slot, with content of another shape
        // (one layer replaced by another): its texture holds the old
        // content, which nothing else would re-record.
        let shape = content_shape(&tree.children[0]);
        let state = tree.state.downcast_mut::<State>();
        let shape_changed = state.shape.replace(shape).is_some_and(|old| old != shape);
        // Leaving live drawing already invalidates the page. Invalidating it
        // on every live rebuild would also keep its enclosing scene busy at rest.
        if (self.refresh_on_diff && !state.live) || shape_changed {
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
        self.cache = tree.state.downcast_ref::<State>().own.clone();
        // A new layer's shape, for the next diff to compare with.
        if tree.state.downcast_ref::<State>().shape.is_none() {
            let shape = content_shape(&tree.children[0]);
            tree.state.downcast_mut::<State>().shape = Some(shape);
        }
        // A named backdrop is read as glass is: its source draws its content
        // in full from now on (see `Frosted`'s layout).
        if let Some(source) = self.backdrop.source()
            && !self.backdrop_filter.get().is_none()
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
            report::announce(
                operation,
                layout.bounds(),
                report::Announcement::Layer(node),
            );
            return;
        }
        // Where it shows now, for the walk of the layer around to select it
        // by: its picture as drawn now, when its transform stands still (a
        // moving one is sampled when drawn, not here).
        node.walked.set((!self.is_moving()).then(|| {
            self.picture(
                state,
                layout.bounds(),
                renderer.scale_factor(),
                (renderer.filter_quality(), renderer.read_quality()),
            )
        }));
        report::announce(
            operation,
            layout.bounds(),
            report::Announcement::Layer(node),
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
            frame,
            claim,
        } = self.update_frame(
            tree.state.downcast_ref::<State>(),
            cursor,
            Some(event),
            bounds,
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
        // Whether this frame records the layer's content (D32).
        let mut records = false;

        // Preserve first-draw detection before installing this frame's picture.
        let undrawn = state.node.picture.get().is_none() && self.backdrop.source().is_some();

        if redraw_now.is_some() {
            // Rest is decided once per frame, here, so a second `draw` of the
            // same frame cannot flip the snap decision.
            // The first observed frame counts as rest: nothing has moved yet,
            // so it must not pay a supersample-in-motion record.
            let carried = state.node.carried.get();
            state.at_rest = !self.is_moving()
                && state
                    .last_transform
                    .is_none_or(|last| last == user_transform)
                && state.last_bounds.is_none_or(|last| last == bounds)
                && state.last_carried.is_none_or(|last| last == carried)
                && !state.node.carried_moving.get();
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
            // live drawing as well.
            // Carried by a moving ancestor, a layer is not at rest either.
            let live = state.at_rest && self.draws_live(bounds, renderer.scale_factor());
            if state.live && !live {
                self.cache.invalidate();
            }
            state.live = live;

            // The picture the scene draws this frame, and whether a layer
            // around must reach this one to record it.
            let picture = self.picture(
                state,
                bounds,
                renderer.scale_factor(),
                (renderer.filter_quality(), renderer.read_quality()),
            );
            *state.node.own.borrow_mut() = self.cache.clone();
            state.node.set_picture(Some(&picture), renderer.frame());
            // Laid out elsewhere than its members were joined for (moved by
            // its layout alone, its texture kept): they are joined again
            // this frame, as a fresh window joins them there, so the clips
            // their attachments hold follow it (D49). The layers around
            // reach it to do so.
            if state
                .joined_for
                .get()
                .is_some_and(|joined| joined != bounds)
                && !state.node.members.borrow().is_empty()
            {
                state.node.pending.set(true);
                state.node.mark_pending();
            }
            // A snapshot read asks for its source's snapshot before the
            // frame's boundary, which then takes it for this frame (D19).
            if redraw_now.is_some() {
                scene_node::demand_backdrop(&state.node, renderer);
            }
            let geometry = (picture.geometry.physical, picture.geometry.texture_scale);
            // Stale by what the layer's strategy keeps: its texture, or its
            // display list.
            // (Tiles record under `recorded` too: see `prepare`.)
            let kept = match state.node.strategy.get() {
                scene_node::Strategy::Texture | scene_node::Strategy::Tiled => state.recorded.get(),
                scene_node::Strategy::Live => state.listed.get(),
            };
            // D30 (`settle`): drawn soft-edged as moving, the layer records
            // again at the first frame its content holds still, once.
            if let Some(unsettled) = state.unsettled.get() {
                let content = content_hash(state.shape, layout);
                if unsettled == content {
                    state.unsettled.set(None);
                    state.retried.set(Some(content));
                    self.cache.invalidate();
                } else {
                    state.unsettled.set(Some(content));
                }
            }
            let stale = self.cache.is_invalidated() || kept != Some(geometry);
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
        if state.node.parent.borrow().upgrade().is_none()
            && let Some(enclosing) = ancestors::enclosing_layer()
        {
            let at = Rc::as_ptr(&enclosing) as usize;
            if state.node.asked.replace(at) != at {
                enclosing.pending.set(true);
                enclosing.mark_pending();
                enclosing.changed();
            }
        }

        let mut local_messages = Vec::new();
        let mut local = Shell::new(&mut local_messages);

        let surface = state.node.surface_peek();
        // How a region of a member reaches the layers further out: this
        // layer's node as last drawn (see `ancestors::with_layer`). Its
        // content's settling asks are this layer's to pass on (D32).
        let (child_caret, asks) = settle::capture(|| {
            ancestors::with_layer(&self.cache, &surface, Some(&state.node), || {
                layer_context::with_update_shell(frame.clone(), &mut local, |local| {
                    self.content.as_widget_mut().update(
                        content_tree,
                        local_event.as_ref().unwrap_or(event),
                        layout,
                        cursor,
                        renderer,
                        clipboard,
                        local,
                        viewport,
                    );
                })
            })
        });

        if local.is_event_captured()
            && let Some(claim) = claim
        {
            claim.accept();
        }

        // What its content reports of how it draws (a walk, nothing drawn),
        // once a frame, after the content took its events: when that
        // changes — layout, structure, a scroll offset, a report's
        // generation — the members a culled pass found are found again.
        if redraw_now.is_some() && self.culled_discovery && discovery::enabled() {
            let found = discovery::discover(renderer, bounds, |operation| {
                self.content
                    .as_widget_mut()
                    .operate(content_tree, layout, renderer, operation);
            });
            let node = &state.node;
            if node.discovery.borrow().as_deref() != Some(&found) {
                *node.discovery.borrow_mut() = Some(Rc::new(found));
                node.untrusted.set(false);
                // Found again whether the last pass was culled or full: a
                // change no older invalidation covers (members reordered
                // with nothing else changed) leaves a full one stale too.
                if node.joined.get() {
                    node.uncovered.set(true);
                    node.pending.set(true);
                    node.mark_pending();
                }
            }
        }

        if self.auto_invalidate {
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
                        viewport,
                        renderer,
                    )
                });
                let changed = state.last_interaction != interaction;
                state.last_interaction = interaction;
                changed
            };

            if observe(&local, redraw_now, interaction_changed, &mut state.activity) {
                self.cache.invalidate();
            }
        }

        // Invalidated by its own content's update (or the observation just
        // above), after the check before it: the layer around must still
        // reach this one this frame, or the frame shows what it held.
        if self.cache.is_invalidated()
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
            &self.cache,
            &mut state.propagated_generation,
            &ancestors::Source::of(&state.node),
        );

        // A composite change (a genie, a morph, a fade or a move) changes our
        // picture without invalidating our texture: the ancestors must
        // re-record whenever it differs from the previous frame, including
        // the frame it settles on.
        if redraw_now.is_some() {
            let composite = (
                user_transform,
                self.opacity.get(),
                self.warp_progress.get(),
                self.morph_progress.get(),
            );
            if state.last_composite.is_some_and(|last| last != composite) {
                ancestors::invalidate_from_layer(Some(&state.node));
            }
            state.last_composite = Some(composite);
        }

        // A frame that draws some of the layer soft-edged as moving asks for
        // the one after, which draws it at rest (D32): a layer inside that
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
            let records = records || (self.cache.is_invalidated() && shown);
            if asks.layer
                || (!state.at_rest && shown)
                || (renderer.backend() == crate::Backend::Wgpu
                    && records
                    && ((asks.moved && state.first_drawn.get() == state.shape) || state.soft.get()))
            {
                let _ = settle::ask(settle::Reason::Layer);
            }
        }

        // Judge feedback against the picture and child inputs this update
        // actually installed. An earlier check can mistake the old inputs
        // for a fixed point, then miss a pane change applied later here.
        // A source updated after its readers must also wake them for the
        // boundary that adopts this frame's completed content (D11/D19).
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
        if ancestors::enclosing_layer().is_none() && FEEDBACK_ASK.with(|ask| ask.replace(false)) {
            shell.request_redraw();
        }
        if local.input_method().is_enabled()
            && let Some(mut picture) = state.node.picture.get()
        {
            // A standalone live draw uses iced's unsnapped transform. Members
            // are still placed by their retained pictures.
            if state.live
                && !picture.preserves
                && ancestors::enclosing_layer().is_none()
                && let Some(affine) = user_transform.to_affine()
                && let Some(live) = geometry::expressible(affine, bounds, renderer.scale_factor())
            {
                let carried = Affine::with_translation(state.node.carried.get());
                picture.composite.transform = (carried * Affine::from(live)).into();
                picture.geometry.content_bounds = bounds;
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
        let UpdateFrame { cursor, frame, .. } = self.update_frame(
            tree.state.downcast_ref::<State>(),
            cursor,
            None,
            bounds,
            renderer,
        );

        layer_context::with_frame(frame, || {
            self.content.as_widget().mouse_interaction(
                &tree.children[0],
                layout,
                cursor,
                viewport,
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
                .and_then(|affine| geometry::expressible(affine, bounds, scale))
        {
            let live = Affine::with_translation(state.node.carried.get()) * Affine::from(live);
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
            |projection, visible| {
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
        let node = Rc::clone(&state.node);
        // Drawn by a pass again: what it let go of while dropped is
        // recorded again before it is read.
        node.forget_evicted(renderer, true);
        *node.own.borrow_mut() = self.cache.clone();
        state.member.set(matches!(role, Role::Member(_)));
        self.inherited.set(match &role {
            Role::Member(parent) => parent.perspective,
            Role::Own | Role::Skip => None,
        });
        let (bounds, scale) = (layout.bounds(), renderer.scale_factor());
        let tiers = (renderer.filter_quality(), renderer.read_quality());
        let picture = self.picture(state, bounds, scale, tiers);
        node.set_picture(Some(&picture), renderer.frame());
        node.walked.set(None);

        match role {
            Role::Skip => {}
            // A member of the layer drawing its own content: it joins it,
            // and records its own texture if that is stale. The scene draws
            // it.
            Role::Member(parent) => {
                parent.join(&node, renderer);
                // What of it is in view, from what of the parent is.
                let frame = renderer.frame();
                if let Some((at, around)) = parent.node.visible.get()
                    && at == frame
                {
                    let shown = discovery::member_visible(around, parent.perspective, &node)
                        .unwrap_or(Rectangle::INFINITE);
                    scene_node::note_visible(&node, frame, shown, false);
                }
                // The parent's warm-up (`Layer::first_draw`) only makes up
                // the history of its own plane's widgets: this layer's own
                // passes make up theirs, in the parent's pass that follows
                // (D33). Joined, so the warm-up keeps it as a member.
                if !picture.hidden && !warming(&parent.node) {
                    self.leave_live(state);
                    // Its own drawing is no part of the parent's pass, nor
                    // are its soft-edged quads: they are in its own texture
                    // or list, which settles itself (`Layer::settle`, D33).
                    let unsnapped = crate::renderer::UNSNAPPED.with(Cell::get);
                    let _ = discovery::outside(|| {
                        self.prepare(tree, renderer, theme, style, layout, cursor)
                    });
                    crate::renderer::UNSNAPPED.with(|count| count.set(unsnapped));
                }
            }
            Role::Own => {
                node.root_to_window
                    .set(scene_node::to_window(renderer, Homography::IDENTITY));
                // Before anything of the frame is drawn, feedback reads
                // publish the frame before (D8).
                scene_node::publish_feedback(renderer);
                let shown = scene_node::visible_part(&picture, &picture.composite, *viewport);
                scene_node::note_visible(&node, renderer.frame(), shown, true);
                if state.at_rest && self.draws_live(bounds, scale) && !picture.preserves {
                    let scoped = scene_node::passive_outer_scope(&node, &picture)
                        .is_some_and(|scope| renderer.begin_authored_root(scope));
                    self.draw_live(tree, renderer, theme, style, layout, cursor, viewport);
                    if scoped {
                        renderer.end_authored_root();
                    }
                    return;
                }
                self.leave_live(state);
                if picture.hidden {
                    return;
                }
                // Plan what the scene needs (the tiles it will show), record
                // it, and plan again: a member that just joined, or a layer
                // that just turned out too large for one texture, is planned
                // in the same frame.
                // Its records' soft-edged quads are in its own textures,
                // which settle themselves, not in whatever this frame draws
                // into (D33); what `render` draws of it is counted there.
                let unsnapped = crate::renderer::UNSNAPPED.with(Cell::get);
                scene_node::plan(&node, renderer, *viewport);
                let _ = self.prepare(tree, renderer, theme, style, layout, cursor);
                scene_node::plan(&node, renderer, *viewport);
                if node.pending.get() || node.needs_tiles.get() {
                    let _ = self.prepare(tree, renderer, theme, style, layout, cursor);
                }
                crate::renderer::UNSNAPPED.with(|count| count.set(unsnapped));
                let scoped = scene_node::passive_outer_scope(&node, &picture)
                    .is_some_and(|scope| renderer.begin_authored_root(scope));
                scene_node::render(&node, renderer, None, None, None, *viewport);
                if scoped {
                    renderer.end_authored_root();
                }
            }
        }
    }
}

impl<'a, Message, Theme, Renderer> From<Layer<'a, Message, Theme, Renderer>>
    for Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: 'a,
    Renderer: renderer::Renderer + SnapshotRenderer + 'a,
{
    fn from(cached: Layer<'a, Message, Theme, Renderer>) -> Self {
        Element::new(cached)
    }
}

// The harness is software-only (see `test_support`).
#[cfg(all(test, feature = "tiny-skia"))]
mod tests {
    use super::*;
    use crate::test_support::Harness;
    use crate::{button, column, row, scrollable};
    use iced::widget::space;
    use iced_animate::widget::shape;
    use iced_core::Color;
    use iced_core::time::Instant;

    #[derive(Debug, Clone, PartialEq)]
    enum Message {
        Go,
    }

    /// A composited texture is a rectangle unless it is told otherwise:
    /// nothing in iced rounds a raster image on the software backend, and
    /// the wgpu composite draws an unmasked quad. Without this a rounded
    /// card shows square corners wherever a `Cached` sits on it.
    #[test]
    fn a_border_radius_cuts_the_corners_off_the_composite() {
        let red = Color::from_rgb(1.0, 0.0, 0.0);
        let element: crate::Element<'_, ()> = cached(
            TextureCache::new(),
            shape().width(40.0).height(40.0).fill(red),
        )
        .border_radius(12.0)
        .into();

        let mut harness = Harness::new(Size::new(60.0, 60.0), element);
        harness.redraw(Instant::now());
        let shot = harness.screenshot(1.0);

        // The window is white; the square is red and starts at the origin.
        assert_eq!(
            shot.pixel(0, 0),
            [255, 255, 255, 255],
            "the corner should be cut away"
        );
        assert_eq!(&shot.pixel(20, 20)[..3], &[255, 0, 0], "the centre stays");
        assert_eq!(
            &shot.pixel(20, 1)[..3],
            &[255, 0, 0],
            "an edge middle stays"
        );
    }

    #[test]
    fn without_a_radius_the_composite_keeps_its_corners() {
        // The falsification of the test above: the same square, square.
        let red = Color::from_rgb(1.0, 0.0, 0.0);
        let element: crate::Element<'_, ()> = cached(
            TextureCache::new(),
            shape().width(40.0).height(40.0).fill(red),
        )
        .into();

        let mut harness = Harness::new(Size::new(60.0, 60.0), element);
        harness.redraw(Instant::now());
        let shot = harness.screenshot(1.0);

        assert_eq!(&shot.pixel(0, 0)[..3], &[255, 0, 0]);
    }

    fn square<'a, M: 'a>(color: Color) -> crate::Element<'a, M> {
        shape().width(40.0).height(20.0).fill(color).into()
    }

    #[test]
    fn a_translated_cache_reaches_the_compositor_tier_and_costs_no_relayout() {
        use iced_animate::curves::SMOOTH;
        use iced_animate::{Motion, key};
        use std::time::Duration;

        let motion = Motion::new();
        let key = key!();
        let _ = motion.to(key, SMOOTH, Vector::ZERO);
        let offset = motion.to(key, SMOOTH, Vector::new(64.0, 0.0));

        // The builder marks the tier: the value goes straight to the
        // compositor, so nothing below has to be measured or drawn again.
        let _: crate::Element<'_, ()> = cached(TextureCache::new(), square::<()>(Color::BLACK))
            .translate(offset.clone())
            .into();
        assert_eq!(offset.tier(), Some(Tier::Composite));

        let status = motion.tick(Instant::now() + Duration::from_millis(16));
        assert!(status.animating, "the offset is still moving");
        assert!(
            !status.layout_invalid,
            "a composited offset must not drag a relayout along"
        );
    }

    #[test]
    fn clicking_cached_content_invalidates_but_idle_redraws_do_not() {
        let cache = TextureCache::new();
        let mut harness = Harness::new(
            Size::new(300.0, 200.0),
            column![cached(cache.clone(), button("go").on_press(Message::Go))].width(Length::Fill),
        );
        let now = Instant::now();

        // A fresh cache starts invalidated; the first frame consumes it.
        harness.frame(now);
        assert_eq!(cache.record_count(), 1);
        harness.frame(now);
        assert!(!cache.is_invalidated(), "an idle frame must not re-record");
        assert_eq!(cache.record_count(), 1);

        // A click is captured and publishes a message: re-record.
        harness.click("go");
        assert!(cache.is_invalidated(), "a captured click must re-record");

        // Next redraw: the cursor now rests on the button, so its
        // `mouse_interaction` flipped `None -> Pointer` (hover appearance
        // changed): activity. Then one trailing re-record, then quiet.
        let mut sequence = Vec::new();
        for _ in 0..4 {
            harness.frame(now);
            sequence.push(cache.record_count());
        }
        assert_eq!(sequence, vec![2, 3, 3, 3]);
        assert_eq!(harness.into_messages(), vec![Message::Go]);
    }

    /// Changed in M3: a member layer is not in its parent's texture, so its
    /// invalidation re-records it alone.
    #[test]
    fn an_inner_cache_invalidation_re_records_only_the_inner() {
        let outer = TextureCache::new();
        let inner = TextureCache::new();
        let inner_el: crate::Element<'_, Message> =
            cached(inner.clone(), button("go").on_press(Message::Go)).into();
        let mut harness = Harness::new(
            Size::new(300.0, 200.0),
            column![cached(outer.clone(), column![inner_el])].width(Length::Fill),
        );
        let now = Instant::now();

        harness.frame(now);
        harness.frame(now);
        assert_eq!(
            (outer.record_count(), inner.record_count()),
            (1, 1),
            "idle: nothing"
        );

        harness.click("go");
        assert!(inner.is_invalidated(), "the click re-records the inner");
        assert!(outer.is_invalidated(), "…and therefore the outer");

        // Let the hover-change + trailing frames settle.
        for _ in 0..5 {
            harness.frame(now);
        }
        let settled = (outer.record_count(), inner.record_count());
        harness.frame(now);
        assert_eq!(
            (outer.record_count(), inner.record_count()),
            settled,
            "settled"
        );

        // An explicit inner invalidation (as an app would do in `update`)
        // re-records the inner, and leaves the outer's texture alone.
        inner.invalidate();
        harness.frame(now);
        assert_eq!(
            (outer.record_count(), inner.record_count()),
            (settled.0, settled.1 + 1),
            "explicit inner invalidate re-records the inner only"
        );
    }

    #[test]
    fn a_hidden_inner_cache_does_not_keep_its_ancestors_invalidated() {
        let outer = TextureCache::new();
        let inner = TextureCache::new();
        let inner_el: crate::Element<'_, ()> = cached(inner.clone(), square(Color::BLACK))
            .opacity(0.0)
            .into();
        let mut harness = Harness::new(
            Size::new(100.0, 100.0),
            cached(outer.clone(), column![inner_el]),
        );
        let now = Instant::now();

        harness.frame(now);
        assert!(
            inner.is_invalidated(),
            "never drawn: its flag stays pending"
        );
        assert_eq!(inner.record_count(), 0);
        assert_eq!(outer.record_count(), 1);

        harness.frame(now);
        harness.frame(now);
        assert!(
            !outer.is_invalidated(),
            "a hidden inner must not re-invalidate the outer every frame"
        );
        assert_eq!(outer.record_count(), 1);
    }

    #[test]
    fn fully_transparent_content_is_neither_recorded_nor_drawn() {
        let cache = TextureCache::new();
        let red: crate::Element<'_, ()> = square(Color::from_rgb(1.0, 0.0, 0.0));
        let mut harness = Harness::new(
            Size::new(60.0, 40.0),
            cached(cache.clone(), red).opacity(0.0),
        );
        harness.redraw(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(cache.record_count(), 0);
        assert_eq!(&shot.pixel(10, 10)[..3], &[255, 255, 255]);
    }

    #[test]
    fn auto_invalidate_off_ignores_events_but_not_size_changes() {
        let cache = TextureCache::new();
        let build = |wide: bool| -> crate::Element<'_, Message> {
            let content = row![
                button("go").on_press(Message::Go),
                space().width(if wide { 80.0 } else { 0.0 })
            ];
            column![cached(cache.clone(), content).auto_invalidate(false)]
                .width(Length::Fill)
                .into()
        };
        let mut harness = Harness::new(Size::new(300.0, 200.0), build(false));
        let now = Instant::now();
        harness.frame(now);
        assert_eq!(cache.record_count(), 1);

        harness.click("go");
        for _ in 0..3 {
            harness.frame(now);
        }
        assert_eq!(cache.record_count(), 1, "events no longer re-record");

        let mut harness = harness.rebuild(build(true));
        harness.frame(now);
        assert_eq!(
            cache.record_count(),
            2,
            "a size change still does (renderer level)"
        );
        assert_eq!(harness.into_messages(), vec![Message::Go]);
    }

    #[test]
    fn collapsed_content_is_not_clickable_where_it_used_to_be() {
        use crate::container;

        let cache = TextureCache::new();
        let build = |progress: f32| -> crate::Element<'_, Message> {
            container(
                cached(cache.clone(), button("go").on_press(Message::Go))
                    .genie(progress, GenieShape::default()),
            )
            .padding(20.0)
            .into()
        };

        // Fully collapsed into its top-left corner: the button is gone,
        // and so is its hit box.
        let mut harness = Harness::new(Size::new(200.0, 100.0), build(0.0));
        let now = Instant::now();
        harness.frame(now);
        harness.click("go");
        assert_eq!(harness.into_messages(), vec![]);

        // Half way, the software backend draws the button at half size
        // about its top-left corner: its old centre is outside the picture,
        // and the picture's centre is the button's.
        let mut harness = Harness::new(Size::new(200.0, 100.0), build(0.5));
        harness.frame(now);
        let mut find = iced_test::selector::Selector::find("go");
        harness.operate(&mut find);
        let iced_core::widget::operation::Outcome::Some(Some(target)) = find.finish() else {
            panic!("no button on screen")
        };
        let bounds = target.visible_bounds().expect("the text is visible");
        harness.click_at(bounds.center());
        harness.click_at(Point::new(
            bounds.x + bounds.width * 0.25,
            bounds.y + bounds.height * 0.25,
        ));
        assert_eq!(harness.into_messages(), vec![Message::Go]);

        // Open, everything is where it was.
        let mut harness = Harness::new(Size::new(200.0, 100.0), build(1.0));
        harness.frame(now);
        harness.click("go");
        assert_eq!(harness.into_messages(), vec![Message::Go]);
    }

    /// Review 5, finding 2: under perspective the pointer reaches the
    /// content only where it is drawn, in front of the cut at the eye's
    /// plane — not wherever the inverse map lands inside it. The review's
    /// map, whose cut runs diagonally across what the composite covers.
    #[test]
    fn content_past_the_cut_at_the_eyes_plane_is_not_clickable() {
        use crate::transform::{Matrix3d, TransformList, TransformOrigin};
        use iced::widget::mouse_area;

        let h = Matrix3d::new([
            1e-4, 1e-4, 0.0, -1.0, //
            -1e-4, 1e-4, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ]);
        let cache = TextureCache::new();
        let build = || -> crate::Element<'_, Message> {
            cached(
                cache.clone(),
                mouse_area(shape().width(2.0).height(2.0).fill(Color::BLACK)).on_press(Message::Go),
            )
            .transform(TransformList::new().matrix_3d(h))
            .transform_origin(TransformOrigin::TOP_LEFT)
            .into()
        };
        // The content at the origin, drawn as its texture with two pixels
        // of padding.
        let flat = Transform::from(h).flatten();
        let content = Rectangle::new(Point::ORIGIN, Size::new(2.0, 2.0));
        let texture = content.expand(BLEED as f32);
        let inverse = flat.inverse().expect("invertible");
        let on_content = |p: Point| {
            inverse
                .map_point(p)
                .is_some_and(|local| content.shrink(0.25).contains(local))
        };
        let pixels =
            (2..98).flat_map(|y| (2..98).map(move |x| Point::new(x as f32 + 0.5, y as f32 + 0.5)));
        let shown = pixels
            .clone()
            .find(|p| on_content(*p) && flat.is_in_front(texture, *p))
            .expect("a pixel showing the content");
        let past = pixels
            .filter(|p| on_content(*p) && !flat.is_in_front(texture, *p))
            .find(|p| {
                // Well past the cut, not on its edge.
                [(-2.0, 0.0), (2.0, 0.0), (0.0, -2.0), (0.0, 2.0)]
                    .iter()
                    .all(|(dx, dy)| !flat.is_in_front(texture, Point::new(p.x + dx, p.y + dy)))
            })
            .expect("a pixel past the cut over the content");

        for (point, expected) in [(past, vec![]), (shown, vec![Message::Go])] {
            let mut harness = Harness::new(Size::new(100.0, 100.0), build());
            harness.frame(Instant::now());
            harness.click_at(point);
            assert_eq!(harness.into_messages(), expected, "{point:?}");
        }
    }

    const RED_: Color = Color::from_rgb(1.0, 0.0, 0.0);
    const BLUE_: Color = Color::from_rgb(0.0, 0.0, 1.0);

    fn block<'a, M: 'a>(size: f32, color: Color) -> crate::Element<'a, M> {
        shape().width(size).height(size).fill(color).into()
    }

    /// A parent layer: a blue 100×40 band, with a red 20×20 member layer
    /// laid out over its left end, moved right by `dx`.
    fn parent_and_member<'a>(
        outer: &TextureCache,
        inner: &TextureCache,
        dx: f32,
    ) -> crate::Element<'a, ()> {
        cached(
            outer.clone(),
            crate::stack![
                shape().width(100.0).height(40.0).fill(BLUE_),
                cached(inner.clone(), block::<()>(20.0, RED_)).translate(Vector::new(dx, 0.0)),
            ],
        )
        .into()
    }

    /// M3: a layer's texture holds its own plane only, so moving a member
    /// re-records neither texture; the member is drawn where it went.
    #[test]
    fn a_member_layer_moves_without_re_recording_anything() {
        let (outer, inner) = (TextureCache::new(), TextureCache::new());
        let mut harness = Harness::new(
            Size::new(120.0, 40.0),
            parent_and_member(&outer, &inner, 0.0),
        );
        let now = Instant::now();
        harness.frame(now);
        harness.frame(now);
        assert_eq!((outer.record_count(), inner.record_count()), (1, 1));
        let shot = harness.screenshot(1.0);
        assert_eq!(&shot.pixel(10, 10)[..3], &[255, 0, 0]);

        let mut harness = harness.rebuild(parent_and_member(&outer, &inner, 50.0));
        for _ in 0..3 {
            harness.frame(now);
        }
        assert_eq!(
            (outer.record_count(), inner.record_count()),
            (1, 1),
            "a move re-records nothing"
        );
        let shot = harness.screenshot(1.0);
        assert_eq!(&shot.pixel(60, 10)[..3], &[255, 0, 0], "the member moved");
        assert_eq!(
            &shot.pixel(10, 10)[..3],
            &[0, 0, 255],
            "the parent's plane shows"
        );
    }

    /// M3: membership lives in the layer tree, not in a recording: frame
    /// after frame with the parent's texture reused, the member is drawn.
    #[test]
    fn a_member_is_drawn_while_its_parents_texture_is_reused() {
        let (outer, inner) = (TextureCache::new(), TextureCache::new());
        let mut harness = Harness::new(
            Size::new(120.0, 40.0),
            parent_and_member(&outer, &inner, 30.0),
        );
        let now = Instant::now();
        for _ in 0..4 {
            harness.frame(now);
            let shot = harness.screenshot(1.0);
            assert_eq!(&shot.pixel(40, 10)[..3], &[255, 0, 0]);
        }
        assert_eq!(outer.record_count(), 1);
    }

    /// M3, a deliberate change of paint order: a member is composited after
    /// its parent's whole plane — CSS's order for a transformed box — so the
    /// parent's content drawn after it in the tree lies beneath it.
    #[test]
    fn a_member_is_drawn_over_its_parents_whole_plane() {
        let (outer, inner) = (TextureCache::new(), TextureCache::new());
        let view = cached(
            outer.clone(),
            crate::stack![
                cached(inner.clone(), block::<()>(40.0, RED_)),
                block::<()>(40.0, BLUE_),
            ],
        );
        let mut harness = Harness::new(Size::new(60.0, 60.0), view);
        harness.frame(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(&shot.pixel(20, 20)[..3], &[255, 0, 0]);
    }

    /// M3: a fading parent groups its members with its own plane in its
    /// surface; moving a member re-composites the surface but re-records
    /// neither texture, and the member shows faded with the parent.
    #[test]
    fn a_group_surface_is_re_composited_not_re_recorded() {
        let (outer, inner) = (TextureCache::new(), TextureCache::new());
        let view = |dx: f32| -> crate::Element<'_, ()> {
            cached(
                outer.clone(),
                crate::stack![
                    shape().width(100.0).height(40.0).fill(BLUE_),
                    cached(inner.clone(), block::<()>(20.0, RED_)).translate(Vector::new(dx, 0.0)),
                ],
            )
            .opacity(0.5)
            .into()
        };
        let mut harness = Harness::new(Size::new(120.0, 40.0), view(0.0));
        let now = Instant::now();
        harness.frame(now);
        let mut harness = harness.rebuild(view(50.0));
        for _ in 0..3 {
            harness.frame(now);
        }
        assert_eq!((outer.record_count(), inner.record_count()), (1, 1));
        let shot = harness.screenshot(1.0);
        let member = shot.pixel(60, 10);
        // Red at half opacity over white: one blend of the group, not red
        // over half-blue.
        assert!(
            member[0] > 250 && (120..136).contains(&member[1]),
            "{member:?}"
        );
        let plane = shot.pixel(10, 10);
        assert!(
            plane[2] > 250 && (120..136).contains(&plane[0]),
            "{plane:?}"
        );
    }

    /// M3: under a map iced cannot draw (a rotation), members are composited
    /// with the parent's plane through its surface: they turn with it.
    #[test]
    fn a_member_turns_with_its_parent() {
        use crate::transform::TransformList;
        let (outer, inner) = (TextureCache::new(), TextureCache::new());
        let view = cached(
            outer.clone(),
            crate::stack![
                shape().width(60.0).height(60.0).fill(BLUE_),
                crate::container(cached(inner.clone(), block::<()>(20.0, RED_)))
                    .padding(iced::Padding::default().left(40.0)),
            ],
        )
        .transform(TransformList::new().rotate(iced_core::Degrees(90.0)));
        let mut harness = Harness::new(Size::new(60.0, 60.0), view);
        harness.frame(Instant::now());
        let shot = harness.screenshot(1.0);
        // The member's top-right corner (40..60, 0..20) turns a quarter
        // clockwise about the centre to the bottom-right (40..60, 40..60).
        assert_eq!(&shot.pixel(50, 50)[..3], &[255, 0, 0]);
        assert_eq!(&shot.pixel(50, 10)[..3], &[0, 0, 255]);
    }

    /// A content stack sliding inside a layer only re-composites: the slide
    /// is a translation retained on each page's node, so no layer draws its
    /// content again once the pages are recorded.
    #[test]
    fn a_content_stack_slides_inside_a_layer_without_traversing_anything() {
        use iced::widget::text;
        use iced_animate::Motion;
        use std::time::Duration;

        let motion = Motion::new();
        let outer = TextureCache::new();
        let build = |current: usize| -> crate::Element<'_, ()> {
            let pages = crate::content_stack([text("first"), text("second")])
                .current(current)
                .motion(motion.clone())
                .width(200.0);
            motion.host(cached(outer.clone(), pages)).into()
        };
        let mut harness = Harness::new(Size::new(300.0, 100.0), build(0));
        let start = Instant::now();
        harness.frame(start);
        harness.frame(start);
        let mut harness = harness.rebuild(build(1));
        // The first frames of the slide record the pages that leave live
        // drawing; from then on nothing is drawn but composites.
        let mut frame = 0;
        for _ in 0..3 {
            frame += 1;
            harness.frame(start + Duration::from_millis(16 * frame));
        }
        let before = TRAVERSALS.with(Cell::get);
        for _ in 0..6 {
            frame += 1;
            harness.frame(start + Duration::from_millis(16 * frame));
        }
        assert_eq!(
            TRAVERSALS.with(Cell::get) - before,
            0,
            "content drawn during the slide"
        );
    }

    /// Red on the left half, blue on the right: 100 by 50 at the origin.
    fn halves<'a>() -> crate::Element<'a, Message> {
        row![
            shape()
                .width(50.0)
                .height(50.0)
                .fill(Color::from_rgb(1.0, 0.0, 0.0)),
            shape()
                .width(50.0)
                .height(50.0)
                .fill(Color::from_rgb(0.0, 0.0, 1.0)),
        ]
        .into()
    }

    const SQUARE: crate::Morph = crate::Morph {
        target: Rectangle {
            x: 150.0,
            y: 10.0,
            width: 20.0,
            height: 20.0,
        },
        radius: 0.0,
        target_radius: 0.0,
    };

    #[test]
    fn a_morph_at_rest_draws_the_content_where_it_is() {
        let cache = TextureCache::new();
        let mut harness = Harness::new(
            Size::new(200.0, 60.0),
            cached(cache.clone(), halves()).morph(1.0, SQUARE),
        );
        harness.frame(Instant::now());
        let shot = harness.screenshot(1.0);

        assert_eq!(&shot.pixel(20, 20)[..3], &[255, 0, 0]);
        assert_eq!(&shot.pixel(80, 20)[..3], &[0, 0, 255]);
        assert_eq!(&shot.pixel(160, 20)[..3], &[255, 255, 255]);
    }

    #[test]
    fn a_morphed_layer_covers_its_target_without_stretching() {
        let cache = TextureCache::new();
        let mut harness = Harness::new(
            Size::new(200.0, 60.0),
            cached(cache.clone(), halves()).morph(0.0, SQUARE),
        );
        harness.frame(Instant::now());
        let shot = harness.screenshot(1.0);

        // A square over 2:1 content: the height decides the scale, so the
        // middle half of the content fills it — red on its left, blue on
        // its right — and the outer quarters are cut away.
        assert_eq!(&shot.pixel(153, 20)[..3], &[255, 0, 0], "left of centre");
        assert_eq!(&shot.pixel(167, 20)[..3], &[0, 0, 255], "right of centre");
        assert_eq!(&shot.pixel(145, 20)[..3], &[255, 255, 255], "cut left");
        assert_eq!(&shot.pixel(175, 20)[..3], &[255, 255, 255], "cut right");
        assert_eq!(&shot.pixel(20, 20)[..3], &[255, 255, 255], "gone from home");
        assert_eq!(cache.record_count(), 1, "composited, not re-recorded");
    }

    #[test]
    fn a_morphed_layer_is_clicked_where_it_is_drawn() {
        let build = |cache: &TextureCache| -> crate::Element<'_, Message> {
            cached(
                cache.clone(),
                button("go").on_press(Message::Go).width(100.0).height(50.0),
            )
            .morph(0.0, SQUARE)
            .into()
        };

        let cache = TextureCache::new();
        let mut harness = Harness::new(Size::new(200.0, 60.0), build(&cache));
        harness.frame(Instant::now());
        harness.click_at(Point::new(20.0, 20.0));
        assert_eq!(harness.into_messages(), vec![], "not where it was laid out");

        let mut harness = Harness::new(Size::new(200.0, 60.0), build(&cache));
        harness.frame(Instant::now());
        harness.click_at(SQUARE.target.center());
        assert_eq!(
            harness.into_messages(),
            vec![Message::Go],
            "where it is drawn"
        );
    }

    #[test]
    fn a_dpi_change_re_records_once() {
        let cache = TextureCache::new();
        let mut harness = Harness::new(
            Size::new(100.0, 50.0),
            cached(cache.clone(), square::<()>(Color::BLACK)),
        );
        let now = Instant::now();
        harness.frame(now);
        harness.frame(now);
        assert_eq!(cache.record_count(), 1, "same scale: reused");

        // Presenting at 2x moves the renderer's scale factor for the next frame.
        let _ = harness.screenshot(2.0);
        harness.frame(now);
        assert_eq!(cache.record_count(), 2, "the scale changed: one re-record");
        harness.frame(now);
        assert_eq!(cache.record_count(), 2);
    }

    #[test]
    fn layout_only_snap_records_once_and_draws() {
        use crate::container;
        let cache = TextureCache::new();
        let red: crate::Element<'_, ()> = square(Color::from_rgb(1.0, 0.0, 0.0));
        let mut harness = Harness::new(
            Size::new(100.0, 60.0),
            container(cached(cache.clone(), red).pixel_snap(PixelSnap::LayoutOnly)).padding(10.3),
        );
        harness.redraw(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(cache.record_count(), 1);
        assert_eq!(&shot.pixel(30, 20)[..3], &[255, 0, 0]);
        assert_eq!(&shot.pixel(5, 5)[..3], &[255, 255, 255]);
        // The layout origin 10.3 is snapped to 10: the left edge column is
        // fully covered (a fractional composite would blend it) and nothing
        // spills onto column 9.
        assert_eq!(&shot.pixel(10, 20)[..3], &[255, 0, 0], "snapped edge");
        assert_eq!(&shot.pixel(9, 20)[..3], &[255, 255, 255]);
    }

    const RED: Color = Color::from_rgb(1.0, 0.0, 0.0);
    const BLUE: Color = Color::from_rgb(0.0, 0.0, 1.0);

    /// Runs `harness` for `frames` frames of 16 ms from `*clock`.
    fn run<M>(harness: &mut Harness<'_, M>, clock: &mut Instant, frames: usize) {
        for _ in 0..frames {
            *clock += std::time::Duration::from_millis(16);
            harness.frame(*clock);
        }
    }

    #[test]
    fn live_at_rest_draws_in_place_without_recording() {
        let cache = TextureCache::new();
        let content = row![
            space().width(10.0),
            cached(cache.clone(), square::<()>(RED)).live_at_rest(true)
        ];
        let mut harness = Harness::new(Size::new(100.0, 40.0), content);
        harness.frame(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(cache.record_count(), 0, "nothing was recorded at rest");
        assert_eq!(&shot.pixel(20, 10)[..3], &[255, 0, 0], "drawn in place");
        assert_eq!(&shot.pixel(5, 10)[..3], &[255, 255, 255]);
    }

    /// Drawn live there is no texture to cut: a rounded layer would come
    /// out square at rest and round again the moment it moved.
    #[test]
    fn live_at_rest_still_records_a_layer_with_corners() {
        let cache = TextureCache::new();
        let element: crate::Element<'_, ()> =
            cached(cache.clone(), shape().width(40.0).height(40.0).fill(RED))
                .border_radius(12.0)
                .live_at_rest(true)
                .into();
        let mut harness = Harness::new(Size::new(60.0, 60.0), element);
        harness.frame(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(cache.record_count(), 1, "recorded to be cut");
        assert_eq!(shot.pixel(0, 0), [255, 255, 255, 255], "the corner is cut");
        assert_eq!(&shot.pixel(20, 20)[..3], &[255, 0, 0]);
    }

    #[test]
    fn without_live_at_rest_a_resting_layer_still_records() {
        let cache = TextureCache::new();
        let mut harness = Harness::new(
            Size::new(100.0, 40.0),
            cached(cache.clone(), square::<()>(RED)),
        );
        harness.frame(Instant::now());
        assert_eq!(cache.record_count(), 1, "the default is unchanged");
    }

    /// Changed in M3: a genie is the member's own composite, so the layer
    /// around it never re-records while it runs.
    #[test]
    fn a_genie_inside_another_layer_never_re_records_the_outer() {
        use iced_animate::curves::SMOOTH;
        use iced_animate::{Motion, MotionKey};

        let motion = Motion::new();
        let outer = TextureCache::new();
        let inner = TextureCache::new();
        let progress = motion.enter(MotionKey::unique(), SMOOTH, 1.0_f32, 0.0);
        let root = motion.host(cached(
            outer.clone(),
            cached(inner.clone(), square::<()>(RED)).genie(progress.clone(), GenieShape::default()),
        ));
        let mut harness = Harness::new(Size::new(100.0, 40.0), root);
        let mut clock = Instant::now();
        run(&mut harness, &mut clock, 3);
        let early = outer.record_count();
        run(&mut harness, &mut clock, 300);
        assert!(!progress.is_animating(), "the genie has collapsed");
        assert_eq!(outer.record_count(), early, "the outer never re-records");
        let shot = harness.screenshot(1.0);
        assert_eq!(
            &shot.pixel(10, 10)[..3],
            &[255, 255, 255],
            "the collapsed genie is gone"
        );
    }

    #[test]
    fn live_at_rest_records_only_while_moving() {
        use iced_animate::curves::SMOOTH;
        use iced_animate::{Motion, MotionKey};

        let motion = Motion::new();
        let cache = TextureCache::new();
        let offset = motion.enter(
            MotionKey::unique(),
            SMOOTH,
            Vector::ZERO,
            Vector::new(30.0, 0.0),
        );
        let root = motion.host(
            cached(cache.clone(), square::<()>(RED))
                .translate(offset.clone())
                .live_at_rest(true),
        );
        let mut harness = Harness::new(Size::new(100.0, 40.0), root);
        let mut clock = Instant::now();
        run(&mut harness, &mut clock, 3);
        assert!(cache.record_count() > 0, "a moving layer is a texture");

        run(&mut harness, &mut clock, 300);
        assert!(!offset.is_animating(), "the slide has arrived");
        let settled = cache.record_count();
        run(&mut harness, &mut clock, 3);
        assert_eq!(cache.record_count(), settled, "at rest it draws live");
        let shot = harness.screenshot(1.0);
        assert_eq!(&shot.pixel(35, 10)[..3], &[255, 0, 0], "at its rest offset");
        assert_eq!(&shot.pixel(5, 10)[..3], &[255, 255, 255]);
    }

    #[test]
    fn a_layer_that_starts_moving_records_what_it_shows_now() {
        // One cache across two slides, the content changed in between while
        // it drew live: the second slide must not bring back the first
        // slide's picture.
        use iced_animate::curves::SMOOTH;
        use iced_animate::{Motion, MotionKey};

        let motion = Motion::new();
        let cache = TextureCache::new();
        let first = motion.enter(
            MotionKey::unique(),
            SMOOTH,
            Vector::new(30.0, 0.0),
            Vector::ZERO,
        );
        let build = |color: Color, offset: Anim<Vector>| -> crate::Element<'_, ()> {
            motion
                .host(
                    cached(cache.clone(), square::<()>(color))
                        .translate(offset)
                        .live_at_rest(true),
                )
                .into()
        };
        let mut harness = Harness::new(Size::new(100.0, 40.0), build(RED, first.clone()));
        let mut clock = Instant::now();
        run(&mut harness, &mut clock, 300);
        assert!(!first.is_animating(), "the first slide has arrived");

        // At rest the content changes, then a second slide starts.
        let mut harness = harness.rebuild(build(BLUE, first));
        run(&mut harness, &mut clock, 2);
        let second = motion.enter(
            MotionKey::unique(),
            SMOOTH,
            Vector::ZERO,
            Vector::new(30.0, 0.0),
        );
        let mut harness = harness.rebuild(build(BLUE, second.clone()));
        run(&mut harness, &mut clock, 2);
        assert!(second.is_animating(), "the second slide is under way");
        let shot = harness.screenshot(1.0);
        assert_eq!(&shot.pixel(20, 10)[..3], &[0, 0, 255], "the new content");
    }

    #[test]
    fn turning_live_at_rest_off_records_what_it_shows_now() {
        // One retained tree: recorded red, then drawn live while the content
        // turned blue, then live drawing switched off. Switching the option
        // off leaves live drawing too, so the red texture must not return.
        let cache = TextureCache::new();
        let build = |color: Color, live: bool| -> crate::Element<'_, ()> {
            cached(cache.clone(), square::<()>(color))
                .live_at_rest(live)
                .into()
        };
        let mut harness = Harness::new(Size::new(100.0, 40.0), build(RED, false));
        let mut clock = Instant::now();
        run(&mut harness, &mut clock, 2);
        assert_eq!(cache.record_count(), 1, "the red content is recorded");

        let mut harness = harness.rebuild(build(BLUE, true));
        run(&mut harness, &mut clock, 2);
        let mut harness = harness.rebuild(build(BLUE, false));
        run(&mut harness, &mut clock, 2);
        let shot = harness.screenshot(1.0);
        assert_eq!(&shot.pixel(10, 10)[..3], &[0, 0, 255], "the new content");
    }

    #[test]
    fn the_first_frame_is_at_rest_so_supersample_in_motion_records_once() {
        use crate::container;
        let cache = TextureCache::new();
        let mut harness = Harness::new(
            Size::new(100.0, 60.0),
            container(
                cached(cache.clone(), square::<()>(Color::BLACK)).supersample_in_motion(true),
            )
            .padding(10.3),
        );
        let now = Instant::now();
        harness.frame(now);
        harness.frame(now);
        assert_eq!(
            cache.record_count(),
            1,
            "no rest<->motion transition on the first frame"
        );
    }

    #[test]
    /// Changed with Pager on Layer: each page is a layer, a member of the
    /// layer around the pager, so a slide moves the pages without the
    /// enclosing texture being recorded again.
    fn a_nested_pager_slides_without_re_recording_its_ancestor() {
        use iced::widget::text;
        use iced_animate::Motion;
        use std::time::Duration;

        let motion = Motion::new();
        let outer = TextureCache::new();
        let build = |current: usize| -> crate::Element<'_, ()> {
            let pager = crate::pager([text("first"), text("second")])
                .current(current)
                .motion(motion.clone())
                .width(200.0);
            motion.host(cached(outer.clone(), pager)).into()
        };
        let mut harness = Harness::new(Size::new(300.0, 100.0), build(0));
        let start = Instant::now();
        harness.frame(start);
        harness.frame(start);
        assert_eq!(outer.record_count(), 1, "idle");

        let mut harness = harness.rebuild(build(1));
        let mut frame = 0;
        frame += 1;
        harness.frame(start + Duration::from_millis(16 * frame));
        let sliding = outer.record_count();
        for _ in 0..4 {
            frame += 1;
            harness.frame(start + Duration::from_millis(16 * frame));
            assert_eq!(
                outer.record_count(),
                sliding,
                "frame {frame}: the slide records nothing around it"
            );
        }
        // Let the slide arrive and the trailing frames settle.
        for _ in 0..300 {
            frame += 1;
            harness.frame(start + Duration::from_millis(16 * frame));
        }
        let settled = outer.record_count();
        for _ in 0..3 {
            frame += 1;
            harness.frame(start + Duration::from_millis(16 * frame));
        }
        assert_eq!(
            outer.record_count(),
            settled,
            "at rest the outer stops re-recording"
        );
    }

    #[test]
    fn oversized_content_is_drawn_under_its_translate() {
        // 17 000 logical px tall: too large for one texture on the software
        // backend, so it is recorded in tiles. The content is laid out at
        // x = 100 and translated by -100, so it is drawn from x = 0 to 100
        // and nothing to the right.
        let cache = TextureCache::new();
        let tall: crate::Element<'_, ()> = shape()
            .width(100.0)
            .height(17_000.0)
            .fill(Color::from_rgb(1.0, 0.0, 0.0))
            .into();
        let content = row![
            space().width(100.0),
            cached(cache.clone(), tall).translate(Vector::new(-100.0, 0.0))
        ];
        let root = scrollable(content).width(300.0).height(60.0);
        let mut harness = Harness::new(Size::new(300.0, 60.0), root);
        harness.redraw(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(cache.record_count(), 0, "no one texture was recorded");
        assert_eq!(&shot.pixel(50, 20)[..3], &[255, 0, 0], "translated left");
        assert_eq!(
            &shot.pixel(150, 20)[..3],
            &[255, 255, 255],
            "nothing at the layout position"
        );
    }

    #[test]
    fn oversized_content_stays_inside_the_parent_clip() {
        let cache = TextureCache::new();
        let wide: crate::Element<'_, ()> = shape()
            .width(17_000.0)
            .height(40.0)
            .fill(Color::from_rgb(1.0, 0.0, 0.0))
            .into();
        let content = row![space().width(100.0), cached(cache.clone(), wide)];
        // A 150 px wide clipping parent (a horizontal scrollable lets the
        // content overflow it): the tiles must not paint past it.
        let root = scrollable(content)
            .direction(scrollable::Direction::Horizontal(
                scrollable::Scrollbar::default(),
            ))
            .width(150.0)
            .height(60.0);
        let mut harness = Harness::new(Size::new(300.0, 60.0), root);
        harness.redraw(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(cache.record_count(), 0, "no one texture was recorded");
        assert_eq!(
            &shot.pixel(120, 20)[..3],
            &[255, 0, 0],
            "inside the parent clip"
        );
        assert_eq!(
            &shot.pixel(200, 20)[..3],
            &[255, 255, 255],
            "outside the parent clip"
        );
    }

    #[test]
    fn oversized_content_is_drawn_at_its_layout_position() {
        // 17 000 logical px exceeds the software backend's 16 384 px texture
        // limit, so the content is recorded in tiles, drawn at its layout
        // position.
        let cache = TextureCache::new();
        let wide: crate::Element<'_, ()> = shape()
            .width(17_000.0)
            .height(40.0)
            .fill(Color::from_rgb(1.0, 0.0, 0.0))
            .into();
        let content = row![space().width(100.0), cached(cache.clone(), wide)];
        let root = scrollable(content)
            .direction(scrollable::Direction::Horizontal(
                scrollable::Scrollbar::default(),
            ))
            .width(300.0)
            .height(60.0);
        let mut harness = Harness::new(Size::new(300.0, 60.0), root);
        harness.redraw(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(cache.record_count(), 0, "no one texture was recorded");
        assert_eq!(
            &shot.pixel(150, 20)[..3],
            &[255, 0, 0],
            "content starts at x = 100"
        );
        assert_eq!(
            &shot.pixel(50, 20)[..3],
            &[255, 255, 255],
            "nothing left of the layout origin"
        );
    }

    #[test]
    fn oversized_content_collapses_and_takes_clicks_where_it_is_drawn() {
        // Too large for a texture, the content is recorded in tiles and
        // warped as one layer. The software backend draws a genie as its
        // affine stand-in (it has no shader for the neck), and the pointer
        // follows the picture.
        let cache = TextureCache::new();
        let build = |progress: f32| -> crate::Element<'_, Message> {
            let wide = row![
                button("go").on_press(Message::Go),
                shape()
                    .width(17_000.0)
                    .height(40.0)
                    .fill(Color::from_rgb(1.0, 0.0, 0.0))
            ];
            let content = row![
                space().width(100.0),
                cached(cache.clone(), wide).genie(progress, GenieShape::default())
            ];
            scrollable(content)
                .direction(scrollable::Direction::Horizontal(
                    scrollable::Scrollbar::default(),
                ))
                .width(300.0)
                .height(60.0)
                .into()
        };

        let now = Instant::now();
        // Fully collapsed: nothing is drawn, and nothing is clickable.
        let mut harness = Harness::new(Size::new(300.0, 60.0), build(0.0));
        harness.frame(now);
        assert_eq!(cache.record_count(), 0, "no one texture was recorded");
        let shot = harness.screenshot(1.0);
        assert_eq!(&shot.pixel(250, 20)[..3], &[255, 255, 255], "gone");
        harness.click("go");
        assert_eq!(harness.into_messages(), vec![]);

        // Half way, scaled about the content's top-left corner at x = 100:
        // the red covers half the height it did, and the button is drawn
        // at half size from that corner, so its old centre is past its
        // picture while the picture's centre is the button's own.
        let mut harness = Harness::new(Size::new(300.0, 60.0), build(0.5));
        harness.frame(now);
        let mut find = iced_test::selector::Selector::find("go");
        harness.operate(&mut find);
        let iced_core::widget::operation::Outcome::Some(Some(target)) = find.finish() else {
            panic!("no button on screen")
        };
        let bounds = target.visible_bounds().expect("the text is visible");
        let shot = harness.screenshot(1.0);
        assert_eq!(&shot.pixel(250, 10)[..3], &[255, 0, 0], "half height");
        assert_eq!(&shot.pixel(250, 45)[..3], &[255, 255, 255], "not full");
        harness.click_at(Point::new(
            bounds.x + bounds.width * 0.9,
            bounds.y + bounds.height * 0.9,
        ));
        assert_eq!(harness.into_messages(), vec![]);

        let mut harness = Harness::new(Size::new(300.0, 60.0), build(0.5));
        harness.frame(now);
        harness.click_at(Point::new(
            100.0 + (bounds.center_x() - 100.0) * 0.5,
            bounds.center_y() * 0.5,
        ));
        assert_eq!(harness.into_messages(), vec![Message::Go]);
    }

    #[test]
    fn a_cached_inside_a_scrollable_renders_without_panicking() {
        use iced::widget::text;
        let cache = TextureCache::new();
        let tall: crate::Element<'_, ()> =
            column((0..40).map(|i| text(format!("row {i}")).into())).into();
        let mut harness = Harness::new(
            Size::new(200.0, 100.0),
            column![scrollable(cached(cache, tall)).height(50.0), text("below")],
        );
        harness.frame(Instant::now());
    }
}
