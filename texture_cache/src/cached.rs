//! [`Cached`]: rasterize a subtree once, composite it every frame.

use std::rc::Rc;

use std::cell::Cell;

use iced_animate::transform::{
    Affine, Homography, Matrix3d, Transform, TransformList, TransformOrigin, TransformPose,
};
use iced_animate::{Anim, Tier};
use iced_core::layout::{self, Layout};
use iced_core::widget::{Operation, Tree, Widget, tree};
use iced_core::{
    Clipboard, Element, Event, Length, Point, Rectangle, Shell, Size, Vector, border, mouse,
    overlay, renderer, window,
};

use crate::ancestors;
use crate::filter::FilterQuality;
use crate::geometry;
#[cfg(doc)]
use crate::morph::Morph;
use crate::morph::{MorphFrame, MorphPath};
use crate::reaction::{Activity, observe};
use crate::record::{Composite, Record, TextureRenderer};
use crate::renderer::Backend;
use crate::texture_cache::{TextureCache, TextureCacheId};
use crate::warp::{Genie, GenieShape, Warp};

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

/// The affine map content too large for a texture is drawn in place under
/// for `map`: `map` itself when affine, otherwise its affine approximation
/// over `bounds` (iced draws no perspective); `None` when even that is not
/// finite, part of the box being behind the eye.
fn stand_in(map: Homography, bounds: Rectangle) -> Option<Affine> {
    if let Some(affine) = map.to_affine() {
        return Some(affine);
    }
    let (affine, bound) = map.affine_approximation(bounds);
    bound.is_finite().then_some(affine)
}

/// Whether `corners` round anything at all.
fn has_corners(corners: border::Radius) -> bool {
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

/// Caches the rasterization of `content` in a [`TextureCache`] and
/// composites that texture, optionally transformed, on every frame.
///
/// `Cached` has no size of its own: it reports and lays out exactly as its
/// content does.
///
/// # When the texture is recorded
///
/// * the cache is new or was [`invalidated`](TextureCache::invalidate);
/// * the layout size or the window's scale factor changed;
/// * the [`supersample`](Self::supersample) factor changed, including the
///   1.5× step of [`supersample_in_motion`](Self::supersample_in_motion);
/// * the content reacted to an event and
///   [`auto_invalidate`](Self::auto_invalidate) is on (the default);
/// * a nested `Cached` inside the content was invalidated (its image is
///   baked into this texture).
///
/// # Hit-testing and overlays
///
/// Only the `cursor` handed to the content is mapped through
/// [`translate`](Self::translate), [`scale`](Self::scale) and
/// [`transform`](Self::transform) — through the inverse of the whole map, so
/// a rotated or skewed button is pressed where it is drawn; positions
/// carried *by events* (`CursorMoved`, touch) reach the content untransformed,
/// and so do the bounds seen by operations (`focus`, scroll-to). An overlay
/// (pick list menu, tooltip) of translated content opens where the image
/// is; iced's overlay API can only translate, so the overlay of *scaled*,
/// rotated or skewed content opens at the layout origin. A map that
/// collapses the content (a scale within `1e-4` of zero, a skew of 90°)
/// draws nothing and disables hit-testing (the cursor becomes
/// `Unavailable`).
///
/// # Z-order
///
/// Anything drawn *after* a `Cached` within the same parent layer renders
/// beneath the cached texture (iced's layer stack reopens the previous layer
/// after a clip; the same happens for `image`/`text` versus quads). Put
/// overlapping siblings in a `stack`, which gives every child its own layer.
///
/// # Limits
///
/// * The texture covers the **whole layout box**, not the visible part: a
///   `Cached` around a long list inside a `scrollable` records the entire
///   list.
/// * Content larger than the backend's texture limit (8192 px on wgpu's
///   default limits, 16 384 px on the software backend) is drawn directly
///   in place, with its clip and transform but **without** group opacity; a
///   warning is logged once per cache.
/// * Content outside the parent's clip, or with an opacity of zero, is
///   neither recorded nor composited.
/// * The scale factor used for recording lags one frame behind a DPI
///   change, so the first frames after one record twice.
/// * Paint-only animation *inside* the subtree is not detected (the engine
///   ticks outside it); call [`TextureCache::invalidate`] or animate on the
///   outside.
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
pub struct Cached<'a, Message, Theme = iced_core::Theme, Renderer = crate::Renderer>
where
    Renderer: renderer::Renderer + TextureRenderer,
{
    content: Element<'a, Message, Theme, Renderer>,
    cache: TextureCache,
    supersample: f32,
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
    pixel_snap: PixelSnap,
    supersample_in_motion: bool,
    /// `None` inherits the renderer's tier; see [`Cached::filter_quality`].
    filter: Option<FilterQuality>,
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
}

impl<Message, Theme, Renderer> std::fmt::Debug for Cached<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + TextureRenderer,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cached")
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
            .field("filter", &self.filter)
            .field("warp_shape", &self.warp_shape)
            .field("warp_progress", &self.warp_progress)
            .field("morph", &self.morph.is_some())
            .field("morph_progress", &self.morph_progress)
            .field("corners", &self.corners)
            .finish_non_exhaustive()
    }
}

/// Caches the rasterization of `content` under `cache`. See [`Cached`].
#[must_use]
pub fn cached<'a, Message, Theme, Renderer>(
    cache: TextureCache,
    content: impl Into<Element<'a, Message, Theme, Renderer>>,
) -> Cached<'a, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + TextureRenderer,
{
    Cached::new(cache, content)
}

impl<'a, Message, Theme, Renderer> Cached<'a, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + TextureRenderer,
{
    /// Caches the rasterization of `content` under `cache`.
    #[must_use]
    pub fn new(
        cache: TextureCache,
        content: impl Into<Element<'a, Message, Theme, Renderer>>,
    ) -> Self {
        Self {
            content: content.into(),
            cache,
            supersample: 1.0,
            translate: Anim::constant(Vector::ZERO),
            scale: Anim::constant(1.0),
            transform: Anim::constant(TransformList::new().into()),
            origin: Anim::constant(TransformOrigin::CENTRE),
            opacity: Anim::constant(1.0),
            auto_invalidate: true,
            live_at_rest: false,
            pixel_snap: PixelSnap::LayoutOnly,
            supersample_in_motion: false,
            filter: None,
            warp_shape: None,
            warp_progress: Anim::constant(1.0),
            morph: None,
            morph_progress: Anim::constant(1.0),
            corners: border::Radius::default(),
        }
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
        self.filter = Some(quality);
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
    /// Explicit [`TextureCache::invalidate`], size and scale changes and
    /// nested caches still do.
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
    /// drawing, so content that changed while live is never shown stale.
    #[must_use]
    pub fn live_at_rest(mut self, enabled: bool) -> Self {
        self.live_at_rest = enabled;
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
    /// over. An overlay of rotated or skewed content opens at the layout
    /// origin, since iced's overlay API can only translate. Content too
    /// large for a texture is drawn in place under the closest map iced can
    /// express (the same centre and area, unrotated), with a warning.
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

    /// Draws the content in place for [`Cached::live_at_rest`]: like the
    /// uncacheable fallback, in its own layer, so the z-order is the same as
    /// when composited. The transform is not snapped, so at rest the content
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
        let Some(clip) = geometry::composite_clip(bounds.expand(BLEED as f32), affine, viewport)
        else {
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
        let content_viewport = clip * transform.inverse();
        renderer.with_layer(clip, |r| {
            r.with_transformation(transform, |r| {
                self.content.as_widget().draw(
                    &tree.children[0],
                    r,
                    theme,
                    style,
                    layout,
                    cursor,
                    &content_viewport,
                );
            });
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
    /// nothing to snap there and composites with the single bilinear tap it
    /// shares with `Bilinear`, on both backends — unless the turn or skew
    /// moves nothing visibly across the content at `bounds`.
    fn composite_filter(
        &self,
        renderer: &Renderer,
        warp: Warp,
        transform: Affine,
        bounds: Rectangle,
    ) -> FilterQuality {
        let filter = self.filter.unwrap_or_else(|| renderer.filter_quality());

        let minifies = (warp.is_live() || self.is_morphing()) && !filter.snaps();
        let off_the_grid = filter.snaps()
            && !geometry::nearly_axis_aligned(transform, bounds, renderer.scale_factor());
        if minifies || off_the_grid {
            FilterQuality::Bilinear
        } else {
            filter
        }
    }

    /// Draws the content composited from its texture, recording it first if
    /// it is stale.
    #[allow(clippy::too_many_arguments)]
    fn draw_composited(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let state = tree.state.downcast_ref::<State>();
        let bounds = layout.bounds();
        let scale = renderer.scale_factor();

        // Fully transparent (or NaN) content has nothing to show: not worth
        // a record, nor the geometry below.
        let opacity = self.opacity.get();
        if opacity.is_nan() || opacity <= 0.0 {
            return;
        }
        let opacity = opacity.min(1.0);

        let warp = self.warp();

        let flat = self.flat_map(bounds, scale);
        let Some(user_transform) = flat.to_affine() else {
            self.draw_projective(
                tree, renderer, theme, style, layout, cursor, viewport, flat, opacity,
            );
            return;
        };
        // A collapsed map shows nothing and has no inverse to hit-test by.
        if user_transform.is_singular() {
            return;
        }

        let at_rest = state.at_rest;
        let filter = self.composite_filter(renderer, warp, user_transform, bounds);

        let supersample =
            geometry::record_supersample(self.supersample, self.supersample_in_motion, at_rest);
        // A widget that has never been through a redraw has no anchor yet;
        // where it is now is the best available answer, and it is a resting
        // position by definition.
        let layout_anchor = (self.pixel_snap == PixelSnap::LayoutOnly)
            .then(|| state.snap_anchor.unwrap_or_else(|| bounds.position()));
        let composite =
            geometry::composite_geometry(BLEED, bounds, scale, supersample, layout_anchor);

        let snap = geometry::snap_decision(
            filter,
            self.pixel_snap,
            self.scale.is_live()
                || self.transform.is_live()
                || warp.is_live()
                || self.is_morphing(),
            geometry::nearly_translation(user_transform, bounds, scale),
            at_rest,
        );
        // Snapping moves the texture origin onto the grid, which lands the
        // whole texel grid there only when the map keeps it axis-aligned.
        let transform = if snap && geometry::nearly_axis_aligned(user_transform, bounds, scale) {
            geometry::snap_transform(user_transform, composite.cache_bounds.position(), scale)
        } else {
            user_transform
        };

        // A morph is measured on the content as composited, so a snapped
        // layout origin moves its frame with the picture.
        let morph = self.morph_frame(composite.content_bounds);
        if morph.is_some_and(MorphFrame::is_empty) {
            return;
        }

        // Off-screen content has nowhere to show: not worth a record either.
        // A morph shows only its frame, wherever the content was laid out.
        let clip = match morph {
            Some(morph) => morph.clip(transform, viewport),
            None => geometry::composite_clip(composite.cache_bounds, transform, viewport),
        };
        // Content too large for a texture is drawn in place instead, under
        // the closest map iced can express — upright under a rotation or a
        // skew — and that picture may be on screen when the turned one is
        // not. Whether it is too large is only known once it is recorded,
        // so only what neither picture reaches is culled here. (A texture
        // that fits is then recorded and not drawn: once, while it stays
        // valid, and only where the two pictures differ.)
        let in_place = || InPlace::new(transform, morph, warp, bounds, &composite, viewport, scale);
        if clip.is_none() && in_place().is_none() {
            return;
        }

        let cursor = self.content_cursor(
            cursor,
            bounds,
            user_transform.into(),
            tree.state.downcast_ref::<State>(),
            renderer,
        );
        let record = self.record(tree, renderer, theme, style, layout, cursor, &composite);

        match (record, morph, clip) {
            (Record::Fresh | Record::Reused, _, None) => {}
            (Record::Fresh | Record::Reused, Some(morph), Some(clip)) => {
                renderer.draw_cached(
                    &self.cache,
                    composite.cache_bounds,
                    morph.crop,
                    clip,
                    Composite::new(filter)
                        .transform(transform * Affine::from(morph.transform()))
                        .opacity(opacity)
                        .corners(morph_corners(morph, transform, scale)),
                );
            }
            (Record::Fresh | Record::Reused, None, Some(clip)) => {
                renderer.draw_cached(
                    &self.cache,
                    composite.cache_bounds,
                    composite.content_bounds,
                    clip,
                    Composite::new(filter)
                        .transform(transform)
                        .opacity(opacity)
                        .corners(self.corners)
                        .warp(warp),
                );
            }
            (Record::Uncacheable, ..) => {
                if let Some(in_place) = in_place() {
                    self.draw_in_place(
                        state, in_place, tree, renderer, theme, style, layout, cursor,
                    );
                }
            }
        }
    }

    /// [`draw_composited`](Self::draw_composited) for content drawn through
    /// perspective: the placement's plane is projective, so nothing snaps
    /// and nothing is drawn live; the texture is resampled per pixel under
    /// the whole map, cut where it passes behind the eye.
    #[allow(clippy::too_many_arguments)]
    fn draw_projective(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        flat: Homography,
        opacity: f32,
    ) {
        let state = tree.state.downcast_ref::<State>();
        let bounds = layout.bounds();
        let scale = renderer.scale_factor();
        let warp = self.warp();

        // No grid lands on the device's under perspective: `Snap` takes the
        // single bilinear tap, as it does under a rotation.
        let filter = {
            let filter = self.filter.unwrap_or_else(|| renderer.filter_quality());
            let minifies = warp.is_live() || self.is_morphing();
            if filter.snaps() || minifies {
                FilterQuality::Bilinear
            } else {
                filter
            }
        };
        let composite = self.projective_geometry(state, bounds, scale);

        let morph = self.morph_frame(composite.content_bounds);
        if morph.is_some_and(MorphFrame::is_empty) {
            return;
        }
        let placement = self.placement(bounds).to_matrix();
        let (drawn_map, crop) = match morph {
            Some(morph) => (
                placement * Matrix3d::from(Affine::from(morph.transform())),
                morph.crop,
            ),
            None => (placement, composite.cache_bounds),
        };
        let clip = geometry::projective_clip(drawn_map.flatten(), crop, viewport);
        let in_place = || {
            let transform = stand_in(flat, bounds)?;
            InPlace::new(transform, morph, warp, bounds, &composite, viewport, scale)
        };
        if clip.is_none() && in_place().is_none() {
            return;
        }

        let cursor = self.content_cursor(cursor, bounds, flat, state, renderer);
        let record = self.record(tree, renderer, theme, style, layout, cursor, &composite);

        match (record, morph, clip) {
            (Record::Fresh | Record::Reused, _, None) => {}
            (Record::Fresh | Record::Reused, Some(morph), Some(clip)) => {
                // Off the axes the crop is left to the mask, as under a
                // rotation: a square frame is cut by a hair of a radius.
                let corners = morph.corners();
                let corners = if has_corners(corners) {
                    corners
                } else {
                    border::Radius::from(1e-3)
                };
                renderer.draw_cached(
                    &self.cache,
                    composite.cache_bounds,
                    morph.crop,
                    clip,
                    Composite::new(filter)
                        .transform(drawn_map)
                        .opacity(opacity)
                        .corners(corners),
                );
            }
            (Record::Fresh | Record::Reused, None, Some(clip)) => {
                renderer.draw_cached(
                    &self.cache,
                    composite.cache_bounds,
                    composite.content_bounds,
                    clip,
                    Composite::new(filter)
                        .transform(drawn_map)
                        .opacity(opacity)
                        .corners(self.corners)
                        .warp(warp),
                );
            }
            (Record::Uncacheable, ..) => {
                if let Some(in_place) = in_place() {
                    self.draw_in_place(
                        state, in_place, tree, renderer, theme, style, layout, cursor,
                    );
                }
            }
        }
    }

    /// Draws content too large for a texture in place, clipped to where
    /// that picture lands (the clip is opened in the enclosing layout
    /// space, outside the user transform, because iced's clip layers do not
    /// intersect with their parent). Group opacity cannot be applied
    /// without a texture, and neither can the genie: the software backend's
    /// affine approximation stands in, so the content still collapses and
    /// the pointer mapping agrees with what is drawn. A morph keeps its
    /// scale and its crop, square-cornered. The viewport is that clip in
    /// the content's space, so huge content still culls.
    #[allow(clippy::too_many_arguments)]
    fn draw_in_place(
        &self,
        state: &State,
        in_place: InPlace,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
    ) {
        let InPlace {
            transformation: transform,
            clip,
            upright,
        } = in_place;
        if upright && !state.warned_approximation.replace(true) {
            log::warn!(
                "{} is too large for a texture and is drawn in place, where its rotation \
                 or skew cannot be drawn; it is shown upright at the same centre and area",
                self.cache.id()
            );
        }
        let content_viewport = clip * transform.inverse();
        renderer.with_layer(clip, |r| {
            r.with_transformation(transform, |r| {
                self.content.as_widget().draw(
                    &tree.children[0],
                    r,
                    theme,
                    style,
                    layout,
                    cursor,
                    &content_viewport,
                );
            });
        });
    }

    /// Records the content into the texture if it is stale, at the place
    /// and scale `composite` gives it; see [`TextureRenderer::record`].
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
        let content = &self.content;
        let content_tree = &tree.children[0];
        // The content's layout origin lands `BLEED` texels into the texture,
        // whatever the texture is composited at: with `LayoutOnly` that is
        // the snapped origin, which displaces the image by the snap delta
        // (up to ½ device pixel) instead of resampling it. The viewport is
        // the texture's extent in the content's own space.
        let origin = Vector::new(BLEED as f32 - bounds.x, BLEED as f32 - bounds.y);
        let record_viewport = Rectangle {
            x: bounds.x - BLEED as f32,
            y: bounds.y - BLEED as f32,
            ..composite.cache_bounds
        };

        renderer.record(
            &self.cache,
            composite.physical,
            composite.texture_scale,
            |r| {
                // Texture space: `(0, 0)` is the (padded, possibly snapped) origin.
                r.with_translation(origin, |r| {
                    content.as_widget().draw(
                        content_tree,
                        r,
                        theme,
                        style,
                        layout,
                        cursor,
                        &record_viewport,
                    );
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
        geometry::effective_transform(
            self.translate.get(),
            self.scale.get(),
            &self.transform.get().resolve(bounds.size()),
            self.origin.get(),
            bounds,
        )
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
            self.supersample,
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
        let flat = self.placement(bounds).flatten();
        geometry::nearly_affine(flat, self.drawn_extent(bounds), scale)
            .map_or(flat, Homography::from)
    }

    /// Where, in the space `bounds` is laid out in, the placement is
    /// applied to anything drawn: the padded texture, and a morph's frame,
    /// which may reach far outside the layout box. A pixel more covers the
    /// layout snap, which moves the texture by up to half of one. Whether
    /// perspective may be drawn as an affine map is judged over all of it:
    /// judged over the layout box alone, a morph that grows the picture
    /// would be drawn unforeshortened where the box never reached.
    fn drawn_extent(&self, bounds: Rectangle) -> Rectangle {
        let padded = bounds.expand(BLEED as f32 + 1.0);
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
        // Content too large for a texture is drawn under the closest map
        // iced can express to the whole map, morph or warp included; the
        // pointer goes back through that same map, and lands on the content
        // only where the picture shows it: inside the morph's crop, or inside
        // the bounds a live warp collapses.
        if self.cache.is_uncacheable() {
            let morph = self.morph_frame(bounds);
            let warp = self.warp();
            let Some(transform) = stand_in(transform, bounds) else {
                return mouse::Cursor::Unavailable;
            };
            let Some(map) = InPlace::map(transform, morph, warp, bounds) else {
                return mouse::Cursor::Unavailable;
            };
            let Some(drawn) = geometry::closest_transformation(map, bounds) else {
                return mouse::Cursor::Unavailable;
            };
            let drawn = Affine::from(drawn);
            let shown = |point: Point| match morph {
                Some(morph) => morph.crop.contains(point),
                None => !warp.is_live() || bounds.contains(point),
            };
            return match geometry::map_cursor(cursor, drawn) {
                mouse::Cursor::Available(point) if shown(point) => mouse::Cursor::Available(point),
                mouse::Cursor::Levitating(point) if shown(point) => {
                    mouse::Cursor::Levitating(point)
                }
                _ => mouse::Cursor::Unavailable,
            };
        }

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

/// How content too large for a texture is drawn in place; see
/// [`InPlace::new`].
#[derive(Debug, Clone, Copy)]
struct InPlace {
    transformation: iced_core::Transformation,
    /// Where it lands, cut to the viewport.
    clip: Rectangle,
    /// Whether the map was a rotation or a skew, drawn upright instead.
    upright: bool,
}

impl InPlace {
    /// The whole map content too large for a texture stands in for:
    /// `transform` composed with the morph, or with the warp's affine
    /// stand-in. Drawing and the pointer both take the closest map iced can
    /// express to *this*, never `transform` approximated first and the rest
    /// composed after: under a rotation or a skew the two place the picture
    /// differently whenever the morph or the warp moves its centre. `None`
    /// once the warp has closed to nothing.
    fn map(
        transform: Affine,
        morph: Option<MorphFrame>,
        warp: Warp,
        bounds: Rectangle,
    ) -> Option<Affine> {
        Some(match morph {
            Some(morph) => transform * Affine::from(morph.transform()),
            None => transform * Affine::from(warp.affine_transform(bounds)?),
        })
    }

    /// How content too large for a texture is drawn in place: under the
    /// closest map iced can express to [`map`](Self::map), and clipped to
    /// where that lands in `viewport`. iced's transformations only
    /// translate and scale uniformly, so a rotation or a skew is drawn
    /// upright, with the same centre and area. `None` once the warp has
    /// closed to nothing, or when the picture misses `viewport`.
    fn new(
        transform: Affine,
        morph: Option<MorphFrame>,
        warp: Warp,
        bounds: Rectangle,
        composite: &geometry::CompositeGeometry,
        viewport: &Rectangle,
        scale: f32,
    ) -> Option<Self> {
        let map = Self::map(transform, morph, warp, bounds)?;
        let drawn = morph.map_or(composite.cache_bounds, |morph| morph.crop);
        // No finite stand-in, or none that lands anywhere finite, draws
        // nothing: see `closest_transformation`.
        let transformation = geometry::closest_transformation(map, bounds)?;
        let landed = Affine::from(transformation).bounds_of(drawn);
        if !geometry::is_finite(landed) {
            return None;
        }
        let clip = landed.intersection(viewport)?;

        Some(Self {
            transformation,
            clip,
            upright: geometry::expressible(map, bounds, scale).is_none(),
        })
    }
}

#[derive(Debug)]
struct State {
    cache_id: TextureCacheId,
    activity: Activity,
    /// The child's `mouse::Interaction` on the previous frame. A change means
    /// its cursor-dependent appearance changed, even when it was the layer
    /// that moved, not the cursor, so the cache must be re-recorded.
    last_interaction: mouse::Interaction,
    /// The effective transform seen on the previous `RedrawRequested`.
    last_transform: Option<Homography>,
    /// The layout bounds seen on the previous `RedrawRequested`.
    ///
    /// A `Cached` with no animation of its own can still be moving: an
    /// ancestor may be animating the space it is laid out in, the way a card
    /// re-centres its header as the page stack below it interpolates its
    /// height. Comparing bounds between frames is how it finds out — the
    /// same question `Shape` asks, for the same reason.
    last_bounds: Option<Rectangle>,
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
    /// Whether the warning that content too large for a texture is drawn
    /// unrotated has been logged. Once per widget.
    warned_approximation: Cell<bool>,
}

impl State {
    fn new(cache_id: TextureCacheId) -> Self {
        Self {
            cache_id,
            activity: Activity::default(),
            last_interaction: mouse::Interaction::None,
            last_transform: None,
            last_bounds: None,
            snap_anchor: None,
            at_rest: false,
            propagated_generation: 0,
            last_composite: None,
            live: true,
            warned_approximation: Cell::new(false),
        }
    }
}

impl<Message, Theme, Renderer> Widget<Message, Theme, Renderer>
    for Cached<'_, Message, Theme, Renderer>
where
    Renderer: renderer::Renderer + TextureRenderer,
{
    fn tag(&self) -> tree::Tag {
        tree::Tag::of::<State>()
    }

    fn state(&self) -> tree::State {
        tree::State::new(State::new(self.cache.id()))
    }

    fn children(&self) -> Vec<Tree> {
        vec![Tree::new(&self.content)]
    }

    fn diff(&self, tree: &mut Tree) {
        if tree.state.downcast_ref::<State>().cache_id != self.cache.id() {
            tree.state = self.state();
        }
        tree.diff_children(std::slice::from_ref(&self.content));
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
        self.content
            .as_widget_mut()
            .layout(&mut tree.children[0], renderer, limits)
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        self.content
            .as_widget_mut()
            .operate(&mut tree.children[0], layout, renderer, operation);
    }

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
        let user_transform = self.flat_map(bounds, renderer.scale_factor());
        let cursor = self.content_cursor(
            cursor,
            bounds,
            user_transform,
            tree.state.downcast_ref::<State>(),
            renderer,
        );

        let redraw_now = match event {
            Event::Window(window::Event::RedrawRequested(now)) => Some(*now),
            _ => None,
        };

        let Tree {
            state, children, ..
        } = tree;
        let state = state.downcast_mut::<State>();
        let content_tree = &mut children[0];

        if redraw_now.is_some() {
            // Rest is decided once per frame, here, so a second `draw` of the
            // same frame cannot flip the snap decision.
            // The first observed frame counts as rest: nothing has moved yet,
            // so it must not pay a supersample-in-motion record.
            state.at_rest = !self.is_moving()
                && state
                    .last_transform
                    .is_none_or(|last| last == user_transform)
                && state.last_bounds.is_none_or(|last| last == bounds);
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
            let live = self.draws_live(bounds, renderer.scale_factor());
            if state.live && !live {
                self.cache.invalidate();
            }
            state.live = live;
        }

        let mut local_messages = Vec::new();
        let mut local = Shell::new(&mut local_messages);

        ancestors::with_ancestor(&self.cache, || {
            self.content.as_widget_mut().update(
                content_tree,
                event,
                layout,
                cursor,
                renderer,
                clipboard,
                &mut local,
                viewport,
            );
        });

        if self.auto_invalidate {
            // A cursor-driven appearance change the child applies silently on
            // `RedrawRequested` (a moving layer crossing the cursor over/off
            // an interactive child): `mouse_interaction` flips at the boundary.
            // The walk is skipped while the cursor is away and the previous
            // frame already showed no interaction: nothing can have changed.
            let worth_checking = redraw_now.is_some()
                && (cursor.is_over(bounds) || state.last_interaction != mouse::Interaction::None);
            let interaction_changed = worth_checking && {
                let interaction = self.content.as_widget().mouse_interaction(
                    content_tree,
                    layout,
                    cursor,
                    viewport,
                    renderer,
                );
                let changed = state.last_interaction != interaction;
                state.last_interaction = interaction;
                changed
            };

            if observe(&local, redraw_now, interaction_changed, &mut state.activity) {
                self.cache.invalidate();
            }
        }

        // Our texture is baked into every ancestor's: tell them once per
        // invalidation, not once per event while we are hidden.
        let _ = ancestors::propagate(&self.cache, &mut state.propagated_generation);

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
                ancestors::invalidate_ancestors();
            }
            state.last_composite = Some(composite);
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
        let cursor = self.content_cursor(
            cursor,
            bounds,
            self.flat_map(bounds, renderer.scale_factor()),
            tree.state.downcast_ref::<State>(),
            renderer,
        );

        self.content.as_widget().mouse_interaction(
            &tree.children[0],
            layout,
            cursor,
            viewport,
            renderer,
        )
    }

    fn overlay<'b>(
        &'b mut self,
        tree: &'b mut Tree,
        layout: Layout<'b>,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
    ) -> Option<overlay::Element<'b, Message, Theme, Renderer>> {
        // An overlay of translated content opens where the image is; iced's
        // overlay API can only translate, so scaled, rotated or skewed
        // content keeps the layout origin.
        let (bounds, scale) = (layout.bounds(), renderer.scale_factor());
        let translation = match self.affine(bounds, scale) {
            Some(transform) if geometry::nearly_translation(transform, bounds, scale) => {
                translation + transform.translation()
            }
            _ => translation,
        };

        self.content.as_widget_mut().overlay(
            &mut tree.children[0],
            layout,
            renderer,
            viewport,
            translation,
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
        if self.draws_live(layout.bounds(), renderer.scale_factor()) {
            self.draw_live(tree, renderer, theme, style, layout, cursor, viewport);
        } else {
            self.leave_live(tree.state.downcast_ref::<State>());
            self.draw_composited(tree, renderer, theme, style, layout, cursor, viewport);
        }
    }
}

impl<'a, Message, Theme, Renderer> From<Cached<'a, Message, Theme, Renderer>>
    for Element<'a, Message, Theme, Renderer>
where
    Message: 'a,
    Theme: 'a,
    Renderer: renderer::Renderer + TextureRenderer + 'a,
{
    fn from(cached: Cached<'a, Message, Theme, Renderer>) -> Self {
        Element::new(cached)
    }
}

// The harness is software-only (see `test_support`).
#[cfg(all(test, feature = "tiny-skia"))]
mod tests {
    use super::*;
    use crate::test_support::Harness;
    use iced::widget::{button, column, row, scrollable, space};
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

    #[test]
    fn an_inner_cache_invalidation_reaches_its_ancestors() {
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
        // reaches the outer on the next event.
        inner.invalidate();
        harness.redraw(now);
        assert!(
            outer.is_invalidated(),
            "explicit inner invalidate reaches the outer"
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
        use iced::widget::container;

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
        use iced::widget::container;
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

    #[test]
    fn a_genie_inside_another_cache_re_records_the_outer_until_it_settles() {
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
        run(&mut harness, &mut clock, 3);
        assert!(outer.record_count() > early, "the outer follows the genie");

        run(&mut harness, &mut clock, 300);
        assert!(!progress.is_animating(), "the genie has collapsed");
        let settled = outer.record_count();
        run(&mut harness, &mut clock, 3);
        assert_eq!(
            outer.record_count(),
            settled,
            "at rest the outer stops re-recording"
        );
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
        use iced::widget::container;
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
    fn a_nested_pager_re_records_its_ancestor_while_sliding_and_stops_after() {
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
        let mut previous = outer.record_count();
        for _ in 0..4 {
            frame += 1;
            harness.frame(start + Duration::from_millis(16 * frame));
            let count = outer.record_count();
            assert!(
                count > previous,
                "frame {frame}: the outer follows the slide"
            );
            previous = count;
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
    fn uncacheable_content_is_drawn_under_its_translate() {
        // 17 000 logical px tall: uncacheable on the software backend. The
        // content is laid out at x = 100 and translated by -100, so it is
        // drawn from x = 0 to 100 and nothing to the right.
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
        assert_eq!(cache.record_count(), 0, "nothing was recorded");
        assert_eq!(&shot.pixel(50, 20)[..3], &[255, 0, 0], "translated left");
        assert_eq!(
            &shot.pixel(150, 20)[..3],
            &[255, 255, 255],
            "nothing at the layout position"
        );
    }

    #[test]
    fn uncacheable_content_stays_inside_the_parent_clip() {
        let cache = TextureCache::new();
        let wide: crate::Element<'_, ()> = shape()
            .width(17_000.0)
            .height(40.0)
            .fill(Color::from_rgb(1.0, 0.0, 0.0))
            .into();
        let content = row![space().width(100.0), cached(cache.clone(), wide)];
        // A 150 px wide clipping parent (a horizontal scrollable lets the
        // content overflow it): the fallback must not paint past it.
        let root = scrollable(content)
            .direction(scrollable::Direction::Horizontal(
                scrollable::Scrollbar::default(),
            ))
            .width(150.0)
            .height(60.0);
        let mut harness = Harness::new(Size::new(300.0, 60.0), root);
        harness.redraw(Instant::now());
        let shot = harness.screenshot(1.0);
        assert_eq!(cache.record_count(), 0, "nothing was recorded");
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
    fn uncacheable_content_is_drawn_in_place() {
        // 17 000 logical px exceeds the software backend's 16 384 px texture
        // limit, so the renderer refuses to cache it and the widget must draw
        // it itself, at its layout position.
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
        assert_eq!(cache.record_count(), 0, "nothing was recorded");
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
    fn uncacheable_content_collapses_and_takes_clicks_where_it_is_drawn() {
        // Too large for a texture, the content is drawn in place and no
        // shader can warp it: the affine approximation stands in, and the
        // pointer follows it rather than the genie the shader would draw.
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
        assert_eq!(cache.record_count(), 0, "nothing was recorded");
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
