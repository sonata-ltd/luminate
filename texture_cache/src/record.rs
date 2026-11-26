//! Render-to-texture: the [`TextureRenderer`] trait and the per-backend
//! cache stores behind it.
//!
//! On wgpu a cache is a GPU texture recorded by a pooled nested
//! `iced_wgpu::Renderer` and composited as a textured quad (see
//! `composite.rs`); on `tiny_skia` it is a pixmap recorded by a pooled nested
//! `iced_tiny_skia::Renderer` and composited through iced's image pipeline.
//! Both are implemented entirely with iced's public API; iced itself is
//! unmodified.
//!
//! A store is owned by the compositor (or by a headless renderer) and shared
//! by `Arc` with every renderer it creates. A record pops a nested renderer
//! from the store's pool, rasterizes the closure into the cache's texture and
//! pushes the renderer back; a nested record (a `Cached` inside a `Cached`)
//! pops a second one, so the pool holds one renderer per nesting depth and
//! nothing per cache except the texture itself.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard, PoisonError, Weak};

use iced_animate::transform::{Affine as TransformAffine, Homography, Transform};
use iced_core::{Rectangle, Size, border};

use crate::filter::FilterQuality;
use crate::renderer::Backend;
use crate::texture_cache::{Inner, TextureCache, TextureCacheId as Id};
use crate::warp::Warp;

/// Outcome of [`TextureRenderer::record`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use = "Uncacheable content must be drawn another way"]
pub enum Record {
    /// The closure ran and the texture now holds its output.
    Fresh,
    /// The existing texture is still valid; the closure did not run.
    Reused,
    /// The request exceeds the backend's limits (see
    /// [`TextureRenderer::record`]): nothing was recorded and the closure
    /// did not run. The caller draws its content another way: a
    /// [`Layer`](crate::Layer) asks [`TextureRenderer::fits`] first and
    /// records content this large in tiles.
    Uncacheable,
}

/// How a pane of frosted glass is blurred.
///
/// Grouped rather than passed as loose scalars because they answer one
/// question — *what blur* — while the rest of
/// [`draw_frosted`](TextureRenderer::draw_frosted)'s arguments answer
/// *where* and *how opaque*. That keeps the argument count down and gives
/// the group a name; it buys no room to grow, since callers build this
/// with a struct literal and a new field is a breaking change wherever it
/// is added.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frost {
    /// The sigma of the equivalent Gaussian, in **logical** pixels. Both
    /// backends calibrate their own kernel to it, so the same radius looks
    /// the same on wgpu and on `tiny_skia`. Zero, negative and non-finite
    /// values draw nothing.
    pub radius: f32,
    /// The power of two in `1..=8` the blur is computed and stored at.
    /// `0` derives one from the radius; anything else is rounded to the
    /// nearest power of two and clamped.
    pub downscale: u32,
    /// Corners of the pane itself, in **logical** pixels. Zero is a
    /// rectangle.
    ///
    /// Named apart from `radius` above because the two are different
    /// quantities: that one is how far the blur reaches, this one is the
    /// shape it is cut to. It shapes the glass, not the backdrop behind it —
    /// a blur spreads outwards, so an opaque source under a rounded pane
    /// would otherwise bleed past the rounding with nothing to clip it back.
    pub corners: border::Radius,
}

/// How a cached texture is painted into its place.
///
/// Grouped for the same reason as [`Frost`]: these answer *how* the texture
/// is drawn — under which map, how opaque, through which kernel, cut to
/// which corners, warped how — while the rest of
/// [`draw_cached`](TextureRenderer::draw_cached) answers *which* texture
/// and *where it was laid out*.
///
/// Built with [`Composite::new`] and the unprefixed setters; the struct is
/// `#[non_exhaustive]`, so a field added later is not a breaking change.
///
/// ```
/// use iced_texture_cache::transform::{Affine, Transform};
/// use iced_texture_cache::{Composite, FilterQuality};
/// use iced_core::Degrees;
///
/// let composite = Composite::new(FilterQuality::Bilinear)
///     .transform(Affine::with_rotation(Degrees(15.0)))
///     .opacity(0.8)
///     .corners(12.0);
/// assert_eq!(composite.opacity, 0.8);
/// ```
///
/// `Clone`, not `Copy`: it may carry a clip luminate applies between a
/// layer and its members, which has no fixed clip-complexity limit, as
/// immutable shared data (cloning shares it rather than copying it).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Composite {
    /// The map from the space the texture's `bounds` are given in to the
    /// renderer's current space: any 2D affine map, rotations, skews and
    /// mirrors included. The identity draws the texture where it was laid
    /// out.
    ///
    /// Both backends resample the texture under the whole map, and both
    /// anti-alias the quad's edges across one device pixel. A map that
    /// collapses the plane draws nothing.
    pub transform: Transform,
    /// Group opacity, clamped to `0.0..=1.0` by the implementation; `NaN`
    /// or `<= 0` draws nothing.
    pub opacity: f32,
    /// The reconstruction kernel for a sub-pixel composite. It only affects
    /// the composite, never the recorded texture, so switching it does not
    /// invalidate a cache. [`FilterQuality::Snap`] expects the transform to
    /// have been snapped by the caller (`Cached` and `Pager` do); the
    /// backends do not re-snap it, and under a rotation or a skew, where no
    /// snap lands on the grid, they composite it with one bilinear tap.
    pub filter: FilterQuality,
    /// Corners of the **content** rectangle, in **logical** pixels. Zero is
    /// a rectangle. They are cut on the content, inside the padding around
    /// it, and scaled down together when two on one side would overlap.
    ///
    /// Nothing in iced rounds this for us: `iced_tiny_skia` never reads
    /// `image::Image::border_radius`, and this crate's own wgpu composite
    /// draws an unmasked quad. Changing it never re-records a texture — it
    /// is a property of the composite, not of the recording. Both backends
    /// ramp the cut across one device pixel, under any transform.
    ///
    /// A warp keeps the same corners at the same radius, in screen pixels,
    /// however far it squeezes the content (wgpu only: the software
    /// backend's affine stand-in scales the corners with it).
    pub corners: border::Radius,
    /// The non-affine warp applied to the texture; [`Warp::None`] draws it
    /// as recorded. See [`Cached::genie`](crate::Cached::genie).
    pub warp: Warp,
    /// The clip luminate applies between a layer and its members, in the
    /// renderer's current space; see `clip.rs`. `None` clips nothing beyond
    /// `draw_cached`'s own rectangle.
    pub(crate) clip: Option<crate::clip::ClipPolygon>,
    /// For one tile of a layer recorded in tiles: the part of `bounds` this
    /// composite owns, half-open, and the whole layer's rectangle, both in
    /// the same space as `bounds`. A device pixel is drawn by the tile whose
    /// owned part the point it shows (through the warp, if any) falls in, so
    /// tiles meet without a gap, an overlap or a seam whatever the map; the
    /// rest of `bounds` is the tile's sampling gutter. The quad's edge ramps
    /// on the whole layer's edges, as the layer's own would. Third, the
    /// layer's texels per logical pixel: its tiles lie on one texel grid.
    pub(crate) owned: Option<([f32; 4], Rectangle, f32)>,
    /// For a group's surface: the shape the group paints (its extent and
    /// what its members paint past it, cut by their explicit clips), in the
    /// same space as `bounds`. It replaces the quad's edge ramp, and the
    /// texture is read past the layer's grid as it was recorded there, so
    /// how far the texture reaches and where its tiles meet decide nothing
    /// a pixel shows. See [`Cut`](crate::geometry::Cut).
    pub(crate) cut: Option<crate::geometry::Cut>,
}

impl Composite {
    /// Opaque, square, unwarped and untransformed: the texture painted
    /// exactly as it was recorded, through `filter`.
    #[must_use]
    pub const fn new(filter: FilterQuality) -> Self {
        Self {
            transform: Transform::IDENTITY,
            opacity: 1.0,
            filter,
            corners: border::Radius {
                top_left: 0.0,
                top_right: 0.0,
                bottom_right: 0.0,
                bottom_left: 0.0,
            },
            warp: Warp::None,
            clip: None,
            owned: None,
            cut: None,
        }
    }

    /// Cuts the composite to the shape a group paints; see the field.
    #[must_use]
    pub(crate) fn cut(mut self, cut: Option<crate::geometry::Cut>) -> Self {
        self.cut = cut;
        self
    }

    /// Draws only the part of `bounds` the composite owns; see the field.
    #[must_use]
    pub(crate) fn owned(mut self, owned: Option<([f32; 4], Rectangle, f32)>) -> Self {
        self.owned = owned;
        self
    }

    /// Clips the composite to `clip`, in the renderer's current space.
    #[must_use]
    pub(crate) fn clip(mut self, clip: Option<crate::clip::ClipPolygon>) -> Self {
        self.clip = clip;
        self
    }

    /// Sets the [`transform`](Self::transform).
    #[must_use]
    pub fn transform(mut self, transform: impl Into<Transform>) -> Self {
        self.transform = transform.into();
        self
    }

    /// Sets the [`opacity`](Self::opacity).
    #[must_use]
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    /// Sets the [`filter`](Self::filter).
    #[must_use]
    pub fn filter(mut self, filter: FilterQuality) -> Self {
        self.filter = filter;
        self
    }

    /// Sets the [`corners`](Self::corners).
    #[must_use]
    pub fn corners(mut self, corners: impl Into<border::Radius>) -> Self {
        self.corners = corners.into();
        self
    }

    /// Sets the [`warp`](Self::warp).
    #[must_use]
    pub fn warp(mut self, warp: impl Into<Warp>) -> Self {
        self.warp = warp.into();
        self
    }
}

/// Render-to-texture operations of a renderer.
///
/// Implemented by [`Renderer`](crate::Renderer). The trait is public so
/// widget code can be generic over it. A third-party renderer can implement
/// it too, each method documents what it must guarantee, and
/// [`TextureCache::take_invalidated`] / [`TextureCache::note_record`] are
/// public so it can keep the same invalidation semantics, but it must
/// report one of this crate's [`Backend`] variants: `Backend` names only
/// wgpu and `tiny_skia` today and is `#[non_exhaustive]` so a variant for
/// other backends can be added later.
///
/// Before 1.0 this trait is extended in minor versions when a new widget
/// needs a new render-to-texture operation — [`draw_frosted`](Self::draw_frosted)
/// arrived this way. That is a breaking change for a third-party
/// implementor (a new required method), even though it is additive for
/// every caller that only uses the trait generically.
pub trait TextureRenderer: iced_core::Renderer {
    /// The active backend.
    #[must_use]
    fn backend(&self) -> Backend;

    /// The scale factor this renderer records at.
    ///
    /// After [`begin_frame`](Self::begin_frame) it is that frame's target
    /// scale. Otherwise it is the scale of the last frame presented or
    /// captured (1.0 before that): in a window, a frame drawn before a
    /// scale change is drawn at the previous scale and is not presented
    /// (see [`begin_frame`](Self::begin_frame)). Inside a record it is the
    /// texture's own scale.
    #[must_use]
    fn scale_factor(&self) -> f32;

    /// Begins a frame for `target`: establishes the conditions every draw
    /// of the frame depends on. The renderer adopts the target's scale —
    /// [`scale_factor`](Self::scale_factor), at which widgets record their
    /// textures and every raster is placed — and is reset to the target's
    /// logical bounds, which bound what a raster computes. Whatever was
    /// drawn since the last frame boundary is discarded with the previous
    /// frame: call it before drawing, never midway.
    ///
    /// The frame ends exactly once, at its present or capture, where the
    /// target is checked: a capture with
    /// [`screenshot_frame`](Self::screenshot_frame) for another target, or
    /// a present or `Headless::screenshot` of another size or scale, is a
    /// [`FrameError::TargetMismatch`](crate::FrameError::TargetMismatch):
    /// nothing is presented or captured, and the renderer adopts the
    /// requested scale for the next frame. A later `reset` (iced's
    /// `UserInterface::draw` resets to its own bounds) keeps the target.
    ///
    /// A frame not begun is drawn at the scale of the last frame presented
    /// or captured, and is checked against it the same way
    /// ([`FrameError::ScaleMismatch`](crate::FrameError::ScaleMismatch)).
    /// A window presents through that path, since iced tells the renderer
    /// the window's scale only at the present: a frame drawn before a scale
    /// change is not presented (the present reports the surface outdated,
    /// and iced redraws at once at the adopted scale). Headless callers
    /// that draw the renderer directly must begin each frame they capture.
    ///
    /// # Errors
    ///
    /// [`FrameError::InsideRecord`](crate::FrameError::InsideRecord) inside
    /// a record, which draws at its texture's scale: nothing changes.
    fn begin_frame(&mut self, target: crate::FrameTarget) -> Result<(), crate::FrameError>;

    /// Ends the frame begun with [`begin_frame`](Self::begin_frame) and
    /// captures it: RGBA of `target`'s physical pixels over `background`.
    ///
    /// # Errors
    ///
    /// [`FrameError::NotBegun`](crate::FrameError::NotBegun) when no frame
    /// was begun (nothing ends: the drawing waits for a later boundary),
    /// [`FrameError::TargetMismatch`](crate::FrameError::TargetMismatch)
    /// when it was begun for another target (the frame ends, uncaptured,
    /// and the renderer adopts `target`'s scale), and
    /// [`FrameError::InsideRecord`](crate::FrameError::InsideRecord)
    /// inside a record. Never an image of a frame drawn for another target.
    fn screenshot_frame(
        &mut self,
        target: crate::FrameTarget,
        background: iced_core::Color,
    ) -> Result<Vec<u8>, crate::FrameError>;

    /// The reconstruction tier in force on this renderer: the app-wide
    /// [`set_filter_quality`](crate::set_filter_quality) override if one is
    /// set, otherwise the tier chosen for the backend (the graphics adapter
    /// on wgpu, [`FilterQuality::Bilinear`] on the software backend).
    ///
    /// A widget that sets its own tier passes that to
    /// [`draw_cached`](Self::draw_cached) instead of this one; it still reads
    /// this value to keep the snap decision and the composite in agreement.
    #[must_use]
    fn filter_quality(&self) -> FilterQuality;

    /// Rasterizes `f` into the texture of `cache` at `size` physical pixels
    /// if the cache is new, invalidated, or its size or scale changed;
    /// otherwise the existing texture is kept and `f` does not run.
    ///
    /// Inside `f`, coordinates are logical pixels (`size / scale_factor`)
    /// with `(0, 0)` at the texture's top-left. Zero dimensions are clamped
    /// to one pixel. This never draws into `self`: when `size` exceeds the
    /// backend's limits (the device's `max_texture_dimension_2d` on wgpu;
    /// 16 384 px per side and 256 MiB on `tiny_skia`) the result is
    /// [`Record::Uncacheable`], `f` does not run, any stale texture is
    /// dropped and a warning is logged once per cache. Never panics.
    ///
    /// Consumes the cache's invalidation flag in every case.
    fn record(
        &mut self,
        cache: &TextureCache,
        size: Size<u32>,
        scale_factor: f32,
        f: impl FnOnce(&mut Self),
    ) -> Record;

    /// Composites the texture of `cache` into `bounds` under
    /// `composite.transform`, clipped to `clip`.
    ///
    /// `bounds` is in the space before the transform; `clip` is in the
    /// current (untransformed) space and is applied first, as a clip layer, because
    /// iced's clip layers do not intersect with their parent: a composite
    /// that overhangs an enclosing clip (a `scrollable`, say) would
    /// otherwise escape it. No-op if the cache was never recorded or is
    /// uncacheable.
    ///
    /// `content` is the content's own rectangle, in the same space as
    /// `bounds`, where `bounds` may carry padding recorded around it. The
    /// [`Composite`]'s corners round it and its warp collapses into one of
    /// its corners, not the texture's. Without padding, pass `bounds`.
    ///
    /// `composite` says how the texture is painted — under which transform
    /// among the rest; see [`Composite`] for what each field does and what
    /// it costs.
    fn draw_cached(
        &mut self,
        cache: &TextureCache,
        bounds: Rectangle,
        content: Rectangle,
        clip: Rectangle,
        composite: Composite,
    );

    /// Composites a blurred copy of the texture of `source` into `bounds`
    /// under `transform`, clipped to `clip`.
    ///
    /// The pane reads what lies **under it**: each of its pixels shows the
    /// point of the source drawn there, found through the inverse of the
    /// map the source was last composited under — rotated, skewed or
    /// mirrored as it was drawn — not the source stretched across the pane.
    /// The pane itself may be turned, skewed or mirrored by `transform` in
    /// the same way; its edges and its [`Frost::corners`] are cut in its own
    /// frame and anti-aliased across one device pixel, and it draws only
    /// where it and the source overlap. Nothing is recorded — `source` is
    /// written by somebody else's [`Cached`](crate::Cached), and this only
    /// reads it, which is why the "one handle per widget" rule is not
    /// broken.
    ///
    /// `frost` is the blur applied (see [`Frost`]). `opacity` is clamped to
    /// `0.0..=1.0`; `NaN` or `<= 0` draws nothing.
    ///
    /// The blur is computed lazily, once per source rasterisation: moving,
    /// resizing, fading or clipping the pane costs no blur, only an integer
    /// comparison and the composite itself. Reconstruction is always
    /// [`FilterQuality::Bilinear`], whatever the app's tier — sharpening
    /// what was just deliberately blurred would ring on flat gradients and
    /// cost nine taps instead of one.
    ///
    /// Draws nothing if `source` was never recorded, is
    /// [`Uncacheable`](Record::Uncacheable), or does not lie under the
    /// pane. If `source` is drawn *after* this pane within the same frame,
    /// the pane shows the previous frame's texture; that is documented
    /// behaviour, not a bug — fixing it would need a two-phase draw of the
    /// whole tree.
    fn draw_frosted(
        &mut self,
        source: &TextureCache,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    );

    /// Runs `f` with every primitive dropped (`enabled == false`) or drawn
    /// again (`true`); the innermost call wins, and the setting ends with
    /// `f`. Layers and transformations still apply while primitives are
    /// dropped, and [`record`](Self::record) still records: its own nested
    /// renderer draws.
    ///
    /// A [`Layer`](crate::Layer) traverses its content this way, after
    /// compositing its own plane, so that the layers inside reach the
    /// renderer at their turn in paint order without the content they sit
    /// in being drawn twice. A third-party renderer must drop every
    /// primitive — quads, text, images, meshes, composites, panes — while
    /// disabled.
    fn with_primitives(&mut self, enabled: bool, f: impl FnOnce(&mut Self));

    /// Records that the flattened picture of `cache` — a
    /// [`Layer`](crate::Layer)'s own plane and the layers composited with
    /// it — is the texture of `surface`, or of `cache` itself when `None`,
    /// and returns whether a pane of glass ([`draw_frosted`](Self::draw_frosted))
    /// read `cache` lately. A pane of glass over `cache` reads its flattened
    /// picture.
    ///
    /// A layer with members calls this as it composites: told that it is
    /// read, it composites its members into its surface, so that the glass
    /// sees them.
    fn note_flattened(&mut self, cache: &TextureCache, surface: Option<&TextureCache>) -> bool;

    /// The translations and scales inherited from ancestors, composed: where
    /// the renderer's current space lies in the space it draws into.
    #[must_use]
    fn transformation(&self) -> iced_core::Transformation;

    /// How many clip layers are open: a mark for [`clip_since`](Self::clip_since).
    #[must_use]
    fn clip_depth(&self) -> usize;

    /// The intersection of the clip layers opened since `depth` was taken
    /// with [`clip_depth`](Self::clip_depth), in the space the renderer draws
    /// into (the current transformation applied); `None` when none was.
    /// A layer measures with it the clips between itself and a member.
    #[must_use]
    fn clip_since(&self, depth: usize) -> Option<Rectangle>;

    /// Whether a clip layer whose provenance the renderer does not know —
    /// one opened by `with_layer` itself, rather than through
    /// [`with_stacking_layer`](Self::with_stacking_layer) or
    /// [`with_reported_layer`](Self::with_reported_layer) — is open since
    /// `depth`. A culled traversal (see [`report`](crate::report)) that
    /// finds one between a layer and a member falls back to a full one. The
    /// default says yes: a renderer that keeps no provenance knows nothing.
    #[must_use]
    fn raw_clips_since(&self, depth: usize) -> bool {
        let _ = depth;
        true
    }

    /// Opens a clip layer over `bounds` that a reporting widget opened (see
    /// [`report::clip`](crate::report::clip)): drawn as `with_layer` draws
    /// it, but a [`Layer`](crate::Layer)'s members are cut by `semantic`,
    /// the clip the widget opens when its content is traversed in full —
    /// never by the narrower one a culled traversal's viewport makes. The
    /// default opens a plain layer.
    fn with_reported_layer(
        &mut self,
        bounds: Rectangle,
        semantic: Rectangle,
        f: impl FnOnce(&mut Self),
    ) where
        Self: Sized,
    {
        let _ = semantic;
        self.with_layer(bounds, f);
    }

    /// Draws a 3D rendering context: `planes`, in the current space, in the
    /// exact order [`scene::order`](iced_animate::transform::scene::order)
    /// gives them — intersecting planes cut along the line where they meet,
    /// hidden backs and whatever is behind the eye left out — clipped to
    /// `clip`.
    ///
    /// Every edge inside the context is resolved by four coverage samples
    /// per pixel at the standard 4× positions, with a GPU rasteriser's
    /// top-left rule; each piece is shaded once per pixel through its
    /// plane's inverse map, translucent planes blend back to front per
    /// sample, and rounded corners are cut analytically. A plane whose
    /// texture was never recorded draws nothing.
    fn draw_context(&mut self, planes: &[crate::ContextPlane], clip: Rectangle);

    /// Writes `source` halved `levels` times — 2×2 area averages in linear
    /// light, premultiplied (`reduce.rs`), the same bytes on every backend;
    /// `0` copies it — into `target` at texel `offset` (which may be
    /// negative), clipped to `target`; `target` is made a transparent
    /// texture of `size` texels at `scale_factor` first if it is not one
    /// already. With `gate`, writes nothing unless the last
    /// [`hash_area`](Self::hash_area) of that slot found a change (on wgpu,
    /// where it is decided on the GPU; the software backend decides before
    /// it is asked). `false` if `source` has no texture.
    #[allow(clippy::too_many_arguments)]
    fn reduce(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
        gate: Option<&TextureCache>,
    ) -> bool;

    /// Hashes `source`'s texture (`hash.rs`) and compares the hash with the
    /// one last kept for `slot`, keeping the new one: whether a re-drawn area
    /// of content changed. `Some` when the answer is known now (the
    /// software backend); `None` when it is left on the GPU (wgpu), where a
    /// [`reduce`](Self::reduce) gated on `slot` writes only if it changed and
    /// the answer is read back later, without waiting.
    fn hash_area(&mut self, source: &TextureCache, slot: &TextureCache) -> Option<bool>;

    /// Notes that `cache`'s texture is a window of a larger texel grid — a
    /// glass input cut from a tiled layer: `[x, y, width, height]`, its
    /// first texel's offset in the grid and the grid's size, in full
    /// resolution texels; `None` for a texture that is all of what it is
    /// placed over. A pane of glass then reads it in the grid's texels, as
    /// a tile is read, so every input of the layer computes the same
    /// weights for the same point (see `draw_frosted_tiled`). Its placement
    /// ([`note_placed`](Self::note_placed)) is then the grid's.
    fn note_window(&mut self, cache: &TextureCache, window: Option<[f32; 4]>);

    /// The texture this renderer records into and its size, while it is a
    /// recording's: what its drawing's coordinates are relative to.
    fn recording(&self) -> Option<(crate::TextureCacheId, Size<u32>)>;

    /// Where the texture of `cache` was last placed on screen: the map from
    /// its normalised coordinates (`0..1` across it) to device pixels,
    /// through every texture it was composited into. `None` if it never was.
    fn placement_of(&self, cache: crate::TextureCacheId) -> Option<Homography>;

    /// Notes that `cache`'s texture is placed over `bounds` under
    /// `transform`, in the current space, as compositing it would, without
    /// drawing it: where a pane of glass finds what it reads.
    fn note_placed(
        &mut self,
        cache: &TextureCache,
        bounds: Rectangle,
        transform: iced_animate::transform::Transform,
    );

    /// Whether a texture of `size` physical pixels fits this backend; a
    /// [`record`](Self::record) of a larger one is
    /// [`Uncacheable`](Record::Uncacheable).
    #[must_use]
    fn fits(&self, size: Size<u32>) -> bool;

    /// Whether the store holds a texture for `cache` now: `false` once an
    /// evictable texture was freed (see [`set_evictable`](Self::set_evictable)),
    /// so that what keeps the handle records it again before reading it.
    /// The default, for a renderer that frees nothing, is `true`.
    #[must_use]
    fn holds(&self, cache: &TextureCache) -> bool {
        let _ = cache;
        true
    }

    /// Whether `cache`'s texture is freed once a whole frame passes in
    /// which nothing recorded, composited or read it — for a layer whose
    /// way of drawing does not keep that texture (drawn live, or in tiles).
    /// Every handle to `cache` stays valid: with no texture held, it
    /// records again when next drawn. The default frees nothing.
    fn set_evictable(&mut self, cache: &TextureCache, evictable: bool) {
        let _ = (cache, evictable);
    }

    /// Opens a layer that only stacks what `f` draws over what was drawn
    /// before — as [`Stack`](crate::Stack) does for each child after the
    /// first — rather than clipping it. Drawn as `with_layer` draws it; but
    /// where a [`Layer`](crate::Layer)'s members are cut by the clips
    /// opened between it and them, a stacking layer is not one of them.
    /// Every other layer is a clip. The default opens a plain layer.
    fn with_stacking_layer(&mut self, bounds: Rectangle, f: impl FnOnce(&mut Self))
    where
        Self: Sized,
    {
        self.with_layer(bounds, f);
    }

    /// Frame boundaries so far (presents and screenshots): what tells one
    /// frame from the next. The default never moves.
    fn frame(&self) -> u64 {
        0
    }

    /// Runs `f`, keeping what it draws in a [`DisplayList`](crate::DisplayList)
    /// instead of drawing it: every call, layers and transformations
    /// included, in order. Records made inside `f` still record. A
    /// [`Layer`](crate::Layer) keeps its content this way, to draw it again
    /// — live, or into the tiles of content too large for one texture —
    /// without visiting the widget.
    fn capture(&mut self, f: impl FnOnce(&mut Self)) -> crate::DisplayList;

    /// Draws `list` again, as captured, in the current space. Returns
    /// whether it could: `false` for a list another backend captured, or
    /// one holding a call that could not be kept (a text editor's buffer, a
    /// canvas's geometry), which then draws nothing.
    fn replay(&mut self, list: &crate::DisplayList) -> bool;
}

/// Software textures are capped per side and in bytes: rasterizing more
/// than this per record is a mistake, and `tiny_skia::Pixmap::new` aborts
/// the process on allocation failure rather than returning `None`.
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) const CPU_MAX_DIMENSION: u32 = 16_384;

/// 256 MiB of RGBA8. The cap counts the scratch pixmap only; the
/// straight-alpha copy behind the `image::Handle` and the clip mask roughly
/// double the real footprint of a cache at the limit.
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) const CPU_MAX_BYTES: u64 = 256 * 1024 * 1024;

/// Whether both sides of `size` are within `max_dimension`.
pub(crate) fn fits(size: Size<u32>, max_dimension: u32) -> bool {
    size.width <= max_dimension && size.height <= max_dimension
}

/// Whether a software texture of `size` is allowed (see [`CPU_MAX_DIMENSION`]
/// and [`CPU_MAX_BYTES`]).
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) fn fits_cpu(size: Size<u32>) -> bool {
    fits(size, CPU_MAX_DIMENSION)
        && u64::from(size.width) * u64::from(size.height) * 4 <= CPU_MAX_BYTES
}

/// Zero dimensions are clamped to one pixel.
pub(crate) fn clamp_size(size: Size<u32>) -> Size<u32> {
    Size::new(size.width.max(1), size.height.max(1))
}

/// Pure decision: must the texture be (re)recorded?
pub(crate) fn needs_record(
    existing: Option<(Size<u32>, f32)>,
    size: Size<u32>,
    scale_factor: f32,
    invalidated: bool,
) -> bool {
    match existing {
        None => true,
        Some((existing_size, existing_scale)) => {
            invalidated || existing_size != size || existing_scale != scale_factor
        }
    }
}

/// Clamps a group opacity to `0.0..=1.0`; `None` (draw nothing) for `NaN`
/// or non-positive values.
pub(crate) fn normalize_opacity(opacity: f32) -> Option<f32> {
    (opacity > 0.0).then_some(opacity.min(1.0))
}

/// What a store knows about one cache.
enum Entry<T> {
    Recorded(T),
    /// The last request exceeded the backend's limits and the warning has
    /// been logged. Replaced when a size fits again.
    Uncacheable {
        liveness: Weak<Inner>,
    },
}

/// The placement of a texture that has never been composited: it collapses
/// the texture to a point, so no pane of glass finds anything under it.
const UNPLACED: Homography = Homography::new([0.0; 9]);

/// What a pane of glass needs to know about the texture it reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Source {
    /// Epoch of the last rasterisation. A derived blur texture compares
    /// this against its own to decide whether it is still current.
    epoch: u64,
    /// Where that texture was last composited: the map from its own
    /// normalised coordinates (`0..1` across it) to the screen, rotated,
    /// skewed, mirrored or seen through perspective as it was drawn.
    /// [`UNPLACED`] until the first composite.
    pub(crate) placement: Homography,
    /// Its size in physical pixels — the buffer the blur chain runs over.
    size: Size<u32>,
    /// The scale it was recorded at: the device scale times the widget's
    /// supersample, not the window's scale. A blur radius is stated in
    /// logical pixels and applied to *this* texture, so this is the number
    /// it has to be converted with.
    scale: f32,
}

/// A glass input's window of its grid, alive while its cache is: see
/// [`TextureRenderer::note_window`].
type Window = (Weak<Inner>, [f32; 4]);

/// The window of `id`, in texels of its blurred derivative at `downscale`:
/// the offset and the grid's size divided by it, the size rounded up as the
/// derivative's own is (`Blur::target_size`), so a grid of one texture and
/// its windows read the same texels.
fn derived_window(
    windows: &Mutex<HashMap<Id, Window>>,
    id: Id,
    downscale: u32,
) -> Option<[f32; 4]> {
    let [x, y, width, height] = windows
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&id)?
        .1;
    let d = downscale.max(1) as f32;
    Some([
        x / d,
        y / d,
        (width / d).ceil().max(1.0),
        (height / d).ceil().max(1.0),
    ])
}

/// A backend's recorded texture.
trait Texture {
    fn liveness(&self) -> &Weak<Inner>;
    /// Size and scale of the last record.
    fn recorded(&self) -> (Size<u32>, f32);
    /// Everything a pane of glass over this texture reads: see [`Source`].
    // Both backends' `frosted` reach this through `Entries::source`, and
    // `lib.rs` refuses a build with neither backend, so there is a caller
    // in every configuration that compiles.
    fn source(&self) -> Source;
    /// Adopts a new screen placement after a composite: see
    /// [`Source::placement`].
    fn note_composited(&mut self, placement: Homography);
}

impl<T: Texture> Entry<T> {
    fn liveness(&self) -> &Weak<Inner> {
        match self {
            Entry::Recorded(texture) => texture.liveness(),
            Entry::Uncacheable { liveness } => liveness,
        }
    }
}

/// The backend-independent half of a store: entries by cache id.
struct Entries<T> {
    map: Mutex<HashMap<Id, Entry<T>>>,
    /// The frame each texture was last recorded, composited or read in
    /// (see [`Entries::touch`]), and the frame now: what
    /// [`Entries::release_idle`] goes by.
    used: Mutex<HashMap<Id, u64>>,
    frame: std::sync::atomic::AtomicU64,
    /// Textures no way of drawing needs kept (see
    /// [`Entries::set_evictable`]): freed once a frame passes unused.
    evictable: Mutex<std::collections::HashSet<Id>>,
    nesting: Mutex<Nesting>,
    /// Panes of glass over a layer read its flattened picture — its own
    /// plane and its members — which a layer with members keeps in its
    /// surface: the cache read instead of each key, and for each read key the
    /// frames since it was last read.
    flattened: Mutex<Flattened>,
}

/// See [`Entries::flattened`].
#[derive(Debug, Default)]
struct Flattened {
    surfaces: HashMap<Id, Id>,
    read: HashMap<Id, u32>,
}

/// How many frame boundaries a pane of glass's read keeps a layer's
/// flattened picture up to date for.
const FLATTENED_FRAMES: u32 = 2;

/// A texture composited into another one's recording: the size it was drawn
/// at, and how that drawn rectangle (origin at its corner) maps into the
/// space of the texture it was drawn into — rotated, skewed or mirrored as
/// it was drawn.
#[derive(Debug, Clone, Copy)]
struct Nested {
    id: Id,
    size: Size,
    to_parent: Homography,
}

/// Which textures were composited into which recording.
///
/// Inside a recording a composite is noted in the recording texture's own
/// coordinates, not the screen's. When that texture is itself composited,
/// what was drawn into it is placed again through the outer composite, so a
/// pane of glass on screen finds a source baked into another texture where
/// it really is.
#[derive(Default)]
struct Nesting {
    /// The composites noted by each recording now running, innermost last.
    recording: Vec<Vec<Nested>>,
    /// The composites drawn into each recorded texture.
    children: HashMap<Id, Vec<Nested>>,
}

/// Ends a recording frame of [`Entries::begin_record`], also on unwind.
struct Recording<'a, T: Texture> {
    entries: &'a Entries<T>,
    id: Id,
}

impl<T: Texture> Recording<'_, T> {
    /// The recording completed: its texture now holds what it noted.
    fn finish(self) {
        let mut nesting = self.entries.nesting();
        let children = nesting.recording.pop().unwrap_or_default();
        let _ = nesting.children.insert(self.id, children);
        drop(nesting);
        std::mem::forget(self);
    }
}

impl<T: Texture> Drop for Recording<'_, T> {
    fn drop(&mut self) {
        let _ = self.entries.nesting().recording.pop();
    }
}

impl<T: Texture> Entries<T> {
    fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            used: Mutex::new(HashMap::new()),
            frame: std::sync::atomic::AtomicU64::new(0),
            evictable: Mutex::new(std::collections::HashSet::new()),
            nesting: Mutex::new(Nesting::default()),
            flattened: Mutex::new(Flattened::default()),
        }
    }

    fn flattened(&self) -> MutexGuard<'_, Flattened> {
        self.flattened
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Records that the flattened picture of `id` is `surface` (`None`: its
    /// own texture), and returns whether a pane of glass read `id` lately.
    fn note_flattened(&self, id: Id, surface: Option<Id>) -> bool {
        let mut flattened = self.flattened();
        match surface {
            Some(surface) => {
                let _ = flattened.surfaces.insert(id, surface);
            }
            None => {
                let _ = flattened.surfaces.remove(&id);
            }
        }
        flattened.read.contains_key(&id)
    }

    /// The texture a pane of glass over `id` reads, noting the read.
    fn read_flattened(&self, id: Id) -> Id {
        let mut flattened = self.flattened();
        let _ = flattened.read.insert(id, 0);
        flattened.surfaces.get(&id).copied().unwrap_or(id)
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<Id, Entry<T>>> {
        self.map.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Notes that the texture of `id` is used this frame: recorded,
    /// composited, or read (by glass, a context, a reduction).
    fn touch(&self, id: Id) {
        let frame = self.frame.load(Ordering::Relaxed);
        let _ = self
            .used
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id, frame);
    }

    /// Whether the texture of `id` may be freed when idle: its layer's way
    /// of drawing does not keep it (drawn live, or in tiles). Checked at
    /// every frame boundary, drawn or not — a page out of view included.
    fn set_evictable(&self, id: Id, evictable: bool) {
        let mut set = self
            .evictable
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if evictable {
            let _ = set.insert(id);
        } else {
            let _ = set.remove(&id);
        }
    }

    /// Frees the texture of `id` if it was not used last frame nor so far
    /// in this one; returns whether it did. The cache's handles stay
    /// valid: with no texture held, it records again when next drawn.
    fn release_idle(&self, id: Id) -> bool {
        let frame = self.frame.load(Ordering::Relaxed);
        let idle = self
            .used
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .is_none_or(|used| used + 1 < frame);
        if !idle {
            return false;
        }
        // Lock order: nesting, then entries, as in `note_composited`.
        let mut nesting = self.nesting();
        let mut map = self.lock();
        if map.remove(&id).is_none() {
            return false;
        }
        let _ = nesting.children.remove(&id);
        drop((nesting, map));
        let _ = self
            .used
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&id);
        let _ = self.flattened().surfaces.remove(&id);
        true
    }

    fn nesting(&self) -> MutexGuard<'_, Nesting> {
        self.nesting.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts collecting the composites drawn into the texture of `id`;
    /// [`Recording::finish`] stores them once the recording completes.
    fn begin_record(&self, id: Id) -> Recording<'_, T> {
        self.touch(id);
        self.nesting().recording.push(Vec::new());
        Recording { entries: self, id }
    }

    /// Drops the entries of caches whose last [`TextureCache`] handle died.
    fn trim(&self) {
        // Lock order: nesting, then entries, as in `note_composited`.
        let mut nesting = self.nesting();
        let mut map = self.lock();
        map.retain(|_, entry| entry.liveness().strong_count() > 0);
        nesting.children.retain(|id, _| map.contains_key(id));
        let live: std::collections::HashSet<Id> = map.keys().copied().collect();
        drop((nesting, map));
        let _ = self.frame.fetch_add(1, Ordering::Relaxed);
        self.used
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|id, _| live.contains(id));
        let evictable: Vec<Id> = {
            let mut set = self
                .evictable
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            set.retain(|id| live.contains(id));
            set.iter().copied().collect()
        };
        for id in evictable {
            let _ = self.release_idle(id);
        }
        let mut flattened = self.flattened();
        flattened.read.retain(|_, frames| {
            *frames += 1;
            *frames <= FLATTENED_FRAMES
        });
        // A layer's mapping goes with its texture: a key nothing records any
        // more, or a surface that is gone, is dropped. A key never recorded
        // is kept only while it is being read.
        let Flattened { surfaces, read } = &mut *flattened;
        surfaces.retain(|key, surface| {
            (live.contains(key) || read.contains_key(key)) && live.contains(surface)
        });
    }

    /// Size and scale of the last record of `id`; `None` if it was never
    /// recorded or is uncacheable.
    fn recorded(map: &HashMap<Id, Entry<T>>, id: Id) -> Option<(Size<u32>, f32)> {
        match map.get(&id)? {
            Entry::Recorded(texture) => Some(texture.recorded()),
            Entry::Uncacheable { .. } => None,
        }
    }

    /// What a pane of glass over `id` reads (see [`Source`]); `None` if it
    /// was never recorded or is uncacheable.
    // See `Texture::source`: each backend's `frosted` calls this directly,
    // rather than through a per-store wrapper.
    fn source(&self, id: Id) -> Option<Source> {
        self.touch(id);
        match self.lock().get(&id)? {
            Entry::Recorded(texture) => Some(texture.source()),
            Entry::Uncacheable { .. } => None,
        }
    }

    /// Records where `id` was last composited: `bounds` in the drawing
    /// renderer's coordinates, which `transform` maps to its target (the
    /// screen, or the texture being recorded). A no-op for an unknown or
    /// uncacheable cache: a composite of one draws nothing anyway.
    ///
    /// Whatever was composited into the texture of `id` is placed again
    /// through this composite; see [`Nesting`].
    fn note_composited(&self, id: Id, bounds: Rectangle, transform: Homography) {
        self.touch(id);
        let nested = Nested {
            id,
            size: bounds.size(),
            to_parent: transform
                * Homography::from(TransformAffine::with_translation(iced_core::Vector::new(
                    bounds.x, bounds.y,
                ))),
        };

        let mut nesting = self.nesting();
        if let Some(frame) = nesting.recording.last_mut() {
            frame.push(nested);
        }

        let mut map = self.lock();
        place(&mut map, &nesting.children, nested, &mut Vec::new());
    }

    /// Records that `cache` cannot be cached at `size` (any stale texture is
    /// dropped) and logs once per cache.
    fn mark_uncacheable(&self, cache: &TextureCache, size: Size<u32>, limit: fmt::Arguments<'_>) {
        let mut map = self.lock();

        if !matches!(map.get(&cache.id()), Some(Entry::Uncacheable { .. })) {
            log::warn!(
                "{} at {}x{} px exceeds the {limit}; it is not recorded",
                cache.id(),
                size.width,
                size.height
            );
        }

        let _ = map.insert(
            cache.id(),
            Entry::Uncacheable {
                liveness: cache.liveness(),
            },
        );
    }

    #[cfg(all(test, feature = "tiny-skia"))]
    fn len(&self) -> usize {
        self.lock().len()
    }
}

/// Source of rasterisation epochs. A derived blur texture remembers the
/// epoch it was built from and compares it against the source's: one
/// integer comparison per frame, and nothing is re-blurred until the source
/// is re-recorded. Kept here rather than on [`TextureCache`] because
/// [`TextureCache::record_count`] is documented as diagnostics and should
/// not become part of the contract for this.
static NEXT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The next rasterisation epoch.
pub(crate) fn next_epoch() -> u64 {
    NEXT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Nested renderers, one per nesting depth, reused across records.
struct Pool<R>(Mutex<Vec<R>>);

impl<R> Pool<R> {
    fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// Pops a renderer, creating one only when the pool is empty (once per
    /// nesting level).
    fn take(&self, create: impl FnOnce() -> R) -> R {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_else(create)
    }

    fn return_renderer(&self, renderer: R) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(renderer);
    }

    #[cfg(all(test, feature = "tiny-skia"))]
    fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).len()
    }
}

/// Places `nested` and, through it, everything recorded into its texture.
///
/// A texture's own space spans its recorded logical size, which the
/// composite may stretch into a differently sized rectangle, so its children
/// are scaled by drawn size over recorded size. `path` holds the textures
/// being placed above this one: a relation left over from an older record
/// could otherwise lead back to one of them and never end.
fn place<T: Texture>(
    map: &mut HashMap<Id, Entry<T>>,
    children: &HashMap<Id, Vec<Nested>>,
    nested: Nested,
    path: &mut Vec<Id>,
) {
    let Nested {
        id,
        size,
        to_parent,
    } = nested;
    let Some(Entry::Recorded(texture)) = map.get_mut(&id) else {
        return;
    };
    texture.note_composited(
        to_parent * Homography::from(TransformAffine::with_scale(size.width, size.height)),
    );

    let (recorded, scale) = texture.recorded();
    let logical = Size::new(
        recorded.width as f32 / scale,
        recorded.height as f32 / scale,
    );
    let stretch = Size::new(size.width / logical.width, size.height / logical.height);
    if !(stretch.width.is_finite() && stretch.height.is_finite()) {
        return;
    }
    let texture_to_parent =
        to_parent * Homography::from(TransformAffine::with_scale(stretch.width, stretch.height));

    path.push(id);
    for child in children.get(&id).into_iter().flatten() {
        if child.id == id || path.contains(&child.id) {
            continue;
        }
        place(
            map,
            children,
            Nested {
                to_parent: texture_to_parent * child.to_parent,
                ..*child
            },
            path,
        );
    }
    let _ = path.pop();
}

#[cfg(feature = "wgpu")]
mod gpu {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

    use iced_core::{Color, Font, Pixels, Rectangle, Size};
    use iced_graphics::Viewport;

    use super::{
        Entries, Entry, Homography, Pool, Record, Source, Texture, clamp_size, fits, needs_record,
    };
    use crate::blur::gpu::{BlurPipelines, TargetPool};
    use crate::filter::FilterQuality;
    use crate::texture_cache::{Inner, TextureCache, TextureCacheId as Id};

    /// GPU objects shared by the compositor and every renderer it creates.
    pub(crate) struct GpuContext {
        pub engine: iced_wgpu::Engine,
        pub device: wgpu::Device,
        /// The device's queue. `iced_wgpu::Engine` owns its own clone; the
        /// blur chain submits its passes on this one, during the draw pass,
        /// so they land in the queue before the frame that samples them.
        pub queue: wgpu::Queue,
        pub format: wgpu::TextureFormat,
        /// `max_texture_dimension_2d` of `device`; bounds cache sizes.
        pub max_texture_dimension: u32,
        /// The tier this adapter gets when the app sets no override.
        pub filter_quality: FilterQuality,
    }

    /// A cache recorded on wgpu.
    pub(super) struct WgpuTexture {
        /// The view keeps its texture alive; the composite pipeline keys its
        /// bindings by this `Arc`'s identity.
        view: Arc<wgpu::TextureView>,
        size: Size<u32>,
        scale_factor: f32,
        liveness: Weak<Inner>,
        /// Epoch of the last rasterisation, from [`super::next_epoch`]: a
        /// derived blur texture compares it against its own to decide
        /// whether it is still current.
        epoch: u64,
        /// Where this texture was last composited: see
        /// [`Source::placement`]. [`UNPLACED`](super::UNPLACED), which no
        /// pane of glass can read through, until the first composite.
        placement: Homography,
        /// The frame (`Entries::frame`) in which `view` was last handed to
        /// a draw that reads it at the present: such a draw keeps this
        /// version, so a record later in that frame writes a new texture
        /// rather than this one (see [`WgpuCacheStore::reusable`]).
        read_in: Option<u64>,
    }

    impl Texture for WgpuTexture {
        fn liveness(&self) -> &Weak<Inner> {
            &self.liveness
        }

        fn recorded(&self) -> (Size<u32>, f32) {
            (self.size, self.scale_factor)
        }

        fn source(&self) -> Source {
            Source {
                epoch: self.epoch,
                placement: self.placement,
                size: self.size,
                scale: self.scale_factor,
            }
        }

        fn note_composited(&mut self, placement: Homography) {
            self.placement = placement;
        }
    }

    /// A blurred, downscaled copy of one source texture.
    ///
    /// The GPU counterpart of `cpu::Derived`, and shorter by exactly the
    /// resample and the size: the shader samples it through the pane's map
    /// for free, so nothing is cached per pane, and normalised texture
    /// coordinates need no size to sample.
    struct DerivedView {
        view: Arc<wgpu::TextureView>,
        /// The source epoch this was built from.
        epoch: u64,
        /// Frames since this was last drawn.
        idle: u32,
        liveness: Weak<Inner>,
    }

    /// Cache storage of the wgpu backend: the device, one texture per live
    /// cache and a pool of nested renderers.
    /// An area's hash slot, alive while its `TextureCache` is.
    type Slot = (std::sync::Weak<Inner>, Arc<wgpu::Buffer>);

    pub(crate) struct WgpuCacheStore {
        gpu: GpuContext,
        default_font: Font,
        default_text_size: Pixels,
        pub(super) entries: Entries<WgpuTexture>,
        pub(super) pool: Pool<iced_wgpu::Renderer>,
        /// Blurred derivatives, one per `(source, radius, downscale)`; see
        /// [`DerivedView`].
        derived: Mutex<HashMap<crate::blur::DerivedKey, DerivedView>>,
        /// Built on the first blur and never rebuilt: an app that never asks
        /// for one must not pay for two pipelines and a shader compile.
        pipelines: OnceLock<BlurPipelines>,
        /// Built on the first reduction.
        reduce: OnceLock<crate::reduce_gpu::ReducePipeline>,
        /// Built on the first area hash.
        hash: OnceLock<crate::hash_gpu::HashPipeline>,
        /// The GPU slot of each hashed area: its kept hash and changed flag.
        slots: Mutex<HashMap<Id, Slot>>,
        /// Readings of slots, as the GPU delivers them.
        pub(crate) readings: Arc<Mutex<Vec<crate::hash_gpu::Reading>>>,
        /// Glass inputs that are windows of a grid: see `note_window`.
        windows: Mutex<HashMap<Id, super::Window>>,
        /// Intermediate render targets of the chain. Named `targets` rather
        /// than `pool`, which the nested-renderer pool above already holds.
        targets: TargetPool,
        /// Blurs run so far, for [`WgpuCacheStore::blur_count`].
        blurs: AtomicU64,
        /// The gradient snapshots drawn, for the frame boundary.
        pub(crate) grids: crate::gradient::mix::Grids,
        /// Texture versions kept for a draw of the frame they were replaced
        /// in, ever: see [`WgpuCacheStore::reusable`].
        versions: AtomicU64,
        /// The versions so kept, watched until released.
        retained: Mutex<Vec<Weak<wgpu::TextureView>>>,
        /// A headless store's share of the cross-process device budget
        /// (see `crate::gpu_permit`). Last, so it is released after every
        /// field above that holds the device has dropped.
        permit: Option<crate::gpu_permit::GpuPermit>,
    }

    impl WgpuCacheStore {
        /// Whether a texture of `size` fits the device.
        pub(crate) fn fits(&self, size: Size<u32>) -> bool {
            fits(clamp_size(size), self.gpu.max_texture_dimension)
        }

        pub(crate) fn new(gpu: GpuContext, default_font: Font, default_text_size: Pixels) -> Self {
            Self {
                gpu,
                default_font,
                default_text_size,
                entries: Entries::new(),
                pool: Pool::new(),
                derived: Mutex::new(HashMap::new()),
                pipelines: OnceLock::new(),
                reduce: OnceLock::new(),
                hash: OnceLock::new(),
                slots: Mutex::new(HashMap::new()),
                readings: Arc::new(Mutex::new(Vec::new())),
                windows: Mutex::new(HashMap::new()),
                targets: TargetPool::new(),
                blurs: AtomicU64::new(0),
                grids: crate::gradient::mix::Grids::default(),
                versions: AtomicU64::new(0),
                retained: Mutex::new(Vec::new()),
                permit: None,
            }
        }

        /// Keeps `permit` until the store, and with it the device, is gone.
        pub(crate) fn holding(mut self, permit: crate::gpu_permit::GpuPermit) -> Self {
            self.permit = Some(permit);
            self
        }

        pub(crate) fn gpu(&self) -> &GpuContext {
            &self.gpu
        }

        /// Marks a frame boundary: drops the state of caches whose last
        /// handle died. Called once per `present`/`screenshot`.
        pub(crate) fn begin_frame(&self) {
            self.entries.trim();
            // Snapshot tiles follow the same rule as textures.
            self.grids.frame_boundary();
            // An area's hash slot dies with the area; readings nobody takes
            // (only tests do) do not pile up.
            self.slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|_, (liveness, _)| liveness.strong_count() > 0);
            {
                let mut readings = self.readings.lock().unwrap_or_else(PoisonError::into_inner);
                let excess = readings.len().saturating_sub(1024);
                let _ = readings.drain(..excess);
            }

            // Derivatives die with their source, and also on their own: a
            // radius that was set once and abandoned must not pin a texture.
            // `entries.trim()` above has already released its lock, and the
            // target pool is aged after this one is dropped, so the order
            // `derived` -> `entries` that `frosted` relies on is never
            // inverted and no two of the three are ever held at once.
            let mut derived = self.derived.lock().unwrap_or_else(PoisonError::into_inner);
            derived.retain(|_, entry| {
                entry.idle += 1;
                entry.liveness.strong_count() > 0 && entry.idle <= crate::blur::DERIVED_IDLE_FRAMES
            });
            drop(derived);

            self.targets.age();
        }

        /// A renderer on this store's engine (shares the glyph atlas and
        /// pipelines; owns its own staging belt).
        pub(crate) fn new_renderer(&self) -> iced_wgpu::Renderer {
            iced_wgpu::Renderer::new(
                self.gpu.engine.clone(),
                self.default_font,
                self.default_text_size,
            )
        }

        fn create_view(&self, size: Size<u32>) -> Arc<wgpu::TextureView> {
            let texture = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("iced_texture_cache cache"),
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.gpu.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });

            Arc::new(texture.create_view(&wgpu::TextureViewDescriptor::default()))
        }

        /// See [`TextureRenderer::hash_area`]: left on the GPU.
        pub(crate) fn hash_area(&self, source: &TextureCache, slot: &TextureCache) -> Option<bool> {
            let (view, size) = {
                let entries = self.entries.lock();
                let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                    return Some(true);
                };
                (texture.view.clone(), texture.size)
            };
            let buffer = Arc::clone(
                &self
                    .slots
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .entry(slot.id())
                    .or_insert_with(|| {
                        (
                            slot.liveness(),
                            Arc::new(crate::hash_gpu::HashPipeline::slot(&self.gpu.device)),
                        )
                    })
                    .1,
            );
            let pipeline = self
                .hash
                .get_or_init(|| crate::hash_gpu::HashPipeline::new(&self.gpu.device));
            pipeline.run(
                &self.gpu.device,
                &self.gpu.queue,
                &view,
                size,
                self.gpu.format.is_srgb(),
                slot.id(),
                &buffer,
                Arc::clone(&self.readings),
            );
            // Deliver whatever readings are ready; never wait.
            let _ = self.gpu.device.poll(wgpu::PollType::Poll);
            None
        }

        /// The slot buffer of `slot`, if it was ever hashed.
        pub(crate) fn slot(&self, slot: &TextureCache) -> Option<Arc<wgpu::Buffer>> {
            self.slots
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&slot.id())
                .map(|(_, buffer)| Arc::clone(buffer))
        }

        /// Waits for every reading in flight. Tests only.
        pub(crate) fn settle(&self) {
            let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
        }

        /// The CPU store's [`reduce`](super::tiny_skia_store::TinySkiaCacheStore::reduce)
        /// on the GPU: `shader/reduce.wgsl`, the same bytes.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn reduce(
            &self,
            source: &TextureCache,
            target: &TextureCache,
            levels: u32,
            offset: (i32, i32),
            size: Size<u32>,
            scale_factor: f32,
            gate: Option<&TextureCache>,
        ) -> bool {
            let size = clamp_size(size);
            let (source_view, source_size, existing) = {
                let entries = self.entries.lock();
                let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                    return false;
                };
                let existing = match entries.get(&target.id()) {
                    Some(Entry::Recorded(target)) if target.size == size => self.reusable(target),
                    _ => None,
                };
                (texture.view.clone(), texture.size, existing)
            };
            let pipeline = self.reduce.get_or_init(|| {
                crate::reduce_gpu::ReducePipeline::new(
                    &self.gpu.device,
                    &self.gpu.queue,
                    self.gpu.format,
                )
            });
            let gate = gate.and_then(|gate| self.slot(gate));
            let view = pipeline.run(
                &self.gpu.device,
                &self.gpu.queue,
                &source_view,
                source_size,
                levels,
                existing,
                size,
                offset,
                gate.as_deref(),
            );
            let mut entries = self.entries.lock();
            let placement = match entries.get(&target.id()) {
                Some(Entry::Recorded(texture)) => texture.placement,
                _ => super::UNPLACED,
            };
            let _ = entries.insert(
                target.id(),
                Entry::Recorded(WgpuTexture {
                    view,
                    size,
                    scale_factor,
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement,
                    read_in: None,
                }),
            );
            drop(entries);
            target.note_record();
            true
        }

        /// Records into the texture of `cache` (see
        /// [`TextureRenderer::record`](super::TextureRenderer::record)).
        /// `run` receives a nested renderer and the texture's viewport, draws
        /// with it and hands it back.
        pub(crate) fn record(
            &self,
            cache: &TextureCache,
            size: Size<u32>,
            scale_factor: f32,
            run: impl FnOnce(iced_wgpu::Renderer, &Viewport) -> iced_wgpu::Renderer,
        ) -> Record {
            let size = clamp_size(size);
            let invalidated = cache.take_invalidated();

            if !fits(size, self.gpu.max_texture_dimension) {
                self.entries.mark_uncacheable(
                    cache,
                    size,
                    format_args!("{} px device texture limit", self.gpu.max_texture_dimension),
                );
                return Record::Uncacheable;
            }

            // The texture is chosen (or created) before the closure runs but
            // registered only after `present`, like the CPU path: a panicking
            // closure must not leave a blank texture recorded as valid.
            let view = {
                let entries = self.entries.lock();
                let existing = Entries::recorded(&entries, cache.id());

                if !needs_record(existing, size, scale_factor, invalidated) {
                    return Record::Reused;
                }

                match entries.get(&cache.id()) {
                    Some(Entry::Recorded(texture))
                        if texture.size == size && texture.scale_factor == scale_factor =>
                    {
                        self.reusable(texture)
                            .unwrap_or_else(|| self.create_view(size))
                    }
                    _ => self.create_view(size),
                }
            };

            let viewport = Viewport::with_physical_size(size, scale_factor);
            let recording = self.entries.begin_record(cache.id());
            let mut renderer = run(self.pool.take(|| self.new_renderer()), &viewport);
            // `iced_wgpu::Renderer::present` submits and then trims the
            // shared engine (its API offers no way to skip the trim), so a
            // nested record trims mid-frame. That only evicts atlas/cache
            // entries unused since the last trim, which costs re-uploads
            // solely for apps that re-record every frame.
            let _ = renderer.present(Some(Color::TRANSPARENT), self.gpu.format, &view, &viewport);
            self.pool.return_renderer(renderer);

            let mut entries = self.entries.lock();
            let placement = match entries.get(&cache.id()) {
                Some(Entry::Recorded(texture)) => texture.placement,
                _ => super::UNPLACED,
            };
            let _ = entries.insert(
                cache.id(),
                Entry::Recorded(WgpuTexture {
                    view,
                    size,
                    scale_factor,
                    liveness: cache.liveness(),
                    epoch: super::next_epoch(),
                    placement,
                    read_in: None,
                }),
            );
            drop(entries);
            recording.finish();
            cache.note_record();

            Record::Fresh
        }

        /// The texture of `id`, if recorded.
        /// The texture of `id` and its size in texels.
        ///
        /// The view is handed to a draw that reads it at the present: this
        /// version is kept for it (see [`Self::reusable`]).
        pub(crate) fn view_and_size(&self, id: Id) -> Option<(Arc<wgpu::TextureView>, Size<u32>)> {
            self.entries.touch(id);
            let frame = self.frame();
            match self.entries.lock().get_mut(&id)? {
                Entry::Recorded(texture) => {
                    texture.read_in = Some(frame);
                    Some((texture.view.clone(), texture.size))
                }
                Entry::Uncacheable { .. } => None,
            }
        }

        /// The texture of `id`, if recorded, for a draw that reads it at
        /// the present: this version is kept for it (see
        /// [`Self::reusable`]).
        pub(crate) fn view(&self, id: Id) -> Option<Arc<wgpu::TextureView>> {
            self.view_and_size(id).map(|(view, _)| view)
        }

        /// The view of `texture` to record into again in place, unless a
        /// draw of this frame still reads it at the present: that draw
        /// keeps its version, and the record writes a new texture
        /// (`None`), counted and watched until released (see
        /// [`Self::retained_versions`]). Without this a record later in the
        /// frame would overwrite what an earlier draw shows: the record is
        /// submitted at once, the draw only at the present.
        fn reusable(&self, texture: &WgpuTexture) -> Option<Arc<wgpu::TextureView>> {
            if texture.read_in != Some(self.frame()) {
                return Some(texture.view.clone());
            }
            let _ = self.versions.fetch_add(1, Ordering::Relaxed);
            self.retained
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Arc::downgrade(&texture.view));
            None
        }

        /// Texture versions kept for a draw of the frame they were replaced
        /// in: how many were ever kept, and how many are still alive. A
        /// kept version lives until the draws holding it are gone: the
        /// frame's primitives, dropped when the renderer is next reset,
        /// and the composite pipeline's binding, trimmed at the next
        /// present after that.
        pub(crate) fn retained_versions(&self) -> (u64, usize) {
            let mut retained = self.retained.lock().unwrap_or_else(PoisonError::into_inner);
            retained.retain(|view| view.strong_count() > 0);
            (self.versions.load(Ordering::Relaxed), retained.len())
        }

        /// Records where the texture of `id` was just composited, so a pane
        /// of glass over it can work out which part of it lies underneath.
        /// `bounds` is in the drawing renderer's coordinates and `transform`
        /// maps them to its target; see `Entries::note_composited`.
        pub(crate) fn note_composited(
            &self,
            id: Id,
            bounds: Rectangle,
            transform: impl Into<Homography>,
        ) {
            self.entries.note_composited(id, bounds, transform.into());
        }

        /// See [`TextureRenderer::note_flattened`].
        pub(crate) fn note_flattened(&self, id: Id, surface: Option<Id>) -> bool {
            self.entries.note_flattened(id, surface)
        }

        /// Notes where the texture of `id` is composited, as a composite of
        /// it would: see [`TextureRenderer::note_placed`].
        /// See [`TextureRenderer::placement_of`].
        pub(crate) fn placement_of(&self, id: Id) -> Option<Homography> {
            let placement = self.entries.source(id)?.placement;
            (placement != super::UNPLACED).then_some(placement)
        }

        /// See [`TextureRenderer::note_window`].
        pub(crate) fn note_window(&self, cache: &TextureCache, window: Option<[f32; 4]>) {
            let mut windows = self.windows.lock().unwrap_or_else(PoisonError::into_inner);
            windows.retain(|_, (liveness, _)| liveness.strong_count() > 0);
            match window {
                Some(window) => {
                    let _ = windows.insert(cache.id(), (cache.liveness(), window));
                }
                None => {
                    let _ = windows.remove(&cache.id());
                }
            }
        }

        pub(crate) fn note_placed(&self, id: Id, bounds: Rectangle, to_root: Homography) {
            self.note_composited(id, bounds, to_root);
        }

        /// The blurred backdrop of the texture of `id`: the derived view,
        /// which spans the same normalised coordinates as the source, and
        /// the source's [placement](Source::placement) on screen, which a
        /// pane of glass samples it through.
        ///
        /// The blur runs at most once per source epoch: a derivative
        /// remembers the epoch it was built from, so moving, resizing,
        /// fading or clipping the glass costs one integer comparison.
        /// `None` when there is nothing to show — the source was never
        /// recorded or is uncacheable.
        ///
        /// `frost` is resolved here rather than by the caller because the
        /// scale it must be measured against is the source's own recorded
        /// one, which only this entry knows (see [`Source::scale`]).
        pub(crate) fn frosted(
            &self,
            id: Id,
            frost: super::Frost,
        ) -> Option<(Arc<wgpu::TextureView>, Homography, Option<[f32; 4]>)> {
            // The source's size is read here and the view itself only after
            // `derived` is taken, so a re-record landing between the two
            // would pair a size with a texture of a different one. The
            // record and draw pipeline of this crate is single-threaded by
            // construction, so that cannot happen; and if it ever could,
            // the epoch stored alongside would be stale and the next frame
            // would rebuild the derivative anyway.
            let id = self.entries.read_flattened(id);
            let source = self.entries.source(id)?;
            let blur = crate::blur::Blur::resolve(frost.radius, source.scale, frost.downscale)?;
            let (epoch, source_size) = (source.epoch, source.size);
            let key = blur.key(id);

            // Lock order is always derived -> entries, matching the software
            // store: `view` and the liveness lookup below take the entries
            // lock nested inside this one, and nothing here ever takes them
            // the other way round.
            let mut derived = self.derived.lock().unwrap_or_else(PoisonError::into_inner);

            if derived.get(&key).is_none_or(|entry| entry.epoch != epoch) {
                let source = self.view(id)?;
                let liveness = {
                    let entries = self.entries.lock();
                    entries.get(&id)?.liveness().clone()
                };
                let pipelines = self
                    .pipelines
                    .get_or_init(|| BlurPipelines::new(&self.gpu.device, self.gpu.format));
                // The chain's own size is only needed to size intermediate
                // targets; the caller samples it through normalised
                // coordinates, so nothing here needs it back.
                let (view, _size) = pipelines.run(
                    &self.gpu.device,
                    &self.gpu.queue,
                    &source,
                    source_size,
                    blur,
                    &self.targets,
                );
                let _ = self.blurs.fetch_add(1, Ordering::Relaxed);
                // Replacing a stale derivative drops its texture rather
                // than returning it to the target pool, so the next blur of
                // this source allocates one afresh: correct, and wasteful
                // for a cache that re-records every frame.
                let _ = derived.insert(
                    key,
                    DerivedView {
                        view,
                        epoch,
                        idle: 0,
                        liveness,
                    },
                );
            }

            let entry = derived.get_mut(&key)?;
            entry.idle = 0;

            let window = super::derived_window(&self.windows, id, blur.downscale);
            Some((entry.view.clone(), source.placement, window))
        }

        /// Blurs run so far. Diagnostics only.
        pub(crate) fn blur_count(&self) -> u64 {
            self.blurs.load(Ordering::Relaxed)
        }

        /// Live derived textures. Diagnostics only.
        pub(crate) fn derived_len(&self) -> usize {
            self.derived
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len()
        }

        /// Whether the texture of `id` is freed once a frame passes
        /// unused: see `Entries::set_evictable`.
        pub(crate) fn set_evictable(&self, id: Id, evictable: bool) {
            self.entries.set_evictable(id, evictable);
        }

        /// Frame boundaries so far.
        pub(crate) fn frame(&self) -> u64 {
            self.entries.frame.load(Ordering::Relaxed)
        }

        /// Whether the store holds a texture of `id`. Diagnostics only.
        pub(crate) fn holds(&self, id: Id) -> bool {
            self.entries.lock().contains_key(&id)
        }

        /// Textures the store is holding. Diagnostics only.
        pub(crate) fn texture_count(&self) -> usize {
            self.entries.lock().len()
        }
    }
}

#[cfg(feature = "wgpu")]
pub(crate) use gpu::{GpuContext, WgpuCacheStore};

#[cfg(feature = "tiny-skia")]
mod cpu {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, PoisonError, Weak};

    use iced_core::{Color, Font, Pixels, Rectangle, Size, image};
    use iced_graphics::Viewport;

    use super::{
        CPU_MAX_BYTES, CPU_MAX_DIMENSION, Entries, Entry, Homography, Pool, Record, Source,
        Texture, clamp_size, fits_cpu, needs_record,
    };
    use crate::resample::{Resample, Texels};
    use crate::texture_cache::{Inner, TextureCache, TextureCacheId as Id};

    /// A cache recorded on `tiny_skia`.
    pub(super) struct TinySkiaTexture {
        /// Straight-alpha RGBA of the last record; a new handle per record so
        /// iced's raster cache reloads it.
        handle: image::Handle,
        /// The last resample of this texture into a device raster (see
        /// [`TinySkiaCacheStore::handle_resampled`]) and what it was made
        /// from. One slot: a resting composite is resampled once and then
        /// reused, a moving one once per frame.
        resampled: Option<(ResampleKey, image::Handle)>,
        /// Scratch pixmap and clip mask, reused while the size is unchanged.
        /// `None` while a record is in progress.
        scratch: Option<(tiny_skia::Pixmap, tiny_skia::Mask)>,
        size: Size<u32>,
        scale_factor: f32,
        liveness: Weak<Inner>,
        /// Epoch of the last rasterisation, from [`super::next_epoch`]: a
        /// derived blur texture compares it against its own to decide
        /// whether it is still current.
        epoch: u64,
        /// Where this texture was last composited: see
        /// [`Source::placement`]. [`UNPLACED`](super::UNPLACED), which no
        /// pane of glass can read through, until the first composite.
        placement: Homography,
    }

    impl Texture for TinySkiaTexture {
        fn liveness(&self) -> &Weak<Inner> {
            &self.liveness
        }

        fn recorded(&self) -> (Size<u32>, f32) {
            (self.size, self.scale_factor)
        }

        fn source(&self) -> Source {
            Source {
                epoch: self.epoch,
                placement: self.placement,
                size: self.size,
                scale: self.scale_factor,
            }
        }

        fn note_composited(&mut self, placement: Homography) {
            self.placement = placement;
        }
    }

    /// A blurred, downscaled copy of one source texture, plus the resample
    /// of it that was last asked for.
    struct Derived {
        /// Premultiplied BGRA at the downscaled size — the same
        /// representation the pixmap uses, so nothing is converted until
        /// the handle is built.
        pixels: Vec<u8>,
        size: Size<u32>,
        /// The source epoch this was built from.
        epoch: u64,
        /// The last resample of this derivative for a pane of glass, and
        /// everything that decided its pixels.
        ///
        /// On the GPU the backdrop is sampled per fragment for free. Here an
        /// `image::Handle` is drawn whole, so it costs a resample over the
        /// pixels the pane covers: a still pane pays it once, a moving one
        /// once per frame, reading a buffer `downscale²` times smaller than
        /// the source.
        ///
        /// Exactly one is kept, so two panes at the same radius over one
        /// source but at different positions evict each other and both
        /// resample every frame. That is the intended trade: the derivative
        /// itself — the expensive part — is still shared between them.
        resampled: Option<(ResampleKey, image::Handle)>,
        /// Frames since this was last drawn.
        idle: u32,
        liveness: Weak<Inner>,
    }

    /// Cache storage of the software backend: one pixmap per live cache and
    /// a pool of nested renderers.
    pub(crate) struct TinySkiaCacheStore {
        default_font: Font,
        default_text_size: Pixels,
        pub(super) entries: Entries<TinySkiaTexture>,
        pub(super) pool: Pool<iced_tiny_skia::Renderer>,
        /// Blurred derivatives, one per `(source, radius, downscale)`; see
        /// [`Derived`].
        derived: Mutex<HashMap<crate::blur::DerivedKey, Derived>>,
        /// Blurs run so far, for [`TinySkiaCacheStore::blur_count`].
        blurs: AtomicU64,
        /// Resamples run so far, for
        /// [`TinySkiaCacheStore::resample_count`].
        resamples: AtomicU64,
        /// The hash last kept per slot, alive while the slot is: see
        /// `hash_area`.
        hashes: Mutex<HashMap<Id, KeptHash>>,
        /// Glass inputs that are windows of a grid: see `note_window`.
        windows: Mutex<HashMap<Id, super::Window>>,
        /// The gradient snapshots drawn, for the frame boundary.
        pub(crate) grids: crate::gradient::mix::Grids,
    }

    /// An area's kept hash, alive while its slot is.
    type KeptHash = (Weak<Inner>, [u32; 4]);

    /// Everything that decides the pixels of one resample, compared
    /// exactly: a resample is reused only when it would come out the same.
    #[derive(Debug, Clone, PartialEq)]
    pub(super) struct ResampleKey {
        epoch: u64,
        kernel: crate::resample::Kernel,
        origin: (i32, i32),
        size: Size<u32>,
        numbers: [f32; 38],
        clip: crate::clip::Planes,
        owned: Option<[f32; 4]>,
        edges: Rectangle,
        window: Option<[f32; 4]>,
        cut: Option<crate::geometry::Cut>,
    }

    impl ResampleKey {
        fn new(epoch: u64, resample: &Resample, origin: (i32, i32), size: Size<u32>) -> Self {
            let m = resample.to_local.to_array();
            let bounds = resample.edges;
            let (shape, radii) = resample
                .corners
                .map_or((Rectangle::default(), [0.0; 4]), |corners| {
                    (corners.shape, corners.radii)
                });
            let (to_pane, pane, pane_radii) = resample
                .pane
                .map_or(([0.0; 9], Rectangle::default(), [0.0; 4]), |pane| {
                    (pane.to_shape.to_array(), pane.shape, pane.radii)
                });
            Self {
                epoch,
                kernel: resample.kernel,
                origin,
                size,
                numbers: [
                    m[0],
                    m[1],
                    m[2],
                    m[3],
                    m[4],
                    m[5],
                    m[6],
                    m[7],
                    m[8],
                    bounds.x,
                    bounds.y,
                    bounds.width,
                    bounds.height,
                    shape.x,
                    shape.y,
                    shape.width,
                    shape.height,
                    radii[0],
                    radii[1],
                    radii[2],
                    radii[3],
                    to_pane[0],
                    to_pane[1],
                    to_pane[2],
                    to_pane[3],
                    to_pane[4],
                    to_pane[5],
                    to_pane[6],
                    to_pane[7],
                    to_pane[8],
                    pane.x,
                    pane.y,
                    pane.width,
                    pane.height,
                    pane_radii[0],
                    pane_radii[1],
                    pane_radii[2],
                    pane_radii[3],
                ],
                clip: resample.clip.clone(),
                owned: resample.owned,
                edges: resample.edges,
                window: resample.window,
                cut: resample.cut.clone(),
            }
        }
    }

    impl TinySkiaCacheStore {
        pub(crate) fn new(default_font: Font, default_text_size: Pixels) -> Self {
            Self {
                default_font,
                default_text_size,
                entries: Entries::new(),
                pool: Pool::new(),
                derived: Mutex::new(HashMap::new()),
                blurs: AtomicU64::new(0),
                resamples: AtomicU64::new(0),
                hashes: Mutex::new(HashMap::new()),
                windows: Mutex::new(HashMap::new()),
                grids: crate::gradient::mix::Grids::default(),
            }
        }

        /// Marks a frame boundary: drops the state of caches whose last
        /// handle died. Called once per `present`/`screenshot`.
        pub(crate) fn begin_frame(&self) {
            self.entries.trim();
            // Snapshot tiles follow the same rule as textures.
            self.grids.frame_boundary();
            // An area's hash goes with its slot.
            self.hashes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|_, (liveness, _)| liveness.strong_count() > 0);

            // Derivatives die with their source, and also on their own: a
            // radius that was set once and abandoned must not pin memory.
            // `entries.trim()` above has already released its lock, so this
            // never holds both at once.
            let mut derived = self.derived.lock().unwrap_or_else(PoisonError::into_inner);
            derived.retain(|_, entry| {
                entry.idle += 1;
                entry.liveness.strong_count() > 0 && entry.idle <= crate::blur::DERIVED_IDLE_FRAMES
            });
        }

        pub(crate) fn new_renderer(&self) -> iced_tiny_skia::Renderer {
            iced_tiny_skia::Renderer::new(self.default_font, self.default_text_size)
        }

        /// Records into the pixmap of `cache` (see
        /// [`TextureRenderer::record`](super::TextureRenderer::record)).
        /// `run` receives a nested renderer and the texture's viewport, draws
        /// with it and hands it back.
        pub(crate) fn record(
            &self,
            cache: &TextureCache,
            size: Size<u32>,
            scale_factor: f32,
            run: impl FnOnce(iced_tiny_skia::Renderer, &Viewport) -> iced_tiny_skia::Renderer,
        ) -> Record {
            let size = clamp_size(size);
            let invalidated = cache.take_invalidated();

            if !fits_cpu(size) {
                self.entries.mark_uncacheable(
                    cache,
                    size,
                    format_args!(
                        "software texture limit ({CPU_MAX_DIMENSION} px per side, {} MiB)",
                        CPU_MAX_BYTES >> 20
                    ),
                );
                return Record::Uncacheable;
            }

            let scratch = {
                let mut entries = self.entries.lock();
                let existing = Entries::recorded(&entries, cache.id());

                if !needs_record(existing, size, scale_factor, invalidated) {
                    return Record::Reused;
                }

                match entries.get_mut(&cache.id()) {
                    Some(Entry::Recorded(texture)) if texture.size == size => {
                        texture.scratch.take()
                    }
                    _ => None,
                }
            };

            let (mut pixmap, mut mask) = scratch.unwrap_or_else(|| {
                // `fits_cpu` bounds both sides and the byte length, which is
                // all `Pixmap::new`/`Mask::new` check before allocating.
                let pixmap = tiny_skia::Pixmap::new(size.width, size.height)
                    .expect("size fits the software texture limit");
                let mask = tiny_skia::Mask::new(size.width, size.height)
                    .expect("size fits the software texture limit");
                (pixmap, mask)
            });

            cache.note_record();

            let viewport = Viewport::with_physical_size(size, scale_factor);
            let recording = self.entries.begin_record(cache.id());
            let mut renderer = run(self.pool.take(|| self.new_renderer()), &viewport);
            // A record always re-rasterizes the whole texture, so the damage
            // is the full viewport; `mask` is the clip-mask scratch.
            renderer.draw(
                &mut pixmap.as_mut(),
                &mut mask,
                &viewport,
                &[Rectangle::with_size(viewport.logical_size())],
                Color::TRANSPARENT,
            );
            self.pool.return_renderer(renderer);

            let handle =
                image::Handle::from_rgba(size.width, size.height, pixmap_to_rgba(pixmap.data()));

            let mut entries = self.entries.lock();
            let entry = entries
                .entry(cache.id())
                .or_insert_with(|| Entry::Uncacheable {
                    liveness: cache.liveness(),
                });

            match entry {
                Entry::Recorded(texture) => {
                    texture.handle = handle;
                    texture.resampled = None;
                    texture.scratch = Some((pixmap, mask));
                    texture.size = size;
                    texture.scale_factor = scale_factor;
                    texture.epoch = super::next_epoch();
                    // `placement` is left as-is: the texture is updated
                    // in place, so its last composited placement still
                    // applies until the next composite moves it.
                }
                Entry::Uncacheable { .. } => {
                    *entry = Entry::Recorded(TinySkiaTexture {
                        handle,
                        resampled: None,
                        scratch: Some((pixmap, mask)),
                        size,
                        scale_factor,
                        liveness: cache.liveness(),
                        epoch: super::next_epoch(),
                        placement: super::UNPLACED,
                    });
                }
            }
            drop(entries);
            recording.finish();

            Record::Fresh
        }

        /// `source` halved `levels` times (`reduce::halve`) into `target` at
        /// texel `offset`, `target` made `size` texels at `scale_factor`,
        /// transparent, first if it is not that already. `false` if
        /// `source` has no texture.
        #[allow(clippy::cast_possible_wrap)] // texture sizes are at most 16 384
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn reduce(
            &self,
            source: &TextureCache,
            target: &TextureCache,
            levels: u32,
            offset: (i32, i32),
            size: Size<u32>,
            scale_factor: f32,
            gate: Option<&TextureCache>,
        ) -> bool {
            let _ = gate; // decided before: see `hash_area`
            let size = clamp_size(size);
            let mut entries = self.entries.lock();
            let reduced = {
                let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                    return false;
                };
                let Some((pixmap, _)) = &texture.scratch else {
                    return false;
                };
                crate::reduce::halve(pixmap.data(), texture.size, levels)
            };
            let entry = entries
                .entry(target.id())
                .or_insert_with(|| Entry::Uncacheable {
                    liveness: target.liveness(),
                });
            let fresh = !matches!(entry, Entry::Recorded(texture)
                if texture.size == size && texture.scratch.is_some());
            if fresh {
                let pixmap = tiny_skia::Pixmap::new(size.width, size.height)
                    .expect("size fits the software texture limit");
                let mask = tiny_skia::Mask::new(size.width, size.height)
                    .expect("size fits the software texture limit");
                *entry = Entry::Recorded(TinySkiaTexture {
                    handle: image::Handle::from_rgba(1, 1, vec![0; 4]),
                    resampled: None,
                    scratch: Some((pixmap, mask)),
                    size,
                    scale_factor,
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement: super::UNPLACED,
                });
            }
            let Entry::Recorded(texture) = entry else {
                return false;
            };
            let (data, reduced_size) = reduced;
            if let Some((pixmap, _)) = texture.scratch.as_mut() {
                let width = size.width as usize;
                let pixels = pixmap.data_mut();
                // Clipped to the target on every side.
                let x0 = offset.0.max(0);
                let x1 = (offset.0 + reduced_size.width as i32).min(size.width as i32);
                for row in 0..reduced_size.height as i32 {
                    let y = offset.1 + row;
                    if y < 0 || y >= size.height as i32 || x1 <= x0 {
                        continue;
                    }
                    let from =
                        (row as usize * reduced_size.width as usize + (x0 - offset.0) as usize) * 4;
                    let to = (y as usize * width + x0 as usize) * 4;
                    let len = (x1 - x0) as usize * 4;
                    pixels[to..to + len].copy_from_slice(&data[from..from + len]);
                }
                texture.handle = image::Handle::from_rgba(
                    size.width,
                    size.height,
                    pixmap_to_rgba(pixmap.data()),
                );
            }
            texture.resampled = None;
            texture.scale_factor = scale_factor;
            texture.epoch = super::next_epoch();
            drop(entries);
            target.note_record();
            true
        }

        /// See [`TextureRenderer::hash_area`]: decided now, kept in `hashes`.
        pub(crate) fn hash_area(&self, source: &TextureCache, slot: &TextureCache) -> Option<bool> {
            let hash = {
                let entries = self.entries.lock();
                let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                    return Some(true);
                };
                let (pixmap, _) = texture.scratch.as_ref()?;
                crate::hash::hash(pixmap.data())
            };
            let previous = self
                .hashes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(slot.id(), (slot.liveness(), hash))
                .map(|(_, hash)| hash);
            let changed = previous != Some(hash);
            if changed {
                crate::diagnostics::count(&crate::diagnostics::gpu().area_changes);
            }
            Some(changed)
        }

        /// The texture of `id` resampled by `resample` into the device
        /// rectangle at `origin`, `size` pixels large, as a handle drawn one
        /// texel per device pixel; `None` if it was never recorded or a
        /// record is in progress.
        ///
        /// The pass is kept until anything that decides its pixels changes
        /// — the recording, the map, the raster, the kernel, the corners —
        /// so a composite at rest costs it once and one moving costs it
        /// once per frame, over the pixels it covers.
        pub(crate) fn handle_resampled(
            &self,
            id: Id,
            resample: &Resample,
            origin: (i32, i32),
            size: Size<u32>,
        ) -> Option<image::Handle> {
            self.entries.touch(id);
            let mut entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get_mut(&id) else {
                return None;
            };

            let key = ResampleKey::new(texture.epoch, resample, origin, size);
            if let Some((cached, handle)) = &texture.resampled
                && *cached == key
            {
                return Some(handle.clone());
            }

            let (pixmap, _) = texture.scratch.as_ref()?;
            let texels = Texels {
                bytes: pixmap.data(),
                size: texture.size,
            };
            let rgba = resample.run(texels, origin, size);
            let _ = self.resamples.fetch_add(1, Ordering::Relaxed);

            let handle = image::Handle::from_rgba(size.width, size.height, rgba);
            texture.resampled = Some((key, handle.clone()));

            Some(handle)
        }

        /// Rasterises a prepared 3D rendering context over the recorded
        /// textures of `planes`; see `context::rasterise`.
        pub(crate) fn rasterise_context(
            &self,
            prepared: &crate::context::Prepared,
            planes: &[crate::ContextPlane],
        ) -> Vec<u8> {
            for plane in planes {
                self.entries.touch(plane.cache.id());
            }
            let entries = self.entries.lock();
            let textures: Vec<Option<Texels<'_>>> = planes
                .iter()
                .map(|plane| match entries.get(&plane.cache.id()) {
                    Some(Entry::Recorded(texture)) => {
                        let (pixmap, _) = texture.scratch.as_ref()?;
                        Some(Texels {
                            bytes: pixmap.data(),
                            size: texture.size,
                        })
                    }
                    _ => None,
                })
                .collect();
            crate::context::rasterise(prepared, planes, &textures)
        }

        /// Resamples run so far. Diagnostics only.
        pub(crate) fn resample_count(&self) -> u64 {
            self.resamples.load(Ordering::Relaxed)
        }

        /// The image of `id`, if recorded. Only the store's own tests ask:
        /// a composite draws a resample of the pixmap instead.
        #[cfg(test)]
        pub(crate) fn handle(&self, id: Id) -> Option<image::Handle> {
            match self.entries.lock().get(&id)? {
                Entry::Recorded(texture) => Some(texture.handle.clone()),
                Entry::Uncacheable { .. } => None,
            }
        }

        /// Epoch, screen placement and size of the texture of `id`.
        ///
        /// Exists for the store's own tests; production code (`frosted`)
        /// reaches `entries.source` directly and has no need of this
        /// wrapper.
        #[cfg(all(test, feature = "tiny-skia"))]
        pub(crate) fn source(&self, id: Id) -> Option<Source> {
            self.entries.source(id)
        }

        /// Records where the texture of `id` was just composited, so a pane
        /// of glass over it can work out which part of it lies underneath.
        /// `bounds` is in the drawing renderer's coordinates and `transform`
        /// maps them to its target; see `Entries::note_composited`.
        pub(crate) fn note_composited(
            &self,
            id: Id,
            bounds: Rectangle,
            transform: impl Into<Homography>,
        ) {
            self.entries.note_composited(id, bounds, transform.into());
        }

        /// See [`TextureRenderer::note_flattened`].
        pub(crate) fn note_flattened(&self, id: Id, surface: Option<Id>) -> bool {
            self.entries.note_flattened(id, surface)
        }

        /// Notes where the texture of `id` is composited, as a composite of
        /// it would: see [`TextureRenderer::note_placed`].
        /// See [`TextureRenderer::placement_of`].
        pub(crate) fn placement_of(&self, id: Id) -> Option<Homography> {
            let placement = self.entries.source(id)?.placement;
            (placement != super::UNPLACED).then_some(placement)
        }

        /// See [`TextureRenderer::note_window`].
        pub(crate) fn note_window(&self, cache: &TextureCache, window: Option<[f32; 4]>) {
            let mut windows = self.windows.lock().unwrap_or_else(PoisonError::into_inner);
            windows.retain(|_, (liveness, _)| liveness.strong_count() > 0);
            match window {
                Some(window) => {
                    let _ = windows.insert(cache.id(), (cache.liveness(), window));
                }
                None => {
                    let _ = windows.remove(&cache.id());
                }
            }
        }

        pub(crate) fn note_placed(&self, id: Id, bounds: Rectangle, to_root: Homography) {
            self.note_composited(id, bounds, to_root);
        }

        /// The blurred backdrop of the texture of `id`, resampled for a pane
        /// of glass into a raster of device pixels drawn one texel per
        /// pixel, as a composite is (see [`handle_resampled`]).
        ///
        /// `raster` is handed the source's [placement](Source::placement)
        /// and returns the resample — whose map runs from device pixels to
        /// the source's normalised coordinates, so `bounds` is the unit
        /// square, and whose [`Pane`](crate::resample::Pane) cuts it to the
        /// glass — and the device rectangle to fill, or `None` when the
        /// glass and the source do not meet. The derived texture spans the
        /// source's normalised coordinates at its own, lower, resolution, so
        /// the backdrop is read at exactly the positions the GPU reads it,
        /// rotated, skewed or mirrored as the source was drawn.
        ///
        /// The blur runs at most once per source epoch: a derivative
        /// remembers the epoch it was built from, so moving, resizing,
        /// fading or clipping the glass costs a resample of the pixels it
        /// covers, and a still pane not even that. `None` when there is
        /// nothing to show — the source was never recorded, is uncacheable,
        /// has never been composited, or does not lie under the glass.
        ///
        /// `frost` is resolved here rather than by the caller because the
        /// scale it must be measured against is the source's own recorded
        /// one, which only this entry knows (see [`Source::scale`]).
        ///
        /// [`handle_resampled`]: Self::handle_resampled
        pub(crate) fn frosted(
            &self,
            id: Id,
            frost: super::Frost,
            raster: impl FnOnce(
                Homography,
                Option<[f32; 4]>,
            ) -> Option<(Resample, (i32, i32), Size<u32>)>,
        ) -> Option<image::Handle> {
            let id = self.entries.read_flattened(id);
            let source = self.entries.source(id)?;
            let blur = crate::blur::Blur::resolve(frost.radius, source.scale, frost.downscale)?;
            let window = super::derived_window(&self.windows, id, blur.downscale);
            let (resample, origin, size) = raster(source.placement, window)?;
            let (epoch, source_size) = (source.epoch, source.size);

            let key = blur.key(id);
            let target = blur.target_size(source_size);

            // Lock order is always derived -> entries: `blurred_pixels`
            // below takes and releases the entries lock on its own, nested
            // inside this one, and never the other way around.
            let mut derived = self.derived.lock().unwrap_or_else(PoisonError::into_inner);

            let stale = derived
                .get(&key)
                .is_none_or(|existing| existing.epoch != epoch);

            if stale {
                let pixels = self.blurred_pixels(id, blur, target)?;
                let liveness = {
                    let entries = self.entries.lock();
                    entries.get(&id)?.liveness().clone()
                };
                let _ = self.blurs.fetch_add(1, Ordering::Relaxed);
                let _ = derived.insert(
                    key,
                    Derived {
                        pixels,
                        size: target,
                        epoch,
                        resampled: None,
                        idle: 0,
                        liveness,
                    },
                );
            }

            let entry = derived.get_mut(&key)?;
            entry.idle = 0;

            let wanted = ResampleKey::new(entry.epoch, &resample, origin, size);
            if let Some((cached, handle)) = &entry.resampled
                && *cached == wanted
            {
                return Some(handle.clone());
            }

            let texels = Texels {
                bytes: &entry.pixels,
                size: entry.size,
            };
            let rgba = resample.run(texels, origin, size);
            let handle = image::Handle::from_rgba(size.width, size.height, rgba);
            entry.resampled = Some((wanted, handle.clone()));

            Some(handle)
        }

        /// Downscales and blurs the pixmap of `id`. `None` if the pixmap is
        /// not available (a record is in progress, or the entry is gone).
        ///
        /// Drops the entries lock before blurring: `downsample` returns an
        /// owned buffer, so the blur itself — the expensive part — never
        /// runs with the lock held.
        fn blurred_pixels(
            &self,
            id: Id,
            blur: crate::blur::Blur,
            target: Size<u32>,
        ) -> Option<Vec<u8>> {
            let entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get(&id) else {
                return None;
            };
            let (pixmap, _) = texture.scratch.as_ref()?;
            let (mut pixels, size) =
                crate::blur::cpu::downsample(pixmap.data(), texture.size, blur.downscale);
            drop(entries);

            debug_assert_eq!(size, target, "the downscale agrees with `target_size`");
            crate::blur::cpu::blur(&mut pixels, size, blur.residual_sigma());

            Some(pixels)
        }

        /// Area hashes kept. Diagnostics only.
        #[cfg(test)]
        pub(crate) fn hash_count(&self) -> usize {
            self.hashes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len()
        }

        /// Blurs run so far. Diagnostics only.
        pub(crate) fn blur_count(&self) -> u64 {
            self.blurs.load(Ordering::Relaxed)
        }

        /// Live derived textures. Diagnostics only.
        pub(crate) fn derived_len(&self) -> usize {
            self.derived
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len()
        }

        /// Whether the texture of `id` is freed once a frame passes
        /// unused: see `Entries::set_evictable`.
        pub(crate) fn set_evictable(&self, id: Id, evictable: bool) {
            self.entries.set_evictable(id, evictable);
        }

        /// Frame boundaries so far.
        pub(crate) fn frame(&self) -> u64 {
            self.entries.frame.load(Ordering::Relaxed)
        }

        /// Whether the store holds a texture of `id`. Diagnostics only.
        pub(crate) fn holds(&self, id: Id) -> bool {
            self.entries.lock().contains_key(&id)
        }

        /// Textures the store is holding. Diagnostics only.
        pub(crate) fn texture_count(&self) -> usize {
            self.entries.lock().len()
        }

        /// The blurs the live derivatives were built with. Test-only: it is
        /// how a test states what a radius resolved to, which production
        /// code never needs back.
        #[cfg(test)]
        pub(crate) fn derived_blurs(&self) -> Vec<crate::blur::Blur> {
            self.derived
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .keys()
                .map(|key| key.blur())
                .collect()
        }
    }

    /// Converts an `iced_tiny_skia` pixmap into the straight-alpha RGBA that
    /// `image::Handle::from_rgba` expects.
    ///
    /// `iced_tiny_skia` renders with red and blue swapped (`into_color`
    /// feeds `b, g, r` to `tiny_skia` so its buffers match softbuffer's `0RGB`
    /// layout), so the pixmap bytes are premultiplied **BGRA**; iced
    /// premultiplies again when it uploads a handle, hence the demultiply
    /// here. Fully transparent and fully opaque pixels (the overwhelming
    /// majority of UI pixels) take the fast paths; the round trip quantizes
    /// low-alpha pixels slightly, which is inherent to the straight-alpha
    /// handle API.
    pub(crate) fn pixmap_to_rgba(premultiplied_bgra: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; premultiplied_bgra.len()];
        let (out_chunks, out_rem) = out.as_chunks_mut::<4>();
        debug_assert_eq!(out_rem, []);

        for (src, dst) in premultiplied_bgra.as_chunks::<4>().0.iter().zip(out_chunks) {
            let (b, g, r, a) = (src[0], src[1], src[2], src[3]);

            match a {
                0 => {}
                255 => dst.copy_from_slice(&[r, g, b, 255]),
                _ => {
                    let alpha = u32::from(a);
                    let demultiply =
                        |c: u8| ((u32::from(c) * 255 + alpha / 2) / alpha).min(255) as u8;
                    dst.copy_from_slice(&[demultiply(r), demultiply(g), demultiply(b), a]);
                }
            }
        }

        out
    }
}

#[cfg(feature = "tiny-skia")]
pub(crate) use cpu::TinySkiaCacheStore;
#[cfg(all(test, feature = "tiny-skia"))]
use cpu::pixmap_to_rgba;

#[cfg(test)]
mod tests {
    use super::*;
    use iced_core::Size;

    const SIZE: Size<u32> = Size {
        width: 10,
        height: 20,
    };

    #[test]
    fn new_entry_always_records() {
        assert!(needs_record(None, SIZE, 1.0, false));
    }

    #[test]
    fn unchanged_and_valid_skips() {
        assert!(!needs_record(Some((SIZE, 1.0)), SIZE, 1.0, false));
    }

    #[test]
    fn invalidated_records() {
        assert!(needs_record(Some((SIZE, 1.0)), SIZE, 1.0, true));
    }

    #[test]
    fn size_or_scale_change_records() {
        assert!(needs_record(
            Some((SIZE, 1.0)),
            Size::new(11, 20),
            1.0,
            false
        ));
        assert!(needs_record(Some((SIZE, 1.0)), SIZE, 2.0, false));
    }

    #[test]
    fn oversized_requests_do_not_fit() {
        assert!(!fits(Size::new(10_000, 20), 8192));
        assert!(fits(Size::new(8192, 8192), 8192));
        assert!(!fits(Size::new(1, 8193), 8192));
    }

    #[test]
    fn software_sizes_are_capped_per_side_and_in_bytes() {
        assert!(fits_cpu(Size::new(CPU_MAX_DIMENSION, 1)));
        assert!(!fits_cpu(Size::new(CPU_MAX_DIMENSION + 1, 1)));
        // 8192 x 8192 x 4 = 256 MiB exactly: allowed.
        assert!(fits_cpu(Size::new(8192, 8192)));
        // 16384 x 16384 x 4 = 1 GiB: over the byte cap although each side fits.
        assert!(!fits_cpu(Size::new(CPU_MAX_DIMENSION, CPU_MAX_DIMENSION)));
    }

    #[test]
    fn zero_sizes_are_clamped_to_one_pixel() {
        assert_eq!(clamp_size(Size::new(0, 0)), Size::new(1, 1));
        assert_eq!(clamp_size(Size::new(0, 5)), Size::new(1, 5));
        assert_eq!(clamp_size(SIZE), SIZE);
    }

    #[test]
    fn opacity_is_normalised_once() {
        assert_eq!(normalize_opacity(0.5), Some(0.5));
        assert_eq!(normalize_opacity(3.0), Some(1.0));
        assert_eq!(normalize_opacity(0.0), None);
        assert_eq!(normalize_opacity(-1.0), None);
        assert_eq!(normalize_opacity(f32::NAN), None);
    }
}

#[cfg(all(test, feature = "tiny-skia"))]
mod store_tests {
    use super::*;
    use crate::resample::{Kernel, Pane, Resample};
    use iced_core::Renderer as _;
    use iced_core::{Font, Pixels, Point, Transformation, image};

    /// The square `Source::placement` maps onto the texture.
    const UNIT: Rectangle = Rectangle {
        x: 0.0,
        y: 0.0,
        width: 1.0,
        height: 1.0,
    };

    const SIZE: Size<u32> = Size {
        width: 4,
        height: 4,
    };

    fn store() -> TinySkiaCacheStore {
        TinySkiaCacheStore::new(Font::DEFAULT, Pixels(16.0))
    }

    /// Review M3/M4, finding 9: the flattened-source mapping of a layer that
    /// is gone is dropped with its texture.
    #[test]
    fn a_dead_layers_flattened_source_is_pruned() {
        let store = store();
        for _ in 0..50 {
            let (own, surface) = (TextureCache::new(), TextureCache::new());
            let _ = store.note_flattened(own.id(), Some(surface.id()));
        }
        store.begin_frame();
        assert_eq!(store.entries.flattened().surfaces.len(), 0);
    }

    /// A record that draws nothing.
    fn empty(
        mut renderer: iced_tiny_skia::Renderer,
        viewport: &iced_graphics::Viewport,
    ) -> iced_tiny_skia::Renderer {
        renderer.reset(Rectangle::with_size(viewport.logical_size()));
        renderer
    }

    /// Records `outer` at 100x100 with each of `inner` composited into it at
    /// `at`, in the outer texture's own coordinates.
    fn record_with_nested(
        store: &TinySkiaCacheStore,
        outer: &TextureCache,
        inner: &[TextureCache],
        at: Rectangle,
    ) {
        let size = Size::new(100, 100);
        for cache in inner {
            assert_eq!(store.record(cache, SIZE, 1.0, empty), Record::Fresh);
        }
        let record = store.record(outer, size, 1.0, |renderer, viewport| {
            for cache in inner {
                store.note_composited(cache.id(), at, Transformation::IDENTITY);
            }
            empty(renderer, viewport)
        });
        assert_eq!(record, Record::Fresh);
    }

    /// Where the texture of `cache` was placed on screen, as the
    /// rectangle that bounds it.
    fn screen_bounds(store: &TinySkiaCacheStore, cache: &TextureCache) -> Rectangle {
        store
            .source(cache.id())
            .expect("recorded")
            .placement
            .bounds_of(UNIT)
    }

    #[test]
    fn a_texture_stretched_into_its_bounds_stretches_what_it_holds() {
        let store = store();
        let (outer, inner) = (TextureCache::new(), TextureCache::new());
        record_with_nested(
            &store,
            &outer,
            std::slice::from_ref(&inner),
            Rectangle::new(iced_core::Point::new(10.0, 10.0), Size::new(20.0, 20.0)),
        );

        // The 100x100 recording drawn into 200x100 at (50, 0).
        let bounds = Rectangle::new(iced_core::Point::new(50.0, 0.0), Size::new(200.0, 100.0));
        store.note_composited(outer.id(), bounds, Transformation::IDENTITY);
        assert_eq!(
            screen_bounds(&store, &inner),
            Rectangle::new(iced_core::Point::new(70.0, 10.0), Size::new(40.0, 20.0))
        );
    }

    #[test]
    fn a_nonuniform_transformation_scales_each_axis_on_its_own() {
        let store = store();
        let (outer, inner) = (TextureCache::new(), TextureCache::new());
        let at = Rectangle::new(iced_core::Point::new(10.0, 10.0), Size::new(20.0, 20.0));
        record_with_nested(&store, &outer, std::slice::from_ref(&inner), at);

        // x by 2, y by 1: a projection for a 100x200 target, then the
        // inverse of one for 200x200.
        let stretch = Transformation::orthographic(200, 200).inverse()
            * Transformation::orthographic(100, 200);
        let bounds = Rectangle::with_size(Size::new(100.0, 100.0));
        assert_eq!(
            bounds * stretch,
            Rectangle::with_size(Size::new(200.0, 100.0))
        );

        store.note_composited(outer.id(), bounds, stretch);
        assert_eq!(
            screen_bounds(&store, &inner),
            Rectangle::new(iced_core::Point::new(20.0, 10.0), Size::new(40.0, 20.0))
        );
    }

    #[test]
    fn every_nested_texture_is_placed_however_many_there_are() {
        let store = store();
        let outer = TextureCache::new();
        let inner: Vec<TextureCache> = (0..1100).map(|_| TextureCache::new()).collect();
        let at = Rectangle::new(iced_core::Point::new(10.0, 10.0), Size::new(20.0, 20.0));
        record_with_nested(&store, &outer, &inner, at);

        store.note_composited(
            outer.id(),
            Rectangle::with_size(Size::new(100.0, 100.0)),
            Transformation::translate(100.0, 0.0),
        );
        for cache in [&inner[0], &inner[1099]] {
            assert_eq!(
                screen_bounds(&store, cache),
                at + iced_core::Vector::new(100.0, 0.0)
            );
        }
    }

    #[test]
    fn a_stale_relation_leading_back_does_not_loop() {
        let store = store();
        let (a, b) = (TextureCache::new(), TextureCache::new());
        let at = Rectangle::new(iced_core::Point::new(10.0, 10.0), Size::new(20.0, 20.0));
        // `b` inside `a`, then `a` inside a newer record of `b`.
        record_with_nested(&store, &a, std::slice::from_ref(&b), at);
        b.invalidate();
        let record = store.record(&b, Size::new(100, 100), 1.0, |renderer, viewport| {
            store.note_composited(a.id(), at, Transformation::IDENTITY);
            empty(renderer, viewport)
        });
        assert_eq!(record, Record::Fresh);

        store.note_composited(
            a.id(),
            Rectangle::with_size(Size::new(100.0, 100.0)),
            Transformation::translate(5.0, 0.0),
        );
        assert_eq!(
            screen_bounds(&store, &b),
            at + iced_core::Vector::new(5.0, 0.0)
        );
    }

    #[test]
    fn entries_are_dropped_after_the_last_handle_dies() {
        let store = store();
        let cache = TextureCache::new();
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        assert_eq!(store.entries.len(), 1);

        store.begin_frame();
        assert_eq!(store.entries.len(), 1, "a live handle keeps its entry");

        drop(cache);
        store.begin_frame();
        assert_eq!(store.entries.len(), 0);
    }

    #[test]
    fn nested_renderers_are_pooled_per_nesting_depth() {
        let store = store();
        let (a, b, inner) = (
            TextureCache::new(),
            TextureCache::new(),
            TextureCache::new(),
        );

        assert_eq!(store.record(&a, SIZE, 1.0, empty), Record::Fresh);
        assert_eq!(store.record(&b, SIZE, 1.0, empty), Record::Fresh);
        assert_eq!(store.pool.len(), 1, "sequential records share one renderer");

        let outer = store.record(&a, SIZE, 2.0, |renderer, viewport| {
            assert_eq!(store.record(&inner, SIZE, 1.0, empty), Record::Fresh);
            empty(renderer, viewport)
        });
        assert_eq!(outer, Record::Fresh);
        assert_eq!(store.pool.len(), 2, "one more renderer per nesting level");
    }

    #[test]
    fn an_uncacheable_cache_has_no_handle_and_recovers() {
        let store = store();
        let cache = TextureCache::new();

        let oversize = Size::new(CPU_MAX_DIMENSION + 1, 1);
        assert_eq!(
            store.record(&cache, oversize, 1.0, empty),
            Record::Uncacheable
        );
        assert!(store.handle(cache.id()).is_none());
        assert_eq!(cache.record_count(), 0);
        assert!(!cache.is_invalidated(), "the flag is consumed either way");

        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        assert!(store.handle(cache.id()).is_some());
    }

    #[test]
    fn a_valid_texture_is_reused_until_invalidated_or_resized() {
        let store = store();
        let cache = TextureCache::new();

        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Reused);
        cache.invalidate();
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        assert_eq!(
            store.record(&cache, Size::new(5, 4), 1.0, empty),
            Record::Fresh
        );
        assert_eq!(
            store.record(&cache, Size::new(5, 4), 2.0, empty),
            Record::Fresh
        );
        assert_eq!(cache.record_count(), 4);
    }

    #[test]
    fn pixmap_bytes_are_swizzled_and_demultiplied() {
        // Premultiplied BGRA: 50 %-alpha pure red, transparent, opaque (r=30,g=20,b=10).
        let out = pixmap_to_rgba(&[0, 0, 128, 128, 0, 0, 0, 0, 10, 20, 30, 255]);
        assert_eq!(&out[..4], &[255, 0, 0, 128]);
        assert_eq!(&out[4..8], &[0, 0, 0, 0]);
        assert_eq!(&out[8..], &[30, 20, 10, 255]);
    }

    #[test]
    fn the_store_counts_rasterisations_of_its_own() {
        let store = store();
        let cache = TextureCache::new();

        assert!(store.source(cache.id()).is_none(), "never recorded");

        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        let first = store.source(cache.id()).expect("recorded");
        assert_eq!(first.size, SIZE);
        assert_eq!(first.scale, 1.0);

        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Reused);
        let second = store.source(cache.id()).expect("recorded");
        assert_eq!(second, first, "a reuse is not a new epoch");

        cache.invalidate();
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        let third = store.source(cache.id()).expect("recorded");
        assert_ne!(third, second, "a re-record is a new epoch");
    }

    #[test]
    fn a_composite_records_where_the_texture_landed_on_screen() {
        let store = store();
        let cache = TextureCache::new();
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);

        let bounds = screen_bounds(&store, &cache);
        // The unplaced map has no point in front of the eye: no bounds
        // that anything could be drawn over or found under.
        assert!(
            !crate::geometry::is_finite(bounds),
            "a texture that was never composited claims no place on screen"
        );

        let placed = Rectangle {
            x: 10.0,
            y: 20.0,
            width: 4.0,
            height: 4.0,
        };
        store.note_composited(cache.id(), placed, Transformation::IDENTITY);
        let bounds = screen_bounds(&store, &cache);
        assert_eq!(bounds, placed);

        // A re-record must not lose the placement: the texture is replaced,
        // but where it sits on screen has not moved. This is the branch a
        // blurred derivative depends on — losing it here would leave a pane
        // of glass sampling nothing.
        cache.invalidate();
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        let bounds = screen_bounds(&store, &cache);
        assert_eq!(bounds, placed, "an invalidation keeps the placement");

        // A resize reaches the same entry down a different path.
        assert_eq!(
            store.record(&cache, Size::new(5, 4), 1.0, empty),
            Record::Fresh
        );
        let bounds = screen_bounds(&store, &cache);
        assert_eq!(bounds, placed, "so does a resize");

        // An unknown or uncacheable id is a no-op, not a panic.
        store.note_composited(TextureCache::new().id(), placed, Transformation::IDENTITY);
    }

    #[test]
    fn a_cache_recovering_from_uncacheable_starts_with_no_placement() {
        let store = store();
        let cache = TextureCache::new();

        let oversize = Size::new(CPU_MAX_DIMENSION + 1, 1);
        assert_eq!(
            store.record(&cache, oversize, 1.0, empty),
            Record::Uncacheable
        );
        assert!(store.source(cache.id()).is_none(), "nothing to place");

        // The stale texture was dropped, so the new one has never been
        // composited — unlike a re-record, there is no placement to carry.
        assert_eq!(store.record(&cache, SIZE, 1.0, empty), Record::Fresh);
        let bounds = screen_bounds(&store, &cache);
        assert!(!crate::geometry::is_finite(bounds), "{bounds:?}");
    }

    use iced_core::Rectangle;

    /// A record that fills the whole texture with opaque red.
    fn red(
        mut renderer: iced_tiny_skia::Renderer,
        viewport: &iced_graphics::Viewport,
    ) -> iced_tiny_skia::Renderer {
        let bounds = Rectangle::with_size(viewport.logical_size());
        renderer.reset(bounds);
        renderer.fill_quad(
            iced_core::renderer::Quad {
                bounds,
                border: iced_core::Border::default(),
                shadow: iced_core::Shadow::default(),
                snap: false,
            },
            iced_core::Background::Color(iced_core::Color::from_rgb(1.0, 0.0, 0.0)),
        );
        renderer
    }

    const GLASS: Rectangle = Rectangle {
        x: 0.0,
        y: 0.0,
        width: 4.0,
        height: 4.0,
    };

    fn frost_of(radius: f32, downscale: u32) -> Frost {
        Frost {
            radius,
            downscale,
            corners: border::Radius::default(),
        }
    }

    /// The backdrop of `id` for a pane of glass at `glass` on a screen at
    /// scale 1, asked for the way the software renderer asks: through the
    /// inverse of the source's placement, over the whole pixels where the
    /// two overlap.
    fn frosted_at(
        store: &TinySkiaCacheStore,
        id: Id,
        frost: Frost,
        glass: Rectangle,
    ) -> Option<image::Handle> {
        store.frosted(id, frost, |placement, _window| {
            let to_source = placement.inverse()?;
            let device = glass.intersection(&placement.bounds_of(UNIT))?;
            let origin = (device.x.floor() as i32, device.y.floor() as i32);
            let size = Size::new(
                (device.x + device.width).ceil() as u32 - origin.0 as u32,
                (device.y + device.height).ceil() as u32 - origin.1 as u32,
            );
            let resample = Resample {
                w_limit: 0.0,
                to_local: to_source,
                kernel: Kernel::Bilinear,
                edge: crate::geometry::edge_scale(to_source.to_affine()?),
                corners: None,
                pane: Some(Pane {
                    w_limit: 0.0,
                    to_shape: Homography::IDENTITY,
                    shape: glass,
                    radii: [0.0; 4],
                }),
                clip: crate::clip::Planes::default(),
                owned: None,
                edges: UNIT,
                window: None,
                cut: None,
            };
            Some((resample, origin, size))
        })
    }

    /// A source recorded and composited over `GLASS`, ready to be frosted.
    fn frosted_source(store: &TinySkiaCacheStore) -> TextureCache {
        let cache = TextureCache::new();
        assert_eq!(store.record(&cache, SIZE, 1.0, red), Record::Fresh);
        store.note_composited(cache.id(), GLASS, Transformation::IDENTITY);
        cache
    }

    /// The hash kept per area slot goes with the slot: slots dropped, the
    /// next frame boundary forgets them.
    #[test]
    fn area_hashes_die_with_their_slots() {
        let store = store();
        let source = frosted_source(&store);
        let slots: Vec<TextureCache> = (0..8).map(|_| TextureCache::new()).collect();
        for slot in &slots {
            assert_eq!(store.hash_area(&source, slot), Some(true));
        }
        assert_eq!(store.hash_count(), 8);
        drop(slots);
        store.begin_frame();
        assert_eq!(store.hash_count(), 0, "hashes of dropped slots");
    }

    #[test]
    fn a_settled_frame_blurs_nothing_and_a_new_epoch_blurs_once() {
        let store = store();
        let cache = frosted_source(&store);
        let blur = frost_of(2.0, 2);

        assert!(frosted_at(&store, cache.id(), blur, GLASS).is_some());
        assert_eq!(store.blur_count(), 1);

        // Redrawing the same glass, and moving, resizing and clipping it,
        // are all free: the source is blurred whole, once.
        for glass in [
            GLASS,
            Rectangle { x: 1.0, ..GLASS },
            Rectangle {
                width: 2.0,
                ..GLASS
            },
        ] {
            assert!(frosted_at(&store, cache.id(), blur, glass).is_some());
        }
        assert_eq!(store.blur_count(), 1, "moving the glass is free");

        cache.invalidate();
        assert_eq!(store.record(&cache, SIZE, 1.0, red), Record::Fresh);
        assert!(frosted_at(&store, cache.id(), blur, GLASS).is_some());
        assert_eq!(store.blur_count(), 2, "a new source epoch re-blurs once");
    }

    #[test]
    fn one_derivative_per_radius_not_per_pane_of_glass() {
        let store = store();
        let cache = frosted_source(&store);

        let _ = frosted_at(&store, cache.id(), frost_of(2.0, 2), GLASS);
        let _ = frosted_at(&store, cache.id(), frost_of(2.0, 2), GLASS);
        assert_eq!(store.derived_len(), 1, "same radius, one derivative");
        assert_eq!(store.blur_count(), 1);

        let _ = frosted_at(&store, cache.id(), frost_of(4.0, 2), GLASS);
        assert_eq!(store.derived_len(), 2, "a second radius, a second one");
        assert_eq!(store.blur_count(), 2);
    }

    #[test]
    fn derivatives_die_with_their_source() {
        let store = store();
        let cache = frosted_source(&store);
        let _ = frosted_at(&store, cache.id(), frost_of(2.0, 2), GLASS);
        assert_eq!(store.derived_len(), 1);

        store.begin_frame();
        assert_eq!(store.derived_len(), 1, "a live handle keeps it");

        drop(cache);
        store.begin_frame();
        assert_eq!(store.derived_len(), 0);
        assert_eq!(store.entries.len(), 0);
    }

    #[test]
    fn a_derivative_nobody_draws_is_released() {
        let store = store();
        let cache = frosted_source(&store);
        let _ = frosted_at(&store, cache.id(), frost_of(2.0, 2), GLASS);

        for _ in 0..crate::blur::DERIVED_IDLE_FRAMES {
            store.begin_frame();
        }
        assert_eq!(store.derived_len(), 1, "still within its idle window");

        store.begin_frame();
        assert_eq!(store.derived_len(), 0);
    }

    #[test]
    fn glass_over_nothing_draws_nothing_and_creates_nothing() {
        let store = store();
        let blur = frost_of(2.0, 2);

        // Never recorded.
        let missing = TextureCache::new();
        assert!(frosted_at(&store, missing.id(), blur, GLASS).is_none());

        // Uncacheable.
        let oversized = TextureCache::new();
        let too_big = Size::new(CPU_MAX_DIMENSION + 1, 1);
        assert_eq!(
            store.record(&oversized, too_big, 1.0, empty),
            Record::Uncacheable
        );
        assert!(frosted_at(&store, oversized.id(), blur, GLASS).is_none());

        // Recorded but never composited: it claims no place on screen.
        let unplaced = TextureCache::new();
        assert_eq!(store.record(&unplaced, SIZE, 1.0, red), Record::Fresh);
        assert!(frosted_at(&store, unplaced.id(), blur, GLASS).is_none());

        // Composited, but the glass is somewhere else entirely.
        let elsewhere = frosted_source(&store);
        let away = Rectangle {
            x: 500.0,
            y: 500.0,
            ..GLASS
        };
        assert!(frosted_at(&store, elsewhere.id(), blur, away).is_none());

        assert_eq!(store.blur_count(), 0);
        assert_eq!(store.derived_len(), 0);
    }

    #[test]
    fn a_blur_is_measured_in_the_pixels_the_source_was_recorded_at() {
        let store = store();
        let cache = TextureCache::new();
        // `Cached::supersample(2.0)` over a window at scale 1 records at a
        // texture scale of 2: the entry's own scale, not the window's, is
        // the one a radius has to be measured in.
        assert_eq!(store.record(&cache, SIZE, 2.0, red), Record::Fresh);
        store.note_composited(cache.id(), GLASS, Transformation::IDENTITY);

        assert!(frosted_at(&store, cache.id(), frost_of(6.0, 1), GLASS).is_some());

        let blurs = store.derived_blurs();
        assert_eq!(blurs.len(), 1);
        assert_eq!(
            blurs[0].sigma_source(),
            12.0,
            "a radius of 6 logical pixels is 12 pixels of a texture recorded at scale 2"
        );
    }

    /// A pane turned with its source reads the texel drawn under each of
    /// its pixels: the resample runs through the inverse of the source's
    /// placement, so a quarter turn turns the backdrop too.
    #[test]
    fn the_backdrop_is_read_through_the_sources_own_map() {
        let store = store();
        let cache = TextureCache::new();
        // Red on the left half, transparent on the right.
        let half = |mut renderer: iced_tiny_skia::Renderer, viewport: &iced_graphics::Viewport| {
            renderer.reset(Rectangle::with_size(viewport.logical_size()));
            renderer.fill_quad(
                iced_core::renderer::Quad {
                    bounds: Rectangle::new(Point::ORIGIN, Size::new(10.0, 20.0)),
                    ..iced_core::renderer::Quad::default()
                },
                iced_core::Color::from_rgb(1.0, 0.0, 0.0),
            );
            renderer
        };
        assert_eq!(
            store.record(&cache, Size::new(20, 20), 1.0, half),
            Record::Fresh
        );
        let bounds = Rectangle::with_size(iced_core::Size::new(20.0, 20.0));
        let quarter =
            TransformAffine::with_rotation(iced_core::Degrees(90.0)).around(bounds.center());
        store.note_composited(cache.id(), bounds, quarter);

        let handle = frosted_at(&store, cache.id(), frost_of(1.0, 1), bounds).expect("overlaps");
        let image::Handle::Rgba { pixels, width, .. } = handle else {
            panic!("a resample is raw RGBA");
        };
        let alpha = |x: u32, y: u32| pixels[((y * width + x) * 4 + 3) as usize];
        // Turned clockwise, the red left half is now the top.
        assert_eq!(alpha(10, 3), 255, "the top is opaque");
        assert_eq!(alpha(10, 16), 0, "the bottom is clear");
    }
}
