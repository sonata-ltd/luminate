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
//! A compositor is a store factory. Every top-level window renderer owns a
//! private store namespace (cache entries, snapshot/frame clock and pools),
//! while sibling windows share the compositor's publication domain and, on
//! wgpu, cloned handles to the same device and engines. Nested renderers share
//! their owning window's store. A record pops a nested renderer from that
//! store's pool, rasterizes the closure into the cache's texture and pushes
//! it back; a nested record (a `Cached` inside a `Cached`) pops a second one,
//! so the pool holds one renderer per nesting depth and nothing per cache
//! except the texture itself.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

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

/// Opaque retained input for the internal grouped-glass protocol. The
/// public trait stays implementable without exposing graph/publication
/// internals; crate renderers construct semantic inputs, while direct
/// protocol tests may use [`Default`] for a root read.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct GroupedGlassInput {
    pub(crate) authored_scope: Option<Id>,
    pub(crate) publication: crate::runs::GlassPublication,
    pub(crate) picture_version: u64,
    pub(crate) backdrop: crate::runs::GlassBackdrop,
    pub(crate) additional_backdrops: Vec<crate::runs::GlassBackdrop>,
    pub(crate) post_filter: Option<GroupedGlassFilter>,
    /// Provenance, not rectangle equality: the Reader is the same authored
    /// frame as the outer P/G content. When false, Reader is an independent
    /// pane shape (for example a group whose members overflow its pane).
    pub(crate) reader_is_outer_content: bool,
}

/// The intentional C-store and authored CSS filter after a grouped backdrop.
/// The concrete renderer builds canonical local C roles and the final G
/// output plane; callers cannot provide backend resources or bypass the
/// exact group fold.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub(crate) struct GroupedGlassFilter {
    pub(crate) filter: iced_animate::filter::FilterList,
    pub(crate) source_bounds: Rectangle,
    pub(crate) output_bounds: Rectangle,
    pub(crate) output_content: Rectangle,
    /// Bounded windows of the one logical C→G operation. A fitting
    /// filter has one part. Oversized G keeps one shared output lattice and
    /// half-open ownership while each part stores only its required C input
    /// and filtered output (including reconstruction gutters).
    pub(crate) parts: Vec<GroupedGlassFilterPart>,
}

#[doc(hidden)]
#[derive(Debug, Clone)]
pub(crate) struct GroupedGlassFilterPart {
    pub(crate) job: crate::effect::FilterJob,
    pub(crate) source_bounds: Rectangle,
    /// The finite C read is larger than one backend texture. The adapters
    /// must consume it through bounded source windows and the exact streamed
    /// executor; they may not allocate `source_bounds` as one target.
    pub(crate) streamed: bool,
    /// Storage bounds of this filtered window, including its gutter.
    pub(crate) output_bounds: Rectangle,
    /// The half-open portion of the logical G lattice this window owns.
    pub(crate) owned: Rectangle,
}

/// One immutable part of a source-owned snapshot used by
/// [`FrostedSnapshotInput`]. `grid` is in the snapshot's canonical source
/// texel lattice, never the current reader target.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct FrostedSnapshotWindow {
    pub(crate) cache: TextureCache,
    pub(crate) size: Size<u32>,
    pub(crate) grid: (i32, i32),
    /// This part's original half-open source-layout ownership rectangle.
    /// `None` only for legacy whole textures without partition metadata.
    pub(crate) owned: Option<[f32; 4]>,
}

/// Opaque retained input for a possibly multipart source snapshot. Concrete
/// backends derive the current target and canonical lattice placement when
/// enqueued; no transient backend view or prefiltered picture is stored.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct FrostedSnapshotInput {
    pub(crate) identity: Id,
    /// Stable public named-source identity; window cache IDs are immutable
    /// storage allocations and may be replaced between versions.
    pub(crate) source: Id,
    pub(crate) windows: Vec<FrostedSnapshotWindow>,
    pub(crate) pixels: std::sync::Arc<crate::snapshot_mip::Pixels>,
    pub(crate) extent: Rectangle,
    pub(crate) scale: f32,
    /// Exact per-reader anchor→source mapping. Consumers compose its inverse
    /// with the current pane- or window-anchor→target map.
    pub(crate) placement: crate::node::ResolvedPlacement,
    pub(crate) quality: FilterQuality,
    pub(crate) version: crate::node::SnapshotVersion,
}

impl GroupedGlassInput {
    pub(crate) fn new(
        publication: crate::runs::GlassPublication,
        picture_version: u64,
        backdrop: crate::runs::GlassBackdrop,
    ) -> Self {
        Self {
            publication,
            picture_version,
            backdrop,
            authored_scope: None,
            additional_backdrops: Vec::new(),
            post_filter: None,
            reader_is_outer_content: true,
        }
    }

    pub(crate) fn in_authored_scope(mut self, scope: Option<Id>) -> Self {
        self.authored_scope = scope;
        self
    }

    pub(crate) fn with_post_filter(mut self, filter: GroupedGlassFilter) -> Self {
        self.post_filter = Some(filter);
        self
    }

    pub(crate) fn with_backdrops(
        mut self,
        backdrops: impl IntoIterator<Item = crate::runs::GlassBackdrop>,
    ) -> Self {
        self.additional_backdrops.extend(backdrops);
        self
    }

    pub(crate) fn with_reader_frame(mut self, is_outer_content: bool) -> Self {
        self.reader_is_outer_content = is_outer_content;
        self
    }
}

impl Default for GroupedGlassInput {
    fn default() -> Self {
        Self::new(
            crate::runs::GlassPublication::default(),
            0,
            crate::runs::GlassBackdrop::Root,
        )
    }
}

/// How a pane of frosted glass filters what it reads.
///
/// Grouped rather than passed as loose scalars because they answer one
/// question — *what filter* — while the rest of
/// [`draw_frosted`](TextureRenderer::draw_frosted)'s arguments answer
/// *where* and *how opaque*. Callers build it with a struct literal, so a
/// new field is a breaking change wherever it is added.
///
/// The chain runs on the shared kernel of
/// [`iced_animate::filter`]: a true Gaussian (Filter Effects 1's
/// `feGaussianBlur`), reduced where it is wide within a measured bound,
/// identical on both backends (item 4, Q4/Q5).
#[derive(Debug, Clone, PartialEq)]
pub struct Frost {
    /// The standard deviation of the blur, in **logical** pixels, run first.
    /// Zero is no blur; negative and non-finite values draw nothing, as
    /// does zero with an empty [`filter`](Self::filter).
    pub radius: f32,
    /// Corners of the pane itself, in **logical** pixels. Zero is a
    /// rectangle.
    ///
    /// Named apart from `radius` above because the two are different
    /// quantities: that one is how far the blur reaches, this one is the
    /// shape it is cut to. It shapes the glass, not the backdrop behind it —
    /// a blur spreads outwards, so an opaque source under a rounded pane
    /// would otherwise bleed past the rounding with nothing to clip it back.
    pub corners: border::Radius,
    /// CSS filter functions run after the blur, in order, on what the pane
    /// reads (as `backdrop-filter` does): see
    /// [`FilterList`](iced_animate::filter::FilterList).
    pub filter: iced_animate::filter::FilterList,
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
    /// have been snapped by the caller where it can be (`Cached` and `Pager`
    /// do); the backends do not re-snap it, and read the one texel each
    /// device pixel's centre falls in, under any map (D45, D54).
    /// [`TextureRenderer::read_quality`] is what to pass for the renderer's
    /// own tier.
    ///
    /// Named `filter` before item 4: CSS filters are
    /// [`Layer::filter`](crate::Layer::filter) now.
    pub quality: FilterQuality,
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
    /// Authored warp frame, captured before P/G storage grows for overflow.
    /// Direct texture callers without an authored layer use their content.
    pub(crate) warp_frame: Option<Rectangle>,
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
    /// Whether it is cut to its `content` rectangle in its own frame —
    /// straight edges as well as corners, ramping across one device pixel
    /// by the distance on screen — exactly as a pane of frosted glass is
    /// cut to its pane (`frosted`): a pane's backdrop drawn in its grid,
    /// whose texture covers the pane's box in whole texels (D28).
    pub(crate) to_content: bool,
    /// `draw_cached`'s clip is the renderer-owned viewport/allocation
    /// boundary, not an authored painted edge. Crate-internal provenance:
    /// it survives capture/replay with the composite.
    pub(crate) viewport_clip: bool,
    /// Nonzero only for pieces of the same semantic draw. Preserved by capture.
    pub(crate) sample_family: u64,
    pub(crate) sample_grid: Option<crate::sampling::SourceGrid>,
    /// D44 R2-F's immutable content-version owner. All storage windows of
    /// one logical snapshot draw carry the same owner.
    pub(crate) snapshot: Option<crate::snapshot_mip::Sampling>,
}

impl Composite {
    /// Opaque, square, unwarped and untransformed: the texture painted
    /// exactly as it was recorded, through `quality`.
    #[must_use]
    pub const fn new(quality: FilterQuality) -> Self {
        Self {
            transform: Transform::IDENTITY,
            opacity: 1.0,
            quality,
            corners: border::Radius {
                top_left: 0.0,
                top_right: 0.0,
                bottom_right: 0.0,
                bottom_left: 0.0,
            },
            warp: Warp::None,
            warp_frame: None,
            clip: None,
            owned: None,
            cut: None,
            to_content: false,
            viewport_clip: false,
            sample_family: 0,
            sample_grid: None,
            snapshot: None,
        }
    }

    #[must_use]
    pub(crate) fn snapshot(mut self, sampling: crate::snapshot_mip::Sampling) -> Self {
        self.snapshot = Some(sampling);
        self
    }

    /// Tags `draw_cached`'s clip as the renderer-owned viewport rather than
    /// an authored painted edge. Only the retained-scene traversal, which
    /// carries those inputs separately, may set this.
    #[must_use]
    pub(crate) fn in_viewport(mut self) -> Self {
        self.viewport_clip = true;
        self
    }

    /// Cuts the composite to its content as a pane of glass is cut; see
    /// the field `to_content`.
    #[must_use]
    pub(crate) fn cut_to_content(mut self) -> Self {
        self.to_content = true;
        self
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

    /// Sets the [`quality`](Self::quality).
    #[must_use]
    pub fn quality(mut self, quality: FilterQuality) -> Self {
        self.quality = quality;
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

    pub(crate) fn warp_frame(&self, content: Rectangle) -> Rectangle {
        self.warp_frame.unwrap_or(content)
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
/// Widgets that compose retained layers or sample immutable sources additionally
/// require [`SnapshotRenderer`].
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

    /// The quality a [`Composite`] of this renderer's tier reads with: the
    /// [`set_filter_quality`](crate::set_filter_quality) override if one is
    /// set, else [`filter_quality`](Self::filter_quality) but that an
    /// automatic [`FilterQuality::Snap`] (a software adapter's) reads as
    /// [`FilterQuality::Bilinear`]. A composite built with `Snap` reads the
    /// nearest texel; one that should look as this renderer's tier does
    /// takes this instead.
    #[must_use]
    fn read_quality(&self) -> FilterQuality {
        crate::filter::filter_quality().unwrap_or_else(|| self.filter_quality().automatic_reads())
    }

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

    /// [`record`](Self::record) into a window of a larger device grid: the
    /// texture holds that grid's pixels from `grid` (whole device pixels)
    /// on, so its first pixel is the grid's pixel `grid`. Every device
    /// position the renderer computes inside `f` — where a composite, a
    /// pane of glass or a 3D context lands, what it samples there, its
    /// clip, its edges — is computed in the grid, as a recording of the
    /// whole grid computes it, and only the finished raster (or, on
    /// `wgpu`, the fragment's own pixel) is moved by `grid`, by whole
    /// pixels. So the windows of one grid, recorded apart, hold exactly the
    /// pixels a recording of the whole would (a snapshot taken in parts or
    /// tiles, D28), whatever the scale.
    ///
    /// Coordinates inside `f` are the grid's logical pixels, `(0, 0)` at
    /// the grid's top-left. What `iced` itself rasterises (a live display
    /// list's quads, text, meshes) is placed through its own `f32`
    /// transformation, moved by `grid`, and is not covered by that
    /// guarantee. `grid` `(0, 0)` is [`record`](Self::record).
    fn record_in_grid(
        &mut self,
        cache: &TextureCache,
        size: Size<u32>,
        scale_factor: f32,
        grid: (i32, i32),
        f: impl FnOnce(&mut Self),
    ) -> Record;

    /// Whether this exact store version contains a directly recorded reader
    /// awaiting its external projection. Ordinary ancestors are not marked.
    #[doc(hidden)]
    fn reader_derived(&self, _cache: &TextureCache) -> bool {
        false
    }

    /// An immutable native lattice for that reader's first external read.
    #[doc(hidden)]
    fn reader_sampling(&self, _cache: &TextureCache) -> Option<crate::ReaderSampling> {
        None
    }

    /// Carries the direct reader provenance through its intentional C store.
    /// This is called by the reader's producer, never by an ordinary ancestor.
    #[doc(hidden)]
    fn mark_reader_recording(&self) {}

    /// Preserve a direct reader's lineage through an intentional exact
    /// store, such as a streamed CSS filter's output import.
    #[doc(hidden)]
    fn inherit_reader_provenance(&self, _source: &TextureCache, _target: &TextureCache) {}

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

    /// Draws a cached texture cut only by the renderer-owned viewport.
    /// Unlike [`draw_cached`](Self::draw_cached), that rectangle is a
    /// conservative allocation/culling boundary, not a painted edge. The
    /// retained scene uses this crate-internal protocol because it carries
    /// authored polygon clips in `Composite` independently.
    #[doc(hidden)]
    fn draw_cached_in_viewport(
        &mut self,
        cache: &TextureCache,
        bounds: Rectangle,
        content: Rectangle,
        viewport: Rectangle,
        composite: Composite,
    ) {
        self.draw_cached(cache, bounds, content, viewport, composite.in_viewport());
    }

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

    /// [`Self::draw_frosted`] where `clip` is the widget traversal's
    /// generated `bounds ∩ viewport` allocation/culling rectangle. The
    /// renderer may grow that allocation for exact area support, while
    /// authored ancestor clips remain in its clip stack. Direct calls stay
    /// semantic by using [`Self::draw_frosted`].
    fn draw_frosted_in_viewport(
        &mut self,
        source: &TextureCache,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    ) {
        self.draw_frosted(source, bounds, clip, transform, opacity, frost);
    }

    /// Opens a passive authored backdrop root around actual painting.
    #[doc(hidden)]
    fn begin_authored_root(&mut self, _scope: Id) -> bool {
        false
    }

    /// Closes an authored root opened by `begin_authored_root`.
    #[doc(hidden)]
    fn end_authored_root(&mut self) {}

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

    /// Draws `planes` as a 3D context in the current space, clipped to
    /// `clip`. Projected footprints include rounded corners and the near
    /// cut. Hidden back faces and planes without a recorded texture contribute
    /// nothing. Within the context, planes blend back to front by depth at
    /// each point, with painting order breaking coplanar ties.
    ///
    /// Each plane is shaded once per device pixel through its inverse map.
    /// The pixel combines the resulting blends in proportion to the area
    /// over which each applies, including where intersecting planes change
    /// order. Both built-in backends estimate these areas for dense overlaps
    /// of curved edges using 1,024 shared visibility samples per pixel.
    ///
    /// When every plane carries a [`piece`](crate::ContextPlane::piece),
    /// the planes are pieces already ordered: each is drawn cut to its
    /// piece (and its clip), in the order given, not ordered again. A
    /// context with a backdrop filter on a plane is drawn so, each piece of
    /// that plane with its own backdrop.
    fn draw_context(&mut self, planes: &[crate::ContextPlane], clip: Rectangle);

    /// D93: a fresh painting-order block of the composition run being
    /// assembled (see `runs.rs`): one per flat composite, one for all the
    /// planes of a 3D context. Crate-internal protocol; a third-party
    /// renderer keeps the default.
    #[doc(hidden)]
    fn next_block(&mut self) -> u32 {
        0
    }

    /// D93: appends `element` to the composition run being assembled, cut
    /// to `clip` (current space, as [`draw_cached`](Self::draw_cached)'s).
    /// The run is stored once, at its boundary. The default draws the
    /// element alone, at once.
    #[doc(hidden)]
    fn push_run_element(&mut self, element: crate::runs::RunElement, clip: Rectangle) {
        self.draw_context(&[element.plane], clip);
    }

    /// D93: ends the composition run being assembled, storing it now.
    #[doc(hidden)]
    fn end_run(&mut self) {}

    /// D94/D108/D109: prepares the exact pieces, reader tiles and spatial
    /// dependencies of every glass plane in one composition run. The root
    /// cache in `run` supplies stable target identity; an implementation
    /// must separately preserve or replay the destination prefix that was
    /// accumulated before the run.
    #[doc(hidden)]
    #[allow(private_interfaces)]
    fn prepare_glass_scene(
        &mut self,
        _run: &crate::runs::Run,
        _to_device: TransformAffine,
    ) -> Result<crate::glass_graph::RunScene, crate::glass_graph::ResolveError> {
        Err(crate::glass_graph::ResolveError::unsupported(
            self.backend(),
        ))
    }

    /// Evaluates a validated exclusion-keyed plan using the prepared scene
    /// and the run's preserved destination prefix. The default is an
    /// explicit unsupported result; callers must never reinterpret it as
    /// source-over.
    #[doc(hidden)]
    #[allow(private_interfaces)]
    fn evaluate_glass_plan(
        &mut self,
        _run: &crate::runs::Run,
        _scene: &crate::glass_graph::RunScene,
        _plan: &crate::glass_graph::Plan,
        _to_device: TransformAffine,
    ) -> Result<Vec<crate::runs::GlassPicture>, crate::glass_graph::ResolveError> {
        Err(crate::glass_graph::ResolveError::unsupported(
            self.backend(),
        ))
    }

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

    /// Runs a CSS filter ([`Layer::filter`](crate::Layer::filter)) on the
    /// texture of `source` into `target`: `target` becomes a texture of
    /// [`job.size()`](crate::effect::FilterJob::size) texels at the job's
    /// scale, its first texel the source's texel at the job's offset. The
    /// [`anchor`](crate::effect::FilterJob::anchor) places source texel
    /// `(0, 0)` in the filter plan's sampling grid. Both
    /// in-tree backends run the same arithmetic (`iced_animate::filter`'s
    /// plan, `f32` intermediates). `false` if `source` has no texture or the
    /// backend cannot filter.
    ///
    /// Required, with no default: a renderer that cannot filter would draw a
    /// filtered layer as something it is not, so one outside this crate must
    /// say how it filters (`iced_animate::filter::Plan::run` on the
    /// texture's texels is the reference arithmetic) rather than fall back
    /// silently.
    fn filter_texture(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        job: &crate::effect::FilterJob,
    ) -> bool;

    /// Hashes `source`'s texture (`hash.rs`) and compares the hash with the
    /// one last kept for `slot`, keeping the new one: whether a re-drawn area
    /// of content changed. `Some` when the answer is known now (the
    /// software backend); `None` when it is left on the GPU (wgpu), where a
    /// [`reduce`](Self::reduce) gated on `slot` writes only if it changed and
    /// the answer is read back later, without waiting.
    fn hash_area(&mut self, source: &TextureCache, slot: &TextureCache) -> Option<bool>;

    /// Compares the textures of `a` and `b` exactly — every stored value of
    /// every texel, alpha included, and their sizes, scales and formats; no
    /// hash — and says whether anything differs (D12). `Some` when it is
    /// decided now (the software backend; a texture missing, or sizes or
    /// scales that differ); `None` when it is left on the GPU (wgpu): a
    /// reduction to one "any value changed" flag, read back
    /// asynchronously, never waited for, and delivered later by
    /// [`take_changes`](Self::take_changes) under `tag`.
    ///
    /// Required, with no default: a renderer that cannot tell would leave a
    /// feedback read either running forever or stopped too early.
    fn compare_textures(&mut self, a: &TextureCache, b: &TextureCache, tag: u64) -> Option<bool>;

    /// The comparisons ([`compare_textures`](Self::compare_textures)) the
    /// GPU has decided since the last call, by tag: `true` where anything
    /// differs. Never waits.
    fn take_changes(&mut self) -> Vec<(u64, bool)>;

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

    /// Where the texture this renderer records into starts in the device
    /// grid its drawing computes in, in whole device pixels: the `grid` of
    /// [`record_in_grid`](Self::record_in_grid), `(0, 0)` for
    /// [`record`](Self::record) and outside any recording. A map into that
    /// grid, less this offset, is into the texture's own pixels.
    fn recording_grid(&self) -> (i32, i32) {
        (0, 0)
    }

    /// Where the texture of `cache` was last placed on screen: the map from
    /// its normalised coordinates (`0..1` across it) to device pixels,
    /// through every texture it was composited into. `None` if it never was.
    fn placement_of(&self, cache: crate::TextureCacheId) -> Option<Homography>;

    /// Whether this store still contains only records older than `epoch`.
    /// Used only to admit a local first demand before drawing after begin.
    #[doc(hidden)]
    fn records_precede(&self, _epoch: u64) -> bool {
        false
    }

    /// The size and scale `cache`'s texture was last recorded at; `None`
    /// when the store holds none for it (never recorded, or uncacheable).
    fn recorded_of(&self, cache: &TextureCache) -> Option<(Size<u32>, f32)>;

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
    ///
    /// A renderer that supports filters must accept at least 5 × 5 pixels:
    /// one owned output texel plus the exact two-texel reconstruction gutter
    /// on each side. Smaller limits are an unsupported renderer capability,
    /// not the ordinary oversized-content case (which is partitioned).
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

    /// Completed presents and screenshots so far. A target mismatch ends
    /// the pending draw without advancing this clock. The default never moves.
    fn frame(&self) -> u64 {
        0
    }

    /// Which frame count [`frame`](Self::frame) is: renderers sharing one
    /// store (one window's) answer alike, others differently. What one
    /// window's frame boundary may publish (a feedback read's picture, D8)
    /// is only what that window's renderer drew. The default: one count.
    fn frames_of(&self) -> usize {
        0
    }

    /// Runs `f`, keeping what it draws in a [`DisplayList`](crate::DisplayList)
    /// instead of drawing it: every call, layers and transformations
    /// included, in order. Records made inside `f` still record. A
    /// [`Layer`](crate::Layer) keeps its content this way, to draw it again
    /// — live, or into the tiles of content too large for one texture —
    /// without visiting the widget.
    ///
    /// Custom renderers keep their commands in a private payload type with
    /// [`DisplayList::from_payload`](crate::DisplayList::from_payload). Return
    /// [`DisplayList::unreplayable`](crate::DisplayList::unreplayable) when
    /// any operation cannot be retained.
    fn capture(&mut self, f: impl FnOnce(&mut Self)) -> crate::DisplayList;

    /// Draws `list` again, as captured, in the current space. Returns
    /// whether it could: `false` for a list another backend captured, or
    /// one holding a call that could not be kept (a text editor's buffer, a
    /// canvas's geometry), which then draws nothing.
    /// [`DisplayList::payload`](crate::DisplayList::payload) checks for a
    /// complete recording of the expected type before the first draw.
    fn replay(&mut self, list: &crate::DisplayList) -> bool;
}

mod sealed {
    pub trait Sealed {}
}

/// Texture renderer with immutable source publication and sampling.
///
/// Use this bound for generic widgets that draw a [`Layer`](crate::Layer)
/// or [`Frosted`](crate::Frosted). The crate's wgpu and tiny-skia renderers
/// and their fallback implement it. The capability is sealed because capture,
/// frame-boundary publication, transfer, and replay share private store state.
/// Custom renderers can implement [`TextureRenderer`] for ordinary texture
/// operations and reporting containers.
///
/// ```
/// use iced_core::{Element, Theme};
/// use iced_texture_cache::{SnapshotRenderer, TextureCache, frosted};
///
/// fn pane<R: SnapshotRenderer + 'static>() -> Element<'static, (), Theme, R> {
///     frosted(TextureCache::new()).radius(4.0).into()
/// }
/// ```
///
/// The compiler checks the capability when a pane is converted to an element.
///
/// ```compile_fail,E0277
/// use iced_core::{Element, Theme};
/// use iced_texture_cache::{TextureCache, TextureRenderer, frosted};
///
/// fn pane<R: TextureRenderer + 'static>() -> Element<'static, (), Theme, R> {
///     frosted(TextureCache::new()).radius(4.0).into()
/// }
/// ```
pub trait SnapshotRenderer: TextureRenderer + sealed::Sealed {
    /// Enqueues a source-owned immutable snapshot as one logical pane of
    /// glass, including every window of a multipart snapshot. Implementors
    /// must filter the coherent source once and fold the pane once; drawing
    /// windows independently changes overlap, edge and opacity semantics.
    #[doc(hidden)]
    fn draw_frosted_snapshot(
        &mut self,
        input: &FrostedSnapshotInput,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    );

    /// Resolves a coherent multipart snapshot into this renderer's current
    /// target without copying it into a synthetic whole texture. Grouped
    /// named readers use the same D20/D21 placement as standalone Frosted.
    #[doc(hidden)]
    fn resolve_frosted_snapshot_sources(
        &self,
        input: &FrostedSnapshotInput,
        pane: Rectangle,
        transform: Transform,
    ) -> Option<Vec<crate::node::NamedGlassSource>>;

    /// Enqueues one grouped layer whose backdrop is glass without first
    /// baking that backdrop into the group's cached picture. `picture` is
    /// only the layer and its members; `pane_bounds` is the independent
    /// reader box. `source == None` reads the accumulated backdrop root.
    /// A named source has already undergone the retained scene's D19/D20
    /// live-or-published selection.
    ///
    /// Returns `false` only when a selected named source is unavailable in
    /// this target. The caller then draws the picture ordinarily: that is
    /// the specified first/closed-source transparent-backdrop lifecycle,
    /// not a substitute for an available glass operation.
    #[doc(hidden)]
    #[allow(private_interfaces, clippy::too_many_arguments)]
    fn draw_grouped_glass(
        &mut self,
        identity: Id,
        input: GroupedGlassInput,
        picture: &TextureCache,
        picture_bounds: Rectangle,
        picture_content: Rectangle,
        pane_bounds: Rectangle,
        clip: Rectangle,
        composite: Composite,
        frost: Frost,
        mirror: bool,
    ) -> bool;

    /// D44 R2-F: like [`reduce`](TextureRenderer::reduce), but averages the backend's
    /// native encoded storage bytes. This is snapshot/read-pipeline mip
    /// construction, never ordinary linear-light layer LOD.
    #[allow(clippy::too_many_arguments)]
    fn snapshot_reduce(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
    ) -> bool;

    /// The source snapshots (D19) this renderer's frame boundaries take and
    /// its snapshot reads sample, kept with its texture store (D22):
    /// renderers sharing one store share them, and they are freed with the
    /// store. A backend keeps one [`SnapshotStore`](crate::SnapshotStore)
    /// per store and answers it here; its
    /// [`id`](crate::SnapshotStore::id) is what
    /// [`frames_of`](TextureRenderer::frames_of) answers.
    fn snapshots(&self) -> &crate::SnapshotStore;

    /// Refreshes one reader tree's exact publication interest. The lease is
    /// dropped with that reader; retaining a TextureCache handle alone never
    /// keeps a publisher capturing or transferring it.
    #[doc(hidden)]
    fn refresh_source_publication_interest(
        &self,
        source: &TextureCache,
        publisher: Option<crate::effect::Publisher>,
        uses_placement: bool,
        interest: &mut Option<crate::PublicationInterest>,
    );

    /// Sources this renderer must capture for foreign readers. Requests are
    /// coalesced by source identity; they do not themselves make a partial
    /// publication eligible.
    #[doc(hidden)]
    fn demanded_source_publications(&self) -> Vec<crate::PublicationDemand>;

    /// Publishes one complete immutable payload after every image and its
    /// coherent content/placement metadata are available.
    #[doc(hidden)]
    fn publish_source_transfer(&self, transfer: crate::TransferSnapshot) -> bool;

    /// Whether this version still needs an export/completion attempt.
    #[doc(hidden)]
    fn source_transfer_needed(&self, source: Id, version: crate::node::SnapshotVersion) -> bool;

    /// The complete payload selected at this renderer's frozen frame
    /// boundary. `Err(n)` is an explicit `n`-candidate ambiguity.
    #[doc(hidden)]
    fn source_transfer_at_boundary(
        &self,
        source: Id,
        publisher: Option<crate::effect::Publisher>,
    ) -> Result<Option<crate::ResolvedTransfer>, usize>;

    /// Whether a new local read can be admitted at the pre-draw reset using
    /// only this frame's frozen publisher eligibility. The zero version is
    /// an eligible source that has never had a local publication.
    #[doc(hidden)]
    fn late_local_source_version(&self, source: Id) -> Option<crate::node::SnapshotVersion>;

    /// Adds one previously unavailable local source to this reader boundary.
    /// Foreign completions and publisher registrations remain frozen.
    #[doc(hidden)]
    fn publish_late_local_source(&self, transfer: crate::TransferSnapshot) -> bool;

    /// Freezes every complete publication and claim generation for the
    /// reader frame after this store has adopted/exported its prior frame.
    #[doc(hidden)]
    fn freeze_source_publication_boundary(&self);

    /// Exports one immutable cache texture into the backend-independent
    /// premultiplied encoded-RGBA transport representation.
    #[doc(hidden)]
    fn export_transfer_image(&self, texture: &TextureCache) -> Option<crate::TransferImage>;

    /// Imports a canonical transport image into this renderer's private
    /// cache namespace without changing its bytes or scale.
    #[doc(hidden)]
    fn import_transfer_image(&self, image: &crate::TransferImage) -> Option<TextureCache>;

    /// Completes and publishes one coherent source snapshot. The default is
    /// synchronous for CPU renderers. GPU renderers override this to
    /// stage every image asynchronously and publish only after all maps
    /// complete.
    #[doc(hidden)]
    fn complete_source_transfer(
        &self,
        mut transfer: crate::TransferSnapshot,
        textures: &[TextureCache],
    ) -> bool {
        let Some(images) = textures
            .iter()
            .map(|texture| self.export_transfer_image(texture))
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        transfer.images = std::sync::Arc::from(images);
        self.publish_source_transfer(transfer)
    }
}

#[cfg(feature = "wgpu")]
impl sealed::Sealed for crate::WgpuRenderer {}

#[cfg(feature = "tiny-skia")]
impl sealed::Sealed for crate::TinySkiaRenderer {}

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
impl sealed::Sealed for crate::Renderer {}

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

/// A pane of glass's derivative of its source, as a store's `frosted` gives
/// it.
#[derive(Debug)]
pub(crate) enum Derivative<T> {
    /// Built (or kept), and what the pane reads it through.
    Ready(T),
    /// The source grown by the chain's reach (D13) is larger than one
    /// texture: the pane reads the source in cells instead
    /// (`node::draw_frosted_tiled`), which cover the same extent. The
    /// source as glass reads it — its texture (a layer's flattened picture
    /// when one was noted), size, scale and placement — for a source no
    /// layer drew (`node::draw_frosted_oversized`).
    Oversized(OversizedSource),
}

/// What [`Derivative::Oversized`] carries: the texture glass reads, its
/// size in texels, the scale it was recorded at and where it was last
/// composited (from its normalised coordinates to the screen).
#[derive(Debug, Clone, Copy)]
pub(crate) struct OversizedSource {
    pub(crate) id: Id,
    pub(crate) size: Size<u32>,
    pub(crate) scale: f32,
    pub(crate) placement: Homography,
}

/// What a pane of glass's derivative of a source of `size` texels covers,
/// in the source's texels, and the placement it is read through (D13).
///
/// A source that is all of what it is placed over (`window` `None`): the
/// source grown by the whole chain's reach ([`FrostPlan::grown`]), so the
/// filter's spill past the source is drawn as the grid path draws it, and
/// the placement grown to match — the derivative's normalised coordinates
/// mapped onto the source's, `u = (x0 + u′·w′) / w`. A glass input cut from
/// a tiled layer (a window of its grid): the source's own texels and
/// placement, since its cells already cover the grown extent
/// (`draw_frosted_tiled`). `None` when the grown derivative does not `fit`
/// one texture, or is empty.
///
/// [`FrostPlan::grown`]: crate::effect::FrostPlan::grown
fn derivative_extent(
    resolved: &crate::effect::FrostPlan,
    size: Size<u32>,
    placement: Homography,
    window: Option<[f32; 4]>,
    anchor: (i64, i64),
    fits: impl Fn(Size<u32>) -> bool,
) -> Option<(iced_animate::filter::chain::TexelRect, Homography)> {
    use iced_animate::filter::chain::TexelRect;
    let own = TexelRect::new(0, 0, i64::from(size.width), i64::from(size.height));
    if window.is_some() {
        return Some((own, placement));
    }
    let grown = resolved.grown(size, anchor)?;
    let (width, height) = (grown.x1 - grown.x0, grown.y1 - grown.y0);
    let derivative = Size::new(u32::try_from(width).ok()?, u32::try_from(height).ok()?);
    if !fits(derivative) {
        return None;
    }
    // In `f64`, then the map's own `f32`: offsets and sizes are whole
    // texels, exact in either.
    let (w, h) = (f64::from(size.width.max(1)), f64::from(size.height.max(1)));
    let grow = iced_animate::transform::Affine::with_translation(iced_core::Vector::new(
        (grown.x0 as f64 / w) as f32,
        (grown.y0 as f64 / h) as f32,
    )) * iced_animate::transform::Affine::with_scale(
        (width as f64 / w) as f32,
        (height as f64 / h) as f32,
    );
    Some((grown, placement * Homography::from(grow)))
}

/// Where a pane of glass's source lies in the device lattice its readers
/// filter in, as the anchor of its derivative's reductions
/// ([`FilterJob::with_anchor`](crate::effect::FilterJob::with_anchor), D44
/// point 3, D57.0): its texel `(0, 0)`'s device pixel, when `placement`
/// puts each texel exactly on one device pixel (a whole translation at unit
/// scale), so that glass reduces the texels a pane's grid reduces. Any other
/// placement (fractional, scaled, turned), and a glass input cut from a
/// tiled layer (`window`): `(0, 0)`, the source's own corner, as before;
/// glass resamples there anyway (D56, canonical glass, is not built).
fn lattice_anchor(placement: Homography, size: Size<u32>, window: Option<[f32; 4]>) -> (i64, i64) {
    if window.is_some() {
        return (0, 0);
    }
    on_device_lattice(placement, size).unwrap_or((0, 0))
}

/// Where a texture of `size` texels lies on the lattice of the pixels
/// `placement` maps into (its normalised coordinates to those pixels:
/// device pixels for `node::glass_order_differs`; the store's own logical
/// ones for `lattice_anchor`, which so fires at scale 1 only), when it puts each
/// texel exactly on one device pixel — a whole translation at unit scale —
/// as the device pixel of its texel `(0, 0)`; `None` for any other
/// placement (fractional, scaled, turned, perspective). Where it is
/// `Some`, glass and the pane's grid read the same texels with the same
/// arithmetic (D57.0); elsewhere glass filters before it resamples (D84).
pub(crate) fn on_device_lattice(placement: Homography, size: Size<u32>) -> Option<(i64, i64)> {
    let affine = placement.to_affine()?;
    // `[sx, ky, kx, sy, tx, ty]`: scales, skews, translation.
    let [sx, ky, kx, sy, tx, ty] = affine.to_array();
    #[allow(clippy::float_cmp, clippy::cast_precision_loss)] // exactness is the test
    let whole = ky == 0.0
        && kx == 0.0
        && sx == size.width as f32
        && sy == size.height as f32
        && tx.is_finite()
        && ty.is_finite()
        && tx.fract() == 0.0
        && ty.fract() == 0.0
        && tx.abs() < 16_777_216.0
        && ty.abs() < 16_777_216.0;
    #[allow(clippy::cast_possible_truncation)] // whole and below 2^24
    whole.then_some((tx as i64, ty as i64))
}

/// What a pane of glass reads, for D56's canonical glass
/// (`node::draw_canonical_glass`): the texture itself (a layer's flattened
/// picture when one was noted), its size in texels, the scale it was
/// recorded at, where it was last placed (its normalised coordinates to the
/// window's logical pixels), the epoch of its last rasterisation, and the
/// window of a tiled layer's grid it is, if it is a glass input cut from
/// one. The handle is only held while the pane is drawn.
#[derive(Debug, Clone)]
pub(crate) struct GlassRead {
    pub(crate) cache: TextureCache,
    pub(crate) size: Size<u32>,
    pub(crate) scale: f32,
    pub(crate) placement: Homography,
    /// The recording `placement` is in the own logical pixels of, if it was
    /// placed inside one not composited since (`None`: the window's).
    pub(crate) placed_in: Option<Id>,
    pub(crate) epoch: u64,
    pub(crate) window: Option<[f32; 4]>,
}

/// Where a texture was last placed ([`TextureRenderer::placed_within`]):
/// its normalised coordinates to the logical pixels of `within`'s texture
/// (its own, from its corner), or of the window when `within` is `None`
/// ([`Nesting::placed_in`]); and its size in texels and recorded scale.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlacedTexture {
    pub(crate) placement: Homography,
    pub(crate) within: Option<Id>,
    pub(crate) size: Size<u32>,
    pub(crate) scale: f32,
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

thread_local! {
    static PLACING_PAUSED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Whether composites describe new scene placements. Replaying a scene
/// into a snapshot preserves the placements of its textures and layers.
pub(crate) fn placing() -> bool {
    PLACING_PAUSED.with(std::cell::Cell::get) == 0
}

/// Runs `f`, a capture of sources drawn where they lie (a backdrop's or a
/// frame boundary's snapshot, `node::Behind::draw`), without noting where
/// the textures it composites are placed: the capture is no new placement of
/// them. Noted, a texture source drawn into its reader's snapshot was placed
/// inside that snapshot, so the next snapshot read it from there — moved by
/// the snapshot's own offset each frame (D11).
pub(crate) fn without_placing<T>(f: impl FnOnce() -> T) -> T {
    struct Resume;
    impl Drop for Resume {
        fn drop(&mut self) {
            PLACING_PAUSED.with(|paused| paused.set(paused.get() - 1));
        }
    }
    PLACING_PAUSED.with(|paused| paused.set(paused.get() + 1));
    let _resume = Resume;
    f()
}

/// The backend-independent half of a store: entries by cache id.
struct Entries<T> {
    map: Mutex<HashMap<Id, Entry<T>>>,
    /// The frame each texture was last recorded, composited or read in
    /// (see [`Entries::touch`]), and the frame now: what
    /// [`Entries::release_idle`] goes by.
    used: Mutex<HashMap<Id, u64>>,
    frame: Arc<std::sync::atomic::AtomicU64>,
    /// Textures no way of drawing needs kept (see
    /// [`Entries::set_evictable`]): freed once a frame passes unused.
    evictable: Mutex<std::collections::HashSet<Id>>,
    nesting: Mutex<Nesting>,
    /// Panes of glass over a layer read its flattened picture — its own
    /// plane and its members — which a layer with members keeps in its
    /// surface: the cache read instead of each key, and for each read key the
    /// frames since it was last read.
    flattened: Mutex<Flattened>,
    /// The source snapshots of this store's renderers (D19, D22): freed
    /// with the store.
    snapshots: crate::SnapshotStore,
    reader: Mutex<ReaderRecords>,
}

#[derive(Default)]
struct ReaderRecords {
    active: Vec<bool>,
    // Epoch matching clears provenance even when a non-recording producer
    // (import, reduction, replacement) reuses the same handle.
    versions: HashMap<Id, u64>,
    sampling: HashMap<Id, (u64, crate::snapshot_mip::Sampling)>,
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
    /// The composites noted by each recording now running (the texture
    /// recorded, and what it noted), innermost last.
    recording: Vec<(Id, Vec<Nested>)>,
    /// The composites drawn into each recorded texture.
    children: HashMap<Id, Vec<Nested>>,
    /// The recording a texture's placement ([`Source::placement`]) is in
    /// the own logical pixels of, when it was last placed inside one that
    /// has not been composited since; absent: the window's (G5, finish pass
    /// GLASS: a pane of glass inside a recording reads its source in that
    /// recording's grid, `node::glass`).
    placed_in: HashMap<Id, Id>,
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
        let children = nesting
            .recording
            .pop()
            .map(|(_, children)| children)
            .unwrap_or_default();
        let _ = nesting.children.insert(self.id, children);
        drop(nesting);
        let reader = self
            .entries
            .reader
            .lock()
            .unwrap()
            .active
            .pop()
            .unwrap_or(false);
        self.entries.set_reader(self.id, reader);
        std::mem::forget(self);
    }
}

impl<T: Texture> Drop for Recording<'_, T> {
    fn drop(&mut self) {
        let _ = self.entries.nesting().recording.pop();
        let _ = self.entries.reader.lock().unwrap().active.pop();
    }
}

impl<T: Texture> Entries<T> {
    fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            used: Mutex::new(HashMap::new()),
            frame: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            evictable: Mutex::new(std::collections::HashSet::new()),
            nesting: Mutex::new(Nesting::default()),
            flattened: Mutex::new(Flattened::default()),
            snapshots: crate::SnapshotStore::new(),
            reader: Mutex::new(ReaderRecords::default()),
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
        let _ = nesting.placed_in.remove(&id);
        drop((nesting, map));
        let _ = self
            .used
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&id);
        let _ = self.flattened().surfaces.remove(&id);
        let mut reader = self.reader.lock().unwrap();
        reader.versions.remove(&id);
        reader.sampling.remove(&id);
        true
    }

    fn nesting(&self) -> MutexGuard<'_, Nesting> {
        self.nesting.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts collecting the composites drawn into the texture of `id`;
    /// [`Recording::finish`] stores them once the recording completes.
    fn begin_record(&self, id: Id) -> Recording<'_, T> {
        self.touch(id);
        self.nesting().recording.push((id, Vec::new()));
        self.reader.lock().unwrap().active.push(false);
        Recording { entries: self, id }
    }

    fn mark_reader(&self) {
        if std::env::var_os("LUMINATE_TRACE_READER_PROVENANCE").is_some() {
            eprintln!(
                "READER_PROVENANCE mark active={:?}",
                self.nesting()
                    .recording
                    .iter()
                    .map(|(id, _)| id)
                    .collect::<Vec<_>>()
            );
        }
        if let Some(active) = self.reader.lock().unwrap().active.last_mut() {
            *active = true;
        }
    }

    fn epoch(&self, id: Id) -> Option<u64> {
        match self.lock().get(&id)? {
            Entry::Recorded(texture) => Some(texture.source().epoch),
            Entry::Uncacheable { .. } => None,
        }
    }

    fn set_reader(&self, id: Id, enabled: bool) {
        let epoch = self.epoch(id);
        if std::env::var_os("LUMINATE_TRACE_READER_PROVENANCE").is_some() {
            eprintln!("READER_PROVENANCE commit id={id:?} epoch={epoch:?} enabled={enabled}");
        }
        let mut reader = self.reader.lock().unwrap();
        reader.sampling.remove(&id);
        reader.versions.remove(&id);
        if enabled && let Some(epoch) = epoch {
            reader.versions.insert(id, epoch);
        }
    }

    fn reader_derived(&self, id: Id) -> bool {
        let epoch = self.epoch(id);
        let marked = self.reader.lock().unwrap().versions.get(&id).copied();
        if std::env::var_os("LUMINATE_TRACE_READER_PROVENANCE").is_some() {
            eprintln!("READER_PROVENANCE query id={id:?} epoch={epoch:?} marked={marked:?}");
        }
        epoch.is_some() && marked == epoch
    }

    fn reader_sampling(&self, id: Id) -> Option<crate::ReaderSampling> {
        let epoch = self.epoch(id)?;
        self.reader
            .lock()
            .unwrap()
            .sampling
            .get(&id)
            .filter(|(version, _)| *version == epoch)
            .map(|(_, sampling)| sampling.clone())
    }

    fn keep_reader_sampling(&self, id: Id, sampling: crate::snapshot_mip::Sampling) {
        if let Some(epoch) = self.epoch(id) {
            self.reader
                .lock()
                .unwrap()
                .sampling
                .insert(id, (epoch, sampling));
        }
    }

    /// Drops the entries of caches whose last [`TextureCache`] handle died.
    fn trim(&self) {
        // Lock order: nesting, then entries, as in `note_composited`.
        let mut nesting = self.nesting();
        let mut map = self.lock();
        map.retain(|_, entry| entry.liveness().strong_count() > 0);
        nesting.children.retain(|id, _| map.contains_key(id));
        nesting.placed_in.retain(|id, _| map.contains_key(id));
        let live: std::collections::HashSet<Id> = map.keys().copied().collect();
        drop((nesting, map));
        {
            let mut reader = self.reader.lock().unwrap();
            reader.versions.retain(|id, _| live.contains(id));
            reader.sampling.retain(|id, _| live.contains(id));
        }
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

    /// What a pane of glass over `id` reads, for canonical glass (see
    /// [`GlassRead`]), noting the read as `frosted` does; `None` when there
    /// is nothing placed to read (never recorded, uncacheable, never
    /// composited, or every handle to it gone).
    fn glass_read(&self, id: Id, windows: &Mutex<HashMap<Id, Window>>) -> Option<GlassRead> {
        let id = self.read_flattened(id);
        let source = self.source(id)?;
        if source.placement == UNPLACED {
            return None;
        }
        let liveness = self.lock().get(&id)?.liveness().clone();
        Some(GlassRead {
            cache: TextureCache::from_weak(id, &liveness)?,
            size: source.size,
            scale: source.scale,
            placement: source.placement,
            placed_in: self.nesting().placed_in.get(&id).copied(),
            epoch: source.epoch,
            window: derived_window(windows, id, 1),
        })
    }

    /// Where the texture of `id` was last placed: see [`PlacedTexture`].
    /// `None` when it was never placed.
    fn placed(&self, id: Id) -> Option<PlacedTexture> {
        let source = self.source(id)?;
        (source.placement != UNPLACED).then(|| PlacedTexture {
            placement: source.placement,
            within: self.nesting().placed_in.get(&id).copied(),
            size: source.size,
            scale: source.scale,
        })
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

        // Drawn into a capture of where it lies (`without_placing`): no new
        // placement, now or through the capture's texture when that is
        // composited.
        if !placing() {
            return;
        }
        let mut nesting = self.nesting();
        let within = nesting.recording.last().map(|(recording, _)| *recording);
        if let Some((_, frame)) = nesting.recording.last_mut() {
            frame.push(nested);
        }

        let mut map = self.lock();
        let Nesting {
            children,
            placed_in,
            ..
        } = &mut *nesting;
        place(
            &mut map,
            children,
            &mut |placed| match within {
                Some(recording) => {
                    let _ = placed_in.insert(placed, recording);
                }
                None => {
                    let _ = placed_in.remove(&placed);
                }
            },
            nested,
            &mut Vec::new(),
        );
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
    placed: &mut impl FnMut(Id),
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
    placed(id);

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
            placed,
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

    use iced_core::{Font, Pixels, Rectangle, Size};
    use iced_graphics::Viewport;

    use super::{
        Entries, Entry, Homography, Pool, Record, Source, Texture, clamp_size, fits, needs_record,
    };
    use crate::filter::FilterQuality;
    use crate::texture_cache::{Inner, TextureCache, TextureCacheId as Id};

    /// GPU objects shared by the compositor and every renderer it creates.
    #[derive(Clone)]
    pub(crate) struct GpuContext {
        /// The window's engine: pipelines for the window's frame,
        /// [`frame_format`](Self::frame_format).
        pub engine: iced_wgpu::Engine,
        /// The engine recordings render with: pipelines for
        /// [`CACHE_FORMAT`](crate::CACHE_FORMAT). A clone of `engine` when
        /// the window presents to that format.
        pub cache_engine: iced_wgpu::Engine,
        pub device: wgpu::Device,
        /// The device's queue. `iced_wgpu::Engine` owns its own clone; the
        /// blur chain submits its passes on this one, during the draw pass,
        /// so they land in the queue before the frame that samples them.
        pub queue: wgpu::Queue,
        /// The presentation target's format. Caches never take it: they
        /// are [`CACHE_FORMAT`](crate::CACHE_FORMAT).
        pub format: wgpu::TextureFormat,
        /// The format the window's frame is drawn in (D70): `format` when
        /// the exact blend takes it (8-bit sRGB), else
        /// [`CACHE_FORMAT`](crate::CACHE_FORMAT), converted to `format` at
        /// presentation (`blend::Presenter`).
        pub frame_format: wgpu::TextureFormat,
        /// `max_texture_dimension_2d` of `device`; bounds cache sizes.
        pub max_texture_dimension: u32,
        /// Software Vulkan adapter with LLVM rasterization.
        pub is_lavapipe: bool,
        /// The tier this adapter gets when the app sets no override.
        pub filter_quality: FilterQuality,
    }

    /// A cache recorded on wgpu.
    pub(super) struct WgpuTexture {
        /// Cache generation captured before native recording, zero for other producers.
        recorded_generation: u64,
        /// Owns only a source-version lease, never an additional raster/store.
        _gradient_recording: Option<Arc<crate::gradient::gpu::RecordingOwner>>,
        /// The view keeps its texture alive; the composite pipeline keys its
        /// bindings by this `Arc`'s identity.
        stored: crate::stored_view::StoredView,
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
        stored: crate::stored_view::StoredView,
        /// The source epoch this was built from.
        epoch: u64,
        /// What it covers, in the source's texels (D13: the source grown by
        /// the chain's reach; the source itself for a window of a grid): a
        /// derivative is current only for the same extent and origin.
        extent: iced_animate::filter::chain::TexelRect,
        /// Where its reductions were anchored (`lattice_anchor`): current
        /// only for the same.
        anchor: (i64, i64),
        /// Frames since this was last drawn.
        idle: u32,
        liveness: Weak<Inner>,
    }

    /// A pane of glass's derivative as the wgpu store gives it: the view,
    /// the placement it is read through, and its source's window of a grid.
    pub(crate) type Frosted = (Arc<wgpu::TextureView>, Homography, Option<[f32; 4]>);

    /// Cache storage of the wgpu backend: the device, one texture per live
    /// cache and a pool of nested renderers.
    /// An area's hash slot, alive while its `TextureCache` is.
    type Slot = (std::sync::Weak<Inner>, Arc<wgpu::Buffer>);

    pub(crate) struct WgpuCacheStore {
        pub(crate) geometry_plans: crate::context::gpu_plan::Cache,
        gpu: GpuContext,
        /// Application publication namespace shared by sibling windows.
        /// Their cache entries are deliberately not shared.
        publication: Arc<crate::publication::Domain>,
        /// Installed only when this store belongs to a top-level renderer;
        /// compositor factory stores never register as publishers.
        registration: OnceLock<crate::publication::StoreRegistration>,
        default_font: Font,
        default_text_size: Pixels,
        pub(super) entries: Entries<WgpuTexture>,
        pub(super) pool: Pool<iced_wgpu::Renderer>,
        /// Filtered derivatives of glass sources, one per `(source, chain)`;
        /// see [`DerivedView`].
        derived: Mutex<HashMap<crate::effect::FrostKey, DerivedView>>,
        /// Immutable named F shared by nested capture renderers in this store.
        pub(crate) named_f: Mutex<crate::glass_graph::gpu::named_cache::Cache>,
        /// Built on the first reduction.
        reduce: OnceLock<crate::reduce_gpu::ReducePipeline>,
        /// Native-storage snapshot mip pass; ordinary layer LOD is separate.
        snapshot_reduce: OnceLock<crate::snapshot_mip_gpu::Pipeline>,
        /// Native-storage snapshot footprint integration; built only by a
        /// genuinely minifying named read.
        snapshot_replay: OnceLock<crate::snapshot_replay_gpu::Pipeline>,
        area_identity: u64,
        snapshot_footprint: OnceLock<crate::snapshot_footprint_gpu::Pipeline>,
        /// Built on the first CSS filter.
        filters: OnceLock<crate::effect::gpu::FilterPipelines>,
        /// Built on the first area hash.
        hash: OnceLock<crate::hash_gpu::HashPipeline>,
        /// The GPU slot of each hashed area: its kept hash and changed flag.
        slots: Mutex<HashMap<Id, Slot>>,
        /// Readings of slots, as the GPU delivers them.
        pub(crate) readings: Arc<Mutex<Vec<crate::hash_gpu::Reading>>>,
        /// Built on the first texture comparison (D12).
        change: OnceLock<crate::change_gpu::ChangePipeline>,
        /// Texture comparisons decided, by tag, as the GPU delivers them.
        changes: Arc<Mutex<Vec<(u64, bool)>>>,
        /// Glass inputs that are windows of a grid: see `note_window`.
        windows: Mutex<HashMap<Id, super::Window>>,
        /// Blurs run so far, for [`WgpuCacheStore::blur_count`].
        blurs: AtomicU64,
        /// The gradient snapshots drawn, for the frame boundary.
        pub(crate) grids: crate::gradient::mix::Grids,
        /// Texture versions kept for a draw of the frame they were replaced
        /// in, ever: see [`WgpuCacheStore::reusable`].
        versions: AtomicU64,
        /// The versions so kept, watched until released.
        retained: Mutex<Vec<crate::stored_view::WeakStoredView>>,
        /// Latest in-flight readback per source. Completion releases its
        /// reservation. Completed versions are owned by the publication
        /// domain for as long as readers need them.
        transfer_versions: Arc<Mutex<HashMap<Id, crate::node::SnapshotVersion>>>,
        /// One completion driver for every asynchronous publication this
        /// store schedules. Requests coalesce through the channel; changing
        /// many sources never creates one blocking thread per source.
        transfer_poller: Mutex<Option<TransferPoller>>,
        /// A headless store's share of the cross-process device budget
        /// (see `crate::gpu_permit`). Last, so it is released after every
        /// field above that holds the device has dropped.
        permit: Option<crate::gpu_permit::GpuPermit>,
    }

    struct PendingTransfer {
        transfer: Option<crate::TransferSnapshot>,
        images: Vec<Option<crate::TransferImage>>,
        remaining: usize,
        failed: bool,
        publication: Arc<crate::publication::Domain>,
        store: usize,
        versions: Arc<Mutex<HashMap<Id, crate::node::SnapshotVersion>>>,
    }

    struct TransferPoller {
        send: Option<std::sync::mpsc::Sender<Arc<Mutex<PendingTransfer>>>>,
        worker: Option<std::thread::JoinHandle<()>>,
    }

    impl Drop for TransferPoller {
        fn drop(&mut self) {
            // The worker only performs nonblocking device polls and waits
            // interruptibly on this channel. Closing it therefore wakes the
            // worker promptly; joining here keeps its cloned device and map
            // callbacks alive through their orderly cancellation instead of
            // racing process/device teardown with a detached GPU owner.
            drop(self.send.take());
            if let Some(worker) = self.worker.take()
                && worker.join().is_err()
            {
                log::error!("the GPU publication completion worker panicked");
            }
        }
    }

    fn fail_pending_transfer(pending: &Mutex<PendingTransfer>, why: &str) {
        let mut pending = pending.lock().unwrap_or_else(PoisonError::into_inner);
        pending.failed = true;
        if let Some(transfer) = pending.transfer.take() {
            let mut versions = pending
                .versions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if versions.get(&transfer.source) == Some(&transfer.version) {
                let _ = versions.remove(&transfer.source);
            }
            log::error!(
                "{}: source publication transfer failed: {why}",
                transfer.source
            );
        }
    }

    fn transfer_rgba(format: wgpu::TextureFormat, bytes: &mut [u8]) {
        if matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            for texel in bytes.as_chunks_mut::<4>().0 {
                texel.swap(0, 2);
            }
        }
    }

    fn finish_transfer_part(
        pending: &Mutex<PendingTransfer>,
        index: usize,
        image: Option<crate::TransferImage>,
    ) {
        let completed = {
            let mut pending = pending.lock().unwrap_or_else(PoisonError::into_inner);
            pending.failed |= image.is_none();
            pending.images[index] = image;
            pending.remaining -= 1;
            if pending.remaining != 0 {
                return;
            }
            // A cancelled worker already released this job's reservation.
            // Its callbacks must leave a same-version retry alone.
            let Some(mut transfer) = pending.transfer.take() else {
                return;
            };
            let version = transfer.version;
            let source = transfer.source;
            if pending.failed {
                let mut versions = pending
                    .versions
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if versions.get(&source) == Some(&version) {
                    let _ = versions.remove(&source);
                }
                None
            } else {
                transfer.images = Arc::from(
                    pending
                        .images
                        .iter_mut()
                        .map(Option::take)
                        .collect::<Option<Vec<_>>>()
                        .unwrap(),
                );
                Some((
                    Arc::clone(&pending.publication),
                    pending.store,
                    transfer,
                    Arc::clone(&pending.versions),
                ))
            }
        };
        if let Some((publication, store, transfer, versions)) = completed {
            let source = transfer.source;
            let version = transfer.version;
            let _ = crate::publication::complete_readback(&publication, store, transfer);
            let mut versions = versions.lock().unwrap_or_else(PoisonError::into_inner);
            if versions.get(&source) == Some(&version) {
                versions.remove(&source);
            }
        }
    }

    impl crate::node::GlassPlaces for WgpuCacheStore {
        fn placed_within(&self, id: Id) -> Option<super::PlacedTexture> {
            self.placed(id)
        }

        fn glass_read(&self, id: Id) -> Option<super::GlassRead> {
            WgpuCacheStore::glass_read(self, id)
        }
    }

    impl WgpuCacheStore {
        /// Whether a texture of `size` fits the device.
        pub(crate) fn fits(&self, size: Size<u32>) -> bool {
            fits(clamp_size(size), self.gpu.max_texture_dimension)
        }

        pub(crate) fn new(gpu: GpuContext, default_font: Font, default_text_size: Pixels) -> Self {
            Self::in_domain(
                gpu,
                default_font,
                default_text_size,
                crate::publication::Domain::new(),
            )
        }

        fn in_domain(
            gpu: GpuContext,
            default_font: Font,
            default_text_size: Pixels,
            publication: Arc<crate::publication::Domain>,
        ) -> Self {
            Self {
                gpu,
                publication,
                registration: OnceLock::new(),
                geometry_plans: crate::context::gpu_plan::Cache::default(),
                default_font,
                default_text_size,
                entries: Entries::new(),
                pool: Pool::new(),
                derived: Mutex::new(HashMap::new()),
                named_f: Mutex::new(crate::glass_graph::gpu::named_cache::Cache::default()),
                reduce: OnceLock::new(),
                snapshot_reduce: OnceLock::new(),
                snapshot_replay: OnceLock::new(),
                area_identity: super::next_epoch(),
                snapshot_footprint: OnceLock::new(),
                filters: OnceLock::new(),
                hash: OnceLock::new(),
                slots: Mutex::new(HashMap::new()),
                readings: Arc::new(Mutex::new(Vec::new())),
                change: OnceLock::new(),
                changes: Arc::new(Mutex::new(Vec::new())),
                windows: Mutex::new(HashMap::new()),
                blurs: AtomicU64::new(0),
                grids: crate::gradient::mix::Grids::default(),
                versions: AtomicU64::new(0),
                retained: Mutex::new(Vec::new()),
                transfer_versions: Arc::new(Mutex::new(HashMap::new())),
                transfer_poller: Mutex::new(None),
                permit: None,
            }
        }

        /// Makes a top-level window's private content namespace. The GPU
        /// objects and publication domain stay shared with the compositor;
        /// entries, snapshots, frame clock, derivatives and nested pools do
        /// not. Nested renderers clone the returned store's `Arc`.
        pub(crate) fn fork_window(&self) -> Self {
            let _span = crate::timing::cpu_span("GPU store fork_window");
            Self::in_domain(
                self.gpu.clone(),
                self.default_font,
                self.default_text_size,
                Arc::clone(&self.publication),
            )
        }

        pub(crate) fn publication_domain(&self) -> &Arc<crate::publication::Domain> {
            &self.publication
        }

        pub(crate) fn ensure_publication_registration(&self) {
            let _ = self
                .registration
                .get_or_init(|| self.publication.register_store(self.entries.snapshots.id()));
        }

        /// Keeps `permit` until the store, and with it the device, is gone.
        pub(crate) fn holding(mut self, permit: crate::gpu_permit::GpuPermit) -> Self {
            self.permit = Some(permit);
            self
        }

        pub(crate) fn gpu(&self) -> &GpuContext {
            &self.gpu
        }

        /// Whether the store is a headless renderer's (it holds a permit;
        /// a window's never does): no later frame shows what is built in
        /// the background, so its gradient pipelines are built at once.
        pub(crate) fn headless(&self) -> bool {
            self.permit.is_some()
        }

        /// Marks a frame boundary: drops the state of caches whose last
        /// handle died. Called once per `present`/`screenshot`.
        pub(crate) fn begin_frame(&self) {
            self.geometry_plans.begin_frame();
            self.entries.trim();
            // Snapshot tiles follow the same rule as textures.
            self.grids.frame_boundary();
            // Canonical glass derivatives (D56) not drawn lately.
            crate::node::canonical_glass_frame_boundary(self.snapshots().id(), self);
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
                entry.liveness.strong_count() > 0
                    && entry.idle <= crate::effect::DERIVED_IDLE_FRAMES
            });
            drop(derived);
            self.named_f
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .frame_boundary();
            // The filters' intermediates age as derivatives do.
            if let Some(filters) = self.filters.get() {
                filters.frame_boundary();
            }
        }

        /// The bytes the CSS filters' pools hold between runs. Diagnostics
        /// only.
        pub(crate) fn filter_pool_bytes(&self) -> u64 {
            self.filters
                .get()
                .map_or(0, crate::effect::gpu::FilterPipelines::pool_bytes)
        }

        /// A renderer for recordings, on this store's cache engine (shares
        /// the glyph atlas and pipelines; owns its own staging belt).
        pub(crate) fn new_renderer(&self) -> iced_wgpu::Renderer {
            iced_wgpu::Renderer::new(
                self.gpu.cache_engine.clone(),
                self.default_font,
                self.default_text_size,
            )
        }

        /// A renderer for a window (or a headless target), on the engine
        /// of the presentation format.
        pub(crate) fn new_window_renderer(&self) -> iced_wgpu::Renderer {
            iced_wgpu::Renderer::new(
                self.gpu.engine.clone(),
                self.default_font,
                self.default_text_size,
            )
        }

        fn create_view(&self, size: Size<u32>) -> crate::stored_view::StoredView {
            crate::stored_view::StoredView::create(
                &self.gpu.device,
                &wgpu::TextureDescriptor {
                    label: Some("iced_texture_cache cache"),
                    size: wgpu::Extent3d {
                        width: size.width,
                        height: size.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: crate::CACHE_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
            )
        }

        /// See [`TextureRenderer::hash_area`]: left on the GPU.
        pub(crate) fn hash_area(&self, source: &TextureCache, slot: &TextureCache) -> Option<bool> {
            let (view, size) = {
                let entries = self.entries.lock();
                let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                    return Some(true);
                };
                (texture.stored.render().clone(), texture.size)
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
                view.texture().format().is_srgb(),
                slot.id(),
                &buffer,
                Arc::clone(&self.readings),
            );
            // Deliver whatever readings are ready; never wait.
            let _ = self.gpu.device.poll(wgpu::PollType::Poll);
            None
        }

        /// See [`TextureRenderer::compare_textures`]: left on the GPU, unless
        /// a texture is missing or the sizes or scales differ (one store,
        /// one format).
        pub(crate) fn compare(&self, a: &TextureCache, b: &TextureCache, tag: u64) -> Option<bool> {
            let (va, vb, size) = {
                let entries = self.entries.lock();
                let (Some(Entry::Recorded(a)), Some(Entry::Recorded(b))) =
                    (entries.get(&a.id()), entries.get(&b.id()))
                else {
                    return Some(true);
                };
                if a.size != b.size || a.scale_factor.to_bits() != b.scale_factor.to_bits() {
                    return Some(true);
                }
                (a.stored.render().clone(), b.stored.render().clone(), a.size)
            };
            if va.texture().format() != vb.texture().format() {
                return Some(true);
            }
            let pipeline = self
                .change
                .get_or_init(|| crate::change_gpu::ChangePipeline::new(&self.gpu.device));
            pipeline.run(
                &self.gpu.device,
                &self.gpu.queue,
                &va,
                &vb,
                size,
                tag,
                Arc::clone(&self.changes),
            );
            let _ = self.gpu.device.poll(wgpu::PollType::Poll);
            None
        }

        /// See [`TextureRenderer::take_changes`]: delivers what is ready,
        /// never waits.
        pub(crate) fn take_changes(&self) -> Vec<(u64, bool)> {
            let _ = self.gpu.device.poll(wgpu::PollType::Poll);
            std::mem::take(&mut *self.changes.lock().unwrap_or_else(PoisonError::into_inner))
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
                (texture.stored.clone(), texture.size, existing)
            };
            let pipeline = self.reduce.get_or_init(|| {
                crate::reduce_gpu::ReducePipeline::new(&self.gpu.device, crate::CACHE_FORMAT)
            });
            let gate = gate.and_then(|gate| self.slot(gate));
            let view = pipeline.run_stored(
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
                    recorded_generation: 0,
                    stored: view,
                    size,
                    scale_factor,
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement,
                    read_in: None,
                    _gradient_recording: None,
                }),
            );
            drop(entries);
            target.note_record();
            true
        }

        /// D44 native encoded-storage mip construction from an assembled
        /// logical source window. Mark its read exactly like ordinary
        /// retained sampling so a same-frame writer cannot overwrite it.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn snapshot_reduce(
            &self,
            source: &TextureCache,
            target: &TextureCache,
            levels: u32,
            offset: (i32, i32),
            size: Size<u32>,
            scale_factor: f32,
        ) -> bool {
            self.snapshot_reduce_clipped(source, target, levels, offset, size, scale_factor, None)
        }

        /// Native level-0 placement with an optional destination scissor.
        /// Multipart filter assembly uses the scissor to copy only a part's
        /// owned cells; neighboring storage gutters must not overwrite those
        /// cells merely because their physical windows overlap.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn snapshot_reduce_clipped(
            &self,
            source: &TextureCache,
            target: &TextureCache,
            levels: u32,
            offset: (i32, i32),
            size: Size<u32>,
            scale_factor: f32,
            clip: Option<[u32; 4]>,
        ) -> bool {
            let Some((source_view, source_size)) = self.read_view_and_size(source.id()) else {
                return false;
            };
            let size = clamp_size(size);
            let existing = {
                let entries = self.entries.lock();
                match entries.get(&target.id()) {
                    Some(Entry::Recorded(texture)) if texture.size == size => {
                        self.reusable(texture)
                    }
                    _ => None,
                }
            };
            let pipeline = self
                .snapshot_reduce
                .get_or_init(|| crate::snapshot_mip_gpu::Pipeline::new(&self.gpu.device));
            let stored = pipeline.run_clipped(
                &self.gpu.device,
                &self.gpu.queue,
                source_view,
                source_size,
                levels,
                existing,
                size,
                offset,
                clip,
            );
            let mut entries = self.entries.lock();
            let placement = match entries.get(&target.id()) {
                Some(Entry::Recorded(texture)) => texture.placement,
                _ => super::UNPLACED,
            };
            let _ = entries.insert(
                target.id(),
                Entry::Recorded(WgpuTexture {
                    recorded_generation: 0,
                    stored,
                    size,
                    scale_factor,
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement,
                    read_in: None,
                    _gradient_recording: None,
                }),
            );
            drop(entries);
            target.note_record();
            true
        }

        pub(crate) fn area_identity(&self) -> u64 {
            self.area_identity
        }

        /// One canonical final-raster entry for ordinary contexts and the
        /// `DeferredGlass` graph. Class, streaming and cache policy live here
        /// so a second final-reader path cannot retain an older selector.
        pub(crate) fn prepare_snapshot_result(
            self: &Arc<Self>,
            sampling: &crate::ReaderSampling,
            key: crate::snapshot_mip::RasterKey,
            curved: bool,
        ) -> Option<crate::stored_view::StoredView> {
            assert_eq!(key.store, self.area_identity);
            assert_eq!(key.source_clip, sampling.source_clip);
            let size = key.geometry.size;
            if size.width == 0 || size.height == 0 || !self.fits(size) {
                return None;
            }
            if let Some(result) = sampling.pixels.retained_raster(&key) {
                return Some(result);
            }
            let mut renderer =
                crate::renderer::WgpuRenderer::new(self.new_renderer(), Arc::clone(self), 1.0);
            let geometry = &key.geometry;
            let result = if curved {
                self.curved_snapshot_area(geometry.clone(), |window| {
                    let at = window.key.origin;
                    let extent = window.key.size;
                    let prepared = sampling.pixels.prepare_gpu_geometry(
                        &mut renderer,
                        sampling,
                        geometry.read,
                        at,
                        extent,
                        Some(&window),
                    )?;
                    self.snapshot_area(prepared)
                })
            } else {
                self.stream_snapshot_area(&mut renderer, sampling, geometry)
            }?;
            sampling.pixels.retain_raster(key, result.clone());
            Some(result)
        }

        fn stream_snapshot_area(
            &self,
            renderer: &mut crate::renderer::WgpuRenderer,
            sampling: &crate::ReaderSampling,
            geometry: &crate::snapshot_footprint_gpu::Key,
        ) -> Option<crate::stored_view::StoredView> {
            use crate::snapshot_replay_gpu::Pipeline;

            let prepare = |renderer: &mut crate::renderer::WgpuRenderer, origin, size| {
                let part = sampling.pixels.prepare_gpu_geometry(
                    renderer,
                    sampling,
                    geometry.read,
                    origin,
                    size,
                    None,
                )?;
                self.snapshot_area(part)
            };
            let windows = Pipeline::windows(&self.gpu.device, geometry.size);
            if windows.len() == 1 {
                return prepare(renderer, geometry.origin, geometry.size);
            }

            // Build and replay one window's CPU stencils before preparing
            // the next. Each window keeps its global texel origin and copies
            // both the result and its AREA class into the retained raster.
            let target = Pipeline::target(&self.gpu.device, geometry.size);
            let mut has_area_samples = false;
            for (x, y, size) in windows {
                let origin = (
                    i32::try_from(i64::from(geometry.origin.0) + i64::from(x)).ok()?,
                    i32::try_from(i64::from(geometry.origin.1) + i64::from(y)).ok()?,
                );
                let part = prepare(renderer, origin, size)?;
                has_area_samples |= part.has_area_samples();
                Pipeline::copy(
                    &self.gpu.device,
                    &self.gpu.queue,
                    &part,
                    &target,
                    (x, y),
                    size,
                );
            }
            Some(target.with_area_samples(has_area_samples))
        }

        pub(crate) fn snapshot_area(
            &self,
            prepared: crate::snapshot_mip::GpuPrepared,
        ) -> Option<crate::stored_view::StoredView> {
            let mut inputs = Vec::with_capacity(prepared.windows.len());
            for window in prepared.windows {
                let (read, size) = self.read_view_and_size(window.cache.id())?;
                if size != window.size {
                    return None;
                }
                inputs.push(crate::snapshot_area_gpu::Input {
                    read,
                    level: window.level,
                    origin: window.origin,
                    size,
                });
            }
            let pipeline = self
                .snapshot_replay
                .get_or_init(|| crate::snapshot_replay_gpu::Pipeline::new(&self.gpu.device));
            let stored = pipeline.run(
                &self.gpu.device,
                &self.gpu.queue,
                prepared.size,
                &prepared.plans,
                &inputs,
            );
            let samples = prepared
                .plans
                .iter()
                .filter(|plan| plan.class != crate::snapshot_stencil::Class::Point)
                .count() as u64;
            crate::diagnostics::add(|local| &local.snapshot_footprint_samples, samples);
            Some(stored.with_area_samples(samples != 0))
        }

        pub(crate) fn curved_snapshot_area(
            &self,
            key: crate::snapshot_footprint_gpu::Key,
            mut consume: impl FnMut(
                crate::snapshot_footprint_gpu::Footprints,
            ) -> Option<crate::stored_view::StoredView>,
        ) -> Option<crate::stored_view::StoredView> {
            let _span = crate::timing::cpu_span("AREA curved geometry stream and replay");
            if crate::timing::cpu_enabled() {
                eprintln!("AREA curved stream begin key={key:?}");
            }
            let raster_origin = key.origin;
            let target = crate::snapshot_replay_gpu::Pipeline::target(&self.gpu.device, key.size);
            let mut complete = true;
            let mut has_area_samples = false;
            self.snapshot_footprint
                .get_or_init(|| crate::snapshot_footprint_gpu::Pipeline::new(&self.gpu.device))
                .run_curved_windows(&self.gpu.device, &self.gpu.queue, key, |window| {
                    let origin = window.key.origin;
                    let size = window.key.size;
                    if crate::timing::cpu_enabled() {eprintln!("AREA curved geometry ready origin={origin:?} size={size:?} vertices={}",window.boundary_vertices.len());}
                    if let Some(stored) = consume(window) {
                        has_area_samples |= stored.has_area_samples();
                        crate::snapshot_replay_gpu::Pipeline::copy(
                            &self.gpu.device,
                            &self.gpu.queue,
                            &stored,
                            &target,
                            (
                                u32::try_from(
                                    i64::from(origin.0)
                                        .checked_sub(i64::from(raster_origin.0))
                                        .expect("curved window x difference overflow"),
                                )
                                .expect("curved window precedes raster x"),
                                u32::try_from(
                                    i64::from(origin.1)
                                        .checked_sub(i64::from(raster_origin.1))
                                        .expect("curved window y difference overflow"),
                                )
                                .expect("curved window precedes raster y"),
                            ),
                            size,
                        );
                    } else {
                        complete = false;
                    }
                });
            complete.then_some(target.with_area_samples(has_area_samples))
        }

        pub(crate) fn store_snapshot_area(
            &self,
            target: &TextureCache,
            size: Size<u32>,
            stored: crate::stored_view::StoredView,
        ) -> bool {
            let mut entries = self.entries.lock();
            let _ = entries.insert(
                target.id(),
                Entry::Recorded(WgpuTexture {
                    recorded_generation: 0,
                    stored,
                    size,
                    scale_factor: 1.0,
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement: super::UNPLACED,
                    read_in: None,
                    _gradient_recording: None,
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
        pub(crate) fn record<R: crate::renderer::GpuRecording>(
            &self,
            cache: &TextureCache,
            size: Size<u32>,
            scale_factor: f32,
            run: impl FnOnce(iced_wgpu::Renderer, &Viewport) -> R,
        ) -> Record {
            let _span = crate::timing::cpu_span("GPU native store record");
            let size = clamp_size(size);
            let (generation, invalidated) = cache.take_generation();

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
                let _span = crate::timing::cpu_span("GPU record choose or create target");
                let entries = self.entries.lock();
                let existing = match entries.get(&cache.id()) {
                    Some(Entry::Recorded(texture)) if texture.recorded_generation == generation => {
                        Some(texture.recorded())
                    }
                    _ => None,
                };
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
            if crate::timing::cpu_enabled() {
                eprintln!(
                    "GPU record metadata: cache={:?} size={size:?} scale={scale_factor}",
                    cache.id()
                );
            }
            let renderer = {
                let _span = crate::timing::cpu_span("GPU record pool take or new renderer");
                self.pool.take(|| self.new_renderer())
            };
            let renderer = {
                let _span = crate::timing::cpu_span("GPU record run closure");
                run(renderer, &viewport)
            };
            let gradient_recording = {
                let _span = crate::timing::cpu_span("GPU record gradient ownership");
                renderer.gradient_recording()
            };
            // `iced_wgpu::Renderer::present` submits and then trims the
            // shared engine (its API offers no way to skip the trim), so a
            // nested record trims mid-frame. That only evicts atlas/cache
            // entries unused since the last trim, which costs re-uploads
            // solely for apps that re-record every frame.
            let renderer = {
                let _span = crate::timing::cpu_span("GPU record finish render");
                renderer.finish_record(view.render(), &viewport)
            };
            {
                let _span = crate::timing::cpu_span("GPU record pool return");
                self.pool.return_renderer(renderer);
            }

            let _commit_span = crate::timing::cpu_span("GPU record publish version");
            let mut entries = self.entries.lock();
            let placement = match entries.get(&cache.id()) {
                Some(Entry::Recorded(texture)) => texture.placement,
                _ => super::UNPLACED,
            };
            let _ = entries.insert(
                cache.id(),
                Entry::Recorded(WgpuTexture {
                    recorded_generation: generation,
                    stored: view,
                    size,
                    scale_factor,
                    liveness: cache.liveness(),
                    epoch: super::next_epoch(),
                    placement,
                    read_in: None,
                    _gradient_recording: gradient_recording,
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
        /// The stored texels of `id`, premultiplied RGBA, read back
        /// (blocking): `testing::texture_bytes`.
        pub(crate) fn texture_bytes(&self, id: Id) -> Option<(Size<u32>, Vec<u8>)> {
            self.transfer_bytes(id)
                .map(|(size, _, bytes)| (size, bytes))
        }

        /// Canonical bytes and scale captured from one immutable entry.
        pub(crate) fn transfer_bytes(&self, id: Id) -> Option<(Size<u32>, f32, Vec<u8>)> {
            let (view, size, scale) = {
                match self.entries.lock().get(&id)? {
                    Entry::Recorded(texture) => (
                        texture.stored.render().clone(),
                        texture.size,
                        texture.scale_factor,
                    ),
                    Entry::Uncacheable { .. } => return None,
                }
            };
            let mut bytes = crate::renderer::read_back(&self.gpu, &view, size);
            if matches!(
                view.texture().format(),
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
            ) {
                for texel in bytes.chunks_mut(4) {
                    texel.swap(0, 2);
                }
            }
            Some((size, scale, bytes))
        }

        fn drive_transfer(&self, pending: Arc<Mutex<PendingTransfer>>) -> bool {
            let mut poller = self
                .transfer_poller
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if poller
                .as_ref()
                .and_then(|poller| poller.send.as_ref())
                .is_some_and(|send| send.send(Arc::clone(&pending)).is_ok())
            {
                return true;
            }
            *poller = None;

            let (send, receive) = std::sync::mpsc::channel::<Arc<Mutex<PendingTransfer>>>();
            let device = self.gpu.device.clone();
            let worker = std::thread::Builder::new()
                .name("luminate-publication-transfer".into())
                .spawn(move || {
                    while let Ok(first) = receive.recv() {
                        let mut batch = vec![first];
                        batch.extend(receive.try_iter());
                        loop {
                            match device.poll(wgpu::PollType::Poll) {
                                Ok(_) => {}
                                Err(error) => {
                                    let why = format!("GPU completion poll returned {error:?}");
                                    for pending in batch {
                                        fail_pending_transfer(&pending, &why);
                                    }
                                    break;
                                }
                            }
                            batch.retain(|pending| {
                                pending
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .remaining
                                    != 0
                            });
                            if batch.is_empty() {
                                break;
                            }
                            // `recv_timeout` is the completion heartbeat and
                            // the shutdown wake. It consumes no CPU between
                            // polls, accepts more work immediately, and a
                            // dropped store interrupts it without waiting for
                            // a GPU timeout.
                            match receive.recv_timeout(std::time::Duration::from_millis(1)) {
                                Ok(next) => {
                                    batch.push(next);
                                    batch.extend(receive.try_iter());
                                }
                                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                                    for pending in batch {
                                        fail_pending_transfer(
                                            &pending,
                                            "the store closed before GPU completion",
                                        );
                                    }
                                    return;
                                }
                            }
                        }
                    }
                });
            let Ok(worker) = worker else {
                fail_pending_transfer(&pending, "the GPU completion worker could not start");
                return false;
            };
            let started = TransferPoller {
                send: Some(send),
                worker: Some(worker),
            };
            if let Err(error) = started
                .send
                .as_ref()
                .expect("the new worker has a sender")
                .send(pending)
            {
                fail_pending_transfer(
                    &error.0,
                    "the GPU completion worker stopped before accepting work",
                );
                return false;
            }
            *poller = Some(started);
            true
        }

        /// Stages every part of one coherent source version without waiting
        /// on the UI thread. A background device poll drives map callbacks;
        /// only the last callback publishes the complete payload.
        #[allow(
            clippy::too_many_lines,
            reason = "version reservation, metadata publication, staging submission and callback registration share one ordered transfer"
        )]
        pub(crate) fn complete_transfer(
            &self,
            transfer: crate::TransferSnapshot,
            textures: &[TextureCache],
        ) -> bool {
            if textures.is_empty() {
                return crate::publication::publish(
                    &self.publication,
                    self.snapshots().id(),
                    transfer,
                );
            }
            {
                let mut versions = self
                    .transfer_versions
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if versions
                    .get(&transfer.source)
                    .is_some_and(|current| *current >= transfer.version)
                {
                    return false;
                }
                let _ = versions.insert(transfer.source, transfer.version);
            }
            let recorded: Vec<_> = {
                let entries = self.entries.lock();
                let Some(recorded) = textures
                    .iter()
                    .map(|texture| match entries.get(&texture.id()) {
                        Some(Entry::Recorded(texture)) => Some((
                            texture.stored.render().clone(),
                            texture.size,
                            texture.scale_factor,
                            texture.stored.render().texture().format(),
                        )),
                        Some(Entry::Uncacheable { .. }) | None => None,
                    })
                    .collect::<Option<Vec<_>>>()
                else {
                    let mut versions = self
                        .transfer_versions
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    if versions.get(&transfer.source) == Some(&transfer.version) {
                        versions.remove(&transfer.source);
                    }
                    return false;
                };
                recorded
            };
            // Publish coherent metadata before starting the asynchronous
            // host transfer. A reader in this same store can bind the
            // already-immutable local textures at its boundary; a foreign
            // reader still rejects the payload until every image arrives.
            // The completion publication below uses the same version and
            // wakes readers when the payload changes from metadata-only to
            // complete.
            let _ = crate::publication::publish(
                &self.publication,
                self.snapshots().id(),
                transfer.clone(),
            );
            let pending = Arc::new(Mutex::new(PendingTransfer {
                transfer: Some(transfer),
                images: vec![None; recorded.len()],
                remaining: recorded.len(),
                failed: false,
                publication: Arc::clone(&self.publication),
                store: self.snapshots().id(),
                versions: Arc::clone(&self.transfer_versions),
            }));
            let mut encoder =
                self.gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("iced_texture_cache publication transfer"),
                    });
            let mut maps = Vec::with_capacity(recorded.len());
            for (index, (view, size, scale, format)) in recorded.into_iter().enumerate() {
                let row = (size.width * 4).div_ceil(256) * 256;
                let buffer = Arc::new(self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("iced_texture_cache publication staging"),
                    size: u64::from(row) * u64::from(size.height),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }));
                encoder.copy_texture_to_buffer(
                    view.texture().as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row),
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width: size.width,
                        height: size.height,
                        depth_or_array_layers: 1,
                    },
                );
                maps.push((index, buffer, row, size, scale, format));
            }
            let _ = self.gpu.queue.submit([encoder.finish()]);
            for (index, buffer, row, size, scale, format) in maps {
                let mapped = Arc::clone(&buffer);
                let pending = Arc::clone(&pending);
                buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let image = result.ok().map(|()| {
                            let mapped_bytes = mapped.slice(..).get_mapped_range();
                            let mut bytes =
                                Vec::with_capacity(size.width as usize * size.height as usize * 4);
                            for y in 0..size.height {
                                let start = y as usize * row as usize;
                                bytes.extend_from_slice(
                                    &mapped_bytes[start..start + size.width as usize * 4],
                                );
                            }
                            transfer_rgba(format, &mut bytes);
                            drop(mapped_bytes);
                            mapped.unmap();
                            crate::TransferImage {
                                size,
                                scale,
                                encoding:
                                    crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
                                bytes: Arc::from(bytes),
                            }
                        });
                        finish_transfer_part(&pending, index, image);
                    });
            }
            self.drive_transfer(pending)
        }

        /// Imports tagged canonical RGBA bytes into this store's private
        /// texture namespace, converting between the GPU and software
        /// premultiplication spaces at this receiver boundary.
        pub(crate) fn import_transfer_image(
            &self,
            image: &crate::TransferImage,
        ) -> Option<TextureCache> {
            if image.size.width == 0
                || image.size.height == 0
                || !image.scale.is_finite()
                || image.scale <= 0.0
                || !self.fits(image.size)
                || image.bytes.len() != image.size.width as usize * image.size.height as usize * 4
            {
                return None;
            }
            let target = TextureCache::new();
            let view = self.create_view(image.size);
            let bytes =
                image.bytes_for(crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8);
            self.gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: view.render().texture(),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(image.size.width * 4),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: image.size.width,
                    height: image.size.height,
                    depth_or_array_layers: 1,
                },
            );
            let old = self.entries.lock().insert(
                target.id(),
                Entry::Recorded(WgpuTexture {
                    recorded_generation: 0,
                    stored: view,
                    size: image.size,
                    scale_factor: image.scale,
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement: super::UNPLACED,
                    read_in: None,
                    _gradient_recording: None,
                }),
            );
            debug_assert!(old.is_none());
            target.note_record();
            Some(target)
        }

        /// Writes `bytes` (RGBA, rows packed) as the stored texels of `id`'s
        /// texture: `testing::write_texture_bytes`. `false` when `id` holds
        /// no texture, or the bytes do not fill it.
        pub(crate) fn write_texture_bytes(&self, id: Id, bytes: &[u8]) -> bool {
            let held = match self.entries.lock().get(&id) {
                Some(Entry::Recorded(texture)) => {
                    Some((texture.stored.render().clone(), texture.size))
                }
                _ => None,
            };
            let Some((view, size)) = held else {
                return false;
            };
            if bytes.len() != size.width as usize * size.height as usize * 4 {
                return false;
            }
            self.gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: view.texture(),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 4),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
            );
            true
        }

        /// The format of `id`'s texture: `testing::texture_format`.
        pub(crate) fn texture_format(&self, id: Id) -> Option<wgpu::TextureFormat> {
            match self.entries.lock().get(&id)? {
                Entry::Recorded(texture) => Some(texture.stored.render().texture().format()),
                Entry::Uncacheable { .. } => None,
            }
        }

        pub(crate) fn view_and_size(&self, id: Id) -> Option<(Arc<wgpu::TextureView>, Size<u32>)> {
            self.stored_view_and_size(id)
                .map(|(stored, size)| (stored.render().clone(), size))
        }

        pub(crate) fn stored_view_and_size(
            &self,
            id: Id,
        ) -> Option<(crate::stored_view::StoredView, Size<u32>)> {
            self.entries.touch(id);
            let frame = self.frame();
            match self.entries.lock().get_mut(&id)? {
                Entry::Recorded(texture) => {
                    texture.read_in = Some(frame);
                    Some((texture.stored.clone(), texture.size))
                }
                Entry::Uncacheable { .. } => None,
            }
        }

        pub(crate) fn read_view_and_size(
            &self,
            id: Id,
        ) -> Option<(crate::stored_view::ReadView, Size<u32>)> {
            self.stored_view_and_size(id)
                .map(|(stored, size)| (stored.read(), size))
        }

        /// Registers an already evaluated immutable glass lattice under a
        /// node-owned cache token. The view itself is retained (not copied
        /// or rounded through a store), so a recursive/capturing reader sees
        /// exactly the F that the graph produced with its published map.
        pub(crate) fn store_glass_view(
            &self,
            target: &TextureCache,
            view: crate::stored_view::StoredView,
            size: Size<u32>,
        ) -> bool {
            if size.width == 0
                || size.height == 0
                || !fits(size, self.gpu.max_texture_dimension)
                || view.render().texture().format() != crate::CACHE_FORMAT
            {
                return false;
            }
            let mut entries = self.entries.lock();
            let _ = entries.insert(
                target.id(),
                Entry::Recorded(WgpuTexture {
                    recorded_generation: 0,
                    stored: view,
                    size,
                    scale_factor: 1.0,
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement: super::UNPLACED,
                    read_in: None,
                    _gradient_recording: None,
                }),
            );
            drop(entries);
            target.note_record();
            true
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
        fn reusable(&self, texture: &WgpuTexture) -> Option<crate::stored_view::StoredView> {
            let native_owner = self
                .entries
                .reader
                .lock()
                .unwrap()
                .sampling
                .values()
                .any(|(epoch, _)| *epoch == texture.epoch);
            if texture.read_in != Some(self.frame()) && !native_owner {
                return Some(texture.stored.clone());
            }
            let _ = self.versions.fetch_add(1, Ordering::Relaxed);
            self.retained
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(texture.stored.downgrade());
            None
        }

        pub(crate) fn mark_reader(&self) {
            self.entries.mark_reader();
        }

        pub(crate) fn inherit_reader_provenance(
            &self,
            source: &TextureCache,
            target: &TextureCache,
        ) {
            self.entries
                .set_reader(target.id(), self.reader_derived(source));
        }

        pub(crate) fn reader_derived(&self, cache: &TextureCache) -> bool {
            self.entries.reader_derived(cache.id())
        }

        pub(crate) fn reader_sampling(
            &self,
            cache: &TextureCache,
        ) -> Option<crate::ReaderSampling> {
            if let Some(sampling) = self.entries.reader_sampling(cache.id()) {
                return Some(sampling);
            }
            let (view, size) = self.stored_view_and_size(cache.id())?;
            let held = TextureCache::new();
            if !self.store_glass_view(&held, view, size) {
                return None;
            }
            let sampling =
                crate::snapshot_mip::Sampling::filtered(size, vec![(held, (0, 0), size)])?;
            self.entries
                .keep_reader_sampling(cache.id(), sampling.clone());
            Some(sampling)
        }

        /// Texture versions kept for a draw of the frame they were replaced
        /// in: how many were ever kept, and how many are still alive. A
        /// kept version lives until the draws holding it are gone: the
        /// frame's primitives, dropped when the renderer is next reset,
        /// and the composite pipeline's binding, trimmed at the next
        /// present after that.
        pub(crate) fn retained_versions(&self) -> (u64, usize) {
            let mut retained = self.retained.lock().unwrap_or_else(PoisonError::into_inner);
            retained.retain(crate::stored_view::WeakStoredView::is_alive);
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

        /// See [`TextureRenderer::placed_within`].
        pub(crate) fn placed(&self, id: Id) -> Option<super::PlacedTexture> {
            self.entries.placed(id)
        }

        pub(crate) fn records_precede(&self, epoch: u64) -> bool {
            self.entries.lock().values().all(|entry| match entry {
                Entry::Recorded(texture) => texture.source().epoch < epoch,
                Entry::Uncacheable { .. } => true,
            })
        }

        /// See [`TextureRenderer::recorded_of`].
        pub(crate) fn recorded_of(&self, id: Id) -> Option<(Size<u32>, f32)> {
            Entries::recorded(&self.entries.lock(), id)
        }

        /// Named glass source scale captured at the original run boundary.
        pub(crate) fn glass_source_scale(&self, id: Id) -> Option<f32> {
            self.entries.source(id).map(|source| source.scale)
        }

        /// Filters one graph-owned coherent glass picture without registering
        /// it as an application cache. The returned view is retained by the
        /// exclusion-keyed graph cache; no root/source readback is involved.
        pub(crate) fn filter_glass_picture(
            &self,
            source: crate::stored_view::ReadView,
            source_size: Size<u32>,
            job: &crate::effect::FilterJob,
        ) -> crate::stored_view::StoredView {
            let pipelines = self.filters.get_or_init(|| {
                crate::effect::gpu::FilterPipelines::new(
                    &self.gpu.device,
                    &self.gpu.queue,
                    crate::CACHE_FORMAT,
                )
            });
            pipelines.run_stored_read(
                &self.gpu.device,
                &self.gpu.queue,
                source,
                source_size,
                job,
                None,
            )
        }

        /// Filters one bounded native input window whose texels occupy an
        /// explicit rectangle in the job's global lattice. The explicit
        /// rectangle keeps reductions anchored to the complete picture when
        /// a multipart backdrop is assembled from several GPU views.
        pub(crate) fn filter_glass_picture_window(
            &self,
            source: crate::stored_view::ReadView,
            source_rect: iced_animate::filter::chain::TexelRect,
            job: &crate::effect::FilterJob,
        ) -> crate::stored_view::StoredView {
            let pipelines = self.filters.get_or_init(|| {
                crate::effect::gpu::FilterPipelines::new(
                    &self.gpu.device,
                    &self.gpu.queue,
                    crate::CACHE_FORMAT,
                )
            });
            pipelines.run_stored_read_rect(
                &self.gpu.device,
                &self.gpu.queue,
                source,
                source_rect,
                job,
                None,
            )
        }

        /// Filters a finite logical cache store that is retained as bounded
        /// windows rather than one texture. `sample` supplies native cache
        /// RGBA bytes and may lazily render/read the window containing the
        /// requested texel.
        pub(crate) fn filter_streamed_glass_picture(
            &self,
            source: iced_animate::filter::chain::TexelRect,
            job: &crate::effect::FilterJob,
            sample: impl Fn(i64, i64) -> [u8; 4],
        ) -> crate::stored_view::StoredView {
            let pipelines = self.filters.get_or_init(|| {
                crate::effect::gpu::FilterPipelines::new(
                    &self.gpu.device,
                    &self.gpu.queue,
                    crate::CACHE_FORMAT,
                )
            });
            pipelines.run_streamed_stored(&self.gpu.device, &self.gpu.queue, source, job, sample)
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

        /// What a pane of glass over `id` reads (D56): see
        /// [`GlassRead`](super::GlassRead).
        pub(crate) fn glass_read(&self, id: Id) -> Option<super::GlassRead> {
            self.entries.glass_read(id, &self.windows)
        }

        /// The blurred backdrop of the texture of `id`: the derived view,
        /// over the source grown by the chain's reach (D13,
        /// `derivative_extent`), and the source's
        /// [placement](Source::placement) on screen grown to match, which a
        /// pane of glass samples it through; or
        /// [`Oversized`](super::Derivative::Oversized) when that derivative
        /// does not `fit` one texture.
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
            frost: &super::Frost,
            fits: impl Fn(Size<u32>) -> bool,
        ) -> Option<super::Derivative<Frosted>> {
            // The source's size is read here and the view itself only after
            // `derived` is taken, so a re-record landing between the two
            // would pair a size with a texture of a different one. The
            // record and draw pipeline of this crate is single-threaded by
            // construction, so that cannot happen; and if it ever could,
            // the epoch stored alongside would be stale and the next frame
            // would rebuild the derivative anyway.
            let id = self.entries.read_flattened(id);
            let source = self.entries.source(id)?;
            let resolved = crate::effect::FrostPlan::resolve(frost, source.scale)?;
            let (epoch, source_size, scale) = (source.epoch, source.size, source.scale);
            let key = resolved.key(id);
            let window = super::derived_window(&self.windows, id, 1);
            let anchor = super::lattice_anchor(source.placement, source_size, window);
            let Some((extent, placement)) = super::derivative_extent(
                &resolved,
                source_size,
                source.placement,
                window,
                anchor,
                &fits,
            ) else {
                return Some(super::Derivative::Oversized(super::OversizedSource {
                    id,
                    size: source_size,
                    scale,
                    placement: source.placement,
                }));
            };

            // Lock order is always derived -> entries, matching the software
            // store: `view` and the liveness lookup below take the entries
            // lock nested inside this one, and nothing here ever takes them
            // the other way round.
            let mut derived = self.derived.lock().unwrap_or_else(PoisonError::into_inner);

            if derived.get(&key).is_none_or(|entry| {
                entry.epoch != epoch || entry.extent != extent || entry.anchor != anchor
            }) {
                let (source, _) = self.read_view_and_size(id)?;
                let liveness = {
                    let entries = self.entries.lock();
                    entries.get(&id)?.liveness().clone()
                };
                let pipelines = self.filters.get_or_init(|| {
                    crate::effect::gpu::FilterPipelines::new(
                        &self.gpu.device,
                        &self.gpu.queue,
                        crate::CACHE_FORMAT,
                    )
                });
                // The whole source, filtered at its own resolution, over
                // where the chain draws (D13): the derivative is read as the
                // source is, through the source's placement grown to it.
                let view = pipelines.run_stored_read(
                    &self.gpu.device,
                    &self.gpu.queue,
                    source,
                    source_size,
                    &resolved.job_over(extent, scale, anchor),
                    None,
                );
                let _ = self.blurs.fetch_add(1, Ordering::Relaxed);
                let _ = derived.insert(
                    key.clone(),
                    DerivedView {
                        stored: view,
                        epoch,
                        extent,
                        anchor,
                        idle: 0,
                        liveness,
                    },
                );
            }

            let entry = derived.get_mut(&key)?;
            entry.idle = 0;

            Some(super::Derivative::Ready((
                entry.stored.render().clone(),
                placement,
                window,
            )))
        }

        /// See [`TextureRenderer::filter_texture`]: `shader/effect.wgsl`,
        /// the software store's arithmetic (`effect::gpu`).
        pub(crate) fn filter(
            &self,
            source: &TextureCache,
            target: &TextureCache,
            job: &crate::effect::FilterJob,
        ) -> bool {
            let reader = self.reader_derived(source);
            let size = clamp_size(job.size());
            if size != job.size() {
                return false;
            }
            let (source_view, source_size, existing) = {
                let entries = self.entries.lock();
                let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                    return false;
                };
                let existing = match entries.get(&target.id()) {
                    Some(Entry::Recorded(target)) if target.size == size => self.reusable(target),
                    _ => None,
                };
                (texture.stored.read(), texture.size, existing)
            };
            let view = if self.gpu.is_lavapipe
                && !self.headless()
                && crate::effect::fits_native_image(source_size, job)
            {
                // This adapter executes both sides in host memory. Synchronize
                // the recorded source once per filter miss, then upload into
                // the normal retained target before its first draw.
                let _span = crate::timing::cpu_span("lavapipe layer filter");
                let (source, _) = source_view.into_parts();
                let pixels = crate::renderer::read_back(&self.gpu, &source, source_size);
                let bytes = crate::effect::run_native_image(&pixels, source_size, job);
                let target = existing.unwrap_or_else(|| self.create_view(size));
                self.gpu.queue.write_texture(
                    target.render().texture().as_image_copy(),
                    &bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(size.width * 4),
                        rows_per_image: None,
                    },
                    target.render().texture().size(),
                );
                target
            } else {
                let pipelines = self.filters.get_or_init(|| {
                    crate::effect::gpu::FilterPipelines::new(
                        &self.gpu.device,
                        &self.gpu.queue,
                        crate::CACHE_FORMAT,
                    )
                });
                pipelines.run_stored_read(
                    &self.gpu.device,
                    &self.gpu.queue,
                    source_view,
                    source_size,
                    job,
                    existing,
                )
            };
            let mut entries = self.entries.lock();
            let placement = match entries.get(&target.id()) {
                Some(Entry::Recorded(texture)) => texture.placement,
                _ => super::UNPLACED,
            };
            let _ = entries.insert(
                target.id(),
                Entry::Recorded(WgpuTexture {
                    recorded_generation: 0,
                    stored: view,
                    size,
                    scale_factor: job.scale(),
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement,
                    read_in: None,
                    _gradient_recording: None,
                }),
            );
            drop(entries);
            self.entries.set_reader(target.id(), reader);
            target.note_record();
            true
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

        /// The owning window/store's actual frame clock. Recording and
        /// nested renderers share this store; segment trims do not advance it.
        pub(crate) fn gradient_frame(&self) -> crate::gradient::gpu::FrameClock {
            crate::gradient::gpu::FrameClock::new(self.entries.snapshots.id(), &self.entries.frame)
        }

        /// The store's source snapshots (D22).
        pub(crate) fn snapshots(&self) -> &crate::SnapshotStore {
            &self.entries.snapshots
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

    #[cfg(test)]
    mod transfer_tests {
        use super::*;
        use iced_core::{Point, Rectangle, Size};

        fn image(byte: u8) -> crate::TransferImage {
            crate::TransferImage {
                size: Size::new(1, 1),
                scale: 1.0,
                encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
                bytes: Arc::from([byte, 0, 0, 255]),
            }
        }

        fn version(content: u64) -> crate::node::SnapshotVersion {
            crate::node::SnapshotVersion {
                generation: 1,
                content,
                placement: 1,
            }
        }

        #[test]
        fn publication_readback_is_canonical_rgba_for_both_texture_orders() {
            let original = [11, 22, 33, 44, 55, 66, 77, 88];
            let mut rgba = original;
            transfer_rgba(wgpu::TextureFormat::Rgba8UnormSrgb, &mut rgba);
            assert_eq!(rgba, original);

            let mut bgra = original;
            transfer_rgba(wgpu::TextureFormat::Bgra8UnormSrgb, &mut bgra);
            assert_eq!(bgra, [33, 22, 11, 44, 77, 66, 55, 88]);
        }

        #[test]
        fn closing_a_transfer_poller_never_waits_for_its_gpu_worker() {
            let (send, receive) = std::sync::mpsc::channel();
            let (finished, completion) = std::sync::mpsc::channel();
            let worker = std::thread::spawn(move || {
                assert!(receive.recv().is_err(), "closing wakes the idle worker");
                finished.send(()).expect("the test receives completion");
            });
            let poller = TransferPoller {
                send: Some(send),
                worker: Some(worker),
            };

            drop(poller);
            completion.recv().expect("the joined worker completed");
        }

        #[test]
        fn multipart_callbacks_preserve_part_order_and_never_publish_partial_payloads() {
            let domain = crate::publication::Domain::new();
            let publisher_store = 301;
            let reader_store = 302;
            let _publisher_store = domain.register_store(publisher_store);
            let _reader_store = domain.register_store(reader_store);
            let publisher = crate::effect::Publisher::window(iced_core::window::Id::unique());
            let _claim = domain.claim(publisher_store, publisher);
            let source = crate::TextureCache::new();
            assert!(domain.demand(reader_store, &source, Some(publisher)));
            let parts = vec![
                crate::node::Part {
                    rect: Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0)),
                    size: Size::new(1, 1),
                    own: Some([0.0, 0.0, 1.0, 1.0]),
                    grid: (0, 0),
                },
                crate::node::Part {
                    rect: Rectangle::new(Point::new(1.0, 0.0), Size::new(1.0, 1.0)),
                    size: Size::new(1, 1),
                    own: Some([1.0, 0.0, 2.0, 1.0]),
                    grid: (1, 0),
                },
            ];
            let versions = Arc::new(Mutex::new(HashMap::from([(source.id(), version(1))])));
            let pending = Arc::new(Mutex::new(PendingTransfer {
                transfer: Some(crate::TransferSnapshot {
                    source: source.id(),
                    version: version(1),
                    held: Some(crate::node::SourceHeld {
                        extent: Rectangle::new(Point::ORIGIN, Size::new(2.0, 1.0)),
                        layout_origin: Point::ORIGIN,
                        scale: 1.0,
                        window_scale: 1.0,
                        parts: parts.clone(),
                        to_root: Homography::IDENTITY,
                        placed: true,
                        source_frame: 7,
                    }),
                    images: Arc::from([]),
                }),
                images: vec![None, None],
                remaining: 2,
                failed: false,
                publication: Arc::clone(&domain),
                store: publisher_store,
                versions: Arc::clone(&versions),
            }));

            let announcement = pending.lock().unwrap().transfer.clone().unwrap();
            assert!(domain.publish_transfer(publisher_store, announcement));

            // Complete the second part first. Nothing is eligible until the
            // first part also completes.
            finish_transfer_part(&pending, 1, Some(image(0x22)));
            domain.start_boundary(reader_store);
            assert!(
                domain
                    .resolved_transfer_at_boundary(reader_store, source.id(), Some(publisher))
                    .unwrap()
                    .is_none()
            );
            finish_transfer_part(&pending, 0, Some(image(0x11)));
            domain.start_boundary(reader_store);
            assert!(versions.lock().unwrap().is_empty());
            let complete = domain
                .resolved_transfer_at_boundary(reader_store, source.id(), Some(publisher))
                .unwrap()
                .unwrap();
            assert_eq!(complete.snapshot.images[0].bytes[0], 0x11);
            assert_eq!(complete.snapshot.images[1].bytes[0], 0x22);
            assert_eq!(complete.snapshot.held.as_ref().unwrap().parts, parts);

            // One failed/cancelled part makes the whole next version
            // ineligible; the previously complete pair remains selected.
            let failed_source = crate::TextureCache::new();
            let failed = Arc::new(Mutex::new(PendingTransfer {
                transfer: Some(crate::TransferSnapshot {
                    source: failed_source.id(),
                    version: version(2),
                    held: None,
                    images: Arc::from([]),
                }),
                images: vec![None, None],
                remaining: 2,
                failed: false,
                publication: Arc::clone(&domain),
                store: publisher_store,
                versions: Arc::new(Mutex::new(HashMap::new())),
            }));
            finish_transfer_part(&failed, 1, None);
            finish_transfer_part(&failed, 0, Some(image(0x33)));
            domain.start_boundary(reader_store);
            assert!(
                domain
                    .resolved_transfer_at_boundary(
                        reader_store,
                        failed_source.id(),
                        Some(publisher),
                    )
                    .unwrap()
                    .is_none()
            );
        }
    }
}

#[cfg(feature = "wgpu")]
pub(crate) use gpu::{GpuContext, WgpuCacheStore};

#[cfg(feature = "tiny-skia")]
mod cpu {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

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
        /// Cache generation captured before native recording, zero for other producers.
        recorded_generation: u64,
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

    fn soft_entries_trace_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("LUMINATE_TRACE_SOFT_ENTRIES").is_some())
    }

    fn overflow_taps_trace_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("LUMINATE_TRACE_OVERFLOW_TAPS").is_some())
    }

    // Opt-in receipt for the unchanged overflow-cut native-tap oracle.
    #[allow(clippy::too_many_arguments)]
    fn trace_overflow_reduction(
        source: Id,
        target: Id,
        levels: u32,
        offset: (i32, i32),
        target_size: Size<u32>,
        scale: f32,
        pixmap: &tiny_skia::Pixmap,
        reduced: &(Vec<u8>, Size<u32>),
    ) {
        eprintln!(
            "overflow-reduce source={source:?} target={target:?} levels={levels} source_size={:?} reduced_size={:?} offset={offset:?} target_size={target_size:?} scale={scale:?}",
            (pixmap.width(), pixmap.height()),
            reduced.1
        );
        let Some(side) = 1_u32.checked_shl(levels).filter(|side| *side <= 16) else {
            return;
        };
        for y in 39..=41_u32 {
            for x in 0..=1_u32 {
                if x >= reduced.1.width || y >= reduced.1.height {
                    continue;
                }
                let at = (y as usize * reduced.1.width as usize + x as usize) * 4;
                let mut alpha_rows = Vec::new();
                let mut colour_zero = true;
                for dy in 0..side {
                    let mut row = Vec::new();
                    for dx in 0..side {
                        let (sx, sy) = (x * side + dx, y * side + dy);
                        if sx < pixmap.width() && sy < pixmap.height() {
                            let i = (sy as usize * pixmap.width() as usize + sx as usize) * 4;
                            let tap = &pixmap.data()[i..i + 4];
                            colour_zero &= tap[..3] == [0; 3];
                            row.push(tap[3]);
                        } else {
                            row.push(0);
                        }
                    }
                    alpha_rows.push(row);
                }
                eprintln!(
                    "overflow-reduce-tap source={source:?} target={target:?} output=({x},{y}) raw_bgra={:?} source_origin=({},{}) source_colour_zero={colour_zero} source_alpha_rows={alpha_rows:?}",
                    &reduced.0[at..at + 4],
                    x * side,
                    y * side
                );
            }
        }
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
        /// What it covers, in the source's texels: see the wgpu store's
        /// `DerivedView::extent`.
        extent: iced_animate::filter::chain::TexelRect,
        /// Where its reductions were anchored: see the wgpu store's
        /// `DerivedView::anchor`.
        anchor: (i64, i64),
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
        pub(crate) geometry_plans: crate::context::gpu_plan::Cache,
        default_font: Font,
        default_text_size: Pixels,
        /// Application publication namespace shared by sibling windows.
        /// Their content entries and frame clocks are deliberately private.
        publication: Arc<crate::publication::Domain>,
        /// Installed only for an actual top-level renderer, not the
        /// compositor's factory store.
        registration: OnceLock<crate::publication::StoreRegistration>,
        pub(super) entries: Entries<TinySkiaTexture>,
        // Only private immutable copies; weak metadata cannot extend their lifetime.
        frozen: Mutex<Vec<(Id, Weak<Inner>)>>,
        pub(super) pool: Pool<iced_tiny_skia::Renderer>,
        /// Blurred derivatives, one per `(source, radius, downscale)`; see
        /// [`Derived`].
        derived: Mutex<HashMap<crate::effect::FrostKey, Derived>>,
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
        /// The resamples of each canonical glass derivative (D56), one per
        /// pane reading it, with what decided their pixels and the frame
        /// boundaries passed since last read: see `glass_resampled`.
        canonical: Mutex<HashMap<Id, Vec<PaneResample>>>,
    }

    /// One pane's resample of a canonical glass derivative: what decided its
    /// pixels, the raster, and the frame boundaries passed since last read.
    type PaneResample = (ResampleKey, image::Handle, u32);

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
        /// The `f64` map the read object is built from (D44 R2).
        to_device: crate::read::Map64,
        /// A snapshot's immutable content version and exact authored clip.
        /// A clean COW part may keep its own epoch while another part that
        /// contributes to this minified footprint changes.
        snapshot: Option<(u64, Option<[u32; 4]>)>,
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
                to_device: resample.to_device,
                snapshot: None,
            }
        }

        fn with_snapshot(mut self, prepared: Option<&crate::snapshot_mip::Prepared>) -> Self {
            self.snapshot = prepared.map(crate::snapshot_mip::Prepared::key);
            self
        }
    }

    impl crate::node::GlassPlaces for TinySkiaCacheStore {
        fn placed_within(&self, id: Id) -> Option<super::PlacedTexture> {
            self.placed(id)
        }

        fn glass_read(&self, id: Id) -> Option<super::GlassRead> {
            TinySkiaCacheStore::glass_read(self, id)
        }
    }

    impl TinySkiaCacheStore {
        pub(crate) fn new(default_font: Font, default_text_size: Pixels) -> Self {
            Self::in_domain(
                default_font,
                default_text_size,
                crate::publication::Domain::new(),
            )
        }

        fn in_domain(
            default_font: Font,
            default_text_size: Pixels,
            publication: Arc<crate::publication::Domain>,
        ) -> Self {
            Self {
                default_font,
                default_text_size,
                publication,
                registration: OnceLock::new(),
                geometry_plans: crate::context::gpu_plan::Cache::default(),
                entries: Entries::new(),
                frozen: Mutex::new(Vec::new()),
                pool: Pool::new(),
                derived: Mutex::new(HashMap::new()),
                blurs: AtomicU64::new(0),
                resamples: AtomicU64::new(0),
                hashes: Mutex::new(HashMap::new()),
                windows: Mutex::new(HashMap::new()),
                grids: crate::gradient::mix::Grids::default(),
                canonical: Mutex::new(HashMap::new()),
            }
        }

        /// Makes a top-level window's private content namespace while
        /// retaining the compositor-owned publication domain. Recordings in
        /// that window share the returned store.
        pub(crate) fn fork_window(&self) -> Self {
            Self::in_domain(
                self.default_font,
                self.default_text_size,
                Arc::clone(&self.publication),
            )
        }

        pub(crate) fn publication_domain(&self) -> &Arc<crate::publication::Domain> {
            &self.publication
        }

        pub(crate) fn ensure_publication_registration(&self) {
            let _ = self
                .registration
                .get_or_init(|| self.publication.register_store(self.entries.snapshots.id()));
        }

        /// Marks a frame boundary: drops the state of caches whose last
        /// handle died. Called once per `present`/`screenshot`.
        pub(crate) fn begin_frame(&self) {
            self.geometry_plans.begin_frame();
            self.entries.trim();
            self.retire_frozen();
            // Snapshot tiles follow the same rule as textures.
            self.grids.frame_boundary();
            // Canonical glass derivatives (D56) not drawn lately, and their
            // panes' resamples not read lately (a moving pane's positions).
            crate::node::canonical_glass_frame_boundary(self.snapshots().id(), self);
            self.canonical
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|_, panes| {
                    panes.retain_mut(|(_, _, idle)| {
                        *idle += 1;
                        *idle <= 2
                    });
                    !panes.is_empty()
                });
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
                entry.liveness.strong_count() > 0
                    && entry.idle <= crate::effect::DERIVED_IDLE_FRAMES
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
            let (generation, invalidated) = cache.take_generation();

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
                let existing = match entries.get(&cache.id()) {
                    Some(Entry::Recorded(texture)) if texture.recorded_generation == generation => {
                        Some(texture.recorded())
                    }
                    _ => None,
                };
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
            // Physical pixmap bounds limit writes. Damage must also contain
            // primitive support: an allocation edge is not an authored clip.
            let damage = crate::tape::raster_damage(&mut renderer, &viewport);
            renderer.draw(
                &mut pixmap.as_mut(),
                &mut mask,
                &viewport,
                &[damage],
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
                    texture.recorded_generation = generation;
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
                        recorded_generation: generation,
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
                let reduced = crate::reduce::halve(pixmap.data(), texture.size, levels);
                if overflow_taps_trace_enabled() {
                    trace_overflow_reduction(
                        source.id(),
                        target.id(),
                        levels,
                        offset,
                        size,
                        scale_factor,
                        pixmap,
                        &reduced,
                    );
                }
                reduced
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
                    recorded_generation: 0,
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
            texture.recorded_generation = 0;
            texture.epoch = super::next_epoch();
            drop(entries);
            target.note_record();
            true
        }

        /// D44 R2-F's native-storage reduction. Unlike [`Self::reduce`],
        /// this averages tiny-skia's encoded-premultiplied BGRA bytes and
        /// therefore stays continuous with its level-zero sampler.
        #[allow(clippy::cast_possible_wrap)] // texture sizes are at most 16 384
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn snapshot_reduce(
            &self,
            source: &TextureCache,
            target: &TextureCache,
            levels: u32,
            offset: (i32, i32),
            size: Size<u32>,
            scale_factor: f32,
        ) -> bool {
            let size = clamp_size(size);
            let mut entries = self.entries.lock();
            let reduced = {
                let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                    return false;
                };
                let Some((pixmap, _)) = &texture.scratch else {
                    return false;
                };
                crate::snapshot_mip::halve(
                    pixmap.data(),
                    texture.size,
                    levels,
                    crate::snapshot_mip::StorageEncoding::EncodedSrgbPremultiplied,
                )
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
                    recorded_generation: 0,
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
            texture.recorded_generation = 0;
            texture.epoch = super::next_epoch();
            drop(entries);
            target.note_record();
            true
        }

        /// See [`TextureRenderer::filter_texture`]: the plan run on the
        /// source's pixmap (`effect::run_software`), written as `target`.
        pub(crate) fn filter(
            &self,
            source: &TextureCache,
            target: &TextureCache,
            job: &crate::effect::FilterJob,
        ) -> bool {
            let reader = self.reader_derived(source);
            let size = clamp_size(job.size());
            if size != job.size() || !fits_cpu(size) {
                return false;
            }
            let filtered = {
                let entries = self.entries.lock();
                let Some(Entry::Recorded(texture)) = entries.get(&source.id()) else {
                    return false;
                };
                let Some((pixmap, _)) = &texture.scratch else {
                    return false;
                };
                (
                    pixmap.data().to_vec(),
                    Size::new(pixmap.width(), pixmap.height()),
                )
            };
            // The filter itself runs without the lock held.
            let bytes = crate::effect::run_software(&filtered.0, filtered.1, job);
            let mut entries = self.entries.lock();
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
                    recorded_generation: 0,
                    handle: image::Handle::from_rgba(1, 1, vec![0; 4]),
                    resampled: None,
                    scratch: Some((pixmap, mask)),
                    size,
                    scale_factor: job.scale(),
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement: super::UNPLACED,
                });
            }
            let Entry::Recorded(texture) = entry else {
                return false;
            };
            if let Some((pixmap, _)) = texture.scratch.as_mut() {
                pixmap.data_mut().copy_from_slice(&bytes);
                texture.handle = image::Handle::from_rgba(
                    size.width,
                    size.height,
                    pixmap_to_rgba(pixmap.data()),
                );
            }
            texture.resampled = None;
            texture.scale_factor = job.scale();
            texture.recorded_generation = 0;
            texture.epoch = super::next_epoch();
            drop(entries);
            self.entries.set_reader(target.id(), reader);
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

        /// See [`TextureRenderer::compare_textures`]: decided now, byte for
        /// byte over the premultiplied pixmaps (all a texture holds), with
        /// their sizes and scales; a texture missing or mid-record differs.
        pub(crate) fn compare(&self, a: &TextureCache, b: &TextureCache) -> bool {
            let entries = self.entries.lock();
            let (Some(Entry::Recorded(a)), Some(Entry::Recorded(b))) =
                (entries.get(&a.id()), entries.get(&b.id()))
            else {
                return true;
            };
            let (Some((x, _)), Some((y, _))) = (a.scratch.as_ref(), b.scratch.as_ref()) else {
                return true;
            };
            a.size != b.size
                || a.scale_factor.to_bits() != b.scale_factor.to_bits()
                || x.width() != y.width()
                || x.height() != y.height()
                || x.data() != y.data()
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
            snapshot: Option<&crate::snapshot_mip::Prepared>,
        ) -> Option<image::Handle> {
            self.entries.touch(id);
            let mut entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get_mut(&id) else {
                return None;
            };

            let key =
                ResampleKey::new(texture.epoch, resample, origin, size).with_snapshot(snapshot);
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
            let rgba = match snapshot {
                Some(snapshot) => resample.run_snapshot(texels, origin, size, snapshot),
                None => resample.run(texels, origin, size),
            };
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
            self.with_context_textures(planes, |textures| {
                crate::context::rasterise(&self.geometry_plans, prepared, planes, textures)
            })
        }

        /// Borrows the exact recorded texels of every context plane for one
        /// complete software evaluation. The entries lock stays held only
        /// for `run`; callers must not record or mutate a cache there.
        pub(crate) fn with_context_textures<T>(
            &self,
            planes: &[crate::ContextPlane],
            run: impl FnOnce(&[Option<Texels<'_>>]) -> T,
        ) -> T {
            let caches: Vec<_> = planes.iter().map(|plane| plane.cache.clone()).collect();
            self.with_textures(&caches, run)
        }

        pub(crate) fn texture_size(&self, id: Id) -> Option<Size<u32>> {
            let entries = self.entries.lock();
            match entries.get(&id) {
                Some(Entry::Recorded(texture)) => Some(texture.size),
                _ => None,
            }
        }

        pub(crate) fn with_textures<T>(
            &self,
            caches: &[TextureCache],
            run: impl FnOnce(&[Option<Texels<'_>>]) -> T,
        ) -> T {
            for cache in caches {
                self.entries.touch(cache.id());
            }
            let entries = self.entries.lock();
            let textures: Vec<Option<Texels<'_>>> = caches
                .iter()
                .map(|cache| match entries.get(&cache.id()) {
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
            run(&textures)
        }

        /// Freezes one recorded pixmap for a deferred semantic segment.
        /// The returned cache owns an exact premultiplied-BGRA byte copy;
        /// later recording through the public cache handle can neither
        /// mutate nor evict the earlier segment's P sample.
        pub(crate) fn freeze_texture(&self, source: &TextureCache) -> Option<TextureCache> {
            self.entries.touch(source.id());
            let (bytes, size, scale_factor) = {
                let entries = self.entries.lock();
                let Entry::Recorded(texture) = entries.get(&source.id())? else {
                    return None;
                };
                let (pixmap, _) = texture.scratch.as_ref()?;
                (
                    pixmap.data().to_vec(),
                    Size::new(pixmap.width(), pixmap.height()),
                    texture.scale_factor,
                )
            };
            let target = TextureCache::new();
            let mut pixmap = tiny_skia::Pixmap::new(size.width, size.height)?;
            let mask = tiny_skia::Mask::new(size.width, size.height)?;
            pixmap.data_mut().copy_from_slice(&bytes);
            let handle =
                image::Handle::from_rgba(size.width, size.height, pixmap_to_rgba(pixmap.data()));
            let mut entries = self.entries.lock();
            let _ = entries.insert(
                target.id(),
                Entry::Recorded(TinySkiaTexture {
                    recorded_generation: 0,
                    handle,
                    resampled: None,
                    scratch: Some((pixmap, mask)),
                    size,
                    scale_factor,
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement: super::UNPLACED,
                }),
            );
            drop(entries);
            target.note_record();
            self.frozen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((target.id(), target.liveness()));
            if soft_entries_trace_enabled() {
                eprintln!(
                    "soft-entries freeze store={:p} frame={} source={:?} target={:?} size={size:?} scale={scale_factor:?} reason=deferred-semantic-source",
                    std::ptr::from_ref(&self.entries),
                    self.frame(),
                    source.id(),
                    target.id(),
                );
            }
            Some(target)
        }

        /// Retires private copies after deferred payload owners are released.
        /// This is not a frame boundary: no epoch, idle age or publication changes.
        pub(crate) fn retire_frozen(&self) {
            let mut dead = std::collections::HashSet::new();
            self.frozen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|(id, owner)| {
                    if owner.strong_count() == 0 {
                        dead.insert(*id);
                        false
                    } else {
                        true
                    }
                });
            if dead.is_empty() {
                return;
            }
            // Same lock order as Entries::trim. A zero strong count cannot
            // be resurrected, and these IDs are never reused.
            let mut nesting = self.entries.nesting();
            let mut entries = self.entries.lock();
            for id in &dead {
                entries.remove(id);
                nesting.children.remove(id);
                nesting.placed_in.remove(id);
            }
            drop((nesting, entries));
            let mut reader = self.entries.reader.lock().unwrap();
            for id in &dead {
                reader.versions.remove(id);
                reader.sampling.remove(id);
            }
            drop(reader);
            let mut used = self
                .entries
                .used
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for id in &dead {
                used.remove(id);
            }
            drop(used);
            let mut evictable = self
                .entries
                .evictable
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for id in &dead {
                evictable.remove(id);
            }
            drop(evictable);
            let mut flattened = self.entries.flattened();
            for id in &dead {
                flattened.read.remove(id);
            }
            flattened
                .surfaces
                .retain(|key, surface| !dead.contains(key) && !dead.contains(surface));
        }

        pub(crate) fn mark_reader(&self) {
            self.entries.mark_reader();
        }

        pub(crate) fn inherit_reader_provenance(
            &self,
            source: &TextureCache,
            target: &TextureCache,
        ) {
            self.entries
                .set_reader(target.id(), self.reader_derived(source));
        }

        pub(crate) fn reader_derived(&self, cache: &TextureCache) -> bool {
            self.entries.reader_derived(cache.id())
        }

        pub(crate) fn reader_sampling(
            &self,
            cache: &TextureCache,
        ) -> Option<crate::ReaderSampling> {
            if let Some(sampling) = self.entries.reader_sampling(cache.id()) {
                return Some(sampling);
            }
            let (size, _) = self.recorded_of(cache.id())?;
            let held = self.freeze_texture(cache)?;
            let sampling =
                crate::snapshot_mip::Sampling::filtered(size, vec![(held, (0, 0), size)])?;
            self.entries
                .keep_reader_sampling(cache.id(), sampling.clone());
            Some(sampling)
        }

        /// The recorded texel scale of a named glass source. Frost radius
        /// resolves in this lattice, not in the destination renderer's
        /// possibly different scale.
        pub(crate) fn glass_source_scale(&self, id: Id) -> Option<f32> {
            self.entries.source(id).map(|source| source.scale)
        }

        /// Stores one coherent premultiplied RGBA reader picture without a
        /// straight-alpha round trip in the texture used by the software
        /// context evaluator. The iced handle is only its presentation
        /// mirror; exact sampling reads the pixmap bytes below.
        pub(crate) fn store_glass_picture(
            &self,
            target: &TextureCache,
            picture: &crate::glass_graph::soft::Picture,
            scale_factor: f32,
        ) -> bool {
            let width = u32::try_from(picture.region.x1 - picture.region.x0).ok();
            let height = u32::try_from(picture.region.y1 - picture.region.y0).ok();
            let Some(size) = width
                .zip(height)
                .map(|(width, height)| Size::new(width, height))
            else {
                return false;
            };
            if size.width == 0 || size.height == 0 || !fits_cpu(size) {
                return false;
            }
            let mut bgra = picture.rgba.clone();
            for texel in bgra.as_chunks_mut::<4>().0 {
                texel.swap(0, 2);
            }
            let Some(mut pixmap) = tiny_skia::Pixmap::new(size.width, size.height) else {
                return false;
            };
            if pixmap.data().len() != bgra.len() {
                return false;
            }
            pixmap.data_mut().copy_from_slice(&bgra);
            let Some(mask) = tiny_skia::Mask::new(size.width, size.height) else {
                return false;
            };
            let handle =
                image::Handle::from_rgba(size.width, size.height, pixmap_to_rgba(pixmap.data()));
            let mut entries = self.entries.lock();
            let entry = entries
                .entry(target.id())
                .or_insert_with(|| Entry::Uncacheable {
                    liveness: target.liveness(),
                });
            *entry = Entry::Recorded(TinySkiaTexture {
                recorded_generation: 0,
                handle,
                resampled: None,
                scratch: Some((pixmap, mask)),
                size,
                scale_factor,
                liveness: target.liveness(),
                epoch: super::next_epoch(),
                placement: super::UNPLACED,
            });
            drop(entries);
            target.note_record();
            true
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

        /// See [`TextureRenderer::placed_within`].
        pub(crate) fn placed(&self, id: Id) -> Option<super::PlacedTexture> {
            self.entries.placed(id)
        }

        pub(crate) fn records_precede(&self, epoch: u64) -> bool {
            self.entries.lock().values().all(|entry| match entry {
                Entry::Recorded(texture) => texture.source().epoch < epoch,
                Entry::Uncacheable { .. } => true,
            })
        }

        /// See [`TextureRenderer::recorded_of`].
        pub(crate) fn recorded_of(&self, id: Id) -> Option<(Size<u32>, f32)> {
            Entries::recorded(&self.entries.lock(), id)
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

        /// What a pane of glass over `id` reads (D56): see
        /// [`GlassRead`](super::GlassRead).
        pub(crate) fn glass_read(&self, id: Id) -> Option<super::GlassRead> {
            self.entries.glass_read(id, &self.windows)
        }

        /// A canonical glass derivative's texture (`id`, made as `stamp`
        /// says) resampled for a pane of glass, as `frosted` resamples its
        /// own derivative: a raster of `size` device pixels from `origin`,
        /// kept while everything that decides its pixels is the same (a
        /// still pane resamples once). `None` when the texture is gone.
        pub(crate) fn glass_resampled(
            &self,
            id: Id,
            stamp: u64,
            resample: &Resample,
            origin: (i32, i32),
            size: Size<u32>,
        ) -> Option<image::Handle> {
            let wanted = ResampleKey::new(stamp, resample, origin, size);
            let mut kept = self
                .canonical
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            // Every pane over a shared derivative keeps its own (GATE's
            // GL-R3: one per derivative, two still panes resampled each
            // frame).
            if let Some((_, handle, idle)) = kept
                .get_mut(&id)
                .and_then(|panes| panes.iter_mut().find(|(key, _, _)| *key == wanted))
            {
                *idle = 0;
                return Some(handle.clone());
            }
            let rgba = {
                let entries = self.entries.lock();
                let Some(Entry::Recorded(texture)) = entries.get(&id) else {
                    return None;
                };
                let (pixmap, _) = texture.scratch.as_ref()?;
                let texels = Texels {
                    bytes: pixmap.data(),
                    size: Size::new(pixmap.width(), pixmap.height()),
                };
                resample.run(texels, origin, size)
            };
            let _ = self.resamples.fetch_add(1, Ordering::Relaxed);
            let handle = image::Handle::from_rgba(size.width, size.height, rgba);
            // Alive while its derivative's texture is, and while read
            // (`begin_frame` ages them).
            {
                let entries = self.entries.lock();
                kept.retain(|kept, _| entries.contains_key(kept));
            }
            kept.entry(id)
                .or_default()
                .push((wanted, handle.clone(), 0));
            Some(handle)
        }

        /// The blurred backdrop of the texture of `id`, resampled for a pane
        /// of glass into a raster of device pixels drawn one texel per
        /// pixel, as a composite is (see [`handle_resampled`]).
        ///
        /// `raster` is handed the source's [placement](Source::placement),
        /// grown to the derivative (D13: the source and the chain's reach,
        /// `derivative_extent`), and returns the resample — whose map runs
        /// from device pixels to the derivative's normalised coordinates, so
        /// `bounds` is the unit square, and whose
        /// [`Pane`](crate::resample::Pane) cuts it to the glass — and the
        /// device rectangle to fill, or `None` when the glass and the
        /// derivative do not meet. The backdrop is read at exactly the
        /// positions the GPU reads it, rotated, skewed or mirrored as the
        /// source was drawn. [`Oversized`](super::Derivative::Oversized)
        /// when the derivative does not `fit` one texture.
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
            frost: &super::Frost,
            fits: impl Fn(Size<u32>) -> bool,
            raster: impl FnOnce(
                Homography,
                Option<[f32; 4]>,
            ) -> Option<(Resample, (i32, i32), Size<u32>)>,
        ) -> Option<super::Derivative<image::Handle>> {
            let id = self.entries.read_flattened(id);
            let source = self.entries.source(id)?;
            let resolved = crate::effect::FrostPlan::resolve(frost, source.scale)?;
            let window = super::derived_window(&self.windows, id, 1);
            let anchor = super::lattice_anchor(source.placement, source.size, window);
            // What the derivative covers (D13: the source and the chain's
            // reach), and the placement it is resampled through.
            let Some((extent, placement)) = super::derivative_extent(
                &resolved,
                source.size,
                source.placement,
                window,
                anchor,
                &fits,
            ) else {
                return Some(super::Derivative::Oversized(super::OversizedSource {
                    id,
                    size: source.size,
                    scale: source.scale,
                    placement: source.placement,
                }));
            };
            let (resample, origin, size) = raster(placement, window)?;
            let epoch = source.epoch;

            let key = resolved.key(id);
            let target = Size::new(
                u32::try_from(extent.x1 - extent.x0).ok()?,
                u32::try_from(extent.y1 - extent.y0).ok()?,
            );

            // Lock order is always derived -> entries: `blurred_pixels`
            // below takes and releases the entries lock on its own, nested
            // inside this one, and never the other way around.
            let mut derived = self.derived.lock().unwrap_or_else(PoisonError::into_inner);

            let stale = derived.get(&key).is_none_or(|existing| {
                existing.epoch != epoch || existing.extent != extent || existing.anchor != anchor
            });

            if stale {
                let pixels =
                    self.filtered_pixels(id, &resolved.job_over(extent, source.scale, anchor))?;
                let liveness = {
                    let entries = self.entries.lock();
                    entries.get(&id)?.liveness().clone()
                };
                let _ = self.blurs.fetch_add(1, Ordering::Relaxed);
                let _ = derived.insert(
                    key.clone(),
                    Derived {
                        pixels,
                        size: target,
                        epoch,
                        extent,
                        anchor,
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
                return Some(super::Derivative::Ready(handle.clone()));
            }

            let texels = Texels {
                bytes: &entry.pixels,
                size: entry.size,
            };
            let rgba = resample.run(texels, origin, size);
            let handle = image::Handle::from_rgba(size.width, size.height, rgba);
            entry.resampled = Some((wanted, handle.clone()));

            Some(super::Derivative::Ready(handle))
        }

        /// The pixmap of `id`, filtered by `job` (premultiplied BGRA8, the
        /// pixmap's layout). `None` if the pixmap is not available (a
        /// record is in progress, or the entry is gone).
        ///
        /// Copies the pixmap and drops the entries lock before filtering, so
        /// the filter itself never runs with the lock held.
        fn filtered_pixels(&self, id: Id, job: &crate::effect::FilterJob) -> Option<Vec<u8>> {
            let entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get(&id) else {
                return None;
            };
            let (pixmap, _) = texture.scratch.as_ref()?;
            let (pixels, size) = (
                pixmap.data().to_vec(),
                Size::new(pixmap.width(), pixmap.height()),
            );
            drop(entries);
            Some(crate::effect::run_software(&pixels, size, job))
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

        /// The store's source snapshots (D22).
        pub(crate) fn snapshots(&self) -> &crate::SnapshotStore {
            &self.entries.snapshots
        }

        /// The stored texels of `id`, premultiplied RGBA:
        /// `testing::texture_bytes`.
        pub(crate) fn texture_bytes(&self, id: Id) -> Option<(Size<u32>, Vec<u8>)> {
            self.transfer_bytes(id)
                .map(|(size, _, bytes)| (size, bytes))
        }

        /// Canonical bytes and scale captured under one entries lock.
        pub(crate) fn transfer_bytes(&self, id: Id) -> Option<(Size<u32>, f32, Vec<u8>)> {
            let entries = self.entries.lock();
            let Some(Entry::Recorded(texture)) = entries.get(&id) else {
                return None;
            };
            let (pixmap, _) = texture.scratch.as_ref()?;
            let mut bytes = pixmap.data().to_vec();
            for texel in bytes.chunks_mut(4) {
                texel.swap(0, 2);
            }
            Some((
                Size::new(pixmap.width(), pixmap.height()),
                texture.scale_factor,
                bytes,
            ))
        }

        /// Imports canonical premultiplied encoded-RGBA bytes without a
        /// backend round trip. The scratch pixmap remains BGRA, as required
        /// by tiny-skia; the iced handle is its straight-alpha mirror.
        pub(crate) fn import_transfer_image(
            &self,
            image: &crate::TransferImage,
        ) -> Option<TextureCache> {
            if image.size.width == 0
                || image.size.height == 0
                || !image.scale.is_finite()
                || image.scale <= 0.0
                || !fits_cpu(image.size)
                || image.bytes.len() != image.size.width as usize * image.size.height as usize * 4
            {
                return None;
            }
            let target = TextureCache::new();
            let mut pixmap = tiny_skia::Pixmap::new(image.size.width, image.size.height)?;
            let mask = tiny_skia::Mask::new(image.size.width, image.size.height)?;
            let bytes = image.bytes_for(crate::TransferEncoding::EncodedSrgbPremultipliedRgba8);
            pixmap.data_mut().copy_from_slice(&bytes);
            for texel in pixmap.data_mut().as_chunks_mut::<4>().0 {
                texel.swap(0, 2);
            }
            let handle = image::Handle::from_rgba(
                image.size.width,
                image.size.height,
                pixmap_to_rgba(pixmap.data()),
            );
            let old = self.entries.lock().insert(
                target.id(),
                Entry::Recorded(TinySkiaTexture {
                    recorded_generation: 0,
                    handle,
                    resampled: None,
                    scratch: Some((pixmap, mask)),
                    size: image.size,
                    scale_factor: image.scale,
                    liveness: target.liveness(),
                    epoch: super::next_epoch(),
                    placement: super::UNPLACED,
                }),
            );
            debug_assert!(old.is_none());
            target.note_record();
            Some(target)
        }

        /// Whether the store holds a texture of `id`. Diagnostics only.
        pub(crate) fn holds(&self, id: Id) -> bool {
            self.entries.lock().contains_key(&id)
        }

        /// Textures the store is holding. Diagnostics only.
        pub(crate) fn texture_count(&self) -> usize {
            self.trace_entries("texture-count");
            self.entries.lock().len()
        }

        /// Opt-in allocation ownership receipt; never upgrades or retires an owner.
        pub(crate) fn trace_entries(&self, stage: &str) {
            if !soft_entries_trace_enabled() {
                return;
            }
            let entries = self.entries.lock();
            let mut live = 0_usize;
            let mut dead = 0_usize;
            let mut in_flight = 0_usize;
            let mut live_pixmap_bytes = 0_usize;
            let mut dead_pixmap_bytes = 0_usize;
            let mut rows = Vec::with_capacity(entries.len());
            for (id, entry) in entries.iter() {
                match entry {
                    Entry::Recorded(texture) => {
                        let owners = texture.liveness.strong_count();
                        let bytes = texture
                            .scratch
                            .as_ref()
                            .map_or(0, |(pixmap, _)| pixmap.data().len());
                        if owners == 0 {
                            dead += 1;
                            dead_pixmap_bytes += bytes;
                        } else {
                            live += 1;
                            live_pixmap_bytes += bytes;
                        }
                        in_flight += usize::from(texture.scratch.is_none());
                        rows.push(format!("id={id:?} owners={owners} size={:?} scale={:?} epoch={} scratch={} pixmap_bytes={bytes}", texture.size, texture.scale_factor, texture.epoch, texture.scratch.is_some()));
                    }
                    Entry::Uncacheable { liveness } => rows.push(format!(
                        "id={id:?} uncacheable owners={}",
                        liveness.strong_count()
                    )),
                }
            }
            drop(entries);
            rows.sort_unstable();
            eprintln!(
                "soft-entries inventory store={:p} frame={} stage={stage} entries={} recorded_live={live} recorded_dead={dead} scratch_absent={in_flight} live_pixmap_bytes={live_pixmap_bytes} dead_pixmap_bytes={dead_pixmap_bytes}",
                std::ptr::from_ref(&self.entries),
                self.frame(),
                rows.len()
            );
            for row in rows {
                eprintln!("soft-entries entry stage={stage} {row}");
            }
        }

        /// The keys of the live derivatives. Test-only: how a test states
        /// which chains a store holds derivatives of.
        #[cfg(test)]
        pub(crate) fn derived_keys(&self) -> Vec<crate::effect::FrostKey> {
            self.derived
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .keys()
                .cloned()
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
#[cfg(feature = "tiny-skia")]
pub(crate) use cpu::pixmap_to_rgba;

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

    #[test]
    fn deferred_copies_retire_without_aging_owned_snapshots() {
        use crate::glass_graph::{Tile, soft::Picture};
        let store = store();
        let source = TextureCache::new();
        let before = Picture {
            region: Tile::new(0, 0, 2, 1),
            rgba: vec![17, 31, 43, 255, 101, 83, 67, 255],
        };
        assert!(store.store_glass_picture(&source, &before, 1.0));
        let held = store.freeze_texture(&source).unwrap();
        let orphan = store.freeze_texture(&source).unwrap();
        let orphan_id = orphan.id();
        let source_epoch = store.source(source.id()).unwrap().epoch;
        let held_epoch = store.source(held.id()).unwrap().epoch;
        let frame = store.frame();
        drop(orphan);
        assert!(store.holds(orphan_id));
        store.retire_frozen();
        assert!(!store.holds(orphan_id));
        assert_eq!(store.frame(), frame);
        assert_eq!(store.source(source.id()).unwrap().epoch, source_epoch);
        assert_eq!(store.source(held.id()).unwrap().epoch, held_epoch);
        assert_eq!(store.texture_bytes(held.id()).unwrap().1, before.rgba);
        let after = Picture {
            region: before.region,
            rgba: vec![0, 255, 0, 255, 0, 0, 255, 255],
        };
        assert!(store.store_glass_picture(&source, &after, 1.0));
        store.begin_frame();
        store.retire_frozen();
        assert_eq!(store.texture_bytes(source.id()).unwrap().1, after.rgba);
        assert_eq!(store.texture_bytes(held.id()).unwrap().1, before.rgba);
        let held_id = held.id();
        let frame = store.frame();
        drop(held);
        store.retire_frozen();
        assert!(!store.holds(held_id));
        assert_eq!(store.frame(), frame);
        assert!(store.holds(source.id()));
    }

    #[test]
    fn reader_provenance_is_direct_per_store_and_per_recorded_version() {
        let store = store();
        let other = self::store();
        let reader = TextureCache::new();
        let ancestor = TextureCache::new();
        assert_eq!(
            store.record(&ancestor, SIZE, 1.0, |r, viewport| {
                assert_eq!(
                    store.record(&reader, SIZE, 1.0, |r, viewport| {
                        store.mark_reader();
                        empty(r, viewport)
                    }),
                    Record::Fresh
                );
                // Compositing an existing direct reader consumes its pending
                // projection and must not mark the ordinary parent's output.
                store.note_composited(reader.id(), UNIT, Transformation::IDENTITY);
                empty(r, viewport)
            }),
            Record::Fresh
        );
        assert!(store.reader_derived(&reader));
        assert!(!store.reader_derived(&ancestor));
        assert_eq!(other.record(&reader, SIZE, 1.0, empty), Record::Fresh);
        assert!(!other.reader_derived(&reader));
        assert!(store.reader_derived(&reader));
        reader.invalidate();
        assert_eq!(store.record(&reader, SIZE, 1.0, empty), Record::Fresh);
        assert!(
            !store.reader_derived(&reader),
            "rerecord clears direct provenance"
        );
    }

    #[test]
    fn reader_native_owner_survives_mutation_and_retires_with_its_version() {
        let store = store();
        let reader = TextureCache::new();
        let paint = |colour, marked| {
            reader.invalidate();
            assert_eq!(
                store.record(&reader, SIZE, 1.0, |mut r, viewport| {
                    r.reset(Rectangle::with_size(viewport.logical_size()));
                    if marked {
                        store.mark_reader();
                    }
                    r.fill_quad(
                        iced_core::renderer::Quad {
                            bounds: Rectangle::with_size(viewport.logical_size()),
                            ..Default::default()
                        },
                        colour,
                    );
                    r
                }),
                Record::Fresh
            );
        };
        paint(iced_core::Color::from_rgb(1.0, 0.0, 0.0), true);
        let old = store.reader_sampling(&reader).unwrap();
        assert_eq!(Some(old.clone()), store.reader_sampling(&reader));
        let held = old.pixels.level0[0].id();
        let bytes = store.texture_bytes(held).unwrap().1;
        assert_eq!(bytes, [255, 0, 0, 255].repeat(16));
        paint(iced_core::Color::from_rgb(0.0, 0.0, 1.0), false);
        store.begin_frame();
        assert!(!store.reader_derived(&reader));
        assert_eq!(store.texture_bytes(held).unwrap().1, bytes);
        assert_eq!(
            store.texture_bytes(reader.id()).unwrap().1,
            [0, 0, 255, 255].repeat(16)
        );
        drop(old);
        store.begin_frame();
        assert!(
            !store.holds(held),
            "frozen source has no self-retaining cache handle"
        );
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
    fn every_valid_premultiplied_byte_reseeds_exactly() {
        for alpha in 0..=255_u8 {
            for channel in 0..=alpha {
                let straight = pixmap_to_rgba(&[channel, 0, 0, alpha]);
                // iced's raster loader swaps RGBA to BGRA, then calls this
                // exact tiny-skia premultiply operation.
                let loaded = tiny_skia::ColorU8::from_rgba(straight[2], 0, 0, alpha)
                    .premultiply()
                    .red();
                assert_eq!(loaded, channel, "alpha={alpha}, channel={channel}");
            }
        }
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

    fn frost_of(radius: f32) -> Frost {
        Frost {
            radius,
            corners: border::Radius::default(),
            filter: iced_animate::filter::FilterList::none(),
        }
    }

    /// The backdrop of `id` for a pane of glass at `glass` on a screen at
    /// scale 1, asked for the way the software renderer asks: through the
    /// inverse of the source's placement, over the whole pixels where the
    /// two overlap.
    fn frosted_at(
        store: &TinySkiaCacheStore,
        id: Id,
        frost: &Frost,
        glass: Rectangle,
    ) -> Option<image::Handle> {
        let derivative = store.frosted(id, frost, fits_cpu, |placement, _window| {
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
                to_device: crate::read::Map64::from_homography(placement),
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
        })?;
        match derivative {
            super::Derivative::Ready(handle) => Some(handle),
            super::Derivative::Oversized(_) => None,
        }
    }

    /// A source recorded and composited over `GLASS`, ready to be frosted.
    fn frosted_source(store: &TinySkiaCacheStore) -> TextureCache {
        let cache = TextureCache::new();
        assert_eq!(store.record(&cache, SIZE, 1.0, red), Record::Fresh);
        store.note_composited(cache.id(), GLASS, Transformation::IDENTITY);
        cache
    }

    /// D12 on the CPU: two textures compare equal exactly when every byte of
    /// their pixmaps, their sizes and scales agree; one translucent texel's
    /// alpha alone (a difference an opaque composite can hide) is a change.
    #[test]
    fn textures_compare_exactly() {
        let store = store();
        let quad = |colour: iced_core::Color, width: f32| {
            move |mut renderer: iced_tiny_skia::Renderer, viewport: &iced_graphics::Viewport| {
                let bounds = Rectangle::with_size(viewport.logical_size());
                renderer.reset(bounds);
                renderer.fill_quad(
                    iced_core::renderer::Quad {
                        bounds: Rectangle { width, ..bounds },
                        border: iced_core::Border::default(),
                        shadow: iced_core::Shadow::default(),
                        snap: false,
                    },
                    iced_core::Background::Color(colour),
                );
                renderer
            }
        };
        let half = iced_core::Color::from_rgba(1.0, 0.0, 0.0, 0.5);
        let less = iced_core::Color::from_rgba(1.0, 0.0, 0.0, 0.5 - 1.0 / 255.0);
        let (a, b, c, d) = (
            TextureCache::new(),
            TextureCache::new(),
            TextureCache::new(),
            TextureCache::new(),
        );
        let _ = store.record(&a, SIZE, 1.0, quad(half, 3.0));
        let _ = store.record(&b, SIZE, 1.0, quad(half, 3.0));
        let _ = store.record(&c, SIZE, 1.0, quad(less, 3.0));
        let _ = store.record(&d, SIZE, 2.0, quad(half, 3.0));
        assert!(!store.compare(&a, &b), "the same picture");
        assert!(store.compare(&a, &c), "one alpha step");
        assert!(store.compare(&a, &d), "another scale");
        assert!(store.compare(&a, &TextureCache::new()), "nothing recorded");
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
        let blur = frost_of(2.0);

        assert!(frosted_at(&store, cache.id(), &blur, GLASS).is_some());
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
            assert!(frosted_at(&store, cache.id(), &blur, glass).is_some());
        }
        assert_eq!(store.blur_count(), 1, "moving the glass is free");

        cache.invalidate();
        assert_eq!(store.record(&cache, SIZE, 1.0, red), Record::Fresh);
        assert!(frosted_at(&store, cache.id(), &blur, GLASS).is_some());
        assert_eq!(store.blur_count(), 2, "a new source epoch re-blurs once");
    }

    #[test]
    fn one_derivative_per_radius_not_per_pane_of_glass() {
        let store = store();
        let cache = frosted_source(&store);

        let _ = frosted_at(&store, cache.id(), &frost_of(2.0), GLASS);
        let _ = frosted_at(&store, cache.id(), &frost_of(2.0), GLASS);
        assert_eq!(store.derived_len(), 1, "same radius, one derivative");
        assert_eq!(store.blur_count(), 1);

        let _ = frosted_at(&store, cache.id(), &frost_of(4.0), GLASS);
        assert_eq!(store.derived_len(), 2, "a second radius, a second one");
        assert_eq!(store.blur_count(), 2);
    }

    #[test]
    fn derivatives_die_with_their_source() {
        let store = store();
        let cache = frosted_source(&store);
        let _ = frosted_at(&store, cache.id(), &frost_of(2.0), GLASS);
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
        let _ = frosted_at(&store, cache.id(), &frost_of(2.0), GLASS);

        for _ in 0..crate::effect::DERIVED_IDLE_FRAMES {
            store.begin_frame();
        }
        assert_eq!(store.derived_len(), 1, "still within its idle window");

        store.begin_frame();
        assert_eq!(store.derived_len(), 0);
    }

    #[test]
    fn glass_over_nothing_draws_nothing_and_creates_nothing() {
        let store = store();
        let blur = frost_of(2.0);

        // Never recorded.
        let missing = TextureCache::new();
        assert!(frosted_at(&store, missing.id(), &blur, GLASS).is_none());

        // Uncacheable.
        let oversized = TextureCache::new();
        let too_big = Size::new(CPU_MAX_DIMENSION + 1, 1);
        assert_eq!(
            store.record(&oversized, too_big, 1.0, empty),
            Record::Uncacheable
        );
        assert!(frosted_at(&store, oversized.id(), &blur, GLASS).is_none());

        // Recorded but never composited: it claims no place on screen.
        let unplaced = TextureCache::new();
        assert_eq!(store.record(&unplaced, SIZE, 1.0, red), Record::Fresh);
        assert!(frosted_at(&store, unplaced.id(), &blur, GLASS).is_none());

        // Composited, but the glass is somewhere else entirely.
        let elsewhere = frosted_source(&store);
        let away = Rectangle {
            x: 500.0,
            y: 500.0,
            ..GLASS
        };
        assert!(frosted_at(&store, elsewhere.id(), &blur, away).is_none());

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

        assert!(frosted_at(&store, cache.id(), &frost_of(6.0), GLASS).is_some());

        let keys = store.derived_keys();
        let id = store.entries.read_flattened(cache.id());
        let at = |scale| {
            crate::effect::FrostPlan::resolve(&frost_of(6.0), scale)
                .expect("a blur")
                .key(id)
        };
        assert_eq!(
            keys,
            vec![at(2.0)],
            "a radius of 6 logical pixels is filtered at the texture's scale of 2"
        );
        assert_ne!(at(2.0), at(1.0));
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

        let handle = frosted_at(&store, cache.id(), &frost_of(1.0), bounds).expect("overlaps");
        let image::Handle::Rgba { pixels, width, .. } = handle else {
            panic!("a resample is raw RGBA");
        };
        let alpha = |x: u32, y: u32| pixels[((y * width + x) * 4 + 3) as usize];
        // Turned clockwise, the red left half is now the top.
        assert_eq!(alpha(10, 3), 255, "the top is opaque");
        assert_eq!(alpha(10, 16), 0, "the bottom is clear");
    }
}
