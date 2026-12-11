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
//! it back; a nested record (a `Layer` inside a `Layer`) pops a second one,
//! so the pool holds one renderer per nesting depth and nothing per cache
//! except the texture itself.

use iced_animate::compositing::BlendMode;
use iced_animate::transform::{Homography, Transform};
use iced_core::{Rectangle, Size};

use crate::filter::FilterQuality;
use crate::renderer::Backend;
use crate::texture_cache::{TextureCache, TextureCacheId as Id};
use crate::warp::Warp;

mod entries;
#[cfg(feature = "tiny-skia")]
mod tiny_skia;
#[cfg(feature = "wgpu")]
mod transfer;
#[cfg(feature = "wgpu")]
mod wgpu;

#[cfg(feature = "tiny-skia")]
pub(crate) use self::tiny_skia::{TinySkiaCacheStore, pixmap_to_rgba};
#[cfg(feature = "wgpu")]
pub(crate) use self::wgpu::{GpuContext, WgpuCacheStore};
#[cfg(any(feature = "tiny-skia", test))]
pub(crate) use entries::CPU_MAX_DIMENSION;
#[cfg(feature = "tiny-skia")]
pub(crate) use entries::{CPU_MAX_BYTES, fits_cpu};
pub(crate) use entries::{
    GlassRead, PlacedTexture, next_epoch, normalize_opacity, placing, without_placing,
};
#[cfg(feature = "wgpu")]
pub(crate) use transfer::TransferPump;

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

/// Opaque retained input for the internal grouped-glass protocol.
/// [`TextureRenderer`] is sealed and implemented only by this crate's
/// renderers, which construct semantic inputs without exposing
/// graph/publication internals on the public API; direct protocol tests may
/// use [`Default`] for a root read.
#[derive(Debug, Clone)]
pub(crate) struct GroupedGlassInput {
    pub(crate) publication: crate::glass_graph::GlassPublication,
    pub(crate) picture_version: u64,
    pub(crate) backdrop: crate::glass_graph::GlassBackdrop,
    pub(crate) additional_backdrops: Vec<crate::glass_graph::GlassBackdrop>,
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
    /// Bounds of the disconnected output region this window belongs to.
    pub(crate) region_bounds: Rectangle,
    /// Disconnected output region index so separate regions keep independent
    /// sampling families and avoid empty-gap overdraw.
    pub(crate) region_index: usize,
}

/// One immutable part of a source-owned snapshot used by
/// [`FrostedSnapshotInput`]. `grid` is in the snapshot's canonical source
/// texel lattice, never the current reader target.
#[derive(Debug, Clone)]
pub(crate) struct FrostedSnapshotWindow {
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
#[derive(Debug, Clone)]
pub(crate) struct FrostedSnapshotInput {
    pub(crate) identity: Id,
    /// Stable public named-source identity; window cache IDs are immutable
    /// storage allocations and may be replaced between versions.
    pub(crate) source: Id,
    pub(crate) windows: Vec<FrostedSnapshotWindow>,
    pub(crate) pixels: std::sync::Arc<crate::snapshot::Pixels>,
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
        publication: crate::glass_graph::GlassPublication,
        picture_version: u64,
        backdrop: crate::glass_graph::GlassBackdrop,
    ) -> Self {
        Self {
            publication,
            picture_version,
            backdrop,
            additional_backdrops: Vec::new(),
            post_filter: None,
            reader_is_outer_content: true,
        }
    }

    pub(crate) fn with_post_filter(mut self, filter: GroupedGlassFilter) -> Self {
        self.post_filter = Some(filter);
        self
    }

    pub(crate) fn with_backdrops(
        mut self,
        backdrops: impl IntoIterator<Item = crate::glass_graph::GlassBackdrop>,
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
            crate::glass_graph::GlassPublication::default(),
            0,
            crate::glass_graph::GlassBackdrop::Root,
        )
    }
}

/// How a pane of frosted glass filters what it reads.
///
/// Grouped rather than passed as loose scalars because they answer one
/// question — *what filter* — while the rest of
/// [`draw_frosted`](TextureRenderer::draw_frosted)'s arguments answer
/// *where* and *how opaque*. Built with [`Frost::new`] and the builder
/// methods; the struct is `#[non_exhaustive]`, so a field added later is not a
/// breaking change.
///
/// The chain runs on the shared kernel of
/// [`iced_animate::filter`]: a true Gaussian (Filter Effects 1's
/// `feGaussianBlur`), reduced where it is wide within a measured bound,
/// shared by both backends.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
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
    pub corners: iced_animate::Corners,
    /// CSS filter functions run after the blur, in order, on what the pane
    /// reads (as `backdrop-filter` does): see
    /// [`FilterList`](iced_animate::filter::FilterList).
    pub filter: iced_animate::filter::FilterList,
}

impl Frost {
    /// A pane blurring with standard deviation `radius` (in logical pixels),
    /// square corners and no additional CSS filter functions.
    #[must_use]
    pub fn new(radius: f32) -> Self {
        Self {
            radius,
            corners: iced_animate::Corners::ZERO,
            filter: iced_animate::filter::FilterList::none(),
        }
    }

    /// Sets the pane's [`corners`](Self::corners).
    #[must_use]
    pub fn with_corners(mut self, corners: impl Into<iced_animate::Corners>) -> Self {
        self.corners = corners.into();
        self
    }

    /// Sets the CSS [`filter`](Self::filter) run after the blur.
    #[must_use]
    pub fn with_filter(mut self, filter: impl Into<iced_animate::filter::FilterList>) -> Self {
        self.filter = filter.into();
        self
    }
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
    /// CSS `mix-blend-mode` applied when compositing this texture over the
    /// destination (default [`BlendMode::Normal`]).
    ///
    /// Non-normal modes blend in gamma-encoded sRGB per CSS Compositing and
    /// Blending Level 1 (§9–11) on both backends.
    pub blend: BlendMode,
    /// The reconstruction kernel for a sub-pixel composite. It only affects
    /// the composite, never the recorded texture, so switching it does not
    /// invalidate a cache. [`FilterQuality::Snap`] expects the transform to
    /// have been snapped by the caller where it can be (`Cached` and `Pager`
    /// do); the backends do not re-snap it, and read the one texel each
    /// device pixel's centre falls in, under any map.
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
    /// backend's affine stand-in scales the corners with it). Each corner
    /// may be elliptical.
    pub corners: iced_animate::Corners,
    /// The non-affine warp applied to the texture; [`Warp::None`] draws it
    /// as recorded. See [`Layer::genie`](crate::Layer::genie).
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
    /// whose texture covers the pane's box in whole texels.
    pub(crate) to_content: bool,
    /// `draw_cached`'s clip is the renderer-owned viewport/allocation
    /// boundary, not an authored painted edge. Crate-internal provenance:
    /// it survives capture/replay with the composite.
    pub(crate) viewport_clip: bool,
    /// Nonzero only for pieces of the same semantic draw. Preserved by capture.
    pub(crate) sample_family: u64,
    pub(crate) sample_grid: Option<crate::sampling::SourceGrid>,
    /// The immutable content-version owner. All storage windows of
    /// one logical snapshot draw carry the same owner.
    pub(crate) snapshot: Option<crate::snapshot::Sampling>,
}

impl Composite {
    /// Opaque, square, unwarped and untransformed: the texture painted
    /// exactly as it was recorded, through `quality`.
    #[must_use]
    pub const fn new(quality: FilterQuality) -> Self {
        Self {
            transform: Transform::IDENTITY,
            opacity: 1.0,
            blend: BlendMode::Normal,
            quality,
            corners: iced_animate::Corners::ZERO,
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

    /// Tags `draw_cached`'s clip as the renderer-owned viewport rather than
    /// an authored painted edge. Only the retained-scene traversal, which
    /// carries those inputs separately, may set this.
    #[must_use]
    pub(crate) fn in_viewport(mut self) -> Self {
        self.viewport_clip = true;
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

    /// Sets the [`blend`](Self::blend) mode.
    #[must_use]
    pub fn blend(mut self, mode: BlendMode) -> Self {
        self.blend = mode;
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
    pub fn corners(mut self, corners: impl Into<iced_animate::Corners>) -> Self {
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
/// Implemented by this crate's renderers: [`Renderer`](crate::Renderer)
/// and its two halves. The trait is public so widget code can be generic
/// over it (`R: TextureRenderer`), and it is **sealed**: it cannot be
/// implemented outside this crate. Its operations share private store
/// state (recording, comparison, publication), so a new render-to-texture
/// operation (a box shadow, a blend, a mask) is added here without
/// breaking anyone.
///
/// Widgets that compose retained layers or sample immutable sources
/// additionally require [`SnapshotRenderer`].
///
/// ```compile_fail
/// struct Mine;
/// impl iced_texture_cache::TextureRenderer for Mine {}
/// ```
pub trait TextureRenderer: iced_core::Renderer + sealed::Sealed {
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
    /// tiles), whatever the scale.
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
    /// written by somebody else's [`Layer`](crate::Layer), and this only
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

    /// Draws `planes` as a 3D context in the current space, clipped to
    /// `clip`. Projected footprints include rounded corners and the near
    /// cut. Hidden back faces and planes without a recorded texture contribute
    /// nothing. Within the context, planes are ordered and blended back to
    /// front by depth — splitting intersecting planes along their line of
    /// intersection — with painting order breaking coplanar ties.
    ///
    /// Each fragment is sampled through its plane's inverse map with
    /// anti-aliased coverage along outer, near-clipped, rounded, and clip
    /// edges, and seamless complementary binary ownership along internal
    /// split and tile edges so adjacent pieces neither leave seams nor
    /// double-blend. Both built-in backends evaluate analytic 1-device-pixel
    /// edge ramps and canonical top-left split ownership; custom renderer
    /// backends may use any equivalent coverage technique (such as analytic
    /// coverage or MSAA) that preserves this observable contract.
    ///
    /// When every plane carries a piece (crate-internal: pieces cut by an
    /// outer ordering),
    /// the planes are pieces already ordered: each is drawn cut to its
    /// piece (and its clip), in the order given, not ordered again. A
    /// context with a backdrop filter on a plane is drawn so, each piece of
    /// that plane with its own backdrop.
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
    /// say how it filters ([`Plan::run`](crate::effect::Plan::run) on the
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
    /// hash — and says whether anything differs. `Some` when it is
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
    /// window's frame boundary may publish (a feedback read's picture)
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
    fn capture(&mut self, f: impl FnOnce(&mut Self)) -> crate::DisplayList;

    /// Draws `list` again, as captured, in the current space. Returns
    /// whether it could: `false` for a list another backend captured, or
    /// one holding a call that could not be kept (a text editor's buffer, a
    /// canvas's geometry), which then draws nothing.
    fn replay(&mut self, list: &crate::DisplayList) -> bool;
}

/// Crate-internal composition, glass-graph, and immutable-snapshot hooks
/// implemented by this crate's concrete renderers. Keeping these on a
/// `pub(crate)` supertrait ensures [`TextureRenderer`] and [`SnapshotRenderer`]
/// expose zero private types or `#[allow(private_interfaces)]` leaks.
pub(crate) trait InternalRenderer: TextureRenderer {
    /// Whether this exact store version contains a directly recorded reader
    /// awaiting its external projection. Ordinary ancestors are not marked.
    fn reader_derived(&self, _cache: &TextureCache) -> bool {
        false
    }

    /// An immutable native lattice for that reader's first external read.
    fn reader_sampling(&self, _cache: &TextureCache) -> Option<crate::ReaderSampling> {
        None
    }

    /// Carries the direct reader provenance through its intentional C store.
    /// This is called by the reader's producer, never by an ordinary ancestor.
    fn mark_reader_recording(&self) {}

    /// Preserve a direct reader's lineage through an intentional exact
    /// store, such as a streamed CSS filter's output import.
    fn inherit_reader_provenance(&self, _source: &TextureCache, _target: &TextureCache) {}

    /// Draws a cached texture cut only by the renderer-owned viewport.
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

    /// [`TextureRenderer::draw_frosted`] where `clip` is the widget traversal's
    /// generated `bounds ∩ viewport` allocation/culling rectangle.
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

    /// A fresh painting-order block of the composition run being assembled.
    #[allow(dead_code)]
    fn next_block(&mut self) -> u32 {
        0
    }

    /// Appends `element` to the composition run being assembled.
    fn push_run_element(&mut self, element: crate::glass_graph::RunElement, clip: Rectangle) {
        self.draw_context(&[element.plane], clip);
    }

    /// Ends the composition run being assembled, storing it now.
    #[cfg_attr(not(any(test, feature = "internal-testing")), allow(dead_code))]
    fn end_run(&mut self) {}

    /// Opens an in-run CSS `isolation: isolate` scope so descendant blended
    /// layers isolate against a transparent scratch buffer while allowing
    /// `Backdrop::root()` descendants to read through to the outer backdrop.
    fn begin_isolation(&mut self) {}

    /// Closes the innermost open in-run CSS `isolation: isolate` scope.
    fn end_isolation(&mut self) {}

    /// Whether an in-run CSS `isolation: isolate` scope is currently open.
    fn in_isolation(&self) -> bool {
        false
    }

    /// Whether this store still contains only records older than `epoch`.
    fn records_precede(&self, _epoch: u64) -> bool {
        false
    }

    /// Enqueues a source-owned immutable snapshot as one logical pane of
    /// glass, including every window of a multipart snapshot.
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
    /// target without copying it into a synthetic whole texture.
    fn resolve_frosted_snapshot_sources(
        &self,
        input: &FrostedSnapshotInput,
        pane: Rectangle,
        transform: Transform,
    ) -> Option<Vec<crate::node::NamedGlassSource>>;

    /// Enqueues one grouped layer whose backdrop is glass without first
    /// baking that backdrop into the group's cached picture.
    #[allow(clippy::too_many_arguments)]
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

    /// Like [`reduce`](TextureRenderer::reduce), but averages the
    /// backend's native encoded storage bytes.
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

    /// Like [`snapshot_reduce`](Self::snapshot_reduce), with an optional
    /// destination clip rectangle (`[x, y, width, height]`) in `target`
    /// texels so level-zero tile stitching never writes gutter texels past a
    /// part's owned bounds.
    #[allow(clippy::too_many_arguments)]
    fn snapshot_reduce_clipped(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
        clip: Option<[u32; 4]>,
    ) -> bool;

    /// The source snapshots this renderer's frame boundaries take and
    /// its snapshot reads sample, kept with its texture store.
    fn snapshots(&self) -> &crate::SnapshotStore;

    /// Refreshes one reader tree's exact publication interest.
    fn refresh_source_publication_interest(
        &self,
        source: &TextureCache,
        publisher: Option<crate::effect::Publisher>,
        uses_placement: bool,
        demand: crate::node::DemandRegion,
        interest: &mut Option<crate::PublicationInterest>,
    );

    /// Sources this renderer must capture for foreign readers.
    fn demanded_source_publications(&self) -> Vec<crate::PublicationDemand>;

    /// Process-unique monotonic GPU device identifier, or `None` on software
    /// backends.
    #[cfg(feature = "wgpu")]
    fn gpu_device_id(&self) -> Option<crate::publication::GpuDeviceId> {
        None
    }

    /// Publishes one complete immutable payload after every image and its
    /// coherent content/placement metadata are available.
    fn publish_source_transfer(&self, transfer: crate::TransferSnapshot) -> bool;

    /// What foreign transport work this version still needs (same-device GPU
    /// share and/or host RGBA readback).
    fn source_transfer_needed(
        &self,
        source: Id,
        version: crate::node::SnapshotVersion,
    ) -> crate::TransferNeed;

    /// The complete payload selected at this renderer's frozen frame boundary.
    fn source_transfer_at_boundary(
        &self,
        source: Id,
        publisher: Option<crate::effect::Publisher>,
    ) -> Result<Option<crate::ResolvedTransfer>, usize>;

    /// Whether a new local read can be admitted at the pre-draw reset.
    fn late_local_source_version(&self, source: Id) -> Option<crate::node::SnapshotVersion>;

    /// Adds one previously unavailable local source to this reader boundary.
    fn publish_late_local_source(&self, transfer: crate::TransferSnapshot) -> bool;

    /// Freezes every complete publication and claim generation for the reader frame.
    fn freeze_source_publication_boundary(&self);

    /// Exports one immutable cache texture into the transport representation.
    fn export_transfer_image(&self, texture: &TextureCache) -> Option<crate::TransferImage>;

    /// Imports a canonical transport image into this renderer's private cache namespace.
    fn import_transfer_image(&self, image: &crate::TransferImage) -> Option<TextureCache>;

    /// Publishes immutable GPU texture views synchronously for sibling windows
    /// on the same `GpuDeviceId`, with zero CPU readback.
    fn complete_gpu_source_transfer(
        &self,
        _transfer: crate::TransferSnapshot,
        _textures: &[TextureCache],
    ) -> bool {
        false
    }

    /// Adopts one immutable same-device GPU texture part into this renderer's
    /// private cache namespace without CPU readback or upload.
    #[cfg(feature = "wgpu")]
    fn adopt_gpu_transfer_part(
        &self,
        _part: &crate::publication::GpuTransferPart,
    ) -> Option<TextureCache> {
        None
    }

    /// Copies a sub-rectangle `(x0, y0, x1, y1)` of a same-device GPU texture
    /// part into a fresh texture in this renderer strictly on the GPU.
    #[cfg(feature = "wgpu")]
    fn adopt_gpu_transfer_subrect(
        &self,
        _part: &crate::publication::GpuTransferPart,
        _crop: (u32, u32, u32, u32),
    ) -> Option<TextureCache> {
        None
    }

    /// Draws analytic CSS box shadows ([`ShadowPaint`](crate::shadow_paint::ShadowPaint))
    /// under the renderer's current clip and transformation.
    fn draw_box_shadow(
        &mut self,
        paint: &crate::shadow_paint::ShadowPaint,
        cache: &crate::shadow_paint::ShadowCache,
    );

    /// Uploads a single-channel `u8` alpha mask (`size.width × size.height`)
    /// into the backend store under `handle`. Returns `false` if the size is
    /// invalid, exceeds backend limits, or `bytes.len()` does not match.
    fn upload_alpha_mask(
        &self,
        handle: &crate::mask::MaskHandle,
        size: Size<u32>,
        bytes: Vec<u8>,
    ) -> bool;

    /// Prepares (renders directly on the GPU on `wgpu`, or rasterises and
    /// uploads on software backends) a combined CSS `clip-path` and `mask`
    /// single-channel alpha mask into the backend store under `handle`.
    fn prepare_alpha_mask(
        &self,
        handle: &crate::mask::MaskHandle,
        spec: &crate::mask::AlphaMaskSpec<'_>,
    ) -> bool {
        let bytes = crate::mask::rasterise_combined_mask(
            spec.clip_path,
            spec.mask_list,
            spec.content_bounds,
            spec.grid_origin,
            spec.target_rect,
            spec.scale,
            &|img| self.resolve_mask_image(img),
        );
        self.upload_alpha_mask(handle, spec.size, bytes)
    }

    /// Whether the backend store currently holds an uploaded alpha mask for
    /// `handle`.
    fn holds_alpha_mask(&self, handle: &crate::mask::MaskHandle) -> bool;

    /// Notes that `cache`'s texture is actively retained in the current frame
    /// so idle and LRU eviction keep it warm while its layer remains part of
    /// the rendered scene.
    fn touch_texture(&self, _cache: &TextureCache) {}

    /// Notes that `handle`'s uploaded alpha mask is actively retained in the
    /// current frame so idle eviction keeps it warm while its layer remains
    /// part of the rendered scene.
    fn touch_alpha_mask(&self, _handle: &crate::mask::MaskHandle) {}

    /// Resolves and caches a CSS `mask-image` source into premultiplied
    /// encoded-sRGB RGBA8 texels, returning `None` if decoding fails or the
    /// `image` feature is disabled for encoded handles.
    fn resolve_mask_image(
        &self,
        handle: &iced_core::image::Handle,
    ) -> Option<std::sync::Arc<crate::mask::DecodedMaskImage>>;

    /// Filters an oversized logical source into `target` strictly on the GPU
    /// by invoking `record_tile` for each bounded lattice tile needed by the
    /// filter, with zero CPU readbacks.
    ///
    /// `source_bounds` is in `job`'s global lattice (`job.in_lattice(...)`).
    /// Each `tile` passed to `record_tile` is a bounded lattice rectangle
    /// inside `source_bounds`; `record_tile` records that tile into `scratch`
    /// and returns `true` on success.
    ///
    /// Returns `Some(true)` when executed on the GPU, `Some(false)` if GPU
    /// execution or tile recording failed, or `None` on backends without
    /// GPU-tiled filtering (software `TinySkia`).
    fn filter_tiled_source(
        &mut self,
        scratch: &TextureCache,
        target: &TextureCache,
        source_bounds: crate::effect::TexelRect,
        job: &crate::effect::FilterJob,
        record_tile: impl FnMut(&mut Self, crate::effect::TexelRect) -> bool,
    ) -> Option<bool> {
        let _ = (scratch, target, source_bounds, job, record_tile);
        None
    }

    /// Completes and publishes one coherent source snapshot.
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

/// Texture renderer with immutable source publication and sampling.
///
/// Use this bound for generic widgets that draw a [`Layer`](crate::Layer)
/// or [`Frosted`](crate::Frosted). The crate's wgpu and tiny-skia renderers
/// and their fallback implement it; like [`TextureRenderer`], it is sealed:
/// capture, frame-boundary publication, transfer, and replay share private
/// store state.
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
#[allow(private_bounds)]
pub trait SnapshotRenderer: TextureRenderer + InternalRenderer {}

#[allow(private_bounds)]
impl<T: TextureRenderer + InternalRenderer> SnapshotRenderer for T {}

/// The seal of [`TextureRenderer`]: only this crate's renderers implement
/// it.
mod sealed {
    /// Public in a private module: nameable in the bound, not outside.
    #[allow(unreachable_pub)]
    pub trait Sealed {}

    #[cfg(feature = "wgpu")]
    impl Sealed for crate::renderer::WgpuRenderer {}
    #[cfg(feature = "tiny-skia")]
    impl Sealed for crate::renderer::TinySkiaRenderer {}
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    impl Sealed for crate::Renderer {}
}
