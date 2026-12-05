//! The renderer type apps use in place of `iced::Renderer`.
//!
//! [`Renderer`] is a thin newtype over `iced_wgpu::Renderer` and/or
//! `iced_tiny_skia::Renderer` that adds cache storage and a per-renderer
//! scale factor; with both backends enabled it is iced's own fallback
//! renderer over the two. Every renderer trait is delegated; the
//! render-to-texture operations are [`TextureRenderer`].

use std::fmt;
use std::sync::Arc;

use iced_core::Renderer as _;
use iced_core::renderer::{self, Headless};
use iced_core::{
    Background, Color, Font, Pixels, Point, Rectangle, Size, Transformation, Vector, image, text,
};
use iced_graphics::{compositor, mesh};

use iced_animate::transform::{Affine, Homography, Transform};

use crate::filter::FilterQuality;
use crate::record::{
    Composite, Frost, Record, SnapshotRenderer, TextureRenderer, normalize_opacity,
};
use crate::texture_cache::TextureCache;

/// The independent Reader and P roles of one grouped backdrop operation.
/// Every returned element shares one block and stable identity; the empty
/// readers on P pieces prevent a split painted shape from duplicating the
/// logical pane reader.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one placement defines the ordered Reader, Picture and filtered output roles"
)]
fn grouped_glass_elements(
    identity: crate::TextureCacheId,
    publication: &crate::runs::GlassPublication,
    picture_version: u64,
    post_filter: Option<crate::record::GroupedGlassFilter>,
    root: crate::TextureCacheId,
    authored_scope: Option<crate::TextureCacheId>,
    backdrop: &crate::runs::GlassBackdrop,
    source: &TextureCache,
    picture: &TextureCache,
    picture_bounds: Rectangle,
    picture_content: Rectangle,
    pane_bounds: Rectangle,
    mut composite: Composite,
    frost: &Frost,
    mirror: bool,
    opacity: f32,
    block: u32,
    reader_is_outer_content: bool,
    software_final_transform: Option<iced_animate::transform::Matrix3d>,
) -> Vec<crate::runs::RunElement> {
    let transform = composite.transform.to_matrix();
    composite.warp_frame = Some(pane_bounds);
    composite.opacity = 1.0;
    // A shader backend retains the canonical live warp on the final role
    // planes. TinySkia instead supplies the approved affine stand-in here:
    // the local C/filter lattice remains unchanged, while the backdrop
    // Reader and final Reader/P/G roles share the stand-in in device space.
    let final_transform = software_final_transform.unwrap_or(transform);
    let mut final_composite = composite.clone();
    if software_final_transform.is_some() {
        final_composite.warp = crate::warp::Warp::None;
    }

    let post_filter = post_filter.map(|filter| {
        // C is stored in the layer's own pre-composite lattice. Corners are
        // the filter job's input mask; the current target clip remains a
        // destination clip on G, after the authored filter.
        let mut local = composite.clone();
        local.transform = Transform::IDENTITY;
        local.opacity = 1.0;
        local.corners = iced_core::border::Radius::default();
        local.warp = crate::warp::Warp::None;
        local.clip = None;
        local.viewport_clip = false;
        let mut local_reader = crate::ContextPlane::new(
            picture.clone(),
            pane_bounds,
            pane_bounds,
            iced_animate::transform::Matrix3d::IDENTITY,
        );
        local_reader.opacity = 1.0;
        local_reader.filter = composite.quality;
        local_reader.shape = Some(pane_bounds);
        local_reader.support = Some(crate::runs::FLAT_SUPPORT);
        let local_pictures = crate::runs::planes_of(
            picture,
            picture_bounds,
            picture_content,
            &local,
            iced_animate::transform::Matrix3d::IDENTITY,
            1.0,
        );

        let mut output = final_composite.clone();
        output.opacity = 1.0;
        output.corners = iced_core::border::Radius::default();
        let multipart = filter.parts.len() > 1;
        let output_bounds = filter
            .parts
            .iter()
            .map(|part| part.output_bounds)
            .reduce(|whole, part| whole.union(&part))
            .unwrap_or(filter.output_bounds);
        let output_family = crate::sampling::fresh_family();
        let mut output_planes = Vec::with_capacity(filter.parts.len());
        let mut parts = Vec::with_capacity(filter.parts.len());
        for part in &filter.parts {
            let mut planes = crate::runs::planes_of(
                picture,
                part.output_bounds,
                filter.output_content,
                &output,
                final_transform,
                1.0,
            );
            debug_assert_eq!(
                planes.len(),
                1,
                "one bounded post-C window has one output plane"
            );
            let Some(mut plane) = planes.pop() else {
                continue;
            };
            // G's semantic coverage is the complete filter output support,
            // not the original C/P content box. Restricting it to C makes a
            // valid spill sample transparent even though the retained G
            // bytes and allocation are correct.
            plane.content = output_bounds;
            plane.shape = Some(output_bounds);
            plane.window = multipart.then_some((output_bounds, part.job.scale()));
            plane.sample_grid = None;
            plane.sample_owned = multipart.then_some([
                part.owned.x,
                part.owned.y,
                part.owned.x + part.owned.width,
                part.owned.y + part.owned.height,
            ]);
            plane.sample_only = false;
            plane.sample_family = output_family;
            parts.push(crate::runs::GroupFilterPart {
                job: part.job.clone(),
                source_bounds: part.source_bounds,
                streamed: part.streamed,
                output: plane.clone(),
            });
            output_planes.push(plane);
        }
        // A group's live warp is authored on its border-box frame, not on
        // the allocation holding P/G (which may include reconstruction
        // gutters or member spill). Keep the output storage geometry while
        // retaining that independent semantic warp frame.
        for plane in &mut output_planes {
            if let Some(warp) = plane.warp.as_mut() {
                warp.content = pane_bounds;
            }
        }
        std::sync::Arc::new(crate::runs::GroupFilter {
            filter: filter.filter,
            source_bounds: filter.source_bounds,
            output_bounds,
            output_content: filter.output_content,
            // G is placed with the same final role transform as its Reader
            // and P. On TinySkia that is the approved affine stand-in for a
            // live warp; retaining the pre-warp map here would move only the
            // post-C output while the unfiltered group already matched its
            // explicit affine counterpart.
            local_to_run: software_final_transform.unwrap_or(transform),
            local_reader,
            local_pictures,
            output_planes,
            parts,
        })
    });

    let mut reader = crate::ContextPlane::new(
        picture.clone(),
        pane_bounds,
        pane_bounds,
        software_final_transform.unwrap_or(transform),
    );
    reader.opacity = 1.0;
    reader.corners = composite.corners;
    reader.filter = composite.quality;
    reader.clip.clone_from(&composite.clip);
    reader.shape = Some(pane_bounds);
    reader.support = Some(crate::runs::FLAT_SUPPORT);
    reader.op = crate::runs::RunOp::Replace { opacity };
    reader.block = block;

    let payload =
        |reader: crate::ContextPlane, picture: Option<TextureCache>| crate::runs::GlassPlane {
            identity,
            root,
            authored_scope,
            backdrop: backdrop.clone(),
            reader: Box::new(reader),
            source: source.clone(),
            picture,
            post_filter: post_filter.clone(),
            picture_version,
            publication: Some(publication.clone()),
            frost: frost.clone(),
            mirror,
            filtered: None,
        };

    // On a shader backend `glass.reader` is the canonical pre-warp graph
    // reader and the enclosing outer plane carries the live inverse warp.
    // TinySkia has no live inverse warp, so both Reader and outer geometry
    // use its one approved affine stand-in.
    let mut final_reader = reader.clone();
    final_reader.transform = final_transform;
    final_reader.warp = None;
    let mut outer_planes = if software_final_transform.is_some() {
        vec![final_reader]
    } else if composite.warp.is_live() {
        post_filter
            .as_ref()
            .filter(|filter| !filter.output_planes.is_empty())
            .map_or_else(
                || {
                    let mut outer = final_composite.clone();
                    outer.opacity = 1.0;
                    if post_filter.is_some() {
                        // C already contains the authored corners; G spill
                        // is not cut to them again at the final store.
                        outer.corners = iced_core::border::Radius::default();
                    }
                    crate::runs::planes_of(
                        picture,
                        picture_bounds,
                        picture_content,
                        &outer,
                        final_transform,
                        1.0,
                    )
                },
                |filter| filter.output_planes.clone(),
            )
    } else {
        vec![reader.clone()]
    };
    for outer in &mut outer_planes {
        outer.block = block;
        outer.op = crate::runs::RunOp::Replace { opacity };
        outer.opacity = 1.0;
        if let Some(warp) = outer.warp.as_mut() {
            warp.content = pane_bounds;
            warp.reader = Some(crate::warp::SampleReader {
                bounds: if reader_is_outer_content {
                    warp.content
                } else {
                    pane_bounds
                },
                corners: composite.corners,
            });
        }
        outer.glass = Some(payload(reader.clone(), None));
    }
    let mut elements: Vec<_> = outer_planes
        .into_iter()
        .map(|plane| crate::runs::RunElement { plane, block })
        .collect();

    let empty = Rectangle::new(Point::ORIGIN, Size::ZERO);
    for mut plane in crate::runs::planes_of(
        picture,
        picture_bounds,
        picture_content,
        &final_composite,
        final_transform,
        1.0,
    ) {
        if let Some(warp) = plane.warp.as_mut() {
            warp.content = pane_bounds;
        }
        plane.opacity = 1.0;
        if plane.sample_only {
            elements.push(crate::runs::RunElement { plane, block });
            continue;
        }
        plane.op = crate::runs::RunOp::Replace { opacity };
        plane.block = block;
        let mut empty_reader = crate::ContextPlane::new(picture.clone(), empty, empty, transform);
        empty_reader.shape = Some(empty);
        empty_reader.support = plane.support;
        empty_reader.nested_order.clone_from(&plane.nested_order);
        empty_reader.block = block;
        plane.glass = Some(payload(empty_reader, Some(picture.clone())));
        elements.push(crate::runs::RunElement { plane, block });
    }
    elements
}

/// Adds storage windows of the same immutable named Reader without
/// duplicating P or its post-filter. Each clone retains the exact Reader
/// geometry/group identity; only the selected source window differs.
fn append_grouped_reader_backdrops(
    elements: &mut Vec<crate::runs::RunElement>,
    backdrops: impl IntoIterator<Item = crate::runs::GlassBackdrop>,
) {
    let readers: Vec<_> = elements
        .iter()
        .filter(|element| {
            element
                .plane
                .glass
                .as_ref()
                .is_some_and(|glass| glass.picture.is_none())
        })
        .cloned()
        .collect();
    for backdrop in backdrops {
        let source = match &backdrop {
            crate::runs::GlassBackdrop::Named(named) => Some(named.cache.clone()),
            crate::runs::GlassBackdrop::Prepared(_)
            | crate::runs::GlassBackdrop::NamedPrepared(_) => None,
            crate::runs::GlassBackdrop::NamedTransparent | crate::runs::GlassBackdrop::Root => {
                continue;
            }
        };
        for mut element in readers.iter().cloned() {
            // This is another immutable storage window of the same Reader,
            // not another pane. It remains a graph piece so named-backdrop
            // sampling can select its half-open owned domain, but final
            // group geometry is emitted only by the original Reader.
            element.plane.sample_only = true;
            let glass = element
                .plane
                .glass
                .as_mut()
                .expect("a grouped Reader clone retains its payload");
            glass.backdrop = backdrop.clone();
            if let Some(source) = &source {
                glass.source = source.clone();
            }
            elements.push(element);
        }
    }
}

// A standalone blur of a window-anchored snapshot can keep F over the
// source and its spill. The final Reader still carries the pane's exact
// transform, bounds, corners, clip and opacity. Keep the pane-sized demand
// when the source derivative would require partitioning.
fn snapshot_blur_support(
    renderer: &impl TextureRenderer,
    sources: &[crate::node::NamedGlassSource],
    pane: Rectangle,
    transform: Transform,
    frost: &Frost,
) -> Option<Rectangle> {
    let [source] = sources else { return None };
    if renderer.recording().is_some()
        || Affine::from(renderer.transformation()) != Affine::IDENTITY
        || source.space != crate::node::NamedSourceSpace::Target
        || !frost.filter.filters().is_empty()
        || source.destination_clip.is_some()
    {
        return None;
    }
    let scale = source.filter_scale;
    let reach = crate::effect::FrostPlan::resolve(frost, scale)?.reach() as f32 / scale;
    let unit = Rectangle::with_size(Size::new(1.0, 1.0));
    let support = source.to_target.to_affine()?.bounds_of(unit).expand(reach);
    let input = support.expand(reach);
    let size = Size::new(
        (input.width * scale).ceil() as u32,
        (input.height * scale).ceil() as u32,
    );
    let texels = u64::from(size.width) * u64::from(size.height);
    (texels <= crate::glass_graph::NAMED_F_BYTE_LIMIT / 4
        && transform.to_affine()?.bounds_of(pane).is_within(&support)
        && renderer.fits(size))
    .then_some(support)
}

/// Every immutable snapshot window as one logical standalone Reader group.
/// Overlapping gutters are replacement samples of the same canonical source
/// lattice; the group identity ensures the pane is filtered and folded once.
#[allow(clippy::too_many_arguments)]
fn frosted_snapshot_elements(
    input: &crate::record::FrostedSnapshotInput,
    sources: Vec<crate::node::NamedGlassSource>,
    filter_support: Option<Rectangle>,
    root: crate::TextureCacheId,
    bounds: Rectangle,
    transform: Transform,
    opacity: f32,
    frost: &Frost,
    block: u32,
) -> Vec<crate::runs::RunElement> {
    sources
        .into_iter()
        .enumerate()
        .map(|(index, source)| {
            let cache = source.cache.clone();
            let destination_clip = source.destination_clip.clone();
            let mut plane =
                crate::ContextPlane::new(cache.clone(), bounds, bounds, transform.to_matrix());
            plane.opacity = 1.0;
            plane.corners = frost.corners;
            plane.filter = input.quality;
            plane.support = Some(crate::runs::FLAT_SUPPORT);
            plane.op = crate::runs::RunOp::Replace { opacity };
            plane.block = block;
            plane.clip = destination_clip;
            let reader = if let Some(support) = filter_support {
                let mut reader = crate::ContextPlane::new(
                    cache.clone(),
                    support,
                    support,
                    iced_animate::transform::Matrix3d::IDENTITY,
                );
                reader.support = plane.support;
                Box::new(reader)
            } else {
                Box::new(plane.clone())
            };
            // Every source window is retained for one logical backdrop
            // sample. Only the first carries the pane's final Reader role;
            // the rest are data witnesses, never duplicate full-pane draws.
            plane.sample_only = index != 0;
            plane.glass = Some(crate::runs::GlassPlane {
                identity: input.identity,
                root,
                authored_scope: None,
                backdrop: crate::runs::GlassBackdrop::Named(source),
                reader,
                source: cache,
                picture: None,
                post_filter: None,
                picture_version: 0,
                publication: None,
                frost: frost.clone(),
                mirror: false,
                filtered: None,
            });
            crate::runs::RunElement { plane, block }
        })
        .collect()
}

#[cfg(feature = "wgpu")]
mod gpu_glass;
#[cfg(feature = "wgpu")]
mod gpu_segments;

#[cfg(feature = "tiny-skia")]
use crate::record::TinySkiaCacheStore;
#[cfg(feature = "tiny-skia")]
use crate::tape::TapeRenderer;

/// What a half's backend renderer does when a frame (or a recording) ends,
/// before it is presented, captured or drawn into a texture: the software
/// half hands the frame it held to `iced_tiny_skia` (`tape`); the wgpu half
/// holds nothing.
#[cfg(feature = "tiny-skia")]
pub(crate) trait FrameEnd {
    /// The backend's own renderer.
    type Ended;

    /// Ends the frame drawn since the last reset, for `scale_factor`.
    fn end_frame(&mut self, scale_factor: f32);

    /// Ends the frame and gives the backend's own renderer, holding it: a
    /// recording's, for the store to draw into its texture.
    fn into_ended(self, scale_factor: f32) -> Self::Ended;
}

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
impl FrameEnd for iced_wgpu::Renderer {
    type Ended = Self;

    fn end_frame(&mut self, _scale_factor: f32) {}

    fn into_ended(self, _scale_factor: f32) -> Self {
        self
    }
}
#[cfg(feature = "wgpu")]
use crate::record::WgpuCacheStore;

/// A raw iced recording or one containing semantic luminate run segments.
#[cfg(feature = "wgpu")]
pub(crate) trait GpuRecording {
    fn gradient_recording(&self) -> Option<Arc<crate::gradient::gpu::RecordingOwner>> {
        None
    }

    fn finish_record(
        self,
        view: &wgpu::TextureView,
        viewport: &iced_graphics::Viewport,
    ) -> iced_wgpu::Renderer;
}

#[cfg(feature = "wgpu")]
impl GpuRecording for iced_wgpu::Renderer {
    fn finish_record(
        mut self,
        view: &wgpu::TextureView,
        viewport: &iced_graphics::Viewport,
    ) -> Self {
        self.present(
            Some(Color::TRANSPARENT),
            view.texture().format(),
            view,
            viewport,
        );
        self
    }
}

#[cfg(feature = "wgpu")]
impl GpuRecording for WgpuRenderer {
    fn gradient_recording(&self) -> Option<Arc<crate::gradient::gpu::RecordingOwner>> {
        self.target
            .as_ref()
            .and_then(|target| target.gradient.clone())
    }

    fn finish_record(
        mut self,
        view: &wgpu::TextureView,
        viewport: &iced_graphics::Viewport,
    ) -> iced_wgpu::Renderer {
        self.present_segments(view, viewport, Color::TRANSPARENT);
        self.inner
    }
}

thread_local! {
    /// Quads drawn or kept with `snap` off while iced's `crisp` feature
    /// snaps quads (D30): a widget drawing as moving, or by what it drew
    /// before (`iced_animate`'s `Shape` on its first draw). A layer counts
    /// them across a pass over its content (`Layer::settle`).
    pub(crate) static UNSNAPPED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Quads drawn or kept, snapped or not: whether a pass drew any at all
    /// (`Layer::settle`, D32), as one with its primitives dropped does not.
    pub(crate) static QUADS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Which backend a [`Renderer`] runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    /// Hardware rendering through `iced_wgpu`.
    Wgpu,
    /// Software rendering through `iced_tiny_skia`.
    TinySkia,
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Backend::Wgpu => "wgpu",
            Backend::TinySkia => "tiny-skia",
        })
    }
}

/// A wgpu and/or `tiny_skia` renderer with render-to-texture support.
///
/// Every stock iced widget is generic over its renderer, so this alias slots
/// in wherever `iced::Element<'_, M, T, R>` is used with a generic `R`. Code
/// that names `iced::Renderer` concretely must be made generic. With both
/// backend features this is `iced_renderer::fallback::Renderer` over
/// [`WgpuRenderer`] and [`TinySkiaRenderer`]; with one, it is that half.
#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
pub type Renderer = iced_renderer::fallback::Renderer<WgpuRenderer, TinySkiaRenderer>;

/// A wgpu renderer with render-to-texture support.
///
/// Every stock iced widget is generic over its renderer, so this alias slots
/// in wherever `iced::Element<'_, M, T, R>` is used with a generic `R`. Code
/// that names `iced::Renderer` concretely must be made generic.
#[cfg(all(feature = "wgpu", not(feature = "tiny-skia")))]
pub type Renderer = WgpuRenderer;

/// A `tiny_skia` software renderer with render-to-texture support.
///
/// Every stock iced widget is generic over its renderer, so this alias slots
/// in wherever `iced::Element<'_, M, T, R>` is used with a generic `R`. Code
/// that names `iced::Renderer` concretely must be made generic.
#[cfg(all(not(feature = "wgpu"), feature = "tiny-skia"))]
pub type Renderer = TinySkiaRenderer;

/// The wgpu half of [`Renderer`]: `iced_wgpu::Renderer` plus cache storage.
///
/// Not constructible by user code; the compositor and `Headless::new` build
/// it. Use [`Renderer`].
#[cfg(feature = "wgpu")]
pub struct WgpuRenderer {
    inner: iced_wgpu::Renderer,
    wgpu_segments: gpu_segments::Segments,
    /// The display lists being captured, innermost last; see
    /// [`TextureRenderer::capture`].
    capture: Vec<WgpuCaptured>,
    store: Arc<WgpuCacheStore>,
    scale_factor: f32,
    /// The transformations inherited from ancestors, composed.
    transformations: Transformations,
    /// Whether primitives are drawn or dropped, innermost last; empty is
    /// drawn. See [`TextureRenderer::with_primitives`].
    primitives: Vec<bool>,
    /// The clip layers open, each in the renderer's root space, innermost
    /// last; see [`TextureRenderer::clip_since`].
    clips: Vec<(Rectangle, ClipKind)>,
    /// The texture this renderer records into, and its size: see
    /// [`TextureRenderer::recording`].
    target: Option<RecordingTarget>,
    /// The viewport the renderer was last reset to (`reset`), in its root
    /// logical space: what a frame can show. Raster work is bounded by it
    /// (see `bounded`). `None` until the first reset.
    viewport: Option<Rectangle>,
    /// Layers and transformations opened but not yet handed to the backend:
    /// see [`Opening`].
    opening: Vec<Opening>,
    /// What the next layer opened is, when it is not a plain clip: see
    /// [`TextureRenderer::with_stacking_layer`] and
    /// [`TextureRenderer::with_reported_layer`].
    next_kind: Option<ClipKind>,
    /// The target the frame being drawn was begun for, if it was: see
    /// [`TextureRenderer::begin_frame`].
    frame: Option<crate::FrameTarget>,
    /// The explicit frame setup already froze source reads before iced's draw reset.
    feedback_begun: bool,
    /// Where the target's first pixel lies in the device grid the renderer
    /// computes in (whole device pixels): see
    /// [`TextureRenderer::record_in_grid`]. Zero but there.
    grid: Vector,
    /// D93: the composition run being assembled (`runs.rs`).
    run: crate::runs::PendingRun,
    /// Stable identity and retained surface of this renderer's current
    /// backdrop root. A nested recording replaces it with its target.
    root: TextureCache,
    /// The current frosted call's rectangle is generated viewport culling,
    /// not authored coverage. Scoped by `draw_frosted_in_viewport`.
    frosted_viewport_clip: bool,
}

/// The software half of [`Renderer`]: `iced_tiny_skia::Renderer` plus cache
/// storage.
///
/// Not constructible by user code; the compositor and `Headless::new` build
/// it. Use [`Renderer`].
#[cfg(feature = "tiny-skia")]
pub struct TinySkiaRenderer {
    /// `iced_tiny_skia::Renderer`, behind a frame held until it ends: see
    /// `tape`.
    inner: TapeRenderer,
    soft_segments: crate::runs::SoftSegments,
    /// The display lists being captured, innermost last; see
    /// [`TextureRenderer::capture`].
    capture: Vec<TinySkiaCaptured>,
    store: Arc<TinySkiaCacheStore>,
    scale_factor: f32,
    /// The transformations inherited from ancestors, composed.
    transformations: Transformations,
    /// Whether primitives are drawn or dropped, innermost last; empty is
    /// drawn. See [`TextureRenderer::with_primitives`].
    primitives: Vec<bool>,
    /// The clip layers open, each in the renderer's root space, innermost
    /// last; see [`TextureRenderer::clip_since`].
    clips: Vec<(Rectangle, ClipKind)>,
    /// The texture this renderer records into, and its size: see
    /// [`TextureRenderer::recording`].
    target: Option<RecordingTarget>,
    /// The viewport the renderer was last reset to (`reset`), in its root
    /// logical space: what a frame can show. Raster work is bounded by it
    /// (see `bounded`). `None` until the first reset.
    viewport: Option<Rectangle>,
    /// Layers and transformations opened but not yet handed to the backend:
    /// see [`Opening`].
    opening: Vec<Opening>,
    /// What the next layer opened is, when it is not a plain clip: see
    /// [`TextureRenderer::with_stacking_layer`] and
    /// [`TextureRenderer::with_reported_layer`].
    next_kind: Option<ClipKind>,
    /// The target the frame being drawn was begun for, if it was: see
    /// [`TextureRenderer::begin_frame`].
    frame: Option<crate::FrameTarget>,
    /// The explicit frame setup already froze source reads before iced's draw reset.
    feedback_begun: bool,
    /// Where the target's first pixel lies in the device grid the renderer
    /// computes in (whole device pixels): see
    /// [`TextureRenderer::record_in_grid`]. Zero but there.
    grid: Vector,
    /// D93: the composition run being assembled (`runs.rs`).
    run: crate::runs::PendingRun,
    /// Stable identity and retained surface of this renderer's current
    /// backdrop root. A nested recording replaces it with its target.
    root: TextureCache,
    /// The current frosted call's rectangle is generated viewport culling,
    /// not authored coverage. Scoped by `draw_frosted_in_viewport`.
    frosted_viewport_clip: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NativePaint {
    Stock,
    Structural,
    Unknown,
}

#[cfg(feature = "tiny-skia")]
#[derive(Clone, Copy)]
enum SoftGroupDestination<'a> {
    Actual,
    Opening,
    Continued(&'a [u8]),
}

#[cfg(feature = "tiny-skia")]
impl SoftGroupDestination<'_> {
    fn outside(self, at: usize) -> Option<[u8; 4]> {
        match self {
            Self::Continued(outside) => {
                Some(outside[at..at + 4].try_into().expect("one native texel"))
            }
            _ => None,
        }
    }

    fn exact<'a, T>(
        self,
        actual: &'a [T; 4],
        outside: Option<&'a [T; 4]>,
    ) -> crate::coverage::run::GroupDestination<'a, T> {
        use crate::coverage::run::GroupDestination;
        match self {
            Self::Actual => GroupDestination::Actual(actual),
            Self::Opening => GroupDestination::Opening(actual),
            Self::Continued(_) => GroupDestination::Continued {
                actual,
                outside: outside.expect("a checked companion retains its opening pixel"),
            },
        }
    }
}

/// A layer or transformation opened and not yet handed to the backend.
///
/// A layer reaches the backend only once something is drawn inside it, so
/// the backend never holds an empty layer. On `iced_wgpu` an empty layer can
/// misplace others: `iced_graphics::layer::Stack::merge` skips empty layers
/// while scanning down for a run of mergeable ones, and then merges the run
/// into the layer *above* the lowest one it accepted
/// (`target_index = current` before `current -= 1`) — when that is a
/// skipped empty layer, the run takes on that empty layer's bounds. A live
/// replay whose content opened an empty clip layer (iced's `Stack` opens one
/// per child; a member draws nothing in place) put the composites after it
/// into that layer: cut to its rectangle, or not drawn at all. With no empty
/// layers, the run lands in a layer of its own bounds, in order. Eliding an
/// empty layer changes nothing drawn: it holds nothing.
#[derive(Debug, Clone, Copy)]
enum Opening {
    Layer(Rectangle),
    Transformation(Transformation),
}

#[cfg(feature = "wgpu")]
type WgpuCaptured = crate::display_list::Captured<
    <iced_wgpu::Renderer as text::Renderer>::Paragraph,
    <iced_wgpu::Renderer as text::Renderer>::Font,
>;
#[cfg(feature = "tiny-skia")]
type TinySkiaCaptured = crate::display_list::Captured<
    <iced_tiny_skia::Renderer as text::Renderer>::Paragraph,
    <iced_tiny_skia::Renderer as text::Renderer>::Font,
>;

/// The software glass's resample of a derivative: the resample, its origin
/// and size in device pixels, and the device rectangle it fills.
#[cfg(feature = "tiny-skia")]
type Rasterised = (crate::resample::Resample, (i32, i32), Size<u32>, Rectangle);

/// The stack of transformations the renderer is inside, each entry composed
/// with the ones before it, as iced's own layer stack composes them.
///
/// `iced_wgpu` and `iced_tiny_skia` fold these into what they draw but never
/// hand them back, and a composite needs them: the placement a pane of glass
/// samples its source by must be where the source actually landed on screen,
/// scrolled and translated by every ancestor, not merely moved by the
/// transform passed with the composite.
#[derive(Debug, Default, Clone)]
struct Transformations(Vec<Transformation>, Vec<Transformation>);

impl Transformations {
    /// Every inherited transformation, composed; identity at the root.
    fn current(&self) -> Transformation {
        self.0.last().copied().unwrap_or(Transformation::IDENTITY)
    }

    fn push(&mut self, transformation: Transformation) {
        let composed = self.current() * transformation;
        self.0.push(composed);
        self.1.push(transformation);
    }

    fn pop(&mut self) {
        let _ = self.0.pop();
        let _ = self.1.pop();
    }

    fn clear(&mut self) {
        self.0.clear();
        self.1.clear();
    }
}

/// Where a composite lands: its map to the root of the renderer and to
/// device pixels, and the rectangles it is drawn over.
#[derive(Debug, Clone, Copy)]
struct Placed {
    /// From the texture's layout space to the renderer's root, through
    /// every inherited transformation. Projective under perspective.
    to_root: Homography,
    /// From device pixels back to the texture's layout space.
    to_local: Homography,
    /// The device pixels the quad covers: the bounds of its corners (of the
    /// part in front of the eye, under perspective), grown by a pixel for
    /// the outer half of its edge ramp, which reaches half a pixel past an
    /// edge whether the edge is slanted or merely falls between two pixels.
    device: Rectangle,
    /// Under perspective, the largest `w` of `to_local` at a drawn device
    /// pixel: see [`w_limit`]. `0` for an affine map.
    w_limit: f32,
    /// The map from the texture's layout space to device pixels, composed
    /// in `f64` from the same `f32` maps: what the read object is built
    /// from (`read::ReadMap`, D44 R2, D52.3).
    to_device: crate::read::Map64,
}

/// `to_root`, a map into the logical pixels of the device grid a recording
/// computes in, carried into those of the texture it records into: less
/// the texture's place `grid` (device pixels) in that grid, so that where a
/// composite inside a window of a logical target is noted (the store chains
/// it through the window's own placement) is in the window's own pixels.
fn own_logical(grid: Vector, scale_factor: f32, to_root: Homography) -> Homography {
    if grid == Vector::ZERO {
        return to_root;
    }
    let s = scale_factor.max(f32::MIN_POSITIVE);
    Homography::from(Affine::with_translation(Vector::new(
        -grid.x / s,
        -grid.y / s,
    ))) * to_root
}

/// A renderer's `grid` (whole device pixels, set from integers by
/// `enter_grid`) as the integers it was set from.
#[allow(clippy::cast_possible_truncation)] // whole numbers within `i32`
fn grid_of(grid: Vector) -> (i32, i32) {
    (grid.x as i32, grid.y as i32)
}

/// `outer * inner` computed in `f64`, each coefficient rounded once: two
/// large translations that cancel leave the small one they meant.
fn wide_product(outer: Affine, inner: Affine) -> Affine {
    let m = outer.to_array().map(f64::from);
    let n = inner.to_array().map(f64::from);
    Affine::new(
        (m[0] * n[0] + m[2] * n[1]) as f32,
        (m[1] * n[0] + m[3] * n[1]) as f32,
        (m[0] * n[2] + m[2] * n[3]) as f32,
        (m[1] * n[2] + m[3] * n[3]) as f32,
        (m[0] * n[4] + m[2] * n[5] + m[4]) as f32,
        (m[1] * n[4] + m[3] * n[5] + m[5]) as f32,
    )
}

/// The largest `w` that `to_device`'s inverse may have at a device pixel for
/// that pixel to be drawn: the reciprocal of the cut in front of the eye
/// that clipping, bounds and hit testing make on `rect`
/// (`Homography::near_cut`). The inverse's `w` at a pixel is `1 / w` of the
/// point it finds, so a backend that draws only pixels where `0 < w ≤ limit`
/// draws exactly the clipped quad — the polygon the hit test finds points
/// in — whatever rectangle its primitive covers. `0` (no limit) for an
/// affine map, where `w` is one everywhere; never infinite, since nothing
/// non-finite reaches a backend.
fn w_limit(to_device: Homography, rect: Rectangle) -> f32 {
    if to_device.to_affine().is_some() {
        return 0.0;
    }
    (1.0 / to_device.near_cut(rect)).min(f32::MAX)
}

impl Placed {
    /// `None` when the map, or an inherited one, collapses the quad: a
    /// collapsed composite has nothing to show (CSS draws nothing under a
    /// non-invertible matrix either). `None` too when anything here comes
    /// out non-finite — a map that overflows `f32` on the quad, however
    /// finite its coefficients — or when the whole quad is behind the eye,
    /// since nothing non-finite may reach a backend; such a composite draws
    /// nothing.
    fn new(
        inherited: &Transformations,
        scale_factor: f32,
        transform: Transform,
        bounds: Rectangle,
    ) -> Option<Self> {
        let inherited = Affine::from(inherited.current());
        let flat = transform.flatten();
        let wide_device =
            crate::read::Map64::scale(f64::from(scale_factor), f64::from(scale_factor))
                .then_after(crate::read::Map64::from_affine(inherited));

        if let Some(affine) = flat.to_affine() {
            // The 2D arithmetic, exactly as it has always been — but for
            // translations past `2^16`, which meet in `f64` (a tile far from
            // its layer's origin is composited from its own corner, inside
            // a recording moved as far the other way: see `node::draw_tile`).
            let to_root = if [inherited, affine]
                .iter()
                .any(|map| map.translation().x.abs().max(map.translation().y.abs()) > 65_536.0)
            {
                wide_product(inherited, affine)
            } else {
                inherited * affine
            };
            let to_device = Affine::with_scale(scale_factor, scale_factor) * to_root;
            let to_local = to_device.inverse()?;

            // An axis-aligned edge at x = 20.7 covers pixel 20 by 0.3, but a
            // primitive over the exact rectangle never rasterises that pixel,
            // whose centre lies outside it. Under a pixel-aligned map the
            // extra ring ramps to zero coverage and changes nothing.
            let device = to_device.bounds_of(bounds).expand(1.0);

            let finite = to_root.is_finite() && crate::geometry::is_finite(device);
            return finite.then_some(Self {
                to_root: to_root.into(),
                to_local: to_local.into(),
                device,
                w_limit: 0.0,
                to_device: wide_device.then_after(crate::read::Map64::from_affine(affine)),
            });
        }

        let to_root = Homography::from(inherited) * flat;
        let to_device = Homography::from(Affine::with_scale(scale_factor, scale_factor)) * to_root;
        let to_local = to_device.inverse()?;
        // The part of the quad in front of the eye; a cut at the eye's plane
        // reaches very far out, and the clip is applied before anything is
        // sized from this.
        let device = to_device.bounds_of(bounds).expand(1.0);
        let finite = to_root.is_finite() && crate::geometry::is_finite(device);
        finite.then_some(Self {
            to_root,
            to_local,
            device,
            w_limit: w_limit(to_device, bounds),
            to_device: wide_device.then_after(crate::read::Map64::from_homography(flat)),
        })
    }

    /// For a tile, the cut at the eye's plane the whole layer has, so that
    /// its tiles end on one line; see [`Composite`]'s `owned`.
    fn cut_as(
        mut self,
        owned: Option<([f32; 4], Rectangle, f32)>,
        inherited: &Transformations,
        scale_factor: f32,
        transform: Transform,
    ) -> Self {
        if let Some((_, whole, _)) = owned
            && self.w_limit > 0.0
            && let Some(layer) = Self::new(inherited, scale_factor, transform, whole)
        {
            self.w_limit = layer.w_limit;
        }
        self
    }

    /// The map from device pixels to the layout space as an affine one: the
    /// map itself, or under perspective its Jacobian at the centre of the
    /// covered device rectangle — what a measure that cannot vary per pixel
    /// (the genie's frame) takes.
    fn local_affine(&self) -> Affine {
        self.to_local
            .to_affine()
            .unwrap_or_else(|| crate::geometry::jacobian(self.to_local, self.device.center()))
    }
}

/// Where a pane of frosted glass lands and what it reads: the maps from
/// device pixels back into the pane's own frame and into its source's
/// normalised coordinates, and the device rectangle they meet in.
///
/// Both maps are inverses of the whole map their side was drawn under, so a
/// pane reads its source rotated, skewed, mirrored or seen through
/// perspective exactly as the source was composited, and is cut in its own
/// frame however it is turned.
#[derive(Debug, Clone, Copy)]
struct Glass {
    /// From device pixels to the pane's layout space.
    to_pane: Homography,
    /// From device pixels to the source's normalised coordinates, `0..1`
    /// across it.
    to_source: Homography,
    /// The device pixels where the pane and its source overlap, grown by a
    /// pixel for the outer half of both edge ramps.
    device: Rectangle,
    /// The [`w_limit`] of `to_pane` and of `to_source`: the pane ends at its
    /// own cut in front of the eye, and reads only what its source drew.
    pane_limit: f32,
    source_limit: f32,
    /// The source's normalised coordinates to device pixels, in `f64` from
    /// the same `f32` maps: what the read object is built from
    /// (`read::ReadMap`, D44 R2).
    source_to_device: crate::read::Map64,
}

impl Glass {
    /// The pane at `bounds` under `transform` and every inherited
    /// transformation, over a source placed on screen by `source` (see
    /// `record::Source::placement`). `None` when either map collapses, the
    /// two do not meet, or either overflows `f32` on its quad: nothing
    /// non-finite may reach a backend.
    fn new(
        inherited: &Transformations,
        scale_factor: f32,
        transform: Transform,
        bounds: Rectangle,
        source: Homography,
    ) -> Option<Self> {
        let device_scale = Affine::with_scale(scale_factor, scale_factor);
        let inherited = Affine::from(inherited.current());
        let unit = Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0));
        let wide_source =
            crate::read::Map64::scale(f64::from(scale_factor), f64::from(scale_factor))
                .then_after(crate::read::Map64::from_homography(source));

        // Both quads must land somewhere finite before they are compared:
        // `Rectangle::intersection` would drop a NaN.
        let meet = |pane: Rectangle, under: Rectangle| {
            if !(crate::geometry::is_finite(pane) && crate::geometry::is_finite(under)) {
                return None;
            }
            Some(pane.intersection(&under)?.expand(1.0))
        };

        if let (Some(pane), Some(source)) = (transform.flatten().to_affine(), source.to_affine()) {
            // The 2D arithmetic, exactly as it has always been.
            let pane_to_device = device_scale * inherited * pane;
            let source_to_device = device_scale * source;
            let device = meet(
                pane_to_device.bounds_of(bounds),
                source_to_device.bounds_of(unit),
            )?;
            return Some(Self {
                to_pane: pane_to_device.inverse()?.into(),
                to_source: source_to_device.inverse()?.into(),
                device,
                pane_limit: 0.0,
                source_limit: 0.0,
                source_to_device: wide_source,
            });
        }

        let device_scale = Homography::from(device_scale);
        let pane_to_device = device_scale * Homography::from(inherited) * transform.flatten();
        let source_to_device = device_scale * source;
        let device = meet(
            pane_to_device.bounds_of(bounds),
            source_to_device.bounds_of(unit),
        )?;
        Some(Self {
            to_pane: pane_to_device.inverse()?,
            to_source: source_to_device.inverse()?,
            device,
            pane_limit: w_limit(pane_to_device, bounds),
            source_limit: w_limit(source_to_device, unit),
            source_to_device: wide_source,
        })
    }
}

/// The map from device pixels to a shape as an affine one: itself, or under
/// perspective its Jacobian at `at` — only ever read where a backend cannot
/// measure per pixel.
fn affine_or_jacobian(map: Homography, at: Point) -> Affine {
    map.to_affine()
        .unwrap_or_else(|| crate::geometry::jacobian(map, at))
}

/// The part of the device rectangle `device` that `clip` (in the renderer's
/// current space) lets through and the target shows (`shown`, device
/// pixels: see `shown_device`), in device pixels and back in that space:
/// what a wgpu primitive is drawn over, as the software raster is.
///
/// Not the whole quad: `iced_wgpu` sets the render pass's viewport to a
/// primitive's bounds, and wgpu refuses a viewport larger than the device's
/// texture limit, which a composite scaled up, or flung far by a huge map,
/// exceeds on finite numbers. The projection and the mask are built for this
/// rectangle, so the pixels it covers are drawn exactly as before. `None`
/// when nothing of the quad is visible, or nothing finite results.
#[cfg(feature = "wgpu")]
fn visible(
    inherited: &Transformations,
    scale_factor: f32,
    device: Rectangle,
    clip: Rectangle,
    shown: Rectangle,
    limit: u32,
) -> Option<(Rectangle, Rectangle)> {
    let to_device =
        Affine::with_scale(scale_factor, scale_factor) * Affine::from(inherited.current());
    let clip = to_device.bounds_of(clip);
    if !crate::geometry::is_finite(clip) {
        return None;
    }
    // On whole device pixels: the rasteriser snaps a primitive's corners to
    // its sub-pixel grid (1/256 px on the adapters measured), so a primitive
    // with a fractional corner is drawn up to 1/512 px from where its
    // projection assumes, and two primitives sharing one map (the tiles of a
    // layer, or a layer and the same layer in tiles) would read the texture
    // at points up to 1/256 px apart. A Catmull-Rom of a one-pixel pattern
    // turns that into 2 of 255. Whole pixels snap to themselves.
    let device = whole_pixels(device.intersection(&clip)?.intersection(&shown)?);
    // iced sets the scissor to `drawn · scale` with its corners ROUNDED
    // (exactly `device`: what `render` gets as its clip bounds) and the
    // VIEWPORT to it unrounded. No luminate primitive draws under that
    // viewport any more (D70: every one draws in `render`, its own pass), so
    // D66's quarter-pixel overhang — which kept an adapter that truncates a
    // fractional viewport edge from dropping a column of a draw in iced's
    // pass — is gone (D69 (c)). wgpu still validates the viewport: see
    // `viewport_safe`.
    let drawn = to_device.inverse()?.bounds_of(viewport_safe(device, limit));
    crate::geometry::is_finite(drawn).then_some((device, drawn))
}

/// D69: `device` (whole device pixels, within a target, so no side past
/// `limit`, the device's `max_texture_dimension_2d`) as the rectangle a
/// primitive's bounds are handed to iced over. iced sets the pass's
/// viewport to the bounds times the scale, unrounded, which wgpu refuses
/// wider or taller than `limit`; the round trip through the logical space
/// can land a few ulps long, so an axis whose side reaches the limit is
/// handed a quarter pixel inside it at each end (each axis on its own).
/// Every corner stays within a quarter pixel of `device`'s, so iced's
/// rounded scissor — `render`'s clip bounds — is still exactly `device`;
/// what the primitive draws never depends on the viewport (it draws in
/// `render`, D70).
#[cfg(feature = "wgpu")]
fn viewport_safe(device: Rectangle, limit: u32) -> Rectangle {
    #[allow(clippy::cast_precision_loss)] // a texture side: exact in f32
    let limit = limit as f32;
    let inset = |side: f32| if side + 0.5 > limit { 0.25 } else { 0.0 };
    let (x, y) = (inset(device.width), inset(device.height));
    Rectangle {
        x: device.x + x,
        y: device.y + y,
        width: device.width - 2.0 * x,
        height: device.height - 2.0 * y,
    }
}

/// Counts a software raster the software texture limit refuses
/// (`testing::oversized_rasters`); the caller logs it as an error.
#[cfg(feature = "tiny-skia")]
fn oversized_raster() {
    crate::diagnostics::local(|local| {
        local
            .oversized_rasters
            .set(local.oversized_rasters.get().saturating_add(1));
    });
}

/// Notes a frame ended for a target it was not drawn for, and so neither
/// presented nor captured: logged, and counted for
/// `testing::frame_mismatches`.
pub(crate) fn frame_mismatch(error: &crate::FrameError) {
    log::warn!("frame not shown: {error}");
    crate::diagnostics::count(&crate::diagnostics::gpu().frame_mismatches);
}

/// Notes a `wgpu` primitive drawn over `device` (device pixels) for
/// `testing::take_widest_primitive`.
#[cfg(feature = "wgpu")]
fn note_primitive(device: Rectangle) {
    crate::diagnostics::local(|local| {
        let widest = local.widest_primitive.get();
        local
            .widest_primitive
            .set(widest.max(device.width).max(device.height));
    });
}

/// What a clip layer the renderer opened is to a [`Layer`](crate::Layer)'s
/// members: see [`clip_since`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum ClipKind {
    /// A clip whose provenance the renderer does not know.
    Clip,
    /// A layer that only stacks (`with_stacking_layer`): no clip.
    Stacking,
    /// A clip a reporting widget opened (`with_reported_layer`): it cuts
    /// members at the given rectangle (root space), its clip under a full
    /// traversal, whatever viewport the pass drew for.
    Reported(Rectangle),
}

/// The intersection of the clip layers opened past `depth`, in root space —
/// every layer but the stacking ones (`with_stacking_layer`), a reported
/// one by what it reported; `None` when none is.
fn clip_since(clips: &[(Rectangle, ClipKind)], depth: usize) -> Option<Rectangle> {
    clips
        .get(depth..)?
        .iter()
        .filter_map(|(clip, kind)| match kind {
            ClipKind::Clip => Some(*clip),
            ClipKind::Stacking => None,
            ClipKind::Reported(semantic) => Some(*semantic),
        })
        .reduce(|a, b| {
            a.intersection(&b)
                .unwrap_or(Rectangle::new(a.position(), Size::ZERO))
        })
}

/// Whether a clip whose provenance is not known is open past `depth`.
fn raw_clips_since(clips: &[(Rectangle, ClipKind)], depth: usize) -> bool {
    clips
        .get(depth..)
        .is_some_and(|clips| clips.iter().any(|(_, kind)| *kind == ClipKind::Clip))
}

/// A composite's own clip (`clip.rs`), in the renderer's current space,
/// carried into device pixels: its half-planes and its bounds. No clip is no
/// half-plane over everything; `None` when the clip is degenerate, so that
/// nothing is drawn.
fn device_clip(
    inherited: &Transformations,
    scale_factor: f32,
    clip: Option<crate::clip::ClipPolygon>,
) -> Option<(Vec<[f32; 3]>, Rectangle)> {
    let Some(clip) = clip else {
        let everything = Rectangle::new(Point::new(-1e9, -1e9), Size::new(2e9, 2e9));
        return Some((Vec::new(), everything));
    };
    let to_device =
        Affine::with_scale(scale_factor, scale_factor) * Affine::from(inherited.current());
    let device = clip.map_affine(to_device)?;
    Some((device.half_planes(), device.bounds()))
}

/// `rect` grown outwards to whole pixels.
fn whole_pixels(rect: Rectangle) -> Rectangle {
    let (left, top) = (rect.x.floor(), rect.y.floor());
    let (right, bottom) = ((rect.x + rect.width).ceil(), (rect.y + rect.height).ceil());
    Rectangle::new(Point::new(left, top), Size::new(right - left, bottom - top))
}

/// [`TextureRenderer::replay`] for one half: every kept call drawn again.
macro_rules! replay_half {
    ($renderer:expr, $list:expr) => {{
        use crate::display_list::Command;
        let renderer = $renderer;
        match $list.payload::<(Backend, Vec<Command<_, _>>)>() {
            Some((backend, commands)) if *backend == renderer.backend() => {
                if renderer.capture.is_empty() && renderer.draws() && $list.directly_reads() {
                    renderer.store.mark_reader();
                }
                for command in commands {
                    match command.clone() {
                        Command::StartLayer(bounds) => renderer.start_layer(bounds),
                        Command::EndLayer => renderer.end_layer(),
                        Command::StartTransformation(t) => renderer.start_transformation(t),
                        Command::EndTransformation => renderer.end_transformation(),
                        Command::Quad(quad, background) => renderer.fill_quad(quad, background),
                        Command::Paragraph(paragraph, position, color, clip) => {
                            text::Renderer::fill_paragraph(
                                renderer, &paragraph, position, color, clip,
                            );
                        }
                        Command::Text(text, position, color, clip) => {
                            text::Renderer::fill_text(renderer, text, position, color, clip);
                        }
                        Command::Raw(raw) => iced_graphics::text::Renderer::fill_raw(renderer, raw),
                        Command::Mesh(mesh) => mesh::Renderer::draw_mesh(renderer, mesh),
                        Command::MeshCache(cache) => {
                            mesh::Renderer::draw_mesh_cache(renderer, cache)
                        }
                        #[cfg(feature = "svg")]
                        Command::Svg(svg, bounds, clip) => {
                            iced_core::svg::Renderer::draw_svg(renderer, svg, bounds, clip);
                        }
                        Command::Image(image, bounds, clip) => {
                            renderer.replay_image(image, bounds, clip);
                        }
                        Command::Cached(cache, bounds, content, clip, composite) => {
                            renderer.draw_cached(&cache, bounds, content, clip, composite);
                        }
                        Command::Frosted(
                            source,
                            bounds,
                            clip,
                            transform,
                            opacity,
                            frost,
                            viewport_clip,
                        ) => {
                            if viewport_clip {
                                renderer.draw_frosted_in_viewport(
                                    &source, bounds, clip, transform, opacity, frost,
                                );
                            } else {
                                renderer
                                    .draw_frosted(&source, bounds, clip, transform, opacity, frost);
                            }
                        }
                        Command::FrostedSnapshot(
                            input,
                            bounds,
                            clip,
                            transform,
                            opacity,
                            frost,
                        ) => renderer
                            .draw_frosted_snapshot(&input, bounds, clip, transform, opacity, frost),
                        Command::Context(planes, clip) => renderer.draw_context(&planes, clip),
                        Command::Gradient(paint, cache) => {
                            crate::GradientRenderer::draw_gradient(renderer, &paint, &cache);
                        }
                    }
                }
                true
            }
            _ => false,
        }
    }};
}

/// Recording identity and dimensions; the GPU version token is weakly
/// referenced by gradient primitives and published only after rendering.
#[derive(Debug)]
struct RecordingTarget {
    cache: crate::TextureCacheId,
    size: Size<u32>,
    #[cfg(feature = "wgpu")]
    gradient: Option<Arc<crate::gradient::gpu::RecordingOwner>>,
}

impl RecordingTarget {
    #[cfg(feature = "tiny-skia")]
    fn new(cache: &TextureCache, size: Size<u32>) -> Self {
        Self {
            cache: cache.id(),
            size,
            #[cfg(feature = "wgpu")]
            gradient: None,
        }
    }

    #[cfg(feature = "wgpu")]
    fn gpu(cache: &TextureCache, size: Size<u32>) -> Self {
        Self {
            cache: cache.id(),
            size,
            gradient: Some(Arc::new(crate::gradient::gpu::RecordingOwner::new(cache))),
        }
    }
}

macro_rules! half {
    ($name:ident, $inner:ty, $store:ty, $segments:ident) => {
        impl $name {
            pub(crate) fn new(
                inner: impl Into<$inner>,
                store: Arc<$store>,
                scale_factor: f32,
            ) -> Self {
                store.ensure_publication_registration();
                let renderer = Self {
                    inner: inner.into(),
                    $segments: Default::default(),
                    store,
                    scale_factor,
                    transformations: Transformations::default(),
                    primitives: Vec::new(),
                    clips: Vec::new(),
                    capture: Vec::new(),
                    target: None,
                    viewport: None,
                    opening: Vec::new(),
                    next_kind: None,
                    frame: None,
                    feedback_begun: false,
                    grid: Vector::ZERO,
                    run: crate::runs::PendingRun::default(),
                    root: TextureCache::new(),
                    frosted_viewport_clip: false,
                };
                // Whether a settling frame can change a quad (D32): from
                // the first frame's `update`, which comes before any draw.
                iced_animate::settle::set_quads_snap(
                    TextureRenderer::backend(&renderer) == Backend::Wgpu,
                );
                renderer
            }

            /// D93: `clip` (current space) within every iced layer open now,
            /// so that a run element keeps the cut the layers make when the
            /// run is stored after they close. `None` when nothing remains.
            fn run_clip(&self, clip: Rectangle, viewport_clip: bool) -> Option<Rectangle> {
                let current = Affine::from(self.transformations.current());
                let back = current.inverse()?;
                // A retained-scene viewport is explicitly tagged at its
                // source; never infer this from equal rectangles. It only
                // bounds allocation/culling, so it cannot add an edge ramp
                // to a pixel at a recording boundary. Build it from the
                // canonical device target and grow it by the one-pixel
                // support of the area edge; `shown_device` still cuts the
                // computed raster exactly. Authored clips remain below.
                let clip = if viewport_clip {
                    let to_device = Affine::with_scale(self.scale_factor, self.scale_factor)
                        * current;
                    to_device
                        .inverse()?
                        .bounds_of(self.shown_device()?.expand(1.0))
                } else {
                    clip
                };
                self.clips
                    .iter()
                    .try_fold(clip, |clip, (root, _)| clip.intersection(&back.bounds_of(*root)))
            }

            /// Marks the next layer opened as a stacking one.
            pub(crate) fn mark_stacking(&mut self) {
                self.next_kind = Some(ClipKind::Stacking);
            }

            /// Marks the next layer opened as one a reporting widget opened,
            /// cutting members at `semantic` (local space).
            pub(crate) fn mark_reported(&mut self, semantic: Rectangle) {
                let root = semantic * self.transformations.current();
                self.next_kind = Some(ClipKind::Reported(root));
            }

            /// The backend, to draw into: the layers and transformations
            /// opened since the last drawing handed to it first (see
            /// [`Opening`]).
            /// Runs `f` (a run's store) in the structure the backend has now:
            /// the layers and transformations opened since but not yet handed
            /// to it are set aside, so the run's store goes UNDER whatever is
            /// drawn in them (finish pass RUNSON: `layers`
            /// `a_live_member_updates_without_its_parent` — the iced draw
            /// that ended the run sat in a layer opened after its elements,
            /// and the run, stored inside that layer after it, covered it).
            fn before_openings(&mut self, f: impl FnOnce(&mut Self)) {
                if self.opening.is_empty() {
                    f(self);
                    return;
                }
                let openings = std::mem::take(&mut self.opening);
                let queued_transformations = openings
                    .iter()
                    .filter(|o| matches!(o, Opening::Transformation(_)))
                    .count();
                let queued_layers = openings.len() - queued_transformations;
                let transformations = self.transformations.clone();
                let clips = self.clips.clone();
                let kept = self.transformations.0.len().saturating_sub(queued_transformations);
                self.transformations.0.truncate(kept);
                self.transformations.1.truncate(kept);
                let kept = self.clips.len().saturating_sub(queued_layers);
                self.clips.truncate(kept);
                f(self);
                debug_assert!(self.opening.is_empty(), "a run's store left a layer open");
                self.opening = openings;
                self.transformations = transformations;
                self.clips = clips;
            }

            fn drawing(&mut self) -> &mut $inner {
                self.drawing_for(NativePaint::Unknown)
            }

            fn drawing_for(&mut self, paint: NativePaint) -> &mut $inner {
                // The existing D93 hand-off remains the ordering boundary.
                self.flush_run();
                if paint != NativePaint::Structural {
                    let owner = self.run.stock_owner();
                    self.run.invalidate_scope();
                    self.note_stock_scope(owner, paint == NativePaint::Stock);
                }
                self.note_stock_access();
                for opening in self.opening.drain(..) {
                    match opening {
                        Opening::Layer(bounds) => self.inner.start_layer(bounds),
                        Opening::Transformation(transformation) => {
                            self.inner.start_transformation(transformation);
                        }
                    }
                }
                &mut self.inner
            }

            fn enter_authored_root(&mut self, scope: crate::TextureCacheId) -> bool {
                self.target.is_none()
                    && self.capture.is_empty()
                    && crate::runs::enabled()
                    && self.run.open_scope(scope)
            }

            fn leave_authored_root(&mut self) {
                self.run.close_scope();
            }

            /// Whether primitives reach the backend; see
            /// [`TextureRenderer::with_primitives`].
            fn draws(&self) -> bool {
                self.primitives.last().copied().unwrap_or(true)
            }

            /// Keeps `command` in the display list being captured, if one
            /// is; returns whether it did. Nothing is kept while primitives
            /// are dropped.
            fn keep(
                &mut self,
                command: impl FnOnce() -> crate::display_list::Command<
                    <$inner as text::Renderer>::Paragraph,
                    <$inner as text::Renderer>::Font,
                >,
            ) -> bool {
                if !self.draws() {
                    return self.capture.last().is_some();
                }
                match self.capture.last_mut() {
                    Some(list) => {
                        list.commands.push(command());
                        true
                    }
                    None => false,
                }
            }

            /// Keeps a structural `command` (a layer or a transformation
            /// opened or closed) in the display list being captured, if one
            /// is, whether or not primitives are dropped: drawing enabled
            /// again inside the scope must replay inside it. Returns
            /// whether it did.
            fn keep_structure(
                &mut self,
                command: crate::display_list::Command<
                    <$inner as text::Renderer>::Paragraph,
                    <$inner as text::Renderer>::Font,
                >,
            ) -> bool {
                match self.capture.last_mut() {
                    Some(list) => {
                        list.commands.push(command);
                        true
                    }
                    None => false,
                }
            }

            /// For a call that cannot be kept in a display list: marks the
            /// list being captured as not replayable. Returns whether the
            /// call is done with (dropped from the list); otherwise it is
            /// drawn now.
            fn unkeepable(&mut self) -> bool {
                match self.capture.last_mut() {
                    Some(list) => {
                        list.replayable = false;
                        true
                    }
                    None => false,
                }
            }

            /// Whether a raster may run now: whether the renderer knows the
            /// target it draws for.
            ///
            /// A raster — the software gradient, composite,
            /// pane of glass and 3D context, and the `wgpu` gradient, composite, pane
            /// of glass and 3D context primitives — is placed in device pixels, at the
            /// renderer's scale, and computes only what the frame's target can show:
            /// the texture it records into, or the viewport the renderer was reset to
            /// (by [`TextureRenderer::begin_frame`], which also adopts the target's
            /// scale, or by a `reset`). A renderer that knows neither draws no raster:
            /// each is an explicit error, logged and counted
            /// (`testing::unbounded_rasters`), never a crop and never an unbounded
            /// raster. Nothing waits for the present: every draw reads its inputs —
            /// textures, clips, transformations, opacity — when it is drawn, so a
            /// cache recorded again later in the frame leaves it as it was (on `wgpu`
            /// the record writes a new texture while a draw of the frame still reads
            /// the old one: `WgpuCacheStore::reusable`).
            fn bounded(&mut self) -> bool {
                if self.target.is_some() || self.viewport.is_some() {
                    return true;
                }
                log::error!(
                    "a raster was drawn for a target whose size and scale are not known (a \
                     renderer neither reset nor begun with `TextureRenderer::begin_frame`): it \
                     is not drawn"
                );
                crate::diagnostics::count(&crate::diagnostics::gpu().unbounded_rasters);
                false
            }

            /// Ends the frame drawn since the last frame boundary, for a
            /// target of `physical` pixels at `scale_factor` — the present's
            /// or the capture's — exactly once; the present and the
            /// captures call it before anything else.
            ///
            /// The frame is checked against the target: the one it was
            /// begun for (see [`TextureRenderer::begin_frame`]), or else
            /// the scale it was drawn at. On a mismatch the error says why,
            /// and the frame is not to be shown. Either way the renderer
            /// adopts `scale_factor`, so the next frame is drawn at it.
            pub(crate) fn finish_frame(
                &mut self,
                physical: Size<u32>,
                scale_factor: f32,
            ) -> Result<(), crate::FrameError> {
                // The end of the frame ends its last run (D93).
                self.feedback_begun = false;
                self.flush_run();
                crate::publication::finish_boundary(self.store.publication_domain(), self.frames_of());
                let begun = self.frame.take();
                let drawn = self.scale_factor;
                self.snapshots().finish_window_frame(drawn);
                self.set_scale_factor(scale_factor);
                // What the backend holds of the frame reaches it now, at the
                // scale it is presented at.
                let requested = match crate::FrameTarget::new(physical, scale_factor) {
                    Ok(requested) => requested,
                    // An empty target shows nothing, so nothing wrongly
                    // scaled — unless the frame was drawn at another scale.
                    Err(crate::FrameError::EmptyTarget(_)) if begun.is_none() => {
                        return if drawn == scale_factor {
                            Ok(())
                        } else {
                            Err(crate::FrameError::ScaleMismatch {
                                drawn,
                                requested: scale_factor,
                            })
                        };
                    }
                    Err(error) => return Err(error),
                };
                match begun {
                    Some(begun) if begun != requested => {
                        Err(crate::FrameError::TargetMismatch { begun, requested })
                    }
                    None if drawn != scale_factor => Err(crate::FrameError::ScaleMismatch {
                        drawn,
                        requested: scale_factor,
                    }),
                    _ => Ok(()),
                }
            }

            /// See [`TextureRenderer::screenshot_frame`].
            fn capture_frame(
                &mut self,
                target: crate::FrameTarget,
                background: Color,
            ) -> Result<Vec<u8>, crate::FrameError> {
                if self.target.is_some() {
                    return Err(crate::FrameError::InsideRecord);
                }
                if self.frame.is_none() {
                    return Err(crate::FrameError::NotBegun);
                }
                let finished = self.finish_frame(target.physical(), target.scale_factor());
                if let Err(error) = finished {
                    frame_mismatch(&error);
                    return Err(error);
                }
                Ok(self.capture_and_advance(
                    target.physical(),
                    target.scale_factor(),
                    background,
                ))
            }

            /// Age cached resources after deferred draws have used them.
            pub(crate) fn capture_and_advance(
                &mut self,
                size: Size<u32>,
                scale_factor: f32,
                background: Color,
            ) -> Vec<u8> {
                let pixels = self.capture_backend(size, scale_factor, background);
                self.store.begin_frame();
                pixels
            }

            /// See [`TextureRenderer::begin_frame`].
            fn begin(&mut self, target: crate::FrameTarget) -> Result<(), crate::FrameError> {
                if self.target.is_some() {
                    return Err(crate::FrameError::InsideRecord);
                }
                self.set_scale_factor(target.scale_factor());
                crate::node::publish_feedback(self);
                iced_animate::settle::set_quads_snap(
                    TextureRenderer::backend(self) == Backend::Wgpu,
                );
                self.reset_drawing(target.logical());
                self.frame = Some(target);
                self.feedback_begun = true;
                crate::node::begin_local_read_phase(self);
                Ok(())
            }

            fn reset_drawing(&mut self, new_bounds: Rectangle) {
                self.viewport = Some(new_bounds);
                self.reset_segments();
                // What was pending belongs to the frame being reset away.
                self.run = crate::runs::PendingRun::default();
                self.transformations.clear();
                self.primitives.clear();
                self.clips.clear();
                self.opening.clear();
                self.inner.reset(new_bounds);
            }

            /// The device pixels the frame can show: the viewport the
            /// renderer was reset to, within the texture it records into —
            /// in the device grid the renderer computes in (`grid`, D28).
            /// `None` until a reset, or when they do not meet.
            fn shown_device(&self) -> Option<Rectangle> {
                let viewport = self.viewport?;
                let s = self.scale_factor;
                let device = Rectangle::new(
                    Point::new(viewport.x * s, viewport.y * s),
                    Size::new(viewport.width * s, viewport.height * s),
                );
                let shown = match &self.target {
                    #[allow(clippy::cast_precision_loss)] // a texture's side
                    Some(target) => device.intersection(&Rectangle::with_size(Size::new(
                        target.size.width as f32,
                        target.size.height as f32,
                    )))?,
                    None => device,
                };
                // Whole pixels added to whole or clamped edges: exact.
                Some(Rectangle::new(
                    Point::new(shown.x + self.grid.x, shown.y + self.grid.y),
                    shown.size(),
                ))
            }

            /// Starts the drawing of a recording `record_in_grid` opened:
            /// the renderer computes every device position in a grid whose
            /// pixel `grid` is the target's first, and `iced` places what
            /// it is handed back in the target's own pixels, moved by the
            /// whole pixels `grid` (see [`TextureRenderer::record_in_grid`]).
            fn enter_grid(&mut self, grid: (i32, i32)) {
                #[allow(clippy::cast_precision_loss)] // a snapshot's texels
                {
                    self.grid = Vector::new(grid.0 as f32, grid.1 as f32);
                }
                if self.grid != Vector::ZERO {
                    let s = self.scale_factor;
                    self.inner.start_transformation(Transformation::translate(
                        -self.grid.x / s,
                        -self.grid.y / s,
                    ));
                }
            }

            /// Ends what [`enter_grid`](Self::enter_grid) started.
            fn leave_grid(&mut self) {
                // The end of a recording ends its last run (D93).
                self.flush_run();
                if self.grid != Vector::ZERO {
                    self.inner.end_transformation();
                }
            }

            /// Adopts the scale factor of the frame being presented, and
            /// publishes it to `iced_animate`, whose pixel-snapped layout
            /// has no other way to learn how large a device pixel is.
            pub(crate) fn set_scale_factor(&mut self, scale_factor: f32) {
                self.scale_factor = scale_factor;
                self.snapshots().set_window_scale(scale_factor);
                iced_animate::set_scale_factor(scale_factor);
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("scale_factor", &self.scale_factor)
                    .finish_non_exhaustive()
            }
        }

        impl renderer::Renderer for $name {
            fn start_layer(&mut self, bounds: Rectangle) {
                // A flush can open its own layers. Reserve this layer's
                // clip kind before drawing those layers.
                let kind = self.next_kind.take().unwrap_or(ClipKind::Clip);
                // No run boundary (D93), unless the layer would cut the run.
                if !self.run.fits_in(bounds, Affine::from(self.transformations.current())) {
                    self.flush_run();
                }
                let root = bounds * self.transformations.current();
                self.clips.push((root, kind));
                if !self.keep_structure(crate::display_list::Command::StartLayer(bounds)) {
                    self.opening.push(Opening::Layer(bounds));
                }
            }

            fn end_layer(&mut self) {
                // No run boundary (D93): its elements carry the layer's clip.
                let _ = self.clips.pop();
                if !self.keep_structure(crate::display_list::Command::EndLayer) {
                    // Nothing drawn since it opened: it never reaches the
                    // backend.
                    match self.opening.pop() {
                        Some(Opening::Layer(_)) => {}
                        Some(opening) => {
                            debug_assert!(false, "a layer ends inside {opening:?}");
                            self.opening.push(opening);
                            self.drawing_for(NativePaint::Structural).end_layer();
                        }
                        None => self.inner.end_layer(),
                    }
                }
            }

            fn start_transformation(&mut self, transformation: Transformation) {
                // No run boundary (D93): the run keeps its own space.
                self.transformations.push(transformation);
                if !self.keep_structure(crate::display_list::Command::StartTransformation(
                    transformation,
                )) {
                    if self.opening.is_empty() {
                        self.inner.start_transformation(transformation);
                    } else {
                        self.opening.push(Opening::Transformation(transformation));
                    }
                }
            }

            fn end_transformation(&mut self) {
                // No run boundary (D93): the run keeps its own space.
                self.transformations.pop();
                if !self.keep_structure(crate::display_list::Command::EndTransformation) {
                    match self.opening.pop() {
                        Some(Opening::Transformation(_)) => {}
                        Some(opening) => {
                            debug_assert!(false, "a transformation ends inside {opening:?}");
                            self.opening.push(opening);
                            self.drawing_for(NativePaint::Structural).end_transformation();
                        }
                        None => self.inner.end_transformation(),
                    }
                }
            }

            fn fill_quad(&mut self, quad: renderer::Quad, background: impl Into<Background>) {
                let background = background.into();
                // Kept or drawn soft-edged where snapping is on (D30).
                let unsnapped = !quad.snap && renderer::Quad::default().snap;
                if self.keep(|| crate::display_list::Command::Quad(quad, background)) {
                    QUADS.with(|count| count.set(count.get() + 1));
                    if unsnapped {
                        UNSNAPPED.with(|count| count.set(count.get() + 1));
                    }
                    return;
                }
                if self.draws() {
                    QUADS.with(|count| count.set(count.get() + 1));
                    if unsnapped {
                        UNSNAPPED.with(|count| count.set(count.get() + 1));
                    }
                    self.trace_stock_quad(&quad, &background);
                    self.drawing_for(NativePaint::Stock).fill_quad(quad, background);
                }
            }

            fn reset(&mut self, new_bounds: Rectangle) {
                // The frame's drawing starts here: what `iced_animate`
                // snaps to is this renderer's scale, whichever window was
                // presented last.
                if self.target.is_none() {
                    if std::mem::take(&mut self.feedback_begun) {
                        // Reset discards pending drawing. Admit only sources whose
                        // records still prove the previous completed frame.
                        crate::node::publish_late_local_reads(self);
                        // UI reconciliation can remove a source after
                        // begin_frame already froze the previous picture.
                        crate::node::release_late_closing(self.frames_of(), self.frame());
                    }
                    crate::node::publish_feedback(self);
                    iced_animate::set_scale_factor(self.scale_factor);
                    iced_animate::settle::set_quads_snap(
                        TextureRenderer::backend(self) == Backend::Wgpu,
                    );
                }
                self.reset_drawing(new_bounds);
            }

            fn allocate_image(
                &mut self,
                handle: &image::Handle,
                callback: impl FnOnce(Result<image::Allocation, image::Error>) + Send + 'static,
            ) {
                self.inner.allocate_image(handle, callback);
            }
        }

        impl text::Renderer for $name {
            type Font = <$inner as text::Renderer>::Font;
            type Paragraph = <$inner as text::Renderer>::Paragraph;
            type Editor = <$inner as text::Renderer>::Editor;

            const ICON_FONT: Font = <$inner as text::Renderer>::ICON_FONT;
            const CHECKMARK_ICON: char = <$inner as text::Renderer>::CHECKMARK_ICON;
            const ARROW_DOWN_ICON: char = <$inner as text::Renderer>::ARROW_DOWN_ICON;
            const SCROLL_UP_ICON: char = <$inner as text::Renderer>::SCROLL_UP_ICON;
            const SCROLL_DOWN_ICON: char = <$inner as text::Renderer>::SCROLL_DOWN_ICON;
            const SCROLL_LEFT_ICON: char = <$inner as text::Renderer>::SCROLL_LEFT_ICON;
            const SCROLL_RIGHT_ICON: char = <$inner as text::Renderer>::SCROLL_RIGHT_ICON;
            const ICED_LOGO: char = <$inner as text::Renderer>::ICED_LOGO;

            fn default_font(&self) -> Self::Font {
                self.inner.default_font()
            }

            fn default_size(&self) -> Pixels {
                self.inner.default_size()
            }

            fn fill_paragraph(
                &mut self,
                paragraph: &Self::Paragraph,
                position: Point,
                color: Color,
                clip_bounds: Rectangle,
            ) {
                crate::discovery::count_text_draw();
                if self.keep(|| {
                    crate::display_list::Command::Paragraph(
                        paragraph.clone(),
                        position,
                        color,
                        clip_bounds,
                    )
                }) {
                    return;
                }
                if self.draws() {
                    self.drawing_for(NativePaint::Stock)
                        .fill_paragraph(paragraph, position, color, clip_bounds);
                }
            }

            fn fill_editor(
                &mut self,
                editor: &Self::Editor,
                position: Point,
                color: Color,
                clip_bounds: Rectangle,
            ) {
                crate::discovery::count_text_draw();
                // An editor's buffer cannot be kept: see `display_list`.
                if self.unkeepable() {
                    return;
                }
                if self.draws() {
                    self.drawing_for(NativePaint::Stock)
                        .fill_editor(editor, position, color, clip_bounds);
                }
            }

            fn fill_text(
                &mut self,
                text: text::Text<String, Self::Font>,
                position: Point,
                color: Color,
                clip_bounds: Rectangle,
            ) {
                crate::discovery::count_text_draw();
                let text = match self.capture.last_mut() {
                    Some(list) if self.primitives.last().copied().unwrap_or(true) => {
                        list.commands.push(crate::display_list::Command::Text(
                            text,
                            position,
                            color,
                            clip_bounds,
                        ));
                        return;
                    }
                    _ => text,
                };
                if self.draws() {
                    self.drawing_for(NativePaint::Stock).fill_text(text, position, color, clip_bounds);
                }
            }
        }

        impl iced_graphics::text::Renderer for $name {
            fn fill_raw(&mut self, raw: iced_graphics::text::Raw) {
                let raw = match self.capture.last_mut() {
                    Some(list) if self.primitives.last().copied().unwrap_or(true) => {
                        list.commands.push(crate::display_list::Command::Raw(raw));
                        return;
                    }
                    _ => raw,
                };
                if self.draws() {
                    self.drawing_for(NativePaint::Stock).fill_raw(raw);
                }
            }
        }

        impl mesh::Renderer for $name {
            fn draw_mesh(&mut self, mesh: mesh::Mesh) {
                let mesh = match self.capture.last_mut() {
                    Some(list) if self.primitives.last().copied().unwrap_or(true) => {
                        list.commands.push(crate::display_list::Command::Mesh(mesh));
                        return;
                    }
                    _ => mesh,
                };
                if self.draws() {
                    self.drawing_for(NativePaint::Stock).draw_mesh(mesh);
                }
            }

            fn draw_mesh_cache(&mut self, cache: mesh::Cache) {
                let cache = match self.capture.last_mut() {
                    Some(list) if self.primitives.last().copied().unwrap_or(true) => {
                        list.commands
                            .push(crate::display_list::Command::MeshCache(cache));
                        return;
                    }
                    _ => cache,
                };
                if self.draws() {
                    self.drawing_for(NativePaint::Stock).draw_mesh_cache(cache);
                }
            }
        }

        #[cfg(feature = "svg")]
        impl iced_core::svg::Renderer for $name {
            fn measure_svg(&self, handle: &iced_core::svg::Handle) -> Size<u32> {
                self.inner.measure_svg(handle)
            }

            fn draw_svg(&mut self, svg: iced_core::Svg, bounds: Rectangle, clip_bounds: Rectangle) {
                let svg = match self.capture.last_mut() {
                    Some(list) if self.primitives.last().copied().unwrap_or(true) => {
                        list.commands.push(crate::display_list::Command::Svg(
                            svg,
                            bounds,
                            clip_bounds,
                        ));
                        return;
                    }
                    _ => svg,
                };
                if self.draws() {
                    self.drawing_for(NativePaint::Stock).draw_svg(svg, bounds, clip_bounds);
                }
            }
        }

        #[cfg(feature = "canvas")]
        impl iced_graphics::geometry::Renderer for $name {
            type Geometry = <$inner as iced_graphics::geometry::Renderer>::Geometry;
            type Frame = <$inner as iced_graphics::geometry::Renderer>::Frame;

            fn new_frame(&self, bounds: Rectangle) -> Self::Frame {
                self.inner.new_frame(bounds)
            }

            fn draw_geometry(&mut self, geometry: Self::Geometry) {
                // A canvas's geometry cannot be kept: see `display_list`.
                if self.unkeepable() {
                    return;
                }
                if self.draws() {
                    self.drawing_for(NativePaint::Stock).draw_geometry(geometry);
                }
            }
        }

        impl Headless for $name {
            async fn new(
                default_font: Font,
                default_text_size: Pixels,
                backend: Option<&str>,
            ) -> Option<Self> {
                Self::headless_new(default_font, default_text_size, backend).await
            }

            fn name(&self) -> String {
                Headless::name(&self.inner)
            }

            /// Ends the frame (exactly once: a frame boundary) and captures
            /// it, as [`TextureRenderer::screenshot_frame`] does, but for a
            /// target this trait cannot refuse.
            ///
            /// A frame drawn for another target — begun for another
            /// (see [`TextureRenderer::begin_frame`]), or not begun and
            /// drawn at another scale — is never captured: the mismatch is
            /// logged, counted (`testing::frame_mismatches`) and answered
            /// with an empty image, and the renderer adopts `scale_factor`
            /// for the next frame. Use
            /// [`TextureRenderer::screenshot_frame`] to get the error.
            fn screenshot(
                &mut self,
                size: Size<u32>,
                scale_factor: f32,
                background_color: Color,
            ) -> Vec<u8> {
                let finished = self.finish_frame(size, scale_factor);
                match finished {
                    Ok(()) | Err(crate::FrameError::InvalidScale(_)) => {
                        self.capture_and_advance(size, scale_factor, background_color)
                    }
                    Err(error) => {
                        frame_mismatch(&error);
                        Vec::new()
                    }
                }
            }
        }
    };
}

/// `image::Renderer` is delegated separately from [`half!`]: the software
/// half always has it (this crate enables `iced_tiny_skia/image` itself and
/// composites through it), the wgpu half only under the `image` feature, as
/// `iced_wgpu` gates its own impl on it.
#[cfg(any(feature = "tiny-skia", feature = "image"))]
macro_rules! image_renderer {
    ($name:ident) => {
        impl $name {
            /// Draws a kept image again; see [`TextureRenderer::replay`].
            fn replay_image(
                &mut self,
                image: image::Image<image::Handle>,
                bounds: Rectangle,
                clip: Rectangle,
            ) {
                image::Renderer::draw_image(self, image, bounds, clip);
            }
        }

        impl image::Renderer for $name {
            type Handle = image::Handle;

            fn load_image(&self, handle: &Self::Handle) -> Result<image::Allocation, image::Error> {
                self.inner.load_image(handle)
            }

            fn measure_image(&self, handle: &Self::Handle) -> Option<Size<u32>> {
                self.inner.measure_image(handle)
            }

            fn draw_image(
                &mut self,
                image: image::Image<Self::Handle>,
                bounds: Rectangle,
                clip_bounds: Rectangle,
            ) {
                let image = match self.capture.last_mut() {
                    Some(list) if self.primitives.last().copied().unwrap_or(true) => {
                        list.commands.push(crate::display_list::Command::Image(
                            image,
                            bounds,
                            clip_bounds,
                        ));
                        return;
                    }
                    _ => image,
                };
                if self.draws() {
                    // Loaded now: iced_wgpu otherwise uploads a large raster
                    // on a later frame (measured: a 1024² image first shows
                    // on the third frame), and a texture recorded before
                    // then would keep the image out until its next record.
                    let _ = self.inner.load_image(&image.handle);
                    self.drawing_for(NativePaint::Stock)
                        .draw_image(image, bounds, clip_bounds);
                }
            }
        }
    };
}

#[cfg(feature = "wgpu")]
half!(
    WgpuRenderer,
    iced_wgpu::Renderer,
    WgpuCacheStore,
    wgpu_segments
);
#[cfg(all(feature = "wgpu", feature = "image"))]
image_renderer!(WgpuRenderer);
/// Without `image` the wgpu half draws no images, so it never kept one.
#[cfg(all(feature = "wgpu", not(feature = "image")))]
impl WgpuRenderer {
    #[allow(clippy::unused_self, clippy::needless_pass_by_value)]
    fn replay_image(&mut self, _: image::Image<image::Handle>, _: Rectangle, _: Rectangle) {}
}
#[cfg(feature = "tiny-skia")]
half!(
    TinySkiaRenderer,
    TapeRenderer,
    TinySkiaCacheStore,
    soft_segments
);
#[cfg(feature = "tiny-skia")]
image_renderer!(TinySkiaRenderer);

// The path widget's perspective path draws meshes: the wgpu half does, the
// software half (like `iced_tiny_skia` itself) does not.
#[cfg(all(feature = "canvas", feature = "wgpu"))]
impl iced_animate::widget::MeshSupport for WgpuRenderer {
    fn draws_meshes(&self) -> bool {
        true
    }
}

#[cfg(all(feature = "canvas", feature = "tiny-skia"))]
impl iced_animate::widget::MeshSupport for TinySkiaRenderer {
    fn draws_meshes(&self) -> bool {
        false
    }
}

#[cfg(feature = "wgpu")]
impl WgpuRenderer {
    /// [`TextureRenderer::draw_context`] on wgpu: see `context_gpu.rs`.
    #[allow(
        clippy::too_many_lines,
        reason = "source validation, retained read setup and primitive enqueue form one ordered draw"
    )]
    fn draw_context_gpu(&mut self, planes: &[crate::ContextPlane], clip: Rectangle) {
        use iced_wgpu::primitive::Renderer as _;

        if !self.draws() || !crate::geometry::is_finite(clip) || !self.bounded() {
            return;
        }
        let current = self.transformations.current();
        let to_device =
            Affine::with_scale(self.scale_factor, self.scale_factor) * Affine::from(current);
        let Some(shown) = self
            .shown_device()
            .and_then(|shown| to_device.bounds_of(clip).intersection(&shown))
        else {
            return;
        };
        let mut planes = planes.to_vec();
        let trace_reader_stage = std::env::var_os("LUMINATE_TRACE_READER_STAGE").is_some()
            && planes.iter().any(|plane| plane.snapshot.is_some());
        if trace_reader_stage {
            eprintln!(
                "reader stage: enter planes={} shown={shown:?}",
                planes.len()
            );
            for (index, plane) in planes.iter().take(4).enumerate() {
                eprintln!(
                    "reader metadata: plane={index} cache={:?} bounds={:?} layer={:?} content={:?} transform={:?} target={:?} window={:?} grid={:?} sample_read={:?} owner={:?}",
                    plane.cache.id(),
                    plane.bounds,
                    plane.layer(),
                    plane.content,
                    plane.transform.flatten().to_array(),
                    to_device.to_array(),
                    plane.window,
                    plane.sample_grid,
                    plane.sample_read,
                    plane
                        .snapshot
                        .as_ref()
                        .map(|sampling| (sampling.pixels.content_version, &sampling.pixels.grid))
                );
            }
        }
        if std::env::var_os("LUMINATE_TRACE_READER_SOURCE").is_some() {
            for plane in planes.iter().take(4) {
                let Some(sampling) = plane.snapshot.as_ref() else {
                    continue;
                };
                if sampling.pixels.level0.len() != 1 {
                    continue;
                }
                let Some((size, _, bytes)) =
                    self.store.transfer_bytes(sampling.pixels.level0[0].id())
                else {
                    continue;
                };
                let mut occupied = [size.width, size.height, 0, 0];
                let mut red = [size.width, size.height, 0, 0];
                for (index, pixel) in bytes.as_chunks::<4>().0.iter().enumerate() {
                    let x = index as u32 % size.width;
                    let y = index as u32 / size.width;
                    if pixel[3] > 0 {
                        occupied = [
                            occupied[0].min(x),
                            occupied[1].min(y),
                            occupied[2].max(x + 1),
                            occupied[3].max(y + 1),
                        ];
                    }
                    if pixel[0] > 200 && pixel[1] < 30 && pixel[2] < 30 && pixel[3] > 0 {
                        red = [
                            red[0].min(x),
                            red[1].min(y),
                            red[2].max(x + 1),
                            red[3].max(y + 1),
                        ];
                    }
                }
                eprintln!(
                    "reader native source diagnostic: owner={} size={size:?} occupied={occupied:?} red={red:?}",
                    sampling.pixels.content_version
                );
            }
        }
        let mut area_rasters = Vec::<(
            crate::ReaderSampling,
            crate::read::ReadMap,
            FilterQuality,
            u64,
            Option<crate::warp::SampleWarp>,
            crate::context::SnapshotArea,
        )>::new();
        for plane in &mut planes {
            let Some(sampling) = plane.snapshot.clone() else {
                continue;
            };
            let Some((_, texture_size)) = self.store.read_view_and_size(plane.cache.id()) else {
                return;
            };
            let Some(read) = crate::sampling::WindowRead::new(plane, to_device, texture_size)
                .map(|read| read.read)
            else {
                return;
            };
            let projected = (iced_animate::transform::Homography::from(to_device)
                * plane.transform.flatten())
            .bounds_of(plane.layer());
            let Some(raster) = projected
                .intersection(&shown)
                .map(whole_pixels)
                .filter(|raster| raster.width >= 1.0 && raster.height >= 1.0)
            else {
                continue;
            };
            let origin = (raster.x as i32, raster.y as i32);
            let size = Size::new(raster.width as u32, raster.height as u32);
            if let Some((_, _, _, _, _, area)) =
                area_rasters
                    .iter()
                    .find(|(owner, map, quality, family, warp, area)| {
                        *owner == sampling
                            && *map == read
                            && *quality == plane.filter
                            && *family == plane.sample_family
                            && *warp == plane.warp
                            && area.origin == origin
                            && area.size == size
                    })
            {
                plane.snapshot_area = Some(area.clone());
                continue;
            }
            let mapping = if plane.warp.is_some() {
                let Some(params) =
                    crate::context_gpu::canonical_role_params(plane, to_device, texture_size)
                else {
                    return;
                };
                params.footprint_mapping()
            } else {
                bytemuck::Zeroable::zeroed()
            };
            let key = crate::snapshot_mip::RasterKey {
                store: self.store.area_identity(),
                geometry: crate::snapshot_footprint_gpu::Key {
                    read,
                    mapping,
                    origin,
                    size,
                },
                source_clip: sampling.source_clip,
                quality: plane.filter,
                family: plane.sample_family,
            };
            let Some(stored) =
                self.store
                    .prepare_snapshot_result(&sampling, key, plane.warp.is_some())
            else {
                return;
            };
            let has_area_samples = stored.has_area_samples();
            let target = TextureCache::new();
            if !self.store.store_snapshot_area(&target, size, stored) {
                return;
            }
            if sampling.filtered && has_area_samples {
                crate::diagnostics::add(|local| &local.final_reader_footprint_samples, 1);
            }
            let area = crate::context::SnapshotArea {
                cache: target,
                origin,
                size,
            };
            area_rasters.push((
                sampling,
                read,
                plane.filter,
                plane.sample_family,
                plane.warp,
                area.clone(),
            ));
            plane.snapshot_area = Some(area);
        }
        let views = planes
            .iter()
            .map(|plane| self.store.read_view_and_size(plane.cache.id()))
            .collect();
        if trace_reader_stage {
            eprintln!(
                "reader stage: area preparation complete unique={}",
                area_rasters.len()
            );
        }
        let areas = planes
            .iter()
            .map(|plane| {
                let area = plane.snapshot_area.as_ref()?;
                let (read, size) = self.store.read_view_and_size(area.cache.id())?;
                (size == area.size).then_some((read, area.origin))
            })
            .collect();
        let shaded = crate::context_gpu::ContextPrimitive::shading_reads(&planes, to_device, views);
        let textured: Vec<bool> = shaded.iter().map(Option::is_some).collect();
        // Only what the target shows: see `bounded`. Finish pass GPUK: the
        // certified plan, kept at rest (`context/gpu_plan.rs`).
        let Some(prepared) = crate::context::prepare_gpu(
            &self.store.geometry_plans,
            &planes,
            &textured,
            to_device,
            shown,
        ) else {
            return;
        };
        if trace_reader_stage {
            eprintln!("reader stage: context geometry complete");
        }
        let primitive = crate::context_gpu::ContextPrimitive::new(&prepared, shaded)
            .with_snapshot_areas(areas)
            .in_grid(self.grid);
        let Some(back) = to_device.inverse() else {
            return;
        };
        // D69: a viewport wgpu accepts (see `viewport_safe`).
        let drawn = back.bounds_of(viewport_safe(
            prepared.device,
            self.store.gpu().max_texture_dimension,
        ));
        if !crate::geometry::is_finite(drawn) {
            return;
        }
        note_primitive(prepared.device);
        self.seal_gpu_segment();
        self.with_layer(clip, |renderer| {
            renderer.drawing().draw_primitive(drawn, primitive);
        });
        self.seal_gpu_segment();
    }

    /// D93: stores the open run, if any, as one evaluation.
    fn flush_run(&mut self) {
        // Stored under the layers and transformations opened since but not
        // yet handed to the backend (`before_openings`).
        self.before_openings(|renderer| {
            if let Some(mut run) = renderer.run.take(
                Affine::from(renderer.transformations.current()),
                renderer.root.clone(),
            ) {
                // Its elements were accepted while drawing; a boundary met
                // inside a scope that draws nothing (a measuring walk, say)
                // still stores them (finish pass RUNSON: glass_reach G5, the
                // source vanished).
                renderer.primitives.push(true);
                let to_device = Affine::with_scale(renderer.scale_factor, renderer.scale_factor)
                    * Affine::from(renderer.transformations.current());
                let authored_scope = renderer.run.take_scope(&run);
                if run.elements.iter().any(|e| e.plane.glass.is_some()) {
                    renderer.store.mark_reader();
                    renderer.enqueue_gpu_glass_in_scope(run, to_device, authored_scope);
                    let _ = renderer.primitives.pop();
                    return;
                }
                match crate::glass_graph::resolve_run(renderer, &mut run, to_device) {
                    Ok(_) => {
                        if let Some(planes) = run.planes() {
                            renderer.draw_context_gpu(&planes, run.clip);
                        }
                    }
                    Err(error) => log::error!("composition run not drawn: {error}"),
                }
                let _ = renderer.primitives.pop();
            }
        });
    }
}

#[cfg(feature = "wgpu")]
impl WgpuRenderer {
    fn note_stock_access(&mut self) {
        self.wgpu_segments.stock_clean = false;
    }

    fn note_stock_scope(&mut self, owner: Option<crate::runs::ScopeOccurrence>, replayable: bool) {
        self.wgpu_segments.stock_scope.note(owner, replayable);
    }

    fn trace_stock_quad(&self, quad: &renderer::Quad, background: &Background) {
        if std::env::var_os("LUMINATE_TRACE_GPU_PREFIX").is_some() {
            eprintln!(
                "GPU prefix stock quad root={:?} recording={} bounds={:?} quad={quad:?} background={background:?} transform={:?} clips={:?}",
                self.root.id(),
                self.target.is_some(),
                self.viewport,
                self.transformations.current(),
                self.clips,
            );
        }
    }

    #[cfg(test)]
    pub(crate) fn inner_mut(&mut self) -> &mut iced_wgpu::Renderer {
        self.note_stock_access();
        self.wgpu_segments.stock_scope.note(None, false);
        &mut self.inner
    }

    /// Mirrors `iced_wgpu`'s headless renderer, but keeps the device so
    /// caches record and composite exactly as in a window.
    async fn headless_new(
        default_font: Font,
        default_text_size: Pixels,
        backend: Option<&str>,
    ) -> Option<Self> {
        use crate::compositor::{ProbeLock, headless_format, instance_flags, request_gpu};

        if backend.is_some_and(|backend| backend != "wgpu") {
            return None;
        }
        // A share of the cross-process device budget, before the probe lock
        // (a wait for it must not stall this process's other probes); the
        // store keeps it while the device lives.
        let permit = crate::gpu_permit::for_headless()?;
        // One probe at a time in the process: see `ProbeLock`.
        let _probe = ProbeLock::acquire();

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            flags: instance_flags(),
            ..wgpu::InstanceDescriptor::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .ok()?;

        let gpu = request_gpu(
            &adapter,
            headless_format(),
            Some(iced_graphics::Antialiasing::MSAAx4),
            iced_graphics::Shell::headless(),
            "iced_texture_cache [headless]",
        )
        .await
        .ok()?;

        let store =
            Arc::new(WgpuCacheStore::new(gpu, default_font, default_text_size).holding(permit));
        Some(Self::new(store.new_window_renderer(), store, 1.0))
    }

    /// Advances this top-level window's private cache/snapshot clock. The
    /// compositor's store is only a factory after D27 namespace isolation.
    pub(crate) fn store_frame_boundary(&self) {
        self.store.begin_frame();
    }

    /// A second top-level window namespace on this headless renderer's
    /// device/domain. The caller must keep `self` alive: it owns the GPU
    /// budget permit while the sibling holds cloned device handles.
    #[cfg(test)]
    pub(crate) fn sibling_window_for_tests(&self) -> Self {
        let store = Arc::new(self.store.fork_window());
        Self::new(store.new_window_renderer(), store, 1.0)
    }

    #[cfg(test)]
    pub(crate) fn stored_texture_bytes(
        &self,
        id: crate::TextureCacheId,
    ) -> Option<(Size<u32>, Vec<u8>)> {
        self.store.texture_bytes(id)
    }
}

#[cfg(feature = "wgpu")]
impl compositor::Default for WgpuRenderer {
    type Compositor = crate::compositor::WgpuCompositor;
}

#[cfg(feature = "wgpu")]
impl iced_animate::DeviceGrid for WgpuRenderer {
    fn device_scale(&self) -> Option<f32> {
        Some(self.scale_factor)
    }
}

#[cfg(feature = "wgpu")]
impl TextureRenderer for WgpuRenderer {
    fn backend(&self) -> Backend {
        Backend::Wgpu
    }

    fn begin_authored_root(&mut self, scope: crate::TextureCacheId) -> bool {
        self.enter_authored_root(scope)
    }

    fn end_authored_root(&mut self) {
        self.leave_authored_root();
    }

    fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    fn begin_frame(&mut self, target: crate::FrameTarget) -> Result<(), crate::FrameError> {
        self.begin(target)
    }

    fn screenshot_frame(
        &mut self,
        target: crate::FrameTarget,
        background: Color,
    ) -> Result<Vec<u8>, crate::FrameError> {
        self.capture_frame(target, background)
    }

    fn filter_quality(&self) -> FilterQuality {
        crate::filter::filter_quality().unwrap_or(self.store.gpu().filter_quality)
    }

    fn record(
        &mut self,
        cache: &TextureCache,
        size: Size<u32>,
        scale_factor: f32,
        f: impl FnOnce(&mut Self),
    ) -> Record {
        self.record_in_grid(cache, size, scale_factor, (0, 0), f)
    }

    fn record_in_grid(
        &mut self,
        cache: &TextureCache,
        size: Size<u32>,
        scale_factor: f32,
        grid: (i32, i32),
        f: impl FnOnce(&mut Self),
    ) -> Record {
        // A texture the open run reads, recorded again: the run is stored
        // first, with what it read; so it is when a texture it shows was
        // invalidated since (a nested record may record it again). Any
        // other record leaves it open.
        if self.run.reads(cache.id()) || self.run.stale() {
            self.flush_run();
        }
        // A simulated device limit refuses what the device would.
        if past_simulated_limit(size) {
            return Record::Uncacheable;
        }
        let store = Arc::clone(&self.store);
        let frames = self.frames_of();
        // Glass inside is recorded again once what it read changes (G5).
        let _running = crate::node::glass_recording(&*store, frames, cache, scale_factor, grid);

        store.record(cache, size, scale_factor, |inner, viewport| {
            let mut nested = Self::new(inner, Arc::clone(&store), scale_factor);
            nested.target = Some(RecordingTarget::gpu(cache, size));
            nested.root = cache.clone();
            nested.reset(Rectangle::with_size(viewport.logical_size()));
            nested.enter_grid(grid);
            // A layer inside is baked into this texture, unless it is the
            // recording layer's own content, which says otherwise inside `f`.
            crate::layer_context::with_frame(crate::layer_context::Frame::Barrier, || {
                crate::node::glass_collecting(frames, cache, scale_factor, grid, || {
                    f(&mut nested);
                });
            });
            nested.leave_grid();
            nested.flush_run();
            nested
        })
    }

    fn with_primitives(&mut self, enabled: bool, f: impl FnOnce(&mut Self)) {
        self.primitives.push(enabled);
        f(self);
        let _ = self.primitives.pop();
    }

    fn capture(&mut self, f: impl FnOnce(&mut Self)) -> crate::DisplayList {
        // What is kept is drawn when replayed, whatever is dropped around
        // the capture now.
        self.capture.push(crate::display_list::Captured::default());
        self.primitives.push(true);
        f(self);
        let _ = self.primitives.pop();
        let captured = self.capture.pop().unwrap_or_default();
        captured.finish(self.backend())
    }

    fn replay(&mut self, list: &crate::DisplayList) -> bool {
        // Drawn again from the list: no widget drew text.
        crate::discovery::replaying(|| replay_half!(self, list))
    }

    fn reduce(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
        gate: Option<&TextureCache>,
    ) -> bool {
        self.store
            .reduce(source, target, levels, offset, size, scale_factor, gate)
    }

    fn filter_texture(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        job: &crate::effect::FilterJob,
    ) -> bool {
        self.store.filter(source, target, job)
    }

    fn note_window(&mut self, cache: &TextureCache, window: Option<[f32; 4]>) {
        self.store.note_window(cache, window);
    }

    fn recording(&self) -> Option<(crate::TextureCacheId, Size<u32>)> {
        self.target
            .as_ref()
            .map(|target| (target.cache, target.size))
    }

    fn recording_grid(&self) -> (i32, i32) {
        grid_of(self.grid)
    }

    fn placement_of(&self, cache: crate::TextureCacheId) -> Option<Homography> {
        self.store.placement_of(cache)
    }

    fn records_precede(&self, epoch: u64) -> bool {
        self.store.records_precede(epoch)
    }

    fn recorded_of(&self, cache: &TextureCache) -> Option<(Size<u32>, f32)> {
        self.store.recorded_of(cache.id())
    }

    fn reader_derived(&self, cache: &TextureCache) -> bool {
        self.store.reader_derived(cache)
    }

    fn mark_reader_recording(&self) {
        self.store.mark_reader();
    }

    fn inherit_reader_provenance(&self, source: &TextureCache, target: &TextureCache) {
        self.store.inherit_reader_provenance(source, target);
    }

    fn reader_sampling(&self, cache: &TextureCache) -> Option<crate::ReaderSampling> {
        self.store.reader_sampling(cache)
    }

    fn note_placed(&mut self, cache: &TextureCache, bounds: Rectangle, transform: Transform) {
        if let Some(placed) =
            Placed::new(&self.transformations, self.scale_factor, transform, bounds)
        {
            self.store.note_placed(
                cache.id(),
                bounds,
                own_logical(self.grid, self.scale_factor, placed.to_root),
            );
        }
    }

    fn hash_area(&mut self, source: &TextureCache, slot: &TextureCache) -> Option<bool> {
        self.store.hash_area(source, slot)
    }

    fn compare_textures(&mut self, a: &TextureCache, b: &TextureCache, tag: u64) -> Option<bool> {
        self.store.compare(a, b, tag)
    }

    fn take_changes(&mut self) -> Vec<(u64, bool)> {
        self.store.take_changes()
    }

    fn fits(&self, size: Size<u32>) -> bool {
        self.store.fits(size) && !tiles_forced(size) && !past_simulated_limit(size)
    }

    fn set_evictable(&mut self, cache: &TextureCache, evictable: bool) {
        self.store.set_evictable(cache.id(), evictable);
    }

    fn holds(&self, cache: &TextureCache) -> bool {
        self.store.holds(cache.id())
    }

    fn with_stacking_layer(&mut self, bounds: Rectangle, f: impl FnOnce(&mut Self)) {
        self.mark_stacking();
        renderer::Renderer::with_layer(self, bounds, f);
    }

    fn frame(&self) -> u64 {
        self.store.frame()
    }

    fn frames_of(&self) -> usize {
        self.store.snapshots().id()
    }

    fn transformation(&self) -> Transformation {
        self.transformations.current()
    }

    fn clip_depth(&self) -> usize {
        self.clips.len()
    }

    fn clip_since(&self, depth: usize) -> Option<Rectangle> {
        clip_since(&self.clips, depth)
    }

    fn raw_clips_since(&self, depth: usize) -> bool {
        raw_clips_since(&self.clips, depth)
    }

    fn with_reported_layer(
        &mut self,
        bounds: Rectangle,
        semantic: Rectangle,
        f: impl FnOnce(&mut Self),
    ) {
        self.mark_reported(semantic);
        renderer::Renderer::with_layer(self, bounds, f);
    }

    fn draw_context(&mut self, planes: &[crate::ContextPlane], clip: Rectangle) {
        if self.keep(|| crate::display_list::Command::Context(planes.to_vec(), clip)) {
            return;
        }
        if !self.draws() || !self.bounded() {
            return;
        }
        // A4: one block of the open run (its planes ordered by depth inside
        // it, by painting order against the run's other blocks). Pieces in
        // drawing order (a context with glass) stay a run of their own.
        if crate::runs::enabled() && planes.iter().all(|p| p.piece.is_none()) {
            let block = self.run.next_block();
            for plane in planes {
                let plane = plane.for_draw(self.root.id());
                self.push_run_element(crate::runs::RunElement { plane, block }, clip);
            }
            return;
        }
        self.flush_run();
        self.draw_context_gpu(planes, clip);
    }

    fn next_block(&mut self) -> u32 {
        self.run.next_block()
    }

    fn push_run_element(&mut self, element: crate::runs::RunElement, clip: Rectangle) {
        if self.draws()
            && let Some(clip) = self.run_clip(clip, false)
        {
            self.run
                .push(element, clip, Affine::from(self.transformations.current()));
        }
    }

    fn end_run(&mut self) {
        self.flush_run();
    }

    fn note_flattened(&mut self, cache: &TextureCache, surface: Option<&TextureCache>) -> bool {
        self.store
            .note_flattened(cache.id(), surface.map(TextureCache::id))
    }

    #[allow(clippy::too_many_lines)] // the software composite, read top to bottom
    fn draw_cached(
        &mut self,
        cache: &TextureCache,
        bounds: Rectangle,
        content: Rectangle,
        clip: Rectangle,
        composite: Composite,
    ) {
        use iced_wgpu::primitive::Renderer as _;
        let mut composite = composite;
        if self.keep(|| {
            crate::display_list::Command::Cached(
                cache.clone(),
                bounds,
                content,
                clip,
                composite.clone(),
            )
        }) {
            return;
        }
        if !self.draws() || !self.bounded() {
            return;
        }
        if composite.snapshot.is_none()
            && composite.owned.is_none()
            && self.store.reader_derived(cache)
        {
            composite.snapshot = self.store.reader_sampling(cache);
        }
        if self.recording().is_none() {
            // D107: a composite drawn onto the frame, for the tests' model.
            crate::testing::log_composite(
                cache.id(),
                bounds,
                content,
                clip,
                &composite,
                Homography::from(self.transformation()),
                self.scale_factor(),
            );
        }

        let Some(opacity) = normalize_opacity(composite.opacity) else {
            return;
        };
        // Nothing non-finite reaches a backend: a NaN clip would pass
        // `Rectangle::intersection`, whose `f32::max` drops it.
        if !crate::geometry::is_finite(clip) {
            return;
        }
        // A tile of a warped layer is drawn over the whole layer's quad: the
        // warp moves what it shows anywhere in it, and the tile keeps the
        // pixels that come from its own part.
        let quad = match composite.owned {
            Some((_, whole, _)) if composite.warp.is_live() => whole,
            _ => bounds,
        };
        let Some(placed) = Placed::new(
            &self.transformations,
            self.scale_factor,
            composite.transform,
            quad,
        )
        .map(|placed| {
            placed.cut_as(
                composite.owned,
                &self.transformations,
                self.scale_factor,
                composite.transform,
            )
        }) else {
            return;
        };
        let Some((mut view, texture_size)) = self.store.view_and_size(cache.id()) else {
            return;
        };
        self.store.note_composited(
            cache.id(),
            bounds,
            own_logical(self.grid, self.scale_factor, placed.to_root),
        );
        // D93: the warp is part of the canonical source sample. Its colour
        // stays in the open run until the existing semantic store.
        let large_cut = composite
            .cut
            .as_ref()
            .is_some_and(|cut| cut.rects().len() > crate::geometry::Cut::INLINE_RECTS);
        if crate::runs::enabled() || (large_cut && !composite.warp.is_live()) {
            let Some(clip) = self.run_clip(clip, composite.viewport_clip) else {
                return;
            };
            let transform = composite.transform.to_matrix();
            let block = self.run.next_block();
            for plane in
                crate::runs::planes_of(cache, bounds, content, &composite, transform, opacity)
            {
                self.run.push(
                    crate::runs::RunElement { plane, block },
                    clip,
                    Affine::from(self.transformations.current()),
                );
            }
            return;
        }
        self.flush_run();

        // Snapshot reads share the mixed D43/R2-F sampler even with run
        // accumulation disabled; ordinary cached layers retain this path.
        if composite.snapshot.is_some() {
            let planes = crate::runs::planes_of(
                cache,
                bounds,
                content,
                &composite,
                composite.transform.to_matrix(),
                opacity,
            );
            self.draw_context_gpu(&planes, clip);
            return;
        }

        // At rest the texture is cut to the content's own corners, measured
        // on the content inside the padding. The warp is defined on the same
        // content, and its own mask rounds those corners in real pixels.
        // A tile is drawn as the whole layer is, through the layer's own
        // rectangle — the same projection, frame and mask, so the same
        // arithmetic for every tile and for the layer in one texture — and
        // reads its own texture through where that lies in the layer's grid.
        let layer = composite.owned.map_or(bounds, |(_, whole, _)| whole);
        let inside = crate::geometry::content_shape(layer, content);
        // The genie measures the content in device pixels. Under a stretch
        // or a skew the two axes differ, and the narrower scale is kept.
        // The rectangle's own mask needs no such compromise: it ramps along
        // its distance's direction through `Mask::from_device`.
        let (across_x, across_y) = crate::geometry::edge_scale(placed.local_affine());
        let ramp = across_x.min(across_y);
        let warp_frame = if composite.warp.is_live() {
            composite.warp_frame(content)
        } else {
            content
        };
        let frame = crate::composite::Frame::new(layer, warp_frame, composite.corners, ramp);
        // Luminate's own clip, in device pixels: the primitive covers only
        // what it lets through, and the shader ramps its edges.
        let Some((clip_planes, clip_bounds)) =
            device_clip(&self.transformations, self.scale_factor, composite.clip)
        else {
            return;
        };
        let Some(placed_device) = placed.device.intersection(&clip_bounds) else {
            return;
        };

        // Only what the target shows: see `bounded`.
        let Some((device, drawn)) = self.shown_device().and_then(|shown| {
            visible(
                &self.transformations,
                self.scale_factor,
                placed_device,
                clip,
                shown,
                self.store.gpu().max_texture_dimension,
            )
        }) else {
            return;
        };
        let projection =
            crate::composite::Projection::new(placed.to_local, layer, device, placed.w_limit);
        let mask = crate::composite::Mask {
            // The projection's cut already ends the composite.
            w_limit: 0.0,
            corners: composite.corners,
            size: inside.size(),
            // Through the texture's uv, stretched over its bounds, and from
            // the padded origin to the content's.
            to_shape: Homography::from(
                Affine::with_translation(iced_core::Vector::new(-inside.x, -inside.y))
                    * Affine::with_scale(layer.width, layer.height),
            ) * projection.homography(),
            from_device: placed.local_affine(),
            // Cut to the content as glass is to its pane
            // (`Composite::to_content`).
            edges: composite.to_content,
        };
        // `Snap` reads the nearest texel under any map (D45, D54): see
        // `resample::Kernel::for_filter`.
        let filter = composite.quality;

        // D44 R2-F: a uniformly minifying version-owned snapshot is first
        // integrated from its complete native mip windows into this exact
        // device raster. The final composite keeps the authored projection,
        // mask, opacity and source-part ownership, but reads the prepared
        // raster by an exact device-pixel copy. Mixed point/minified rasters
        // remain on the established sampler until the streamed D43 half is
        // attached.
        let texels = composite.owned.map_or(
            (texture_size.width as f32, texture_size.height as f32),
            |(_, whole, scale)| (whole.width * scale, whole.height * scale),
        );
        let mut read = (!composite.warp.is_live())
            .then(|| crate::read::ReadMap::new(placed.to_device, layer, texels))
            .flatten();
        let mut owned =
            composite
                .owned
                .map_or(crate::composite::EVERYTHING, |(owned, whole, scale)| {
                    // Finite: an open end of a part (far past the layer's
                    // edge, `node::open_edge`) of a layer narrower than a
                    // unit is far past every point drawn either way.
                    let along = |edge: f32, origin: f32, length: f32| {
                        ((edge - origin) / length).clamp(-1e6, 1e6)
                    };
                    let uv = |[left, top, right, bottom]: [f32; 4]| {
                        [
                            along(left, whole.x, whole.width),
                            along(top, whole.y, whole.height),
                            along(right, whole.x, whole.width),
                            along(bottom, whole.y, whole.height),
                        ]
                    };
                    [
                        uv(owned),
                        crate::geometry::tile_window(bounds, whole, scale),
                    ]
                });
        if let (Some(sampling), Some(source_read)) = (composite.snapshot.clone(), read) {
            let global_origin = (
                (device.x + self.grid.x) as i32,
                (device.y + self.grid.y) as i32,
            );
            let output_size = Size::new(device.width as u32, device.height as u32);
            if let Some(prepared) = sampling.pixels.prepare_gpu(
                self,
                &sampling,
                source_read,
                global_origin,
                output_size,
            ) && let Some(area) = self.store.snapshot_area(prepared)
            {
                view = area.render().clone();
                let output_layer = Rectangle::new(
                    Point::new(global_origin.0 as f32, global_origin.1 as f32),
                    Size::new(output_size.width as f32, output_size.height as f32),
                );
                read = crate::read::ReadMap::new(
                    crate::read::Map64::from_affine(Affine::IDENTITY),
                    output_layer,
                    (output_size.width as f32, output_size.height as f32),
                );
                // Ownership stays in the original source lattice; only the
                // physical texture window changes to the prepared raster.
                owned[1] = [
                    0.0,
                    0.0,
                    output_size.width as f32,
                    output_size.height as f32,
                ];
            }
        }

        let primitive = crate::composite::CompositePrimitive::new(
            view,
            opacity,
            filter,
            mask,
            composite.warp,
            frame,
            projection,
            clip_planes,
            owned,
        )
        // In the uv of `layer`, the rectangle the shader's `local` measures.
        .cut(crate::composite::CutUv::new(composite.cut.as_ref(), layer))
        .in_grid(self.grid)
        .read(read);
        if !primitive.is_finite() {
            return;
        }
        note_primitive(device);
        self.with_layer(clip, |renderer| {
            renderer.drawing().draw_primitive(drawn, primitive);
        });
    }

    #[allow(clippy::too_many_lines)] // the wgpu glass, read top to bottom
    fn draw_frosted(
        &mut self,
        source: &TextureCache,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    ) {
        use iced_wgpu::primitive::Renderer as _;
        if !crate::runs::enabled() {
            self.flush_run();
        }
        let viewport_clip = self.frosted_viewport_clip;
        if self.keep(|| {
            crate::display_list::Command::Frosted(
                source.clone(),
                bounds,
                clip,
                transform,
                opacity,
                frost.clone(),
                viewport_clip,
            )
        }) {
            return;
        }
        if !self.draws() || !self.bounded() {
            return;
        }

        let Some(opacity) = normalize_opacity(opacity) else {
            return;
        };
        if !crate::geometry::is_finite(clip) {
            return;
        }
        if crate::runs::enabled() {
            let Some(clip) = self.run_clip(clip, self.frosted_viewport_clip) else {
                return;
            };
            let places = Arc::clone(&self.store);
            crate::node::note_glass_drawn(self, &*places, source.id());
            let Some(named) = crate::node::named_glass_source(
                &*places,
                self.frames_of(),
                source.id(),
                self.recording().map(|(id, _)| id),
                self.recording_grid(),
                self.scale_factor(),
            ) else {
                return;
            };
            let mut plane =
                crate::ContextPlane::new(source.clone(), bounds, bounds, transform.to_matrix());
            plane.opacity = 1.0;
            plane.corners = frost.corners;
            plane.filter = FilterQuality::Bilinear;
            plane.support = Some(crate::runs::FLAT_SUPPORT);
            plane.op = crate::runs::RunOp::Replace { opacity };
            let mut reader = Box::new(plane.clone());
            // A standalone Reader has no post-G or Mirror domain. Limit
            // its demand to the actual clip before growing filter reach;
            // PendingRun still clips the outer plane exactly once.
            reader.clip = crate::clip::ClipPolygon::rect(clip);
            plane.glass = Some(crate::runs::GlassPlane {
                identity: crate::node::glass_plane(source.id()),
                root: self.root.id(),
                authored_scope: None,
                backdrop: crate::runs::GlassBackdrop::Named(named),
                reader,
                source: source.clone(),
                picture: None,
                post_filter: None,
                picture_version: 0,
                publication: None,
                frost,
                mirror: false,
                filtered: None,
            });
            let block = self.run.next_block();
            self.run.push(
                crate::runs::RunElement { plane, block },
                clip,
                Affine::from(self.transformations.current()),
            );
            return;
        }
        // A tiled source: read through its tiles, in parts (see `node.rs`).
        // D56 (finish pass GLASS): canonical over its tiles where it applies.
        let places = Arc::clone(&self.store);
        let canonical = if let Some(tiled) =
            crate::node::tiled_source(source.id(), self.frames_of())
        {
            crate::node::note_glass_drawn(self, &*places, source.id());
            match crate::node::canonical_tiled(self, &*places, &tiled, bounds, transform, &frost) {
                crate::node::Canonical::Store => {
                    crate::node::draw_frosted_tiled(
                        self, &tiled, bounds, clip, transform, opacity, &frost,
                    );
                    return;
                }
                canonical => canonical,
            }
        } else {
            crate::node::flatten_for_glass(self, source, clip, &frost);
            crate::node::note_glass_drawn(self, &*places, source.id());
            // D56: the canonical derivative (in the device lattice) where the
            // store's is not canonical; read below as a whole-texel copy.
            match self.store.glass_read(source.id()) {
                Some(read) => crate::node::canonical_glass(
                    self, &*places, source, &read, bounds, transform, &frost,
                ),
                None => crate::node::Canonical::Store,
            }
        };
        let (view, placement, window, exact) = match canonical {
            crate::node::Canonical::Nothing => return,
            crate::node::Canonical::Ready(canonical) => {
                let Some(view) = self.store.view(canonical.filtered.id()) else {
                    return;
                };
                (view, canonical.placement, None, Some(canonical.to_device))
            }
            // `frost` is handed over unresolved: the radius is in logical
            // pixels and the blur runs in the pixels of the *source*
            // texture, whose recorded scale (`scale` times that widget's
            // supersample) only the store knows. Resolving it here against
            // this renderer's own scale factor would halve the sigma of a
            // supersampled source.
            crate::node::Canonical::Store => match self
                .store
                .frosted(source.id(), &frost, |size| self.fits(size))
            {
                None => return,
                Some(crate::record::Derivative::Ready((view, placement, window))) => {
                    (view, placement, window, None)
                }
                Some(crate::record::Derivative::Oversized(read)) => {
                    crate::node::draw_frosted_oversized(
                        self, source, read, bounds, clip, transform, opacity, &frost,
                    );
                    return;
                }
            },
        };
        let Some(mut glass) = Glass::new(
            &self.transformations,
            self.scale_factor,
            transform,
            bounds,
            placement,
        ) else {
            return;
        };
        // A canonical derivative lies on whole device pixels: its exact map,
        // so the read object decides the copy (D52.3) on it, not on the
        // `f32` placement's round trip through logical pixels.
        if let Some(exact) = exact {
            glass.source_to_device = exact;
        }

        // The derived view spans the normalised coordinates of `placement`
        // — the source grown by the chain's reach (D13), or a tiled
        // layer's grid grown so for a glass input cut from it — so the
        // projection runs straight into them, and its edge ramp lies where
        // the chain draws nothing (under its error budget). The pane is cut in its own
        // frame, straight edges and corners alike, ramping across one
        // device pixel as drawn.
        let unit = Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0));
        // Only what the target shows: see `bounded`.
        let Some((device, drawn)) = self.shown_device().and_then(|shown| {
            visible(
                &self.transformations,
                self.scale_factor,
                glass.device,
                clip,
                shown,
                self.store.gpu().max_texture_dimension,
            )
        }) else {
            return;
        };
        let projection =
            crate::composite::Projection::new(glass.to_source, unit, device, glass.source_limit);
        let mask = crate::composite::Mask {
            // The affine maps on either side leave `to_pane`'s `w` as it is.
            w_limit: glass.pane_limit,
            corners: frost.corners,
            size: bounds.size(),
            to_shape: Homography::from(Affine::with_translation(iced_core::Vector::new(
                -bounds.x, -bounds.y,
            ))) * glass.to_pane,
            from_device: affine_or_jacobian(glass.to_pane, device.center()),
            edges: true,
        };
        // Glass does not warp: the frame only fills the uniform.
        let frame =
            crate::composite::Frame::new(bounds, bounds, iced_core::border::Radius::default(), 1.0);
        // The derivative's grid in texels, or the tiled layer's it was cut from.
        #[allow(clippy::cast_precision_loss)] // a texture's side
        let texels = window.map_or(
            (
                view.texture().width() as f32,
                view.texture().height() as f32,
            ),
            |window| (window[2], window[3]),
        );

        let primitive = crate::composite::CompositePrimitive::new(
            view,
            opacity,
            FilterQuality::Bilinear,
            mask,
            crate::warp::Warp::None,
            frame,
            projection,
            Vec::new(),
            // A glass input cut from a tiled layer: read in the layer's
            // grid, texel by texel, as the layer in one texture is.
            window.map_or(crate::composite::EVERYTHING, |window| {
                [crate::composite::EVERYTHING[0], window]
            }),
        )
        .in_grid(self.grid)
        // The read object (D44 R2), a whole derivative's included: no read
        // goes through the hardware's filtering (D65).
        .read(crate::read::ReadMap::new(
            glass.source_to_device,
            unit,
            texels,
        ));
        if !primitive.is_finite() {
            return;
        }
        note_primitive(device);

        self.with_layer(clip, |renderer| {
            renderer.drawing().draw_primitive(drawn, primitive);
        });
    }

    fn draw_frosted_in_viewport(
        &mut self,
        source: &TextureCache,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    ) {
        let previous = std::mem::replace(&mut self.frosted_viewport_clip, true);
        <Self as TextureRenderer>::draw_frosted(
            self, source, bounds, clip, transform, opacity, frost,
        );
        self.frosted_viewport_clip = previous;
    }
}

#[cfg(feature = "wgpu")]
impl SnapshotRenderer for WgpuRenderer {
    fn snapshot_reduce(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
    ) -> bool {
        self.store
            .snapshot_reduce(source, target, levels, offset, size, scale_factor)
    }

    #[allow(private_interfaces)]
    fn draw_grouped_glass(
        &mut self,
        identity: crate::TextureCacheId,
        input: crate::record::GroupedGlassInput,
        picture: &TextureCache,
        picture_bounds: Rectangle,
        picture_content: Rectangle,
        pane_bounds: Rectangle,
        clip: Rectangle,
        composite: Composite,
        frost: Frost,
        mirror: bool,
    ) -> bool {
        let crate::record::GroupedGlassInput {
            publication,
            picture_version,
            backdrop,
            additional_backdrops,
            post_filter,
            reader_is_outer_content,
            authored_scope,
        } = input;
        let Some(opacity) = normalize_opacity(composite.opacity) else {
            return true;
        };
        if !crate::geometry::is_finite(clip) {
            return false;
        }
        // This internal placement does not call `draw_cached`, so it must
        // retain P explicitly until the deferred segment consumes it. The
        // node makes the surface evictable again on its next frame.
        self.set_evictable(picture, false);
        let payload_source = match &backdrop {
            crate::runs::GlassBackdrop::Named(named) => named.cache.clone(),
            crate::runs::GlassBackdrop::Prepared(_)
            | crate::runs::GlassBackdrop::NamedPrepared(_)
            | crate::runs::GlassBackdrop::NamedTransparent
            | crate::runs::GlassBackdrop::Root => picture.clone(),
        };
        let Some(clip) = self.run_clip(clip, true) else {
            return true;
        };
        let block = self.run.next_block();
        let mut elements = grouped_glass_elements(
            identity,
            &publication,
            picture_version,
            post_filter,
            self.root.id(),
            authored_scope,
            &backdrop,
            &payload_source,
            picture,
            picture_bounds,
            picture_content,
            pane_bounds,
            composite,
            &frost,
            mirror,
            opacity,
            block,
            reader_is_outer_content,
            None,
        );
        append_grouped_reader_backdrops(&mut elements, additional_backdrops);
        for element in elements {
            self.run
                .push(element, clip, Affine::from(self.transformations.current()));
        }
        true
    }

    fn draw_frosted_snapshot(
        &mut self,
        input: &crate::record::FrostedSnapshotInput,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    ) {
        // The established Frost contract treats zero radius plus no
        // authored filters as “draws nothing”, not as an invalid plan.
        // Do not enqueue an operation that the graph would later reject.
        if frost.radius == 0.0 && frost.filter.filters().is_empty() {
            return;
        }
        if !crate::runs::enabled() {
            self.flush_run();
        }
        if self.keep(|| {
            crate::display_list::Command::FrostedSnapshot(
                input.clone(),
                bounds,
                clip,
                transform,
                opacity,
                frost.clone(),
            )
        }) {
            return;
        }
        if !self.draws() || !self.bounded() {
            return;
        }
        let Some(opacity) = normalize_opacity(opacity) else {
            return;
        };
        if !crate::geometry::is_finite(clip) {
            return;
        }
        let Some(clip) = self.run_clip(clip, true) else {
            return;
        };
        let places = Arc::clone(&self.store);
        let Some(sources) = crate::node::snapshot_glass_sources(
            &*places,
            input,
            self.recording().map(|(id, _)| id),
            self.recording_grid(),
            self.scale_factor(),
            bounds,
            transform,
        ) else {
            return;
        };
        if sources.is_empty() {
            return;
        }
        // Record provenance at acceptance. The run may be deferred until
        // presentation, after this recording's producer frame has ended.
        self.store.mark_reader();
        let block = self.run.next_block();
        let support = snapshot_blur_support(self, &sources, bounds, transform, &frost);
        for element in frosted_snapshot_elements(
            input,
            sources,
            support,
            self.root.id(),
            bounds,
            transform,
            opacity,
            &frost,
            block,
        ) {
            self.run
                .push(element, clip, Affine::from(self.transformations.current()));
        }
    }

    fn resolve_frosted_snapshot_sources(
        &self,
        input: &crate::record::FrostedSnapshotInput,
        pane: Rectangle,
        transform: Transform,
    ) -> Option<Vec<crate::node::NamedGlassSource>> {
        crate::node::snapshot_glass_sources(
            &*self.store,
            input,
            self.recording().map(|(id, _)| id),
            self.recording_grid(),
            self.scale_factor(),
            pane,
            transform,
        )
    }

    fn snapshots(&self) -> &crate::SnapshotStore {
        self.store.snapshots()
    }

    fn refresh_source_publication_interest(
        &self,
        source: &TextureCache,
        publisher: Option<crate::effect::Publisher>,
        uses_placement: bool,
        interest: &mut Option<crate::PublicationInterest>,
    ) {
        crate::publication::interest(
            self.store.publication_domain(),
            self.frames_of(),
            source,
            publisher,
            uses_placement,
            interest,
        );
    }

    fn demanded_source_publications(&self) -> Vec<crate::PublicationDemand> {
        crate::publication::demands(self.store.publication_domain(), self.frames_of())
    }

    fn publish_source_transfer(&self, transfer: crate::TransferSnapshot) -> bool {
        crate::publication::publish(self.store.publication_domain(), self.frames_of(), transfer)
    }

    fn source_transfer_needed(
        &self,
        source: crate::TextureCacheId,
        version: crate::node::SnapshotVersion,
    ) -> bool {
        crate::publication::transfer_needed(
            self.store.publication_domain(),
            self.frames_of(),
            source,
            version,
        )
    }

    fn source_transfer_at_boundary(
        &self,
        source: crate::TextureCacheId,
        publisher: Option<crate::effect::Publisher>,
    ) -> Result<Option<crate::ResolvedTransfer>, usize> {
        crate::publication::selected(
            self.store.publication_domain(),
            self.frames_of(),
            source,
            publisher,
        )
    }

    fn late_local_source_version(
        &self,
        source: crate::TextureCacheId,
    ) -> Option<crate::node::SnapshotVersion> {
        crate::publication::late_local_version(
            self.store.publication_domain(),
            self.frames_of(),
            source,
        )
    }

    fn publish_late_local_source(&self, transfer: crate::TransferSnapshot) -> bool {
        crate::publication::publish_late_local(
            self.store.publication_domain(),
            self.frames_of(),
            transfer,
        )
    }

    fn freeze_source_publication_boundary(&self) {
        crate::publication::freeze(self.store.publication_domain(), self.frames_of());
    }

    fn export_transfer_image(&self, texture: &TextureCache) -> Option<crate::TransferImage> {
        let (size, scale, bytes) = self.store.transfer_bytes(texture.id())?;
        Some(crate::TransferImage {
            size,
            scale,
            encoding: crate::TransferEncoding::LinearPremultipliedEncodedSrgbRgba8,
            bytes: std::sync::Arc::from(bytes),
        })
    }

    fn import_transfer_image(&self, image: &crate::TransferImage) -> Option<TextureCache> {
        let imported = self.store.import_transfer_image(image);
        if imported.is_some() {
            crate::diagnostics::add(|local| &local.transport_imports, 1);
        }
        imported
    }

    fn complete_source_transfer(
        &self,
        transfer: crate::TransferSnapshot,
        textures: &[TextureCache],
    ) -> bool {
        self.store.complete_transfer(transfer, textures)
    }
}

#[cfg(feature = "tiny-skia")]
impl TinySkiaRenderer {
    #[allow(
        clippy::unused_self,
        reason = "shared renderer macro hook; only WGPU has stock prefix provenance"
    )]
    fn note_stock_access(&mut self) {}

    fn note_stock_scope(&mut self, owner: Option<crate::runs::ScopeOccurrence>, replayable: bool) {
        self.inner.note_stock_scope(owner, replayable);
    }

    #[allow(
        clippy::unused_self,
        reason = "shared renderer macro diagnostic; only WGPU has stock segments"
    )]
    fn trace_stock_quad(&self, _quad: &renderer::Quad, _background: &Background) {}

    pub(crate) fn inner_mut(&mut self) -> &mut TapeRenderer {
        &mut self.inner
    }

    async fn headless_new(
        default_font: Font,
        default_text_size: Pixels,
        backend: Option<&str>,
    ) -> Option<Self> {
        // Honours iced's backend-name check; the renderer itself is built
        // synchronously.
        let inner =
            <iced_tiny_skia::Renderer as Headless>::new(default_font, default_text_size, backend)
                .await?;
        let store = Arc::new(TinySkiaCacheStore::new(default_font, default_text_size));
        Some(Self::new(inner, store, 1.0))
    }

    /// A software renderer with cache storage, built without an executor.
    pub(crate) fn headless(default_font: Font, default_text_size: Pixels) -> Self {
        let store = Arc::new(TinySkiaCacheStore::new(default_font, default_text_size));
        Self::new(store.new_renderer(), store, 1.0)
    }

    /// Advances this top-level window's private cache/snapshot clock. The
    /// compositor's store is only a factory after D27 namespace isolation.
    pub(crate) fn store_frame_boundary(&self) {
        self.store.begin_frame();
    }

    #[cfg(test)]
    pub(crate) fn stored_texture_bytes(
        &self,
        id: crate::TextureCacheId,
    ) -> Option<(Size<u32>, Vec<u8>)> {
        self.store.texture_bytes(id)
    }
}

#[cfg(feature = "tiny-skia")]
impl compositor::Default for TinySkiaRenderer {
    type Compositor = crate::compositor::TinySkiaCompositor;
}

#[cfg(feature = "tiny-skia")]
impl iced_animate::DeviceGrid for TinySkiaRenderer {
    fn device_scale(&self) -> Option<f32> {
        Some(self.scale_factor)
    }
}

#[cfg(feature = "tiny-skia")]
impl TextureRenderer for TinySkiaRenderer {
    fn backend(&self) -> Backend {
        Backend::TinySkia
    }

    fn begin_authored_root(&mut self, scope: crate::TextureCacheId) -> bool {
        self.enter_authored_root(scope)
    }

    fn end_authored_root(&mut self) {
        self.leave_authored_root();
    }

    fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    #[allow(private_interfaces)]
    fn prepare_glass_scene(
        &mut self,
        run: &crate::runs::Run,
        to_device: Affine,
    ) -> Result<crate::glass_graph::RunScene, crate::glass_graph::ResolveError> {
        let prefix = self
            .soft_segments
            .prefix
            .as_ref()
            .ok_or_else(|| crate::glass_graph::ResolveError::unsupported(Backend::TinySkia))?;
        crate::glass_graph::prepare_run_scene(
            run,
            to_device,
            crate::glass_graph::Tile::from_grid([prefix.grid.0, prefix.grid.1], prefix.size)?,
            prefix.exact_version(),
            |source| self.store.glass_source_scale(source),
        )
    }
    #[allow(private_interfaces)]
    #[allow(
        clippy::too_many_lines,
        reason = "one complete software graph walk keeps dependency, cache and publication order visible"
    )]
    fn evaluate_glass_plan(
        &mut self,
        run: &crate::runs::Run,
        scene: &crate::glass_graph::RunScene,
        plan: &crate::glass_graph::Plan,
        to_device: Affine,
    ) -> Result<Vec<crate::runs::GlassPicture>, crate::glass_graph::ResolveError> {
        use crate::coverage::{Q, q32};
        use crate::glass_graph::{
            ResolveError, Tile, named_source_plane, reader_piece_regions, soft,
        };

        let prefix = self
            .soft_segments
            .prefix
            .as_ref()
            .ok_or_else(|| ResolveError::unsupported(Backend::TinySkia))?
            .clone();
        let mut planes: Vec<_> = run
            .elements
            .iter()
            .map(|element| element.plane.clone())
            .collect();
        for (plane, element) in planes.iter_mut().zip(&run.elements) {
            plane.block = element.block;
            if let Some(picture) = element
                .plane
                .glass
                .as_ref()
                .and_then(|glass| glass.picture.clone())
            {
                plane.cache = picture;
            }
            if let Some(picture) = element
                .plane
                .glass
                .as_ref()
                .and_then(|glass| glass.picture.clone())
            {
                plane.cache = picture;
            }
        }
        let full = Rectangle::new(
            Point::new(prefix.grid.0 as f32, prefix.grid.1 as f32),
            Size::new(prefix.size.width as f32, prefix.size.height as f32),
        );
        let prepared = crate::context::prepare(&planes, to_device, self.scale_factor, full).ok_or(
            ResolveError::InvalidPicture {
                region: Tile::new(0, 0, 0, 0),
                bytes: 0,
            },
        )?;
        let exact = crate::context::exact_elements(&planes, to_device);
        let versions = plan.exact_run_versions(scene);
        let filter_scales: Vec<f32> = scene
            .glasses
            .iter()
            .map(|glass| {
                let payload = run.elements[glass.pieces[0]]
                    .plane
                    .glass
                    .as_ref()
                    .expect("glass payload");
                match &payload.backdrop {
                    crate::runs::GlassBackdrop::Named(named) => Ok(named.filter_scale),
                    crate::runs::GlassBackdrop::Prepared(_)
                    | crate::runs::GlassBackdrop::NamedPrepared(_)
                    | crate::runs::GlassBackdrop::NamedTransparent => Ok(1.0),
                    crate::runs::GlassBackdrop::Root => self
                        .store
                        .glass_source_scale(payload.source.id())
                        .ok_or(ResolveError::InvalidFilter),
                }
            })
            .collect::<Result<_, _>>()?;
        // Named backdrops are immutable selected source pictures, sampled
        // with their own map and edge coverage. Keep their texture borrows
        // beside the run planes, but prepare each as a one-plane context so
        // it can never participate in the run's ordering or root backdrop.
        let mut texture_planes = planes.clone();
        let mut named_inputs = Vec::with_capacity(scene.glasses.len());
        let mut prepared_inputs = Vec::with_capacity(scene.glasses.len());
        for glass in &scene.glasses {
            let payload = run.elements[glass.pieces[0]]
                .plane
                .glass
                .as_ref()
                .expect("glass payload");
            if let crate::runs::GlassBackdrop::Prepared(published)
            | crate::runs::GlassBackdrop::NamedPrepared(published) = &payload.backdrop
            {
                let mut textures = Vec::with_capacity(published.picture.parts.len());
                for part in &published.picture.parts {
                    let texture = texture_planes.len();
                    let mut plane = (*payload.reader).clone();
                    plane.cache = part.cache.clone();
                    plane.glass = None;
                    texture_planes.push(plane);
                    textures.push(texture);
                }
                prepared_inputs.push(Some((
                    published.picture.clone(),
                    published.reader_to_device,
                    textures,
                )));
            } else {
                prepared_inputs.push(None);
            }
            let crate::runs::GlassBackdrop::Named(named) = &payload.backdrop else {
                named_inputs.push(None);
                continue;
            };
            let resolved = crate::effect::FrostPlan::resolve(&payload.frost, named.filter_scale)
                .ok_or(ResolveError::InvalidFilter)?;
            let regions = reader_piece_regions(run, &glass.pieces, to_device, Some(&resolved))?;
            let mut windows = Vec::with_capacity(glass.inputs.len());
            for &window in &glass.inputs {
                let mut inputs = Vec::with_capacity(regions.len());
                for &(piece, region) in &regions {
                    let region = if glass.inputs.len() > 1 {
                        window
                    } else {
                        region
                    };
                    let payload = run.elements[piece]
                        .plane
                        .glass
                        .as_ref()
                        .expect("validated glass piece");
                    let crate::runs::GlassBackdrop::Named(named) = &payload.backdrop else {
                        return Err(ResolveError::InvalidPicture { region, bytes: 0 });
                    };
                    let mut plane = named_source_plane(named)?;
                    let prepared = crate::context::prepare(
                        std::slice::from_ref(&plane),
                        to_device,
                        self.scale_factor,
                        Rectangle::new(
                            Point::new(region.x0 as f32, region.y0 as f32),
                            Size::new(
                                region.x0.abs_diff(region.x1) as f32,
                                region.y0.abs_diff(region.y1) as f32,
                            ),
                        ),
                    );
                    let read = crate::sampling::WindowRead::new(&plane, to_device, named.size);
                    if let (Some(sampling), Some(read)) = (plane.snapshot.clone(), read) {
                        let width = u32::try_from(region.x1 - region.x0)
                            .map_err(|_| ResolveError::InvalidPicture { region, bytes: 0 })?;
                        let height = u32::try_from(region.y1 - region.y0)
                            .map_err(|_| ResolveError::InvalidPicture { region, bytes: 0 })?;
                        let mip = sampling
                            .pixels
                            .prepare_cpu_read(
                                self,
                                &sampling,
                                read.read,
                                (region.x0, region.y0),
                                Size::new(width, height),
                            )
                            .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
                        plane.snapshot_prepared = Some(Arc::new(mip));
                    }
                    let texture = texture_planes.len();
                    texture_planes.push(plane.clone());
                    inputs.push((piece, region, plane, prepared, texture, read));
                }
                windows.push(inputs);
            }
            named_inputs.push(Some(windows));
        }
        let frame = self.soft_segments.frame();
        let mut cache = std::mem::take(&mut self.soft_segments.cache);
        let root = run.root.id();
        let store = Arc::clone(&self.store);

        let evaluated = store.with_context_textures(&texture_planes, |textures| {
            for &node_index in &plan.order {
                let node = &plan.nodes[node_index];
                if cache
                    .get(root, scene, node, &versions[node_index], frame)
                    .is_some()
                {
                    continue;
                }
                let glass = &scene.glasses[node.glass];
                let first = glass.pieces[0];
                let payload = run.elements[first]
                    .plane
                    .glass
                    .as_ref()
                    .expect("glass payload");
                let region = node
                    .tiles
                    .iter()
                    .fold(None, |bounds, (tile, _)| {
                        Some(bounds.map_or(*tile, |bounds: Tile| {
                            Tile::new(
                                bounds.x0.min(tile.x0),
                                bounds.y0.min(tile.y0),
                                bounds.x1.max(tile.x1),
                                bounds.y1.max(tile.y1),
                            )
                        }))
                    })
                    .ok_or(ResolveError::InvalidPicture {
                        region: Tile::new(0, 0, 0, 0),
                        bytes: 0,
                    })?;
                if matches!(
                    payload.backdrop,
                    crate::runs::GlassBackdrop::Prepared(_)
                        | crate::runs::GlassBackdrop::NamedPrepared(_)
                ) {
                    let (published, prior_reader, texture_indices) = prepared_inputs[node.glass]
                        .as_ref()
                        .expect("a prepared node has a published input");
                    let current_reader = crate::read::Map64::from_affine(to_device)
                        .then_after(crate::read::Map64::from_plane(payload.reader.transform));
                    let current_from_prior = if current_reader == *prior_reader {
                        crate::read::Map64::translate(0., 0.)
                    } else {
                        current_reader.then_after(
                            prior_reader
                                .inverse()
                                .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?,
                        )
                    };
                    let [rx0, ry0, rx1, ry1] = published.region;
                    let prior_region = Rectangle::new(
                        Point::new(rx0 as f32, ry0 as f32),
                        Size::new((rx1 - rx0) as f32, (ry1 - ry0) as f32),
                    );
                    let ownership_read = crate::read::ReadMap::new(
                        current_from_prior,
                        prior_region,
                        (prior_region.width, prior_region.height),
                    )
                    .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
                    let readers = published
                        .parts
                        .iter()
                        .zip(texture_indices)
                        .map(|(part, texture)| {
                            let [sx, sy, ex, ey] = part.storage;
                            if part.to_device
                                != crate::read::Map64::translate(f64::from(sx), f64::from(sy))
                                || i64::from(ex) - i64::from(sx) != i64::from(part.size.width)
                                || i64::from(ey) - i64::from(sy) != i64::from(part.size.height)
                            {
                                return Err(ResolveError::InvalidPicture { region, bytes: 0 });
                            }
                            Ok((part, *texture))
                        })
                        .collect::<Result<Vec<_>, ResolveError>>()?;
                    let picture = soft::picture(region, &|px, py| {
                        let Some((ox, oy)) = ownership_read.eval((i64::from(px), i64::from(py)))
                        else {
                            return Ok([0; 4]);
                        };
                        if ox < 0.
                            || oy < 0.
                            || ox >= prior_region.width
                            || oy >= prior_region.height
                        {
                            return Ok([0; 4]);
                        }
                        // Match the ordinary Bilinear kernel in the common F
                        // lattice. Each tap finds its own immutable native
                        // owner; physical part edges never clamp the kernel.
                        let x = ox.clamp(0.5, (prior_region.width - 0.5).max(0.5)) - 0.5;
                        let y = oy.clamp(0.5, (prior_region.height - 0.5).max(0.5)) - 0.5;
                        let (x0, y0) = (x.floor(), y.floor());
                        let (fx, fy) = (x - x0, y - y0);
                        let mut bgra = [0_f32; 4];
                        for (dy, wy) in [(0, 1. - fy), (1, fy)] {
                            if wy == 0. {
                                continue;
                            }
                            for (dx, wx) in [(0, 1. - fx), (1, fx)] {
                                let weight = wx * wy;
                                if weight == 0. {
                                    continue;
                                }
                                let tx = i64::from(rx0) + x0 as i64 + dx;
                                let ty = i64::from(ry0) + y0 as i64 + dy;
                                let (part, texture) = readers
                                    .iter()
                                    .find(|(part, _)| {
                                        let [left, top, right, bottom] = part.owned;
                                        tx >= i64::from(left)
                                            && ty >= i64::from(top)
                                            && tx < i64::from(right)
                                            && ty < i64::from(bottom)
                                    })
                                    .ok_or(soft::Error::InvalidPicture { region, bytes: 0 })?;
                                let texels = textures[*texture]
                                    .ok_or(soft::Error::InvalidPicture { region, bytes: 0 })?;
                                let lx = tx - i64::from(part.storage[0]);
                                let ly = ty - i64::from(part.storage[1]);
                                if lx < 0
                                    || ly < 0
                                    || lx >= i64::from(texels.size.width)
                                    || ly >= i64::from(texels.size.height)
                                {
                                    return Err(soft::Error::InvalidPicture {
                                        region,
                                        bytes: texels.bytes.len(),
                                    });
                                }
                                let at =
                                    (ly as usize * texels.size.width as usize + lx as usize) * 4;
                                for (index, channel) in bgra.iter_mut().enumerate() {
                                    *channel += f32::from(texels.bytes[at + index]) * weight;
                                }
                            }
                        }
                        let mut rgba = [0; 4];
                        for (byte, channel) in rgba.iter_mut().zip(bgra) {
                            if !(channel.is_finite() && (0.0..=255.0).contains(&channel)) {
                                return Err(soft::Error::InvalidPicture { region, bytes: 0 });
                            }
                            *byte = channel.round() as u8;
                        }
                        rgba.swap(0, 2);
                        Ok(rgba)
                    })?;
                    cache.insert(
                        root,
                        scene,
                        node,
                        Arc::clone(&versions[node_index]),
                        soft::CachedPicture {
                            filtered: picture,
                            post: Vec::new(),
                            stored: None,
                        },
                        frame,
                    );
                    continue;
                }
                if matches!(
                    payload.backdrop,
                    crate::runs::GlassBackdrop::NamedTransparent
                ) {
                    let pane = crate::glass_graph::reader_region(run, &glass.pieces, to_device)?;
                    let backdrop = soft::picture(region, &|_, _| Ok([0; 4]))?;
                    let mirror = payload.mirror.then_some(pane);
                    let filtered = soft::filter_region_at_mirror(
                        &backdrop,
                        &payload.frost,
                        1.0,
                        (i64::from(region.x0), i64::from(region.y0)),
                        pane,
                        mirror,
                    )?;
                    cache.insert(
                        root,
                        scene,
                        node,
                        Arc::clone(&versions[node_index]),
                        soft::CachedPicture {
                            filtered,
                            post: Vec::new(),
                            stored: None,
                        },
                        frame,
                    );
                    continue;
                }
                if let crate::runs::GlassBackdrop::Named(named) = &payload.backdrop {
                    let windows = named_inputs[node.glass]
                        .as_ref()
                        .expect("prepared named inputs");
                    let mut backdrops = Vec::with_capacity(windows.len());
                    for (&window, inputs) in glass.inputs.iter().zip(windows) {
                        let backdrop = soft::picture(window, &|px, py| {
                            let Some(owner) = crate::sampling::owner(
                                0,
                                (i64::from(px), i64::from(py)),
                                |index| inputs[index].2.sample_family,
                                |index| inputs[index].5,
                                inputs.len(),
                            ) else {
                                return Ok([0; 4]);
                            };
                            let (_, _, source_plane, source_prepared, texture, read) = &inputs[owner];
                            let Some(source_prepared) = source_prepared else {
                                return Ok([0; 4]);
                            };
                            let mut bgra = crate::context::named_source_pixel(
                                source_prepared,
                                source_plane,
                                textures[*texture],
                                *read,
                                px,
                                py,
                            )?;
                            // The exact context evaluator follows tiny-skia's
                            // BGRA storage; the graph's coherent pictures are
                            // premultiplied RGBA.
                            bgra.swap(0, 2);
                            Ok(bgra)
                        })?;
                        backdrops.push(backdrop);
                    }
                    let pane = crate::glass_graph::reader_region(run, &glass.pieces, to_device)?;
                    let filtered = soft::filter_inputs(
                        &backdrops,
                        &payload.frost,
                        named.filter_scale,
                        pane,
                        payload.mirror,
                        named.lattice_shift,
                    )?;
                    cache.insert(
                        root,
                        scene,
                        node,
                        Arc::clone(&versions[node_index]),
                        soft::CachedPicture {
                            filtered,
                            post: Vec::new(),
                            stored: None,
                        },
                        frame,
                    );
                    continue;
                }
                let pane = exact
                    .iter()
                    .find(|element| glass.pieces.contains(&element.plane))
                    .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
                let marker = crate::coverage::geometry::reader_marker(
                    [region.x0, region.y0, region.x1, region.y1],
                    &pane.footprint,
                )
                .map_err(|_| ResolveError::InvalidPicture { region, bytes: 0 })?
                .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
                // A split glass identity may retain sample-only storage
                // witnesses which intentionally have no exact footprint.
                // Size this geometric list from the pieces that survived
                // exact preparation, not from every retained source piece.
                let own_exact = exact
                    .iter()
                    .filter(|element| glass.pieces.contains(&element.plane))
                    .count();
                let mut elements = Vec::with_capacity(exact.len() - own_exact + 1);
                let mut originals = Vec::with_capacity(elements.capacity());
                let mut marker_index = None;
                for element in &exact {
                    if marker_index.is_none() && element.plane >= first {
                        marker_index = Some(elements.len());
                        elements.push(soft::Element {
                            footprint: &marker,
                            block: run.elements[first].block,
                            glass: None,
                        });
                        originals.push(None);
                    }
                    if glass.pieces.contains(&element.plane) {
                        continue;
                    }
                    let other =
                        run.elements[element.plane]
                            .plane
                            .glass
                            .as_ref()
                            .and_then(|glass| {
                                scene
                                    .glasses
                                    .iter()
                                    .position(|prepared| prepared.identity == glass.identity)
                                    .map(|identity| soft::Glass {
                                        identity,
                                        opacity: match run.elements[element.plane].plane.op {
                                            crate::runs::RunOp::Replace { opacity } => {
                                                q32(opacity.clamp(0.0, 1.0))
                                                    .expect("finite opacity")
                                            }
                                            crate::runs::RunOp::Over => Q::from_integer(1.into()),
                                        },
                                    })
                            });
                    elements.push(soft::Element {
                        footprint: &element.footprint,
                        block: element.block,
                        glass: other,
                    });
                    originals.push(Some(element.plane));
                }
                let marker_index = marker_index.unwrap_or_else(|| {
                    let index = elements.len();
                    elements.push(soft::Element {
                        footprint: &marker,
                        block: run.elements[first].block,
                        glass: None,
                    });
                    originals.push(None);
                    index
                });
                let sample = |index: usize, px: i32, py: i32| {
                    let Some(plane) = originals[index] else {
                        return std::array::from_fn(|_| Q::from_integer(0.into()));
                    };
                    if run.elements[plane]
                        .plane
                        .glass
                        .as_ref()
                        .is_some_and(|glass| glass.picture.is_none())
                    {
                        return std::array::from_fn(|_| Q::from_integer(0.into()));
                    }
                    let mut rgba = crate::context::sample_at_exact(
                        &prepared,
                        &planes,
                        &textures[..planes.len()],
                        plane,
                        px,
                        py,
                    );
                    rgba.swap(0, 2);
                    rgba
                };
                let nested = |dense: usize, px: i32, py: i32| {
                    // An element ahead of the synthetic marker can be
                    // sampled by the adapter before exact partitioning
                    // discards it. It is intentionally not a graph child,
                    // so its placeholder is transparent and is never
                    // folded. A planned child, by contrast, must have been
                    // evaluated already; absence remains an explicit error.
                    let Some(child) = node
                        .children
                        .iter()
                        .find(|(glass, _)| *glass == dense)
                        .map(|(_, child)| *child)
                    else {
                        return Some([0; 4]);
                    };
                    // The child picture must already have been evaluated,
                    // but F outside its coherent reader lattice is exactly
                    // transparent. Do not conflate that defined sample with
                    // a missing dependency cache entry.
                    cache
                        .picture(root, scene, &plan.nodes[child])
                        .map(|picture| picture.filtered.sample(px, py).unwrap_or([0; 4]))
                };
                let destination = |px: i32, py: i32| {
                    if prefix.authored_scope.is_some() {
                        return [0; 4];
                    }
                    let px = i64::from(px) - i64::from(prefix.grid.0);
                    let py = i64::from(py) - i64::from(prefix.grid.1);
                    if px < 0
                        || py < 0
                        || px >= i64::from(prefix.size.width)
                        || py >= i64::from(prefix.size.height)
                    {
                        return [0; 4];
                    }
                    let at = (py as usize * prefix.size.width as usize + px as usize) * 4;
                    prefix.rgba[at..at + 4]
                        .try_into()
                        .expect("one prefix texel")
                };
                let backdrops = glass
                    .inputs
                    .iter()
                    .map(|&input| {
                        soft::backdrop(
                            input,
                            &elements,
                            marker_index,
                            &node.excluded,
                            &sample,
                            &nested,
                            &destination,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let source_scale = filter_scales[node.glass];
                let pane = crate::glass_graph::reader_region(run, &glass.pieces, to_device)?;
                let filtered = soft::filter_inputs(
                    &backdrops,
                    &payload.frost,
                    source_scale,
                    pane,
                    payload.mirror,
                    (0, 0),
                )?;
                if let Some((x, y)) = root_findings_point() {
                    eprintln!(
                        "RootFinding stage=initial slot={node_index} dense={} identity={:?} exclude={:?} children={:?} point=({x},{y}) prefix={:?} B={:?} F={:?} pane={pane:?}",
                        node.glass,
                        glass.identity,
                        node.excluded,
                        node.children,
                        destination(x, y),
                        backdrops.iter().find_map(|part| part.sample(x, y)),
                        filtered.sample(x, y)
                    );
                }
                cache.insert(
                    root,
                    scene,
                    node,
                    Arc::clone(&versions[node_index]),
                    soft::CachedPicture {
                        filtered,
                        post: Vec::new(),
                        stored: None,
                    },
                    frame,
                );
            }
            Ok::<_, ResolveError>(())
        });
        if let Err(error) = evaluated {
            self.soft_segments.cache = cache;
            return Err(error);
        }

        // Materialise F and the intentional post-C G once for this exact
        // semantic node version. They remain owned by the persistent graph
        // cache; later top-level folds and nested readers reuse the same
        // immutable resources instead of generating fresh cache identities
        // or rerunning the authored CSS filter every frame.
        for &node_index in &plan.order {
            let node = &plan.nodes[node_index];
            if cache
                .picture(root, scene, node)
                .is_some_and(|picture| picture.stored.is_some())
            {
                continue;
            }
            let payload = run.elements[scene.glasses[node.glass].pieces[0]]
                .plane
                .glass
                .as_ref()
                .expect("validated glass payload");
            let mut filtered = cache
                .picture(root, scene, node)
                .map(|picture| picture.filtered.clone())
                .ok_or(ResolveError::MissingNested {
                    glass: node.glass,
                    px: 0,
                    py: 0,
                })?;
            if matches!(payload.backdrop, crate::runs::GlassBackdrop::Root)
                && !node.children.is_empty()
            {
                // The backend-neutral first pass establishes every leaf F.
                // Once child F/G resources exist, a parent Root node is
                // recomputed through the same independent Reader/P/G group
                // fold as the final target. This is the software counterpart
                // of `glass_graph::gpu::root_backdrop`; the legacy P-over-F
                // adapter cannot represent a nested post-C G operand.
                let glass = &scene.glasses[node.glass];
                let backdrops = glass
                    .inputs
                    .iter()
                    .map(|&region| {
                        self.nested_root_backdrop_soft(
                            run, scene, plan, node.glass, node, to_device, &prefix, &cache, region,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let pane = crate::glass_graph::reader_region(run, &glass.pieces, to_device)?;
                filtered = crate::glass_graph::soft::filter_inputs(
                    &backdrops,
                    &payload.frost,
                    filter_scales[node.glass],
                    pane,
                    payload.mirror,
                    (0, 0),
                )?;
                if let Some((x, y)) = root_findings_point() {
                    eprintln!(
                        "RootFinding stage=grouped slot={node_index} dense={} identity={:?} exclude={:?} children={:?} point=({x},{y}) B={:?} F={:?} pane={pane:?}",
                        node.glass,
                        scene.glasses[node.glass].identity,
                        node.excluded,
                        node.children,
                        backdrops.iter().find_map(|part| part.sample(x, y)),
                        filtered.sample(x, y)
                    );
                }
                let picture = cache
                    .picture_mut(root, scene, node)
                    .expect("the evaluated parent remains cached");
                picture.filtered.clone_from(&filtered);
                picture.post.clear();
                picture.stored = None;
            }
            let texture = TextureCache::new();
            let filter_scale = filter_scales[node.glass];
            if !self
                .store
                .store_glass_picture(&texture, &filtered, filter_scale)
            {
                self.soft_segments.cache = cache;
                return Err(ResolveError::Allocation {
                    region: filtered.region,
                    bytes: filtered.rgba.len(),
                });
            }
            let size = Size::new(
                u32::try_from(filtered.region.x1 - filtered.region.x0).unwrap_or(0),
                u32::try_from(filtered.region.y1 - filtered.region.y0).unwrap_or(0),
            );
            let mut stored = crate::runs::GlassPicture::one(
                texture,
                crate::read::Map64::translate(
                    f64::from(filtered.region.x0),
                    f64::from(filtered.region.y0),
                ),
                size,
                [
                    filtered.region.x0,
                    filtered.region.y0,
                    filtered.region.x1,
                    filtered.region.y1,
                ],
                Vec::new(),
            );
            let post = match &payload.post_filter {
                Some(filter) => {
                    self.post_filter_soft_group(filter, &stored, to_device, self.scale_factor)?
                }
                None => Vec::new(),
            };
            stored.post = post.iter().map(|(_, cache)| cache.clone()).collect();
            let picture = cache
                .picture_mut(root, scene, node)
                .expect("the evaluated node remains cached");
            picture.post = post.into_iter().map(|(picture, _)| picture).collect();
            picture.stored = Some(stored);
        }

        let mut pictures = Vec::with_capacity(scene.glasses.len());
        for dense in 0..scene.glasses.len() {
            let picture = cache
                .picture(root, scene, &plan.nodes[plan.roots[dense]])
                .and_then(|picture| picture.stored.clone())
                .ok_or(ResolveError::MissingNested {
                    glass: dense,
                    px: 0,
                    py: 0,
                })?;
            pictures.push(picture);
        }
        self.soft_segments.cache = cache;
        Ok(pictures)
    }

    fn begin_frame(&mut self, target: crate::FrameTarget) -> Result<(), crate::FrameError> {
        self.begin(target)
    }

    fn screenshot_frame(
        &mut self,
        target: crate::FrameTarget,
        background: Color,
    ) -> Result<Vec<u8>, crate::FrameError> {
        self.capture_frame(target, background)
    }

    // A rasterizer has no adapter to read a tier from, and `Bilinear` is what
    // this backend has always composited with; `Snap` is honoured when it is
    // asked for explicitly.
    fn filter_quality(&self) -> FilterQuality {
        crate::filter::filter_quality().unwrap_or(FilterQuality::Bilinear)
    }

    fn record(
        &mut self,
        cache: &TextureCache,
        size: Size<u32>,
        scale_factor: f32,
        f: impl FnOnce(&mut Self),
    ) -> Record {
        self.record_in_grid(cache, size, scale_factor, (0, 0), f)
    }

    fn record_in_grid(
        &mut self,
        cache: &TextureCache,
        size: Size<u32>,
        scale_factor: f32,
        grid: (i32, i32),
        f: impl FnOnce(&mut Self),
    ) -> Record {
        // A texture the open run reads, recorded again: the run is stored
        // first, with what it read; so it is when a texture it shows was
        // invalidated since (a nested record may record it again). Any
        // other record leaves it open.
        if self.run.reads(cache.id()) || self.run.stale() {
            self.flush_run();
        }
        // A simulated device limit refuses what the device would.
        if past_simulated_limit(size) {
            return Record::Uncacheable;
        }
        let store = Arc::clone(&self.store);
        let frames = self.frames_of();
        // Glass inside is recorded again once what it read changes (G5).
        let _running = crate::node::glass_recording(&*store, frames, cache, scale_factor, grid);

        store.record(cache, size, scale_factor, |inner, viewport| {
            let mut nested = Self::new(inner, Arc::clone(&store), scale_factor);
            nested.target = Some(RecordingTarget::new(cache, size));
            nested.root = cache.clone();
            nested.reset(Rectangle::with_size(viewport.logical_size()));
            // The wrapper retains the physical viewport; stock root is a logical clip.
            nested.inner.reset(Rectangle::INFINITE);
            nested.enter_grid(grid);
            // A layer inside is baked into this texture, unless it is the
            // recording layer's own content, which says otherwise inside `f`.
            crate::layer_context::with_frame(crate::layer_context::Frame::Barrier, || {
                crate::node::glass_collecting(frames, cache, scale_factor, grid, || {
                    f(&mut nested);
                });
            });
            nested.leave_grid();
            nested.finish_soft_segments(size, scale_factor, Color::TRANSPARENT);
            FrameEnd::into_ended(nested.inner, scale_factor)
        })
    }

    fn with_primitives(&mut self, enabled: bool, f: impl FnOnce(&mut Self)) {
        self.primitives.push(enabled);
        f(self);
        let _ = self.primitives.pop();
    }

    fn capture(&mut self, f: impl FnOnce(&mut Self)) -> crate::DisplayList {
        // What is kept is drawn when replayed, whatever is dropped around
        // the capture now.
        self.capture.push(crate::display_list::Captured::default());
        self.primitives.push(true);
        f(self);
        let _ = self.primitives.pop();
        let captured = self.capture.pop().unwrap_or_default();
        captured.finish(self.backend())
    }

    fn replay(&mut self, list: &crate::DisplayList) -> bool {
        // Drawn again from the list: no widget drew text.
        crate::discovery::replaying(|| replay_half!(self, list))
    }

    fn reduce(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
        gate: Option<&TextureCache>,
    ) -> bool {
        self.store
            .reduce(source, target, levels, offset, size, scale_factor, gate)
    }

    fn filter_texture(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        job: &crate::effect::FilterJob,
    ) -> bool {
        self.store.filter(source, target, job)
    }

    fn note_window(&mut self, cache: &TextureCache, window: Option<[f32; 4]>) {
        self.store.note_window(cache, window);
    }

    fn recording(&self) -> Option<(crate::TextureCacheId, Size<u32>)> {
        self.target
            .as_ref()
            .map(|target| (target.cache, target.size))
    }

    fn recording_grid(&self) -> (i32, i32) {
        grid_of(self.grid)
    }

    fn placement_of(&self, cache: crate::TextureCacheId) -> Option<Homography> {
        self.store.placement_of(cache)
    }

    fn records_precede(&self, epoch: u64) -> bool {
        self.store.records_precede(epoch)
    }

    fn recorded_of(&self, cache: &TextureCache) -> Option<(Size<u32>, f32)> {
        self.store.recorded_of(cache.id())
    }

    fn reader_derived(&self, cache: &TextureCache) -> bool {
        self.store.reader_derived(cache)
    }

    fn mark_reader_recording(&self) {
        self.store.mark_reader();
    }

    fn inherit_reader_provenance(&self, source: &TextureCache, target: &TextureCache) {
        self.store.inherit_reader_provenance(source, target);
    }

    fn reader_sampling(&self, cache: &TextureCache) -> Option<crate::ReaderSampling> {
        self.store.reader_sampling(cache)
    }

    fn note_placed(&mut self, cache: &TextureCache, bounds: Rectangle, transform: Transform) {
        if let Some(placed) =
            Placed::new(&self.transformations, self.scale_factor, transform, bounds)
        {
            self.store.note_placed(
                cache.id(),
                bounds,
                own_logical(self.grid, self.scale_factor, placed.to_root),
            );
        }
    }

    fn hash_area(&mut self, source: &TextureCache, slot: &TextureCache) -> Option<bool> {
        self.store.hash_area(source, slot)
    }

    fn compare_textures(&mut self, a: &TextureCache, b: &TextureCache, _tag: u64) -> Option<bool> {
        Some(self.store.compare(a, b))
    }

    fn take_changes(&mut self) -> Vec<(u64, bool)> {
        Vec::new()
    }

    fn fits(&self, size: Size<u32>) -> bool {
        crate::record::fits_cpu(size) && !tiles_forced(size) && !past_simulated_limit(size)
    }

    fn set_evictable(&mut self, cache: &TextureCache, evictable: bool) {
        self.store.set_evictable(cache.id(), evictable);
    }

    fn holds(&self, cache: &TextureCache) -> bool {
        self.store.holds(cache.id())
    }

    fn with_stacking_layer(&mut self, bounds: Rectangle, f: impl FnOnce(&mut Self)) {
        self.mark_stacking();
        renderer::Renderer::with_layer(self, bounds, f);
    }

    fn frame(&self) -> u64 {
        self.store.frame()
    }

    fn frames_of(&self) -> usize {
        self.store.snapshots().id()
    }

    fn transformation(&self) -> Transformation {
        self.transformations.current()
    }

    fn clip_depth(&self) -> usize {
        self.clips.len()
    }

    fn clip_since(&self, depth: usize) -> Option<Rectangle> {
        clip_since(&self.clips, depth)
    }

    fn raw_clips_since(&self, depth: usize) -> bool {
        raw_clips_since(&self.clips, depth)
    }

    fn with_reported_layer(
        &mut self,
        bounds: Rectangle,
        semantic: Rectangle,
        f: impl FnOnce(&mut Self),
    ) {
        self.mark_reported(semantic);
        renderer::Renderer::with_layer(self, bounds, f);
    }

    fn draw_context(&mut self, planes: &[crate::ContextPlane], clip: Rectangle) {
        if self.keep(|| crate::display_list::Command::Context(planes.to_vec(), clip)) {
            return;
        }
        if !self.draws() || !self.bounded() {
            return;
        }
        // A4: one block of the open run (see the wgpu half).
        if crate::runs::enabled() && planes.iter().all(|p| p.piece.is_none()) {
            let block = self.run.next_block();
            for plane in planes {
                let plane = plane.for_draw(self.root.id());
                self.push_run_element(crate::runs::RunElement { plane, block }, clip);
            }
            return;
        }
        self.flush_run();
        self.draw_context_soft(planes, clip);
    }

    fn next_block(&mut self) -> u32 {
        self.run.next_block()
    }

    fn push_run_element(&mut self, element: crate::runs::RunElement, clip: Rectangle) {
        if self.draws()
            && let Some(clip) = self.run_clip(clip, false)
        {
            self.run
                .push(element, clip, Affine::from(self.transformations.current()));
        }
    }

    fn end_run(&mut self) {
        self.flush_run();
    }

    fn note_flattened(&mut self, cache: &TextureCache, surface: Option<&TextureCache>) -> bool {
        self.store
            .note_flattened(cache.id(), surface.map(TextureCache::id))
    }

    #[allow(clippy::too_many_lines)] // the software composite, read top to bottom
    fn draw_cached(
        &mut self,
        cache: &TextureCache,
        bounds: Rectangle,
        content: Rectangle,
        clip: Rectangle,
        composite: Composite,
    ) {
        use crate::resample::{Corners, Kernel, Pane, Resample};
        let mut composite = composite;
        if self.keep(|| {
            crate::display_list::Command::Cached(
                cache.clone(),
                bounds,
                content,
                clip,
                composite.clone(),
            )
        }) {
            return;
        }
        if !self.draws() || !self.bounded() {
            return;
        }
        if composite.snapshot.is_none()
            && composite.owned.is_none()
            && self.store.reader_derived(cache)
        {
            composite.snapshot = self.store.reader_sampling(cache);
        }
        // A never-recorded or uncacheable raw handle is a documented no-op.
        // Immutable snapshots retain their own pixels independently of this
        // compatibility handle. Accepted dependencies still freeze strictly.
        if composite.snapshot.is_none() && self.store.texture_size(cache.id()).is_none() {
            return;
        }
        if self.recording().is_none() {
            // D107: a composite drawn onto the frame, for the tests' model.
            crate::testing::log_composite(
                cache.id(),
                bounds,
                content,
                clip,
                &composite,
                Homography::from(self.transformation()),
                self.scale_factor(),
            );
        }

        let Some(opacity) = normalize_opacity(composite.opacity) else {
            return;
        };
        // Nothing non-finite reaches a backend: a NaN clip would pass
        // `Rectangle::intersection`, whose `f32::max` drops it.
        if !crate::geometry::is_finite(clip) {
            return;
        }
        // No shaders here, so the genie's neck cannot be drawn. A scale
        // about the same anchor, at the same progress, keeps the motion and
        // its timing; see `Warp::affine_fallback`. The anchor is a corner
        // of the content, not of the padding around it. The rounded corners
        // scale with it: keeping their radius needs the shader's mask.
        let Some(fallback) = composite
            .warp
            .affine_transform(composite.warp_frame(content))
        else {
            return;
        };
        let fallback = Affine::from(fallback);
        let transform = match composite.transform.to_affine() {
            Some(affine) => Transform::from(affine * fallback),
            None => Transform::from(
                composite.transform.to_matrix() * iced_animate::transform::Matrix3d::from(fallback),
            ),
        };
        let Some(placed) = Placed::new(&self.transformations, self.scale_factor, transform, bounds)
            .map(|placed| {
                placed.cut_as(
                    composite.owned,
                    &self.transformations,
                    self.scale_factor,
                    transform,
                )
            })
        else {
            return;
        };
        self.store.note_composited(
            cache.id(),
            bounds,
            own_logical(self.grid, self.scale_factor, placed.to_root),
        );
        // D93: an element of the open run, stored with it (the warp's
        // affine stand-in folded into its map, as below).
        let large_cut = composite
            .cut
            .as_ref()
            .is_some_and(|cut| cut.rects().len() > crate::geometry::Cut::INLINE_RECTS);
        if crate::runs::enabled() || large_cut || composite.snapshot.is_some() {
            let Some(clip) = self.run_clip(clip, composite.viewport_clip) else {
                return;
            };
            let block = self.run.next_block();
            let composite = composite.clone().warp(crate::warp::Warp::None);
            for plane in crate::runs::planes_of(
                cache,
                bounds,
                content,
                &composite,
                transform.to_matrix(),
                opacity,
            ) {
                self.run.push(
                    crate::runs::RunElement { plane, block },
                    clip,
                    Affine::from(self.transformations.current()),
                );
            }
            if !crate::runs::enabled() {
                self.flush_run();
            }
            return;
        }

        // The raster covers the device pixels of the quad that the clip
        // lets through, on whole pixels: drawn one texel per device pixel,
        // `iced_tiny_skia` places it exactly.
        let clip_device = Affine::with_scale(self.scale_factor, self.scale_factor)
            * Affine::from(self.transformations.current());
        let Some((clip_planes, clip_bounds)) =
            device_clip(&self.transformations, self.scale_factor, composite.clip)
        else {
            return;
        };
        // Only what the target shows is rasterised: see `bounded`.
        let Some(raster) = placed
            .device
            .intersection(&clip_device.bounds_of(clip))
            .and_then(|raster| raster.intersection(&clip_bounds))
            .and_then(|raster| raster.intersection(&self.shown_device()?))
            .map(whole_pixels)
        else {
            return;
        };
        let size = Size::new(raster.width as u32, raster.height as u32);
        if size.width == 0 || size.height == 0 {
            return;
        }
        if !crate::record::fits_cpu(size) {
            oversized_raster();
            log::error!(
                "{} composited over {}x{} device pixels exceeds the software texture limit; \
                 it is not drawn",
                cache.id(),
                size.width,
                size.height
            );
            return;
        }

        // Cut to shape here rather than through `image::Image::border_radius`:
        // `iced_tiny_skia` destructures that field away and never reads it.
        // The corners are cut on the content, not on the padding around it,
        // and ramp across one device pixel as the shader's mask does.
        let radii = <[f32; 4]>::from(composite.corners);
        // Cut to the content as glass is cut to its pane, its corners with
        // it (`Composite::to_content`): the same coverage, by the same rule.
        let pane = composite.to_content.then(|| Pane {
            w_limit: placed.w_limit,
            to_shape: placed.to_local,
            shape: content,
            radii: crate::geometry::clamp_radii(content.size(), radii),
        });
        let corners =
            (pane.is_none() && radii.iter().any(|radius| *radius > 0.0)).then(|| Corners {
                shape: content,
                radii: crate::geometry::clamp_radii(content.size(), radii),
            });
        let resample = Resample {
            w_limit: placed.w_limit,
            to_local: placed.to_local,
            to_device: placed.to_device,
            // The GPU's kernel for the tier, whatever the map.
            kernel: Kernel::for_filter(composite.quality),
            edge: crate::geometry::edge_scale(placed.local_affine()),
            corners,
            pane,
            clip: crate::clip::Planes::new(&clip_planes),
            owned: composite.owned.map(|(owned, _, _)| owned),
            edges: composite.owned.map_or(bounds, |(_, whole, _)| whole),
            window: composite
                .owned
                .map(|(_, whole, scale)| crate::geometry::tile_window(bounds, whole, scale)),
            cut: composite.cut.clone(),
        };
        let origin = (raster.x as i32, raster.y as i32);
        let snapshot = match composite.snapshot.as_ref() {
            Some(sampling) => {
                let pixels = std::sync::Arc::clone(&sampling.pixels);
                let Some(prepared) = pixels.prepare_cpu(self, sampling, &resample, origin, size)
                else {
                    // Invalid projective arithmetic or a missing immutable
                    // native window is an explicit failed snapshot read,
                    // never a silent return to the point-sampled D43 path.
                    return;
                };
                Some(prepared)
            }
            None => None,
        };
        let Some(handle) =
            self.store
                .handle_resampled(cache.id(), &resample, origin, size, snapshot.as_ref())
        else {
            return;
        };

        // Back into the renderer's current space, which `iced_tiny_skia`
        // maps to device pixels again. It places a raster at
        // `(x / texel size) as i32`, truncating towards zero, so the origin
        // is nudged a quarter pixel away from zero: the round trip through
        // logical pixels can land a hair short of the integer it started
        // from, and truncation would then drop a whole pixel. Away from the
        // target's zero, which is the grid's pixel `grid` (D28): `iced`
        // truncates in the target's own pixels.
        let Some(back) = clip_device.inverse() else {
            return;
        };
        let nudge = |value: f32, grid: f32| value + 0.25_f32.copysign(value - grid);
        let device = Rectangle::new(
            Point::new(nudge(raster.x, self.grid.x), nudge(raster.y, self.grid.y)),
            raster.size(),
        );
        let drawn = back.bounds_of(device);
        if !crate::geometry::is_finite(drawn) {
            return;
        }

        let image = image::Image {
            handle,
            filter_method: image::FilterMethod::Nearest,
            rotation: iced_core::Radians(0.0),
            border_radius: iced_core::border::Radius::default(),
            opacity,
            snap: false,
        };

        self.with_layer(clip, |renderer| {
            image::Renderer::draw_image(renderer.drawing(), image, drawn, drawn);
        });
    }

    #[allow(clippy::too_many_lines)] // the software glass, read top to bottom
    fn draw_frosted(
        &mut self,
        source: &TextureCache,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    ) {
        use crate::resample::{Kernel, Pane, Resample};
        if !crate::runs::enabled() {
            self.flush_run();
        }
        let viewport_clip = self.frosted_viewport_clip;
        if self.keep(|| {
            crate::display_list::Command::Frosted(
                source.clone(),
                bounds,
                clip,
                transform,
                opacity,
                frost.clone(),
                viewport_clip,
            )
        }) {
            return;
        }
        if !self.draws() || !self.bounded() {
            return;
        }

        let Some(opacity) = normalize_opacity(opacity) else {
            return;
        };
        if !crate::geometry::is_finite(clip) {
            return;
        }
        if crate::runs::enabled() {
            let Some(clip) = self.run_clip(clip, self.frosted_viewport_clip) else {
                return;
            };
            let places = Arc::clone(&self.store);
            crate::node::note_glass_drawn(self, &*places, source.id());
            let Some(named) = crate::node::named_glass_source(
                &*places,
                self.frames_of(),
                source.id(),
                self.recording().map(|(id, _)| id),
                self.recording_grid(),
                self.scale_factor(),
            ) else {
                return;
            };
            let mut plane =
                crate::ContextPlane::new(source.clone(), bounds, bounds, transform.to_matrix());
            plane.opacity = 1.0;
            plane.corners = frost.corners;
            plane.filter = FilterQuality::Bilinear;
            plane.support = Some(crate::runs::FLAT_SUPPORT);
            plane.op = crate::runs::RunOp::Replace { opacity };
            let mut reader = Box::new(plane.clone());
            // A standalone Reader has no post-G or Mirror domain. Limit
            // its demand to the actual clip before growing filter reach;
            // PendingRun still clips the outer plane exactly once.
            reader.clip = crate::clip::ClipPolygon::rect(clip);
            plane.glass = Some(crate::runs::GlassPlane {
                identity: crate::node::glass_plane(source.id()),
                root: self.root.id(),
                authored_scope: None,
                backdrop: crate::runs::GlassBackdrop::Named(named),
                reader,
                source: source.clone(),
                picture: None,
                post_filter: None,
                picture_version: 0,
                publication: None,
                frost,
                mirror: false,
                filtered: None,
            });
            let block = self.run.next_block();
            self.run.push(
                crate::runs::RunElement { plane, block },
                clip,
                Affine::from(self.transformations.current()),
            );
            return;
        }
        // A tiled source: read through its tiles, in parts (see `node.rs`).
        // D56 (finish pass GLASS): canonical over its tiles where it applies.
        let places = Arc::clone(&self.store);
        let canonical = if let Some(tiled) =
            crate::node::tiled_source(source.id(), self.frames_of())
        {
            crate::node::note_glass_drawn(self, &*places, source.id());
            match crate::node::canonical_tiled(self, &*places, &tiled, bounds, transform, &frost) {
                crate::node::Canonical::Store => {
                    crate::node::draw_frosted_tiled(
                        self, &tiled, bounds, clip, transform, opacity, &frost,
                    );
                    return;
                }
                canonical => canonical,
            }
        } else {
            crate::node::flatten_for_glass(self, source, clip, &frost);
            crate::node::note_glass_drawn(self, &*places, source.id());
            // D56: the canonical derivative (in the device lattice) where the
            // store's is not canonical; read below as a whole-texel copy.
            match self.store.glass_read(source.id()) {
                Some(read) => crate::node::canonical_glass(
                    self, &*places, source, &read, bounds, transform, &frost,
                ),
                None => crate::node::Canonical::Store,
            }
        };
        let clip_device = Affine::with_scale(self.scale_factor, self.scale_factor)
            * Affine::from(self.transformations.current());
        let Some(back) = clip_device.inverse() else {
            return;
        };

        // See the wgpu implementation: the store resolves `frost`, because
        // the scale that matters is the one the source was recorded at, and
        // only it knows where the source was placed. The backdrop is
        // resampled through the inverse of that placement into a raster of
        // the device pixels the pane covers over the source, cut to the
        // pane in its own frame: the shader's arithmetic, so the two
        // backends read the same texels.
        let mut raster = None;
        let shown = self.shown_device();
        let fits = |size| self.fits(size);
        // The resample of a derivative placed by `placement` (its `f64` map
        // `exact` for a canonical one on whole device pixels), and the
        // device pixels it fills.
        let rasterise = |placement: Homography,
                         window: Option<[f32; 4]>,
                         exact: Option<crate::read::Map64>|
         -> Option<Rasterised> {
            {
                let mut glass = Glass::new(
                    &self.transformations,
                    self.scale_factor,
                    transform,
                    bounds,
                    placement,
                )?;
                if let Some(exact) = exact {
                    glass.source_to_device = exact;
                }
                // Only what the target shows is rasterised: see `bounded`.
                let device = glass
                    .device
                    .intersection(&clip_device.bounds_of(clip))?
                    .intersection(&shown?)
                    .map(whole_pixels)?;
                let size = Size::new(device.width as u32, device.height as u32);
                if size.width == 0 || size.height == 0 {
                    return None;
                }
                if !crate::record::fits_cpu(size) {
                    oversized_raster();
                    log::error!(
                        "{} as glass over {}x{} device pixels exceeds the software texture limit; \
                     it is not drawn",
                        source.id(),
                        size.width,
                        size.height
                    );
                    return None;
                }
                let resample = Resample {
                    w_limit: glass.source_limit,
                    to_local: glass.to_source,
                    to_device: glass.source_to_device,
                    // Sharpening what was just blurred would ring: see
                    // `TextureRenderer::draw_frosted`.
                    kernel: Kernel::Bilinear,
                    edge: crate::geometry::edge_scale(affine_or_jacobian(
                        glass.to_source,
                        device.center(),
                    )),
                    corners: None,
                    pane: Some(Pane {
                        w_limit: glass.pane_limit,
                        to_shape: glass.to_pane,
                        shape: bounds,
                        radii: crate::geometry::clamp_radii(bounds.size(), frost.corners.into()),
                    }),
                    clip: crate::clip::Planes::default(),
                    owned: None,
                    edges: Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0)),
                    // A glass input cut from a tiled layer: read in the layer's
                    // grid, as the layer in one texture is.
                    window,
                    cut: None,
                };
                Some((resample, (device.x as i32, device.y as i32), size, device))
            }
        };
        let handle = match canonical {
            crate::node::Canonical::Nothing => return,
            crate::node::Canonical::Ready(canonical) => {
                let Some((resample, origin, size, device)) =
                    rasterise(canonical.placement, None, Some(canonical.to_device))
                else {
                    return;
                };
                raster = Some(device);
                let Some(handle) = self.store.glass_resampled(
                    canonical.filtered.id(),
                    canonical.stamp,
                    &resample,
                    origin,
                    size,
                ) else {
                    return;
                };
                handle
            }
            crate::node::Canonical::Store => {
                let handle = self
                    .store
                    .frosted(source.id(), &frost, fits, |placement, window| {
                        let (resample, origin, size, device) = rasterise(placement, window, None)?;
                        raster = Some(device);
                        Some((resample, origin, size))
                    });
                match handle {
                    None => return,
                    Some(crate::record::Derivative::Ready(handle)) => handle,
                    Some(crate::record::Derivative::Oversized(read)) => {
                        crate::node::draw_frosted_oversized(
                            self, source, read, bounds, clip, transform, opacity, &frost,
                        );
                        return;
                    }
                }
            }
        };
        let Some(raster) = raster else {
            return;
        };

        // Placed one texel per device pixel, nudged as `draw_cached` nudges
        // its raster against `iced_tiny_skia`'s truncation.
        let nudge = |value: f32, grid: f32| value + 0.25_f32.copysign(value - grid);
        let device = Rectangle::new(
            Point::new(nudge(raster.x, self.grid.x), nudge(raster.y, self.grid.y)),
            raster.size(),
        );
        let drawn = back.bounds_of(device);
        if !crate::geometry::is_finite(drawn) {
            return;
        }

        let image = image::Image {
            handle,
            filter_method: image::FilterMethod::Nearest,
            rotation: iced_core::Radians(0.0),
            border_radius: iced_core::border::Radius::default(),
            opacity,
            snap: false,
        };

        self.with_layer(clip, |renderer| {
            image::Renderer::draw_image(renderer.drawing(), image, drawn, drawn);
        });
    }

    fn draw_frosted_in_viewport(
        &mut self,
        source: &TextureCache,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    ) {
        let previous = std::mem::replace(&mut self.frosted_viewport_clip, true);
        <Self as TextureRenderer>::draw_frosted(
            self, source, bounds, clip, transform, opacity, frost,
        );
        self.frosted_viewport_clip = previous;
    }
}

#[cfg(feature = "tiny-skia")]
impl SnapshotRenderer for TinySkiaRenderer {
    fn snapshot_reduce(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
    ) -> bool {
        self.store
            .snapshot_reduce(source, target, levels, offset, size, scale_factor)
    }

    #[allow(private_interfaces)]
    fn draw_grouped_glass(
        &mut self,
        identity: crate::TextureCacheId,
        input: crate::record::GroupedGlassInput,
        picture: &TextureCache,
        picture_bounds: Rectangle,
        picture_content: Rectangle,
        pane_bounds: Rectangle,
        clip: Rectangle,
        composite: Composite,
        frost: Frost,
        mirror: bool,
    ) -> bool {
        let crate::record::GroupedGlassInput {
            publication,
            picture_version,
            backdrop,
            additional_backdrops,
            post_filter,
            reader_is_outer_content,
            authored_scope,
        } = input;
        let Some(opacity) = normalize_opacity(composite.opacity) else {
            return true;
        };
        if !crate::geometry::is_finite(clip) {
            return false;
        }
        let software_final_transform = if composite.warp.is_live() {
            // The fallback follows the same authored border-box frame as
            // the shader warp. `picture_content` is storage content and may
            // be enlarged by member spill or a reconstruction gutter.
            let Some(fallback) = composite.warp.affine_transform(pane_bounds) else {
                return true;
            };
            Some(
                composite.transform.to_matrix()
                    * iced_animate::transform::Matrix3d::from(Affine::from(fallback)),
            )
        } else {
            None
        };
        let picture = self.store.freeze_texture(picture).unwrap_or_else(|| {
            panic!("a grouped composition-run P picture could not be frozen at enqueue")
        });
        let payload_source = match &backdrop {
            crate::runs::GlassBackdrop::Named(named) => named.cache.clone(),
            crate::runs::GlassBackdrop::Prepared(_)
            | crate::runs::GlassBackdrop::NamedPrepared(_)
            | crate::runs::GlassBackdrop::NamedTransparent
            | crate::runs::GlassBackdrop::Root => picture.clone(),
        };
        let Some(clip) = self.run_clip(clip, true) else {
            return true;
        };
        let block = self.run.next_block();
        let mut elements = grouped_glass_elements(
            identity,
            &publication,
            picture_version,
            post_filter,
            self.root.id(),
            authored_scope,
            &backdrop,
            &payload_source,
            &picture,
            picture_bounds,
            picture_content,
            pane_bounds,
            composite,
            &frost,
            mirror,
            opacity,
            block,
            reader_is_outer_content,
            software_final_transform,
        );
        append_grouped_reader_backdrops(&mut elements, additional_backdrops);
        for element in elements {
            self.run
                .push(element, clip, Affine::from(self.transformations.current()));
        }
        true
    }

    fn draw_frosted_snapshot(
        &mut self,
        input: &crate::record::FrostedSnapshotInput,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    ) {
        if frost.radius == 0.0 && frost.filter.filters().is_empty() {
            return;
        }
        if !crate::runs::enabled() {
            self.flush_run();
        }
        if self.keep(|| {
            crate::display_list::Command::FrostedSnapshot(
                input.clone(),
                bounds,
                clip,
                transform,
                opacity,
                frost.clone(),
            )
        }) {
            return;
        }
        if !self.draws() || !self.bounded() {
            return;
        }
        let Some(opacity) = normalize_opacity(opacity) else {
            return;
        };
        if !crate::geometry::is_finite(clip) {
            return;
        }
        let Some(clip) = self.run_clip(clip, true) else {
            return;
        };
        let places = Arc::clone(&self.store);
        let Some(sources) = crate::node::snapshot_glass_sources(
            &*places,
            input,
            self.recording().map(|(id, _)| id),
            self.recording_grid(),
            self.scale_factor(),
            bounds,
            transform,
        ) else {
            return;
        };
        if sources.is_empty() {
            return;
        }
        self.store.mark_reader();
        let block = self.run.next_block();
        let support = snapshot_blur_support(self, &sources, bounds, transform, &frost);
        for element in frosted_snapshot_elements(
            input,
            sources,
            support,
            self.root.id(),
            bounds,
            transform,
            opacity,
            &frost,
            block,
        ) {
            self.run
                .push(element, clip, Affine::from(self.transformations.current()));
        }
    }

    fn resolve_frosted_snapshot_sources(
        &self,
        input: &crate::record::FrostedSnapshotInput,
        pane: Rectangle,
        transform: Transform,
    ) -> Option<Vec<crate::node::NamedGlassSource>> {
        crate::node::snapshot_glass_sources(
            &*self.store,
            input,
            self.recording().map(|(id, _)| id),
            self.recording_grid(),
            self.scale_factor(),
            pane,
            transform,
        )
    }

    fn snapshots(&self) -> &crate::SnapshotStore {
        self.store.snapshots()
    }

    fn refresh_source_publication_interest(
        &self,
        source: &TextureCache,
        publisher: Option<crate::effect::Publisher>,
        uses_placement: bool,
        interest: &mut Option<crate::PublicationInterest>,
    ) {
        crate::publication::interest(
            self.store.publication_domain(),
            self.frames_of(),
            source,
            publisher,
            uses_placement,
            interest,
        );
    }

    fn demanded_source_publications(&self) -> Vec<crate::PublicationDemand> {
        crate::publication::demands(self.store.publication_domain(), self.frames_of())
    }

    fn publish_source_transfer(&self, transfer: crate::TransferSnapshot) -> bool {
        crate::publication::publish(self.store.publication_domain(), self.frames_of(), transfer)
    }

    fn source_transfer_needed(
        &self,
        source: crate::TextureCacheId,
        version: crate::node::SnapshotVersion,
    ) -> bool {
        crate::publication::transfer_needed(
            self.store.publication_domain(),
            self.frames_of(),
            source,
            version,
        )
    }

    fn source_transfer_at_boundary(
        &self,
        source: crate::TextureCacheId,
        publisher: Option<crate::effect::Publisher>,
    ) -> Result<Option<crate::ResolvedTransfer>, usize> {
        crate::publication::selected(
            self.store.publication_domain(),
            self.frames_of(),
            source,
            publisher,
        )
    }

    fn late_local_source_version(
        &self,
        source: crate::TextureCacheId,
    ) -> Option<crate::node::SnapshotVersion> {
        crate::publication::late_local_version(
            self.store.publication_domain(),
            self.frames_of(),
            source,
        )
    }

    fn publish_late_local_source(&self, transfer: crate::TransferSnapshot) -> bool {
        crate::publication::publish_late_local(
            self.store.publication_domain(),
            self.frames_of(),
            transfer,
        )
    }

    fn freeze_source_publication_boundary(&self) {
        crate::publication::freeze(self.store.publication_domain(), self.frames_of());
    }

    fn export_transfer_image(&self, texture: &TextureCache) -> Option<crate::TransferImage> {
        let (size, scale, bytes) = self.store.transfer_bytes(texture.id())?;
        Some(crate::TransferImage {
            size,
            scale,
            encoding: crate::TransferEncoding::EncodedSrgbPremultipliedRgba8,
            bytes: std::sync::Arc::from(bytes),
        })
    }

    fn import_transfer_image(&self, image: &crate::TransferImage) -> Option<TextureCache> {
        let imported = self.store.import_transfer_image(image);
        if imported.is_some() {
            crate::diagnostics::add(|local| &local.transport_imports, 1);
        }
        imported
    }
}

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
impl TextureRenderer for Renderer {
    fn backend(&self) -> Backend {
        match self {
            Self::Primary(_) => Backend::Wgpu,
            Self::Secondary(_) => Backend::TinySkia,
        }
    }

    fn begin_authored_root(&mut self, scope: crate::TextureCacheId) -> bool {
        match self {
            Self::Primary(renderer) => renderer.begin_authored_root(scope),
            Self::Secondary(renderer) => renderer.begin_authored_root(scope),
        }
    }

    fn end_authored_root(&mut self) {
        match self {
            Self::Primary(renderer) => renderer.end_authored_root(),
            Self::Secondary(renderer) => renderer.end_authored_root(),
        }
    }

    fn scale_factor(&self) -> f32 {
        match self {
            Self::Primary(renderer) => renderer.scale_factor,
            Self::Secondary(renderer) => renderer.scale_factor,
        }
    }

    fn begin_frame(&mut self, target: crate::FrameTarget) -> Result<(), crate::FrameError> {
        match self {
            Self::Primary(renderer) => renderer.begin(target),
            Self::Secondary(renderer) => renderer.begin(target),
        }
    }

    fn screenshot_frame(
        &mut self,
        target: crate::FrameTarget,
        background: Color,
    ) -> Result<Vec<u8>, crate::FrameError> {
        match self {
            Self::Primary(renderer) => renderer.capture_frame(target, background),
            Self::Secondary(renderer) => renderer.capture_frame(target, background),
        }
    }

    fn filter_quality(&self) -> FilterQuality {
        match self {
            Self::Primary(renderer) => renderer.filter_quality(),
            Self::Secondary(renderer) => renderer.filter_quality(),
        }
    }

    fn record(
        &mut self,
        cache: &TextureCache,
        size: Size<u32>,
        scale_factor: f32,
        f: impl FnOnce(&mut Self),
    ) -> Record {
        self.record_in_grid(cache, size, scale_factor, (0, 0), f)
    }

    fn record_in_grid(
        &mut self,
        cache: &TextureCache,
        size: Size<u32>,
        scale_factor: f32,
        grid: (i32, i32),
        f: impl FnOnce(&mut Self),
    ) -> Record {
        // A simulated device limit refuses what the device would.
        if past_simulated_limit(size) {
            return Record::Uncacheable;
        }
        // A texture the open run reads, recorded again: the run is stored
        // first (D93; see the halves).
        let reads = match self {
            Self::Primary(renderer) => renderer.run.reads(cache.id()) || renderer.run.stale(),
            Self::Secondary(renderer) => renderer.run.reads(cache.id()) || renderer.run.stale(),
        };
        if reads {
            self.end_run();
        }
        let frames = self.frames_of();
        // Glass inside is recorded again once what it read changes (G5).
        let _running = match self {
            Self::Primary(renderer) => {
                crate::node::glass_recording(&*renderer.store, frames, cache, scale_factor, grid)
            }
            Self::Secondary(renderer) => {
                crate::node::glass_recording(&*renderer.store, frames, cache, scale_factor, grid)
            }
        };
        match self {
            Self::Primary(renderer) => {
                let store = Arc::clone(&renderer.store);

                store.record(cache, size, scale_factor, |inner, viewport| {
                    let mut nested = Self::Primary({
                        let mut half = WgpuRenderer::new(inner, Arc::clone(&store), scale_factor);
                        half.target = Some(RecordingTarget::gpu(cache, size));
                        half
                    });
                    nested.reset(Rectangle::with_size(viewport.logical_size()));
                    if let Self::Primary(half) = &mut nested {
                        half.enter_grid(grid);
                    }
                    crate::layer_context::with_frame(crate::layer_context::Frame::Barrier, || {
                        crate::node::glass_collecting(frames, cache, scale_factor, grid, || {
                            f(&mut nested);
                        });
                    });

                    match nested {
                        Self::Primary(mut nested) => {
                            nested.leave_grid();
                            nested.flush_run();
                            nested
                        }
                        // `f` sees `&mut Renderer` and the halves have no
                        // public constructor, so the variant cannot change.
                        Self::Secondary(_) => unreachable!("a nested renderer keeps its backend"),
                    }
                })
            }
            Self::Secondary(renderer) => {
                let store = Arc::clone(&renderer.store);

                store.record(cache, size, scale_factor, |inner, viewport| {
                    let mut nested = Self::Secondary({
                        let mut half =
                            TinySkiaRenderer::new(inner, Arc::clone(&store), scale_factor);
                        half.target = Some(RecordingTarget::new(cache, size));
                        half
                    });
                    nested.reset(Rectangle::with_size(viewport.logical_size()));
                    if let Self::Secondary(half) = &mut nested {
                        half.inner.reset(Rectangle::INFINITE);
                        half.enter_grid(grid);
                    }
                    crate::layer_context::with_frame(crate::layer_context::Frame::Barrier, || {
                        crate::node::glass_collecting(frames, cache, scale_factor, grid, || {
                            f(&mut nested);
                        });
                    });

                    match nested {
                        Self::Secondary(mut nested) => {
                            nested.leave_grid();
                            // `leave_grid` sealed its final run; resolve the
                            // nested segment tape before the store consumes
                            // iced's recording. This is not a frame boundary.
                            nested.finish_soft_segments(size, scale_factor, Color::TRANSPARENT);
                            FrameEnd::into_ended(nested.inner, scale_factor)
                        }
                        Self::Primary(_) => unreachable!("a nested renderer keeps its backend"),
                    }
                })
            }
        }
    }

    #[allow(clippy::too_many_lines)] // the software composite, read top to bottom
    fn draw_cached(
        &mut self,
        cache: &TextureCache,
        bounds: Rectangle,
        content: Rectangle,
        clip: Rectangle,
        composite: Composite,
    ) {
        match self {
            Self::Primary(renderer) => {
                renderer.draw_cached(cache, bounds, content, clip, composite);
            }
            Self::Secondary(renderer) => {
                renderer.draw_cached(cache, bounds, content, clip, composite);
            }
        }
    }

    fn draw_frosted(
        &mut self,
        source: &TextureCache,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    ) {
        match self {
            Self::Primary(renderer) => {
                renderer.draw_frosted(source, bounds, clip, transform, opacity, frost);
            }
            Self::Secondary(renderer) => {
                renderer.draw_frosted(source, bounds, clip, transform, opacity, frost);
            }
        }
    }

    fn draw_frosted_in_viewport(
        &mut self,
        source: &TextureCache,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    ) {
        match self {
            Self::Primary(renderer) => {
                renderer.draw_frosted_in_viewport(source, bounds, clip, transform, opacity, frost);
            }
            Self::Secondary(renderer) => {
                renderer.draw_frosted_in_viewport(source, bounds, clip, transform, opacity, frost);
            }
        }
    }

    fn reduce(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
        gate: Option<&TextureCache>,
    ) -> bool {
        match self {
            Self::Primary(renderer) => {
                renderer.reduce(source, target, levels, offset, size, scale_factor, gate)
            }
            Self::Secondary(renderer) => {
                renderer.reduce(source, target, levels, offset, size, scale_factor, gate)
            }
        }
    }

    fn filter_texture(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        job: &crate::effect::FilterJob,
    ) -> bool {
        match self {
            Self::Primary(renderer) => renderer.filter_texture(source, target, job),
            Self::Secondary(renderer) => renderer.filter_texture(source, target, job),
        }
    }

    fn note_placed(&mut self, cache: &TextureCache, bounds: Rectangle, transform: Transform) {
        match self {
            Self::Primary(renderer) => renderer.note_placed(cache, bounds, transform),
            Self::Secondary(renderer) => renderer.note_placed(cache, bounds, transform),
        }
    }

    fn note_window(&mut self, cache: &TextureCache, window: Option<[f32; 4]>) {
        match self {
            Self::Primary(renderer) => renderer.note_window(cache, window),
            Self::Secondary(renderer) => renderer.note_window(cache, window),
        }
    }

    fn recording(&self) -> Option<(crate::TextureCacheId, Size<u32>)> {
        match self {
            Self::Primary(renderer) => renderer.recording(),
            Self::Secondary(renderer) => renderer.recording(),
        }
    }

    fn recording_grid(&self) -> (i32, i32) {
        match self {
            Self::Primary(renderer) => renderer.recording_grid(),
            Self::Secondary(renderer) => renderer.recording_grid(),
        }
    }

    fn placement_of(&self, cache: crate::TextureCacheId) -> Option<Homography> {
        match self {
            Self::Primary(renderer) => renderer.placement_of(cache),
            Self::Secondary(renderer) => renderer.placement_of(cache),
        }
    }

    fn records_precede(&self, epoch: u64) -> bool {
        match self {
            Self::Primary(renderer) => renderer.records_precede(epoch),
            Self::Secondary(renderer) => renderer.records_precede(epoch),
        }
    }

    fn recorded_of(&self, cache: &TextureCache) -> Option<(Size<u32>, f32)> {
        match self {
            Self::Primary(renderer) => renderer.recorded_of(cache),
            Self::Secondary(renderer) => renderer.recorded_of(cache),
        }
    }

    fn reader_derived(&self, cache: &TextureCache) -> bool {
        match self {
            Self::Primary(renderer) => renderer.reader_derived(cache),
            Self::Secondary(renderer) => renderer.reader_derived(cache),
        }
    }

    fn mark_reader_recording(&self) {
        match self {
            Self::Primary(renderer) => renderer.mark_reader_recording(),
            Self::Secondary(renderer) => renderer.mark_reader_recording(),
        }
    }

    fn inherit_reader_provenance(&self, source: &TextureCache, target: &TextureCache) {
        match self {
            Self::Primary(renderer) => renderer.inherit_reader_provenance(source, target),
            Self::Secondary(renderer) => renderer.inherit_reader_provenance(source, target),
        }
    }

    fn reader_sampling(&self, cache: &TextureCache) -> Option<crate::ReaderSampling> {
        match self {
            Self::Primary(renderer) => renderer.reader_sampling(cache),
            Self::Secondary(renderer) => renderer.reader_sampling(cache),
        }
    }

    fn hash_area(&mut self, source: &TextureCache, slot: &TextureCache) -> Option<bool> {
        match self {
            Self::Primary(renderer) => renderer.hash_area(source, slot),
            Self::Secondary(renderer) => renderer.hash_area(source, slot),
        }
    }

    fn compare_textures(&mut self, a: &TextureCache, b: &TextureCache, tag: u64) -> Option<bool> {
        match self {
            Self::Primary(renderer) => renderer.compare_textures(a, b, tag),
            Self::Secondary(renderer) => renderer.compare_textures(a, b, tag),
        }
    }

    fn take_changes(&mut self) -> Vec<(u64, bool)> {
        match self {
            Self::Primary(renderer) => renderer.take_changes(),
            Self::Secondary(renderer) => renderer.take_changes(),
        }
    }

    fn fits(&self, size: Size<u32>) -> bool {
        match self {
            Self::Primary(renderer) => renderer.fits(size),
            Self::Secondary(renderer) => renderer.fits(size),
        }
    }

    fn set_evictable(&mut self, cache: &TextureCache, evictable: bool) {
        match self {
            Self::Primary(renderer) => renderer.set_evictable(cache, evictable),
            Self::Secondary(renderer) => renderer.set_evictable(cache, evictable),
        }
    }

    fn holds(&self, cache: &TextureCache) -> bool {
        match self {
            Self::Primary(renderer) => renderer.holds(cache),
            Self::Secondary(renderer) => renderer.holds(cache),
        }
    }

    fn with_stacking_layer(&mut self, bounds: Rectangle, f: impl FnOnce(&mut Self)) {
        match self {
            Self::Primary(renderer) => renderer.mark_stacking(),
            Self::Secondary(renderer) => renderer.mark_stacking(),
        }
        renderer::Renderer::with_layer(self, bounds, f);
    }

    fn frame(&self) -> u64 {
        match self {
            Self::Primary(renderer) => renderer.frame(),
            Self::Secondary(renderer) => renderer.frame(),
        }
    }

    fn frames_of(&self) -> usize {
        match self {
            Self::Primary(renderer) => renderer.frames_of(),
            Self::Secondary(renderer) => renderer.frames_of(),
        }
    }

    fn transformation(&self) -> Transformation {
        match self {
            Self::Primary(renderer) => renderer.transformation(),
            Self::Secondary(renderer) => renderer.transformation(),
        }
    }

    fn clip_depth(&self) -> usize {
        match self {
            Self::Primary(renderer) => renderer.clip_depth(),
            Self::Secondary(renderer) => renderer.clip_depth(),
        }
    }

    fn clip_since(&self, depth: usize) -> Option<Rectangle> {
        match self {
            Self::Primary(renderer) => renderer.clip_since(depth),
            Self::Secondary(renderer) => renderer.clip_since(depth),
        }
    }

    fn raw_clips_since(&self, depth: usize) -> bool {
        match self {
            Self::Primary(renderer) => renderer.raw_clips_since(depth),
            Self::Secondary(renderer) => renderer.raw_clips_since(depth),
        }
    }

    fn with_reported_layer(
        &mut self,
        bounds: Rectangle,
        semantic: Rectangle,
        f: impl FnOnce(&mut Self),
    ) {
        match self {
            Self::Primary(renderer) => renderer.mark_reported(semantic),
            Self::Secondary(renderer) => renderer.mark_reported(semantic),
        }
        renderer::Renderer::with_layer(self, bounds, f);
    }

    fn capture(&mut self, f: impl FnOnce(&mut Self)) -> crate::DisplayList {
        match self {
            Self::Primary(renderer) => {
                renderer
                    .capture
                    .push(crate::display_list::Captured::default());
                renderer.primitives.push(true);
            }
            Self::Secondary(renderer) => {
                renderer
                    .capture
                    .push(crate::display_list::Captured::default());
                renderer.primitives.push(true);
            }
        }
        f(self);
        match self {
            Self::Primary(renderer) => {
                let _ = renderer.primitives.pop();
                renderer
                    .capture
                    .pop()
                    .unwrap_or_default()
                    .finish(renderer.backend())
            }
            Self::Secondary(renderer) => {
                let _ = renderer.primitives.pop();
                renderer
                    .capture
                    .pop()
                    .unwrap_or_default()
                    .finish(renderer.backend())
            }
        }
    }

    fn replay(&mut self, list: &crate::DisplayList) -> bool {
        match self {
            Self::Primary(renderer) => renderer.replay(list),
            Self::Secondary(renderer) => renderer.replay(list),
        }
    }

    fn draw_context(&mut self, planes: &[crate::ContextPlane], clip: Rectangle) {
        match self {
            Self::Primary(renderer) => renderer.draw_context(planes, clip),
            Self::Secondary(renderer) => renderer.draw_context(planes, clip),
        }
    }

    fn next_block(&mut self) -> u32 {
        match self {
            Self::Primary(renderer) => renderer.next_block(),
            Self::Secondary(renderer) => renderer.next_block(),
        }
    }

    fn push_run_element(&mut self, element: crate::runs::RunElement, clip: Rectangle) {
        match self {
            Self::Primary(renderer) => renderer.push_run_element(element, clip),
            Self::Secondary(renderer) => renderer.push_run_element(element, clip),
        }
    }

    fn end_run(&mut self) {
        match self {
            Self::Primary(renderer) => renderer.end_run(),
            Self::Secondary(renderer) => renderer.end_run(),
        }
    }

    fn note_flattened(&mut self, cache: &TextureCache, surface: Option<&TextureCache>) -> bool {
        match self {
            Self::Primary(renderer) => renderer.note_flattened(cache, surface),
            Self::Secondary(renderer) => renderer.note_flattened(cache, surface),
        }
    }

    fn with_primitives(&mut self, enabled: bool, f: impl FnOnce(&mut Self)) {
        // The halves keep the setting; `f` needs the whole renderer, so it
        // is pushed and popped on whichever half is live.
        match self {
            Self::Primary(renderer) => renderer.primitives.push(enabled),
            Self::Secondary(renderer) => renderer.primitives.push(enabled),
        }
        f(self);
        match self {
            Self::Primary(renderer) => {
                let _ = renderer.primitives.pop();
            }
            Self::Secondary(renderer) => {
                let _ = renderer.primitives.pop();
            }
        }
    }
}

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
impl SnapshotRenderer for Renderer {
    fn snapshot_reduce(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
    ) -> bool {
        match self {
            Self::Primary(renderer) => {
                renderer.snapshot_reduce(source, target, levels, offset, size, scale_factor)
            }
            Self::Secondary(renderer) => {
                renderer.snapshot_reduce(source, target, levels, offset, size, scale_factor)
            }
        }
    }

    #[allow(private_interfaces)]
    fn draw_grouped_glass(
        &mut self,
        identity: crate::TextureCacheId,
        input: crate::record::GroupedGlassInput,
        picture: &TextureCache,
        picture_bounds: Rectangle,
        picture_content: Rectangle,
        pane_bounds: Rectangle,
        clip: Rectangle,
        composite: Composite,
        frost: Frost,
        mirror: bool,
    ) -> bool {
        match self {
            Self::Primary(renderer) => renderer.draw_grouped_glass(
                identity,
                input.clone(),
                picture,
                picture_bounds,
                picture_content,
                pane_bounds,
                clip,
                composite,
                frost,
                mirror,
            ),
            Self::Secondary(renderer) => renderer.draw_grouped_glass(
                identity,
                input,
                picture,
                picture_bounds,
                picture_content,
                pane_bounds,
                clip,
                composite,
                frost,
                mirror,
            ),
        }
    }

    fn draw_frosted_snapshot(
        &mut self,
        input: &crate::record::FrostedSnapshotInput,
        bounds: Rectangle,
        clip: Rectangle,
        transform: Transform,
        opacity: f32,
        frost: Frost,
    ) {
        match self {
            Self::Primary(renderer) => {
                renderer.draw_frosted_snapshot(input, bounds, clip, transform, opacity, frost);
            }
            Self::Secondary(renderer) => {
                renderer.draw_frosted_snapshot(input, bounds, clip, transform, opacity, frost);
            }
        }
    }

    fn resolve_frosted_snapshot_sources(
        &self,
        input: &crate::record::FrostedSnapshotInput,
        pane: Rectangle,
        transform: Transform,
    ) -> Option<Vec<crate::node::NamedGlassSource>> {
        match self {
            Self::Primary(renderer) => {
                renderer.resolve_frosted_snapshot_sources(input, pane, transform)
            }
            Self::Secondary(renderer) => {
                renderer.resolve_frosted_snapshot_sources(input, pane, transform)
            }
        }
    }

    fn snapshots(&self) -> &crate::SnapshotStore {
        match self {
            Self::Primary(renderer) => renderer.snapshots(),
            Self::Secondary(renderer) => renderer.snapshots(),
        }
    }

    fn refresh_source_publication_interest(
        &self,
        source: &TextureCache,
        publisher: Option<crate::effect::Publisher>,
        uses_placement: bool,
        interest: &mut Option<crate::PublicationInterest>,
    ) {
        match self {
            Self::Primary(renderer) => renderer.refresh_source_publication_interest(
                source,
                publisher,
                uses_placement,
                interest,
            ),
            Self::Secondary(renderer) => renderer.refresh_source_publication_interest(
                source,
                publisher,
                uses_placement,
                interest,
            ),
        }
    }

    fn demanded_source_publications(&self) -> Vec<crate::PublicationDemand> {
        match self {
            Self::Primary(renderer) => renderer.demanded_source_publications(),
            Self::Secondary(renderer) => renderer.demanded_source_publications(),
        }
    }

    fn publish_source_transfer(&self, transfer: crate::TransferSnapshot) -> bool {
        match self {
            Self::Primary(renderer) => renderer.publish_source_transfer(transfer),
            Self::Secondary(renderer) => renderer.publish_source_transfer(transfer),
        }
    }

    fn source_transfer_needed(
        &self,
        source: crate::TextureCacheId,
        version: crate::node::SnapshotVersion,
    ) -> bool {
        match self {
            Self::Primary(renderer) => renderer.source_transfer_needed(source, version),
            Self::Secondary(renderer) => renderer.source_transfer_needed(source, version),
        }
    }

    fn source_transfer_at_boundary(
        &self,
        source: crate::TextureCacheId,
        publisher: Option<crate::effect::Publisher>,
    ) -> Result<Option<crate::ResolvedTransfer>, usize> {
        match self {
            Self::Primary(renderer) => renderer.source_transfer_at_boundary(source, publisher),
            Self::Secondary(renderer) => renderer.source_transfer_at_boundary(source, publisher),
        }
    }

    fn late_local_source_version(
        &self,
        source: crate::TextureCacheId,
    ) -> Option<crate::node::SnapshotVersion> {
        match self {
            Self::Primary(renderer) => renderer.late_local_source_version(source),
            Self::Secondary(renderer) => renderer.late_local_source_version(source),
        }
    }

    fn publish_late_local_source(&self, transfer: crate::TransferSnapshot) -> bool {
        match self {
            Self::Primary(renderer) => renderer.publish_late_local_source(transfer),
            Self::Secondary(renderer) => renderer.publish_late_local_source(transfer),
        }
    }

    fn freeze_source_publication_boundary(&self) {
        match self {
            Self::Primary(renderer) => renderer.freeze_source_publication_boundary(),
            Self::Secondary(renderer) => renderer.freeze_source_publication_boundary(),
        }
    }

    fn export_transfer_image(&self, texture: &TextureCache) -> Option<crate::TransferImage> {
        match self {
            Self::Primary(renderer) => renderer.export_transfer_image(texture),
            Self::Secondary(renderer) => renderer.export_transfer_image(texture),
        }
    }

    fn import_transfer_image(&self, image: &crate::TransferImage) -> Option<TextureCache> {
        match self {
            Self::Primary(renderer) => renderer.import_transfer_image(image),
            Self::Secondary(renderer) => renderer.import_transfer_image(image),
        }
    }

    fn complete_source_transfer(
        &self,
        transfer: crate::TransferSnapshot,
        textures: &[TextureCache],
    ) -> bool {
        match self {
            Self::Primary(renderer) => renderer.complete_source_transfer(transfer, textures),
            Self::Secondary(renderer) => renderer.complete_source_transfer(transfer, textures),
        }
    }
}

/// What `TinySkiaCompositor::present` does with the frame `renderer` drew,
/// short of the window: the frame ends, the store's frame begins, and the
/// frame is drawn over `pixels` by luminate's present (`soft_present`), the
/// buffer showing the frame presented `age` presents ago. Backs
/// `crate::testing::SoftwarePresent`. Returns the frame's error, if it is
/// not to be shown (nothing is drawn then).
#[cfg(feature = "tiny-skia")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn present_software(
    renderer: &mut Renderer,
    history: &mut crate::soft_present::History,
    pixels: &mut [u32],
    clip_mask: &mut tiny_skia::Mask,
    age: u8,
    viewport: &iced_graphics::Viewport,
    background: Color,
) -> Result<(), crate::FrameError> {
    #[cfg(feature = "wgpu")]
    let Renderer::Secondary(half) = renderer else {
        panic!("a software present of a wgpu renderer");
    };
    #[cfg(not(feature = "wgpu"))]
    let half = renderer;

    half.finish_frame(viewport.physical_size(), viewport.scale_factor())?;
    half.finish_soft_segments(
        viewport.physical_size(),
        viewport.scale_factor(),
        background,
    );
    let _ = history.draw(
        half.inner_mut().real(),
        pixels,
        clip_mask,
        age,
        viewport,
        background,
    );
    half.store_frame_boundary();
    Ok(())
}

/// A software [`Renderer`] with cache storage; needs neither a GPU nor an
/// executor. Backs `crate::testing::headless_tiny_skia`.
#[cfg(feature = "tiny-skia")]
pub(crate) fn headless_tiny_skia() -> Renderer {
    let half = TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.0));

    #[cfg(feature = "wgpu")]
    let renderer = Renderer::Secondary(half);
    #[cfg(not(feature = "wgpu"))]
    let renderer = half;

    renderer
}

/// Blurs run by this renderer's store. Diagnostics only; backs
/// `crate::testing::blur_count`.
pub(crate) fn blur_count(renderer: &Renderer) -> u64 {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.blur_count(),
            Renderer::Secondary(renderer) => renderer.store.blur_count(),
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        renderer.store.blur_count()
    }
}

/// Software resamples run by this renderer's store; `0` on wgpu.
/// Diagnostics only.
pub(crate) fn resample_count(renderer: &Renderer) -> u64 {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(_) => 0,
            Renderer::Secondary(renderer) => renderer.store.resample_count(),
        }
    }
    #[cfg(all(feature = "tiny-skia", not(feature = "wgpu")))]
    {
        renderer.store.resample_count()
    }
    #[cfg(all(feature = "wgpu", not(feature = "tiny-skia")))]
    {
        let _ = renderer;
        0
    }
}

/// The GPU context of a wgpu renderer, for tests that drive the device.
#[cfg(all(test, feature = "wgpu"))]
#[allow(
    clippy::unnecessary_wraps,
    reason = "single-backend tests share the optional GPU context interface with fallback-renderer tests"
)]
pub(crate) fn gpu_for_tests(renderer: &Renderer) -> Option<&crate::record::GpuContext> {
    #[cfg(feature = "tiny-skia")]
    {
        match renderer {
            Renderer::Primary(renderer) => Some(renderer.store.gpu()),
            Renderer::Secondary(_) => None,
        }
    }
    #[cfg(not(feature = "tiny-skia"))]
    {
        Some(renderer.store.gpu())
    }
}

/// The bytes of the texture behind `view`, `size` texels, rows packed.
#[cfg(all(test, feature = "wgpu", feature = "tiny-skia"))]
pub(crate) fn read_back_for_tests(
    gpu: &crate::record::GpuContext,
    view: &wgpu::TextureView,
    size: Size<u32>,
) -> Vec<u8> {
    read_back(gpu, view, size)
}

/// The stored texels of `id`'s texture, premultiplied RGBA: see
/// `testing::texture_bytes`.
pub(crate) fn texture_bytes(
    renderer: &Renderer,
    id: crate::TextureCacheId,
) -> Option<(Size<u32>, Vec<u8>)> {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.texture_bytes(id),
            Renderer::Secondary(renderer) => renderer.store.texture_bytes(id),
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        renderer.store.texture_bytes(id)
    }
}

/// The application publication domain and never-reused snapshot-store
/// identity of the top-level renderer. Nested renderers share both through
/// their owning window store.
pub(crate) fn publication_owner(renderer: &Renderer) -> (&Arc<crate::publication::Domain>, usize) {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => (
                renderer.store.publication_domain(),
                renderer.store.snapshots().id(),
            ),
            Renderer::Secondary(renderer) => (
                renderer.store.publication_domain(),
                renderer.store.snapshots().id(),
            ),
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        (
            renderer.store.publication_domain(),
            renderer.store.snapshots().id(),
        )
    }
}

/// See `testing::write_texture_bytes`.
#[cfg(feature = "wgpu")]
pub(crate) fn write_texture_bytes(
    renderer: &mut Renderer,
    cache: &crate::TextureCache,
    size: Size<u32>,
    bytes: &[u8],
) -> bool {
    #[cfg(feature = "tiny-skia")]
    let Renderer::Primary(renderer) = renderer else {
        return false;
    };
    let _ = TextureRenderer::record(renderer, cache, size, 1.0, |_| {});
    renderer.store.write_texture_bytes(cache.id(), bytes)
}

/// See `testing::times_passes` (D46).
#[cfg(feature = "wgpu")]
pub(crate) fn times_passes(renderer: &Renderer) -> bool {
    #[cfg(feature = "tiny-skia")]
    let Renderer::Primary(renderer) = renderer else {
        return false;
    };
    renderer
        .store
        .gpu()
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
}

/// See `testing::present_to`.
#[cfg(feature = "wgpu")]
pub(crate) fn present_to(
    renderer: &mut Renderer,
    size: Size<u32>,
    scale_factor: f32,
    background: Color,
    format: wgpu::TextureFormat,
) -> Option<Vec<u8>> {
    #[cfg(feature = "tiny-skia")]
    let Renderer::Primary(renderer) = renderer else {
        return None;
    };
    let finished = renderer.finish_frame(size, scale_factor);
    match finished {
        Ok(()) | Err(crate::FrameError::InvalidScale(_)) => {}
        Err(error) => {
            frame_mismatch(&error);
            return None;
        }
    }
    let store = Arc::clone(&renderer.store);
    let gpu = store.gpu();
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("iced_texture_cache test presentation target"),
        size: wgpu::Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        // Match a copyable window, including exact destination corrections.
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let viewport = iced_graphics::Viewport::with_physical_size(size, scale_factor);
    let mut presenter = crate::blend::Presenter::new();
    crate::compositor::present_frame(
        renderer,
        gpu,
        &mut presenter,
        &target,
        &viewport,
        background,
    );
    renderer.store_frame_boundary();
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    Some(read_back(gpu, &view, size))
}

/// The format of `id`'s texture on wgpu: see `testing::texture_format`.
#[cfg(feature = "wgpu")]
pub(crate) fn texture_format(
    renderer: &Renderer,
    id: crate::TextureCacheId,
) -> Option<wgpu::TextureFormat> {
    #[cfg(feature = "tiny-skia")]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.texture_format(id),
            Renderer::Secondary(_) => None,
        }
    }
    #[cfg(not(feature = "tiny-skia"))]
    {
        renderer.store.texture_format(id)
    }
}

/// The bytes of the texture behind `view`, `size` texels, rows packed (as
/// many bytes a texel as its format holds), a blocking read-back, counted
/// (`testing::synchronous_readbacks`).
#[cfg(feature = "wgpu")]
pub(crate) fn read_back(
    gpu: &crate::record::GpuContext,
    view: &wgpu::TextureView,
    size: Size<u32>,
) -> Vec<u8> {
    let texel = view.texture().format().block_copy_size(None).unwrap_or(4);
    let row = (size.width * texel).div_ceil(256) * 256;
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row) * u64::from(size.height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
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
    gpu.queue.submit(Some(encoder.finish()));
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    // The crate's one blocking read-back: counted, so that a test can tell a
    // frame made none (`testing::synchronous_readbacks`).
    crate::diagnostics::add(|local| &local.sync_readbacks, 1);
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let mapped = buffer.slice(..).get_mapped_range();
    let width = size.width as usize * texel as usize;
    let mut out = Vec::with_capacity(width * size.height as usize);
    for y in 0..size.height {
        let start = y as usize * row as usize;
        out.extend_from_slice(&mapped[start..start + width]);
    }
    out
}

/// Waits for the GPU's area-hash readings in flight. Tests only.
pub(crate) fn settle_hashes(renderer: &Renderer) {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        if let Renderer::Primary(renderer) = renderer {
            renderer.store.settle();
        }
    }
    #[cfg(all(feature = "wgpu", not(feature = "tiny-skia")))]
    {
        renderer.store.settle();
    }
    #[cfg(not(feature = "wgpu"))]
    {
        let _ = renderer;
    }
}

/// Textures the renderer's store holds. Diagnostics only.
pub(crate) fn holds_texture(renderer: &Renderer, id: crate::TextureCacheId) -> bool {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.holds(id),
            Renderer::Secondary(renderer) => renderer.store.holds(id),
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        renderer.store.holds(id)
    }
}

/// The address of the renderer's texture store. Diagnostics only
/// (`testing::store_address`).
pub(crate) fn store_address(renderer: &Renderer) -> usize {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => Arc::as_ptr(&renderer.store) as usize,
            Renderer::Secondary(renderer) => Arc::as_ptr(&renderer.store) as usize,
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        Arc::as_ptr(&renderer.store) as usize
    }
}

/// Texture versions kept for a draw of the frame they were replaced in:
/// ever kept, and still alive. Only `wgpu` keeps any: see
/// `WgpuCacheStore::reusable`.
#[allow(clippy::missing_const_for_fn)] // const only without `wgpu`
pub(crate) fn retained_versions(renderer: &Renderer) -> (u64, usize) {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.retained_versions(),
            Renderer::Secondary(_) => (0, 0),
        }
    }
    #[cfg(all(feature = "wgpu", not(feature = "tiny-skia")))]
    {
        renderer.store.retained_versions()
    }
    #[cfg(all(not(feature = "wgpu"), feature = "tiny-skia"))]
    {
        let _ = renderer;
        (0, 0)
    }
}

pub(crate) fn texture_count(renderer: &Renderer) -> usize {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.texture_count(),
            Renderer::Secondary(renderer) => renderer.store.texture_count(),
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        renderer.store.texture_count()
    }
}

/// The bytes the wgpu store's CSS filter pools hold between runs; `0` on
/// tiny-skia. Diagnostics only.
pub(crate) fn filter_pool_bytes(renderer: &Renderer) -> u64 {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.filter_pool_bytes(),
            Renderer::Secondary(_) => 0,
        }
    }
    #[cfg(all(feature = "wgpu", not(feature = "tiny-skia")))]
    {
        renderer.store.filter_pool_bytes()
    }
    #[cfg(not(feature = "wgpu"))]
    {
        let _ = renderer;
        0
    }
}

/// Whether `size` is past the simulated maximum texture side, if any: see
/// `testing::simulate_max_texture_size` (a setting of the drawing thread).
fn past_simulated_limit(size: Size<u32>) -> bool {
    crate::diagnostics::settings()
        .max_texture_size
        .is_some_and(|max| size.width.max(1) > max || size.height.max(1) > max)
}

/// Whether tiles are forced on for `size`: see `testing::force_tiles` (a
/// setting of the drawing thread).
fn tiles_forced(size: Size<u32>) -> bool {
    crate::diagnostics::settings().force_tiles
        && (size.width as f32 > crate::node::TILE_TEXELS
            || size.height as f32 > crate::node::TILE_TEXELS)
}

/// Gradient snapshot tiles held by the rasters this renderer's store drew.
/// Diagnostics only.
pub(crate) fn snapshot_tiles(renderer: &Renderer) -> usize {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.grids.live_tiles(),
            Renderer::Secondary(renderer) => renderer.store.grids.live_tiles(),
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        renderer.store.grids.live_tiles()
    }
}

/// Live derived blur textures. Diagnostics only.
pub(crate) fn derived_len(renderer: &Renderer) -> usize {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.derived_len(),
            Renderer::Secondary(renderer) => renderer.store.derived_len(),
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        renderer.store.derived_len()
    }
}

/// The logical-to-device map of a renderer: `d = p·scale + offset`, from
/// the inherited transformation (iced's are scale and translation) and the
/// device scale factor.
fn device_map(transformation: Transformation, scale_factor: f32) -> (f32, [f32; 2]) {
    let translation = transformation.translation();
    (
        transformation.scale_factor() * scale_factor,
        [translation.x * scale_factor, translation.y * scale_factor],
    )
}

/// The device pixels a paint may touch: its own pixels within every open
/// clip, the recording target, the viewport the renderer was reset to and
/// the widget's visible area. The viewport bounds what is drawn directly
/// (into no texture) as the target bounds a recording: a paint billions of
/// pixels across rasterises only what a frame can show.
#[allow(clippy::too_many_arguments)] // one paint's placement and every bound on it
fn visible_pixels(
    device: &crate::gradient::Device,
    visible: Option<Rectangle>,
    clips: &[(Rectangle, ClipKind)],
    target: Option<Size<u32>>,
    viewport: Option<Rectangle>,
    scale: f32,
    offset: [f32; 2],
    scale_factor: f32,
) -> Option<[i32; 4]> {
    use crate::gradient::{device_rect, intersect};
    let mut pixels = device.pixels;
    if let Some(viewport) = viewport {
        pixels = intersect(pixels, device_rect(viewport, scale_factor, [0.0, 0.0]))?;
    }
    for (clip, _) in clips {
        pixels = intersect(pixels, device_rect(*clip, scale_factor, [0.0, 0.0]))?;
    }
    if let Some(size) = target {
        let side = |v: u32| i32::try_from(v).unwrap_or(i32::MAX);
        pixels = intersect(pixels, [0, 0, side(size.width), side(size.height)])?;
    }
    if let Some(visible) = visible {
        pixels = intersect(pixels, device_rect(visible, scale, offset))?;
    }
    Some(pixels)
}

#[cfg(feature = "wgpu")]
impl crate::GradientRenderer for WgpuRenderer {
    fn gradient_encoding(&self) -> iced_animate::gradient::Encoding {
        // Linear light, as the caches and the surface blend (D62).
        iced_animate::gradient::Encoding::Linear
    }

    fn to_layer(&self) -> Option<iced_core::Transformation> {
        crate::layer_context::to_layer(self)
    }

    fn draw_gradient(&mut self, paint: &crate::GradientPaint, cache: &crate::GradientCache) {
        use crate::gradient::gpu::GradientMode;
        use iced_wgpu::primitive::Renderer as _;
        if self.keep(|| crate::display_list::Command::Gradient(paint.clone(), cache.clone())) {
            return;
        }
        if !self.draws() || !self.bounded() {
            return;
        }
        self.store.grids.note(paint.terms());
        // The primitive is placed on whole device pixels (outwards), so
        // iced's scissor (its rounded bounds) never cuts the anti-aliased
        // edge pixels; the shader computes coverage itself.
        let (scale, offset) = device_map(self.transformations.current(), self.scale_factor);
        let Some(device) = paint.device(scale, offset) else {
            return;
        };
        let Some(pixels) = visible_pixels(
            &device,
            paint.visible(),
            &[],
            None,
            self.viewport,
            scale,
            offset,
            self.scale_factor,
        ) else {
            return;
        };
        // In the inherited transformation's space (iced applies it to the
        // primitive's bounds): device / scale_factor, untransformed.
        let transformation = self.transformations.current();
        let t = transformation.translation();
        let k = transformation.scale_factor();
        let root = crate::gradient::logical(pixels, self.scale_factor, [0.0, 0.0]);
        // D69: a viewport wgpu accepts (`viewport_safe`), in the same
        // logical units: the bounds and the primitive's own `logical` move
        // together, so its placement (their ratio and offset) is unchanged,
        // and iced's rounded scissor is still `pixels`.
        let root = {
            #[allow(clippy::cast_precision_loss)] // whole device pixels
            let device = Rectangle::new(
                Point::new(0.0, 0.0),
                Size::new(
                    pixels[2].saturating_sub(pixels[0]) as f32,
                    pixels[3].saturating_sub(pixels[1]) as f32,
                ),
            );
            let safe = viewport_safe(device, self.store.gpu().max_texture_dimension);
            let (x, y) = (safe.x / self.scale_factor, safe.y / self.scale_factor);
            if x == 0.0 && y == 0.0 {
                root
            } else {
                Rectangle {
                    x: root.x + x,
                    y: root.y + y,
                    width: root.width - 2.0 * x,
                    height: root.height - 2.0 * y,
                }
            }
        };
        let bounds = Rectangle {
            x: (root.x - t.x) / k,
            y: (root.y - t.y) / k,
            width: root.width / k,
            height: root.height / k,
        };
        let mode = if self.store.headless() {
            GradientMode::Immediate
        } else if self.store.gpu().is_lavapipe {
            GradientMode::Raster
        } else {
            GradientMode::Background
        };
        let primitive = crate::gradient::gpu::GradientPrimitive::new(
            paint,
            bounds,
            mode,
            std::sync::Arc::clone(&cache.waiting),
            self.store.gradient_frame(),
        );
        let primitive = match self
            .target
            .as_ref()
            .and_then(|target| target.gradient.as_ref())
        {
            Some(recording) => primitive.in_recording(&cache.retained_rasters, recording),
            None => primitive,
        };
        // D70: in a layer of its own, as every composite is (`draw_cached`):
        // iced draws a layer's own primitives before the layers opened in it,
        // so a gradient drawn into the current layer after a composite would
        // land under it. Its own layer, cut to the clip it is drawn in (iced
        // does not cut a layer to its parent's), keeps the order of the calls.
        let layer = match self.clips.last() {
            Some((clip, _)) => {
                let Some(cut) = (bounds * transformation).intersection(clip) else {
                    return;
                };
                cut * transformation.inverse()
            }
            None => bounds,
        };
        self.with_layer(layer, |renderer| {
            renderer.drawing().draw_primitive(bounds, primitive);
        });
    }
}

#[cfg(feature = "tiny-skia")]
fn root_findings_point() -> Option<(i32, i32)> {
    static POINT: std::sync::OnceLock<Option<(i32, i32)>> = std::sync::OnceLock::new();
    *POINT.get_or_init(|| {
        let value = std::env::var("LUMINATE_TRACE_FINDINGS_ROOT_POINT").ok()?;
        let (x, y) = value.split_once(',')?;
        Some((x.parse().ok()?, y.parse().ok()?))
    })
}

#[cfg(feature = "tiny-skia")]
impl TinySkiaRenderer {
    /// Freezes the D44 native mip windows demanded by every deferred
    /// snapshot plane before the run can outlive or rerecord its source.
    /// The prepared value is shared by storage pieces with the same exact
    /// source map; coverage and centre ownership stay on the original
    /// planes (D83).
    fn prepare_run_snapshots(
        &mut self,
        run: &mut crate::runs::Run,
        to_device: Affine,
    ) -> Result<(), crate::TextureCacheId> {
        type PreparedSnapshot = (
            *const crate::snapshot_mip::Pixels,
            Option<[f32; 4]>,
            crate::read::ReadMap,
            (i32, i32),
            Size<u32>,
            Arc<crate::snapshot_mip::Prepared>,
        );
        let Some(shown) = self.shown_device() else {
            return Ok(());
        };
        let Some(run_device) = to_device.bounds_of(run.clip).intersection(&shown) else {
            return Ok(());
        };
        let mut prepared: Vec<PreparedSnapshot> = Vec::new();
        for element in &mut run.elements {
            let plane = &mut element.plane;
            let Some(sampling) = plane.snapshot.clone() else {
                continue;
            };
            let Some(texture_size) = self.store.texture_size(plane.cache.id()) else {
                return Err(plane.cache.id());
            };
            let Some(read) = crate::sampling::WindowRead::new(plane, to_device, texture_size)
                .map(|read| read.read)
            else {
                return Err(plane.cache.id());
            };
            let projected = (iced_animate::transform::Homography::from(to_device)
                * plane.transform.flatten())
            .bounds_of(plane.content);
            let Some(raster) = projected
                .intersection(&run_device)
                .map(whole_pixels)
                .filter(|raster| raster.width >= 1.0 && raster.height >= 1.0)
            else {
                continue;
            };
            let origin = (raster.x as i32, raster.y as i32);
            let size = Size::new(raster.width as u32, raster.height as u32);
            let identity = Arc::as_ptr(&sampling.pixels);
            let value = prepared
                .iter()
                .find(|(pixels, clip, map, at, extent, _)| {
                    *pixels == identity
                        && *clip == sampling.source_clip
                        && *map == read
                        && *at == origin
                        && *extent == size
                })
                .map(|(_, _, _, _, _, value)| Arc::clone(value))
                .or_else(|| {
                    sampling
                        .pixels
                        .prepare_cpu_read(self, &sampling, read, origin, size)
                        .map(Arc::new)
                })
                .ok_or(plane.cache.id())?;
            if !prepared
                .iter()
                .any(|(_, _, _, _, _, old)| Arc::ptr_eq(old, &value))
            {
                prepared.push((
                    identity,
                    sampling.source_clip,
                    read,
                    origin,
                    size,
                    Arc::clone(&value),
                ));
            }
            plane.snapshot_prepared = Some(value);
        }
        Ok(())
    }

    /// Freezes every texture sampled after a software run's ordering point.
    /// A cache handle may be re-recorded before presentation; a deferred
    /// run must retain the exact version it accepted, and an unavailable
    /// sample is an explicit render failure rather than transparent black.
    fn freeze_run_sources(&self, run: &mut crate::runs::Run) -> Result<(), crate::TextureCacheId> {
        fn one(
            store: &crate::record::TinySkiaCacheStore,
            frozen: &mut std::collections::HashMap<crate::TextureCacheId, TextureCache>,
            cache: &TextureCache,
            _role: &'static str,
        ) -> Result<TextureCache, crate::TextureCacheId> {
            if let Some(cache) = frozen.get(&cache.id()) {
                return Ok(cache.clone());
            }
            let Some(retained) = store.freeze_texture(cache) else {
                return Err(cache.id());
            };
            frozen.insert(cache.id(), retained.clone());
            Ok(retained)
        }

        let mut frozen = std::collections::HashMap::new();
        for element in &mut run.elements {
            element.plane.cache = one(&self.store, &mut frozen, &element.plane.cache, "plane")?;
            let Some(glass) = element.plane.glass.as_mut() else {
                continue;
            };
            // P pieces carry a deliberately empty boxed Reader so the one
            // real Reader element owns the group's backdrop footprint. It
            // has no geometry and is never sampled; its cache may already
            // have left the store. Sampling-only witnesses and every
            // nonempty Reader remain genuine deferred dependencies.
            let empty_reader = glass.picture.is_some()
                && !glass.reader.sample_only
                && glass.reader.bounds.width == 0.0
                && glass.reader.bounds.height == 0.0
                && glass.reader.content.width == 0.0
                && glass.reader.content.height == 0.0;
            if !empty_reader {
                glass.reader.cache = one(&self.store, &mut frozen, &glass.reader.cache, "reader")?;
            }
            // Prepared backdrops sample their immutable published windows,
            // not the compatibility source handle carried by the plane. A
            // first-frame unavailable named source samples no texture, so
            // a multipart surface needs no aggregate store for this handle.
            // Named and Root backdrops still depend on their selected source.
            if !matches!(
                glass.backdrop,
                crate::runs::GlassBackdrop::Prepared(_)
                    | crate::runs::GlassBackdrop::NamedPrepared(_)
                    | crate::runs::GlassBackdrop::NamedTransparent
            ) {
                glass.source = one(&self.store, &mut frozen, &glass.source, "source")?;
            }
            if let Some(picture) = &mut glass.picture {
                *picture = one(&self.store, &mut frozen, picture, "picture")?;
            }
            if let Some(filter) = glass.post_filter.as_mut() {
                let filter = Arc::make_mut(filter);
                filter.local_reader.cache = one(
                    &self.store,
                    &mut frozen,
                    &filter.local_reader.cache,
                    "post reader",
                )?;
                for plane in &mut filter.local_pictures {
                    plane.cache = one(&self.store, &mut frozen, &plane.cache, "post picture")?;
                }
            }
            match &mut glass.backdrop {
                crate::runs::GlassBackdrop::Named(named) => {
                    named.cache = one(&self.store, &mut frozen, &named.cache, "named")?;
                }
                crate::runs::GlassBackdrop::Prepared(published)
                | crate::runs::GlassBackdrop::NamedPrepared(published) => {
                    for part in &mut published.picture.parts {
                        part.cache = one(&self.store, &mut frozen, &part.cache, "prepared part")?;
                    }
                }
                crate::runs::GlassBackdrop::NamedTransparent | crate::runs::GlassBackdrop::Root => {
                }
            }
        }
        Ok(())
    }

    fn reset_segments(&mut self) {
        let discarded = !self.soft_segments.is_empty();
        self.soft_segments.reset();
        if discarded {
            // A rejected frame drops its deferred source copies on redraw.
            self.store.retire_frozen();
        }
    }

    /// Resolves held software runs only after the real initial destination
    /// is known, then captures the complete frame through stock iced.
    fn capture_backend(
        &mut self,
        physical: Size<u32>,
        scale_factor: f32,
        background: Color,
    ) -> Vec<u8> {
        self.finish_soft_segments(physical, scale_factor, background);
        Headless::screenshot(&mut self.inner, physical, scale_factor, background)
    }

    /// Resolves at the tape's existing native ordering boundaries. Ordinary Root
    /// reads the actual prefix. An admitted later authored run reads independently
    /// retained scope pixels and preserves the opening underlay in the exact store.
    pub(crate) fn finish_soft_segments(
        &mut self,
        physical: Size<u32>,
        scale_factor: f32,
        background: Color,
    ) {
        use crate::runs::AuthoredRunScope;
        use crate::tape::{NativeReplay, ResolveHistory, ResolvedImages};

        let replacement = TapeRenderer::new(self.store.new_renderer());
        let mut inner = std::mem::replace(&mut self.inner, replacement);
        self.store.trace_entries("before-soft-resolve");
        let mut released_deferred = false;
        let itinerary = if self.soft_segments.may_replay_scope_history() {
            inner.history_itinerary(|token| self.soft_segments.scope(token))
        } else {
            Vec::new()
        };
        let mut companion = (!itinerary.is_empty()).then(|| self.store.new_renderer());
        let replay = companion.as_mut().map(|renderer| NativeReplay {
            itinerary: &itinerary,
            renderer,
        });
        inner.end_frame_resolving_with_history(
            physical,
            scale_factor,
            background,
            replay,
            |token, prefix, history| {
                let Some(mut deferred) = self.soft_segments.take(token) else {
                    log::error!("software composition segment {token} has no retained run payload");
                    return ResolvedImages::default();
                };
                released_deferred = true;
                let first = deferred.authored_scope.and_then(AuthoredRunScope::first);
                let (rgba, continued, destination) = match &history {
                    ResolveHistory::Continued { scope, outside } => {
                        let owner = deferred
                            .authored_scope
                            .expect("checked scope itinerary")
                            .root();
                        (
                            Arc::clone(scope),
                            Some(crate::runs::SoftHistory {
                                scope: owner,
                                actual: Arc::from(prefix),
                                outside: Arc::clone(outside),
                            }),
                            SoftGroupDestination::Continued(outside),
                        )
                    }
                    _ => (
                        Arc::from(prefix),
                        None,
                        if first.is_some() {
                            SoftGroupDestination::Opening
                        } else {
                            SoftGroupDestination::Actual
                        },
                    ),
                };
                self.soft_segments.prefix = Some(crate::runs::SoftPrefix {
                    rgba,
                    authored_scope: first,
                    continued,
                    size: physical,
                    grid: deferred.grid,
                });
                let resolved =
                    crate::glass_graph::resolve_run(self, &mut deferred.run, deferred.to_device);
                self.soft_segments.prefix = None;
                match resolved {
                    Ok(_) => {
                        let raster = |prefix: &[u8], destination: SoftGroupDestination<'_>| {
                            self.raster_resolved_frame(
                                &deferred.run,
                                deferred.to_device,
                                deferred.scale,
                                prefix,
                                (physical, scale_factor),
                                deferred.grid,
                                destination,
                            )
                        };
                        let actual = raster(prefix, destination);
                        let seed = matches!(history, ResolveHistory::Opening)
                            .then(|| raster(&vec![0; prefix.len()], SoftGroupDestination::Actual));
                        ResolvedImages { actual, seed }
                    }
                    Err(error) => {
                        log::error!("deferred software composition run not drawn: {error}");
                        ResolvedImages::default()
                    }
                }
            },
        );
        self.inner = inner;
        // Every software presentation, screenshot and nested recording ends
        // here, including frames without a glass segment. Dead pane owners
        // must not leave their cache entries waiting for another reader.
        let frame = self.soft_segments.frame();
        let _ = self.soft_segments.cache.finish(frame);
        if released_deferred {
            self.store.retire_frozen();
        }
        self.store.trace_entries("after-soft-resolve");
        debug_assert!(
            self.soft_segments.is_empty(),
            "every deferred software run has an ordering marker"
        );
    }

    /// The complete actual target after one resolved run, ready to reseed
    /// iced before later operations. Every run pixel is folded directly
    /// over its captured destination; no transparent intermediate is
    /// composited back over that destination.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn nested_root_backdrop_soft(
        &self,
        run: &crate::runs::Run,
        scene: &crate::glass_graph::RunScene,
        plan: &crate::glass_graph::Plan,
        dense: usize,
        node: &crate::glass_graph::PlanNode,
        to_device: Affine,
        prefix: &crate::runs::SoftPrefix,
        cache: &crate::glass_graph::RunCache<crate::glass_graph::soft::CachedPicture>,
        region: crate::glass_graph::Tile,
    ) -> Result<crate::glass_graph::soft::Picture, crate::glass_graph::ResolveError> {
        use crate::coverage::{Q, q64};
        use crate::glass_graph::{ResolveError, soft};
        use crate::resample::Kernel;

        let grouped = crate::glass_graph::prepare_group_planes(run)?;
        let mut planes = grouped.planes;

        // A nested post-filter group contributes its retained G picture as
        // the Picture role. Its Reader role is the independently retained F
        // lattice, mapped through the role's canonical pre-warp geometry.
        // No C store is reconstructed here.
        let mut reader_pictures = vec![None; planes.len()];
        let mut available = vec![true; planes.len()];
        for (plane, role) in grouped.roles.iter().enumerate() {
            let Some(group) = &role.group else { continue };
            let child = node
                .children
                .iter()
                .find(|(glass, _)| *glass == group.identity)
                .map(|(_, child)| *child);
            match group.role {
                crate::coverage::run::GroupRole::Reader => {
                    let Some(child) = child else {
                        available[plane] = false;
                        continue;
                    };
                    let picture = cache
                        .picture(run.root.id(), scene, &plan.nodes[child])
                        .and_then(|picture| picture.stored.clone())
                        .ok_or(ResolveError::MissingNested {
                            glass: group.identity,
                            px: region.x0,
                            py: region.y0,
                        })?;
                    reader_pictures[plane] = Some(picture);
                }
                crate::coverage::run::GroupRole::Picture
                    if matches!(
                        group.mode,
                        crate::coverage::run::GroupMode::FilteredGroup
                            | crate::coverage::run::GroupMode::NamedFilteredGroup
                    ) =>
                {
                    let Some(child) = child else {
                        available[plane] = false;
                        continue;
                    };
                    let picture = cache
                        .picture(run.root.id(), scene, &plan.nodes[child])
                        .and_then(|picture| picture.stored.as_ref())
                        .and_then(|picture| {
                            role.post.and_then(|post| picture.post.get(post).cloned())
                        })
                        .ok_or(ResolveError::MissingNested {
                            glass: group.identity,
                            px: region.x0,
                            py: region.y0,
                        })?;
                    planes[plane].cache = picture;
                }
                crate::coverage::run::GroupRole::Picture => {}
            }
        }

        let full = Rectangle::new(
            Point::new(prefix.grid.0 as f32, prefix.grid.1 as f32),
            Size::new(prefix.size.width as f32, prefix.size.height as f32),
        );
        let prepared = crate::context::prepare(&planes, to_device, self.scale_factor, full)
            .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
        let all_exact = crate::context::exact_elements(&planes, to_device);
        let pane = all_exact
            .iter()
            .find(|element| {
                grouped.roles[element.plane]
                    .group
                    .as_ref()
                    .is_some_and(|group| {
                        group.identity == dense
                            && group.role == crate::coverage::run::GroupRole::Reader
                    })
            })
            .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
        let marker_footprint = crate::coverage::geometry::reader_marker(
            [region.x0, region.y0, region.x1, region.y1],
            &pane.footprint,
        )
        .map_err(|_| ResolveError::InvalidPicture { region, bytes: 0 })?
        .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
        let marker_plane = planes.len();
        let mut marker =
            crate::context::certified::Element::new(marker_plane, marker_footprint, pane.class)
                .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
        marker.block = pane.block;
        marker.painting = grouped.roles[pane.plane].painting;

        let mut exact: Vec<_> = all_exact
            .into_iter()
            .filter(|element| {
                available[element.plane]
                    && !grouped.roles[element.plane]
                        .group
                        .as_ref()
                        .is_some_and(|group| node.excluded.contains(group.identity))
            })
            .map(|mut element| {
                element.painting = grouped.roles[element.plane].painting;
                element
            })
            .collect();
        let marker_index = exact.len();
        exact.push(marker);

        let elements: Vec<_> = exact
            .iter()
            .map(|element| crate::coverage::run::RunElement {
                footprint: &element.footprint,
                block: element.block,
                op: if element.plane == marker_plane {
                    crate::coverage::run::ElementOp::Over
                } else {
                    match planes[element.plane].op {
                        crate::runs::RunOp::Over => crate::coverage::run::ElementOp::Over,
                        crate::runs::RunOp::Replace { opacity } => {
                            crate::coverage::run::ElementOp::Replace {
                                opacity: crate::coverage::q32(opacity.clamp(0.0, 1.0))
                                    .expect("finite prepared opacity"),
                            }
                        }
                    }
                },
            })
            .collect();
        let paintings: Vec<_> = exact.iter().map(|element| element.painting).collect();
        let groups: Vec<_> = exact
            .iter()
            .map(|element| {
                (element.plane != marker_plane)
                    .then(|| grouped.roles[element.plane].group.clone())
                    .flatten()
            })
            .collect();
        let mut caches: Vec<_> = planes.iter().map(|plane| plane.cache.clone()).collect();
        let mut reader_maps = vec![None; planes.len()];
        for (plane, picture) in reader_pictures.iter().enumerate() {
            let Some(picture) = picture else { continue };
            let role = &grouped.roles[plane];
            let glass = run.elements[role.original]
                .plane
                .glass
                .as_ref()
                .expect("prepared grouped role");
            let original_to_device = crate::read::Map64::from_affine(to_device)
                .then_after(crate::read::Map64::from_plane(glass.reader.transform));
            let final_to_device = crate::read::Map64::from_affine(to_device)
                .then_after(crate::read::Map64::from_plane(planes[plane].transform));
            let final_to_original = final_to_device.then_after(
                original_to_device
                    .inverse()
                    .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?,
            );
            let mut parts = Vec::with_capacity(picture.parts.len());
            for part in &picture.parts {
                let texture_to_final = final_to_original.then_after(part.to_device);
                let layer = Rectangle::with_size(Size::new(
                    part.size.width as f32,
                    part.size.height as f32,
                ));
                let read = crate::read::ReadMap::new(
                    texture_to_final,
                    layer,
                    (part.size.width as f32, part.size.height as f32),
                )
                .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
                let texture = caches.len();
                caches.push(part.cache.clone());
                parts.push((texture, read, part.size, part.storage, part.owned));
            }
            reader_maps[plane] = Some(parts);
        }

        let result = self.store.with_textures(&caches, |textures| {
            soft::picture(region, &|px, py| {
                let mut samples = Vec::with_capacity(exact.len());
                for element in &exact {
                    if element.plane == marker_plane {
                        samples.push(std::array::from_fn(|_| Q::from_integer(0.into())));
                        continue;
                    }
                    let plane = element.plane;
                    let rgba = if let Some(parts) = &reader_maps[plane] {
                        let Some((texture, _read, size, _storage, _owned, x, y)) = parts
                            .iter()
                            .find_map(|(texture, read, size, storage, owned)| {
                                let (x, y) = read.eval((i64::from(px), i64::from(py)))?;
                                let gx = x + storage[0] as f32;
                                let gy = y + storage[1] as f32;
                                (gx >= owned[0] as f32
                                    && gy >= owned[1] as f32
                                    && gx < owned[2] as f32
                                    && gy < owned[3] as f32)
                                .then_some((*texture, read, *size, *storage, *owned, x, y))
                            })
                        else {
                            samples.push(std::array::from_fn(|_| Q::from_integer(0.into())));
                            continue;
                        };
                        let Some(texels) = textures[texture] else {
                            return Err(soft::Error::InvalidPicture { region, bytes: 0 });
                        };
                        let mut value = texels.sample_window(
                            Kernel::Bilinear,
                            x,
                            y,
                            (0, 0),
                            (size.width as f32, size.height as f32),
                        );
                        value.swap(0, 2);
                        value.map(f64::from)
                    } else {
                        let mut value = crate::context::sample_at(
                            &prepared,
                            &planes,
                            &textures[..planes.len()],
                            plane,
                            px,
                            py,
                        );
                        value.swap(0, 2);
                        value
                    };
                    if (std::env::var_os("LUMINATE_TRACE_CONTEXT_OPERANDS").is_some()
                        && px == 2
                        && py == 0)
                        || root_findings_point() == Some((px, py))
                    {
                        eprintln!(
                            "CONTEXT_OPERAND dense={dense} excluded={:?} plane={plane} role={:?} rgba={rgba:?}",
                            node.excluded,
                            grouped.roles[plane].group
                        );
                    }
                    let unit = Q::from_integer(255.into());
                    samples.push(
                        rgba.map(|channel| q64(channel).expect("finite canonical sample") / &unit),
                    );
                }
                let x = i64::from(px) - i64::from(prefix.grid.0);
                let y = i64::from(py) - i64::from(prefix.grid.1);
                let dst = if prefix.authored_scope.is_some()
                    || x < 0
                    || y < 0
                    || x >= i64::from(prefix.size.width)
                    || y >= i64::from(prefix.size.height)
                {
                    [0; 4]
                } else {
                    let at = (y as usize * prefix.size.width as usize + x as usize) * 4;
                    prefix.rgba[at..at + 4]
                        .try_into()
                        .expect("one prefix texel")
                };
                let unit = Q::from_integer(255.into());
                let dst = dst.map(|byte| Q::from_integer(byte.into()) / &unit);
                crate::coverage::run::evaluate_pixel_grouped(
                    &elements,
                    &paintings,
                    &groups,
                    Some(marker_index),
                    &samples,
                    &dst,
                    crate::coverage::run::Space::Encoded,
                    px,
                    py,
                )
                .map(|decided| decided.byte)
                .map_err(soft::Error::Decision)
            })
        })?;
        Ok(result)
    }

    fn post_filter_soft_group(
        &self,
        filter: &crate::runs::GroupFilter,
        filtered: &crate::runs::GlassPicture,
        to_device: Affine,
        scale: f32,
    ) -> Result<
        Vec<(crate::glass_graph::soft::Picture, TextureCache)>,
        crate::glass_graph::ResolveError,
    > {
        filter
            .parts
            .iter()
            .map(|part| self.post_filter_soft_part(filter, part, filtered, to_device, scale))
            .collect()
    }

    #[allow(
        clippy::too_many_lines,
        reason = "both bounded paths share one exact C-to-G filter and storage contract"
    )]
    fn post_filter_soft_part(
        &self,
        filter: &crate::runs::GroupFilter,
        part: &crate::runs::GroupFilterPart,
        filtered: &crate::runs::GlassPicture,
        to_device: Affine,
        scale: f32,
    ) -> Result<(crate::glass_graph::soft::Picture, TextureCache), crate::glass_graph::ResolveError>
    {
        use crate::coverage::fast::F;
        use crate::coverage::run::{
            Space, evaluate_grouped_program, evaluate_grouped_program_fast,
        };
        use crate::coverage::{Q, q64};
        use crate::glass_graph::{ResolveError, Tile, soft};
        use crate::resample::Kernel;

        let job = &part.job;
        let source_bounds = part.source_bounds;
        let dimension = |value: f32| {
            let rounded = value.round().max(1.0);
            (rounded.is_finite() && f64::from(rounded) <= f64::from(u32::MAX))
                .then_some(rounded as u32)
        };
        let source_size = dimension(source_bounds.width * job.scale())
            .zip(dimension(source_bounds.height * job.scale()))
            .map(|(width, height)| Size::new(width, height))
            .ok_or(ResolveError::InvalidPicture {
                region: Tile::new(0, 0, 0, 0),
                bytes: 0,
            })?;
        let x1 = i32::try_from(source_size.width).map_err(|_| ResolveError::InvalidPicture {
            region: Tile::new(0, 0, 0, 0),
            bytes: 0,
        })?;
        let y1 = i32::try_from(source_size.height).map_err(|_| ResolveError::InvalidPicture {
            region: Tile::new(0, 0, 0, 0),
            bytes: 0,
        })?;
        let region = Tile::new(0, 0, x1, y1);
        let to_store = Affine::with_scale(job.scale(), job.scale())
            * Affine::with_translation(Vector::new(-source_bounds.x, -source_bounds.y));
        let mut planes = Vec::with_capacity(1 + filter.local_pictures.len());
        planes.push(filter.local_reader.clone());
        planes.extend(filter.local_pictures.iter().cloned());
        let full = Rectangle::with_size(Size::new(
            source_size.width as f32,
            source_size.height as f32,
        ));
        let prepared = crate::context::prepare(&planes, to_store, scale, full)
            .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
        let one = Q::from_integer(1.into());
        let roles: Vec<_> = planes
            .iter()
            .enumerate()
            .map(|(plane, _)| crate::glass_graph::GroupPlane {
                original: 0,
                painting: 0,
                group: Some(crate::coverage::run::Group {
                    identity: 0,
                    role: if plane == 0 {
                        crate::coverage::run::GroupRole::Reader
                    } else {
                        crate::coverage::run::GroupRole::Picture
                    },
                    mode: crate::coverage::run::GroupMode::BackdropPicture,
                    opacity: one.clone(),
                }),
                post: None,
            })
            .collect();
        let local_to_global = crate::read::Map64::from_affine(to_device)
            .then_after(crate::read::Map64::from_plane(filter.local_to_run));
        let local_to_c = crate::read::Map64::from_affine(to_store);
        let c_to_global = local_to_c.then_after(
            local_to_global
                .inverse()
                .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?,
        );
        let mut caches: Vec<_> = planes.iter().map(|plane| plane.cache.clone()).collect();
        let mut filtered_parts = Vec::with_capacity(filtered.parts.len());
        for part in &filtered.parts {
            let texture_to_c = c_to_global.then_after(part.to_device);
            let filtered_layer =
                Rectangle::with_size(Size::new(part.size.width as f32, part.size.height as f32));
            let read = crate::read::ReadMap::new(
                texture_to_c,
                filtered_layer,
                (part.size.width as f32, part.size.height as f32),
            )
            .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
            let texture = caches.len();
            caches.push(part.cache.clone());
            filtered_parts.push((texture, read, part));
        }
        let g = self.store.with_textures(&caches, |textures| {
            let program = crate::context::prepare_grouped_pixels(&prepared, &roles, 0, 0)
                .map_err(soft::Error::Decision)?;
            let zero = std::array::from_fn(|_| Q::from_integer(0.into()));
            let unit = Q::from_integer(255.into());
            let pixel = |px, py| {
                let sample = |plane: usize| {
                    if plane != 0 {
                        let mut value = crate::context::sample_at(
                            &prepared,
                            &planes,
                            &textures[..planes.len()],
                            plane,
                            px,
                            py,
                        );
                        value.swap(0, 2);
                        return value;
                    }
                    let Some((filtered_texels, part, x, y)) =
                        filtered_parts.iter().find_map(|(texture, read, part)| {
                            let (x, y) = read.eval((i64::from(px), i64::from(py)))?;
                            let gx = x + part.storage[0] as f32;
                            let gy = y + part.storage[1] as f32;
                            let owned = part.owned;
                            if gx >= owned[0] as f32
                                && gy >= owned[1] as f32
                                && gx < owned[2] as f32
                                && gy < owned[3] as f32
                            {
                                textures[*texture].map(|texels| (texels, part, x, y))
                            } else {
                                None
                            }
                        })
                    else {
                        return [0.0; 4];
                    };
                    let mut value = filtered_texels.sample_window(
                        Kernel::Bilinear,
                        x,
                        y,
                        (0, 0),
                        (part.size.width as f32, part.size.height as f32),
                    );
                    value.swap(0, 2);
                    value.map(f64::from)
                };
                let samples: Vec<_> = prepared
                    .context
                    .elements
                    .iter()
                    .map(|element| {
                        if element.footprint.classify(px, py)
                            == crate::coverage::geometry::Class::Outside
                        {
                            [0.0; 4]
                        } else {
                            sample(element.plane)
                        }
                    })
                    .collect();
                let fast: Vec<_> = samples
                    .iter()
                    .map(|v| v.map(|c| F::ratio(c, 255.0)))
                    .collect();
                if let Some(byte) = evaluate_grouped_program_fast(
                    &program,
                    &fast,
                    &[F::ZERO; 4],
                    Space::Encoded,
                    px,
                    py,
                )
                .map_err(soft::Error::Decision)?
                {
                    return Ok(byte);
                }
                let exact: Vec<_> = samples
                    .into_iter()
                    .map(|v| v.map(|c| q64(c).expect("finite post-C sample") / &unit))
                    .collect();
                evaluate_grouped_program(&program, &exact, &zero, Space::Encoded, px, py)
                    .map(|decided| decided.byte)
                    .map_err(soft::Error::Decision)
            };
            if !part.streamed {
                return soft::filter_job(&soft::picture(region, &pixel)?, job);
            }

            // D4: C is one logical store, but its finite read for this G
            // window is larger than a backend texture. Evaluate C at the
            // texels the streamed executor asks for instead of allocating
            // its bounding rectangle as a pixmap. The callback crosses the
            // backend boundary once: exact group bytes are RGBA; the tiny
            // filter consumes premultiplied BGRA like `run_software`.
            let failure = std::cell::RefCell::new(None);
            let source = iced_animate::filter::chain::TexelRect::new(
                0,
                0,
                i64::from(source_size.width),
                i64::from(source_size.height),
            );
            let mut bgra = crate::effect::run_software_streamed(source, job, |x, y| {
                let Ok(px) = i32::try_from(x) else {
                    return [0; 4];
                };
                let Ok(py) = i32::try_from(y) else {
                    return [0; 4];
                };
                match pixel(px, py) {
                    Ok(mut rgba) => {
                        rgba.swap(0, 2);
                        rgba
                    }
                    Err(error) => {
                        if failure.borrow().is_none() {
                            *failure.borrow_mut() = Some(error);
                        }
                        [0; 4]
                    }
                }
            });
            if let Some(error) = failure.into_inner() {
                return Err(error);
            }
            for texel in bgra.as_chunks_mut::<4>().0 {
                texel.swap(0, 2);
            }
            let x1 = i32::try_from(job.size().width)
                .map_err(|_| soft::Error::InvalidPicture { region, bytes: 0 })?;
            let y1 = i32::try_from(job.size().height)
                .map_err(|_| soft::Error::InvalidPicture { region, bytes: 0 })?;
            soft::Picture::new(Tile::new(0, 0, x1, y1), bgra)
        })?;
        let cache = TextureCache::new();
        if !self.store.store_glass_picture(&cache, &g, job.scale()) {
            return Err(ResolveError::Allocation {
                region: g.region,
                bytes: g.rgba.len(),
            });
        }
        Ok((g, cache))
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "sample selection and the ordered fold share the captured target prefix and retained planes"
    )]
    fn raster_resolved_frame(
        &self,
        run: &crate::runs::Run,
        to_device: Affine,
        scale: f32,
        prefix: &[u8],
        target: (Size<u32>, f32),
        grid: (i32, i32),
        destination: SoftGroupDestination<'_>,
    ) -> Vec<crate::tape::SegmentImage> {
        use crate::coverage::{Q, q64};
        use crate::resample::Kernel;

        let (physical, scale_factor) = target;
        let grouped = match crate::glass_graph::prepare_group_planes(run) {
            Ok(grouped) => grouped,
            Err(error) => {
                log::error!("invalid grouped software composition run: {error}");
                return Vec::new();
            }
        };
        let planes = grouped.planes;
        let full = Rectangle::new(
            Point::new(grid.0 as f32, grid.1 as f32),
            Size::new(physical.width as f32, physical.height as f32),
        );
        let Some(shown) = to_device.bounds_of(run.clip).intersection(&full) else {
            return Vec::new();
        };
        let Some(prepared) = crate::context::prepare(&planes, to_device, scale, shown) else {
            return Vec::new();
        };
        let x0 = prepared.device.x as i32;
        let y0 = prepared.device.y as i32;
        let x1 = x0 + prepared.device.width as i32;
        let y1 = y0 + prepared.device.height as i32;
        let program =
            match crate::context::prepare_grouped_pixels(&prepared, &grouped.roles, x0, y0) {
                Ok(program) => program,
                Err(error) => {
                    log::error!("invalid grouped software composition program: {error:?}");
                    return Vec::new();
                }
            };
        let ordinary = grouped.roles.iter().all(|role| role.group.is_none())
            && planes
                .iter()
                .all(|plane| matches!(plane.op, crate::runs::RunOp::Over));
        let mut caches: Vec<_> = planes
            .iter()
            .enumerate()
            .map(|(plane, candidate)| {
                let role = &grouped.roles[plane];
                let post = role.group.as_ref().is_some_and(|group| {
                    matches!(
                        group.mode,
                        crate::coverage::run::GroupMode::FilteredGroup
                            | crate::coverage::run::GroupMode::NamedFilteredGroup
                    ) && group.role == crate::coverage::run::GroupRole::Picture
                });
                if post {
                    run.elements[role.original]
                        .plane
                        .glass
                        .as_ref()
                        .expect("post-filter role payload")
                        .filtered
                        .as_ref()
                        .and_then(|picture| role.post.and_then(|post| picture.post.get(post)))
                        .cloned()
                        .expect("a post-filter G picture was retained with its F")
                } else {
                    candidate.cache.clone()
                }
            })
            .collect();
        // A retained F is one logical lattice backed by bounded storage
        // windows. Append every window, and retain its first texture index
        // beside the immutable publication; there is deliberately no
        // aggregate/primary texture to substitute for a multipart F.
        let reader_pictures: Vec<_> = grouped
            .roles
            .iter()
            .map(|role| {
                let picture = run.elements[role.original]
                    .plane
                    .glass
                    .as_ref()
                    .and_then(|glass| glass.filtered.as_ref())?
                    .clone();
                let start = caches.len();
                caches.extend(picture.parts.iter().map(|part| part.cache.clone()));
                Some((picture, start))
            })
            .collect();
        let mut rgba = prefix.to_vec();
        let result = self.store.with_textures(&caches, |textures| {
            let width = physical.width as usize;
            let unit = Q::from_integer(255.into());
            let mut samples = Vec::with_capacity(prepared.context.elements.len());
            let mut raw_samples = Vec::with_capacity(prepared.context.elements.len());
            let mut fast_samples = Vec::with_capacity(prepared.context.elements.len());
            let plan = ordinary
                .then(|| {
                    let textured: Vec<_> = textures[..planes.len()]
                        .iter()
                        .map(Option::is_some)
                        .collect();
                    crate::context::prepare_gpu(
                        &self.store.geometry_plans,
                        &planes,
                        &textured,
                        to_device,
                        shown,
                    )
                })
                .flatten()
                .map(|prepared| prepared.plan);
            for py in y0..y1 {
                for px in x0..x1 {
                    let x = i64::from(px) - i64::from(grid.0);
                    let y = i64::from(py) - i64::from(grid.1);
                    if x < 0
                        || y < 0
                        || x >= i64::from(physical.width)
                        || y >= i64::from(physical.height)
                    {
                        continue;
                    }
                    let at = (y as usize * width + x as usize) * 4;
                    let dst_bytes: [u8; 4] = rgba[at..at + 4].try_into().expect("target texel");
                    if let Some(plan) = &plan {
                        let held = |plane: usize| {
                            let mut value = crate::context::sample_at(
                                &prepared,
                                &planes,
                                &textures[..planes.len()],
                                plane,
                                px,
                                py,
                            );
                            value.swap(0, 2);
                            value
                        };
                        match crate::context::planned_over(plan, px, py, &held, dst_bytes) {
                            crate::context::Planned::Nothing => continue,
                            crate::context::Planned::Decided(decided) => {
                                rgba[at..at + 4].copy_from_slice(&decided);
                                continue;
                            }
                            crate::context::Planned::Undecided => {}
                        }
                    }
                    let sample_steps = |plane: usize| {
                        let role = &grouped.roles[plane];
                        let Some(group) = &role.group else {
                            let mut value = crate::context::sample_at(
                                &prepared,
                                &planes,
                                &textures[..planes.len()],
                                plane,
                                px,
                                py,
                            );
                            value.swap(0, 2);
                            return value;
                        };
                        if group.role == crate::coverage::run::GroupRole::Picture {
                            let mut value = crate::context::sample_at(
                                &prepared,
                                &planes,
                                &textures[..planes.len()],
                                plane,
                                px,
                                py,
                            );
                            value.swap(0, 2);
                            return value;
                        }
                        let Some(glass) = run.elements[role.original].plane.glass.as_ref() else {
                            return [0.0; 4];
                        };
                        let Some((filtered, first_texture)) = reader_pictures[plane].as_ref()
                        else {
                            return [0.0; 4];
                        };
                        let [fx0, fy0, fx1, fy1] = filtered.region;
                        let Some(width) = fx1.checked_sub(fx0).filter(|width| *width > 0) else {
                            return [0.0; 4];
                        };
                        let Some(height) = fy1.checked_sub(fy0).filter(|height| *height > 0) else {
                            return [0.0; 4];
                        };
                        let layer = Rectangle::with_size(Size::new(width as f32, height as f32));
                        // F was evaluated on the canonical pre-warp Reader.
                        // TinySkia's final role geometry carries the approved
                        // affine stand-in, so map that immutable F lattice
                        // through the same local point before sampling it.
                        // This is the software analogue of WGPU's dual-map
                        // `lattice_sample_for_role`; it adds no colour store.
                        let original_to_device = crate::read::Map64::from_affine(to_device)
                            .then_after(crate::read::Map64::from_homography(
                                glass.reader.transform.flatten(),
                            ));
                        let final_to_device = crate::read::Map64::from_affine(to_device)
                            .then_after(crate::read::Map64::from_homography(
                                planes[plane].transform.flatten(),
                            ));
                        let Some(texture_to_final) = original_to_device.inverse().map(|inverse| {
                            final_to_device.then_after(inverse).then_after(
                                crate::read::Map64::translate(f64::from(fx0), f64::from(fy0)),
                            )
                        }) else {
                            return [0.0; 4];
                        };
                        let Some(read) = crate::read::ReadMap::new(
                            texture_to_final,
                            layer,
                            (width as f32, height as f32),
                        ) else {
                            return [0.0; 4];
                        };
                        let Some((x, y)) = read.eval((i64::from(px), i64::from(py))) else {
                            return [0.0; 4];
                        };
                        let gx = x + fx0 as f32;
                        let gy = y + fy0 as f32;
                        let Some((part_index, part)) =
                            filtered.parts.iter().enumerate().find(|(_, part)| {
                                let [x0, y0, x1, y1] = part.owned;
                                gx >= x0 as f32
                                    && gy >= y0 as f32
                                    && gx < x1 as f32
                                    && gy < y1 as f32
                            })
                        else {
                            return [0.0; 4];
                        };
                        let Some(texels) = textures[first_texture + part_index] else {
                            return [0.0; 4];
                        };
                        let local_x = gx - part.storage[0] as f32;
                        let local_y = gy - part.storage[1] as f32;
                        let mut value = texels.sample_window(
                            Kernel::Bilinear,
                            local_x,
                            local_y,
                            (0, 0),
                            (part.size.width as f32, part.size.height as f32),
                        );
                        value.swap(0, 2);
                        value.map(f64::from)
                    };
                    raw_samples.clear();
                    raw_samples.extend(prepared.context.elements.iter().map(|element| {
                        // Physical source windows may be culled for
                        // this target. An unrelated element wholly
                        // outside this pixel needs no source owner;
                        // partial/interior elements retain strict
                        // native ownership and normal sampling.
                        if element.footprint.classify(px, py)
                            == crate::coverage::geometry::Class::Outside
                        {
                            [0.0; 4]
                        } else {
                            sample_steps(element.plane)
                        }
                    }));
                    fast_samples.clear();
                    fast_samples.extend(raw_samples.iter().map(|sample| {
                        sample.map(|channel| crate::coverage::fast::F::ratio(channel, 255.0))
                    }));
                    let to_fast =
                        |channel| crate::coverage::fast::F::ratio(f64::from(channel), 255.0);
                    let fast_dst = dst_bytes.map(to_fast);
                    let outside = destination.outside(at);
                    let fast_outside = outside.map(|rgba| rgba.map(to_fast));
                    if let Some(decided) =
                        crate::coverage::run::evaluate_grouped_program_fast_in_destination(
                            &program,
                            &fast_samples,
                            destination.exact(&fast_dst, fast_outside.as_ref()),
                            crate::coverage::run::Space::Encoded,
                            px,
                            py,
                        )?
                    {
                        rgba[at..at + 4].copy_from_slice(&decided);
                        continue;
                    }
                    let to_exact = |byte: u8| Q::from_integer(byte.into()) / &unit;
                    let dst = dst_bytes.map(to_exact);
                    let exact_outside = outside.map(|rgba| rgba.map(to_exact));
                    samples.clear();
                    samples.extend(raw_samples.iter().map(|sample| {
                        sample.map(|channel| q64(channel).expect("finite canonical sample") / &unit)
                    }));
                    let decided = crate::coverage::run::evaluate_grouped_program_in_destination(
                        &program,
                        &samples,
                        destination.exact(&dst, exact_outside.as_ref()),
                        crate::coverage::run::Space::Encoded,
                        px,
                        py,
                    )?;
                    rgba[at..at + 4].copy_from_slice(&decided.byte);
                }
            }
            Ok::<_, crate::coverage::run::DecisionError>(())
        });
        if let Err(error) = result {
            log::error!("exact software glass target evaluation failed: {error:?}");
            return Vec::new();
        }

        let mut bgra = rgba;
        for texel in bgra.as_chunks_mut::<4>().0 {
            texel.swap(0, 2);
        }
        let straight = crate::record::pixmap_to_rgba(&bgra);
        let Some((bounds, padded)) =
            crate::tape::exact_placement((0, 0), (physical.width, physical.height), scale_factor)
        else {
            return Vec::new();
        };
        let straight = if padded == (physical.width, physical.height) {
            straight
        } else {
            let mut out = vec![0; padded.0 as usize * padded.1 as usize * 4];
            let source_row = physical.width as usize * 4;
            let target_row = padded.0 as usize * 4;
            for row in 0..physical.height as usize {
                out[row * target_row..row * target_row + source_row]
                    .copy_from_slice(&straight[row * source_row..(row + 1) * source_row]);
            }
            out
        };
        vec![crate::tape::SegmentImage {
            image: image::Image {
                handle: image::Handle::from_rgba(padded.0, padded.1, straight),
                filter_method: image::FilterMethod::Nearest,
                rotation: iced_core::Radians(0.0),
                border_radius: iced_core::border::Radius::default(),
                opacity: 1.0,
                snap: false,
            },
            bounds,
            clip: bounds,
        }]
    }

    /// [`TextureRenderer::draw_context`] on the CPU, and the store of a
    /// composition run (`flush_run`).
    fn draw_context_soft(&mut self, planes: &[crate::ContextPlane], clip: Rectangle) {
        if !self.draws() || !crate::geometry::is_finite(clip) || !self.bounded() {
            return;
        }
        let current = self.transformations.current();
        let to_device =
            Affine::with_scale(self.scale_factor, self.scale_factor) * Affine::from(current);
        let scale = self.scale_factor * current.scale_factor();
        // Only what the target shows is rasterised: see `bounded`.
        let Some(shown) = self
            .shown_device()
            .and_then(|shown| to_device.bounds_of(clip).intersection(&shown))
        else {
            return;
        };
        let Some(prepared) = crate::context::prepare(planes, to_device, scale, shown) else {
            return;
        };
        let raster = prepared.device;
        let size = Size::new(raster.width as u32, raster.height as u32);

        // Back into the current space. A run may span more than one
        // software texture (an oversized cached layer is itself drawn in
        // tiles), but it remains one exact per-pixel operation: stream its
        // output in whole-device-pixel rectangles, with the complete run's
        // partition present for every rectangle. This is an allocation
        // partition, never a run boundary or an evaluation cap (design
        // v4 §3.1).
        let Some(back) = to_device.inverse() else {
            return;
        };
        let max_pixels = crate::record::CPU_MAX_BYTES / 4;
        let chunk_width = size.width.clamp(1, crate::record::CPU_MAX_DIMENSION);
        let chunk_height = size
            .height
            .min(crate::record::CPU_MAX_DIMENSION)
            .min(u32::try_from(max_pixels / u64::from(chunk_width)).unwrap_or(u32::MAX))
            .max(1);
        let offset = Vector::new(
            0.25_f32.copysign(raster.x - self.grid.x),
            0.25_f32.copysign(raster.y - self.grid.y),
        );
        let mut y = 0;
        while y < size.height {
            let height = chunk_height.min(size.height - y);
            let mut x = 0;
            while x < size.width {
                let width = chunk_width.min(size.width - x);
                let mut part = prepared.clone();
                part.device = Rectangle::new(
                    Point::new(raster.x + x as f32, raster.y + y as f32),
                    Size::new(width as f32, height as f32),
                );
                let rgba = self.store.rasterise_context(&part, planes);
                let handle = image::Handle::from_rgba(width, height, rgba);
                let device = Rectangle::new(part.device.position() + offset, part.device.size());
                let drawn = back.bounds_of(device);
                if !crate::geometry::is_finite(drawn) {
                    return;
                }
                let image = image::Image {
                    handle,
                    filter_method: image::FilterMethod::Nearest,
                    rotation: iced_core::Radians(0.0),
                    border_radius: iced_core::border::Radius::default(),
                    opacity: 1.0,
                    snap: false,
                };
                renderer::Renderer::with_layer(self, clip, |renderer| {
                    image::Renderer::draw_image(renderer.drawing(), image, drawn, drawn);
                });
                x += width;
            }
            y += height;
        }
    }

    /// D93: stores the open run, if any, as one evaluation.
    fn flush_run(&mut self) {
        // Stored under the layers and transformations opened since but not
        // yet handed to the backend (`before_openings`).
        self.before_openings(|renderer| {
            if let Some(mut run) = renderer.run.take(
                Affine::from(renderer.transformations.current()),
                renderer.root.clone(),
            ) {
                // Its elements were accepted while drawing; a boundary met
                // inside a scope that draws nothing (a measuring walk, say)
                // still stores them (finish pass RUNSON: glass_reach G5, the
                // source vanished).
                renderer.primitives.push(true);
                let to_device = Affine::with_scale(renderer.scale_factor, renderer.scale_factor)
                    * Affine::from(renderer.transformations.current());
                // Every composition run folds over the actual destination
                // at its ordering boundary. Rendering an ordinary run over
                // transparent and SourceOver-inserting it later would add a
                // store and change D70/D71 rounding just as it does for
                // glass. Freeze all accepted source versions now, before
                // frame cleanup or a same-handle re-record can mutate them.
                if run.elements.iter().any(|e| e.plane.glass.is_some()) {
                    renderer.store.mark_reader();
                }
                let authored_scope = renderer.run.take_scope(&run);
                let clip = run.clip;
                let scale =
                    renderer.scale_factor * renderer.transformations.current().scale_factor();
                if let Err(source) = renderer.prepare_run_snapshots(&mut run, to_device) {
                    panic!(
                        "deferred software snapshot source {source:?} is unavailable at its \
                         ordering boundary"
                    );
                }
                if let Err(source) = renderer.freeze_run_sources(&mut run) {
                    panic!(
                        "deferred software composition source {source:?} is unavailable at its \
                         ordering boundary"
                    );
                }
                let token = renderer.soft_segments.push(
                    run,
                    to_device,
                    scale,
                    grid_of(renderer.grid),
                    authored_scope,
                );
                renderer::Renderer::with_layer(renderer, clip, |renderer| {
                    renderer
                        .drawing_for(NativePaint::Structural)
                        .defer_segment(token);
                });
                let _ = renderer.primitives.pop();
            }
        });
    }
}

#[cfg(feature = "tiny-skia")]
impl crate::GradientRenderer for TinySkiaRenderer {
    fn gradient_encoding(&self) -> iced_animate::gradient::Encoding {
        // Stock `iced_tiny_skia` stores sRGB-encoded bytes (D62).
        iced_animate::gradient::Encoding::Srgb
    }

    fn to_layer(&self) -> Option<iced_core::Transformation> {
        crate::layer_context::to_layer(self)
    }

    fn draw_gradient(&mut self, paint: &crate::GradientPaint, cache: &crate::GradientCache) {
        if self.keep(|| crate::display_list::Command::Gradient(paint.clone(), cache.clone())) {
            return;
        }
        if !self.draws() || !self.bounded() {
            return;
        }
        self.store.grids.note(paint.terms());
        let (scale, offset) = device_map(self.transformations.current(), self.scale_factor);
        let Some(device) = paint.device(scale, offset) else {
            return;
        };
        let target = self.target.as_ref().map(|target| target.size);
        let Some(pixels) = visible_pixels(
            &device,
            paint.visible(),
            &self.clips,
            target,
            self.viewport,
            scale,
            offset,
            self.scale_factor,
        ) else {
            return;
        };
        for (handle, rect) in cache.strips(paint, device, pixels) {
            // 1:1 on whole device pixels: nearest sampling copies the bytes.
            let bounds = crate::gradient::logical(rect, scale, offset);
            image::Renderer::draw_image(
                self.drawing(),
                image::Image {
                    handle,
                    filter_method: image::FilterMethod::Nearest,
                    rotation: iced_core::Radians(0.0),
                    border_radius: iced_core::border::Radius::default(),
                    opacity: 1.0,
                    snap: false,
                },
                bounds,
                bounds,
            );
        }
    }
}

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
impl crate::GradientRenderer for Renderer {
    fn gradient_encoding(&self) -> iced_animate::gradient::Encoding {
        match self {
            Self::Primary(renderer) => renderer.gradient_encoding(),
            Self::Secondary(renderer) => renderer.gradient_encoding(),
        }
    }

    fn to_layer(&self) -> Option<iced_core::Transformation> {
        match self {
            Self::Primary(renderer) => renderer.to_layer(),
            Self::Secondary(renderer) => renderer.to_layer(),
        }
    }

    fn draw_gradient(&mut self, paint: &crate::GradientPaint, cache: &crate::GradientCache) {
        match self {
            Self::Primary(renderer) => renderer.draw_gradient(paint, cache),
            Self::Secondary(renderer) => renderer.draw_gradient(paint, cache),
        }
    }
}

/// What `iced_graphics::layer::Stack::merge` does with an empty layer, pinned
/// so a change in iced shows here (see [`Opening`]).
#[cfg(test)]
mod iced_merge {
    use iced_core::{Point, Rectangle, Size};
    use iced_graphics::layer::{Layer, Stack};

    /// A layer of one kind of primitive at a level, named by what it holds.
    #[derive(Debug, Default)]
    struct Toy {
        bounds: Rectangle,
        level: usize,
        holds: Vec<&'static str>,
    }

    impl Layer for Toy {
        fn with_bounds(bounds: Rectangle) -> Self {
            Self {
                bounds,
                ..Self::default()
            }
        }
        fn bounds(&self) -> Rectangle {
            self.bounds
        }
        fn flush(&mut self) {}
        fn resize(&mut self, bounds: Rectangle) {
            self.bounds = bounds;
        }
        fn reset(&mut self) {
            self.holds.clear();
            self.level = 0;
        }
        fn start(&self) -> usize {
            if self.holds.is_empty() {
                usize::MAX
            } else {
                self.level
            }
        }
        fn end(&self) -> usize {
            if self.holds.is_empty() { 0 } else { self.level }
        }
        fn merge(&mut self, layer: &mut Self) {
            if !layer.holds.is_empty() {
                self.level = layer.level;
            }
            self.holds.append(&mut layer.holds);
        }
    }

    fn rect(x: f32, width: f32) -> Rectangle {
        Rectangle::new(Point::new(x, 0.0), Size::new(width, 10.0))
    }

    /// The layers drawn, in order, with their bounds and contents.
    fn merged(layers: &[(Rectangle, usize, &'static str)]) -> Vec<(Rectangle, Vec<&'static str>)> {
        let mut stack = Stack::<Toy>::new();
        for (bounds, level, holds) in layers {
            stack.push_clip(*bounds);
            let (layer, _) = stack.current_mut();
            if !holds.is_empty() {
                layer.level = *level;
                layer.holds.push(holds);
            }
            stack.pop_clip();
        }
        stack.merge();
        stack
            .iter()
            .skip(1)
            .filter(|layer| !layer.holds.is_empty())
            .map(|layer| (layer.bounds, layer.holds.clone()))
            .collect()
    }

    /// A quad layer, an empty layer of other bounds, then two primitive
    /// layers, all but the empty one over the same bounds: the run is
    /// merged into the empty layer and takes on its bounds (the composites
    /// cut to it). Without the empty layer, every layer keeps its bounds.
    #[test]
    fn a_run_is_merged_into_an_empty_layer_it_skipped() {
        let (screen, small) = (rect(0.0, 200.0), rect(20.0, 100.0));
        assert_eq!(
            merged(&[
                (screen, 1, "quad"),
                (small, 0, ""),
                (screen, 3, "member"),
                (screen, 3, "sibling")
            ]),
            vec![(screen, vec!["quad"]), (small, vec!["member", "sibling"])],
            "iced merges a run into a skipped empty layer"
        );
        assert_eq!(
            merged(&[
                (screen, 1, "quad"),
                (screen, 3, "member"),
                (screen, 3, "sibling")
            ]),
            vec![(screen, vec!["quad"]), (screen, vec!["member", "sibling"])],
            "with no empty layer, every layer keeps its bounds, in order"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exercise the actual direct-F enqueue path, then inspect only its
    /// constant-size exact footprint. Never enumerate a huge graph tile grid.
    #[cfg(feature = "tiny-skia")]
    #[test]
    fn extreme_direct_frosted_reader_is_bounded_before_graph_tiles() {
        use iced_core::renderer::{Quad, Renderer as _};
        struct Runs(bool);
        impl Drop for Runs {
            fn drop(&mut self) {
                crate::testing::composition_runs(self.0);
            }
        }
        let _runs = Runs(crate::testing::composition_runs_enabled());
        crate::testing::composition_runs(true);
        let mut renderer = TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.0));
        let source = TextureCache::new();
        let bounds = Rectangle::new(Point::new(20., 20.), Size::new(40., 40.));
        let target = Rectangle::with_size(Size::new(80., 80.));
        assert_eq!(
            renderer.record(&source, Size::new(40, 40), 1., |renderer| {
                renderer.fill_quad(
                    Quad {
                        bounds: Rectangle::with_size(Size::new(40., 40.)),
                        ..Quad::default()
                    },
                    Color::from_rgb(1., 0., 0.),
                );
            }),
            crate::Record::Fresh
        );
        let mut admitted = 0;
        let mut footprints = 0;
        for map in [
            Affine::with_scale(1e20, 2e20),
            Affine::with_scale(1e20, 1e-20),
            Affine::with_scale(1.01e-4, 1.01e-4),
            Affine::new(1., 0., 1e20, 1., 0., 0.),
        ] {
            for around in [bounds.position(), bounds.center()] {
                let map = map.around(around);
                renderer.reset(target);
                renderer.draw_cached(
                    &source,
                    bounds,
                    bounds,
                    target,
                    Composite::new(FilterQuality::Bilinear)
                        .corners(4.)
                        .transform(map),
                );
                renderer.draw_frosted(
                    &source,
                    bounds,
                    target,
                    Transform::from(map),
                    1.,
                    Frost {
                        radius: 2.,
                        corners: 4.0.into(),
                        filter: iced_animate::filter::FilterList::none(),
                    },
                );
                let Some(run) = renderer.run.take(Affine::IDENTITY, renderer.root.clone()) else {
                    continue;
                };
                for element in run.elements {
                    let Some(glass) = element.plane.glass else {
                        continue;
                    };
                    admitted += 1;
                    let exact = crate::context::exact_elements(
                        std::slice::from_ref(glass.reader.as_ref()),
                        Affine::IDENTITY,
                    );
                    footprints += exact.len();
                    for element in exact {
                        let [x0, y0, x1, y1] = element.footprint.bbox;
                        assert!(
                            x0 >= 0 && y0 >= 0 && x1 <= 80 && y1 <= 80,
                            "direct Reader must obey the actual 80px clip before filter reach/tile enumeration: map={map:?}, bbox={:?}",
                            element.footprint.bbox
                        );
                    }
                }
            }
        }
        assert!(
            admitted > 0,
            "the actual direct named Reader path must be exercised"
        );
        assert!(
            footprints > 0,
            "the admitted Readers must retain exact visible geometry"
        );
    }

    fn headless(backend: Option<&str>) -> Option<Renderer> {
        iced_test::futures::futures::executor::block_on(<Renderer as Headless>::new(
            Font::DEFAULT,
            Pixels(16.0),
            backend,
        ))
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn a_requested_tiny_skia_backend_is_honoured() {
        let renderer = headless(Some("tiny-skia")).expect("tiny_skia needs no GPU");
        assert_eq!(renderer.backend(), Backend::TinySkia);
        assert_eq!(renderer.scale_factor(), 1.0);
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn the_testing_helper_is_a_software_renderer() {
        assert_eq!(headless_tiny_skia().backend(), Backend::TinySkia);
    }

    /// An ordinary run is resolved over the actual nontransparent target,
    /// retains the source version accepted at its ordering point, raw-
    /// replaces the completed target, and leaves pixels outside its exact
    /// footprint unchanged. A later translucent iced layer then sees that
    /// completed target rather than a transparent surrogate.
    #[cfg(feature = "tiny-skia")]
    #[test]
    fn an_ordinary_run_keeps_its_source_and_actual_destination() {
        use iced_animate::transform::Matrix3d;
        use iced_core::renderer::{Quad, Renderer as _};

        struct Runs(bool);
        impl Drop for Runs {
            fn drop(&mut self) {
                crate::testing::composition_runs(self.0);
            }
        }

        let previous_runs = crate::testing::composition_runs_enabled();
        crate::testing::composition_runs(true);
        let _runs = Runs(previous_runs);
        let mut renderer = headless_tiny_skia();
        let physical = Size::new(2, 1);
        let target = crate::FrameTarget::new(physical, 1.0).expect("a target");
        let bounds = Rectangle::with_size(Size::new(1.0, 1.0));
        let canvas = Rectangle::with_size(Size::new(2.0, 1.0));
        let source = TextureCache::new();
        let record = |renderer: &mut Renderer, colour: Color| {
            source.invalidate();
            assert_eq!(
                renderer.record(&source, Size::new(1, 1), 1.0, |renderer| {
                    renderer.fill_quad(
                        Quad {
                            bounds,
                            ..Quad::default()
                        },
                        colour,
                    );
                }),
                crate::Record::Fresh
            );
        };

        renderer.begin_frame(target).expect("not recording");
        record(&mut renderer, Color::from_rgba8(255, 0, 0, 0.5));
        let mut plane =
            crate::ContextPlane::new(source.clone(), bounds, bounds, Matrix3d::IDENTITY);
        plane.support = Some(crate::runs::FLAT_SUPPORT);
        renderer.draw_context(std::slice::from_ref(&plane), canvas);

        // Re-recording a source read by the open run seals that run. The
        // deferred payload must retain red, not observe these later green
        // bytes through the same public handle.
        record(&mut renderer, Color::from_rgba8(0, 255, 0, 0.5));
        // A sibling layer is unambiguously after the deferred marker in
        // iced's layer order. It must blend against the completed exact run.
        renderer::Renderer::with_layer(&mut renderer, canvas, |renderer| {
            renderer.fill_quad(
                Quad {
                    bounds,
                    ..Quad::default()
                },
                Color::from_rgba8(0, 0, 255, 0.5),
            );
        });
        let actual = renderer
            .screenshot_frame(target, Color::from_rgb8(0, 255, 0))
            .expect("captured frame");

        // Exact run: red(1/2) over green is [128,127,0]. Stock tiny-skia's
        // bound lowp SourceOver uses `(d*(255-sa)+255)>>8`, so later blue
        // (sa=128) makes [64,64,128]. The second pixel is unchanged S.
        assert_eq!(actual, [64, 64, 128, 255, 0, 255, 0, 255]);
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_headless_wgpu_renderer_records_on_wgpu() {
        let renderer = headless(Some("wgpu")).expect("an adapter is available");
        assert_eq!(renderer.backend(), Backend::Wgpu);
    }

    /// D15: a source requested by another window can complete while both
    /// windows are otherwise idle. A background device poll drives the map
    /// callback and publishes the complete immutable payload without a
    /// second frame or present from either renderer.
    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_gpu_publication_completes_while_both_windows_are_idle() {
        use iced_core::renderer::{Quad, Renderer as _};

        let mut publisher = iced_test::futures::futures::executor::block_on(
            WgpuRenderer::headless_new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("an adapter is available");
        // Keep `publisher` alive: it owns the headless device-budget permit
        // while the sibling window holds cloned device handles.
        let reader = publisher.sibling_window_for_tests();
        let source = TextureCache::new();
        let size = Size::new(2, 1);
        assert_eq!(
            TextureRenderer::record(&mut publisher, &source, size, 1.25, |renderer| {
                renderer.fill_quad(
                    Quad {
                        bounds: Rectangle::with_size(Size::new(1.6, 0.8)),
                        ..Quad::default()
                    },
                    Color::from_rgba8(237, 31, 103, 0.37),
                );
            }),
            crate::Record::Fresh
        );

        publisher.store.ensure_publication_registration();
        reader.store.ensure_publication_registration();
        let domain = Arc::clone(publisher.store.publication_domain());
        let publisher_id = crate::effect::Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim(publisher.frames_of(), publisher_id);
        assert!(domain.demand(reader.frames_of(), &source, Some(publisher_id),));
        let version = crate::node::SnapshotVersion {
            generation: 3,
            content: 5,
            placement: 8,
        };
        let transfer = crate::TransferSnapshot {
            source: source.id(),
            version,
            held: Some(crate::node::SourceHeld {
                extent: Rectangle::with_size(Size::new(1.6, 0.8)),
                layout_origin: Point::ORIGIN,
                scale: 1.25,
                window_scale: 1.0,
                parts: vec![crate::node::Part {
                    rect: Rectangle::with_size(Size::new(1.6, 0.8)),
                    size,
                    own: None,
                    grid: (0, 0),
                }],
                to_root: iced_animate::transform::Homography::IDENTITY,
                placed: true,
                source_frame: 1,
            }),
            images: Arc::from([]),
        };
        assert!(SnapshotRenderer::complete_source_transfer(
            &publisher,
            transfer,
            std::slice::from_ref(&source),
        ));

        // This future is completed only by the map callback's publication
        // wake; no renderer method or frame boundary occurs in between.
        iced_test::futures::futures::executor::block_on(
            domain.wait_for_complete(publisher.frames_of(), source.id()),
        );

        domain.start_boundary(reader.frames_of());
        let adopted = domain
            .resolved_transfer_at_boundary(reader.frames_of(), source.id(), Some(publisher_id))
            .expect("one publisher")
            .expect("the complete payload");
        assert_eq!(adopted.snapshot.version, version);
        assert_eq!(adopted.snapshot.images.len(), 1);
        assert_eq!(adopted.snapshot.images[0].size, size);
        assert_eq!(adopted.snapshot.images[0].scale, 1.25);

        let original = publisher.stored_texture_bytes(source.id()).unwrap();
        assert_eq!(&*adopted.snapshot.images[0].bytes, original.1.as_slice());
        let imported = reader
            .import_transfer_image(&adopted.snapshot.images[0])
            .expect("the sibling imports the complete texture");
        assert_eq!(reader.stored_texture_bytes(imported.id()), Some(original));
    }

    #[test]
    fn an_unknown_backend_yields_no_renderer() {
        assert!(headless(Some("nonsense")).is_none());
    }

    fn close(a: Point, b: Point) -> bool {
        (a.x - b.x).abs() < 1e-4 && (a.y - b.y).abs() < 1e-4
    }

    /// A source 4 px square at the origin, placed by the map from its
    /// normalised coordinates.
    fn source_at(map: Affine) -> Affine {
        map * Affine::with_scale(4.0, 4.0)
    }

    /// D69 (and D66): under a tile's grid translation at scale 1.25 (whole
    /// device pixels, fractional logical origins), iced's scissor for a
    /// primitive (`drawn` under the inherited transformation, times the
    /// scale, corners rounded) is exactly `device` — `render`'s clip bounds,
    /// which D66's missing column came through — and its viewport (the
    /// same, unrounded) is one wgpu accepts: no side past the device's
    /// texture limit, with the target's side AT the limit, one below it,
    /// and well below it, each axis on its own. Before D69, the quarter-pixel
    /// overhang made the viewport `limit + ½` at the limit.
    #[cfg(feature = "wgpu")]
    #[test]
    fn a_primitive_viewport_is_valid_and_its_scissor_exact() {
        let scale = 1.25_f32;
        let mut wrong = Vec::new();
        let mut at_limit = 0;
        for grid in 0..400_u16 {
            let grid = f32::from(grid);
            let mut inherited = Transformations::default();
            inherited.push(Transformation::translate(-grid / scale, 0.0));
            for (width, height) in [(132.0_f32, 132.0_f32), (204.0, 516.0), (516.0, 204.0)] {
                // At the limit (on the longer axis alone where the sides
                // differ), one past it, far past it.
                let longer = width.max(height) as u32;
                for limit in [longer, longer + 1, 16_384] {
                    // A tile's target: `width × height` device pixels from
                    // the grid.
                    let clip = Rectangle::new(
                        Point::new(grid / scale, 0.0),
                        Size::new(width / scale, height / scale),
                    );
                    let quad = Rectangle::new(Point::new(-50.0, -50.0), Size::new(1e4, 1e4));
                    // What the target shows: its own pixels (`shown_device`),
                    // so no side past the limit.
                    let shown = Rectangle::new(Point::ORIGIN, Size::new(width, height));
                    let Some((device, drawn)) =
                        visible(&inherited, scale, quad, clip, shown, limit)
                    else {
                        continue;
                    };
                    if device.width >= limit as f32 || device.height >= limit as f32 {
                        at_limit += 1;
                    }
                    let viewport = (drawn * inherited.current()) * scale;
                    let valid = viewport.width <= limit as f32 && viewport.height <= limit as f32;
                    let scissor = viewport.snap().map(|r| {
                        #[allow(clippy::cast_precision_loss)] // small pixel counts
                        Rectangle::new(
                            Point::new(r.x as f32, r.y as f32),
                            Size::new(r.width as f32, r.height as f32),
                        )
                    });
                    if !valid || scissor != Some(device) {
                        wrong.push(format!(
                            "grid {grid}, {width}x{height}, limit {limit}: {viewport:?} for \
                             {device:?}"
                        ));
                    }
                }
            }
        }
        assert!(at_limit > 1000, "{at_limit} cases at the limit");
        assert!(
            wrong.is_empty(),
            "{} cases, first: {:?}",
            wrong.len(),
            &wrong[..wrong.len().min(4)]
        );
    }

    /// A primitive is drawn over what the clip lets through, never over a
    /// quad flung far past any texture limit, and back in the renderer's
    /// own space.
    #[cfg(feature = "wgpu")]
    #[test]
    fn a_primitive_covers_only_what_the_clip_lets_through() {
        let mut inherited = Transformations::default();
        inherited.push(Transformation::translate(10.0, 0.0));
        let flung = Rectangle::new(Point::new(-4e21, -8e21), Size::new(8e21, 1.6e22));
        let clip = Rectangle::new(Point::ORIGIN, Size::new(80.0, 80.0));
        // A target showing all of it.
        let shown = Rectangle::new(Point::new(-1e9, -1e9), Size::new(2e9, 2e9));
        let limit = 16_384;
        let (device, drawn) =
            visible(&inherited, 2.0, flung, clip, shown, limit).expect("it covers the clip");
        assert_eq!(
            device,
            Rectangle::new(Point::new(20.0, 0.0), Size::new(160.0, 160.0))
        );
        // Exactly that, back in the renderer's space (D69 (c): no overhang
        // since D70).
        assert_eq!(
            drawn,
            Rectangle::new(Point::new(0.0, 0.0), Size::new(80.0, 80.0))
        );

        let away = Rectangle::new(Point::new(1e30, 0.0), Size::new(10.0, 10.0));
        assert!(visible(&inherited, 2.0, away, clip, shown, limit).is_none());

        // And only what the target shows of that.
        let target = Rectangle::new(Point::ORIGIN, Size::new(64.0, 32.0));
        let (device, drawn) =
            visible(&inherited, 2.0, flung, clip, target, limit).expect("it covers the target");
        assert_eq!(
            device,
            Rectangle::new(Point::new(20.0, 0.0), Size::new(44.0, 32.0))
        );
        assert_eq!(
            drawn,
            Rectangle::new(Point::new(0.0, 0.0), Size::new(22.0, 16.0))
        );

        // A target exactly as wide as the limit: a quarter pixel (an eighth
        // at scale 2) inside it at each end of that axis alone (D69).
        let (device, drawn) =
            visible(&inherited, 2.0, flung, clip, target, 44).expect("it covers the target");
        assert_eq!(device.width, 44.0);
        assert_eq!(
            drawn,
            Rectangle::new(Point::new(0.125, 0.0), Size::new(21.75, 16.0))
        );
    }

    /// Glass hanging off a source's right-hand edge covers only where the
    /// two overlap, grown by a pixel for the edge ramps.
    #[test]
    fn glass_covers_where_it_overlaps_its_source() {
        let overhang = Rectangle::new(Point::new(2.0, 0.0), Size::new(8.0, 4.0));
        let glass = Glass::new(
            &Transformations::default(),
            1.0,
            Transform::IDENTITY,
            overhang,
            source_at(Affine::IDENTITY).into(),
        )
        .expect("they overlap");
        assert_eq!(
            glass.device,
            Rectangle::new(Point::new(1.0, -1.0), Size::new(4.0, 6.0))
        );

        let away = Rectangle::new(Point::new(50.0, 50.0), Size::new(4.0, 4.0));
        assert!(
            Glass::new(
                &Transformations::default(),
                1.0,
                Transform::IDENTITY,
                away,
                source_at(Affine::IDENTITY).into(),
            )
            .is_none()
        );
    }

    /// The glass reads its source through the inverse of the source's own
    /// map, and is cut through the inverse of its own, at the device scale
    /// and under every inherited transformation.
    #[test]
    fn glass_maps_device_pixels_back_through_both_sides() {
        let quarter = Affine::with_rotation(iced_core::Degrees(90.0)).around(Point::new(2.0, 2.0));
        let mut inherited = Transformations::default();
        inherited.push(Transformation::translate(10.0, 0.0));
        let pane = Rectangle::new(Point::ORIGIN, Size::new(4.0, 4.0));
        let glass = Glass::new(
            &inherited,
            2.0,
            Transform::IDENTITY,
            pane,
            // On screen, where the inherited translation put it.
            (Affine::with_translation(iced_core::Vector::new(10.0, 0.0)) * source_at(quarter))
                .into(),
        )
        .expect("they overlap");

        // The source's top-left corner, turned a quarter clockwise about
        // its centre, lands at its top-right: (14, 0) on screen, (28, 0)
        // in device pixels.
        assert!(close(
            glass
                .to_source
                .map_point(Point::new(28.0, 0.0))
                .expect("in front"),
            Point::ORIGIN
        ));
        assert!(close(
            glass
                .to_pane
                .map_point(Point::new(28.0, 0.0))
                .expect("in front"),
            Point::new(4.0, 0.0)
        ));
        // Where the pane and its source overlap, grown by a device pixel.
        assert!(close(glass.device.position(), Point::new(19.0, -1.0)));
    }

    /// A source composited under perspective is read back through the inverse
    /// of the homography it was drawn under: the pane finds, at each device
    /// pixel, the point of the source drawn there.
    #[test]
    fn glass_reads_a_source_seen_through_perspective() {
        use iced_animate::transform::Matrix3d;
        let turned = Matrix3d::with_perspective(Some(200.0))
            * Matrix3d::with_rotation_y(iced_core::Degrees(40.0)).around([20.0, 20.0, 0.0]);
        let unit_to_source = Homography::from(Affine::with_scale(40.0, 40.0));
        let placement = turned.flatten() * unit_to_source;
        let pane = Rectangle::new(Point::ORIGIN, Size::new(40.0, 40.0));
        let glass = Glass::new(
            &Transformations::default(),
            1.0,
            Transform::IDENTITY,
            pane,
            placement,
        )
        .expect("the pane and the source meet");
        assert!(glass.to_source.to_affine().is_none(), "read projectively");
        for (u, v) in [(0.25, 0.5), (0.75, 0.25), (0.5, 0.9)] {
            let drawn = placement.map_point(Point::new(u, v)).expect("in front");
            let read = glass.to_source.map_point(drawn).expect("in front");
            assert!(
                (read.x - u).abs() < 1e-4 && (read.y - v).abs() < 1e-4,
                "{read:?}"
            );
        }
    }
}
