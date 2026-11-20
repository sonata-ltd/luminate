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
    Background, Color, Font, Pixels, Point, Rectangle, Size, Transformation, image, text,
};
use iced_graphics::{compositor, mesh};

use iced_animate::transform::{Affine, Homography, Transform};

use crate::filter::FilterQuality;
use crate::record::{Composite, Frost, Record, TextureRenderer, normalize_opacity};
use crate::texture_cache::TextureCache;

#[cfg(feature = "tiny-skia")]
use crate::record::TinySkiaCacheStore;
#[cfg(feature = "wgpu")]
use crate::record::WgpuCacheStore;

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
    store: Arc<WgpuCacheStore>,
    scale_factor: f32,
    /// The transformations inherited from ancestors, composed.
    transformations: Transformations,
}

/// The software half of [`Renderer`]: `iced_tiny_skia::Renderer` plus cache
/// storage.
///
/// Not constructible by user code; the compositor and `Headless::new` build
/// it. Use [`Renderer`].
#[cfg(feature = "tiny-skia")]
pub struct TinySkiaRenderer {
    inner: iced_tiny_skia::Renderer,
    store: Arc<TinySkiaCacheStore>,
    scale_factor: f32,
    /// The transformations inherited from ancestors, composed.
    transformations: Transformations,
}

/// The stack of transformations the renderer is inside, each entry composed
/// with the ones before it, as iced's own layer stack composes them.
///
/// `iced_wgpu` and `iced_tiny_skia` fold these into what they draw but never
/// hand them back, and a composite needs them: the placement a pane of glass
/// samples its source by must be where the source actually landed on screen,
/// scrolled and translated by every ancestor, not merely moved by the
/// transform passed with the composite.
#[derive(Debug, Default)]
struct Transformations(Vec<Transformation>);

impl Transformations {
    /// Every inherited transformation, composed; identity at the root.
    fn current(&self) -> Transformation {
        self.0.last().copied().unwrap_or(Transformation::IDENTITY)
    }

    fn push(&mut self, transformation: Transformation) {
        let composed = self.current() * transformation;
        self.0.push(composed);
    }

    fn pop(&mut self) {
        let _ = self.0.pop();
    }

    fn clear(&mut self) {
        self.0.clear();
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

        if let Some(affine) = flat.to_affine() {
            // The 2D arithmetic, exactly as it has always been.
            let to_root = inherited * affine;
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
        })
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
/// current space) lets through, in device pixels and back in that space:
/// what a wgpu primitive is drawn over.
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
) -> Option<(Rectangle, Rectangle)> {
    let to_device =
        Affine::with_scale(scale_factor, scale_factor) * Affine::from(inherited.current());
    let clip = to_device.bounds_of(clip);
    if !crate::geometry::is_finite(clip) {
        return None;
    }
    let device = device.intersection(&clip)?;
    let drawn = to_device.inverse()?.bounds_of(device);
    crate::geometry::is_finite(drawn).then_some((device, drawn))
}

/// `rect` grown outwards to whole pixels.
#[cfg(feature = "tiny-skia")]
fn whole_pixels(rect: Rectangle) -> Rectangle {
    let (left, top) = (rect.x.floor(), rect.y.floor());
    let (right, bottom) = ((rect.x + rect.width).ceil(), (rect.y + rect.height).ceil());
    Rectangle::new(Point::new(left, top), Size::new(right - left, bottom - top))
}

macro_rules! half {
    ($name:ident, $inner:ty, $store:ty) => {
        impl $name {
            pub(crate) fn new(inner: $inner, store: Arc<$store>, scale_factor: f32) -> Self {
                Self {
                    inner,
                    store,
                    scale_factor,
                    transformations: Transformations::default(),
                }
            }

            pub(crate) fn inner_mut(&mut self) -> &mut $inner {
                &mut self.inner
            }

            /// Adopts the scale factor of the frame being presented, and
            /// publishes it to `iced_animate`, whose pixel-snapped layout
            /// has no other way to learn how large a device pixel is.
            pub(crate) fn set_scale_factor(&mut self, scale_factor: f32) {
                self.scale_factor = scale_factor;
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
                self.inner.start_layer(bounds);
            }

            fn end_layer(&mut self) {
                self.inner.end_layer();
            }

            fn start_transformation(&mut self, transformation: Transformation) {
                self.transformations.push(transformation);
                self.inner.start_transformation(transformation);
            }

            fn end_transformation(&mut self) {
                self.transformations.pop();
                self.inner.end_transformation();
            }

            fn fill_quad(&mut self, quad: renderer::Quad, background: impl Into<Background>) {
                self.inner.fill_quad(quad, background);
            }

            fn reset(&mut self, new_bounds: Rectangle) {
                self.transformations.clear();
                self.inner.reset(new_bounds);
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
                self.inner
                    .fill_paragraph(paragraph, position, color, clip_bounds);
            }

            fn fill_editor(
                &mut self,
                editor: &Self::Editor,
                position: Point,
                color: Color,
                clip_bounds: Rectangle,
            ) {
                self.inner.fill_editor(editor, position, color, clip_bounds);
            }

            fn fill_text(
                &mut self,
                text: text::Text<String, Self::Font>,
                position: Point,
                color: Color,
                clip_bounds: Rectangle,
            ) {
                self.inner.fill_text(text, position, color, clip_bounds);
            }
        }

        impl iced_graphics::text::Renderer for $name {
            fn fill_raw(&mut self, raw: iced_graphics::text::Raw) {
                self.inner.fill_raw(raw);
            }
        }

        impl mesh::Renderer for $name {
            fn draw_mesh(&mut self, mesh: mesh::Mesh) {
                self.inner.draw_mesh(mesh);
            }

            fn draw_mesh_cache(&mut self, cache: mesh::Cache) {
                self.inner.draw_mesh_cache(cache);
            }
        }

        #[cfg(feature = "svg")]
        impl iced_core::svg::Renderer for $name {
            fn measure_svg(&self, handle: &iced_core::svg::Handle) -> Size<u32> {
                self.inner.measure_svg(handle)
            }

            fn draw_svg(&mut self, svg: iced_core::Svg, bounds: Rectangle, clip_bounds: Rectangle) {
                self.inner.draw_svg(svg, bounds, clip_bounds);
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
                self.inner.draw_geometry(geometry);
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

            /// Also marks a frame boundary and adopts `scale_factor` as the
            /// recording scale, so caches drawn before the *next* screenshot
            /// match it (`iced_test::Simulator` draws, then screenshots, then
            /// draws again).
            fn screenshot(
                &mut self,
                size: Size<u32>,
                scale_factor: f32,
                background_color: Color,
            ) -> Vec<u8> {
                self.store.begin_frame();
                self.set_scale_factor(scale_factor);
                Headless::screenshot(&mut self.inner, size, scale_factor, background_color)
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
                self.inner.draw_image(image, bounds, clip_bounds);
            }
        }
    };
}

#[cfg(feature = "wgpu")]
half!(WgpuRenderer, iced_wgpu::Renderer, WgpuCacheStore);
#[cfg(all(feature = "wgpu", feature = "image"))]
image_renderer!(WgpuRenderer);
#[cfg(feature = "tiny-skia")]
half!(
    TinySkiaRenderer,
    iced_tiny_skia::Renderer,
    TinySkiaCacheStore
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
    /// Mirrors `iced_wgpu`'s headless renderer, but keeps the device so
    /// caches record and composite exactly as in a window.
    async fn headless_new(
        default_font: Font,
        default_text_size: Pixels,
        backend: Option<&str>,
    ) -> Option<Self> {
        use crate::compositor::{headless_format, instance_flags, request_gpu};

        if backend.is_some_and(|backend| backend != "wgpu") {
            return None;
        }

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

        let store = Arc::new(WgpuCacheStore::new(gpu, default_font, default_text_size));
        Some(Self::new(store.new_renderer(), store, 1.0))
    }
}

#[cfg(feature = "wgpu")]
impl compositor::Default for WgpuRenderer {
    type Compositor = crate::compositor::WgpuCompositor;
}

#[cfg(feature = "wgpu")]
impl TextureRenderer for WgpuRenderer {
    fn backend(&self) -> Backend {
        Backend::Wgpu
    }

    fn scale_factor(&self) -> f32 {
        self.scale_factor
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
        let store = Arc::clone(&self.store);

        store.record(cache, size, scale_factor, |inner, viewport| {
            let mut nested = Self::new(inner, Arc::clone(&store), scale_factor);
            nested.reset(Rectangle::with_size(viewport.logical_size()));
            f(&mut nested);
            nested.inner
        })
    }

    fn draw_cached(
        &mut self,
        cache: &TextureCache,
        bounds: Rectangle,
        content: Rectangle,
        clip: Rectangle,
        composite: Composite,
    ) {
        use iced_wgpu::primitive::Renderer as _;

        let Some(opacity) = normalize_opacity(composite.opacity) else {
            return;
        };
        // Nothing non-finite reaches a backend: a NaN clip would pass
        // `Rectangle::intersection`, whose `f32::max` drops it.
        if !crate::geometry::is_finite(clip) {
            return;
        }
        let Some(placed) = Placed::new(
            &self.transformations,
            self.scale_factor,
            composite.transform,
            bounds,
        ) else {
            return;
        };
        let Some(view) = self.store.view(cache.id()) else {
            return;
        };
        self.store
            .note_composited(cache.id(), bounds, placed.to_root);

        // At rest the texture is cut to the content's own corners, measured
        // on the content inside the padding. The warp is defined on the same
        // content, and its own mask rounds those corners in real pixels.
        let inside = crate::geometry::content_shape(bounds, content);
        // The genie measures the content in device pixels. Under a stretch
        // or a skew the two axes differ, and the narrower scale is kept.
        // The rectangle's own mask needs no such compromise: it ramps along
        // its distance's direction through `Mask::from_device`.
        let (across_x, across_y) = crate::geometry::edge_scale(placed.local_affine());
        let ramp = across_x.min(across_y);
        let frame = crate::composite::Frame::new(bounds, content, composite.corners, ramp);
        let Some((device, drawn)) = visible(
            &self.transformations,
            self.scale_factor,
            placed.device,
            clip,
        ) else {
            return;
        };
        let projection =
            crate::composite::Projection::new(placed.to_local, bounds, device, placed.w_limit);
        let mask = crate::composite::Mask {
            // The projection's cut already ends the composite.
            w_limit: 0.0,
            corners: composite.corners,
            size: inside.size(),
            // Through the texture's uv, stretched over its bounds, and from
            // the padded origin to the content's.
            to_shape: Homography::from(
                Affine::with_translation(iced_core::Vector::new(-inside.x, -inside.y))
                    * Affine::with_scale(bounds.width, bounds.height),
            ) * projection.homography(),
            from_device: placed.local_affine(),
            edges: false,
        };
        // `snaps` composites with one tap, which is also what a rotated or
        // skewed `Snap` needs: see `resample::Kernel::for_filter`.
        let filter = composite.filter;

        let primitive = crate::composite::CompositePrimitive::new(
            view,
            opacity,
            filter,
            mask,
            composite.warp,
            frame,
            projection,
        );
        if !primitive.is_finite() {
            return;
        }

        self.with_layer(clip, |renderer| {
            renderer.inner.draw_primitive(drawn, primitive);
        });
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
        use iced_wgpu::primitive::Renderer as _;

        let Some(opacity) = normalize_opacity(opacity) else {
            return;
        };
        if !crate::geometry::is_finite(clip) {
            return;
        }
        // `frost` is handed over unresolved: the radius is in logical
        // pixels and the blur runs in the pixels of the *source* texture,
        // whose recorded scale (`scale` times that widget's supersample)
        // only the store knows. Resolving it here against this renderer's
        // own scale factor would halve the sigma of a supersampled source.
        let Some((view, placement)) = self.store.frosted(source.id(), frost) else {
            return;
        };
        let Some(glass) = Glass::new(
            &self.transformations,
            self.scale_factor,
            transform,
            bounds,
            placement,
        ) else {
            return;
        };

        // The derived view spans the source's normalised coordinates, so
        // the projection runs straight into them, and its edge ramp cuts
        // the backdrop where the source ends. The pane is cut in its own
        // frame, straight edges and corners alike, ramping across one
        // device pixel as drawn.
        let unit = Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0));
        let Some((device, drawn)) =
            visible(&self.transformations, self.scale_factor, glass.device, clip)
        else {
            return;
        };
        let projection =
            crate::composite::Projection::new(glass.to_source, unit, device, glass.source_limit);
        let from_uv = Affine::with_translation(iced_core::Vector::new(device.x, device.y))
            * Affine::with_scale(device.width, device.height);
        let mask = crate::composite::Mask {
            // The affine maps on either side leave `to_pane`'s `w` as it is.
            w_limit: glass.pane_limit,
            corners: frost.corners,
            size: bounds.size(),
            to_shape: Homography::from(Affine::with_translation(iced_core::Vector::new(
                -bounds.x, -bounds.y,
            ))) * glass.to_pane
                * Homography::from(from_uv),
            from_device: affine_or_jacobian(glass.to_pane, device.center()),
            edges: true,
        };
        // Glass does not warp: the frame only fills the uniform.
        let frame =
            crate::composite::Frame::new(bounds, bounds, iced_core::border::Radius::default(), 1.0);

        let primitive = crate::composite::CompositePrimitive::new(
            view,
            opacity,
            FilterQuality::Bilinear,
            mask,
            crate::warp::Warp::None,
            frame,
            projection,
        );
        if !primitive.is_finite() {
            return;
        }

        self.with_layer(clip, |renderer| {
            renderer.inner.draw_primitive(drawn, primitive);
        });
    }
}

#[cfg(feature = "tiny-skia")]
impl TinySkiaRenderer {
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
}

#[cfg(feature = "tiny-skia")]
impl compositor::Default for TinySkiaRenderer {
    type Compositor = crate::compositor::TinySkiaCompositor;
}

#[cfg(feature = "tiny-skia")]
impl TextureRenderer for TinySkiaRenderer {
    fn backend(&self) -> Backend {
        Backend::TinySkia
    }

    fn scale_factor(&self) -> f32 {
        self.scale_factor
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
        let store = Arc::clone(&self.store);

        store.record(cache, size, scale_factor, |inner, viewport| {
            let mut nested = Self::new(inner, Arc::clone(&store), scale_factor);
            nested.reset(Rectangle::with_size(viewport.logical_size()));
            f(&mut nested);
            nested.inner
        })
    }

    fn draw_cached(
        &mut self,
        cache: &TextureCache,
        bounds: Rectangle,
        content: Rectangle,
        clip: Rectangle,
        composite: Composite,
    ) {
        use crate::resample::{Corners, Kernel, Resample};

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
        let Some(fallback) = composite.warp.affine_transform(content) else {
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
        else {
            return;
        };
        self.store
            .note_composited(cache.id(), bounds, placed.to_root);

        // The raster covers the device pixels of the quad that the clip
        // lets through, on whole pixels: drawn one texel per device pixel,
        // `iced_tiny_skia` places it exactly.
        let clip_device = Affine::with_scale(self.scale_factor, self.scale_factor)
            * Affine::from(self.transformations.current());
        let Some(raster) = placed
            .device
            .intersection(&clip_device.bounds_of(clip))
            .map(whole_pixels)
        else {
            return;
        };
        let size = Size::new(raster.width as u32, raster.height as u32);
        if size.width == 0 || size.height == 0 {
            return;
        }
        if !crate::record::fits_cpu(size) {
            log::warn!(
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
        let corners = <[f32; 4]>::from(composite.corners);
        let corners = corners.iter().any(|radius| *radius > 0.0).then(|| Corners {
            shape: content,
            radii: crate::geometry::clamp_radii(content.size(), corners),
        });
        let resample = Resample {
            w_limit: placed.w_limit,
            to_local: placed.to_local,
            bounds,
            // Nearest is exact only on a grid that lands on the device's;
            // one turned or skewed by a negligible fraction of a pixel across
            // the texture still does.
            // Under perspective no grid lands on the device's.
            kernel: Kernel::for_filter(
                composite.filter,
                placed.to_root.to_affine().is_some_and(|to_root| {
                    crate::geometry::nearly_axis_aligned(
                        Affine::with_scale(self.scale_factor, self.scale_factor) * to_root,
                        bounds,
                        1.0,
                    )
                }),
            ),
            edge: crate::geometry::edge_scale(placed.local_affine()),
            corners,
            pane: None,
        };
        let origin = (raster.x as i32, raster.y as i32);
        let Some(handle) = self
            .store
            .handle_resampled(cache.id(), &resample, origin, size)
        else {
            return;
        };

        // Back into the renderer's current space, which `iced_tiny_skia`
        // maps to device pixels again. It places a raster at
        // `(x / texel size) as i32`, truncating towards zero, so the origin
        // is nudged a quarter pixel away from zero: the round trip through
        // logical pixels can land a hair short of the integer it started
        // from, and truncation would then drop a whole pixel.
        let Some(back) = clip_device.inverse() else {
            return;
        };
        let nudge = |value: f32| value + 0.25_f32.copysign(value);
        let device = Rectangle::new(Point::new(nudge(raster.x), nudge(raster.y)), raster.size());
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
            image::Renderer::draw_image(&mut renderer.inner, image, drawn, drawn);
        });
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
        use crate::resample::{Kernel, Pane, Resample};

        let Some(opacity) = normalize_opacity(opacity) else {
            return;
        };
        if !crate::geometry::is_finite(clip) {
            return;
        }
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
        let handle = self.store.frosted(source.id(), frost, |placement| {
            let glass = Glass::new(
                &self.transformations,
                self.scale_factor,
                transform,
                bounds,
                placement,
            )?;
            let device = glass
                .device
                .intersection(&clip_device.bounds_of(clip))
                .map(whole_pixels)?;
            let size = Size::new(device.width as u32, device.height as u32);
            if size.width == 0 || size.height == 0 {
                return None;
            }
            if !crate::record::fits_cpu(size) {
                log::warn!(
                    "{} as glass over {}x{} device pixels exceeds the software texture limit; \
                     it is not drawn",
                    source.id(),
                    size.width,
                    size.height
                );
                return None;
            }
            raster = Some(device);
            let resample = Resample {
                w_limit: glass.source_limit,
                to_local: glass.to_source,
                bounds: Rectangle::new(Point::ORIGIN, Size::new(1.0, 1.0)),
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
            };
            Some((resample, (device.x as i32, device.y as i32), size))
        });
        let (Some(handle), Some(raster)) = (handle, raster) else {
            return;
        };

        // Placed one texel per device pixel, nudged as `draw_cached` nudges
        // its raster against `iced_tiny_skia`'s truncation.
        let nudge = |value: f32| value + 0.25_f32.copysign(value);
        let device = Rectangle::new(Point::new(nudge(raster.x), nudge(raster.y)), raster.size());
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
            image::Renderer::draw_image(&mut renderer.inner, image, drawn, drawn);
        });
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

    fn scale_factor(&self) -> f32 {
        match self {
            Self::Primary(renderer) => renderer.scale_factor,
            Self::Secondary(renderer) => renderer.scale_factor,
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
        match self {
            Self::Primary(renderer) => {
                let store = Arc::clone(&renderer.store);

                store.record(cache, size, scale_factor, |inner, viewport| {
                    let mut nested =
                        Self::Primary(WgpuRenderer::new(inner, Arc::clone(&store), scale_factor));
                    nested.reset(Rectangle::with_size(viewport.logical_size()));
                    f(&mut nested);

                    match nested {
                        Self::Primary(nested) => nested.inner,
                        // `f` sees `&mut Renderer` and the halves have no
                        // public constructor, so the variant cannot change.
                        Self::Secondary(_) => unreachable!("a nested renderer keeps its backend"),
                    }
                })
            }
            Self::Secondary(renderer) => {
                let store = Arc::clone(&renderer.store);

                store.record(cache, size, scale_factor, |inner, viewport| {
                    let mut nested = Self::Secondary(TinySkiaRenderer::new(
                        inner,
                        Arc::clone(&store),
                        scale_factor,
                    ));
                    nested.reset(Rectangle::with_size(viewport.logical_size()));
                    f(&mut nested);

                    match nested {
                        Self::Secondary(nested) => nested.inner,
                        Self::Primary(_) => unreachable!("a nested renderer keeps its backend"),
                    }
                })
            }
        }
    }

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

#[cfg(feature = "wgpu")]
impl crate::RadialRenderer for WgpuRenderer {
    fn draw_radial(
        &mut self,
        bounds: Rectangle,
        fill: crate::Radial,
        corners: iced_core::border::Radius,
        opacity: f32,
        _cache: &mut crate::RadialCache,
    ) {
        use iced_wgpu::primitive::Renderer as _;
        if crate::radial::drawable(bounds, fill, opacity) {
            self.inner.draw_primitive(
                bounds,
                crate::radial::gpu::RadialPrimitive::new(bounds, fill, corners, opacity),
            );
        }
    }
}

#[cfg(feature = "tiny-skia")]
impl crate::RadialRenderer for TinySkiaRenderer {
    fn draw_radial(
        &mut self,
        bounds: Rectangle,
        fill: crate::Radial,
        corners: iced_core::border::Radius,
        opacity: f32,
        cache: &mut crate::RadialCache,
    ) {
        if !crate::radial::drawable(bounds, fill, opacity) {
            return;
        }
        let scale = self.scale_factor * self.transformations.current().scale_factor();
        let Some(handle) = cache.image(bounds, fill, corners, scale) else {
            return;
        };
        image::Renderer::draw_image(
            &mut self.inner,
            image::Image {
                handle,
                filter_method: image::FilterMethod::Linear,
                rotation: iced_core::Radians(0.0),
                border_radius: iced_core::border::Radius::default(),
                opacity: opacity.min(1.0),
                snap: false,
            },
            bounds,
            bounds,
        );
    }
}

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
impl crate::RadialRenderer for Renderer {
    fn draw_radial(
        &mut self,
        bounds: Rectangle,
        fill: crate::Radial,
        corners: iced_core::border::Radius,
        opacity: f32,
        cache: &mut crate::RadialCache,
    ) {
        match self {
            Self::Primary(renderer) => renderer.draw_radial(bounds, fill, corners, opacity, cache),
            Self::Secondary(renderer) => {
                renderer.draw_radial(bounds, fill, corners, opacity, cache);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn a_headless_wgpu_renderer_records_on_wgpu() {
        let renderer = headless(Some("wgpu")).expect("an adapter is available");
        assert_eq!(renderer.backend(), Backend::Wgpu);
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
        let (device, drawn) = visible(&inherited, 2.0, flung, clip).expect("it covers the clip");
        assert_eq!(
            device,
            Rectangle::new(Point::new(20.0, 0.0), Size::new(160.0, 160.0))
        );
        assert_eq!(drawn, clip);

        let away = Rectangle::new(Point::new(1e30, 0.0), Size::new(10.0, 10.0));
        assert!(visible(&inherited, 2.0, away, clip).is_none());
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
