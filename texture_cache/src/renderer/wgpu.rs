//! The `wgpu` backend half of [`Renderer`](super::Renderer).

use std::fmt;
use std::sync::Arc;

use iced_animate::transform::{Affine, Homography, Transform};
use iced_core::Renderer as _;
use iced_core::renderer::{self, Headless};
use iced_core::{
    Background, Color, Font, Pixels, Point, Rectangle, Size, Transformation, image, text,
};
use iced_graphics::{compositor, mesh};
use iced_wgpu::wgpu;

use crate::filter::FilterQuality;
use crate::record::{
    Composite, Frost, InternalRenderer, Record, TextureRenderer, WgpuCacheStore, normalize_opacity,
};
use crate::texture_cache::TextureCache;

use super::core::{
    RecordingTarget, RendererCore, ReplayTarget, decoration_visible_pixels, device_clip,
    device_map, frame_mismatch, note_primitive, past_simulated_limit, replay_display_list,
    tiles_forced, visible_device_pixels,
};
use super::placement::{
    Placed, append_grouped_reader_backdrops, frosted_live_element, frosted_snapshot_elements,
    grid_of, grouped_glass_elements, own_logical, snapshot_blur_support, viewport_safe, visible,
};
use super::{Backend, GpuRecording};

type WgpuCaptured = crate::display_list::Captured<
    <iced_wgpu::Renderer as text::Renderer>::Paragraph,
    <iced_wgpu::Renderer as text::Renderer>::Font,
>;

/// The wgpu half of [`Renderer`](super::Renderer): `iced_wgpu::Renderer` plus cache storage.
///
/// Not constructible by user code; the compositor and `Headless::new` build
/// it. Use [`Renderer`](super::Renderer).
pub struct WgpuRenderer {
    pub(super) inner: iced_wgpu::Renderer,
    pub(super) wgpu_segments: super::gpu_segments::Segments,
    /// The display lists being captured, innermost last; see
    /// [`TextureRenderer::capture`].
    pub(super) capture: Vec<WgpuCaptured>,
    pub(super) store: Arc<WgpuCacheStore>,
    pub(super) core: RendererCore,
}

impl GpuRecording for WgpuRenderer {
    fn finish_record(
        mut self,
        view: &wgpu::TextureView,
        viewport: &iced_graphics::Viewport,
    ) -> iced_wgpu::Renderer {
        self.present_segments(view, viewport, Color::TRANSPARENT);
        self.wgpu_segments.return_unused_to_pool(&self.store);
        self.inner
    }
}

impl WgpuRenderer {
    pub(crate) fn new(
        inner: impl Into<iced_wgpu::Renderer>,
        store: Arc<WgpuCacheStore>,
        scale_factor: f32,
    ) -> Self {
        store.ensure_publication_registration();
        Self {
            inner: inner.into(),
            wgpu_segments: super::gpu_segments::Segments::default(),
            capture: Vec::new(),
            store,
            core: RendererCore::new(scale_factor),
        }
    }

    /// Records a box shadow into a private offscreen texture and enqueues it
    /// into the active isolation run so `draw_box_shadow` never flushes an open
    /// isolation scope.
    fn draw_box_shadow_isolated(
        &mut self,
        paint: &crate::shadow_paint::ShadowPaint,
        cache: &crate::shadow_paint::ShadowCache,
        pixels: [i32; 4],
        transformation: Transformation,
        bounds: Rectangle,
        layer: Rectangle,
    ) {
        let width = pixels[2].saturating_sub(pixels[0]).max(0).cast_unsigned();
        let height = pixels[3].saturating_sub(pixels[1]).max(0).cast_unsigned();
        if width == 0 || height == 0 {
            return;
        }
        let temp = crate::node::quietly(TextureCache::new);
        let grid = (pixels[0], pixels[1]);
        let rec = self.record_in_grid(
            &temp,
            Size::new(width, height),
            self.core.scale_factor,
            grid,
            |nested| {
                nested.with_transformation(transformation, |r| {
                    r.draw_box_shadow(paint, cache);
                });
            },
        );
        if !matches!(rec, Record::Uncacheable) {
            self.draw_cached(
                &temp,
                bounds,
                bounds,
                layer,
                Composite::new(FilterQuality::Bilinear),
            );
        }
    }

    /// Records a decorative stroke into a private offscreen texture and
    /// enqueues it into the active isolation run so `draw_decoration` never
    /// flushes an open isolation scope.
    fn draw_decoration_isolated(
        &mut self,
        paint: &crate::DecorationPaint,
        cache: &crate::DecorationCache,
        pixels: [i32; 4],
        transformation: Transformation,
        root_bounds: Rectangle,
        root_layer: Rectangle,
    ) {
        let width = pixels[2].saturating_sub(pixels[0]).max(0).cast_unsigned();
        let height = pixels[3].saturating_sub(pixels[1]).max(0).cast_unsigned();
        if width == 0 || height == 0 {
            return;
        }
        let temp = crate::node::quietly(TextureCache::new);
        let grid = (pixels[0], pixels[1]);
        let rec = self.record_in_grid(
            &temp,
            Size::new(width, height),
            self.core.scale_factor,
            grid,
            |nested| {
                nested.with_transformation(transformation, |r| {
                    crate::DecorationRenderer::draw_decoration(r, paint, cache);
                });
            },
        );
        if !matches!(rec, Record::Uncacheable) {
            if transformation == Transformation::IDENTITY {
                self.draw_cached(
                    &temp,
                    root_bounds,
                    root_bounds,
                    root_layer,
                    Composite::new(FilterQuality::Bilinear),
                );
            } else {
                self.with_transformation(transformation.inverse(), |r| {
                    r.draw_cached(
                        &temp,
                        root_bounds,
                        root_bounds,
                        root_layer,
                        Composite::new(FilterQuality::Bilinear),
                    );
                });
            }
        }
    }

    /// Draws an overflow dashed decoration (`dash_segments.len() > 16`) by
    /// uploading cached CPU-rasterised strip tiles into the renderer's texture
    /// store and compositing them 1:1 in root logical space.
    fn draw_decoration_ext_dash(
        &mut self,
        paint: &crate::DecorationPaint,
        cache: &crate::DecorationCache,
        device: crate::decoration_paint::Device,
        pixels: [i32; 4],
        transformation: Transformation,
    ) {
        let max_dim = self.store.gpu().max_texture_dimension;
        let store = Arc::clone(&self.store);
        let sf = self.core.scale_factor;
        let tiles = cache.gpu_ext_dash_tiles(
            paint,
            device,
            pixels,
            sf,
            max_dim,
            |tex| store.holds(tex.id()),
            |transfer| crate::node::quietly(|| store.import_transfer_image(transfer)),
        );
        let draw_tiles = |renderer: &mut Self| {
            for (tex, rect) in tiles {
                let tile_bounds = crate::gradient::logical(rect, sf, [0.0, 0.0]);
                let tile_layer = if renderer.core.clips.is_empty() {
                    tile_bounds
                } else {
                    let Some(cut) = renderer
                        .core
                        .clips
                        .iter()
                        .try_fold(tile_bounds, |acc, (clip, _)| acc.intersection(clip))
                    else {
                        continue;
                    };
                    cut
                };
                renderer.draw_cached(
                    &tex,
                    tile_bounds,
                    tile_bounds,
                    tile_layer,
                    Composite::new(FilterQuality::Bilinear),
                );
            }
        };
        if transformation == Transformation::IDENTITY {
            draw_tiles(self);
        } else {
            self.with_transformation(transformation.inverse(), draw_tiles);
        }
    }

    /// Marks the next layer opened as a stacking one.
    pub(crate) fn mark_stacking(&mut self) {
        self.core.mark_stacking();
    }

    pub(super) fn shown_device(&self) -> Option<Rectangle> {
        self.core.shown_device()
    }

    fn before_openings(&mut self, f: impl FnOnce(&mut Self)) {
        let saved = self.core.suspend_openings();
        f(self);
        self.core.restore_openings(saved);
    }

    fn drawing(&mut self) -> &mut iced_wgpu::Renderer {
        // The run hand-off remains the ordering boundary.
        self.flush_run();
        self.core.drain_openings(&mut self.inner);
        &mut self.inner
    }

    /// Non-mutating validation of the target/scale check performed by
    /// [`finish_frame`](Self::finish_frame). Allows a compositor to
    /// distinguish a target/scale mismatch from a transient surface
    /// acquire failure before committing irreversible frame/publication
    /// boundary state.
    #[allow(dead_code, reason = "used by WgpuCompositor::present")]
    pub(crate) fn check_frame(
        &self,
        physical: Size<u32>,
        scale_factor: f32,
    ) -> Result<(), crate::FrameError> {
        self.core.check_frame(physical, scale_factor)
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
        // The end of the frame ends its last run.
        self.core.feedback_begun = false;
        self.flush_run();
        crate::publication::finish_boundary(self.store.publication_domain(), self.frames_of());
        let begun = self.core.frame.take();
        let _ = self.core.quads_snap.take();
        let drawn = self.core.scale_factor;
        self.snapshots().finish_window_frame(drawn);
        self.set_scale_factor(scale_factor);
        RendererCore::validate_frame_target(begun, drawn, physical, scale_factor)
    }

    /// See [`TextureRenderer::screenshot_frame`].
    pub(super) fn capture_frame(
        &mut self,
        target: crate::FrameTarget,
        background: Color,
    ) -> Result<Vec<u8>, crate::FrameError> {
        if self.core.target.is_some() {
            return Err(crate::FrameError::InsideRecord);
        }
        if self.core.frame.is_none() {
            return Err(crate::FrameError::NotBegun);
        }
        let finished = self.finish_frame(target.physical(), target.scale_factor());
        if let Err(error) = finished {
            frame_mismatch(&error);
            return Err(error);
        }
        Ok(self.capture_and_advance(target.physical(), target.scale_factor(), background))
    }

    /// Age cached resources after deferred draws have used them.
    pub(crate) fn capture_and_advance(
        &mut self,
        size: Size<u32>,
        scale_factor: f32,
        background: Color,
    ) -> Vec<u8> {
        let pixels = self.capture_backend(size, scale_factor, background);
        let _ = self.core.quads_snap.take();
        self.store.begin_frame();
        pixels
    }

    /// See [`TextureRenderer::begin_frame`].
    pub(super) fn begin(&mut self, target: crate::FrameTarget) -> Result<(), crate::FrameError> {
        if self.core.target.is_some() {
            return Err(crate::FrameError::InsideRecord);
        }
        self.set_scale_factor(target.scale_factor());
        crate::node::publish_feedback(self);
        self.core.enter_quads_snap(true);
        self.reset_drawing(target.logical());
        self.core.frame = Some(target);
        self.core.feedback_begun = true;
        crate::node::begin_local_read_phase(self);
        Ok(())
    }

    fn reset_drawing(&mut self, new_bounds: Rectangle) {
        self.reset_segments();
        self.core.reset_state(new_bounds);
        self.inner.reset(new_bounds);
    }

    pub(super) fn enter_grid(&mut self, grid: (i32, i32)) {
        self.core.enter_grid(grid, &mut self.inner);
    }

    pub(super) fn leave_grid(&mut self) {
        // The end of a recording ends its last run.
        self.flush_run();
        self.core.leave_grid(&mut self.inner);
    }

    /// Adopts the scale factor of the frame being presented, and
    /// publishes it to `iced_animate`, whose pixel-snapped layout
    /// has no other way to learn how large a device pixel is.
    pub(crate) fn set_scale_factor(&mut self, scale_factor: f32) {
        self.core.scale_factor = scale_factor;
        self.snapshots().set_window_scale(scale_factor);
        iced_animate::set_scale_factor(scale_factor);
    }

    /// [`TextureRenderer::draw_context`] on wgpu: see `context_gpu.rs`.
    #[allow(
        clippy::too_many_lines,
        reason = "source validation, retained read setup and primitive enqueue form one ordered draw"
    )]
    fn draw_context_gpu(&mut self, planes: &[crate::ContextPlane], clip: Rectangle) {
        use iced_wgpu::primitive::Renderer as _;

        if !self.core.draws() || !crate::geometry::is_finite(clip) || !self.core.bounded() {
            return;
        }
        let current = self.core.transformations.current();
        let to_device = Affine::with_scale(self.core.scale_factor, self.core.scale_factor)
            * Affine::from(current);
        let Some(shown) = self
            .shown_device()
            .and_then(|shown| to_device.map_bounds(clip)?.intersection(&shown))
        else {
            return;
        };
        let mut planes = planes.to_vec();
        for plane in &mut planes {
            let Some(sampling) = plane.snapshot.clone() else {
                continue;
            };
            let Some((_, texture_size)) = self.store.read_view_and_size(plane.cache.id()) else {
                continue;
            };
            let Some(current_read) =
                crate::sampling::WindowRead::new(plane, to_device, texture_size)
            else {
                continue;
            };
            let projected = (iced_animate::transform::Homography::from(to_device)
                * plane.transform.flatten())
            .map_bounds(plane.layer());
            let Some(raster) = projected.and_then(|projected| projected.intersection(&shown))
            else {
                continue;
            };
            let centre = (
                raster.x + raster.width * 0.5,
                raster.y + raster.height * 0.5,
            );
            if let Some((mip, mip_bounds)) = sampling.resolve_mip_window(
                self,
                &current_read.read,
                current_read.domain,
                current_read.grid,
                raster,
                centre,
                plane.layer(),
            ) {
                plane.bounds = mip_bounds;
                plane.window = None;
                plane.sample_grid = None;
                plane.mip_window = Some((mip.origin, mip.level_size));
                plane.cache = mip.cache;
            }
        }
        let views: Vec<_> = planes
            .iter()
            .map(|plane| self.store.read_view_and_size(plane.cache.id()))
            .collect();
        let shaded =
            crate::context_gpu::ContextPrimitive::shading_reads(&planes, to_device, &views);
        let mut budget = self.core.order_budget();
        let fragments =
            crate::context::build_fragments(&planes, to_device, None, None, &mut budget);
        self.core.set_order_budget(budget);
        if fragments.is_empty() {
            return;
        }
        let mut x0 = i32::MAX;
        let mut y0 = i32::MAX;
        let mut x1 = i32::MIN;
        let mut y1 = i32::MIN;
        for frag in &fragments {
            x0 = x0.min(frag.bbox[0]);
            y0 = y0.min(frag.bbox[1]);
            x1 = x1.max(frag.bbox[2]);
            y1 = y1.max(frag.bbox[3]);
        }
        let bounds = Rectangle::new(
            Point::new(x0 as f32, y0 as f32),
            Size::new((x1 - x0) as f32, (y1 - y0) as f32),
        );
        let Some(device) = bounds.intersection(&shown) else {
            return;
        };
        let primitive =
            crate::context_gpu::ContextPrimitive::new(planes, fragments, to_device, shaded, device)
                .in_grid(self.core.grid.into());
        let Some(back) = to_device.inverse() else {
            return;
        };
        let Some(drawn) = back.map_bounds(viewport_safe(
            device,
            self.store.gpu().max_texture_dimension,
        )) else {
            return;
        };
        note_primitive(device);
        self.with_layer(clip, |renderer| {
            renderer.drawing().draw_primitive(drawn, primitive);
        });
    }

    /// Stores the open run, if any, as one evaluation.
    pub(super) fn flush_run(&mut self) {
        // Stored under the layers and transformations opened since but not
        // yet handed to the backend (`before_openings`).
        self.before_openings(|renderer| {
            if let Some(run) = renderer.core.run.take(
                Affine::from(renderer.core.transformations.current()),
                renderer.core.root.clone(),
            ) {
                // Its elements were accepted while drawing; a boundary met
                // inside a scope that draws nothing (a measuring walk, say)
                // still stores them (finish pass RUNSON: glass_reach G5, the
                // source vanished).
                renderer.core.primitives.push(true);
                let to_device =
                    Affine::with_scale(renderer.core.scale_factor, renderer.core.scale_factor)
                        * Affine::from(renderer.core.transformations.current());
                if run.needs_deferred() {
                    if run.has_glass() {
                        renderer.store.mark_reader();
                    }
                    renderer.enqueue_gpu_glass(run, to_device);
                    let _ = renderer.core.primitives.pop();
                    return;
                }
                if let Some(planes) = run.planes() {
                    renderer.draw_context_gpu(&planes, run.clip);
                }
                let _ = renderer.core.primitives.pop();
            }
        });
    }

    fn trace_stock_quad(&self, quad: &renderer::Quad, background: &Background) {
        log::trace!(
            "GPU prefix stock quad root={:?} recording={} quad={quad:?} background={background:?}",
            self.core.root.id(),
            self.core.target.is_some(),
        );
    }

    /// Mirrors `iced_wgpu`'s headless renderer, but keeps the device so
    /// caches record and composite exactly as in a window.
    pub(super) async fn headless_new(
        default_font: Font,
        default_text_size: Pixels,
        backend: Option<&str>,
    ) -> Option<Self> {
        use crate::compositor::{ProbeLock, headless_format, instance_flags, request_gpu};

        if backend.is_some_and(|backend| backend != "wgpu") {
            return None;
        }
        // Test builds only: a share of the cross-process device budget,
        // before the probe lock (a wait for it must not stall this
        // process's other probes); the store keeps it while the device
        // lives.
        #[cfg(any(test, feature = "internal-testing"))]
        let permit = crate::gpu_permit::for_headless()?;
        // One instance creation at a time in the process: see `ProbeLock`.
        let instance = {
            let _probe = ProbeLock::acquire();
            wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
                flags: instance_flags(),
                ..wgpu::InstanceDescriptor::default()
            })
        };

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

        let store = WgpuCacheStore::new(gpu, default_font, default_text_size);
        #[cfg(any(test, feature = "internal-testing"))]
        let store = store.holding(permit);
        let store = Arc::new(store);
        Some(Self::new(store.new_window_renderer(), store, 1.0))
    }

    /// Advances this top-level window's private cache/snapshot clock. The
    /// compositor's store is only a factory: each window has its own cache namespace.
    pub(crate) fn store_frame_boundary(&self) {
        self.store.begin_frame();
    }

    /// A second top-level window namespace on this headless renderer's
    /// device/domain. The caller must keep `self` alive: it owns the GPU
    /// budget permit while the sibling holds cloned device handles.
    #[cfg(any(test, feature = "internal-testing"))]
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

impl fmt::Debug for WgpuRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WgpuRenderer")
            .field("scale_factor", &self.core.scale_factor)
            .finish_non_exhaustive()
    }
}

impl renderer::Renderer for WgpuRenderer {
    fn start_layer(&mut self, bounds: Rectangle) {
        // A flush can open its own layers. Reserve this layer's
        // clip kind before drawing those layers.
        let (kind, command) = self.core.take_layer_kind(bounds);
        // No run boundary, unless the layer would cut the run.
        if !self.core.run.in_isolation()
            && !self
                .core
                .run
                .fits_in(bounds, Affine::from(self.core.transformations.current()))
        {
            self.flush_run();
        }
        self.core
            .push_layer(bounds, kind, &mut self.capture, command);
    }

    fn end_layer(&mut self) {
        // No run boundary: its elements carry the layer's clip.
        if self.core.pop_layer(&mut self.capture, &mut self.inner) {
            self.drawing().end_layer();
        }
    }

    fn start_transformation(&mut self, transformation: Transformation) {
        self.core
            .push_transformation(transformation, &mut self.capture, &mut self.inner);
    }

    fn end_transformation(&mut self) {
        if self
            .core
            .pop_transformation(&mut self.capture, &mut self.inner)
        {
            self.drawing().end_transformation();
        }
    }

    fn fill_quad(&mut self, quad: renderer::Quad, background: impl Into<Background>) {
        let background = background.into();
        if self.core.record_quad(quad, background, &mut self.capture) {
            self.trace_stock_quad(&quad, &background);
            self.drawing().fill_quad(quad, background);
        }
    }

    fn reset(&mut self, new_bounds: Rectangle) {
        // The frame's drawing starts here: what `iced_animate`
        // snaps to is this renderer's scale, whichever window was
        // presented last.
        if self.core.target.is_none() {
            if std::mem::take(&mut self.core.feedback_begun) {
                // Reset discards pending drawing. Admit only sources whose
                // records still prove the previous completed frame.
                crate::node::publish_late_local_reads(self);
                // UI reconciliation can remove a source after
                // begin_frame already froze the previous picture.
                crate::node::release_late_closing(self.frames_of(), self.frame());
            }
            crate::node::publish_feedback(self);
            iced_animate::set_scale_factor(self.core.scale_factor);
            self.core.enter_quads_snap(true);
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

impl text::Renderer for WgpuRenderer {
    type Font = <iced_wgpu::Renderer as text::Renderer>::Font;
    type Paragraph = <iced_wgpu::Renderer as text::Renderer>::Paragraph;
    type Editor = <iced_wgpu::Renderer as text::Renderer>::Editor;

    const ICON_FONT: Font = <iced_wgpu::Renderer as text::Renderer>::ICON_FONT;
    const CHECKMARK_ICON: char = <iced_wgpu::Renderer as text::Renderer>::CHECKMARK_ICON;
    const ARROW_DOWN_ICON: char = <iced_wgpu::Renderer as text::Renderer>::ARROW_DOWN_ICON;
    const SCROLL_UP_ICON: char = <iced_wgpu::Renderer as text::Renderer>::SCROLL_UP_ICON;
    const SCROLL_DOWN_ICON: char = <iced_wgpu::Renderer as text::Renderer>::SCROLL_DOWN_ICON;
    const SCROLL_LEFT_ICON: char = <iced_wgpu::Renderer as text::Renderer>::SCROLL_LEFT_ICON;
    const SCROLL_RIGHT_ICON: char = <iced_wgpu::Renderer as text::Renderer>::SCROLL_RIGHT_ICON;
    const ICED_LOGO: char = <iced_wgpu::Renderer as text::Renderer>::ICED_LOGO;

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
        if self.core.keep(&mut self.capture, || {
            crate::display_list::Command::Paragraph(paragraph.clone(), position, color, clip_bounds)
        }) {
            return;
        }
        if self.core.draws() {
            self.drawing()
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
        if RendererCore::unkeepable(&mut self.capture) {
            return;
        }
        if self.core.draws() {
            self.drawing()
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
        if let Some(text) = self.core.keep_owned(&mut self.capture, text, |text| {
            crate::display_list::Command::Text(text, position, color, clip_bounds)
        }) && self.core.draws()
        {
            self.drawing().fill_text(text, position, color, clip_bounds);
        }
    }
}

impl iced_graphics::text::Renderer for WgpuRenderer {
    fn fill_raw(&mut self, raw: iced_graphics::text::Raw) {
        if let Some(raw) =
            self.core
                .keep_owned(&mut self.capture, raw, crate::display_list::Command::Raw)
            && self.core.draws()
        {
            self.drawing().fill_raw(raw);
        }
    }
}

impl mesh::Renderer for WgpuRenderer {
    fn draw_mesh(&mut self, mesh: mesh::Mesh) {
        if let Some(mesh) =
            self.core
                .keep_owned(&mut self.capture, mesh, crate::display_list::Command::Mesh)
            && self.core.draws()
        {
            self.drawing().draw_mesh(mesh);
        }
    }

    fn draw_mesh_cache(&mut self, cache: mesh::Cache) {
        if let Some(cache) = self.core.keep_owned(
            &mut self.capture,
            cache,
            crate::display_list::Command::MeshCache,
        ) && self.core.draws()
        {
            self.drawing().draw_mesh_cache(cache);
        }
    }
}

#[cfg(feature = "svg")]
impl iced_core::svg::Renderer for WgpuRenderer {
    fn measure_svg(&self, handle: &iced_core::svg::Handle) -> Size<u32> {
        self.inner.measure_svg(handle)
    }

    fn draw_svg(&mut self, svg: iced_core::Svg, bounds: Rectangle, clip_bounds: Rectangle) {
        if let Some(svg) = self.core.keep_owned(&mut self.capture, svg, |svg| {
            crate::display_list::Command::Svg(svg, bounds, clip_bounds)
        }) && self.core.draws()
        {
            self.drawing().draw_svg(svg, bounds, clip_bounds);
        }
    }
}

#[cfg(feature = "canvas")]
impl iced_graphics::geometry::Renderer for WgpuRenderer {
    type Geometry = <iced_wgpu::Renderer as iced_graphics::geometry::Renderer>::Geometry;
    type Frame = <iced_wgpu::Renderer as iced_graphics::geometry::Renderer>::Frame;

    fn new_frame(&self, bounds: Rectangle) -> Self::Frame {
        self.inner.new_frame(bounds)
    }

    fn draw_geometry(&mut self, geometry: Self::Geometry) {
        // A canvas's geometry cannot be kept: see `display_list`.
        if RendererCore::unkeepable(&mut self.capture) {
            return;
        }
        if self.core.draws() {
            self.drawing().draw_geometry(geometry);
        }
    }
}

#[cfg(feature = "image")]
impl image::Renderer for WgpuRenderer {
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
        if let Some(image) = self.core.keep_owned(&mut self.capture, image, |image| {
            crate::display_list::Command::Image(image, bounds, clip_bounds)
        }) && self.core.draws()
        {
            // Loaded now: iced_wgpu otherwise uploads a large raster
            // on a later frame (measured: a 1024² image first shows
            // on the third frame), and a texture recorded before
            // then would keep the image out until its next record.
            let _ = self.inner.load_image(&image.handle);
            self.drawing().draw_image(image, bounds, clip_bounds);
        }
    }
}

impl Headless for WgpuRenderer {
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

impl ReplayTarget for WgpuRenderer {
    fn note_direct_reader_replay(&mut self) {
        if self.core.draws() {
            if let Some(captured) = self.capture.last_mut() {
                captured.direct_reader = true;
            } else {
                self.store.mark_reader();
            }
        }
    }

    fn mark_stacking_layer(&mut self) {
        self.mark_stacking();
    }

    #[cfg(feature = "svg")]
    fn replay_svg(&mut self, svg: iced_core::Svg, bounds: Rectangle, clip: Rectangle) {
        iced_core::svg::Renderer::draw_svg(self, svg, bounds, clip);
    }

    fn replay_image(
        &mut self,
        image: image::Image<image::Handle>,
        bounds: Rectangle,
        clip: Rectangle,
    ) {
        #[cfg(feature = "image")]
        image::Renderer::draw_image(self, image, bounds, clip);
        #[cfg(not(feature = "image"))]
        let _ = (image, bounds, clip);
    }
}

// The path widget's perspective path draws meshes: the wgpu half does, the
// software half (like `iced_tiny_skia` itself) does not.
#[cfg(feature = "canvas")]
impl iced_animate::widget::MeshSupport for WgpuRenderer {
    fn draws_meshes(&self) -> bool {
        true
    }
}

impl compositor::Default for WgpuRenderer {
    type Compositor = crate::compositor::WgpuCompositor;
}

impl iced_animate::DeviceGrid for WgpuRenderer {
    fn device_scale(&self) -> Option<f32> {
        Some(self.core.scale_factor)
    }
}

impl TextureRenderer for WgpuRenderer {
    fn backend(&self) -> Backend {
        Backend::Wgpu
    }

    fn scale_factor(&self) -> f32 {
        self.core.scale_factor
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
        // A texture the open run reads, recorded again: while inside an open
        // isolation scope, freeze queued reads in place so the scope stays
        // intact; otherwise store the run first. Any other record leaves it open.
        if self.core.run.reads(cache.id()) || self.core.run.stale() {
            let frozen = self.core.run.in_isolation() && {
                let store = Arc::clone(&self.store);
                self.core
                    .run
                    .freeze_caches(cache.id(), |src| store.freeze_texture(src))
            };
            if !frozen {
                self.flush_run();
            }
        }
        // A simulated device limit refuses what the device would.
        if past_simulated_limit(size) {
            return Record::Uncacheable;
        }
        let store = Arc::clone(&self.store);
        // Glass inside is recorded again once what it read changes (G5).
        let _running =
            crate::node::glass_recording(&*store, store.snapshots(), cache, scale_factor, grid);

        store.record(cache, size, scale_factor, |inner, viewport| {
            let mut nested = Self::new(inner, Arc::clone(&store), scale_factor);
            nested.core.target = Some(RecordingTarget::new(cache, size));
            nested.core.root = cache.clone();
            nested.reset(Rectangle::with_size(viewport.logical_size()));
            nested.core.order_budget = Arc::clone(&self.core.order_budget);
            nested.enter_grid(grid);
            // A layer inside is baked into this texture, unless it is the
            // recording layer's own content, which says otherwise inside `f`.
            crate::layer_context::with_frame(crate::layer_context::Frame::Barrier, || {
                crate::node::glass_collecting(store.snapshots(), cache, scale_factor, grid, || {
                    f(&mut nested);
                });
            });
            nested.leave_grid();
            nested.flush_run();
            nested
        })
    }

    fn with_primitives(&mut self, enabled: bool, f: impl FnOnce(&mut Self)) {
        struct Guard<'a>(&'a mut WgpuRenderer);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let _ = self.0.core.primitives.pop();
            }
        }
        self.core.primitives.push(enabled);
        let guard = Guard(self);
        f(guard.0);
    }

    fn capture(&mut self, f: impl FnOnce(&mut Self)) -> crate::DisplayList {
        struct Guard<'a>(&'a mut WgpuRenderer);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let _ = self.0.core.primitives.pop();
                let _ = self.0.capture.pop();
            }
        }
        // What is kept is drawn when replayed, whatever is dropped around
        // the capture now.
        self.capture.push(crate::display_list::Captured::default());
        self.core.primitives.push(true);
        let guard = Guard(self);
        f(guard.0);
        let _ = guard.0.core.primitives.pop();
        let captured = guard.0.capture.pop().unwrap_or_default();
        let backend = guard.0.backend();
        std::mem::forget(guard);
        captured.finish(backend)
    }

    fn replay(&mut self, list: &crate::DisplayList) -> bool {
        // Drawn again from the list: no widget drew text.
        crate::discovery::replaying(|| replay_display_list(self, list))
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
        self.core.recording()
    }

    fn recording_grid(&self) -> (i32, i32) {
        grid_of(self.core.grid)
    }

    fn placement_of(&self, cache: crate::TextureCacheId) -> Option<Homography> {
        self.store.placement_of(cache)
    }

    fn recorded_of(&self, cache: &TextureCache) -> Option<(Size<u32>, f32)> {
        self.store.recorded_of(cache.id())
    }

    fn note_placed(&mut self, cache: &TextureCache, bounds: Rectangle, transform: Transform) {
        if let Some(placed) = Placed::new(
            &self.core.transformations,
            self.core.scale_factor,
            transform,
            bounds,
        ) {
            self.store.note_placed(
                cache.id(),
                bounds,
                own_logical(self.core.grid, self.core.scale_factor, placed.to_root),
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
        self.core.transformations.current()
    }

    fn clip_depth(&self) -> usize {
        self.core.clips.len()
    }

    fn clip_since(&self, depth: usize) -> Option<Rectangle> {
        self.core.clip_since(depth)
    }

    fn draw_context(&mut self, planes: &[crate::ContextPlane], clip: Rectangle) {
        if self.core.keep(&mut self.capture, || {
            crate::display_list::Command::Context(planes.to_vec(), clip)
        }) {
            return;
        }
        if !self.core.draws() || !self.core.bounded() {
            return;
        }
        // Enqueue whole-plane 3D contexts into the open run so a subsequent
        // root glass or drop-shadow operation can read offscreen planes
        // sparsely; when no glass joins the run, `flush_run` dispatches
        // directly to hardware-blended `draw_context_gpu`.
        if planes.iter().all(|p| p.piece.is_none()) {
            let block = self.core.run.next_block();
            for plane in planes {
                let plane = plane.for_draw(self.core.root.id());
                self.push_run_element(crate::glass_graph::RunElement { plane, block }, clip);
            }
            return;
        }
        self.flush_run();
        self.draw_context_gpu(planes, clip);
    }

    fn note_flattened(&mut self, cache: &TextureCache, surface: Option<&TextureCache>) -> bool {
        self.store
            .note_flattened(cache.id(), surface.map(TextureCache::id))
    }

    #[allow(clippy::too_many_lines)] // the composite draw, read top to bottom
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
        if self.core.keep(&mut self.capture, || {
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
        if !self.core.draws() || !self.core.bounded() {
            return;
        }
        if composite.snapshot.is_none()
            && composite.owned.is_none()
            && self.store.reader_derived(cache)
        {
            composite.snapshot = self.store.reader_sampling(cache);
        }
        #[cfg(any(test, feature = "internal-testing"))]
        if self.recording().is_none() {
            // A composite drawn onto the frame, for the tests' model.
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
            &self.core.transformations,
            self.core.scale_factor,
            composite.transform,
            quad,
        )
        .map(|placed| {
            placed.cut_as(
                composite.owned,
                &self.core.transformations,
                self.core.scale_factor,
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
            own_logical(self.core.grid, self.core.scale_factor, placed.to_root),
        );
        if !composite.blend.is_normal() || self.core.run.in_isolation() {
            let Some(run_clip) = self.core.run_clip(clip, composite.viewport_clip) else {
                return;
            };
            self.store.touch(cache.id());
            let block = self.core.run.next_block();
            let to_root = Affine::from(self.core.transformations.current());
            for mut plane in crate::glass_graph::planes_of(
                cache,
                bounds,
                content,
                &composite,
                composite.transform.to_matrix(),
                opacity,
            ) {
                if !plane.sample_only && !composite.blend.is_normal() {
                    plane.op = crate::glass_graph::RunOp::Blend {
                        mode: composite.blend,
                    };
                }
                plane.block = block;
                self.core.run.push(
                    crate::glass_graph::RunElement { plane, block },
                    run_clip,
                    to_root,
                );
            }
            return;
        }
        self.flush_run();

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
        let Some((clip_planes, clip_bounds)) = device_clip(
            &self.core.transformations,
            self.core.scale_factor,
            composite.clip,
        ) else {
            return;
        };
        let Some(placed_device) = placed.device.intersection(&clip_bounds) else {
            return;
        };

        // Only what the target shows: see `bounded`.
        let Some((device, drawn)) = self.shown_device().and_then(|shown| {
            visible(
                &self.core.transformations,
                self.core.scale_factor,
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
        // `Snap` reads the nearest texel under any map: see
        // `resample::Kernel::for_filter`.
        let filter = composite.quality;

        // A uniformly minifying version-owned snapshot is first
        // integrated from its complete native mip windows into this exact
        // device raster. The final composite keeps the authored projection,
        // mask, opacity and source-part ownership, but reads the prepared
        // raster by an exact device-pixel copy. Mixed point/minified rasters
        // remain on the ordinary sampler.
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
            let device_rect = Rectangle::new(
                Point::new(device.x + self.core.grid.x, device.y + self.core.grid.y),
                device.size(),
            );
            let centre = (
                device_rect.x + device_rect.width * 0.5,
                device_rect.y + device_rect.height * 0.5,
            );
            // A part reads only its own part of the grid: its window is cut
            // to it, so it fits where the part does.
            let part = composite.owned.map(crate::snapshot::part_texels);
            if let Some((mip, mip_bounds)) = sampling.resolve_owned_mip_window(
                self,
                &source_read,
                (0, 0),
                texels,
                device_rect,
                centre,
                layer,
                part,
            ) && let Some((mip_view, _)) = self.store.view_and_size(mip.cache.id())
            {
                view = mip_view;
                read = crate::read::ReadMap::new(
                    placed.to_device,
                    mip_bounds,
                    (mip.level_size.width as f32, mip.level_size.height as f32),
                );
                owned[1] = [
                    mip.origin.0 as f32,
                    mip.origin.1 as f32,
                    mip.level_size.width as f32,
                    mip.level_size.height as f32,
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
        // A tile's part as device half-planes: its neighbours, composited
        // in frames of their own, meet it on the same line.
        .owned_planes(
            composite
                .owned
                .map_or(crate::composite::OWNS_EVERYTHING, |(owned, _, _)| {
                    crate::composite::owned_in_device(placed.to_local, owned)
                }),
        )
        .in_grid(self.core.grid)
        .on_device(Rectangle::new(
            Point::new(device.x - self.core.grid.x, device.y - self.core.grid.y),
            device.size(),
        ))
        .read(read)
        .llvmpipe_gl(self.store.gpu().is_llvmpipe_gl);
        if !primitive.is_finite() {
            return;
        }
        note_primitive(device);
        self.with_layer(clip, |renderer| {
            renderer.drawing().draw_primitive(drawn, primitive);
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
        if !frost.radius.is_finite()
            || frost.radius < 0.0
            || (frost.radius == 0.0 && frost.filter.filters().is_empty())
        {
            return;
        }
        if !self.core.run.in_isolation() {
            self.flush_run();
        }
        let viewport_clip = self.core.frosted_viewport_clip;
        if self.core.keep(&mut self.capture, || {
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
        if !self.core.draws() || !self.core.bounded() {
            return;
        }
        let Some(opacity) = normalize_opacity(opacity) else {
            return;
        };
        if !crate::geometry::is_finite(clip) {
            return;
        }
        let Some(clip) = self.core.run_clip(clip, viewport_clip) else {
            return;
        };
        let places = Arc::clone(&self.store);
        crate::node::note_glass_drawn(self, &*places, source.id());
        let Some(read) = self.store.glass_read(source.id()) else {
            return;
        };
        let Some(named) = crate::node::live_glass_source(
            &*places,
            source.id(),
            &read,
            self.recording().map(|(id, _)| id),
            self.recording_grid(),
            self.scale_factor(),
        ) else {
            return;
        };
        self.store.mark_reader();
        let block = self.core.run.next_block();
        let element = frosted_live_element(
            named,
            self.core.root.id(),
            bounds,
            transform,
            opacity,
            &frost,
            block,
        );
        self.core.run.push(
            element,
            clip,
            Affine::from(self.core.transformations.current()),
        );
    }
}

impl crate::record::InternalRenderer for WgpuRenderer {
    fn records_precede(&self, epoch: u64) -> bool {
        self.store.records_precede(epoch)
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

    fn next_block(&mut self) -> u32 {
        self.core.run.next_block()
    }

    fn push_run_element(&mut self, element: crate::glass_graph::RunElement, clip: Rectangle) {
        if self.core.draws()
            && let Some(clip) = self.core.run_clip(clip, false)
        {
            self.core.run.push(
                element,
                clip,
                Affine::from(self.core.transformations.current()),
            );
        }
    }

    fn end_run(&mut self) {
        self.flush_run();
    }

    fn begin_isolation(&mut self) {
        self.core.run.begin_isolation();
    }

    fn end_isolation(&mut self) {
        self.core.run.end_isolation();
    }

    fn in_isolation(&self) -> bool {
        self.core.run.in_isolation()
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
        struct Guard<'a> {
            renderer: &'a mut WgpuRenderer,
            previous: bool,
        }
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.renderer.core.frosted_viewport_clip = self.previous;
            }
        }
        let previous = std::mem::replace(&mut self.core.frosted_viewport_clip, true);
        let guard = Guard {
            renderer: self,
            previous,
        };
        <Self as TextureRenderer>::draw_frosted(
            guard.renderer,
            source,
            bounds,
            clip,
            transform,
            opacity,
            frost,
        );
    }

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

    fn snapshot_reduce_clipped(
        &mut self,
        source: &TextureCache,
        target: &TextureCache,
        levels: u32,
        offset: (i32, i32),
        size: Size<u32>,
        scale_factor: f32,
        clip: Option<[u32; 4]>,
    ) -> bool {
        self.store
            .snapshot_reduce_clipped(source, target, levels, offset, size, scale_factor, clip)
    }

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
        } = input;
        let Some(opacity) = normalize_opacity(composite.opacity) else {
            return true;
        };
        if !crate::geometry::is_finite(clip) {
            return false;
        }
        // This internal placement does not call `draw_cached`, so touch P
        // explicitly so the deferred segment can read it before the frame ends
        // without permanently pinning off-screen layers.
        self.store.touch(picture.id());
        let payload_source = match &backdrop {
            crate::glass_graph::GlassBackdrop::Named(named) => named.cache.clone(),
            crate::glass_graph::GlassBackdrop::Prepared(_)
            | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
            | crate::glass_graph::GlassBackdrop::NamedTransparent
            | crate::glass_graph::GlassBackdrop::Root => picture.clone(),
        };
        let Some(clip) = self.core.run_clip(clip, true) else {
            return true;
        };
        let block = self.core.run.next_block();
        let mut elements = grouped_glass_elements(
            identity,
            &publication,
            picture_version,
            post_filter,
            self.core.root.id(),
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
            self.core.run.push(
                element,
                clip,
                Affine::from(self.core.transformations.current()),
            );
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
        if !self.core.run.in_isolation() {
            self.flush_run();
        }
        if self.core.keep(&mut self.capture, || {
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
        if !self.core.draws() || !self.core.bounded() {
            return;
        }
        let Some(opacity) = normalize_opacity(opacity) else {
            return;
        };
        if !crate::geometry::is_finite(clip) {
            return;
        }
        let Some(clip) = self.core.run_clip(clip, true) else {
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
        let block = self.core.run.next_block();
        let support = snapshot_blur_support(self, &sources, bounds, transform, &frost);
        for element in frosted_snapshot_elements(
            input,
            sources,
            support,
            self.core.root.id(),
            bounds,
            transform,
            opacity,
            &frost,
            block,
        ) {
            self.core.run.push(
                element,
                clip,
                Affine::from(self.core.transformations.current()),
            );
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
        demand: crate::node::DemandRegion,
        interest: &mut Option<crate::PublicationInterest>,
    ) {
        crate::publication::interest_for_device(
            self.store.publication_domain(),
            self.frames_of(),
            Some(self.store.gpu().device_id),
            source,
            publisher,
            uses_placement,
            demand,
            interest,
        );
    }

    fn demanded_source_publications(&self) -> Vec<crate::PublicationDemand> {
        crate::publication::demands(self.store.publication_domain(), self.frames_of())
    }

    fn gpu_device_id(&self) -> Option<crate::publication::GpuDeviceId> {
        Some(self.store.gpu().device_id)
    }

    fn publish_source_transfer(&self, transfer: crate::TransferSnapshot) -> bool {
        crate::publication::publish(self.store.publication_domain(), self.frames_of(), transfer)
    }

    fn source_transfer_needed(
        &self,
        source: crate::TextureCacheId,
        version: crate::node::SnapshotVersion,
    ) -> crate::TransferNeed {
        crate::publication::transfer_need(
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
        crate::publication::freeze_for_device(
            self.store.publication_domain(),
            self.frames_of(),
            Some(self.store.gpu().device_id),
        );
    }

    fn export_transfer_image(&self, texture: &TextureCache) -> Option<crate::TransferImage> {
        let (size, scale, bytes) = self.store.transfer_bytes(texture.id())?;
        Some(crate::TransferImage {
            size,
            scale,
            encoding: crate::WGPU_TRANSFER_ENCODING,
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

    fn complete_gpu_source_transfer(
        &self,
        transfer: crate::TransferSnapshot,
        textures: &[TextureCache],
    ) -> bool {
        let shared = self.store.complete_gpu_transfer(transfer, textures);
        if shared {
            crate::diagnostics::add(|local| &local.gpu_transport_shares, 1);
        }
        shared
    }

    fn adopt_gpu_transfer_part(
        &self,
        part: &crate::publication::GpuTransferPart,
    ) -> Option<TextureCache> {
        let adopted = self.store.adopt_gpu_transfer_part(part);
        if adopted.is_some() {
            crate::diagnostics::add(|local| &local.gpu_transport_adopts, 1);
        }
        adopted
    }

    fn adopt_gpu_transfer_subrect(
        &self,
        part: &crate::publication::GpuTransferPart,
        crop: (u32, u32, u32, u32),
    ) -> Option<TextureCache> {
        let adopted = self.store.adopt_gpu_transfer_subrect(part, crop);
        if adopted.is_some() {
            crate::diagnostics::add(|local| &local.gpu_transport_adopts, 1);
        }
        adopted
    }

    fn draw_box_shadow(
        &mut self,
        paint: &crate::shadow_paint::ShadowPaint,
        cache: &crate::shadow_paint::ShadowCache,
    ) {
        use iced_wgpu::primitive::Renderer as _;

        if self.core.keep(&mut self.capture, || {
            crate::display_list::Command::BoxShadow(paint.clone(), cache.clone())
        }) {
            return;
        }
        if !self.core.draws() || !self.core.bounded() {
            return;
        }
        let in_iso = self.core.run.in_isolation();
        if !in_iso {
            self.flush_run();
        }
        let (scale, offset) =
            device_map(self.core.transformations.current(), self.core.scale_factor);
        let Some(device) = paint.device(scale, offset) else {
            return;
        };
        let Some(pixels) = visible_device_pixels(
            device.pixels,
            paint.clip(),
            &[],
            None,
            self.core.viewport,
            self.core.grid,
            scale,
            offset,
            self.core.scale_factor,
        ) else {
            return;
        };
        let transformation = self.core.transformations.current();
        let t = transformation.translation();
        let k = transformation.scale_factor();
        let root = crate::gradient::logical(pixels, self.core.scale_factor, [0.0, 0.0]);
        let root = {
            let device_rect = Rectangle::new(
                Point::new(0.0, 0.0),
                Size::new(
                    pixels[2].saturating_sub(pixels[0]) as f32,
                    pixels[3].saturating_sub(pixels[1]) as f32,
                ),
            );
            let safe = viewport_safe(device_rect, self.store.gpu().max_texture_dimension);
            let (x, y) = (
                safe.x / self.core.scale_factor,
                safe.y / self.core.scale_factor,
            );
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
        let layer = if self.core.clips.is_empty() {
            bounds
        } else {
            let Some(cut) = self
                .core
                .clips
                .iter()
                .try_fold(bounds * transformation, |acc, (clip, _)| {
                    acc.intersection(clip)
                })
            else {
                return;
            };
            cut * transformation.inverse()
        };
        if in_iso {
            self.draw_box_shadow_isolated(paint, cache, pixels, transformation, bounds, layer);
            return;
        }
        let primitive = crate::shadow_paint::gpu::ShadowPrimitive::new(paint, bounds)
            .llvmpipe_gl(self.store.gpu().is_llvmpipe_gl);
        self.with_layer(layer, |renderer| {
            renderer.drawing().draw_primitive(bounds, primitive);
        });
    }

    fn complete_source_transfer(
        &self,
        transfer: crate::TransferSnapshot,
        textures: &[TextureCache],
    ) -> bool {
        self.store.complete_transfer(transfer, textures)
    }

    fn upload_alpha_mask(
        &self,
        handle: &crate::mask::MaskHandle,
        size: Size<u32>,
        bytes: Vec<u8>,
    ) -> bool {
        self.store.upload_alpha_mask(handle, size, &bytes)
    }

    fn prepare_alpha_mask(
        &self,
        handle: &crate::mask::MaskHandle,
        spec: &crate::mask::AlphaMaskSpec<'_>,
    ) -> bool {
        self.store.prepare_alpha_mask(handle, spec)
    }

    fn holds_alpha_mask(&self, handle: &crate::mask::MaskHandle) -> bool {
        self.store.holds_alpha_mask(handle)
    }

    fn touch_texture(&self, cache: &TextureCache) {
        self.store.touch(cache.id());
    }

    fn touch_alpha_mask(&self, handle: &crate::mask::MaskHandle) {
        self.store.touch_alpha_mask(handle.id());
    }

    fn resolve_mask_image(
        &self,
        handle: &iced_core::image::Handle,
    ) -> Option<std::sync::Arc<crate::mask::DecodedMaskImage>> {
        self.store.resolve_mask_image(handle)
    }

    fn filter_tiled_source(
        &mut self,
        scratch: &TextureCache,
        target: &TextureCache,
        source_bounds: crate::effect::TexelRect,
        job: &crate::effect::FilterJob,
        mut record_tile: impl FnMut(&mut Self, crate::effect::TexelRect) -> bool,
    ) -> Option<bool> {
        let store = Arc::clone(&self.store);
        Some(
            store.filter_tiled_source(scratch, target, source_bounds, job, |tile| {
                record_tile(self, tile)
            }),
        )
    }
}

impl crate::GradientRenderer for WgpuRenderer {
    fn gradient_encoding(&self) -> iced_animate::gradient::Encoding {
        // Match `iced_wgpu`: linear light when `GAMMA_CORRECTION` is on, sRGB
        // when `iced/web-colors` is enabled.
        if iced_graphics::color::GAMMA_CORRECTION {
            iced_animate::gradient::Encoding::Linear
        } else {
            iced_animate::gradient::Encoding::Srgb
        }
    }

    fn to_layer(&self) -> Option<iced_core::Transformation> {
        crate::layer_context::to_layer(self)
    }

    fn draw_gradient(&mut self, paint: &crate::GradientPaint, cache: &crate::GradientCache) {
        use iced_wgpu::primitive::Renderer as _;
        if self.core.keep(&mut self.capture, || {
            crate::display_list::Command::Gradient(paint.clone(), cache.clone())
        }) {
            return;
        }
        if !self.core.draws() || !self.core.bounded() {
            return;
        }
        self.store.grids.note(paint.terms());
        // The primitive is placed on whole device pixels (outwards), so
        // iced's scissor (its rounded bounds) never cuts the anti-aliased
        // edge pixels; the shader computes coverage itself.
        let transformation = self.core.transformations.current();
        let (scale, offset) = device_map(transformation, self.core.scale_factor);
        let Some(device) = paint.device(scale, offset) else {
            return;
        };
        let target = self.core.target.as_ref().map(|target| target.size);
        let Some(pixels) = visible_device_pixels(
            device.pixels,
            paint.visible(),
            &[],
            target,
            self.core.viewport,
            self.core.grid,
            scale,
            offset,
            self.core.scale_factor,
        ) else {
            return;
        };
        // In the inherited transformation's space (iced applies it to the
        // primitive's bounds): device / scale_factor, untransformed.
        let t = transformation.translation();
        let k = transformation.scale_factor();
        let root = crate::gradient::logical(pixels, self.core.scale_factor, [0.0, 0.0]);
        // A viewport wgpu accepts (`viewport_safe`), in the same logical
        // units: iced's rounded scissor is still `pixels`, while the primitive
        // carries the exact local transformation and recording grid directly.
        let root = {
            let device = Rectangle::new(
                Point::new(0.0, 0.0),
                Size::new(
                    pixels[2].saturating_sub(pixels[0]) as f32,
                    pixels[3].saturating_sub(pixels[1]) as f32,
                ),
            );
            let safe = viewport_safe(device, self.store.gpu().max_texture_dimension);
            let (x, y) = (
                safe.x / self.core.scale_factor,
                safe.y / self.core.scale_factor,
            );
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
        let primitive = crate::gradient::gpu::GradientPrimitive::new(
            paint,
            transformation,
            grid_of(self.core.grid),
        )
        .llvmpipe_gl(self.store.gpu().is_llvmpipe_gl);
        // In a layer of its own, as every composite is (`draw_cached`):
        // iced draws a layer's own primitives before the layers opened in it,
        // so a gradient drawn into the current layer after a composite would
        // land under it. Its own layer, cut to the clip it is drawn in (iced
        // does not cut a layer to its parent's), keeps the order of the calls.
        let layer = if self.core.clips.is_empty() {
            bounds
        } else {
            let Some(cut) = self
                .core
                .clips
                .iter()
                .try_fold(bounds * transformation, |acc, (clip, _)| {
                    acc.intersection(clip)
                })
            else {
                return;
            };
            cut * transformation.inverse()
        };
        self.with_layer(layer, |renderer| {
            renderer.drawing().draw_primitive(bounds, primitive);
        });
    }
}

impl crate::DecorationRenderer for WgpuRenderer {
    fn to_layer(&self) -> Option<iced_core::Transformation> {
        crate::layer_context::to_layer(self)
    }

    fn draw_decoration(&mut self, paint: &crate::DecorationPaint, cache: &crate::DecorationCache) {
        use iced_wgpu::primitive::Renderer as _;

        if self.core.keep(&mut self.capture, || {
            crate::display_list::Command::Decoration(paint.clone(), cache.clone())
        }) {
            return;
        }
        if !self.core.draws() || !self.core.bounded() {
            return;
        }
        let in_iso = self.core.run.in_isolation();
        if !in_iso && !paint.has_ext_dash() {
            self.flush_run();
        }
        let transformation = self.core.transformations.current();
        let Some((device, pixels)) = decoration_visible_pixels(&self.core, paint, transformation)
        else {
            return;
        };
        if paint.has_ext_dash() {
            self.draw_decoration_ext_dash(paint, cache, device, pixels, transformation);
            return;
        }
        let root_full = crate::gradient::logical(pixels, self.core.scale_factor, [0.0, 0.0]);
        let safe = viewport_safe(
            Rectangle::with_size(Size::new(
                pixels[2].saturating_sub(pixels[0]) as f32,
                pixels[3].saturating_sub(pixels[1]) as f32,
            )),
            self.store.gpu().max_texture_dimension,
        );
        let root = if safe.x == 0.0 && safe.y == 0.0 {
            root_full
        } else {
            let (sx, sy) = (
                safe.x / self.core.scale_factor,
                safe.y / self.core.scale_factor,
            );
            Rectangle {
                x: root_full.x + sx,
                y: root_full.y + sy,
                width: root_full.width - 2.0 * sx,
                height: root_full.height - 2.0 * sy,
            }
        };
        let root_layer = if self.core.clips.is_empty() {
            root
        } else {
            let Some(cut) = self
                .core
                .clips
                .iter()
                .try_fold(root, |acc, (clip, _)| acc.intersection(clip))
            else {
                return;
            };
            cut
        };
        if in_iso {
            self.draw_decoration_isolated(
                paint,
                cache,
                pixels,
                transformation,
                root_full,
                root_layer,
            );
            return;
        }
        let primitive =
            crate::decoration_paint::gpu::DecorationPrimitive::new(paint, root, transformation)
                .llvmpipe_gl(self.store.gpu().is_llvmpipe_gl);
        let submit = |renderer: &mut Self| {
            renderer.with_layer(root_layer, |r| {
                r.drawing().draw_primitive(root, primitive);
            });
        };
        if transformation == Transformation::IDENTITY {
            submit(self);
        } else {
            self.with_transformation(transformation.inverse(), submit);
        }
    }
}
