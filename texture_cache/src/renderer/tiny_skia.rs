//! The `tiny_skia` software backend half of [`Renderer`](super::Renderer).

use std::fmt;
use std::sync::Arc;

use iced_animate::transform::{Affine, Homography, Transform};
use iced_core::Renderer as _;
use iced_core::renderer::{self, Headless};
use iced_core::{
    Background, Color, Font, Pixels, Point, Rectangle, Size, Transformation, image, text,
};
use iced_graphics::{compositor, mesh};

use crate::filter::FilterQuality;
use crate::record::{
    Composite, Frost, InternalRenderer, Record, TextureRenderer, TinySkiaCacheStore,
    normalize_opacity,
};
use crate::tape::TapeRenderer;
use crate::texture_cache::TextureCache;

use super::core::{
    RecordingTarget, RendererCore, ReplayTarget, decoration_visible_pixels, device_clip,
    device_map, frame_mismatch, oversized_raster, past_simulated_limit, replay_display_list,
    tiles_forced, visible_device_pixels, whole_pixels,
};
use super::placement::{
    Placed, append_grouped_reader_backdrops, frosted_live_element, frosted_snapshot_elements,
    grid_of, grouped_glass_elements, own_logical, snapshot_blur_support,
};
use super::{Backend, FrameEnd};

type TinySkiaCaptured = crate::display_list::Captured<
    <iced_tiny_skia::Renderer as text::Renderer>::Paragraph,
    <iced_tiny_skia::Renderer as text::Renderer>::Font,
>;

/// The software half of [`Renderer`](super::Renderer): `iced_tiny_skia::Renderer` plus cache
/// storage.
///
/// Not constructible by user code; the compositor and `Headless::new` build
/// it. Use [`Renderer`](super::Renderer).
pub struct TinySkiaRenderer {
    /// `iced_tiny_skia::Renderer`, behind a frame held until it ends: see
    /// `tape`.
    pub(super) inner: TapeRenderer,
    pub(super) soft_segments: crate::glass_graph::SoftSegments,
    /// The display lists being captured, innermost last; see
    /// [`TextureRenderer::capture`].
    pub(super) capture: Vec<TinySkiaCaptured>,
    pub(super) store: Arc<TinySkiaCacheStore>,
    pub(super) core: RendererCore,
}

impl TinySkiaRenderer {
    pub(crate) fn new(
        inner: impl Into<TapeRenderer>,
        store: Arc<TinySkiaCacheStore>,
        scale_factor: f32,
    ) -> Self {
        store.ensure_publication_registration();
        Self {
            inner: inner.into(),
            soft_segments: crate::glass_graph::SoftSegments::default(),
            capture: Vec::new(),
            store,
            core: RendererCore::new(scale_factor),
        }
    }

    /// Marks the next layer opened as a stacking one.
    pub(crate) fn mark_stacking(&mut self) {
        self.core.mark_stacking();
    }

    pub(super) fn before_openings(&mut self, f: impl FnOnce(&mut Self)) {
        let saved = self.core.suspend_openings();
        f(self);
        self.core.restore_openings(saved);
    }

    pub(super) fn drawing(&mut self) -> &mut TapeRenderer {
        // The run hand-off remains the ordering boundary.
        self.flush_run();
        self.core.drain_openings(&mut self.inner);
        &mut self.inner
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
        self.core.enter_quads_snap(false);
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
    #[cfg(any(test, feature = "internal-testing"))]
    pub(crate) fn headless(default_font: Font, default_text_size: Pixels) -> Self {
        let store = Arc::new(TinySkiaCacheStore::new(default_font, default_text_size));
        Self::new(store.new_renderer(), store, 1.0)
    }

    /// Advances this top-level window's private cache/snapshot clock. The
    /// compositor's store is only a factory: each window has its own cache namespace.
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

impl fmt::Debug for TinySkiaRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TinySkiaRenderer")
            .field("scale_factor", &self.core.scale_factor)
            .finish_non_exhaustive()
    }
}

impl renderer::Renderer for TinySkiaRenderer {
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
            self.core.enter_quads_snap(false);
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

impl text::Renderer for TinySkiaRenderer {
    type Font = <TapeRenderer as text::Renderer>::Font;
    type Paragraph = <TapeRenderer as text::Renderer>::Paragraph;
    type Editor = <TapeRenderer as text::Renderer>::Editor;

    const ICON_FONT: Font = <TapeRenderer as text::Renderer>::ICON_FONT;
    const CHECKMARK_ICON: char = <TapeRenderer as text::Renderer>::CHECKMARK_ICON;
    const ARROW_DOWN_ICON: char = <TapeRenderer as text::Renderer>::ARROW_DOWN_ICON;
    const SCROLL_UP_ICON: char = <TapeRenderer as text::Renderer>::SCROLL_UP_ICON;
    const SCROLL_DOWN_ICON: char = <TapeRenderer as text::Renderer>::SCROLL_DOWN_ICON;
    const SCROLL_LEFT_ICON: char = <TapeRenderer as text::Renderer>::SCROLL_LEFT_ICON;
    const SCROLL_RIGHT_ICON: char = <TapeRenderer as text::Renderer>::SCROLL_RIGHT_ICON;
    const ICED_LOGO: char = <TapeRenderer as text::Renderer>::ICED_LOGO;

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

impl iced_graphics::text::Renderer for TinySkiaRenderer {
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

impl mesh::Renderer for TinySkiaRenderer {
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
impl iced_core::svg::Renderer for TinySkiaRenderer {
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
impl iced_graphics::geometry::Renderer for TinySkiaRenderer {
    type Geometry = <TapeRenderer as iced_graphics::geometry::Renderer>::Geometry;
    type Frame = <TapeRenderer as iced_graphics::geometry::Renderer>::Frame;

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

impl image::Renderer for TinySkiaRenderer {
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
            let _ = self.inner.load_image(&image.handle);
            self.drawing().draw_image(image, bounds, clip_bounds);
        }
    }
}

impl Headless for TinySkiaRenderer {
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

impl ReplayTarget for TinySkiaRenderer {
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
        image::Renderer::draw_image(self, image, bounds, clip);
    }
}

#[cfg(feature = "canvas")]
impl iced_animate::widget::MeshSupport for TinySkiaRenderer {
    fn draws_meshes(&self) -> bool {
        false
    }
}

impl compositor::Default for TinySkiaRenderer {
    type Compositor = crate::compositor::TinySkiaCompositor;
}

impl iced_animate::DeviceGrid for TinySkiaRenderer {
    fn device_scale(&self) -> Option<f32> {
        Some(self.core.scale_factor)
    }
}

impl TextureRenderer for TinySkiaRenderer {
    fn backend(&self) -> Backend {
        Backend::TinySkia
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
            // The wrapper retains the physical viewport; stock root is a logical clip.
            nested.inner.reset(Rectangle::INFINITE);
            nested.enter_grid(grid);
            // A layer inside is baked into this texture, unless it is the
            // recording layer's own content, which says otherwise inside `f`.
            crate::layer_context::with_frame(crate::layer_context::Frame::Barrier, || {
                crate::node::glass_collecting(store.snapshots(), cache, scale_factor, grid, || {
                    f(&mut nested);
                });
            });
            nested.leave_grid();
            nested.finish_soft_segments(size, scale_factor, Color::TRANSPARENT);
            FrameEnd::into_ended(nested.inner, scale_factor)
        })
    }

    fn with_primitives(&mut self, enabled: bool, f: impl FnOnce(&mut Self)) {
        struct Guard<'a>(&'a mut TinySkiaRenderer);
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
        struct Guard<'a>(&'a mut TinySkiaRenderer);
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
        // sparsely; `flush_run` dispatches at the next ordering boundary.
        if planes.iter().all(|p| p.piece.is_none()) {
            let block = self.core.run.next_block();
            for plane in planes {
                let plane = plane.for_draw(self.core.root.id());
                self.push_run_element(crate::glass_graph::RunElement { plane, block }, clip);
            }
            return;
        }
        self.flush_run();
        self.draw_context_soft(planes, clip);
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
        // A never-recorded or uncacheable raw handle is a documented no-op.
        // Immutable snapshots retain their own pixels independently of this
        // compatibility handle. Accepted dependencies still freeze strictly.
        if composite.snapshot.is_none() && self.store.texture_size(cache.id()).is_none() {
            return;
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
        let Some(placed) = Placed::new(
            &self.core.transformations,
            self.core.scale_factor,
            transform,
            bounds,
        )
        .map(|placed| {
            placed.cut_as(
                composite.owned,
                &self.core.transformations,
                self.core.scale_factor,
                transform,
            )
        }) else {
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
            let block = self.core.run.next_block();
            let to_root = Affine::from(self.core.transformations.current());
            let soft_composite = composite.clone().warp(crate::warp::Warp::None);
            for mut plane in crate::glass_graph::planes_of(
                cache,
                bounds,
                content,
                &soft_composite,
                transform.to_matrix(),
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
        // Flat composites draw directly through `Resample`.
        let large_cut = composite
            .cut
            .as_ref()
            .is_some_and(|cut| cut.rects().len() > crate::geometry::Cut::INLINE_RECTS);
        self.flush_run();
        if large_cut {
            let Some(draw_clip) = self.core.run_clip(clip, composite.viewport_clip) else {
                return;
            };
            let composite = composite.clone().warp(crate::warp::Warp::None);
            let planes = crate::glass_graph::planes_of(
                cache,
                bounds,
                content,
                &composite,
                transform.to_matrix(),
                opacity,
            );
            self.draw_context_soft(&planes, draw_clip);
            return;
        }

        // The raster covers the device pixels of the quad that the clip
        // lets through, on whole pixels: drawn one texel per device pixel,
        // `iced_tiny_skia` places it exactly.
        let clip_device = Affine::with_scale(self.core.scale_factor, self.core.scale_factor)
            * Affine::from(self.core.transformations.current());
        let Some((clip_planes, clip_bounds)) = device_clip(
            &self.core.transformations,
            self.core.scale_factor,
            composite.clip,
        ) else {
            return;
        };
        // Only what the target shows is rasterised: see `bounded`.
        let Some(raster) = clip_device
            .map_bounds(clip)
            .and_then(|clip| placed.device.intersection(&clip))
            .and_then(|raster| raster.intersection(&clip_bounds))
            .and_then(|raster| raster.intersection(&self.core.shown_device()?))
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
        let radii = composite.corners.radii();
        // Cut to the content as glass is cut to its pane, its corners with
        // it (`Composite::to_content`): the same coverage, by the same rule.
        let pane = composite.to_content.then(|| Pane {
            w_limit: placed.w_limit,
            to_shape: placed.to_local,
            shape: content,
            radii: crate::geometry::clamp_corners(content.size(), radii),
        });
        let corners = (pane.is_none() && crate::geometry::rounds(radii)).then(|| Corners {
            shape: content,
            radii: crate::geometry::clamp_corners(content.size(), radii),
        });
        let mut resample = Resample {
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
        let mut sample_id = cache.id();
        let mut _mip_guard = None;
        if let Some(sampling) = composite.snapshot.as_ref() {
            let logical = sampling.pixels.level_size(0);
            let grid_size = resample.window.map_or(
                (logical.width as f32, logical.height as f32),
                |[_, _, w, h]| (w, h),
            );
            if let Some(source_read) =
                crate::read::ReadMap::new(resample.to_device, resample.edges, grid_size)
            {
                let centre = (
                    raster.x + raster.width * 0.5,
                    raster.y + raster.height * 0.5,
                );
                // A part reads only its own part of the grid (as on wgpu).
                let part = composite.owned.map(crate::snapshot::part_texels);
                if let Some((mip, mip_bounds)) = sampling.resolve_owned_mip_window(
                    self,
                    &source_read,
                    (0, 0),
                    grid_size,
                    raster,
                    centre,
                    resample.edges,
                    part,
                ) {
                    sample_id = mip.cache.id();
                    resample.edges = mip_bounds;
                    resample.window = Some([
                        mip.origin.0 as f32,
                        mip.origin.1 as f32,
                        mip.level_size.width as f32,
                        mip.level_size.height as f32,
                    ]);
                    _mip_guard = Some(mip);
                }
            }
        }
        let Some(handle) = self
            .store
            .handle_resampled(sample_id, &resample, origin, size)
        else {
            return;
        };

        // Back into the renderer's current space, which `iced_tiny_skia`
        // maps to device pixels again. It places a raster at
        // `(x / texel size) as i32`, truncating towards zero, so the origin
        // is nudged a quarter pixel away from zero: the round trip through
        // logical pixels can land a hair short of the integer it started
        // from, and truncation would then drop a whole pixel. Away from the
        // target's zero, which is the grid's pixel `grid`: `iced`
        // truncates in the target's own pixels.
        let Some(back) = clip_device.inverse() else {
            return;
        };
        let nudge = |value: f32, grid: f32| value + 0.25_f32.copysign(value - grid);
        let device = Rectangle::new(
            Point::new(
                nudge(raster.x, self.core.grid.x),
                nudge(raster.y, self.core.grid.y),
            ),
            raster.size(),
        );
        let Some(drawn) = back.map_bounds(device) else {
            return;
        };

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

impl crate::record::InternalRenderer for TinySkiaRenderer {
    fn prepare_glass_scene(
        &mut self,
        run: &crate::glass_graph::Run,
        to_device: Affine,
    ) -> Result<crate::glass_graph::RunScene, crate::glass_graph::ReaderFailure> {
        self.prepare_glass_scene_soft(run, to_device)
    }

    fn evaluate_glass_plan(
        &mut self,
        run: &crate::glass_graph::Run,
        scene: &crate::glass_graph::RunScene,
        plan: &crate::glass_graph::Plan,
        to_device: Affine,
    ) -> Result<Vec<crate::glass_graph::GlassPicture>, crate::glass_graph::ReaderFailure> {
        self.evaluate_glass_plan_soft(run, scene, plan, to_device)
    }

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
            renderer: &'a mut TinySkiaRenderer,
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
        let Some(picture) = self.store.freeze_texture(picture) else {
            log::error!(
                "grouped software composition-run P picture {:?} could not be frozen at enqueue; skipping glass group",
                picture.id()
            );
            return false;
        };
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
        crate::publication::interest(
            self.store.publication_domain(),
            self.frames_of(),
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
    fn draw_box_shadow(
        &mut self,
        paint: &crate::shadow_paint::ShadowPaint,
        cache: &crate::shadow_paint::ShadowCache,
    ) {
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
        let transformation = self.core.transformations.current();
        let (scale, offset) = device_map(transformation, self.core.scale_factor);
        let Some(device) = paint.device(scale, offset) else {
            return;
        };
        let target = self.core.target.as_ref().map(|target| target.size);
        let Some(pixels) = visible_device_pixels(
            device.pixels,
            paint.clip(),
            &self.core.clips,
            target,
            self.core.viewport,
            self.core.grid,
            scale,
            offset,
            self.core.scale_factor,
        ) else {
            return;
        };
        if in_iso {
            let width = pixels[2].saturating_sub(pixels[0]).max(0).cast_unsigned();
            let height = pixels[3].saturating_sub(pixels[1]).max(0).cast_unsigned();
            if width == 0 || height == 0 {
                return;
            }
            let t = transformation.translation();
            let k = transformation.scale_factor();
            let root = crate::gradient::logical(pixels, self.core.scale_factor, [0.0, 0.0]);
            let bounds = Rectangle {
                x: (root.x - t.x) / k,
                y: (root.y - t.y) / k,
                width: root.width / k,
                height: root.height / k,
            };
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
                    bounds,
                    Composite::new(FilterQuality::Bilinear),
                );
            }
            return;
        }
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

    fn upload_alpha_mask(
        &self,
        handle: &crate::mask::MaskHandle,
        size: Size<u32>,
        bytes: Vec<u8>,
    ) -> bool {
        self.store.upload_alpha_mask(handle, size, bytes)
    }

    fn holds_alpha_mask(&self, handle: &crate::mask::MaskHandle) -> bool {
        self.store.holds_alpha_mask(handle)
    }

    fn resolve_mask_image(
        &self,
        handle: &iced_core::image::Handle,
    ) -> Option<std::sync::Arc<crate::mask::DecodedMaskImage>> {
        self.store.resolve_mask_image(handle)
    }
}

impl crate::GradientRenderer for TinySkiaRenderer {
    fn gradient_encoding(&self) -> iced_animate::gradient::Encoding {
        // Stock `iced_tiny_skia` stores sRGB-encoded bytes.
        iced_animate::gradient::Encoding::Srgb
    }

    fn to_layer(&self) -> Option<iced_core::Transformation> {
        crate::layer_context::to_layer(self)
    }

    fn draw_gradient(&mut self, paint: &crate::GradientPaint, cache: &crate::GradientCache) {
        if self.core.keep(&mut self.capture, || {
            crate::display_list::Command::Gradient(paint.clone(), cache.clone())
        }) {
            return;
        }
        if !self.core.draws() || !self.core.bounded() {
            return;
        }
        self.store.grids.note(paint.terms());
        let transformation = self.core.transformations.current();
        let (scale, offset) = device_map(transformation, self.core.scale_factor);
        let Some(device) = paint.device(scale, offset) else {
            return;
        };
        let target = self.core.target.as_ref().map(|target| target.size);
        let Some(pixels) = visible_device_pixels(
            device.pixels,
            paint.visible(),
            &self.core.clips,
            target,
            self.core.viewport,
            self.core.grid,
            scale,
            offset,
            self.core.scale_factor,
        ) else {
            return;
        };
        let sf = self.core.scale_factor;
        let grid = self.core.grid;
        let strips = cache.strips(paint, device, pixels);
        let draw_strips = |inner: &mut TapeRenderer| {
            for (handle, rect) in strips {
                // 1:1 on whole device pixels: nearest sampling copies the bytes.
                let bounds = exact_strip_bounds(rect, grid, sf);
                image::Renderer::draw_image(
                    inner,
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
        };
        if transformation == Transformation::IDENTITY {
            draw_strips(self.drawing());
        } else {
            self.drawing()
                .with_transformation(transformation.inverse(), draw_strips);
        }
    }
}

/// Computes root-logical bounds for a whole-device-pixel strip `rect` at `sf`,
/// nudging `x`/`y` by a quarter device pixel away from `grid` (the target's
/// pixel origin) so `iced_tiny_skia`'s `(bounds.x / width_scale) as i32`
/// truncation towards zero never drops a pixel at non-power-of-two scales,
/// non-zero recording grids, or `T * T.inverse()` round-trip residuals.
fn exact_strip_bounds(rect: [i32; 4], grid: iced_core::Vector, sf: f32) -> Rectangle {
    let nudge = |origin: i32, grid_axis: f32| -> f32 {
        let v = origin as f32;
        v + 0.25_f32.copysign(v - grid_axis)
    };
    let w = (i64::from(rect[2]) - i64::from(rect[0])) as f32;
    let h = (i64::from(rect[3]) - i64::from(rect[1])) as f32;
    Rectangle {
        x: nudge(rect[0], grid.x) / sf,
        y: nudge(rect[1], grid.y) / sf,
        width: w / sf,
        height: h / sf,
    }
}

impl TinySkiaRenderer {
    fn draw_decoration_isolated(
        &mut self,
        paint: &crate::DecorationPaint,
        cache: &crate::DecorationCache,
        pixels: [i32; 4],
        transformation: Transformation,
    ) {
        let width = pixels[2].saturating_sub(pixels[0]).max(0).cast_unsigned();
        let height = pixels[3].saturating_sub(pixels[1]).max(0).cast_unsigned();
        if width == 0 || height == 0 {
            return;
        }
        let root = crate::gradient::logical(pixels, self.core.scale_factor, [0.0, 0.0]);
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
            let draw = |r: &mut Self| {
                r.draw_cached(
                    &temp,
                    root,
                    root,
                    root,
                    Composite::new(FilterQuality::Bilinear),
                );
            };
            if transformation == Transformation::IDENTITY {
                draw(self);
            } else {
                self.with_transformation(transformation.inverse(), draw);
            }
        }
    }
}

impl crate::DecorationRenderer for TinySkiaRenderer {
    fn to_layer(&self) -> Option<iced_core::Transformation> {
        crate::layer_context::to_layer(self)
    }

    fn draw_decoration(&mut self, paint: &crate::DecorationPaint, cache: &crate::DecorationCache) {
        if self.core.keep(&mut self.capture, || {
            crate::display_list::Command::Decoration(paint.clone(), cache.clone())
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
        let transformation = self.core.transformations.current();
        let Some((device, pixels)) = decoration_visible_pixels(&self.core, paint, transformation)
        else {
            return;
        };
        if in_iso {
            self.draw_decoration_isolated(paint, cache, pixels, transformation);
            return;
        }
        let sf = self.core.scale_factor;
        let grid = self.core.grid;
        let strips = cache.strips(paint, device, pixels);
        let draw_strips = |inner: &mut TapeRenderer| {
            for (handle, rect) in strips {
                let bounds = exact_strip_bounds(rect, grid, sf);
                image::Renderer::draw_image(
                    inner,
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
        };
        if transformation == Transformation::IDENTITY {
            draw_strips(self.drawing());
        } else {
            self.drawing()
                .with_transformation(transformation.inverse(), draw_strips);
        }
    }
}

#[cfg(test)]
mod strip_bounds_tests {
    use super::exact_strip_bounds;
    use iced_core::{Transformation, Vector};

    #[test]
    fn exact_strip_bounds_never_truncates_short_across_scales_grids_and_round_trips() {
        let transforms = [
            Transformation::IDENTITY,
            Transformation::translate(-1024.0, 0.0) * Transformation::scale(41.0),
            Transformation::translate(513.5, -2048.0) * Transformation::scale(3.0),
        ];
        let grids = [(0_i32, 0_i32), (3, 0), (-10, 0), (3, -7)];
        let scales = [1.0_f32, 1.25, 1.5, 2.0];
        let origins = [-15_i32, -10, -3, 0, 1, 3, 4, 10, 27];

        for &sf in &scales {
            for &(gx, gy) in &grids {
                let grid = Vector::new(gx as f32, gy as f32);
                let t_grid = if gx == 0 && gy == 0 {
                    Transformation::IDENTITY
                } else {
                    Transformation::translate(-grid.x / sf, -grid.y / sf)
                };
                for &t in &transforms {
                    let round_trip = t_grid * t * t.inverse();
                    for &ox in &origins {
                        for &oy in &origins {
                            let rect = [ox, oy, ox + 80, oy + 10];
                            let bounds = exact_strip_bounds(rect, grid, sf);
                            let layer_bounds = bounds * round_trip;
                            let width_scale = layer_bounds.width / 80.0;
                            let height_scale = layer_bounds.height / 10.0;
                            let placed_x = (layer_bounds.x / width_scale) as i32;
                            let placed_y = (layer_bounds.y / height_scale) as i32;
                            assert_eq!(
                                placed_x,
                                ox - gx,
                                "x shift for rect={rect:?} grid=({gx},{gy}) sf={sf} t={t:?}"
                            );
                            assert_eq!(
                                placed_y,
                                oy - gy,
                                "y shift for rect={rect:?} grid=({gx},{gy}) sf={sf} t={t:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
