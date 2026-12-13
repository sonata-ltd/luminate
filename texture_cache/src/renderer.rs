//! The renderer type apps use in place of `iced::Renderer`.
//!
//! [`Renderer`] is a thin newtype over `iced_wgpu::Renderer` and/or
//! `iced_tiny_skia::Renderer` that adds cache storage and a per-renderer
//! scale factor; with both backends enabled it is iced's own fallback
//! renderer over the two. Every renderer trait is delegated; the
//! render-to-texture operations are [`TextureRenderer`](crate::TextureRenderer).

mod core;
mod empty_reader;
#[cfg(feature = "wgpu")]
mod gpu_glass;
#[cfg(feature = "wgpu")]
mod gpu_segments;
mod placement;
#[cfg(feature = "tiny-skia")]
mod soft_glass;
#[cfg(feature = "tiny-skia")]
mod tiny_skia;
#[cfg(feature = "wgpu")]
mod wgpu;

use std::fmt;
use std::sync::Arc;

#[cfg(feature = "wgpu")]
use iced_animate::transform::Affine;
#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
use iced_animate::transform::{Homography, Transform};
#[cfg(all(test, feature = "wgpu"))]
use iced_core::Point;
#[cfg(feature = "wgpu")]
use iced_core::Renderer as _;
#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
use iced_core::renderer;
#[cfg(test)]
use iced_core::renderer::Headless;
#[cfg(any(
    feature = "wgpu",
    all(feature = "tiny-skia", any(test, feature = "internal-testing"))
))]
use iced_core::{Color, Size};
#[cfg(any(
    all(feature = "tiny-skia", any(test, feature = "internal-testing")),
    all(test, feature = "wgpu")
))]
use iced_core::{Font, Pixels};
#[cfg(feature = "wgpu")]
use iced_core::{Rectangle, Transformation, Vector};

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
use crate::filter::FilterQuality;
#[cfg(any(
    all(feature = "wgpu", feature = "tiny-skia"),
    all(test, feature = "wgpu")
))]
use crate::record::Record;
#[cfg(all(
    feature = "wgpu",
    any(feature = "tiny-skia", test, feature = "internal-testing")
))]
use crate::record::TextureRenderer;
#[cfg(feature = "wgpu")]
use crate::record::WgpuCacheStore;
#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
use crate::record::{Composite, Frost, InternalRenderer};
#[cfg(any(
    all(feature = "wgpu", feature = "tiny-skia"),
    all(test, feature = "wgpu")
))]
use crate::texture_cache::TextureCache;

#[cfg(feature = "wgpu")]
use self::core::Opening;
pub(crate) use self::core::frame_mismatch;
#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
use self::core::{RecordingTarget, past_simulated_limit};
#[cfg(feature = "tiny-skia")]
pub use self::tiny_skia::TinySkiaRenderer;
#[cfg(feature = "wgpu")]
pub use self::wgpu::WgpuRenderer;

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

/// A raw iced recording or one containing semantic luminate run segments.
#[cfg(feature = "wgpu")]
pub(crate) trait GpuRecording {
    fn finish_record(
        self,
        view: &iced_wgpu::wgpu::TextureView,
        viewport: &iced_graphics::Viewport,
    ) -> iced_wgpu::Renderer;
}

#[cfg(feature = "wgpu")]
impl GpuRecording for iced_wgpu::Renderer {
    fn finish_record(
        mut self,
        view: &iced_wgpu::wgpu::TextureView,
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

thread_local! {
    /// Quads drawn or kept with `snap` off while iced's `crisp` feature
    /// snaps quads: a widget drawing as moving, or by what it drew
    /// before (`iced_animate`'s `Shape` on its first draw). A layer counts
    /// them across a pass over its content (`Layer::settle`).
    pub(crate) static UNSNAPPED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Quads drawn or kept, snapped or not: whether a pass drew any at all
    /// (`Layer::settle`), as one with its primitives dropped does not.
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

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
fn prepare_record_run(renderer: &mut Renderer, cache: crate::TextureCacheId) {
    let needs_flush = match renderer {
        Renderer::Primary(renderer) => {
            (renderer.core.run.reads(cache) || renderer.core.run.stale())
                && !(renderer.core.run.in_isolation() && {
                    let store = Arc::clone(&renderer.store);
                    renderer
                        .core
                        .run
                        .freeze_caches(cache, |src| store.freeze_texture(src))
                })
        }
        Renderer::Secondary(renderer) => {
            (renderer.core.run.reads(cache) || renderer.core.run.stale())
                && !(renderer.core.run.in_isolation() && {
                    let store = Arc::clone(&renderer.store);
                    renderer
                        .core
                        .run
                        .freeze_caches(cache, |src| store.freeze_texture(src))
                })
        }
    };
    if needs_flush {
        renderer.end_run();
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
            Self::Primary(renderer) => renderer.core.scale_factor,
            Self::Secondary(renderer) => renderer.core.scale_factor,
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
        // A texture the open run reads, recorded again: freeze queued reads in
        // place while inside an open isolation scope so we never split it, or
        // flush the run otherwise.
        prepare_record_run(self, cache.id());
        // Glass inside is recorded again once what it read changes (G5).
        let _running = match self {
            Self::Primary(renderer) => crate::node::glass_recording(
                &*renderer.store,
                renderer.store.snapshots(),
                cache,
                scale_factor,
                grid,
            ),
            Self::Secondary(renderer) => crate::node::glass_recording(
                &*renderer.store,
                renderer.store.snapshots(),
                cache,
                scale_factor,
                grid,
            ),
        };
        match self {
            Self::Primary(renderer) => {
                let store = Arc::clone(&renderer.store);

                store.record(cache, size, scale_factor, |inner, viewport| {
                    let mut nested = Self::Primary({
                        let mut half = WgpuRenderer::new(inner, Arc::clone(&store), scale_factor);
                        half.core.target = Some(RecordingTarget::new(cache, size));
                        half
                    });
                    nested.reset(Rectangle::with_size(viewport.logical_size()));
                    if let Self::Primary(half) = &mut nested {
                        half.enter_grid(grid);
                    }
                    crate::layer_context::with_frame(crate::layer_context::Frame::Barrier, || {
                        crate::node::glass_collecting(
                            store.snapshots(),
                            cache,
                            scale_factor,
                            grid,
                            || {
                                f(&mut nested);
                            },
                        );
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
                        half.core.target = Some(RecordingTarget::new(cache, size));
                        half
                    });
                    nested.reset(Rectangle::with_size(viewport.logical_size()));
                    if let Self::Secondary(half) = &mut nested {
                        half.inner.reset(Rectangle::INFINITE);
                        half.enter_grid(grid);
                    }
                    crate::layer_context::with_frame(crate::layer_context::Frame::Barrier, || {
                        crate::node::glass_collecting(
                            store.snapshots(),
                            cache,
                            scale_factor,
                            grid,
                            || {
                                f(&mut nested);
                            },
                        );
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

    fn recorded_of(&self, cache: &TextureCache) -> Option<(Size<u32>, f32)> {
        match self {
            Self::Primary(renderer) => renderer.recorded_of(cache),
            Self::Secondary(renderer) => renderer.recorded_of(cache),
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

    fn capture(&mut self, f: impl FnOnce(&mut Self)) -> crate::DisplayList {
        struct Guard<'a>(&'a mut Renderer);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                match self.0 {
                    Renderer::Primary(renderer) => {
                        let _ = renderer.core.primitives.pop();
                        let _ = renderer.capture.pop();
                    }
                    Renderer::Secondary(renderer) => {
                        let _ = renderer.core.primitives.pop();
                        let _ = renderer.capture.pop();
                    }
                }
            }
        }
        match self {
            Self::Primary(renderer) => {
                renderer
                    .capture
                    .push(crate::display_list::Captured::default());
                renderer.core.primitives.push(true);
            }
            Self::Secondary(renderer) => {
                renderer
                    .capture
                    .push(crate::display_list::Captured::default());
                renderer.core.primitives.push(true);
            }
        }
        let guard = Guard(self);
        f(guard.0);
        let list = match &mut *guard.0 {
            Self::Primary(renderer) => {
                let _ = renderer.core.primitives.pop();
                renderer
                    .capture
                    .pop()
                    .unwrap_or_default()
                    .finish(renderer.backend())
            }
            Self::Secondary(renderer) => {
                let _ = renderer.core.primitives.pop();
                renderer
                    .capture
                    .pop()
                    .unwrap_or_default()
                    .finish(renderer.backend())
            }
        };
        std::mem::forget(guard);
        list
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

    fn note_flattened(&mut self, cache: &TextureCache, surface: Option<&TextureCache>) -> bool {
        match self {
            Self::Primary(renderer) => renderer.note_flattened(cache, surface),
            Self::Secondary(renderer) => renderer.note_flattened(cache, surface),
        }
    }

    fn with_primitives(&mut self, enabled: bool, f: impl FnOnce(&mut Self)) {
        // The halves keep the setting; `f` needs the whole renderer, so it
        // is pushed and popped on whichever half is live.
        struct Guard<'a>(&'a mut Renderer);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                match self.0 {
                    Renderer::Primary(renderer) => {
                        let _ = renderer.core.primitives.pop();
                    }
                    Renderer::Secondary(renderer) => {
                        let _ = renderer.core.primitives.pop();
                    }
                }
            }
        }
        match self {
            Self::Primary(renderer) => renderer.core.primitives.push(enabled),
            Self::Secondary(renderer) => renderer.core.primitives.push(enabled),
        }
        let guard = Guard(self);
        f(guard.0);
    }
}

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
impl crate::record::InternalRenderer for Renderer {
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

    fn records_precede(&self, epoch: u64) -> bool {
        match self {
            Self::Primary(renderer) => renderer.records_precede(epoch),
            Self::Secondary(renderer) => renderer.records_precede(epoch),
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

    fn next_block(&mut self) -> u32 {
        match self {
            Self::Primary(renderer) => renderer.next_block(),
            Self::Secondary(renderer) => renderer.next_block(),
        }
    }

    fn push_run_element(&mut self, element: crate::glass_graph::RunElement, clip: Rectangle) {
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

    fn begin_isolation(&mut self) {
        match self {
            Self::Primary(renderer) => renderer.begin_isolation(),
            Self::Secondary(renderer) => renderer.begin_isolation(),
        }
    }

    fn end_isolation(&mut self) {
        match self {
            Self::Primary(renderer) => renderer.end_isolation(),
            Self::Secondary(renderer) => renderer.end_isolation(),
        }
    }

    fn in_isolation(&self) -> bool {
        match self {
            Self::Primary(renderer) => renderer.in_isolation(),
            Self::Secondary(renderer) => renderer.in_isolation(),
        }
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
        match self {
            Self::Primary(renderer) => {
                renderer.snapshot_reduce(source, target, levels, offset, size, scale_factor)
            }
            Self::Secondary(renderer) => {
                renderer.snapshot_reduce(source, target, levels, offset, size, scale_factor)
            }
        }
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
        match self {
            Self::Primary(renderer) => renderer.snapshot_reduce_clipped(
                source,
                target,
                levels,
                offset,
                size,
                scale_factor,
                clip,
            ),
            Self::Secondary(renderer) => renderer.snapshot_reduce_clipped(
                source,
                target,
                levels,
                offset,
                size,
                scale_factor,
                clip,
            ),
        }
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
        demand: crate::node::DemandRegion,
        interest: &mut Option<crate::PublicationInterest>,
    ) {
        match self {
            Self::Primary(renderer) => renderer.refresh_source_publication_interest(
                source,
                publisher,
                uses_placement,
                demand,
                interest,
            ),
            Self::Secondary(renderer) => renderer.refresh_source_publication_interest(
                source,
                publisher,
                uses_placement,
                demand,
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

    fn gpu_device_id(&self) -> Option<crate::publication::GpuDeviceId> {
        match self {
            Self::Primary(renderer) => renderer.gpu_device_id(),
            Self::Secondary(renderer) => renderer.gpu_device_id(),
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
    ) -> crate::TransferNeed {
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

    fn complete_gpu_source_transfer(
        &self,
        transfer: crate::TransferSnapshot,
        textures: &[TextureCache],
    ) -> bool {
        match self {
            Self::Primary(renderer) => renderer.complete_gpu_source_transfer(transfer, textures),
            Self::Secondary(renderer) => renderer.complete_gpu_source_transfer(transfer, textures),
        }
    }

    fn adopt_gpu_transfer_part(
        &self,
        part: &crate::publication::GpuTransferPart,
    ) -> Option<TextureCache> {
        match self {
            Self::Primary(renderer) => renderer.adopt_gpu_transfer_part(part),
            Self::Secondary(renderer) => renderer.adopt_gpu_transfer_part(part),
        }
    }

    fn adopt_gpu_transfer_subrect(
        &self,
        part: &crate::publication::GpuTransferPart,
        crop: (u32, u32, u32, u32),
    ) -> Option<TextureCache> {
        match self {
            Self::Primary(renderer) => renderer.adopt_gpu_transfer_subrect(part, crop),
            Self::Secondary(renderer) => renderer.adopt_gpu_transfer_subrect(part, crop),
        }
    }

    fn draw_box_shadow(
        &mut self,
        paint: &crate::shadow_paint::ShadowPaint,
        cache: &crate::shadow_paint::ShadowCache,
    ) {
        match self {
            Self::Primary(renderer) => renderer.draw_box_shadow(paint, cache),
            Self::Secondary(renderer) => renderer.draw_box_shadow(paint, cache),
        }
    }

    fn upload_alpha_mask(
        &self,
        handle: &crate::mask::MaskHandle,
        size: Size<u32>,
        bytes: Vec<u8>,
    ) -> bool {
        match self {
            Self::Primary(renderer) => renderer.upload_alpha_mask(handle, size, bytes),
            Self::Secondary(renderer) => renderer.upload_alpha_mask(handle, size, bytes),
        }
    }

    fn prepare_alpha_mask(
        &self,
        handle: &crate::mask::MaskHandle,
        spec: &crate::mask::AlphaMaskSpec<'_>,
    ) -> bool {
        match self {
            Self::Primary(renderer) => renderer.prepare_alpha_mask(handle, spec),
            Self::Secondary(renderer) => renderer.prepare_alpha_mask(handle, spec),
        }
    }

    fn holds_alpha_mask(&self, handle: &crate::mask::MaskHandle) -> bool {
        match self {
            Self::Primary(renderer) => renderer.holds_alpha_mask(handle),
            Self::Secondary(renderer) => renderer.holds_alpha_mask(handle),
        }
    }

    fn touch_texture(&self, cache: &TextureCache) {
        match self {
            Self::Primary(renderer) => renderer.touch_texture(cache),
            Self::Secondary(renderer) => renderer.touch_texture(cache),
        }
    }

    fn touch_alpha_mask(&self, handle: &crate::mask::MaskHandle) {
        match self {
            Self::Primary(renderer) => renderer.touch_alpha_mask(handle),
            Self::Secondary(renderer) => renderer.touch_alpha_mask(handle),
        }
    }

    fn resolve_mask_image(
        &self,
        handle: &iced_core::image::Handle,
    ) -> Option<std::sync::Arc<crate::mask::DecodedMaskImage>> {
        match self {
            Self::Primary(renderer) => renderer.resolve_mask_image(handle),
            Self::Secondary(renderer) => renderer.resolve_mask_image(handle),
        }
    }

    fn filter_tiled_source(
        &mut self,
        scratch: &TextureCache,
        target: &TextureCache,
        source_bounds: crate::effect::TexelRect,
        job: &crate::effect::FilterJob,
        mut record_tile: impl FnMut(&mut Self, crate::effect::TexelRect) -> bool,
    ) -> Option<bool> {
        let store = match self {
            Self::Primary(renderer) => Arc::clone(&renderer.store),
            Self::Secondary(_) => return None,
        };
        Some(
            store.filter_tiled_source(scratch, target, source_bounds, job, |tile| {
                record_tile(self, tile)
            }),
        )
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

#[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
impl crate::DecorationRenderer for Renderer {
    fn to_layer(&self) -> Option<iced_core::Transformation> {
        match self {
            Self::Primary(renderer) => renderer.to_layer(),
            Self::Secondary(renderer) => renderer.to_layer(),
        }
    }

    fn draw_decoration(&mut self, paint: &crate::DecorationPaint, cache: &crate::DecorationCache) {
        match self {
            Self::Primary(renderer) => renderer.draw_decoration(paint, cache),
            Self::Secondary(renderer) => renderer.draw_decoration(paint, cache),
        }
    }
}

/// What `TinySkiaCompositor::present` does with the frame `renderer` drew,
/// short of the window: the frame ends, the store's frame begins, and the
/// frame is drawn over `pixels` by luminate's present (`soft_present`), the
/// buffer showing the frame presented `age` presents ago. Backs
/// `crate::testing::SoftwarePresent`. Returns the frame's error, if it is
/// not to be shown (nothing is drawn then).
#[cfg(all(feature = "tiny-skia", any(test, feature = "internal-testing")))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn present_software(
    renderer: &mut Renderer,
    history: &mut crate::soft_present::History,
    pixels: &mut [u32],
    clip_mask: &mut ::tiny_skia::Mask,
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
#[cfg(all(feature = "tiny-skia", any(test, feature = "internal-testing")))]
pub(crate) fn headless_tiny_skia() -> Renderer {
    let half = TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.0));

    #[cfg(feature = "wgpu")]
    let renderer = Renderer::Secondary(half);
    #[cfg(not(feature = "wgpu"))]
    let renderer = half;

    renderer
}

/// Software resamples run by this renderer's store; `0` on wgpu.
/// Diagnostics only.
#[cfg(any(test, feature = "internal-testing"))]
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
    view: &iced_wgpu::wgpu::TextureView,
    size: Size<u32>,
) -> Vec<u8> {
    read_back(gpu, view, size)
}

/// The stored texels of `id`'s texture, premultiplied RGBA: see
/// `testing::texture_bytes`.
#[cfg(any(test, feature = "internal-testing"))]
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

/// The application publication domain, never-reused snapshot-store
/// identity, and optional GPU device identity of the top-level renderer.
/// Nested renderers share all three through their owning window store.
pub(crate) fn publication_owner(
    renderer: &Renderer,
) -> (
    &Arc<crate::publication::Domain>,
    usize,
    Option<crate::publication::GpuDeviceId>,
) {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => (
                renderer.store.publication_domain(),
                renderer.store.snapshots().id(),
                Some(renderer.store.gpu().device_id),
            ),
            Renderer::Secondary(renderer) => (
                renderer.store.publication_domain(),
                renderer.store.snapshots().id(),
                None,
            ),
        }
    }
    #[cfg(all(feature = "wgpu", not(feature = "tiny-skia")))]
    {
        (
            renderer.store.publication_domain(),
            renderer.store.snapshots().id(),
            Some(renderer.store.gpu().device_id),
        )
    }
    #[cfg(all(not(feature = "wgpu"), feature = "tiny-skia"))]
    {
        (
            renderer.store.publication_domain(),
            renderer.store.snapshots().id(),
            None,
        )
    }
}

/// See `testing::sibling_window`.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn sibling_window(renderer: &Renderer) -> Renderer {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => Renderer::Primary(renderer.sibling_window_for_tests()),
            Renderer::Secondary(renderer) => {
                let store = Arc::new(renderer.store.fork_window());
                Renderer::Secondary(TinySkiaRenderer::new(store.new_renderer(), store, 1.0))
            }
        }
    }
    #[cfg(all(feature = "wgpu", not(feature = "tiny-skia")))]
    {
        renderer.sibling_window_for_tests()
    }
    #[cfg(all(not(feature = "wgpu"), feature = "tiny-skia"))]
    {
        let store = Arc::new(renderer.store.fork_window());
        TinySkiaRenderer::new(store.new_renderer(), store, 1.0)
    }
}

/// See `testing::gpu_device_id`.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn gpu_device_id(renderer: &Renderer) -> Option<u64> {
    publication_owner(renderer)
        .2
        .map(crate::publication::GpuDeviceId::get)
}

/// See `testing::is_software_gpu`.
#[cfg(all(feature = "wgpu", any(test, feature = "internal-testing")))]
pub(crate) fn is_software_gpu(renderer: &Renderer) -> bool {
    #[cfg(feature = "tiny-skia")]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.gpu().is_software_adapter,
            Renderer::Secondary(_) => false,
        }
    }
    #[cfg(not(feature = "tiny-skia"))]
    {
        renderer.store.gpu().is_software_adapter
    }
}

/// See `testing::write_texture_bytes`.
#[cfg(all(feature = "wgpu", any(test, feature = "internal-testing")))]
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

/// See `testing::times_passes`.
#[cfg(all(feature = "wgpu", any(test, feature = "internal-testing")))]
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
        .contains(iced_wgpu::wgpu::Features::TIMESTAMP_QUERY)
}

/// See `testing::present_to`.
#[cfg(all(feature = "wgpu", any(test, feature = "internal-testing")))]
pub(crate) fn present_to(
    renderer: &mut Renderer,
    size: Size<u32>,
    scale_factor: f32,
    background: Color,
    format: iced_wgpu::wgpu::TextureFormat,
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
    if size.width == 0 || size.height == 0 {
        renderer.store_frame_boundary();
        return Some(Vec::new());
    }
    let store = Arc::clone(&renderer.store);
    let gpu = store.gpu();
    let target = gpu
        .device
        .create_texture(&iced_wgpu::wgpu::TextureDescriptor {
            label: Some("iced_texture_cache test presentation target"),
            size: iced_wgpu::wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: iced_wgpu::wgpu::TextureDimension::D2,
            format,
            // Match a copyable window, including exact destination corrections.
            usage: iced_wgpu::wgpu::TextureUsages::RENDER_ATTACHMENT
                | iced_wgpu::wgpu::TextureUsages::COPY_SRC
                | iced_wgpu::wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
    let viewport = iced_graphics::Viewport::with_physical_size(size, scale_factor);
    let mut presenter = crate::compositor::Presenter::default();
    crate::compositor::present_frame(
        renderer,
        gpu,
        &mut presenter,
        &target,
        &viewport,
        background,
    );
    renderer.store_frame_boundary();
    let view = target.create_view(&iced_wgpu::wgpu::TextureViewDescriptor::default());
    Some(read_back(gpu, &view, size))
}

/// The format of `id`'s texture on wgpu: see `testing::texture_format`.
#[cfg(all(feature = "wgpu", any(test, feature = "internal-testing")))]
pub(crate) fn texture_format(
    renderer: &Renderer,
    id: crate::TextureCacheId,
) -> Option<iced_wgpu::wgpu::TextureFormat> {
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
    view: &iced_wgpu::wgpu::TextureView,
    size: Size<u32>,
) -> Vec<u8> {
    read_back_inner(gpu, view, size, true)
}

/// Reads back a headless screenshot target without charging the frame's
/// `synchronous_readbacks` stall counter.
#[cfg(feature = "wgpu")]
pub(crate) fn read_back_screenshot(
    gpu: &crate::record::GpuContext,
    view: &iced_wgpu::wgpu::TextureView,
    size: Size<u32>,
) -> Vec<u8> {
    read_back_inner(gpu, view, size, false)
}

#[cfg(feature = "wgpu")]
fn read_back_inner(
    gpu: &crate::record::GpuContext,
    view: &iced_wgpu::wgpu::TextureView,
    size: Size<u32>,
    count_stall: bool,
) -> Vec<u8> {
    if size.width == 0 || size.height == 0 {
        return Vec::new();
    }
    let texel = view.texture().format().block_copy_size(None).unwrap_or(4);
    let row = (size.width * texel).div_ceil(256) * 256;
    let buffer = gpu
        .device
        .create_buffer(&iced_wgpu::wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row) * u64::from(size.height),
            usage: iced_wgpu::wgpu::BufferUsages::COPY_DST
                | iced_wgpu::wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
    let mut encoder = gpu
        .device
        .create_command_encoder(&iced_wgpu::wgpu::CommandEncoderDescriptor::default());
    // The copy leaves the last row's padding unwritten. wgpu 27 zero-fills
    // such bytes of a read mapping on the CPU without flushing them, so on
    // non-coherent memory (Intel ANV) a dirty cache line straddling the end
    // of the data can later be written back over the copied texels. Clearing
    // the whole buffer on the GPU first leaves no byte for the CPU to fill.
    encoder.clear_buffer(&buffer, 0, None);
    encoder.copy_texture_to_buffer(
        view.texture().as_image_copy(),
        iced_wgpu::wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: iced_wgpu::wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        iced_wgpu::wgpu::Extent3d {
            width: size.width,
            height: size.height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(Some(encoder.finish()));
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    buffer
        .slice(..)
        .map_async(iced_wgpu::wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
    // The crate's one blocking read-back: counted, so that a test can tell a
    // frame made none (`testing::synchronous_readbacks`).
    if count_stall {
        crate::diagnostics::add(|local| &local.sync_readbacks, 1);
    }
    if let Err(error) = gpu
        .device
        .poll(iced_wgpu::wgpu::PollType::wait_indefinitely())
    {
        log::error!("GPU device poll failed during read-back: {error}");
        return Vec::new();
    }
    match rx.try_recv() {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            log::error!("GPU buffer map_async failed during read-back: {error}");
            return Vec::new();
        }
        Err(error) => {
            log::error!("GPU buffer map_async callback did not complete: {error}");
            return Vec::new();
        }
    }
    let mapped = buffer.slice(..).get_mapped_range();
    let width = size.width as usize * texel as usize;
    let mut out = Vec::with_capacity(width * size.height as usize);
    for y in 0..size.height {
        let start = y as usize * row as usize;
        out.extend_from_slice(&mapped[start..start + width]);
    }
    drop(mapped);
    buffer.unmap();
    out
}

/// Waits for the GPU's area-hash readings in flight. Tests only.
#[cfg(any(test, feature = "internal-testing"))]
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
#[cfg(any(test, feature = "internal-testing"))]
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
#[cfg(any(test, feature = "internal-testing"))]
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
#[cfg(any(test, feature = "internal-testing"))]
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

#[cfg(any(test, feature = "internal-testing"))]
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

/// Total RGBA8 bytes retained across live textures in `renderer`'s store.
/// Diagnostics only.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn retained_texture_bytes(renderer: &Renderer) -> u64 {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.retained_texture_bytes(),
            Renderer::Secondary(renderer) => renderer.store.retained_texture_bytes(),
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        renderer.store.retained_texture_bytes()
    }
}

/// Uploaded alpha masks retained in `renderer`'s store. Diagnostics only.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn mask_count(renderer: &Renderer) -> usize {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.mask_count(),
            Renderer::Secondary(renderer) => renderer.store.mask_count(),
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        renderer.store.mask_count()
    }
}

/// Total alpha-mask bytes retained in `renderer`'s store. Diagnostics only.
#[cfg(any(test, feature = "internal-testing"))]
pub(crate) fn retained_mask_bytes(renderer: &Renderer) -> u64 {
    #[cfg(all(feature = "wgpu", feature = "tiny-skia"))]
    {
        match renderer {
            Renderer::Primary(renderer) => renderer.store.retained_mask_bytes(),
            Renderer::Secondary(renderer) => renderer.store.retained_mask_bytes(),
        }
    }
    #[cfg(not(all(feature = "wgpu", feature = "tiny-skia")))]
    {
        renderer.store.retained_mask_bytes()
    }
}

/// The bytes the wgpu store's CSS filter pools hold between runs; `0` on
/// tiny-skia. Diagnostics only.
#[cfg(any(test, feature = "internal-testing"))]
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

/// Gradient snapshot tiles held by the rasters this renderer's store drew.
/// Diagnostics only.
#[cfg(any(test, feature = "internal-testing"))]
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

/// What `iced_graphics::layer::Stack::merge` does with an empty layer, pinned
/// so a change in iced shows here (see [`core::Opening`]).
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
    #[cfg(feature = "wgpu")]
    use super::core::Transformations;
    #[cfg(feature = "wgpu")]
    use super::placement::visible;
    use super::*;
    #[cfg(all(feature = "wgpu", not(feature = "tiny-skia")))]
    use crate::record::SnapshotRenderer;
    #[cfg(all(feature = "tiny-skia", not(feature = "wgpu")))]
    use crate::record::TextureRenderer;
    #[cfg(feature = "tiny-skia")]
    use crate::tape::TapeRenderer;
    #[cfg(all(feature = "tiny-skia", not(feature = "wgpu")))]
    use crate::texture_cache::TextureCache;
    #[cfg(feature = "tiny-skia")]
    use iced_core::text;
    #[cfg(all(feature = "tiny-skia", not(feature = "wgpu")))]
    use iced_core::{Rectangle, renderer};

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

    /// A direct 3D context draw reads the source version present at draw time
    /// (not later re-recordings through the same handle), leaves pixels outside
    /// its footprint unchanged, and blends properly beneath later iced layers.
    #[cfg(feature = "tiny-skia")]
    #[test]
    fn an_ordinary_run_keeps_its_source_and_actual_destination() {
        use iced_animate::transform::Matrix3d;
        use iced_core::renderer::{Quad, Renderer as _};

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
        plane.support = Some(crate::glass_graph::FLAT_SUPPORT);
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

    /// A source requested by another window can complete while both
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
            gpu_images: None,
        };
        assert!(crate::record::InternalRenderer::complete_source_transfer(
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

    /// Direct 1920x1080 same-device GPU share + adopt microbenchmark: measures
    /// only the publish/share/adopt path across 10 iterations (comparing
    /// directly against the old CPU staging readback + upload path) and
    /// verifies zero host copies and exact scale/pixel preservation.
    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)]
    fn same_device_1080p_direct_gpu_share_latency() {
        use crate::record::InternalRenderer as _;
        use iced_core::renderer::{Quad, Renderer as _};

        let mut publisher = iced_test::futures::futures::executor::block_on(
            WgpuRenderer::headless_new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("an adapter is available");
        let reader = publisher.sibling_window_for_tests();
        assert_eq!(publisher.gpu_device_id(), reader.gpu_device_id());

        let source = TextureCache::new();
        let size = Size::new(1920, 1080);
        assert_eq!(
            TextureRenderer::record(&mut publisher, &source, size, 1.0, |renderer| {
                renderer.fill_quad(
                    Quad {
                        bounds: Rectangle::with_size(Size::new(1920.0, 1080.0)),
                        ..Quad::default()
                    },
                    Color::from_rgb8(42, 168, 231),
                );
            }),
            crate::Record::Fresh
        );

        let domain = Arc::clone(publisher.store.publication_domain());
        let publisher_id = crate::effect::Publisher::window(iced_core::window::Id::unique());
        let _claim = domain.claim_with_device(
            publisher.frames_of(),
            publisher.gpu_device_id(),
            publisher_id,
        );
        let mut interest = None;
        reader.refresh_source_publication_interest(
            &source,
            Some(publisher_id),
            false,
            crate::node::DemandRegion::Whole,
            &mut interest,
        );

        let exports_before = crate::diagnostics::get(|local| &local.transport_exports);
        let imports_before = crate::diagnostics::get(|local| &local.transport_imports);
        let shares_before = crate::diagnostics::get(|local| &local.gpu_transport_shares);
        let adopts_before = crate::diagnostics::get(|local| &local.gpu_transport_adopts);

        let mut samples_us = Vec::with_capacity(10);
        for round in 1..=10_u64 {
            let version = crate::node::SnapshotVersion {
                generation: 1,
                content: round,
                placement: 0,
            };
            let transfer = crate::TransferSnapshot {
                source: source.id(),
                version,
                held: Some(crate::node::SourceHeld {
                    extent: Rectangle::with_size(Size::new(1920.0, 1080.0)),
                    layout_origin: Point::ORIGIN,
                    scale: 1.0,
                    window_scale: 1.0,
                    parts: vec![crate::node::Part {
                        rect: Rectangle::with_size(Size::new(1920.0, 1080.0)),
                        size,
                        own: None,
                        grid: (0, 0),
                    }],
                    to_root: iced_animate::transform::Homography::IDENTITY,
                    placed: true,
                    source_frame: round,
                }),
                images: Arc::from([]),
                gpu_images: None,
            };

            let started = std::time::Instant::now();
            let _ = publisher.publish_source_transfer(transfer.clone());
            let need = publisher.source_transfer_needed(source.id(), version);
            assert!(need.gpu_share && !need.host_bytes);
            assert!(
                publisher.complete_gpu_source_transfer(transfer, std::slice::from_ref(&source))
            );
            reader.freeze_source_publication_boundary();
            let resolved = reader
                .source_transfer_at_boundary(source.id(), Some(publisher_id))
                .expect("unambiguous")
                .expect("same-device GPU payload ready synchronously");
            let gpu_part = &resolved
                .snapshot
                .gpu_images
                .as_ref()
                .expect("gpu_images present")
                .parts[0];
            let adopted = reader
                .adopt_gpu_transfer_part(gpu_part)
                .expect("sibling adopts GPU view");
            let elapsed_us = started.elapsed().as_secs_f64() * 1_000_000.0;
            samples_us.push(elapsed_us);
            assert!(reader.holds(&adopted));
        }

        let mut sorted = samples_us.clone();
        sorted.sort_by(f64::total_cmp);
        let mean_ms = (samples_us.iter().sum::<f64>() / samples_us.len() as f64) / 1000.0;
        let median_ms = f64::midpoint(sorted[4], sorted[5]) / 1000.0;
        let min_ms = sorted[0] / 1000.0;
        let max_ms = *sorted.last().unwrap() / 1000.0;
        println!(
            "1080p direct same-device GPU share+adopt (10 iters): mean={mean_ms:.4} ms median={median_ms:.4} ms min={min_ms:.4} ms max={max_ms:.4} ms"
        );
        assert_eq!(
            crate::diagnostics::get(|local| &local.transport_exports) - exports_before,
            0
        );
        assert_eq!(
            crate::diagnostics::get(|local| &local.transport_imports) - imports_before,
            0
        );
        assert_eq!(
            crate::diagnostics::get(|local| &local.gpu_transport_shares) - shares_before,
            10
        );
        assert_eq!(
            crate::diagnostics::get(|local| &local.gpu_transport_adopts) - adopts_before,
            10
        );
    }

    #[test]
    fn an_unknown_backend_yields_no_renderer() {
        assert!(headless(Some("nonsense")).is_none());
    }

    /// Under a tile's grid translation at scale 1.25 (whole
    /// device pixels, fractional logical origins), iced's scissor for a
    /// primitive (`drawn` under the inherited transformation, times the
    /// scale, corners rounded) is exactly `device` — the primitive's clip
    /// bounds, so no column of it goes missing — and its viewport (the
    /// same, unrounded) is one wgpu accepts: no side past the device's
    /// texture limit, with the target's side AT the limit, one below it,
    /// and well below it, each axis on its own. A quarter-pixel overhang
    /// would make the viewport `limit + ½` at the limit.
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
        // Exactly that, back in the renderer's space (no overhang).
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
        // at scale 2) inside it at each end of that axis alone.
        let (device, drawn) =
            visible(&inherited, 2.0, flung, clip, target, 44).expect("it covers the target");
        assert_eq!(device.width, 44.0);
        assert_eq!(
            drawn,
            Rectangle::new(Point::new(0.125, 0.0), Size::new(21.75, 16.0))
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn panic_inside_with_primitives_and_capture_restores_renderer_state() {
        use iced_core::Renderer as _;

        let mut renderer = headless_tiny_skia();
        let target = crate::FrameTarget::new(Size::new(32, 32), 1.0).unwrap();
        renderer.begin_frame(target).unwrap();

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            renderer.with_primitives(false, |r| {
                r.fill_quad(
                    renderer::Quad {
                        bounds: Rectangle::with_size(Size::new(8.0, 8.0)),
                        ..renderer::Quad::default()
                    },
                    Color::BLACK,
                );
                panic!("unwind inside with_primitives");
            });
        }));
        assert!(res.is_err());

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = renderer.capture(|r| {
                r.fill_quad(
                    renderer::Quad {
                        bounds: Rectangle::with_size(Size::new(8.0, 8.0)),
                        ..renderer::Quad::default()
                    },
                    Color::BLACK,
                );
                panic!("unwind inside capture");
            });
        }));
        assert!(res.is_err());

        // Subsequent draws and captures must still work cleanly (primitives/capture stacks balanced).
        let list = renderer.capture(|r| {
            r.fill_quad(
                renderer::Quad {
                    bounds: Rectangle::with_size(Size::new(8.0, 8.0)),
                    ..renderer::Quad::default()
                },
                Color::BLACK,
            );
        });
        assert!(list.is_replayable());
        let _ = renderer.screenshot_frame(target, Color::WHITE).unwrap();
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn creating_tiny_skia_renderer_does_not_clobber_quads_snap() {
        iced_animate::settle::set_quads_snap(true);
        let mut tiny = headless_tiny_skia();
        assert!(
            iced_animate::settle::quads_snap(),
            "constructing TinySkiaRenderer must not clobber QUADS_SNAP"
        );
        let target = crate::FrameTarget::new(Size::new(16, 16), 1.0).unwrap();
        tiny.begin_frame(target).unwrap();
        assert!(
            !iced_animate::settle::quads_snap(),
            "during a TinySkia frame, QUADS_SNAP is false"
        );
        let _ = tiny.screenshot_frame(target, Color::WHITE).unwrap();
        assert!(
            iced_animate::settle::quads_snap(),
            "finishing a TinySkia frame must restore QUADS_SNAP to true"
        );
    }

    #[cfg(feature = "tiny-skia")]
    #[test]
    fn display_list_preserves_stacking_layer_boundaries() {
        use iced_core::Renderer as _;

        let mut renderer = headless_tiny_skia();
        let target = crate::FrameTarget::new(Size::new(64, 64), 1.0).unwrap();
        renderer.begin_frame(target).unwrap();
        let outer = Rectangle::with_size(Size::new(64.0, 64.0));

        let list = renderer.capture(|r| {
            r.with_stacking_layer(outer, |r| {
                r.fill_quad(
                    renderer::Quad {
                        bounds: Rectangle::with_size(Size::new(10.0, 10.0)),
                        ..renderer::Quad::default()
                    },
                    Color::BLACK,
                );
            });
        });
        assert!(list.is_replayable());

        #[cfg(feature = "wgpu")]
        let Renderer::Secondary(ref mut tiny) = renderer else {
            panic!("expected tiny-skia renderer");
        };
        #[cfg(not(feature = "wgpu"))]
        let tiny = &mut renderer;
        let payload = list
            .payload::<crate::display_list::CapturedPayload<
                <TapeRenderer as text::Renderer>::Paragraph,
                <TapeRenderer as text::Renderer>::Font,
            >>()
            .expect("captured payload");
        assert!(
            payload.commands.iter().any(
                |c| matches!(c, crate::display_list::Command::StartStackingLayer(r) if *r == outer)
            ),
            "stacking layer boundary must be preserved in display list"
        );
        assert!(tiny.replay(&list));
        let _ = renderer.screenshot_frame(target, Color::WHITE).unwrap();
    }
}
