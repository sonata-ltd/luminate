//! Semantic GPU segments. Each iced batch completes its private staging
//! belt before the next D93 run is evaluated into the same target.
use super::gpu_glass::ScopeDraw;
use super::*;
use crate::context_gpu::{NativeFrameTiles, RootPrefix, RootStorage};
use crate::record::GpuContext;
use iced_graphics::Viewport;
use iced_wgpu::wgpu;

/// Consecutive frames a surplus pooled segment renderer may remain unused
/// before it is retired. Prevents frame-to-frame allocation churn during brief
/// segment count dips while still bounding peak retention.
const SEGMENT_POOL_IDLE_FRAMES: u32 = 8;

#[derive(Default)]
pub(super) struct Segments {
    items: Vec<Segment>,
    /// Previous frames' remaining stock renderers, in ordinary-segment order,
    /// paired with the number of consecutive frames each has gone unused.
    /// These retain GPU/text caches, never old drawing commands.
    unused: std::collections::VecDeque<(iced_wgpu::Renderer, u32)>,
    cache: crate::glass_graph::RunCache<crate::glass_graph::gpu::Picture>,
    frame: u64,
    clear_prefix: Option<ClearPrefix>,
    /// Conservative wrapper evidence only. False until a reset; every
    /// mutable stock drawing access invalidates it, even a structural one.
    pub(super) stock_clean: bool,
    pub(super) stock_scope: crate::glass_graph::StockScope,
    has_scope_continuation: bool,
    #[cfg(test)]
    constructed: usize,
}

/// Exact inputs to a stock clear, proved free of intervening stock/glass work.
/// This key describes bytes; it does not substitute for the graph's exact
/// ordinary/P provenance, which remains in the unmodified `RunCache` key.
#[derive(PartialEq, Eq)]
struct ClearKey {
    size: wgpu::Extent3d,
    format: wgpu::TextureFormat,
    grid: [i32; 2],
    colour: [u32; 4],
}

struct ClearPrefix {
    key: ClearKey,
    prefix: crate::context_gpu::RootPrefix,
}

impl ClearPrefix {
    fn get(
        held: &mut Option<Self>,
        store: &WgpuCacheStore,
        target: &wgpu::TextureView,
        grid: [i32; 2],
        colour: Color,
    ) -> crate::context_gpu::RootPrefix {
        let key = ClearKey {
            size: target.texture().size(),
            format: target.texture().format(),
            grid,
            colour: [colour.r, colour.g, colour.b, colour.a].map(f32::to_bits),
        };
        if held.as_ref().is_none_or(|previous| previous.key != key) {
            *held = Some(Self {
                key,
                prefix: crate::context_gpu::RootPrefix::capture(store.gpu(), target, grid),
            });
        }
        held.as_ref()
            .expect("the exact clear prefix was retained")
            .prefix
            .clone()
    }
}

#[allow(
    clippy::large_enum_variant,
    reason = "the frame moves its stock renderers in and out of reusable slots without allocating a box per segment"
)]
enum Segment {
    Iced(iced_wgpu::Renderer, bool, crate::glass_graph::StockScope),
    Glass(super::gpu_glass::DeferredGlass),
}

enum ScopeCompanion {
    Separate(crate::stored_view::StoredView),
    Bounded {
        saved: NativeFrameTiles,
        scoped: NativeFrameTiles,
    },
}

/// Owns the pre-borrow bytes until the original attachment is restored.
/// Dropping a begun borrow on an early exit restores the original target
/// before its view or the saved texture handles can be retired.
struct RestoreNative<'a> {
    saved: NativeFrameTiles,
    gpu: &'a GpuContext,
    target: &'a wgpu::TextureView,
}

impl Drop for RestoreNative<'_> {
    fn drop(&mut self) {
        self.saved.restore(self.gpu, self.target);
    }
}

pub(super) struct ScopeHistory<'a> {
    opening: RootPrefix,
    companion: ScopeCompanion,
    companion_cleared: bool,
    restore: Option<RestoreNative<'a>>,
    gpu: &'a GpuContext,
    target: &'a wgpu::TextureView,
}

impl<'a> ScopeHistory<'a> {
    fn new(gpu: &'a GpuContext, target: &'a wgpu::TextureView, opening: RootPrefix) -> Self {
        let texture = target.texture();
        let physical_limit = u32::try_from(crate::effect::gpu::side_limit(&gpu.device))
            .expect("device extent is u32");
        let side = crate::diagnostics::settings()
            .glass_tiles
            .unwrap_or(physical_limit)
            .min(physical_limit);
        let companion = if texture.width().max(texture.height()) <= side {
            let companion = crate::stored_view::StoredView::create(
                &gpu.device,
                &wgpu::TextureDescriptor {
                    label: Some("native authored scope history"),
                    size: texture.size(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: texture.format(),
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            );
            ScopeCompanion::Separate(companion)
        } else {
            let saved = NativeFrameTiles::allocate(&gpu.device, texture, side)
                .expect("a native frame must support bounded exact history copies");
            let scoped = NativeFrameTiles::allocate(&gpu.device, texture, side)
                .expect("same native frame extent and tile limit");
            saved.prepare_restore(gpu, texture);
            ScopeCompanion::Bounded { saved, scoped }
        };
        crate::context_gpu::segment_stats(|stats| {
            stats.scope_companions += 1;
            stats.scope_bounded_companions +=
                u64::from(matches!(companion, ScopeCompanion::Bounded { .. }));
        });
        Self {
            opening,
            companion,
            companion_cleared: false,
            restore: None,
            gpu,
            target,
        }
    }

    /// Returns the view that receives the opening scope seed and whether the
    /// caller should clear it via `LoadOp::Clear` inside its render pass
    /// (avoiding a standalone clear submission).
    pub(super) fn seed_target(&mut self) -> (&wgpu::TextureView, bool) {
        let clear = !self.companion_cleared;
        self.companion_cleared = true;
        match &self.companion {
            ScopeCompanion::Separate(companion) => (companion.render(), clear),
            ScopeCompanion::Bounded { saved, .. } => {
                assert!(self.restore.is_none(), "native scope lends its target once");
                saved.capture(self.gpu, self.target.texture());
                self.restore = Some(RestoreNative {
                    saved: saved.clone(),
                    gpu: self.gpu,
                    target: self.target,
                });
                (self.target, clear)
            }
        }
    }

    fn present_stock(&mut self, renderer: &mut iced_wgpu::Renderer, viewport: &Viewport) {
        let clear = (!self.companion_cleared).then_some(Color::TRANSPARENT);
        self.companion_cleared = true;
        match &self.companion {
            ScopeCompanion::Separate(companion) => {
                crate::context_gpu::present_segment(renderer, None, self.target, viewport);
                crate::context_gpu::present_segment(renderer, clear, companion.render(), viewport);
            }
            ScopeCompanion::Bounded { saved, scoped } => {
                if self.restore.is_none() {
                    // An empty opening raster leaves scoped S transparent; clear
                    // via LoadOp::Clear in the stock present pass itself.
                    saved.capture(self.gpu, self.target.texture());
                    self.restore = Some(RestoreNative {
                        saved: saved.clone(),
                        gpu: self.gpu,
                        target: self.target,
                    });
                }
                // The same physical viewport and original active attachment
                // preserve stock clip, projection, transfer and rounding.
                crate::context_gpu::present_segment(renderer, clear, self.target, viewport);
                scoped.capture(self.gpu, self.target.texture());
                drop(self.restore.take());
                crate::context_gpu::present_segment(renderer, None, self.target, viewport);
            }
        }
        crate::context_gpu::segment_stats(|stats| stats.scope_native_replays += 1);
    }

    fn finish(self) -> (RootStorage, RootPrefix) {
        assert!(
            self.restore.is_none(),
            "native target already restored before the next run"
        );
        let storage = match self.companion {
            ScopeCompanion::Separate(view) => RootStorage::Whole(view),
            ScopeCompanion::Bounded { scoped, .. } => RootStorage::Tiled(scoped),
        };
        (storage, self.opening)
    }
}

fn scope_history_pairs(items: &[Segment]) -> Vec<usize> {
    use crate::glass_graph::StockScope;
    items
        .windows(3)
        .enumerate()
        .filter_map(|(index, window)| {
            let [
                Segment::Glass(first),
                Segment::Iced(_, _, StockScope::Scope(stock)),
                Segment::Glass(last),
            ] = window
            else {
                return None;
            };
            let before = first.scope()?;
            let after = last.scope()?;
            (first.grid() == last.grid() && before.owner == *stock && after.continues(before))
                .then_some(index)
        })
        .collect()
}

impl Segments {
    pub(super) fn push_glass(&mut self, glass: super::gpu_glass::DeferredGlass) {
        self.has_scope_continuation |= glass
            .scope()
            .is_some_and(crate::glass_graph::AuthoredRunScope::closes_continuation);
        self.items.push(Segment::Glass(glass));
    }

    pub(super) fn return_unused_to_pool(&mut self, store: &WgpuCacheStore) {
        for (renderer, _) in self.unused.drain(..) {
            store.pool.return_renderer(renderer);
        }
    }
}

impl WgpuRenderer {
    pub(super) fn reset_segments(&mut self) {
        // The old first segment becomes this frame's initial renderer.
        // The previous tail follows the sealed ordinary segments, ahead of any
        // hysteresis-retained surplus renderers. Glass payloads are discarded;
        // they are not stock renderer slots.
        let mut previous: std::collections::VecDeque<_> = self
            .wgpu_segments
            .items
            .drain(..)
            .filter_map(|item| match item {
                Segment::Iced(renderer, _, _) => Some((renderer, 0_u32)),
                Segment::Glass(_) => None,
            })
            .collect();
        if let Some((first, _)) = previous.pop_front() {
            previous.push_back((std::mem::replace(&mut self.inner, first), 0));
        }
        previous.append(&mut self.wgpu_segments.unused);
        self.wgpu_segments.unused = previous;
        self.wgpu_segments.frame += 1;
        // reset_drawing immediately clears the selected inner renderer.
        self.wgpu_segments.stock_clean = true;
        self.wgpu_segments.stock_scope = crate::glass_graph::StockScope::Empty;
        self.wgpu_segments.has_scope_continuation = false;
    }

    /// Seal the current command list without introducing an output store:
    /// each segment will render into the same attachment with Load.
    pub(super) fn seal_gpu_segment(&mut self) {
        let mut next = self
            .wgpu_segments
            .unused
            .pop_front()
            .map(|(renderer, _)| renderer)
            .or_else(|| {
                self.core
                    .target
                    .is_some()
                    .then(|| self.store.pool.try_take())
                    .flatten()
            })
            .unwrap_or_else(|| {
                #[cfg(test)]
                {
                    self.wgpu_segments.constructed += 1;
                }
                if self.core.target.is_some() {
                    self.store.new_renderer()
                } else {
                    self.store.new_window_renderer()
                }
            });
        if let Some(viewport) = self.core.viewport {
            next.reset(viewport);
        }
        // `enter_grid` is the recording's outermost backend transform. A
        // segment swap must carry it to the new iced renderer just as it
        // carries authored scopes below. Otherwise `leave_grid` pops the
        // fresh renderer's identity transform, and the pooled renderer's
        // next nonzero-grid recording starts from an empty stack.
        if self.core.grid != Vector::ZERO {
            let s = self.core.scale_factor;
            next.start_transformation(Transformation::translate(
                -self.core.grid.x / s,
                -self.core.grid.y / s,
            ));
        }
        // Clips are retained in root coordinates. Restore them before the
        // independent transformation stack, using original increments so
        // even a singular ancestor never needs inversion.
        let queued_clips = self
            .core
            .opening
            .iter()
            .filter(|o| matches!(o, Opening::Layer(_)))
            .count();
        let queued_transforms = self
            .core
            .opening
            .iter()
            .filter(|o| matches!(o, Opening::Transformation(_)))
            .count();
        for (bounds, _) in self
            .core
            .clips
            .iter()
            .take(self.core.clips.len().saturating_sub(queued_clips))
        {
            next.start_layer(*bounds);
        }
        for transform in self.core.transformations.1.iter().take(
            self.core
                .transformations
                .1
                .len()
                .saturating_sub(queued_transforms),
        ) {
            next.start_transformation(*transform);
        }
        let mut previous = std::mem::replace(&mut self.inner, next);
        // Finish every open layer so its pending text/mesh batches are
        // settled too; these are structural closes, with no new drawing.
        for _ in 0..self
            .core
            .transformations
            .1
            .len()
            .saturating_sub(queued_transforms)
        {
            previous.end_transformation();
        }
        for _ in 0..self.core.clips.len().saturating_sub(queued_clips) {
            previous.end_layer();
        }
        if self.core.grid != Vector::ZERO {
            previous.end_transformation();
        }
        let stock_clean = self.wgpu_segments.stock_clean;
        let stock_scope = std::mem::take(&mut self.wgpu_segments.stock_scope);
        self.wgpu_segments
            .items
            .push(Segment::Iced(previous, stock_clean, stock_scope));
        // The next slot was explicitly reset above when a viewport exists.
        // A missing viewport stays unknown, even for a freshly made slot.
        self.wgpu_segments.stock_clean = self.core.viewport.is_some();
    }

    /// Public iced present completes staging and submits each semantic
    /// segment. Only the first clears; subsequent segments preserve the
    /// actual destination, including the frame's supplied background.
    #[allow(
        clippy::too_many_lines,
        reason = "native presentation and companion history share one exact ordering loop"
    )]
    pub(crate) fn present_segments(
        &mut self,
        view: &wgpu::TextureView,
        viewport: &Viewport,
        background: Color,
    ) {
        let _segments_span = crate::timing::cpu_span("GPU deferred glass segments");
        let mut clear = Some(background);
        let mut prefix_is_clear = true;
        let mut used_clear_prefix = false;
        let Segments {
            items,
            cache,
            frame,
            clear_prefix,
            has_scope_continuation,
            ..
        } = &mut self.wgpu_segments;
        // Ordinary frames never inspect the cap or allocate a companion.
        let history_pairs = if *has_scope_continuation {
            scope_history_pairs(items)
        } else {
            Vec::new()
        };
        let trace_history = !history_pairs.is_empty() && {
            static TRACE_AUTHORED_HISTORY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *TRACE_AUTHORED_HISTORY
                .get_or_init(|| std::env::var_os("LUMINATE_TRACE_AUTHORED_STOCK_HISTORY").is_some())
        };
        let trace_gpu_prefix = {
            static TRACE_GPU_PREFIX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *TRACE_GPU_PREFIX
                .get_or_init(|| std::env::var_os("LUMINATE_TRACE_GPU_PREFIX").is_some())
        };
        let mut pairs = history_pairs.into_iter().peekable();
        let mut history: Option<(usize, ScopeHistory<'_>)> = None;
        for (ordinal, item) in items.iter_mut().enumerate() {
            match item {
                Segment::Iced(renderer, stock_clean, _) => {
                    if let Some((final_run, companion)) = &mut history
                        && ordinal + 1 == *final_run
                    {
                        assert!(
                            clear.is_none(),
                            "stock occurs between actual glass barriers"
                        );
                        companion.present_stock(renderer, viewport);
                    } else {
                        crate::context_gpu::present_segment(renderer, clear.take(), view, viewport);
                    }
                    prefix_is_clear &= *stock_clean;
                    if trace_gpu_prefix {
                        eprintln!(
                            "GPU prefix stock frame={frame} segment={ordinal} stock_clean={stock_clean} prefix_is_clear={prefix_is_clear} target_size={:?} target_format={:?} background={background:?}",
                            view.texture().size(),
                            view.texture().format(),
                        );
                    }
                }
                Segment::Glass(glass) => {
                    assert!(
                        clear.is_none(),
                        "glass follows the actual target initialization"
                    );
                    glass.trace_prefix_provenance(ordinal, prefix_is_clear, view, background);
                    let retained = (prefix_is_clear && glass.needs_root_prefix()).then(|| {
                        used_clear_prefix = true;
                        ClearPrefix::get(clear_prefix, &self.store, view, glass.grid(), background)
                    });
                    let starting = pairs.next_if_eq(&ordinal).is_some();
                    let result = if starting {
                        let opening = retained.unwrap_or_else(|| {
                            crate::context_gpu::RootPrefix::capture(
                                self.store.gpu(),
                                view,
                                glass.grid(),
                            )
                        });
                        let mut companion = ScopeHistory::new(self.store.gpu(), view, opening);
                        let rendered = glass.render(
                            &self.store,
                            cache,
                            *frame,
                            view,
                            Some(companion.opening.clone()),
                            Some(ScopeDraw::Opening(&mut companion)),
                        );
                        if trace_history {
                            eprintln!(
                                "authored-root GPU retained history opening segment={ordinal} grid={:?}",
                                glass.grid()
                            );
                        }
                        if rendered.is_ok() {
                            history = Some((ordinal + 2, companion));
                        }
                        rendered
                    } else if history.as_ref().is_some_and(|(at, _)| *at == ordinal) {
                        let (_, companion) = history.take().expect("matching scope final run");
                        let (storage, opening) = companion.finish();
                        let scoped = RootPrefix::from_scope_history(
                            storage,
                            Size::new(view.texture().width(), view.texture().height()),
                            glass.grid(),
                            glass.scope().expect("scope history proof").root(),
                            &opening,
                        );
                        let rendered = glass.render(
                            &self.store,
                            cache,
                            *frame,
                            view,
                            Some(scoped),
                            Some(ScopeDraw::Continued(&opening)),
                        );
                        if trace_history {
                            eprintln!(
                                "authored-root GPU retained history continuation segment={ordinal} grid={:?}",
                                glass.grid()
                            );
                        }
                        rendered
                    } else {
                        glass.render(&self.store, cache, *frame, view, retained, None)
                    };
                    if let Err(error) = result {
                        log::error!("GPU composition run failed: {error}");
                    }
                    // Only the proved clear prefix is reusable. Any previous
                    // glass output requires a fresh actual destination capture.
                    prefix_is_clear = false;
                }
            }
        }
        if !used_clear_prefix {
            *clear_prefix = None;
        }
        let _finish_span = crate::timing::cpu_span("GPU deferred glass cache finish");
        let _ = cache.finish(*frame);
        crate::context_gpu::present_segment(&mut self.inner, clear, view, viewport);
        // Keep surplus pooled segment renderers across short dips with
        // hysteresis, retiring entries that stay unused for
        // `SEGMENT_POOL_IDLE_FRAMES` consecutive frames so historical peaks
        // are never retained indefinitely.
        let mut retired = Vec::new();
        let mut remaining =
            std::collections::VecDeque::with_capacity(self.wgpu_segments.unused.len());
        while let Some((renderer, idle)) = self.wgpu_segments.unused.pop_front() {
            let next_idle = idle.saturating_add(1);
            if next_idle >= SEGMENT_POOL_IDLE_FRAMES {
                retired.push(renderer);
            } else {
                remaining.push_back((renderer, next_idle));
            }
        }
        self.wgpu_segments.unused = remaining;
        if self.core.target.is_some() {
            for renderer in retired {
                self.store.pool.return_renderer(renderer);
            }
        }
    }

    pub(crate) fn capture_backend(
        &mut self,
        size: Size<u32>,
        scale: f32,
        background: Color,
    ) -> Vec<u8> {
        if size.width == 0 || size.height == 0 {
            return Vec::new();
        }
        let store = Arc::clone(&self.store);
        let gpu = store.gpu();
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("segmented frame capture"),
            size: wgpu::Extent3d {
                width: size.width,
                height: size.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: gpu.frame_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let viewport = Viewport::with_physical_size(size, scale);
        self.present_segments(&view, &viewport, background);
        let mut bytes = crate::renderer::read_back_screenshot(gpu, &view, size);
        if matches!(
            target.format(),
            wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Bgra8Unorm
        ) {
            for pixel in bytes.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
            }
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_animate::transform::Matrix3d;
    use iced_core::renderer::Quad;

    pub(super) fn headless() -> crate::Renderer {
        iced_test::futures::futures::executor::block_on(<crate::Renderer as Headless>::new(
            Font::DEFAULT,
            Pixels(16.0),
            Some("wgpu"),
        ))
        .expect("GPU adapter")
    }

    /// An unchanged semantic segment reuses its stock renderer's text,
    /// mesh and staging state. This checks construction rather than timing.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_segment_renderers_survive_frame_reset() {
        let mut renderer = iced_test::futures::futures::executor::block_on(
            <WgpuRenderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let bounds = Rectangle::with_size(Size::new(24., 16.));
        let draw = |renderer: &mut WgpuRenderer| {
            renderer.reset(bounds);
            renderer.fill_quad(
                Quad {
                    bounds,
                    ..Quad::default()
                },
                Color::WHITE,
            );
            renderer.seal_gpu_segment();
            renderer.start_layer(Rectangle::new(Point::new(2., 1.), Size::new(16., 12.)));
            renderer.start_transformation(Transformation::translate(2., 1.));
            for index in 0..3 {
                renderer.fill_quad(
                    Quad {
                        bounds: Rectangle::new(
                            Point::new(index as f32 * 4., 0.),
                            Size::new(5., 15.),
                        ),
                        ..Quad::default()
                    },
                    Color::from_rgba(index as f32 / 3., 0.5, 0.25, 0.5),
                );
                renderer.seal_gpu_segment();
            }
            renderer.end_transformation();
            renderer.end_layer();
            Headless::screenshot(renderer, Size::new(24, 16), 1., Color::BLACK)
        };
        let first = draw(&mut renderer);
        let constructed = renderer.wgpu_segments.constructed;
        let second = draw(&mut renderer);
        assert_eq!(second, first, "clip/transform/alpha bytes survive reuse");
        assert_eq!(
            renderer.wgpu_segments.constructed, constructed,
            "steady frames must not construct new stock renderers"
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_segment_reuse_preserves_changed_frames_and_recording_grids() {
        fn paint(renderer: &mut WgpuRenderer, count: usize, colour: Color, origin: Point) {
            let bounds = Rectangle::new(origin, Size::new(24., 16.));
            renderer.fill_quad(
                Quad {
                    bounds,
                    ..Quad::default()
                },
                Color::WHITE,
            );
            renderer.start_layer(Rectangle::new(
                Point::new(origin.x + 2., origin.y + 1.),
                Size::new(16., 12.),
            ));
            renderer.start_transformation(Transformation::translate(origin.x + 2., origin.y + 1.));
            for index in 0..count {
                renderer.fill_quad(
                    Quad {
                        bounds: Rectangle::new(
                            Point::new(index as f32 * 2.25, 0.5),
                            Size::new(5., 15.),
                        ),
                        ..Quad::default()
                    },
                    colour,
                );
                renderer.seal_gpu_segment();
            }
            renderer.end_transformation();
            renderer.end_layer();
        }
        let mut renderer = iced_test::futures::futures::executor::block_on(
            <WgpuRenderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let bounds = Rectangle::with_size(Size::new(24., 16.));
        let mut previous = None;
        for count in [3, 3, 1, 1, 5, 5, 0, 0, 2, 2] {
            let colour = Color::from_rgba(0.2, count as f32 / 6., 0.4, 0.5);
            let before = renderer.wgpu_segments.constructed;
            renderer.reset(bounds);
            paint(&mut renderer, count, colour, Point::ORIGIN);
            let got = Headless::screenshot(&mut renderer, Size::new(24, 16), 1., Color::BLACK);
            let mut fresh = WgpuRenderer::new(
                renderer.store.new_window_renderer(),
                Arc::clone(&renderer.store),
                1.,
            );
            fresh.reset(bounds);
            paint(&mut fresh, count, colour, Point::ORIGIN);
            let expected = Headless::screenshot(&mut fresh, Size::new(24, 16), 1., Color::BLACK);
            assert_eq!(got, expected, "frame with {count} segments");
            if previous == Some(count) {
                assert_eq!(renderer.wgpu_segments.constructed, before);
            }
            previous = Some(count);
        }
        // Surplus segment renderers survive brief dips, then retire after
        // `SEGMENT_POOL_IDLE_FRAMES` consecutive idle frames.
        for _ in 0..SEGMENT_POOL_IDLE_FRAMES {
            renderer.reset(bounds);
            let _ = Headless::screenshot(&mut renderer, Size::new(24, 16), 1., Color::BLACK);
        }
        assert!(
            renderer.wgpu_segments.unused.is_empty(),
            "retire surplus renderers after hysteresis elapses"
        );
        // An abandoned frame must also release its old commands and scopes.
        renderer.reset(bounds);
        paint(&mut renderer, 4, Color::BLACK, Point::ORIGIN);
        renderer.reset(bounds);
        let empty = Headless::screenshot(&mut renderer, Size::new(24, 16), 1., Color::WHITE);
        assert_eq!(empty, vec![255; 24 * 16 * 4]);

        let mut reference = None;
        for grid in [(0, 0), (29, -11), (-17, 31), (0, 0)] {
            let cache = TextureCache::new();
            let recorded = renderer.record_in_grid(&cache, Size::new(24, 16), 1., grid, |nested| {
                paint(
                    nested,
                    4,
                    Color::from_rgba(0.2, 0.5, 0.4, 0.5),
                    Point::new(grid.0 as f32, grid.1 as f32),
                );
            });
            assert_eq!(recorded, Record::Fresh);
            let (_, bytes) = renderer
                .store
                .texture_bytes(cache.id())
                .expect("recorded texture");
            if let Some(reference) = &reference {
                assert_eq!(&bytes, reference, "recording grid {grid:?}");
            } else {
                reference = Some(bytes);
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn gpu_named_glass_uses_selected_source_and_real_prefix_before_later_iced_draws() {
        use iced::advanced::{clipboard, renderer};
        use iced::{Event, mouse, window};
        use iced_animate::filter::Filter;
        use iced_animate::widget::shape;
        use iced_test::runtime::user_interface::{Cache, UserInterface};
        let mut renderer = headless();
        let size = Size::new(1., 1.);
        let blue = |renderer: &mut crate::Renderer| {
            renderer.fill_quad(
                Quad {
                    bounds: Rectangle::with_size(size),
                    ..Quad::default()
                },
                Color::from_rgba8(0, 0, 255, 0.5),
            );
        };
        let source = TextureCache::new();
        let mut draw = |later: bool| {
            let scene = crate::stack![
                crate::Layer::with_cache(
                    source.clone(),
                    shape()
                        .width(1.)
                        .height(1.)
                        .fill(Color::from_rgb8(255, 0, 0))
                ),
                shape()
                    .width(1.)
                    .height(1.)
                    .fill(Color::from_rgb8(0, 255, 0)),
                crate::frosted(source.clone())
                    .radius(0.)
                    .filter(Filter::Brightness(1.))
                    .opacity(0.5)
                    .width(1.)
                    .height(1.),
            ];
            let mut ui: UserInterface<'_, (), iced::Theme, crate::Renderer> =
                UserInterface::build(scene, size, Cache::default(), &mut renderer);
            let _ = ui.update(
                &[Event::Window(window::Event::RedrawRequested(
                    iced::time::Instant::now(),
                ))],
                mouse::Cursor::Unavailable,
                &mut renderer,
                &mut clipboard::Null,
                &mut Vec::new(),
            );
            renderer.reset(Rectangle::with_size(size));
            ui.draw(
                &mut renderer,
                &iced::Theme::Light,
                &renderer::Style {
                    text_color: Color::BLACK,
                },
                mouse::Cursor::Unavailable,
            );
            let _ = ui.into_cache();
            if later {
                blue(&mut renderer);
            }
            Headless::screenshot(&mut renderer, Size::new(1, 1), 1., Color::WHITE)
        };
        assert_eq!(
            draw(false),
            [0, 255, 0, 255],
            "the initial source publication is transparent to the Reader"
        );
        let prefix = draw(false);
        let actual = draw(true);
        let expected = [188_u8, 188, 0, 255];
        for c in 0..4 {
            assert!(
                prefix[c].abs_diff(expected[c]) <= 1,
                "prefix={prefix:?}, expected={expected:?}"
            );
        }
        renderer.reset(Rectangle::with_size(size));
        blue(&mut renderer);
        let control = Headless::screenshot(
            &mut renderer,
            Size::new(1, 1),
            1.,
            Color::from_rgb8(prefix[0], prefix[1], prefix[2]),
        );
        for c in 0..4 {
            assert!(
                actual[c].abs_diff(control[c]) <= 1,
                "actual={actual:?}, control={control:?}"
            );
        }
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn semantic_segments_keep_source_versions_in_frames_and_recordings() {
        fn draw_case(renderer: &mut crate::Renderer) {
            let source = TextureCache::new();
            let unit = Rectangle::with_size(Size::new(1., 1.));
            for (x, colour) in [
                (0., Color::from_rgb8(255, 0, 0)),
                (1., Color::from_rgb8(0, 0, 255)),
            ] {
                source.invalidate();
                let _ = renderer.record(&source, Size::new(1, 1), 1., |r| {
                    r.fill_quad(
                        Quad {
                            bounds: unit,
                            ..Quad::default()
                        },
                        colour,
                    );
                });
                let extent = Rectangle::new(Point::new(x, 0.), Size::new(1., 1.));
                let plane =
                    crate::ContextPlane::new(source.clone(), extent, extent, Matrix3d::IDENTITY);
                renderer.draw_context(&[plane], Rectangle::with_size(Size::new(3., 1.)));
            }
            renderer.fill_quad(
                Quad {
                    bounds: Rectangle::new(Point::new(2., 0.), Size::new(1., 1.)),
                    ..Quad::default()
                },
                Color::from_rgb8(0, 255, 0),
            );
        }
        let mut renderer = headless();
        renderer.reset(Rectangle::with_size(Size::new(3., 1.)));
        draw_case(&mut renderer);
        let expected = [255, 0, 0, 255, 0, 0, 255, 255, 0, 255, 0, 255];
        assert_eq!(
            Headless::screenshot(&mut renderer, Size::new(3, 1), 1., Color::WHITE),
            expected
        );
        let nested = TextureCache::new();
        let _ = renderer.record(&nested, Size::new(3, 1), 1., draw_case);
        assert_eq!(
            crate::testing::texture_bytes(&renderer, nested.id())
                .unwrap()
                .1,
            expected
        );
    }

    #[test]
    #[ignore = "needs a GPU adapter"]
    fn semantic_segments_keep_background_paint_order_and_open_scopes() {
        let mut renderer = iced_test::futures::futures::executor::block_on(
            <crate::Renderer as Headless>::new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("GPU adapter");
        let white = TextureCache::new();
        let _ = renderer.record(&white, Size::new(1, 1), 1.0, |r| {
            r.fill_quad(
                Quad {
                    bounds: Rectangle::with_size(Size::new(1.0, 1.0)),
                    ..Quad::default()
                },
                Color::WHITE,
            );
        });
        let bounds = Rectangle::with_size(Size::new(4.0, 1.0));
        renderer.reset(bounds);
        renderer.fill_quad(
            Quad {
                bounds: Rectangle::with_size(Size::new(1.0, 1.0)),
                ..Quad::default()
            },
            Color::from_rgb8(255, 0, 0),
        );
        renderer.start_transformation(Transformation::translate(1.0, 0.0));
        renderer.start_layer(Rectangle::with_size(Size::new(3.0, 1.0)));
        let extent = Rectangle::with_size(Size::new(2.0, 1.0));
        let mut plane = crate::ContextPlane::new(white, extent, extent, Matrix3d::IDENTITY);
        plane.opacity = 0.5;
        renderer.draw_context(&[plane], Rectangle::with_size(Size::new(3.0, 1.0)));
        renderer.fill_quad(
            Quad {
                bounds: Rectangle::new(Point::new(1.0, 0.0), Size::new(1.0, 1.0)),
                ..Quad::default()
            },
            Color::from_rgb8(0, 0, 255),
        );
        renderer.end_layer();
        renderer.end_transformation();
        let bytes = Headless::screenshot(
            &mut renderer,
            Size::new(4, 1),
            1.0,
            Color::from_rgb8(0, 255, 0),
        );
        assert_eq!(
            bytes,
            [
                255, 0, 0, 255, 188, 255, 188, 255, 0, 0, 255, 255, 0, 255, 0, 255
            ]
        );
    }
}
