//! Deferred WGPU glass runs: capture immutable inputs at draw time, then
//! evaluate directly onto the target via the unified O(N) paint-order evaluator.
use super::{Affine, Rectangle, Size, WgpuCacheStore, WgpuRenderer, empty_reader};
use crate::context_gpu::FrozenSources;
use crate::glass_graph::{ResolveError, Tile, admit_run_with};
use iced_wgpu::wgpu;

#[derive(Clone)]
pub(super) struct DeferredGlass {
    run: crate::glass_graph::Run,
    to_device: Affine,
    shown: Rectangle,
    grid: [i32; 2],
    frozen: FrozenSources,
    named_keys: crate::glass_graph::gpu::named_cache::Keys,
}

impl WgpuRenderer {
    /// Resolves the pooled mip window of every minified named snapshot
    /// read in `run` (`NamedSource::mip`), over the device region the
    /// named backdrop draws, as the software path does at evaluation: the
    /// deferred GPU evaluation has no renderer to reduce mips with.
    fn resolve_named_mips(&mut self, run: &mut crate::glass_graph::Run, to_device: Affine) {
        let mut regions: std::collections::HashMap<crate::TextureCacheId, Tile> =
            std::collections::HashMap::new();
        let mut reads = Vec::new();
        for (index, element) in run.elements.iter().enumerate() {
            let Some(glass) = &element.plane.glass else {
                continue;
            };
            let crate::glass_graph::GlassBackdrop::Named(named) = &glass.backdrop else {
                continue;
            };
            if named.snapshot.is_none() {
                continue;
            }
            let Some(plan) = crate::effect::FrostPlan::resolve(&glass.frost, named.filter_scale)
            else {
                continue;
            };
            let Ok(pieces) =
                crate::glass_graph::reader_piece_regions(run, &[index], to_device, Some(&plan))
            else {
                continue;
            };
            for (_, region) in pieces {
                regions
                    .entry(glass.identity)
                    .and_modify(|union| *union = union.union(region))
                    .or_insert(region);
            }
            reads.push((index, glass.identity));
        }
        for (index, identity) in reads {
            let Some(&region) = regions.get(&identity) else {
                continue;
            };
            let Some(crate::glass_graph::GlassBackdrop::Named(named)) = run.elements[index]
                .plane
                .glass
                .as_ref()
                .map(|glass| &glass.backdrop)
            else {
                continue;
            };
            let Ok(plane) = crate::glass_graph::named_source_plane(named) else {
                continue;
            };
            let Some((mip, bounds)) = crate::glass_graph::eval::resolve_mip_window_for(
                self,
                &plane,
                to_device,
                named.size,
                region.to_rect(),
            ) else {
                continue;
            };
            if let Some(glass) = run.elements[index].plane.glass.as_mut()
                && let crate::glass_graph::GlassBackdrop::Named(named) = &mut glass.backdrop
            {
                named.mip = Some(crate::glass_graph::NamedMip {
                    cache: mip.cache,
                    size: mip.size,
                    bounds,
                    origin: mip.origin,
                    level_size: mip.level_size,
                });
            }
        }
    }

    pub(super) fn enqueue_gpu_glass(
        &mut self,
        mut run: crate::glass_graph::Run,
        to_device: Affine,
    ) {
        empty_reader::lower(&mut run);
        if run.elements.is_empty() {
            return;
        }
        let Some(shown) = self
            .shown_device()
            .and_then(|shown| to_device.map_bounds(run.clip)?.intersection(&shown))
        else {
            return;
        };
        self.resolve_named_mips(&mut run, to_device);
        crate::glass_graph::eval::resolve_plane_mips(
            self,
            run.elements.iter_mut().map(|element| &mut element.plane),
            to_device,
            shown,
            true,
            |renderer, id| renderer.store.read_view_and_size(id).map(|(_, size)| size),
        );
        let named_keys =
            crate::glass_graph::gpu::named_cache::Keys::new(&self.store, &run, to_device);
        let mut frozen = FrozenSources::default();
        for element in &run.elements {
            let mut caches = vec![element.plane.cache.clone()];
            if let Some(glass) = &element.plane.glass {
                caches.push(glass.source.clone());
                caches.extend(glass.picture.clone());
                if let Some(filter) = &glass.post_filter {
                    caches.push(filter.local_reader.cache.clone());
                    caches.extend(
                        filter
                            .local_pictures
                            .iter()
                            .map(|plane| plane.cache.clone()),
                    );
                    for part in &filter.parts {
                        if let Some(mask) = part.job.alpha_mask()
                            && let Some((view, size)) =
                                self.store.alpha_mask_stored(mask.handle.id())
                        {
                            frozen.capture_mask(mask.handle.id(), view, size);
                        }
                    }
                }
                if let crate::glass_graph::GlassBackdrop::Named(read) = &glass.backdrop {
                    caches.push(read.cache.clone());
                    caches.extend(read.mip.as_ref().map(|mip| mip.cache.clone()));
                    frozen.scales.insert(glass.source.id(), read.source_scale);
                } else if let crate::glass_graph::GlassBackdrop::Prepared(published)
                | crate::glass_graph::GlassBackdrop::NamedPrepared(published) =
                    &glass.backdrop
                {
                    caches.extend(
                        published
                            .picture
                            .parts
                            .iter()
                            .map(|part| part.cache.clone()),
                    );
                } else if let Some(scale) = self.store.glass_source_scale(glass.source.id()) {
                    frozen.scales.insert(glass.source.id(), scale);
                }
            }
            for cache in caches {
                if let Some((view, size)) = self.store.stored_view_and_size(cache.id()) {
                    frozen.capture(self.store.gpu(), cache.id(), &view, size);
                }
            }
        }
        self.seal_gpu_segment();
        self.wgpu_segments.push_glass(DeferredGlass {
            run,
            to_device,
            shown,
            grid: [self.core.grid.x as i32, self.core.grid.y as i32],
            frozen,
            named_keys,
        });
    }
}

impl DeferredGlass {
    /// Evaluates and draws the run directly over `target` via the unified O(N)
    /// paint-order evaluator.
    pub(super) fn render(
        &self,
        store: &std::sync::Arc<WgpuCacheStore>,
        cache: &mut crate::glass_graph::RunCache<crate::glass_graph::gpu::Picture>,
        frame: u64,
        target: &wgpu::TextureView,
        budget: &mut iced_animate::transform::scene::Budget,
    ) -> Result<(), ResolveError> {
        let _render_span = crate::timing::cpu_span("GPU DeferredGlass render total");
        let size = Size::new(target.texture().width(), target.texture().height());
        let whole = Tile::from_grid(self.grid, size)?;
        let output_region = Tile::from_shown(self.shown, whole).unwrap_or(Tile::new(0, 0, 0, 0));
        let budget_before = *budget;
        let _ = admit_run_with(&self.run, |elements| {
            *budget = budget_before;
            let candidate = match elements {
                std::borrow::Cow::Borrowed(_) => std::borrow::Cow::Borrowed(&self.run),
                std::borrow::Cow::Owned(elements) => {
                    std::borrow::Cow::Owned(crate::glass_graph::Run {
                        root: self.run.root.clone(),
                        elements: elements.clone(),
                        clip: self.run.clip,
                    })
                }
            };
            let prepared = crate::glass_graph::eval::prepare_paint_run(
                &candidate,
                self.to_device,
                whole,
                |id| self.frozen.scales.get(&id).copied(),
            )?;
            let mut backend = crate::glass_graph::gpu::GpuBackend::new(
                store,
                target,
                self.grid,
                output_region,
                &self.frozen,
                &self.named_keys,
                budget,
            )?;
            crate::glass_graph::eval::evaluate_paint_run(
                &mut backend,
                &candidate,
                &prepared,
                cache,
                frame,
                self.to_device,
            )
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glass_graph::{GlassBackdrop, GlassPlane, ReaderFailure, Run, RunElement, RunOp};
    use iced_animate::filter::FilterList;
    use iced_animate::transform::Matrix3d;
    use iced_core::Point;

    fn dummy_glass_element(
        root: crate::TextureCacheId,
        identity: crate::TextureCacheId,
    ) -> RunElement {
        let source = crate::TextureCache::new();
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(16.0, 16.0));
        let mut plane =
            crate::ContextPlane::new(source.clone(), bounds, bounds, Matrix3d::IDENTITY);
        plane.op = RunOp::Glass {
            opacity: 1.0,
            blend: iced_animate::compositing::BlendMode::Normal,
        };
        plane.glass = Some(GlassPlane {
            identity,
            root,
            backdrop: GlassBackdrop::Root,
            reader: Box::new(plane.clone()),
            source,
            picture: None,
            post_filter: None,
            picture_version: 0,
            publication: None,
            frost: crate::Frost {
                radius: 4.0,
                corners: iced_animate::Corners::ZERO,
                filter: FilterList::none(),
            },
            mirror: false,
            filtered: None,
        });
        RunElement { plane, block: 0 }
    }

    #[test]
    fn admitted_frame_propagates_unattributed_error_without_wiping_glass() {
        let root = crate::TextureCache::new();
        let id_a = crate::TextureCache::new().id();
        let id_b = crate::TextureCache::new().id();
        let run = Run {
            root: root.clone(),
            elements: vec![
                dummy_glass_element(root.id(), id_a),
                dummy_glass_element(root.id(), id_b),
            ],
            clip: Rectangle::new(Point::ORIGIN, Size::new(32.0, 32.0)),
        };
        let mut attempts = 0usize;
        let result: Result<Option<usize>, ResolveError> = admit_run_with(&run, |elements| {
            attempts += 1;
            assert_eq!(elements.len(), 2);
            Err(ReaderFailure {
                identity: None,
                error: ResolveError::InvalidFilter,
            })
        });
        assert_eq!(result, Err(ResolveError::InvalidFilter));
        assert_eq!(
            attempts, 1,
            "unattributed failure must not retry by wiping all glass"
        );
    }

    #[test]
    fn a_failing_pane_is_degraded_before_it_is_dropped() {
        use crate::glass_graph::GlassBackdrop;
        let root = crate::TextureCache::new();
        let id_a = crate::TextureCache::new().id();
        let id_b = crate::TextureCache::new().id();
        let run = Run {
            root: root.clone(),
            elements: vec![
                dummy_glass_element(root.id(), id_a),
                dummy_glass_element(root.id(), id_b),
            ],
            clip: Rectangle::new(Point::ORIGIN, Size::new(32.0, 32.0)),
        };
        let panes = |elements: &[RunElement]| {
            elements
                .iter()
                .filter_map(|e| {
                    let glass = e.plane.glass.as_ref()?;
                    Some((glass.identity, glass.backdrop == GlassBackdrop::Root))
                })
                .collect::<Vec<_>>()
        };
        // A fails only with its root backdrop: it is kept, drawn over a
        // transparent backdrop, and B is untouched.
        let degraded = admit_run_with(&run, |elements| {
            if panes(elements).contains(&(id_a, true)) {
                return Err(ResolveError::InvalidFilter.for_reader(id_a));
            }
            Ok(panes(elements))
        });
        assert_eq!(degraded, Ok(Some(vec![(id_a, false), (id_b, true)])));
        // A fails whatever its backdrop: only then is it left out.
        let dropped = admit_run_with(&run, |elements| {
            if panes(elements).iter().any(|&(id, _)| id == id_a) {
                return Err(ResolveError::InvalidFilter.for_reader(id_a));
            }
            Ok(panes(elements))
        });
        assert_eq!(dropped, Ok(Some(vec![(id_b, true)])));
    }

    /// T6 (wgpu): When a glass pane with an invalid `Frost` (NaN radius)
    /// degrades to `GlassBackdrop::NamedTransparent`, the GPU path must skip
    /// `FrostPlan::resolve` so its valid foreground content `P` still renders.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn named_transparent_skips_invalid_frost_and_preserves_foreground_p_wgpu() {
        use crate::glass_graph::{GlassBackdrop, GlassPlane, RunElement, RunOp};
        use crate::record::{InternalRenderer as _, TextureRenderer as _};
        use crate::renderer::WgpuRenderer;
        use crate::texture_cache::TextureCache;
        use iced_animate::filter::FilterList;
        use iced_animate::transform::Matrix3d;
        use iced_core::renderer::{self, Headless};
        use iced_core::{Color, Font, Pixels, Point, Rectangle, Size};

        let _permit = crate::gpu_permit::acquire();
        let mut renderer = iced_test::futures::futures::executor::block_on(
            WgpuRenderer::headless_new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("an adapter is available");
        let canvas = Rectangle::with_size(Size::new(40.0, 40.0));
        let phys = Size::new(40, 40);

        let solid_cache = |r: &mut WgpuRenderer, size: Size<u32>, color: Color| {
            let cache = crate::TextureCache::new();
            let _ = r.record(&cache, size, 1.0, |rec| {
                renderer::Renderer::fill_quad(
                    rec,
                    renderer::Quad {
                        bounds: Rectangle::with_size(Size::new(
                            size.width as f32,
                            size.height as f32,
                        )),
                        ..renderer::Quad::default()
                    },
                    color,
                );
            });
            cache
        };

        let solid_green = solid_cache(
            &mut renderer,
            Size::new(30, 30),
            Color::from_rgb(0.0, 1.0, 0.0),
        );
        let solid_red = solid_cache(
            &mut renderer,
            Size::new(30, 30),
            Color::from_rgb(1.0, 0.0, 0.0),
        );

        renderer::Renderer::reset(&mut renderer, canvas);
        renderer::Renderer::fill_quad(
            &mut renderer,
            renderer::Quad {
                bounds: canvas,
                ..renderer::Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );
        let root = renderer.core.root.id();
        let rect = Rectangle::new(Point::new(5.0, 5.0), Size::new(30.0, 30.0));
        let mut plane = crate::ContextPlane::new(solid_red.clone(), rect, rect, Matrix3d::IDENTITY);
        plane.op = RunOp::Glass {
            opacity: 1.0,
            blend: iced_animate::compositing::BlendMode::Normal,
        };
        plane.glass = Some(GlassPlane {
            identity: TextureCache::new().id(),
            root,
            backdrop: GlassBackdrop::Root,
            reader: Box::new(plane.clone()),
            source: solid_red,
            picture: Some(solid_green),
            post_filter: None,
            picture_version: 1,
            publication: None,
            frost: crate::Frost {
                radius: f32::NAN,
                corners: iced_animate::Corners::ZERO,
                filter: FilterList::none(),
            },
            mirror: false,
            filtered: None,
        });
        renderer.push_run_element(RunElement { plane, block: 0 }, canvas);

        let shot = Headless::screenshot(&mut renderer, phys, 1.0, Color::WHITE);
        let i = (20 * 40 + 20) * 4;
        let px = [shot[i], shot[i + 1], shot[i + 2], shot[i + 3]];
        assert!(
            px[0] < 10 && px[1] > 240 && px[2] < 10,
            "wgpu degraded pane with invalid frost must still render its green foreground P, got {px:?}"
        );
    }

    /// I2 (real GPU `wgpu`): `record_in_grid` on a cache already read by the
    /// open run, `draw_frosted`, and `draw_box_shadow` inside an active
    /// `begin_isolation()..end_isolation()` scope must NEVER wipe
    /// `isolation_stack` or prematurely flush queued isolated planes.
    #[test]
    #[ignore = "needs a GPU adapter"]
    #[allow(clippy::too_many_lines)]
    fn i2_mid_scope_record_frosted_and_shadow_preserve_isolation_wgpu() {
        use crate::record::{InternalRenderer as _, TextureRenderer as _};
        use crate::renderer::wgpu::WgpuRenderer;
        use iced_core::renderer::{self, Headless};
        use iced_core::{Color, Font, Pixels, Size, Vector};

        let _permit = crate::gpu_permit::acquire();
        let mut renderer = iced_test::futures::futures::executor::block_on(
            WgpuRenderer::headless_new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("an adapter is available");
        let canvas = Rectangle::with_size(Size::new(160.0, 60.0));
        let phys = Size::new(160, 60);

        let solid_cache = |r: &mut WgpuRenderer, size: Size<u32>, color: Color| {
            let cache = crate::TextureCache::new();
            let _ = r.record(&cache, size, 1.0, |rec| {
                renderer::Renderer::fill_quad(
                    rec,
                    renderer::Quad {
                        bounds: Rectangle::with_size(Size::new(
                            size.width as f32,
                            size.height as f32,
                        )),
                        ..renderer::Quad::default()
                    },
                    color,
                );
            });
            cache
        };

        let shared = solid_cache(
            &mut renderer,
            Size::new(20, 20),
            Color::from_rgb(0.0, 0.0, 1.0),
        );
        let solid_red = solid_cache(
            &mut renderer,
            Size::new(20, 20),
            Color::from_rgb(1.0, 0.0, 0.0),
        );
        let frost_src = solid_cache(
            &mut renderer,
            Size::new(160, 60),
            Color::from_rgb(0.0, 1.0, 1.0),
        );
        let shadow_cache = crate::shadow_paint::ShadowCache::default();
        let shadow_paint = crate::shadow_paint::ShadowPaint::new(
            iced_animate::shadow::BoxShadowList::from(iced_animate::shadow::BoxShadow::new(
                Vector::new(10.0, 0.0),
                Color::from_rgb(1.0, 1.0, 0.0),
            )),
            Rectangle::new(Point::new(70.0, 10.0), Size::new(20.0, 20.0)),
            crate::shadow_paint::ShadowMode::Outer,
        );

        renderer::Renderer::reset(&mut renderer, canvas);
        renderer.note_placed(
            &frost_src,
            canvas,
            iced_animate::transform::Transform::IDENTITY,
        );
        renderer::Renderer::fill_quad(
            &mut renderer,
            renderer::Quad {
                bounds: canvas,
                ..renderer::Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );

        renderer.begin_isolation();
        assert!(renderer.in_isolation());

        let r1 = Rectangle::new(Point::new(5.0, 10.0), Size::new(20.0, 20.0));
        renderer.draw_cached(
            &shared,
            r1,
            r1,
            canvas,
            crate::Composite::new(crate::FilterQuality::Bilinear),
        );
        shared.invalidate();
        let _ = renderer.record(&shared, Size::new(20, 20), 1.0, |r| {
            renderer::Renderer::fill_quad(
                r,
                renderer::Quad {
                    bounds: Rectangle::with_size(Size::new(20.0, 20.0)),
                    ..renderer::Quad::default()
                },
                Color::from_rgb(0.0, 1.0, 0.0),
            );
        });
        assert!(
            renderer.in_isolation(),
            "record_in_grid must preserve isolation_stack"
        );

        let r_frost = Rectangle::new(Point::new(35.0, 10.0), Size::new(20.0, 20.0));
        renderer.draw_frosted(
            &frost_src,
            r_frost,
            canvas,
            iced_animate::transform::Transform::IDENTITY,
            1.0,
            crate::Frost {
                radius: 2.0,
                corners: iced_animate::Corners::ZERO,
                filter: FilterList::none(),
            },
        );
        assert!(
            renderer.in_isolation(),
            "draw_frosted must preserve isolation_stack"
        );

        renderer.draw_box_shadow(&shadow_paint, &shadow_cache);
        assert!(
            renderer.in_isolation(),
            "draw_box_shadow must preserve isolation_stack"
        );

        let r_diff = Rectangle::new(Point::new(110.0, 10.0), Size::new(20.0, 20.0));
        renderer.draw_cached(
            &solid_red,
            r_diff,
            r_diff,
            canvas,
            crate::Composite::new(crate::FilterQuality::Bilinear)
                .blend(iced_animate::compositing::BlendMode::Difference),
        );
        renderer.end_isolation();
        assert!(!renderer.in_isolation());

        let shot = Headless::screenshot(&mut renderer, phys, 1.0, Color::BLACK);
        let px = |x: u32, y: u32| -> [u8; 4] {
            let i = (y as usize * 160 + x as usize) * 4;
            shot[i..i + 4].try_into().unwrap()
        };
        let px_blue = px(15, 20);
        let px_frost = px(45, 20);
        let px_shadow = px(95, 20);
        let px_diff = px(120, 20);
        assert!(
            px_blue[0] < 5 && px_blue[1] < 5 && px_blue[2] > 250,
            "wgpu frozen blue draw before mid-scope re-record must stay blue, got {px_blue:?}"
        );
        assert!(
            px_frost[0] < 5 && px_frost[1] > 250 && px_frost[2] > 250,
            "wgpu mid-scope draw_frosted must render cyan, got {px_frost:?}"
        );
        assert!(
            px_shadow[0] > 250 && px_shadow[1] > 250 && px_shadow[2] < 5,
            "wgpu mid-scope draw_box_shadow must render yellow shadow, got {px_shadow:?}"
        );
        assert!(
            px_diff[0] > 250 && px_diff[1] < 5 && px_diff[2] < 5,
            "wgpu Difference after mid-scope record/frosted/shadow must remain isolated -> red, not black: got {px_diff:?}"
        );
    }

    /// I4 (real GPU `wgpu`): invalidating and re-recording a `draw_frosted`
    /// source cache mid-isolation must freeze `GlassBackdrop::Named(named).cache`
    /// so the frosted pane renders the pre-overwrite cyan pixels, not green.
    #[test]
    #[ignore = "needs a GPU adapter"]
    fn i4_mid_scope_rerecord_frosted_source_preserves_frozen_backdrop_wgpu() {
        use crate::record::{InternalRenderer as _, TextureRenderer as _};
        use crate::renderer::wgpu::WgpuRenderer;
        use iced_core::renderer::{self, Headless};
        use iced_core::{Color, Font, Pixels, Size};

        let _permit = crate::gpu_permit::acquire();
        let mut renderer = iced_test::futures::futures::executor::block_on(
            WgpuRenderer::headless_new(Font::DEFAULT, Pixels(16.0), Some("wgpu")),
        )
        .expect("an adapter is available");
        let canvas = Rectangle::with_size(Size::new(100.0, 60.0));
        let phys = Size::new(100, 60);

        let frost_src = crate::TextureCache::new();
        let _ = renderer.record(&frost_src, Size::new(100, 60), 1.0, |r| {
            renderer::Renderer::fill_quad(
                r,
                renderer::Quad {
                    bounds: canvas,
                    ..renderer::Quad::default()
                },
                Color::from_rgb(0.0, 1.0, 1.0),
            );
        });

        renderer::Renderer::reset(&mut renderer, canvas);
        renderer.note_placed(
            &frost_src,
            canvas,
            iced_animate::transform::Transform::IDENTITY,
        );
        renderer::Renderer::fill_quad(
            &mut renderer,
            renderer::Quad {
                bounds: canvas,
                ..renderer::Quad::default()
            },
            Color::from_rgb(1.0, 0.0, 0.0),
        );

        renderer.begin_isolation();
        let pane = Rectangle::new(Point::new(20.0, 10.0), Size::new(40.0, 40.0));
        renderer.draw_frosted(
            &frost_src,
            pane,
            canvas,
            iced_animate::transform::Transform::IDENTITY,
            1.0,
            crate::Frost {
                radius: 2.0,
                corners: iced_animate::Corners::ZERO,
                filter: FilterList::none(),
            },
        );
        frost_src.invalidate();
        let _ = renderer.record(&frost_src, Size::new(100, 60), 1.0, |r| {
            renderer::Renderer::fill_quad(
                r,
                renderer::Quad {
                    bounds: canvas,
                    ..renderer::Quad::default()
                },
                Color::from_rgb(0.0, 1.0, 0.0),
            );
        });
        assert!(
            renderer.in_isolation(),
            "wgpu re-recording frost_src mid-isolation must preserve isolation_stack"
        );
        renderer.end_isolation();

        let shot = Headless::screenshot(&mut renderer, phys, 1.0, Color::BLACK);
        let i = (30 * 100 + 40) * 4;
        let px = [shot[i], shot[i + 1], shot[i + 2], shot[i + 3]];
        assert!(
            px[0] < 5 && px[1] > 250 && px[2] > 250,
            "wgpu frosted pane must render frozen cyan, NOT overwritten green: got {px:?}"
        );
    }
}
