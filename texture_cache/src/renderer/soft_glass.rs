//! Software glass evaluation and composition-run rasterisation.

use std::sync::Arc;

use iced_animate::transform::Affine;
use iced_core::renderer::{self, Headless};
use iced_core::{Color, Point, Rectangle, Size, Vector, image};

use crate::texture_cache::TextureCache;

use super::FrameEnd as _;
use super::placement::grid_of;
use super::tiny_skia::TinySkiaRenderer;

impl TinySkiaRenderer {
    /// Freezes every texture sampled after a software run's ordering point.
    /// A cache handle may be re-recorded before presentation; a deferred
    /// run must retain the exact version it accepted, and an unavailable
    /// sample is an explicit render failure rather than transparent black.
    /// Failures on a glass pane are attributed to its `identity` so
    /// [`crate::glass_graph::admit_run_with`] degrades or drops only that pane.
    fn freeze_run_sources(
        &self,
        elements: &mut [crate::glass_graph::RunElement],
    ) -> Result<(), crate::glass_graph::ReaderFailure> {
        use crate::glass_graph::{GlassBackdrop, ReaderFailure, ResolveError, Tile};

        fn one(
            store: &crate::record::TinySkiaCacheStore,
            frozen: &mut std::collections::HashMap<crate::TextureCacheId, TextureCache>,
            cache: &TextureCache,
            identity: Option<crate::TextureCacheId>,
        ) -> Result<TextureCache, ReaderFailure> {
            if let Some(cache) = frozen.get(&cache.id()) {
                return Ok(cache.clone());
            }
            let Some(retained) = store.freeze_texture(cache) else {
                let error = ResolveError::InvalidPicture {
                    region: Tile::new(0, 0, 0, 0),
                    bytes: 0,
                };
                return Err(match identity {
                    Some(id) => error.for_reader(id),
                    None => error.into(),
                });
            };
            frozen.insert(cache.id(), retained.clone());
            Ok(retained)
        }

        let mut frozen = std::collections::HashMap::new();
        for element in elements {
            let glass_identity = element.plane.glass.as_ref().map(|glass| glass.identity);
            // When a pane has degraded to `NamedTransparent`, its backdrop
            // samples transparent black directly and only its own `picture` P
            // (or `post_filter`) is read; skip freezing its reader/plane handle.
            let degraded = element
                .plane
                .glass
                .as_ref()
                .is_some_and(|glass| matches!(glass.backdrop, GlassBackdrop::NamedTransparent));
            if !degraded {
                element.plane.cache = one(
                    &self.store,
                    &mut frozen,
                    &element.plane.cache,
                    glass_identity,
                )?;
            }
            let Some(glass) = element.plane.glass.as_mut() else {
                continue;
            };
            let identity = Some(glass.identity);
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
            if !empty_reader && !degraded {
                glass.reader.cache = one(&self.store, &mut frozen, &glass.reader.cache, identity)?;
            }
            // Prepared backdrops sample their immutable published windows,
            // not the compatibility source handle carried by the plane. A
            // first-frame unavailable named source samples no texture, so
            // a multipart surface needs no aggregate store for this handle.
            // Named and Root backdrops still depend on their selected source.
            if !matches!(
                glass.backdrop,
                GlassBackdrop::Prepared(_)
                    | GlassBackdrop::NamedPrepared(_)
                    | GlassBackdrop::NamedTransparent
            ) {
                glass.source = one(&self.store, &mut frozen, &glass.source, identity)?;
            }
            if let Some(picture) = &mut glass.picture {
                *picture = one(&self.store, &mut frozen, picture, identity)?;
                if degraded {
                    element.plane.cache = picture.clone();
                }
            }
            if let Some(filter) = glass.post_filter.as_mut() {
                let filter = Arc::make_mut(filter);
                if !degraded {
                    filter.local_reader.cache = one(
                        &self.store,
                        &mut frozen,
                        &filter.local_reader.cache,
                        identity,
                    )?;
                }
                for plane in &mut filter.local_pictures {
                    plane.cache = one(&self.store, &mut frozen, &plane.cache, identity)?;
                }
            }
            match &mut glass.backdrop {
                GlassBackdrop::Named(named) => {
                    named.cache = one(&self.store, &mut frozen, &named.cache, identity)?;
                }
                GlassBackdrop::Prepared(published) | GlassBackdrop::NamedPrepared(published) => {
                    for part in &mut published.picture.parts {
                        part.cache = one(&self.store, &mut frozen, &part.cache, identity)?;
                    }
                }
                GlassBackdrop::NamedTransparent | GlassBackdrop::Root => {}
            }
        }
        Ok(())
    }

    pub(super) fn reset_segments(&mut self) {
        let discarded = !self.soft_segments.is_empty();
        self.soft_segments.reset();
        if discarded {
            // A rejected frame drops its deferred source copies on redraw.
            self.store.retire_frozen();
        }
    }

    /// Resolves held software runs only after the real initial destination
    /// is known, then captures the complete frame through stock iced.
    pub(super) fn capture_backend(
        &mut self,
        physical: Size<u32>,
        scale_factor: f32,
        background: Color,
    ) -> Vec<u8> {
        if physical.width == 0 || physical.height == 0 {
            self.soft_segments.reset();
            self.store.retire_frozen();
            return Vec::new();
        }
        self.finish_soft_segments(physical, scale_factor, background);
        Headless::screenshot(&mut self.inner, physical, scale_factor, background)
    }

    fn resolve_soft_segment(
        &mut self,
        token: u64,
        prefix: &[u8],
        physical: Size<u32>,
        scale_factor: f32,
        released_deferred: &mut bool,
    ) -> Vec<crate::tape::SegmentImage> {
        use crate::glass_graph::{Tile, eval, soft};

        let Some(deferred) = self.soft_segments.take(token) else {
            log::error!("software composition segment {token} has no retained run payload");
            return Vec::new();
        };
        *released_deferred = true;
        let Ok(target) = Tile::from_grid([deferred.grid.0, deferred.grid.1], physical) else {
            log::error!("software composition segment {token} lies outside the target lattice");
            return Vec::new();
        };

        let frame = self.soft_segments.frame();
        let mut cache = std::mem::take(&mut self.soft_segments.cache);
        let budget_before = self.core.order_budget();
        let admitted = crate::glass_graph::admit_run_with(&deferred.run, |elements| {
            self.core.set_order_budget(budget_before);
            let candidate = crate::glass_graph::Run {
                root: deferred.run.root.clone(),
                elements: elements.to_vec(),
                clip: deferred.run.clip,
            };
            let prepared =
                eval::prepare_paint_run(&candidate, deferred.to_device, target, |source| {
                    self.store.glass_source_scale(source)
                })?;
            let mut backend = soft::SoftBackend::new(
                Arc::clone(&self.store),
                Arc::clone(&self.core.order_budget),
                self,
                prefix,
                physical,
                deferred.grid,
                candidate.clip,
                deferred.to_device,
            )?;
            eval::evaluate_paint_run(
                &mut backend,
                &candidate,
                &prepared,
                &mut cache,
                frame,
                deferred.to_device,
            )?;
            Ok(backend.into_rgba8())
        });
        self.soft_segments.cache = cache;

        let rgba = match admitted {
            Ok(Some(Some(rgba))) => rgba,
            Ok(Some(None) | None) => return Vec::new(),
            Err(error) => {
                log::error!("deferred software composition run not drawn: {error}");
                return Vec::new();
            }
        };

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

    /// Resolves the held software runs at the tape's ordering boundaries,
    /// each against the actual target prefix.
    pub(crate) fn finish_soft_segments(
        &mut self,
        physical: Size<u32>,
        scale_factor: f32,
        background: Color,
    ) {
        let mut released_deferred = false;
        if self.soft_segments.is_empty() {
            self.inner.end_frame(scale_factor);
        } else {
            let mut inner = std::mem::take(&mut self.inner);
            inner.end_frame_resolving(physical, scale_factor, background, |token, prefix| {
                self.resolve_soft_segment(
                    token,
                    prefix,
                    physical,
                    scale_factor,
                    &mut released_deferred,
                )
            });
            self.inner = inner;
        }
        // Every software presentation, screenshot and nested recording ends
        // here, including frames without a glass segment. Dead pane owners
        // must not leave their cache entries waiting for another reader.
        let frame = self.soft_segments.frame();
        let _ = self.soft_segments.cache.finish(frame);
        if released_deferred {
            self.store.retire_frozen();
        }
        debug_assert!(
            self.soft_segments.is_empty(),
            "every deferred software run has an ordering marker"
        );
    }

    /// [`crate::TextureRenderer::draw_context`] on the CPU, and the store of a
    /// composition run (`flush_run`).
    pub(super) fn draw_context_soft(&mut self, planes: &[crate::ContextPlane], clip: Rectangle) {
        if !self.core.draws() || !crate::geometry::is_finite(clip) || !self.core.bounded() {
            return;
        }
        let current = self.core.transformations.current();
        let to_device = Affine::with_scale(self.core.scale_factor, self.core.scale_factor)
            * Affine::from(current);
        // Only what the target shows is rasterised: see `bounded`.
        let Some(shown) = self
            .core
            .shown_device()
            .and_then(|shown| to_device.map_bounds(clip)?.intersection(&shown))
        else {
            return;
        };
        let mut owned_planes;
        let planes = if planes.iter().any(|p| p.snapshot.is_some()) {
            owned_planes = planes.to_vec();
            crate::glass_graph::eval::resolve_plane_mips(
                self,
                &mut owned_planes,
                to_device,
                shown,
                false,
                |renderer, id| renderer.store.texture_size(id),
            );
            &owned_planes
        } else {
            planes
        };
        let mut budget = self.core.order_budget();
        let prepared =
            crate::context::prepare_with_options(planes, to_device, shown, None, None, &mut budget);
        self.core.set_order_budget(budget);
        let Some(prepared) = prepared else {
            return;
        };
        let raster = prepared.device;
        let size = Size::new(raster.width as u32, raster.height as u32);

        // Back into the current space. A run may span more than one
        // software texture (an oversized cached layer is itself drawn in
        // tiles), but it remains one exact per-pixel operation: stream its
        // output in whole-device-pixel rectangles, with the complete run's
        // partition present for every rectangle. This is an allocation
        // partition, never a run boundary or an evaluation cap.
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
            0.25_f32.copysign(raster.x - self.core.grid.x),
            0.25_f32.copysign(raster.y - self.core.grid.y),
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
                let Some(drawn) = back.map_bounds(device) else {
                    return;
                };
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

    /// Stores the open run, if any, as one evaluation.
    pub(super) fn flush_run(&mut self) {
        // Stored under the layers and transformations opened since but not
        // yet handed to the backend (`before_openings`).
        self.before_openings(|renderer| {
            if let Some(mut run) = renderer.core.run.take(
                Affine::from(renderer.core.transformations.current()),
                renderer.core.root.clone(),
            ) {
                // Its elements were accepted while drawing; a boundary met
                // inside a scope that draws nothing (a measuring walk, say)
                // still stores them (otherwise the source would
                // vanish).
                renderer.core.primitives.push(true);
                let to_device =
                    Affine::with_scale(renderer.core.scale_factor, renderer.core.scale_factor)
                        * Affine::from(renderer.core.transformations.current());
                // Every composition run folds over the actual destination
                // at its ordering boundary. Rendering an ordinary run over
                // transparent and SourceOver-inserting it later would add a
                // store and an extra rounding, just as it would for
                // glass. Freeze all accepted source versions now, before
                // frame cleanup or a same-handle re-record can mutate them.
                if run.has_glass() {
                    super::empty_reader::lower(&mut run);
                    if run.elements.is_empty() {
                        let _ = renderer.core.primitives.pop();
                        return;
                    }
                }
                if run.has_glass() {
                    renderer.store.mark_reader();
                } else if !run.needs_deferred() {
                    if let Some(planes) = run.planes() {
                        renderer.draw_context_soft(&planes, run.clip);
                    }
                    let _ = renderer.core.primitives.pop();
                    return;
                }
                if let Some(shown) = renderer
                    .core
                    .shown_device()
                    .and_then(|shown| to_device.map_bounds(run.clip)?.intersection(&shown))
                {
                    crate::glass_graph::eval::resolve_plane_mips(
                        renderer,
                        run.elements.iter_mut().map(|e| &mut e.plane),
                        to_device,
                        shown,
                        false,
                        |r, id| r.store.texture_size(id),
                    );
                }
                let clip = run.clip;
                let frozen_elements = match crate::glass_graph::admit_run_with(&run, |elements| {
                    let mut candidate = elements.to_vec();
                    renderer.freeze_run_sources(&mut candidate)?;
                    Ok(candidate)
                }) {
                    Ok(Some(elements)) => elements,
                    Ok(None) => {
                        let _ = renderer.core.primitives.pop();
                        return;
                    }
                    Err(error) => {
                        log::error!(
                            "deferred software composition source is unavailable at its \
                             ordering boundary ({error}); skipping run"
                        );
                        let _ = renderer.core.primitives.pop();
                        return;
                    }
                };
                run.elements = frozen_elements;
                if !run.needs_deferred() {
                    if let Some(planes) = run.planes() {
                        renderer.draw_context_soft(&planes, run.clip);
                    }
                    let _ = renderer.core.primitives.pop();
                    return;
                }
                let token =
                    renderer
                        .soft_segments
                        .push(run, to_device, grid_of(renderer.core.grid));
                renderer::Renderer::with_layer(renderer, clip, |renderer| {
                    renderer.drawing().defer_segment(token);
                });
                let _ = renderer.core.primitives.pop();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glass_graph::{GlassBackdrop, GlassPlane, RunElement, RunOp};
    use crate::record::{InternalRenderer as _, TextureRenderer as _};
    use iced_animate::filter::FilterList;
    use iced_animate::transform::Matrix3d;
    use iced_core::{Degrees, Font, Pixels};

    fn solid_cache(
        renderer: &mut TinySkiaRenderer,
        size: Size<u32>,
        colour: Color,
    ) -> TextureCache {
        let cache = TextureCache::new();
        let _ = renderer.record(&cache, size, 1.0, |r| {
            renderer::Renderer::fill_quad(
                r,
                renderer::Quad {
                    bounds: Rectangle::with_size(Size::new(size.width as f32, size.height as f32)),
                    ..renderer::Quad::default()
                },
                colour,
            );
        });
        cache
    }

    fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let i = (y as usize * width as usize + x as usize) * 4;
        rgba[i..i + 4].try_into().unwrap()
    }

    /// Issue #4: On `tiny-skia`, a failing glass pane must degrade or drop ONLY
    /// itself while preserving sibling glass panes and ordinary planes in the
    /// same composition run (both at resolve time and at freeze time).
    #[test]
    #[allow(clippy::too_many_lines)]
    fn failing_glass_pane_on_tiny_skia_preserves_siblings_and_ordinary_planes() {
        let mut renderer = TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.0));
        let canvas = Rectangle::with_size(Size::new(90.0, 30.0));
        let phys = Size::new(90, 30);

        let solid_blue = solid_cache(
            &mut renderer,
            Size::new(30, 30),
            Color::from_rgb(0.0, 0.0, 1.0),
        );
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

        // Case 1: Resolve-time failure (pane A has NaN blur radius -> InvalidFilter)
        // alongside healthy sibling glass pane B (blurred over red background)
        // and ordinary blue plane C.
        {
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

            // Pane A at x = 0..30: invalid NaN radius (fails on resolve).
            let bad_id = TextureCache::new().id();
            let rect_a = Rectangle::new(Point::new(0.0, 0.0), Size::new(30.0, 30.0));
            let mut plane_a =
                crate::ContextPlane::new(solid_red.clone(), rect_a, rect_a, Matrix3d::IDENTITY);
            plane_a.op = RunOp::Glass {
                opacity: 1.0,
                blend: iced_animate::compositing::BlendMode::Normal,
            };
            plane_a.glass = Some(GlassPlane {
                identity: bad_id,
                root,
                backdrop: GlassBackdrop::Root,
                reader: Box::new(plane_a.clone()),
                source: solid_red.clone(),
                picture: None,
                post_filter: None,
                picture_version: 0,
                publication: None,
                frost: crate::Frost {
                    radius: f32::NAN,
                    corners: iced_animate::Corners::ZERO,
                    filter: FilterList::none(),
                },
                mirror: false,
                filtered: None,
            });
            renderer.push_run_element(
                RunElement {
                    plane: plane_a,
                    block: 0,
                },
                canvas,
            );

            // Pane B at x = 30..60: healthy glass pane over red prefix with
            // invert(1.0) so its filtered output turns red -> cyan [0, 255, 255].
            let good_id = TextureCache::new().id();
            let rect_b = Rectangle::new(Point::new(30.0, 0.0), Size::new(30.0, 30.0));
            let mut plane_b =
                crate::ContextPlane::new(solid_red.clone(), rect_b, rect_b, Matrix3d::IDENTITY);
            plane_b.op = RunOp::Glass {
                opacity: 1.0,
                blend: iced_animate::compositing::BlendMode::Normal,
            };
            plane_b.glass = Some(GlassPlane {
                identity: good_id,
                root,
                backdrop: GlassBackdrop::Root,
                reader: Box::new(plane_b.clone()),
                source: solid_red.clone(),
                picture: None,
                post_filter: None,
                picture_version: 0,
                publication: None,
                frost: crate::Frost {
                    radius: 0.0,
                    corners: iced_animate::Corners::ZERO,
                    filter: FilterList::new([iced_animate::filter::Filter::Invert(1.0)]),
                },
                mirror: false,
                filtered: None,
            });
            renderer.push_run_element(
                RunElement {
                    plane: plane_b,
                    block: 0,
                },
                canvas,
            );

            // Ordinary plane C at x = 60..90: solid blue.
            let rect_c = Rectangle::new(Point::new(60.0, 0.0), Size::new(30.0, 30.0));
            let plane_c =
                crate::ContextPlane::new(solid_blue.clone(), rect_c, rect_c, Matrix3d::IDENTITY);
            renderer.push_run_element(
                RunElement {
                    plane: plane_c,
                    block: 0,
                },
                canvas,
            );

            let shot = Headless::screenshot(&mut renderer, phys, 1.0, Color::WHITE);
            let px_b = pixel_at(&shot, 90, 45, 15);
            let px_c = pixel_at(&shot, 90, 75, 15);
            assert!(
                px_b[0] < 10 && px_b[1] > 240 && px_b[2] > 240,
                "sibling glass pane B must still render cyan (inverted red), got {px_b:?}"
            );
            assert!(
                px_c[0] < 10 && px_c[1] < 10 && px_c[2] > 240,
                "ordinary sibling plane C must still render blue, got {px_c:?}"
            );
        }

        // Case 2: Freeze-time failure (pane A has an unrecorded missing backdrop
        // source handle, but a valid own `picture` P = solid_green) alongside
        // sibling glass pane B and ordinary plane C. Pane A must degrade to
        // NamedTransparent so its own green P STILL draws, and B & C draw too!
        {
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

            let missing_source = TextureCache::new(); // never recorded in store!
            let bad_id = TextureCache::new().id();
            let rect_a = Rectangle::new(Point::new(0.0, 0.0), Size::new(30.0, 30.0));
            let mut plane_a = crate::ContextPlane::new(
                missing_source.clone(),
                rect_a,
                rect_a,
                Matrix3d::IDENTITY,
            );
            plane_a.op = RunOp::Glass {
                opacity: 1.0,
                blend: iced_animate::compositing::BlendMode::Normal,
            };
            plane_a.glass = Some(GlassPlane {
                identity: bad_id,
                root,
                backdrop: GlassBackdrop::Root,
                reader: Box::new(plane_a.clone()),
                source: missing_source,
                picture: Some(solid_green.clone()),
                post_filter: None,
                picture_version: 1,
                publication: None,
                frost: crate::Frost {
                    radius: 2.0,
                    corners: iced_animate::Corners::ZERO,
                    filter: FilterList::none(),
                },
                mirror: false,
                filtered: None,
            });
            renderer.push_run_element(
                RunElement {
                    plane: plane_a,
                    block: 0,
                },
                canvas,
            );

            let good_id = TextureCache::new().id();
            let rect_b = Rectangle::new(Point::new(30.0, 0.0), Size::new(30.0, 30.0));
            let mut plane_b =
                crate::ContextPlane::new(solid_red.clone(), rect_b, rect_b, Matrix3d::IDENTITY);
            plane_b.op = RunOp::Glass {
                opacity: 1.0,
                blend: iced_animate::compositing::BlendMode::Normal,
            };
            plane_b.glass = Some(GlassPlane {
                identity: good_id,
                root,
                backdrop: GlassBackdrop::Root,
                reader: Box::new(plane_b.clone()),
                source: solid_red.clone(),
                picture: None,
                post_filter: None,
                picture_version: 0,
                publication: None,
                frost: crate::Frost {
                    radius: 0.0,
                    corners: iced_animate::Corners::ZERO,
                    filter: FilterList::new([iced_animate::filter::Filter::Invert(1.0)]),
                },
                mirror: false,
                filtered: None,
            });
            renderer.push_run_element(
                RunElement {
                    plane: plane_b,
                    block: 0,
                },
                canvas,
            );

            let rect_c = Rectangle::new(Point::new(60.0, 0.0), Size::new(30.0, 30.0));
            let plane_c =
                crate::ContextPlane::new(solid_blue.clone(), rect_c, rect_c, Matrix3d::IDENTITY);
            renderer.push_run_element(
                RunElement {
                    plane: plane_c,
                    block: 0,
                },
                canvas,
            );

            let shot = Headless::screenshot(&mut renderer, phys, 1.0, Color::WHITE);
            let px_a = pixel_at(&shot, 90, 15, 15);
            let px_b = pixel_at(&shot, 90, 45, 15);
            let px_c = pixel_at(&shot, 90, 75, 15);
            assert!(
                px_a[0] < 10 && px_a[1] > 240 && px_a[2] < 10,
                "degraded pane A must still render its own green content P, got {px_a:?}"
            );
            assert!(
                px_b[0] < 10 && px_b[1] > 240 && px_b[2] > 240,
                "sibling glass pane B must still render cyan, got {px_b:?}"
            );
            assert!(
                px_c[0] < 10 && px_c[1] < 10 && px_c[2] > 240,
                "ordinary sibling plane C must still render blue, got {px_c:?}"
            );
        }
    }

    /// Issue #6: Two separate `preserve-3d` contexts drawn in the SAME frame
    /// share one `scene::Budget` (spending budget in context 1 reduces what
    /// remains for context 2), and `reset` for the next frame restores the
    /// full budget; `LastContext` hit-testing matches the drawn ordering.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn two_3d_contexts_in_same_frame_share_order_budget_and_reset_next_frame() {
        let mut renderer = TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.0));
        let canvas = Rectangle::with_size(Size::new(200.0, 100.0));
        let phys = Size::new(200, 100);
        let red = solid_cache(
            &mut renderer,
            Size::new(100, 100),
            Color::from_rgb(1.0, 0.0, 0.0),
        );
        let blue = solid_cache(
            &mut renderer,
            Size::new(100, 100),
            Color::from_rgb(0.0, 0.0, 1.0),
        );
        let rect = Rectangle::new(Point::ORIGIN, Size::new(100.0, 100.0));
        let around = |cx: f32, deg: f32| {
            Matrix3d::with_translation(cx, 50.0, 0.0)
                * Matrix3d::with_rotation_y(Degrees(deg))
                * Matrix3d::with_translation(-50.0, -50.0, 0.0)
        };

        // Frame 1: lower the frame's ordering budget to 3 pieces (2 planes +
        // 1 split) so Context 1 consumes the entire frame budget, leaving 0 for
        // Context 2.
        renderer::Renderer::reset(&mut renderer, canvas);
        renderer
            .core
            .set_order_budget(iced_animate::transform::scene::Budget::new(3));

        // Context 1 at x = 0..100: splits once (consumes 1 piece of budget).
        let ctx1 = [
            crate::ContextPlane::new(red.clone(), rect, rect, around(50.0, 45.0)),
            crate::ContextPlane::new(blue.clone(), rect, rect, around(50.0, -45.0)),
        ];
        renderer.draw_context(&ctx1, canvas);
        renderer.flush_run();

        // Context 2 at x = 100..200: same crossing pair with a wired BudgetSlot.
        let slot2 = crate::context::BudgetSlot::default();
        let mut p2_a = crate::ContextPlane::new(red.clone(), rect, rect, around(150.0, 45.0));
        let mut p2_b = crate::ContextPlane::new(blue.clone(), rect, rect, around(150.0, -45.0));
        p2_a.budget_slot = Some(slot2.clone());
        p2_b.budget_slot = Some(slot2.clone());
        let ctx2 = [p2_a, p2_b];
        let mut last2 = crate::context::LastContext::default();
        let hit_planes = vec![
            crate::context::HitPlane::from_context_plane(red.id(), &ctx2[0]),
            crate::context::HitPlane::from_context_plane(blue.id(), &ctx2[1]),
        ];
        last2.update_hit_planes(
            1.0,
            hit_planes,
            std::collections::HashMap::new(),
            Some(slot2),
        );
        renderer.draw_context(&ctx2, canvas);

        let frame1 = Headless::screenshot(&mut renderer, phys, 1.0, Color::WHITE);
        // Context 1 split cleanly (different colours on left vs right of x = 50).
        let c1_left = pixel_at(&frame1, 200, 30, 50);
        let c1_right = pixel_at(&frame1, 200, 70, 50);
        assert_ne!(
            c1_left[0] > 200,
            c1_right[0] > 200,
            "context 1 must split within the frame budget: left={c1_left:?} right={c1_right:?}"
        );
        // Context 2 exhausted the shared frame budget -> drawn unsplit in paint
        // order (blue over all of red on both sides of x = 150).
        let c2_left = pixel_at(&frame1, 200, 130, 50);
        let c2_right = pixel_at(&frame1, 200, 170, 50);
        assert!(
            c2_left[2] > 200 && c2_left[0] < 20 && c2_right[2] > 200 && c2_right[0] < 20,
            "context 2 must reflect exhausted frame budget (blue on both halves): left={c2_left:?} right={c2_right:?}"
        );
        assert_eq!(
            last2.hit(Point::new(130.0, 50.0)).map(|(id, _)| id),
            Some(blue.id())
        );
        assert_eq!(
            last2.hit(Point::new(170.0, 50.0)).map(|(id, _)| id),
            Some(blue.id())
        );

        // Frame 2: reset restores the full default budget -> Context 2 splits!
        renderer::Renderer::reset(&mut renderer, canvas);
        let slot2_f2 = crate::context::BudgetSlot::default();
        let mut p2_a_f2 = crate::ContextPlane::new(red.clone(), rect, rect, around(150.0, 45.0));
        let mut p2_b_f2 = crate::ContextPlane::new(blue.clone(), rect, rect, around(150.0, -45.0));
        p2_a_f2.budget_slot = Some(slot2_f2.clone());
        p2_b_f2.budget_slot = Some(slot2_f2.clone());
        let ctx2_f2 = [p2_a_f2, p2_b_f2];
        let mut last2_f2 = crate::context::LastContext::default();
        let hit_planes_f2 = vec![
            crate::context::HitPlane::from_context_plane(red.id(), &ctx2_f2[0]),
            crate::context::HitPlane::from_context_plane(blue.id(), &ctx2_f2[1]),
        ];
        last2_f2.update_hit_planes(
            1.0,
            hit_planes_f2,
            std::collections::HashMap::new(),
            Some(slot2_f2),
        );
        renderer.draw_context(&ctx2_f2, canvas);

        let frame2 = Headless::screenshot(&mut renderer, phys, 1.0, Color::WHITE);
        let f2_left = pixel_at(&frame2, 200, 130, 50);
        let f2_right = pixel_at(&frame2, 200, 170, 50);
        assert_ne!(
            f2_left[0] > 200,
            f2_right[0] > 200,
            "next frame must restore budget so context 2 splits: left={f2_left:?} right={f2_right:?}"
        );
        let h_left = last2_f2.hit(Point::new(130.0, 50.0)).expect("hit left").0;
        let h_right = last2_f2.hit(Point::new(170.0, 50.0)).expect("hit right").0;
        assert_ne!(
            h_left, h_right,
            "next frame hit-testing must match split order"
        );
    }

    /// T4: `resolve_soft_segment` / `evaluate_paint_run` must not run a
    /// throwaway `prepare_with_options` that prematurely locks `BudgetSlot` or
    /// double-spends `order_budget`.
    #[test]
    fn evaluate_glass_plan_soft_does_not_lock_budget_slot_or_double_spend() {
        use iced_animate::transform::scene::Budget;

        let mut renderer = TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.0));
        let canvas = Rectangle::with_size(Size::new(100.0, 100.0));
        let phys = Size::new(100, 100);
        let red = solid_cache(
            &mut renderer,
            Size::new(40, 40),
            Color::from_rgb(1.0, 0.0, 0.0),
        );
        let blue = solid_cache(
            &mut renderer,
            Size::new(40, 40),
            Color::from_rgb(0.0, 0.0, 1.0),
        );
        let glass_src = solid_cache(
            &mut renderer,
            Size::new(20, 20),
            Color::from_rgba(0.0, 0.0, 0.0, 0.0),
        );

        let rect = Rectangle::new(Point::new(30.0, 30.0), Size::new(40.0, 40.0));
        let around = |deg: f32| {
            Matrix3d::with_translation(50.0, 50.0, 0.0)
                * Matrix3d::with_rotation_y(Degrees(deg))
                * Matrix3d::with_translation(-50.0, -50.0, 0.0)
        };

        // Measure the exact piece budget spent by one crossing pair + a glass
        // pane inside a 3D block. Only the 3D backdrop pass (4 pieces) and the
        // block's final composite (4 pieces) spend budget (= 8 pieces). Any
        // throwaway `prepare_with_options` spends an extra pass beforehand
        // (12 pieces total) and exhausts `Budget::new(8)`.
        renderer::Renderer::reset(&mut renderer, canvas);
        renderer.core.set_order_budget(Budget::new(8));
        let root = renderer.core.root.id();
        let slot = crate::context::BudgetSlot::default();
        let mut p_red = crate::ContextPlane::new(red.clone(), rect, rect, around(45.0));
        let mut p_blue = crate::ContextPlane::new(blue.clone(), rect, rect, around(-45.0));
        p_red.budget_slot = Some(slot.clone());
        p_blue.budget_slot = Some(slot.clone());

        let glass_rect = Rectangle::new(Point::new(40.0, 40.0), Size::new(20.0, 20.0));
        let mut p_glass = crate::ContextPlane::new(
            glass_src.clone(),
            glass_rect,
            glass_rect,
            Matrix3d::with_translation(0.0, 0.0, 50.0),
        );
        p_glass.budget_slot = Some(slot.clone());
        p_glass.op = RunOp::Glass {
            opacity: 1.0,
            blend: iced_animate::compositing::BlendMode::Normal,
        };
        p_glass.glass = Some(GlassPlane {
            identity: TextureCache::new().id(),
            root,
            backdrop: GlassBackdrop::Root,
            reader: Box::new(p_glass.clone()),
            source: glass_src,
            picture: None,
            post_filter: None,
            picture_version: 0,
            publication: None,
            frost: crate::Frost {
                radius: 0.0,
                corners: iced_animate::Corners::ZERO,
                filter: FilterList::none(),
            },
            mirror: false,
            filtered: None,
        });

        renderer.push_run_element(
            RunElement {
                plane: p_red,
                block: 0,
            },
            canvas,
        );
        renderer.push_run_element(
            RunElement {
                plane: p_blue,
                block: 0,
            },
            canvas,
        );
        renderer.push_run_element(
            RunElement {
                plane: p_glass,
                block: 0,
            },
            canvas,
        );
        let _shot = Headless::screenshot(&mut renderer, phys, 1.0, Color::WHITE);

        assert!(
            !renderer.core.order_budget().is_exceeded(),
            "two real passes within Budget::new(8) must not be exhausted by a throwaway prepare_with_options"
        );
    }

    /// T6 (tiny-skia): When a glass pane with an invalid `Frost` (NaN radius)
    /// degrades to `GlassBackdrop::NamedTransparent`, it must skip running
    /// `payload.frost` so its valid foreground content `P` still renders!
    #[test]
    fn named_transparent_skips_invalid_frost_and_preserves_foreground_p_soft() {
        let mut renderer = TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.0));
        let canvas = Rectangle::with_size(Size::new(40.0, 40.0));
        let phys = Size::new(40, 40);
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
        let px = pixel_at(&shot, 40, 20, 20);
        assert!(
            px[0] < 10 && px[1] > 240 && px[2] < 10,
            "degraded pane with invalid frost must still render its green foreground P, got {px:?}"
        );
    }

    /// I2 (tiny-skia): `record_in_grid` on a cache already read by the open
    /// run, `draw_frosted`, and `draw_box_shadow` inside an active
    /// `begin_isolation()..end_isolation()` scope must NEVER wipe
    /// `isolation_stack` or prematurely flush queued isolated planes.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn i2_mid_scope_record_frosted_and_shadow_preserve_isolation_soft() {
        let mut renderer = TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.0));
        let canvas = Rectangle::with_size(Size::new(160.0, 60.0));
        let phys = Size::new(160, 60);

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

        // 1. Draw `shared` (blue) at x=5..25, then immediately re-record `shared`
        //    with green via `record_in_grid` while `reads(shared.id()) == true`!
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

        // 2. Call `draw_frosted` mid-isolation at x=35..55.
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

        // 3. Call `draw_box_shadow` mid-isolation (yellow shadow at x=80..100).
        renderer.draw_box_shadow(&shadow_paint, &shadow_cache);
        assert!(
            renderer.in_isolation(),
            "draw_box_shadow must preserve isolation_stack"
        );

        // 4. Draw `BlendMode::Difference` red at x=110..130 AFTER all three!
        //    If isolation was kept intact, it blends against transparent -> solid red!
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
        let px_blue = pixel_at(&shot, 160, 15, 20);
        let px_frost = pixel_at(&shot, 160, 45, 20);
        let px_shadow = pixel_at(&shot, 160, 95, 20);
        let px_diff = pixel_at(&shot, 160, 120, 20);
        assert!(
            px_blue[0] < 5 && px_blue[1] < 5 && px_blue[2] > 250,
            "frozen blue draw before mid-scope re-record must stay blue, got {px_blue:?}"
        );
        assert!(
            px_frost[0] < 5 && px_frost[1] > 250 && px_frost[2] > 250,
            "mid-scope draw_frosted must render cyan, got {px_frost:?}"
        );
        assert!(
            px_shadow[0] > 250 && px_shadow[1] > 250 && px_shadow[2] < 5,
            "mid-scope draw_box_shadow must render yellow shadow, got {px_shadow:?}"
        );
        assert!(
            px_diff[0] > 250 && px_diff[1] < 5 && px_diff[2] < 5,
            "Difference after mid-scope record/frosted/shadow must remain isolated -> red, not black: got {px_diff:?}"
        );
    }

    /// I4 (tiny-skia): invalidating and re-recording a `draw_frosted` source
    /// cache mid-isolation must freeze `GlassBackdrop::Named(named).cache` (not
    /// only `plane.cache` / `glass.source` / `glass.reader.cache`), so the
    /// frosted pane renders the pre-overwrite cyan pixels instead of green.
    #[test]
    fn i4_mid_scope_rerecord_frosted_source_preserves_frozen_backdrop_soft() {
        let mut renderer = TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.0));
        let canvas = Rectangle::with_size(Size::new(100.0, 60.0));
        let phys = Size::new(100, 60);

        let frost_src = solid_cache(
            &mut renderer,
            Size::new(100, 60),
            Color::from_rgb(0.0, 1.0, 1.0),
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
            "re-recording frost_src mid-isolation must preserve isolation_stack"
        );
        renderer.end_isolation();

        let shot = Headless::screenshot(&mut renderer, phys, 1.0, Color::BLACK);
        let px = pixel_at(&shot, 100, 40, 30);
        assert!(
            px[0] < 5 && px[1] > 250 && px[2] > 250,
            "frosted pane must render frozen cyan, NOT overwritten green: got {px:?}"
        );
    }
}
