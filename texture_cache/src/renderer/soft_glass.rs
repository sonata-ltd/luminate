//! Software glass-graph evaluation and composition-run rasterisation.

use std::sync::Arc;

use iced_animate::transform::Affine;
use iced_core::renderer::{self, Headless};
use iced_core::{Color, Point, Rectangle, Size, Vector, image};

use crate::texture_cache::TextureCache;

use super::placement::grid_of;
use super::tiny_skia::TinySkiaRenderer;
use super::{Backend, FrameEnd as _};

/// Bilinearly samples a single-channel `u8` alpha mask at texel coordinates
/// `(x, y)` (clamped to `[0.5, dim - 0.5]`, matching GPU `sample_bilinear`).
fn sample_alpha_mask_bilinear(bytes: &[u8], size: Size<u32>, x: f32, y: f32) -> f64 {
    let w = size.width as usize;
    let h = size.height as usize;
    if w == 0 || h == 0 || bytes.len() < w * h {
        return 0.0;
    }
    let cx = f64::from(x).clamp(0.5, (w as f64 - 0.5).max(0.5)) - 0.5;
    let cy = f64::from(y).clamp(0.5, (h as f64 - 0.5).max(0.5)) - 0.5;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let x0 = (cx.floor() as usize).min(w - 1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let y0 = (cy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = (cx - x0 as f64).clamp(0.0, 1.0);
    let ty = (cy - y0 as f64).clamp(0.0, 1.0);
    let at = |px: usize, py: usize| f64::from(bytes[py * w + px]) / 255.0;
    let top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
    let bot = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
    (top * (1.0 - ty) + bot * ty).clamp(0.0, 1.0)
}

/// One bounded, guttered tile of a software `MaskedFilteredGroup` reader mask.
#[derive(Clone)]
struct SoftReaderMaskTile {
    bytes: Arc<Vec<u8>>,
    size: Size<u32>,
    storage: [i64; 4],
    owned: [i64; 4],
}

/// Software bilinear sampler for single- or multi-tile `Reader`-role alpha
/// masks (`GroupMode::MaskedFilteredGroup`).
#[derive(Clone)]
struct SoftReaderMask {
    full: [i64; 4],
    read: crate::read::ReadMap,
    tiles: Vec<SoftReaderMaskTile>,
}

impl SoftReaderMask {
    fn build(
        parts: &[crate::mask::ReaderMaskPart],
        plane: &crate::ContextPlane,
        to_device: Affine,
        alpha_mask: impl Fn(crate::mask::MaskId) -> Option<(Arc<Vec<u8>>, Size<u32>)>,
    ) -> Option<Self> {
        if parts.is_empty() {
            return None;
        }
        let mut full = [i64::MAX, i64::MAX, i64::MIN, i64::MIN];
        let mut full_bounds: Option<Rectangle> = None;
        for part in parts {
            full[0] = full[0].min(part.storage.x0);
            full[1] = full[1].min(part.storage.y0);
            full[2] = full[2].max(part.storage.x1);
            full[3] = full[3].max(part.storage.y1);
            full_bounds = Some(full_bounds.map_or(part.bounds, |acc| acc.union(&part.bounds)));
        }
        let full_bounds = full_bounds?;
        let full_w = (full[2] - full[0]) as f32;
        let full_h = (full[3] - full[1]) as f32;
        if !(full_w > 0.0 && full_h > 0.0 && full_w.is_finite() && full_h.is_finite()) {
            return None;
        }
        let final_to_device = crate::read::Map64::from_affine(to_device)
            .then_after(crate::read::Map64::from_plane(plane.transform));
        let read = crate::read::ReadMap::new(final_to_device, full_bounds, (full_w, full_h))?;
        let open =
            |edge: i64, outer: i64, unbounded: i64| if edge == outer { unbounded } else { edge };
        let mut tiles = Vec::with_capacity(parts.len());
        for part in parts {
            let (bytes, size) = alpha_mask(part.mask.handle.id())?;
            let owned_raw = part.owned.unwrap_or(part.storage);
            let owned = [
                open(owned_raw.x0, full[0], i64::MIN),
                open(owned_raw.y0, full[1], i64::MIN),
                open(owned_raw.x1, full[2], i64::MAX),
                open(owned_raw.y1, full[3], i64::MAX),
            ];
            tiles.push(SoftReaderMaskTile {
                bytes,
                size,
                storage: [
                    part.storage.x0,
                    part.storage.y0,
                    part.storage.x1,
                    part.storage.y1,
                ],
                owned,
            });
        }
        Some(Self { full, read, tiles })
    }

    fn sample(&self, px: i32, py: i32) -> f64 {
        let Some((x, y)) = self.read.eval((i64::from(px), i64::from(py))) else {
            return 0.0;
        };
        if let [single] = self.tiles.as_slice() {
            return sample_alpha_mask_bilinear(&single.bytes, single.size, x, y);
        }
        let gx = f64::from(x) + self.full[0] as f64;
        let gy = f64::from(y) + self.full[1] as f64;
        let Some(tile) = self.tiles.iter().find(|tile| {
            gx >= tile.owned[0] as f64
                && gx < tile.owned[2] as f64
                && gy >= tile.owned[1] as f64
                && gy < tile.owned[3] as f64
        }) else {
            return 0.0;
        };
        let local_x = (gx - tile.storage[0] as f64) as f32;
        let local_y = (gy - tile.storage[1] as f64) as f32;
        sample_alpha_mask_bilinear(&tile.bytes, tile.size, local_x, local_y)
    }
}

impl TinySkiaRenderer {
    pub(super) fn prepare_glass_scene_soft(
        &mut self,
        run: &crate::glass_graph::Run,
        to_device: Affine,
    ) -> Result<crate::glass_graph::RunScene, crate::glass_graph::ReaderFailure> {
        let prefix = self
            .soft_segments
            .prefix
            .as_ref()
            .ok_or_else(|| crate::glass_graph::ResolveError::unsupported(Backend::TinySkia))?;
        let ((x, y), size) = prefix.target;
        crate::glass_graph::prepare_run_scene_attributed(
            run,
            to_device,
            crate::glass_graph::Tile::from_grid([x, y], size)?,
            |source| self.store.glass_source_scale(source),
        )
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one complete software graph walk keeps dependency, cache and publication order visible"
    )]
    pub(super) fn evaluate_glass_plan_soft(
        &mut self,
        run: &crate::glass_graph::Run,
        scene: &crate::glass_graph::RunScene,
        plan: &crate::glass_graph::Plan,
        to_device: Affine,
    ) -> Result<Vec<crate::glass_graph::GlassPicture>, crate::glass_graph::ReaderFailure> {
        use crate::glass_graph::{
            ReaderFailure, ResolveError, Tile, named_source_plane, reader_piece_regions, soft,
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
        }
        // `sample_at` uses only `to_device` and lazy per-plane reads; running
        // `prepare_with_options` here would double-spend `order_budget`, lock
        // `BudgetSlot` before `soft::backdrop`, and reject offscreen panes that
        // still contribute an onscreen `post_filter`.
        let prepared = crate::context::Prepared::for_sampling(to_device, planes.len());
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
                    crate::glass_graph::GlassBackdrop::Named(named) => Ok(named.filter_scale),
                    crate::glass_graph::GlassBackdrop::Prepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedTransparent => Ok(1.0),
                    crate::glass_graph::GlassBackdrop::Root => self
                        .store
                        .glass_source_scale(payload.source.id())
                        .ok_or_else(|| ResolveError::InvalidFilter.for_reader(glass.identity)),
                }
            })
            .collect::<Result<_, ReaderFailure>>()?;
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
            if let crate::glass_graph::GlassBackdrop::Prepared(published)
            | crate::glass_graph::GlassBackdrop::NamedPrepared(published) = &payload.backdrop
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
            let crate::glass_graph::GlassBackdrop::Named(named) = &payload.backdrop else {
                named_inputs.push(None);
                continue;
            };
            let resolved = crate::effect::FrostPlan::resolve(&payload.frost, named.filter_scale)
                .ok_or_else(|| ResolveError::InvalidFilter.for_reader(glass.identity))?;
            let regions = reader_piece_regions(run, &glass.pieces, to_device, Some(&resolved))
                .map_err(|error| error.for_reader(glass.identity))?;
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
                    let crate::glass_graph::GlassBackdrop::Named(named) = &payload.backdrop else {
                        return Err(ResolveError::InvalidPicture { region, bytes: 0 }
                            .for_reader(glass.identity));
                    };
                    let mut plane = named_source_plane(named)
                        .map_err(|error| error.for_reader(glass.identity))?;
                    let mut budget = self.core.order_budget();
                    let prepared = crate::context::prepare_with_options(
                        std::slice::from_ref(&plane),
                        to_device,
                        Rectangle::new(
                            Point::new(region.x0 as f32, region.y0 as f32),
                            Size::new(
                                region.x0.abs_diff(region.x1) as f32,
                                region.y0.abs_diff(region.y1) as f32,
                            ),
                        ),
                        None,
                        None,
                        &mut budget,
                    );
                    self.core.set_order_budget(budget);
                    let mut read = crate::sampling::WindowRead::new(&plane, to_device, named.size);
                    if let (Some(sampling), Some(current_read)) = (plane.snapshot.clone(), read) {
                        let device_rect = Rectangle::new(
                            Point::new(region.x0 as f32, region.y0 as f32),
                            Size::new(
                                region.x0.abs_diff(region.x1) as f32,
                                region.y0.abs_diff(region.y1) as f32,
                            ),
                        );
                        let centre = (
                            (region.x0 + region.x1) as f32 * 0.5,
                            (region.y0 + region.y1) as f32 * 0.5,
                        );
                        if let Some((mip, mip_bounds)) = sampling.resolve_mip_window(
                            self,
                            &current_read.read,
                            current_read.domain,
                            current_read.grid,
                            device_rect,
                            centre,
                            plane.layer(),
                        ) {
                            plane.bounds = mip_bounds;
                            plane.window = None;
                            plane.sample_grid = None;
                            plane.mip_window = Some((mip.origin, mip.level_size));
                            plane.cache = mip.cache;
                            read = crate::sampling::WindowRead::new(&plane, to_device, mip.size);
                        }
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

        let order_budget = Arc::clone(&self.core.order_budget);
        let evaluated = store.with_context_textures(&texture_planes, |textures| {
            for &node_index in &plan.order {
                let node = &plan.nodes[node_index];
                let glass = &scene.glasses[node.glass];
                let first = glass.pieces[0];
                let payload = run.elements[first]
                    .plane
                    .glass
                    .as_ref()
                    .expect("glass payload");
                // Nested Root nodes are evaluated once in the second pass
                // through the independent Reader/P/G group fold once their
                // child F/G resources exist in the store.
                if matches!(payload.backdrop, crate::glass_graph::GlassBackdrop::Root)
                    && !node.children.is_empty()
                {
                    continue;
                }
                if cache.get(root, scene, node, frame).is_some() {
                    continue;
                }
                let node_result = (|| -> Result<(), ResolveError> {
                    let region = glass.inputs.iter().copied().reduce(Tile::union).ok_or(
                        ResolveError::InvalidPicture {
                            region: Tile::new(0, 0, 0, 0),
                            bytes: 0,
                        },
                    )?;
                    if matches!(
                        payload.backdrop,
                        crate::glass_graph::GlassBackdrop::Prepared(_)
                            | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
                    ) {
                        let (published, prior_reader, texture_indices) = prepared_inputs
                            [node.glass]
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
                            let Some((ox, oy)) =
                                ownership_read.eval((i64::from(px), i64::from(py)))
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
                                    let at = (ly as usize * texels.size.width as usize
                                        + lx as usize)
                                        * 4;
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
                            soft::CachedPicture {
                                filtered: picture,
                                post: Vec::new(),
                                stored: None,
                            },
                            frame,
                        );
                        return Ok(());
                    }
                    if matches!(
                        payload.backdrop,
                        crate::glass_graph::GlassBackdrop::NamedTransparent
                    ) {
                        let pane =
                            crate::glass_graph::reader_region(run, &glass.pieces, to_device)?;
                        let filtered = soft::picture(pane, &|_, _| Ok([0; 4]))?;
                        cache.insert(
                            root,
                            scene,
                            node,
                            soft::CachedPicture {
                                filtered,
                                post: Vec::new(),
                                stored: None,
                            },
                            frame,
                        );
                        return Ok(());
                    }
                    if let crate::glass_graph::GlassBackdrop::Named(named) = &payload.backdrop {
                        let windows = named_inputs[node.glass]
                            .as_ref()
                            .expect("prepared named inputs");
                        let mut backdrops = Vec::with_capacity(windows.len());
                        for (&window, inputs) in glass.inputs.iter().zip(windows) {
                            let backdrop = soft::picture(window, &|px, py| {
                                let Some(owner) = crate::sampling::owner_if_retained(
                                    0,
                                    (i64::from(px), i64::from(py)),
                                    |index| inputs[index].2.sample_family,
                                    |index| inputs[index].5,
                                    inputs.len(),
                                ) else {
                                    return Ok([0; 4]);
                                };
                                let (_, _, source_plane, source_prepared, texture, read) =
                                    &inputs[owner];
                                let Some(source_prepared) = source_prepared else {
                                    return Ok([0; 4]);
                                };
                                let rgba = crate::context::named_source_pixel(
                                    source_prepared,
                                    source_plane,
                                    textures[*texture],
                                    *read,
                                    px,
                                    py,
                                );
                                Ok(rgba)
                            })?;
                            backdrops.push(backdrop);
                        }
                        let pane =
                            crate::glass_graph::reader_region(run, &glass.pieces, to_device)?;
                        let filtered = soft::filter_inputs(
                            &backdrops,
                            &payload.frost,
                            named.filter_scale,
                            pane,
                            glass.mirror_box,
                            named.lattice_shift,
                        )?;
                        cache.insert(
                            root,
                            scene,
                            node,
                            soft::CachedPicture {
                                filtered,
                                post: Vec::new(),
                                stored: None,
                            },
                            frame,
                        );
                        return Ok(());
                    }
                    let mut active_planes = Vec::with_capacity(planes.len() + 1);
                    let mut active_glasses: Vec<Option<soft::Glass>> =
                        Vec::with_capacity(planes.len() + 1);
                    let mut originals = Vec::with_capacity(planes.len() + 1);
                    let mut marker_index = None;
                    let mut marker_plane = (*payload.reader).clone();
                    marker_plane.block = run.elements[first].block;
                    marker_plane.glass = None;
                    marker_plane.sample_only = false;
                    for (plane_idx, plane) in planes.iter().enumerate() {
                        if marker_index.is_none() && plane_idx >= first {
                            marker_index = Some(active_planes.len());
                            active_planes.push(marker_plane.clone());
                            active_glasses.push(None);
                            originals.push(None);
                        }
                        if glass.pieces.contains(&plane_idx) {
                            continue;
                        }
                        let other =
                            run.elements[plane_idx]
                                .plane
                                .glass
                                .as_ref()
                                .and_then(|glass| {
                                    scene
                                        .glasses
                                        .iter()
                                        .position(|prepared| prepared.identity == glass.identity)
                                        .map(|identity| {
                                            let (opacity, blend) = match run.elements[plane_idx]
                                                .plane
                                                .op
                                            {
                                                crate::glass_graph::RunOp::Replace {
                                                    opacity,
                                                    blend,
                                                } => (opacity.clamp(0.0, 1.0), blend),
                                                crate::glass_graph::RunOp::Over
                                                | crate::glass_graph::RunOp::Blend { .. } => (
                                                    1.0,
                                                    iced_animate::compositing::BlendMode::Normal,
                                                ),
                                            };
                                            soft::Glass {
                                                identity,
                                                opacity,
                                                blend,
                                            }
                                        })
                                });
                        active_planes.push(plane.clone());
                        active_glasses.push(other);
                        originals.push(Some(plane_idx));
                    }
                    let marker_index = marker_index.unwrap_or_else(|| {
                        let index = active_planes.len();
                        active_planes.push(marker_plane);
                        active_glasses.push(None);
                        originals.push(None);
                        index
                    });
                    let sample = |index: usize, px: i32, py: i32| -> [f64; 4] {
                        let Some(plane) = originals[index] else {
                            return [0.0; 4];
                        };
                        if run.elements[plane]
                            .plane
                            .glass
                            .as_ref()
                            .is_some_and(|glass| glass.picture.is_none())
                        {
                            return [0.0; 4];
                        }
                        let bgra = crate::context::sample_at(
                            &prepared,
                            &planes,
                            &textures[..planes.len()],
                            plane,
                            px,
                            py,
                        );
                        [
                            bgra[2] / 255.0,
                            bgra[1] / 255.0,
                            bgra[0] / 255.0,
                            bgra[3] / 255.0,
                        ]
                    };
                    let nested = |dense: usize, px: i32, py: i32| {
                        let Some(child) = node
                            .children
                            .iter()
                            .find(|(glass, _)| *glass == dense)
                            .map(|(_, child)| *child)
                        else {
                            return Some([0; 4]);
                        };
                        cache
                            .picture(root, scene, &plan.nodes[child])
                            .map(|picture| picture.filtered.sample(px, py).unwrap_or([0; 4]))
                    };
                    let destination = |px: i32, py: i32| {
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
                            let mut budget = *order_budget
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            let res = soft::backdrop(
                                input,
                                &active_planes,
                                &active_glasses,
                                to_device,
                                marker_index,
                                &node.excluded,
                                &sample,
                                &nested,
                                &destination,
                                &mut budget,
                            );
                            *order_budget
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner) = budget;
                            res
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let source_scale = filter_scales[node.glass];
                    let pane = crate::glass_graph::reader_region(run, &glass.pieces, to_device)?;
                    let filtered = soft::filter_inputs(
                        &backdrops,
                        &payload.frost,
                        source_scale,
                        pane,
                        glass.mirror_box,
                        (0, 0),
                    )?;
                    cache.insert(
                        root,
                        scene,
                        node,
                        soft::CachedPicture {
                            filtered,
                            post: Vec::new(),
                            stored: None,
                        },
                        frame,
                    );
                    Ok(())
                })();
                node_result.map_err(|error| error.for_reader(glass.identity))?;
            }
            Ok::<_, ReaderFailure>(())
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
        let pass2 = (|| -> Result<Vec<crate::glass_graph::GlassPicture>, ReaderFailure> {
            for &node_index in &plan.order {
                let node = &plan.nodes[node_index];
                let identity = scene.glasses[node.glass].identity;
                let payload = run.elements[scene.glasses[node.glass].pieces[0]]
                    .plane
                    .glass
                    .as_ref()
                    .expect("validated glass payload");
                let is_nested_root =
                    matches!(payload.backdrop, crate::glass_graph::GlassBackdrop::Root)
                        && !node.children.is_empty();
                if is_nested_root {
                    if cache
                        .get(root, scene, node, frame)
                        .is_some_and(|picture| picture.stored.is_some())
                    {
                        continue;
                    }
                } else if cache
                    .picture(root, scene, node)
                    .is_some_and(|picture| picture.stored.is_some())
                {
                    continue;
                }
                let node_result = (|| -> Result<(), ResolveError> {
                    let filtered = if is_nested_root {
                        // The backend-neutral first pass establishes every leaf F.
                        // Once child F/G resources exist, a parent Root node is
                        // computed once here through the same independent
                        // Reader/P/G group fold as the final target.
                        let glass = &scene.glasses[node.glass];
                        let backdrops = glass
                            .inputs
                            .iter()
                            .map(|&region| {
                                self.nested_root_backdrop_soft(
                                    run, scene, plan, node.glass, node, to_device, &prefix, &cache,
                                    region,
                                )
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let pane =
                            crate::glass_graph::reader_region(run, &glass.pieces, to_device)?;
                        crate::glass_graph::soft::filter_inputs(
                            &backdrops,
                            &payload.frost,
                            filter_scales[node.glass],
                            pane,
                            glass.mirror_box,
                            (0, 0),
                        )?
                    } else {
                        cache
                            .picture(root, scene, node)
                            .map(|picture| picture.filtered.clone())
                            .ok_or(ResolveError::MissingNested {
                                glass: node.glass,
                                px: 0,
                                py: 0,
                            })?
                    };
                    let texture = TextureCache::new();
                    let filter_scale = filter_scales[node.glass];
                    if !self
                        .store
                        .store_glass_picture(&texture, &filtered, filter_scale)
                    {
                        return Err(ResolveError::Allocation {
                            region: filtered.region,
                            bytes: filtered.rgba.len(),
                        });
                    }
                    let size = Size::new(
                        u32::try_from(filtered.region.x1 - filtered.region.x0).unwrap_or(0),
                        u32::try_from(filtered.region.y1 - filtered.region.y0).unwrap_or(0),
                    );
                    let mut stored = crate::glass_graph::GlassPicture::one(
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
                        Some(filter) => self.post_filter_soft_group(filter, &stored, to_device)?,
                        None => Vec::new(),
                    };
                    stored.post = post.iter().map(|(_, cache)| cache.clone()).collect();
                    let post_pictures: Vec<_> =
                        post.into_iter().map(|(picture, _)| picture).collect();
                    if is_nested_root {
                        cache.insert(
                            root,
                            scene,
                            node,
                            soft::CachedPicture {
                                filtered,
                                post: post_pictures,
                                stored: Some(stored),
                            },
                            frame,
                        );
                    } else {
                        let picture = cache
                            .picture_mut(root, scene, node)
                            .expect("the evaluated node remains cached");
                        picture.post = post_pictures;
                        picture.stored = Some(stored);
                    }
                    Ok(())
                })();
                node_result.map_err(|error| error.for_reader(identity))?;
            }

            let mut pictures = Vec::with_capacity(scene.glasses.len());
            for dense in 0..scene.glasses.len() {
                let picture = cache
                    .picture(root, scene, &plan.nodes[plan.roots[dense]])
                    .and_then(|picture| picture.stored.clone())
                    .ok_or_else(|| {
                        ResolveError::MissingNested {
                            glass: dense,
                            px: 0,
                            py: 0,
                        }
                        .for_reader(scene.glasses[dense].identity)
                    })?;
                pictures.push(picture);
            }
            Ok(pictures)
        })();
        self.soft_segments.cache = cache;
        pass2
    }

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
            let transparent_without_picture = element.plane.glass.as_ref().is_some_and(|glass| {
                matches!(glass.backdrop, GlassBackdrop::NamedTransparent) && glass.picture.is_none()
            });
            // When a pane has degraded to `NamedTransparent`, its backdrop
            // samples transparent black directly and only its own `picture` P
            // (or `post_filter`) is read; skip freezing its reader/plane handle.
            let transparent_with_picture = element.plane.glass.as_ref().is_some_and(|glass| {
                matches!(glass.backdrop, GlassBackdrop::NamedTransparent) && glass.picture.is_some()
            });
            if !transparent_without_picture && !transparent_with_picture {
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
            let degraded = matches!(glass.backdrop, GlassBackdrop::NamedTransparent);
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
        use crate::glass_graph::Tile;

        let Some(deferred) = self.soft_segments.take(token) else {
            log::error!("software composition segment {token} has no retained run payload");
            return Vec::new();
        };
        *released_deferred = true;
        let Ok(target) = Tile::from_grid([deferred.grid.0, deferred.grid.1], physical) else {
            log::error!("software composition segment {token} lies outside the target lattice");
            return Vec::new();
        };
        let admitted = crate::glass_graph::admit_run_with(&deferred.run, |elements| {
            let mut candidate = crate::glass_graph::Run {
                root: deferred.run.root.clone(),
                elements: elements.to_vec(),
                clip: deferred.run.clip,
            };
            // Copy only the part of the target the run's root backdrops read.
            if candidate.has_glass() {
                let scene = crate::glass_graph::prepare_run_scene_attributed(
                    &candidate,
                    deferred.to_device,
                    target,
                    |source| self.store.glass_source_scale(source),
                )?;
                let window = crate::glass_graph::root_input_region(&candidate, &scene)
                    .and_then(|window| window.intersect(target));
                self.soft_segments.prefix =
                    Some(soft_prefix_window(prefix, physical, deferred.grid, window));
                let resolved =
                    crate::glass_graph::resolve_run(self, &mut candidate, deferred.to_device);
                self.soft_segments.prefix = None;
                resolved?;
            }
            let _ = crate::glass_graph::prepare_group_planes(&candidate)
                .map_err(|error| crate::glass_graph::attribute_run_error(&candidate, error))?;
            Ok(candidate)
        });
        match admitted {
            Ok(Some(resolved)) => self.raster_resolved_frame(
                &resolved,
                deferred.to_device,
                prefix,
                (physical, scale_factor),
                deferred.grid,
            ),
            Ok(None) => Vec::new(),
            Err(error) => {
                log::error!("deferred software composition run not drawn: {error}");
                Vec::new()
            }
        }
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

    /// The complete actual target after one resolved run, ready to reseed
    /// iced before later operations. Every run pixel is folded directly
    /// over its captured destination; no transparent intermediate is
    /// composited back over that destination.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn nested_root_backdrop_soft(
        &self,
        run: &crate::glass_graph::Run,
        scene: &crate::glass_graph::RunScene,
        plan: &crate::glass_graph::Plan,
        dense: usize,
        node: &crate::glass_graph::PlanNode,
        to_device: Affine,
        prefix: &crate::glass_graph::SoftPrefix,
        cache: &crate::glass_graph::RunCache<crate::glass_graph::soft::CachedPicture>,
        region: crate::glass_graph::Tile,
    ) -> Result<crate::glass_graph::soft::Picture, crate::glass_graph::ResolveError> {
        use crate::glass_graph::{GroupMode, GroupRole, ResolveError, soft};
        use crate::resample::Kernel;

        let grouped = crate::glass_graph::prepare_group_planes(run)?;
        let mut planes = grouped.planes;

        // A nested post-filter group contributes its retained G picture as
        // the Picture role. Its Reader role is the independently retained F
        // lattice, mapped through the role's canonical pre-warp geometry (or
        // the single-channel alpha mask for `MaskedFilteredGroup`).
        let mut reader_pictures = vec![None; planes.len()];
        let mut reader_alpha_masks = vec![None; planes.len()];
        let mut available = vec![true; planes.len()];
        for (plane, role) in grouped.roles.iter().enumerate() {
            let Some(group) = &role.group else { continue };
            let child = node
                .children
                .iter()
                .find(|(glass, _)| *glass == group.identity)
                .map(|(_, child)| *child);
            match group.role {
                GroupRole::Reader if group.mode == GroupMode::MaskedFilteredGroup => {
                    let glass = run.elements[role.original].plane.glass.as_ref().ok_or(
                        ResolveError::MissingNested {
                            glass: group.identity,
                            px: region.x0,
                            py: region.y0,
                        },
                    )?;
                    let parts = glass
                        .post_filter
                        .as_ref()
                        .map(|filter| filter.reader_mask.as_slice())
                        .unwrap_or_default();
                    let mask = SoftReaderMask::build(parts, &planes[plane], to_device, |id| {
                        self.store.alpha_mask(id)
                    })
                    .ok_or(ResolveError::MissingNested {
                        glass: group.identity,
                        px: region.x0,
                        py: region.y0,
                    })?;
                    reader_alpha_masks[plane] = Some(mask);
                }
                GroupRole::Reader => {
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
                GroupRole::Picture
                    if matches!(
                        group.mode,
                        GroupMode::FilteredGroup
                            | GroupMode::MaskedFilteredGroup
                            | GroupMode::NamedFilteredGroup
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
                GroupRole::Picture => {}
            }
        }

        let pane_plane = grouped
            .roles
            .iter()
            .position(|role| {
                role.group
                    .as_ref()
                    .is_some_and(|group| group.identity == dense && group.role == GroupRole::Reader)
            })
            .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;

        let width = u32::try_from(region.x1 - region.x0)
            .map_err(|_| ResolveError::InvalidPicture { region, bytes: 0 })?;
        let height = u32::try_from(region.y1 - region.y0)
            .map_err(|_| ResolveError::InvalidPicture { region, bytes: 0 })?;
        if width == 0 || height == 0 {
            return Err(ResolveError::InvalidPicture { region, bytes: 0 });
        }

        // Keep all planes in-place so `sample_family` lookups in `sample_at`
        // still see every sibling; mark unavailable/excluded planes as
        // `sample_only` so BSP fragment generation skips them, and append the
        // reader's supporting plane at the end as `marker_index`.
        let mut active_planes = planes.clone();
        for (idx, plane) in active_planes.iter_mut().enumerate() {
            if !available[idx]
                || grouped.roles[idx]
                    .group
                    .as_ref()
                    .is_some_and(|group| node.excluded.contains(group.identity))
            {
                plane.sample_only = true;
            }
        }
        let marker_index = active_planes.len();
        let mut marker_plane = planes[pane_plane].clone();
        marker_plane.sample_only = false;
        active_planes.push(marker_plane);

        let mut paintings: Vec<usize> = grouped.roles.iter().map(|role| role.painting).collect();
        paintings.push(grouped.roles[pane_plane].painting);
        let mut groups: Vec<Option<crate::glass_graph::Group>> =
            grouped.roles.iter().map(|role| role.group).collect();
        groups.push(None);

        let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
        for py in region.y0..region.y1 {
            for px in region.x0..region.x1 {
                let x = i64::from(px) - i64::from(prefix.grid.0);
                let y = i64::from(py) - i64::from(prefix.grid.1);
                if x < 0
                    || y < 0
                    || x >= i64::from(prefix.size.width)
                    || y >= i64::from(prefix.size.height)
                {
                    rgba.extend_from_slice(&[0; 4]);
                } else {
                    let at = (y as usize * prefix.size.width as usize + x as usize) * 4;
                    rgba.extend_from_slice(&prefix.rgba[at..at + 4]);
                }
            }
        }

        let region_rect = Rectangle::new(
            Point::new(region.x0 as f32, region.y0 as f32),
            Size::new(width as f32, height as f32),
        );
        let mut budget = self.core.order_budget();
        let prepared = crate::context::prepare_with_options(
            &active_planes,
            to_device,
            region_rect,
            Some(&paintings),
            Some(marker_index),
            &mut budget,
        );
        self.core.set_order_budget(budget);
        let Some(prepared) = prepared else {
            return Ok(soft::Picture::new(region, rgba)?);
        };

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

        let missing_texture = std::cell::Cell::new(false);
        self.store.with_textures(&caches, |textures| {
            crate::context::composite_over(
                &prepared,
                &active_planes,
                &groups,
                &|plane, px, py| {
                    if plane >= planes.len() {
                        return [0.0; 4];
                    }
                    if let Some(mask) = &reader_alpha_masks[plane] {
                        let m = mask.sample(px, py);
                        return [m, 0.0, 0.0, 1.0];
                    }
                    if let Some(parts) = &reader_maps[plane] {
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
                            return [0.0; 4];
                        };
                        let Some(texels) = textures[texture] else {
                            missing_texture.set(true);
                            return [0.0; 4];
                        };
                        let bgra = texels.sample_window(
                            Kernel::Bilinear,
                            x,
                            y,
                            (0, 0),
                            (size.width as f32, size.height as f32),
                        );
                        [
                            f64::from(bgra[2]) / 255.0,
                            f64::from(bgra[1]) / 255.0,
                            f64::from(bgra[0]) / 255.0,
                            f64::from(bgra[3]) / 255.0,
                        ]
                    } else {
                        let bgra = crate::context::sample_at(
                            &prepared,
                            &active_planes,
                            &textures[..planes.len()],
                            plane,
                            px,
                            py,
                        );
                        [
                            bgra[2] / 255.0,
                            bgra[1] / 255.0,
                            bgra[0] / 255.0,
                            bgra[3] / 255.0,
                        ]
                    }
                },
                &mut rgba,
                Size::new(width, height),
                (region.x0, region.y0),
            );
        });
        if missing_texture.get() {
            return Err(ResolveError::InvalidPicture { region, bytes: 0 });
        }
        Ok(soft::Picture::new(region, rgba)?)
    }

    fn post_filter_soft_group(
        &self,
        filter: &crate::glass_graph::GroupFilter,
        filtered: &crate::glass_graph::GlassPicture,
        to_device: Affine,
    ) -> Result<
        Vec<(crate::glass_graph::soft::Picture, TextureCache)>,
        crate::glass_graph::ResolveError,
    > {
        filter
            .parts
            .iter()
            .map(|part| self.post_filter_soft_part(filter, part, filtered, to_device))
            .collect()
    }

    #[allow(
        clippy::too_many_lines,
        reason = "both bounded paths share one exact C-to-G filter and storage contract"
    )]
    fn post_filter_soft_part(
        &self,
        filter: &crate::glass_graph::GroupFilter,
        part: &crate::glass_graph::GroupFilterPart,
        filtered: &crate::glass_graph::GlassPicture,
        to_device: Affine,
    ) -> Result<(crate::glass_graph::soft::Picture, TextureCache), crate::glass_graph::ResolveError>
    {
        use crate::glass_graph::{Group, GroupMode, GroupRole, ResolveError, Tile, soft};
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
        let mut budget = self.core.order_budget();
        let prepared =
            crate::context::prepare_with_options(&planes, to_store, full, None, None, &mut budget);
        self.core.set_order_budget(budget);
        let prepared = prepared.ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
        let groups: Vec<Option<Group>> = (0..planes.len())
            .map(|plane| {
                Some(Group {
                    identity: 0,
                    role: if plane == 0 {
                        GroupRole::Reader
                    } else {
                        GroupRole::Picture
                    },
                    mode: GroupMode::BackdropPicture,
                    opacity: 1.0,
                    blend: iced_animate::compositing::BlendMode::Normal,
                })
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
            let sample_rgba = |plane: usize, px: i32, py: i32| -> [f64; 4] {
                if plane != 0 {
                    let bgra = crate::context::sample_at(
                        &prepared,
                        &planes,
                        &textures[..planes.len()],
                        plane,
                        px,
                        py,
                    );
                    return [
                        bgra[2] / 255.0,
                        bgra[1] / 255.0,
                        bgra[0] / 255.0,
                        bgra[3] / 255.0,
                    ];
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
                let bgra = filtered_texels.sample_window(
                    Kernel::Bilinear,
                    x,
                    y,
                    (0, 0),
                    (part.size.width as f32, part.size.height as f32),
                );
                [
                    f64::from(bgra[2]) / 255.0,
                    f64::from(bgra[1]) / 255.0,
                    f64::from(bgra[0]) / 255.0,
                    f64::from(bgra[3]) / 255.0,
                ]
            };
            let held_mask = match job.alpha_mask() {
                Some(mask_job) => {
                    let (bytes, mask_size) = self
                        .store
                        .alpha_mask(mask_job.handle.id())
                        .ok_or(soft::Error::InvalidPicture { region, bytes: 0 })?;
                    Some((bytes, mask_size, mask_job.origin))
                }
                None => None,
            };
            let mask_slice = held_mask.as_ref().map(|(bytes, mask_size, origin)| {
                crate::effect::AlphaMaskSlice {
                    bytes: bytes.as_slice(),
                    size: *mask_size,
                    origin: *origin,
                }
            });
            if !part.streamed {
                let mut rgba =
                    vec![0_u8; source_size.width as usize * source_size.height as usize * 4];
                crate::context::composite_over(
                    &prepared,
                    &planes,
                    &groups,
                    &sample_rgba,
                    &mut rgba,
                    source_size,
                    (0, 0),
                );
                return soft::filter_job_masked(
                    &soft::Picture::new(region, rgba)?,
                    job,
                    mask_slice,
                );
            }

            let source = crate::effect::TexelRect::new(
                0,
                0,
                i64::from(source_size.width),
                i64::from(source_size.height),
            );
            let mut bgra =
                crate::effect::run_software_streamed_masked(source, job, mask_slice, |x, y| {
                    let Ok(px) = i32::try_from(x) else {
                        return [0; 4];
                    };
                    let Ok(py) = i32::try_from(y) else {
                        return [0; 4];
                    };
                    let mut rgba = crate::context::composite_pixel_rgba(
                        &prepared,
                        &planes,
                        &groups,
                        &sample_rgba,
                        px,
                        py,
                    );
                    rgba.swap(0, 2);
                    rgba
                });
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
        run: &crate::glass_graph::Run,
        to_device: Affine,
        prefix: &[u8],
        target: (Size<u32>, f32),
        grid: (i32, i32),
    ) -> Vec<crate::tape::SegmentImage> {
        use crate::glass_graph::{GroupMode, GroupRole};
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
        let Some(shown) = to_device
            .map_bounds(run.clip)
            .and_then(|clip| clip.intersection(&full))
        else {
            return Vec::new();
        };
        let paintings: Vec<usize> = grouped.roles.iter().map(|role| role.painting).collect();
        let groups: Vec<Option<crate::glass_graph::Group>> =
            grouped.roles.iter().map(|role| role.group).collect();
        let mut budget = self.core.order_budget();
        let prepared = crate::context::prepare_with_options(
            &planes,
            to_device,
            shown,
            Some(&paintings),
            None,
            &mut budget,
        );
        self.core.set_order_budget(budget);
        let Some(prepared) = prepared else {
            return Vec::new();
        };
        let mut caches: Vec<_> = planes
            .iter()
            .enumerate()
            .map(|(plane, candidate)| {
                let role = &grouped.roles[plane];
                let post = role.group.as_ref().is_some_and(|group| {
                    matches!(
                        group.mode,
                        GroupMode::FilteredGroup
                            | GroupMode::MaskedFilteredGroup
                            | GroupMode::NamedFilteredGroup
                    ) && group.role == GroupRole::Picture
                });
                if post {
                    if let Some(cache) = run.elements[role.original]
                        .plane
                        .glass
                        .as_ref()
                        .and_then(|glass| glass.filtered.as_ref())
                        .and_then(|picture| role.post.and_then(|post| picture.post.get(post)))
                        .cloned()
                    {
                        cache
                    } else {
                        log::error!(
                            "missing retained post-filter G picture for software glass element {}; falling back to transparent",
                            role.original
                        );
                        TextureCache::new()
                    }
                } else {
                    candidate.cache.clone()
                }
            })
            .collect();
        let reader_alpha_masks: Vec<_> = grouped
            .roles
            .iter()
            .enumerate()
            .map(|(plane, role)| {
                let group = role.group.as_ref()?;
                if group.role != GroupRole::Reader || group.mode != GroupMode::MaskedFilteredGroup {
                    return None;
                }
                let glass = run.elements[role.original].plane.glass.as_ref()?;
                let parts = glass.post_filter.as_ref()?.reader_mask.as_slice();
                SoftReaderMask::build(parts, &planes[plane], to_device, |id| {
                    self.store.alpha_mask(id)
                })
            })
            .collect();
        let reader_maps: Vec<_> = grouped
            .roles
            .iter()
            .enumerate()
            .map(|(plane, role)| {
                let group = role.group.as_ref()?;
                if group.role != GroupRole::Reader || group.mode == GroupMode::MaskedFilteredGroup {
                    return None;
                }
                let glass = run.elements[role.original].plane.glass.as_ref()?;
                let filtered = glass.filtered.as_ref()?.clone();
                let [fx0, fy0, fx1, fy1] = filtered.region;
                let width = fx1.checked_sub(fx0).filter(|w| *w > 0)?;
                let height = fy1.checked_sub(fy0).filter(|h| *h > 0)?;
                let layer = Rectangle::with_size(Size::new(width as f32, height as f32));
                let original_to_device = crate::read::Map64::from_affine(to_device).then_after(
                    crate::read::Map64::from_homography(glass.reader.transform.flatten()),
                );
                let final_to_device = crate::read::Map64::from_affine(to_device).then_after(
                    crate::read::Map64::from_homography(planes[plane].transform.flatten()),
                );
                let texture_to_final =
                    original_to_device.inverse().map(|inverse| {
                        final_to_device.then_after(inverse).then_after(
                            crate::read::Map64::translate(f64::from(fx0), f64::from(fy0)),
                        )
                    })?;
                let read = crate::read::ReadMap::new(
                    texture_to_final,
                    layer,
                    (width as f32, height as f32),
                )?;
                let start = caches.len();
                caches.extend(filtered.parts.iter().map(|part| part.cache.clone()));
                Some((filtered, read, fx0, fy0, start))
            })
            .collect();
        let mut rgba = prefix.to_vec();
        self.store.with_textures(&caches, |textures| {
            crate::context::composite_over(
                &prepared,
                &planes,
                &groups,
                &|plane, px, py| {
                    if let Some(mask) = reader_alpha_masks[plane].as_ref() {
                        let m = mask.sample(px, py);
                        return [m, 0.0, 0.0, 1.0];
                    }
                    if let Some((filtered, read, fx0, fy0, first_texture)) =
                        reader_maps[plane].as_ref()
                    {
                        let Some((x, y)) = read.eval((i64::from(px), i64::from(py))) else {
                            return [0.0; 4];
                        };
                        let gx = x + *fx0 as f32;
                        let gy = y + *fy0 as f32;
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
                        let bgra = texels.sample_window(
                            Kernel::Bilinear,
                            local_x,
                            local_y,
                            (0, 0),
                            (part.size.width as f32, part.size.height as f32),
                        );
                        return [
                            f64::from(bgra[2]) / 255.0,
                            f64::from(bgra[1]) / 255.0,
                            f64::from(bgra[0]) / 255.0,
                            f64::from(bgra[3]) / 255.0,
                        ];
                    }
                    let bgra = crate::context::sample_at(
                        &prepared,
                        &planes,
                        &textures[..planes.len()],
                        plane,
                        px,
                        py,
                    );
                    [
                        bgra[2] / 255.0,
                        bgra[1] / 255.0,
                        bgra[0] / 255.0,
                        bgra[3] / 255.0,
                    ]
                },
                &mut rgba,
                physical,
                grid,
            );
        });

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

    /// [`crate::TextureRenderer::draw_context`] on the CPU, and the store of a
    /// composition run (`flush_run`).
    #[allow(clippy::too_many_lines)]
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
            for plane in &mut owned_planes {
                let Some(sampling) = plane.snapshot.clone() else {
                    continue;
                };
                let Some(texture_size) = self.store.texture_size(plane.cache.id()) else {
                    continue;
                };
                let Some(current_read) =
                    crate::sampling::WindowRead::new(plane, to_device, texture_size)
                else {
                    continue;
                };
                let Some(raster) = (iced_animate::transform::Homography::from(to_device)
                    * plane.transform.flatten())
                .map_bounds(plane.content)
                .and_then(|projected| projected.intersection(&shown)) else {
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

    /// Resolves pooled mip windows on non-glass deferred planes carrying a
    /// version-owned snapshot (matching `draw_context_soft`).
    fn resolve_plane_mips_soft(&mut self, run: &mut crate::glass_graph::Run, to_device: Affine) {
        let Some(shown) = self
            .core
            .shown_device()
            .and_then(|shown| to_device.map_bounds(run.clip)?.intersection(&shown))
        else {
            return;
        };
        for element in &mut run.elements {
            let plane = &mut element.plane;
            if plane.glass.is_some() {
                continue;
            }
            let Some(sampling) = plane.snapshot.clone() else {
                continue;
            };
            let Some(texture_size) = self.store.texture_size(plane.cache.id()) else {
                continue;
            };
            let Some(current_read) =
                crate::sampling::WindowRead::new(plane, to_device, texture_size)
            else {
                continue;
            };
            let Some(raster) = (iced_animate::transform::Homography::from(to_device)
                * plane.transform.flatten())
            .map_bounds(plane.content)
            .and_then(|projected| projected.intersection(&shown)) else {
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
                renderer.resolve_plane_mips_soft(&mut run, to_device);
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

/// The window of a packed RGBA8 target (`size`, texel `(0, 0)` at `grid`)
/// that a run reads, copied out; empty without one.
fn soft_prefix_window(
    target: &[u8],
    size: Size<u32>,
    grid: (i32, i32),
    window: Option<crate::glass_graph::Tile>,
) -> crate::glass_graph::SoftPrefix {
    let whole = (grid, size);
    let Some(window) = window else {
        return crate::glass_graph::SoftPrefix {
            rgba: Arc::from([]),
            size: Size::new(0, 0),
            grid,
            target: whole,
        };
    };
    let width = window.x0.abs_diff(window.x1) as usize;
    let height = window.y0.abs_diff(window.y1) as usize;
    let row = size.width as usize * 4;
    let left = window.x0.abs_diff(grid.0) as usize * 4;
    let mut rgba = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        let start = (window.y0.abs_diff(grid.1) as usize + y) * row + left;
        rgba.extend_from_slice(&target[start..start + width * 4]);
    }
    crate::glass_graph::SoftPrefix {
        rgba: Arc::from(rgba),
        size: Size::new(width as u32, height as u32),
        grid: (window.x0, window.y0),
        target: whole,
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
            plane_a.op = RunOp::Replace {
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
            plane_b.op = RunOp::Replace {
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
            plane_a.op = RunOp::Replace {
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
            plane_b.op = RunOp::Replace {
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

    /// T4: `evaluate_glass_plan_soft` must not run a throwaway
    /// `prepare_with_options` that prematurely locks `BudgetSlot` or double-
    /// spends `order_budget`.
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
        // pane. Without the throwaway `prepare_with_options`, only `soft::backdrop`
        // (4 pieces) and final composite (4 pieces) spend budget (= 8 pieces).
        // With the throwaway `prepare_with_options`, it spends an extra pass
        // beforehand (12 pieces total) and exhausts `Budget::new(8)`!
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
        p_glass.op = RunOp::Replace {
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
        plane.op = RunOp::Replace {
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
