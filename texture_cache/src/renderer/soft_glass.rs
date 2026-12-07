//! Software glass-graph evaluation and composition-run rasterisation.

use std::sync::Arc;

use iced_animate::transform::Affine;
use iced_core::renderer::{self, Headless};
use iced_core::{Color, Point, Rectangle, Size, Vector, image};

use crate::texture_cache::TextureCache;

use super::core::NativePaint;
use super::placement::grid_of;
use super::tiny_skia::TinySkiaRenderer;
use super::{Backend, FrameEnd as _};

#[derive(Clone, Copy)]
enum SoftGroupDestination<'a> {
    Actual,
    Opening,
    Continued(&'a [u8]),
}

fn root_findings_point() -> Option<(i32, i32)> {
    static POINT: std::sync::OnceLock<Option<(i32, i32)>> = std::sync::OnceLock::new();
    *POINT.get_or_init(|| {
        let value = std::env::var("LUMINATE_TRACE_FINDINGS_ROOT_POINT").ok()?;
        let (x, y) = value.split_once(',')?;
        Some((x.parse().ok()?, y.parse().ok()?))
    })
}

impl TinySkiaRenderer {
    pub(super) fn prepare_glass_scene_soft(
        &mut self,
        run: &crate::glass_graph::Run,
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
    ) -> Result<Vec<crate::glass_graph::GlassPicture>, crate::glass_graph::ResolveError> {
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
        }
        let full = Rectangle::new(
            Point::new(prefix.grid.0 as f32, prefix.grid.1 as f32),
            Size::new(prefix.size.width as f32, prefix.size.height as f32),
        );
        let prepared = crate::context::prepare(&planes, to_device, self.core.scale_factor, full)
            .ok_or(ResolveError::InvalidPicture {
                region: Tile::new(0, 0, 0, 0),
                bytes: 0,
            })?;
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
                    crate::glass_graph::GlassBackdrop::Named(named) => Ok(named.filter_scale),
                    crate::glass_graph::GlassBackdrop::Prepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedTransparent => Ok(1.0),
                    crate::glass_graph::GlassBackdrop::Root => self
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
                    let crate::glass_graph::GlassBackdrop::Named(named) = &payload.backdrop else {
                        return Err(ResolveError::InvalidPicture { region, bytes: 0 });
                    };
                    let mut plane = named_source_plane(named)?;
                    let prepared = crate::context::prepare(
                        std::slice::from_ref(&plane),
                        to_device,
                        self.core.scale_factor,
                        Rectangle::new(
                            Point::new(region.x0 as f32, region.y0 as f32),
                            Size::new(
                                region.x0.abs_diff(region.x1) as f32,
                                region.y0.abs_diff(region.y1) as f32,
                            ),
                        ),
                    );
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
                        let logical = sampling.pixels.level_size(0);
                        let level = crate::snapshot::mip_level_for_read(
                            &current_read.read,
                            centre,
                            logical,
                        );
                        if level > 0
                            && let Some(mip_rect) = crate::snapshot::mip_window_for_read(
                                &current_read.read,
                                device_rect,
                                current_read.domain,
                                current_read.grid,
                                sampling.pixels.level_size(level),
                                crate::snapshot::MIP_WINDOW_HALO,
                            )
                            && let Some(mip) =
                                sampling.pixels.read_mip_window(self, level, mip_rect)
                        {
                            plane.bounds = plane.layer();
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
                if cache
                    .get(root, scene, node, &versions[node_index], frame)
                    .is_some()
                {
                    continue;
                }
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
                    crate::glass_graph::GlassBackdrop::Prepared(_)
                        | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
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
                    crate::glass_graph::GlassBackdrop::NamedTransparent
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
                                    .map(|identity| soft::Glass {
                                        identity,
                                        opacity: match run.elements[plane_idx].plane.op {
                                            crate::glass_graph::RunOp::Replace { opacity } => {
                                                opacity.clamp(0.0, 1.0)
                                            }
                                            crate::glass_graph::RunOp::Over => 1.0,
                                        },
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
                            &active_planes,
                            &active_glasses,
                            to_device,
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
        let pass2 = (|| -> Result<Vec<crate::glass_graph::GlassPicture>, ResolveError> {
            for &node_index in &plan.order {
                let node = &plan.nodes[node_index];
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
                        .get(root, scene, node, &versions[node_index], frame)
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
                    let pane = crate::glass_graph::reader_region(run, &glass.pieces, to_device)?;
                    let filtered = crate::glass_graph::soft::filter_inputs(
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
                    filtered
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
                    Some(filter) => self.post_filter_soft_group(
                        filter,
                        &stored,
                        to_device,
                        self.core.scale_factor,
                    )?,
                    None => Vec::new(),
                };
                stored.post = post.iter().map(|(_, cache)| cache.clone()).collect();
                let post_pictures: Vec<_> = post.into_iter().map(|(picture, _)| picture).collect();
                if is_nested_root {
                    cache.insert(
                        root,
                        scene,
                        node,
                        Arc::clone(&versions[node_index]),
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
            Ok(pictures)
        })();
        self.soft_segments.cache = cache;
        pass2
    }

    /// Freezes every texture sampled after a software run's ordering point.
    /// A cache handle may be re-recorded before presentation; a deferred
    /// run must retain the exact version it accepted, and an unavailable
    /// sample is an explicit render failure rather than transparent black.
    fn freeze_run_sources(
        &self,
        run: &mut crate::glass_graph::Run,
    ) -> Result<(), crate::TextureCacheId> {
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
                crate::glass_graph::GlassBackdrop::Prepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedTransparent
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
                crate::glass_graph::GlassBackdrop::Named(named) => {
                    named.cache = one(&self.store, &mut frozen, &named.cache, "named")?;
                }
                crate::glass_graph::GlassBackdrop::Prepared(published)
                | crate::glass_graph::GlassBackdrop::NamedPrepared(published) => {
                    for part in &mut published.picture.parts {
                        part.cache = one(&self.store, &mut frozen, &part.cache, "prepared part")?;
                    }
                }
                crate::glass_graph::GlassBackdrop::NamedTransparent
                | crate::glass_graph::GlassBackdrop::Root => {}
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
        history: &crate::tape::ResolveHistory,
        physical: Size<u32>,
        scale_factor: f32,
        released_deferred: &mut bool,
    ) -> crate::tape::ResolvedImages {
        use crate::glass_graph::AuthoredRunScope;
        use crate::tape::{ResolveHistory, ResolvedImages};

        let Some(mut deferred) = self.soft_segments.take(token) else {
            log::error!("software composition segment {token} has no retained run payload");
            return ResolvedImages::default();
        };
        *released_deferred = true;
        let first = deferred.authored_scope.and_then(AuthoredRunScope::first);
        let (rgba, continued, destination) = match history {
            ResolveHistory::Continued { scope, outside } => {
                let owner = deferred
                    .authored_scope
                    .expect("checked scope itinerary")
                    .root();
                (
                    Arc::clone(scope),
                    Some(crate::glass_graph::SoftHistory {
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
        self.soft_segments.prefix = Some(crate::glass_graph::SoftPrefix {
            rgba,
            authored_scope: first,
            continued,
            size: physical,
            grid: deferred.grid,
        });
        let resolved = crate::glass_graph::resolve_run(self, &mut deferred.run, deferred.to_device);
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
        use crate::tape::NativeReplay;

        self.store.trace_entries("before-soft-resolve");
        let mut released_deferred = false;
        if self.soft_segments.is_empty() {
            self.inner.end_frame(scale_factor);
        } else {
            let mut inner = std::mem::take(&mut self.inner);
            let itinerary = if self.soft_segments.may_replay_scope_history() {
                inner.history_itinerary(|token| self.soft_segments.scope(token))
            } else {
                Vec::new()
            };
            let mut companion =
                (!itinerary.is_empty()).then(|| self.store.pool.take(|| self.store.new_renderer()));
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
                    self.resolve_soft_segment(
                        token,
                        prefix,
                        &history,
                        physical,
                        scale_factor,
                        &mut released_deferred,
                    )
                },
            );
            if let Some(companion) = companion {
                self.store.pool.return_renderer(companion);
            }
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
        // lattice, mapped through the role's canonical pre-warp geometry.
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
                        GroupMode::FilteredGroup | GroupMode::NamedFilteredGroup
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
                if prefix.authored_scope.is_some()
                    || x < 0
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
        let Some(prepared) = crate::context::prepare_with_options(
            &active_planes,
            to_device,
            region_rect,
            Some(&paintings),
            Some(marker_index),
        ) else {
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
            crate::context::composite_over_rgba(
                &prepared,
                &active_planes,
                &groups,
                &|plane, px, py| {
                    if plane >= planes.len() {
                        return [0.0; 4];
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
                None,
                None,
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
        filter: &crate::glass_graph::GroupFilter,
        part: &crate::glass_graph::GroupFilterPart,
        filtered: &crate::glass_graph::GlassPicture,
        to_device: Affine,
        scale: f32,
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
        let prepared = crate::context::prepare(&planes, to_store, scale, full)
            .ok_or(ResolveError::InvalidPicture { region, bytes: 0 })?;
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
            if !part.streamed {
                let mut rgba =
                    vec![0_u8; source_size.width as usize * source_size.height as usize * 4];
                crate::context::composite_over_rgba(
                    &prepared,
                    &planes,
                    &groups,
                    &sample_rgba,
                    &mut rgba,
                    source_size,
                    (0, 0),
                    None,
                    None,
                );
                return soft::filter_job(&soft::Picture::new(region, rgba)?, job);
            }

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
        _scale: f32,
        prefix: &[u8],
        target: (Size<u32>, f32),
        grid: (i32, i32),
        destination: SoftGroupDestination<'_>,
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
        let Some(shown) = to_device.bounds_of(run.clip).intersection(&full) else {
            return Vec::new();
        };
        let paintings: Vec<usize> = grouped.roles.iter().map(|role| role.painting).collect();
        let groups: Vec<Option<crate::glass_graph::Group>> =
            grouped.roles.iter().map(|role| role.group).collect();
        let Some(prepared) =
            crate::context::prepare_with_options(&planes, to_device, shown, Some(&paintings), None)
        else {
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
                        GroupMode::FilteredGroup | GroupMode::NamedFilteredGroup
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
        let reader_maps: Vec<_> = grouped
            .roles
            .iter()
            .enumerate()
            .map(|(plane, role)| {
                let group = role.group.as_ref()?;
                if group.role != GroupRole::Reader {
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
        let (outside, under) = match destination {
            SoftGroupDestination::Actual => (None, None),
            SoftGroupDestination::Opening => (None, Some(prefix)),
            SoftGroupDestination::Continued(out) => (Some(out), None),
        };
        self.store.with_textures(&caches, |textures| {
            crate::context::composite_over_rgba(
                &prepared,
                &planes,
                &groups,
                &|plane, px, py| {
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
                outside,
                under,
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
        let scale = self.core.scale_factor * current.scale_factor();
        // Only what the target shows is rasterised: see `bounded`.
        let Some(shown) = self
            .core
            .shown_device()
            .and_then(|shown| to_device.bounds_of(clip).intersection(&shown))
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
                let projected = (iced_animate::transform::Homography::from(to_device)
                    * plane.transform.flatten())
                .bounds_of(plane.content);
                let Some(raster) = projected.intersection(&shown) else {
                    continue;
                };
                let centre = (
                    raster.x + raster.width * 0.5,
                    raster.y + raster.height * 0.5,
                );
                let logical = sampling.pixels.level_size(0);
                let level =
                    crate::snapshot::mip_level_for_read(&current_read.read, centre, logical);
                if level > 0
                    && let Some(mip_rect) = crate::snapshot::mip_window_for_read(
                        &current_read.read,
                        raster,
                        current_read.domain,
                        current_read.grid,
                        sampling.pixels.level_size(level),
                        crate::snapshot::MIP_WINDOW_HALO,
                    )
                    && let Some(mip) = sampling.pixels.read_mip_window(self, level, mip_rect)
                {
                    plane.bounds = plane.layer();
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
                // still stores them (finish pass RUNSON: glass_reach G5, the
                // source vanished).
                renderer.core.primitives.push(true);
                let to_device =
                    Affine::with_scale(renderer.core.scale_factor, renderer.core.scale_factor)
                        * Affine::from(renderer.core.transformations.current());
                // Every composition run folds over the actual destination
                // at its ordering boundary. Rendering an ordinary run over
                // transparent and SourceOver-inserting it later would add a
                // store and change D70/D71 rounding just as it does for
                // glass. Freeze all accepted source versions now, before
                // frame cleanup or a same-handle re-record can mutate them.
                let authored_scope = renderer.core.run.take_scope(&run);
                if run.elements.iter().any(|e| e.plane.glass.is_some()) {
                    renderer.store.mark_reader();
                } else if authored_scope.is_none() {
                    if let Some(planes) = run.planes() {
                        renderer.draw_context_soft(&planes, run.clip);
                    }
                    let _ = renderer.core.primitives.pop();
                    return;
                }
                let clip = run.clip;
                let scale = renderer.core.scale_factor
                    * renderer.core.transformations.current().scale_factor();
                if let Err(source) = renderer.freeze_run_sources(&mut run) {
                    log::error!(
                        "deferred software composition source {source:?} is unavailable at its \
                         ordering boundary; skipping run"
                    );
                    let _ = renderer.core.primitives.pop();
                    return;
                }
                let token = renderer.soft_segments.push(
                    run,
                    to_device,
                    scale,
                    grid_of(renderer.core.grid),
                    authored_scope,
                );
                renderer::Renderer::with_layer(renderer, clip, |renderer| {
                    renderer
                        .drawing_for(NativePaint::Structural)
                        .defer_segment(token);
                });
                let _ = renderer.core.primitives.pop();
            }
        });
    }
}
