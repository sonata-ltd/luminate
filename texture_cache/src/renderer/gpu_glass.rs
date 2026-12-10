//! Deferred WGPU glass runs: capture immutable inputs at draw time, then
//! evaluate against the actual prefix after previous iced work completes.
use super::{Affine, Rectangle, Size, WgpuCacheStore, WgpuRenderer, empty_reader};
use crate::context_gpu::{FrozenSources, RetainedOptions, RootPrefix};
use crate::glass_graph::{ReaderFailure, ResolveError, Tile, admit_run_with};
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

type ResolvedPicture = (crate::TextureCacheId, crate::glass_graph::gpu::Picture, u64);
type ResolvedPictures = [ResolvedPicture];
type NativeSample = Option<(
    std::sync::Arc<wgpu::TextureView>,
    crate::context_gpu::PlaneParams,
)>;

struct GlassRender<'a> {
    deferred: &'a DeferredGlass,
    pictures: &'a ResolvedPictures,
}

#[derive(Default)]
struct ExpandedGlass {
    planes: Vec<crate::ContextPlane>,
    roles: Vec<crate::glass_graph::GroupPlane>,
    samples: Vec<NativeSample>,
}

impl GlassRender<'_> {
    fn canonical_samples(
        &self,
        prepared: &crate::glass_graph::PreparedGroups,
    ) -> Result<Vec<NativeSample>, ReaderFailure> {
        let views = prepared
            .planes
            .iter()
            .zip(&prepared.roles)
            .map(|(plane, role)| {
                let Some(group) = &role.group else {
                    return Ok(self
                        .deferred
                        .frozen
                        .views
                        .get(&plane.cache.id())
                        .map(|(view, size)| (view.read(), *size)));
                };
                if matches!(
                    group.mode,
                    crate::glass_graph::GroupMode::FilteredGroup
                        | crate::glass_graph::GroupMode::MaskedFilteredGroup
                        | crate::glass_graph::GroupMode::NamedFilteredGroup
                ) && group.role == crate::glass_graph::GroupRole::Picture
                {
                    let glass = self.deferred.run.elements[role.original]
                        .plane
                        .glass
                        .as_ref()
                        .expect("filtered group payload");
                    let picture = self
                        .pictures
                        .iter()
                        .find(|(identity, _, _)| *identity == glass.identity)
                        .map(|(_, picture, _)| picture)
                        .ok_or_else(|| {
                            ResolveError::MissingNested {
                                glass: group.identity,
                                px: self.deferred.grid[0],
                                py: self.deferred.grid[1],
                            }
                            .for_reader(glass.identity)
                        })?;
                    let post = role
                        .post
                        .and_then(|post| picture.post.get(post))
                        .ok_or_else(|| {
                            ResolveError::MissingNested {
                                glass: group.identity,
                                px: self.deferred.grid[0],
                                py: self.deferred.grid[1],
                            }
                            .for_reader(glass.identity)
                        })?;
                    return Ok(post.stored.singular().map(|part| {
                        (
                            part.view.read(),
                            Size::new(
                                u32::try_from(part.storage.x1 - part.storage.x0).unwrap_or(0),
                                u32::try_from(part.storage.y1 - part.storage.y0).unwrap_or(0),
                            ),
                        )
                    }));
                }
                Ok(self
                    .deferred
                    .frozen
                    .views
                    .get(&plane.cache.id())
                    .map(|(view, size)| (view.read(), *size)))
            })
            .collect::<Result<Vec<_>, ReaderFailure>>()?;
        let canonical = {
            let _span = crate::timing::cpu_span("GPU DeferredGlass shading reads");
            crate::context_gpu::ContextPrimitive::shading_reads(
                &prepared.planes,
                self.deferred.to_device,
                &views,
            )
        };
        Ok(canonical)
    }
    fn expand_reader(
        &self,
        index: usize,
        role: &crate::glass_graph::GroupPlane,
        prepared: &crate::glass_graph::PreparedGroups,
        canonical: &[NativeSample],
        expanded: &mut ExpandedGlass,
    ) -> Result<(), ResolveError> {
        let glass = self.deferred.run.elements[role.original]
            .plane
            .glass
            .as_ref()
            .expect("reader payload");
        let group = role.group.as_ref().expect("expanded Reader role");
        if group.mode == crate::glass_graph::GroupMode::MaskedFilteredGroup {
            let reader_mask = glass
                .post_filter
                .as_ref()
                .map(|filter| filter.reader_mask.as_slice())
                .unwrap_or_default();
            let (mask_planes, mask_samples) = crate::glass_graph::gpu::expand_reader_alpha_mask(
                reader_mask,
                &prepared.planes[index],
                self.deferred.to_device,
                &self.deferred.frozen,
                index,
                self.deferred.grid,
            )?;
            for (mask_plane, mask_sample) in mask_planes.into_iter().zip(mask_samples) {
                expanded.planes.push(mask_plane);
                expanded.roles.push(role.clone());
                expanded.samples.push(mask_sample);
            }
            return Ok(());
        }
        let picture = self
            .pictures
            .iter()
            .find(|(identity, _, _)| *identity == glass.identity)
            .map(|(_, picture, _)| picture)
            .ok_or(ResolveError::MissingNested {
                glass: index,
                px: self.deferred.grid[0],
                py: self.deferred.grid[1],
            })?;
        let (reader_planes, reader_samples) = crate::glass_graph::gpu::multipart_role(
            &picture.stored,
            &prepared.planes[index],
            self.deferred.to_device,
            crate::glass_graph::gpu::RetainedMap::GlobalF,
            canonical[index].as_ref().map(|(_, params)| params),
        )?;
        // A standalone named Reader at unit opacity can composite its
        // complete F as an ordinary Over sample. The named group fold
        // applies any fractional authored opacity to F and its alpha.
        // Check every role because the Reader and Picture may be separate.
        let standalone_named = group.opacity == 1.0
            && group.blend.is_normal()
            && glass.picture.is_none()
            && glass.post_filter.is_none()
            && matches!(
                &glass.backdrop,
                crate::glass_graph::GlassBackdrop::Named(_)
                    | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedTransparent
            )
            && !prepared.roles.iter().any(|candidate| {
                candidate.group.as_ref().is_some_and(|candidate| {
                    candidate.identity == group.identity
                        && candidate.role == crate::glass_graph::GroupRole::Picture
                })
            });
        for (plane, sample) in reader_planes.into_iter().zip(reader_samples) {
            expanded.planes.push(plane);
            let mut final_role = role.clone();
            if standalone_named {
                final_role.group = None;
            }
            expanded.roles.push(final_role);
            expanded.samples.push(sample);
        }
        Ok(())
    }
    fn expand_picture(
        &self,
        index: usize,
        role: &crate::glass_graph::GroupPlane,
        prepared: &crate::glass_graph::PreparedGroups,
        canonical: &[NativeSample],
        expanded: &mut ExpandedGlass,
    ) -> Result<(), ResolveError> {
        let glass = self.deferred.run.elements[role.original]
            .plane
            .glass
            .as_ref()
            .expect("filtered picture payload");
        let picture = self
            .pictures
            .iter()
            .find(|(identity, _, _)| *identity == glass.identity)
            .map(|(_, picture, _)| picture)
            .ok_or(ResolveError::MissingNested {
                glass: index,
                px: self.deferred.grid[0],
                py: self.deferred.grid[1],
            })?;
        let post = role.post.and_then(|post| picture.post.get(post)).ok_or(
            ResolveError::MissingNested {
                glass: index,
                px: self.deferred.grid[0],
                py: self.deferred.grid[1],
            },
        )?;
        if post.stored.singular().is_some() {
            expanded.planes.push(prepared.planes[index].clone());
            expanded.roles.push(role.clone());
            expanded.samples.push(canonical[index].clone());
            return Ok(());
        }
        let (picture_planes, picture_samples) = crate::glass_graph::gpu::multipart_role(
            &post.stored,
            &prepared.planes[index],
            self.deferred.to_device,
            crate::glass_graph::gpu::RetainedMap::RoleG,
            canonical[index].as_ref().map(|(_, params)| params),
        )?;
        for (plane, sample) in picture_planes.into_iter().zip(picture_samples) {
            expanded.planes.push(plane);
            expanded.roles.push(role.clone());
            expanded.samples.push(sample);
        }
        Ok(())
    }
    fn expand(&self) -> Result<ExpandedGlass, ReaderFailure> {
        let prepared = {
            let _span = crate::timing::cpu_span("GPU DeferredGlass prepare group planes");
            crate::glass_graph::prepare_group_planes(&self.deferred.run).map_err(|error| {
                crate::glass_graph::attribute_run_error(&self.deferred.run, error)
            })?
        };
        let canonical = self.canonical_samples(&prepared)?;
        let mut expanded = ExpandedGlass::default();
        let expand_span = crate::timing::cpu_span("GPU DeferredGlass expand retained roles");
        for (index, role) in prepared.roles.iter().enumerate() {
            let group = role.group.as_ref();
            let expanded_role =
                if group.is_some_and(|group| group.role == crate::glass_graph::GroupRole::Reader) {
                    self.expand_reader(index, role, &prepared, &canonical, &mut expanded)
                } else if group.is_some_and(|group| {
                    matches!(
                        group.mode,
                        crate::glass_graph::GroupMode::FilteredGroup
                            | crate::glass_graph::GroupMode::MaskedFilteredGroup
                            | crate::glass_graph::GroupMode::NamedFilteredGroup
                    ) && group.role == crate::glass_graph::GroupRole::Picture
                }) {
                    self.expand_picture(index, role, &prepared, &canonical, &mut expanded)
                } else {
                    expanded.planes.push(prepared.planes[index].clone());
                    expanded.roles.push(role.clone());
                    expanded.samples.push(canonical[index].clone());
                    continue;
                };
            expanded_role.map_err(|error| {
                error.for_reader(
                    self.deferred.run.elements[role.original]
                        .plane
                        .glass
                        .as_ref()
                        .expect("group payload")
                        .identity,
                )
            })?;
        }
        drop(expand_span);
        Ok(expanded)
    }
}

impl WgpuRenderer {
    /// Resolves the pooled mip window of every minified named snapshot
    /// read in `run` (`NamedSource::mip`), over the device region the
    /// named backdrop draws, as the software path does at evaluation: the
    /// deferred GPU evaluation has no renderer to reduce mips with.
    fn resolve_named_mips(&mut self, run: &mut crate::glass_graph::Run, to_device: Affine) {
        let mut regions: Vec<(crate::TextureCacheId, Tile)> = Vec::new();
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
                match regions.iter_mut().find(|(id, _)| *id == glass.identity) {
                    Some((_, union)) => *union = union.union(region),
                    None => regions.push((glass.identity, region)),
                }
            }
            reads.push((index, glass.identity));
        }
        for (index, identity) in reads {
            let Some(region) = regions
                .iter()
                .find(|(id, _)| *id == identity)
                .map(|(_, region)| *region)
            else {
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
            let Some(sampling) = named.snapshot.clone() else {
                continue;
            };
            let Ok(plane) = crate::glass_graph::named_source_plane(named) else {
                continue;
            };
            let Some(read) = crate::sampling::WindowRead::new(&plane, to_device, named.size) else {
                continue;
            };
            let device = Rectangle::new(
                iced_core::Point::new(region.x0 as f32, region.y0 as f32),
                Size::new(
                    region.x0.abs_diff(region.x1) as f32,
                    region.y0.abs_diff(region.y1) as f32,
                ),
            );
            let centre = (
                f32::midpoint(region.x0 as f32, region.x1 as f32),
                f32::midpoint(region.y0 as f32, region.y1 as f32),
            );
            let Some((mip, bounds)) = sampling.resolve_mip_window(
                self,
                &read.read,
                read.domain,
                read.grid,
                device,
                centre,
                plane.layer(),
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

    /// Resolves pooled mip windows on non-glass deferred planes carrying a
    /// version-owned snapshot (matching `draw_context_gpu`).
    fn resolve_plane_mips(
        &mut self,
        run: &mut crate::glass_graph::Run,
        to_device: Affine,
        shown: Rectangle,
    ) {
        for element in &mut run.elements {
            let plane = &mut element.plane;
            if plane.glass.is_some() {
                continue;
            }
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
        self.resolve_plane_mips(&mut run, to_device, shown);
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
                    for part in &filter.reader_mask {
                        if let Some((view, size)) =
                            self.store.alpha_mask_stored(part.mask.handle.id())
                        {
                            frozen.capture_mask(part.mask.handle.id(), view, size);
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
    pub(super) fn grid(&self) -> [i32; 2] {
        self.grid
    }

    pub(super) fn needs_root_prefix(&self) -> bool {
        self.run.elements.iter().any(|element| {
            element.plane.glass.as_ref().is_some_and(|glass| {
                matches!(glass.backdrop, crate::glass_graph::GlassBackdrop::Root)
            })
        })
    }

    pub(super) fn trace_prefix_provenance(
        &self,
        ordinal: usize,
        prefix_is_clear: bool,
        target: &wgpu::TextureView,
        background: iced_core::Color,
    ) {
        log::trace!(
            target: "iced_texture_cache::glass",
            "GPU glass segment {ordinal}: root={:?} elements={} prefix_is_clear={prefix_is_clear} \
             target={:?} background={background:?} grid={:?} shown={:?}",
            self.run.root.id(),
            self.run.elements.len(),
            target.texture().size(),
            self.grid,
            self.shown,
        );
    }

    fn output_region(&self, size: Size<u32>) -> Tile {
        // Add the complete unsigned extent before narrowing the selected
        // endpoint. The minimum is within i32: the shown endpoint is i32,
        // while an i32 origin plus a nonnegative extent cannot go below it.
        let end = |shown: f32, origin: i32, extent: u32| {
            i32::try_from(i64::from(shown.ceil() as i32).min(i64::from(origin) + i64::from(extent)))
                .expect("shown output endpoint fits the signed target lattice")
        };
        Tile::new(
            (self.shown.x.floor() as i32).max(self.grid[0]),
            (self.shown.y.floor() as i32).max(self.grid[1]),
            end(self.shown.x + self.shown.width, self.grid[0], size.width),
            end(self.shown.y + self.shown.height, self.grid[1], size.height),
        )
    }

    fn publish_pictures(
        &self,
        store: &std::sync::Arc<WgpuCacheStore>,
        pictures: &ResolvedPictures,
    ) -> Result<(), ReaderFailure> {
        let _span = crate::timing::cpu_span("GPU DeferredGlass publish pictures");
        let mut publications = Vec::new();
        for (identity, picture, semantic_version) in pictures {
            let payload = self
                .run
                .elements
                .iter()
                .filter_map(|element| element.plane.glass.as_ref())
                .find(|glass| glass.identity == *identity)
                .expect("evaluated glass identity belongs to its run");
            let Some(publication) = payload.publication.clone() else {
                continue;
            };
            if matches!(
                payload.backdrop,
                crate::glass_graph::GlassBackdrop::Prepared(_)
                    | crate::glass_graph::GlassBackdrop::NamedPrepared(_)
            ) {
                // A capture replays an immutable prior F in another lattice;
                // it must not replace the live pane's publication with that
                // partial capture, nor change the token seen by later parts.
                continue;
            }
            let mut parts = Vec::with_capacity(picture.stored.parts.len());
            for part in picture.stored.parts.iter() {
                let width = u32::try_from(part.storage.x1 - part.storage.x0).ok();
                let height = u32::try_from(part.storage.y1 - part.storage.y0).ok();
                let Some(size) = width
                    .zip(height)
                    .map(|(width, height)| Size::new(width, height))
                else {
                    return Err(ResolveError::InvalidPicture {
                        region: picture.stored.region,
                        bytes: 0,
                    }
                    .for_reader(*identity));
                };
                let cache = crate::TextureCache::new();
                if !store.store_glass_view(&cache, part.view.clone(), size) {
                    return Err(ResolveError::Allocation {
                        region: picture.stored.region,
                        bytes: 0,
                    }
                    .for_reader(*identity));
                }
                parts.push(crate::glass_graph::GlassPicturePart {
                    cache,
                    to_device: crate::read::Map64::translate(
                        f64::from(part.storage.x0),
                        f64::from(part.storage.y0),
                    ),
                    size,
                    storage: [
                        part.storage.x0,
                        part.storage.y0,
                        part.storage.x1,
                        part.storage.y1,
                    ],
                    owned: [part.owned.x0, part.owned.y0, part.owned.x1, part.owned.y1],
                });
            }
            let (source_epoch, placement_epoch) = match &payload.backdrop {
                crate::glass_graph::GlassBackdrop::Named(named) => {
                    (named.epoch, named.placement_epoch)
                }
                crate::glass_graph::GlassBackdrop::Prepared(published)
                | crate::glass_graph::GlassBackdrop::NamedPrepared(published) => {
                    (published.source_epoch, published.placement_epoch)
                }
                crate::glass_graph::GlassBackdrop::NamedTransparent
                | crate::glass_graph::GlassBackdrop::Root => (*semantic_version, 0),
            };
            publications.push((
                publication,
                crate::glass_graph::PublishedGlass {
                    reader_to_device: crate::read::Map64::from_affine(self.to_device)
                        .then_after(crate::read::Map64::from_plane(payload.reader.transform)),
                    picture: crate::glass_graph::GlassPicture {
                        parts,
                        region: [
                            picture.stored.region.x0,
                            picture.stored.region.y0,
                            picture.stored.region.x1,
                            picture.stored.region.y1,
                        ],
                        post: Vec::new(),
                    },
                    source_epoch,
                    placement_epoch,
                    semantic_version: *semantic_version,
                },
            ));
        }
        for (publication, picture) in publications {
            publication.publish(picture);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_frame(
        &self,
        store: &std::sync::Arc<WgpuCacheStore>,
        cache: &mut crate::glass_graph::RunCache<crate::glass_graph::gpu::Picture>,
        frame: u64,
        target: &wgpu::TextureView,
        prefix: &mut Option<RootPrefix>,
        clear: [f32; 4],
        budget: &mut iced_animate::transform::scene::Budget,
    ) -> Result<(Tile, ExpandedGlass), ReaderFailure> {
        let size = Size::new(target.texture().width(), target.texture().height());
        if !self.run.has_glass() {
            let region = self.output_region(size);
            let expanded = if region.x1 > region.x0 && region.y1 > region.y0 {
                GlassRender {
                    deferred: self,
                    pictures: &[],
                }
                .expand()?
            } else {
                ExpandedGlass::default()
            };
            return Ok((region, expanded));
        }
        let whole = Tile::from_grid(self.grid, size)?;
        let scene =
            crate::glass_graph::gpu::prepare_scene(&self.run, self.to_device, whole, &self.frozen)?;
        // Copy only the part of the target the root backdrops read.
        if let Some(needed) = crate::glass_graph::root_input_region(&self.run, &scene)
            .and_then(|needed| needed.intersect(whole))
        {
            let covered = prefix.as_ref().is_some_and(|held| {
                Tile::from_grid(held.grid, held.size)
                    .is_ok_and(|held| held.intersect(needed) == Some(needed))
            });
            if !covered {
                let _span = crate::timing::cpu_span("GPU DeferredGlass capture prefix");
                *prefix = Some(RootPrefix::capture_window(
                    store.gpu(),
                    target,
                    self.grid,
                    [needed.x0.abs_diff(whole.x0), needed.y0.abs_diff(whole.y0)],
                    Size::new(needed.x0.abs_diff(needed.x1), needed.y0.abs_diff(needed.y1)),
                ));
            }
        }
        if let Some(prefix) = prefix.as_mut() {
            prefix.clear = clear;
        }
        let pictures = {
            let _span = crate::timing::cpu_span("GPU DeferredGlass evaluate run");
            crate::glass_graph::gpu::evaluate_run_with_named_keys(
                store,
                cache,
                frame,
                &self.run,
                &scene,
                self.to_device,
                prefix.as_ref(),
                &self.frozen,
                &self.named_keys,
                budget,
            )?
        };
        // Publication commits only after every backdrop of the run has
        // evaluated. The registered cache holds the GPU view itself.
        let region = self.output_region(size);
        let expanded = if region.x1 > region.x0 && region.y1 > region.y0 {
            GlassRender {
                deferred: self,
                pictures: &pictures,
            }
            .expand()?
        } else {
            ExpandedGlass::default()
        };
        self.publish_pictures(store, &pictures)?;
        Ok((region, expanded))
    }

    /// Evaluates and draws the run over `target`. `retained_prefix` is a
    /// copy of the whole target when the caller already holds one. `clear`
    /// is the colour `target` was cleared to (see `RetainedOptions::clear`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render(
        &self,
        store: &std::sync::Arc<WgpuCacheStore>,
        cache: &mut crate::glass_graph::RunCache<crate::glass_graph::gpu::Picture>,
        frame: u64,
        target: &wgpu::TextureView,
        retained_prefix: Option<RootPrefix>,
        clear: iced_core::Color,
        budget: &mut iced_animate::transform::scene::Budget,
    ) -> Result<(), ResolveError> {
        let _render_span = crate::timing::cpu_span("GPU DeferredGlass render total");
        let clear = iced_graphics::color::pack(clear).components();
        let mut prefix = retained_prefix;
        let Some((
            region,
            ExpandedGlass {
                planes,
                roles,
                samples,
            },
        )) = admit_run_with(&self.run, |elements| {
            let candidate = match elements {
                std::borrow::Cow::Borrowed(_) => std::borrow::Cow::Borrowed(self),
                std::borrow::Cow::Owned(elements) => {
                    let mut cloned = self.clone();
                    cloned.run.elements.clone_from(elements);
                    std::borrow::Cow::Owned(cloned)
                }
            };
            candidate.prepare_frame(store, cache, frame, target, &mut prefix, clear, budget)
        })?
        else {
            return Ok(());
        };
        if region.x1 <= region.x0 || region.y1 <= region.y0 {
            return Ok(());
        }
        let painting: Vec<usize> = roles.iter().map(|role| role.painting).collect();
        let ops: Vec<_> = planes.iter().map(|p| p.op).collect();
        let groups: Vec<_> = roles.iter().map(|role| role.group).collect();
        let _span = crate::timing::cpu_span("GPU DeferredGlass render retained");
        crate::context_gpu::render_retained_planes(
            store.gpu(),
            &RetainedOptions {
                planes: &planes,
                to_device: self.to_device,
                painting_order: Some(&painting),
                marker: None,
                ops: &ops,
                groups: &groups,
                shaded: &samples,
                clear_target: false,
                clear,
                region,
                grid: self.grid,
            },
            target,
            budget,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glass_graph::{GlassBackdrop, GlassPlane, Run, RunElement, RunOp};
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
        plane.op = RunOp::Replace {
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
