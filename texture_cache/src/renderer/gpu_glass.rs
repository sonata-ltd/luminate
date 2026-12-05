//! Deferred WGPU glass runs: capture immutable inputs at draw time, then
//! evaluate against the actual prefix after previous iced work completes.
use super::{Affine, Rectangle, Size, WgpuCacheStore, WgpuRenderer};
use crate::context_gpu::{FrozenSources, RootPrefix};
use crate::glass_graph::gpu::ReaderFailure;
use crate::glass_graph::{ReaderBudget, ResolveError, Tile};
use iced_wgpu::wgpu;
use num_traits::One as _;

#[path = "empty_reader.rs"]
mod empty_reader;

#[derive(Clone)]
pub(super) struct DeferredGlass {
    run: crate::runs::Run,
    to_device: Affine,
    shown: Rectangle,
    grid: [i32; 2],
    frozen: FrozenSources,
    named_keys: crate::glass_graph::gpu::named_cache::Keys,
    authored_scope: Option<crate::runs::AuthoredRunScope>,
}

type NamedGroup = (crate::TextureCacheId, Vec<usize>);

fn named_snapshot_groups(run: &crate::runs::Run) -> Vec<NamedGroup> {
    let mut groups: Vec<NamedGroup> = Vec::new();
    for (piece, element) in run.elements.iter().enumerate() {
        let Some(glass) = &element.plane.glass else {
            continue;
        };
        if !matches!(glass.backdrop, crate::runs::GlassBackdrop::Named(_)) {
            continue;
        }
        if let Some((_, pieces)) = groups.iter_mut().find(|(id, _)| *id == glass.identity) {
            pieces.push(piece);
        } else {
            groups.push((glass.identity, vec![piece]));
        }
    }
    groups
}

fn snapshot_plan(
    run: &crate::runs::Run,
    pieces: &[usize],
) -> Result<Option<crate::effect::FrostPlan>, ResolveError> {
    let mut plan = None::<crate::effect::FrostPlan>;
    for &piece in pieces {
        let glass = run.elements[piece]
            .plane
            .glass
            .as_ref()
            .expect("named group");
        let crate::runs::GlassBackdrop::Named(named) = &glass.backdrop else {
            unreachable!()
        };
        if named.snapshot.is_some() {
            let current = crate::effect::FrostPlan::resolve(&glass.frost, named.filter_scale)
                .ok_or(ResolveError::InvalidFilter)?;
            if plan
                .as_ref()
                .is_some_and(|previous| previous.key(named.source) != current.key(named.source))
            {
                return Err(ResolveError::InvalidFilter);
            }
            plan = Some(current);
        }
    }
    Ok(plan)
}

fn snapshot_windows(
    run: &crate::runs::Run,
    pieces: &[usize],
    to_device: Affine,
    regions: &[(usize, Tile)],
    plan: &crate::effect::FrostPlan,
) -> Result<Vec<Tile>, ResolveError> {
    let pane = crate::glass_graph::reader_region(run, pieces, to_device)?;
    let glass = run.elements[regions[0].0]
        .plane
        .glass
        .as_ref()
        .expect("named reader");
    if glass.mirror {
        return Ok(vec![pane]);
    }
    let sources: Vec<_> = regions.iter().map(|(_, region)| *region).collect();
    Ok(crate::glass_graph::storage_windows(pane, plan, &sources))
}

fn apply_snapshot_areas(
    run: &mut crate::runs::Run,
    areas: Vec<(usize, crate::context::SnapshotArea, bool)>,
    active_readers: usize,
) -> bool {
    // A promoted primary changes the source grid and drops the original
    // window ownership. Only a lone active reader can use that grid.
    let can_promote = active_readers == 1 && areas.len() == 1;
    for (piece, area, uniform) in areas {
        let Some(crate::runs::GlassBackdrop::Named(named)) = run.elements[piece]
            .plane
            .glass
            .as_mut()
            .map(|glass| &mut glass.backdrop)
        else {
            return false;
        };
        if can_promote && uniform {
            let layer = Rectangle::new(
                iced_core::Point::new(area.origin.0 as f32, area.origin.1 as f32),
                Size::new(area.size.width as f32, area.size.height as f32),
            );
            let Some(sample_read) = crate::read::ReadMap::new(
                crate::read::Map64::from_affine(Affine::IDENTITY),
                layer,
                (area.size.width as f32, area.size.height as f32),
            ) else {
                return false;
            };
            named.cache = area.cache;
            named.size = area.size;
            named.source_scale = 1.0;
            named.window = None;
            named.sample_owned = None;
            named.sample_read = Some(sample_read);
            named.snapshot = None;
            named.source_clip = None;
        } else {
            named.snapshot_areas.push(area);
        }
    }
    true
}

type ResolvedPicture = (crate::TextureCacheId, crate::glass_graph::gpu::Picture, u64);
type ResolvedPictures = [ResolvedPicture];
type NativeSample = Option<(
    std::sync::Arc<wgpu::TextureView>,
    crate::context_gpu::PlaneParams,
)>;
type NativeArea = Option<(crate::stored_view::ReadView, (i32, i32))>;

struct GlassRender<'a> {
    deferred: &'a DeferredGlass,
    store: &'a std::sync::Arc<WgpuCacheStore>,
    pictures: &'a ResolvedPictures,
    region: Tile,
    size: Size<u32>,
}

#[derive(Default)]
struct ExpandedGlass {
    planes: Vec<crate::ContextPlane>,
    roles: Vec<crate::glass_graph::GroupPlane>,
    samples: Vec<NativeSample>,
    areas: Vec<NativeArea>,
}

impl GlassRender<'_> {
    fn final_area(
        &self,
        stored: &crate::glass_graph::gpu::StoredPicture,
        role: &crate::ContextPlane,
        placement: crate::glass_graph::gpu::RetainedMap,
        canonical: Option<&crate::context_gpu::PlaneParams>,
    ) -> Result<NativeArea, ResolveError> {
        let geometry = if role.warp.is_some() {
            let (_, samples) = crate::glass_graph::gpu::multipart_role(
                stored,
                role,
                self.deferred.to_device,
                placement,
                canonical,
            )?;
            let Some((_, params)) = samples.iter().flatten().next() else {
                return Err(ResolveError::InvalidPicture {
                    region: self.region,
                    bytes: 0,
                });
            };
            let read = params.source_read();
            Some((read, Some(params.footprint_mapping())))
        } else {
            crate::glass_graph::gpu::retained_role_read(
                stored,
                role,
                self.deferred.to_device,
                placement,
                canonical,
            )
            .map(|read| (read, None))
        };
        let Some((read, mapped)) = geometry else {
            return Ok(None);
        };
        let Some(area) = crate::glass_graph::gpu::prepare_snapshot_geometry(
            self.store,
            &stored.sampling,
            read,
            (self.region.x0, self.region.y0),
            self.size,
            mapped,
            role.filter,
            role.sample_family,
        )?
        else {
            return Ok(None);
        };
        let (view, size) =
            self.store
                .read_view_and_size(area.cache.id())
                .ok_or(ResolveError::InvalidPicture {
                    region: self.region,
                    bytes: 0,
                })?;
        if size != area.size {
            return Err(ResolveError::InvalidPicture {
                region: self.region,
                bytes: 0,
            });
        }
        if view.has_area_samples() {
            crate::diagnostics::add(|local| &local.final_reader_footprint_samples, 1);
        }
        Ok(Some((view, area.origin)))
    }
    fn canonical_samples(
        &self,
        prepared: &crate::glass_graph::PreparedGroups,
    ) -> Result<Vec<NativeSample>, ResolveError> {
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
                    crate::coverage::run::GroupMode::FilteredGroup
                        | crate::coverage::run::GroupMode::NamedFilteredGroup
                ) && group.role == crate::coverage::run::GroupRole::Picture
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
                        .ok_or(ResolveError::MissingNested {
                            glass: group.identity,
                            px: self.deferred.grid[0],
                            py: self.deferred.grid[1],
                        })?;
                    let post = role.post.and_then(|post| picture.post.get(post)).ok_or(
                        ResolveError::MissingNested {
                            glass: group.identity,
                            px: self.deferred.grid[0],
                            py: self.deferred.grid[1],
                        },
                    )?;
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
            .collect::<Result<Vec<_>, ResolveError>>()?;
        let canonical = {
            let _span = crate::timing::cpu_span("GPU DeferredGlass shading reads");
            crate::context_gpu::ContextPrimitive::shading_reads(
                &prepared.planes,
                self.deferred.to_device,
                views,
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
        let area = self.final_area(
            &picture.stored,
            &prepared.planes[index],
            crate::glass_graph::gpu::RetainedMap::GlobalF,
            canonical[index].as_ref().map(|(_, params)| params),
        )?;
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
        let group = role.group.as_ref().expect("expanded Reader role");
        let standalone_named = group.opacity.is_one()
            && glass.picture.is_none()
            && glass.post_filter.is_none()
            && matches!(
                &glass.backdrop,
                crate::runs::GlassBackdrop::Named(_)
                    | crate::runs::GlassBackdrop::NamedPrepared(_)
                    | crate::runs::GlassBackdrop::NamedTransparent
            )
            && !prepared.roles.iter().any(|candidate| {
                candidate.group.as_ref().is_some_and(|candidate| {
                    candidate.identity == group.identity
                        && candidate.role == crate::coverage::run::GroupRole::Picture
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
            expanded.areas.push(area.clone());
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
        let area = self.final_area(
            &post.stored,
            &prepared.planes[index],
            crate::glass_graph::gpu::RetainedMap::RoleG,
            canonical[index].as_ref().map(|(_, params)| params),
        )?;
        if post.stored.singular().is_some() {
            expanded.planes.push(prepared.planes[index].clone());
            expanded.roles.push(role.clone());
            expanded.samples.push(canonical[index].clone());
            expanded.areas.push(area);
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
            expanded.areas.push(area.clone());
        }
        Ok(())
    }
    fn expand(&self) -> Result<ExpandedGlass, ReaderFailure> {
        let prepared = {
            let _span = crate::timing::cpu_span("GPU DeferredGlass prepare group planes");
            crate::glass_graph::prepare_group_planes(&self.deferred.run)?
        };
        let canonical = self.canonical_samples(&prepared)?;
        let mut expanded = ExpandedGlass::default();
        let expand_span = crate::timing::cpu_span("GPU DeferredGlass expand retained roles");
        for (index, role) in prepared.roles.iter().enumerate() {
            let group = role.group.as_ref();
            let expanded_role = if group
                .is_some_and(|group| group.role == crate::coverage::run::GroupRole::Reader)
            {
                self.expand_reader(index, role, &prepared, &canonical, &mut expanded)
            } else if group.is_some_and(|group| {
                matches!(
                    group.mode,
                    crate::coverage::run::GroupMode::FilteredGroup
                        | crate::coverage::run::GroupMode::NamedFilteredGroup
                ) && group.role == crate::coverage::run::GroupRole::Picture
            }) {
                self.expand_picture(index, role, &prepared, &canonical, &mut expanded)
            } else {
                expanded.planes.push(prepared.planes[index].clone());
                expanded.roles.push(role.clone());
                expanded.samples.push(canonical[index].clone());
                expanded.areas.push(None);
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
    fn prepare_named_snapshot_areas(&mut self, run: &mut crate::runs::Run, to_device: Affine) {
        let mut budget = ReaderBudget::default();
        let mut rejected = std::collections::HashSet::new();
        for (identity, pieces) in named_snapshot_groups(run) {
            let mut candidate = budget;
            match self.prepare_named_snapshot_group(
                run,
                to_device,
                identity,
                &pieces,
                &mut candidate,
            ) {
                Ok(()) => budget = candidate,
                Err(error) => {
                    log::error!("omitting wgpu glass reader {identity}: {error}");
                    rejected.insert(identity);
                }
            }
        }
        run.elements.retain(|element| {
            element
                .plane
                .glass
                .as_ref()
                .is_none_or(|glass| !rejected.contains(&glass.identity))
        });
    }

    fn prepare_named_snapshot_group(
        &mut self,
        run: &mut crate::runs::Run,
        to_device: Affine,
        identity: crate::TextureCacheId,
        pieces: &[usize],
        budget: &mut ReaderBudget,
    ) -> Result<(), ResolveError> {
        let Some(plan) = snapshot_plan(run, pieces)? else {
            return Ok(());
        };
        let regions =
            crate::glass_graph::reader_piece_regions(run, pieces, to_device, Some(&plan))?;
        let inputs = snapshot_windows(run, pieces, to_device, &regions, &plan)?;
        // Every storage window keeps its own immutable AREA result. A sparse
        // input therefore retains its original point-sampling map throughout.
        let active_readers = inputs.len().saturating_mul(regions.len());
        let sparse = inputs.len() > 1;
        let windows = inputs.iter().flat_map(|input| {
            regions
                .iter()
                .map(move |&(piece, region)| (piece, if sparse { *input } else { region }))
        });
        let mut jobs = Vec::new();
        for (piece, region) in windows {
            let Some(crate::runs::GlassBackdrop::Named(named)) = run.elements[piece]
                .plane
                .glass
                .as_mut()
                .map(|glass| &mut glass.backdrop)
            else {
                return Err(ResolveError::InvalidPicture { region, bytes: 0 });
            };
            let Some(sampling) = named.snapshot.clone() else {
                continue;
            };
            let source = crate::glass_graph::named_source_plane(named)?;
            let Some(read) = crate::sampling::WindowRead::new(&source, to_device, named.size)
                .map(|read| read.read)
            else {
                return Err(ResolveError::InvalidPicture { region, bytes: 0 });
            };
            let size = Size::new(region.x1.abs_diff(region.x0), region.y1.abs_diff(region.y0));
            let allocation = if self.store.fits(size) {
                budget.snapshot_area(region, identity)
            } else {
                Err(ResolveError::Allocation { region, bytes: 0 })
            };
            if let Err(error) = allocation {
                // With a constant homogeneous denominator the whole lattice has
                // one footprint class and visibility. For a fully visible Point
                // the secondary AREA texture is never sampled at any texel.
                let point_only = read
                    .area_input((i64::from(region.x0), i64::from(region.y0)), named.size)
                    .filter(|input| input.h[6] == 0. && input.h[7] == 0.)
                    .and_then(|input| crate::snapshot_stencil::classify(&input))
                    == Some((crate::snapshot_stencil::Class::Point, 1.0));
                if !point_only {
                    return Err(error);
                }
                named.snapshot = None;
                continue;
            }
            let uniform =
                crate::snapshot_mip::uniformly_minified(read, (region.x0, region.y0), size)
                    == Some(true);
            jobs.push((
                piece,
                region,
                sampling,
                read,
                size,
                uniform,
                source.filter,
                source.sample_family,
            ));
        }
        // Commit prepared surfaces together. On any failure the caller
        // omits all pieces of this identity and rolls back its budget.
        let mut areas = Vec::with_capacity(jobs.len());
        for (piece, region, sampling, read, size, uniform, quality, family) in jobs {
            let key = crate::snapshot_mip::RasterKey {
                store: self.store.area_identity(),
                geometry: crate::snapshot_footprint_gpu::Key {
                    read,
                    mapping: bytemuck::Zeroable::zeroed(),
                    origin: (region.x0, region.y0),
                    size,
                },
                source_clip: sampling.source_clip,
                quality,
                family,
            };
            let Some(stored) = self.store.prepare_snapshot_result(&sampling, key, false) else {
                return Err(ResolveError::Allocation { region, bytes: 0 });
            };
            let target = crate::TextureCache::new();
            if !self.store.store_snapshot_area(&target, size, stored) {
                return Err(ResolveError::Allocation { region, bytes: 0 });
            }
            areas.push((
                piece,
                crate::context::SnapshotArea {
                    cache: target,
                    origin: (region.x0, region.y0),
                    size,
                },
                uniform,
            ));
        }
        if !apply_snapshot_areas(run, areas, active_readers) {
            return Err(ResolveError::InvalidFilter);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn enqueue_gpu_glass(&mut self, run: crate::runs::Run, to_device: Affine) {
        self.enqueue_gpu_glass_in_scope(run, to_device, None);
    }

    pub(super) fn enqueue_gpu_glass_in_scope(
        &mut self,
        mut run: crate::runs::Run,
        to_device: Affine,
        authored_scope: Option<crate::runs::AuthoredRunScope>,
    ) {
        empty_reader::lower(&mut run);
        if run.elements.is_empty() {
            return;
        }
        let Some(shown) = self
            .shown_device()
            .and_then(|shown| to_device.bounds_of(run.clip).intersection(&shown))
        else {
            return;
        };
        let named_keys =
            crate::glass_graph::gpu::named_cache::Keys::new(&self.store, &run, to_device);
        self.prepare_named_snapshot_areas(&mut run, to_device);
        if run.elements.is_empty() {
            return;
        }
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
                }
                if let crate::runs::GlassBackdrop::Named(read) = &glass.backdrop {
                    caches.push(read.cache.clone());
                    for area in &read.snapshot_areas {
                        caches.push(area.cache.clone());
                    }
                    frozen.scales.insert(glass.source.id(), read.source_scale);
                } else if let crate::runs::GlassBackdrop::Prepared(published)
                | crate::runs::GlassBackdrop::NamedPrepared(published) = &glass.backdrop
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
            grid: [self.grid.x as i32, self.grid.y as i32],
            frozen,
            named_keys,
            authored_scope,
        });
    }
}

pub(super) enum ScopeDraw<'a, 'frame> {
    Opening(&'a mut super::gpu_segments::ScopeHistory<'frame>),
    Continued(&'a RootPrefix),
}

impl DeferredGlass {
    pub(super) fn scope(&self) -> Option<crate::runs::AuthoredRunScope> {
        self.authored_scope.filter(|_| self.needs_root_prefix())
    }

    pub(super) fn grid(&self) -> [i32; 2] {
        self.grid
    }

    pub(super) fn needs_root_prefix(&self) -> bool {
        self.run.elements.iter().any(|element| {
            element
                .plane
                .glass
                .as_ref()
                .is_some_and(|glass| matches!(glass.backdrop, crate::runs::GlassBackdrop::Root))
        })
    }

    pub(super) fn trace_prefix_provenance(
        &self,
        ordinal: usize,
        prefix_is_clear: bool,
        target: &wgpu::TextureView,
        background: iced_core::Color,
    ) {
        if std::env::var_os("LUMINATE_TRACE_GPU_PREFIX").is_none() {
            return;
        }
        let roots: Vec<_> = self
            .run
            .elements
            .iter()
            .enumerate()
            .filter_map(|(i, element)| {
                let glass = element.plane.glass.as_ref()?;
                matches!(glass.backdrop, crate::runs::GlassBackdrop::Root).then_some((
                    i,
                    glass.identity,
                    glass.picture.is_some(),
                    glass.post_filter.is_some(),
                    element.plane.sample_only,
                    glass.reader.bounds,
                    glass.reader.content,
                    glass.reader.transform,
                    glass.reader.clip.clone(),
                ))
            })
            .collect();
        for (index, element) in self.run.elements.iter().enumerate() {
            let plane = &element.plane;
            eprintln!(
                "GPU prefix operand segment={ordinal} index={index} block={} glass={} source_only={} source={:?} frozen_cache={:?} frozen_size={:?} bounds={:?} content={:?} transform={:?} clip={:?} family={} window={:?} sample_grid={:?} owned={:?} support={:?}",
                element.block,
                plane.glass.is_some(),
                plane.sample_only,
                plane.source_evidence,
                plane.cache.id(),
                self.frozen
                    .views
                    .get(&plane.cache.id())
                    .map(|(_, size)| size),
                plane.bounds,
                plane.content,
                plane.transform,
                plane.clip,
                plane.sample_family,
                plane.window,
                plane.sample_grid,
                plane.sample_owned,
                plane.support,
            );
        }
        let ordinary = self
            .run
            .elements
            .iter()
            .filter(|element| element.plane.glass.is_none())
            .count();
        let source_only = self
            .run
            .elements
            .iter()
            .filter(|element| element.plane.sample_only)
            .count();
        eprintln!(
            "GPU prefix glass segment={ordinal} root={:?} prefix_is_clear={prefix_is_clear} target_size={:?} target_format={:?} background={background:?} grid={:?} run_clip={:?} shown={:?} to_device={:?} ordinary={ordinary} source_only={source_only} roots={roots:?}",
            self.run.root.id(),
            target.texture().size(),
            target.texture().format(),
            self.grid,
            self.run.clip,
            self.shown,
            self.to_device,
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
                crate::runs::GlassBackdrop::Prepared(_)
                    | crate::runs::GlassBackdrop::NamedPrepared(_)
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
                parts.push(crate::runs::GlassPicturePart {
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
                crate::runs::GlassBackdrop::Named(named) => (named.epoch, named.placement_epoch),
                crate::runs::GlassBackdrop::Prepared(published)
                | crate::runs::GlassBackdrop::NamedPrepared(published) => {
                    (published.source_epoch, published.placement_epoch)
                }
                crate::runs::GlassBackdrop::NamedTransparent | crate::runs::GlassBackdrop::Root => {
                    (*semantic_version, 0)
                }
            };
            publications.push((
                publication,
                crate::runs::PublishedGlass {
                    reader_to_device: crate::read::Map64::from_affine(self.to_device)
                        .then_after(crate::read::Map64::from_plane(payload.reader.transform)),
                    picture: crate::runs::GlassPicture {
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

    fn prepare_frame(
        &self,
        store: &std::sync::Arc<WgpuCacheStore>,
        cache: &mut crate::glass_graph::RunCache<crate::glass_graph::gpu::Picture>,
        frame: u64,
        prefix: &RootPrefix,
    ) -> Result<(Tile, ExpandedGlass), ReaderFailure> {
        let pictures = {
            let _span = crate::timing::cpu_span("GPU DeferredGlass evaluate run");
            crate::glass_graph::gpu::evaluate_run_with_named_keys(
                store,
                cache,
                frame,
                &self.run,
                self.to_device,
                prefix,
                &self.frozen,
                &self.named_keys,
            )
            .inspect_err(|failure| {
                if std::env::var_os("LUMINATE_TRACE_FEEDBACK_SOURCE").is_some() {
                    let error = failure.error;
                    eprintln!(
                        "GPU graph admission error={error} root={:?} shown={:?} final_region={:?} prefix_size={:?} prefix_grid={:?}",
                        self.run.root.id(), self.shown, self.output_region(prefix.size),
                        prefix.size, prefix.grid,
                    );
                }
            })?
        };
        // As on software, publication commits only after every graph root
        // has evaluated. The registered cache retains the exact GPU F view;
        // there is no readback or intermediate byte store.
        let region = self.output_region(prefix.size);
        let expanded = if region.x1 > region.x0 && region.y1 > region.y0 {
            GlassRender {
                deferred: self,
                store,
                pictures: &pictures,
                region,
                size: Size::new(region.x1.abs_diff(region.x0), region.y1.abs_diff(region.y0)),
            }
            .expand()?
        } else {
            ExpandedGlass::default()
        };
        self.publish_pictures(store, &pictures)?;
        Ok((region, expanded))
    }

    fn admitted_frame(
        &self,
        store: &std::sync::Arc<WgpuCacheStore>,
        cache: &mut crate::glass_graph::RunCache<crate::glass_graph::gpu::Picture>,
        frame: u64,
        prefix: &RootPrefix,
    ) -> Result<Option<(Tile, ExpandedGlass)>, ResolveError> {
        // Each failed attempt finishes before either target receives pixels.
        // Rebuild dependencies and group ranks against the surviving run.
        let mut remaining = std::borrow::Cow::Borrowed(self);
        loop {
            match remaining.prepare_frame(store, cache, frame, prefix) {
                Ok(frame) => return Ok(Some(frame)),
                Err(ReaderFailure {
                    identity: failed,
                    error,
                }) => {
                    log::error!("GPU glass run preparation failed for {failed:?}: {error}");
                    let elements = &mut remaining.to_mut().run.elements;
                    let count = elements.len();
                    elements.retain(|element| {
                        element
                            .plane
                            .glass
                            .as_ref()
                            .is_none_or(|glass| failed.is_some_and(|id| glass.identity != id))
                    });
                    if count == elements.len() {
                        return Err(error);
                    }
                    if elements.is_empty() {
                        return Ok(None);
                    }
                }
            }
        }
    }

    pub(super) fn render(
        &self,
        store: &std::sync::Arc<WgpuCacheStore>,
        cache: &mut crate::glass_graph::RunCache<crate::glass_graph::gpu::Picture>,
        frame: u64,
        target: &wgpu::TextureView,
        retained_prefix: Option<RootPrefix>,
        scope_history: Option<ScopeDraw<'_, '_>>,
    ) -> Result<(), ResolveError> {
        let _render_span = crate::timing::cpu_span("GPU DeferredGlass render total");
        let mut prefix = {
            let _span = crate::timing::cpu_span("GPU DeferredGlass capture prefix");
            retained_prefix.unwrap_or_else(|| RootPrefix::capture(store.gpu(), target, self.grid))
        };
        if prefix.history.is_none() {
            prefix.authored_scope = self
                .authored_scope
                .and_then(crate::runs::AuthoredRunScope::first);
        }
        let Some((
            region,
            ExpandedGlass {
                planes,
                roles,
                samples,
                areas: snapshot_areas,
            },
        )) = self.admitted_frame(store, cache, frame, &prefix)?
        else {
            return Ok(());
        };
        if region.x1 <= region.x0 || region.y1 <= region.y0 {
            return Ok(());
        }
        let exact: Vec<_> = crate::context::exact_elements(&planes, self.to_device)
            .into_iter()
            .filter(|e| samples[e.plane].is_some())
            .map(|mut e| {
                e.painting = roles[e.plane].painting;
                e
            })
            .collect();
        let mut renderer = if target.texture().format() == crate::CACHE_FORMAT {
            store.new_renderer()
        } else {
            store.new_window_renderer()
        };
        let exact = crate::context::certified::Context::new(exact);
        let ops: Vec<_> = planes.iter().map(|p| p.op).collect();
        let groups: Vec<_> = roles.iter().map(|role| role.group.clone()).collect();
        let _span = crate::timing::cpu_span("GPU DeferredGlass render retained");
        let first_scope = prefix.authored_scope.is_some() && prefix.history.is_none();
        if let Some(ScopeDraw::Opening(companion)) = scope_history {
            // Resolve all fallible inputs before borrowing actual native
            // bytes. Publish F once, then stage both exact native histories.
            crate::context_gpu::render_retained_grouped_with_snapshot_areas(
                &mut renderer,
                exact.clone(),
                ops.clone(),
                samples.clone(),
                snapshot_areas.clone(),
                groups.clone(),
                first_scope,
                None,
                None,
                region,
                self.grid,
                target,
            );
            crate::context_gpu::render_retained_grouped_with_snapshot_areas(
                &mut renderer,
                exact,
                ops,
                samples,
                snapshot_areas,
                groups,
                false,
                None,
                None,
                region,
                self.grid,
                companion.seed_target(),
            );
            return Ok(());
        }
        let underlay = match scope_history {
            Some(ScopeDraw::Continued(opening)) => {
                let (view, encoded) = opening.view.whole().read().into_parts();
                assert!(encoded, "scope opening must keep native stored bytes");
                Some(view)
            }
            _ => None,
        };
        crate::context_gpu::render_retained_grouped_with_snapshot_areas(
            &mut renderer,
            exact,
            ops,
            samples,
            snapshot_areas,
            groups,
            first_scope,
            underlay,
            None,
            region,
            self.grid,
            target,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Affine, apply_snapshot_areas, named_snapshot_groups};
    use crate::runs::{GlassBackdrop, GlassPlane, Run, RunElement, RunOp};
    use crate::snapshot_mip::{Sampling, uniformly_minified};
    use crate::{ContextPlane, FilterQuality, Frost, TextureCache};
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::transform::Matrix3d;
    use iced_core::{Rectangle, Size, border};

    fn mixed_named_reader_run(
        root: TextureCache,
        identity: &TextureCache,
        owner: &TextureCache,
        read: crate::read::ReadMap,
    ) -> Run {
        let caches = [TextureCache::new(), TextureCache::new()];
        let window = Size::new(16, 16);
        let sampling = Sampling::filtered(
            Size::new(32, 16),
            vec![
                (caches[0].clone(), (0, 0), window),
                (caches[1].clone(), (16, 0), window),
            ],
        )
        .expect("one logical source owns both physical windows");
        let elements = [0, 16]
            .into_iter()
            .zip(caches)
            .map(|(x, cache)| {
                let reader = Rectangle {
                    x: x as f32,
                    y: 0.,
                    width: 1.,
                    height: 1.,
                };
                let mut plane =
                    ContextPlane::new(cache.clone(), reader, reader, Matrix3d::IDENTITY);
                plane.op = RunOp::Replace { opacity: 1. };
                plane.glass = Some(GlassPlane {
                    identity: identity.id(),
                    root: root.id(),
                    authored_scope: None,
                    backdrop: GlassBackdrop::Named(crate::node::NamedGlassSource {
                        source: owner.id(),
                        cache: cache.clone(),
                        size: window,
                        source_scale: 1.,
                        space: crate::node::NamedSourceSpace::Target,
                        to_target: Matrix3d::IDENTITY,
                        filter: FilterQuality::Bilinear,
                        filter_scale: 1.,
                        lattice_shift: (0, 0),
                        window: Some([x as f32, 0., 32., 16.]),
                        sample_family: 1,
                        sample_owned: Some([x as f32, 0., (x + 16) as f32, 16.]),
                        sample_read: Some(read),
                        snapshot: Some(sampling.clone()),
                        snapshot_areas: Vec::new(),
                        source_clip: None,
                        destination_clip: None,
                        epoch: 1,
                        placement_epoch: 1,
                    }),
                    reader: Box::new(plane.clone()),
                    source: cache,
                    picture: None,
                    post_filter: None,
                    picture_version: 0,
                    publication: None,
                    frost: Frost {
                        radius: 0.,
                        corners: border::Radius::default(),
                        filter: FilterList::new([Filter::Brightness(1.)]),
                    },
                    mirror: false,
                    filtered: None,
                });
                RunElement { plane, block: 0 }
            })
            .collect();
        Run {
            root,
            elements,
            clip: Rectangle::with_size(Size::new(32., 16.)),
        }
    }

    #[test]
    fn mixed_positive_named_reader_regions_keep_their_shared_source_grid() {
        let read = crate::read::ReadMap::from_uniform([
            [2., 0., 0., 0.],
            [0., 2., 0., 0.],
            [0.125, 0., 1., 0.],
            [0., 0., 0., 0.],
        ]);
        let texel = Size::new(1, 1);
        // The same exact projective pullback is minified near x=0
        // and magnifies at x=16. Both source footprints are in front.
        let uniform = [0, 16].map(|x| uniformly_minified(read, (x, 0), texel).unwrap());
        assert_eq!(uniform, [true, false]);

        let root = TextureCache::new();
        let identity = TextureCache::new();
        let owner = TextureCache::new();
        let mut run = mixed_named_reader_run(root, &identity, &owner, read);
        let groups = named_snapshot_groups(&run);
        assert_eq!(groups.len(), 1);
        let (group, pieces) = &groups[0];
        let plan = super::snapshot_plan(&run, pieces).unwrap().unwrap();
        assert_eq!(*group, identity.id());
        let regions =
            crate::glass_graph::reader_piece_regions(&run, pieces, Affine::IDENTITY, Some(&plan))
                .unwrap();
        assert_eq!(regions.len(), 2);

        let areas = uniform
            .into_iter()
            .enumerate()
            .map(|(piece, minified)| {
                let area = crate::context::SnapshotArea {
                    cache: TextureCache::new(),
                    origin: (i32::try_from(piece).unwrap() * 16, 0),
                    size: texel,
                };
                (piece, area, minified)
            })
            .collect();
        assert!(apply_snapshot_areas(&mut run, areas, regions.len()));

        for (element, x) in run.elements.iter().zip([0., 16.]) {
            let GlassBackdrop::Named(source) = &element.plane.glass.as_ref().unwrap().backdrop
            else {
                panic!("named reader")
            };
            assert_eq!(source.window, Some([x, 0., 32., 16.]));
            assert_eq!(source.sample_read, Some(read));
            assert_eq!(source.snapshot_areas.len(), 1);
        }
    }
}
