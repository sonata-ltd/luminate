//! Deferred WGPU glass runs: capture immutable inputs at draw time, then
//! evaluate against the actual prefix after previous iced work completes.
use super::{Affine, Rectangle, Size, WgpuCacheStore, WgpuRenderer};
use crate::context_gpu::{FrozenSources, RetainedOptions, RootPrefix};
use crate::glass_graph::{ReaderFailure, ResolveError, Tile};
use iced_wgpu::wgpu;

fn trace_gpu_prefix() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LUMINATE_TRACE_GPU_PREFIX").is_some())
}

fn trace_feedback_source() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("LUMINATE_TRACE_FEEDBACK_SOURCE").is_some())
}

#[path = "empty_reader.rs"]
mod empty_reader;

#[derive(Clone)]
pub(super) struct DeferredGlass {
    run: crate::glass_graph::Run,
    to_device: Affine,
    shown: Rectangle,
    grid: [i32; 2],
    frozen: FrozenSources,
    named_keys: crate::glass_graph::gpu::named_cache::Keys,
    authored_scope: Option<crate::glass_graph::AuthoredRunScope>,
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
        let group = role.group.as_ref().expect("expanded Reader role");
        let standalone_named = group.opacity == 1.0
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
    pub(super) fn enqueue_gpu_glass_in_scope(
        &mut self,
        mut run: crate::glass_graph::Run,
        to_device: Affine,
        authored_scope: Option<crate::glass_graph::AuthoredRunScope>,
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
                if let crate::glass_graph::GlassBackdrop::Named(read) = &glass.backdrop {
                    caches.push(read.cache.clone());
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
            authored_scope,
        });
    }
}

pub(super) enum ScopeDraw<'a, 'frame> {
    Opening(&'a mut super::gpu_segments::ScopeHistory<'frame>),
    Continued(&'a RootPrefix),
}

impl DeferredGlass {
    pub(super) fn scope(&self) -> Option<crate::glass_graph::AuthoredRunScope> {
        self.authored_scope.filter(|_| self.needs_root_prefix())
    }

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
        if !trace_gpu_prefix() {
            return;
        }
        let roots: Vec<_> = self
            .run
            .elements
            .iter()
            .enumerate()
            .filter_map(|(i, element)| {
                let glass = element.plane.glass.as_ref()?;
                matches!(glass.backdrop, crate::glass_graph::GlassBackdrop::Root).then_some((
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
                if trace_feedback_source() {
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
                pictures: &pictures,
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
        admit_run_with(&self.run, |elements| {
            let candidate = if elements.len() == self.run.elements.len() {
                std::borrow::Cow::Borrowed(self)
            } else {
                let mut cloned = self.clone();
                cloned.run.elements = elements.to_vec();
                std::borrow::Cow::Owned(cloned)
            };
            candidate.prepare_frame(store, cache, frame, prefix)
        })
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
                .and_then(crate::glass_graph::AuthoredRunScope::first);
        }
        let Some((
            region,
            ExpandedGlass {
                planes,
                roles,
                samples,
            },
        )) = self.admitted_frame(store, cache, frame, &prefix)?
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
        let first_scope = prefix.authored_scope.is_some() && prefix.history.is_none();
        if let Some(ScopeDraw::Opening(companion)) = scope_history {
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
                    first_scope,
                    clear_target: false,
                    underlay: None,
                    region,
                    grid: self.grid,
                },
                target,
            );
            let (seed_target, clear_target) = companion.seed_target();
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
                    first_scope: false,
                    clear_target,
                    underlay: None,
                    region,
                    grid: self.grid,
                },
                seed_target,
            );
            return Ok(());
        }
        let underlay = match scope_history {
            Some(ScopeDraw::Continued(opening)) => Some(opening.view.whole().render().as_ref()),
            _ => None,
        };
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
                first_scope,
                clear_target: false,
                underlay,
                region,
                grid: self.grid,
            },
            target,
        );
        Ok(())
    }
}

fn admit_run_with<T>(
    run: &crate::glass_graph::Run,
    mut attempt: impl FnMut(&[crate::glass_graph::RunElement]) -> Result<T, ReaderFailure>,
) -> Result<Option<T>, ResolveError> {
    // Each failed attempt finishes before either target receives pixels.
    // Rebuild dependencies and group ranks against the surviving run.
    let mut elements = std::borrow::Cow::Borrowed(run.elements.as_slice());
    loop {
        match attempt(&elements) {
            Ok(frame) => return Ok(Some(frame)),
            Err(ReaderFailure {
                identity: failed,
                error,
            }) => {
                log::error!("GPU glass run preparation failed for {failed:?}: {error}");
                let Some(failed_id) = failed else {
                    return Err(error);
                };
                let owned = elements.to_mut();
                let count = owned.len();
                owned.retain(|element| {
                    element
                        .plane
                        .glass
                        .as_ref()
                        .is_none_or(|glass| glass.identity != failed_id)
                });
                if count == owned.len() {
                    return Err(error);
                }
                if owned.is_empty() {
                    return Ok(None);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glass_graph::{GlassBackdrop, GlassPlane, Run, RunElement, RunOp};
    use iced_animate::filter::FilterList;
    use iced_animate::transform::Matrix3d;
    use iced_core::{Point, border};

    fn dummy_glass_element(
        root: crate::TextureCacheId,
        identity: crate::TextureCacheId,
    ) -> RunElement {
        let source = crate::TextureCache::new();
        let bounds = Rectangle::new(Point::ORIGIN, Size::new(16.0, 16.0));
        let mut plane =
            crate::ContextPlane::new(source.clone(), bounds, bounds, Matrix3d::IDENTITY);
        plane.op = RunOp::Replace { opacity: 1.0 };
        plane.glass = Some(GlassPlane {
            identity,
            root,
            authored_scope: None,
            backdrop: GlassBackdrop::Root,
            reader: Box::new(plane.clone()),
            source,
            picture: None,
            post_filter: None,
            picture_version: 0,
            publication: None,
            frost: crate::Frost {
                radius: 4.0,
                corners: border::Radius::default(),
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
    fn admitted_frame_drops_only_attributed_failing_pane() {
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
        let surviving = admit_run_with(&run, |elements| {
            if elements
                .iter()
                .any(|e| e.plane.glass.as_ref().is_some_and(|g| g.identity == id_a))
            {
                return Err(ResolveError::InvalidFilter.for_reader(id_a));
            }
            Ok(elements
                .iter()
                .filter_map(|e| e.plane.glass.as_ref().map(|g| g.identity))
                .collect::<Vec<_>>())
        });
        assert_eq!(surviving, Ok(Some(vec![id_b])));
    }
}
