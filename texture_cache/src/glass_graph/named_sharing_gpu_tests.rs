//! Production named-F execution checks across independent capture renderers.
use super::*;
use iced_animate::filter::{Filter, FilterList};

fn store() -> Arc<WgpuCacheStore> {
    let gpu = iced_test::futures::futures::executor::block_on(async {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            flags: crate::compositor::instance_flags(),
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .expect("GPU adapter");
        eprintln!("named F adapter: {:?}", adapter.get_info());
        crate::compositor::request_gpu(
            &adapter,
            crate::compositor::headless_format(),
            None,
            iced_graphics::Shell::headless(),
            "named immutable F sharing",
        )
        .await
        .expect("GPU device")
    });
    Arc::new(WgpuCacheStore::new(
        gpu,
        iced_core::Font::DEFAULT,
        iced_core::Pixels(16.0),
    ))
}

struct Fixture {
    source: crate::TextureCache,
    sampling: crate::snapshot_mip::Sampling,
    frozen: FrozenSources,
    prefix: RootPrefix,
    identity: crate::TextureCache,
}

impl Fixture {
    fn new(store: &WgpuCacheStore) -> Self {
        let source = crate::TextureCache::new();
        let dimensions = Size::new(16, 16);
        let view = target(store, Tile::new(0, 0, 16, 16)).unwrap();
        let rgba: Vec<_> = (0..256)
            .flat_map(|index| {
                let value = if index % 16 < 8 { 0 } else { 255 };
                [value, value, value, 255]
            })
            .collect();
        store.gpu().queue.write_texture(
            view.render().texture().as_image_copy(),
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(64),
                rows_per_image: Some(16),
            },
            wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
        );
        assert!(store.store_glass_view(&source, view.clone(), dimensions));
        let sampling = crate::snapshot_mip::Sampling::filtered(
            dimensions,
            vec![(source.clone(), (0, 0), dimensions)],
        )
        .unwrap();
        let mut frozen = FrozenSources::default();
        frozen.views.insert(source.id(), (view.clone(), dimensions));
        frozen.scales.insert(source.id(), 1.0);
        Self {
            source,
            sampling,
            frozen,
            prefix: RootPrefix {
                authored_scope: None,
                history: None,
                view: crate::context_gpu::RootStorage::Whole(view),
                size: dimensions,
                grid: [0, 0],
                version: 1,
            },
            identity: crate::TextureCache::new(),
        }
    }

    fn run(&self, offset: (i32, i32)) -> Run {
        let root = crate::TextureCache::new();
        let bounds = Rectangle::with_size(Size::new(16., 16.));
        let translation = Matrix3d::from(Affine::with_translation(Vector::new(
            offset.0 as f32,
            offset.1 as f32,
        )));
        let mut plane = crate::ContextPlane::new(self.source.clone(), bounds, bounds, translation);
        plane.support = Some(crate::runs::FLAT_SUPPORT);
        plane.op = RunOp::Replace { opacity: 1.0 };
        plane.glass = Some(crate::runs::GlassPlane {
            identity: self.identity.id(),
            root: root.id(),
            authored_scope: None,
            backdrop: GlassBackdrop::Named(crate::node::NamedGlassSource {
                source: self.source.id(),
                cache: self.source.clone(),
                size: Size::new(16, 16),
                source_scale: 1.0,
                space: crate::node::NamedSourceSpace::Scope,
                to_target: translation * Matrix3d::with_scale(16., 16., 1.),
                filter: crate::FilterQuality::Bilinear,
                filter_scale: 1.0,
                lattice_shift: (-i64::from(offset.0), -i64::from(offset.1)),
                window: None,
                sample_family: 0,
                sample_owned: None,
                sample_read: None,
                snapshot: Some(self.sampling.clone()),
                snapshot_areas: Vec::new(),
                source_clip: None,
                destination_clip: None,
                epoch: 1,
                // Real captures have distinct placement epochs and roots.
                placement_epoch: u64::from(offset.0.unsigned_abs())
                    + 100 * u64::from(offset.1.unsigned_abs()),
            }),
            reader: Box::new(plane.clone()),
            source: self.source.clone(),
            picture: None,
            post_filter: None,
            picture_version: 0,
            publication: None,
            frost: crate::Frost {
                radius: 0.,
                corners: iced_core::border::Radius::default(),
                filter: FilterList::new([Filter::Invert(1.)]),
            },
            mirror: false,
            filtered: None,
        });
        Run {
            root,
            elements: vec![crate::runs::RunElement { plane, block: 0 }],
            clip: Rectangle::new(
                Point::new(offset.0 as f32, offset.1 as f32),
                Size::new(16., 16.),
            ),
        }
    }

    fn evaluate(&self, store: &Arc<WgpuCacheStore>, run: &Run) -> Picture {
        // A fresh per-renderer RunCache is the actual nested-capture lifetime.
        let mut cache = RunCache::default();
        let pictures = evaluate_run(
            store,
            &mut cache,
            1,
            run,
            Affine::IDENTITY,
            &self.prefix,
            &self.frozen,
        )
        .expect("production named graph evaluation");
        assert_eq!(pictures.len(), 1);
        pictures[0].1.clone()
    }
}

fn counts() -> (u64, u64, u64) {
    (
        crate::testing::named_gpu_backdrop_builds(),
        crate::testing::named_gpu_filter_runs(),
        crate::testing::named_gpu_filter_stores(),
    )
}

fn named_mut(run: &mut Run) -> &mut crate::node::NamedGlassSource {
    let GlassBackdrop::Named(named) = &mut run.elements[0].plane.glass.as_mut().unwrap().backdrop
    else {
        panic!("named fixture");
    };
    named
}

fn bytes(store: &WgpuCacheStore, picture: &Picture) -> Vec<u8> {
    let region = picture.stored.region;
    let dimensions = size(region).unwrap();
    let mut rgba = vec![0; (dimensions.width * dimensions.height * 4) as usize];
    let mut owners = vec![false; (dimensions.width * dimensions.height) as usize];
    for part in picture.stored.parts.iter() {
        let storage_size = size(part.storage).unwrap();
        let bytes = crate::renderer::read_back(store.gpu(), part.view.render(), storage_size);
        for y in part.owned.y0..part.owned.y1 {
            for x in part.owned.x0..part.owned.x1 {
                let output =
                    ((y - region.y0) as u32 * dimensions.width + (x - region.x0) as u32) as usize;
                let input = ((y - part.storage.y0) as u32 * storage_size.width
                    + (x - part.storage.x0) as u32) as usize;
                assert!(!owners[output], "native F owners cannot overlap");
                owners[output] = true;
                rgba[output * 4..output * 4 + 4].copy_from_slice(&bytes[input * 4..input * 4 + 4]);
            }
        }
    }
    assert!(
        owners.iter().all(|owned| *owned),
        "native F owners cover the whole region"
    );
    rgba
}

fn fresh_store(peer: &WgpuCacheStore) -> Arc<WgpuCacheStore> {
    Arc::new(WgpuCacheStore::new(
        peer.gpu().clone(),
        iced_core::Font::DEFAULT,
        iced_core::Pixels(16.),
    ))
}

type NamedMutation = (&'static str, fn(&mut Run));

fn named_f_mutations() -> &'static [NamedMutation] {
    &[
        ("source epoch", |run| named_mut(run).epoch += 1),
        ("source identity", |run| {
            named_mut(run).source = crate::TextureCache::new().id();
        }),
        ("relative source movement", |run| {
            let named = named_mut(run);
            named.to_target =
                Matrix3d::from(Affine::with_translation(Vector::new(1., 0.))) * named.to_target;
        }),
        ("sampling quality", |run| {
            named_mut(run).filter = crate::FilterQuality::Snap;
        }),
        ("filter scale", |run| named_mut(run).filter_scale = 2.),
        ("reduction phase", |run| named_mut(run).lattice_shift.0 += 1),
        ("source crop", |run| {
            named_mut(run).source_clip = Some(Rectangle::with_size(Size::new(0.5, 1.)));
        }),
        ("filter parameters", |run| {
            run.elements[0].plane.glass.as_mut().unwrap().frost.filter =
                FilterList::new([Filter::Invert(0.)]);
        }),
        ("mirror mode", |run| {
            run.elements[0].plane.glass.as_mut().unwrap().mirror = true;
        }),
        ("reader crop", |run| {
            run.elements[0]
                .plane
                .glass
                .as_mut()
                .unwrap()
                .reader
                .bounds
                .width = 8.;
        }),
        ("fractional capture phase", |run| {
            let shift = Matrix3d::from(Affine::with_translation(Vector::new(0.25, 0.)));
            run.elements[0].plane.transform = shift * run.elements[0].plane.transform;
            let glass = run.elements[0].plane.glass.as_mut().unwrap();
            glass.reader.transform = shift * glass.reader.transform;
            let named = named_mut(run);
            named.to_target = shift * named.to_target;
        }),
        ("capture scale", |run| {
            let scale = Matrix3d::with_scale(2., 2., 1.);
            run.elements[0].plane.transform = scale * run.elements[0].plane.transform;
            let glass = run.elements[0].plane.glass.as_mut().unwrap();
            glass.reader.transform = scale * glass.reader.transform;
            let named = named_mut(run);
            named.to_target = scale * named.to_target;
        }),
        ("explicit read map", |run| {
            named_mut(run).sample_read = Some(
                crate::read::ReadMap::new(
                    crate::read::Map64::from_affine(Affine::with_translation(Vector::new(1., 0.))),
                    Rectangle::with_size(Size::new(16., 16.)),
                    (16., 16.),
                )
                .unwrap(),
            );
        }),
        ("live source without immutable owner", |run| {
            named_mut(run).snapshot = None;
        }),
    ]
}

/// Every negative control has a same-input hit immediately before it. A
/// cache that declines all inputs therefore cannot satisfy the miss tests.
#[test]
#[ignore = "needs a GPU adapter"]
fn named_f_reuse_distinguishes_sampling_filter_phase_and_clip_mutations() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let store = store();
    let fixture = Fixture::new(&store);
    for &(label, mutate) in named_f_mutations() {
        // Each pair uses an empty sharing domain, so the exact mutation
        // cannot accidentally match a previously tested alternative.
        let domain = fresh_store(&store);
        let mut base = fixture.run((0, 0));
        if label == "reduction phase" {
            // Matrix-only F has no spatial phase. A reduced blur does,
            // and must keep its global sampling/reduction anchor in the key.
            base.elements[0].plane.glass.as_mut().unwrap().frost.filter =
                FilterList::new([Filter::Blur(iced_animate::values::Length::px(8.))]);
        }
        let expected_base = fixture.evaluate(&domain, &base);
        let before_hit = counts();
        let hit = fixture.evaluate(&domain, &base);
        assert_eq!(counts(), before_hit, "{label}: same-input positive control");
        assert_eq!(bytes(&domain, &hit), bytes(&domain, &expected_base));
        assert_eq!(hit.stored.sampling, expected_base.stored.sampling);

        let mut changed = base.clone();
        mutate(&mut changed);
        let before_miss = counts();
        let actual = fixture.evaluate(&domain, &changed);
        let after_miss = counts();
        assert_eq!(after_miss.0 - before_miss.0, 1, "{label}: backdrop miss");
        assert_eq!(
            after_miss.1 - before_miss.1,
            1,
            "{label}: actual filter miss"
        );
        assert!(after_miss.2 > before_miss.2, "{label}: actual output store");
        let isolated = fresh_store(&store);
        let reference = fixture.evaluate(&isolated, &changed);
        assert_eq!(actual.stored.region, reference.stored.region, "{label}");
        assert_eq!(
            bytes(&domain, &actual),
            bytes(&isolated, &reference),
            "{label}"
        );
        assert_eq!(
            bytes(&domain, &expected_base),
            bytes(&domain, &hit),
            "{label}: held F remains immutable"
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn immutable_named_f_is_filtered_once_across_81_capture_roots() {
    assert_81_capture_roots(true);
}

/// Matrix-only filters have no spatial reduction phase. Actual nested R4
/// captures can therefore share these bytes even when their lattice shift
/// stays zero while the capture origins change.
#[test]
#[ignore = "needs a GPU adapter"]
fn matrix_only_named_f_shares_without_capture_phase_compensation() {
    assert_81_capture_roots(false);
}

fn assert_81_capture_roots(compensated: bool) {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let store = store();
    let fixture = Fixture::new(&store);
    let before = counts();
    let mut first_owner = None;
    let mut identical_owners = true;
    for y in 0..9 {
        for x in 0..9 {
            let offset = (6 - 8 * x, 6 - 8 * y);
            let mut run = fixture.run(offset);
            if !compensated {
                named_mut(&mut run).lattice_shift = (0, 0);
            }
            let picture = fixture.evaluate(&store, &run);
            assert_eq!(
                picture.stored.region,
                Tile::new(offset.0, offset.1, offset.0 + 16, offset.1 + 16),
            );
            let part = picture.stored.singular().expect("one native F window");
            let rgba =
                crate::renderer::read_back(store.gpu(), part.view.render(), Size::new(16, 16));
            for (index, &pixel) in rgba.as_chunks::<4>().0.iter().enumerate() {
                let value = if index % 16 < 8 { 255 } else { 0 };
                assert_eq!(
                    pixel,
                    [value, value, value, 255],
                    "capture {offset:?}, pixel {index}"
                );
            }
            let owner = part.cache.id();
            if let Some(first) = first_owner {
                identical_owners &= owner == first;
            } else {
                first_owner = Some(owner);
            }
        }
    }
    let after = counts();
    let actual = (after.0 - before.0, after.1 - before.1, after.2 - before.2);
    eprintln!(
        "81 independent capture roots: backdrop/filter/stores={actual:?}; same native owner={identical_owners}; compensated={compensated}"
    );
    assert_eq!(
        actual,
        (1, 1, 1),
        "immutable named F must avoid actual repeated GPU work"
    );
    assert!(
        identical_owners,
        "integer rebase must retain the native F owner"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn named_f_store_isolation_owner_replacement_and_retirement() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let store = store();
    let fixture = Fixture::new(&store);
    let old = fixture.evaluate(&store, &fixture.run((0, 0)));
    let expected = bytes(&store, &old);
    let native = old.stored.singular().unwrap().view.downgrade();
    let source_owner = Arc::downgrade(&fixture.sampling.pixels);

    for domain in [fresh_store(&store), Arc::new(store.fork_window())] {
        let before = counts();
        let isolated = fixture.evaluate(&domain, &fixture.run((0, 0)));
        assert_eq!(counts().1 - before.1, 1, "new store/window must execute F");
        assert_eq!(bytes(&domain, &isolated), expected);
        assert_ne!(isolated.stored.sampling, old.stored.sampling);
        let before = counts();
        let repeated = fixture.evaluate(&domain, &fixture.run((0, 0)));
        assert_eq!(counts(), before, "same-store positive control");
        assert_eq!(repeated.stored.sampling, isolated.stored.sampling);
    }

    let mut successor = fixture.run((0, 0));
    named_mut(&mut successor).snapshot = Some(
        crate::snapshot_mip::Sampling::filtered(
            Size::new(16, 16),
            vec![(fixture.source.clone(), (0, 0), Size::new(16, 16))],
        )
        .unwrap(),
    );
    let successor_owner =
        Arc::downgrade(&named_mut(&mut successor).snapshot.as_ref().unwrap().pixels);
    let before = counts();
    let replacement = fixture.evaluate(&store, &successor);
    assert_eq!(
        counts().1 - before.1,
        1,
        "same bytes in a new immutable owner must miss"
    );
    assert_ne!(replacement.stored.sampling, old.stored.sampling);
    assert_eq!(bytes(&store, &replacement), expected);
    let replacement_native = replacement.stored.singular().unwrap().view.downgrade();
    drop(replacement);

    let mut absent = fixture.run((0, 0));
    absent.elements[0].plane.glass.as_mut().unwrap().backdrop = GlassBackdrop::NamedTransparent;
    let before = counts();
    let transparent = fixture.evaluate(&store, &absent);
    assert_eq!(
        counts(),
        before,
        "unavailable input cannot use a named F entry"
    );
    assert!(bytes(&store, &transparent).iter().all(|&byte| byte == 0));
    assert_eq!(
        bytes(&store, &old),
        expected,
        "availability cannot mutate retained F"
    );
    drop(transparent);
    drop(absent);
    drop(successor);
    assert!(
        successor_owner.upgrade().is_none(),
        "cache must hold source versions weakly"
    );
    drop(fixture);
    assert!(
        source_owner.upgrade().is_none(),
        "retained F cannot pin its source version"
    );
    store.begin_frame();
    store.begin_frame();
    assert!(
        !replacement_native.is_alive(),
        "retired unreferenced F is released"
    );
    assert!(
        native.is_alive(),
        "a consumer may retain old F beyond source retirement"
    );
    assert_eq!(bytes(&store, &old), expected);
    drop(old);
    store.begin_frame();
    assert!(
        !native.is_alive(),
        "last F consumer releases retired storage"
    );
}

fn solid(store: &WgpuCacheStore, value: u8) -> crate::stored_view::StoredView {
    let view = target(store, Tile::new(0, 0, 16, 16)).unwrap();
    store.gpu().queue.write_texture(
        view.render().texture().as_image_copy(),
        &[value, value, value, 255].repeat(256),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(64),
            rows_per_image: Some(16),
        },
        wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
    );
    view
}

#[test]
#[ignore = "needs a GPU adapter"]
fn named_f_reuse_recomputes_p_dependent_post_filter_g() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let store = store();
    let mut fixture = Fixture::new(&store);
    let picture = crate::TextureCache::new();
    let bounds = Rectangle::with_size(Size::new(16., 16.));
    let mut run = fixture.run((0, 0));
    let mut own = crate::ContextPlane::new(picture.clone(), bounds, bounds, Matrix3d::IDENTITY);
    own.support = Some(crate::runs::FLAT_SUPPORT);
    let glass = run.elements[0].plane.glass.as_mut().unwrap();
    let css = FilterList::new([Filter::Invert(1.)]);
    glass.picture = Some(picture.clone());
    glass.picture_version = 1;
    glass.post_filter = Some(Arc::new(crate::runs::GroupFilter {
        filter: css.clone(),
        source_bounds: bounds,
        output_bounds: bounds,
        output_content: bounds,
        local_to_run: Matrix3d::IDENTITY,
        local_reader: (*glass.reader).clone(),
        local_pictures: vec![own.clone()],
        output_planes: vec![own.clone()],
        parts: vec![crate::runs::GroupFilterPart {
            job: crate::effect::FilterJob::new(
                Arc::new(css.plan(1.)),
                (0, 0),
                Size::new(16, 16),
                1.,
                None,
            ),
            source_bounds: bounds,
            streamed: false,
            output: own,
        }],
    }));
    fixture
        .frozen
        .views
        .insert(picture.id(), (solid(&store, 255), Size::new(16, 16)));
    let first = fixture.evaluate(&store, &run);
    assert_eq!(first.post.len(), 1);
    let first_g = &first.post[0].stored;
    let read_g = |stored: &StoredPicture| {
        crate::renderer::read_back(
            store.gpu(),
            stored.singular().unwrap().view.render(),
            Size::new(16, 16),
        )
    };
    assert_eq!(read_g(first_g), [0, 0, 0, 255].repeat(256));
    fixture
        .frozen
        .views
        .insert(picture.id(), (solid(&store, 0), Size::new(16, 16)));
    run.root = crate::TextureCache::new();
    let glass = run.elements[0].plane.glass.as_mut().unwrap();
    glass.root = run.root.id();
    glass.picture_version += 1;
    let before = counts();
    let second = fixture.evaluate(&store, &run);
    assert_eq!(
        counts(),
        before,
        "P mutation reuses F without filtering/storing F"
    );
    assert_eq!(first.stored.sampling, second.stored.sampling);
    assert_eq!(bytes(&store, &first), bytes(&store, &second));
    assert_eq!(second.post.len(), 1);
    assert_ne!(
        first_g.sampling, second.post[0].stored.sampling,
        "G must have a fresh immutable owner"
    );
    assert_eq!(
        read_g(&second.post[0].stored),
        [255, 255, 255, 255].repeat(256)
    );
    assert_eq!(
        read_g(first_g),
        [0, 0, 0, 255].repeat(256),
        "old G stays immutable"
    );
}

#[test]
#[ignore = "needs a GPU adapter"]
fn named_f_retention_is_bounded_and_evicts_unused_outputs() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let store = store();
    let fixture = Fixture::new(&store);
    let first = fixture.evaluate(&store, &fixture.run((0, 0)));
    let first_native = first.stored.singular().unwrap().view.downgrade();
    drop(first);
    for epoch in 2..=(named_cache::ENTRY_LIMIT as u64 + 2) {
        let mut run = fixture.run((0, 0));
        named_mut(&mut run).epoch = epoch;
        drop(fixture.evaluate(&store, &run));
        let cache = store.named_f.lock().unwrap();
        assert!(cache.len() <= named_cache::ENTRY_LIMIT);
        assert!(cache.bytes() <= named_cache::BYTE_LIMIT);
    }
    store.begin_frame();
    assert!(
        !first_native.is_alive(),
        "entry eviction releases the first unreferenced native F"
    );
    let before = counts();
    drop(fixture.evaluate(&store, &fixture.run((0, 0))));
    assert_eq!(
        counts().1 - before.1,
        1,
        "evicted F must really execute again"
    );
    let before = counts();
    drop(fixture.evaluate(&store, &fixture.run((0, 0))));
    assert_eq!(counts(), before, "freshly rebuilt F is reusable");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn named_f_hit_cannot_hide_missing_or_malformed_frozen_input() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let store = store();
    let fixture = Fixture::new(&store);
    drop(fixture.evaluate(&store, &fixture.run((0, 0))));
    let before = counts();
    drop(fixture.evaluate(&store, &fixture.run((0, 0))));
    assert_eq!(
        counts(),
        before,
        "valid input hits before both invalidation controls"
    );
    for missing in [true, false] {
        let mut invalid = fixture.frozen.clone();
        if missing {
            invalid.views.remove(&fixture.source.id());
        } else {
            invalid.views.get_mut(&fixture.source.id()).unwrap().1 = Size::new(8, 16);
        }
        let mut cache = RunCache::default();
        let result = evaluate_run(
            &store,
            &mut cache,
            1,
            &fixture.run((0, 0)),
            Affine::IDENTITY,
            &fixture.prefix,
            &invalid,
        );
        assert!(
            matches!(result, Err(ResolveError::InvalidPicture { .. })),
            "missing={missing}: reuse cannot bypass the original strict source validation"
        );
    }
}

#[test]
#[ignore = "needs a GPU adapter"]
fn named_f_storage_cap_change_executes_and_retains_exact_multipart_output() {
    struct Restore(Option<u32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::testing::force_glass_tiles(self.0);
        }
    }
    let _restore = Restore(crate::testing::force_glass_tiles_setting());
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    crate::testing::force_glass_tiles(None);
    let store = store();
    let fixture = Fixture::new(&store);
    let whole = fixture.evaluate(&store, &fixture.run((0, 0)));
    let before = counts();
    drop(fixture.evaluate(&store, &fixture.run((0, 0))));
    assert_eq!(counts(), before, "whole positive control");
    crate::testing::force_glass_tiles(Some(8));
    let before = counts();
    let tiled = fixture.evaluate(&store, &fixture.run((0, 0)));
    let after = counts();
    assert_eq!(
        after.1 - before.1,
        1,
        "a changed physical cap must execute its own filter path"
    );
    assert!(after.2 - before.2 > 1 && tiled.stored.parts.len() > 1);
    assert_eq!(bytes(&store, &tiled), bytes(&store, &whole));
    let before = counts();
    let translated = fixture.evaluate(&store, &fixture.run((8, -8)));
    assert_eq!(
        counts(),
        before,
        "same multipart storage is reusable after integer rebase"
    );
    assert_eq!(translated.stored.sampling, tiled.stored.sampling);
    assert_eq!(bytes(&store, &translated), bytes(&store, &whole));
}

#[test]
#[ignore = "needs a GPU adapter"]
fn named_f_new_source_content_misses_without_mutating_held_f() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let store = store();
    let mut fixture = Fixture::new(&store);
    let old = fixture.evaluate(&store, &fixture.run((0, 0)));
    let old_bytes = bytes(&store, &old);
    let before = counts();
    drop(fixture.evaluate(&store, &fixture.run((0, 0))));
    assert_eq!(counts(), before, "old immutable version positive control");

    // Same public source handle, a different completed immutable publication.
    // The old source view and old F remain retained while the successor renders.
    fixture
        .frozen
        .views
        .insert(fixture.source.id(), (solid(&store, 0), Size::new(16, 16)));
    fixture.sampling = crate::snapshot_mip::Sampling::filtered(
        Size::new(16, 16),
        vec![(fixture.source.clone(), (0, 0), Size::new(16, 16))],
    )
    .unwrap();
    let mut next = fixture.run((0, 0));
    named_mut(&mut next).epoch = 2;
    let before = counts();
    let changed = fixture.evaluate(&store, &next);
    assert_eq!(counts().1 - before.1, 1, "new published content executes F");
    assert_eq!(bytes(&store, &changed), [255, 255, 255, 255].repeat(256));
    assert_eq!(
        bytes(&store, &old),
        old_bytes,
        "the held predecessor's bytes never change"
    );
    let before = counts();
    let repeated = fixture.evaluate(&store, &next);
    assert_eq!(counts(), before, "successor publication positive control");
    assert_eq!(repeated.stored.sampling, changed.stored.sampling);
}

fn quadrants(store: &WgpuCacheStore, fixture: &Fixture) -> Vec<u8> {
    let rgba: Vec<_> = (0..256)
        .flat_map(|index| {
            let value = if (index % 16 < 8) == (index / 16 < 8) {
                0
            } else {
                255
            };
            [value, value, value, 255]
        })
        .collect();
    let source = &fixture.frozen.views[&fixture.source.id()].0;
    store.gpu().queue.write_texture(
        source.render().texture().as_image_copy(),
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(64),
            rows_per_image: Some(16),
        },
        wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
    );
    rgba
}

/// Pane-local source and Reader coordinates must be carried together when a
/// pending run leaves the renderer scope where it was authored. A two-axis
/// quadrant texture makes an omitted y translation visible (vertical stripes
/// alone cannot detect that source-frame defect).
#[test]
#[ignore = "needs a GPU adapter"]
fn pane_named_source_follows_reader_through_pending_run_scope_changes() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let store = store();
    let fixture = Fixture::new(&store);
    let rgba = quadrants(&store, &fixture);
    let reference: Vec<_> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| [255 - pixel[0], 255 - pixel[1], 255 - pixel[2], 255])
        .collect();
    for offset in [(3, 5), (7, -4)] {
        let scope = Affine::with_translation(Vector::new(offset.0 as f32, offset.1 as f32));
        // First prove the independently authored equivalent with both maps
        // already in target-root space; no PendingRun carrying is involved.
        let explicit = fixture.evaluate(&fresh_store(&store), &fixture.run(offset));
        assert_eq!(
            bytes(&store, &explicit),
            reference,
            "explicit two-axis map {offset:?}"
        );
        for leave_scope in [false, true] {
            let authored = fixture.run((0, 0));
            let mut pending = crate::runs::PendingRun::default();
            pending.push(authored.elements[0].clone(), authored.clip, scope);
            let target = if leave_scope { Affine::IDENTITY } else { scope };
            let carried = pending
                .take(target, authored.root)
                .expect("retained named run");
            let mut cache = RunCache::default();
            let domain = fresh_store(&store);
            let evaluated = evaluate_run(
                &domain,
                &mut cache,
                1,
                &carried,
                target,
                &fixture.prefix,
                &fixture.frozen,
            )
            .expect("production carried named evaluation");
            assert_eq!(evaluated.len(), 1);
            let actual = bytes(&domain, &evaluated[0].1);
            assert_eq!(actual.len(), reference.len());
            if let Some(channel) = actual.iter().zip(&reference).position(|(a, b)| a != b) {
                let pixel = channel / 4;
                assert_eq!(
                    &actual[pixel * 4..pixel * 4 + 4],
                    &reference[pixel * 4..pixel * 4 + 4],
                    "two-axis Pane source, offset={offset:?} leave_scope={leave_scope} local pixel=({}, {})",
                    pixel % 16,
                    pixel / 16,
                );
            }
        }
    }
}

/// A source already resolved into target-root space must stay fixed when
/// only its Reader leaves a nested scope. This is the paired Window/live
/// control for the Pane-local carry regression above.
#[test]
#[ignore = "needs a GPU adapter"]
fn target_named_source_stays_fixed_when_reader_returns_to_root() {
    let _permit = crate::gpu_permit::acquire();
    let _probe = crate::compositor::ProbeLock::acquire();
    let store = store();
    let fixture = Fixture::new(&store);
    let source = quadrants(&store, &fixture);
    for offset in [(3, 5), (7, -4)] {
        let scope = Affine::with_translation(Vector::new(offset.0 as f32, offset.1 as f32));
        let reference: Vec<_> = (0..256)
            .flat_map(|index| {
                let x = index % 16 + offset.0;
                let y = index / 16 + offset.1;
                if (0..16).contains(&x) && (0..16).contains(&y) {
                    let pixel = &source[((y * 16 + x) * 4) as usize..];
                    [255 - pixel[0], 255 - pixel[1], 255 - pixel[2], 255]
                } else {
                    [0; 4]
                }
            })
            .collect();
        let mut explicit = fixture.run(offset);
        named_mut(&mut explicit).space = crate::node::NamedSourceSpace::Target;
        named_mut(&mut explicit).to_target = Matrix3d::with_scale(16., 16., 1.);
        // The unwindowed point sampler extends edge texels. Make the
        // independent transparent-exterior oracle's finite crop explicit.
        named_mut(&mut explicit).source_clip = Some(Rectangle::with_size(Size::new(1., 1.)));
        let expected = fixture.evaluate(&fresh_store(&store), &explicit);
        assert_eq!(
            bytes(&store, &expected),
            reference,
            "explicit Window map {offset:?}"
        );

        let mut authored = fixture.run((0, 0));
        named_mut(&mut authored).space = crate::node::NamedSourceSpace::Target;
        named_mut(&mut authored).source_clip = Some(Rectangle::with_size(Size::new(1., 1.)));
        let mut pending = crate::runs::PendingRun::default();
        pending.push(authored.elements[0].clone(), authored.clip, scope);
        let carried = pending
            .take(Affine::IDENTITY, authored.root)
            .expect("Window run");
        let actual = fixture.evaluate(&fresh_store(&store), &carried);
        assert_eq!(
            bytes(&store, &actual),
            reference,
            "Window source stays fixed at {offset:?}"
        );
    }
}
