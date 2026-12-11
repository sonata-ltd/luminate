//! Contract tests for the unified O(N) paint-order glass evaluator, exact
//! structural versioning, named-source sampling planes, and [`RunCache`].

use super::eval::{
    self, PreparedGlass, order_3d_block_glasses, prepare_group_planes, prepare_paint_run,
};
use super::{CachedPictureBytes, ExactVersion, ResolveError, RunCache, Tile, named_source_plane};

impl CachedPictureBytes for u8 {
    fn resident_bytes(&self) -> u64 {
        1
    }
}

impl CachedPictureBytes for crate::glass_graph::GlassPicture {
    fn resident_bytes(&self) -> u64 {
        self.parts.iter().fold(0_u64, |acc, part| {
            acc.saturating_add(
                u64::from(part.size.width)
                    .saturating_mul(u64::from(part.size.height))
                    .saturating_mul(4),
            )
        })
    }
}

const CANVAS: Tile = Tile {
    x0: 0,
    y0: 0,
    x1: 64,
    y1: 48,
};

fn bounds(inputs: &[Tile]) -> Tile {
    inputs
        .iter()
        .copied()
        .reduce(Tile::union)
        .expect("an input window")
}

fn run_piece(
    identity: crate::TextureCacheId,
    root: crate::TextureCacheId,
) -> crate::glass_graph::RunElement {
    use iced_animate::filter::FilterList;
    use iced_animate::transform::Matrix3d;
    use iced_core::Rectangle;

    let source = crate::TextureCache::new();
    let bounds = Rectangle::new(iced_core::Point::ORIGIN, iced_core::Size::new(16.0, 16.0));
    let mut plane = crate::ContextPlane::new(
        crate::TextureCache::new(),
        bounds,
        bounds,
        Matrix3d::IDENTITY,
    );
    plane.op = crate::glass_graph::RunOp::Glass {
        opacity: 0.75,
        blend: iced_animate::compositing::BlendMode::Normal,
    };
    let reader = Box::new(plane.clone());
    plane.glass = Some(crate::glass_graph::GlassPlane {
        identity,
        root,
        backdrop: crate::glass_graph::GlassBackdrop::Root,
        reader,
        source,
        picture: None,
        post_filter: None,
        picture_version: 0,
        publication: None,
        frost: crate::Frost {
            radius: 2.0,
            corners: iced_animate::Corners::ZERO,
            filter: FilterList::none(),
        },
        mirror: false,
        filtered: None,
    });
    crate::glass_graph::RunElement { plane, block: 0 }
}

fn named_glass_source(size: iced_core::Size<u32>) -> crate::node::NamedGlassSource {
    use iced_animate::transform::Matrix3d;
    let selected = crate::TextureCache::new();
    crate::node::NamedGlassSource {
        source: selected.id(),
        cache: selected,
        size,
        source_scale: 1.0,
        space: crate::node::NamedSourceSpace::Scope,
        to_target: Matrix3d::IDENTITY,
        filter: crate::FilterQuality::Bilinear,
        filter_scale: 1.0,
        lattice_shift: (0, 0),
        window: None,
        sample_family: 0,
        sample_owned: None,
        sample_read: None,
        mip: None,
        snapshot: None,
        source_clip: None,
        destination_clip: None,
        epoch: 7,
        placement_epoch: 11,
    }
}

fn named_run_piece(
    identity: crate::TextureCacheId,
    root: crate::TextureCacheId,
) -> crate::glass_graph::RunElement {
    let mut piece = run_piece(identity, root);
    piece.plane.glass.as_mut().unwrap().backdrop =
        crate::glass_graph::GlassBackdrop::Named(named_glass_source(iced_core::Size::new(16, 16)));
    piece
}

/// The named source of the run's second element.
fn named(run: &mut crate::glass_graph::Run) -> &mut crate::node::NamedGlassSource {
    let crate::glass_graph::GlassBackdrop::Named(named) =
        &mut run.elements[1].plane.glass.as_mut().unwrap().backdrop
    else {
        unreachable!()
    };
    named
}

#[test]
fn shadow_reader_charges_only_the_clipped_input_extent() {
    use iced_animate::filter::{DropShadow, Filter, FilterList};
    let frost = crate::Frost {
        radius: 0.,
        corners: iced_animate::Corners::ZERO,
        filter: FilterList::new([Filter::DropShadow(DropShadow::new(
            iced_core::Vector::new(8192., 0.),
            iced_core::Color::BLACK,
        ))]),
    };
    let plan = crate::effect::FrostPlan::resolve(&frost, 1.).unwrap();
    let pane = Tile::new(0, 0, 1, 1);
    let remote = Tile::new(-8192, 0, -8191, 1);
    assert_eq!(super::input_region(pane, &plan, &[pane]), pane);
    assert_eq!(super::input_region(pane, &plan, &[remote]), remote);
    assert_eq!(
        super::input_region(pane, &plan, &[pane, remote]),
        remote.union(pane)
    );
}

#[test]
fn reader_budget_is_charged_per_pane() {
    let identity = crate::TextureCache::new().id();
    let limit = super::TEST_READER_BUDGET.get();
    assert_eq!(super::charge_pane(Some(limit), identity), Ok(()));
    assert_eq!(
        super::charge_pane(Some(limit + 1), identity),
        Err(ResolveError::ReaderBudget { identity })
    );
    assert_eq!(
        super::charge_pane(None, identity),
        Err(ResolveError::ReaderBudget { identity }),
        "an overflowing size is over budget"
    );

    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), run_piece(b, root.id())],
        clip: iced_core::Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let one = prepare_paint_run(
        &run,
        iced_animate::transform::Affine::IDENTITY,
        CANVAS,
        |_| Some(1.0),
    )
    .unwrap();
    let pane_bytes = |glass: &PreparedGlass| {
        glass
            .inputs
            .iter()
            .map(|input| input.rgba8_bytes().unwrap())
            .sum::<u64>()
            + glass.output.rgba8_bytes().unwrap()
    };
    let largest = one.panes.iter().map(pane_bytes).max().unwrap();
    super::TEST_READER_BUDGET.set(largest);
    let fits = prepare_paint_run(
        &run,
        iced_animate::transform::Affine::IDENTITY,
        CANVAS,
        |_| Some(1.0),
    );
    super::TEST_READER_BUDGET.set(largest - 1);
    let over = prepare_paint_run(
        &run,
        iced_animate::transform::Affine::IDENTITY,
        CANVAS,
        |_| Some(1.0),
    );
    super::TEST_READER_BUDGET.set(limit);
    assert!(fits.is_ok(), "{:?}", fits.err());
    assert!(matches!(
        over.map_err(|f| f.error),
        Err(ResolveError::ReaderBudget { .. })
    ));
}

#[test]
fn production_cache_keys_survive_dense_reordering() {
    let root = crate::TextureCache::new().id();
    let other_root = crate::TextureCache::new().id();
    let a = crate::TextureCache::new().id();
    let ver_a = ExactVersion::fixture(7);
    let mut cache = RunCache::default();
    cache.insert_by_key(root, a, ver_a, None, 37_u8, 1);
    assert_eq!(
        cache.get_by_key(root, a, ver_a, None, 2),
        Some(&37),
        "the same root and plane identity survive dense reordering"
    );
    assert!(
        !cache.contains_key(other_root, a, ver_a),
        "another root cannot reuse the picture"
    );
    assert_eq!(cache.finish(2), 1);
}

#[test]
fn production_cache_rejects_a_changed_exact_version() {
    let root = crate::TextureCache::new().id();
    let identity = crate::TextureCache::new().id();
    let v11 = ExactVersion::fixture(11);
    let v12 = ExactVersion::fixture(12);
    let mut cache = RunCache::default();
    cache.insert_by_key(root, identity, v11, None, 41_u8, 1);
    assert_eq!(cache.get_by_key(root, identity, v12, None, 2), None);
    assert_eq!(cache.get_by_key(root, identity, v11, None, 2), Some(&41));
}

#[test]
fn fresh_sample_family_ids_have_one_structural_equivalence_key() {
    use iced_animate::transform::Affine;
    use iced_core::Rectangle;
    fn exact(ids: &[u64]) -> ExactVersion {
        let mut families = Vec::new();
        let mut version = super::ExactHasher::default();
        for &id in ids {
            super::hash_sample_family(id, &mut families, &mut version);
        }
        version.version()
    }
    assert_eq!(
        exact(&[41, 41, 93, 41, 93]),
        exact(&[7_001, 7_001, 8_002, 7_001, 8_002]),
        "fresh allocation counters do not change family membership semantics"
    );
    assert_ne!(
        exact(&[41, 93, 41]),
        exact(&[41, 41, 93]),
        "which pieces share one centre-selected source remains semantic"
    );

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let mut piece = named_run_piece(identity, root.id());
    piece.plane.sample_family = 41;
    piece
        .plane
        .glass
        .as_mut()
        .expect("glass fixture")
        .reader
        .sample_family = 41;
    let first = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![piece],
        clip: Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let mut fresh = first.clone();
    fresh.elements[0].plane.sample_family = 7_001;
    fresh.elements[0]
        .plane
        .glass
        .as_mut()
        .expect("glass fixture")
        .reader
        .sample_family = 7_001;
    let first_run = prepare_paint_run(&first, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    let fresh_run = prepare_paint_run(&fresh, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    let v1 = first_run.panes[0].exact_version.expect("named exact");
    let v2 = fresh_run.panes[0].exact_version.expect("named exact");
    assert_eq!(v1, v2);

    let mut cache = RunCache::default();
    cache.insert_by_key(root.id(), identity, v1, None, 91_u8, 1);
    assert_eq!(
        cache.get_by_key(root.id(), identity, v2, None, 2),
        Some(&91),
        "fresh family allocation ids keep the cached backdrop"
    );
}

#[test]
fn live_warp_is_structural_glass_cache_geometry() {
    use iced_animate::transform::Matrix3d;
    use iced_core::{Rectangle, Size};

    fn key(plane: &crate::ContextPlane) -> ExactVersion {
        let mut key = super::ExactHasher::default();
        super::hash_plane_geometry(plane, &mut key);
        key.version()
    }

    let cache = crate::TextureCache::new();
    let bounds = Rectangle::with_size(Size::new(40.0, 28.0));
    let mut plane = crate::ContextPlane::new(cache, bounds, bounds, Matrix3d::IDENTITY);
    let flat = key(&plane);
    plane.warp = Some(crate::warp::SampleWarp {
        warp: crate::warp::Warp::Genie(crate::warp::Genie::new(
            0.5,
            crate::warp::GenieShape::default(),
        )),
        content: bounds,
        corners: iced_animate::Corners::from(3.0),
        reader: None,
    });
    let warped = key(&plane);
    assert_ne!(flat, warped);

    plane.warp.as_mut().expect("warp fixture").reader = Some(crate::warp::SampleReader {
        bounds: Rectangle::new(iced_core::Point::new(2.0, 1.0), Size::new(30.0, 20.0)),
        corners: iced_animate::Corners::from(5.0),
    });
    assert_ne!(warped, key(&plane), "the Reader mask frame is semantic");
    plane.warp.as_mut().expect("warp fixture").reader = None;

    plane.warp.as_mut().expect("warp fixture").content.x = 1.0;
    assert_ne!(warped, key(&plane), "the authored warp frame is semantic");

    plane.warp = Some(crate::warp::SampleWarp {
        warp: crate::warp::Warp::Genie(crate::warp::Genie::new(
            0.25,
            crate::warp::GenieShape::default(),
        )),
        content: bounds,
        corners: iced_animate::Corners::from(3.0),
        reader: None,
    });
    assert_ne!(warped, key(&plane), "warp progress is semantic");
}

#[test]
fn shared_prepare_validates_root_panes_and_fresh_versions() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::Rectangle;

    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), run_piece(b, root.id())],
        clip: Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let prepared = prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0))
        .expect("backend-independent run");
    assert_eq!(prepared.panes.len(), 2);
    for glass in &prepared.panes {
        let input = bounds(&glass.inputs);
        let pane = Tile::new(0, 0, 16, 16);
        assert_eq!(
            input.intersect(pane),
            Some(pane),
            "the input holds the pane"
        );
        assert!(input != pane, "and the Frost reach around it");
        assert_eq!(
            glass.exact_version, None,
            "a window backdrop is never cached"
        );
    }
    let again = prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert_ne!(
        prepared.panes[0].semantic_version, again.panes[0].semantic_version,
        "a window backdrop publishes a fresh version each frame"
    );
    let mut nested = run.clone();
    nested.elements[0]
        .plane
        .nested_order
        .push((91, Matrix3d::IDENTITY));
    assert!(prepare_paint_run(&nested, Affine::IDENTITY, CANVAS, |_| Some(1.0)).is_ok());
    assert!(matches!(
        prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| None).map_err(|f| f.error),
        Err(ResolveError::InvalidFilter)
    ));
}

#[test]
fn root_input_region_is_the_union_of_root_reader_inputs() {
    use iced_animate::transform::Affine;

    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), named_run_piece(b, root.id())],
        clip: iced_core::Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let prepared = prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert_eq!(
        prepared.root_input_region(),
        Some(bounds(&prepared.panes[0].inputs)),
        "only the root reader reads the window"
    );
    let named_only = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![named_run_piece(b, root.id())],
        clip: run.clip,
    };
    let prepared = prepare_paint_run(&named_only, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert_eq!(prepared.root_input_region(), None);
}

/// A clip cuts only what a mirrored pane shows: its filter region (and so
/// the mirror edge) is the whole border box, wherever the clip lies.
#[test]
fn mirror_edges_are_the_unclipped_border_box() {
    use iced_animate::transform::Affine;
    use iced_core::{Point, Rectangle, Size};

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let mut piece = run_piece(identity, root.id());
    let glass = piece.plane.glass.as_mut().unwrap();
    glass.mirror = true;
    glass.reader.clip =
        crate::clip::ClipPolygon::rect(Rectangle::new(Point::ORIGIN, Size::new(8.0, 16.0)));
    piece.plane.clip = glass.reader.clip.clone();
    let run = crate::glass_graph::Run {
        root,
        elements: vec![piece],
        clip: Rectangle::with_size(Size::new(16.0, 16.0)),
    };
    let border = Tile::new(0, 0, 16, 16);
    let clipped = crate::context::plane_device_bbox(
        &run.elements[0].plane.glass.as_ref().unwrap().reader,
        Affine::IDENTITY,
    );
    assert_eq!(
        clipped,
        Some([0, 0, 8, 16]),
        "the pane shows only its left half"
    );
    assert_eq!(
        super::reader_mirror_box(&run, &[0], Affine::IDENTITY),
        Ok(border)
    );
    let prepared = prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    assert_eq!(
        bounds(&prepared.panes[0].inputs).intersect(border),
        Some(border),
        "the mirrored input holds the whole border box"
    );
}

#[test]
fn shared_prepare_keeps_named_sources_stable_across_prefix_and_reallocations() {
    use iced_animate::transform::Affine;

    let root = crate::TextureCache::new();
    let a = crate::TextureCache::new().id();
    let b = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![run_piece(a, root.id()), named_run_piece(b, root.id())],
        clip: iced_core::Rectangle::with_size(iced_core::Size::new(16.0, 16.0)),
    };
    let prepare = |run: &crate::glass_graph::Run| {
        prepare_paint_run(run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap()
    };
    let prepared = prepare(&run);
    assert!(!prepared.panes[1].reads_root);
    assert!(prepared.panes[1].exact_version.is_some());
    assert_eq!(
        prepared.panes[1].exact_version,
        prepare(&run).panes[1].exact_version,
        "the window prefix does not invalidate selected-source F"
    );
    let mut reallocated = run.clone();
    named(&mut reallocated).cache = crate::TextureCache::new();
    assert_eq!(
        prepared.panes[1].exact_version,
        prepare(&reallocated).panes[1].exact_version,
        "a fresh frozen allocation is not a selected-source content version"
    );
    let mut changed = run.clone();
    named(&mut changed).epoch += 1;
    assert_ne!(
        prepared.panes[1].exact_version,
        prepare(&changed).panes[1].exact_version,
        "the selected immutable source epoch invalidates F"
    );
    let mut rescaled = run.clone();
    named(&mut rescaled).filter_scale += 1. / 256.;
    assert_ne!(
        prepared.panes[1].exact_version,
        prepare(&rescaled).panes[1].exact_version,
        "the Frost scale is semantic even inside the same filter reach"
    );
}

#[test]
fn a_changed_outer_affine_inside_the_same_inputs_changes_the_exact_version() {
    use iced_animate::transform::Affine;
    use iced_core::{Rectangle, Size, Vector};

    let root = crate::TextureCache::new();
    let rooted = crate::TextureCache::new().id();
    let named_id = crate::TextureCache::new().id();
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![
            run_piece(rooted, root.id()),
            named_run_piece(named_id, root.id()),
        ],
        clip: Rectangle::with_size(Size::new(24., 24.)),
    };
    let maps = [
        Affine::with_translation(Vector::new(0.125, 0.)),
        Affine::new(1.03125, 0., 0., 1., 0.125, 0.),
    ];
    let reader = run.elements[0]
        .plane
        .glass
        .as_ref()
        .unwrap()
        .reader
        .as_ref();
    let areas = maps.map(|map| {
        let frags = crate::context::build_fragments(
            std::slice::from_ref(reader),
            map,
            None,
            None,
            &mut iced_animate::transform::scene::Budget::default(),
        );
        frags[0].edge_coverage(16.5, 8.5)
    });
    assert!(areas[0] < 0.2 && areas[1] > 0.6, "{areas:?}");
    let [before, after] =
        maps.map(|map| prepare_paint_run(&run, map, CANVAS, |_| Some(1.)).unwrap());
    for (before, after) in before.panes.iter().zip(&after.panes) {
        assert_eq!(before.inputs, after.inputs);
        if before.exact_version.is_some() {
            assert_ne!(before.exact_version, after.exact_version);
        }
    }
    assert!(after.panes[1].exact_version.is_some());
}

#[test]
fn shared_prepare_reuses_published_f_by_semantic_version() {
    use iced_animate::transform::Affine;
    use iced_core::Size;

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let mut piece = run_piece(identity, root.id());
    let published = |semantic_version| crate::glass_graph::PublishedGlass {
        reader_to_device: crate::read::Map64::IDENTITY,
        picture: crate::glass_graph::GlassPicture::one(
            crate::TextureCache::new(),
            crate::read::Map64::translate(0.0, 0.0),
            Size::new(16, 16),
            [0, 0, 16, 16],
            Vec::new(),
        ),
        source_epoch: 7,
        placement_epoch: 11,
        semantic_version,
    };
    piece.plane.glass.as_mut().unwrap().backdrop =
        crate::glass_graph::GlassBackdrop::Prepared(published(23));
    let run = crate::glass_graph::Run {
        root,
        elements: vec![piece],
        clip: iced_core::Rectangle::with_size(Size::new(16.0, 16.0)),
    };
    let first = prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| None).unwrap();

    let mut reallocated = run.clone();
    reallocated.elements[0]
        .plane
        .glass
        .as_mut()
        .unwrap()
        .backdrop = crate::glass_graph::GlassBackdrop::Prepared(published(23));
    let reallocated = prepare_paint_run(&reallocated, Affine::IDENTITY, CANVAS, |_| None).unwrap();
    assert_eq!(
        first.panes[0].exact_version, reallocated.panes[0].exact_version,
        "published F ignores both a fresh cache allocation and unrelated root prefix"
    );

    let mut moved_frame = run.clone();
    let mut moved_publication = published(23);
    moved_publication.reader_to_device = crate::read::Map64::translate(4.0, 3.0);
    moved_frame.elements[0]
        .plane
        .glass
        .as_mut()
        .unwrap()
        .backdrop = crate::glass_graph::GlassBackdrop::Prepared(moved_publication);
    let moved_frame = prepare_paint_run(&moved_frame, Affine::IDENTITY, CANVAS, |_| None).unwrap();
    assert_ne!(
        first.panes[0].exact_version, moved_frame.panes[0].exact_version,
        "same immutable F in a different retained reader frame needs a different replay map"
    );

    let mut changed = run;
    changed.elements[0].plane.glass.as_mut().unwrap().backdrop =
        crate::glass_graph::GlassBackdrop::Prepared(published(24));
    let changed = prepare_paint_run(&changed, Affine::IDENTITY, CANVAS, |_| None).unwrap();
    assert_ne!(
        first.panes[0].exact_version, changed.panes[0].exact_version,
        "a new published source/map/filter semantic version invalidates F"
    );
}

#[test]
fn shared_prepare_uses_the_reader_not_an_overflowing_picture_for_b() {
    use iced_animate::filter::FilterList;
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Rectangle, Size};

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let mut piece = run_piece(identity, root.id());
    let picture = Rectangle::new(Point::new(100.0, 80.0), Size::new(60.0, 40.0));
    piece.plane.bounds = picture;
    piece.plane.content = picture;
    let pane = Rectangle::new(Point::new(2.0, 3.0), Size::new(4.0, 5.0));
    let picture_cache = piece.plane.cache.clone();
    let payload = piece.plane.glass.as_mut().unwrap();
    *payload.reader =
        crate::ContextPlane::new(crate::TextureCache::new(), pane, pane, Matrix3d::IDENTITY);
    payload.picture = Some(picture_cache);
    payload.frost = crate::Frost {
        radius: 1.0,
        corners: iced_animate::Corners::ZERO,
        filter: FilterList::none(),
    };
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![piece],
        clip: Rectangle::new(Point::ORIGIN, Size::new(200.0, 160.0)),
    };
    let prepared = prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    let input = bounds(&prepared.panes[0].inputs);
    assert!(
        input.x1 < 16 && input.y1 < 16,
        "reader lattice {input:?} followed overflowing picture {picture:?}"
    );
}

#[test]
fn block3d_order_depends_on_nested_reader_not_picture_only_coverage() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Rectangle, Size};

    let root = crate::TextureCache::new();
    let y = crate::TextureCache::new().id();
    let x = crate::TextureCache::new().id();
    // Place Y in front of X in Z so if X depended on Y's P-only coverage at
    // (0,0) it would flip order; because Y's Reader is far away at x=1000, X
    // does not depend on Y.
    let mut earlier = run_piece(y, root.id());
    let picture = earlier.plane.cache.clone();
    earlier.plane.glass.as_mut().unwrap().picture = Some(picture);
    let far = Rectangle::new(Point::new(1000.0, 0.0), Size::new(16.0, 16.0));
    let payload = earlier.plane.glass.as_mut().unwrap();
    *payload.reader =
        crate::ContextPlane::new(crate::TextureCache::new(), far, far, Matrix3d::IDENTITY);
    let later = run_piece(x, root.id());
    let run = crate::glass_graph::Run {
        root: root.clone(),
        elements: vec![earlier, later],
        clip: Rectangle::new(Point::ORIGIN, Size::new(1100.0, 32.0)),
    };
    let prepared = prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    let grouped = prepare_group_planes(&run, &prepared.panes, &[0, 1], &[0, 1]);
    let order = order_3d_block_glasses(&run, &prepared.panes, &grouped, &[0, 1], Affine::IDENTITY);
    assert_eq!(
        order.iter().map(|o| o.glass_idx).collect::<Vec<_>>(),
        vec![0, 1]
    );
}

#[test]
fn an_appended_reader_keeps_its_original_group_order_for_dependencies() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Rectangle, Size};

    let root = crate::TextureCache::new();
    let roles = || {
        let identity = crate::TextureCache::new().id();
        let mut reader = run_piece(identity, root.id());
        reader.plane.support = Some(Matrix3d::IDENTITY);
        reader.plane.glass.as_mut().unwrap().reader.support = reader.plane.support;
        let mut picture = reader.clone();
        let payload = picture.plane.glass.as_mut().unwrap();
        payload.picture = Some(picture.plane.cache.clone());
        payload.reader.bounds = Rectangle::with_size(Size::ZERO);
        payload.reader.content = payload.reader.bounds;
        (picture, reader)
    };
    let (earlier_picture, earlier_reader) = roles();
    let (later_picture, later_reader) = roles();
    let run = crate::glass_graph::Run {
        root,
        elements: vec![earlier_picture, later_picture, earlier_reader, later_reader],
        clip: Rectangle::with_size(Size::new(16.0, 16.0)),
    };
    let prepared = prepare_paint_run(&run, Affine::IDENTITY, CANVAS, |_| Some(1.0)).unwrap();
    let grouped = prepare_group_planes(&run, &prepared.panes, &[0, 1, 2, 3], &[0, 1]);
    let order = order_3d_block_glasses(&run, &prepared.panes, &grouped, &[0, 1], Affine::IDENTITY);
    assert_eq!(order[0].glass_idx, 0);
    assert_eq!(order[0].excluded, vec![0]);
    assert_eq!(order[1].glass_idx, 1);
    assert_eq!(order[1].excluded, vec![1]);
}

#[test]
fn reader_regions_skip_empty_picture_roles() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Rectangle, Size};

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let reader = run_piece(identity, root.id());
    let mut picture = reader.clone();
    let picture_cache = picture.plane.cache.clone();
    let payload = picture.plane.glass.as_mut().unwrap();
    payload.picture = Some(picture_cache);
    let empty = Rectangle::new(Point::ORIGIN, Size::ZERO);
    let mut no_reader =
        crate::ContextPlane::new(crate::TextureCache::new(), empty, empty, Matrix3d::IDENTITY);
    no_reader.support = picture.plane.support;
    *payload.reader = no_reader;
    let run = crate::glass_graph::Run {
        root,
        elements: vec![reader, picture],
        clip: Rectangle::with_size(Size::new(16.0, 16.0)),
    };
    let regions = super::reader_piece_regions(&run, &[0, 1], Affine::IDENTITY, None).unwrap();
    assert_eq!(regions.len(), 1);
    assert_eq!(regions[0].0, 0, "only the Reader-only role owns B");
}

#[cfg(feature = "tiny-skia")]
#[test]
fn grouped_reader_and_picture_fold_once_in_all_four_regions() {
    use iced_animate::filter::FilterList;
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Rectangle, Size};

    let root = crate::TextureCache::new();
    let identity = crate::TextureCache::new().id();
    let mut piece = run_piece(identity, root.id());
    let picture = Rectangle::new(Point::new(1.0, 0.0), Size::new(2.0, 1.0));
    let reader = Rectangle::new(Point::new(0.0, 0.0), Size::new(2.0, 1.0));
    piece.plane.bounds = picture;
    piece.plane.content = picture;
    let picture_cache = piece.plane.cache.clone();
    let payload = piece.plane.glass.as_mut().unwrap();
    *payload.reader = crate::ContextPlane::new(
        crate::TextureCache::new(),
        reader,
        reader,
        Matrix3d::IDENTITY,
    );
    payload.picture = Some(picture_cache);
    payload.frost = crate::Frost {
        radius: 1.0,
        corners: iced_animate::Corners::ZERO,
        filter: FilterList::none(),
    };
    piece.plane.op = crate::glass_graph::RunOp::Glass {
        opacity: 0.5,
        blend: iced_animate::compositing::BlendMode::Normal,
    };
    let run = crate::glass_graph::Run {
        root,
        elements: vec![piece],
        clip: Rectangle::new(Point::ORIGIN, Size::new(4.0, 1.0)),
    };
    let prepared_run =
        prepare_paint_run(&run, Affine::IDENTITY, Tile::new(0, 0, 4, 1), |_| Some(1.0)).unwrap();
    let prepared = prepare_group_planes(&run, &prepared_run.panes, &[0], &[0]);
    let reader_family = prepared.planes[0].sample_family;
    let picture_family = prepared.planes[1].sample_family;
    assert_ne!(reader_family, 0, "the Reader has a semantic sample family");
    assert_ne!(
        reader_family, picture_family,
        "Reader and Picture are distinct operands, not storage windows of one sample",
    );
    let paintings: Vec<_> = prepared.roles.iter().map(|role| role.painting).collect();
    let groups: Vec<_> = prepared.roles.iter().map(|role| role.group).collect();
    let ctx = crate::context::prepare_with_options(
        &prepared.planes,
        Affine::IDENTITY,
        run.clip,
        Some(&paintings),
        None,
        &mut iced_animate::transform::scene::Budget::default(),
    )
    .expect("prepared group planes");
    let mut rgba = [0_u8, 0, 255, 255].repeat(4);
    crate::context::composite_over(
        &ctx,
        &prepared.planes,
        &groups,
        &|plane, _px, _py| match prepared.roles[plane].group.as_ref().unwrap().role {
            crate::glass_graph::GroupRole::Reader => [128.0_f64 / 255.0, 0.0, 0.0, 128.0 / 255.0],
            crate::glass_graph::GroupRole::Picture => [0.0, 128.0_f64 / 255.0, 0.0, 128.0 / 255.0],
        },
        &mut rgba,
        Size::new(4, 1),
        (0, 0),
    );
    let got: Vec<[u8; 4]> = rgba.as_chunks::<4>().0.to_vec();
    assert_eq!(
        got,
        vec![
            [64, 0, 191, 255],
            [32, 64, 159, 255],
            [0, 64, 191, 255],
            [0, 0, 255, 255],
        ],
        "reader-only source-over, P-over-F source-over, P-only source-over, and neither \
         (W3C Filter Effects 2 §2.1 Step 7)"
    );
}

#[test]
fn named_window_selects_mip_level_by_minification() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Size, Vector};

    let size = Size::new(94, 64);
    for (placed_width, expected_level) in [(94.0_f32, 0), (47.0, 1), (23.5, 2)] {
        let mut source = named_glass_source(size);
        source.window = Some([0.0, 0.0, 94.0, 64.0]);
        source.to_target = Matrix3d::from(
            Affine::with_translation(Vector::new(10.25, 8.5))
                * Affine::with_scale(placed_width, 64.0),
        );
        let plane = named_source_plane(&source).unwrap();
        let read = crate::sampling::WindowRead::new(&plane, Affine::IDENTITY, size).unwrap();
        let level = crate::snapshot::mip_level_for_read(&read.read, (20.0, 20.0), size);
        assert_eq!(level, expected_level);
    }
}

#[test]
fn named_window_plane_samples_the_same_global_grid_at_fractional_scale() {
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Point, Size, Vector};

    let width = 8_u32;
    let height = 2_u32;
    let mut whole_bytes = Vec::new();
    for y in 0..height {
        for x in 0..width {
            whole_bytes.extend_from_slice(&[
                (17 * x + 3 * y) as u8,
                (11 * x + 5 * y) as u8,
                (7 * x + 13 * y) as u8,
                255,
            ]);
        }
    }
    let window = |x0: u32, columns: u32| {
        let mut bytes = Vec::new();
        for y in 0..height {
            let at = ((y * width + x0) * 4) as usize;
            bytes.extend_from_slice(&whole_bytes[at..at + (columns * 4) as usize]);
        }
        bytes
    };
    let placement = Matrix3d::from(
        Affine::with_translation(Vector::new(2.25, 1.75)) * Affine::with_scale(10.0, 5.0),
    );
    let source_identity = crate::TextureCache::new().id();
    let named = |cache, size, window| crate::node::NamedGlassSource {
        source: source_identity,
        cache,
        size,
        source_scale: 2.0,
        space: crate::node::NamedSourceSpace::Scope,
        to_target: placement,
        filter: crate::FilterQuality::Bilinear,
        filter_scale: 1.25,
        lattice_shift: (0, 0),
        window,
        sample_family: 0,
        sample_owned: None,
        sample_read: None,
        mip: None,
        snapshot: None,
        source_clip: None,
        destination_clip: None,
        epoch: 1,
        placement_epoch: 2,
    };
    let whole_named = named(crate::TextureCache::new(), Size::new(width, height), None);
    let left_named = named(
        crate::TextureCache::new(),
        Size::new(5, height),
        Some([0.0, 0.0, width as f32, height as f32]),
    );
    let right_named = named(
        crate::TextureCache::new(),
        Size::new(5, height),
        Some([3.0, 0.0, width as f32, height as f32]),
    );
    let whole_plane = named_source_plane(&whole_named).unwrap();
    let left_plane = named_source_plane(&left_named).unwrap();
    let right_plane = named_source_plane(&right_named).unwrap();
    let device = Affine::with_scale(1.25, 1.25);
    let sample = |plane: &crate::ContextPlane, bytes: &[u8], size: Size<u32>, normalized: Point| {
        let target = placement.flatten().map_point(normalized).unwrap();
        let centre = device.map_point(target);
        let pixel = (centre.x.floor() as i64, centre.y.floor() as i64);
        let read = crate::sampling::WindowRead::new(plane, device, size).unwrap();
        let (x, y) = read.point(pixel, false).unwrap();
        crate::resample::Texels { bytes, size }.sample_window(
            crate::resample::Kernel::Bilinear,
            x,
            y,
            read.offset,
            read.grid,
        )
    };
    let left = window(0, 5);
    let right = window(3, 5);
    for (u, plane, bytes, size) in [
        (0.25, &left_plane, left.as_slice(), Size::new(5, height)),
        (0.50, &left_plane, left.as_slice(), Size::new(5, height)),
        (0.50, &right_plane, right.as_slice(), Size::new(5, height)),
        (0.75, &right_plane, right.as_slice(), Size::new(5, height)),
    ] {
        let at = Point::new(u, 0.5);
        assert_eq!(
            sample(plane, bytes, size, at),
            sample(&whole_plane, &whole_bytes, Size::new(width, height), at),
            "window and whole source differ at normalized x={u}, scale 1.25"
        );
    }
}

#[test]
fn production_cache_releases_dead_panes_but_preserves_live_idle_policy() {
    use crate::glass_graph::GlassPublication;

    let root = crate::TextureCache::new().id();
    let id = crate::TextureCache::new().id();
    let ver = ExactVersion::fixture(1);
    let pane = GlassPublication::default();
    let deferred = pane.clone();
    let mut cache = RunCache::default();
    cache.insert_by_key(root, id, ver, Some(pane.downgrade()), 37_u8, 1);
    assert_eq!(
        cache.finish(8),
        1,
        "a live offscreen pane retains its cache"
    );
    drop(pane);
    assert_eq!(
        cache.finish(9),
        1,
        "an outstanding deferred reader owns the pane slot"
    );
    drop(deferred);
    assert_eq!(
        cache.finish(10),
        0,
        "no age delay after the last pane owner dies"
    );

    let live = GlassPublication::default();
    for owner in [None, Some(live.downgrade())] {
        let mut cache = RunCache::default();
        cache.insert_by_key(root, id, ver, owner, 41_u8, 1);
        assert_eq!(cache.finish(super::KEEP), 1);
        assert_eq!(cache.finish(super::KEEP + 1), 0);
    }
}

#[test]
fn production_cache_expiry_preserves_captured_immutable_picture() {
    use crate::glass_graph::{GlassPicture, GlassPublication, PublishedGlass};

    let root = crate::TextureCache::new().id();
    let id = crate::TextureCache::new().id();
    let ver = ExactVersion::fixture(1);
    let pane = GlassPublication::default();
    let native = crate::TextureCache::new();
    let weak = native.liveness();
    let picture = GlassPicture::one(
        native,
        crate::read::Map64::translate(0.0, 0.0),
        iced_core::Size::new(1, 1),
        [0, 0, 1, 1],
        Vec::new(),
    );
    pane.publish(PublishedGlass {
        picture: picture.clone(),
        reader_to_device: crate::read::Map64::translate(0.0, 0.0),
        source_epoch: 1,
        placement_epoch: 1,
        semantic_version: 1,
    });
    let captured = pane.snapshot().expect("completed immutable publication");
    let mut cache = RunCache::default();
    cache.insert_by_key(root, id, ver, Some(pane.downgrade()), picture, 1);
    drop(pane);
    assert_eq!(cache.finish(2), 0);
    assert!(
        weak.upgrade().is_some(),
        "capture owns native resources independently"
    );
    assert_eq!(captured.picture.region, [0, 0, 1, 1]);
    drop(captured);
    assert!(
        weak.upgrade().is_none(),
        "last real consumer releases the native handle"
    );
}

#[test]
fn production_cache_hit_refreshes_only_incidental_pane_lifetime() {
    use crate::glass_graph::GlassPublication;

    let root = crate::TextureCache::new().id();
    let id = crate::TextureCache::new().id();
    let ver = ExactVersion::fixture(1);
    let original = GlassPublication::default();
    let mut cache = RunCache::default();
    cache.insert_by_key(root, id, ver, Some(original.downgrade()), 43_u8, 1);
    drop(original);
    let current = GlassPublication::default();
    assert_eq!(
        cache.get_by_key(root, id, ver, Some(current.downgrade()), 2),
        Some(&43)
    );
    assert_eq!(cache.finish(2), 1);
    drop(current);
    assert_eq!(cache.finish(3), 0);
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SizedPicture {
    tag: u32,
    bytes: u64,
}

impl CachedPictureBytes for SizedPicture {
    fn resident_bytes(&self) -> u64 {
        self.bytes
    }
}

#[test]
fn run_cache_evicts_lru_entries_when_byte_budget_or_entry_cap_is_exceeded() {
    let root = crate::TextureCache::new().id();
    let p1 = crate::TextureCache::new().id();
    let p2 = crate::TextureCache::new().id();
    let p3 = crate::TextureCache::new().id();
    let ver = ExactVersion::fixture(1);
    let sized = |tag, bytes| SizedPicture { tag, bytes };

    let mut cache: RunCache<SizedPicture> = RunCache::with_budget(200, 10);
    cache.insert_by_key(root, p1, ver, None, sized(1, 100), 1);
    cache.insert_by_key(root, p2, ver, None, sized(2, 100), 2);
    assert_eq!(
        cache.get_by_key(root, p1, ver, None, 3),
        Some(&sized(1, 100))
    );
    cache.insert_by_key(root, p3, ver, None, sized(3, 100), 4);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.bytes(), 200);
    assert!(!cache.contains_key(root, p2, ver), "p2 was LRU");
    assert!(cache.contains_key(root, p1, ver), "p1 was used");
    assert!(cache.contains_key(root, p3, ver), "p3 is new");

    let mut capped: RunCache<SizedPicture> = RunCache::with_budget(10_000, 2);
    capped.insert_by_key(root, p1, ver, None, sized(1, 16), 1);
    capped.insert_by_key(root, p2, ver, None, sized(2, 16), 2);
    capped.insert_by_key(root, p3, ver, None, sized(3, 16), 3);
    assert_eq!(capped.len(), 2);
    assert_eq!(capped.bytes(), 32);
    assert!(
        !capped.contains_key(root, p1, ver),
        "oldest entry evicted by entry cap"
    );
}

#[test]
fn run_cache_keeps_one_previous_version_per_pane() {
    let root = crate::TextureCache::new().id();
    let pane = crate::TextureCache::new().id();
    let (va, vb, vc) = (
        ExactVersion::fixture(1),
        ExactVersion::fixture(2),
        ExactVersion::fixture(3),
    );
    let mut cache: RunCache<u8> = RunCache::default();
    cache.insert_by_key(root, pane, va, None, 1, 1);
    assert_eq!(
        cache.get_by_key(root, pane, vb, None, 2),
        None,
        "a new version misses"
    );
    cache.insert_by_key(root, pane, vb, None, 2, 2);
    assert_eq!(
        cache.get_by_key(root, pane, va, None, 3),
        Some(&1),
        "switched back"
    );
    assert_eq!(cache.len(), 2);
    cache.insert_by_key(root, pane, vc, None, 3, 4);
    assert_eq!(cache.len(), 2, "at most two versions per pane");
    assert_eq!(
        cache.get_by_key(root, pane, vb, None, 5),
        None,
        "the oldest went"
    );
    assert_eq!(cache.get_by_key(root, pane, va, None, 5), Some(&1));
    assert_eq!(cache.get_by_key(root, pane, vc, None, 5), Some(&3));
}

/// 3D `Block3d` crossing glass cycle evaluated end-to-end on [`super::soft::SoftBackend`]:
/// two intersecting rotated glass panes form a mutual-behind cycle; breaking by
/// painting order ensures the earlier pane excludes the later cycling pane while
/// the later pane sees the earlier pane's behind fragment.
#[cfg(feature = "tiny-skia")]
#[test]
#[allow(clippy::too_many_lines)]
fn block3d_crossing_glass_cycle_evaluates_on_soft_backend() {
    use std::sync::{Arc, Mutex};

    use iced_animate::compositing::BlendMode;
    use iced_animate::filter::{Filter, FilterList};
    use iced_animate::transform::{Affine, Matrix3d};
    use iced_core::{Degrees, Font, Pixels, Point, Rectangle, Size};

    let width = 80_u32;
    let height = 40_u32;
    let phys = Size::new(width, height);
    let whole = Tile::new(0, 0, width.cast_signed(), height.cast_signed());
    let rect = Rectangle::new(Point::new(10.0, 5.0), Size::new(60.0, 30.0));
    let around = |deg: f32| {
        Matrix3d::with_translation(40.0, 20.0, 0.0)
            * Matrix3d::with_rotation_y(Degrees(deg))
            * Matrix3d::with_translation(-40.0, -20.0, 0.0)
    };
    let root = crate::TextureCache::new();
    let make_glass = |deg: f32, filter: Filter| {
        let id = crate::TextureCache::new().id();
        let src = crate::TextureCache::new();
        let transform = around(deg);
        let mut plane = crate::ContextPlane::new(src.clone(), rect, rect, transform);
        plane.support = Some(transform);
        plane.op = crate::glass_graph::RunOp::Glass {
            opacity: 1.0,
            blend: BlendMode::Normal,
        };
        plane.glass = Some(crate::glass_graph::GlassPlane {
            identity: id,
            root: root.id(),
            backdrop: crate::glass_graph::GlassBackdrop::Root,
            reader: Box::new(plane.clone()),
            source: src,
            picture: None,
            post_filter: None,
            picture_version: 0,
            publication: None,
            frost: crate::Frost {
                radius: 0.0,
                corners: iced_animate::Corners::ZERO,
                filter: FilterList::new([filter]),
            },
            mirror: false,
            filtered: None,
        });
        crate::glass_graph::RunElement { plane, block: 0 }
    };

    // Pane A (painted first, +45° around Y): inverts red [255,0,0] -> cyan [0,255,255].
    // Pane B (painted second, -45° around Y): halves brightness (cyan -> dark cyan [0,~128,~128]).
    let pane_a = make_glass(45.0, Filter::Invert(1.0));
    let pane_b = make_glass(-45.0, Filter::Brightness(0.5));
    let run = crate::glass_graph::Run {
        root,
        elements: vec![pane_a, pane_b],
        clip: Rectangle::with_size(Size::new(width as f32, height as f32)),
    };

    let prepared = prepare_paint_run(&run, Affine::IDENTITY, whole, |_| Some(1.0)).unwrap();
    assert!(matches!(
        prepared.steps.as_slice(),
        [eval::PaintStep::Block3d { glass_indices, .. }] if glass_indices == &[0, 1]
    ));

    let prefix: Vec<u8> = [255_u8, 0, 0, 255].repeat((width * height) as usize);
    let mut renderer = crate::renderer::TinySkiaRenderer::headless(Font::DEFAULT, Pixels(16.0));
    let store = Arc::new(crate::record::TinySkiaCacheStore::new(
        Font::DEFAULT,
        Pixels(16.0),
    ));
    let order_budget = Arc::new(Mutex::new(iced_animate::transform::scene::Budget::default()));
    let mut cache = RunCache::default();
    let mut backend = super::soft::SoftBackend::new(
        store,
        order_budget,
        &mut renderer,
        &prefix,
        phys,
        (0, 0),
        run.clip,
        Affine::IDENTITY,
    )
    .unwrap();
    eval::evaluate_paint_run(
        &mut backend,
        &run,
        &prepared,
        &mut cache,
        1,
        Affine::IDENTITY,
    )
    .expect("3D crossing cycle evaluates cleanly");
    let rgba = backend.into_rgba8().expect("surface touched");

    let px = |x: u32, y: u32| -> [u8; 4] {
        let i = (y as usize * width as usize + x as usize) * 4;
        rgba[i..i + 4].try_into().unwrap()
    };
    let left = px(28, 20);
    let right = px(52, 20);

    // One side of the crossing has A in front of B (showing A's pure cyan
    // [0, 255, 255] because A excluded B); the opposite side has B in front of
    // A (showing B's darkened cyan [0, ~128, ~128] because B saw A's behind
    // fragment!).
    let is_bright_cyan = |p: [u8; 4]| p[0] <= 2 && p[1] >= 253 && p[2] >= 253 && p[3] == 255;
    let is_dark_cyan = |p: [u8; 4]| {
        p[0] <= 2 && (120..=136).contains(&p[1]) && (120..=136).contains(&p[2]) && p[3] == 255
    };
    assert!(
        (is_bright_cyan(left) && is_dark_cyan(right))
            || (is_dark_cyan(left) && is_bright_cyan(right)),
        "expected bright cyan on A-front side and dark cyan on B-front side; left={left:?}, right={right:?}"
    );
}
