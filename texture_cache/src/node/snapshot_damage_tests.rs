//! What `damage_between` finds between the elements two snapshot
//! versions were taken from, case by case, against footprints given by hand.

use super::{
    Damage, Elements, Evidence, Node, Picture, VisualEffects, context_snapshot_content,
    damage_between, damage_reaches, independently_spatial,
};
use crate::clip::ClipPolygon;
use crate::geometry::CompositeGeometry;
use crate::{Composite, ContextPlane, FilterQuality, TextureCache};
use iced_animate::filter::{Filter, FilterList};
use iced_animate::transform::scene::BackfaceVisibility;
use iced_animate::transform::{Affine, Homography, Matrix3d};
use iced_animate::values::Length;
use iced_core::{Point, Rectangle, Size};

fn rect(x: f32, y: f32, width: f32, height: f32) -> Rectangle {
    Rectangle {
        x,
        y,
        width,
        height,
    }
}

fn at(rect: Rectangle) -> Damage {
    Damage::Regions(vec![rect])
}

fn elements(members: Vec<(usize, Damage, u64)>) -> Elements {
    Elements {
        picture: Evidence::AlwaysChanged(1),
        plane: Evidence::AlwaysChanged(1),
        plane_rect: rect(0.0, 0.0, 400.0, 300.0),
        members: members
            .into_iter()
            .map(|(id, damage, content)| (id as u64, damage, Evidence::AlwaysChanged(content)))
            .collect(),
        member_textures: Vec::new(),
    }
}

/// The rectangles a damage holds, in order (`None` for "everything").
fn regions(damage: &Damage) -> Option<Vec<Rectangle>> {
    match damage {
        Damage::None => Some(Vec::new()),
        Damage::Whole => None,
        Damage::Regions(regions) => Some(regions.clone()),
    }
}

#[test]
fn a_removed_backdrop_publication_lives_through_previous_frame_capture() {
    use crate::glass_graph::{GlassPicture, PublishedGlass};
    let node = Node::new(TextureCache::new());
    let mut pane = flat_picture();
    pane.effects.backdrop = Some((
        FilterList::new([Filter::Invert(1.0)]),
        crate::effect::Backdrop::root().into(),
    ));
    node.set_picture(Some(&pane), 1);
    let native = TextureCache::new();
    let owner = native.liveness();
    let native_id = native.id();
    node.glass_state
        .publication
        .borrow()
        .as_ref()
        .unwrap()
        .publish(PublishedGlass {
            picture: GlassPicture::one(
                native,
                crate::read::Map64::translate(0.0, 0.0),
                Size::new(1, 1),
                [0, 0, 1, 1],
                vec![],
            ),
            reader_to_device: crate::read::Map64::translate(0.0, 0.0),
            source_epoch: 1,
            placement_epoch: 1,
            semantic_version: 1,
        });
    node.set_picture(Some(&flat_picture()), 2);
    assert!(node.glass_state.publication.borrow().is_none());
    super::as_last_drawn(&node, 2, || {
        let held = node
            .glass_state
            .publication
            .borrow()
            .as_ref()
            .unwrap()
            .snapshot()
            .unwrap();
        assert_eq!(held.picture.parts[0].cache.id(), native_id);
    });
    assert!(node.glass_state.publication.borrow().is_none());
    node.set_picture(Some(&pane), 3);
    assert!(owner.upgrade().is_none());
    assert!(
        node.glass_state
            .publication
            .borrow()
            .as_ref()
            .unwrap()
            .snapshot()
            .is_none()
    );
}

#[test]
fn spatial_culling_uses_half_open_conservative_footprints() {
    let viewport = rect(10.0, 10.0, 20.0, 20.0);
    assert!(!damage_reaches(&Damage::None, viewport));
    assert!(damage_reaches(&Damage::Whole, viewport));
    assert!(damage_reaches(&at(rect(29.5, 12.0, 1.0, 1.0)), viewport));
    assert!(
        !damage_reaches(&at(rect(30.0, 12.0, 1.0, 1.0)), viewport),
        "a footprint beginning at the half-open far edge contributes nothing"
    );
    assert!(
        !damage_reaches(&at(rect(4.0, 30.0, 40.0, 2.0)), viewport),
        "a footprint beginning at the bottom edge contributes nothing"
    );
}

fn flat_picture() -> Picture {
    let bounds = rect(0.0, 0.0, 8.0, 4.0);
    Picture {
        layout_origin: bounds.position(),
        geometry: CompositeGeometry {
            physical: Size::new(8, 4),
            texture_scale: 1.0,
            cache_bounds: bounds,
            content_bounds: bounds,
            inset_x: 0.0,
            inset_y: 0.0,
        },
        content: bounds,
        crop: None,
        composite: Composite::new(FilterQuality::Bilinear),
        children: Matrix3d::IDENTITY,
        perspective: None,
        preserves: false,
        grouped: false,
        backface: BackfaceVisibility::default(),
        hidden: false,
        grown_from: None,
        effects: VisualEffects::default(),
    }
}

#[test]
fn spatial_culling_keeps_filter_support_and_context_sampling_witnesses() {
    let filtered = Node::new(TextureCache::new());
    let mut picture = flat_picture();
    picture.effects.filter = FilterList::new([Filter::Blur(Length::px(3.0))]);
    filtered.picture.set(Some(picture));
    assert!(
        !independently_spatial(&filtered),
        "filter support may reach a part outside the member's painted box"
    );

    let context = Node::new(TextureCache::new());
    let mut picture = flat_picture();
    picture.preserves = true;
    context.picture.set(Some(picture));
    assert!(
        !independently_spatial(&context),
        "a preserving context may carry a sample-only centre owner outside coverage"
    );

    let ordinary = Node::new(TextureCache::new());
    ordinary.picture.set(Some(flat_picture()));
    let root = Node::new(TextureCache::new());
    root.picture.set(Some(flat_picture()));
    root.members
        .borrow_mut()
        .extend([ordinary, filtered, context]);
    assert!(
        !independently_spatial(&root),
        "one later dependency-bearing sibling keeps earlier contributors in paint order"
    );
}

#[test]
fn nothing_changed_is_no_damage() {
    let a = elements(vec![(1, at(rect(10.0, 10.0, 20.0, 20.0)), 7)]);
    assert_eq!(regions(&damage_between(&a, &a.clone())), Some(Vec::new()));
}

#[test]
fn a_removed_member_damages_its_old_footprint() {
    let old = rect(200.0, 150.0, 30.0, 30.0);
    let before = elements(vec![
        (1, at(rect(10.0, 10.0, 20.0, 20.0)), 7),
        (2, at(old), 9),
    ]);
    let now = elements(vec![(1, at(rect(10.0, 10.0, 20.0, 20.0)), 7)]);
    assert_eq!(regions(&damage_between(&before, &now)), Some(vec![old]));
}

#[test]
fn a_joining_member_damages_its_footprint() {
    let new = rect(50.0, 60.0, 10.0, 10.0);
    let before = elements(vec![]);
    let now = elements(vec![(3, at(new), 1)]);
    assert_eq!(regions(&damage_between(&before, &now)), Some(vec![new]));
}

#[test]
fn a_moved_member_damages_where_it_was_and_is() {
    let (from, to) = (rect(10.0, 10.0, 20.0, 20.0), rect(51.0, 10.0, 20.0, 20.0));
    let before = elements(vec![(1, at(from), 7)]);
    let now = elements(vec![(1, at(to), 8)]);
    assert_eq!(
        regions(&damage_between(&before, &now)),
        Some(vec![from, to])
    );
}

#[test]
fn a_member_changed_in_place_damages_its_footprint() {
    let place = rect(10.0, 10.0, 20.0, 20.0);
    let before = elements(vec![(1, at(place), 7)]);
    let now = elements(vec![(1, at(place), 8)]);
    assert_eq!(
        regions(&damage_between(&before, &now)),
        Some(vec![place, place])
    );
}

#[test]
fn the_own_plane_changed_damages_it() {
    let before = elements(vec![]);
    let mut now = before.clone();
    now.plane = Evidence::AlwaysChanged(2);
    let plane = rect(0.0, 0.0, 400.0, 300.0);
    assert_eq!(
        regions(&damage_between(&before, &now)),
        Some(vec![plane, plane])
    );
}

#[test]
fn a_new_picture_or_order_is_everything() {
    let a = (1, at(rect(0.0, 0.0, 5.0, 5.0)), 1);
    let b = (2, at(rect(9.0, 0.0, 5.0, 5.0)), 1);
    let before = elements(vec![a.clone(), b.clone()]);
    let reordered = elements(vec![b, a]);
    assert_eq!(regions(&damage_between(&before, &reordered)), None);
    let mut repictured = before.clone();
    repictured.picture = Evidence::AlwaysChanged(2);
    assert_eq!(regions(&damage_between(&before, &repictured)), None);
}

fn context_content_at(x: f32, family: u64, opacity: f32) -> super::ContextSnapshotContent {
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(4.0, 3.0));
    let to_root = Affine::with_translation(iced_core::Vector::new(x, 0.0));
    let mut plane = ContextPlane::new(
        TextureCache::new(),
        bounds,
        bounds,
        Matrix3d::with_translation(x, 0.0, 0.0),
    );
    plane.opacity = opacity;
    plane.sample_family = family;
    let shown = ClipPolygon::mapped_rect(Homography::from(to_root), bounds).unwrap();
    context_snapshot_content(
        &[(vec![plane], shown)],
        Rectangle::new(Point::new(x, 0.0), bounds.size()),
    )
    .unwrap()
}

#[test]
fn context_evidence_separates_content_from_absolute_placement() {
    let cache = TextureCache::new();
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(4.0, 3.0));
    let make = |x: f32, family: u64, opacity: f32| {
        let to_root = Affine::with_translation(iced_core::Vector::new(x, 0.0));
        let mut plane = ContextPlane::new(
            cache.clone(),
            bounds,
            bounds,
            Matrix3d::with_translation(x, 0.0, 0.0),
        );
        plane.opacity = opacity;
        plane.sample_family = family;
        let shown = ClipPolygon::mapped_rect(Homography::from(to_root), bounds).unwrap();
        context_snapshot_content(
            &[(vec![plane], shown)],
            Rectangle::new(Point::new(x, 0.0), bounds.size()),
        )
        .unwrap()
    };

    let first = make(10.0, 41, 0.5);
    assert_eq!(
        first,
        make(30.0, 97, 0.5),
        "pure placement and a freshly allocated sample-family label preserve projected pixels"
    );
    assert_ne!(
        first,
        make(30.0, 97, 0.25),
        "a pixel-affecting plane field is exact content evidence"
    );

    // Keep the helper exercised with an independently allocated source too:
    // cache identity is pixel evidence even when every geometric field agrees.
    assert_ne!(first, context_content_at(10.0, 41, 0.5));
}

#[test]
fn context_evidence_freezes_same_handle_record_and_generation_versions() {
    let cache = TextureCache::new();
    let _ = cache.take_invalidated();
    let bounds = Rectangle::new(Point::ORIGIN, Size::new(4.0, 3.0));
    let make = || {
        let plane = ContextPlane::new(cache.clone(), bounds, bounds, Matrix3d::IDENTITY);
        context_snapshot_content(&[(vec![plane], ClipPolygon::rect(bounds).unwrap())], bounds)
            .unwrap()
    };
    let before = make();
    assert_eq!(before, make(), "unchanged native source remains reusable");
    cache.note_record();
    let rerecorded = make();
    assert_ne!(
        before, rerecorded,
        "same-handle native rerecord changes exact evidence"
    );
    assert_eq!(
        before,
        before.clone(),
        "old evidence remains reflexive after mutation"
    );
    cache.invalidate();
    let invalidated = make();
    assert_ne!(
        rerecorded, invalidated,
        "invalidation generation is captured by value"
    );
    let _ = cache.take_invalidated();
    assert_ne!(
        invalidated,
        make(),
        "pending invalidation state is also frozen"
    );
}

fn completed_tiled_content() -> super::LayerSnapshotContent {
    super::LayerSnapshotContent {
        identity: 7,
        picture: Some(flat_picture()),
        own: (TextureCache::new().id(), 3, 4, false),
        tiles: vec![((0, 0, 0), 10, true), ((0, 0, 1), 11, true)],
        strategy: super::Strategy::Tiled,
        content_version: 8,
        list_version: 0,
        members: Vec::new(),
    }
}

#[test]
fn completed_source_survives_only_backing_eviction_and_pending_work() {
    let before = completed_tiled_content();
    for kept in 0..=before.tiles.len() {
        let mut now = before.clone();
        now.tiles.truncate(kept);
        // A request to repaint is not a completed new raster. The actual
        // record/content witnesses still match the immutable prior source.
        now.own.1 += 1;
        now.own.3 = true;
        for (_, _, current) in &mut now.tiles {
            *current = false;
        }
        assert_ne!(before, now, "ordinary exact cache equality is unchanged");
        assert!(super::same_completed_layer(&before, &now));
    }
}

#[test]
fn completed_source_rejects_actual_record_and_structural_changes() {
    let before = completed_tiled_content();
    let reject = |change: fn(&mut super::LayerSnapshotContent)| {
        let mut now = before.clone();
        now.tiles.clear();
        change(&mut now);
        assert!(!super::same_completed_layer(&before, &now));
    };
    reject(|now| now.own.0 = TextureCache::new().id());
    reject(|now| now.own.2 += 1);
    reject(|now| now.content_version += 1);
    reject(|now| now.list_version += 1);
    reject(|now| now.identity += 1);
    reject(|now| now.strategy = super::Strategy::Texture);
    reject(|now| now.picture = None);
    reject(|now| now.picture.as_mut().unwrap().geometry.texture_scale = 2.0);
    reject(|now| now.picture.as_mut().unwrap().content.width += 1.0);
    reject(|now| {
        now.picture.as_mut().unwrap().effects.filter = FilterList::new([Filter::Invert(1.0)]);
    });
    reject(|now| now.tiles.push(((0, 0, 0), 12, true)));
    reject(|now| now.tiles.push(((0, 1, 0), 10, true)));
    reject(|now| now.members.push((None, completed_tiled_content())));

    let mut texture = before.clone();
    texture.strategy = super::Strategy::Texture;
    let mut pending = texture.clone();
    pending.own.3 = true;
    assert!(
        !super::same_completed_layer(&texture, &pending),
        "ordinary texture policy remains exact"
    );
}

#[test]
fn completed_source_keeps_member_order_clip_and_raster_evidence() {
    let mut before = completed_tiled_content();
    before.strategy = super::Strategy::Texture;
    before.tiles.clear();
    let first = completed_tiled_content();
    let mut second = first.clone();
    second.identity += 1;
    before.members = vec![(None, first), (Some(rect(0.0, 0.0, 8.0, 4.0)), second)];
    let mut now = before.clone();
    now.members[0].1.tiles.clear();
    assert!(super::same_completed_layer(&before, &now));
    now.members.swap(0, 1);
    assert!(!super::same_completed_layer(&before, &now));
    now = before.clone();
    now.members[0].0 = Some(rect(0.0, 0.0, 8.0, 4.0));
    assert!(!super::same_completed_layer(&before, &now));
    now = before.clone();
    now.members[0].1.tiles.clear();
    now.members[0].1.content_version += 1;
    assert!(!super::same_completed_layer(&before, &now));
}
